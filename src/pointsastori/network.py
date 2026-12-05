import time
import pickle
import numpy as np

import jax
import jax.numpy as jnp
from orbax.checkpoint import v1 as ocp
from flax import nnx

from dataclasses import dataclass

from .linear_least_squares import least_squares_coefficients
from .torus_utils import orthonormal_basis_with_rotation, torus_precompute, torus_signed_distance
from .shape_3d import *


NAN_EPSILON = 1e-10

# ========================================================================
# NEURAL NETWORK ARCHITECTURE
# ========================================================================

@dataclass
class ModelConfig:
    n_layers: int
    mha_width: int
    mlp_width: int
    n_heads: int
    neighborhood_size: int
    mask_center_normal: bool
    seed: int


class TransformerBlock(nnx.Module):
    """
    Transformer block using Flax built-in modules.
    """

    def __init__(self, embed_dim: int, n_heads: int, mlp_dim: int, dropout_rate: float = 0.0, *, rngs: nnx.Rngs):
        self.attention = nnx.MultiHeadAttention(
            num_heads=n_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            decode=False,
            rngs=rngs,
        )

        # feed-forward network
        self.ffn = nnx.Sequential(
            nnx.Linear(embed_dim, mlp_dim, rngs=rngs),
            nnx.relu,
            nnx.Dropout(rate=dropout_rate, rngs=rngs),
            nnx.Linear(mlp_dim, embed_dim, rngs=rngs),
            nnx.Dropout(rate=dropout_rate, rngs=rngs),
        )

        # layer normalization
        self.norm1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.dropout = nnx.Dropout(rate=dropout_rate, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        # Self-attention block
        residual = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = residual + x

        # Feed-forward block
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x


class InputFeaturesWithNormals(nnx.Module):
    """
    Turn a neighborhood (point positions & their normals) to the input features to be fed into the neural network.

    This version does not have any geometric invariance! The above versions use the normals to rotate the neighborhood
    to a frame that has only one remaining degree of freedom. In SLAM, we don't know the normals at depth points a priori,
    so we can't assume that we know which frame to rotate each neighborhood to.
    """

    def __init__(self, mlp_dim: int, output_dim: int, n_freq: int = 0, *, rngs: nnx.Rngs):
        # Input features: coordinates (3), normals (3)
        input_dim = 6

        self.n_freq = n_freq
        if n_freq > 0:
            pos_encoding_dim = 3 * (2 * n_freq + 1)
            input_dim = pos_encoding_dim + 3

        # A linear projection simply to match transformer dimension
        self.mlp = nnx.Sequential(
            nnx.Linear(input_dim, mlp_dim, rngs=rngs),
            nnx.LayerNorm(mlp_dim, rngs=rngs),  # LayerNorm seems to really help here
            nnx.relu,
            nnx.Linear(mlp_dim, output_dim, rngs=rngs),
            nnx.LayerNorm(output_dim, rngs=rngs),  # LayerNorm seems to really help here
        )

    def __call__(
        self,
        positions: jax.Array,  # [batch, k, 3]
        normals: jax.Array,  # [batch, k, 3]
    ) -> jax.Array:
        """
        Compute geometric features relative to first point (center).

        Returns:
            [batch, k, output_dim] geometric encodings
        """
        n_devices, batch_size, k, _ = positions.shape

        # I think the normals should already be normalized, but better safe than sorry
        norms = jnp.linalg.norm(normals, axis=-1, keepdims=True)  # [device, batch, k, 1]
        normalized_normals = normals / jnp.maximum(norms, NAN_EPSILON)  # [device, batch, k, 3]

        # Regularization: scale neighborhood according to median_j |p_i - p_j|
        diff_vectors = positions - positions[:, :, 0:1, :]
        distances = jnp.sqrt(jnp.sum(diff_vectors * diff_vectors, axis=-1))
        median = jnp.median(distances, axis=-1)
        normalized_positions = positions / median[:, :, None, None]

        # [local coordinates (3), normals in local coordinates (3)]
        geometric_features = jnp.concatenate([normalized_positions, normalized_normals], axis=-1)

        return self.mlp(geometric_features), median


class FundamentalFormPredictorWithNormals(nnx.Module):
    def __init__(
        self,
        config: ModelConfig,
        dropout_rate: float = 0.0,
    ):
        """
        Args: Parameters for each TransformerBlock.
            n_layers: Number of TransformerBlocks.
        """

        self.n_layers = config.n_layers
        self.mha_width = config.mha_width
        self.mlp_width = config.mlp_width
        self.n_heads = config.n_heads
        self.neighborhood_size = config.neighborhood_size
        self.mask_center_normal = config.mask_center_normal
        self.seed = config.seed

        self.normals_mask = np.ones((1, 1, self.neighborhood_size, 1), dtype=np.float32)
        if self.mask_center_normal:
            self.normals_mask[0, 0, 0] = 0.0

        rngs = nnx.Rngs(self.seed)

        self.input_encoder = InputFeaturesWithNormals(
            config.mlp_width,
            config.mha_width,
            n_freq=0,
            rngs=rngs
        )

        self.blocks = nnx.List(
            [TransformerBlock(
                config.mha_width,
                config.n_heads,
                config.mlp_width,
                dropout_rate,
                rngs=rngs)
             for _ in range(config.n_layers)]
        )

        self.final_norm = nnx.LayerNorm(config.mha_width, rngs=rngs)

        # Projection
        # (a00, a01, a10, a11, a02, a20, uncertainty)
        self.mlp = nnx.Sequential(
            nnx.Linear(
                config.mha_width,
                6,
                kernel_init=nnx.initializers.zeros_init(),
                bias_init=nnx.initializers.constant(
                    jnp.array([0.0, 0.0, 0.0, 0.0, -0.5, -0.5]
                )),
                rngs=rngs,
            ),
        )

        self.normal_head = nnx.Linear(
            config.mha_width,
            3,
            kernel_init=nnx.initializers.truncated_normal(1e-3),
            bias_init=nnx.initializers.truncated_normal(1e-3),
            rngs=rngs,
        )

    @nnx.jit
    def __call__(self, positions: jax.Array, normals: jax.Array) -> jax.Array:
        """
        Args:
            positions, normals: [batch, k, 3] representing a neighborhood of size k; the first point (index 0) is the center

        Returns:
            coefficients: [batch, 6] (a00, a01, a10, a11, a02, a20)
        """
        n_devices, batch_size, k, d = positions.shape

        normals = self.normals_mask*normals

        # input_features: [batch, k, embed_dim]
        # scale: [batch, ]
        input_features, scale = self.input_encoder(positions, normals)
        x = input_features

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)  # [batch, k, embed_dim]

        # Extract center point
        x = x[:, :, 0, :]  # [device, batch, embed_dim]

        # Predict form coefficients
        coeffs = self.mlp(x)  # [device, batch, 10]
        pred_normals = self.normal_head(x)

        # Scale back to original space
        coeffs = jnp.stack(
            [
                coeffs[:, :, 0] * scale,  # a00
                coeffs[:, :, 1],  # a01
                coeffs[:, :, 2],  # a10
                coeffs[:, :, 3] / scale,  # a11
                coeffs[:, :, 4] / scale,  # a02
                coeffs[:, :, 5] / scale,  # a20
            ],
            axis=-1,
        )

        return coeffs, pred_normals

    def precompute_coefficients(self, points, normals, k_neighbors, outliers=np.array([])):
        self.eval()
        # Generate neighborhoods
        indices = get_neighbors(points, k_neighbors, outliers)  # (|P|, k)

        # Run forward evaluation.
        predicted_coefficients = self(points[indices], normals[indices])  # (|P|, 7)

        return predicted_coefficients

    def precompute_coefficients_in_chunks(
        self,
        points,
        normals,
        k_neighbors,
        chunk_size=50000,
        outliers=np.array([]),
        use_linear_least_squares: bool = False
    ):
        """
        Process in chunks to avoid GPU memory issues
        """
        self.eval()

        n_points = points.shape[0]
        print(f'Processing {n_points} points in chunks of {chunk_size}...')

        # Generate patches
        t0 = time.time()
        indices = get_neighbors(points, k_neighbors, outliers)  # (|P|, k)
        t1 = time.time()
        print(f'  get_neighbors: {t1 - t0:.2f}s')

        # Allocate output array
        all_coefficients = []

        # Process in chunks
        n_chunks = (n_points + chunk_size - 1) // chunk_size
        t0 = time.time()

        if use_linear_least_squares:
            jit_least_squares = jax.jit(least_squares_coefficients)

        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, n_points)

            # Extract chunk
            chunk_indices = indices[start_idx:end_idx]  # (chunk_size, k)
            chunk_points = points[chunk_indices]  # (chunk_size, k, 3)
            chunk_normals = normals[chunk_indices]  # (chunk_size, k, 3)

            if use_linear_least_squares:
                chunk_coeffs = jit_least_squares(chunk_points, chunk_normals)

            else:
                # Forward pass for this chunk
                chunk_coeffs = self(chunk_points, chunk_normals)

            # Wait for GPU to finish and transfer to CPU
            chunk_coeffs_cpu = np.array(chunk_coeffs.block_until_ready())
            all_coefficients.append(chunk_coeffs_cpu)

            # Clear JAX cache for this chunk
            del chunk_coeffs

            if (chunk_idx + 1) % 10 == 0:
                print(f'    {chunk_idx + 1}/{n_chunks} chunks processed')

        t1 = time.time()
        print(f'  Coefficient prediction (chunked): {t1 - t0:.2f}s')

        # Concatenate all chunks
        predicted_coefficients = np.concatenate(all_coefficients, axis=0)

        return predicted_coefficients

    def restore_from_checkpoint(self, path: str):
        """Restore model state from orbax checkpoint

        Args:
            path (str): Absolute path to the intended checkpoint
        """
        graphdef, abstract_state = nnx.split(self)
        state_restored = ocp.load(path, abstract_state)
        state_restored["normals_mask"] = self.normals_mask
        return nnx.merge(graphdef, state_restored)

    def save_to_checkpoint(self, path: str):
        """Save model state to orbax checkpoint

        Args:
            path (str): Absolute path to the intended checkpoint
        """
        _, state = nnx.split(self)
        ocp.save(path, state)
