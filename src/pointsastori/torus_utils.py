import gc
import numpy as np

import jax
import jax.numpy as jnp
from jax import jit

from typing import Tuple, List


NAN_EPSILON = 1e-10

# ========================================================================
# HELPERS
# ========================================================================


@jit
def orthonormal_basis_with_rotation(n: jnp.ndarray, rotation: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute an orthonormal basis (s, t) perpendicular to normal vector n, with a specified rotation of the axes.

    Args:
        n: (..., 3) array of normal vectors (will be normalized)
        rotation: scalar rotation angle about the normal

    Returns:
        s_hat: (..., 3) first basis vector
        t_hat: (..., 3) second basis vector
    """
    # Normalize the normal vector
    n_norm = jnp.linalg.norm(n, axis=-1, keepdims=True)
    n_hat = n / jnp.maximum(n_norm, NAN_EPSILON)

    # Choose initial vector u based on which component of n is smallest
    # If |n.x| > 0.9, use (0,1,0), otherwise use (1,0,0)
    abs_n_x = jnp.abs(n_hat[..., 0:1])
    u = jnp.where(
        abs_n_x > 0.9,
        jnp.concatenate([jnp.zeros_like(abs_n_x), jnp.ones_like(abs_n_x), jnp.zeros_like(abs_n_x)], axis=-1),
        jnp.concatenate([jnp.ones_like(abs_n_x), jnp.zeros_like(abs_n_x), jnp.zeros_like(abs_n_x)], axis=-1),
    )

    # Apply rotation about n_hat using Rodrigues' formula
    # R = I + sin(θ) * K + (1 - cos(θ)) * K^2
    # where K is the skew-symmetric matrix for n_hat
    cos_rot = jnp.cos(rotation)
    sin_rot = jnp.sin(rotation)

    # Compute u_rotated = cos(θ)*u + sin(θ)*(n × u) + (1-cos(θ))*(n·u)*n
    n_cross_u = jnp.cross(n_hat, u)
    n_dot_u = jnp.sum(n_hat * u, axis=-1, keepdims=True)
    u_rotated = cos_rot * u + sin_rot * n_cross_u + (1.0 - cos_rot) * n_dot_u * n_hat

    # Compute s = n × u (perpendicular to both)
    s = jnp.cross(n_hat, u_rotated)
    s_norm = jnp.linalg.norm(s, axis=-1, keepdims=True)
    s_hat = s / jnp.maximum(s_norm, NAN_EPSILON)

    # Compute t = n × s (completes orthonormal basis)
    t_hat = jnp.cross(n_hat, s_hat)

    return s_hat, t_hat


# ========================================================================
# (AUTO-DIFFERENTIABLE) DISTANCE FUNCTIONS
# ========================================================================


@jit
def cartesian_to_rotation_jax(u: jnp.ndarray) -> jnp.ndarray:
    """
    Convert 3D unit vector to spherical coordinates (theta, phi).

    Args:
        u: (..., 3) array of 3D vectors

    Returns:
        axes: (..., 2) array of (theta, phi) in radians
            theta: azimuthal angle in [0, 2π]
            phi: polar angle in [0, π]
    """
    # Normalize input
    u_norm = jnp.linalg.norm(u, axis=-1, keepdims=True)
    u_hat = u / jnp.maximum(u_norm, NAN_EPSILON)

    x = u_hat[..., 0]
    y = u_hat[..., 1]
    z = u_hat[..., 2]

    phi = jnp.arccos(jnp.clip(z, -1.0, 1.0))
    safe_x = jnp.sign(x) * jnp.maximum(jnp.abs(x), NAN_EPSILON)
    theta = jnp.arctan2(y, safe_x)
    return jnp.stack([theta, phi], axis=-1)


@jit
def rotation_to_cartesian_jax(axes: jnp.ndarray) -> jnp.ndarray:
    """
    Convert spherical coordinates (theta, phi) to 3D unit vector.

    Args:
        axes: (..., 2) array of (theta, phi) in radians

    Returns:
        u: (..., 3) array of 3D unit vectors
    """
    theta = axes[..., 0]
    phi = axes[..., 1]

    # Spherical to Cartesian conversion
    sin_phi = jnp.sin(phi)
    cos_phi = jnp.cos(phi)
    sin_theta = jnp.sin(theta)
    cos_theta = jnp.cos(theta)

    x = sin_phi * cos_theta
    y = sin_phi * sin_theta
    z = cos_phi

    return jnp.stack([x, y, z], axis=-1)


def _compute_weights_from_distances(
        lambda_coefficient: float,
        n_tori_to_blend: int,
        rVec: jnp.ndarray,
        mask: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes the blending weights and the respective gradients

    :param lambda_coefficient: Positive coefficient - lower = smoother but less eikonal blending
    :param rVec: Differences between query points and point cloud
    :param mask: mask out invalid point cloud points
    """
    # compute distances and normalized direction vectors
    # (device, batch, query, point, 1)
    distances = jnp.linalg.norm(rVec, axis=-1, keepdims=True)
    # (device, batch, query, point, 3)
    rHat = rVec / jnp.maximum(NAN_EPSILON, distances)

    m = mask[:, jnp.newaxis, :, jnp.newaxis]  # (n_devices, 1, max_points, 1)

    # top_k on negated distances: invalid points → -inf so they're never selected.
    neg_distances = jnp.where(m, -distances, -jnp.inf)

    # get top 64 closest distances
    # (device, batch, n_queries, n_tori, 1)
    neg_knn, indices = jax.lax.top_k(neg_distances, n_tori_to_blend, axis=-2)
    # positive, ascending order (nearest first)
    knn_dists = -neg_knn

    # maximum distance of the closest 64 points
    # (device, batch, n_queries, 1)
    max_distances = knn_dists[..., -1, :]
    min_distances = knn_dists[..., 0, :]
    # masks all points which are not in the top 64
    # (device, batch, n_queries, max_points)
    closest_points_mask = (distances <= max_distances[..., jnp.newaxis]).astype(jnp.float32)
    # exponential coefficients decrease with the distance of the furthest point
    lambdas = lambda_coefficient/jnp.maximum(NAN_EPSILON, max_distances)

    shifted_distances = distances - min_distances[..., jnp.newaxis]
    weights = closest_points_mask*jnp.exp(-lambdas[..., jnp.newaxis]*shifted_distances)
    weights = jnp.where(jnp.isnan(weights), 1, weights)

    normalization = jnp.sum(weights, axis=2)

    return distances, rHat, weights, normalization



def _compute_weights_and_grads_from_distances(
        lambda_coefficient: float,
        n_tori_to_blend: int,
        rVec: jnp.ndarray,
        mask: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes the blending weights and the respective gradients

    :param lambda_coefficient: Positive coefficient - lower = smoother but less eikonal blending
    :param rVec: Differences between query points and point cloud
    :param mask: mask out invalid point cloud points
    """
    # compute distances and normalized direction vectors
    # (device, batch, query, point, 1)
    distances = jnp.linalg.norm(rVec, axis=-1, keepdims=True)
    # (device, batch, query, point, 3)
    rHat = rVec / jnp.maximum(NAN_EPSILON, distances)

    m = mask[:, jnp.newaxis, :, jnp.newaxis]  # (n_devices, 1, max_points, 1)

    # top_k on negated distances: invalid points → -inf so they're never selected.
    neg_distances = jnp.where(m, -distances, -jnp.inf)

    # get top 64 closest distances
    # (device, batch, n_queries, k_actual, 1)
    neg_knn, indices = jax.lax.top_k(neg_distances, n_tori_to_blend, axis=-2)
    # positive, ascending order (nearest first)
    knn_dists = -neg_knn

    # maximum distance of the closest 64 points
    # (device, batch, n_queries, 1)
    max_distances = knn_dists[..., -1, :]
    min_distances = knn_dists[..., 0, :]
    # masks all points which are not in the top 64
    # (device, batch, n_queries, max_points)
    closest_points_mask = (distances <= max_distances[..., jnp.newaxis]).astype(jnp.float32)
    # exponential coefficients decrease with the distance of the furthest point
    lambdas = lambda_coefficient/jnp.maximum(NAN_EPSILON, max_distances)

    # compute the gradient of lambdas
    min_dist_rhat = jnp.take_along_axis(rHat, indices[..., 0, jnp.newaxis], axis=-2)[..., 0, :]
    max_dist_rhat = jnp.take_along_axis(rHat, indices[..., -1, jnp.newaxis], axis=-2)[..., 0, :]
    grad_lambdas = -lambda_coefficient*max_dist_rhat/jnp.maximum(NAN_EPSILON, max_distances**2)

    shifted_distances = distances - min_distances[..., jnp.newaxis]
    weights = closest_points_mask*jnp.exp(-lambdas[..., jnp.newaxis]*shifted_distances)
    weights = jnp.where(jnp.isnan(weights), 1, weights)
    normalization = jnp.sum(weights, axis=2)

    # compute the gradients of the weights above
    grad_weights = weights*(
        -grad_lambdas[..., jnp.newaxis, :]*shifted_distances - lambdas[..., jnp.newaxis]*(rHat - min_dist_rhat[..., jnp.newaxis, :])
    )
    grad_normalization = jnp.sum(grad_weights, axis=2)

    return distances, rHat, weights, grad_weights, normalization, grad_normalization


def _compute_weights_and_grads_from_distances_training(
        lambda_coefficient: float,
        rVec: jnp.ndarray,
        mask: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes the blending weights and the respective gradients

    :param lambda_coefficient: Positive coefficient - lower = smoother but less eikonal blending
    :param rVec: Differences between query points and point cloud
    :param mask: mask out invalid point cloud points
    """
    # compute distances and normalized direction vectors
    # (device, batch, query, point, 1)
    distances = jnp.linalg.norm(rVec, axis=-1, keepdims=True)
    # (device, batch, query, point, 3)
    rHat = rVec / jnp.maximum(NAN_EPSILON, distances)

    m = mask[:, jnp.newaxis, :, jnp.newaxis]  # (n_devices, 1, max_points, 1)

    # top_k on negated distances: invalid points → -inf so they're never selected.
    neg_distances = jnp.where(m, -distances, -jnp.inf)

    # get top 64 closest distances
    # (device, batch, n_queries, k_actual, 1)
    neg_knn, indices = jax.lax.top_k(neg_distances, 64, axis=-2)
    # positive, ascending order (nearest first)
    knn_dists = -neg_knn

    # maximum distance of the closest 64 points
    # (device, batch, n_queries, 1)
    max_distances = knn_dists[..., -1, :]
    min_distances = knn_dists[..., 0, :]
    # masks all points which are not in the top 64
    # (device, batch, n_queries, max_points)
    # exponential coefficients decrease with the distance of the furthest point
    lambdas = lambda_coefficient/jnp.maximum(NAN_EPSILON, max_distances)

    # compute the gradient of lambdas
    min_dist_rhat = jnp.take_along_axis(rHat, indices[..., 0, jnp.newaxis], axis=-2)[..., 0, :]
    max_dist_rhat = jnp.take_along_axis(rHat, indices[..., -1, jnp.newaxis], axis=-2)[..., 0, :]
    grad_lambdas = -lambda_coefficient*max_dist_rhat/jnp.maximum(NAN_EPSILON, max_distances**2)

    shifted_distances = distances - min_distances[..., jnp.newaxis]
    weights = jnp.exp(-lambdas[..., jnp.newaxis]*shifted_distances)
    weights = jnp.where(jnp.isnan(weights), 1, weights)
    normalization = jnp.sum(weights, axis=2)

    # compute the gradients of the weights above
    grad_weights = weights*(
        -grad_lambdas[..., jnp.newaxis, :]*shifted_distances - lambdas[..., jnp.newaxis]*(rHat - min_dist_rhat[..., jnp.newaxis, :])
    )
    grad_normalization = jnp.sum(grad_weights, axis=2)

    return distances, rHat, weights, grad_weights, normalization, grad_normalization


@jit
def torus_precompute(
    points: jnp.ndarray,
    normals: jnp.ndarray,
    coeffs: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Convert points, normals, and coefficients to centers, axes, major radii, and minor radii.

    Args:
        points: (max_points, 3)
        normals: (max_points, 3)
        coeffs: (max_points, 6)

    Returns:
        centers: (max_points, 3)
        axes: (max_points, 2)
        major_radii: (max_points,)
        minor_radii: (max_points,)
    """

    max_points = points.shape[0]

    # Fit torus at a single point.
    @jit
    def solve_single(i):
        # Center point info
        p_i = points[i]
        n_i = normals[i]

        # Compute orthonormal bases
        s_hat, t_hat = orthonormal_basis_with_rotation(n_i, 0.0)

        # Extract polynomial coefficients
        a00 = coeffs[i, 0]
        a01 = coeffs[i, 1]
        a10 = coeffs[i, 2]
        a11 = coeffs[i, 3]
        a02 = coeffs[i, 4]
        a20 = coeffs[i, 5]

        # Compute principal curvatures from polynomial fit
        A = jnp.sqrt(1.0 + a01**2 + a10**2)
        # A = jnp.maximum(A, NAN_EPSILON)

        # Compute discriminant for eigenvector calculation
        v1 = a20 * a01**2 - a02 * a10**2 - a02 + a20
        v2 = a11 * (a10**2 + 1.0) - 2.0 * a01 * a10 * a20
        term = a02 * (a10**2 + 1.0) - a01 * a10 * a11 + a20 * (a01**2 + 1.0)
        discriminant = (1.0 + a01**2 + a10**2) * (a11**2 - 4.0 * a02 * a20) + term**2
        discriminant = jnp.sqrt(jnp.maximum(discriminant, NAN_EPSILON))  # sqrt not differentiable at 0

        ev_pos_0 = v1 + discriminant
        ev_pos_0 = jnp.sign(ev_pos_0) * jnp.maximum(jnp.abs(ev_pos_0), NAN_EPSILON)
        ev_pos = jnp.array([ev_pos_0, v2])

        ev_neg_1 = v2
        ev_neg_1 = jnp.sign(ev_neg_1) * jnp.maximum(jnp.abs(ev_neg_1), NAN_EPSILON)
        ev_neg = jnp.array([v1 - discriminant, ev_neg_1])

        # Even though normalization isn't necessary because we take a Rayleigh quotient, it helps numerically.
        ev_pos /= jnp.linalg.norm(ev_pos)
        ev_neg /= jnp.linalg.norm(ev_neg)
        ev_pos_x = ev_pos[0]
        ev_pos_y = ev_pos[1]
        ev_neg_x = ev_neg[0]
        ev_neg_y = ev_neg[1]

        # Convert to 3D eigenvectors
        dQstards = s_hat + a10 * n_i  # (3, )
        dQstardt = t_hat + a01 * n_i  # (3, )

        v_pos = ev_pos_x * dQstards + ev_pos_y * dQstardt
        v_neg = ev_neg_x * dQstards + ev_neg_y * dQstardt

        # Compute normal at fitted point
        normal = (n_i - a10 * s_hat - a01 * t_hat) / A

        # Compute curvatures using Rayleigh quotient
        I_11 = 1.0 + a10**2
        I_12 = a10 * a01
        I_22 = 1.0 + a01**2

        II_11 = 2.0 * a20 / A
        II_12 = a11 / A
        II_22 = 2.0 * a02 / A

        # Compute kappa = (ev^T @ II @ ev) / (ev^T @ I @ ev)
        # For positive eigenvector
        II_ev_pos_x = II_11 * ev_pos_x + II_12 * ev_pos_y
        II_ev_pos_y = II_12 * ev_pos_x + II_22 * ev_pos_y
        I_ev_pos_x = I_11 * ev_pos_x + I_12 * ev_pos_y
        I_ev_pos_y = I_12 * ev_pos_x + I_22 * ev_pos_y

        numer_pos = ev_pos_x * II_ev_pos_x + ev_pos_y * II_ev_pos_y
        denom_pos = ev_pos_x * I_ev_pos_x + ev_pos_y * I_ev_pos_y
        denom_pos = jnp.sign(denom_pos) * jnp.maximum(jnp.abs(denom_pos), NAN_EPSILON)
        kappa_pos = numer_pos / denom_pos
        # kappa_pos = jax.lax.cond(numer_pos == 0, lambda: NAN_EPSILON, lambda: numer_pos / denom_pos)

        # For negative eigenvector
        II_ev_neg_x = II_11 * ev_neg_x + II_12 * ev_neg_y
        II_ev_neg_y = II_12 * ev_neg_x + II_22 * ev_neg_y
        I_ev_neg_x = I_11 * ev_neg_x + I_12 * ev_neg_y
        I_ev_neg_y = I_12 * ev_neg_x + I_22 * ev_neg_y

        numer_neg = ev_neg_x * II_ev_neg_x + ev_neg_y * II_ev_neg_y
        denom_neg = ev_neg_x * I_ev_neg_x + ev_neg_y * I_ev_neg_y
        denom_neg = jnp.sign(denom_neg) * jnp.maximum(jnp.abs(denom_neg), NAN_EPSILON)
        kappa_neg = numer_neg / denom_neg
        # kappa_neg = jax.lax.cond(numer_neg == 0, lambda: NAN_EPSILON, lambda: numer_neg / denom_neg)

        # Identify min/max curvatures
        abs_kappa_pos = jnp.abs(kappa_pos)
        abs_kappa_neg = jnp.abs(kappa_neg)

        use_pos_as_min = abs_kappa_pos < abs_kappa_neg
        kappa_min = jnp.where(use_pos_as_min, kappa_pos, kappa_neg)
        kappa_max = jnp.where(use_pos_as_min, kappa_neg, kappa_pos)
        v_min = jnp.where(use_pos_as_min, v_pos, v_neg)

        abs_kappa_max = jnp.maximum(jnp.abs(kappa_max), NAN_EPSILON)
        abs_kappa_min = jnp.maximum(jnp.abs(kappa_min), NAN_EPSILON)

        # Compute torus parameters
        r = 1.0 / abs_kappa_max
        R = 1.0 / abs_kappa_min - jnp.sign(kappa_max * kappa_min) * r
        # s_R = jax.lax.cond(R >= 0, lambda: 1.0, lambda: -1.0)
        # major_radius = s_R * jnp.maximum(jnp.abs(R), NAN_EPSILON)

        # Sign convention from C++
        s = jnp.where(((kappa_max < 0) & (kappa_min < 0)) | ((kappa_max < 0) & (kappa_min > 0)), 1.0, -1.0)

        # Torus center
        center = p_i + a00 * n_i - (s / abs_kappa_min) * normal

        # Torus axis (u = normal × v_min, normalized)
        u = jnp.cross(normal, v_min)
        u_norm = jnp.linalg.norm(u)
        u = u / jnp.maximum(u_norm, NAN_EPSILON)

        # Convert to rotation representation
        axis = cartesian_to_rotation_jax(u)  # (2, )

        major_radius = R
        minor_radius = s * r

        return center, axis, major_radius, minor_radius

    # Compute torii for all indices (including invalid ones)
    centers, axes, major_radii, minor_radii = jax.vmap(lambda i: solve_single(i), in_axes=0)(jnp.arange(max_points))
    return centers, axes, major_radii, minor_radii


@jit
def torus_precompute_sharded(
    points: jnp.ndarray,     # (n_devices, max_points, 3)
    normals: jnp.ndarray,    # (n_devices, max_points, 3)
    coeffs: jnp.ndarray,     # (n_devices, max_points, 6)
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Sharded version of torus_precompute_masked.

    Adds a leading device axis to every input and vmaps the original
    per-shape function across it.
    """
    return jax.vmap(torus_precompute, in_axes=(0, 0, 0))(
        points, normals, coeffs
    )


@jit
def torus_signed_distance(q, center, axis, major_radius, minor_radius):
    """
    Compute the signed distance at q to a single (signed) torus.
    """
    axis3d = rotation_to_cartesian_jax(axis)

    # Distance from query to torus center
    r_vec = q - center

    # v = |r_vec × axis|
    cross_prod = jnp.cross(r_vec, axis3d)
    v = jnp.linalg.norm(cross_prod, axis=-1)

    # Distance components
    d1 = v - major_radius
    d2 = jnp.sum(r_vec * axis3d, axis=-1)

    # Combined distance to torus surface
    d = jnp.sqrt(d1**2 + d2**2)

    s = jnp.sign(minor_radius)  # (1, 1, max_points)
    g_z = s * (d - jnp.abs(minor_radius))  # (batch, n_queries, max_points)

    return g_z


@jit(static_argnums=(0, 1))
def torus_distance_masked(
    lambda_coefficient: float,
    n_tori_to_blend: int,
    mask: jnp.ndarray,
    queries: jnp.ndarray,
    points: jnp.ndarray,
    centers: jnp.ndarray,
    axes: jnp.ndarray,
    major_radii: jnp.ndarray,
    minor_radii: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Only blend torii at valid points (where mask is True).

    NOTE: This implementation calculates all distances from a query to the pointcloud,
    does a top_k (k=64), then masks all distances which are not in the top k. A more
    optimal implementation will first compute the k neighbors using a BVH and then
    proceed to use dense array operations on arrays of width only 64.

    Args:
        lambda_coefficient: float - higher = more eikonal but less continuous blending
        n_tori_to_blend: int - how many tori are blended to evaluate each point
        mask: (max_points,) - boolean mask indicating valid points
        queries: (batch_size, n_queries, 3) array of query points
        points: (max_points, 3) - may contain padding
        centers: (max_points, 3) - torii centers
        axes: (max_points, 2) - torii axes
        major_radii: (max_points,)
        minor_radii: (max_points,)

    Returns:
        distances: (batch_size, n_queries,) array of signed distances
        gradients: (batch_size, n_queries, 3) array of signed distance gradients
    """
    n_devices, batch_size, _ = queries.shape

    # --- Validity mask: keep the device axis ---
    valid_torus_mask = (
        mask
        & jnp.isfinite(centers).all(axis=-1)
        & jnp.isfinite(axes).all(axis=-1)
        & jnp.isfinite(major_radii)
        & jnp.isfinite(minor_radii)
    )  # (n_devices, max_points)

    axis3d = rotation_to_cartesian_jax(axes)  # (n_devices, max_points, 3)

    # --- Broadcasting: q and p_i are 5D with device axis first ---
    # (D, B, 1, 3)
    q = queries[:, :, jnp.newaxis]
    # (D, 1, P, 3)
    p_i = points[:, jnp.newaxis]

    # Compute query-to-point distances once and reuse for both shift and weight computation.
    # This avoids materializing the (batch, n_queries, max_points) distance tensor twice.
    # (device, batch, max_points, 3)
    rVec = q - p_i
    _, _, weights, normalization = \
        _compute_weights_from_distances(lambda_coefficient, n_tori_to_blend, rVec, mask)

    # Torus parameters, broadcast to (D, 1, 1, P, ...)
    # (D, 1, P, 3)
    c_i = centers[:, jnp.newaxis]
    # (D, 1, P, 3)
    axis_i = axis3d[:, jnp.newaxis]
    # (D, 1, P)
    R_i = major_radii[:, jnp.newaxis]
    # (D, 1, P)
    r_i = minor_radii[:, jnp.newaxis]
    # (D, 1, P)
    mask_i = valid_torus_mask[:, jnp.newaxis, :]

    # (D, B, P, 3)
    r_vec = q - c_i
    # (D, B, P, 3)
    cross_prod = jnp.cross(r_vec, axis_i)
    # (D, B, P)
    v = jnp.linalg.norm(cross_prod, axis=-1)

    # (D, B, P)
    d1 = v - R_i
    # (D, B, P)
    d2 = jnp.sum(r_vec * axis_i, axis=-1)
    # (D, B, P)
    d  = jnp.sqrt(d1**2 + d2**2)

    # (D, 1, P)
    s = jnp.sign(r_i)
    # (D, B, P)
    g_z = s * (d - jnp.abs(r_i))
    # (D, B, P)
    g_z = jnp.where(mask_i, g_z, 0.0)

    # --- Torus gradient (same math, all arrays are 5D with device axis) ---
    v_safe = jnp.maximum(v, NAN_EPSILON)

    g = jnp.sum(weights[..., 0] * g_z, axis=-1)  # (batch, n_queries)
    normalization_safe = jnp.maximum(normalization, NAN_EPSILON)
    dist = g / normalization_safe[..., 0]

    return dist


def torus_distance_masked_chunked(
    lambda_coefficient: float,
    n_tori_to_blend: int,
    mask: jnp.ndarray,
    queries: np.ndarray,
    points: jnp.ndarray,
    centers: jnp.ndarray,
    axes: jnp.ndarray,
    major_radii: jnp.ndarray,
    minor_radii: jnp.ndarray,
    n_chunks: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert queries.shape[0]%n_chunks == 0
    chunk_size = queries.shape[0]//n_chunks
    result = []

    for i in range(n_chunks):
        these_queries = jnp.asarray(queries[np.newaxis, chunk_size*i : chunk_size*(i + 1)])
        dist = torus_distance_masked(
            lambda_coefficient,
            n_tori_to_blend,
            mask,
            these_queries,
            points,
            centers,
            axes,
            major_radii,
            minor_radii
        )
        result.append(np.asarray(dist.block_until_ready())[0])

    result = np.concatenate(result, axis=0)

    return result


@jit(static_argnums=(0, 1))
def torus_distance_gradient_masked(
    lambda_coefficient: float,
    n_tori_to_blend: int,
    mask: jnp.ndarray,
    queries: jnp.ndarray,
    points: jnp.ndarray,
    centers: jnp.ndarray,
    axes: jnp.ndarray,
    major_radii: jnp.ndarray,
    minor_radii: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Only blend torii at valid points (where mask is True).

    NOTE: This implementation calculates all distances from a query to the pointcloud,
    does a top_k (k=64), then masks all distances which are not in the top k. A more
    optimal implementation will first compute the k neighbors using a BVH and then
    proceed to use dense array operations on arrays of width only 64.

    Args:
        lambda_coefficient: float - Scaling factor for computing lambda in the blending coefficients
        n_tori_to_blend: int - Number of tori to blend for a single query point
        mask: (max_points,) - boolean mask indicating valid points
        queries: (batch_size, n_queries, 3) array of query points
        points: (max_points, 3) - may contain padding
        centers: (max_points, 3) - torii centers
        axes: (max_points, 2) - torii axes
        major_radii: (max_points,)
        minor_radii: (max_points,)

    Returns:
        distances: (batch_size, n_queries,) array of signed distances
        gradients: (batch_size, n_queries, 3) array of signed distance gradients
    """
    n_devices, batch_size, _ = queries.shape

    # --- Validity mask: keep the device axis ---
    valid_torus_mask = (
        mask
        & jnp.isfinite(centers).all(axis=-1)
        & jnp.isfinite(axes).all(axis=-1)
        & jnp.isfinite(major_radii)
        & jnp.isfinite(minor_radii)
    )  # (n_devices, max_points)

    axis3d = rotation_to_cartesian_jax(axes)  # (n_devices, max_points, 3)

    # --- Broadcasting: q and p_i are 5D with device axis first ---
    # (D, B, 1, 3)
    q = queries[:, :, jnp.newaxis]
    # (D, 1, P, 3)
    p_i = points[:, jnp.newaxis]

    # Compute query-to-point distances once and reuse for both shift and weight computation.
    # This avoids materializing the (batch, n_queries, max_points) distance tensor twice.
    # (device, batch, max_points, 3)
    rVec = q - p_i
    _, _, weights, grad_weights, normalization, grad_normalization = \
        _compute_weights_and_grads_from_distances(lambda_coefficient, n_tori_to_blend, rVec, mask)

    # Torus parameters, broadcast to (D, 1, 1, P, ...)
    # (D, 1, P, 3)
    c_i = centers[:, jnp.newaxis]
    # (D, 1, P, 3)
    axis_i = axis3d[:, jnp.newaxis]
    # (D, 1, P)
    R_i = major_radii[:, jnp.newaxis]
    # (D, 1, P)
    r_i = minor_radii[:, jnp.newaxis]
    # (D, 1, P)
    mask_i = valid_torus_mask[:, jnp.newaxis, :]

    # (D, B, P, 3)
    r_vec = q - c_i
    # (D, B, P, 3)
    cross_prod = jnp.cross(r_vec, axis_i)
    # (D, B, P)
    v = jnp.linalg.norm(cross_prod, axis=-1)

    # (D, B, P)
    d1 = v - R_i
    # (D, B, P)
    d2 = jnp.sum(r_vec * axis_i, axis=-1)
    # (D, B, P)
    d  = jnp.sqrt(d1**2 + d2**2)

    # (D, 1, P)
    s = jnp.sign(r_i)
    # (D, B, P)
    g_z = s * (d - jnp.abs(r_i))
    # (D, B, P)
    g_z = jnp.where(mask_i, g_z, 0.0)

    # --- Torus gradient (same math, all arrays are 5D with device axis) ---
    v_safe = jnp.maximum(v, NAN_EPSILON)

    G_11 = (
        axis_i[..., 0] * axis_i[..., 1] * (c_i[..., 1] - q[..., 1])
        + axis_i[..., 0] * axis_i[..., 2] * (c_i[..., 2] - q[..., 2])
        - (axis_i[..., 1]**2 + axis_i[..., 2]**2) * (c_i[..., 0] - q[..., 0])
    ) / v_safe
    G_12 = (
        axis_i[..., 0] * axis_i[..., 1] * (c_i[..., 0] - q[..., 0])
        + axis_i[..., 1] * axis_i[..., 2] * (c_i[..., 2] - q[..., 2])
        - (axis_i[..., 0] ** 2 + axis_i[..., 2] ** 2) * (c_i[..., 1] - q[..., 1])
    ) / v_safe
    G_13 = (
        axis_i[..., 0] * axis_i[..., 2] * (c_i[..., 0] - q[..., 0])
        + axis_i[..., 1] * axis_i[..., 2] * (c_i[..., 1] - q[..., 1])
        - (axis_i[..., 0] ** 2 + axis_i[..., 1] ** 2) * (c_i[..., 2] - q[..., 2])
    ) / v_safe

    G_21 = axis_i[..., 0]
    G_22 = axis_i[..., 1]
    G_23 = axis_i[..., 2]

    d_safe = jnp.maximum(d, NAN_EPSILON)
    w_x = d1 / d_safe
    w_y = d2 / d_safe

    grad_x = s * (w_x * G_11 + w_y * G_21)
    grad_y = s * (w_x * G_12 + w_y * G_22)
    grad_z = s * (w_x * G_13 + w_y * G_23)

    grad_x = jnp.where(mask_i, grad_x, 0.0)
    grad_y = jnp.where(mask_i, grad_y, 0.0)
    grad_z = jnp.where(mask_i, grad_z, 0.0)
    # (D, B, Q, P, 3)
    grad_g = jnp.stack([grad_x, grad_y, grad_z], axis=-1)

    g = jnp.sum(weights[..., 0] * g_z, axis=-1)  # (batch, n_queries)
    normalization_safe = jnp.maximum(normalization, NAN_EPSILON)
    dist = g / normalization_safe[..., 0]

    normalized_term1 = jnp.sum(grad_weights*g_z[..., jnp.newaxis], axis=-2)/normalization_safe

    normalized_term2 = jnp.sum(weights*grad_g, axis=-2)/normalization_safe

    normalized_term3 = -dist[..., jnp.newaxis]*grad_normalization/normalization_safe

    grad = normalized_term1 + normalized_term2 + normalized_term3

    return dist, grad


@jit(static_argnums=(0,))
def torus_distance_gradient_masked_training(
    lambda_coefficient: float,
    mask: jnp.ndarray,
    queries: jnp.ndarray,
    points: jnp.ndarray,
    centers: jnp.ndarray,
    axes: jnp.ndarray,
    major_radii: jnp.ndarray,
    minor_radii: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Only blend torii at valid points (where mask is True).

    NOTE: This implementation calculates all distances from a query to the pointcloud,
    does a top_k (k=64), then masks all distances which are not in the top k. A more
    optimal implementation will first compute the k neighbors using a BVH and then
    proceed to use dense array operations on arrays of width only 64.

    Args:
        lambda_coefficient: float - Scaling factor for computing lambda in the blending coefficients
        n_tori_to_blend: int - Number of tori to blend for a single query point
        mask: (max_points,) - boolean mask indicating valid points
        queries: (batch_size, n_queries, 3) array of query points
        points: (max_points, 3) - may contain padding
        centers: (max_points, 3) - torii centers
        axes: (max_points, 2) - torii axes
        major_radii: (max_points,)
        minor_radii: (max_points,)

    Returns:
        distances: (batch_size, n_queries,) array of signed distances
        gradients: (batch_size, n_queries, 3) array of signed distance gradients
    """
    n_devices, batch_size, _ = queries.shape

    # --- Validity mask: keep the device axis ---
    valid_torus_mask = (
        mask
        & jnp.isfinite(centers).all(axis=-1)
        & jnp.isfinite(axes).all(axis=-1)
        & jnp.isfinite(major_radii)
        & jnp.isfinite(minor_radii)
    )  # (n_devices, max_points)

    axis3d = rotation_to_cartesian_jax(axes)  # (n_devices, max_points, 3)

    # --- Broadcasting: q and p_i are 5D with device axis first ---
    # (D, B, 1, 3)
    q = queries[:, :, jnp.newaxis]
    # (D, 1, P, 3)
    p_i = points[:, jnp.newaxis]

    # Compute query-to-point distances once and reuse for both shift and weight computation.
    # This avoids materializing the (batch, n_queries, max_points) distance tensor twice.
    # (device, batch, max_points, 3)
    rVec = q - p_i
    _, _, weights, grad_weights, normalization, grad_normalization = \
        _compute_weights_and_grads_from_distances_training(lambda_coefficient, rVec, mask)

    # Torus parameters, broadcast to (D, 1, 1, P, ...)
    # (D, 1, P, 3)
    c_i = centers[:, jnp.newaxis]
    # (D, 1, P, 3)
    axis_i = axis3d[:, jnp.newaxis]
    # (D, 1, P)
    R_i = major_radii[:, jnp.newaxis]
    # (D, 1, P)
    r_i = minor_radii[:, jnp.newaxis]
    # (D, 1, P)
    mask_i = valid_torus_mask[:, jnp.newaxis, :]

    # (D, B, P, 3)
    r_vec = q - c_i
    # (D, B, P, 3)
    cross_prod = jnp.cross(r_vec, axis_i)
    # (D, B, P)
    v = jnp.linalg.norm(cross_prod, axis=-1)

    # (D, B, P)
    d1 = v - R_i
    # (D, B, P)
    d2 = jnp.sum(r_vec * axis_i, axis=-1)
    # (D, B, P)
    d  = jnp.sqrt(d1**2 + d2**2)

    # (D, 1, P)
    s = jnp.sign(r_i)
    # (D, B, P)
    g_z = s * (d - jnp.abs(r_i))
    # (D, B, P)
    g_z = jnp.where(mask_i, g_z, 0.0)

    # --- Torus gradient (same math, all arrays are 5D with device axis) ---
    v_safe = jnp.maximum(v, NAN_EPSILON)

    G_11 = (
        axis_i[..., 0] * axis_i[..., 1] * (c_i[..., 1] - q[..., 1])
        + axis_i[..., 0] * axis_i[..., 2] * (c_i[..., 2] - q[..., 2])
        - (axis_i[..., 1]**2 + axis_i[..., 2]**2) * (c_i[..., 0] - q[..., 0])
    ) / v_safe
    G_12 = (
        axis_i[..., 0] * axis_i[..., 1] * (c_i[..., 0] - q[..., 0])
        + axis_i[..., 1] * axis_i[..., 2] * (c_i[..., 2] - q[..., 2])
        - (axis_i[..., 0] ** 2 + axis_i[..., 2] ** 2) * (c_i[..., 1] - q[..., 1])
    ) / v_safe
    G_13 = (
        axis_i[..., 0] * axis_i[..., 2] * (c_i[..., 0] - q[..., 0])
        + axis_i[..., 1] * axis_i[..., 2] * (c_i[..., 1] - q[..., 1])
        - (axis_i[..., 0] ** 2 + axis_i[..., 1] ** 2) * (c_i[..., 2] - q[..., 2])
    ) / v_safe

    G_21 = axis_i[..., 0]
    G_22 = axis_i[..., 1]
    G_23 = axis_i[..., 2]

    d_safe = jnp.maximum(d, NAN_EPSILON)
    w_x = d1 / d_safe
    w_y = d2 / d_safe

    grad_x = s * (w_x * G_11 + w_y * G_21)
    grad_y = s * (w_x * G_12 + w_y * G_22)
    grad_z = s * (w_x * G_13 + w_y * G_23)

    grad_x = jnp.where(mask_i, grad_x, 0.0)
    grad_y = jnp.where(mask_i, grad_y, 0.0)
    grad_z = jnp.where(mask_i, grad_z, 0.0)
    # (D, B, Q, P, 3)
    grad_g = jnp.stack([grad_x, grad_y, grad_z], axis=-1)

    g = jnp.sum(weights[..., 0] * g_z, axis=-1)  # (batch, n_queries)
    normalization_safe = jnp.maximum(normalization, NAN_EPSILON)
    dist = g / normalization_safe[..., 0]

    normalized_term1 = jnp.sum(grad_weights*g_z[..., jnp.newaxis], axis=-2)/normalization_safe

    normalized_term2 = jnp.sum(weights*grad_g, axis=-2)/normalization_safe

    normalized_term3 = -dist[..., jnp.newaxis]*grad_normalization/normalization_safe

    grad = normalized_term1 + normalized_term2 + normalized_term3

    return dist, grad


def torus_distance_gradient_masked_chunked(
    lambda_coefficient: float,
    n_tori_to_blend: int,
    mask: jnp.ndarray,
    queries: np.ndarray,
    points: jnp.ndarray,
    centers: jnp.ndarray,
    axes: jnp.ndarray,
    major_radii: jnp.ndarray,
    minor_radii: jnp.ndarray,
    n_chunks: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert queries.shape[0]%n_chunks == 0
    chunk_size = queries.shape[0]//n_chunks
    result_dist = []
    result_grads = []

    for i in range(n_chunks):
        these_queries = jnp.asarray(queries[np.newaxis, chunk_size*i : chunk_size*(i + 1)])
        dist, grads = torus_distance_gradient_masked(
            lambda_coefficient,
            n_tori_to_blend,
            mask,
            these_queries,
            points,
            centers,
            axes,
            major_radii,
            minor_radii
        )
        result_dist.append(np.asarray(dist.block_until_ready())[0])
        result_grads.append(np.asarray(grads.block_until_ready())[0])

    result_dist = np.concatenate(result_dist, axis=0)
    result_grads = np.concatenate(result_grads, axis=0)

    return result_dist, result_grads


@jit
def torus_distance_to_neighborhoods(
    queries: jnp.ndarray,
    centers: jnp.ndarray,
    axes: jnp.ndarray,
    major_radii: jnp.ndarray,
    minor_radii: jnp.ndarray,
) -> jnp.ndarray:
    """Compute the distances between neighborhoods and their assigned tori

    Used for computing residuals of the torus fit
    """
    n_devices, n_neighborhood_per_device, neighborhood_size, _ = queries.shape
    n_devices, n_neighborhood_per_device, _ = centers.shape

    # (n_devices, n_neigh, 3)
    axis3d = rotation_to_cartesian_jax(axes)

    # (D, B, 1, 3)
    c_i = centers[:, :, jnp.newaxis]
    # (D, B, 1, 3)
    axis_i = axis3d[:, :, jnp.newaxis]
    # (D, B, 1, 3)
    R_i = major_radii[:, :, jnp.newaxis]
    # (D, B, 1, 3)
    r_i = minor_radii[:, :, jnp.newaxis]

    # (D, B, K, 3)
    r_vec = queries - c_i
    # (D, B, K, 3)
    cross_prod = jnp.cross(r_vec, axis_i)
    # (D, B, K)
    v = jnp.linalg.norm(cross_prod, axis=-1)

    # (D, B, K)
    d1 = v - R_i
    # (D, B, K)
    d2 = jnp.sum(r_vec * axis_i, axis=-1)
    # (D, B, K)
    d  = jnp.sqrt(d1**2 + d2**2)

    # (D, 1, K)
    s = jnp.sign(r_i)
    # (D, B, K)
    g_z = s * (d - jnp.abs(r_i))

    return g_z


# ========================================================================
# EXPORT FOR VISUALIZATION
# ========================================================================


def generate_torus_mesh(center: np.ndarray, axis: np.ndarray, major_radius: float, minor_radius: float):
    """
    Generate quad mesh for a single torus.

    Args:
        center: (3,) center position
        axis: (2,) axis in spherical coordinates (theta, phi)
        major_radius: major radius R
        minor_radius: minor radius r (can be negative)

    Returns:
        vertices: (major_res * minor_res, 3)
        faces: (major_res * minor_res, 4) quad indices
    """
    # Handle degenerate cases
    if np.abs(minor_radius) < 1e-10 or np.abs(major_radius) < 1e-10:
        # Degenerate torus - return empty mesh
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int32)

    # major_res: number of segments around major circle
    # minor_res: number of segments around minor circle
    max_spacing = 0.1
    min_res = 16  # for small point clouds (a few thousand points), use 16
    max_res = 128
    major_res = min(max(int(major_radius / max_spacing), min_res), max_res)
    minor_res = min(max(int(minor_radius / max_spacing), min_res), max_res)

    # Get torus axis as 3D vector
    axis_3d = rotation_to_cartesian_jax(axis)

    # Create two orthogonal vectors perpendicular to axis
    v1, v2 = orthonormal_basis_with_rotation(axis_3d, 0.0)

    # Generate vertices
    vertices = []

    for i in range(major_res):
        # Angle around major circle
        theta = 2 * np.pi * i / major_res

        # Point on major circle
        major_circle_point = center + major_radius * (np.cos(theta) * v1 + np.sin(theta) * v2)

        # Normal direction at this point on major circle (pointing away from center)
        major_normal = np.cos(theta) * v1 + np.sin(theta) * v2

        # Create local frame for minor circle
        # tangent to major circle
        major_tangent = -np.sin(theta) * v1 + np.cos(theta) * v2

        for j in range(minor_res):
            # Angle around minor circle
            phi = 2 * np.pi * j / minor_res

            # Offset from major circle
            # Note: minor_radius can be negative (changes which side of major circle)
            offset = minor_radius * (np.cos(phi) * major_normal + np.sin(phi) * axis_3d)

            vertex = major_circle_point + offset
            vertices.append(vertex)

    vertices = np.array(vertices)

    # Generate quad faces
    faces = []

    for i in range(major_res):
        for j in range(minor_res):
            v0 = i * minor_res + j
            v1 = ((i + 1) % major_res) * minor_res + j
            v2 = ((i + 1) % major_res) * minor_res + (j + 1) % minor_res
            v3 = i * minor_res + (j + 1) % minor_res

            faces.append([v1, v2, v3, v0])

    faces = np.array(faces, dtype=np.int32)

    return vertices, faces


def generate_torus_trimesh(
    center: np.ndarray,
    axis: np.ndarray,
    major_radius: float,
    minor_radius: float,
    major_res: int,
    minor_res: int
):
    """
    Generate tri mesh for a single torus.

    Args:
        center: (3,) center position
        axis: (2,) axis in spherical coordinates (theta, phi)
        major_radius: major radius R
        minor_radius: minor radius r (can be negative)

    Returns:
        vertices: (major_res * minor_res, 3)
        faces: (major_res * minor_res, 3) tri indices
    """

    # Get torus axis as 3D vector
    axis_3d = rotation_to_cartesian_jax(axis)

    # Create two orthogonal vectors perpendicular to axis
    v1, v2 = orthonormal_basis_with_rotation(axis_3d, 0.0)

    # Generate vertices
    vertices = []
    normals = []

    for i in range(major_res):
        # Angle around major circle
        theta = 2 * np.pi * i / major_res

        # Point on major circle
        major_circle_point = center + major_radius * (np.cos(theta) * v1 + np.sin(theta) * v2)

        # Normal direction at this point on major circle (pointing away from center)
        major_normal = np.cos(theta) * v1 + np.sin(theta) * v2

        # Create local frame for minor circle
        # tangent to major circle
        major_tangent = -np.sin(theta) * v1 + np.cos(theta) * v2

        for j in range(minor_res):
            # Angle around minor circle
            phi = 2 * np.pi * j / minor_res

            # Offset from major circle
            # Note: minor_radius can be negative (changes which side of major circle)
            offset = minor_radius * (np.cos(phi) * major_normal + np.sin(phi) * axis_3d)

            vertex = major_circle_point + offset
            vertices.append(vertex)

            normal = offset/np.linalg.norm(offset)
            normals.append(normal)

    vertices = np.array(vertices)
    normals = np.array(normals)

    # Generate quad faces
    faces = []

    for i in range(major_res):
        for j in range(minor_res):
            v0 = i * minor_res + j
            v1 = ((i + 1) % major_res) * minor_res + j
            v2 = ((i + 1) % major_res) * minor_res + (j + 1) % minor_res
            v3 = i * minor_res + (j + 1) % minor_res

            faces.append([v1, v2, v3])
            faces.append([v3, v0, v1])

    faces = np.array(faces, dtype=np.int32)

    return vertices, faces, normals


def export_torus(center: np.ndarray, axis: np.ndarray, major_radius: float, minor_radius: float, save_filepath: str):
    """
    Export a single torus.

    Args:
        center: (3,)
        axis: (2,)
        major_radius: scalar
        minor_radius: scalar
    """
    vertices, faces = generate_torus_mesh(center, axis, major_radius, minor_radius)
    # export_OBJ(vertices, faces, filepath=save_filepath)
    export_PLY(vertices, faces, filepath=save_filepath, binary=True)


def hsv_to_rgb(h, s, v):
    """
    Convert HSV to RGB (matching the GLSL hsv2rgb function).

    Args:
        h, s, v: Hue [0,1], Saturation [0,1], Value [0,1]

    Returns:
        (r, g, b) tuple in [0, 1]
    """
    c = v * s
    x = c * (1 - abs((h * 6) % 2 - 1))
    m = v - c

    if h < 1 / 6:
        r, g, b = c, x, 0
    elif h < 2 / 6:
        r, g, b = x, c, 0
    elif h < 3 / 6:
        r, g, b = 0, c, x
    elif h < 4 / 6:
        r, g, b = 0, x, c
    elif h < 5 / 6:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x

    return (r + m, g + m, b + m)


def torus_color(i):
    """
    Compute the color of the i-th torus (matching shader logic).

    Args:
        i: Torus index

    Returns:
        (r, g, b) in [0, 255] as uint8
    """
    incr = (1.0 + np.sqrt(5.0)) / 20.0
    h = (i * incr) % 1.0
    s = 0.5
    v = 1.0

    r, g, b = hsv_to_rgb(h, s, v)
    return np.array([int(r * 255), int(g * 255), int(b * 255)], dtype=np.uint8)


def export_tori(centers: np.ndarray, axes: np.ndarray, major_radii: float, minor_radii: float, save_filepath: str):
    """
    Export a collection of torii in a single file.

    Args:
        center: (n_torii, 3)
        axis: (n_torii, 2)
        major_radius: (n_torii, )
        minor_radius: (n_torii, )
    """
    n_torii = len(centers)

    all_vertices = []
    all_faces = []
    all_colors = []
    vertex_offset = 0

    n_valid = 0

    for i in range(n_torii):
        # Check if torus is valid
        is_valid = (
            np.isfinite(centers[i]).all()
            and np.isfinite(axes[i]).all()
            and np.isfinite(major_radii[i])
            and np.isfinite(minor_radii[i])
            and np.abs(minor_radii[i]) > 1e-10
            and np.abs(major_radii[i]) > 1e-10
        )

        if not is_valid:
            continue

        # Generate mesh for this torus
        print(f'Generating torus mesh {i}...')
        vertices, faces = generate_torus_mesh(centers[i], axes[i], major_radii[i], minor_radii[i])

        if len(vertices) == 0:
            continue

        # Compute color for this torus (same color for all vertices of this torus)
        color = torus_color(i)
        vertex_colors = np.tile(color, (len(vertices), 1))

        # Add to combined mesh with offset
        all_vertices.append(vertices)
        all_faces.append(faces + vertex_offset)
        all_colors.append(vertex_colors)

        vertex_offset += len(vertices)
        n_valid += 1

    # Combine all meshes
    print('Combining all torus mehses...')
    if len(all_vertices) > 0:
        all_vertices = np.vstack(all_vertices)
        all_faces = np.vstack(all_faces)
        all_colors = np.vstack(all_colors)
        export_PLY_with_colors(all_vertices, all_faces, all_colors, save_filepath, binary=True)
        print(f'Exported {n_valid}/{n_torii} torii to {save_filepath}')
    else:
        print(f'Warning: No valid torii found, empty mesh exported to {save_filepath}')
        with open(save_filepath, 'w') as f:
            f.write('# Empty mesh (no valid torii)\n')


def _export_tori_single(
    centers: np.ndarray,
    axes: np.ndarray,
    major_radii: np.ndarray,
    minor_radii: np.ndarray,
    save_filepath: str,
    global_index_offset: int = 0,
    verbose: bool = True,
) -> int:
    """
    Export a collection of torii to a single file.

    Args:
        centers: (n_torii, 3)
        axes: (n_torii, 2)
        major_radii: (n_torii,)
        minor_radii: (n_torii,)
        save_filepath: output filepath
        global_index_offset: offset for global indexing (for consistent colors across chunks)
        verbose: print progress

    Returns:
        Number of valid torii exported
    """
    n_torii = len(centers)

    all_vertices = []
    all_faces = []
    all_colors = []
    vertex_offset = 0
    n_valid = 0

    for i in range(n_torii):
        # Check if torus is valid
        is_valid = (
            np.isfinite(centers[i]).all()
            and np.isfinite(axes[i]).all()
            and np.isfinite(major_radii[i])
            and np.isfinite(minor_radii[i])
            and np.abs(minor_radii[i]) > 1e-10
            and np.abs(major_radii[i]) > 1e-10
        )

        if not is_valid:
            continue

        # Generate mesh for this torus
        vertices, faces = generate_torus_mesh(centers[i], axes[i], major_radii[i], minor_radii[i])

        if len(vertices) == 0:
            continue

        # Compute color using global index for consistency across chunks
        global_index = global_index_offset + i
        color = torus_color(global_index)
        vertex_colors = np.tile(color, (len(vertices), 1))

        # Add to combined mesh with offset
        all_vertices.append(vertices)
        all_faces.append(faces + vertex_offset)
        all_colors.append(vertex_colors)

        vertex_offset += len(vertices)
        n_valid += 1

    # Combine and export
    if len(all_vertices) > 0:
        all_vertices = np.vstack(all_vertices)
        all_faces = np.vstack(all_faces)
        all_colors = np.vstack(all_colors)
        export_PLY_with_colors(all_vertices, all_faces, all_colors, save_filepath, binary=True)
        if verbose:
            print(f'Exported {n_valid}/{n_torii} torii to {save_filepath}')
    else:
        if verbose:
            print(f'Warning: No valid torii found, skipping {save_filepath}')

    return n_valid


def export_tori_chunked(
    centers: np.ndarray,
    axes: np.ndarray,
    major_radii: np.ndarray,
    minor_radii: np.ndarray,
    save_filepath: str,
    chunk_size: int = 1_000_000,
    verbose: bool = True,
) -> List[str]:
    """
    Export a collection of torii in chunks, with each chunk saved to a separate file.

    Args:
        centers: (n_torii, 3) torus centers
        axes: (n_torii, 2) torus axes in spherical coordinates
        major_radii: (n_torii,) torus major radii
        minor_radii: (n_torii,) torus minor radii
        save_filepath: base filepath for output (e.g., "output/torii.ply")
                       chunks will be saved as "output/torii_chunk0.ply", etc.
        chunk_size: number of torii per chunk (default 1M)
        verbose: print progress information

    Returns:
        List of output filepaths that were created
    """
    n_torii = len(centers)
    print(f'# torii: {n_torii}')

    # Parse base filepath
    if save_filepath.endswith('.ply'):
        base_path = save_filepath[:-4]
    else:
        base_path = save_filepath

    # # If small enough, export in one file
    # if n_torii <= chunk_size:
    #     output_files = []
    #     filepath = f"{base_path}.ply"
    #     n_valid = _export_tori_single(
    #         centers, axes, major_radii, minor_radii,
    #         filepath, global_index_offset=0, verbose=verbose
    #     )
    #     if n_valid > 0:
    #         output_files.append(filepath)
    #     return output_files

    # Process in chunks
    n_chunks = (n_torii + chunk_size - 1) // chunk_size

    if verbose:
        print(f'Exporting {n_torii:,} torii in {n_chunks} chunks of up to {chunk_size:,} each...')

    output_files = []
    total_valid = 0

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, n_torii)

        if verbose:
            progress = (chunk_idx + 1) / n_chunks * 100
            print(f'  Chunk {chunk_idx}/{n_chunks - 1} (torii {start:,}-{end - 1:,}, {progress:.1f}%)...')

        # Extract chunk data
        centers_chunk = centers[start:end]
        axes_chunk = axes[start:end]
        major_chunk = major_radii[start:end]
        minor_chunk = minor_radii[start:end]

        # Export chunk with global index offset for consistent coloring
        filepath = f'{base_path}_chunk{chunk_idx}.ply'
        n_valid = _export_tori_single(
            centers_chunk, axes_chunk, major_chunk, minor_chunk, filepath, global_index_offset=start, verbose=False
        )

        if n_valid > 0:
            output_files.append(filepath)
            total_valid += n_valid
            if verbose:
                print(f'    Exported {n_valid:,} valid torii to {filepath}')
        else:
            if verbose:
                print(f'    No valid torii in chunk {chunk_idx}, skipping file creation')

        # Free memory
        del centers_chunk, axes_chunk, major_chunk, minor_chunk
        gc.collect()

    if verbose:
        print(f'  Done. Exported {total_valid:,}/{n_torii:,} valid torii to {len(output_files)} files.')

    return output_files

