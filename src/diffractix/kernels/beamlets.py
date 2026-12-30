"""Pure ``xp`` numerical kernels for coherent Gaussian beamlets (Core Invariant C10).

Implements parabasal differential-ray propagation and coherent detector synthesis
under the ``exp(-i * omega * t)`` convention (Numerical Spec §4.5):

    u(r) = sum_j a_j * exp(i * k_vac * opl_j
                           + i * k_out * s_par_j
                           + 0.5j * k_out * s_perp_j^T @ conj(Q_inv_j) @ s_perp_j)

with distinct ``k_vac * opl_j`` and ``k_out * s_par_j``.
"""

from __future__ import annotations

from typing import Any

from diffractix.backend import xp


# ---------------------------------------------------------------------------
# Batched 2x2 linear algebra & transverse ray frames
# ---------------------------------------------------------------------------


def _as_array(value: Any) -> Any:
    return value if hasattr(value, "shape") else xp.asarray(value)


def _inv_2x2_batch(M: Any) -> Any:
    """Analytic inverse for a batch of 2x2 matrices of shape ``(N, 2, 2)``."""
    m00 = M[:, 0, 0]
    m01 = M[:, 0, 1]
    m10 = M[:, 1, 0]
    m11 = M[:, 1, 1]
    inv_det = 1.0 / (m00 * m11 - m01 * m10)
    row0 = xp.stack([m11 * inv_det, -m01 * inv_det], axis=-1)
    row1 = xp.stack([-m10 * inv_det, m00 * inv_det], axis=-1)
    return xp.stack([row0, row1], axis=-2)


def _log_det_2x2_schur_batch(W_conj: Any) -> Any:
    """Batched 2-pivot Schur-complement ``log(det(W*))`` for shape ``(N, 2, 2)``."""
    w00 = W_conj[:, 0, 0]
    w01 = W_conj[:, 0, 1]
    w10 = W_conj[:, 1, 0]
    w11 = W_conj[:, 1, 1]

    use_00 = xp.abs(w00) >= xp.abs(w11)
    m0 = xp.where(use_00, 1.0, 0.0)
    m1 = 1.0 - m0

    safe_w00 = m0 * w00 + m1
    safe_w11 = m1 * w11 + m0

    schur_00 = w11 - (w10 * w01) / safe_w00
    schur_11 = w00 - (w01 * w10) / safe_w11

    safe_schur_00 = m0 * schur_00 + m1
    safe_schur_11 = m1 * schur_11 + m0

    val_00 = xp.log(safe_w00) + xp.log(safe_schur_00)
    val_11 = xp.log(safe_w11) + xp.log(safe_schur_11)
    return m0 * val_00 + m1 * val_11


def _transverse_frame(directions: Any) -> tuple[Any, Any]:
    """Construct smooth orthonormal transverse basis ``(e1, e2)`` perpendicular to ``directions``."""
    dx = directions[:, 0]
    dy = directions[:, 1]
    dz = directions[:, 2]

    use_x = xp.abs(dx) < 0.9
    m_x = xp.where(use_x, 1.0, 0.0)
    m_y = 1.0 - m_x

    u1_x = xp.stack([1.0 - dx * dx, -dx * dy, -dx * dz], axis=-1)
    u1_y = xp.stack([-dy * dx, 1.0 - dy * dy, -dy * dz], axis=-1)
    u1 = m_x[:, None] * u1_x + m_y[:, None] * u1_y

    norm1_sq = xp.sum(u1 * u1, axis=-1, keepdims=True)
    norm1 = xp.sqrt(xp.where(norm1_sq > 1e-30, norm1_sq, 1.0))
    e1 = u1 / norm1

    e2 = xp.stack([
        dy * e1[:, 2] - dz * e1[:, 1],
        dz * e1[:, 0] - dx * e1[:, 2],
        dx * e1[:, 1] - dy * e1[:, 0],
    ], axis=-1)
    return e1, e2


def _evolve_q_and_amp(
    Q_inv: Any,
    amplitudes: Any,
    M: Any,
    fresnel_t: Any = 1.0,
) -> tuple[Any, Any]:
    """Evolve batched ``(Q_inv, amplitudes)`` through 4x4 ABCD matrix ``M`` (``(4, 4)`` or ``(N, 4, 4)``)."""
    if M.ndim == 2:
        n_b = Q_inv.shape[0]
        ones = xp.ones((n_b, 1, 1))
        A = ones * M[:2, :2][None, :, :]
        B = ones * M[:2, 2:][None, :, :]
        C = ones * M[2:, :2][None, :, :]
        D = ones * M[2:, 2:][None, :, :]
    else:
        A = M[:, :2, :2]
        B = M[:, :2, 2:]
        C = M[:, 2:, :2]
        D = M[:, 2:, 2:]

    W = A + xp.einsum("bij,bjk->bik", B, Q_inv)
    num = C + xp.einsum("bij,bjk->bik", D, Q_inv)
    Q_inv_1 = xp.einsum("bij,bjk->bik", num, _inv_2x2_batch(W))
    Q_inv_1 = 0.5 * (Q_inv_1 + xp.swapaxes(Q_inv_1, -1, -2))

    d_log_a = -0.5 * _log_det_2x2_schur_batch(xp.conj(W))
    amplitudes_1 = amplitudes * fresnel_t * xp.exp(d_log_a)
    return Q_inv_1, amplitudes_1


# ---------------------------------------------------------------------------
# Beamlet propagation kernels
# ---------------------------------------------------------------------------


def beamlets_propagate_step(
    origins: Any,
    directions: Any,
    Q_inv: Any,
    amplitudes: Any,
    opl: Any,
    abcd_4x4: Any,
    n_in: Any,
    n_out: Any,
    distance: Any,
    fresnel_t: Any = 1.0,
) -> tuple[Any, Any, Any, Any, Any]:
    """Advance a batch of beamlets through a local 4x4 ray-transfer Jacobian ``abcd_4x4``.

    Parameters
    ----------
    origins : array, shape ``(N, 3)``
    directions : array, shape ``(N, 3)``
    Q_inv : array, shape ``(N, 2, 2)``
    amplitudes : array, shape ``(N,)``
    opl : array, shape ``(N,)``
    abcd_4x4 : array, shape ``(4, 4)`` or ``(N, 4, 4)``
    n_in, n_out : scalar
        Incident and outgoing refractive indices.
    distance : scalar or array, shape ``(N,)``
        Geometric path length along each base ray.
    fresnel_t : scalar or array, shape ``(N,)``
        Complex Fresnel amplitude transmission factor.
    """
    _ = n_out
    dist_col = distance[:, None] if xp.ndim(distance) > 0 else distance
    origins_1 = origins + dist_col * directions
    opl_1 = opl + n_in * distance
    Q_inv_1, amplitudes_1 = _evolve_q_and_amp(Q_inv, amplitudes, abcd_4x4, fresnel_t=fresnel_t)
    return origins_1, directions, Q_inv_1, amplitudes_1, opl_1


def beamlets_free_space(
    origins: Any,
    directions: Any,
    Q_inv: Any,
    amplitudes: Any,
    opl: Any,
    d: Any,
    n: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Propagate beamlets in a homogeneous medium ``n`` to the plane ``z = d`` (shifted to ``z' = 0``)."""
    dz = directions[:, 2]
    dz_nz = xp.abs(dz) > 1e-12
    dz_safe = xp.where(dz_nz, dz, 1.0)
    t = xp.where(dz_nz, (d - origins[:, 2]) / dz_safe, 0.0)
    x_1 = origins[:, 0] + t * directions[:, 0]
    y_1 = origins[:, 1] + t * directions[:, 1]
    z_1 = 0.0 * t
    origins_1 = xp.stack([x_1, y_1, z_1], axis=-1)
    opl_1 = opl + n * t

    n_b = Q_inv.shape[0]
    eye2 = xp.ones((n_b, 1, 1)) * xp.eye(2)[None, :, :]
    W = eye2 + t[:, None, None] * Q_inv
    Q_inv_1 = xp.einsum("bij,bjk->bik", Q_inv, _inv_2x2_batch(W))
    Q_inv_1 = 0.5 * (Q_inv_1 + xp.swapaxes(Q_inv_1, -1, -2))
    d_log_a = -0.5 * _log_det_2x2_schur_batch(xp.conj(W))
    amplitudes_1 = amplitudes * xp.exp(d_log_a)
    return origins_1, directions, Q_inv_1, amplitudes_1, opl_1


def beamlets_thin_abcd(
    origins: Any,
    directions: Any,
    Q_inv: Any,
    amplitudes: Any,
    opl: Any,
    M: Any,
    s: Any | None = None,
    n_in: Any = 1.0,
    opl_offset: Any = 0.0,
) -> tuple[Any, Any, Any, Any, Any]:
    """Propagate beamlets through a thin first-order element ``(M, s)`` (e.g. ``ThinLens``)."""
    x = origins[:, 0]
    y = origins[:, 1]
    z = origins[:, 2]
    dz = directions[:, 2]
    abs_dz = xp.abs(dz)
    abs_dz_safe = xp.where(abs_dz > 1e-12, abs_dz, 1.0)
    tx = directions[:, 0] / abs_dz_safe
    ty = directions[:, 1] / abs_dz_safe

    u = xp.stack([x, y, tx, ty], axis=-1)
    u_1 = xp.dot(u, M.T)
    if s is not None:
        u_1 = u_1 + s[None, :]

    x_1 = u_1[:, 0]
    y_1 = u_1[:, 1]
    tx_1 = u_1[:, 2]
    ty_1 = u_1[:, 3]
    origins_1 = xp.stack([x_1, y_1, z], axis=-1)

    norm_d = xp.sqrt(tx_1 * tx_1 + ty_1 * ty_1 + 1.0)
    dz_sign = xp.where(dz >= 0.0, 1.0, -1.0)
    directions_1 = xp.stack([tx_1 / norm_d, ty_1 / norm_d, dz_sign / norm_d], axis=-1)

    C = M[2:, :2]
    quad_opl = 0.5 * n_in * (
        C[0, 0] * x * x + (C[0, 1] + C[1, 0]) * x * y + C[1, 1] * y * y
    )
    if s is not None:
        quad_opl = quad_opl + n_in * (s[2] * x + s[3] * y)
    opl_1 = opl + opl_offset + quad_opl

    Q_inv_1, amplitudes_1 = _evolve_q_and_amp(Q_inv, amplitudes, M, fresnel_t=1.0)
    return origins_1, directions_1, Q_inv_1, amplitudes_1, opl_1


def _propagate_q_amp_free(Q_inv: Any, amplitudes: Any, t: Any) -> tuple[Any, Any]:
    n_b = Q_inv.shape[0]
    eye2 = xp.ones((n_b, 1, 1)) * xp.eye(2)[None, :, :]
    W_free = eye2 + t[:, None, None] * Q_inv
    Q_hit = xp.einsum("bij,bjk->bik", Q_inv, _inv_2x2_batch(W_free))
    Q_hit = 0.5 * (Q_hit + xp.swapaxes(Q_hit, -1, -2))
    amp_hit = amplitudes * xp.exp(-0.5 * _log_det_2x2_schur_batch(xp.conj(W_free)))
    return Q_hit, amp_hit


def beamlets_refract_surface(
    origins: Any,
    directions: Any,
    Q_inv: Any,
    amplitudes: Any,
    opl: Any,
    hit_t: Any,
    hit_origins: Any,
    normals: Any,
    curvature: Any,
    n_in: Any,
    n_out: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Propagate beamlets across a refractive surface via base-ray Snell + local oblique ABCD."""
    _ = origins
    Q_hit, amp_hit = _propagate_q_amp_free(Q_inv, amplitudes, hit_t)
    opl_hit = opl + n_in * hit_t

    n_norm_sq = xp.sum(normals * normals, axis=-1, keepdims=True)
    N_unit = normals / xp.sqrt(xp.where(n_norm_sq > 0.0, n_norm_sq, 1.0))
    dot_dn = xp.sum(directions * N_unit, axis=-1)
    flip = xp.where(dot_dn < 0.0, -1.0, 1.0)
    N = N_unit * flip[:, None]
    cos_i = flip * dot_dn
    cos_i_safe = xp.where(cos_i > 1e-12, cos_i, 1.0)

    mu = n_in / n_out
    cos2_i = cos_i * cos_i
    sin2_i = xp.where(cos2_i < 1.0, 1.0 - cos2_i, 0.0)
    delta = 1.0 - (mu * mu) * sin2_i
    valid_t = delta > 0.0
    cos_t = xp.where(valid_t, xp.sqrt(xp.where(valid_t, delta, 1.0)), 0.0)
    cos_t_safe = xp.where(cos_t > 1e-12, cos_t, 1.0)

    d_out = mu * directions + (cos_t - mu * cos_i)[:, None] * N
    d_out_norm_sq = xp.sum(d_out * d_out, axis=-1, keepdims=True)
    d_out = d_out / xp.sqrt(xp.where(d_out_norm_sq > 0.0, d_out_norm_sq, 1.0))

    a_t = cos_t_safe / cos_i_safe
    d_t = (n_in * cos_i_safe) / (n_out * cos_t_safe)
    d_s = mu + 0.0 * cos_i
    delta_n_cos = n_in * cos_i - n_out * cos_t

    c00 = (delta_n_cos / (n_out * cos_i_safe * cos_t_safe)) * curvature[0, 0]
    c01 = (delta_n_cos / (n_out * cos_t_safe)) * curvature[0, 1]
    c10 = (delta_n_cos / (n_out * cos_i_safe)) * curvature[1, 0]
    c11 = (delta_n_cos / n_out) * curvature[1, 1]

    zeros = 0.0 * cos_i
    ones = zeros + 1.0
    row0 = xp.stack([a_t, zeros, zeros, zeros], axis=-1)
    row1 = xp.stack([zeros, ones, zeros, zeros], axis=-1)
    row2 = xp.stack([c00, c01, d_t, zeros], axis=-1)
    row3 = xp.stack([c10, c11, zeros, d_s], axis=-1)
    M_local = xp.stack([row0, row1, row2, row3], axis=-2)

    # Physical Fresnel amplitude transmission |E_t| = |t_s| * |E_i| on a flat oblique interface:
    # _evolve_q_and_amp divides by sqrt(det(A)) = sqrt(a_t), so scale fresnel_t by sqrt(a_t).
    denom_f = n_in * cos_i + n_out * cos_t_safe
    denom_f_safe = xp.where(xp.abs(denom_f) > 1e-30, denom_f, 1.0)
    t_s = xp.where(valid_t, (2.0 * n_in * cos_i) / denom_f_safe, 0.0)
    fresnel_t = t_s * xp.sqrt(a_t)
    Q_out, amp_out = _evolve_q_and_amp(Q_hit, amp_hit, M_local, fresnel_t=fresnel_t)
    return hit_origins, d_out, Q_out, amp_out, opl_hit


def beamlets_reflect_surface(
    origins: Any,
    directions: Any,
    Q_inv: Any,
    amplitudes: Any,
    opl: Any,
    hit_t: Any,
    hit_origins: Any,
    normals: Any,
    curvature: Any,
    n_in: Any,
    reflectivity: Any = 1.0,
) -> tuple[Any, Any, Any, Any, Any]:
    """Propagate beamlets across a reflective surface via base-ray reflection + local mirror ABCD."""
    _ = origins
    Q_hit, amp_hit = _propagate_q_amp_free(Q_inv, amplitudes, hit_t)
    opl_hit = opl + n_in * hit_t

    n_norm_sq = xp.sum(normals * normals, axis=-1, keepdims=True)
    N_unit = normals / xp.sqrt(xp.where(n_norm_sq > 0.0, n_norm_sq, 1.0))
    dot_dn = xp.sum(directions * N_unit, axis=-1)
    flip = xp.where(dot_dn < 0.0, -1.0, 1.0)
    N = N_unit * flip[:, None]
    cos_i = flip * dot_dn
    cos_i_safe = xp.where(cos_i > 1e-12, cos_i, 1.0)

    d_out = directions - (2.0 * cos_i)[:, None] * N
    d_out_norm_sq = xp.sum(d_out * d_out, axis=-1, keepdims=True)
    d_out = d_out / xp.sqrt(xp.where(d_out_norm_sq > 0.0, d_out_norm_sq, 1.0))

    c00 = (2.0 / cos_i_safe) * curvature[0, 0]
    c01 = 2.0 * curvature[0, 1] + 0.0 * cos_i
    c10 = 2.0 * curvature[1, 0] + 0.0 * cos_i
    c11 = (2.0 * cos_i) * curvature[1, 1]

    zeros = 0.0 * cos_i
    ones = zeros + 1.0
    row0 = xp.stack([ones, zeros, zeros, zeros], axis=-1)
    row1 = xp.stack([zeros, ones, zeros, zeros], axis=-1)
    row2 = xp.stack([c00, c01, ones, zeros], axis=-1)
    row3 = xp.stack([c10, c11, zeros, ones], axis=-1)
    M_local = xp.stack([row0, row1, row2, row3], axis=-2)

    refl_pos = reflectivity > 0.0
    sqrt_refl = xp.where(refl_pos, xp.sqrt(xp.where(refl_pos, reflectivity, 1.0)), 0.0)
    Q_out, amp_out = _evolve_q_and_amp(Q_hit, amp_hit, M_local, fresnel_t=sqrt_refl)
    return hit_origins, d_out, Q_out, amp_out, opl_hit


# ---------------------------------------------------------------------------
# Coherent Gaussian beamlet synthesis (Numerical Spec §4.5)
# ---------------------------------------------------------------------------


def beamlets_synthesize(
    x: Any,
    y: Any,
    origins: Any,
    directions: Any,
    Q_inv: Any,
    amplitudes: Any,
    opl: Any,
    k_vac: Any,
    k_out: Any,
    *,
    z: Any = 0.0,
    jones: Any | None = None,
) -> Any:
    """Coherently synthesize the complex field at ``(x, y, z)`` from Gaussian beamlets.

    Evaluates Numerical Spec §4.5 line 294 with distinct ``k_vac * opl_j`` and
    ``k_out * s_par_j``::

        u(r) = sum_j a_j * exp(i * k_vac * opl_j
                               + i * k_out * s_par_j
                               + 0.5j * k_out * s_perp_j^T @ conj(Q_inv_j) @ s_perp_j)
    """
    x_arr = _as_array(x)
    y_arr = _as_array(y)
    z_arr = _as_array(z)
    zero_grid = 0.0 * (x_arr + y_arr + z_arr)
    b_shape = zero_grid.shape
    xf = xp.reshape(x_arr + zero_grid, (-1,))
    yf = xp.reshape(y_arr + zero_grid, (-1,))
    zf = xp.reshape(z_arr + zero_grid, (-1,))

    e1, e2 = _transverse_frame(directions)  # (N_b, 3)

    # Displacements dr[j, p, c] = r[p, c] - origins[j, c] -> shape (N_b, N_pts, 3)
    dx = xf[None, :] - origins[:, 0:1]
    dy = yf[None, :] - origins[:, 1:2]
    dz = zf[None, :] - origins[:, 2:3]

    s_par = dx * directions[:, 0:1] + dy * directions[:, 1:2] + dz * directions[:, 2:3]
    s1 = dx * e1[:, 0:1] + dy * e1[:, 1:2] + dz * e1[:, 2:3]
    s2 = dx * e2[:, 0:1] + dy * e2[:, 1:2] + dz * e2[:, 2:3]

    Qc = xp.conj(Q_inv)  # (N_b, 2, 2)
    quad = (
        Qc[:, 0:1, 0] * s1 * s1
        + (Qc[:, 0:1, 1] + Qc[:, 1:2, 0]) * s1 * s2
        + Qc[:, 1:2, 1] * s2 * s2
    )

    phase = (
        k_vac * opl[:, None]
        + k_out * s_par
        + 0.5 * k_out * quad
    )
    contrib = amplitudes[:, None] * xp.exp(1j * phase)
    field_flat = xp.sum(contrib, axis=0)
    scalar_field = xp.reshape(field_flat, b_shape)

    if jones is None:
        return scalar_field
    return xp.stack([jones[0] * scalar_field, jones[1] * scalar_field], axis=0)
