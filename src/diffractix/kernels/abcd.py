"""Pure ``xp`` numerical kernels for 4x4 general astigmatic paraxial ABCD optics.

All functions operate exclusively on plain ``xp`` arrays/scalars in physical-angle
coordinates ``u = [x, y, theta_x, theta_y]`` under the ``exp(-i * omega * t)``
harmonic time convention.
"""

from __future__ import annotations

from typing import Any

from diffractix.backend import require, tracing_errors, xp


def inv_2x2(M: Any) -> Any:
    """Analytic inverse of a 2x2 real or complex matrix ``M``."""
    m00 = M[0, 0]
    m01 = M[0, 1]
    m10 = M[1, 0]
    m11 = M[1, 1]
    det = m00 * m11 - m01 * m10
    inv_det = 1.0 / det
    return xp.stack([
        xp.stack([m11 * inv_det, -m01 * inv_det]),
        xp.stack([-m10 * inv_det, m00 * inv_det]),
    ])


def log_det_2x2_schur(W_conj: Any) -> Any:
    """Branch-cut-free 2-pivot Schur-complement ``log(det(W*))`` for a 2x2 matrix.

    Selects the larger diagonal pivot ``|W*_{00}| >= |W*_{11}|`` smoothly via
    ``xp.where`` with AD-safe nonzero denominators in both branches, avoiding
    eigenvalue/circular-beam degeneracy and principal-value ``pi`` jumps across foci.
    """
    w00 = W_conj[0, 0]
    w01 = W_conj[0, 1]
    w10 = W_conj[1, 0]
    w11 = W_conj[1, 1]

    use_00 = xp.abs(w00) >= xp.abs(w11)
    # Use real 0/1 masks instead of xp.where on complex scalars (Autograd's
    # where VJP fails when cotangents are Python complex scalars).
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


def abcd_step(
    Q_inv: Any,
    u: Any,
    log_a: Any,
    M: Any,
    s: Any | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Advance ``(Q_inv, u, log_a)`` through one elementary 4x4 ABCD step ``(M, s)``.

    Parameters
    ----------
    Q_inv : array, shape (2, 2)
        Complex symmetric inverse beam parameter matrix (``Im(Q_inv) < 0``).
    u : array, shape (4,)
        Central ray ``[x, y, theta_x, theta_y]``.
    log_a : complex scalar
        Accumulated elementary log-amplitude (Gouy phase = ``-Im(log_a)``).
    M : array, shape (4, 4)
        Real or complex ray-transfer matrix ``[[A, B], [C, D]]``.
    s : array, shape (4,), optional
        Affine misalignment offset ``[dx, dy, dtheta_x, dtheta_y]``.

    Returns
    -------
    Q_inv_1, u_1, log_a_1, d_log_a
        Updated inverse beam matrix, central ray, accumulated ``log_a``, and
        this step's increment ``d_log_a = -0.5 * log_det_2x2_schur(W*)``.
    """
    A = M[:2, :2]
    B = M[:2, 2:]
    C = M[2:, :2]
    D = M[2:, 2:]

    W = A + xp.dot(B, Q_inv)
    Q_inv_1 = xp.dot(C + xp.dot(D, Q_inv), inv_2x2(W))
    Q_inv_1 = 0.5 * (Q_inv_1 + Q_inv_1.T)

    u_1 = xp.dot(M, u)
    if s is not None:
        u_1 = u_1 + s

    # W* = conj(A) + conj(B) @ conj(Q_inv) = conj(W), exact for real and complex ABCD.
    W_conj = xp.conj(W)
    d_log_a = -0.5 * log_det_2x2_schur(W_conj)
    log_a_1 = log_a + d_log_a
    return Q_inv_1, u_1, log_a_1, d_log_a


def abcd_free_space(d: Any) -> Any:
    """4x4 ABCD matrix for free-space or homogeneous-slab propagation of length ``d``."""
    z = 0.0 * d
    o = z + 1.0
    return xp.stack([
        xp.stack([o, z, d, z]),
        xp.stack([z, o, z, d]),
        xp.stack([z, z, o, z]),
        xp.stack([z, z, z, o]),
    ])


def abcd_normal_interface(n0: Any, n1: Any, C_surf: Any) -> Any:
    """4x4 ABCD matrix for a normal-incidence curved dielectric interface ``n0 -> n1``.

    Parameters
    ----------
    n0, n1 : scalar
        Incident and transmitted refractive indices.
    C_surf : array, shape (2, 2)
        Surface curvature Hessian ``nabla^2 h(0, 0)``.
    """
    c_scale = (n0 - n1) / n1
    d_ratio = n0 / n1
    z = 0.0 * (d_ratio + C_surf[0, 0])
    o = z + 1.0
    return xp.stack([
        xp.stack([o, z, z, z]),
        xp.stack([z, o, z, z]),
        xp.stack([c_scale * C_surf[0, 0], c_scale * C_surf[0, 1], d_ratio, z]),
        xp.stack([c_scale * C_surf[1, 0], c_scale * C_surf[1, 1], z, d_ratio]),
    ])


def abcd_oblique_interface(
    n0: Any,
    n1: Any,
    C_surf: Any,
    theta_i: Any | None = None,
    *,
    cos_theta_i: Any | None = None,
    sin2_theta_i: Any | None = None,
) -> Any:
    """4x4 ABCD matrix for an oblique curved dielectric interface in the x-z incidence plane.

    Pass either ``theta_i`` [rad], or ``(cos_theta_i, sin2_theta_i)`` directly
    (which avoids ``sqrt(0)`` derivatives at normal incidence).
    """
    if cos_theta_i is None or sin2_theta_i is None:
        if theta_i is None:
            raise ValueError("Provide either theta_i or (cos_theta_i, sin2_theta_i).")
        cos_i = xp.cos(theta_i)
        sin_i = xp.sin(theta_i)
        sin2_i = sin_i * sin_i
    else:
        cos_i = cos_theta_i
        sin2_i = sin2_theta_i

    ratio = n0 / n1
    sin2_t = (ratio * ratio) * sin2_i
    cos2_t = 1.0 - sin2_t
    require(xp.all(cos2_t > 0.0), "Total internal reflection at oblique dielectric interface.")
    cos_t = xp.sqrt(xp.where(cos2_t > 0.0, cos2_t, 1.0))

    a_t = cos_t / cos_i
    d_t = (n0 * cos_i) / (n1 * cos_t)
    d_s = ratio

    delta_n_cos = n0 * cos_i - n1 * cos_t
    c00 = (delta_n_cos / (n1 * cos_i * cos_t)) * C_surf[0, 0]
    c01 = (delta_n_cos / (n1 * cos_t)) * C_surf[0, 1]
    c10 = (delta_n_cos / (n1 * cos_i)) * C_surf[1, 0]
    c11 = (delta_n_cos / n1) * C_surf[1, 1]

    z = 0.0 * (a_t + d_s + C_surf[0, 0])
    o = z + 1.0
    return xp.stack([
        xp.stack([a_t, z, z, z]),
        xp.stack([z, o, z, z]),
        xp.stack([c00, c01, d_t, z]),
        xp.stack([c10, c11, z, d_s]),
    ])


def abcd_curved_mirror(
    C_surf: Any,
    theta_i: Any | None = 0.0,
    *,
    cos_theta_i: Any | None = None,
) -> Any:
    """4x4 ABCD matrix for a curved mirror at incidence angle ``theta_i`` in the x-z plane.

    Matches §4.3 sag-curvature convention: a concave mirror facing incoming ``+z``
    light has negative sag curvature ``c = -1/R < 0``, giving focusing power
    ``C_t = 2 * c_xx / cos(theta_i) < 0``, ``C_s = 2 * c_yy * cos(theta_i) < 0``.
    """
    cos_i = xp.cos(theta_i) if cos_theta_i is None else cos_theta_i
    c00 = (2.0 / cos_i) * C_surf[0, 0]
    c01 = 2.0 * C_surf[0, 1]
    c10 = 2.0 * C_surf[1, 0]
    c11 = (2.0 * cos_i) * C_surf[1, 1]

    z = 0.0 * (cos_i + C_surf[0, 0])
    o = z + 1.0
    return xp.stack([
        xp.stack([o, z, z, z]),
        xp.stack([z, o, z, z]),
        xp.stack([c00, c01, o, z]),
        xp.stack([c10, c11, z, o]),
    ])


def cavity_q(M_2x2: Any) -> Any | None:
    """Return the stable resonator eigenmode ``q`` with ``Im(q) > 0``, or ``None`` if unstable.

    Stable requires ``|tr(M)| < 2`` and ``B != 0`` for a unimodular 2x2 round-trip
    matrix ``M = [[A, B], [C, D]]``.
    """
    A = M_2x2[0, 0]
    B = M_2x2[0, 1]
    D = M_2x2[1, 1]
    tr = A + D
    disc = 4.0 - tr * tr

    try:
        if float(xp.abs(tr)) >= 2.0 or float(xp.abs(B)) == 0.0:
            return None
    except (TypeError, *tracing_errors()):
        pass

    disc_pos = disc > 0.0
    sqrt_disc = xp.where(disc_pos, xp.sqrt(xp.where(disc_pos, disc, 1.0)), 0.0)
    inv_q = (D - A) / (2.0 * B) - 1j * sqrt_disc / (2.0 * xp.abs(B))
    return 1.0 / inv_q


def q_inv_from_q(qx: Any, qy: Any | None = None) -> Any:
    """Build a 2x2 diagonal complex ``Q_inv`` matrix from ``qx`` (and optional ``qy``)."""
    inv_qx = 1.0 / qx
    inv_qy = inv_qx if qy is None else 1.0 / qy
    z = 0.0 * (inv_qx + inv_qy)
    return xp.stack([
        xp.stack([inv_qx, z]),
        xp.stack([z, inv_qy]),
    ])


def gaussian_field_2d(
    x: Any,
    y: Any,
    Q_inv: Any,
    centroid: Any,
    amplitude: Any,
    k: Any,
    jones: Any | None = None,
) -> Any:
    """Evaluate a 2D paraxial Gaussian field under ``exp(-i * omega * t)``.

    Computes::

        E(x, y) = a * exp(i * k * (theta_x * dx + theta_y * dy)
                          + i * (k / 2) * [dx, dy] @ conj(Q_inv) @ [dx, dy]^T)

    where ``dx = x - x_c`` and ``dy = y - y_c``. If ``jones`` is provided (shape ``(2,)``),
    returns shape ``(2, *broadcast_shape)``; otherwise returns shape ``broadcast_shape``.
    """
    xc, yc, tx, ty = centroid[0], centroid[1], centroid[2], centroid[3]
    dx = x - xc
    dy = y - yc

    Qc = xp.conj(Q_inv)
    quad = Qc[0, 0] * dx * dx + (Qc[0, 1] + Qc[1, 0]) * dx * dy + Qc[1, 1] * dy * dy
    tilt = tx * dx + ty * dy
    scalar_field = amplitude * xp.exp(1j * k * (tilt + 0.5 * quad))

    if jones is None:
        return scalar_field
    return xp.stack([jones[0] * scalar_field, jones[1] * scalar_field], axis=0)


def incidence_geometry(rel: Any) -> tuple[Any, Any, Any, Any]:
    """Return ``(cos_i, sin2_i, cos_phi, sin_phi)`` from ``RelativePose``."""
    cos_i = xp.abs(rel.R[2, 2])
    nx = rel.R[0, 2]
    ny = rel.R[1, 2]
    sin2_i = nx * nx + ny * ny
    nonzero = sin2_i > 1e-30
    sin_i = xp.where(nonzero, xp.sqrt(xp.where(nonzero, sin2_i, 1.0)), 1.0)
    cos_phi = xp.where(nonzero, nx / sin_i, 1.0)
    sin_phi = xp.where(nonzero, ny / sin_i, 0.0)
    return cos_i, sin2_i, cos_phi, sin_phi


def rotate_2x2(M_2x2: Any, cos_phi: Any, sin_phi: Any) -> Any:
    """Compute ``R_2 @ M_2x2 @ R_2^T`` for 2D rotation ``R_2(phi)``."""
    R2 = xp.stack([
        xp.stack([cos_phi, -sin_phi]),
        xp.stack([sin_phi, cos_phi]),
    ])
    return xp.dot(R2, xp.dot(M_2x2, R2.T))


def rotate_4x4(M_4x4: Any, cos_phi: Any, sin_phi: Any) -> Any:
    """Conjugate 4x4 ABCD matrix from ``(t, s)`` incidence plane back to ``(x, y)``."""
    z = 0.0 * (cos_phi + sin_phi)
    R4 = xp.stack([
        xp.stack([cos_phi, -sin_phi, z, z]),
        xp.stack([sin_phi, cos_phi, z, z]),
        xp.stack([z, z, cos_phi, -sin_phi]),
        xp.stack([z, z, sin_phi, cos_phi]),
    ])
    return xp.dot(R4, xp.dot(M_4x4, R4.T))
