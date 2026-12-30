"""Pure ``xp`` kernels for singularity-free bare and coated Fresnel optics (Core Invariant C5).

All functions operate strictly on plain ``xp`` arrays/scalars under the
``exp(-i * omega * t)`` harmonic time convention. Polarization basis vectors
``(s, p)`` are never formed explicitly, removing the coordinate singularity at
normal incidence (``k_par = 0``) for exact forward/reverse autodifferentiation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from diffractix.backend import xp


def _as_float_or_complex_array(value: Any) -> Any:
    """Keep existing arrays / Autograd ArrayBoxes intact while converting plain sequences."""
    return value if hasattr(value, "shape") else xp.asarray(value)


def _dot(a: Any, b: Any, *, keepdims: bool = False) -> Any:
    return xp.sum(a * b, axis=-1, keepdims=keepdims)


def _expand_last(value: Any) -> Any:
    """Broadcast a scalar or ``(...)`` array against a ``(..., 3)`` vector without ``[..., None]``."""
    return value if xp.ndim(value) == 0 else xp.expand_dims(value, axis=-1)


def _safe_denom(z: Any, tol: float = 1e-30) -> Any:
    """Guard potentially zero real/complex denominators using a real 0/1 mask."""
    nz = xp.abs(z) > tol
    mask = xp.where(nz, 1.0, 0.0)
    return mask * z + (1.0 - mask)


def _normalize_normal(N: Any) -> Any:
    n_arr = _as_float_or_complex_array(N)
    norm_sq = _dot(n_arr, n_arr, keepdims=True)
    norm = xp.sqrt(xp.where(norm_sq > 0.0, norm_sq, 1.0))
    return n_arr / norm


def _is_complex_value(value: Any) -> bool:
    cur = value
    while cur is not None:
        if isinstance(cur, complex):
            return True
        dtype = getattr(cur, "dtype", None)
        if dtype is not None:
            return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))
        cur = getattr(cur, "_value", None)
    return False


def _outgoing_sqrt(rad: Any) -> Any:
    """Outgoing/decaying square root under ``exp(-i * omega * t)``.

    Selects ``Re(K) >= 0`` for propagating waves and ``Im(K) > 0`` for
    evanescent / lossy waves. Uses real 0/1 masks so reverse-mode AD works
    cleanly on both Autograd and JAX.
    """
    if _is_complex_value(rad):
        z = xp.sqrt(rad)
        im_z = xp.imag(z)
        re_z = xp.real(z)
        flip = (im_z < 0.0) | ((im_z == 0.0) & (re_z < 0.0))
        sign = xp.where(flip, -1.0, 1.0)
        return sign * z

    pos = rad > 0.0
    neg = rad < 0.0
    m_pos = xp.where(pos, 1.0, 0.0)
    m_neg = xp.where(neg, 1.0, 0.0)
    safe_pos = xp.where(pos, rad, 1.0)
    safe_neg = xp.where(neg, -rad, 1.0)
    return m_pos * xp.sqrt(safe_pos) + 1j * m_neg * xp.sqrt(safe_neg)


def _real_mask(cond: Any) -> Any:
    return xp.where(cond, 1.0, 0.0)


# ---------------------------------------------------------------------------
# Scalar / array Redheffer star product
# ---------------------------------------------------------------------------


def redheffer_star(
    S1: tuple[Any, Any, Any, Any],
    S2: tuple[Any, Any, Any, Any],
) -> tuple[Any, Any, Any, Any]:
    """Redheffer star product of two 2-port scattering matrices ``(S11, S12, S21, S22)``.

    Each port carries ``b1 = S11 * a1 + S12 * a2`` and ``b2 = S21 * a1 + S22 * a2``
    with ``S1`` on the incident (left) side and ``S2`` on the exit (right) side.
    """
    a11, a12, a21, a22 = S1
    b11, b12, b21, b22 = S2
    denom = _safe_denom(1.0 - b11 * a22)
    c11 = a11 + (a12 * b11 * a21) / denom
    c12 = (a12 * b12) / denom
    c21 = (b21 * a21) / denom
    c22 = b22 + (b21 * a22 * b12) / denom
    return (c11, c12, c21, c22)


# Exact finite-difference dual pairs (v0, v1) with v_s = v0 and v_p = v0 + eps * v1
# where eps = kappa_par^2. No terms in eps are dropped, so results are exact both
# at normal incidence (eps = 0) and at arbitrary oblique incidence (eps > 0).


def _dual_add(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    return (a[0] + b[0], a[1] + b[1])


def _dual_sub(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    return (a[0] - b[0], a[1] - b[1])


def _dual_mul(a: tuple[Any, Any], b: tuple[Any, Any], eps: Any) -> tuple[Any, Any]:
    return (a[0] * b[0], a[0] * b[1] + a[1] * b[0] + eps * a[1] * b[1])


def _dual_div(a: tuple[Any, Any], b: tuple[Any, Any], eps: Any) -> tuple[Any, Any]:
    b0 = b[0]
    bp = b0 + eps * b[1]
    b0_safe = _safe_denom(b0)
    bp_safe = _safe_denom(bp)
    return (a[0] / b0_safe, (a[1] * b0 - a[0] * b[1]) / (b0_safe * bp_safe))


def _dual_redheffer_star(
    S1: tuple[tuple[Any, Any], tuple[Any, Any], tuple[Any, Any], tuple[Any, Any]],
    S2: tuple[tuple[Any, Any], tuple[Any, Any], tuple[Any, Any], tuple[Any, Any]],
    eps: Any,
) -> tuple[tuple[Any, Any], tuple[Any, Any], tuple[Any, Any], tuple[Any, Any]]:
    a11, a12, a21, a22 = S1
    b11, b12, b21, b22 = S2
    one = (1.0 + 0.0 * eps, 0.0 * eps)
    denom = _dual_sub(one, _dual_mul(b11, a22, eps))

    num_11 = _dual_mul(_dual_mul(a12, b11, eps), a21, eps)
    c11 = _dual_add(a11, _dual_div(num_11, denom, eps))
    c12 = _dual_div(_dual_mul(a12, b12, eps), denom, eps)
    c21 = _dual_div(_dual_mul(b21, a21, eps), denom, eps)
    num_22 = _dual_mul(_dual_mul(b21, a22, eps), b12, eps)
    c22 = _dual_add(b22, _dual_div(num_22, denom, eps))
    return (c11, c12, c21, c22)


def _dual_interface(
    y_a: tuple[Any, Any],
    y_b: tuple[Any, Any],
    eps: Any,
) -> tuple[tuple[Any, Any], tuple[Any, Any], tuple[Any, Any], tuple[Any, Any]]:
    sum_y = _dual_add(y_a, y_b)
    diff_y = _dual_sub(y_a, y_b)
    r_ab = _dual_div(diff_y, sum_y, eps)
    r_ba = (-r_ab[0], -r_ab[1])
    t_ab = _dual_div((2.0 * y_a[0], 2.0 * y_a[1]), sum_y, eps)
    t_ba = _dual_div((2.0 * y_b[0], 2.0 * y_b[1]), sum_y, eps)
    return (r_ab, t_ba, t_ab, r_ba)


# ---------------------------------------------------------------------------
# Bare nonmagnetic interface (singularity-free Cartesian form)
# ---------------------------------------------------------------------------


def bare_fresnel_cartesian(
    E_i: Any,
    k_i: Any,
    N: Any,
    n1: Any,
    n2: Any,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Singularity-free Cartesian Fresnel transmission and reflection at a bare interface.

    Implements the rank-1 Cartesian form (safe at ``k_par = 0`` for AD):

    - ``C_t E_i = t_s E_i + beta * (N . E_i) * k_i``
    - ``C_r E_i = r_s E_i + beta * (N . E_i) * (k_par - K1 * N)``
    - ``beta = 2 * K0 * (K0 - K1) / (k_t^2 * K0 + k_i^2 * K1)``

    Parameters
    ----------
    E_i : array_like, shape (..., 3)
        Transverse incident electric field (``k_i . E_i == 0``).
    k_i : array_like, shape (..., 3)
        Incident wavevector oriented toward the interface (``N . k_i > 0``).
    N : array_like, shape (..., 3)
        Unit surface normal pointing into medium ``n2``.
    n1, n2 : float or array_like
        Incident and transmitted refractive indices (nonmagnetic media).

    Returns
    -------
    E_t, E_r, k_t, k_r, diag
        Transmitted electric field (strictly zero on lossless TIR), reflected
        electric field, transmitted and reflected wavevectors, and a diagnostic
        dictionary with Fresnel coefficients, ``beta``, ``delta_D``, ``K0``,
        ``K1``, ``D_t``, ``is_tir``, ``near_critical``, ``grazing``, and
        ``grad_valid``.
    """
    e_vec = _as_float_or_complex_array(E_i)
    k_vec = _as_float_or_complex_array(k_i)
    n_unit = _normalize_normal(N)

    K0 = _dot(n_unit, k_vec)
    k_par = k_vec - _expand_last(K0) * n_unit
    k_par_sq = _dot(k_par, k_par)
    ki_sq = _dot(k_vec, k_vec)

    ratio = n2 / n1
    kt_sq = (ratio * ratio) * ki_sq
    D_t = kt_sq - k_par_sq
    K1 = _outgoing_sqrt(D_t)

    denom_s = K0 + K1
    denom_s_safe = _safe_denom(denom_s)
    t_s = (2.0 * K0) / denom_s_safe
    r_s = (K0 - K1) / denom_s_safe

    denom_p = kt_sq * K0 + ki_sq * K1
    denom_p_safe = _safe_denom(denom_p)
    delta_D = xp.abs(denom_p) / (xp.abs(kt_sq * K0) + xp.abs(ki_sq * K1) + 1e-30)

    ki_abs = xp.sqrt(xp.where(xp.abs(ki_sq) > 0.0, xp.abs(ki_sq), 1.0))
    kt_abs = xp.sqrt(xp.where(xp.abs(kt_sq) > 0.0, xp.abs(kt_sq), 1.0))

    beta = (2.0 * K0 * (K0 - K1)) / denom_p_safe
    t_p = (2.0 * ratio * ki_sq * K0) / denom_p_safe
    r_p = (kt_sq * K0 - ki_sq * K1) / denom_p_safe

    n_dot_e = _dot(n_unit, e_vec, keepdims=True)
    k_t = k_par + _expand_last(K1) * n_unit
    k_r = k_par - _expand_last(K0) * n_unit

    lossless_out = not _is_complex_value(n2)
    is_tir = (xp.real(D_t) <= 0.0) if lossless_out else (xp.real(D_t) < -1e30)
    prop_mask = _real_mask(~is_tir)

    E_t_raw = _expand_last(t_s) * e_vec + _expand_last(beta) * n_dot_e * k_vec
    E_t = _expand_last(prop_mask) * E_t_raw
    E_r = _expand_last(r_s) * e_vec + _expand_last(beta) * n_dot_e * (k_par - _expand_last(K1) * n_unit)

    near_critical = (xp.abs(K1) / kt_abs < 1e-3) | is_tir
    grazing = xp.abs(K0) / ki_abs < 1e-12
    branch_point = (xp.abs(D_t) <= 1e-12 * xp.abs(kt_sq)) if lossless_out else (xp.abs(D_t) < -1e30)
    grad_valid = (~branch_point) & (~grazing)

    diag = {
        "t_s": prop_mask * t_s,
        "t_p": prop_mask * t_p,
        "r_s": r_s,
        "r_p": r_p,
        "beta": beta,
        "delta_D": delta_D,
        "K0": K0,
        "K1": K1,
        "D_t": D_t,
        "is_tir": is_tir,
        "near_critical": near_critical,
        "grazing": grazing,
        "grad_valid": grad_valid,
    }
    return E_t, E_r, k_t, k_r, diag


# ---------------------------------------------------------------------------
# Multilayer coated interface (dual-number Redheffer S-matrix recursion)
# ---------------------------------------------------------------------------


def coated_stack_fresnel_with_diag(
    k_i: Any,
    N: Any,
    n_in: Any,
    n_out: Any,
    n_layers: Sequence[Any],
    d_layers: Sequence[Any],
    wavelength: Any,
    *,
    reverse: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, dict[str, Any]]:
    """Evaluate multilayer coated Fresnel operators plus diagnostics.

    Uses exact finite-difference dual pairs ``(v0, v1)`` representing
    ``v_s = v0`` and ``v_p = v0 + kappa_par^2 * v1`` seeded by layer admittance
    ``Y_j = (K_j, 1 / K_j)`` through the Redheffer S-matrix star product.
    """
    if len(n_layers) != len(d_layers):
        raise ValueError(
            f"n_layers and d_layers must have matching length, got {len(n_layers)} and {len(d_layers)}."
        )

    if reverse:
        n_a, n_b = n_out, n_in
        layers_n = tuple(reversed(n_layers))
        layers_d = tuple(reversed(d_layers))
    else:
        n_a, n_b = n_in, n_out
        layers_n = tuple(n_layers)
        layers_d = tuple(d_layers)

    k_vec = _as_float_or_complex_array(k_i)
    n_unit = _normalize_normal(N)
    k_vac = (2.0 * np.pi) / wavelength

    K0 = _dot(n_unit, k_vec)
    k_par = k_vec - _expand_last(K0) * n_unit
    kappa_par_sq = _dot(k_par, k_par)

    def _layer_K(n_val: Any) -> Any:
        kj = n_val * k_vac
        return _outgoing_sqrt(kj * kj - kappa_par_sq)

    def _layer_Y(K_val: Any) -> tuple[Any, Any]:
        return (K_val, 1.0 / _safe_denom(K_val))

    K_in = _layer_K(n_a)
    K_out = _layer_K(n_b)
    y_in = _layer_Y(K_in)
    y_out = _layer_Y(K_out)

    k_in_sq = (n_a * k_vac) * (n_a * k_vac)
    k_out_sq = (n_b * k_vac) * (n_b * k_vac)
    D_t = k_out_sq - kappa_par_sq
    kt_abs = xp.sqrt(xp.where(xp.abs(k_out_sq) > 0.0, xp.abs(k_out_sq), 1.0))
    ki_abs = xp.sqrt(xp.where(xp.abs(k_in_sq) > 0.0, xp.abs(k_in_sq), 1.0))

    if not layers_n:
        S = _dual_interface(y_in, y_out, kappa_par_sq)
        layer_near_crit = xp.zeros_like(xp.real(kappa_par_sq)) > 1.0
    else:
        y_prev = y_in
        layer_near_crit = xp.zeros_like(xp.real(kappa_par_sq)) > 1.0
        K_first = _layer_K(layers_n[0])
        k_first_abs = xp.sqrt(xp.where(xp.abs((layers_n[0] * k_vac) ** 2) > 0.0, xp.abs((layers_n[0] * k_vac) ** 2), 1.0))
        layer_near_crit = layer_near_crit | (xp.abs(K_first) / k_first_abs < 1e-3)
        y_cur = _layer_Y(K_first)
        S = _dual_interface(y_prev, y_cur, kappa_par_sq)

        p0 = xp.exp(1j * K_first * layers_d[0])
        z0 = 0.0 * p0
        S_prop = ((z0, z0), (p0, z0), (p0, z0), (z0, z0))
        S = _dual_redheffer_star(S, S_prop, kappa_par_sq)
        y_prev = y_cur

        for idx in range(1, len(layers_n)):
            K_j = _layer_K(layers_n[idx])
            k_j_abs = xp.sqrt(
                xp.where(
                    xp.abs((layers_n[idx] * k_vac) ** 2) > 0.0,
                    xp.abs((layers_n[idx] * k_vac) ** 2),
                    1.0,
                )
            )
            layer_near_crit = layer_near_crit | (xp.abs(K_j) / k_j_abs < 1e-3)
            y_cur = _layer_Y(K_j)
            S = _dual_redheffer_star(S, _dual_interface(y_prev, y_cur, kappa_par_sq), kappa_par_sq)
            pj = xp.exp(1j * K_j * layers_d[idx])
            zj = 0.0 * pj
            S = _dual_redheffer_star(S, ((zj, zj), (pj, zj), (pj, zj), (zj, zj)), kappa_par_sq)
            y_prev = y_cur

        S = _dual_redheffer_star(S, _dual_interface(y_prev, y_out, kappa_par_sq), kappa_par_sq)

    S11, _, S21, _ = S
    t_s_raw, dT = S21
    r_s, dR = S11

    T_par = t_s_raw + kappa_par_sq * dT
    R_par = r_s + kappa_par_sq * dR
    r_p = -R_par

    lossless_out = not _is_complex_value(n_b)
    is_tir = (xp.real(D_t) <= 0.0) if lossless_out else (xp.real(D_t) < -1e30)
    prop_mask = _real_mask(~is_tir)

    K_out_safe = _safe_denom(K_out)
    t_p_raw = T_par * (n_b * K_in) / (n_a * K_out_safe)
    a_t_raw = -K_in * dT
    b_t_raw = (n_a / n_b) * t_p_raw - t_s_raw

    t_s = prop_mask * t_s_raw
    t_p = prop_mask * t_p_raw
    a_t = prop_mask * a_t_raw
    b_t = prop_mask * b_t_raw

    a_r = -K_in * dR
    b_r = r_p - r_s

    def C_t_apply(E_i: Any) -> Any:
        e_vec = _as_float_or_complex_array(E_i)
        n_dot_e = _dot(n_unit, e_vec, keepdims=True)
        return _expand_last(t_s) * e_vec + n_dot_e * (_expand_last(a_t) * k_par + _expand_last(b_t) * n_unit)

    def C_r_apply(E_i: Any) -> Any:
        e_vec = _as_float_or_complex_array(E_i)
        n_dot_e = _dot(n_unit, e_vec, keepdims=True)
        return _expand_last(r_s) * e_vec + n_dot_e * (_expand_last(a_r) * k_par + _expand_last(b_r) * n_unit)

    near_critical = (xp.abs(K_out) / kt_abs < 1e-3) | is_tir | layer_near_crit
    grazing = xp.abs(K_in) / ki_abs < 1e-12
    branch_point = (xp.abs(D_t) <= 1e-12 * xp.abs(k_out_sq)) if lossless_out else (xp.abs(D_t) < -1e30)
    grad_valid = (~branch_point) & (~grazing)

    diag = {
        "K0": K_in,
        "K1": K_out,
        "D_t": D_t,
        "T_par": prop_mask * T_par,
        "R_par": R_par,
        "k_par": k_par,
        "kappa_par_sq": kappa_par_sq,
        "is_tir": is_tir,
        "near_critical": near_critical,
        "grazing": grazing,
        "grad_valid": grad_valid,
    }
    return t_s, t_p, r_s, r_p, a_t, b_t, a_r, b_r, C_t_apply, C_r_apply, diag


def coated_stack_fresnel(
    k_i: Any,
    N: Any,
    n_in: Any,
    n_out: Any,
    n_layers: Sequence[Any],
    d_layers: Sequence[Any],
    wavelength: Any,
    *,
    reverse: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Singularity-free coated multilayer Fresnel coefficients and Cartesian operators.

    Returns ``(t_s, t_p, r_s, r_p, a_t, b_t, a_r, b_r, C_t_apply, C_r_apply)``,
    smooth and exact under AD at both normal incidence (``k_par = 0``) and
    oblique incidence.
    """
    result = coated_stack_fresnel_with_diag(
        k_i,
        N,
        n_in,
        n_out,
        n_layers,
        d_layers,
        wavelength,
        reverse=reverse,
    )
    return result[:10]


def flat_interface_coefficients(
    kappa_par_sq: Any,
    n_in: Any,
    n_out: Any,
    wavelength: Any,
) -> tuple[Any, Any, Any, Any]:
    """Scalar/array ``(t_s, t_p, r_s, r_p)`` for a bare flat interface."""
    k_vac = (2.0 * np.pi) / wavelength
    k_in_sq = (n_in * k_vac) ** 2
    k_out_sq = (n_out * k_vac) ** 2
    K0 = _outgoing_sqrt(k_in_sq - kappa_par_sq)
    K1 = _outgoing_sqrt(k_out_sq - kappa_par_sq)
    ds = _safe_denom(K0 + K1)
    dp = _safe_denom(k_out_sq * K0 + k_in_sq * K1)
    lossless_out = not _is_complex_value(n_out)
    prop_mask = _real_mask(xp.real(k_out_sq - kappa_par_sq) > 0.0) if lossless_out else 1.0
    t_s = prop_mask * (2.0 * K0) / ds
    r_s = (K0 - K1) / ds
    t_p = prop_mask * (2.0 * n_in * n_out * k_vac * k_vac * K0) / dp
    r_p = (k_out_sq * K0 - k_in_sq * K1) / dp
    return t_s, t_p, r_s, r_p


def fresnel_matrix_2x2(
    k_i: Any,
    N: Any,
    n_in: Any,
    n_out: Any,
    n_layers: Sequence[Any] = (),
    d_layers: Sequence[Any] = (),
    wavelength: Any = 1.0,
) -> tuple[Any, Any]:
    """Return transverse 2x2 Cartesian Fresnel matrices ``(M_t, M_r)`` for ``N = [0, 0, 1]``."""
    k_vec = _as_float_or_complex_array(k_i)
    n_unit = _normalize_normal(N)
    K0 = _dot(n_unit, k_vec)
    K0_safe = _safe_denom(K0)
    ex_3 = xp.stack([1.0 + 0.0 * K0, 0.0 * K0, -k_vec[..., 0] / K0_safe], axis=-1)
    ey_3 = xp.stack([0.0 * K0, 1.0 + 0.0 * K0, -k_vec[..., 1] / K0_safe], axis=-1)

    if n_layers:
        _, _, _, _, _, _, _, _, ct, cr = coated_stack_fresnel(
            k_vec, n_unit, n_in, n_out, n_layers, d_layers, wavelength
        )
        tx = ct(ex_3)[..., :2]
        ty = ct(ey_3)[..., :2]
        rx = cr(ex_3)[..., :2]
        ry = cr(ey_3)[..., :2]
    else:
        tx, rx, _, _, _ = bare_fresnel_cartesian(ex_3, k_vec, n_unit, n_in, n_out)
        ty, ry, _, _, _ = bare_fresnel_cartesian(ey_3, k_vec, n_unit, n_in, n_out)
        tx, ty = tx[..., :2], ty[..., :2]
        rx, ry = rx[..., :2], ry[..., :2]

    M_t = xp.stack([tx, ty], axis=-1)
    M_r = xp.stack([rx, ry], axis=-1)
    return M_t, M_r
