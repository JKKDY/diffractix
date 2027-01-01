"""Pure ``xp`` kernels for simplified differentiable geometric ray tracing (Core Invariant C11).

All functions operate strictly on plain ``xp`` arrays/scalars with zero ``Node``,
``OpticalElement``, or ``OpticalState`` dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from diffractix.backend import current_backend, xp


def _as_array(value: Any) -> Any:
    return value if hasattr(value, "shape") else xp.asarray(value)


def _dot(a: Any, b: Any, *, keepdims: bool = False) -> Any:
    return xp.sum(a * b, axis=-1, keepdims=keepdims)


def _expand_last(value: Any) -> Any:
    return value if xp.ndim(value) == 0 else xp.expand_dims(value, axis=-1)


def _safe_sqrt(value: Any) -> Any:
    positive = value > 0.0
    safe = xp.where(positive, value, 1.0)
    return xp.where(positive, xp.sqrt(safe), 0.0)


def _stop_gradient(value: Any) -> Any:
    """Detach ``value`` from reverse- and forward-mode AD across all orders."""
    backend = current_backend()
    if backend == "jax":
        import jax

        return jax.lax.stop_gradient(value)
    if backend == "autograd":
        from autograd.tracer import getval, isbox

        while isbox(value):
            value = getval(value)
        return value
    return value


def _as_tuple_stop(seq: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(_stop_gradient(v) for v in seq)


# ---------------------------------------------------------------------------
# Plane intersection
# ---------------------------------------------------------------------------


def intersect_plane(
    X: Any,
    d: Any,
    r0: Any,
    N: Any,
    *,
    allow_backward: bool = True,
) -> tuple[Any, Any, Any]:
    """Intersect ray(s) ``X + t * d`` with plane ``(p - r0) . N = 0``.

    Returns ``(t, X_hit, valid)`` rejecting grazing rays ``|d . N| <= 1e-12``.
    """
    X_arr = _as_array(X)
    d_arr = _as_array(d)
    r0_arr = _as_array(r0)
    N_arr = _as_array(N)

    denom = _dot(d_arr, N_arr)
    not_grazing = xp.abs(denom) > 1e-12
    denom_safe = xp.where(not_grazing, denom, 1.0)
    t = xp.where(not_grazing, _dot(r0_arr - X_arr, N_arr) / denom_safe, 0.0)
    X_hit = X_arr + _expand_last(t) * d_arr
    valid = not_grazing if allow_backward else (not_grazing & (t >= 0.0))
    return t, X_hit, valid


# ---------------------------------------------------------------------------
# Sphere / rotational conic (stabilized Citardauq formula)
# ---------------------------------------------------------------------------


def _solve_conic_raw(
    c: Any,
    kappa: Any,
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
) -> tuple[Any, Any]:
    """Exact closed-form Citardauq conic root ``(t, geom_valid)``.

    Handles ``dz > 0``, ``dz < 0``, ``c -> 0`` (flat limit), and ``dz == 0``
    (unshifted quadratic) with zero iterations and smooth derivatives.
    """
    dz_nz = xp.abs(dz) > 1e-12
    dz_safe = xp.where(dz_nz, dz, 1.0)
    t0 = -oz / dz_safe
    x0 = ox + t0 * dx
    y0 = oy + t0 * dy

    a1 = c * (dx * dx + dy * dy + (1.0 + kappa) * dz_safe * dz_safe)
    b1 = 2.0 * (c * (x0 * dx + y0 * dy) - dz_safe)
    c1 = c * (x0 * x0 + y0 * y0)
    delta1 = b1 * b1 - 4.0 * a1 * c1
    sqrt_d1 = _safe_sqrt(delta1)
    sign_dz = xp.where(dz_safe >= 0.0, 1.0, -1.0)
    denom1 = -b1 + sign_dz * sqrt_d1
    near_cancel = xp.abs(denom1) < 1e-12 * (xp.abs(b1) + sqrt_d1)
    a1_nz = xp.abs(a1) > 1e-30
    use_fallback = near_cancel & a1_nz

    denom1_nz = xp.abs(denom1) > 1e-30
    denom1_safe = xp.where(denom1_nz, denom1, 1.0)
    t_cit = (2.0 * c1) / denom1_safe

    a1_safe = xp.where(a1_nz, a1, 1.0)
    t_quad = (-b1 - sign_dz * sqrt_d1) / (2.0 * a1_safe)

    t1 = t0 + xp.where(use_fallback, t_quad, t_cit)
    valid1 = dz_nz & (delta1 >= 0.0) & (denom1_nz | use_fallback)

    # Branch 2: dz == 0 — unshifted quadratic directly in t.
    a0 = c * (dx * dx + dy * dy)
    b0 = 2.0 * c * (ox * dx + oy * dy)
    c0 = c * (ox * ox + oy * oy + (1.0 + kappa) * oz * oz) - 2.0 * oz
    delta0 = b0 * b0 - 4.0 * a0 * c0
    sqrt_d0 = _safe_sqrt(delta0)
    a0_nz = xp.abs(a0) > 1e-30
    a0_safe = xp.where(a0_nz, a0, 1.0)
    t_minus = (-b0 - sqrt_d0) / (2.0 * a0_safe)
    t_plus = (-b0 + sqrt_d0) / (2.0 * a0_safe)
    t_lo = xp.minimum(t_minus, t_plus)
    t_hi = xp.maximum(t_minus, t_plus)
    t2 = xp.where(t_lo >= 0.0, t_lo, t_hi)
    valid2 = (~dz_nz) & a0_nz & (delta0 >= 0.0)

    t = xp.where(dz_nz, t1, t2)
    geom_valid = xp.where(dz_nz, valid1, valid2)
    return t, geom_valid


def intersect_conic(
    X: Any,
    d: Any,
    c: Any,
    kappa: Any,
    *,
    allow_backward: bool = True,
) -> tuple[Any, Any, Any]:
    """Intersect ray(s) with rotational conic ``c*(x^2 + y^2 + (1+kappa)*z^2) - 2*z = 0``.

    Returns ``(t, X_hit, valid)`` using the closed-form Citardauq formula.
    """
    X_arr = _as_array(X)
    d_arr = _as_array(d)
    ox, oy, oz = 1.0 * X_arr[..., 0], 1.0 * X_arr[..., 1], 1.0 * X_arr[..., 2]
    dx, dy, dz = 1.0 * d_arr[..., 0], 1.0 * d_arr[..., 1], 1.0 * d_arr[..., 2]

    t, geom_valid = _solve_conic_raw(c, kappa, ox, oy, oz, dx, dy, dz)
    X_hit = X_arr + _expand_last(t) * d_arr
    z_hit = X_hit[..., 2]
    on_branch = (1.0 - (1.0 + kappa) * c * z_hit) >= 0.0
    valid = geom_valid & on_branch
    if not allow_backward:
        valid = valid & (t >= 0.0)
    return t, X_hit, valid


# ---------------------------------------------------------------------------
# General even asphere (Newton solve + exact implicit 1st & 2nd derivatives)
# ---------------------------------------------------------------------------


def asphere_sag_and_grad(
    x: Any,
    y: Any,
    c: Any,
    kappa: Any,
    coeffs: Sequence[Any] = (),
) -> tuple[Any, Any, Any]:
    """Evaluate even asphere sag ``h(x, y)`` and lateral slopes ``(h_x, h_y)``."""
    r2 = x * x + y * y
    rad = 1.0 - (1.0 + kappa) * c * c * r2
    s = _safe_sqrt(rad)
    sag = (c * r2) / (1.0 + s)
    s_safe = xp.where(s > 0.0, s, 1.0)
    slope = xp.where(s > 0.0, c / s_safe, 0.0)

    if coeffs:
        poly: Any = 0.0
        for coeff in reversed(coeffs):
            poly = poly * r2 + coeff
        sag = sag + r2 * r2 * poly

        dpoly: Any = 0.0
        for i in range(len(coeffs) - 1, -1, -1):
            dpoly = dpoly * r2 + (2 * i + 4) * coeffs[i]
        slope = slope + r2 * dpoly

    hx = x * slope + 0.0 * y
    hy = y * slope + 0.0 * x
    return sag, hx, hy


def implicit_intersection_derivs(
    F_t: Any,
    F_theta: Any,
    F_tt: Any,
    F_t_theta: Any,
    F_theta_theta: Any,
) -> tuple[Any, Any]:
    """Exact implicit 1st and 2nd derivatives of ``F(t*(theta), theta) = 0``.

    Implements the §4.6 item 4 formulas:

    - ``dt / dtheta = -F_theta / F_t``
    - ``d2t / (dtheta_a dtheta_b) = -(F_tt * dt_a * dt_b + F_t_theta_a * dt_b + F_t_theta_b * dt_a + F_theta_ab) / F_t``
    """
    dt = -F_theta / F_t
    dt_arr = _as_array(dt)
    if xp.ndim(dt_arr) == 0:
        d2t = -(F_tt * dt_arr * dt_arr + 2.0 * F_t_theta * dt_arr + F_theta_theta) / F_t
        return dt_arr, d2t
    outer = dt_arr[:, None] * dt_arr[None, :]
    ft_arr = _as_array(F_t_theta)
    cross = ft_arr[:, None] * dt_arr[None, :] + dt_arr[:, None] * ft_arr[None, :]
    d2t = -(F_tt * outer + cross + F_theta_theta) / F_t
    return dt_arr, d2t


def _implicit_polish_2(
    t_star: Any,
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    residual_and_ft: Any,
) -> Any:
    """Two differentiable Newton polish steps from a detached root ``t_star``.

    Since Newton's method is quadratically convergent and ``F(t_star, theta) = 0``
    to machine precision, ``t_2(theta) - t*(theta) = O(||dtheta||^4)``. Therefore
    forward/reverse AD through ``t_2`` yields exact implicit 1st, 2nd (Hessian),
    and 3rd derivatives under Autograd, JAX (including ``jax.hessian`` and
    ``jax.jit``), and CasADi without differentiating the unrolled Newton loop.
    """
    t = _stop_gradient(t_star)
    for _ in range(2):
        f_val, ft = residual_and_ft(t, ox, oy, oz, dx, dy, dz)
        ft_nz = xp.abs(ft) > 1e-12
        ft_safe = xp.where(ft_nz, ft, 1.0)
        t = xp.where(ft_nz, t - f_val / ft_safe, t)
    return t


def intersect_asphere(
    X: Any,
    d: Any,
    c: Any,
    kappa: Any,
    coeffs: Sequence[Any] = (),
    *,
    newton_steps: int = 8,
    allow_backward: bool = True,
) -> tuple[Any, Any, Any]:
    """Intersect ray(s) with an even rotational asphere with exact implicit 1st & 2nd AD.

    Initializes at the osculating conic hit, converges the root in detached
    coordinates (zero reverse-mode tape for the solver loop), and performs two
    implicit Newton polish steps so ``grad``, ``jacobian``, and ``hessian``
    match the exact implicit-function theorem formulas on Autograd and JAX.
    """
    X_arr = _as_array(X)
    d_arr = _as_array(d)
    ox, oy, oz = 1.0 * X_arr[..., 0], 1.0 * X_arr[..., 1], 1.0 * X_arr[..., 2]
    dx, dy, dz = 1.0 * d_arr[..., 0], 1.0 * d_arr[..., 1], 1.0 * d_arr[..., 2]
    coeff_tuple = tuple(coeffs)

    # Detached primal solve (no AD tape across unrolled Newton iterations).
    ox_p = _stop_gradient(ox)
    oy_p = _stop_gradient(oy)
    oz_p = _stop_gradient(oz)
    dx_p = _stop_gradient(dx)
    dy_p = _stop_gradient(dy)
    dz_p = _stop_gradient(dz)
    c_p = _stop_gradient(c)
    kappa_p = _stop_gradient(kappa)
    coeffs_p = _as_tuple_stop(coeff_tuple)

    t_p, _ = _solve_conic_raw(c_p, kappa_p, ox_p, oy_p, oz_p, dx_p, dy_p, dz_p)
    for _ in range(newton_steps):
        xp_cur = ox_p + t_p * dx_p
        yp_cur = oy_p + t_p * dy_p
        zp_cur = oz_p + t_p * dz_p
        sag_p, hx_p, hy_p = asphere_sag_and_grad(xp_cur, yp_cur, c_p, kappa_p, coeffs_p)
        f_p = zp_cur - sag_p
        ft_p = dz_p - hx_p * dx_p - hy_p * dy_p
        ft_nz = xp.abs(ft_p) > 1e-12
        ft_safe = xp.where(ft_nz, ft_p, 1.0)
        t_p = xp.where(ft_nz, t_p - f_p / ft_safe, t_p)

    def _res_ft(t_val, x0, y0, z0, vx, vy, vz):
        xh = x0 + t_val * vx
        yh = y0 + t_val * vy
        zh = z0 + t_val * vz
        sag, hx, hy = asphere_sag_and_grad(xh, yh, c, kappa, coeff_tuple)
        return zh - sag, vz - hx * vx - hy * vy

    # Two implicit polish steps from stopped t_p: exact value, 1st, and 2nd derivs.
    t = _implicit_polish_2(t_p, ox, oy, oz, dx, dy, dz, _res_ft)

    X_hit = X_arr + _expand_last(t) * d_arr
    x_hit, y_hit, z_hit = X_hit[..., 0], X_hit[..., 1], X_hit[..., 2]
    sag_f, hx_f, hy_f = asphere_sag_and_grad(x_hit, y_hit, c, kappa, coeff_tuple)
    f_final = z_hit - sag_f
    ft_final = dz - hx_f * dx - hy_f * dy
    r2 = x_hit * x_hit + y_hit * y_hit
    radicand = 1.0 - (1.0 + kappa) * c * c * r2
    valid = (radicand >= 0.0) & (xp.abs(f_final) < 1e-7) & (xp.abs(ft_final) > 1e-12)
    if not allow_backward:
        valid = valid & (t >= 0.0)
    return t, X_hit, valid


def intersect_implicit_surface(
    X: Any,
    d: Any,
    t_init: Any,
    height_fn: Any,
    normal_fn: Any,
    *,
    allow_backward: bool = True,
) -> tuple[Any, Any, Any]:
    """Attach exact implicit 1st & 2nd derivatives to a converged hit ``t_init`` on ``z = height_fn(x, y)``."""
    X_arr = _as_array(X)
    d_arr = _as_array(d)
    ox, oy, oz = 1.0 * X_arr[..., 0], 1.0 * X_arr[..., 1], 1.0 * X_arr[..., 2]
    dx, dy, dz = 1.0 * d_arr[..., 0], 1.0 * d_arr[..., 1], 1.0 * d_arr[..., 2]

    def _res_ft(t_val, x0, y0, z0, vx, vy, vz):
        xh = x0 + t_val * vx
        yh = y0 + t_val * vy
        zh = z0 + t_val * vz
        h = height_fn(xh, yh)
        n_vec = normal_fn(xh, yh)
        nz = n_vec[..., 2]
        nz_safe = xp.where(xp.abs(nz) > 1e-12, nz, 1.0)
        ft = (n_vec[..., 0] * vx + n_vec[..., 1] * vy + nz * vz) / nz_safe
        return zh - h, ft

    t = _implicit_polish_2(t_init, ox, oy, oz, dx, dy, dz, _res_ft)
    X_hit = X_arr + _expand_last(t) * d_arr
    f_final, ft_final = _res_ft(t, ox, oy, oz, dx, dy, dz)
    valid = (xp.abs(f_final) < 1e-7) & (xp.abs(ft_final) > 1e-12)
    if not allow_backward:
        valid = valid & (t >= 0.0)
    return t, X_hit, valid


# ---------------------------------------------------------------------------
# Vector Snell reflection and refraction (zero trigonometry)
# ---------------------------------------------------------------------------


def snell_vector(
    d: Any,
    N: Any,
    n1: Any,
    n2: Any,
) -> tuple[Any, Any, Any]:
    """Trigonometry-free 3D vector Snell reflection and refraction.

    Parameters
    ----------
    d : array_like, shape (..., 3)
        Unit incident direction.
    N : array_like, shape (..., 3)
        Unit surface normal (oriented automatically along ``d`` so ``c = d . N_eff >= 0``).
    n1, n2 : float or array_like
        Incident and transmitted refractive indices.

    Returns
    -------
    d_t, d_r, tir
        Unit refracted direction (falls back to ``d_r`` on TIR for AD safety),
        unit reflected direction, and boolean TIR mask (``Delta <= 0``).
    """
    d_arr = _as_array(d)
    N_arr = _as_array(N)
    n_norm_sq = _dot(N_arr, N_arr, keepdims=True)
    N_unit = N_arr / xp.sqrt(xp.where(n_norm_sq > 0.0, n_norm_sq, 1.0))

    c_raw = _dot(d_arr, N_unit, keepdims=True)
    flip = xp.where(c_raw >= 0.0, 1.0, -1.0)
    N_eff = flip * N_unit
    c = flip * c_raw

    d_r = d_arr - 2.0 * c * N_eff
    mu = n1 / n2
    delta = 1.0 - (mu * mu) * (1.0 - c * c)
    tir = delta <= 0.0
    delta_safe = xp.where(tir, 1.0, delta)
    sqrt_delta = xp.where(tir, 0.0, xp.sqrt(delta_safe))
    d_t_raw = mu * d_arr + (sqrt_delta - mu * c) * N_eff
    d_t = xp.where(tir, d_r, d_t_raw)
    return d_t, d_r, tir[..., 0]


# ---------------------------------------------------------------------------
# Phase-mask deflection
# ---------------------------------------------------------------------------


def ray_mask_deflect(
    d: Any,
    n: Any,
    wavelength: Any,
    grad_phi_x: Any,
    grad_phi_y: Any,
) -> tuple[Any, Any]:
    """Deflect ray direction(s) by local phase gradient ``Delta k_perp = grad_perp phi``.

    Returns ``(d_out, valid)`` with ``dz`` renormalized to unit length while
    preserving propagation sign; rays pushed beyond the light cone
    (``dx^2 + dy^2 >= 1``) are marked invalid with ``dz = 0``.
    """
    d_arr = _as_array(d)
    k_mag = (2.0 * np.pi * n) / wavelength
    dx_new = d_arr[..., 0] + grad_phi_x / k_mag
    dy_new = d_arr[..., 1] + grad_phi_y / k_mag
    dz_old = d_arr[..., 2]

    d_perp_sq = dx_new * dx_new + dy_new * dy_new
    valid = d_perp_sq < 1.0
    rad_safe = xp.where(valid, 1.0 - d_perp_sq, 1.0)
    dz_sign = xp.where(dz_old >= 0.0, 1.0, -1.0)
    dz_new = xp.where(valid, dz_sign * xp.sqrt(rad_safe), 0.0)
    d_out = xp.stack([dx_new, dy_new, dz_new], axis=-1)
    return d_out, valid


def diffraction_order_deflect(
    d: Any,
    n: Any,
    wavelength: Any | None,
    period: Any,
    order: int,
    reflective: bool,
) -> tuple[Any, Any]:
    """Deflect ray direction(s) in a 1D grating frame via the exact 3D grating equation.

    Grooves run along ``y`` and periodicity along ``x`` with normal along ``z``.
    Works for light arriving from either side (``dz > 0`` or ``dz < 0``).
    Non-propagating (evanescent) orders are marked ``valid = False`` with ``dz = 0``.
    """
    d_arr = _as_array(d)
    sx_in = d_arr[..., 0]
    sy_in = d_arr[..., 1]
    sz_in = d_arr[..., 2]

    shift = 0.0 * (sx_in + period) if order == 0 else (order * wavelength) / (n * period)
    sx_out = sx_in + shift
    sy_out = sy_in
    sz_out_sq = 1.0 - sx_out * sx_out - sy_out * sy_out
    valid = sz_out_sq > 0.0
    rad_safe = xp.where(valid, sz_out_sq, 1.0)
    sz_sign = xp.where(sz_in >= 0.0, -1.0 if reflective else 1.0, 1.0 if reflective else -1.0)
    sz_out = xp.where(valid, sz_sign * xp.sqrt(rad_safe), 0.0)
    d_out = xp.stack([sx_out, sy_out, sz_out], axis=-1)
    return d_out, valid
