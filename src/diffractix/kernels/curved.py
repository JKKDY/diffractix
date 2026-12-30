"""Curved-surface wave propagation and LPIA weighted interface kernels (Core Invariant C6).

Implements:
- Jacobi-Anger + 2D FFT evaluation and exact Hermitian adjoint (DTO fixed order ``L``)
- Dispatched curved-surface evaluator (Jacobi-Anger vs 3D Type-3 NUFFT)
- LPIA validity metrics (``eta_kappa``, ``mu_g``, ``mu_t``)
- LPIA weighted curved refraction/reflection producing paired boundary traces
  ``(E_b, H_b)`` or ``(U_b, D_b)`` with shared CUR/ACA spectral-to-surface skeletons
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import jv as _scipy_jv

from diffractix.backend import current_backend, custom_vjp, require, xp
from diffractix.kernels.fresnel import _outgoing_sqrt, bare_fresnel_cartesian
from diffractix.kernels.nufft import nufft3d_type3, nufft3d_type3_adjoint, plan_nufft3d_type3
from diffractix.kernels.observables import Z_VAC
from diffractix.kernels.phase import reduced_phasor
from diffractix.kernels.planar import fft2_scaled, ifft2_scaled

_TWO_PI = float(2.0 * np.pi)


# ---------------------------------------------------------------------------
# Helpers: concrete scalar extraction, surface derivatives, Bessel J_l stack
# ---------------------------------------------------------------------------


def _concrete_float(value: Any) -> float:
    return float(np.asarray(value))


def _is_identity_rotation(R: Any | None, tol: float = 1e-13) -> bool:
    if R is None:
        return True
    try:
        r_np = np.asarray(R, dtype=np.float64)
    except Exception:
        return False
    return bool(np.allclose(r_np, np.eye(3, dtype=np.float64), atol=tol, rtol=0.0))


def _is_zero_vec(v: Any | None, tol: float = 1e-15) -> bool:
    if v is None:
        return True
    try:
        v_np = np.asarray(v, dtype=np.float64)
    except Exception:
        return False
    return bool(np.all(np.abs(v_np) <= tol))


def _fd_grad_2d(f: Any, dx: float, dy: float) -> tuple[Any, Any]:
    """Differentiable second-order finite-difference gradient ``(df/dx, df/dy)`` on a 2D grid."""
    ny, nx = int(f.shape[-2]), int(f.shape[-1])
    if nx >= 3:
        mid_x = (f[..., :, 2:] - f[..., :, :-2]) / (2.0 * dx)
        left_x = (-3.0 * f[..., :, 0:1] + 4.0 * f[..., :, 1:2] - f[..., :, 2:3]) / (2.0 * dx)
        right_x = (3.0 * f[..., :, -1:] - 4.0 * f[..., :, -2:-1] + f[..., :, -3:-2]) / (2.0 * dx)
        fx = xp.concatenate([left_x, mid_x, right_x], axis=-1)
    elif nx == 2:
        diff_x = (f[..., :, 1:2] - f[..., :, 0:1]) / dx
        fx = xp.concatenate([diff_x, diff_x], axis=-1)
    else:
        fx = 0.0 * f

    if ny >= 3:
        mid_y = (f[..., 2:, :] - f[..., :-2, :]) / (2.0 * dy)
        top_y = (-3.0 * f[..., 0:1, :] + 4.0 * f[..., 1:2, :] - f[..., 2:3, :]) / (2.0 * dy)
        bot_y = (3.0 * f[..., -1:, :] - 4.0 * f[..., -2:-1, :] + f[..., -3:-2, :]) / (2.0 * dy)
        fy = xp.concatenate([top_y, mid_y, bot_y], axis=-2)
    elif ny == 2:
        diff_y = (f[..., 1:2, :] - f[..., 0:1, :]) / dy
        fy = xp.concatenate([diff_y, diff_y], axis=-2)
    else:
        fy = 0.0 * f
    return fx, fy


def _bessel_j_stack(z: Any, order: int) -> Any:
    """Return ``[J_0(z), J_1(z), ..., J_order(z)]`` of shape ``(order + 1, *z.shape)``."""
    if current_backend() == "jax":
        import math
        from jax.scipy.special import bessel_jn

        # jax.scipy.special.bessel_jn uses Miller backward recurrence which overflows to NaN
        # for small |z| (e.g. |z| < 0.1 with n_iter=60). Use exact power series for |z| < 0.5
        # and bessel_jn(|z|) with (-1)^ell parity for |z| >= 0.5.
        z_abs = xp.abs(z)
        small = z_abs < 0.5
        z_safe = xp.where(small, 1.0, z_abs)
        n_iter = max(60, int(order) + 60)
        large_pos = bessel_jn(z_safe, v=int(order), n_iter=n_iter)
        # Apply parity J_ell(-z) = (-1)^ell J_ell(z) for negative z
        neg = z < 0.0
        ell_idx = xp.arange(int(order) + 1)
        odd_mask = (ell_idx % 2) == 1
        parity_sign = xp.where(
            odd_mask.reshape((-1,) + (1,) * z.ndim) & neg[None, ...],
            -1.0,
            1.0,
        )
        large_vals = parity_sign * large_pos

        # Exact power series for |z| < 0.5 (12 terms -> < 1e-16 truncation error)
        z_small = xp.where(small, z, 0.0)
        half_z = 0.5 * z_small
        neg_q = -(half_z * half_z)
        series_list = []
        half_pow = xp.ones_like(z_small)
        for ell in range(int(order) + 1):
            term = half_pow / float(math.factorial(ell))
            acc = term
            for k in range(1, 13):
                term = term * neg_q / float(k * (k + ell))
                acc = acc + term
            series_list.append(acc)
            half_pow = half_pow * half_z
        small_vals = xp.stack(series_list, axis=0)
        return xp.where(small[None, ...], small_vals, large_vals)

    orders = np.arange(int(order) + 1, dtype=np.float64)

    def _primal(z_a: Any) -> Any:
        z_np = np.asarray(z_a, dtype=np.float64)
        return _scipy_jv(orders.reshape((-1,) + (1,) * z_np.ndim), z_np[None, ...])

    def _fwd(z_a: Any) -> tuple[Any, Any]:
        z_np = np.asarray(z_a, dtype=np.float64)
        vals = _scipy_jv(orders.reshape((-1,) + (1,) * z_np.ndim), z_np[None, ...])
        return vals, (z_np, vals)

    def _bwd(res: Any, g_vals: Any) -> tuple[Any]:
        z_np, vals = res
        j_next = _scipy_jv(float(order + 1), z_np)[None, ...]
        if order == 0:
            deriv = -vals[1:2] if vals.shape[0] > 1 else -j_next
        else:
            j_prev = np.concatenate([-vals[1:2], vals[:-1]], axis=0)
            j_plus = np.concatenate([vals[1:], j_next], axis=0)
            deriv = 0.5 * (j_prev - j_plus)
        return (np.sum(np.asarray(g_vals) * deriv, axis=0),)

    return custom_vjp(_primal, _fwd, _bwd)(z)


def jacobi_anger_order(b: float, tol: float = 1e-12) -> int:
    """Smallest order ``L >= ceil(b)`` satisfying ``2 * sum_{ell > L} |J_ell(b)| <= tol``."""
    b_abs = abs(float(b))
    if b_abs <= 1e-15:
        return 0
    order = max(1, int(np.ceil(b_abs)))
    # Bound the tail using explicit terms up to order + 80 (super-exponential decay).
    while True:
        ell_tail = np.arange(order + 1, order + 81, dtype=np.float64)
        tail = float(2.0 * np.sum(np.abs(_scipy_jv(ell_tail, b_abs))))
        if tail <= float(tol):
            return order
        order += 1
        if order > 4000:
            raise ValueError(f"Jacobi-Anger order exceeded 4000 for b={b_abs}, tol={tol}.")


def _ja_parameters(
    kx: Any,
    ky: Any,
    k: Any,
    h: Any,
    *,
    h_c: float | None,
    delta_h: float | None,
    kz_c: float | None,
    delta_k: float | None,
    order: int | None,
    tol: float,
) -> tuple[Any, Any, float, float, float, float, int]:
    """Compute propagating ``(kz, mask)`` and frozen centering/order parameters."""
    nu_sq = kx * kx + ky * ky
    rad = k * k - nu_sq
    mask = rad > 0.0
    kz = xp.where(mask, xp.sqrt(xp.where(mask, rad, 1.0)), k)

    if h_c is None or delta_h is None:
        h_np = np.asarray(h, dtype=np.float64)
        h_min, h_max = float(np.min(h_np)), float(np.max(h_np))
        hc_val = 0.5 * (h_min + h_max) if h_c is None else float(h_c)
        dh_val = 0.5 * (h_max - h_min) if delta_h is None else float(delta_h)
    else:
        hc_val = float(h_c)
        dh_val = float(delta_h)

    if kz_c is None or delta_k is None:
        kz_np = np.asarray(kz, dtype=np.float64)
        mask_np = np.asarray(mask, dtype=bool)
        if np.any(mask_np):
            kz_act = kz_np[mask_np]
            k_min, k_max = float(np.min(kz_act)), float(np.max(kz_act))
        else:
            k_min = k_max = float(np.asarray(k))
        kzc_val = 0.5 * (k_min + k_max) if kz_c is None else float(kz_c)
        dk_val = 0.5 * (k_max - k_min) if delta_k is None else float(delta_k)
    else:
        kzc_val = float(kz_c)
        dk_val = float(delta_k)

    b_val = dk_val * dh_val
    ord_val = jacobi_anger_order(b_val, tol=tol) if order is None else int(order)
    return kz, mask, hc_val, dh_val, kzc_val, dk_val, ord_val


# ---------------------------------------------------------------------------
# Jacobi-Anger + 2D FFT forward and exact Hermitian adjoint
# ---------------------------------------------------------------------------


def eval_jacobi_anger(
    psi_k: Any,
    kx: Any,
    ky: Any,
    k: Any,
    h: Any,
    dx: float,
    dy: float,
    *,
    x0: float = 0.0,
    y0: float = 0.0,
    carrier: Any = 0.0,
    h_c: float | None = None,
    delta_h: float | None = None,
    kz_c: float | None = None,
    delta_k: float | None = None,
    order: int | None = None,
    tol: float = 1e-12,
) -> tuple[Any, Any]:
    """Evaluate aligned curved surface field via Chebyshev-Bessel Jacobi-Anger + 2D FFTs.

    Pass explicit fixed ``(h_c, delta_h, kz_c, delta_k, order)`` during AD line
    searches (DTO rule, §2.3 item 2) so expansion order ``L`` never jumps
    discontinuously; Chebyshev polynomials differentiate smoothly via
    ``T_l'(s) = l U_{l-1}(s)``.
    """
    require(xp.all(k > 0.0), "Wavenumber k must be positive.")
    kz, mask, hc_val, dh_val, kzc_val, dk_val, ord_val = _ja_parameters(
        kx, ky, k, h, h_c=h_c, delta_h=delta_h, kz_c=kz_c, delta_k=delta_k, order=order, tol=tol
    )
    new_carrier = carrier + kzc_val * hc_val
    post_x, new_carrier = reduced_phasor(kzc_val * h, new_carrier)

    if dh_val <= 1e-15 or ord_val == 0:
        # Flat or constant-height slice: exact single 2D FFT.
        ph_k, _ = reduced_phasor((kz - kzc_val) * hc_val, 0.0)
        spec = xp.where(mask, psi_k * ph_k, 0.0)
        return post_x * ifft2_scaled(spec, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0), new_carrier

    if dk_val <= 1e-15:
        spec = xp.where(mask, psi_k, 0.0)
        return post_x * ifft2_scaled(spec, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0), new_carrier

    t = (kz - kzc_val) / dk_val
    s = (h - hc_val) / dh_val
    b_val = dk_val * dh_val

    pre_k, _ = reduced_phasor(dk_val * hc_val * t, 0.0)
    base_k = xp.where(mask, pre_k * psi_k, 0.0)
    jv_all = _bessel_j_stack(b_val * t, ord_val)

    # 3-term Chebyshev recurrence T_l(s) = 2 s T_{l-1}(s) - T_{l-2}(s) (C^infty w.r.t. s).
    t_prev = xp.ones_like(s)
    acc = t_prev * ifft2_scaled(jv_all[0] * base_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)

    if ord_val >= 1:
        t_cur = s
        acc = acc + t_cur * ifft2_scaled((2.0j * jv_all[1]) * base_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
        i_pow = 1j
        for ell in range(2, ord_val + 1):
            t_next = 2.0 * s * t_cur - t_prev
            i_pow = i_pow * 1j
            weight_k = (2.0 * i_pow) * jv_all[ell]
            acc = acc + t_next * ifft2_scaled(weight_k * base_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
            t_prev, t_cur = t_cur, t_next

    return post_x * acc, new_carrier


def adj_jacobi_anger(
    y_field: Any,
    kx: Any,
    ky: Any,
    k: Any,
    h: Any,
    dx: float,
    dy: float,
    *,
    x0: float = 0.0,
    y0: float = 0.0,
    carrier: Any = 0.0,
    h_c: float | None = None,
    delta_h: float | None = None,
    kz_c: float | None = None,
    delta_k: float | None = None,
    order: int | None = None,
    tol: float = 1e-12,
) -> Any:
    """Exact discrete Hermitian adjoint of ``eval_jacobi_anger`` with respect to ``psi_k``.

    Satisfies ``sum(conj(eval_jacobi_anger(psi_k)[0]) * y) == sum(conj(psi_k) * adj_jacobi_anger(y))``
    to float64 machine precision for matching ``(h_c, delta_h, kz_c, delta_k, order, carrier)``.
    """
    require(xp.all(k > 0.0), "Wavenumber k must be positive.")
    ny, nx = int(y_field.shape[-2]), int(y_field.shape[-1])
    inv_adj_scale = 1.0 / (float(nx * ny) * (dx * dy) * (dx * dy))

    kz, mask, hc_val, dh_val, kzc_val, dk_val, ord_val = _ja_parameters(
        kx, ky, k, h, h_c=h_c, delta_h=delta_h, kz_c=kz_c, delta_k=delta_k, order=order, tol=tol
    )
    new_carrier = carrier + kzc_val * hc_val
    post_x, _ = reduced_phasor(kzc_val * h, new_carrier)
    y_demod = xp.conj(post_x) * y_field

    def _fft_adj(arr: Any) -> Any:
        return fft2_scaled(arr, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0) * inv_adj_scale

    if dh_val <= 1e-15 or ord_val == 0:
        ph_k, _ = reduced_phasor((kz - kzc_val) * hc_val, 0.0)
        return xp.where(mask, xp.conj(ph_k) * _fft_adj(y_demod), 0.0)

    if dk_val <= 1e-15:
        return xp.where(mask, _fft_adj(y_demod), 0.0)

    t = (kz - kzc_val) / dk_val
    s = (h - hc_val) / dh_val
    b_val = dk_val * dh_val

    pre_k, _ = reduced_phasor(dk_val * hc_val * t, 0.0)
    pre_k_conj = xp.conj(pre_k)
    jv_all = _bessel_j_stack(b_val * t, ord_val)

    t_prev = xp.ones_like(s)
    acc = jv_all[0] * _fft_adj(t_prev * y_demod)

    if ord_val >= 1:
        t_cur = s
        acc = acc + (-2.0j * jv_all[1]) * _fft_adj(t_cur * y_demod)
        minus_i_pow = -1j
        for ell in range(2, ord_val + 1):
            t_next = 2.0 * s * t_cur - t_prev
            minus_i_pow = minus_i_pow * (-1j)
            acc = acc + (2.0 * minus_i_pow * jv_all[ell]) * _fft_adj(t_next * y_demod)
            t_prev, t_cur = t_cur, t_next

    return xp.where(mask, pre_k_conj * acc, 0.0)


# ---------------------------------------------------------------------------
# Dispatched curved-surface evaluator (Jacobi-Anger vs 3D Type-3 NUFFT)
# ---------------------------------------------------------------------------


def _choose_curved_method(
    b_val: float,
    is_aligned: bool,
    n_reuse: int,
    has_uniform_grid: bool,
) -> str:
    """Apply §3.4 calibrated dispatch between Jacobi-Anger and 3D Type-3 NUFFT."""
    if not is_aligned or not has_uniform_grid:
        return "nufft3d_type3"
    if b_val <= 40.0 or n_reuse >= 15:
        return "jacobi_anger"
    if n_reuse <= 1 and b_val >= 80.0:
        return "nufft3d_type3"
    return "jacobi_anger" if b_val <= 120.0 else "nufft3d_type3"


def _surface_points(x: Any, y: Any, h: Any, r0: Any | None, R: Any | None) -> tuple[Any, Any, Any]:
    """Compute 3D surface coordinates ``g(x, y) = r0 + R [x, y, h(x, y)]^T``."""
    X = x[None, :] if xp.ndim(x) == 1 else x
    Y = y[:, None] if xp.ndim(y) == 1 else y
    if xp.ndim(x) == 1 and xp.ndim(y) == 1:
        X = xp.broadcast_to(X, h.shape)
        Y = xp.broadcast_to(Y, h.shape)
    if R is None:
        gx, gy, gz = X, Y, h
    else:
        gx = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * h
        gy = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * h
        gz = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * h
    if r0 is not None:
        gx = gx + r0[0]
        gy = gy + r0[1]
        gz = gz + r0[2]
    return gx, gy, gz


def _infer_dk(kx: Any, ky: Any) -> tuple[Any, Any]:
    ny_k, nx_k = int(kx.shape[-2]), int(kx.shape[-1])
    dkx = xp.abs(kx[0, 1] - kx[0, 0]) if nx_k > 1 else _TWO_PI
    dky = xp.abs(ky[1, 0] - ky[0, 0]) if ny_k > 1 else _TWO_PI
    return dkx, dky


def eval_curved_surface(
    psi_k: Any,
    kx: Any,
    ky: Any,
    k: Any,
    x: Any,
    y: Any,
    h: Any,
    *,
    r0: Any | None = None,
    R: Any | None = None,
    dx: float | None = None,
    dy: float | None = None,
    x0: float = 0.0,
    y0: float = 0.0,
    carrier: Any = 0.0,
    n_reuse: int = 1,
    h_c: float | None = None,
    delta_h: float | None = None,
    kz_c: float | None = None,
    delta_k: float | None = None,
    order: int | None = None,
    method: str | None = None,
    tol: float = 1e-12,
    max_nufft_grid: int = 4_000_000,
) -> tuple[Any, Any, dict[str, Any]]:
    """Evaluate angular spectrum ``psi_k`` on a curved surface ``g(x, y)`` per §3.4."""
    require(xp.all(k > 0.0), "Wavenumber k must be positive.")
    is_aligned = _is_identity_rotation(R) and _is_zero_vec(r0)
    has_uniform_grid = (
        dx is not None
        and dy is not None
        and tuple(h.shape) == tuple(kx.shape)
    )
    kz, mask, hc_val, dh_val, kzc_val, dk_val, ord_val = _ja_parameters(
        kx, ky, k, h, h_c=h_c, delta_h=delta_h, kz_c=kz_c, delta_k=delta_k, order=order, tol=tol
    )
    b_val = dk_val * dh_val
    chosen = (
        method
        if method is not None
        else _choose_curved_method(b_val, is_aligned, int(n_reuse), has_uniform_grid)
    )

    if chosen == "jacobi_anger":
        if not (is_aligned and has_uniform_grid):
            raise ValueError("jacobi_anger requires an aligned surface on a matching uniform grid.")
        out, new_carrier = eval_jacobi_anger(
            psi_k,
            kx,
            ky,
            k,
            h,
            float(dx),
            float(dy),
            x0=x0,
            y0=y0,
            carrier=carrier,
            h_c=hc_val,
            delta_h=dh_val,
            kz_c=kzc_val,
            delta_k=dk_val,
            order=ord_val,
            tol=tol,
        )
        return out, new_carrier, {"method": "jacobi_anger", "b": b_val, "order": ord_val}

    gx, gy, gz = _surface_points(x, y, h, r0, R)
    dkx_val, dky_val = _infer_dk(kx, ky)
    scale = (dkx_val * dky_val) / (_TWO_PI * _TWO_PI)

    r0_z = 0.0 if r0 is None else r0[2]
    new_carrier = carrier + k * r0_z
    # Subtract carrier shift from target z before evaluation for float64 phase accuracy.
    gz_rel = gz - r0_z
    k_phase, _ = reduced_phasor((kz - k) * r0_z, 0.0) if not _is_zero_vec(r0) else (1.0, 0.0)
    spec = xp.where(mask, scale * k_phase * psi_k, 0.0)

    kx_f = xp.reshape(kx, (-1,))
    ky_f = xp.reshape(ky, (-1,))
    kz_f = xp.reshape(kz, (-1,))
    gx_f = xp.reshape(gx, (-1,))
    gy_f = xp.reshape(gy, (-1,))
    gz_f = xp.reshape(gz_rel, (-1,))
    c_f = xp.reshape(spec, spec.shape[:-2] + (-1,))

    plan = plan_nufft3d_type3(kx_f, ky_f, kz_f, gx_f, gy_f, gz_f, tol=tol, max_grid=max_nufft_grid)
    out_f = nufft3d_type3(kx_f, ky_f, kz_f, c_f, gx_f, gy_f, gz_f, isign=1, tol=tol, plan=plan)
    out = xp.reshape(out_f, spec.shape[:-2] + h.shape)
    return out, new_carrier, {
        "method": "nufft3d_type3",
        "b": b_val,
        "use_direct": bool(plan["use_direct"]),
        "grid_size": int(plan["grid_size"]),
    }


def adj_curved_surface(
    y_field: Any,
    kx: Any,
    ky: Any,
    k: Any,
    x: Any,
    y: Any,
    h: Any,
    *,
    r0: Any | None = None,
    R: Any | None = None,
    dx: float | None = None,
    dy: float | None = None,
    x0: float = 0.0,
    y0: float = 0.0,
    carrier: Any = 0.0,
    n_reuse: int = 1,
    h_c: float | None = None,
    delta_h: float | None = None,
    kz_c: float | None = None,
    delta_k: float | None = None,
    order: int | None = None,
    method: str | None = None,
    tol: float = 1e-12,
    max_nufft_grid: int = 4_000_000,
) -> Any:
    """Exact discrete Hermitian adjoint of ``eval_curved_surface`` with respect to ``psi_k``."""
    require(xp.all(k > 0.0), "Wavenumber k must be positive.")
    is_aligned = _is_identity_rotation(R) and _is_zero_vec(r0)
    has_uniform_grid = (
        dx is not None
        and dy is not None
        and tuple(h.shape) == tuple(kx.shape)
    )
    kz, mask, hc_val, dh_val, kzc_val, dk_val, ord_val = _ja_parameters(
        kx, ky, k, h, h_c=h_c, delta_h=delta_h, kz_c=kz_c, delta_k=delta_k, order=order, tol=tol
    )
    b_val = dk_val * dh_val
    chosen = (
        method
        if method is not None
        else _choose_curved_method(b_val, is_aligned, int(n_reuse), has_uniform_grid)
    )

    if chosen == "jacobi_anger":
        return adj_jacobi_anger(
            y_field,
            kx,
            ky,
            k,
            h,
            float(dx),
            float(dy),
            x0=x0,
            y0=y0,
            carrier=carrier,
            h_c=hc_val,
            delta_h=dh_val,
            kz_c=kzc_val,
            delta_k=dk_val,
            order=ord_val,
            tol=tol,
        )

    gx, gy, gz = _surface_points(x, y, h, r0, R)
    dkx_val, dky_val = _infer_dk(kx, ky)
    scale = (dkx_val * dky_val) / (_TWO_PI * _TWO_PI)

    r0_z = 0.0 if r0 is None else r0[2]
    gz_rel = gz - r0_z
    k_phase, _ = reduced_phasor((kz - k) * r0_z, 0.0) if not _is_zero_vec(r0) else (1.0, 0.0)

    kx_f = xp.reshape(kx, (-1,))
    ky_f = xp.reshape(ky, (-1,))
    kz_f = xp.reshape(kz, (-1,))
    gx_f = xp.reshape(gx, (-1,))
    gy_f = xp.reshape(gy, (-1,))
    gz_f = xp.reshape(gz_rel, (-1,))
    y_f = xp.reshape(y_field, y_field.shape[:-2] + (-1,))

    plan = plan_nufft3d_type3(kx_f, ky_f, kz_f, gx_f, gy_f, gz_f, tol=tol, max_grid=max_nufft_grid)
    raw_f = nufft3d_type3_adjoint(kx_f, ky_f, kz_f, y_f, gx_f, gy_f, gz_f, isign=1, tol=tol, plan=plan)
    raw = xp.reshape(raw_f, y_field.shape[:-2] + kx.shape)
    return xp.where(mask, xp.conj(scale * k_phase) * raw, 0.0)


# ---------------------------------------------------------------------------
# LPIA validity metrics and shared-skeleton CUR/ACA weighted refraction/reflection
# ---------------------------------------------------------------------------


def _surface_normal_and_curvatures(
    h: Any,
    dx: float,
    dy: float,
    R: Any | None,
    *,
    hx: Any | None = None,
    hy: Any | None = None,
    hxx: Any | None = None,
    hxy: Any | None = None,
    hyy: Any | None = None,
) -> tuple[Any, Any]:
    """Return unit normal ``N`` of shape ``(Ny, Nx, 3)`` and ``max_abs_kappa`` scalar."""
    if hx is None or hy is None:
        fx, fy = _fd_grad_2d(h, dx, dy)
        hx = fx if hx is None else hx
        hy = fy if hy is None else hy
    if hxx is None or hxy is None:
        fxx, fxy = _fd_grad_2d(hx, dx, dy)
        hxx = fxx if hxx is None else hxx
        hxy = fxy if hxy is None else hxy
    if hyy is None:
        _, fyy = _fd_grad_2d(hy, dx, dy)
        hyy = fyy

    j_sq = 1.0 + hx * hx + hy * hy
    j_g = xp.sqrt(j_sq)
    nx_l, ny_l, nz_l = -hx / j_g, -hy / j_g, 1.0 / j_g
    if R is None:
        N = xp.stack([nx_l, ny_l, nz_l], axis=-1)
    else:
        N = xp.stack(
            [
                R[0, 0] * nx_l + R[0, 1] * ny_l + R[0, 2] * nz_l,
                R[1, 0] * nx_l + R[1, 1] * ny_l + R[1, 2] * nz_l,
                R[2, 0] * nx_l + R[2, 1] * ny_l + R[2, 2] * nz_l,
            ],
            axis=-1,
        )

    # First & second fundamental forms of z = h(x, y).
    E = 1.0 + hx * hx
    F = hx * hy
    G = 1.0 + hy * hy
    L = hxx / j_g
    M = hxy / j_g
    Nf = hyy / j_g
    mean_H = (E * Nf - 2.0 * F * M + G * L) / (2.0 * j_sq)
    gauss_K = (L * Nf - M * M) / j_sq
    disc = xp.maximum(0.0, mean_H * mean_H - gauss_K)
    abs_k1 = xp.abs(mean_H) + xp.sqrt(disc)
    max_abs_kappa = xp.max(abs_k1)
    return N, max_abs_kappa


def lpia_validity_metrics(
    kx: Any,
    ky: Any,
    k_i: Any,
    k_t: Any,
    N: Any,
    max_abs_kappa: Any,
    *,
    mask: Any | None = None,
    tau_kappa_lpia: float = 0.15,
) -> dict[str, Any]:
    """Compute §3.6 LPIA validity metrics ``(eta_kappa, mu_g, mu_t)`` over active pairs.

    ``N`` has shape ``(M_s, 3)`` or ``(Ny, Nx, 3)`` oriented into the transmitted medium.
    """
    nu_sq = kx * kx + ky * ky
    rad_i = k_i * k_i - nu_sq
    act_mask = (rad_i > 0.0) if mask is None else ((rad_i > 0.0) & mask)
    kz_i = xp.sqrt(xp.where(act_mask, rad_i, 1.0))

    n_flat = xp.reshape(N, (-1, 3))
    k_vec = xp.stack(
        [
            xp.reshape(kx, (-1,)),
            xp.reshape(ky, (-1,)),
            xp.reshape(kz_i, (-1,)),
        ],
        axis=-1,
    )
    act_flat = xp.reshape(act_mask, (-1,))

    k_i_abs = xp.abs(k_i)
    k_t_abs = xp.abs(k_t)
    eta_kappa = (_TWO_PI * max_abs_kappa) / xp.minimum(k_i_abs, k_t_abs)

    # K0 = N . k_i over (M_s, M_k)
    K0 = xp.matmul(n_flat, xp.transpose(k_vec))
    k_par_sq = xp.maximum(0.0, k_i * k_i - K0 * K0)
    D_t = xp.real(k_t * k_t) - k_par_sq

    if bool(np.any(np.asarray(act_flat, dtype=bool))) if current_backend() != "jax" else True:
        K0_act = K0[:, act_flat] if current_backend() != "jax" else xp.where(act_flat[None, :], K0, k_i_abs)
        Dt_act = D_t[:, act_flat] if current_backend() != "jax" else xp.where(act_flat[None, :], D_t, k_t_abs * k_t_abs)
        min_K0 = xp.min(K0_act)
        min_Dt = xp.min(Dt_act)
    else:
        min_K0 = k_i_abs
        min_Dt = k_t_abs * k_t_abs

    mu_g = min_K0 / k_i_abs
    wrong_side = min_K0 <= 0.0
    has_tir = min_Dt <= 0.0
    mu_t = xp.where(has_tir, 0.0, xp.sqrt(xp.maximum(0.0, min_Dt)) / k_t_abs)
    return {
        "eta_kappa": eta_kappa,
        "mu_g": mu_g,
        "mu_t": mu_t,
        "wrong_side": wrong_side,
        "has_tir": has_tir,
        "lpia_valid": (eta_kappa <= tau_kappa_lpia) & (~wrong_side) & (~has_tir),
    }


def _pivoted_cur(
    mat: np.ndarray,
    tol: float,
    rank_cap: int,
) -> tuple[list[int], list[int], bool]:
    """Select max-volume / complete-pivoted CUR indices on concrete matrix ``mat``."""
    n_rows, n_cols = mat.shape
    res = mat.copy()
    init_scale = float(np.max(np.abs(res)))
    if init_scale <= 1e-30:
        return [0], [0], True

    row_pivs: list[int] = []
    col_pivs: list[int] = []
    stop_abs = float(tol) * init_scale
    max_r = min(int(rank_cap), n_rows, n_cols)
    for _ in range(max_r):
        flat_idx = int(np.argmax(np.abs(res)))
        i_cur, j_cur = divmod(flat_idx, n_cols)
        pivot = res[i_cur, j_cur]
        if abs(pivot) <= stop_abs:
            if not row_pivs:
                return [0], [0], True
            return row_pivs, col_pivs, True
        row_pivs.append(i_cur)
        col_pivs.append(j_cur)
        u_col = res[:, j_cur].copy()
        v_row = res[i_cur, :].copy() / pivot
        res -= np.outer(u_col, v_row)

    converged = float(np.max(np.abs(res))) <= stop_abs
    return row_pivs, col_pivs, converged


def _build_interaction_blocks(
    n_flat: Any,
    kx: Any,
    ky: Any,
    kz_i: Any,
    n_in: Any,
    n_out: Any,
    k_vac: Any,
    z_vac: float,
    *,
    branch: str,
    polarized: bool,
) -> Any:
    """Build exact LPIA boundary-trace weight matrix ``W`` of shape ``(P, n_comp, M_s, M_k)``."""
    m_s = int(n_flat.shape[0])
    k_vec = xp.stack(
        [xp.reshape(kx, (-1,)), xp.reshape(ky, (-1,)), xp.reshape(kz_i, (-1,))],
        axis=-1,
    )
    m_k = int(k_vec.shape[0])
    n_b = n_flat[:, None, :]  # (M_s, 1, 3)
    k_b = k_vec[None, :, :]  # (1, M_k, 3)
    n_grid = xp.broadcast_to(n_b, (m_s, m_k, 3))
    k_grid = xp.broadcast_to(k_b, (m_s, m_k, 3))

    if not polarized:
        K0 = xp.sum(n_grid * k_grid, axis=-1)
        k_par_sq = xp.maximum(0.0, (n_in * k_vac) ** 2 - K0 * K0)
        kt_sq = (n_out * k_vac) ** 2
        D_t = kt_sq - k_par_sq
        K1 = _outgoing_sqrt(D_t)
        ds = xp.where(xp.abs(K0 + K1) > 1e-30, K0 + K1, 1.0)
        if branch == "transmit":
            prop_mask = xp.where(xp.real(D_t) > 0.0, 1.0, 0.0)
            c_b = prop_mask * (2.0 * K0) / ds
            d_b = 1j * K1 * c_b
        else:
            c_b = (K0 - K1) / ds
            # Reflected branch normal N_r = -N, k_r = k_par - K0*N => k_r . N_r = +K0.
            d_b = 1j * K0 * c_b
        return xp.stack([c_b, d_b], axis=0)[None, ...]  # (1, 2, M_s, M_k)

    # Polarized (P = 2): apply singularity-free bare_fresnel_cartesian to both columns of L_i.
    kz_safe = xp.where(xp.abs(kz_i) > 1e-15, kz_i, 1.0)
    kx_f = xp.reshape(kx, (-1,))
    ky_f = xp.reshape(ky, (-1,))
    kz_f = xp.reshape(kz_safe, (-1,))
    ones = xp.ones_like(kx_f)
    zeros = xp.zeros_like(kx_f)
    l_cols = (
        xp.stack([ones, zeros, -kx_f / kz_f], axis=-1),
        xp.stack([zeros, ones, -ky_f / kz_f], axis=-1),
    )
    inv_mu_omega = 1.0 / (k_vac * z_vac)
    pol_blocks = []
    for e_col in l_cols:
        e_in = xp.broadcast_to(e_col[None, :, :], (m_s, m_k, 3))
        e_t, e_r, k_t, k_r, _ = bare_fresnel_cartesian(e_in, k_grid, n_grid, n_in, n_out)
        if branch == "transmit":
            e_b = e_t
            k_out = k_t
        else:
            e_b = e_r
            k_out = k_r
        h_b = xp.cross(k_out, e_b, axis=-1) * inv_mu_omega
        # Stack 6 components: (Ex, Ey, Ez, Hx, Hy, Hz) -> (6, M_s, M_k)
        pol_blocks.append(
            xp.stack(
                [
                    e_b[..., 0], e_b[..., 1], e_b[..., 2],
                    h_b[..., 0], h_b[..., 1], h_b[..., 2],
                ],
                axis=0,
            )
        )
    return xp.stack(pol_blocks, axis=0)  # (2, 6, M_s, M_k)


def _eval_lpia_branch(
    psi_k: Any,
    kx: Any,
    ky: Any,
    n_in: Any,
    n_out: Any,
    wavelength: Any,
    x: Any,
    y: Any,
    h: Any,
    *,
    branch: str,
    hx: Any | None = None,
    hy: Any | None = None,
    hxx: Any | None = None,
    hxy: Any | None = None,
    hyy: Any | None = None,
    r0: Any | None = None,
    R: Any | None = None,
    dx: float | None = None,
    dy: float | None = None,
    x0: float = 0.0,
    y0: float = 0.0,
    carrier: Any = 0.0,
    cur_tol: float = 1e-8,
    rank_cap: int = 32,
    pivots: tuple[tuple[list[int], list[int]], ...] | None = None,
    use_cur: bool = True,
    tau_kappa_lpia: float = 0.15,
    z_vac: float = Z_VAC,
    polarized: bool | None = None,
    tol: float = 1e-12,
    max_nufft_grid: int = 4_000_000,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Shared implementation for LPIA curved refraction and reflection paired traces."""
    k_vac = _TWO_PI / wavelength
    k_i = n_in * k_vac
    k_t = n_out * k_vac
    is_pol = (psi_k.ndim == 4 and int(psi_k.shape[1]) == 2) if polarized is None else bool(polarized)

    psi_batched = psi_k[None, ...] if psi_k.ndim == (3 if is_pol else 2) else psi_k
    k_batch = int(psi_batched.shape[0])
    ny_s, nx_s = int(h.shape[-2]), int(h.shape[-1])
    dx_eff = float(dx) if dx is not None else (float(xp.abs(x[1] - x[0])) if xp.ndim(x) == 1 and x.shape[0] > 1 else 1.0)
    dy_eff = float(dy) if dy is not None else (float(xp.abs(y[1] - y[0])) if xp.ndim(y) == 1 and y.shape[0] > 1 else 1.0)

    N_grid, max_abs_kappa = _surface_normal_and_curvatures(
        h, dx_eff, dy_eff, R, hx=hx, hy=hy, hxx=hxx, hxy=hxy, hyy=hyy
    )
    nu_sq = kx * kx + ky * ky
    rad = k_i * k_i - nu_sq
    mask = rad > 0.0
    kz_i = xp.where(mask, xp.sqrt(xp.where(mask, rad, 1.0)), k_i)
    n_flat = xp.reshape(N_grid, (-1, 3))

    diag = lpia_validity_metrics(
        kx, ky, k_i, k_t, n_flat, max_abs_kappa, mask=mask, tau_kappa_lpia=tau_kappa_lpia
    )
    diag["branch"] = branch

    W = _build_interaction_blocks(
        n_flat, kx, ky, kz_i, n_in, n_out, k_vac, z_vac, branch=branch, polarized=is_pol
    )
    n_pol, n_comp, m_s, m_k = W.shape
    mask_f = xp.reshape(mask, (-1,))
    W = xp.where(mask_f[None, None, None, :], W, 0.0)

    eff_tol = max(float(cur_tol), 1e-8)
    ranks: list[int] = []
    conds: list[float] = []
    used_pivots: list[tuple[list[int], list[int]]] = []
    fallback_direct = False

    # Scale H components by Z_VAC (or D by 1/k_i) so pivot selection balances both traces.
    if is_pol:
        comp_scale = np.array([1.0, 1.0, 1.0, z_vac, z_vac, z_vac], dtype=np.float64)
    else:
        k_i_f = float(np.abs(np.asarray(k_i))) if current_backend() != "jax" else 1.0
        comp_scale = np.array([1.0, 1.0 / max(k_i_f, 1e-30)], dtype=np.float64)
    comp_scale_xp = xp.asarray(comp_scale, dtype=xp.float64)

    # Accumulate (K, n_comp, ny_s, nx_s) using shared CUR/ACA skeleton when valid.
    acc = None
    new_carrier = carrier
    for p in range(n_pol):
        spec_p = psi_batched[:, p] if is_pol else psi_batched

        W_p = W[p]  # (n_comp, M_s, M_k)
        W_p_scaled = W_p * comp_scale_xp[:, None, None]
        row_piv: list[int] | None = None
        col_piv: list[int] | None = None
        do_direct = not use_cur

        if not do_direct and pivots is not None:
            row_piv, col_piv = pivots[p]
        elif not do_direct:
            if current_backend() == "jax":
                try:
                    w_mat_np = np.asarray(W_p_scaled, dtype=np.complex128).reshape(n_comp * m_s, m_k)
                    row_piv, col_piv, converged = _pivoted_cur(w_mat_np, eff_tol, int(rank_cap))
                    if not converged or len(row_piv) >= int(rank_cap):
                        do_direct = True
                except Exception:
                    do_direct = True
            else:
                w_mat_np = np.asarray(W_p_scaled, dtype=np.complex128).reshape(n_comp * m_s, m_k)
                row_piv, col_piv, converged = _pivoted_cur(w_mat_np, eff_tol, int(rank_cap))
                if not converged or len(row_piv) >= int(rank_cap):
                    do_direct = True

        if not do_direct and row_piv is not None and col_piv is not None:
            W_flat = xp.reshape(W_p_scaled, (n_comp * m_s, m_k))
            r_idx = np.asarray(row_piv, dtype=np.int64)
            c_idx = np.asarray(col_piv, dtype=np.int64)
            U_core = W_flat[r_idx[:, None], c_idx[None, :]]
            if current_backend() != "jax":
                cond_u = float(np.linalg.cond(np.asarray(U_core, dtype=np.complex128)))
                conds.append(cond_u)
                if not np.isfinite(cond_u) or cond_u > 1e10:
                    do_direct = True
            else:
                conds.append(float("nan"))

        if not do_direct and row_piv is not None and col_piv is not None:
            W_flat = xp.reshape(W_p_scaled, (n_comp * m_s, m_k))
            r_idx = np.asarray(row_piv, dtype=np.int64)
            c_idx = np.asarray(col_piv, dtype=np.int64)
            U_core = W_flat[r_idx[:, None], c_idx[None, :]]
            R_rows = W_flat[r_idx, :]
            C_cols = xp.reshape(W_flat[:, c_idx], (n_comp, m_s, len(col_piv)))
            R_fac = xp.linalg.solve(U_core, R_rows)  # (r, M_k)
            r_rank = len(col_piv)
            ranks.append(r_rank)
            used_pivots.append((list(row_piv), list(col_piv)))

            # Stack r spectral modes for shared paired-trace evaluation in one skeleton batch.
            ny_k, nx_k = int(kx.shape[-2]), int(kx.shape[-1])
            mode_specs = xp.reshape(R_fac, (r_rank, ny_k, nx_k))[:, None, :, :] * spec_p[None, :, :, :]
            mode_specs_flat = xp.reshape(mode_specs, (r_rank * k_batch, ny_k, nx_k))
            surf_flat, new_carrier, ev_info = eval_curved_surface(
                mode_specs_flat,
                kx,
                ky,
                k_i,
                x,
                y,
                h,
                r0=r0,
                R=R,
                dx=dx,
                dy=dy,
                x0=x0,
                y0=y0,
                carrier=carrier,
                n_reuse=r_rank * k_batch,
                tol=tol,
                max_nufft_grid=max_nufft_grid,
            )
            diag["skeleton_method"] = ev_info["method"]
            surf_modes = xp.reshape(surf_flat, (r_rank, k_batch, m_s))
            C_mat = xp.reshape(C_cols, (n_comp * m_s, r_rank))
            # Contract over rank r and unscale H (or D) back to physical units.
            contrib = xp.einsum("csr,rks->kcs", xp.reshape(C_mat, (n_comp, m_s, r_rank)), surf_modes)
            contrib = contrib / comp_scale_xp[None, :, None]
            contrib = xp.reshape(contrib, (k_batch, n_comp, ny_s, nx_s))
        else:
            fallback_direct = True
            ranks.append(min(n_comp * m_s, m_k))
            used_pivots.append(([], []))
            gx, gy, gz = _surface_points(x, y, h, r0, R)
            dkx_val, dky_val = _infer_dk(kx, ky)
            scale = (dkx_val * dky_val) / (_TWO_PI * _TWO_PI)
            r0_z = 0.0 if r0 is None else r0[2]
            new_carrier = carrier + k_i * r0_z
            phase = (
                xp.reshape(gx, (-1,))[:, None] * xp.reshape(kx, (-1,))[None, :]
                + xp.reshape(gy, (-1,))[:, None] * xp.reshape(ky, (-1,))[None, :]
                + xp.reshape(gz, (-1,))[:, None] * xp.reshape(kz_i, (-1,))[None, :]
            )
            phasor, _ = reduced_phasor(phase, k_i * r0_z)
            spec_flat = xp.reshape(spec_p * xp.where(mask, scale, 0.0), (k_batch, m_k))
            # W_p: (n_comp, M_s, M_k), phasor: (M_s, M_k), spec_flat: (K, M_k)
            contrib = xp.einsum("csm,sm,km->kcs", W_p, phasor, spec_flat)
            contrib = xp.reshape(contrib, (k_batch, n_comp, ny_s, nx_s))
            diag["skeleton_method"] = "direct"

        acc = contrib if acc is None else (acc + contrib)

    diag["cur_ranks"] = ranks
    diag["cur_conds"] = conds
    diag["cur_fallback"] = fallback_direct
    diag["cur_pivots"] = tuple(used_pivots)

    if is_pol:
        E_b = acc[:, :3]
        H_b = acc[:, 3:]
        if psi_k.ndim == 3:
            return E_b[0], H_b[0], new_carrier, diag
        return E_b, H_b, new_carrier, diag

    U_b = acc[:, 0]
    D_b = acc[:, 1]
    if psi_k.ndim == 2:
        return U_b[0], D_b[0], new_carrier, diag
    return U_b, D_b, new_carrier, diag


def lpia_weighted_refract(
    psi_k: Any,
    kx: Any,
    ky: Any,
    n_in: Any,
    n_out: Any,
    wavelength: Any,
    x: Any,
    y: Any,
    h: Any,
    **kwargs: Any,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Evaluate LPIA transmitted paired traces ``(E_t, H_t)`` or ``(U_t, D_t)`` on surface ``g``."""
    return _eval_lpia_branch(
        psi_k, kx, ky, n_in, n_out, wavelength, x, y, h, branch="transmit", **kwargs
    )


def lpia_weighted_reflect(
    psi_k: Any,
    kx: Any,
    ky: Any,
    n_in: Any,
    n_out: Any,
    wavelength: Any,
    x: Any,
    y: Any,
    h: Any,
    **kwargs: Any,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Evaluate LPIA reflected paired traces ``(E_r, H_r)`` or ``(U_r, D_r)`` on surface ``g``."""
    return _eval_lpia_branch(
        psi_k, kx, ky, n_in, n_out, wavelength, x, y, h, branch="reflect", **kwargs
    )
