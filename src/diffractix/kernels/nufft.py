"""Pure ``xp`` 2D Type-1/2 and 3D Type-3 NUFFTs and tilted-plane propagation (Core Invariant C4).

Uses the exponential-of-semicircle (ES) spreading kernel with oversampling
``sigma = 2``, the exact spreading-kernel index rule from §3.2
(``ceil(t) - w // 2`` for even ``w``, ``round(t) - w // 2`` for odd ``w``),
exact discrete adjoint duality between Type-1 and Type-2, and derivative-weighted
NUFFT custom VJPs on both Autograd and JAX.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from diffractix.backend import current_backend, custom_vjp, require, xp
from diffractix.kernels.observables import reconstruct_ez
from diffractix.kernels.phase import reduced_phasor

_TWO_PI = float(2.0 * np.pi)
# Fixed 48-node Gauss-Legendre rule on [0, pi/2] for cosine-transformed ES Fourier integral.
_GL_XI, _GL_WT = np.polynomial.legendre.leggauss(48)
_GL_THETA = 0.25 * np.pi * (_GL_XI + 1.0)
_GL_W_THETA = 0.25 * np.pi * _GL_WT
_GL_SIN_T = np.sin(_GL_THETA)
_GL_COS_T = np.cos(_GL_THETA)


# ---------------------------------------------------------------------------
# ES spreading kernel, Fourier transform, and §3.2 index rule
# ---------------------------------------------------------------------------


def _es_params(tol: float) -> tuple[int, float]:
    """Select even ES kernel width ``w`` and shape parameter ``beta`` for ``sigma = 2``."""
    tol_clamped = float(min(max(tol, 1e-15), 1e-1))
    w = int(np.ceil(-np.log10(tol_clamped))) + 2
    w = max(2, min(16, w))
    if w % 2 == 1:
        w += 1
    w = min(w, 16)
    # Barnett et al. (2019) near-optimal ES parameter for oversampling sigma = 2.
    beta = 2.30 * float(w)
    return w, beta


def _stencil_start(u: Any, w: int) -> Any:
    """Lower stencil index per §3.2: ``ceil(u) - w // 2`` (even ``w``), ``round(u) - w // 2`` (odd ``w``)."""
    if w % 2 == 0:
        return xp.ceil(u) - (w // 2)
    return xp.round(u) - (w // 2)


def _es_kernel(z: Any, w: int, beta: float) -> Any:
    """Exponential-of-semicircle kernel supported on ``|z| <= w / 2``."""
    half = 0.5 * float(w)
    s = z / half
    inside = xp.abs(s) <= 1.0
    rad = xp.maximum(0.0, 1.0 - s * s)
    return xp.where(inside, xp.exp(beta * (xp.sqrt(rad) - 1.0)), 0.0)


def _es_fourier_hat_np(freq: np.ndarray, w: int, beta: float) -> np.ndarray:
    """Exact ``int_{-w/2}^{w/2} phi(z) cos(freq * z) dz`` via cosine substitution."""
    half = 0.5 * float(w)
    # Substitute z = half * sin(theta), dz = half * cos(theta) dtheta: removes endpoint sqrt singularity.
    z_nodes = half * _GL_SIN_T
    phi_nodes = np.exp(beta * (_GL_COS_T - 1.0)) * _GL_COS_T
    weights = (2.0 * half) * phi_nodes * _GL_W_THETA
    freq_arr = np.asarray(freq, dtype=np.float64)
    cos_mat = np.cos(freq_arr[..., None] * z_nodes)
    return np.sum(cos_mat * weights, axis=-1)


def _es_fourier_hat_xp(freq: Any, w: int, beta: float) -> Any:
    """Exact ``int_{-w/2}^{w/2} phi(z) cos(freq * z) dz`` via pure ``xp`` GL quadrature."""
    half = 0.5 * float(w)
    z_nodes = xp.asarray(half * _GL_SIN_T, dtype=xp.float64)
    phi_nodes = np.exp(beta * (_GL_COS_T - 1.0)) * _GL_COS_T
    weights = xp.asarray((2.0 * half) * phi_nodes * _GL_W_THETA, dtype=xp.float64)
    return xp.sum(xp.cos(freq[..., None] * z_nodes) * weights, axis=-1)


def _es_deconv_1d(n: int, n_f: int, w: int, beta: float) -> np.ndarray:
    """Return real deconvolution weights ``1 / phi_hat(2 * pi * m / n_f)`` for ``m = -n//2 .. n-1-n//2``."""
    m = np.arange(n, dtype=np.float64) - float(n // 2)
    freq = (_TWO_PI / float(n_f)) * m
    phi_hat = _es_fourier_hat_np(freq, w, beta)
    return 1.0 / phi_hat


def _wrap_0_nf(t: np.ndarray | Any, n_f: int) -> Any:
    """Map real coordinate ``t`` into ``[0, n_f)``."""
    nf_f = float(n_f)
    return t - nf_f * xp.floor(t / nf_f)


def _backend_is_jax() -> bool:
    return current_backend() == "jax"


def _spread_2d(
    x_rad: Any,
    y_rad: Any,
    c_flat: Any,
    nfx: int,
    nfy: int,
    w: int,
    beta: float,
) -> Any:
    """Spread ``c_flat`` of shape ``(B, M)`` onto oversampled grid ``(B, nfy, nfx)``."""
    use_jax = _backend_is_jax()
    batch, m_pts = c_flat.shape
    c_dtype = np.result_type(c_flat.dtype, np.complex128)

    ux = _wrap_0_nf(x_rad * (float(nfx) / _TWO_PI), nfx)
    uy = _wrap_0_nf(y_rad * (float(nfy) / _TWO_PI), nfy)
    ix0 = _stencil_start(ux, w)
    iy0 = _stencil_start(uy, w)

    offsets = xp.asarray(np.arange(w, dtype=np.float64))
    gx_pos = ix0[:, None] + offsets[None, :]  # (M, w)
    gy_pos = iy0[:, None] + offsets[None, :]  # (M, w)

    wx = _es_kernel(gx_pos - ux[:, None], w, beta)  # (M, w)
    wy = _es_kernel(gy_pos - uy[:, None], w, beta)  # (M, w)

    ix = xp.mod(gx_pos.astype(xp.int64 if use_jax else np.int64), nfx)
    iy = xp.mod(gy_pos.astype(xp.int64 if use_jax else np.int64), nfy)

    if use_jax:
        grid = xp.zeros((batch, nfy, nfx), dtype=c_dtype)
        ix_flat = xp.reshape(ix, (m_pts * w,))
        for py in range(w):
            iy_col = xp.repeat(iy[:, py], w)
            w_2d = wy[:, py : py + 1] * wx  # (M, w)
            vals = xp.reshape(c_flat[:, :, None] * w_2d[None, :, :], (batch, m_pts * w))
            grid = grid.at[:, iy_col, ix_flat].add(vals)
        return grid

    grid_np = np.zeros((batch, nfy, nfx), dtype=c_dtype)
    c_np = np.asarray(c_flat, dtype=c_dtype)
    ix_np = np.asarray(ix, dtype=np.int64)
    iy_np = np.asarray(iy, dtype=np.int64)
    wx_np = np.asarray(wx, dtype=np.float64)
    wy_np = np.asarray(wy, dtype=np.float64)
    ix_flat_np = ix_np.reshape(m_pts * w)
    for py in range(w):
        iy_col_np = np.repeat(iy_np[:, py], w)
        w_2d_np = (wy_np[:, py : py + 1] * wx_np).reshape(m_pts * w)
        for b in range(batch):
            np.add.at(grid_np[b], (iy_col_np, ix_flat_np), np.repeat(c_np[b], w) * w_2d_np)
    return grid_np


def _interp_2d(
    x_rad: Any,
    y_rad: Any,
    grid: Any,
    nfx: int,
    nfy: int,
    w: int,
    beta: float,
) -> Any:
    """Exact transpose of ``_spread_2d``: gather ``(B, nfy, nfx)`` at ``(x_rad, y_rad)``."""
    use_jax = _backend_is_jax()
    ux = _wrap_0_nf(x_rad * (float(nfx) / _TWO_PI), nfx)
    uy = _wrap_0_nf(y_rad * (float(nfy) / _TWO_PI), nfy)
    ix0 = _stencil_start(ux, w)
    iy0 = _stencil_start(uy, w)

    offsets = xp.asarray(np.arange(w, dtype=np.float64))
    gx_pos = ix0[:, None] + offsets[None, :]
    gy_pos = iy0[:, None] + offsets[None, :]

    wx = _es_kernel(gx_pos - ux[:, None], w, beta)
    wy = _es_kernel(gy_pos - uy[:, None], w, beta)

    ix = xp.mod(gx_pos.astype(xp.int64 if use_jax else np.int64), nfx)
    iy = xp.mod(gy_pos.astype(xp.int64 if use_jax else np.int64), nfy)

    if use_jax:
        out = xp.zeros((grid.shape[0], x_rad.shape[0]), dtype=grid.dtype)
        for py in range(w):
            sampled = grid[:, iy[:, py : py + 1], ix]  # (B, M, w)
            out = out + wy[:, py][None, :] * xp.sum(sampled * wx[None, :, :], axis=-1)
        return out

    grid_np = np.asarray(grid)
    ix_np = np.asarray(ix, dtype=np.int64)
    iy_np = np.asarray(iy, dtype=np.int64)
    wx_np = np.asarray(wx, dtype=np.float64)
    wy_np = np.asarray(wy, dtype=np.float64)
    out_np = np.zeros((grid_np.shape[0], ix_np.shape[0]), dtype=grid_np.dtype)
    for py in range(w):
        sampled = grid_np[:, iy_np[:, py : py + 1], ix_np]
        out_np += wy_np[:, py][None, :] * np.sum(sampled * wx_np[None, :, :], axis=-1)
    return out_np


def _type1_raw(
    x: Any,
    y: Any,
    c: Any,
    nx: int,
    ny: int,
    nfx: int,
    nfy: int,
    w: int,
    beta: float,
    deconv_x: np.ndarray,
    deconv_y: np.ndarray,
    isign: int,
) -> Any:
    lead = c.shape[:-1]
    m_pts = c.shape[-1]
    batch = int(np.prod(lead)) if lead else 1
    c_flat = xp.reshape(c, (batch, m_pts))

    grid = _spread_2d(x, y, c_flat, nfx, nfy, w, beta)
    if isign >= 0:
        spec_full = xp.fft.ifft2(grid, axes=(-2, -1)) * float(nfx * nfy)
    else:
        spec_full = xp.fft.fft2(grid, axes=(-2, -1))

    idx_x = (np.arange(nx) - nx // 2) % nfx
    idx_y = (np.arange(ny) - ny // 2) % nfy
    spec = xp.take(xp.take(spec_full, idx_y, axis=-2), idx_x, axis=-1)
    dx_arr = xp.asarray(deconv_x, dtype=xp.float64)
    dy_arr = xp.asarray(deconv_y, dtype=xp.float64)
    out = spec * (dy_arr[None, :, None] * dx_arr[None, None, :])
    return xp.reshape(out, lead + (ny, nx))


def _type2_raw(
    x: Any,
    y: Any,
    f: Any,
    nx: int,
    ny: int,
    nfx: int,
    nfy: int,
    w: int,
    beta: float,
    deconv_x: np.ndarray,
    deconv_y: np.ndarray,
    isign: int,
) -> Any:
    use_jax = _backend_is_jax()
    lead = f.shape[:-2]
    batch = int(np.prod(lead)) if lead else 1
    f_flat = xp.reshape(f, (batch, ny, nx))

    dx_arr = xp.asarray(deconv_x, dtype=xp.float64)
    dy_arr = xp.asarray(deconv_y, dtype=xp.float64)
    f_dec = f_flat * (dy_arr[None, :, None] * dx_arr[None, None, :])

    idx_x = (np.arange(nx) - nx // 2) % nfx
    idx_y = (np.arange(ny) - ny // 2) % nfy
    f_dtype = np.result_type(f_dec.dtype, np.complex128)

    if use_jax:
        pad = xp.zeros((batch, nfy, nfx), dtype=f_dtype)
        pad = pad.at[:, idx_y[:, None], idx_x[None, :]].set(f_dec.astype(f_dtype))
    else:
        pad = np.zeros((batch, nfy, nfx), dtype=f_dtype)
        pad[:, idx_y[:, None], idx_x[None, :]] = np.asarray(f_dec, dtype=f_dtype)

    if isign >= 0:
        grid = xp.fft.ifft2(pad, axes=(-2, -1)) * float(nfx * nfy)
    else:
        grid = xp.fft.fft2(pad, axes=(-2, -1))

    out = _interp_2d(x, y, grid, nfx, nfy, w, beta)
    return xp.reshape(out, lead + (x.shape[0],))


def _cast_cotangent_like(grad_val: Any, ref: Any) -> Any:
    dtype = getattr(ref, "dtype", None)
    if dtype is not None and not np.issubdtype(np.dtype(dtype), np.complexfloating):
        grad_val = xp.real(grad_val)
    if dtype is not None and getattr(grad_val, "dtype", None) != dtype:
        grad_val = grad_val.astype(dtype)
    return grad_val


def _sum_leading(arr: Any, n_lead: int) -> Any:
    if n_lead == 0:
        return arr
    return xp.sum(arr, axis=tuple(range(n_lead)))


# ---------------------------------------------------------------------------
# Public 2D Type-1 and Type-2 NUFFTs with exact adjoint & coordinate VJPs
# ---------------------------------------------------------------------------


def nufft2d_type1(
    x: Any,
    y: Any,
    c: Any,
    nx: int,
    ny: int,
    isign: int = 1,
    tol: float = 1e-12,
    *,
    width: int | None = None,
) -> Any:
    """Evaluate 2D Type-1 NUFFT (nonuniform sources -> centered uniform modes).

    Computes ``f[..., ly, lx] = sum_s c[..., s] * exp(i * sign * (mx[lx] * x[s] + my[ly] * y[s]))``
    with centered integer mode indices ``mx = arange(nx) - nx // 2``,
    ``my = arange(ny) - ny // 2``.

    Differentiable with respect to ``(x, y, c)`` via exact Type-2 adjoint and
    derivative-weighted Type-2 NUFFTs on both Autograd and JAX.
    """
    sgn = 1 if isign >= 0 else -1
    w, beta = _es_params(tol) if width is None else (int(width), 2.30 * float(width))
    nfx = max(2 * int(nx), 2 * w + 4)
    nfy = max(2 * int(ny), 2 * w + 4)
    if nfx % 2 == 1:
        nfx += 1
    if nfy % 2 == 1:
        nfy += 1
    deconv_x = _es_deconv_1d(nx, nfx, w, beta)
    deconv_y = _es_deconv_1d(ny, nfy, w, beta)
    mx = np.arange(nx, dtype=np.float64) - float(nx // 2)
    my = np.arange(ny, dtype=np.float64) - float(ny // 2)

    def _primal(x_a: Any, y_a: Any, c_a: Any) -> Any:
        return _type1_raw(x_a, y_a, c_a, nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)

    def _fwd(x_a: Any, y_a: Any, c_a: Any) -> tuple[Any, tuple[Any, Any, Any]]:
        return _primal(x_a, y_a, c_a), (x_a, y_a, c_a)

    def _bwd(res: tuple[Any, Any, Any], g_f_bilin: Any) -> tuple[Any, Any, Any]:
        x_a, y_a, c_a = res
        n_lead = c_a.ndim - 1
        # Real-bilinear VJP: g_c_bilin = conj(T2(conj(g_f_bilin); -sgn)) = T2(g_f_bilin; +sgn).
        g_c = _type2_raw(x_a, y_a, g_f_bilin, nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)
        g_c = _cast_cotangent_like(g_c, c_a)

        mx_arr = xp.asarray(mx, dtype=xp.float64)
        my_arr = xp.asarray(my, dtype=xp.float64)
        df_dx_t2 = _type2_raw(x_a, y_a, g_f_bilin * mx_arr, nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)
        df_dy_t2 = _type2_raw(x_a, y_a, g_f_bilin * my_arr[:, None], nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)

        g_x = _sum_leading(-float(sgn) * xp.imag(c_a * df_dx_t2), n_lead)
        g_y = _sum_leading(-float(sgn) * xp.imag(c_a * df_dy_t2), n_lead)
        g_x = _cast_cotangent_like(g_x, x_a)
        g_y = _cast_cotangent_like(g_y, y_a)
        return (g_x, g_y, g_c)

    return custom_vjp(_primal, _fwd, _bwd)(x, y, c)


def nufft2d_type2(
    x: Any,
    y: Any,
    f: Any,
    isign: int = -1,
    tol: float = 1e-12,
    *,
    width: int | None = None,
) -> Any:
    """Evaluate 2D Type-2 NUFFT (centered uniform modes -> nonuniform targets).

    Computes ``c[..., s] = sum_{ly, lx} f[..., ly, lx] * exp(i * sign * (mx[lx] * x[s] + my[ly] * y[s]))``.
    With ``isign = -1``, this is the exact discrete Hermitian adjoint of
    ``nufft2d_type1(..., isign=+1)`` to machine precision.
    """
    sgn = 1 if isign >= 0 else -1
    ny, nx = int(f.shape[-2]), int(f.shape[-1])
    w, beta = _es_params(tol) if width is None else (int(width), 2.30 * float(width))
    nfx = max(2 * nx, 2 * w + 4)
    nfy = max(2 * ny, 2 * w + 4)
    if nfx % 2 == 1:
        nfx += 1
    if nfy % 2 == 1:
        nfy += 1
    deconv_x = _es_deconv_1d(nx, nfx, w, beta)
    deconv_y = _es_deconv_1d(ny, nfy, w, beta)
    mx = np.arange(nx, dtype=np.float64) - float(nx // 2)
    my = np.arange(ny, dtype=np.float64) - float(ny // 2)

    def _primal(x_a: Any, y_a: Any, f_a: Any) -> Any:
        return _type2_raw(x_a, y_a, f_a, nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)

    def _fwd(x_a: Any, y_a: Any, f_a: Any) -> tuple[Any, tuple[Any, Any, Any]]:
        return _primal(x_a, y_a, f_a), (x_a, y_a, f_a)

    def _bwd(res: tuple[Any, Any, Any], g_c_bilin: Any) -> tuple[Any, Any, Any]:
        x_a, y_a, f_a = res
        n_lead = f_a.ndim - 2
        g_f = _type1_raw(x_a, y_a, g_c_bilin, nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)
        g_f = _cast_cotangent_like(g_f, f_a)

        mx_arr = xp.asarray(mx, dtype=xp.float64)
        my_arr = xp.asarray(my, dtype=xp.float64)
        dc_dx = _type2_raw(x_a, y_a, f_a * mx_arr, nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)
        dc_dy = _type2_raw(x_a, y_a, f_a * my_arr[:, None], nx, ny, nfx, nfy, w, beta, deconv_x, deconv_y, sgn)

        g_x = _sum_leading(-float(sgn) * xp.imag(g_c_bilin * dc_dx), n_lead)
        g_y = _sum_leading(-float(sgn) * xp.imag(g_c_bilin * dc_dy), n_lead)
        g_x = _cast_cotangent_like(g_x, x_a)
        g_y = _cast_cotangent_like(g_y, y_a)
        return (g_x, g_y, g_f)

    return custom_vjp(_primal, _fwd, _bwd)(x, y, f)


# ---------------------------------------------------------------------------
# 3D Type-3 NUFFT (nonuniform sources -> nonuniform targets)
# ---------------------------------------------------------------------------


def _spread_3d_pts(
    ux: Any,
    uy: Any,
    uz: Any,
    c_flat: Any,
    nfx: int,
    nfy: int,
    nfz: int,
    w: int,
    beta: float,
) -> Any:
    """Spread ``c_flat`` of shape ``(B, M)`` onto 3D grid ``(B, nfz, nfy, nfx)``."""
    use_jax = _backend_is_jax()
    batch, m_pts = c_flat.shape
    c_dtype = np.result_type(c_flat.dtype, np.complex128)
    offsets = xp.asarray(np.arange(w, dtype=np.float64))

    def _axis_stencil(u_ax: Any, nf: int) -> tuple[Any, Any]:
        if nf == 1:
            return xp.zeros((m_pts, 1), dtype=xp.int64 if use_jax else np.int64), xp.ones((m_pts, 1), dtype=xp.float64)
        i0 = _stencil_start(u_ax, w)
        pos = i0[:, None] + offsets[None, :]
        wt = _es_kernel(pos - u_ax[:, None], w, beta)
        idx = xp.mod(pos.astype(xp.int64 if use_jax else np.int64), nf)
        return idx, wt

    ix, wx = _axis_stencil(ux, nfx)
    iy, wy = _axis_stencil(uy, nfy)
    iz, wz = _axis_stencil(uz, nfz)
    wx_w, wy_w, wz_w = ix.shape[1], iy.shape[1], iz.shape[1]

    if use_jax:
        grid = xp.zeros((batch, nfz, nfy, nfx), dtype=c_dtype)
        ix_flat = xp.reshape(ix, (m_pts * wx_w,))
        for pz in range(wz_w):
            iz_col = xp.repeat(iz[:, pz], wx_w)
            for py in range(wy_w):
                iy_col = xp.repeat(iy[:, py], wx_w)
                w_3d = (wz[:, pz] * wy[:, py])[:, None] * wx
                vals = xp.reshape(c_flat[:, :, None] * w_3d[None, :, :], (batch, m_pts * wx_w))
                grid = grid.at[:, iz_col, iy_col, ix_flat].add(vals)
        return grid

    grid_np = np.zeros((batch, nfz, nfy, nfx), dtype=c_dtype)
    c_np = np.asarray(c_flat, dtype=c_dtype)
    ix_np, wx_np = np.asarray(ix, dtype=np.int64), np.asarray(wx, dtype=np.float64)
    iy_np, wy_np = np.asarray(iy, dtype=np.int64), np.asarray(wy, dtype=np.float64)
    iz_np, wz_np = np.asarray(iz, dtype=np.int64), np.asarray(wz, dtype=np.float64)
    ix_flat_np = ix_np.reshape(m_pts * wx_w)
    for pz in range(wz_w):
        iz_col_np = np.repeat(iz_np[:, pz], wx_w)
        for py in range(wy_w):
            iy_col_np = np.repeat(iy_np[:, py], wx_w)
            w_3d_np = ((wz_np[:, pz] * wy_np[:, py])[:, None] * wx_np).reshape(m_pts * wx_w)
            for b in range(batch):
                np.add.at(grid_np[b], (iz_col_np, iy_col_np, ix_flat_np), np.repeat(c_np[b], wx_w) * w_3d_np)
    return grid_np


def _interp_3d_pts(
    ux: Any,
    uy: Any,
    uz: Any,
    grid: Any,
    nfx: int,
    nfy: int,
    nfz: int,
    w: int,
    beta: float,
) -> Any:
    """Exact transpose of ``_spread_3d_pts``: gather ``(B, nfz, nfy, nfx)`` at ``(ux, uy, uz)``."""
    use_jax = _backend_is_jax()
    m_pts = ux.shape[0]
    offsets = xp.asarray(np.arange(w, dtype=np.float64))

    def _axis_stencil(u_ax: Any, nf: int) -> tuple[Any, Any]:
        if nf == 1:
            return xp.zeros((m_pts, 1), dtype=xp.int64 if use_jax else np.int64), xp.ones((m_pts, 1), dtype=xp.float64)
        i0 = _stencil_start(u_ax, w)
        pos = i0[:, None] + offsets[None, :]
        wt = _es_kernel(pos - u_ax[:, None], w, beta)
        idx = xp.mod(pos.astype(xp.int64 if use_jax else np.int64), nf)
        return idx, wt

    ix, wx = _axis_stencil(ux, nfx)
    iy, wy = _axis_stencil(uy, nfy)
    iz, wz = _axis_stencil(uz, nfz)
    wy_w, wz_w = iy.shape[1], iz.shape[1]

    if use_jax:
        out = xp.zeros((grid.shape[0], m_pts), dtype=grid.dtype)
        for pz in range(wz_w):
            for py in range(wy_w):
                sampled = grid[:, iz[:, pz : pz + 1], iy[:, py : py + 1], ix]
                w_yz = (wz[:, pz] * wy[:, py])[None, :]
                out = out + w_yz * xp.sum(sampled * wx[None, :, :], axis=-1)
        return out

    grid_np = np.asarray(grid)
    ix_np, wx_np = np.asarray(ix, dtype=np.int64), np.asarray(wx, dtype=np.float64)
    iy_np, wy_np = np.asarray(iy, dtype=np.int64), np.asarray(wy, dtype=np.float64)
    iz_np, wz_np = np.asarray(iz, dtype=np.int64), np.asarray(wz, dtype=np.float64)
    out_np = np.zeros((grid_np.shape[0], m_pts), dtype=grid_np.dtype)
    for pz in range(wz_w):
        for py in range(wy_w):
            sampled = grid_np[:, iz_np[:, pz : pz + 1], iy_np[:, py : py + 1], ix_np]
            w_yz = (wz_np[:, pz] * wy_np[:, py])[None, :]
            out_np += w_yz * np.sum(sampled * wx_np[None, :, :], axis=-1)
    return out_np


def _t3_axis_plan(src: np.ndarray, tgt: np.ndarray, w: int, beta: float) -> tuple[float, float, float, int]:
    """Plan Lee-Greengard Type-3 grid parameters ``(src_c, tgt_c, alpha, n_f)`` for one axis."""
    src_min, src_max = float(np.min(src)), float(np.max(src))
    tgt_min, tgt_max = float(np.min(tgt)), float(np.max(tgt))
    src_c = 0.5 * (src_min + src_max)
    tgt_c = 0.5 * (tgt_min + tgt_max)
    X = 0.5 * (src_max - src_min)
    S = 0.5 * (tgt_max - tgt_min)
    if X <= 1e-15 or S <= 1e-15:
        return src_c, tgt_c, 1.0, 1
    alpha = (0.5 * np.pi) / X
    # Require |xi| = (2/pi)*X*S <= n_f/4 - w/2 for alias-free interpolation with sigma = 2.
    n_f = int(2 * np.ceil((4.0 / np.pi) * X * S + float(w) + 2.0))
    n_f = max(n_f, 2 * w + 4)
    if n_f % 2 == 1:
        n_f += 1
    return src_c, tgt_c, alpha, n_f


def _to_np_f64(arr: Any) -> np.ndarray:
    """Convert array (unwrapping Autograd ArrayBox) to float64 numpy array for planning bounds."""
    val = arr
    while hasattr(val, "_value"):
        val = val._value
    return np.asarray(val, dtype=np.float64)


def plan_nufft3d_type3(
    x: Any,
    y: Any,
    z: Any,
    s: Any,
    t: Any,
    u: Any,
    tol: float = 1e-12,
    *,
    max_grid: int = 4_000_000,
) -> dict[str, Any]:
    """Build a reusable plan for 3D Type-3 NUFFT (or flag direct fallback when grid exceeds cap)."""
    w, beta = _es_params(tol)
    px = _t3_axis_plan(_to_np_f64(x), _to_np_f64(s), w, beta)
    py = _t3_axis_plan(_to_np_f64(y), _to_np_f64(t), w, beta)
    pz = _t3_axis_plan(_to_np_f64(z), _to_np_f64(u), w, beta)
    grid_size = px[3] * py[3] * pz[3]
    use_direct = grid_size > int(max_grid)
    return {
        "w": w,
        "beta": beta,
        "axes": (px, py, pz),
        "grid_size": grid_size,
        "use_direct": use_direct,
    }


def _direct_3d_sum(
    x: Any,
    y: Any,
    z: Any,
    s: Any,
    t: Any,
    u: Any,
    c_flat: Any,
    isign: int,
    chunk_size: int = 256,
) -> Any:
    """Chunked exact 3D oscillatory sum ``sum_a c_a exp(i * isign * (x_a s_j + y_a t_j + z_a u_j))``."""
    sgn = 1.0 if isign >= 0 else -1.0
    m_tgt = s.shape[0]
    pieces = []
    for start in range(0, m_tgt, chunk_size):
        stop = min(start + chunk_size, m_tgt)
        phase = sgn * (
            s[start:stop, None] * x[None, :]
            + t[start:stop, None] * y[None, :]
            + u[start:stop, None] * z[None, :]
        )
        phasor, _ = reduced_phasor(phase, 0.0)
        pieces.append(xp.matmul(c_flat, xp.transpose(phasor)))
    return xp.concatenate(pieces, axis=-1) if len(pieces) > 1 else pieces[0]


def _t3_forward_and_adj_weights(
    src: tuple[Any, Any, Any],
    tgt: tuple[Any, Any, Any],
    plan: dict[str, Any],
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pre/post phases, normalized stencil coordinates, and Fourier deconvolution arrays."""
    x, y, z = src
    s, t, u = tgt
    w, beta = plan["w"], plan["beta"]
    px, py, pz = plan["axes"]

    xc, sc, ax, nfx = px
    yc, tc, ay, nfy = py
    zc, uc, az, nfz = pz

    dx_s = x - xc
    dy_s = y - yc
    dz_s = z - zc
    pre_phase = dx_s * sc + dy_s * tc + dz_s * uc
    post_phase = xc * s + yc * t + zc * u

    def _axis_coords(ds: Any, dt: Any, alpha: float, nf: int) -> tuple[Any, Any, Any, np.ndarray]:
        if nf == 1:
            return (
                xp.zeros_like(ds),
                xp.zeros_like(dt),
                xp.ones_like(ds),
                np.ones(1, dtype=np.float64),
            )
        src_scaled = ds * alpha
        tgt_xi = (dt - 0.0) / alpha
        u_src = _wrap_0_nf(src_scaled * (float(nf) / _TWO_PI), nf)
        u_tgt = _wrap_0_nf(tgt_xi, nf)
        # Deconvolve target interpolation kernel on the source side (pure xp GL integral).
        psi_inv = 1.0 / _es_fourier_hat_xp(src_scaled, w, beta)
        # Deconvolve source spreading kernel in Fourier mode space (unshifted order).
        m_modes = np.fft.fftfreq(nf, d=1.0 / nf)
        phi_inv = 1.0 / _es_fourier_hat_np((_TWO_PI / float(nf)) * m_modes, w, beta)
        return u_src, u_tgt, psi_inv, phi_inv

    ux, vx, psi_x, phi_x = _axis_coords(dx_s, s - sc, ax, nfx)
    uy, vy, psi_y, phi_y = _axis_coords(dy_s, t - tc, ay, nfy)
    uz, vz, psi_z, phi_z = _axis_coords(dz_s, u - uc, az, nfz)
    return pre_phase, post_phase, ux, uy, uz, vx, vy, vz, psi_x * psi_y * psi_z, phi_x, phi_y, phi_z


def _nufft3d_type3_core(
    x: Any,
    y: Any,
    z: Any,
    s: Any,
    t: Any,
    u: Any,
    c: Any,
    isign: int,
    plan: dict[str, Any],
    *,
    adjoint: bool = False,
) -> Any:
    """Apply 3D Type-3 NUFFT (or its exact discrete Hermitian adjoint when ``adjoint=True``)."""
    sgn = 1 if isign >= 0 else -1
    lead = c.shape[:-1]
    batch = int(np.prod(lead)) if lead else 1
    c_flat = xp.reshape(c, (batch, c.shape[-1]))

    if plan["use_direct"]:
        if adjoint:
            out = _direct_3d_sum(s, t, u, x, y, z, c_flat, -sgn)
        else:
            out = _direct_3d_sum(x, y, z, s, t, u, c_flat, sgn)
        return xp.reshape(out, lead + (out.shape[-1],))

    w, beta = plan["w"], plan["beta"]
    _, _, _, nfx = plan["axes"][0]
    _, _, _, nfy = plan["axes"][1]
    _, _, _, nfz = plan["axes"][2]

    (
        pre_phase,
        post_phase,
        ux,
        uy,
        uz,
        vx,
        vy,
        vz,
        psi_inv,
        phi_x,
        phi_y,
        phi_z,
    ) = _t3_forward_and_adj_weights((x, y, z), (s, t, u), plan)

    phi_3d = xp.asarray(phi_z[:, None, None] * phi_y[None, :, None] * phi_x[None, None, :], dtype=xp.float64)
    pre_ph, _ = reduced_phasor(((-sgn) if adjoint else sgn) * (post_phase if adjoint else pre_phase), 0.0)
    post_ph, _ = reduced_phasor(((-sgn) if adjoint else sgn) * (pre_phase if adjoint else post_phase), 0.0)

    if not adjoint:
        c_pre = c_flat * (pre_ph * psi_inv)[None, :]
        grid = _spread_3d_pts(ux, uy, uz, c_pre, nfx, nfy, nfz, w, beta)
        if sgn >= 0:
            spec = xp.fft.ifftn(grid, axes=(-3, -2, -1)) * float(nfx * nfy * nfz)
        else:
            spec = xp.fft.fftn(grid, axes=(-3, -2, -1))
        spec = spec * phi_3d[None, :, :, :]
        gathered = _interp_3d_pts(vx, vy, vz, spec, nfx, nfy, nfz, w, beta)
        out = gathered * post_ph[None, :]
    else:
        v_pre = c_flat * pre_ph[None, :]
        grid = _spread_3d_pts(vx, vy, vz, v_pre, nfx, nfy, nfz, w, beta)
        grid = grid * phi_3d[None, :, :, :]
        if sgn >= 0:
            spec = xp.fft.fftn(grid, axes=(-3, -2, -1))
        else:
            spec = xp.fft.ifftn(grid, axes=(-3, -2, -1)) * float(nfx * nfy * nfz)
        gathered = _interp_3d_pts(ux, uy, uz, spec, nfx, nfy, nfz, w, beta)
        out = gathered * (post_ph * psi_inv)[None, :]

    return xp.reshape(out, lead + (out.shape[-1],))


def nufft3d_type3(
    x: Any,
    y: Any,
    z: Any,
    c: Any,
    s: Any,
    t: Any,
    u: Any,
    isign: int = 1,
    tol: float = 1e-12,
    *,
    plan: dict[str, Any] | None = None,
    max_grid: int = 4_000_000,
) -> Any:
    """Evaluate 3D Type-3 NUFFT ``f[..., j] = sum_a c[..., a] * exp(i * sign * (x_a s_j + y_a t_j + z_a u_j))``."""
    sgn = 1 if isign >= 0 else -1
    active_plan = (
        plan
        if plan is not None
        else plan_nufft3d_type3(x, y, z, s, t, u, tol=tol, max_grid=max_grid)
    )
    if active_plan["use_direct"]:
        lead = c.shape[:-1]
        batch = int(np.prod(lead)) if lead else 1
        out = _direct_3d_sum(x, y, z, s, t, u, xp.reshape(c, (batch, c.shape[-1])), sgn)
        return xp.reshape(out, lead + (out.shape[-1],))

    def _primal(xa: Any, ya: Any, za: Any, ca: Any, sa: Any, ta: Any, ua: Any) -> Any:
        return _nufft3d_type3_core(xa, ya, za, sa, ta, ua, ca, sgn, active_plan, adjoint=False)

    def _fwd(xa: Any, ya: Any, za: Any, ca: Any, sa: Any, ta: Any, ua: Any) -> tuple[Any, Any]:
        return _primal(xa, ya, za, ca, sa, ta, ua), (xa, ya, za, ca, sa, ta, ua)

    def _bwd(res: Any, g_f_bilin: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        xa, ya, za, ca, sa, ta, ua = res
        n_lead = ca.ndim - 1
        # Exact discrete adjoint for c; derivative-weighted Type-3 for coordinates.
        g_c_conj = _nufft3d_type3_core(
            xa, ya, za, sa, ta, ua, xp.conj(g_f_bilin), sgn, active_plan, adjoint=True
        )
        g_c = _cast_cotangent_like(xp.conj(g_c_conj), ca)

        swapped_plan = plan_nufft3d_type3(sa, ta, ua, xa, ya, za, tol=tol, max_grid=max_grid)
        d_x = _nufft3d_type3_core(sa, ta, ua, xa, ya, za, g_f_bilin * sa, sgn, swapped_plan, adjoint=False)
        d_y = _nufft3d_type3_core(sa, ta, ua, xa, ya, za, g_f_bilin * ta, sgn, swapped_plan, adjoint=False)
        d_z = _nufft3d_type3_core(sa, ta, ua, xa, ya, za, g_f_bilin * ua, sgn, swapped_plan, adjoint=False)
        g_x = _cast_cotangent_like(_sum_leading(-float(sgn) * xp.imag(ca * d_x), n_lead), xa)
        g_y = _cast_cotangent_like(_sum_leading(-float(sgn) * xp.imag(ca * d_y), n_lead), ya)
        g_z = _cast_cotangent_like(_sum_leading(-float(sgn) * xp.imag(ca * d_z), n_lead), za)

        d_s = _nufft3d_type3_core(xa, ya, za, sa, ta, ua, ca * xa, sgn, active_plan, adjoint=False)
        d_t = _nufft3d_type3_core(xa, ya, za, sa, ta, ua, ca * ya, sgn, active_plan, adjoint=False)
        d_u = _nufft3d_type3_core(xa, ya, za, sa, ta, ua, ca * za, sgn, active_plan, adjoint=False)
        g_s = _cast_cotangent_like(_sum_leading(-float(sgn) * xp.imag(g_f_bilin * d_s), n_lead), sa)
        g_t = _cast_cotangent_like(_sum_leading(-float(sgn) * xp.imag(g_f_bilin * d_t), n_lead), ta)
        g_u = _cast_cotangent_like(_sum_leading(-float(sgn) * xp.imag(g_f_bilin * d_u), n_lead), ua)
        return (g_x, g_y, g_z, g_c, g_s, g_t, g_u)

    return custom_vjp(_primal, _fwd, _bwd)(x, y, z, c, s, t, u)


def nufft3d_type3_adjoint(
    x: Any,
    y: Any,
    z: Any,
    v: Any,
    s: Any,
    t: Any,
    u: Any,
    isign: int = 1,
    tol: float = 1e-12,
    *,
    plan: dict[str, Any] | None = None,
    max_grid: int = 4_000_000,
) -> Any:
    """Exact discrete Hermitian adjoint of ``nufft3d_type3`` with respect to ``c``."""
    sgn = 1 if isign >= 0 else -1
    active_plan = (
        plan
        if plan is not None
        else plan_nufft3d_type3(x, y, z, s, t, u, tol=tol, max_grid=max_grid)
    )
    return _nufft3d_type3_core(x, y, z, s, t, u, v, sgn, active_plan, adjoint=True)


# ---------------------------------------------------------------------------
# Tilted-plane propagation via 2D Type-1 NUFFT + exact Type-2 adjoint
# ---------------------------------------------------------------------------


def _infer_dk(kx: Any, ky: Any) -> tuple[Any, Any]:
    ny_in, nx_in = int(kx.shape[-2]), int(kx.shape[-1])
    dkx = xp.abs(kx[0, 1] - kx[0, 0]) if nx_in > 1 else _TWO_PI
    dky = xp.abs(ky[1, 0] - ky[0, 0]) if ny_in > 1 else _TWO_PI
    return dkx, dky


def _is_polarized(psi: Any, polarized: bool | None) -> bool:
    if polarized is not None:
        return bool(polarized)
    return psi.ndim == 4 and int(psi.shape[1]) == 2


def _tilted_plane_geometry(
    kx: Any,
    ky: Any,
    k: Any,
    r0: Any,
    R: Any,
    x_out: Any,
    y_out: Any,
    dx_out: float,
    dy_out: float,
    carrier: Any,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, int, int]:
    """Compute rotated wavevectors, propagating mask, and reduced origin/center phasor."""
    nx_out = int(x_out.shape[0])
    ny_out = int(y_out.shape[0])
    nu_sq = kx * kx + ky * ky
    rad = k * k - nu_sq
    mask = rad > 0.0
    kz = xp.where(mask, xp.sqrt(xp.where(mask, rad, 1.0)), k)

    # Rotate full 3D wavevector k = (kx, ky, kz) into the output plane frame via R^T.
    kp_x = R[0, 0] * kx + R[1, 0] * ky + R[2, 0] * kz
    kp_y = R[0, 1] * kx + R[1, 1] * ky + R[2, 1] * kz

    x_center = x_out[nx_out // 2]
    y_center = y_out[ny_out // 2]
    phi = kx * r0[0] + ky * r0[1] + kz * r0[2] + kp_x * x_center + kp_y * y_center
    new_carrier = carrier + k * r0[2]
    phasor, new_carrier = reduced_phasor(phi, new_carrier)

    x_nu = xp.reshape(kp_x * float(dx_out), (-1,))
    y_nu = xp.reshape(kp_y * float(dy_out), (-1,))
    return x_nu, y_nu, kz, mask, phasor, new_carrier, (kp_x, kp_y), nx_out, ny_out


def propagate_tilted_plane(
    psi_k: Any,
    kx: Any,
    ky: Any,
    k: Any,
    r0: Any,
    R: Any,
    x_out: Any,
    y_out: Any,
    dx_out: float,
    dy_out: float,
    carrier: Any = 0.0,
    *,
    dkx: Any | None = None,
    dky: Any | None = None,
    tol: float = 1e-12,
    polarized: bool | None = None,
) -> tuple[Any, Any]:
    """Propagate angular spectrum ``psi_k`` onto a tilted plane ``g(x, y) = r0 + R [x, y, 0]^T``.

    Uses a 2D Type-1 NUFFT on rotated transverse wavevectors ``(R^T k)[:2]``,
    float64 carrier-reduced translation phases, and vector projection ``Pi_g L``
    for polarized fields (``P = 2``) or the identity for scalar fields (``P = 1``).
    """
    require(xp.all(k > 0.0), "Wavenumber k must be positive.")
    dkx_val, dky_val = _infer_dk(kx, ky)
    if dkx is not None:
        dkx_val = dkx
    if dky is not None:
        dky_val = dky
    scale = (dkx_val * dky_val) / (_TWO_PI * _TWO_PI)

    x_nu, y_nu, kz, mask, phasor, new_carrier, _, nx_out, ny_out = _tilted_plane_geometry(
        kx, ky, k, r0, R, x_out, y_out, dx_out, dy_out, carrier
    )
    weight = xp.where(mask, scale * phasor, 0.0)

    if _is_polarized(psi_k, polarized):
        ex_k = xp.where(mask, psi_k[:, 0], 0.0)
        ey_k = xp.where(mask, psi_k[:, 1], 0.0)
        ez_k = reconstruct_ez(ex_k, ey_k, kx, ky, kz, mask=mask)
        # Pi_g L: retain first two rows of R^T @ [Ex, Ey, Ez]^T.
        ex_p = R[0, 0] * ex_k + R[1, 0] * ey_k + R[2, 0] * ez_k
        ey_p = R[0, 1] * ex_k + R[1, 1] * ey_k + R[2, 1] * ez_k
        spec = xp.stack([ex_p, ey_p], axis=1)
    else:
        spec = xp.where(mask, psi_k, 0.0)

    coeffs = xp.reshape(spec * weight, spec.shape[:-2] + (-1,))
    psi_out = nufft2d_type1(x_nu, y_nu, coeffs, nx_out, ny_out, isign=1, tol=tol)
    return psi_out, new_carrier


def adjoint_tilted_plane(
    psi_out: Any,
    kx: Any,
    ky: Any,
    k: Any,
    r0: Any,
    R: Any,
    x_out: Any,
    y_out: Any,
    dx_out: float,
    dy_out: float,
    carrier: Any = 0.0,
    *,
    dkx: Any | None = None,
    dky: Any | None = None,
    tol: float = 1e-12,
    polarized: bool | None = None,
) -> tuple[Any, Any]:
    """Exact discrete Hermitian adjoint of ``propagate_tilted_plane`` using 2D Type-2 NUFFT."""
    require(xp.all(k > 0.0), "Wavenumber k must be positive.")
    dkx_val, dky_val = _infer_dk(kx, ky)
    if dkx is not None:
        dkx_val = dkx
    if dky is not None:
        dky_val = dky
    scale = (dkx_val * dky_val) / (_TWO_PI * _TWO_PI)

    x_nu, y_nu, kz, mask, phasor, _, _, _, _ = _tilted_plane_geometry(
        kx, ky, k, r0, R, x_out, y_out, dx_out, dy_out, carrier
    )
    weight_adj = xp.where(mask, xp.conj(scale * phasor), 0.0)

    raw_flat = nufft2d_type2(x_nu, y_nu, psi_out, isign=-1, tol=tol)
    raw = xp.reshape(raw_flat, psi_out.shape[:-2] + kx.shape) * weight_adj

    if _is_polarized(psi_out, polarized):
        # Adjoint of (Pi_g L): L^H @ Pi_g^T.
        rx = raw[:, 0]
        ry = raw[:, 1]
        ex_r = R[0, 0] * rx + R[0, 1] * ry
        ey_r = R[1, 0] * rx + R[1, 1] * ry
        ez_r = R[2, 0] * rx + R[2, 1] * ry
        kz_safe = xp.where(mask, kz, 1.0)
        out_x = xp.where(mask, ex_r - (kx / kz_safe) * ez_r, 0.0)
        out_y = xp.where(mask, ey_r - (ky / kz_safe) * ez_r, 0.0)
        return xp.stack([out_x, out_y], axis=1), carrier

    return xp.where(mask, raw, 0.0), carrier
