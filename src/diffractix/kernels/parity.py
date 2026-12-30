"""Mirror-parity DCT/DST and y-invariant 1D FFT propagation kernels (Core Invariant C8).

All transforms are implemented purely with ``diffractix.backend.xp`` FFT padding
(zero SciPy wrapper calls) so forward/reverse AD works identically on both
Autograd and JAX, for both real and complex fields.

Half-domain convention (Math §4.2.3, half-sample symmetric grid):
For a full even-length grid ``x_j = (j - N_h + 0.5) * dx`` (``j = 0 .. 2*N_h - 1``),
the stored positive half-domain ``x > 0`` holds ``x_m = (m + 0.5) * dx``
(``m = 0 .. N_h - 1``). Vector reflection acts as ``(G_x Psi)(x, y) = D_x Psi(-x, y)``
with ``D_x = diag(-1, 1)``, so:

- Even sector (``G_x Psi = +Psi``): ``E_x`` is odd (DST-II), ``E_y`` is even (DCT-II).
- Odd sector  (``G_x Psi = -Psi``): ``E_x`` is even (DCT-II), ``E_y`` is odd (DST-II).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from diffractix.backend import xp
from diffractix.kernels.planar import _asm_transfer


def _is_complex_value(value: Any) -> bool:
    if isinstance(value, complex):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))
    return False


def _reshape_1d(arr: Any, ndim: int, axis: int) -> Any:
    shape = [1] * ndim
    shape[axis] = arr.shape[0]
    return xp.reshape(arr, tuple(shape))


def _slice_axis(arr: Any, axis: int, start: int | None, stop: int | None, step: int | None = None) -> Any:
    slc = [slice(None)] * arr.ndim
    slc[axis] = slice(start, stop, step)
    return arr[tuple(slc)]


def _flip_axis(arr: Any, axis: int) -> Any:
    """Reverse ``arr`` along ``axis`` via slicing (differentiable on both Autograd and JAX)."""
    return _slice_axis(arr, axis, None, None, -1)


def _flip_x_apply_dx(arr: Any, axis: int, polarized: bool, pol_axis: int) -> Any:
    """Apply ``(G_x Psi)(x, y) = D_x Psi(-x, y)`` with ``D_x = diag(-1, 1)`` when polarized."""
    flipped = _flip_axis(arr, axis)
    if not polarized:
        return flipped
    p_ax = pol_axis % arr.ndim
    if p_ax == axis % arr.ndim:
        raise ValueError("pol_axis and mirror axis must be distinct.")
    if arr.shape[p_ax] != 2:
        raise ValueError(f"Expected polarization dimension of size 2 along axis {pol_axis}, got {arr.shape[p_ax]}.")
    ex = _slice_axis(flipped, p_ax, 0, 1)
    ey = _slice_axis(flipped, p_ax, 1, 2)
    return xp.concatenate([-ex, ey], axis=p_ax)


# ---------------------------------------------------------------------------
# Pure-xp DCT-II / IDCT-II and DST-II / IDST-II (real and complex, AD-safe)
# ---------------------------------------------------------------------------


def dct_type2(x: Any, axis: int = -1) -> Any:
    """Unnormalized Type-II DCT along ``axis`` via even-mirrored length-``2N`` FFT.

    Matches ``scipy.fft.dct(x, type=2, axis=axis)`` for both real and complex arrays.
    """
    arr = x if hasattr(x, "shape") else xp.asarray(x)
    ax = axis % arr.ndim
    n = arr.shape[ax]
    if n < 1:
        raise ValueError(f"Transform length must be >= 1, got {n}.")

    is_complex = _is_complex_value(arr)
    y = xp.concatenate([arr, _flip_axis(arr, ax)], axis=ax)
    Y = xp.fft.fft(y, axis=ax)
    Y_pos = _slice_axis(Y, ax, 0, n)

    k = np.arange(n, dtype=np.float64)
    twiddle = xp.asarray(np.exp(-1j * np.pi * k / (2.0 * n)), dtype=xp.complex128)
    out = Y_pos * _reshape_1d(twiddle, arr.ndim, ax)
    return out if is_complex else xp.real(out)


def idct_type2(X: Any, axis: int = -1) -> Any:
    """Inverse unnormalized Type-II DCT along ``axis`` via length-``2N`` IFFT.

    Exact inverse of ``dct_type2`` for both real and complex arrays.
    """
    arr = X if hasattr(X, "shape") else xp.asarray(X)
    ax = axis % arr.ndim
    n = arr.shape[ax]
    if n < 1:
        raise ValueError(f"Transform length must be >= 1, got {n}.")

    is_complex = _is_complex_value(arr)
    y0 = _slice_axis(arr, ax, 0, 1) + 0j
    mid_shape = list(arr.shape)
    mid_shape[ax] = 1
    y_nyq = xp.zeros(tuple(mid_shape), dtype=xp.complex128)

    if n > 1:
        X_pos = _slice_axis(arr, ax, 1, n)
        k = np.arange(1, n, dtype=np.float64)
        tw_pos = _reshape_1d(xp.asarray(np.exp(1j * np.pi * k / (2.0 * n)), dtype=xp.complex128), arr.ndim, ax)
        tw_neg = _reshape_1d(xp.asarray(np.exp(-1j * np.pi * k / (2.0 * n)), dtype=xp.complex128), arr.ndim, ax)
        Y_pos = X_pos * tw_pos
        Y_neg = _flip_axis(X_pos * tw_neg, ax)
        Y = xp.concatenate([y0, Y_pos, y_nyq, Y_neg], axis=ax)
    else:
        Y = xp.concatenate([y0, y_nyq], axis=ax)

    out = _slice_axis(xp.fft.ifft(Y, axis=ax), ax, 0, n)
    return out if is_complex else xp.real(out)


def dst_type2(x: Any, axis: int = -1) -> Any:
    """Unnormalized Type-II DST along ``axis`` via odd-mirrored length-``2N`` FFT.

    Matches ``scipy.fft.dst(x, type=2, axis=axis)`` for both real and complex arrays,
    with harmonic indices ``k = 1, ..., N`` (including Nyquist ``k = N``).
    """
    arr = x if hasattr(x, "shape") else xp.asarray(x)
    ax = axis % arr.ndim
    n = arr.shape[ax]
    if n < 1:
        raise ValueError(f"Transform length must be >= 1, got {n}.")

    is_complex = _is_complex_value(arr)
    y = xp.concatenate([arr, -_flip_axis(arr, ax)], axis=ax)
    Y = xp.fft.fft(y, axis=ax)
    Y_pos = _slice_axis(Y, ax, 1, n + 1)

    k = np.arange(1, n + 1, dtype=np.float64)
    twiddle = xp.asarray(1j * np.exp(-1j * np.pi * k / (2.0 * n)), dtype=xp.complex128)
    out = Y_pos * _reshape_1d(twiddle, arr.ndim, ax)
    return out if is_complex else xp.real(out)


def idst_type2(X: Any, axis: int = -1) -> Any:
    """Inverse unnormalized Type-II DST along ``axis`` via length-``2N`` IFFT.

    Exact inverse of ``dst_type2`` for both real and complex arrays.
    """
    arr = X if hasattr(X, "shape") else xp.asarray(X)
    ax = axis % arr.ndim
    n = arr.shape[ax]
    if n < 1:
        raise ValueError(f"Transform length must be >= 1, got {n}.")

    is_complex = _is_complex_value(arr)
    z_shape = list(arr.shape)
    z_shape[ax] = 1
    y0 = xp.zeros(tuple(z_shape), dtype=xp.complex128)
    y_nyq = _slice_axis(arr, ax, n - 1, n) + 0j

    if n > 1:
        X_mid = _slice_axis(arr, ax, 0, n - 1)
        k = np.arange(1, n, dtype=np.float64)
        tw_pos = _reshape_1d(xp.asarray(-1j * np.exp(1j * np.pi * k / (2.0 * n)), dtype=xp.complex128), arr.ndim, ax)
        tw_neg = _reshape_1d(xp.asarray(1j * np.exp(-1j * np.pi * k / (2.0 * n)), dtype=xp.complex128), arr.ndim, ax)
        Y_pos = X_mid * tw_pos
        Y_neg = _flip_axis(X_mid * tw_neg, ax)
        Y = xp.concatenate([y0, Y_pos, y_nyq, Y_neg], axis=ax)
    else:
        Y = xp.concatenate([y0, y_nyq], axis=ax)

    out = _slice_axis(xp.fft.ifft(Y, axis=ax), ax, 0, n)
    return out if is_complex else xp.real(out)


# ---------------------------------------------------------------------------
# Vector mirror parity decomposition and reconstruction (D_x = diag(-1, 1))
# ---------------------------------------------------------------------------


def parity_decompose(
    psi: Any,
    axis: int = -1,
    polarized: bool = False,
    pol_axis: int = -3,
) -> tuple[Any, Any]:
    """Split a full-domain even-length field into positive half-domain ``(psi_even, psi_odd)``.

    Uses ``(G_x Psi)(x, y) = D_x Psi(-x, y)`` with ``D_x = diag(-1, 1)`` for polarized
    fields (``P = 2`` along ``pol_axis``) and ``D_x = 1`` for scalar fields.
    """
    arr = psi if hasattr(psi, "shape") else xp.asarray(psi)
    ax = axis % arr.ndim
    n_full = arr.shape[ax]
    if n_full % 2 != 0:
        raise ValueError(f"Full-domain parity axis must have even length, got {n_full}.")
    n_half = n_full // 2

    gx_psi = _flip_x_apply_dx(arr, ax, polarized=polarized, pol_axis=pol_axis)
    psi_even_half = _slice_axis(0.5 * (arr + gx_psi), ax, n_half, None)
    psi_odd_half = _slice_axis(0.5 * (arr - gx_psi), ax, n_half, None)
    return psi_even_half, psi_odd_half


def parity_reconstruct(
    psi_even: Any,
    psi_odd: Any,
    axis: int = -1,
    polarized: bool = False,
    pol_axis: int = -3,
) -> Any:
    """Reconstruct a full-domain field from positive half-domain ``(psi_even, psi_odd)``."""
    ev = psi_even if hasattr(psi_even, "shape") else xp.asarray(psi_even)
    od = psi_odd if hasattr(psi_odd, "shape") else xp.asarray(psi_odd)
    ax = axis % ev.ndim
    psi_pos = ev + od
    psi_neg = _flip_x_apply_dx(ev - od, ax, polarized=polarized, pol_axis=pol_axis)
    return xp.concatenate([psi_neg, psi_pos], axis=ax)


# ---------------------------------------------------------------------------
# Mirror-parity planar ASM propagation (DCT/DST along x, FFT along y)
# ---------------------------------------------------------------------------


def _propagate_single_parity_component(
    comp: Any,
    dx: float,
    dy: float,
    k: Any,
    d: Any,
    even_x: bool,
    nu_max: Any | None,
) -> tuple[Any, Any]:
    ny, n_half = comp.shape[-2], comp.shape[-1]
    ky_1d = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    ky = xp.asarray(ky_1d, dtype=xp.float64)[:, None]

    if even_x:
        kx_1d = np.pi * np.arange(0, n_half, dtype=np.float64) / (float(n_half) * dx)
        kx = xp.asarray(kx_1d, dtype=xp.float64)[None, :]
        spec = xp.fft.fft(dct_type2(comp, axis=-1), axis=-2)
        transfer, delta_c, _ = _asm_transfer(kx, ky, k, d, nu_max=nu_max)
        out = idct_type2(xp.fft.ifft(spec * transfer, axis=-2), axis=-1)
    else:
        kx_1d = np.pi * np.arange(1, n_half + 1, dtype=np.float64) / (float(n_half) * dx)
        kx = xp.asarray(kx_1d, dtype=xp.float64)[None, :]
        spec = xp.fft.fft(dst_type2(comp, axis=-1), axis=-2)
        transfer, delta_c, _ = _asm_transfer(kx, ky, k, d, nu_max=nu_max)
        out = idst_type2(xp.fft.ifft(spec * transfer, axis=-2), axis=-1)
    return out, delta_c


def propagate_mirror_parity(
    psi_half: Any,
    dx: float,
    dy: float,
    k: Any,
    d: Any,
    parity: str = "even",
    polarized: bool = False,
    carrier: Any = 0.0,
    nu_max: Any | None = None,
) -> tuple[Any, Any]:
    """Propagate a positive half-domain field (``x > 0``) via DCT/DST + FFT exact ASM.

    Matches full-domain 2D ASM on the half-sample symmetric grid ``x_j = (j - N_h + 0.5) * dx``
    to machine precision (``< 1e-12``) with half the spatial storage and transform work.

    For ``polarized=True`` (``P = 2`` at axis ``-3``), uses ``D_x = diag(-1, 1)``:
    - ``parity="even"``: ``E_x`` odd (DST-II), ``E_y`` even (DCT-II).
    - ``parity="odd"``:  ``E_x`` even (DCT-II), ``E_y`` odd (DST-II).
    """
    if parity not in ("even", "odd"):
        raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}.")
    arr = psi_half if hasattr(psi_half, "shape") else xp.asarray(psi_half)
    even_sector = parity == "even"

    if not polarized:
        out, delta_c = _propagate_single_parity_component(arr, dx, dy, k, d, even_x=even_sector, nu_max=nu_max)
        return out, carrier + delta_c

    if arr.ndim < 3 or arr.shape[-3] != 2:
        raise ValueError(f"Expected polarized half-domain shape (..., 2, Ny, N_half), got {arr.shape}.")
    ex = _slice_axis(arr, -3, 0, 1)
    ey = _slice_axis(arr, -3, 1, 2)
    ex_out, delta_c = _propagate_single_parity_component(ex, dx, dy, k, d, even_x=not even_sector, nu_max=nu_max)
    ey_out, _ = _propagate_single_parity_component(ey, dx, dy, k, d, even_x=even_sector, nu_max=nu_max)
    return xp.concatenate([ex_out, ey_out], axis=-3), carrier + delta_c


# ---------------------------------------------------------------------------
# Continuous translational symmetry along y (1D FFT in x batched over k_y)
# ---------------------------------------------------------------------------


def _index_axis(arr: Any, idx: np.ndarray, axis: int) -> Any:
    """Gather integer indices along ``axis`` via ``__getitem__`` (AD-safe on Autograd and JAX)."""
    slc = [slice(None)] * arr.ndim
    slc[axis] = idx
    return arr[tuple(slc)]


def propagate_translational_y(
    psi_x_ky: Any,
    kx: Any,
    ky: Any,
    k: Any,
    d: Any,
    carrier: Any = 0.0,
    nu_max: Any | None = None,
    ky_axis: int | None = None,
) -> tuple[Any, Any]:
    """Propagate a ``y``-invariant field via 1D FFT along ``x`` batched over ``k_y``.

    Skips FFT work for channels with ``|k_y| > nu_max`` (or ``|k_y| >= k`` when
    ``nu_max`` is ``None``) whenever ``ky``, ``k``, and ``nu_max`` are concrete.
    Supports ``(N_ky, Nx)``, ``(..., N_ky, Nx)``, and the §4.1.2 layout
    ``(N_lam, N_ky, K, P, Nx)`` with ``x`` on axis ``-1``.
    """
    arr = psi_x_ky if hasattr(psi_x_ky, "shape") else xp.asarray(psi_x_ky)
    kx_arr = kx if hasattr(kx, "shape") else xp.asarray(kx, dtype=xp.float64)
    ky_arr = ky if hasattr(ky, "shape") else xp.asarray(ky, dtype=xp.float64)

    if ky_arr.ndim == 1:
        if ky_axis is None:
            k_ax = 1 if arr.ndim == 5 else -2
        else:
            k_ax = ky_axis
        k_ax = k_ax % arr.ndim
        if arr.shape[k_ax] != ky_arr.shape[0]:
            raise ValueError(f"ky length {ky_arr.shape[0]} does not match axis {k_ax} size {arr.shape[k_ax]}.")
        ky_b = _reshape_1d(ky_arr, arr.ndim, k_ax)
    else:
        k_ax = -2 if ky_axis is None else (ky_axis % arr.ndim)
        ky_b = ky_arr

    kx_b = _reshape_1d(kx_arr, arr.ndim, -1) if kx_arr.ndim == 1 else kx_arr

    # Skip FFT work on out-of-cone |ky| channels when mask inputs are concrete.
    can_skip = (
        ky_arr.ndim == 1
        and isinstance(ky_arr, (np.ndarray,))
        and isinstance(k, (int, float, np.number))
        and (nu_max is None or isinstance(nu_max, (int, float, np.number)))
    )
    if can_skip:
        ky_np = np.asarray(ky_arr, dtype=np.float64)
        k_f = float(k)
        if nu_max is None:
            active_mask = np.abs(ky_np) < k_f
        else:
            active_mask = (np.abs(ky_np) <= float(nu_max)) & (np.abs(ky_np) < k_f)
        active_idx = np.flatnonzero(active_mask)
        if len(active_idx) == 0:
            return xp.zeros_like(arr), carrier + k * d
        if len(active_idx) < len(ky_np):
            inactive_idx = np.flatnonzero(~active_mask)
            perm = np.concatenate([active_idx, inactive_idx])
            inv_perm = np.argsort(perm)
            sub = _index_axis(arr, active_idx, k_ax)
            sub_ky = _reshape_1d(xp.asarray(ky_np[active_idx], dtype=xp.float64), arr.ndim, k_ax)
            sub_spec = xp.fft.fft(sub, axis=-1)
            sub_transfer, delta_c, _ = _asm_transfer(kx_b, sub_ky, k, d, nu_max=nu_max)
            sub_out = xp.fft.ifft(sub_spec * sub_transfer, axis=-1)
            zero_shape = list(arr.shape)
            zero_shape[k_ax] = len(inactive_idx)
            zeros = xp.zeros(tuple(zero_shape), dtype=sub_out.dtype)
            out = _index_axis(xp.concatenate([sub_out, zeros], axis=k_ax), inv_perm, k_ax)
            return out, carrier + delta_c

    spec = xp.fft.fft(arr, axis=-1)
    transfer, delta_c, _ = _asm_transfer(kx_b, ky_b, k, d, nu_max=nu_max)
    return xp.fft.ifft(spec * transfer, axis=-1), carrier + delta_c
