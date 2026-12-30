"""Planar wave propagation kernels: FFT2/IFFT2, ASM, RSC, Smooth BL-ASM, Bluestein (Core Invariant C3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from diffractix.backend import require, xp
from diffractix.kernels.phase import reduced_phasor


def spatial_freq_grid(nx: int, ny: int, dx: float, dy: float) -> tuple[Any, Any]:
    """Return unshifted ``(kx, ky)`` grids [rad/m] of shape ``(ny, nx)`` in float64."""
    kx_1d = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky_1d = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    kx_2d, ky_2d = np.meshgrid(kx_1d, ky_1d, indexing="xy")
    return xp.asarray(kx_2d, dtype=xp.float64), xp.asarray(ky_2d, dtype=xp.float64)


def _is_concrete_zero(value: Any) -> bool:
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return float(value) == 0.0
    return False


def fft2_scaled(
    u: Any,
    dx: float,
    dy: float,
    kx: Any | None = None,
    ky: Any | None = None,
    x0: Any = 0.0,
    y0: Any = 0.0,
) -> Any:
    """Continuous-scaled unshifted forward 2D FFT with grid-origin phase factor."""
    u_k = (dx * dy) * xp.fft.fft2(u, axes=(-2, -1))
    if not (_is_concrete_zero(x0) and _is_concrete_zero(y0)):
        if kx is None or ky is None:
            kx, ky = spatial_freq_grid(u.shape[-1], u.shape[-2], dx, dy)
        origin_phase, _ = reduced_phasor(-(kx * x0 + ky * y0), 0.0)
        u_k = u_k * origin_phase
    return u_k


def ifft2_scaled(
    u_k: Any,
    dx: float,
    dy: float,
    kx: Any | None = None,
    ky: Any | None = None,
    x0: Any = 0.0,
    y0: Any = 0.0,
) -> Any:
    """Continuous-scaled unshifted inverse 2D FFT with grid-origin phase factor."""
    spec = u_k
    if not (_is_concrete_zero(x0) and _is_concrete_zero(y0)):
        if kx is None or ky is None:
            kx, ky = spatial_freq_grid(u_k.shape[-1], u_k.shape[-2], dx, dy)
        origin_phase, _ = reduced_phasor(kx * x0 + ky * y0, 0.0)
        spec = spec * origin_phase
    return xp.fft.ifft2(spec, axes=(-2, -1)) / (dx * dy)


def asm_padding_bound(L_in: Any, L_out: Any, d: Any, nu_max: Any, k: Any) -> Any:
    """Return minimum padded box width ``L_box`` for alias-free planar ASM propagation.

    Computes ``max(2*|d|*max|k_j/k_z|, (L_in + L_out)/2 + |d|*max|k_j/k_z|)`` on ``Omega``.
    """
    require(xp.all(k > 0.0), "Wavenumber k must be positive.")
    require(xp.all((nu_max >= 0.0) & (nu_max < k)), "nu_max must satisfy 0 <= nu_max < k.")
    rad = k * k - nu_max * nu_max
    tan_max = nu_max / xp.sqrt(xp.where(rad > 0.0, rad, 1.0))
    spread = xp.abs(d) * tan_max
    return xp.maximum(2.0 * spread, 0.5 * (L_in + L_out) + spread)


def project_spectrum(psi_k: Any, kx: Any, ky: Any, nu_max: Any) -> tuple[Any, Any]:
    """Project angular spectrum onto ``nu <= nu_max`` and return ``(psi_k_proj, eta_loss)``.

    ``eta_loss`` is the discarded squared-norm fraction ``||(I - Q_Omega) psi_k||^2 / ||psi_k||^2``.
    """
    nu_sq = kx * kx + ky * ky
    mask = nu_sq <= (nu_max * nu_max)
    psi_k_proj = xp.where(mask, psi_k, 0.0)
    psi_k_disc = xp.where(mask, 0.0, psi_k)
    total_energy = xp.sum(xp.real(psi_k) ** 2 + xp.imag(psi_k) ** 2)
    disc_energy = xp.sum(xp.real(psi_k_disc) ** 2 + xp.imag(psi_k_disc) ** 2)
    valid = total_energy > 0.0
    safe_total = xp.where(valid, total_energy, 1.0)
    eta_loss = xp.where(valid, disc_energy / safe_total, 0.0)
    return psi_k_proj, eta_loss


def _asm_transfer(
    kx: Any,
    ky: Any,
    k: Any,
    d: Any,
    nu_max: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Return ``(transfer_rel, delta_carrier, mask)`` with cancellation-free ``(kz - k) * d``."""
    nu_sq = kx * kx + ky * ky
    k_sq = k * k
    rad_raw = k_sq - nu_sq
    mask = rad_raw > 0.0
    if nu_max is not None:
        mask = mask & (nu_sq <= (nu_max * nu_max))
    rad_safe = xp.where(mask, rad_raw, 1.0)
    kz = xp.where(mask, xp.sqrt(rad_safe), k)
    # Exact algebraic identity: kz - k = -nu^2 / (kz + k) avoids catastrophic cancellation.
    phi_rel = xp.where(mask, -nu_sq * d / (kz + k), 0.0)
    phasor, _ = reduced_phasor(phi_rel, 0.0)
    transfer = xp.where(mask, phasor, 0.0)
    return transfer, k * d, mask


def propagate_asm(
    psi_k: Any,
    kx: Any,
    ky: Any,
    k: Any,
    d: Any,
    nu_max: Any | None = None,
    carrier: Any = 0.0,
) -> tuple[Any, Any]:
    """Propagate angular spectrum ``psi_k`` by distance ``d`` using exact ASM on ``Omega``."""
    transfer, delta_c, _ = _asm_transfer(kx, ky, k, d, nu_max=nu_max)
    return psi_k * transfer, carrier + delta_c


def _rsc_kernel_pos(x: Any, y: Any, k: Any, d_pos: Any) -> Any:
    """Carrier-factored Rayleigh-Sommerfeld kernel ``K_d(x, y) * exp(-i * k * d)`` for ``d > 0``."""
    r_sq = x * x + y * y
    R = xp.sqrt(r_sq + d_pos * d_pos)
    # R - d = r^2 / (R + d) avoids cancellation at large propagation distances.
    phi_rel = k * r_sq / (R + d_pos)
    phasor, _ = reduced_phasor(phi_rel, 0.0)
    return -(1.0 / (2.0 * np.pi)) * (d_pos / (R * R)) * (1j * k - 1.0 / R) * phasor


def rsc_kernel(x: Any, y: Any, k: Any, d: Any) -> Any:
    """Carrier-factored Rayleigh-Sommerfeld kernel honoring ``K_{-d}(x) = conj(K_d(-x))``."""
    if isinstance(d, (int, float, np.number)) and not isinstance(d, bool):
        if float(d) > 0.0:
            return _rsc_kernel_pos(x, y, k, d)
        if float(d) < 0.0:
            return xp.conj(_rsc_kernel_pos(-x, -y, k, -d))
        raise ValueError("rsc_kernel requires d != 0 (d = 0 is the identity).")
    is_neg = d < 0.0
    d_abs = xp.abs(d)
    d_safe = xp.where(d_abs > 0.0, d_abs, 1.0)
    k_fwd = _rsc_kernel_pos(x, y, k, d_safe)
    k_bwd = xp.conj(_rsc_kernel_pos(-x, -y, k, d_safe))
    return xp.where(is_neg, k_bwd, k_fwd)


def propagate_rsc(
    psi: Any,
    dx: float,
    dy: float,
    k: Any,
    d: Any,
    nu_max: Any | None = None,
    carrier: Any = 0.0,
) -> tuple[Any, Any]:
    """Propagate spatial field ``psi`` via linear-convolution Rayleigh-Sommerfeld diffraction.

    For ``d < 0`` on lossless ``Omega``, evaluates the exact adjoint dual
    ``K_{-d}(x) = conj(K_d(-x))``. ``d = 0`` reduces to the identity (projected onto
    ``nu_max`` when provided).
    """
    ny, nx = psi.shape[-2], psi.shape[-1]
    psi_in = psi
    if nu_max is not None:
        kx, ky = spatial_freq_grid(nx, ny, dx, dy)
        psi_k, _ = project_spectrum(fft2_scaled(psi_in, dx, dy, kx, ky), kx, ky, nu_max)
        psi_in = ifft2_scaled(psi_k, dx, dy, kx, ky)

    if _is_concrete_zero(d):
        return psi_in, carrier

    # 2x zero-padding eliminates circular wraparound for linear convolution.
    pad_y, pad_x = 2 * ny, 2 * nx
    pad_width = [(0, 0)] * (psi_in.ndim - 2) + [(0, ny), (0, nx)]
    psi_pad = xp.pad(psi_in, pad_width)

    ix = np.fft.fftfreq(pad_x, d=1.0 / pad_x) * dx
    iy = np.fft.fftfreq(pad_y, d=1.0 / pad_y) * dy
    x_off, y_off = np.meshgrid(ix, iy, indexing="xy")
    x_off = xp.asarray(x_off, dtype=xp.float64)
    y_off = xp.asarray(y_off, dtype=xp.float64)

    is_zero = d == 0.0
    d_safe = xp.where(is_zero, 1.0, d)
    kernel = rsc_kernel(x_off, y_off, k, d_safe)

    conv = xp.fft.ifft2(
        xp.fft.fft2(psi_pad, axes=(-2, -1)) * xp.fft.fft2(kernel, axes=(-2, -1)),
        axes=(-2, -1),
    ) * (dx * dy)
    out = conv[..., :ny, :nx]
    if nu_max is not None:
        kx, ky = spatial_freq_grid(nx, ny, dx, dy)
        out_k, _ = project_spectrum(fft2_scaled(out, dx, dy, kx, ky), kx, ky, nu_max)
        out = ifft2_scaled(out_k, dx, dy, kx, ky)
    out = xp.where(is_zero, psi_in, out)
    return out, carrier + k * d


def _quintic_smoothstep(r: Any, delta: Any) -> Any:
    """C^2 quintic smoothstep tapering from 1 at ``r <= 1 - delta`` to 0 at ``r >= 1``."""
    delta_safe = xp.maximum(xp.minimum(delta, 0.5), 1e-12)
    t = xp.clip((1.0 - r) / delta_safe, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def propagate_bl_asm(
    psi_k: Any,
    kx: Any,
    ky: Any,
    k: Any,
    d: Any,
    Lx: float,
    Ly: float,
    taper_width: float = 3.0,
    carrier: Any = 0.0,
    nu_max: Any | None = None,
) -> tuple[Any, Any]:
    """Smooth band-limited ASM with coupled Nyquist cutoff and C^2 quintic taper."""
    transfer, delta_c, _ = _asm_transfer(kx, ky, k, d, nu_max=nu_max)

    k_sq = k * k
    inv_klim_x_sq = (1.0 + (2.0 * d / Lx) ** 2) / k_sq
    inv_klim_y_sq = (1.0 + (2.0 * d / Ly) ** 2) / k_sq

    rx_sq = kx * kx * inv_klim_x_sq + ky * ky / k_sq
    ry_sq = kx * kx / k_sq + ky * ky * inv_klim_y_sq

    rx_pos = rx_sq > 0.0
    ry_pos = ry_sq > 0.0
    rx = xp.where(rx_pos, xp.sqrt(xp.where(rx_pos, rx_sq, 1.0)), 0.0)
    ry = xp.where(ry_pos, xp.sqrt(xp.where(ry_pos, ry_sq, 1.0)), 0.0)

    dkx = 2.0 * np.pi / Lx
    dky = 2.0 * np.pi / Ly
    delta_x = taper_width * dkx * xp.sqrt(inv_klim_x_sq)
    delta_y = taper_width * dky * xp.sqrt(inv_klim_y_sq)

    window = _quintic_smoothstep(rx, delta_x) * _quintic_smoothstep(ry, delta_y)
    return psi_k * transfer * window, carrier + delta_c


def _bluestein_1d_ifft(
    spec: Any,
    d_in: float,
    scale: Any,
    origin_out: Any,
    axis: int,
) -> Any:
    """Evaluate 1D continuous-scaled inverse FT from shifted-order spectrum via Chirp-Z."""
    axis = axis % spec.ndim
    n = spec.shape[axis]
    m_len = 1 << (2 * n - 1).bit_length()
    box_len = float(n) * d_in
    dk = 2.0 * np.pi / box_len
    d_out = scale * d_in
    alpha = dk * d_out
    k_min = -2.0 * np.pi * float(n // 2) / box_len

    idx = xp.asarray(np.arange(n, dtype=np.float64))
    idx_sq = idx * idx
    x_out = origin_out + idx * d_out

    pre_phase, _ = reduced_phasor(idx * dk * origin_out + 0.5 * alpha * idx_sq, 0.0)
    post_phase, _ = reduced_phasor(k_min * x_out + 0.5 * alpha * idx_sq, 0.0)

    shape = [1] * spec.ndim
    shape[axis] = n
    pre_phase = xp.reshape(pre_phase, tuple(shape))
    post_phase = xp.reshape(post_phase, tuple(shape))

    a = spec * pre_phase
    pad_width = [(0, 0)] * spec.ndim
    pad_width[axis] = (0, m_len - n)
    a_pad = xp.pad(a, pad_width)

    # Chirp kernel b[k] = exp(-i * alpha * n_off^2 / 2) in wrapped linear-conv order.
    n_pos = xp.asarray(np.arange(n, dtype=np.float64))
    n_neg = xp.asarray(np.arange(-(n - 1), 0, dtype=np.float64))
    b_pos, _ = reduced_phasor(-0.5 * alpha * (n_pos * n_pos), 0.0)
    b_neg, _ = reduced_phasor(-0.5 * alpha * (n_neg * n_neg), 0.0)
    n_mid = m_len - (2 * n - 1)
    if n_mid > 0:
        b = xp.concatenate([b_pos, xp.zeros(n_mid, dtype=b_pos.dtype), b_neg])
    else:
        b = xp.concatenate([b_pos, b_neg])
    b = xp.reshape(b, tuple(1 if i != axis else m_len for i in range(spec.ndim)))

    conv_full = xp.fft.ifft(
        xp.fft.fft(a_pad, axis=axis) * xp.fft.fft(b, axis=axis),
        axis=axis,
    )
    slc = [slice(None)] * spec.ndim
    slc[axis] = slice(0, n)
    conv = conv_full[tuple(slc)]
    return (post_phase * conv) / box_len


def propagate_bluestein(
    psi_k: Any,
    kx: Any,
    ky: Any,
    k: Any,
    d: Any,
    scale: Any,
    x0: Any,
    y0: Any,
    dx: float,
    dy: float,
    carrier: Any = 0.0,
    nu_max: Any | None = None,
) -> tuple[Any, Any]:
    """Propagate ``psi_k`` by distance ``d`` onto a scaled output grid via Bluestein Chirp-Z."""
    if isinstance(scale, tuple):
        sx, sy = scale
    else:
        sx, sy = scale, scale

    psi_k_d, new_carrier = propagate_asm(psi_k, kx, ky, k, d, nu_max=nu_max, carrier=carrier)
    spec_shifted = xp.fft.fftshift(psi_k_d, axes=(-2, -1))
    tmp = _bluestein_1d_ifft(spec_shifted, dx, sx, x0, axis=-1)
    psi_out = _bluestein_1d_ifft(tmp, dy, sy, y0, axis=-2)
    return psi_out, new_carrier
