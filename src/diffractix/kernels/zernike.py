"""Pure ``xp`` Zernike polynomials, wavefront fitting, MTF, and Strehl kernels."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from numbers import Integral, Real
from typing import Any

import numpy as np

from diffractix.backend import tracing_errors, xp


def _check_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    return int(value)


def _check_positive_finite_radius(radius: Any, context: str) -> None:
    if isinstance(radius, (bool, np.bool_)):
        raise TypeError(f"{context} radius must be a positive finite real scalar, got bool.")
    if isinstance(radius, (complex, np.complexfloating)):
        raise TypeError(f"{context} radius must be real, got {radius!r}.")
    try:
        arr = np.asarray(radius)
    except (*tracing_errors(), TypeError, ValueError):
        return
    if arr.dtype == object:
        return
    if arr.dtype.kind == "b":
        raise TypeError(f"{context} radius must be real, got bool.")
    if arr.dtype.kind == "c":
        raise TypeError(f"{context} radius must be real, got complex.")
    if arr.dtype.kind not in "fiu":
        raise TypeError(f"{context} radius must be a real scalar, got dtype {arr.dtype}.")
    if arr.ndim != 0:
        raise ValueError(f"{context} radius must be a scalar, got shape {arr.shape}.")
    val = float(arr.item())
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{context} radius must be finite and > 0, got {val!r}.")


def _check_positive_finite_step(step: Any, name: str) -> float:
    if isinstance(step, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive finite real scalar, got bool.")
    if isinstance(step, (complex, np.complexfloating)) or not isinstance(step, (Real, np.number)):
        raise TypeError(f"{name} must be a positive finite real scalar, got {step!r}.")
    val = float(step)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {step!r}.")
    return val


def validate_zernike_nm(n: int, m: int) -> tuple[int, int]:
    """Validate and normalize Zernike radial/azimuthal indices ``(n, m)``."""
    n_i = _check_int(n, "n")
    m_i = _check_int(m, "m")
    if n_i < 0:
        raise ValueError(f"Radial order n must be >= 0, got {n_i}.")
    if abs(m_i) > n_i or (n_i - abs(m_i)) % 2 != 0:
        raise ValueError(f"Invalid Zernike indices (n={n_i}, m={m_i}): require |m| <= n and even n - |m|.")
    return n_i, m_i


def osa_to_nm(j: int) -> tuple[int, int]:
    """Convert ANSI/OSA 0-based single index ``j >= 0`` to ``(n, m)``."""
    j_i = _check_int(j, "j")
    if j_i < 0:
        raise ValueError(f"OSA index j must be >= 0, got {j_i}.")
    n = (math.isqrt(8 * j_i + 1) - 1) // 2
    m = 2 * j_i - n * (n + 2)
    return n, m


def noll_to_nm(j: int) -> tuple[int, int]:
    """Convert Noll 1-based single index ``j >= 1`` to ``(n, m)``."""
    j_i = _check_int(j, "j")
    if j_i < 1:
        raise ValueError(f"Noll index j must be >= 1, got {j_i}.")
    n = (math.isqrt(8 * (j_i - 1) + 1) - 1) // 2
    k = j_i - (n * (n + 1)) // 2 - 1
    m_abs = 2 * ((k + 1) // 2) if n % 2 == 0 else 2 * (k // 2) + 1
    if m_abs == 0:
        m = 0
    else:
        m = m_abs if j_i % 2 == 0 else -m_abs
    return n, m


@lru_cache(maxsize=None)
def _radial_poly_coeffs(n: int, m_abs: int) -> tuple[int, ...]:
    """Exact integer coefficients of ``P(rho^2)`` in ``R_n^m(rho) = rho^m * P(rho^2)``, highest power first."""
    k = (n - m_abs) // 2
    coeffs: list[int] = []
    for s in range(k + 1):
        c = math.comb(n - s, s) * math.comb(n - 2 * s, k - s)
        if s % 2 == 1:
            c = -c
        coeffs.append(c)
    return tuple(coeffs)


def _int_pow(x: Any, p: int) -> Any:
    """Compute ``x ** p`` for integer ``p >= 0`` using pure multiplication (AD-safe at ``x=0``)."""
    if p == 0:
        return 1.0 + 0.0 * x
    result: Any = None
    base = 1.0 * x
    exp = p
    while exp > 0:
        if exp & 1:
            result = base if result is None else result * base
        exp >>= 1
        if exp > 0:
            base = base * base
    return result


def zernike_radial(n: int, m_abs: int, rho: Any) -> Any:
    """Evaluate radial Zernike polynomial ``R_n^{m_abs}(rho)`` in pure ``xp``."""
    n_i = _check_int(n, "n")
    m_i = _check_int(m_abs, "m_abs")
    if m_i < 0:
        raise ValueError(f"m_abs must be >= 0, got {m_i}.")
    validate_zernike_nm(n_i, m_i)

    coeffs = _radial_poly_coeffs(n_i, m_i)
    r2 = rho * rho
    poly = float(coeffs[0]) + 0.0 * r2
    for c in coeffs[1:]:
        poly = poly * r2 + float(c)
    if m_i == 0:
        return poly
    return _int_pow(rho, m_i) * poly


def zernike_norm(n: int, m: int) -> float:
    """Orthonormalization factor on the unit disk (``sqrt(n+1)`` for ``m=0``, ``sqrt(2*(n+1))`` otherwise)."""
    return math.sqrt(n + 1) if m == 0 else math.sqrt(2 * (n + 1))


def zernike_nm(
    n: int,
    m: int,
    rho: Any,
    theta: Any,
    *,
    normalized: bool = True,
) -> Any:
    """Evaluate Zernike polynomial ``Z_n^m(rho, theta)`` on the unit disk in pure ``xp``."""
    n_i, m_i = validate_zernike_nm(n, m)
    radial = zernike_radial(n_i, abs(m_i), rho)
    if m_i == 0:
        val = radial + 0.0 * theta
    elif m_i > 0:
        val = radial * xp.cos(m_i * theta)
    else:
        val = radial * xp.sin((-m_i) * theta)
    if normalized:
        val = zernike_norm(n_i, m_i) * val
    return val


def _harmonic_table(u: Any, v: Any, m_max: int) -> tuple[list[Any], list[Any]]:
    """Compute Cartesian harmonics ``C_p = Re((u + i*v)^p)`` and ``S_p = Im((u + i*v)^p)``."""
    zero = 0.0 * (u + v)
    cs = [1.0 + zero]
    ss = [zero]
    for _ in range(m_max):
        c_prev, s_prev = cs[-1], ss[-1]
        cs.append(u * c_prev - v * s_prev)
        ss.append(v * c_prev + u * s_prev)
    return cs, ss


def zernike_modes_and_grad(
    modes: Sequence[tuple[int, int]],
    coeffs: Sequence[Any],
    x: Any,
    y: Any,
    radius: Any,
    *,
    normalized: bool = True,
) -> tuple[Any, Any, Any]:
    """Evaluate ``sum_i c_i Z_{n_i}^{m_i}(x/R, y/R)`` and its exact Cartesian gradient ``(dz/dx, dz/dy)``."""
    inv_r = 1.0 / radius
    u = x * inv_r
    v = y * inv_r
    rho2 = u * u + v * v
    zero = 0.0 * rho2
    if not modes:
        return zero, zero, zero

    m_max = max(abs(m) for _, m in modes)
    cs, ss = _harmonic_table(u, v, m_max)

    sag = zero
    du = zero
    dv = zero
    for (n, m), coeff in zip(modes, coeffs):
        m_abs = abs(m)
        p_coeffs = _radial_poly_coeffs(n, m_abs)
        poly = float(p_coeffs[0]) + zero
        dpoly = zero
        for c_val in p_coeffs[1:]:
            dpoly = dpoly * rho2 + poly
            poly = poly * rho2 + float(c_val)

        scale = coeff * (zernike_norm(n, m) if normalized else 1.0)
        if m == 0:
            sag = sag + scale * poly
            du = du + scale * (2.0 * u * dpoly)
            dv = dv + scale * (2.0 * v * dpoly)
        elif m > 0:
            h = cs[m_abs]
            hu = m_abs * cs[m_abs - 1]
            hv = -m_abs * ss[m_abs - 1]
            sag = sag + scale * (poly * h)
            du = du + scale * (2.0 * u * dpoly * h + poly * hu)
            dv = dv + scale * (2.0 * v * dpoly * h + poly * hv)
        else:
            h = ss[m_abs]
            hu = m_abs * ss[m_abs - 1]
            hv = m_abs * cs[m_abs - 1]
            sag = sag + scale * (poly * h)
            du = du + scale * (2.0 * u * dpoly * h + poly * hu)
            dv = dv + scale * (2.0 * v * dpoly * h + poly * hv)

    return sag, du * inv_r, dv * inv_r


def zernike_basis(
    x: Any,
    y: Any,
    radius: Any,
    *,
    max_order: int = 4,
    normalized: bool = True,
) -> tuple[Any, tuple[tuple[int, int], ...]]:
    """Evaluate OSA-ordered Zernike basis up to ``max_order`` in singularity-free Cartesian coordinates."""
    order = _check_int(max_order, "max_order")
    if order < 0:
        raise ValueError(f"max_order must be >= 0, got {order}.")

    inv_r = 1.0 / radius
    u = x * inv_r
    v = y * inv_r
    rho2 = u * u + v * v
    zero = 0.0 * rho2
    cs, ss = _harmonic_table(u, v, order)

    nm_list = tuple((n, m) for n in range(order + 1) for m in range(-n, n + 1, 2))
    basis: list[Any] = []
    for n, m in nm_list:
        m_abs = abs(m)
        p_coeffs = _radial_poly_coeffs(n, m_abs)
        poly = float(p_coeffs[0]) + zero
        for c_val in p_coeffs[1:]:
            poly = poly * rho2 + float(c_val)
        harm = cs[m_abs] if m >= 0 else ss[m_abs]
        mode = poly * harm
        if normalized:
            mode = zernike_norm(n, m) * mode
        basis.append(mode)
    return xp.stack(basis, axis=0), nm_list


def zernike_fit(
    wavefront: Any,
    x: Any,
    y: Any,
    radius: Any,
    *,
    max_order: int = 4,
    mask: Any | None = None,
    ridge: float = 1e-12,
) -> tuple[Any, tuple[tuple[int, int], ...]]:
    """Differentiable least-squares Zernike fit inside the circular pupil ``r <= radius``."""
    _check_positive_finite_radius(radius, "zernike_fit")
    B, nm_list = zernike_basis(x, y, radius, max_order=max_order, normalized=True)
    inv_r = 1.0 / radius
    u = x * inv_r
    v = y * inv_r
    in_pupil = (u * u + v * v) <= 1.0
    if mask is not None:
        w_mask = xp.where(in_pupil, xp.where(mask, 1.0, 0.0), 0.0)
    else:
        w_mask = xp.where(in_pupil, 1.0, 0.0)

    b_shape = xp.shape(B)
    n_modes = b_shape[0]
    n_pts = math.prod(b_shape[1:])

    B_flat = xp.reshape(B, (n_modes, n_pts))
    wf_flat = xp.reshape(1.0 * wavefront, (n_pts,))
    w_flat = xp.reshape(w_mask, (n_pts,))

    B_m = B_flat * w_flat[None, :]
    w_m = wf_flat * w_flat
    gram = xp.matmul(B_m, xp.transpose(B_m)) + ridge * xp.eye(n_modes)
    rhs = xp.matmul(B_m, w_m)
    coeffs = xp.linalg.solve(gram, rhs)
    return coeffs, nm_list


def compute_mtf(irradiance: Any, dx: float, dy: float) -> tuple[Any, Any, Any]:
    """Compute centered 2D Modulation Transfer Function ``(mtf_2d, fx, fy)`` with ``fx, fy`` in cycles/m."""
    irr_shape = xp.shape(irradiance)
    if len(irr_shape) != 2:
        raise ValueError(f"compute_mtf requires a 2D irradiance array, got shape {irr_shape}.")
    dx_val = _check_positive_finite_step(dx, "dx")
    dy_val = _check_positive_finite_step(dy, "dy")
    ny, nx = irr_shape
    total = xp.sum(irradiance)
    valid = total > 1e-30
    total_safe = xp.where(valid, total, 1.0)

    otf_s = xp.fft.fftshift(xp.fft.fft2(irradiance))
    mag_sq = xp.real(otf_s) ** 2 + xp.imag(otf_s) ** 2
    pos = valid & (mag_sq > 0.0)
    mag = xp.where(pos, xp.sqrt(xp.where(pos, mag_sq, 1.0)), 0.0)
    mtf_2d = xp.where(valid, mag / total_safe, 0.0)

    fx = xp.asarray(np.fft.fftshift(np.fft.fftfreq(nx, d=dx_val)), dtype=xp.float64)
    fy = xp.asarray(np.fft.fftshift(np.fft.fftfreq(ny, d=dy_val)), dtype=xp.float64)
    return mtf_2d, fx, fy


def mtf_slices(irradiance: Any, dx: float, dy: float) -> tuple[Any, Any, Any, Any]:
    """Return positive-frequency 1D tangential and sagittal MTF slices ``(fx_pos, mtf_x, fy_pos, mtf_y)``."""
    mtf_2d, fx, fy = compute_mtf(irradiance, dx, dy)
    ny, nx = xp.shape(mtf_2d)
    cy, cx = ny // 2, nx // 2
    return fx[cx:], mtf_2d[cy, cx:], fy[cy:], mtf_2d[cy:, cx]


def strehl_from_rms(rms_opd: Any, wavelength: Any) -> Any:
    """Compute Marechal approximation ``exp(-(2 * pi * rms_opd / wavelength)^2)``."""
    phase_rms = (2.0 * np.pi * rms_opd) / wavelength
    return xp.exp(-(phase_rms * phase_rms))
