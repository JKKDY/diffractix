"""Electromagnetic field reconstruction and detector observables (Core Invariant C1)."""

from __future__ import annotations

from typing import Any

from diffractix.backend import xp

# Vacuum wave impedance mu_0 * c_0 [Ohm].
Z_VAC = 376.730313668


def _propagating_kz(
    kx: Any,
    ky: Any,
    k: Any,
    nu_max: float | None = None,
) -> tuple[Any, Any]:
    """Return ``(kz, valid_mask)`` on the propagating cone ``Omega``."""
    nu_sq = kx * kx + ky * ky
    rad_raw = k * k - nu_sq
    mask = rad_raw > 0.0
    if nu_max is not None:
        mask = mask & (nu_sq <= (nu_max * nu_max))
    rad_safe = xp.where(mask, rad_raw, 1.0)
    kz = xp.where(mask, xp.sqrt(rad_safe), 0.0)
    return kz, mask


def _split_transverse(psi: Any) -> tuple[Any, Any]:
    """Extract ``(Ex, Ey)`` of shape ``(K, Ny, Nx)`` from scalar or vector field arrays."""
    if psi.ndim == 3:
        ex = psi
        ey = 0.0 * ex
        return ex, ey
    if psi.ndim == 4:
        ex = psi[:, 0, :, :]
        if psi.shape[1] == 2:
            ey = psi[:, 1, :, :]
        else:
            ey = 0.0 * ex
        return ex, ey
    raise ValueError(f"Expected field array with shape (K, P, Ny, Nx) or (K, Ny, Nx), got {psi.shape}.")


def reconstruct_ez(
    Ex_k: Any,
    Ey_k: Any,
    kx: Any,
    ky: Any,
    kz: Any,
    mask: Any | None = None,
) -> Any:
    """Reconstruct longitudinal spectrum ``Ez_k = -(kx * Ex_k + ky * Ey_k) / kz`` on ``Omega``."""
    valid = xp.abs(kz) > 1e-15
    if mask is not None:
        valid = valid & mask
    kz_safe = xp.where(valid, kz, 1.0)
    return xp.where(valid, -(kx * Ex_k + ky * Ey_k) / kz_safe, 0.0)


def reconstruct_H_k(
    Ex_k: Any,
    Ey_k: Any,
    Ez_k: Any,
    kx: Any,
    ky: Any,
    kz: Any,
    k_vac: Any,
    z_vac: float = Z_VAC,
) -> tuple[Any, Any, Any]:
    """Reconstruct magnetic spectrum ``H_k = (k x E_k) / (k_vac * z_vac)``."""
    inv_scale = 1.0 / (k_vac * z_vac)
    Hx_k = (ky * Ez_k - kz * Ey_k) * inv_scale
    Hy_k = (kz * Ex_k - kx * Ez_k) * inv_scale
    Hz_k = (kx * Ey_k - ky * Ex_k) * inv_scale
    return Hx_k, Hy_k, Hz_k


def poynting_flux(
    psi_k: Any,
    kx: Any,
    ky: Any,
    k: Any,
    dx: float,
    dy: float,
    k_vac: Any,
    z_vac: float = Z_VAC,
    *,
    x0: float = 0.0,
    y0: float = 0.0,
    nu_max: float | None = None,
) -> tuple[Any, Any]:
    """Compute spatial normal Poynting irradiance ``I_z`` and spectral Parseval power ``P_z``.

    Parameters
    ----------
    psi_k : array_like
        Continuous-scaled angular spectrum of shape ``(K, P, Ny, Nx)`` or ``(K, Ny, Nx)``
        in standard unshifted Fourier frequency order.
    kx, ky : array_like
        Transverse wavevector grids [rad/m], broadcastable to ``(Ny, Nx)``.
    k : float
        Medium wavenumber ``n * k_vac`` [rad/m].
    dx, dy : float
        Spatial grid spacings [m].
    k_vac : float
        Vacuum wavenumber ``2 * pi / wavelength`` [rad/m].
    z_vac : float, optional
        Vacuum wave impedance [Ohm]. Defaults to ``376.730313668``.
    x0, y0 : float, optional
        Spatial grid origin [m] for the inverse scaled transform. Defaults to ``0.0``.
    nu_max : float, optional
        Maximum admitted transverse wavenumber [rad/m]. Defaults to ``None`` (full cone ``< k``).

    Returns
    -------
    I_z : array_like
        Spatial normal Poynting irradiance ``0.5 * Re(sum_m (E_m x conj(H_m))_z)``
        of shape ``(Ny, Nx)``.
    P_z_spectral : array_like
        Total transmitted power computed via the exact Parseval spectral quadratic form.
    """
    from diffractix.kernels.planar import ifft2_scaled

    ny, nx = psi_k.shape[-2], psi_k.shape[-1]
    a_box = float(nx * ny) * dx * dy

    kz, mask = _propagating_kz(kx, ky, k, nu_max=nu_max)
    Ex_k_raw, Ey_k_raw = _split_transverse(psi_k)
    Ex_k = xp.where(mask, Ex_k_raw, 0.0)
    Ey_k = xp.where(mask, Ey_k_raw, 0.0)

    Ez_k = reconstruct_ez(Ex_k, Ey_k, kx, ky, kz, mask=mask)
    Hx_k, Hy_k, _ = reconstruct_H_k(Ex_k, Ey_k, Ez_k, kx, ky, kz, k_vac, z_vac)

    Ex = ifft2_scaled(Ex_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
    Ey = ifft2_scaled(Ey_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
    Hx = ifft2_scaled(Hx_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
    Hy = ifft2_scaled(Hy_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)

    I_z = 0.5 * xp.sum(xp.real(Ex * xp.conj(Hy) - Ey * xp.conj(Hx)), axis=0)

    k_sq = k * k
    kz_safe = xp.where(mask, kz, 1.0)
    ex_sq = xp.real(Ex_k) ** 2 + xp.imag(Ex_k) ** 2
    ey_sq = xp.real(Ey_k) ** 2 + xp.imag(Ey_k) ** 2
    quad = (
        (k_sq - ky * ky) * ex_sq
        + (k_sq - kx * kx) * ey_sq
        + 2.0 * kx * ky * xp.real(Ex_k * xp.conj(Ey_k))
    )
    P_z_spectral = xp.sum(xp.where(mask, quad / kz_safe, 0.0)) / (2.0 * k_vac * z_vac * a_box)
    return I_z, P_z_spectral


def stokes_parameters(psi: Any) -> tuple[Any, Any, Any, Any]:
    """Compute local transverse Stokes parameters ``(S0, S1, S2, S3)``.

    Follows the ``e^{-i omega t}`` convention:
    ``S0 = C_xx + C_yy``, ``S1 = C_xx - C_yy``,
    ``S2 = 2 Re(C_xy)``, ``S3 = -2 Im(C_xy)`` with ``C_xy = sum_m E_{x,m} conj(E_{y,m})``.
    """
    Ex, Ey = _split_transverse(psi)
    C_xx = xp.sum(xp.real(Ex) ** 2 + xp.imag(Ex) ** 2, axis=0)
    C_yy = xp.sum(xp.real(Ey) ** 2 + xp.imag(Ey) ** 2, axis=0)
    C_xy = xp.sum(Ex * xp.conj(Ey), axis=0)
    return C_xx + C_yy, C_xx - C_yy, 2.0 * xp.real(C_xy), -2.0 * xp.imag(C_xy)


def degree_of_polarization(
    S0: Any,
    S1: Any,
    S2: Any,
    S3: Any,
    dark_tol: float = 1e-30,
) -> tuple[Any, Any, Any]:
    """Compute ``(D, D_sq, valid_mask)`` with explicit dark-pixel validity masking."""
    valid_mask = S0 > dark_tol
    S0_safe = xp.where(valid_mask, S0, 1.0)
    num_sq = S1 * S1 + S2 * S2 + S3 * S3
    D_sq = xp.where(valid_mask, num_sq / (S0_safe * S0_safe), 0.0)
    pos = valid_mask & (num_sq > 0.0)
    D = xp.where(pos, xp.sqrt(xp.where(pos, D_sq, 1.0)), 0.0)
    return D, D_sq, valid_mask


def second_moment_width(
    irradiance: Any,
    x: Any,
    y: Any,
    dark_tol: float = 1e-30,
) -> tuple[Any, Any, Any, Any]:
    """Compute ISO 11146 ``(centroid, wx, wy, valid)`` from spatial irradiance ``I(y, x)``.

    ``wx`` and ``wy`` are the ``2 * sigma`` second-moment beam radii (equal to the
    ``1/e^2`` radius for a fundamental Gaussian beam).
    """
    X = x[None, :] if xp.ndim(x) == 1 else x
    Y = y[:, None] if xp.ndim(y) == 1 else y

    total = xp.sum(irradiance)
    valid = total > dark_tol
    total_safe = xp.where(valid, total, 1.0)

    x_bar = xp.where(valid, xp.sum(irradiance * X) / total_safe, 0.0)
    y_bar = xp.where(valid, xp.sum(irradiance * Y) / total_safe, 0.0)

    var_x = xp.where(valid, xp.sum(irradiance * (X - x_bar) ** 2) / total_safe, 0.0)
    var_y = xp.where(valid, xp.sum(irradiance * (Y - y_bar) ** 2) / total_safe, 0.0)

    vx_pos = valid & (var_x > 0.0)
    vy_pos = valid & (var_y > 0.0)
    wx = xp.where(vx_pos, 2.0 * xp.sqrt(xp.where(vx_pos, var_x, 1.0)), 0.0)
    wy = xp.where(vy_pos, 2.0 * xp.sqrt(xp.where(vy_pos, var_y, 1.0)), 0.0)

    centroid = xp.stack([x_bar, y_bar])
    return centroid, wx, wy, valid
