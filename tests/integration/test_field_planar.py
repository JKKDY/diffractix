"""Slice 2B tests: phase reduction (C2), observables (C1), planar propagators (C3), Field & FieldFamily."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import grad, jit, xp
from diffractix.compiler import AtomicNode
from diffractix.elements.aperture import Aperture
from diffractix.elements.interface import Interface
from diffractix.elements.jones import Polarizer, Retarder
from diffractix.elements.mirror import Mirror
from diffractix.elements.plane import Plane
from diffractix.elements.space import Space
from diffractix.elements.thin_lens import ThinLens
from diffractix.geometry import Frame
from diffractix.graph import Parameter
from diffractix.kernels.observables import (
    Z_VAC,
    degree_of_polarization,
    poynting_flux,
    reconstruct_H_k,
    reconstruct_ez,
    second_moment_width,
    stokes_parameters,
)
from diffractix.kernels.phase import reduced_phasor
from diffractix.kernels.planar import (
    asm_padding_bound,
    fft2_scaled,
    ifft2_scaled,
    project_spectrum,
    propagate_asm,
    propagate_bl_asm,
    propagate_bluestein,
    propagate_rsc,
    rsc_kernel,
    spatial_freq_grid,
)
from diffractix.states.field import (
    FIELD_FAMILY,
    DomainSwitchNode,
    Field,
    ProjectSpectrumNode,
    field_family,
)
from diffractix.states.gaussian import GaussianBeam, gaussian_family
from diffractix.states.protocols import FieldGridHint
from diffractix.states.state import Beam
from diffractix.system.errors import SystemValidationError
from diffractix.units import mm, nm, um


# ---------------------------------------------------------------------------
# Helpers: minimal FieldLike Gaussian and PlaneWave test sources
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class _GaussianSource(Beam):
    w0: float = 0.5 * mm
    x_shift: float = 0.0
    y_shift: float = 0.0
    amplitude: float = 1.0
    jones: Any | None = None

    def grid_hint(self) -> FieldGridHint:
        half = 4.0 * self.w0
        wl = float(self.wavelength.evaluate()) if hasattr(self.wavelength, "evaluate") else float(self.wavelength)
        n_val = float(self.n.evaluate()) if hasattr(self.n, "evaluate") else float(self.n)
        k = 2.0 * np.pi * n_val / wl
        nu_max = min(6.0 / self.w0, 0.9 * k)
        return FieldGridHint(
            x_bounds=(self.x_shift - half, self.x_shift + half),
            y_bounds=(self.y_shift - half, self.y_shift + half),
            max_freq=nu_max,
        )

    def sample_field(self, x: Any, y: Any) -> Any:
        r2 = (x - self.x_shift) ** 2 + (y - self.y_shift) ** 2
        return self.amplitude * xp.exp(-r2 / (self.w0 * self.w0))


@dataclass(eq=False, kw_only=True)
class _PlaneWaveSource(Beam):
    kx: float = 0.0
    ky: float = 0.0
    amplitude: float = 1.0
    jones: Any | None = None

    def grid_hint(self) -> FieldGridHint:
        raise ValueError("PlaneWave has infinite extent; pass explicit Field(..., width=...).")

    def sample_field(self, x: Any, y: Any) -> Any:
        return self.amplitude * xp.exp(1j * (self.kx * x + self.ky * y))


_GaussianSource.native_family = FIELD_FAMILY
_PlaneWaveSource.native_family = FIELD_FAMILY


# ---------------------------------------------------------------------------
# C2: reduced_phasor — float64 precision, wrap-free custom VJP, interference
# ---------------------------------------------------------------------------


def test_c2_reduced_phasor_wrap_free_vjp_and_dot_test():
    rng = np.random.default_rng(42)

    # Test across +-pi wrap boundaries and macroscopic 1e7-radian phases
    base_phases = np.array(
        [-np.pi, np.pi, 3.0 * np.pi, 1e7 - np.pi, 1e7, 1e7 + np.pi, -1e7 + 0.123456789],
        dtype=np.float64,
    )
    carriers = np.array([0.0, 0.0, 2.0 * np.pi, 1e7, 1e7, 1e7, -1e7], dtype=np.float64)

    for phi_val, car_val in zip(base_phases, carriers):
        h, c_out = reduced_phasor(phi_val, car_val)
        expected = np.exp(1j * (phi_val - car_val))
        assert np.dtype(np.asarray(h).dtype) == np.complex128
        np.testing.assert_allclose(np.asarray(h), expected, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(float(c_out), car_val, atol=0.0, rtol=0.0)

    # Exact linear inner-product dot test: <g_bilin, J v> == <J^T g_bilin, v>
    phi_arr = xp.asarray(np.array([-np.pi, np.pi, 1e7 - np.pi, 1e7 + 0.37, -1e7 + 2.5], dtype=np.float64))
    car_arr = xp.asarray(np.array([0.0, 0.0, 1e7, 1e7, -1e7], dtype=np.float64))
    g_h_real = rng.normal(size=phi_arr.shape)
    g_h_imag = rng.normal(size=phi_arr.shape)
    g_c_vec = rng.normal(size=phi_arr.shape)
    v_phi = rng.normal(size=phi_arr.shape)
    v_car = rng.normal(size=phi_arr.shape)

    # Scalar loss implementing real inner product Re(conj(g_H) * h) + g_c * c_out
    g_H = xp.asarray(g_h_real + 1j * g_h_imag)
    g_c = xp.asarray(g_c_vec)

    def dot_loss(p, c):
        h, c_out = reduced_phasor(p, c)
        return xp.sum(xp.real(xp.conj(g_H) * h) + g_c * c_out)

    gp = np.asarray(grad(dot_loss, 0)(phi_arr, car_arr))
    gc = np.asarray(grad(dot_loss, 1)(phi_arr, car_arr))
    lhs = float(np.sum(gp * v_phi + gc * v_car))

    h_val, _ = reduced_phasor(phi_arr, car_arr)
    dh = 1j * np.asarray(h_val) * (v_phi - v_car)
    rhs = float(np.sum(np.real(np.conj(np.asarray(g_H)) * dh) + g_c_vec * v_car))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=1e-12)

    # Scalar carrier broadcasting + analytic & FD checks across exact pi wrap
    def wrap_loss(p):
        h, _ = reduced_phasor(p, 1e7)
        return xp.sum(xp.real(h) + 0.7 * xp.imag(h))

    p_wrap = xp.asarray(np.array([1e7 + np.pi, 1e7 - np.pi, 1e7 + 3.0 * np.pi]))
    g_wrap = np.asarray(grad(wrap_loss)(p_wrap))
    # Exact derivative at phi - carrier = (2n+1)*pi is -sin(pi) + 0.7*cos(pi) = -0.7
    np.testing.assert_allclose(g_wrap, -0.7, atol=1e-9, rtol=1e-9)
    eps = 1e-4  # ulp(1e7) ~ 1.86e-9, so FD rounding noise is ~ulp/(2*eps) ~ 1e-5
    fd_wrap = np.array(
        [
            (float(wrap_loss(p_wrap + eps * e)) - float(wrap_loss(p_wrap - eps * e))) / (2.0 * eps)
            for e in np.eye(len(p_wrap))
        ]
    )
    np.testing.assert_allclose(g_wrap, fd_wrap, atol=1e-5, rtol=1e-5)

    def wrap_loss_mod(p):
        h, _ = reduced_phasor(p, 0.0)
        return xp.sum(xp.real(h) + 0.7 * xp.imag(h))

    p_mod = xp.asarray(np.array([-np.pi, np.pi, 3.0 * np.pi]))
    g_mod = np.asarray(grad(wrap_loss_mod)(p_mod))
    eps_mod = 1e-7
    fd_mod = np.array(
        [
            (float(wrap_loss_mod(p_mod + eps_mod * e)) - float(wrap_loss_mod(p_mod - eps_mod * e))) / (2.0 * eps_mod)
            for e in np.eye(len(p_mod))
        ]
    )
    np.testing.assert_allclose(g_mod, fd_mod, atol=1e-8, rtol=1e-8)

    # Exact destructive interference across pi offset + gradient
    def destruct(delta):
        h1, _ = reduced_phasor(1e7, 1e7)
        h2, _ = reduced_phasor(1e7 + np.pi + delta, 1e7)
        return xp.abs(h1 + h2) ** 2

    # Note: ulp(1e7) ~ 1.86e-9 limits float64 input precision of (1e7 + pi) - 1e7
    np.testing.assert_allclose(float(destruct(0.0)), 0.0, atol=1e-18)
    np.testing.assert_allclose(float(grad(destruct)(0.0)), 0.0, atol=1e-9)
    np.testing.assert_allclose(float(grad(destruct)(0.2)), 2.0 * np.sin(0.2), atol=1e-9)

    def destruct_exact(delta):
        h1, _ = reduced_phasor(0.0, 0.0)
        h2, _ = reduced_phasor(np.pi + delta, 0.0)
        return xp.abs(h1 + h2) ** 2

    np.testing.assert_allclose(float(destruct_exact(0.0)), 0.0, atol=1e-28)
    np.testing.assert_allclose(float(grad(destruct_exact)(0.0)), 0.0, atol=1e-14)
    np.testing.assert_allclose(float(grad(destruct_exact)(0.2)), 2.0 * np.sin(0.2), atol=1e-12)

    # Repeated calls inside one grad() pass (guard against residual clobbering)
    def multi(x):
        h1, _ = reduced_phasor(x, 0.0)
        h2, _ = reduced_phasor(2.0 * x + np.pi, 0.0)
        return xp.real(h1) + xp.imag(h2)

    x0 = 0.35
    np.testing.assert_allclose(
        float(grad(multi)(x0)),
        -np.sin(x0) + 2.0 * np.cos(2.0 * x0 + np.pi),
        atol=1e-13,
    )


# ---------------------------------------------------------------------------
# C1: Parseval Poynting equality, Ez/H reconstruction, Stokes/DoP, ISO width
# ---------------------------------------------------------------------------


def test_c1_parseval_poynting_and_observables_with_ad():
    wl = 1000.0 * nm
    k_vac = 2.0 * np.pi / wl
    n_med = 1.45
    k = n_med * k_vac

    # High-NA vector field with tilted cross-polarized components (K=2 incoherent factors)
    nx, ny = 32, 28
    dx = 0.65 * wl / n_med  # resolves high-NA propagating cone
    dy = 0.68 * wl / n_med
    kx, ky = spatial_freq_grid(nx, ny, dx, dy)
    Lx, Ly = nx * dx, ny * dy
    x0, y0 = -0.5 * Lx, -0.5 * Ly
    x = x0 + np.arange(nx) * dx
    y = y0 + np.arange(ny) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")

    w = 3.0 * wl
    env = np.exp(-(X * X + Y * Y) / (w * w))
    # Strongly tilted carrier excites large kx, ky and longitudinal Ez!
    carrier1 = np.exp(1j * (0.35 * k * X + 0.25 * k * Y))
    carrier2 = np.exp(1j * (-0.30 * k * X + 0.20 * k * Y))
    psi = np.stack(
        [
            np.stack([env * carrier1, (0.4 + 0.3j) * env * carrier1], axis=0),
            np.stack([0.6j * env * carrier2, 0.8 * env * carrier2], axis=0),
        ],
        axis=0,
    )
    psi_xp = xp.asarray(psi)
    psi_k = fft2_scaled(psi_xp, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)

    I_z, P_spec = poynting_flux(psi_k, kx, ky, k, dx, dy, k_vac, Z_VAC, x0=x0, y0=y0)
    P_spatial = xp.sum(I_z) * dx * dy
    np.testing.assert_allclose(float(P_spatial), float(P_spec), rtol=1e-13, atol=1e-13)

    # Confirm longitudinal Ez and obliquity make |Ex|^2+|Ey|^2 differ from Poynting power
    P_naive = 0.5 * n_med / Z_VAC * float(np.sum(np.abs(psi) ** 2)) * dx * dy
    assert abs(float(P_spec) - P_naive) / float(P_spec) > 1e-2

    # Check k . E = 0 and H = (k x E) / (k_vac * Z_VAC)
    nu_sq = np.asarray(kx) ** 2 + np.asarray(ky) ** 2
    mask = (k * k - nu_sq) > 0.0
    kz = np.where(mask, np.sqrt(np.where(mask, k * k - nu_sq, 1.0)), 0.0)
    Ex_k = xp.where(mask, psi_k[:, 0], 0.0)
    Ey_k = xp.where(mask, psi_k[:, 1], 0.0)
    Ez_k = reconstruct_ez(Ex_k, Ey_k, kx, ky, kz, mask=mask)
    k_dot_E = np.asarray(kx * Ex_k + ky * Ey_k + kz * Ez_k)
    np.testing.assert_allclose(k_dot_E, 0.0, atol=1e-12 * k * np.max(np.abs(np.asarray(psi_k))))
    Hx_k, Hy_k, Hz_k = reconstruct_H_k(Ex_k, Ey_k, Ez_k, kx, ky, kz, k_vac, Z_VAC)
    k_dot_H = np.asarray(kx * Hx_k + ky * Hy_k + kz * Hz_k)
    np.testing.assert_allclose(k_dot_H, 0.0, atol=1e-12 * k * np.max(np.abs(np.asarray(Hy_k))))

    # AD gradient equality: d(P_spatial)/d(alpha) == d(P_spec)/d(alpha)
    def p_spatial_fn(alpha):
        scaled = xp.stack([psi_xp[:, 0], alpha * psi_xp[:, 1]], axis=1)
        sk = fft2_scaled(scaled, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
        iz, _ = poynting_flux(sk, kx, ky, k, dx, dy, k_vac, Z_VAC, x0=x0, y0=y0)
        return xp.sum(iz) * dx * dy

    def p_spec_fn(alpha):
        scaled = xp.stack([psi_xp[:, 0], alpha * psi_xp[:, 1]], axis=1)
        sk = fft2_scaled(scaled, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
        _, pz = poynting_flux(sk, kx, ky, k, dx, dy, k_vac, Z_VAC, x0=x0, y0=y0)
        return pz

    g_sp = float(grad(p_spatial_fn)(0.7))
    g_k = float(grad(p_spec_fn)(0.7))
    np.testing.assert_allclose(g_sp, g_k, rtol=1e-12, atol=1e-12)

    # Stokes & DoP: unpolarized, dark pixel masking, and RCP sign under e^{-i*omega*t}
    unpol = xp.asarray(np.array([[[[1.0, 0.0]], [[0.0, 0.0]]], [[[0.0, 0.0]], [[1.0, 0.0]]]], dtype=np.complex128))
    S0, S1, S2, S3 = stokes_parameters(unpol)
    D, D_sq, valid = degree_of_polarization(S0, S1, S2, S3)
    np.testing.assert_allclose(np.asarray(S0), [[2.0, 0.0]], atol=1e-15)
    np.testing.assert_allclose(np.asarray(D), [[0.0, 0.0]], atol=1e-15)
    np.testing.assert_allclose(np.asarray(D_sq), [[0.0, 0.0]], atol=1e-15)
    assert np.asarray(valid).tolist() == [[True, False]]

    # Gradient of D^2 at unpolarized point is finite (0.0)
    def dop_sq_loss(a):
        f = xp.asarray(np.array([[[[1.0]], [[0.0]]], [[[0.0]], [[1.0]]]], dtype=np.complex128))
        f = xp.stack([xp.stack([a * f[0, 0], f[0, 1]], axis=0), f[1]], axis=0)
        _, d2, _ = degree_of_polarization(*stokes_parameters(f))
        return xp.sum(d2)

    np.testing.assert_allclose(float(grad(dop_sq_loss)(1.0)), 0.0, atol=1e-14)

    # ISO 11146 second-moment width matches Gaussian w0 and shifted centroid
    w_test = 0.4 * mm
    xs = np.linspace(-2.0 * mm, 2.0 * mm, 128, endpoint=False)
    ys = np.linspace(-2.0 * mm, 2.0 * mm, 128, endpoint=False)
    Xs, Ys = np.meshgrid(xs, ys, indexing="xy")
    xc, yc = 0.25 * mm, -0.15 * mm
    I_g = xp.asarray(np.exp(-2.0 * (((Xs - xc) ** 2 + (Ys - yc) ** 2) / (w_test ** 2))))
    centroid, wx, wy, valid_w = second_moment_width(I_g, xp.asarray(xs), xp.asarray(ys))
    assert bool(valid_w)
    np.testing.assert_allclose(np.asarray(centroid), [xc, yc], atol=1e-9)
    np.testing.assert_allclose([float(wx), float(wy)], [w_test, w_test], rtol=1e-5)


# ---------------------------------------------------------------------------
# C3: ASM vs Spatial RSC, negative-d duality, Smooth BL-ASM AD, Bluestein
# ---------------------------------------------------------------------------


def test_c3_asm_rsc_duality_bl_asm_and_bluestein():
    wl = 1.0 * um
    k = 2.0 * np.pi / wl
    nx, ny = 64, 64
    dx = dy = 0.45 * wl  # resolves full propagating cone (pi/dx > k)
    Lx, Ly = nx * dx, ny * dy
    x0, y0 = -0.5 * Lx, -0.5 * Ly
    x = x0 + np.arange(nx) * dx
    y = y0 + np.arange(ny) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")
    kx, ky = spatial_freq_grid(nx, ny, dx, dy)

    # Verify unified padding bound holds for physical beam support L_in=L_out=6*w0 in box Lx
    w0 = 2.8 * wl
    nu_max = 0.60 * k
    d = 1.5 * wl
    L_support = 6.0 * w0
    assert Lx >= float(asm_padding_bound(L_support, L_support, d, nu_max, k))

    psi = xp.asarray(np.exp(-(X * X + Y * Y) / (w0 * w0)).astype(np.complex128))
    psi_k = fft2_scaled(psi, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
    psi_k, _ = project_spectrum(psi_k, kx, ky, nu_max)
    psi_bl = ifft2_scaled(psi_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)

    # Forward ASM vs Spatial RSC agreement
    asm_k, car_asm = propagate_asm(psi_k, kx, ky, k, d, nu_max=nu_max)
    psi_asm = ifft2_scaled(asm_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
    psi_rsc, car_rsc = propagate_rsc(psi_bl, dx, dy, k, d, nu_max=nu_max)
    np.testing.assert_allclose(float(car_asm), float(car_rsc), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(psi_asm), np.asarray(psi_rsc), rtol=2e-2, atol=2e-2)

    # Negative-d kernel duality K_{-d}(x) = conj(K_d(-x)) exact to machine precision
    xg = xp.asarray(np.array([-1.3 * wl, 0.2 * wl, 2.1 * wl]))
    yg = xp.asarray(np.array([0.7 * wl, -0.4 * wl, 1.5 * wl]))
    np.testing.assert_allclose(
        np.asarray(rsc_kernel(xg, yg, k, -d)),
        np.conj(np.asarray(rsc_kernel(-xg, -yg, k, d))),
        rtol=1e-14,
        atol=1e-14,
    )

    # Round-trip ASM forward + backward is exact identity on Omega
    back_k, car_back = propagate_asm(asm_k, kx, ky, k, -d, nu_max=nu_max, carrier=car_asm)
    np.testing.assert_allclose(float(car_back), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(back_k), np.asarray(psi_k), rtol=1e-13, atol=1e-13)

    # RSC backward propagation reverses forward propagation cleanly on Omega
    rsc_back, car_rsc_back = propagate_rsc(psi_rsc, dx, dy, k, -d, nu_max=nu_max, carrier=car_rsc)
    np.testing.assert_allclose(float(car_rsc_back), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(rsc_back), np.asarray(psi_bl), rtol=3e-2, atol=3e-2)

    # d = 0 is exact identity
    rsc_zero, car_zero = propagate_rsc(psi_bl, dx, dy, k, 0.0, nu_max=nu_max, carrier=1.23)
    np.testing.assert_allclose(np.asarray(rsc_zero), np.asarray(psi_bl), atol=1e-13)
    np.testing.assert_allclose(float(car_zero), 1.23, atol=1e-14)

    # Smooth BL-ASM AD finite-difference check at mid/long distance where taper is active
    d_long = 25.0 * wl
    def bl_loss(dist):
        out_k, _ = propagate_bl_asm(psi_k, kx, ky, k, dist, Lx, Ly, taper_width=3.0)
        return xp.sum(xp.abs(out_k) ** 2 * (1.0 + 0.3 * xp.cos(kx * dx)))

    g_bl = float(grad(bl_loss)(d_long))
    eps = 1e-3 * wl
    fd_bl = (float(bl_loss(d_long + eps)) - float(bl_loss(d_long - eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_bl, fd_bl, rtol=1e-6, atol=1e-6)

    # Bluestein scaled ASM: exact match at scale=1 and zoomed grid at scale=0.5
    blu_1, car_b1 = propagate_bluestein(psi_k, kx, ky, k, d, 1.0, x0, y0, dx, dy)
    np.testing.assert_allclose(float(car_b1), float(car_asm), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(blu_1), np.asarray(psi_asm), rtol=1e-12, atol=1e-12)

    scale = 0.5
    x0_z, y0_z = -0.5 * scale * Lx, -0.5 * scale * Ly
    blu_z, _ = propagate_bluestein(psi_k, kx, ky, k, d, scale, x0_z, y0_z, dx, dy)
    # Compare against direct Fourier summation at a subset of zoomed points
    xz = x0_z + np.arange(nx) * (scale * dx)
    yz = y0_z + np.arange(ny) * (scale * dy)
    asm_np = np.asarray(asm_k)
    kx_np, ky_np = np.asarray(kx), np.asarray(ky)
    for iy, ix in ((16, 20), (32, 32), (48, 40)):
        ref = np.sum(asm_np * np.exp(1j * (kx_np * xz[ix] + ky_np * yz[iy]))) / (Lx * Ly)
        np.testing.assert_allclose(np.asarray(blu_z)[iy, ix], ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# FieldFamily: lazy DomainSwitch, ProjectSpectrum eta_loss, Solver optimization
# ---------------------------------------------------------------------------


def test_field_family_lazy_domain_switches_and_project_spectrum():
    wl = 1064.0 * nm
    src = _GaussianSource(w0=0.5 * mm, wavelength=wl, n=1.0)
    field_src = Field.from_states(src, width=4.0 * mm, samples=64)

    # Consecutive Propagate, flat Interface, uniform Jones, flat Mirror stay in spectrum!
    s1 = Space(d=20.0 * mm, label="S1")
    s2 = Space(d=20.0 * mm, label="S2")
    iface = Interface(n1=1.0, n2=1.5, label="I1")
    pol = Polarizer(angle=0.2, label="Pol")
    ret = Retarder(angle=0.5, retardance=np.pi / 2, label="QWP")
    mir = Mirror(reflectivity=0.9, label="M1")
    s3 = Space(d=20.0 * mm, label="S3")
    det = Plane(label="Det")

    sys = dx.System(s1, s2, iface, pol, ret, mir, s3, det, source=field_src, ambient_n=1.0)
    sim = sys.build()

    # Check only ONE DomainSwitchNode was emitted across the entire segment!
    seg = FIELD_FAMILY.optimize(
        dx.compiler.IRSegment(
            family=FIELD_FAMILY,
            nodes=tuple(
                AtomicNode(
                    element=el,
                    frame_in=Frame.identity(),
                    frame_out=Frame.identity(),
                    n_in=dx.graph.Literal(1.0),
                    n_out=dx.graph.Literal(1.5 if el is iface else 1.0),
                    label=el.label,
                )
                for el in (s1, s2, iface, pol, ret, mir, s3, det)
            ),
        ),
        None,
    )
    switches = [node for node in seg.nodes if isinstance(node, DomainSwitchNode)]
    assert len(switches) == 1
    assert switches[0].target == "spectrum"

    res = sim.run()
    assert res[det].after.domain == "spectrum"
    assert res[det].after.pol_mode == "vector"
    assert float(res[det].after.power) > 0.0
    assert float(res[det].after.power) < float(res.source.power)  # Fresnel + R=0.9 losses

    # Non-band-limited Aperture inserts ProjectSpectrumNode reporting eta_loss > 0
    ap = Aperture(radius=0.15 * mm, label="Stop")
    ap_seg = FIELD_FAMILY.optimize(
        dx.compiler.IRSegment(
            family=FIELD_FAMILY,
            nodes=(
                AtomicNode(
                    element=ap,
                    frame_in=Frame.identity(),
                    frame_out=Frame.identity(),
                    n_in=dx.graph.Literal(1.0),
                    n_out=dx.graph.Literal(1.0),
                    label="Stop",
                ),
            ),
        ),
        None,
    )
    proj_nodes = [node for node in ap_seg.nodes if isinstance(node, ProjectSpectrumNode)]
    assert len(proj_nodes) == 1

    # End-to-end Aperture build: run ProjectSpectrum stage and verify eta_loss > 0
    # Use an explicit band limit nu_max so the hard edge excites out-of-band energy.
    tight_field = Field(src, width=2.0 * mm, samples=64, nu_max=2.0e4)
    ap_sys = dx.System(ap, Space(d=10.0 * mm, label="After"), source=tight_field, ambient_n=1.0)
    ap_sim = ap_sys.build()
    ap_res = ap_sim.run()
    # Execute the ProjectSpectrum stage directly to inspect its Diagnostics.metrics['eta_loss']
    proj_stage = next(st for st in ap_sim.stages if st.label == "project_spectrum")
    _, proj_diag = proj_stage.execute(ap_res[ap].after, ap_res._optical_values)
    assert proj_diag is not None
    assert proj_diag.method == "field.project_spectrum"
    eta_loss = float(proj_diag.metrics["eta_loss"])
    assert 0.0 < eta_loss < 1.0


def test_field_family_diffractive_thin_lens_optimization():
    wl = 1064.0 * nm
    w0 = 0.5 * mm
    d_target = 100.0 * mm

    src = Field(
        _GaussianSource(w0=w0, wavelength=wl, n=1.0),
        width=4.0 * mm,
        samples=128,
    )
    f_lens = Parameter(180.0 * mm, name="f_lens").variable(bounds=(50.0 * mm, 400.0 * mm))
    lens = ThinLens(f=f_lens, label="L1")
    space = Space(d=d_target, label="Drift")
    sys = dx.System(lens, space, source=src, ambient_n=1.0)
    sim = sys.build()

    # Exact Gaussian minimum of w(d)^2 wrt f is f* = d = 100 mm
    solver = dx.Solver(sim).target(
        value=lambda res: xp.sum(res.final.beam_width ** 2),
        target=0.0,
        scale=(w0 ** 2),
    )
    sol = solver.solve(optimizer="scipy", jit=False)
    assert sol.success
    np.testing.assert_allclose(float(sol.value(f_lens)), d_target, rtol=1e-2)

    # Verify JAX jit compatibility of Field propagation when backend is jax
    def run_width(theta):
        return xp.sum(sim.run(theta).final.beam_width ** 2)

    w_eager = float(run_width(sim.initial_values.values))
    w_jit = float(jit(run_width)(sim.initial_values.values))
    np.testing.assert_allclose(w_jit, w_eager, rtol=1e-12)


def test_gaussian_to_field_escalation_aperture_and_ad():
    """End-to-end GaussianBeam -> ThinLens -> Aperture -> Space escalation test."""
    assert gaussian_family.fallback is field_family
    assert FIELD_FAMILY is field_family

    wl = 1064.0 * nm
    w0 = 0.5 * mm
    beam = GaussianBeam.from_waist(w0=w0, wavelength=wl, amplitude=2.5)
    f_lens = Parameter(120.0 * mm, name="f_lens").variable(bounds=(50.0 * mm, 300.0 * mm))
    lens = ThinLens(f=f_lens, label="L1")
    ap = Aperture(radius=0.8 * mm, label="Stop")
    drift = Space(d=40.0 * mm, label="Drift")

    sys = dx.System(source=beam, ambient_n=1.0)
    sys.add(lens, z=10.0 * mm)
    sys.add(ap, z=10.0 * mm)
    sys.add(drift)

    # (a) escalate=False raises SystemValidationError naming Aperture
    with pytest.raises(SystemValidationError, match="Aperture"):
        sys.build(escalate=False)

    # (b) escalate=True compiles and runs cleanly
    sim = sys.build(escalate=True, record="all")
    res = sim.run()
    assert isinstance(res[lens].after, GaussianBeam)
    assert isinstance(res[ap].before, Field)
    assert isinstance(res.final, Field)

    # (c) Power is conserved across Gaussian -> Field handoff (< 1e-2 before aperture)
    # and direct Field(gauss) power & carrier match exact Gaussian values (< 1e-3).
    p_gauss = float(res[lens].after.power)
    p_field_before_ap = float(res[ap].before.power)
    np.testing.assert_allclose(p_field_before_ap, p_gauss, rtol=1e-2)
    assert float(res[ap].after.power) < p_field_before_ap

    direct_field = Field(res[lens].after)
    np.testing.assert_allclose(float(direct_field.power), p_gauss, rtol=1e-3)
    expected_carrier = (2.0 * np.pi / wl) * float(res[lens].after.opl)
    np.testing.assert_allclose(float(direct_field.carrier), expected_carrier, rtol=1e-12)

    # (d) Gradients flow cleanly through the escalated Gaussian -> Field boundary
    def loss(theta):
        return xp.sum(sim.run(theta).final.beam_width ** 2)

    theta0 = sim._initial_values
    g_ad = float(grad(loss)(xp.array(theta0))[0])
    assert np.isfinite(g_ad)
    assert abs(g_ad) > 0.0

    eps = 1e-5
    g_fd = (
        float(loss(xp.array([theta0[0] + eps])))
        - float(loss(xp.array([theta0[0] - eps])))
    ) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-3, atol=1e-8)


def test_flat_refract_diagnostics_and_zero_grad_safety():
    """Verify _apply_flat_refract Diagnostics metrics and finite 0.0 gradients at zero amplitude/reflectivity."""
    wl = 1000.0 * nm
    k_vac = 2.0 * np.pi / wl

    # High-NA tilted wave in n1=1.5 hitting n2=1.0 -> partial TIR and near-critical diagnostics
    src_tir = _PlaneWaveSource(kx=0.95 * 1.5 * k_vac, ky=0.0, wavelength=wl, n=1.5)
    f_tir = Field.from_states(src_tir, width=10.0 * wl, samples=32, nu_max=2.0 * k_vac)
    # nu_max clamped strictly below k = 1.5 * k_vac
    assert f_tir.nu_max < 1.5 * k_vac

    iface_tir = Interface(n1=1.5, n2=1.0, label="TIR")
    sim_tir = dx.System(iface_tir, source=f_tir, ambient_n=1.5).build(record="all")
    res_tir = sim_tir.run()
    diag_tir = res_tir[iface_tir].diagnostics
    assert diag_tir is not None
    assert "mu_t" in diag_tir.metrics
    assert "mu_g" in diag_tir.metrics
    assert "near_critical" in diag_tir.metrics
    assert "tir_fraction" in diag_tir.metrics
    assert float(diag_tir.metrics["mu_t"]) == 0.0
    assert float(diag_tir.metrics["tir_fraction"]) > 0.5
    assert res_tir.final.nu_max < 1.0 * k_vac

    # Zero-amplitude & zero-reflectivity gradients are finite 0.0 (no abs(0)/sqrt(0) NaNs)
    nx, ny = 16, 16
    dx_g = dy_g = wl
    kx, ky = spatial_freq_grid(nx, ny, dx_g, dy_g)
    zero_spec = xp.zeros((1, 2, ny, nx), dtype=xp.complex128)

    def zero_poynting_loss(a):
        _, pz = poynting_flux(a * zero_spec, kx, ky, k_vac, dx_g, dy_g, k_vac, Z_VAC)
        return pz

    def zero_stokes_loss(a):
        s0, s1, s2, s3 = stokes_parameters(a * zero_spec)
        return xp.sum(s0 + s1 + s2 + s3)

    def zero_proj_loss(a):
        _, eta = project_spectrum(a * zero_spec, kx, ky, 0.5 * k_vac)
        return eta

    assert np.isfinite(float(grad(zero_poynting_loss)(0.0)))
    assert np.isfinite(float(grad(zero_stokes_loss)(0.0)))
    assert np.isfinite(float(grad(zero_proj_loss)(0.0)))

    f_src = Field.from_states(_GaussianSource(w0=0.5 * mm, wavelength=wl, n=1.0), width=4.0 * mm, samples=32)
    r_param = Parameter(0.0, name="r").variable(bounds=(0.0, 1.0))
    m0 = Mirror(reflectivity=r_param)
    sim_m0 = dx.System(m0, source=f_src, ambient_n=1.0).build()
    g_m0 = float(grad(lambda th: sim_m0.run(th).final.power)(xp.array(sim_m0._initial_values))[0])
    assert np.isfinite(g_m0)
    np.testing.assert_allclose(g_m0, 0.0, atol=1e-12)
