"""Unit tests for Zernike polynomials, ZernikeSurface, MTF, and Strehl kernels."""

from __future__ import annotations

import math

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import current_backend, grad, xp
from diffractix.elements import Aperture, Interface, Plane, Space, ThinLens
from diffractix.geometry import ZernikeSurface
from diffractix.graph import Parameter
from diffractix.kernels.zernike import (
    compute_mtf,
    mtf_slices,
    noll_to_nm,
    osa_to_nm,
    strehl_from_rms,
    validate_zernike_nm,
    zernike_basis,
    zernike_fit,
    zernike_modes_and_grad,
    zernike_nm,
    zernike_radial,
)
from diffractix.states import Field, PlaneWave, RayBundle
from diffractix.units import mm, nm, um


def _central_fd(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x_arr)
    for i in range(x_arr.size):
        step = np.zeros_like(x_arr)
        step.flat[i] = eps
        g.flat[i] = (float(fn(x_arr + step)) - float(fn(x_arr - step))) / (2.0 * eps)
    return g


# ---------------------------------------------------------------------------
# 1. OSA and Noll index tables
# ---------------------------------------------------------------------------


def test_osa_and_noll_first_15_modes():
    expected_osa = [
        (0, 0),   # 0: piston
        (1, -1),  # 1: y-tilt
        (1, 1),   # 2: x-tilt
        (2, -2),  # 3: oblique astigmatism
        (2, 0),   # 4: defocus
        (2, 2),   # 5: vertical astigmatism
        (3, -3),  # 6: vertical trefoil
        (3, -1),  # 7: vertical coma
        (3, 1),   # 8: horizontal coma
        (3, 3),   # 9: oblique trefoil
        (4, -4),  # 10: oblique quadrafoil
        (4, -2),  # 11: oblique secondary astigmatism
        (4, 0),   # 12: primary spherical
        (4, 2),   # 13: vertical secondary astigmatism
        (4, 4),   # 14: vertical quadrafoil
    ]
    assert [osa_to_nm(j) for j in range(15)] == expected_osa

    expected_noll = [
        (0, 0),   # 1: piston
        (1, 1),   # 2: x-tilt
        (1, -1),  # 3: y-tilt
        (2, 0),   # 4: defocus
        (2, -2),  # 5: oblique astigmatism
        (2, 2),   # 6: vertical astigmatism
        (3, -1),  # 7: vertical coma
        (3, 1),   # 8: horizontal coma
        (3, -3),  # 9: vertical trefoil
        (3, 3),   # 10: oblique trefoil
        (4, 0),   # 11: primary spherical
        (4, 2),   # 12: vertical secondary astigmatism
        (4, -2),  # 13: oblique secondary astigmatism
        (4, 4),   # 14: vertical quadrafoil
        (4, -4),  # 15: oblique quadrafoil
    ]
    assert [noll_to_nm(j) for j in range(1, 16)] == expected_noll

    with pytest.raises(ValueError):
        osa_to_nm(-1)
    with pytest.raises(ValueError):
        noll_to_nm(0)
    with pytest.raises(ValueError):
        validate_zernike_nm(2, 1)
    with pytest.raises(ValueError):
        validate_zernike_nm(-1, 0)
    with pytest.raises(TypeError):
        osa_to_nm(True)


# ---------------------------------------------------------------------------
# 2. Orthonormality, polar vs Cartesian consistency, and finite AD at (0, 0)
# ---------------------------------------------------------------------------


def test_zernike_orthonormality_and_polar_cartesian_consistency():
    # Gauss-Legendre in u = rho^2 in [0, 1] and midpoint rule in theta in [0, 2*pi)
    n_rad = 16
    n_ang = 32
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(n_rad)
    u = 0.5 * (gl_nodes + 1.0)
    wu = 0.5 * gl_weights  # sum(wu) == 1
    rho = np.sqrt(u)
    theta = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)

    RHO, THETA = np.meshgrid(rho, theta, indexing="ij")
    W = np.broadcast_to(wu[:, None] / n_ang, RHO.shape)
    X = RHO * np.cos(THETA)
    Y = RHO * np.sin(THETA)

    basis_cart, nm_list = zernike_basis(xp.asarray(X), xp.asarray(Y), 1.0, max_order=4)
    basis_np = np.asarray(basis_cart, dtype=np.float64)

    # Check polar zernike_nm matches Cartesian zernike_basis at every quadrature point
    for idx, (n, m) in enumerate(nm_list):
        polar_val = np.asarray(zernike_nm(n, m, xp.asarray(RHO), xp.asarray(THETA)), dtype=np.float64)
        np.testing.assert_allclose(basis_np[idx], polar_val, rtol=1e-12, atol=1e-12)

    # Check orthonormality: (1/pi) \int_disk Z_i Z_j dA = \delta_{ij}
    n_modes = len(nm_list)
    gram = np.einsum("ijk,ljk,jk->il", basis_np, basis_np, W)
    np.testing.assert_allclose(gram, np.eye(n_modes), atol=1e-12)

    # Check zernike_modes_and_grad matches linear combination of zernike_basis
    rng = np.random.default_rng(7)
    coeffs = rng.normal(size=n_modes)
    radius = 2.5 * mm
    sag, _, _ = zernike_modes_and_grad(
        nm_list,
        [float(c) for c in coeffs],
        xp.asarray(X * radius),
        xp.asarray(Y * radius),
        radius,
    )
    expected = np.tensordot(coeffs, basis_np, axes=(0, 0))
    np.testing.assert_allclose(np.asarray(sag, dtype=np.float64), expected, rtol=1e-12, atol=1e-12)

    # Verify radial polynomial value at rho = 1 is always 1
    for n, m in nm_list:
        np.testing.assert_allclose(float(zernike_radial(n, abs(m), xp.asarray(1.0))), 1.0, atol=1e-14)


def test_zernike_finite_ad_gradients_at_origin():
    radius = 4.0 * mm
    modes = ((0, 0), (1, -1), (1, 1), (2, -2), (2, 0), (2, 2), (3, -1), (3, 1), (4, 0))
    coeffs = (0.1, 0.25, -0.3, 0.15, 0.4, -0.2, 0.12, -0.18, 0.08)

    def eval_modes(xy):
        sag, _, _ = zernike_modes_and_grad(modes, coeffs, xy[0], xy[1], radius)
        return sag

    g_origin = np.asarray(grad(eval_modes)(xp.array([0.0, 0.0])), dtype=np.float64)
    assert np.all(np.isfinite(g_origin))

    # At (0, 0), both n=1 tilt (2*x/R) and n=3 coma (sqrt(8)*(3*r^2 - 2)*x/R) have nonzero linear slope.
    _, hx0, hy0 = zernike_modes_and_grad(modes, coeffs, xp.asarray(0.0), xp.asarray(0.0), radius)
    expected_gx = (2.0 * coeffs[2] - 2.0 * math.sqrt(8.0) * coeffs[7]) / radius
    expected_gy = (2.0 * coeffs[1] - 2.0 * math.sqrt(8.0) * coeffs[6]) / radius
    np.testing.assert_allclose(g_origin, [expected_gx, expected_gy], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([float(hx0), float(hy0)], [expected_gx, expected_gy], rtol=1e-12, atol=1e-12)

    # Also test zernike_basis AD gradient at (0, 0) for all modes up to order 4
    def sum_basis_at(xy):
        b, _ = zernike_basis(xy[0], xy[1], radius, max_order=4)
        return xp.sum(b)

    g_basis = np.asarray(grad(sum_basis_at)(xp.array([0.0, 0.0])), dtype=np.float64)
    assert np.all(np.isfinite(g_basis))
    expected_sum_slope = (2.0 - 2.0 * math.sqrt(8.0)) / radius
    np.testing.assert_allclose(g_basis, [expected_sum_slope, expected_sum_slope], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. zernike_fit exact recovery (kernel, Field, RayBundle) + AD gradients
# ---------------------------------------------------------------------------


def test_zernike_fit_recovery_field_raybundle_and_ad():
    radius = 3.0 * mm
    wl = 632.8 * nm

    # 3a. Pure zernike_fit recovery on a 2D Cartesian grid
    n_pts = 25
    coords = np.linspace(-radius, radius, n_pts, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    X = xp.asarray(gx)
    Y = xp.asarray(gy)

    modes = ((0, 0), (1, -1), (1, 1), (2, -2), (2, 0), (2, 2), (3, -1), (3, 1), (4, 0))
    injected = np.array([2e-8, -4e-8, 3e-8, 2.5e-8, -5e-8, 1.5e-8, -2e-8, 3.5e-8, 4e-8])
    wf, _, _ = zernike_modes_and_grad(modes, [float(v) for v in injected], X, Y, radius)
    coeffs_fit, nm_list = zernike_fit(wf, X, Y, radius, max_order=4)
    fit_np = np.asarray(coeffs_fit, dtype=np.float64)
    for m, val in zip(modes, injected, strict=True):
        idx = nm_list.index(m)
        np.testing.assert_allclose(fit_np[idx], val, rtol=1e-9, atol=1e-16)
    for idx, m in enumerate(nm_list):
        if m not in modes:
            np.testing.assert_allclose(fit_np[idx], 0.0, atol=1e-16)

    # 3b. RayBundle.zernike recovery
    bundle = RayBundle.grid(width=2.0 * radius, count=(17, 17), wavelength=wl)
    opl_true, _, _ = zernike_modes_and_grad(
        modes, [float(v) for v in injected], bundle.X[:, 0], bundle.X[:, 1], radius
    )
    bundle_ab = RayBundle(X=bundle.X, d=bundle.d, opl=opl_true, power=bundle.power, wavelength=wl, n=1.0)
    ray_coeffs, ray_nm = bundle_ab.zernike(radius, max_order=4)
    ray_np = np.asarray(ray_coeffs, dtype=np.float64)
    for m, val in zip(modes, injected, strict=True):
        np.testing.assert_allclose(ray_np[ray_nm.index(m)], val, rtol=1e-9, atol=1e-16)

    # 3c. Field.zernike recovery (small OPD < lambda/4 avoids 2*pi phase wrapping)
    k = 2.0 * np.pi / wl
    n_grid = 32
    x_f = np.linspace(-radius, radius, n_grid, dtype=np.float64)
    Xf, Yf = np.meshgrid(x_f, x_f, indexing="xy")
    opd_f, _, _ = zernike_modes_and_grad(
        modes, [float(v) for v in injected], xp.asarray(Xf), xp.asarray(Yf), radius
    )
    pupil = (Xf * Xf + Yf * Yf) <= radius * radius
    amp = np.where(pupil, 1.0, 0.0)
    psi = (xp.asarray(amp) * xp.exp(1j * k * opd_f))[None, None, :, :]
    fld = Field(psi=psi, x=xp.asarray(x_f), y=xp.asarray(x_f), wavelength=wl, n=1.0)
    fld_coeffs, fld_nm = fld.zernike(radius, max_order=4)
    fld_np = np.asarray(fld_coeffs, dtype=np.float64)
    for m, val in zip(modes, injected, strict=True):
        np.testing.assert_allclose(fld_np[fld_nm.index(m)], val, rtol=1e-7, atol=1e-14)

    # 3d. AD gradient of zernike_fit w.r.t. injected coefficient c_{4,0}
    idx_sph = nm_list.index((4, 0))

    def recovered_spherical(c40):
        wf_c, _, _ = zernike_modes_and_grad(((2, 0), (4, 0)), (1e-7, c40), X, Y, radius)
        fit_c, _ = zernike_fit(wf_c, X, Y, radius, max_order=4)
        return fit_c[idx_sph]

    g_sph = float(grad(recovered_spherical)(4e-8))
    np.testing.assert_allclose(g_sph, 1.0, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. ZernikeSurface: gradient, curvature, RayBundle tracing, AD, and Field LPIA
# ---------------------------------------------------------------------------


def test_zernike_surface_gradient_curvature_ray_ad_and_lpia():
    radius = 5.0 * mm
    c20_val = 2.0 * um
    c22_val = -1.5 * um
    c2m2_val = 1.0 * um
    c40_val = 0.8 * um
    c31_val = -0.6 * um

    surf = ZernikeSurface(
        radius=radius,
        c=1.0 / (80.0 * mm),
        kappa=-0.3,
        coeffs={
            (2, 0): c20_val,
            (2, 2): c22_val,
            (2, -2): c2m2_val,
            (3, 1): c31_val,
            (4, 0): c40_val,
        },
    )

    # 4a. Analytical gradient vs finite differences at off-axis test points
    x_pts = xp.array([1.2 * mm, -2.1 * mm, 0.0])
    y_pts = xp.array([-0.8 * mm, 1.7 * mm, 0.0])
    hx, hy = surf.gradient(x_pts, y_pts)
    hx_np = np.asarray(hx, dtype=np.float64)
    hy_np = np.asarray(hy, dtype=np.float64)

    eps = 1e-7
    for i in range(3):
        xv = float(np.asarray(x_pts)[i])
        yv = float(np.asarray(y_pts)[i])
        fd_x = (float(surf.height(xp.asarray(xv + eps), xp.asarray(yv))) - float(surf.height(xp.asarray(xv - eps), xp.asarray(yv)))) / (2.0 * eps)
        fd_y = (float(surf.height(xp.asarray(xv), xp.asarray(yv + eps))) - float(surf.height(xp.asarray(xv), xp.asarray(yv - eps)))) / (2.0 * eps)
        np.testing.assert_allclose(hx_np[i], fd_x, rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(hy_np[i], fd_y, rtol=1e-6, atol=1e-10)

    # 4b. Analytical vertex curvature() vs central finite-difference Hessian at (0, 0)
    curv = np.asarray(surf.curvature(), dtype=np.float64)
    h_step = 1e-5
    hxx_fd = (
        float(surf.height(xp.asarray(h_step), xp.asarray(0.0)))
        - 2.0 * float(surf.height(xp.asarray(0.0), xp.asarray(0.0)))
        + float(surf.height(xp.asarray(-h_step), xp.asarray(0.0)))
    ) / (h_step * h_step)
    hyy_fd = (
        float(surf.height(xp.asarray(0.0), xp.asarray(h_step)))
        - 2.0 * float(surf.height(xp.asarray(0.0), xp.asarray(0.0)))
        + float(surf.height(xp.asarray(0.0), xp.asarray(-h_step)))
    ) / (h_step * h_step)
    hxy_fd = (
        float(surf.height(xp.asarray(h_step), xp.asarray(h_step)))
        - float(surf.height(xp.asarray(h_step), xp.asarray(-h_step)))
        - float(surf.height(xp.asarray(-h_step), xp.asarray(h_step)))
        + float(surf.height(xp.asarray(-h_step), xp.asarray(-h_step)))
    ) / (4.0 * h_step * h_step)
    np.testing.assert_allclose(curv, [[hxx_fd, hxy_fd], [hxy_fd, hyy_fd]], rtol=1e-5, atol=1e-6)

    # 4c. Interface + RayBundle tracing and AD gradient of spot_radius w.r.t. c_{2,0} and c_{4,0}
    c20_param = Parameter(c20_val, name="c20").variable(bounds=(-50 * um, 50 * um))
    c40_param = Parameter(c40_val, name="c40").variable(bounds=(-50 * um, 50 * um))
    z_surf = ZernikeSurface(
        radius=radius,
        c=1.0 / (50.0 * mm),
        coeffs={(2, 0): c20_param, (4, 0): c40_param},
    )
    bundle = RayBundle.grid(width=6.0 * mm, count=(5, 5), wavelength=632.8 * nm)
    sys_ray = dx.System(
        Interface(n1=1.0, n2=1.5, surface=z_surf, label="z_front"),
        Space(d=140.0 * mm, n=1.5),
        Plane(label="det"),
        source=bundle,
        ambient_n=1.0,
    )
    sim_ray = sys_ray.build(record="final")
    res_ray = sim_ray.run()
    assert float(res_ray.final.total_power) > 0.0
    assert np.isfinite(float(res_ray.final.spot_radius))

    theta0 = np.array(sim_ray._initial_values, dtype=np.float64)

    def spot_fn(th):
        return sim_ray.run(th).final.spot_radius

    g_ad = np.asarray(grad(spot_fn)(xp.asarray(theta0)), dtype=np.float64)
    g_fd = _central_fd(lambda t: spot_fn(xp.asarray(t)), theta0, eps=1e-8)
    assert np.all(np.isfinite(g_ad))
    assert np.linalg.norm(g_ad) > 0.0
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-8)

    # 4d. ZernikeSurface inside curved Field LPIA
    surf_fld = ZernikeSurface(
        radius=2.0 * mm,
        c=1.0 / (40.0 * mm),
        coeffs={(2, 2): 0.4 * um, (4, 0): 0.3 * um},
    )
    fld_src = Field(
        dx.GaussianBeam.from_waist(w0=0.6 * mm, wavelength=1064 * nm),
        width=4.0 * mm,
        samples=48,
    )
    d_prop = Parameter(2.0 * mm, name="d_prop").variable(bounds=(0.5 * mm, 10.0 * mm))
    sys_fld = dx.System(
        Interface(n1=1.0, n2=1.5, surface=surf_fld),
        Space(d=d_prop, n=1.5),
        source=fld_src,
        ambient_n=1.0,
    )
    sim_fld = sys_fld.build()
    res_fld = sim_fld.run()
    p_in = float(res_fld.source.power)
    p_out = float(res_fld.final.power)
    assert np.isfinite(p_out) and 0.75 * p_in < p_out <= p_in * 1.01
    bw = np.asarray(res_fld.final.beam_width, dtype=np.float64)
    assert np.all(np.isfinite(bw))
    # Astigmatic (2, 2) Zernike term breaks x/y symmetry in beam width
    assert abs(bw[0] - bw[1]) > 1e-8

    if current_backend() != "casadi":
        th_fld = np.array(sim_fld._initial_values, dtype=np.float64)

        def fld_peak_loss(th):
            irr = sim_fld.run(th).final.irradiance
            return xp.sum(irr * irr)

        g_fld = np.asarray(grad(fld_peak_loss)(xp.asarray(th_fld)), dtype=np.float64)
        assert np.all(np.isfinite(g_fld))


# ---------------------------------------------------------------------------
# 5. compute_mtf, mtf_slices, strehl_from_rms (Airy oracle + AD on Autograd & CasADi)
# ---------------------------------------------------------------------------


def test_airy_mtf_strehl_and_ad_gradients():
    wl = 500.0 * nm
    diam = 0.5 * mm
    focal = 25.0 * mm
    f_cutoff = diam / (wl * focal)  # 40,000 cycles/m = 40 cycles/mm

    # 5a. Analytical Airy PSF on a 2D grid vs exact circular-aperture MTF formula
    from scipy.special import j1

    n_grid = 256
    width = 2.0 * mm
    d_xy = width / n_grid
    coords = (-0.5 * width) + np.arange(n_grid, dtype=np.float64) * d_xy
    X_np, Y_np = np.meshgrid(coords, coords, indexing="xy")
    R_np = np.sqrt(X_np * X_np + Y_np * Y_np)
    u = np.pi * diam * R_np / (wl * focal)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = np.where(u == 0.0, 1.0, 2.0 * j1(u) / u)
    airy_irr = xp.asarray(amp * amp, dtype=xp.float64)

    fx_pos, mtf_x, fy_pos, mtf_y = mtf_slices(airy_irr, d_xy, d_xy)
    fx_np = np.asarray(fx_pos, dtype=np.float64)
    mtf_x_np = np.asarray(mtf_x, dtype=np.float64)
    mtf_y_np = np.asarray(mtf_y, dtype=np.float64)

    # Normalized MTF(0) == 1.0 and rotational symmetry
    np.testing.assert_allclose(mtf_x_np[0], 1.0, atol=1e-12)
    np.testing.assert_allclose(mtf_x_np, mtf_y_np, rtol=1e-12, atol=1e-12)

    # Compare against analytical MTF(f) = (2/pi)*(arccos(f/fc) - (f/fc)*sqrt(1 - (f/fc)^2))
    s = np.clip(fx_np / f_cutoff, 0.0, 1.0)
    mtf_analytic = np.where(
        fx_np <= f_cutoff,
        (2.0 / np.pi) * (np.arccos(s) - s * np.sqrt(np.maximum(0.0, 1.0 - s * s))),
        0.0,
    )
    # Check interior passband (0 < f < 0.9 * fc) and cutoff suppression (f > 1.05 * fc)
    passband = fx_np < 0.9 * f_cutoff
    np.testing.assert_allclose(mtf_x_np[passband], mtf_analytic[passband], atol=5e-3)
    stopband = fx_np > 1.05 * f_cutoff
    assert np.max(mtf_x_np[stopband]) < 5e-3

    # 5b. Wave-optics Field propagation through Aperture + ThinLens -> Airy PSF MTF
    pw = PlaneWave(kx=0.0, ky=0.0, wavelength=wl, n=1.0)
    fld_in = Field(pw, width=0.8 * mm, samples=128)
    sys_airy = dx.System(
        Aperture(radius=0.5 * diam),
        ThinLens(f=focal),
        Space(d=focal),
        source=fld_in,
        ambient_n=1.0,
    )
    res_airy = sys_airy.build().run()
    fx_f, mtf_xf, _, _ = res_airy.final.mtf_slices()
    fx_f_np = np.asarray(fx_f, dtype=np.float64)
    mtf_xf_np = np.asarray(mtf_xf, dtype=np.float64)
    s_f = np.clip(fx_f_np / f_cutoff, 0.0, 1.0)
    mtf_f_analytic = np.where(
        fx_f_np <= f_cutoff,
        (2.0 / np.pi) * (np.arccos(s_f) - s_f * np.sqrt(np.maximum(0.0, 1.0 - s_f * s_f))),
        0.0,
    )
    np.testing.assert_allclose(mtf_xf_np[fx_f_np < 0.85 * f_cutoff], mtf_f_analytic[fx_f_np < 0.85 * f_cutoff], atol=2e-2)

    # 5c. Strehl ratio: diffraction-limited = 1.0, aberrated matches Marechal
    np.testing.assert_allclose(float(strehl_from_rms(xp.asarray(0.0), wl)), 1.0, atol=1e-14)
    rms_test = 0.05 * wl
    expected_strehl = float(np.exp(-((2.0 * np.pi * 0.05) ** 2)))
    np.testing.assert_allclose(float(strehl_from_rms(xp.asarray(rms_test), wl)), expected_strehl, rtol=1e-12)

    # Field.strehl on flat-phase Field vs aberrated Field with spherical Zernike OPD
    n_s = 32
    r_p = 1.0 * mm
    x_s = np.linspace(-r_p, r_p, n_s, dtype=np.float64)
    Xs, Ys = np.meshgrid(x_s, x_s, indexing="xy")
    mask_s = (Xs * Xs + Ys * Ys) <= r_p * r_p
    fld_flat = Field(
        psi=xp.asarray(np.where(mask_s, 1.0 + 0.0j, 0.0))[None, None, :, :],
        x=xp.asarray(x_s),
        y=xp.asarray(x_s),
        wavelength=wl,
        n=1.0,
    )
    np.testing.assert_allclose(float(fld_flat.strehl(r_p)), 1.0, atol=1e-10)

    k_s = 2.0 * np.pi / wl
    opd_ab, _, _ = zernike_modes_and_grad(((4, 0),), (rms_test,), xp.asarray(Xs), xp.asarray(Ys), r_p)
    psi_ab = (xp.asarray(np.where(mask_s, 1.0, 0.0)) * xp.exp(1j * k_s * opd_ab))[None, None, :, :]
    fld_ab = Field(psi=psi_ab, x=xp.asarray(x_s), y=xp.asarray(x_s), wavelength=wl, n=1.0)
    np.testing.assert_allclose(float(fld_ab.strehl(r_p)), expected_strehl, rtol=1e-4)

    # 5d. Finite AD gradients of compute_mtf, mtf_slices, and strehl_from_rms (Autograd & CasADi MX)
    n_ad = 16
    dx_ad = 1e-5
    c_ad = (np.arange(n_ad) - n_ad // 2) * dx_ad
    Xa, Ya = np.meshgrid(c_ad, c_ad, indexing="xy")
    r2_ad = xp.asarray(Xa * Xa + Ya * Ya)

    def mtf_score(sigma):
        irr = xp.exp(-r2_ad / (2.0 * sigma * sigma))
        mtf2d, _, _ = compute_mtf(irr, dx_ad, dx_ad)
        _, mx, _, my = mtf_slices(irr, dx_ad, dx_ad)
        return xp.sum(mtf2d) + mx[2] + my[2]

    sigma0 = 2.5e-5
    g_mtf_ad = float(grad(mtf_score)(xp.asarray(sigma0)))
    g_mtf_fd = float(_central_fd(lambda s: mtf_score(xp.asarray(s.item())), np.array([sigma0]), eps=1e-9)[0])
    assert np.isfinite(g_mtf_ad)
    np.testing.assert_allclose(g_mtf_ad, g_mtf_fd, rtol=1e-4, atol=1e-6)

    def strehl_fn(rms):
        return strehl_from_rms(rms, wl)

    g_str_ad = float(grad(strehl_fn)(xp.asarray(rms_test)))
    g_str_fd = -2.0 * ((2.0 * np.pi / wl) ** 2) * rms_test * expected_strehl
    assert np.isfinite(g_str_ad)
    np.testing.assert_allclose(g_str_ad, g_str_fd, rtol=1e-9)
