"""Integration tests for chromatic dispersion, Polychromatic sources, doublet design, PSF/MTF, coatings, and graphs."""

from __future__ import annotations

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import grad, xp
from diffractix.composites import Coating, Slab, ThickLens
from diffractix.elements import Aperture, BeamSplitter, Interface, Mirror, Plane, Space, ThinLens
from diffractix.geometry import Conic
from diffractix.graph import Parameter, compile_graph
from diffractix.states import Field, GaussianBeam, PlaneWave, Polychromatic, RayBundle
from diffractix.system import Segment, System, WAVELENGTH
from diffractix.units import deg, mm, nm, um

# Schott N-BK7 and N-SF11 Sellmeier constants (C_i converted from um^2 to m^2)
BK7_B = (1.03961212, 0.231792344, 1.01046945)
BK7_C = (0.00600069867e-12, 0.0200179144e-12, 103.560653e-12)

SF11_B = (1.73759695, 0.313747346, 1.89878101)
SF11_C = (0.013188707e-12, 0.0623068142e-12, 155.23629e-12)

WL_F = 486.1327 * nm
WL_D = 587.5618 * nm
WL_C = 656.2725 * nm
FDC_LINES = (WL_F, WL_D, WL_C)


def _central_fd(fn, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x_arr)
    for i in range(x_arr.size):
        step = np.zeros_like(x_arr)
        step.flat[i] = eps
        g.flat[i] = (float(fn(x_arr + step)) - float(fn(x_arr - step))) / (2.0 * eps)
    return g


def _paraxial_focus_offset(bundle: RayBundle) -> float:
    """Compute paraxial axial focus offset dz [m] from the detector plane using inner inclined rays."""
    X = np.asarray(bundle.X, dtype=np.float64)
    d = np.asarray(bundle.d, dtype=np.float64)
    slope = np.abs(d[:, 0])
    nz = np.where(slope > 1e-6)[0]
    inner = nz[np.argsort(slope[nz])[:2]]
    return float(np.mean(-X[inner, 0] * d[inner, 2] / d[inner, 0]))


# ---------------------------------------------------------------------------
# 1. Sellmeier & Cauchy dispersion + validation + symbolic AD
# ---------------------------------------------------------------------------


def test_sellmeier_and_cauchy_dispersion_validation_and_ad():
    # Schott N-BK7 datasheet values at F, d, C lines
    n_bk7_sym = dx.sellmeier(BK7_B, BK7_C)
    n_F = float(n_bk7_sym.evaluate(bindings={WAVELENGTH.key: WL_F}))
    n_d = float(n_bk7_sym.evaluate(bindings={WAVELENGTH.key: WL_D}))
    n_C = float(n_bk7_sym.evaluate(bindings={WAVELENGTH.key: WL_C}))
    np.testing.assert_allclose(n_F, 1.52238, atol=1e-4)
    np.testing.assert_allclose(n_d, 1.51680, atol=1e-4)
    np.testing.assert_allclose(n_C, 1.51432, atol=1e-4)
    assert n_F > n_d > n_C

    # Validation errors on Sellmeier & Cauchy
    with pytest.raises(ValueError):
        dx.sellmeier((1.0, 0.2), (0.01e-12,))
    with pytest.raises(ValueError):
        dx.sellmeier((), ())
    with pytest.raises(ValueError):
        dx.sellmeier(BK7_B, BK7_C, wavelength=-500 * nm)
    with pytest.raises(TypeError):
        dx.sellmeier("bad", BK7_C)

    with pytest.raises(ValueError):
        dx.cauchy(1.5, 0.0, 0.0, wavelength=0.0)
    with pytest.raises(TypeError):
        dx.cauchy(True, 0.0, 0.0, wavelength=500 * nm)
    with pytest.raises(ValueError):
        dx.cauchy(float("nan"), 0.0, 0.0, wavelength=500 * nm)

    # Literal-zero omission check
    n_const = dx.cauchy(1.52)
    assert float(n_const.evaluate(bindings={WAVELENGTH.key: WL_D})) == pytest.approx(1.52)

    # Symbolic AD w.r.t. Cauchy coefficients (A, B, C) and wavelength
    p_A = Parameter(1.5046, name="A").variable()
    p_B = Parameter(4.2e-15, name="B").variable()
    p_C = Parameter(1.5e-28, name="C").variable()
    p_wl = Parameter(550.0 * nm, name="wl").variable()
    prog_cauchy = compile_graph([dx.cauchy(p_A, p_B, p_C, wavelength=p_wl)])

    cauchy_params = sorted((p_A, p_B, p_C, p_wl), key=lambda p: prog_cauchy.parameter_indices[id(p)])
    theta_c = xp.array([p.value for p in cauchy_params])
    g_cauchy = np.asarray(grad(lambda th: prog_cauchy.evaluate(th)[0])(theta_c), dtype=np.float64)
    wl_v = 550.0 * nm
    expected_map = {
        id(p_A): 1.0,
        id(p_B): 1.0 / (wl_v ** 2),
        id(p_C): 1.0 / (wl_v ** 4),
        id(p_wl): -2.0 * 4.2e-15 / (wl_v ** 3) - 4.0 * 1.5e-28 / (wl_v ** 5),
    }
    expected_c = np.array([expected_map[id(p)] for p in cauchy_params])
    np.testing.assert_allclose(g_cauchy, expected_c, rtol=1e-9, atol=1e-12)

    # Symbolic AD of Sellmeier w.r.t. wavelength and B_0
    p_b0 = Parameter(BK7_B[0], name="B0").variable()
    p_wl_s = Parameter(WL_D, name="wl_s").variable()
    prog_sell = compile_graph([dx.sellmeier((p_b0, BK7_B[1], BK7_B[2]), BK7_C, wavelength=p_wl_s)])
    sell_params = sorted((p_b0, p_wl_s), key=lambda p: prog_sell.parameter_indices[id(p)])
    th_s0 = np.array([p.value for p in sell_params], dtype=np.float64)
    g_sell = np.asarray(grad(lambda th: prog_sell.evaluate(th)[0])(xp.asarray(th_s0)), dtype=np.float64)
    g_sell_fd = _central_fd(lambda t: prog_sell.evaluate(xp.asarray(t))[0], th_s0, eps=1e-9)
    np.testing.assert_allclose(g_sell, g_sell_fd, rtol=1e-5, atol=1e-8)
    idx_wl_s = prog_sell.parameter_indices[id(p_wl_s)]
    assert g_sell[idx_wl_s] < 0.0  # normal dispersion dn/dlambda < 0


# ---------------------------------------------------------------------------
# 2. Polychromatic construction, weights, .scale(), indexing, by_wavelength, Tracer
# ---------------------------------------------------------------------------


def test_polychromatic_api_and_symbolic_tracer():
    template = RayBundle.parallel(4.0 * mm, 9)
    poly = Polychromatic(template, wavelengths=FDC_LINES)
    assert len(poly) == 3
    assert poly.wavelengths == FDC_LINES
    np.testing.assert_allclose(poly.weights, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
    assert isinstance(poly[0], RayBundle)
    assert float(poly[0].wavelength.evaluate()) == pytest.approx(WL_F)
    assert len(poly[1:]) == 2

    # Explicit states + unnormalized weights
    g1 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=WL_F)
    g2 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=WL_D)
    g3 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=WL_C)
    poly_exp = Polychromatic(states=(g1, g2, g3), weights=(1.0, 2.0, 1.0))
    np.testing.assert_allclose(poly_exp.weights, (0.25, 0.5, 0.25))

    scaled = poly_exp.scale(0.5)
    assert len(scaled) == 3
    assert scaled.weights == poly_exp.weights
    assert float(scaled.numeric().power) == pytest.approx(0.25 * float(poly_exp.numeric().power))

    # Validation errors
    with pytest.raises(ValueError):
        Polychromatic(template, wavelengths=FDC_LINES, states=(g1,))
    with pytest.raises(TypeError):
        Polychromatic(poly, wavelengths=FDC_LINES)
    with pytest.raises(ValueError):
        Polychromatic(template, wavelengths=())
    with pytest.raises(ValueError):
        Polychromatic(template, wavelengths=FDC_LINES, weights=(1.0, 0.0, 1.0))
    with pytest.raises(ValueError):
        Polychromatic(template, wavelengths=FDC_LINES, weights=(1.0, 1.0))

    # SimulationResult.by_wavelength + SimulationResultTracer symbolic access
    n_bk7 = dx.sellmeier(BK7_B, BK7_C)
    f_lens = Parameter(90.0 * mm, name="f_lens").variable(bounds=(40.0 * mm, 160.0 * mm))
    det = Plane(label="det")
    sys = System(
        Slab(d=5.0 * mm, n=n_bk7, ambient_n=1.0),
        ThinLens(f=f_lens),
        Space(d=100.0 * mm, n=1.0),
        det,
        source=poly,
        ambient_n=1.0,
    )
    sim = sys.build(record="all")
    res = sim.run()
    assert len(res.by_wavelength) == 3
    assert res.wavelengths == FDC_LINES
    assert isinstance(res[det].after, Polychromatic)

    # Optimize f_lens using symbolic.by_wavelength[1] (d-line)
    sym = sim.symbolic
    sol = (
        dx.Solver(sim)
        .target(value=sym.by_wavelength[1][det].after.spot_radius, target=0.0, scale=1.0 * um)
        .solve(optimizer="scipy", method="SLSQP")
    )
    assert sol.success
    assert float(sol.value(f_lens)) == pytest.approx(100.0 * mm, rel=1e-3)


# ---------------------------------------------------------------------------
# 3. Achromatic doublet inverse design vs BK7 singlet
# ---------------------------------------------------------------------------


def test_achromatic_doublet_inverse_design():
    n_bk7 = dx.sellmeier(BK7_B, BK7_C)
    n_sf11 = dx.sellmeier(SF11_B, SF11_C)
    source = Polychromatic(RayBundle.parallel(4.0 * mm, 11), wavelengths=FDC_LINES)

    # 3a. Monochromatic BK7 singlet focused at d-line (EFL ~ 100 mm)
    n_bk7_d = float(n_bk7.evaluate(bindings={WAVELENGTH.key: WL_D}))
    r1_singlet = (n_bk7_d - 1.0) * 100.0 * mm
    d_singlet = 4.0 * mm
    bfl_singlet = 100.0 * mm - d_singlet / n_bk7_d
    det_s = Plane(label="det_singlet")
    sys_singlet = System(
        Interface(n1=1.0, n2=n_bk7, R=r1_singlet),
        Space(d=d_singlet, n=n_bk7),
        Interface(n1=n_bk7, n2=1.0),
        Space(d=bfl_singlet, n=1.0),
        det_s,
        source=source,
        ambient_n=1.0,
    )
    res_singlet = sys_singlet.build(record="final").run()
    spot_singlet = float(res_singlet.final.spot_radius)
    focal_shift_singlet = abs(
        _paraxial_focus_offset(res_singlet.by_wavelength[2].final)
        - _paraxial_focus_offset(res_singlet.by_wavelength[0].final)
    )
    assert focal_shift_singlet > 1.0 * mm

    # 3b. Cemented achromatic doublet (BK7 crown + SF11 flint)
    c1 = Parameter(1.0 / (65.0 * mm), name="c1").variable(bounds=(1.0 / (200.0 * mm), 1.0 / (20.0 * mm)))
    c2 = Parameter(-1.0 / (55.0 * mm), name="c2").variable(bounds=(-1.0 / (15.0 * mm), -1.0 / (200.0 * mm)))
    c3 = Parameter(-1.0 / (140.0 * mm), name="c3").variable(bounds=(-1.0 / (20.0 * mm), 1.0 / (100.0 * mm)))
    det_d = Plane(label="det_doublet")

    sys_doublet = System(
        Interface(n1=1.0, n2=n_bk7, surface=Conic(c=c1)),
        Space(d=4.0 * mm, n=n_bk7),
        Interface(n1=n_bk7, n2=n_sf11, surface=Conic(c=c2)),
        Space(d=2.5 * mm, n=n_sf11),
        Interface(n1=n_sf11, n2=1.0, surface=Conic(c=c3)),
        Space(d=96.0 * mm, n=1.0),
        det_d,
        source=source,
        ambient_n=1.0,
    )
    sim_doublet = sys_doublet.build(record="final")
    sol = (
        dx.Solver(sim_doublet)
        .target(value=sim_doublet.symbolic.final.spot_radius, target=0.0, scale=10 * um)
        .solve(optimizer="scipy", method="SLSQP")
    )
    assert sol.success
    res_doublet = sol.run()
    spot_doublet = float(res_doublet.final.spot_radius)
    focal_shift_doublet = abs(
        _paraxial_focus_offset(res_doublet.by_wavelength[2].final)
        - _paraxial_focus_offset(res_doublet.by_wavelength[0].final)
    )

    assert spot_doublet < spot_singlet / 20.0
    assert focal_shift_doublet < focal_shift_singlet / 20.0


# ---------------------------------------------------------------------------
# 4. Polychromatic Field PSF & MTF + AD gradients
# ---------------------------------------------------------------------------


def test_polychromatic_field_psf_mtf_and_ad():
    n_bk7 = dx.sellmeier(BK7_B, BK7_C)
    n_d = float(n_bk7.evaluate(bindings={WAVELENGTH.key: WL_D}))
    focal_d = 25.0 * mm
    width = 0.8 * mm
    samples = 48

    poly_field = Polychromatic(
        Field(PlaneWave(kx=0.0, ky=0.0, wavelength=WL_D, n=1.0), width=width, samples=samples),
        wavelengths=FDC_LINES,
        weights=(0.25, 0.5, 0.25),
    )

    # Achromatic diffraction-limited focusing
    sys_achrom = System(
        Aperture(radius=0.25 * mm),
        ThinLens(f=focal_d),
        Space(d=focal_d),
        source=poly_field,
        ambient_n=1.0,
    )
    res_achrom = sys_achrom.build().run()

    # Chromatically aberrated singlet lens: f(lambda) = f_d * (n_d - 1) / (n(lambda) - 1)
    f_chrom = focal_d * (n_d - 1.0) / (n_bk7 - 1.0)
    sys_chrom = System(
        Aperture(radius=0.25 * mm),
        ThinLens(f=f_chrom),
        Space(d=focal_d),
        source=poly_field,
        ambient_n=1.0,
    )
    res_chrom = sys_chrom.build().run()

    psf_ach = np.asarray(res_achrom.final.psf, dtype=np.float64)
    psf_chr = np.asarray(res_chrom.final.psf, dtype=np.float64)
    np.testing.assert_allclose(np.sum(psf_ach), 1.0, rtol=1e-12)
    np.testing.assert_allclose(np.sum(psf_chr), 1.0, rtol=1e-12)
    assert np.max(psf_chr) < np.max(psf_ach)

    fx_a, mtf_a, _, _ = res_achrom.final.mtf_slices()
    fx_c, mtf_c, _, _ = res_chrom.final.mtf_slices()
    mtf_a_np = np.asarray(mtf_a, dtype=np.float64)
    mtf_c_np = np.asarray(mtf_c, dtype=np.float64)
    np.testing.assert_allclose(mtf_a_np[0], 1.0, atol=1e-12)
    np.testing.assert_allclose(mtf_c_np[0], 1.0, atol=1e-12)
    # Chromatic defocus reduces mid-frequency MTF
    mid = (np.asarray(fx_a) > 5e3) & (np.asarray(fx_a) < 25e3)
    assert np.all(mtf_c_np[mid] < mtf_a_np[mid])

    # Finite AD gradients through res.final.psf and res.final.mtf_slices()
    d_det = Parameter(focal_d + 1.0 * mm, name="d_det").variable(bounds=(15.0 * mm, 35.0 * mm))
    poly_small = Polychromatic(
        states=[
            Field(GaussianBeam.from_waist(w0=0.15 * mm, wavelength=wl, n=1.0), width=0.8 * mm, samples=24)
            for wl in (WL_F, WL_C)
        ],
    )
    sim_ad = System(
        ThinLens(f=focal_d),
        Space(d=d_det),
        source=poly_small,
        ambient_n=1.0,
    ).build()
    th0 = np.array(sim_ad._initial_values, dtype=np.float64)

    def mtf_psf_loss(th):
        fin = sim_ad.run(th).final
        _, mtf_x, _, mtf_y = fin.mtf_slices()
        psf = fin.psf
        return xp.sum(psf * psf) + mtf_x[2] + mtf_y[2]

    g_ad = np.asarray(grad(mtf_psf_loss)(xp.asarray(th0)), dtype=np.float64)
    g_fd = _central_fd(lambda t: mtf_psf_loss(xp.asarray(t)), th0, eps=1e-6)
    assert np.all(np.isfinite(g_ad))
    assert np.linalg.norm(g_ad) > 0.0
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Polychromatic GaussianBeam & broadband PlaneWave Coating optimization
# ---------------------------------------------------------------------------


def test_polychromatic_gaussian_and_broadband_ar_coating():
    n_bk7 = dx.sellmeier(BK7_B, BK7_C)

    # 5a. Polychromatic GaussianBeam through dispersive ThickLens
    poly_gb = Polychromatic(GaussianBeam.from_waist(w0=1.0 * mm, wavelength=WAVELENGTH), wavelengths=FDC_LINES)
    sys_gb = System(
        ThickLens(d=4.0 * mm, n=n_bk7, R1=50.0 * mm, R2=-50.0 * mm),
        Space(d=48.0 * mm, n=1.0),
        source=poly_gb,
        ambient_n=1.0,
    )
    res_gb = sys_gb.build().run()
    widths = [float(ch.final.w) for ch in res_gb.by_wavelength]
    assert len(widths) == 3
    assert all(np.isfinite(w) and w > 0.0 for w in widths)
    # Chromatic dispersion produces distinct focused spot sizes across F, d, C
    assert widths[0] != pytest.approx(widths[2], rel=1e-3)

    # 5b. Broadband AR coating optimization across 3 wavelengths (450, 550, 650 nm)
    ar_wls = (450.0 * nm, 550.0 * nm, 650.0 * nm)
    poly_pw = Polychromatic(PlaneWave(kx=0.0, ky=0.0, wavelength=WAVELENGTH, amplitude=1.0, n=1.0), wavelengths=ar_wls)

    bare_res = System(Interface(n1=1.0, n2=n_bk7), source=poly_pw, ambient_n=1.0).build().run()
    p_inc = float(bare_res.source.irradiance)
    t_bare = [float(ch.final.irradiance) / float(ch.source.irradiance) for ch in bare_res.by_wavelength]

    d_low = Parameter(110.0 * nm, name="d_MgF2").variable(bounds=(20.0 * nm, 250.0 * nm))
    d_high = Parameter(55.0 * nm, name="d_ZrO2").variable(bounds=(20.0 * nm, 250.0 * nm))
    coating = Coating([(1.38, d_low), (2.05, d_high)], ambient_n=1.0, substrate_n=n_bk7)
    sim_ar = System(coating, source=poly_pw, ambient_n=1.0).build(record="final")
    init_ar = sim_ar.run()
    t_init_avg = float(init_ar.final.irradiance) / p_inc

    sol = (
        dx.Solver(sim_ar)
        .target(value=sim_ar.symbolic.final.irradiance, target=p_inc, scale=0.01 * p_inc)
        .solve(optimizer="scipy", method="SLSQP")
    )
    assert sol.success
    opt_ar = sol.run()
    t_opt = [float(ch.final.irradiance) / float(ch.source.irradiance) for ch in opt_ar.by_wavelength]
    t_opt_avg = float(opt_ar.final.irradiance) / p_inc

    assert t_opt_avg > t_init_avg
    assert t_opt_avg > 0.985
    for ti, tb in zip(t_opt, t_bare, strict=True):
        assert ti > tb + 0.02


# ---------------------------------------------------------------------------
# 6. Polychromatic Mach-Zehnder optical graph
# ---------------------------------------------------------------------------


def test_polychromatic_mach_zehnder_graph():
    n_bk7 = dx.sellmeier(BK7_B, BK7_C)
    wls = (500.0 * nm, 600.0 * nm, 700.0 * nm)
    poly_pw = Polychromatic(PlaneWave(kx=0.0, ky=0.0, wavelength=WAVELENGTH, amplitude=1.0), wavelengths=wls)

    bs1 = BeamSplitter(R=0.5, label="BS1")
    bs2 = BeamSplitter(R=0.5, label="BS2")
    m1 = Mirror(label="M1")
    m2 = Mirror(label="M2")
    slab = Slab(d=0.5 * mm, n=n_bk7, ambient_n=1.0, label="BK7_slab")
    det_t = Plane(label="det_t")
    det_r = Plane(label="det_r")

    arm1 = Segment(label="arm1")
    arm1.add(m1, d=60.0 * mm, angle=45.0 * deg)

    arm2 = Segment(label="arm2")
    arm2.add(m2, d=60.0 * mm, angle=-45.0 * deg)
    arm2.add(slab, d=15.0 * mm)

    sys = System(ambient_n=1.0)
    src = sys.add_source(poly_pw, label="poly_laser")
    sys.connect(src, bs1.in_a, d=30.0 * mm)
    sys.connect(bs1.transmitted, arm1)
    sys.connect(bs1.reflected, arm2)
    sys.connect(arm1, bs2.in_a)
    sys.connect(arm2, bs2.in_b)
    sys.connect(bs2.transmitted, det_t, d=30.0 * mm)
    sys.connect(bs2.reflected, det_r, d=30.0 * mm)

    res = sys.build(record=[det_t, det_r]).run()
    assert len(res.by_wavelength) == 3

    # Total and per-wavelength power bounds (uncoated BK7 slab reflects a few % back) + distinct fringes
    i_total_in = float(res.source.irradiance)
    i_t_tot = float(res[det_t].after.irradiance)
    i_r_tot = float(res[det_r].after.irradiance)
    assert 0.85 * i_total_in < (i_t_tot + i_r_tot) <= i_total_in + 1e-12

    t_fracs = []
    for ch in res.by_wavelength:
        i_in = float(ch.source.irradiance)
        i_t = float(ch[det_t].after.irradiance)
        i_r = float(ch[det_r].after.irradiance)
        assert 0.85 * i_in < (i_t + i_r) <= i_in + 1e-12
        t_fracs.append(i_t / i_in)

    assert len(set(round(f, 3) for f in t_fracs)) >= 2

    # Unitary Mach-Zehnder (Filter phase shifter) preserves exact energy conservation across all wavelengths
    shifter = dx.Filter(transmission=1.0, phase=0.25 * np.pi, label="PhaseShifter")
    arm_u1 = Segment(label="arm_u1")
    arm_u1.add(Mirror(label="Mu1"), d=60.0 * mm, angle=45.0 * deg)
    arm_u2 = Segment(label="arm_u2")
    arm_u2.add(Mirror(label="Mu2"), d=60.0 * mm, angle=-45.0 * deg)
    arm_u2.add(shifter, d=15.0 * mm)
    bs_u1, bs_u2 = BeamSplitter(R=0.5), BeamSplitter(R=0.5)
    det_ut, det_ur = Plane(label="det_ut"), Plane(label="det_ur")
    sys_u = System(ambient_n=1.0)
    src_u = sys_u.add_source(poly_pw)
    sys_u.connect(src_u, bs_u1.in_a, d=30.0 * mm)
    sys_u.connect(bs_u1.transmitted, arm_u1)
    sys_u.connect(bs_u1.reflected, arm_u2)
    sys_u.connect(arm_u1, bs_u2.in_a)
    sys_u.connect(arm_u2, bs_u2.in_b)
    sys_u.connect(bs_u2.transmitted, det_ut, d=30.0 * mm)
    sys_u.connect(bs_u2.reflected, det_ur, d=30.0 * mm)
    res_u = sys_u.build(record=[det_ut, det_ur]).run()
    np.testing.assert_allclose(
        float(res_u[det_ut].after.irradiance) + float(res_u[det_ur].after.irradiance),
        float(res_u.source.irradiance),
        rtol=1e-10,
    )
    for ch in res_u.by_wavelength:
        np.testing.assert_allclose(
            float(ch[det_ut].after.irradiance) + float(ch[det_ur].after.irradiance),
            float(ch.source.irradiance),
            rtol=1e-10,
        )
