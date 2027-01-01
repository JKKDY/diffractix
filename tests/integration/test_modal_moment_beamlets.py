"""Tests for Slice 3B: MomentBeam (C9 M^2), ModalBeam (C10), and Beamlets (C10)."""

from __future__ import annotations

import numpy as np
import pytest

from diffractix import (
    ABCD,
    Aperture,
    BeamSplitter,
    CylindricalLens,
    Filter,
    GaussianAperture,
    GRIN,
    Interface,
    Mirror,
    Plane,
    Polarizer,
    Solver,
    Space,
    System,
    ThinLens,
)
from diffractix.backend import grad, xp
from diffractix.geometry import Frame
from diffractix.kernels.beamlets import (
    _transverse_frame,
    beamlets_free_space,
    beamlets_thin_abcd,
)
from diffractix.kernels.beamlets import beamlets_synthesize
from diffractix.kernels.modal import (
    convert_hg_to_lg,
    convert_lg_to_hg,
    hg_2d,
    hg_to_lg_matrix,
    lg_2d,
    modal_abcd_step_hg,
    modal_abcd_step_lg,
    modal_coupling_hg,
    modal_field_lg,
)
from diffractix.kernels.observables import Z_VAC
from diffractix.states.beamlets import Beamlets
from diffractix.states.gaussian import GaussianBeam
from diffractix.states.modal import ModalBeam
from diffractix.states.moment import MomentBeam, moment_family
from diffractix.units import deg, mm, um


# ---------------------------------------------------------------------------
# Core Invariant C9 (M^2): MomentBeam & MomentFamily
# ---------------------------------------------------------------------------


def test_moment_beam_invariants_across_index_changing_system():
    """n^4 * det(V) and canonical det(V_red) are exact invariants across Interface + ThinLens + Space."""
    wl = 1.064 * um
    m2_x, m2_y = 1.8, 2.5
    beam = MomentBeam.from_m2(
        wx=1.0 * mm,
        wy=1.4 * mm,
        M2_x=m2_x,
        M2_y=m2_y,
        wavelength=wl,
        n=1.0,
        centroid=[0.2 * mm, -0.1 * mm, 1e-3, -2e-3],
    )

    expected_inv = ((wl / (4.0 * np.pi)) ** 4) * ((m2_x * m2_y) ** 2)

    s1 = Space(d=30.0 * mm)
    i1 = Interface(n1=1.0, n2=1.5, R=80.0 * mm)
    s2 = Space(d=20.0 * mm, n=1.5)
    i2 = Interface(n1=1.5, n2=1.0, R=-60.0 * mm)
    lens = ThinLens(f=50.0 * mm)
    s3 = Space(d=40.0 * mm)
    det = Plane()

    system = System(source=beam)
    system.add(s1)
    system.add(i1)
    system.add(s2)
    system.add(i2)
    system.add(lens)
    system.add(s3)
    system.add(det)

    sim = system.build()
    res = sim.run()

    for el in (s1, i1, s2, i2, lens, s3, det):
        st = res[el].after
        inv_phys, inv_red = st.invariants()
        assert np.isclose(float(inv_phys), expected_inv, rtol=1e-8, atol=0.0)
        assert np.isclose(float(inv_red), expected_inv, rtol=1e-8, atol=0.0)
        assert np.isclose(float(inv_phys), float(inv_red), rtol=1e-11, atol=0.0)
        assert np.isclose(float(st.M2_x), m2_x, rtol=1e-8)
        assert np.isclose(float(st.M2_y), m2_y, rtol=1e-8)

    # Verify beam actually evolved (radius changed from initial 1.0 mm)
    assert abs(float(res[det].after.wx) - 1.0 * mm) > 1e-5


def test_moment_beam_ad_gradient_and_solver():
    """MomentBeam derivatives match central finite differences and optimize cleanly via Solver."""
    wl = 0.633 * um
    beam = MomentBeam.from_m2(wx=1.0 * mm, wy=1.0 * mm, M2_x=2.0, M2_y=2.0, wavelength=wl)

    lens = ThinLens(f=60.0 * mm)
    lens.f.variable(bounds=(20.0 * mm, 200.0 * mm))
    det = Plane()

    system = System(source=beam)
    system.add(Space(d=40.0 * mm))
    system.add(lens)
    system.add(Space(d=50.0 * mm))
    system.add(det)

    sim = system.build()

    def loss(theta):
        res = sim.run(theta)
        return res[det].after.wx

    theta0 = xp.array([60.0 * mm])
    g_ad = float(grad(loss)(theta0)[0])
    eps = 1e-6
    g_fd = float((loss(xp.array([60.0 * mm + eps])) - loss(xp.array([60.0 * mm - eps]))) / (2.0 * eps))
    assert np.isclose(g_ad, g_fd, rtol=1e-6, atol=1e-10)

    # Optimize focal length to hit a target spot radius at the detector
    target_wx = 0.35 * mm
    solver = Solver(sim)
    solver.target(value=sim.symbolic[det].after.wx, target=target_wx)
    sol = solver.solve(optimizer="scipy")
    assert sol.success
    assert np.isclose(float(sol.run()[det].after.wx), target_wx, rtol=1e-4)


# ---------------------------------------------------------------------------
# Element poses: a MomentBeam moves through them as a Gaussian beam does
# ---------------------------------------------------------------------------


def _beam_pair():
    """An elliptic, decentred and tilted Gaussian beam and the same light as second moments."""
    widths = (0.4 * mm, 0.9 * mm)
    centroid = [0.3 * mm, -0.2 * mm, 1e-3, -2e-3]
    wavelength = 1.064 * um
    return (
        GaussianBeam.from_waist(w0=widths, wavelength=wavelength, centroid=centroid),
        MomentBeam.from_m2(*widths, wavelength=wavelength, centroid=centroid, power=2.0),
    )


def _size_covariance(beam):
    """<x_i x_j> of a Gaussian beam: a quarter of the inverse of its intensity matrix."""
    return 0.25 * np.linalg.inv(-(np.pi * beam.n / beam.wavelength) * np.imag(np.asarray(beam.Q_inv)))


@pytest.mark.parametrize("elements", [
    [(ThinLens(f=50 * mm), Frame(x=1 * mm, z=100 * mm))],
    [(CylindricalLens(fx=80 * mm), Frame(z=100 * mm, roll=30 * deg))],
    [(Plane(), Frame(x=1 * mm, z=100 * mm, roll=30 * deg))],
    [(Mirror(), Frame(z=100 * mm))],
    [(Mirror(R=200 * mm, reflectivity=0.5), Frame(x=1 * mm, z=100 * mm, yaw=20 * deg, pitch=-15 * deg))],
    [(Mirror(R=400 * mm), Frame(z=100 * mm, yaw=180 * deg))],
    [(Interface(n1=1.0, n2=1.5, R=200 * mm), Frame(x=1 * mm, z=100 * mm, yaw=30 * deg))],
    [
        (Interface(n1=1.0, n2=1.5), Frame(z=50 * mm, yaw=45 * deg)),
        (Interface(n1=1.5, n2=1.0), Frame(z=60 * mm, yaw=45 * deg)),
    ],
    [(ABCD(A=1.0, B=0.02, C=-3.0, D=0.94, d=20 * mm), Frame(x=1 * mm, z=100 * mm, roll=40 * deg))],
], ids=["lens", "cylinder", "rolled", "mirror", "curved-mirror", "back", "tilted-face", "window", "matrix"])
def test_moment_beam_follows_element_poses_like_a_gaussian_beam(elements):
    results = []
    for source in _beam_pair():
        system = System(source=source)
        for element, frame in elements:
            system.add(element, frame=frame)
        system.add(Plane(), d=80 * mm)
        results.append(system.build(record="all").run())
    gaussian, moment = (result.final for result in results)

    np.testing.assert_allclose(moment.centroid, np.real(gaussian.centroid), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(moment.V)[:2, :2], _size_covariance(gaussian), rtol=1e-9, atol=1e-16)
    np.testing.assert_allclose(moment.frame.position(), gaussian.frame.position(), atol=1e-12)
    np.testing.assert_allclose(moment.frame.rotation_matrix(), gaussian.frame.rotation_matrix(), atol=1e-12)
    mirrors = [element for element, _ in elements if element.interface_branch == "r"]
    reflectivity = np.prod([float(element.reflectivity.evaluate()) for element in mirrors])
    np.testing.assert_allclose(moment.power, 2.0 * reflectivity, rtol=1e-12)


def test_splitter_reflects_a_moment_beam_like_a_mirror():
    outputs = []
    for element in (BeamSplitter(R=0.5), Mirror(reflectivity=0.5)):
        system = System()
        laser = system.add_source(_beam_pair()[1])
        detector = Plane()
        if isinstance(element, BeamSplitter):
            system.connect(laser, element.in_a, d=40 * mm)
            system.connect(element.reflected, detector, d=60 * mm)
        else:
            system.connect(laser, element, d=40 * mm, angle=45 * deg)
            system.connect(element, detector, d=60 * mm)
        outputs.append(system.build(record="all").run()[detector].after)
    split, mirrored = outputs

    np.testing.assert_allclose(split.centroid, mirrored.centroid, atol=1e-12)
    np.testing.assert_allclose(split.V, mirrored.V, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(split.power, mirrored.power, rtol=1e-12)


# ---------------------------------------------------------------------------
# Core Invariant C10 (Modal): Unitary HG <-> LG, O(N_modes) ABCD, Quadrature
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("N_order", [0, 1, 2, 3, 4, 5])
def test_hg_to_lg_matrix_unitarity(N_order):
    """Exact tridiagonal HG -> LG conversion matrix satisfies U^H U = I to < 1e-13."""
    U = hg_to_lg_matrix(N_order)
    eye = np.eye(N_order + 1, dtype=np.complex128)
    assert np.max(np.abs(U.conj().T @ U - eye)) < 1e-13
    assert np.max(np.abs(U @ U.conj().T - eye)) < 1e-13


def test_hg_lg_pointwise_spatial_equivalence():
    """Converted HG <-> LG beams produce identical complex fields to < 1e-12 everywhere."""
    wl = 0.8 * um
    w0 = 0.5 * mm
    z_eval = 150.0 * mm
    z_r = np.pi * w0 * w0 / wl
    q = z_eval + 1j * z_r

    rng = np.random.default_rng(42)
    N_max = 4
    coeffs_hg = np.zeros((N_max + 1, N_max + 1), dtype=np.complex128)
    for m in range(N_max + 1):
        for n in range(N_max + 1 - m):
            coeffs_hg[m, n] = rng.normal() + 1j * rng.normal()

    beam_hg = ModalBeam(basis="hg", coeffs=coeffs_hg, qx=q, qy=q, wavelength=wl, n=1.0).numeric()
    beam_lg = beam_hg.to_basis("lg")
    beam_rt = beam_lg.to_basis("hg")

    # Round-trip coefficients exact
    assert np.max(np.abs(np.asarray(beam_rt.coeffs) - coeffs_hg)) < 1e-13

    # Pointwise field equivalence on a 2D grid
    coords = xp.linspace(-1.5 * mm, 1.5 * mm, 21)
    X, Y = xp.meshgrid(coords, coords, indexing="ij")
    E_hg = np.asarray(beam_hg.sample_field(X, Y))
    E_lg = np.asarray(beam_lg.sample_field(X, Y))

    rel_err = np.max(np.abs(E_hg - E_lg)) / np.max(np.abs(E_hg))
    assert rel_err < 1e-12

    # Also verify pure mode conversion round-trip via kernel functions
    c_lg = convert_hg_to_lg(xp.array(coeffs_hg))
    c_back = convert_lg_to_hg(c_lg)
    assert np.max(np.abs(np.asarray(c_back) - coeffs_hg)) < 1e-13


def test_modal_abcd_evolution_matches_exact_propagated_field():
    """O(N_modes) diagonal ABCD evolution matches exact propagated HG and LG fields & Gouy phases."""
    wl = 0.532 * um
    w0 = 0.3 * mm
    d1 = 80.0 * mm
    f = 100.0 * mm
    d2 = 60.0 * mm

    # HG_{2,1} mode (total order N = 3 -> Gouy factor (2 + 0.5) + (1 + 0.5) = 4.0)
    hg_beam = ModalBeam.hg(2, 1, w0=w0, wavelength=wl)
    det = Plane()
    sys_hg = System(source=hg_beam)
    sys_hg.add(Space(d=d1))
    sys_hg.add(ThinLens(f=f))
    sys_hg.add(Space(d=d2))
    sys_hg.add(det)

    res_hg = sys_hg.build().run()
    out_hg = res_hg[det].after

    # Compare with step-by-step analytical q and Gouy phase
    z_r = np.pi * w0 * w0 / wl
    q0 = 1j * z_r
    q1 = q0 + d1
    zeta1 = np.imag(np.log(np.conj(1.0 + d1 / q0)))
    q2 = q1 / (-q1 / f + 1.0)
    q3 = q2 + d2
    zeta3 = np.imag(np.log(np.conj(1.0 + d2 / q2)))
    expected_phase = np.exp(-1j * (2.5 + 1.5) * (zeta1 + zeta3))

    assert np.isclose(complex(out_hg.qx), q3, rtol=1e-12)
    assert np.isclose(complex(out_hg.coeffs[2, 1]), expected_phase, rtol=1e-12)

    coords = xp.linspace(-1.0 * mm, 1.0 * mm, 15)
    X, Y = xp.meshgrid(coords, coords, indexing="ij")
    k = 2.0 * np.pi / wl
    E_modal = np.asarray(out_hg.sample_field(X, Y))
    E_exact = np.asarray(expected_phase * hg_2d(2, 1, X, Y, q3, q3, k))
    assert np.max(np.abs(E_modal - E_exact)) / np.max(np.abs(E_exact)) < 1e-12

    # LG_{1,-1} mode (total order 2p + |l| + 1 = 4 -> identical Gouy phase!)
    lg_beam = ModalBeam.lg(1, -1, w0=w0, wavelength=wl)
    sys_lg = System(source=lg_beam)
    sys_lg.add(Space(d=d1))
    sys_lg.add(ThinLens(f=f))
    sys_lg.add(Space(d=d2))
    sys_lg.add(det)

    res_lg = sys_lg.build().run()
    out_lg = res_lg[det].after
    E_lg_modal = np.asarray(out_lg.sample_field(X, Y))
    E_lg_exact = np.asarray(expected_phase * lg_2d(1, -1, X, Y, q3, k))
    assert np.max(np.abs(E_lg_modal - E_lg_exact)) / np.max(np.abs(E_lg_exact)) < 1e-12

    # Direct kernel step checks
    c1, qx1, qy1, zx, zy = modal_abcd_step_hg(
        xp.array(hg_beam.coeffs), q0, q0, xp.array([[1.0, d1], [0.0, 1.0]])
    )
    assert np.isclose(float(zx), zeta1, rtol=1e-12)
    assert np.isclose(complex(qx1), q1, rtol=1e-12)
    c1_lg, q1_lg, z_lg = modal_abcd_step_lg(
        xp.array(lg_beam.coeffs), q0, xp.array([[1.0, d1], [0.0, 1.0]])
    )
    assert np.isclose(float(z_lg), zeta1, rtol=1e-12)
    assert np.isclose(complex(q1_lg), q1, rtol=1e-12)


def test_modal_quadrature_coupling_through_aperture():
    """Gauss-Hermite quadrature coupling through Aperture matches analytic transmission and reports eps_trunc."""
    wl = 0.633 * um
    w0 = 1.0 * mm
    a_rad = 1.0 * mm  # Aperture radius = w0 -> exact TEM00 transmitted power = 1 - exp(-2)

    beam = ModalBeam.hg(0, 0, w0=w0, wavelength=wl, max_order=6)
    ap = Aperture(radius=a_rad)
    det = Plane()

    system = System(source=beam)
    system.add(ap)
    system.add(det)

    res = system.build().run()
    out = res[det].after

    # Exact transmitted power of TEM00 through circular aperture of radius a: 1 - exp(-2 a^2 / w^2)
    exact_trans = 1.0 - np.exp(-2.0 * (a_rad / w0) ** 2)
    # Quadrature modal power is bounded above by exact_trans (due to truncation at max_order=6)
    # and should be close to exact_trans while reporting nonzero eps_trunc.
    assert abs(float(out.power) - exact_trans) < 0.05
    diag = res[ap].diagnostics
    assert diag is not None
    assert "eps_trunc" in diag.metrics
    assert float(diag.metrics["eps_trunc"]) >= 0.0

    # Also verify modal_coupling_hg for identity mask gives identity matrix to < 1e-13
    q0 = 1j * (np.pi * w0 * w0 / wl)
    k = 2.0 * np.pi / wl
    H_id = np.asarray(modal_coupling_hg(lambda x, y: 1.0 + 0.0 * x, q0, q0, k, max_order=3, n_quad=16))
    assert np.max(np.abs(H_id - np.eye(16))) < 1e-13


def test_modal_beam_solver_optimization():
    """Solver optimizes ThinLens focal length for a higher-order ModalBeam on both backends."""
    wl = 0.633 * um
    beam = ModalBeam.hg(1, 0, w0=0.8 * mm, wavelength=wl)

    lens = ThinLens(f=80.0 * mm)
    lens.f.variable(bounds=(25.0 * mm, 250.0 * mm))
    det = Plane()

    system = System(source=beam)
    system.add(Space(d=50.0 * mm))
    system.add(lens)
    system.add(Space(d=60.0 * mm))
    system.add(det)

    sim = system.build()
    target_w = 0.6 * mm
    solver = Solver(sim)
    solver.target(value=sim.symbolic[det].after.beam_width, target=target_w)
    sol = solver.solve(optimizer="scipy")
    assert sol.success
    assert np.isclose(float(sol.run()[det].after.beam_width), target_w, rtol=1e-3)


# ---------------------------------------------------------------------------
# Core Invariant C10 (Beamlets): Distinct k_vac*OPL vs k_out*s_par & Synthesis
# ---------------------------------------------------------------------------


def test_beamlets_distinct_k_vac_opl_and_k_out_s_par_in_medium():
    """Verify distinct k_vac * opl_j and k_out * s_par_j in a medium n != 1."""
    wl = 0.5 * um
    n_med = 1.5
    k_vac = 2.0 * np.pi / wl
    k_out = n_med * k_vac

    w0 = 0.4 * mm
    q0 = 1j * (np.pi * w0 * w0 * n_med / wl)
    inv_q0 = 1.0 / q0

    opl_val = 0.12317 * mm  # Non-integer multiple of wavelength (already includes n)
    dz_off = 0.01713 * mm   # Geometric longitudinal offset from beamlet origin in medium n_med

    origins = xp.array([[0.0, 0.0, 0.0]])
    directions = xp.array([[0.0, 0.0, 1.0]])
    Q_inv = xp.array([[[inv_q0, 0.0], [0.0, inv_q0]]])
    amplitudes = xp.array([1.0 + 0.0j])
    opl = xp.array([opl_val])

    # Evaluate at (x=0, y=0, z=dz_off)
    u_val = complex(beamlets_synthesize(
        0.0, 0.0, origins, directions, Q_inv, amplitudes, opl, k_vac, k_out, z=dz_off
    ))
    expected = np.exp(1j * (k_vac * opl_val + k_out * dz_off))
    assert np.isclose(u_val, expected, rtol=1e-12, atol=1e-12)

    # Confirm it differs from erroneously using k_out for opl or k_vac for s_par
    wrong_1 = np.exp(1j * (k_out * opl_val + k_out * dz_off))
    wrong_2 = np.exp(1j * (k_vac * opl_val + k_vac * dz_off))
    assert abs(u_val - wrong_1) > 1e-2
    assert abs(u_val - wrong_2) > 1e-2


def test_beamlets_lattice_propagation_matches_gaussian_beam():
    """Coherent Beamlets lattice propagated through Space + ThinLens + Space matches GaussianBeam."""
    wl = 0.633 * um
    w0 = 0.5 * mm
    d1 = 40.0 * mm
    f = 80.0 * mm
    d2 = 50.0 * mm

    g_beam = GaussianBeam.from_waist(w0=w0, wavelength=wl, n=1.0)
    b_beam = Beamlets.from_gaussian_lattice(w0=w0, wavelength=wl, n_grid=9, overlap=1.5, n=1.0)

    det_g = Plane()
    sys_g = System(source=g_beam)
    sys_g.add(Space(d=d1))
    sys_g.add(ThinLens(f=f))
    sys_g.add(Space(d=d2))
    sys_g.add(det_g)
    out_g = sys_g.build().run()[det_g].after

    det_b = Plane()
    sys_b = System(source=b_beam)
    sys_b.add(Space(d=d1))
    sys_b.add(ThinLens(f=f))
    sys_b.add(Space(d=d2))
    sys_b.add(det_b)
    out_b = sys_b.build().run()[det_b].after

    coords = xp.linspace(-0.6 * mm, 0.6 * mm, 13)
    X, Y = xp.meshgrid(coords, coords, indexing="ij")
    E_g = np.asarray(out_g.sample_field(X, Y))
    E_b = np.asarray(out_b.sample_field(X, Y))

    # GaussianBeam.sample_field scales by sqrt(2 * Z_VAC / n) for V/m units;
    # compare complex envelope + carrier phase directly.
    carrier = np.exp(1j * (2.0 * np.pi / wl) * float(out_g.opl))
    E_g_unit = (E_g / np.sqrt(2.0 * Z_VAC)) * carrier

    rel_err = np.linalg.norm(E_b - E_g_unit) / np.linalg.norm(E_g_unit)
    assert rel_err < 1e-3


def test_beamlets_curved_interface_and_solver_optimization():
    """Beamlets propagate through curved Interface + ThinLens and optimize cleanly via Solver."""
    wl = 0.633 * um
    beam = Beamlets.from_gaussian_lattice(w0=0.8 * mm, wavelength=wl, n_grid=3, overlap=1.6, n=1.0)

    lens = ThinLens(f=70.0 * mm)
    lens.f.variable(bounds=(25.0 * mm, 200.0 * mm))
    iface = Interface(n1=1.0, n2=1.5, R=120.0 * mm)
    det = Plane()

    system = System(source=beam)
    system.add(Space(d=30.0 * mm))
    system.add(lens)
    system.add(Space(d=20.0 * mm))
    system.add(iface)
    system.add(Space(d=30.0 * mm, n=1.5))
    system.add(det)

    sim = system.build()
    res0 = sim.run()
    # Verify synthesized field in medium n=1.5 is finite and nonzero
    val0 = complex(res0[det].after.sample_field(0.0, 0.0))
    assert np.isfinite(val0) and abs(val0) > 0.0

    # Optimize focal length to hit a target beam_width at detector
    target_w = 0.45 * mm
    solver = Solver(sim)
    solver.target(value=sim.symbolic[det].after.beam_width, target=target_w)
    sol = solver.solve(optimizer="scipy")
    assert sol.success
    assert np.isclose(float(sol.run()[det].after.beam_width), target_w, rtol=1e-3)


def test_review_fixes_moment_modal_and_beamlets():
    wl = 0.633 * um

    # 1. MomentFamily open-protocol support checks (no closed GaussianAperture/Filter switches)
    assert moment_family.supports(ThinLens(f=50 * mm), None)
    assert moment_family.supports(GRIN(d=10 * mm, g=2.0, n=1.5), None)
    assert not moment_family.supports(GaussianAperture(a=2 * mm), None)
    assert not moment_family.supports(Filter(transmission=0.5, phase=0.2), None)
    assert not moment_family.supports(Polarizer(angle=0.0), None)

    # 2. ModalFamily: rotated CylindricalLens routes through quadrature, Polarizer promotes jones=None,
    #    GRIN accumulates opl via op.length, to_basis("lg") works under AD, modal_field_lg doesn't drop P_dim > L_max//2
    hg_b = ModalBeam.hg(0, 0, w0=0.5 * mm, wavelength=wl, max_order=4)
    rot_cyl = CylindricalLens(fx=60 * mm, fy=120 * mm, angle=30 * deg)
    pol = Polarizer(angle=0.0)
    grin = GRIN(d=10 * mm, g=1.0, n=1.5)
    sys_m = System(source=hg_b)
    sys_m.add(rot_cyl)
    sys_m.add(pol)
    sys_m.add(Space(d=5 * mm))
    sys_m.add(Interface(n1=1.0, n2=1.5))
    sys_m.add(grin)
    res_m = sys_m.build(record="all").run()
    assert res_m[rot_cyl].diagnostics.method == "modal_quadrature"
    assert res_m[pol].after.jones is not None
    np.testing.assert_allclose(np.asarray(res_m[pol].after.jones), [1.0, 0.0], atol=1e-12)
    assert float(res_m[grin].after.opl) > 10 * mm

    # to_basis("lg") under AD with traced qx, qy
    from dataclasses import replace

    b0 = ModalBeam.hg(0, 0, w0=0.5 * mm, wavelength=wl).numeric()

    def lg_ad_loss(dq):
        b = replace(b0, qx=b0.qx + dq, qy=b0.qy + dq)
        return xp.real(b.to_basis("lg").sample_field(0.0, 0.0))

    assert np.isfinite(float(grad(lg_ad_loss)(0.0)))

    # modal_field_lg does not silently drop p=1, l=0 in a (2, 1) table
    c_lg_small = xp.array([[0.0 + 0.0j], [1.0 + 0.0j]])
    k = 2.0 * np.pi / wl
    q0 = 1j * (np.pi * (0.5 * mm) ** 2 / wl)
    np.testing.assert_allclose(complex(modal_field_lg(c_lg_small, 0.0, 0.0, q0, k)), complex(lg_2d(1, 0, 0.0, 0.0, q0, k)), rtol=1e-12)

    # 3. Beamlets: oblique flat interface Fresnel |E_t| == |t_s| |E_i| (no double-counted A_t)
    w_large = 50.0 * mm
    b_flat = Beamlets.from_gaussian_lattice(w0=w_large, wavelength=wl, n_grid=1, n=1.0)
    th_i = 30.0 * deg
    sys_obl = System(source=b_flat, ambient_n=1.0)
    sys_obl.add(Interface(n1=1.0, n2=1.5), angle=th_i)
    res_obl = sys_obl.build().run()
    cos_i = np.cos(th_i)
    cos_t = np.sqrt(1.0 - (1.0 / 1.5) ** 2 * np.sin(th_i) ** 2)
    t_s_exact = (2.0 * 1.0 * cos_i) / (1.0 * cos_i + 1.5 * cos_t)
    np.testing.assert_allclose(abs(complex(res_obl.final.amplitudes[0])), t_s_exact, rtol=1e-12)

    # 4. _transverse_frame smooth at d = [+/-1, 0, 0] and differentiable under AD
    for sign_x in (1.0, -1.0):
        e1, e2 = _transverse_frame(xp.array([[sign_x, 0.0, 0.0]]))
        np.testing.assert_allclose(np.linalg.norm(np.asarray(e1[0])), 1.0, rtol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(np.asarray(e2[0])), 1.0, rtol=1e-12)
        np.testing.assert_allclose(np.dot(np.asarray(e1[0]), [sign_x, 0.0, 0.0]), 0.0, atol=1e-12)

    def frame_ad(eps):
        d = xp.stack([xp.stack([1.0 - eps * eps, eps, 0.0 * eps])])
        d = d / xp.sqrt(xp.sum(d * d, axis=-1, keepdims=True))
        e1, _ = _transverse_frame(d)
        return xp.sum(e1 * e1)

    assert np.isfinite(float(grad(frame_ad)(0.0)))

    # 5. beamlets_thin_abcd preserves sign(dz) for dz < 0 & beamlets_free_space guards dz=0
    q_inv = xp.array([[[1.0 / q0, 0.0], [0.0, 1.0 / q0]]])
    _, d_back, _, _, _ = beamlets_thin_abcd(
        xp.array([[0.0, 0.0, 0.0]]),
        xp.array([[0.1, 0.0, -np.sqrt(0.99)]]),
        q_inv,
        xp.array([1.0 + 0.0j]),
        xp.array([0.0]),
        xp.eye(4),
    )
    assert float(d_back[0, 2]) < 0.0
    np.testing.assert_allclose(np.asarray(d_back[0]), [0.1, 0.0, -np.sqrt(0.99)], rtol=1e-12)

    o_zero, _, _, _, _ = beamlets_free_space(
        xp.array([[1.0, 2.0, 0.0]]),
        xp.array([[1.0, 0.0, 0.0]]),
        q_inv,
        xp.array([1.0 + 0.0j]),
        xp.array([0.0]),
        10.0 * mm,
        1.0,
    )
    assert np.all(np.isfinite(np.asarray(o_zero)))

    # 6. Beamlets 3D folded mirror (d -> [-1, 0, 0]), Polarizer jones promotion, twisted Q_inv beam_width,
    #    Node wavelength in from_gaussian_lattice, and AD through beamlets_synthesize
    import diffractix as dx

    wl_node = dx.Parameter(value=wl, name="wl_p", variable=False) * 1.0
    b_node = Beamlets.from_gaussian_lattice(w0=0.5 * mm, wavelength=wl_node, n_grid=3)
    fold = Mirror(reflectivity=1.0)
    det_fold = Plane()
    sys_fold = System(source=b_node)
    sys_fold.add(Space(d=10 * mm))
    sys_fold.add(fold, angle=45 * deg)
    sys_fold.add(Polarizer(angle=0.0))
    sys_fold.add(det_fold, d=10 * mm)
    res_fold = sys_fold.build().run()
    assert res_fold.final.jones is not None
    field_fold = np.asarray(res_fold.final.sample_field(0.0, 0.0))
    assert field_fold.shape == (2,) and np.all(np.isfinite(field_fold))

    # Twisted off-diagonal Q_inv uses inv(-Im(Q_inv)) in beam_width / grid_hint
    theta_tw = 0.4
    c_tw, s_tw = np.cos(theta_tw), np.sin(theta_tw)
    R_tw = np.array([[c_tw, -s_tw], [s_tw, c_tw]])
    Q_diag = np.diag([1.0 / (1j * np.pi * (0.4 * mm) ** 2 / wl), 1.0 / (1j * np.pi * (0.8 * mm) ** 2 / wl)])
    Q_tw = R_tw @ Q_diag @ R_tw.T
    b_tw = Beamlets(
        origins=[[0.0, 0.0, 0.0]],
        directions=[[0.0, 0.0, 1.0]],
        Q_inv=[Q_tw],
        amplitudes=[1.0 + 0.0j],
        opl=[0.0],
        wavelength=wl,
        n=1.0,
    ).numeric()
    expected_w = np.sqrt(0.5 * ((0.4 * mm) ** 2 + (0.8 * mm) ** 2))
    np.testing.assert_allclose(float(b_tw.beam_width), expected_w, rtol=1e-12)
    hint_tw = b_tw.grid_hint()
    assert hint_tw.max_freq > 0.0

    # beamlets_synthesize AD w.r.t. x under Autograd & JAX
    def synth_loss(xv):
        u = beamlets_synthesize(
            xv, 0.0,
            xp.array([[0.0, 0.0, 0.0]]),
            xp.array([[0.0, 0.0, 1.0]]),
            q_inv,
            xp.array([1.0 + 0.0j]),
            xp.array([0.0]),
            k, k,
        )
        return xp.real(u * xp.conj(u))

    assert np.isfinite(float(grad(synth_loss)(0.1 * mm)))
