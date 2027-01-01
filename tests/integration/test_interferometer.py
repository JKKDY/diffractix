"""Tests for Segment, BeamSplitter, multi-source coherence modes, 3D layout closure, and interferometers."""

from __future__ import annotations

import numpy as np
import pytest

import diffractix as dx
from diffractix.geometry import Frame
from diffractix.graph import Parameter
from diffractix.states import Field, GaussianBeam, PlaneWave
from diffractix.units import deg, mm, nm


def _build_mach_zehnder(source, *, delta_phase=0.0):
    """Build a physically closed 2D/3D Mach-Zehnder interferometer.

    Geometry (x-z plane):
      Laser at (0, 0, 0) along +z
      BS1 at (0, 0, 40 mm), yaw=+45 deg:
        - transmitted (+z): M1 at (0, 0, 120 mm), yaw=+45 deg -> reflects to -x
        - reflected   (-x): M2 at (-80 mm, 0, 40 mm), yaw=-45 deg -> reflects to +z
      BS2 auto-placed at 3D intersection (-80 mm, 0, 120 mm):
        - transmitted (-x): det_t at (-120 mm, 0, 120 mm)
        - reflected   (+z): det_r at (-80 mm, 0, 160 mm)
    """
    bs1 = dx.BeamSplitter(R=0.5, label="BS1")
    bs2 = dx.BeamSplitter(R=0.5, label="BS2")
    m1 = dx.Mirror(label="M1")
    m2 = dx.Mirror(label="M2")
    shifter = dx.Filter(transmission=1.0, phase=delta_phase, label="PhaseShifter")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    arm1 = dx.Segment(label="arm1")
    arm1.add(m1, d=80 * mm, angle=45 * deg)

    arm2 = dx.Segment(label="arm2")
    arm2.add(m2, d=80 * mm, angle=-45 * deg)
    arm2.add(shifter, d=20 * mm)

    sys = dx.System()
    laser = sys.add_source(source, label="laser")
    sys.connect(laser, bs1.in_a, d=40 * mm)
    sys.connect(bs1.transmitted, arm1)
    sys.connect(bs1.reflected, arm2)
    sys.connect(arm1, bs2.in_a)
    sys.connect(arm2, bs2.in_b)
    sys.connect(bs2.transmitted, det_t, d=40 * mm)
    sys.connect(bs2.reflected, det_r, d=40 * mm)
    return sys, bs1, bs2, m1, m2, det_t, det_r


def test_mach_zehnder_gaussian_3d_poses_energy_conservation_and_solver():
    """Mach-Zehnder with GaussianBeam: exact 3D poses, dark/bright fringes, energy conservation, and Solver locking."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)

    # 1. Zero phase difference: symmetric 50/50 BS -> det_t is dark (0%), det_r is bright (100%)
    sys0, bs1, bs2, m1, m2, det_t, det_r = _build_mach_zehnder(beam, delta_phase=0.0)
    res0 = sys0.build(record="all").run()

    # Check exact physical 3D poses of every element!
    np.testing.assert_allclose(res0[bs1].frame.position(), [0.0, 0.0, 40 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[m1].frame.position(), [0.0, 0.0, 120 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[m2].frame.position(), [-80 * mm, 0.0, 40 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[bs2].frame.position(), [-80 * mm, 0.0, 120 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[det_t].frame.position(), [-120 * mm, 0.0, 120 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[det_r].frame.position(), [-80 * mm, 0.0, 160 * mm], atol=1e-12)

    p_in = float(res0.source.power)
    p_t0 = float(res0[det_t].after.power)
    p_r0 = float(res0[det_r].after.power)
    np.testing.assert_allclose(p_t0 + p_r0, p_in, rtol=1e-12)
    np.testing.assert_allclose(p_t0, 0.0, atol=1e-12)
    np.testing.assert_allclose(p_r0, p_in, rtol=1e-12)

    # 2. Pi phase shift: det_t becomes bright (100%), det_r becomes dark (0%)
    sys_pi, _, _, _, _, det_t_pi, det_r_pi = _build_mach_zehnder(beam, delta_phase=np.pi)
    res_pi = sys_pi.build(record="all").run()
    np.testing.assert_allclose(float(res_pi[det_t_pi].after.power), p_in, rtol=1e-12)
    np.testing.assert_allclose(float(res_pi[det_r_pi].after.power), 0.0, atol=1e-12)

    # 3. Inverse design: optimize phase shifter to balance 50/50 split (phi = pi/2)
    phi = Parameter(0.4, name="phi").variable(bounds=(0.0, np.pi))
    sys_opt, _, _, _, _, det_t_opt, det_r_opt = _build_mach_zehnder(beam, delta_phase=phi)
    sim_opt = sys_opt.build(record=[det_t_opt, det_r_opt])
    sol = (
        dx.Solver(sim_opt)
        .target(value=sim_opt.symbolic[det_t_opt].after.power, target=0.5 * p_in, scale=0.05 * p_in)
        .solve(optimizer="scipy")
    )
    assert sol.success
    res_opt = sol.run()
    np.testing.assert_allclose(float(sol.value(phi)), np.pi / 2, rtol=1e-4)
    np.testing.assert_allclose(float(res_opt[det_t_opt].after.power), 0.5 * p_in, rtol=1e-5)
    np.testing.assert_allclose(float(res_opt[det_r_opt].after.power), 0.5 * p_in, rtol=1e-5)


def test_mach_zehnder_field_wave_optics_interference():
    """Mach-Zehnder with 2D Field: coherent interference and energy conservation."""
    wl = 1064 * nm
    field = Field(GaussianBeam.from_waist(w0=0.8 * mm, wavelength=wl), width=6 * mm, samples=32)

    sys0, _, _, _, _, det_t0, det_r0 = _build_mach_zehnder(field, delta_phase=0.0)
    res0 = sys0.build(record=[det_t0, det_r0]).run()
    p_in = float(res0.source.power)
    np.testing.assert_allclose(float(res0[det_t0].after.power), 0.0, atol=1e-10 * p_in)
    np.testing.assert_allclose(float(res0[det_r0].after.power), p_in, rtol=1e-6)

    sys_q, _, _, _, _, det_tq, det_rq = _build_mach_zehnder(field, delta_phase=np.pi / 2)
    res_q = sys_q.build(record=[det_tq, det_rq]).run()
    pt = float(res_q[det_tq].after.power)
    pr = float(res_q[det_rq].after.power)
    np.testing.assert_allclose(pt, 0.5 * p_in, rtol=1e-4)
    np.testing.assert_allclose(pr, 0.5 * p_in, rtol=1e-4)
    np.testing.assert_allclose(pt + pr, p_in, rtol=1e-4)


def test_michelson_interferometer_return_pass_and_3d_closure():
    """Michelson interferometer using bs.reverse() pinned to the exact same 3D Frame."""
    wl = 1064 * nm
    pw = PlaneWave(kx=0.0, ky=0.0, wavelength=wl)
    delta_L = Parameter(0.0, name="delta_L").variable(bounds=(-1e-6, 1e-6))

    bs = dx.BeamSplitter(R=0.5, label="BS")
    bs_ret = bs.reverse()
    m1 = dx.Mirror(label="M1")
    m2 = dx.Mirror(label="M2")
    det = dx.Plane(label="det")

    arm1 = dx.Segment(label="arm1")
    arm1.add(m1, d=80 * mm, angle=0.0)
    arm1.add(dx.Space(d=80 * mm))

    arm2 = dx.Segment(label="arm2")
    arm2.add(m2, d=80 * mm + delta_L, angle=0.0)
    arm2.add(dx.Space(d=80 * mm + delta_L))

    sys = dx.System()
    laser = sys.add_source(pw)
    sys.connect(laser, bs.in_a, d=40 * mm)
    sys.connect(bs.transmitted, arm1)
    sys.connect(bs.reflected, arm2)
    sys.connect(arm1, bs_ret.in_a)
    sys.connect(arm2, bs_ret.in_b)
    sys.connect(bs_ret.reflected, det, d=40 * mm)

    sim = sys.build(record="all")

    # At delta_L = 0: BS and BS_return share exact 3D position (0, 0, 40 mm); det at (+40 mm, 0, 40 mm)
    res0 = sim.run()
    np.testing.assert_allclose(res0[bs].frame.position(), [0.0, 0.0, 40 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[bs_ret].frame.position(), [0.0, 0.0, 40 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[m1].frame.position(), [0.0, 0.0, 120 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[m2].frame.position(), [-80 * mm, 0.0, 40 * mm], atol=1e-12)
    np.testing.assert_allclose(res0[det].frame.position(), [40 * mm, 0.0, 40 * mm], atol=1e-12)

    i_in = float(res0.source.irradiance)
    np.testing.assert_allclose(float(res0[det].after.irradiance), i_in, rtol=1e-12)

    # Round-trip mirror displacement delta_L = lambda / 4 -> 2 * delta_L = lambda / 2 -> dark fringe!
    res_dark = sim.run(np.array([wl / 4.0]))
    np.testing.assert_allclose(float(res_dark[det].after.irradiance), 0.0, atol=1e-12 * i_in)


def test_dual_source_coherent_vs_incoherent_coherence_modes():
    """Two independent sources stack as K=2 incoherent modes; shared coherence_id interferes coherently."""
    wl = 1064 * nm
    f_a = Frame.identity()
    f_b = Frame(x=40 * mm, y=0.0, z=40 * mm, yaw=-np.pi / 2)

    b1 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    b2 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)

    # 1. Incoherent (default distinct coherence_ids): stacks into K=2 Field coherence modes, 50/50 split!
    bs_inc = dx.BeamSplitter(R=0.5, label="BS_inc")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")
    sys_inc = dx.System()
    s1 = sys_inc.add_source(b1, frame=f_a, label="src1")
    s2 = sys_inc.add_source(b2, frame=f_b, label="src2")
    sys_inc.connect(s1, bs_inc.in_a)
    sys_inc.connect(s2, bs_inc.in_b)
    sys_inc.connect(bs_inc.transmitted, det_t, d=20 * mm)
    sys_inc.connect(bs_inc.reflected, det_r, d=20 * mm)

    res_inc = sys_inc.build(escalate=True, record=[det_t, det_r]).run()
    out_t = res_inc[det_t].after
    out_r = res_inc[det_r].after
    assert isinstance(out_t, Field)
    assert out_t.psi.shape[0] == 2
    assert len(out_t.coherence_ids) == 2
    np.testing.assert_allclose(float(out_t.power), float(out_r.power), rtol=1e-6)

    # 2. Coherent (shared coherence_id="laser"): interferes with 100%/0% contrast when phase-shifted by pi/2!
    bs_coh = dx.BeamSplitter(R=0.5, label="BS_coh")
    det_ct = dx.Plane(label="det_ct")
    det_cr = dx.Plane(label="det_cr")
    b2_shifted = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl, amplitude=1j)
    sys_coh = dx.System()
    c1 = sys_coh.add_source(b1, frame=f_a, coherence_id="laser")
    c2 = sys_coh.add_source(b2_shifted, frame=f_b, coherence_id="laser")
    sys_coh.connect(c1, bs_coh.in_a)
    sys_coh.connect(c2, bs_coh.in_b)
    sys_coh.connect(bs_coh.transmitted, det_ct, d=20 * mm)
    sys_coh.connect(bs_coh.reflected, det_cr, d=20 * mm)

    res_coh = sys_coh.build(record=[det_ct, det_cr]).run()
    p_single = float(res_coh.source.power)
    # With b2 = i*b1 and S = (1/sqrt(2))[[1, i], [i, 1]]:
    # out_t = (1 + i*i)/sqrt(2) = 0 (dark), out_r = (i + i)/sqrt(2) = i*sqrt(2) -> power = 2 * p_single!
    np.testing.assert_allclose(float(res_coh[det_ct].after.power), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(res_coh[det_cr].after.power), 2.0 * p_single, rtol=1e-12)


def test_linear_segment_add_and_impossible_3d_layout_validation():
    """System.add(segment) works linearly, and physically impossible 3D skew/cyclic graphs raise SystemValidationError."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)

    # 1. Linear System.add(segment) matches direct System.add(...)
    seg = dx.Segment(label="relay")
    seg.add(dx.ThinLens(f=50 * mm), d=50 * mm)
    seg.add(dx.Space(d=50 * mm))
    sys_lin = dx.System(source=beam)
    sys_lin.add(seg)
    res_lin = sys_lin.build().run()

    sys_direct = dx.System(source=beam)
    sys_direct.add(dx.ThinLens(f=50 * mm), d=50 * mm)
    sys_direct.add(dx.Space(d=50 * mm))
    res_direct = sys_direct.build().run()
    np.testing.assert_allclose(float(res_lin.final.w), float(res_direct.final.w), rtol=1e-12)

    # 2. Physically impossible skew 3D combiner axes (y-offset = 10 mm -> rays never meet in 3D)
    bs_bad = dx.BeamSplitter(R=0.5, label="BS_skew")
    sys_skew = dx.System()
    s1 = sys_skew.add_source(beam, frame=Frame.identity())
    s2 = sys_skew.add_source(beam, frame=Frame(x=40 * mm, y=10 * mm, z=40 * mm, yaw=-np.pi / 2))
    sys_skew.connect(s1, bs_bad.in_a)
    sys_skew.connect(s2, bs_bad.in_b)
    with pytest.raises(dx.SystemValidationError, match="skew"):
        sys_skew.build()

    # 3. Cycle without bs.reverse() raises SystemValidationError
    bs_cyc = dx.BeamSplitter(R=0.5, label="BS_cyc")
    arm = dx.Segment(dx.Space(d=10 * mm))
    sys_cyc = dx.System()
    s = sys_cyc.add_source(beam)
    sys_cyc.connect(s, bs_cyc.in_a, d=10 * mm)
    sys_cyc.connect(bs_cyc.transmitted, arm)
    sys_cyc.connect(arm, bs_cyc.in_b)
    with pytest.raises(dx.SystemValidationError, match="cycle"):
        sys_cyc.build()


def _splitter_port(source, port):
    """``source`` at a 45 degree splitter, or at the element that the port stands for."""
    system = dx.System()
    laser = system.add_source(source)
    detector = dx.Plane()
    if port in ("transmitted", "reflected"):
        splitter = dx.BeamSplitter()
        system.connect(laser, splitter.in_a, d=40 * mm)
        system.connect(getattr(splitter, port), detector, d=60 * mm)
    else:
        element = dx.Mirror() if port == "mirror" else dx.Plane()
        system.connect(laser, element, d=40 * mm, angle=45 * deg if port == "mirror" else None)
        system.connect(element, detector, d=60 * mm)
    return system.build(record="all").run()[detector].after


@pytest.mark.parametrize("port, element", [("transmitted", "plane"), ("reflected", "mirror")])
def test_splitter_ports_take_the_beam_like_a_plane_and_a_mirror(port, element):
    """A decentred, tilted beam leaves each port as it leaves a plane or a flat mirror."""
    jones = np.array([0.6, 0.8])
    beam = GaussianBeam.from_waist(
        w0=(0.4 * mm, 0.9 * mm), wavelength=1064 * nm, centroid=[1 * mm, 2 * mm, 5e-3, 2e-3], jones=jones
    )
    ray = dx.Ray.from_angle(x=1 * mm, y=2 * mm, theta=5e-3, phi=2e-3, wavelength=1064 * nm, jones=jones)

    out, expected = _splitter_port(beam, port), _splitter_port(beam, element)
    np.testing.assert_allclose(out.centroid, expected.centroid, atol=1e-12)
    np.testing.assert_allclose(out.Q_inv, expected.Q_inv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out.jones, expected.jones, atol=1e-12)
    np.testing.assert_allclose(out.opl, expected.opl, rtol=1e-12)

    traced, expected = _splitter_port(ray, port), _splitter_port(ray, element)
    for name in ("x", "y", "dx", "dy", "dz", "opl"):
        np.testing.assert_allclose(getattr(traced, name), getattr(expected, name), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(traced.jones, expected.jones, atol=1e-12)


def test_mach_zehnder_keeps_interfering_with_a_decentred_beam():
    """Both arms mirror the beam the same number of times, modulo two, at each output."""
    x0, y0 = 0.3 * mm, -0.2 * mm
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=1064 * nm, centroid=[x0, y0, 0.0, 0.0])
    system, _, _, _, _, det_t, det_r = _build_mach_zehnder(beam)
    result = system.build(record="all").run()

    np.testing.assert_allclose(result[det_r].after.power, result.source.power, rtol=1e-9)
    np.testing.assert_allclose(result[det_t].after.power, 0.0, atol=1e-12)
    np.testing.assert_allclose(result[det_r].after.centroid[:2], [x0, y0], atol=1e-12)
    np.testing.assert_allclose(result[det_t].after.centroid[:2], [-x0, y0], atol=1e-12)
