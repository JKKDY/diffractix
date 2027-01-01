"""Tests for ``DiffractionOrder`` across Gaussian, Moment, and Ray families."""

from __future__ import annotations

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import grad, xp
from diffractix.geometry import Frame
from diffractix.graph import Parameter
from diffractix.states.gaussian import GaussianBeam
from diffractix.states.moment import MomentBeam
from diffractix.units import deg, mm, nm, um


def _central_fd(fn, x, eps=1e-7):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        step = eps * max(abs(x[i]), 1e-6)
        dx_vec = np.zeros_like(x)
        dx_vec[i] = step
        g[i] = (float(fn(xp.asarray(x + dx_vec))) - float(fn(xp.asarray(x - dx_vec)))) / (2.0 * step)
    return g


def _size_covariance(beam: GaussianBeam) -> np.ndarray:
    return 0.25 * np.linalg.inv(-(np.pi * float(beam.n) / float(beam.wavelength)) * np.imag(np.asarray(beam.Q_inv)))


# ---------------------------------------------------------------------------
# Construction & validation
# ---------------------------------------------------------------------------


def test_diffraction_order_validation_and_signature():
    g_pos = dx.DiffractionOrder(1.5 * um, 1, True, label="g_pos")
    assert float(g_pos.period.evaluate()) == pytest.approx(1.5 * um)
    assert g_pos.order == 1
    assert g_pos.reflective is True

    g_kw = dx.DiffractionOrder(period=2.0 * um, order=-2, reflective=False, label="g_kw")
    assert float(g_kw.period.evaluate()) == pytest.approx(2.0 * um)
    assert g_kw.order == -2
    assert g_kw.reflective is False

    with pytest.raises(TypeError, match="order must be an integer"):
        dx.DiffractionOrder(1.0 * um, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="order must be an integer"):
        dx.DiffractionOrder(1.0 * um, 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="order must be an integer"):
        dx.DiffractionOrder(1.0 * um, Parameter(1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="reflective must be a bool"):
        dx.DiffractionOrder(1.0 * um, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="reflective must be a bool"):
        dx.DiffractionOrder(1.0 * um, 1, Parameter(0))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Order 0 parity with Plane and flat Mirror
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frame", [
    Frame(z=80 * mm),
    Frame(x=0.5 * mm, z=80 * mm, yaw=20 * deg),
    Frame(x=0.5 * mm, y=-0.3 * mm, z=80 * mm, yaw=20 * deg, pitch=-15 * deg, roll=35 * deg),
], ids=["normal", "yaw", "posed"])
def test_order_zero_reflection_matches_flat_mirror(frame):
    wl = 1064 * nm
    jones = np.array([0.6, 0.8])
    centroid = [0.2 * mm, -0.1 * mm, 1e-3, -1.5e-3]

    # GaussianBeam
    g_src = GaussianBeam.from_waist(w0=(0.4 * mm, 0.7 * mm), wavelength=wl, centroid=centroid, jones=jones)
    s_g = dx.System(source=g_src)
    s_g.add(dx.DiffractionOrder(1.5 * um, order=0, reflective=True), frame=frame)
    s_m = dx.System(source=g_src)
    s_m.add(dx.Mirror(), frame=frame)
    out_g = s_g.build(record="all").run().final
    out_m = s_m.build(record="all").run().final

    np.testing.assert_allclose(np.asarray(out_g.Q_inv), np.asarray(out_m.Q_inv), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out_g.centroid), np.asarray(out_m.centroid), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out_g.frame.position()), np.asarray(out_m.frame.position()), atol=1e-7)
    np.testing.assert_allclose(
        np.asarray(out_g.frame.rotation_matrix(), dtype=float),
        np.asarray(out_m.frame.rotation_matrix(), dtype=float),
        atol=1e-12,
    )
    np.testing.assert_allclose(np.asarray(out_g.jones), np.asarray(out_m.jones), atol=1e-12)
    np.testing.assert_allclose(float(out_g.opl), float(out_m.opl), rtol=1e-12)

    # MomentBeam
    m_src = MomentBeam.from_m2(wx=0.4 * mm, wy=0.7 * mm, M2_x=1.5, M2_y=2.0, wavelength=wl, centroid=centroid)
    sm_g = dx.System(source=m_src)
    sm_g.add(dx.DiffractionOrder(1.5 * um, order=0, reflective=True), frame=frame)
    sm_m = dx.System(source=m_src)
    sm_m.add(dx.Mirror(), frame=frame)
    mom_g = sm_g.build(record="all").run().final
    mom_m = sm_m.build(record="all").run().final
    np.testing.assert_allclose(np.asarray(mom_g.V), np.asarray(mom_m.V), rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(np.asarray(mom_g.centroid), np.asarray(mom_m.centroid), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(mom_g.frame.rotation_matrix(), dtype=float),
        np.asarray(mom_m.frame.rotation_matrix(), dtype=float),
        atol=1e-12,
    )

    # Ray & RayBundle
    r_src = dx.Ray.from_angle(x=0.2 * mm, y=-0.1 * mm, theta=1e-3, phi=-1.5e-3, wavelength=wl, jones=jones)
    sr_g = dx.System(source=r_src)
    sr_g.add(dx.DiffractionOrder(1.5 * um, order=0, reflective=True), frame=frame)
    sr_m = dx.System(source=r_src)
    sr_m.add(dx.Mirror(), frame=frame)
    ray_g = sr_g.build().run().final
    ray_m = sr_m.build().run().final
    np.testing.assert_allclose(np.asarray(ray_g.position), np.asarray(ray_m.position), atol=1e-12)
    np.testing.assert_allclose(np.asarray(ray_g.direction), np.asarray(ray_m.direction), atol=1e-12)
    np.testing.assert_allclose(np.asarray(ray_g.jones), np.asarray(ray_m.jones), atol=1e-12)
    np.testing.assert_allclose(float(ray_g.opl), float(ray_m.opl), rtol=1e-12)

    rb_src = dx.RayBundle.parallel(radius=1 * mm, count=3, wavelength=wl, jones=jones)
    srb_g = dx.System(source=rb_src)
    srb_g.add(dx.DiffractionOrder(1.5 * um, order=0, reflective=True), frame=frame)
    srb_m = dx.System(source=rb_src)
    srb_m.add(dx.Mirror(), frame=frame)
    rb_g = srb_g.build().run().final
    rb_m = srb_m.build().run().final
    np.testing.assert_allclose(np.asarray(rb_g.X), np.asarray(rb_m.X), atol=1e-12)
    np.testing.assert_allclose(np.asarray(rb_g.d), np.asarray(rb_m.d), atol=1e-12)
    np.testing.assert_allclose(np.asarray(rb_g.jones), np.asarray(rb_m.jones), atol=1e-12)


@pytest.mark.parametrize("frame", [
    Frame(z=80 * mm),
    Frame(x=0.5 * mm, z=80 * mm, yaw=20 * deg),
], ids=["normal", "yaw"])
def test_order_zero_transmission_matches_plane(frame):
    wl = 1064 * nm
    jones = np.array([0.6, 0.8])
    centroid = [0.2 * mm, -0.1 * mm, 1e-3, -1.5e-3]

    # GaussianBeam (with upright/yaw-only plane: R_out == R_in for both)
    g_src = GaussianBeam.from_waist(w0=(0.4 * mm, 0.7 * mm), wavelength=wl, centroid=centroid, jones=jones)
    s_g = dx.System(source=g_src)
    s_g.add(dx.DiffractionOrder(1.5 * um, order=0, reflective=False), frame=frame)
    s_p = dx.System(source=g_src)
    s_p.add(dx.Plane(), frame=frame)
    out_g = s_g.build(record="all").run().final
    out_p = s_p.build(record="all").run().final

    np.testing.assert_allclose(np.asarray(out_g.Q_inv), np.asarray(out_p.Q_inv), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(out_g.frame.rotation_matrix(), dtype=float),
        np.eye(3),
        atol=1e-12,
    )
    np.testing.assert_allclose(np.asarray(out_g.jones), jones, atol=1e-12)
    if float(frame.yaw.evaluate()) == 0.0:
        np.testing.assert_allclose(np.asarray(out_g.centroid), np.asarray(out_p.centroid), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(out_g.opl), float(out_p.opl), rtol=1e-12)

    # MomentBeam
    m_src = MomentBeam.from_m2(wx=0.4 * mm, wy=0.7 * mm, M2_x=1.0, M2_y=1.0, wavelength=wl, centroid=centroid)
    sm_g = dx.System(source=m_src)
    sm_g.add(dx.DiffractionOrder(1.5 * um, order=0, reflective=False), frame=frame)
    mom_g = sm_g.build(record="all").run().final
    np.testing.assert_allclose(np.asarray(mom_g.V)[:2, :2], _size_covariance(out_g), rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(
        np.asarray(mom_g.frame.rotation_matrix(), dtype=float),
        np.eye(3),
        atol=1e-12,
    )

    # Ray & RayBundle (at normal Plane)
    if float(frame.yaw.evaluate()) == 0.0:
        r_src = dx.Ray.from_angle(x=0.2 * mm, y=-0.1 * mm, theta=1e-3, phi=-1.5e-3, wavelength=wl, jones=jones)
        sr_g = dx.System(source=r_src)
        sr_g.add(dx.DiffractionOrder(1.5 * um, order=0, reflective=False), frame=frame)
        sr_p = dx.System(source=r_src)
        sr_p.add(dx.Plane(), frame=frame)
        ray_g = sr_g.build().run().final
        ray_p = sr_p.build().run().final
        np.testing.assert_allclose(np.asarray(ray_g.direction), np.asarray(ray_p.direction), atol=1e-12)
        np.testing.assert_allclose(np.asarray(ray_g.jones), np.asarray(ray_p.jones), atol=1e-12)


# ---------------------------------------------------------------------------
# Beam width ratio cos(b)/cos(a), Littrow, conical slant, from behind, ray parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", [
    # (period, order, reflective, frame)
    (2.0 * um, 1, False, Frame(z=50 * mm, yaw=15 * deg)),
    (2.0 * um, -1, True, Frame(z=50 * mm, yaw=20 * deg)),
    # Littrow configuration: sin(theta_i) = -m*lambda / (2*period) -> theta_i = asin(1064nm / (2 * 2um))
    (2.0 * um, -1, True, Frame(z=50 * mm, yaw=-np.arcsin(1064 * nm / (2.0 * 2.0 * um)))),
    # Out-of-plane conical diffraction (pitch != 0 and roll != 0)
    (2.2 * um, 1, False, Frame(x=0.4 * mm, y=-0.2 * mm, z=60 * mm, yaw=18 * deg, pitch=22 * deg, roll=12 * deg)),
    (2.2 * um, 1, True, Frame(x=0.4 * mm, y=-0.2 * mm, z=60 * mm, yaw=18 * deg, pitch=-20 * deg, roll=15 * deg)),
    # Light arriving from behind (sz_in < 0)
    (2.0 * um, 1, False, Frame(z=50 * mm, yaw=165 * deg)),
    (2.0 * um, -1, True, Frame(z=50 * mm, yaw=160 * deg)),
    (2.2 * um, 1, True, Frame(z=50 * mm, yaw=165 * deg, pitch=15 * deg, roll=-10 * deg)),
], ids=[
    "inplane_trans",
    "inplane_refl",
    "littrow",
    "conical_trans",
    "conical_refl",
    "behind_trans",
    "behind_refl",
    "behind_conical_refl",
])
@pytest.mark.parametrize("record", ["all", "final"])
def test_beam_width_ratio_conical_and_ray_parity(case, record):
    period, order, reflective, frame = case
    wl = 1064 * nm
    wx0, wy0 = 0.5 * mm, 0.8 * mm
    x0, y0 = 0.25 * mm, -0.15 * mm
    jones = np.array([0.6, 0.8])

    g_src = GaussianBeam.from_waist(w0=(wx0, wy0), wavelength=wl, centroid=[x0, y0, 0.0, 0.0], jones=jones)
    m_src = MomentBeam.from_m2(wx=wx0, wy=wy0, M2_x=1.0, M2_y=1.0, wavelength=wl, centroid=[x0, y0, 0.0, 0.0])
    m_src_m2 = MomentBeam.from_m2(wx=wx0, wy=wy0, M2_x=1.6, M2_y=2.3, wavelength=wl, centroid=[x0, y0, 0.0, 0.0])
    r_src = dx.Ray(x=x0, y=y0, wavelength=wl, jones=jones)

    grating = dx.DiffractionOrder(period=period, order=order, reflective=reflective)

    def run_with(source, with_det: bool = False):
        sys = dx.System(source=source)
        sys.add(grating, frame=frame)
        if with_det:
            sys.add(dx.Plane(label="det"), d=60 * mm)
        return sys.build(record=record).run()

    res_g = run_with(g_src)
    res_m = run_with(m_src)
    res_m2 = run_with(m_src_m2)
    res_r = run_with(r_src)

    g_out = res_g.final
    m_out = res_m.final
    m2_out = res_m2.final
    r_out = res_r.final

    # 1. Exact beam width ratio immediately after grating:
    #    w_x_out / w_x_in == |sz_out| / |sz_in| = cos(b) / cos(a) for in-plane (pitch=0, roll=0),
    #    and generalized area ratio det(A) = |sz_out| / |sz_in| in 3D conical diffraction.
    R_g = np.asarray(frame.numeric().rotation_matrix(), dtype=float)
    s_in = R_g.T @ np.array([0.0, 0.0, 1.0])
    sx_out = s_in[0] + order * wl / period
    sy_out = s_in[1]
    cos_a = abs(s_in[2])
    cos_b = np.sqrt(1.0 - sx_out * sx_out - sy_out * sy_out)

    # Check Gaussian & Moment covariance parity in all 3D cases
    np.testing.assert_allclose(np.asarray(m_out.V)[:2, :2], _size_covariance(g_out), rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(np.asarray(m_out.centroid), np.real(np.asarray(g_out.centroid)), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(m_out.frame.rotation_matrix(), dtype=float),
        np.asarray(g_out.frame.rotation_matrix(), dtype=float),
        atol=1e-12,
    )

    if record == "all":
        # Reference at the exact same tilted grating plane (order=0, reflective=False)
        # accounts for the small drift to the tilted plane when centroid != 0.
        g_ref_el = dx.DiffractionOrder(period=period, order=0, reflective=False)
        s_g0 = dx.System(source=g_src)
        s_g0.add(g_ref_el, frame=frame)
        g_before = s_g0.build(record="all").run().final

        s_m0 = dx.System(source=m_src_m2)
        s_m0.add(g_ref_el, frame=frame)
        m_before = s_m0.build(record="all").run().final

        # Cross-sectional area scaling across the grating: det(cov_after) / det(cov_before) == (cos(b) / cos(a))^2
        cov_before = _size_covariance(g_before)
        cov_after = _size_covariance(g_out)
        area_ratio = np.sqrt(np.linalg.det(cov_after) / np.linalg.det(cov_before))
        np.testing.assert_allclose(area_ratio, cos_b / cos_a, rtol=1e-11)

        # For in-plane cases (pitch=0, roll=0), wx scales by cos(b)/cos(a) and wy stays unchanged.
        if float(frame.pitch.evaluate()) == 0.0 and float(frame.roll.evaluate()) == 0.0:
            np.testing.assert_allclose(float(g_out.wx) / float(g_before.wx), cos_b / cos_a, rtol=1e-11)
            np.testing.assert_allclose(float(g_out.wy) / float(g_before.wy), 1.0, rtol=1e-11)
            np.testing.assert_allclose(
                float(m2_out.wx) / float(m_before.wx),
                cos_b / cos_a,
                rtol=1e-11,
            )
            np.testing.assert_allclose(
                float(m2_out.wy) / float(m_before.wy),
                1.0,
                rtol=1e-11,
            )
    else:
        # Fused record="final" matches record="all" identically
        res_g_all = dx.System(source=g_src)
        res_g_all.add(grating, frame=frame)
        g_all = res_g_all.build(record="all").run().final
        np.testing.assert_allclose(np.asarray(g_out.Q_inv), np.asarray(g_all.Q_inv), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(g_out.centroid), np.asarray(g_all.centroid), atol=1e-12)

    # 2. Power and symplectic M^2 invariant conservation
    np.testing.assert_allclose(float(g_out.power), float(res_g.source.power), rtol=1e-11)
    inv_phys, inv_red = m2_out.invariants()
    expected_inv = ((wl / (4.0 * np.pi)) ** 4) * ((1.6 * 2.3) ** 2)
    np.testing.assert_allclose(float(inv_phys), expected_inv, rtol=1e-10)
    np.testing.assert_allclose(float(inv_red), expected_inv, rtol=1e-10)

    # 3. Ray parity: world-space direction & Jones vector match GaussianBeam
    R_g_out = np.asarray(g_out.frame.rotation_matrix(), dtype=float)
    g_dir_local = np.array([float(np.real(g_out.centroid[2])), float(np.real(g_out.centroid[3])), 1.0])
    g_dir_world = R_g_out @ g_dir_local
    g_dir_world = g_dir_world / np.linalg.norm(g_dir_world)

    R_r_out = np.asarray(r_out.frame.rotation_matrix(), dtype=float)
    r_dir_world = R_r_out @ np.asarray(r_out.direction, dtype=float)
    np.testing.assert_allclose(g_dir_world, r_dir_world, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(g_out.jones), np.asarray(r_out.jones), atol=1e-12)
    np.testing.assert_allclose(float(g_out.opl), float(r_out.opl), rtol=1e-12)

    # Littrow check: retro-reflection sends ray back along -z_world!
    if "littrow" in str(case):
        np.testing.assert_allclose(r_dir_world, [0.0, 0.0, -1.0], atol=1e-12)

    # 4. Downstream Plane placed with d=60*mm sits right on the nominal diffracted axis!
    det_g = run_with(g_src, with_det=True).final
    det_r = run_with(r_src, with_det=True).final
    R_det_g = np.asarray(det_g.frame.rotation_matrix(), dtype=float)
    R_det_r = np.asarray(det_r.frame.rotation_matrix(), dtype=float)
    np.testing.assert_allclose(R_det_g[:, 2], r_dir_world, atol=1e-12)
    np.testing.assert_allclose(R_det_r[:, 2], r_dir_world, atol=1e-12)
    np.testing.assert_allclose(np.asarray(det_g.centroid[2:]), 0.0, atol=1e-12)
    # Central ray with x0, y0 offset keeps transverse offset projected to detector; on-axis hits 0:
    np.testing.assert_allclose(np.asarray(det_g.centroid[:2]), [float(det_r.x), float(det_r.y)], atol=1e-12)


# ---------------------------------------------------------------------------
# Dynamic period & grating angle + AD gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reflective", [False, True], ids=["trans", "refl"])
def test_dynamic_period_and_angle_matches_fresh_build_and_ad(reflective):
    wl = 1064 * nm
    p0, a0 = 2.0 * um, 12.0 * deg
    p_new, a_new = 1.6 * um, 25.0 * deg

    def build_sim(p_val, a_val, source, make_var=False):
        p = Parameter(p_val, name="period")
        ang = Parameter(a_val, name="angle")
        if make_var:
            p.variable(bounds=(0.5 * um, 10.0 * um))
            ang.variable(bounds=(-60 * deg, 60 * deg))
        grating = dx.DiffractionOrder(period=p, order=1, reflective=reflective)
        sys = dx.System(source=source)
        sys.add(grating, z=60 * mm, angle=ang)
        return sys.build(record="all"), (p, ang)

    g_src = GaussianBeam.from_waist(w0=(0.5 * mm, 0.8 * mm), wavelength=wl, jones=[0.6, 0.8])
    m_src = MomentBeam.from_m2(wx=0.5 * mm, wy=0.8 * mm, M2_x=1.5, M2_y=2.0, wavelength=wl)
    r_src = dx.Ray(x=0.1 * mm, y=-0.05 * mm, wavelength=wl, jones=[0.6, 0.8])
    rb_src = dx.RayBundle.parallel(radius=1 * mm, count=3, wavelength=wl, jones=[0.6, 0.8])

    # 1. Reused simulation with changed (period, angle) equals fresh build at (p_new, a_new)
    for src in (g_src, m_src, r_src, rb_src):
        sim_reused, (p_par, a_par) = build_sim(p0, a0, src, make_var=True)
        iv = sim_reused.initial_values
        iv[p_par] = p_new
        iv[a_par] = a_new
        res_reused = sim_reused.run(iv).final

        sim_fresh, _ = build_sim(p_new, a_new, src, make_var=False)
        res_fresh = sim_fresh.run().final

        np.testing.assert_allclose(
            np.asarray(res_reused.frame.position()),
            np.asarray(res_fresh.frame.position()),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(res_reused.frame.rotation_matrix(), dtype=float),
            np.asarray(res_fresh.frame.rotation_matrix(), dtype=float),
            atol=1e-12,
        )
        if isinstance(src, GaussianBeam):
            np.testing.assert_allclose(np.asarray(res_reused.Q_inv), np.asarray(res_fresh.Q_inv), rtol=1e-12)
            np.testing.assert_allclose(np.asarray(res_reused.centroid), np.asarray(res_fresh.centroid), atol=1e-12)
            np.testing.assert_allclose(np.asarray(res_reused.jones), np.asarray(res_fresh.jones), atol=1e-12)
        elif isinstance(src, MomentBeam):
            np.testing.assert_allclose(np.asarray(res_reused.V), np.asarray(res_fresh.V), rtol=1e-12)
            np.testing.assert_allclose(np.asarray(res_reused.centroid), np.asarray(res_fresh.centroid), atol=1e-12)
        elif isinstance(src, dx.Ray):
            np.testing.assert_allclose(np.asarray(res_reused.position), np.asarray(res_fresh.position), atol=1e-12)
            np.testing.assert_allclose(np.asarray(res_reused.direction), np.asarray(res_fresh.direction), atol=1e-12)
            np.testing.assert_allclose(np.asarray(res_reused.jones), np.asarray(res_fresh.jones), atol=1e-12)
        else:
            np.testing.assert_allclose(np.asarray(res_reused.X), np.asarray(res_fresh.X), atol=1e-12)
            np.testing.assert_allclose(np.asarray(res_reused.d), np.asarray(res_fresh.d), atol=1e-12)
            np.testing.assert_allclose(np.asarray(res_reused.jones), np.asarray(res_fresh.jones), atol=1e-12)

    # 2. AD gradients w.r.t. period and grating angle (Gaussian, Moment, Ray)
    for src in (g_src, m_src, r_src):
        sim, _ = build_sim(p0, a0, src, make_var=True)
        theta0 = xp.asarray(sim._initial_values)

        def observable(theta):
            out = sim.run(theta).final
            R = out.frame.rotation_matrix()
            if isinstance(src, (GaussianBeam, MomentBeam)):
                return out.wx * 1e3 + R[0, 2]
            return R[0, 2] + out.direction[0]

        g_ad = np.asarray(grad(observable)(theta0), dtype=float)
        g_fd = _central_fd(observable, sim._initial_values)
        assert np.all(np.isfinite(g_ad))
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-8)

    # 3. AD gradient w.r.t. period through a fixed downstream detector plane
    p_var = Parameter(2.0 * um, name="period").variable(bounds=(1.2 * um, 5.0 * um))
    sys_det = dx.System(source=g_src)
    sys_det.add(dx.DiffractionOrder(period=p_var, order=1, reflective=reflective), z=60 * mm, angle=10 * deg)
    sys_det.add(dx.Plane(label="lab_det"), frame=Frame(x=20 * mm, z=110 * mm if not reflective else 10 * mm))
    sim_det = sys_det.build(record="final")
    theta_det = xp.asarray(sim_det._initial_values)

    def det_loss(theta):
        out = sim_det.run(theta).final
        return xp.real(out.centroid[0]) * 1e3 + out.wx * 1e3

    g_det_ad = np.asarray(grad(det_loss)(theta_det), dtype=float)
    g_det_fd = _central_fd(det_loss, sim_det._initial_values)
    assert np.all(np.isfinite(g_det_ad))
    np.testing.assert_allclose(g_det_ad, g_det_fd, rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------------
# Non-propagating (evanescent) order handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reflective", [False, True], ids=["trans", "refl"])
def test_evanescent_order_behavior(reflective):
    wl = 1064 * nm
    evanescent_period = 0.4 * um  # lambda / period = 2.66 > 1 => evanescent

    # GaussianBeam & MomentBeam raise ValueError on concrete runs
    g_src = GaussianBeam.from_waist(w0=0.5 * mm, wavelength=wl)
    m_src = MomentBeam.from_m2(wx=0.5 * mm, M2_x=1.5, wavelength=wl)
    for src in (g_src, m_src):
        sys = dx.System(dx.DiffractionOrder(evanescent_period, order=1, reflective=reflective), source=src)
        sim = sys.build()
        with pytest.raises(ValueError, match="does not propagate"):
            sim.run()

    # Single Ray marks valid == False and power == 0
    r_src = dx.Ray(wavelength=wl, jones=[1.0, 0.0])
    sys_r = dx.System(dx.DiffractionOrder(evanescent_period, order=1, reflective=reflective), source=r_src)
    out_r = sys_r.build().run().final
    assert bool(out_r.valid) is False
    assert float(out_r.power) == 0.0

    # RayBundle: angled rays where one side propagates and the other is evanescent
    # Near-threshold period: 0.9 * um -> lambda/period = 1.182; ray tilted at -30 deg has sx_in = -0.5 -> sx_out = 0.682 (valid),
    # while ray at +0 deg has sx_out = 1.182 (evanescent)
    p_edge = 0.9 * um
    X = np.zeros((2, 3), dtype=float)
    d = np.array([
        [-0.5, 0.0, np.sqrt(1.0 - 0.25)],  # propagates!
        [0.0, 0.0, 1.0],                   # evanescent!
    ], dtype=float)
    rb = dx.RayBundle(X=X, d=d, wavelength=wl, jones=[0.6, 0.8])
    sys_rb = dx.System(dx.DiffractionOrder(p_edge, order=1, reflective=reflective), source=rb)
    out_rb = sys_rb.build().run().final
    valid_arr = np.asarray(out_rb.valid)
    assert bool(valid_arr[0]) is True
    assert bool(valid_arr[1]) is False
    assert float(out_rb.power[0]) == pytest.approx(1.0)
    assert float(out_rb.power[1]) == 0.0
    assert np.all(np.isfinite(np.asarray(out_rb.d)))
    assert np.all(np.isfinite(np.asarray(out_rb.jones)))

    # AD gradient through RayBundle with evanescent masking has zero NaNs
    p_var = Parameter(p_edge, name="period").variable(bounds=(0.5 * um, 5.0 * um))
    sys_rb_ad = dx.System(dx.DiffractionOrder(p_var, order=1, reflective=reflective), source=rb)
    sim_rb_ad = sys_rb_ad.build()
    g_rb = np.asarray(
        grad(lambda th: sim_rb_ad.run(th).final.total_power)(xp.asarray(sim_rb_ad._initial_values)),
        dtype=float,
    )
    assert np.all(np.isfinite(g_rb))
