"""Tests for Slice 2A: ``kernels/abcd.py``, ``GaussianBeam``, and ``GaussianFamily``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import grad, xp
from diffractix.elements.abcd import ABCD
from diffractix.geometry import Asphere, Conic, Frame
from diffractix.graph import Node, Parameter
from diffractix.kernels.abcd import (
    abcd_curved_mirror,
    abcd_free_space,
    abcd_normal_interface,
    abcd_oblique_interface,
    abcd_step,
    cavity_q,
    inv_2x2,
    q_inv_from_q,
)
from diffractix.kernels.observables import Z_VAC
from diffractix.states.gaussian import GaussianBeam, gaussian_family
from diffractix.states.protocols import FieldLike, GaussianLike
from diffractix.units import deg, mm, nm, um


# ---------------------------------------------------------------------------
# Custom decentered thin lens (tests augmented affine ABCD offset s)
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class _DecenteredLens(dx.OpticalElement):
    f: Node = 100 * mm
    dx_off: Node = 0.0
    dy_off: Node = 0.0

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        c = -1.0 / self.f
        M = xp.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [c, 0.0, 1.0, 0.0],
            [0.0, c, 0.0, 1.0],
        ])
        # s = [0, 0, -c * dx_off, -c * dy_off] = [0, 0, dx_off / f, dy_off / f]
        s = xp.stack([0.0 * self.f, 0.0 * self.f, -c * self.dx_off, -c * self.dy_off])
        return M, s


# ---------------------------------------------------------------------------
# Core Invariant C9: kernels/abcd.py
# ---------------------------------------------------------------------------


def test_c9_elementary_gouy_no_pi_jump_across_focus():
    """Elementary log-Gouy accumulates smoothly across a focus without a pi branch-cut jump."""
    wavelength = 1064 * nm
    w0 = 1.0 * mm
    f = 50.0 * mm
    beam = GaussianBeam.from_waist(w0=w0, wavelength=wavelength)

    # Sample 40 planes from z = 0 to z = 120 mm (passing through focus near z = 50 mm).
    zs = np.linspace(5.0 * mm, 120.0 * mm, 40)
    lens = dx.ThinLens(f=f)
    planes = [dx.Plane(label=f"p{i}") for i in range(len(zs))]

    sys = dx.System(source=beam)
    sys.add(lens, z=0.0)
    for plane, z in zip(planes, zs):
        sys.add(plane, z=float(z))

    sim = sys.build(record="all")
    res = sim.run()

    gouys = np.array([float(res[p].after.gouy_phase) for p in planes])
    powers = np.array([float(res[p].after.power) for p in planes])

    # Strictly monotonically increasing across focus (no pi branch-cut jump!).
    diffs = np.diff(gouys)
    assert np.all(diffs > 0.0)
    # Match exact continuous analytic Gouy phase after the lens:
    # q_after_lens = 1 / (1/(i*z_R) - 1/f) = -z_waist + i * z_R_focus
    z_r0 = np.pi * w0 * w0 / wavelength
    q_after = 1.0 / (1.0 / (1j * z_r0) - 1.0 / f)
    z_waist = -q_after.real
    z_r_focus = q_after.imag
    gouy_expected = np.arctan2(zs - z_waist, z_r_focus) - np.arctan2(-z_waist, z_r_focus)
    np.testing.assert_allclose(gouys, gouy_expected, rtol=1e-12, atol=1e-12)
    # Total Gouy phase across a tight focus exceeds pi/2 and approaches pi.
    assert gouys[-1] > 0.9 * np.pi
    assert gouys[-1] < np.pi

    # Power conservation across all planes.
    p0 = float(res.source.power)
    np.testing.assert_allclose(powers, p0, rtol=1e-12)


def test_c9_schur_4x4_rotated_cylindrical_and_ad():
    """2-pivot Schur 4x4 general astigmatic evolution + rotated cylindrical lens + AD."""
    wavelength = 1064 * nm
    w0 = 0.8 * mm
    z_r = np.pi * w0 * w0 / wavelength
    Q_inv_0 = q_inv_from_q(1j * z_r)
    u_0 = xp.zeros(4)
    log_a_0 = 0.0 + 0.0j

    def propagate_loss(params):
        fx, fy, angle, d = params[0], params[1], params[2], params[3]
        c = xp.cos(angle)
        s = xp.sin(angle)
        pxx = c * c / fx + s * s / fy
        pyy = s * s / fx + c * c / fy
        pxy = c * s * (1.0 / fx - 1.0 / fy)
        M_lens = xp.stack([
            xp.stack([1.0, 0.0, 0.0, 0.0]),
            xp.stack([0.0, 1.0, 0.0, 0.0]),
            xp.stack([-pxx, -pxy, 1.0, 0.0]),
            xp.stack([-pxy, -pyy, 0.0, 1.0]),
        ])
        M_space = abcd_free_space(d)
        Q1, u1, la1, _ = abcd_step(Q_inv_0, u_0, log_a_0, M_lens)
        Q2, u2, la2, _ = abcd_step(Q1, u1, la1, M_space)
        # Combine beam size and Gouy phase in a real scalar loss.
        M_I = -(np.pi / wavelength) * xp.imag(Q2)
        M_I_inv = inv_2x2(M_I)
        w_sq = 0.5 * (M_I_inv[0, 0] + M_I_inv[1, 1])
        gouy = -xp.imag(la2)
        return w_sq * 1e6 + gouy

    # Test both rotated astigmatic (angle = 35 deg) AND circular degenerate (fx == fy, angle = 0)
    for x_val in (
        np.array([40 * mm, 90 * mm, 35 * deg, 60 * mm]),
        np.array([50 * mm, 50 * mm, 0.0, 75 * mm]),
    ):
        g_ad = np.asarray(grad(propagate_loss)(xp.array(x_val)), dtype=float)
        eps = 1e-6
        g_fd = np.zeros_like(x_val)
        for i in range(len(x_val)):
            dx_vec = np.zeros_like(x_val)
            dx_vec[i] = eps * max(abs(x_val[i]), 1e-3)
            f_plus = float(propagate_loss(xp.array(x_val + dx_vec)))
            f_minus = float(propagate_loss(xp.array(x_val - dx_vec)))
            g_fd[i] = (f_plus - f_minus) / (2.0 * dx_vec[i])
        assert np.all(np.isfinite(g_ad))
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-7)


def test_c9_complex_abcd_gaussian_aperture_and_ad():
    """Complex ABCD (GaussianAperture) evolves Q_inv, amplitude, and AD gradients accurately."""
    wavelength = 1064 * nm
    w0 = 2.0 * mm
    a_init = 1.5 * mm

    beam = GaussianBeam.from_waist(w0=w0, wavelength=wavelength)
    ap = dx.GaussianAperture(a=a_init)
    ap.a.variable()
    det = dx.Plane(label="det")

    sys = dx.System(source=beam)
    sys.add(ap, z=0.0)
    sys.add(det, z=100 * mm)
    sim = sys.build(record="all")
    res = sim.run()

    # Immediately after GaussianAperture(a): 1/w_after^2 = 1/w0^2 + 1/a^2
    w_expected = 1.0 / np.sqrt(1.0 / w0**2 + 1.0 / a_init**2)
    np.testing.assert_allclose(float(res[ap].after.w), w_expected, rtol=1e-12)
    # On-axis amplitude immediately after exp(-r^2/a^2) is unchanged (= 1.0), so power drops.
    np.testing.assert_allclose(float(abs(res[ap].after.amplitude)), 1.0, rtol=1e-12)
    assert float(res[ap].after.power) < float(res.source.power)

    # Check AD gradient of final beam width w.r.t. aperture size a.
    def final_w(theta):
        return sim.run(theta).final.w

    theta0 = sim._initial_values
    g_ad = float(grad(final_w)(xp.array(theta0))[0])
    eps = 1e-7
    g_fd = (
        float(final_w(xp.array([theta0[0] + eps])))
        - float(final_w(xp.array([theta0[0] - eps])))
    ) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-8)


def test_c9_decentered_augmented_abcd_and_ad():
    """Decentered beam & misaligned lens evolve centroid u_1 = M @ u_0 + s with exact AD."""
    wavelength = 1064 * nm
    f = 100 * mm
    dx_off = 2.0 * mm
    dy_off = -1.0 * mm
    beam = GaussianBeam.from_waist(
        w0=1.0 * mm,
        wavelength=wavelength,
        centroid=[0.5 * mm, -0.2 * mm, 1e-3, -0.5e-3],
    )
    lens = _DecenteredLens(f=f, dx_off=dx_off, dy_off=dy_off)
    lens.dx_off.variable()
    det = dx.Plane(label="det")

    sys = dx.System(source=beam)
    sys.add(lens, z=50 * mm)
    sys.add(det, z=150 * mm)
    sim = sys.build(record="all")
    res = sim.run()

    # Analytic ray trace for centroid x:
    # At lens (z=50mm): x1 = 0.5mm + 50mm * 1e-3 = 0.55mm, theta1 = 1e-3
    # After lens decentered by dx_off: theta2 = theta1 - (x1 - dx_off) / f
    # At det (d=100mm): x2 = x1 + 100mm * theta2
    x1 = 0.5 * mm + 50 * mm * 1e-3
    theta2 = 1e-3 - (x1 - dx_off) / f
    x2_expected = x1 + 100 * mm * theta2
    np.testing.assert_allclose(float(res.final.centroid[0]), x2_expected, rtol=1e-12)

    # Derivative dx2 / d(dx_off) = 100mm / f = 1.0
    def final_x(theta):
        return sim.run(theta).final.centroid[0]

    g_ad = float(grad(final_x)(xp.array(sim._initial_values))[0])
    np.testing.assert_allclose(g_ad, 100 * mm / f, rtol=1e-12)


def test_abcd_builders_and_cavity_q():
    """Verify normal/oblique interface, curved mirror, and resonator eigenmode cavity_q."""
    n0, n1 = 1.0, 1.5
    R = 100 * mm
    C_surf = xp.array([[1.0 / R, 0.0], [0.0, 1.0 / R]])

    # Oblique interface at theta_i = 0 matches normal interface identically.
    M_norm = abcd_normal_interface(n0, n1, C_surf)
    M_obl0 = abcd_oblique_interface(n0, n1, C_surf, theta_i=0.0)
    np.testing.assert_allclose(np.asarray(M_obl0), np.asarray(M_norm), atol=1e-14)

    # Oblique interface satisfies physical-angle symplecticity M^T J M = (n0 / n1) J.
    M_obl = np.asarray(abcd_oblique_interface(n0, n1, C_surf, theta_i=30 * deg), dtype=float)
    J = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [-1, 0, 0, 0],
        [0, -1, 0, 0],
    ], dtype=float)
    np.testing.assert_allclose(M_obl.T @ J @ M_obl, (n0 / n1) * J, atol=1e-14)

    # Concave curved mirror (sag curvature c = -1/R) at 45 deg: f_t = R*cos(45)/2, f_s = R/(2*cos(45)).
    M_mir = np.asarray(abcd_curved_mirror(-C_surf, theta_i=45 * deg), dtype=float)
    np.testing.assert_allclose(M_mir[2, 0], -2.0 / (R * np.cos(45 * deg)), rtol=1e-14)
    np.testing.assert_allclose(M_mir[3, 1], -2.0 * np.cos(45 * deg) / R, rtol=1e-14)

    # Stable two-mirror symmetric cavity: L = 100 mm, R = 150 mm -> |tr(M)| < 2.
    L = 100 * mm
    R_cav = 150 * mm
    M_prop = np.array([[1.0, L], [0.0, 1.0]])
    M_m = np.array([[1.0, 0.0], [-2.0 / R_cav, 1.0]])
    M_rt = M_m @ M_prop @ M_m @ M_prop
    q_eig = cavity_q(xp.array(M_rt))
    assert q_eig is not None
    q_val = complex(q_eig)
    assert q_val.imag > 0
    q_after = (M_rt[0, 0] * q_val + M_rt[0, 1]) / (M_rt[1, 0] * q_val + M_rt[1, 1])
    np.testing.assert_allclose(q_after, q_val, rtol=1e-12)

    # Unstable cavity: L = 200 mm, R = 50 mm -> |tr(M)| >= 2 -> returns None.
    M_prop_u = np.array([[1.0, 200 * mm], [0.0, 1.0]])
    M_m_u = np.array([[1.0, 0.0], [-2.0 / (50 * mm), 1.0]])
    M_rt_u = M_m_u @ M_prop_u @ M_m_u @ M_prop_u
    assert cavity_q(xp.array(M_rt_u)) is None


# ---------------------------------------------------------------------------
# GaussianBeam factories, properties, protocols, and Family support
# ---------------------------------------------------------------------------


def test_gaussian_beam_factories_properties_and_protocols():
    """Verify ergonomic factories, observables, overlap, GaussianLike, and FieldLike."""
    wl = 1064 * nm
    w0 = 0.5 * mm

    b_waist = GaussianBeam.from_waist(w0=w0, wavelength=wl).numeric()
    assert isinstance(b_waist, GaussianLike)
    assert isinstance(b_waist, FieldLike)
    np.testing.assert_allclose(float(b_waist.w), w0, rtol=1e-12)
    np.testing.assert_allclose(float(b_waist.w0), w0, rtol=1e-12)
    assert np.isinf(float(b_waist.R))
    np.testing.assert_allclose(float(b_waist.z0), 0.0, atol=1e-15)
    np.testing.assert_allclose(float(b_waist.gouy_phase), 0.0, atol=1e-15)
    np.testing.assert_allclose(float(b_waist.overlap_with(b_waist)), 1.0, rtol=1e-12)

    # from_divergence & from_fiber_tip roundtrip
    b_div = GaussianBeam.from_divergence(float(b_waist.divergence_angle), wavelength=wl).numeric()
    np.testing.assert_allclose(float(b_div.w0), w0, rtol=1e-12)

    b_na = GaussianBeam.from_fiber_tip(wavelength=wl, NA=float(b_waist.NA)).numeric()
    np.testing.assert_allclose(float(b_na.w0), w0, rtol=1e-12)

    b_mfd = GaussianBeam.from_fiber_tip(wavelength=wl, MFD=2.0 * w0).numeric()
    np.testing.assert_allclose(float(b_mfd.w0), w0, rtol=1e-12)

    # Astigmatic from_w_and_R
    b_astig = GaussianBeam.from_w_and_R(
        w=(0.4 * mm, 0.8 * mm),
        R=(200 * mm, -300 * mm),
        wavelength=wl,
    ).numeric()
    np.testing.assert_allclose(float(b_astig.wx), 0.4 * mm, rtol=1e-12)
    np.testing.assert_allclose(float(b_astig.wy), 0.8 * mm, rtol=1e-12)
    np.testing.assert_allclose(float(b_astig.Rx), 200 * mm, rtol=1e-12)
    np.testing.assert_allclose(float(b_astig.Ry), -300 * mm, rtol=1e-12)

    # FieldLike: sample_field under exp(-i * omega * t) and grid_hint (V/m scaling)
    xs = xp.array([0.0, w0, 0.0])
    ys = xp.array([0.0, 0.0, w0])
    E = b_waist.sample_field(xs, ys)
    e_scale = np.sqrt(2.0 * Z_VAC / 1.0)
    np.testing.assert_allclose(np.abs(np.asarray(E)), e_scale * np.array([1.0, np.exp(-1.0), np.exp(-1.0)]), rtol=1e-12)

    # Diverging beam (R > 0) has positive phase +k*r^2/(2*R) under exp(-i * omega * t)
    b_div_R = GaussianBeam.from_w_and_R(w=1.0 * mm, R=500 * mm, wavelength=wl).numeric()
    E_r = complex(b_div_R.sample_field(0.5 * mm, 0.0))
    expected_phase = (2.0 * np.pi / wl) * (0.5 * mm) ** 2 / (2.0 * 500 * mm)
    np.testing.assert_allclose(np.angle(E_r), expected_phase, rtol=1e-12)

    hint = b_waist.grid_hint()
    assert hint.x_bounds == pytest.approx((-4.0 * w0, 4.0 * w0))
    assert hint.y_bounds == pytest.approx((-4.0 * w0, 4.0 * w0))
    assert hint.max_freq > 0.0

    # Polarized beam sample_field returns shape (2, N)
    b_pol = GaussianBeam.from_waist(w0=w0, wavelength=wl, jones=[1.0, 1j]).numeric()
    E_pol = np.asarray(b_pol.sample_field(xs, ys))
    assert E_pol.shape == (2, 3)
    np.testing.assert_allclose(E_pol[1], 1j * E_pol[0], rtol=1e-12)


def test_gaussian_family_support_rules():
    """GaussianFamily supports paraxial elements and rejects non-paraxial surfaces and hard apertures."""
    fam = gaussian_family
    assert fam.accepts_type(GaussianBeam)
    assert fam.supports(dx.ThinLens(f=50 * mm), None)
    assert fam.supports(dx.CylindricalLens(fx=50 * mm, fy=100 * mm, angle=20 * deg), None)
    assert fam.supports(dx.GaussianAperture(a=2 * mm), None)
    assert fam.supports(dx.Interface(n1=1.0, n2=1.5, R=50 * mm), None)
    assert fam.supports(dx.Mirror(R=100 * mm), None)
    assert fam.supports(dx.Polarizer(angle=0.0), None)
    assert fam.supports(dx.Retarder(angle=0.0, retardance=np.pi / 2), None)
    assert fam.supports(dx.Filter(transmission=0.5, phase=0.3), None)
    assert fam.supports(dx.GRIN(d=10 * mm, g=5.0, n=1.5), None)

    # Non-paraxial surfaces and hard apertures must NOT be supported
    assert not fam.supports(dx.Interface(n1=1.0, n2=1.5, surface=Conic(c=0.01, kappa=-1.0)), None)
    assert not fam.supports(dx.Interface(n1=1.0, n2=1.5, surface=Asphere(c=0.01, coeffs=(1e-4,))), None)
    assert not fam.supports(dx.Mirror(surface=Asphere(c=0.01, coeffs=(1e-4,))), None)
    assert not fam.supports(dx.Aperture(radius=1 * mm), None)
    assert not fam.supports(dx.Grating(period=10 * um), None)


# ---------------------------------------------------------------------------
# FusedABCDNode vs unfused step-by-step equivalence (< 1e-12)
# ---------------------------------------------------------------------------


def test_fused_abcd_matches_unfused_to_machine_precision():
    """FusedABCDNode produces identical Q_inv, centroid, amplitude, log_a, and opl to unfused stages."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(
        w0=1.2 * mm,
        wavelength=wl,
        centroid=[0.3 * mm, -0.2 * mm, 0.5e-3, -0.4e-3],
    )

    def make_system():
        sys = dx.System(source=beam)
        sys.add(dx.ThinLens(f=60 * mm), z=20 * mm)
        sys.add(dx.CylindricalLens(fx=80 * mm, fy=140 * mm, angle=25 * deg), z=90 * mm)
        sys.add(dx.GaussianAperture(a=3.0 * mm), z=110 * mm)
        sys.add(dx.Interface(n1=1.0, n2=1.5, R=120 * mm), z=140 * mm)
        sys.add(dx.Space(d=15 * mm, n=1.5))
        sys.add(dx.Interface(n1=1.5, n2=1.0, R=-120 * mm))
        sys.add(dx.Space(d=50 * mm, n=1.0))
        return sys

    sim_unfused = make_system().build(record="all")
    sim_fused = make_system().build(record="final")

    # Confirm fusion actually collapsed stages
    assert len(sim_fused.stages) < len(sim_unfused.stages)

    res_u = sim_unfused.run().final
    res_f = sim_fused.run().final

    np.testing.assert_allclose(np.asarray(res_f.Q_inv), np.asarray(res_u.Q_inv), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(res_f.centroid), np.asarray(res_u.centroid), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(complex(res_f.amplitude), complex(res_u.amplitude), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(complex(res_f.log_a), complex(res_u.log_a), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(res_f.gouy_phase), float(res_u.gouy_phase), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(res_f.opl), float(res_u.opl), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(res_f.w), float(res_u.w), rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 1D & 2D (folded mirror) inverse design via Solver(simulation).solve("scipy")
# ---------------------------------------------------------------------------


def test_1d_gaussian_focusing_inverse_design():
    """Optimize thin-lens focal length f to focus a Gaussian beam onto a detector."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    lens = dx.ThinLens(f=120 * mm, label="lens")
    lens.f.variable(bounds=(20 * mm, 200 * mm))
    det = dx.Plane(label="det")

    sys = dx.System(source=beam)
    sys.add(lens, z=20 * mm)
    sys.add(det, z=100 * mm)  # 80 mm past lens
    sim = sys.build(record="all")

    solver = dx.Solver(sim)
    solver.target(value=sim.symbolic[det].after.w, target=0.0)
    sol = solver.solve(optimizer="scipy")

    assert sol.success
    f_opt = float(sol.value(lens.f))
    # Optimal focal length to minimize spot size 80 mm past lens is near 80 mm.
    np.testing.assert_allclose(f_opt, 80 * mm, rtol=1e-2)
    assert float(sol.run()[det].after.w) < 40 * um


def test_2d_folded_mirror_gaussian_focusing_inverse_design():
    """Optimize a 45-degree folded curved mirror's radius R to focus tangential waist wx at detector."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(w0=1.5 * mm, wavelength=wl)
    mirror = dx.Mirror(R=300 * mm, label="fold_mirror")
    mirror.R.variable(bounds=(100 * mm, 500 * mm))
    det = dx.Plane(label="det")

    d_det = 80 * mm
    sys = dx.System(source=beam)
    sys.add(mirror, z=50 * mm, angle=45 * deg)
    sys.add(det, d=d_det)
    sim = sys.build(record="all")

    solver = dx.Solver(sim)
    solver.target(value=sim.symbolic[det].after.wx, target=0.0)
    sol = solver.solve(optimizer="scipy")

    assert sol.success
    R_opt = float(sol.value(mirror.R))
    # Tangential focal length of spherical mirror at 45 deg is f_t = R * cos(45 deg) / 2.
    # For a collimated-like beam (z_R ~ 6.6 m >> 80 mm), optimal f_t ~ d_det => R ~ 2 * d_det / cos(45 deg).
    R_expected = 2.0 * d_det / np.cos(45 * deg)
    np.testing.assert_allclose(R_opt, R_expected, rtol=1e-2)
    # Verify folded detector frame lies along -x at distance d_det from mirror (x=-80mm, z=50mm).
    det_frame = sol.run()[det].frame
    np.testing.assert_allclose(float(det_frame.x), -d_det, atol=1e-12)
    np.testing.assert_allclose(float(det_frame.z), 50 * mm, atol=1e-12)


def test_yz_pitch_tilted_mirror_astigmatism():
    """A y-z pitch-tilted spherical mirror puts tangential focus on y and sagittal on x."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(w0=1.5 * mm, wavelength=wl)
    R = 200 * mm
    pitch = 30 * deg
    mirror = dx.Mirror(R=R, label="pitch_mirror")
    f_t = R * np.cos(pitch) / 2.0
    det = dx.Plane(label="det")

    sys = dx.System(source=beam)
    sys.add(mirror, frame=Frame(z=50 * mm, pitch=pitch))
    sys.add(det, d=f_t)
    sim = sys.build(record="all")
    res = sim.run()

    # At tangential focus d = f_t, y-axis focuses tightly while x-axis (sagittal) stays wide.
    assert float(res[det].after.wy) < 0.1 * float(res[det].after.wx)
    # Check exact Rx, Ry immediately after mirror: 1/R_y = -2/(R cos theta), 1/R_x = -2 cos theta / R
    # (for collimated-like beam, w0 = 1.5 mm -> z_R ~ 6.6 m).
    np.testing.assert_allclose(float(res[mirror].after.Ry), -f_t, rtol=1e-3)
    f_s = R / (2.0 * np.cos(pitch))
    np.testing.assert_allclose(float(res[mirror].after.Rx), -f_s, rtol=1e-3)


def test_gaussian_polarization_overlap_and_scalar_jones():
    """GaussianBeam.overlap_with includes Jones overlap and scalar JonesOp uses [1, 0]."""
    wl = 1064 * nm
    w0 = 0.5 * mm
    bx = GaussianBeam.from_waist(w0=w0, wavelength=wl, jones=[1.0, 0.0]).numeric()
    by = GaussianBeam.from_waist(w0=w0, wavelength=wl, jones=[0.0, 1.0]).numeric()
    b45 = GaussianBeam.from_waist(w0=w0, wavelength=wl, jones=[1.0, 1.0]).numeric()

    np.testing.assert_allclose(float(bx.overlap_with(bx)), 1.0, rtol=1e-12)
    np.testing.assert_allclose(float(bx.overlap_with(by)), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(bx.overlap_with(b45)), 0.5, rtol=1e-12)
    np.testing.assert_allclose(float(b45.overlap_with(b45)), 1.0, rtol=1e-12)

    # Scalar GaussianBeam (jones=None) treated as [1, 0] when Polarizer acts on it
    b_scalar = GaussianBeam.from_waist(w0=w0, wavelength=wl)
    pol = dx.Polarizer(angle=np.pi / 4.0, label="Pol45")
    sys = dx.System(pol, source=b_scalar)
    res = sys.build(record="all").run()
    np.testing.assert_allclose(float(res.final.power), 0.5 * float(res.source.power), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(res.final.jones), [0.5, 0.5], rtol=1e-12)


def test_gaussian_grin_abcd_opl_and_ad_safety():
    """GRIN/ABCD OPL tracks op.length uniformly; Reflect(r=0), power(a=0), cavity_q, TIR are AD-safe."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(w0=0.8 * mm, wavelength=wl)

    # OPL matches between record="all" (GaussianStepNode) and record="final" (FusedABCDNode)
    beam_vol = GaussianBeam.from_waist(w0=0.8 * mm, wavelength=wl, n=1.5)

    def make_vol_sys():
        sys = dx.System(source=beam_vol, ambient_n=1.5)
        sys.add(dx.GRIN(d=12 * mm, g=4.0, n=1.5), z=0.0)
        sys.add(ABCD(A=1.0, B=5 * mm, C=0.0, D=1.0, d=5 * mm, n=1.5))
        return sys

    res_all = make_vol_sys().build(record="all").run()
    res_fused = make_vol_sys().build(record="final").run()
    expected_opl = 1.5 * (12 * mm + 5 * mm)
    np.testing.assert_allclose(float(res_all.final.opl), expected_opl, rtol=1e-12)
    np.testing.assert_allclose(float(res_fused.final.opl), expected_opl, rtol=1e-12)

    # Reflect(r=0) gradient is finite (0.0), not NaN
    r_param = Parameter(0.0, name="r").variable(bounds=(0.0, 1.0))
    m0 = dx.Mirror(reflectivity=r_param)
    sim_m0 = dx.System(m0, source=beam).build()
    g_m0 = float(grad(lambda th: sim_m0.run(th).final.power)(xp.array(sim_m0._initial_values))[0])
    assert np.isfinite(g_m0)
    np.testing.assert_allclose(g_m0, 0.0, atol=1e-12)

    # GaussianBeam.power gradient at amplitude=0 is finite (0.0), not NaN
    amp_param = Parameter(0.0, name="amp").variable()
    b0 = GaussianBeam.from_waist(w0=0.8 * mm, wavelength=wl, amplitude=amp_param)
    sim_b0 = dx.System(dx.Plane(), source=b0).build()
    g_b0 = float(grad(lambda th: sim_b0.run(th).final.power)(xp.array(sim_b0._initial_values))[0])
    assert np.isfinite(g_b0)
    np.testing.assert_allclose(g_b0, 0.0, atol=1e-12)

    # cavity_q under AD (no TypeError on ArrayBox / Tracer) and TIR guard in abcd_oblique_interface
    def cav_imag(d_val):
        M_rt = xp.stack([
            xp.stack([1.0 - 2.0 * d_val / 0.15, d_val]),
            xp.stack([-2.0 / 0.15, 1.0]),
        ])
        q_val = cavity_q(M_rt)
        return xp.imag(q_val)

    g_cav = float(grad(cav_imag)(0.05))
    assert np.isfinite(g_cav)

    C_flat = xp.zeros((2, 2))
    with pytest.raises(ValueError, match="Total internal reflection"):
        abcd_oblique_interface(1.5, 1.0, C_flat, theta_i=60.0 * deg)


# ---------------------------------------------------------------------------
# Element poses: the Gaussian central ray and widths follow the element frames
# ---------------------------------------------------------------------------


def _through(source, elements):
    """Run ``source`` through ``(element, frame)`` pairs."""
    system = dx.System(source=source)
    for element, frame in elements:
        system.add(element, frame=frame)
    return system.build(record="all").run()


@pytest.mark.parametrize("element, frame", [
    (dx.ThinLens(f=50 * mm), Frame(x=1 * mm, z=100 * mm)),
    (dx.ThinLens(f=50 * mm), Frame(y=-1 * mm, z=100 * mm)),
    (dx.Mirror(R=200 * mm), Frame(x=1 * mm, z=100 * mm)),
    (dx.Mirror(), Frame(z=100 * mm)),
    (dx.Plane(), Frame(x=1 * mm, z=100 * mm, roll=30 * deg)),
    (dx.Interface(n1=1.0, n2=1.5, R=200 * mm), Frame(x=1 * mm, z=100 * mm)),
    (dx.Mirror(), Frame(x=1 * mm, z=100 * mm, yaw=20 * deg, pitch=-15 * deg, roll=40 * deg)),
])
def test_central_ray_through_posed_element_matches_the_ray(element, frame):
    """The centroid is expressed in the element frame, as for a geometric ray."""
    x0, y0 = 0.3 * mm, -0.2 * mm
    beam = GaussianBeam.from_waist(w0=0.5 * mm, wavelength=1064 * nm, centroid=[x0, y0, 0.0, 0.0])
    ray = dx.Ray(x=x0, y=y0, wavelength=1064 * nm)
    detector = dx.Plane(label="detector")

    results = []
    for source in (beam, ray):
        system = dx.System(source=source)
        system.add(element, frame=frame)
        system.add(detector, d=80 * mm)
        results.append(system.build(record="all").run().final)
    gaussian, geometric = results

    slopes = [geometric.dx / geometric.dz, geometric.dy / geometric.dz]
    # The ray is not paraxial, so the two differ by terms of the order of the angle squared.
    np.testing.assert_allclose(gaussian.centroid[:2], [geometric.x, geometric.y], rtol=1e-3, atol=1e-12)
    np.testing.assert_allclose(gaussian.centroid[2:], slopes, rtol=1e-3, atol=1e-12)


def _lab_q_inv(beam):
    """``Q_inv`` of a beam that travels along +z, in the global x-y axes."""
    axes = np.asarray(beam.frame.rotation_matrix(), dtype=float)[:2, :2]
    return axes @ np.asarray(beam.Q_inv) @ axes.T


def _window(frame):
    return [
        (dx.Interface(n1=1.0, n2=1.5), frame),
        (dx.Interface(n1=1.5, n2=1.0), frame.translated(dz=10 * mm)),
    ]


@pytest.mark.parametrize("roll", [90 * deg, 30 * deg])
@pytest.mark.parametrize("elements", [
    lambda frame: [(dx.Plane(), frame)],
    lambda frame: [(dx.ThinLens(f=80 * mm), frame)],
    _window,
], ids=["plane", "lens", "window"])
def test_roll_of_a_round_element_leaves_the_beam_unchanged(elements, roll):
    """An elliptic beam keeps its widths in space; its values are given in the rolled axes."""
    beam = GaussianBeam.from_waist(w0=(0.3 * mm, 0.9 * mm), wavelength=1064 * nm)
    plain = _through(beam, elements(Frame(z=50 * mm))).final
    rolled = _through(beam, elements(Frame(z=50 * mm, roll=roll))).final

    np.testing.assert_allclose(float(rolled.frame.roll), roll, rtol=1e-12)
    np.testing.assert_allclose(_lab_q_inv(rolled), _lab_q_inv(plain), rtol=1e-10, atol=1e-9)


def test_roll_turns_a_cylindrical_lens():
    """A cylindrical lens rolled by 90 degrees focuses the other axis."""
    beam = GaussianBeam.from_waist(w0=0.8 * mm, wavelength=1064 * nm)
    rolled = _through(beam, [
        (dx.CylindricalLens(fx=80 * mm), Frame(z=50 * mm, roll=90 * deg)),
        (dx.Plane(), Frame(z=130 * mm, roll=90 * deg)),
    ]).final
    plain = _through(beam, [
        (dx.CylindricalLens(fy=80 * mm), Frame(z=50 * mm)),
        (dx.Plane(), Frame(z=130 * mm)),
    ]).final

    np.testing.assert_allclose(_lab_q_inv(rolled), _lab_q_inv(plain), rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("yaw", [0.0, 20 * deg])
@pytest.mark.parametrize("record", ["all", "final"])
def test_path_length_stays_geometric_after_an_off_axis_aperture(record, yaw):
    """A soft aperture makes the centroid complex; distances and path length stay real."""
    beam = GaussianBeam.from_waist(w0=1.2 * mm, wavelength=1064 * nm, centroid=[0.3 * mm, 0.0, 0.5e-3, 0.0])
    system = dx.System(source=beam)
    system.add(dx.GaussianAperture(a=3.0 * mm), z=0.1)
    system.add(dx.ThinLens(f=0.2), z=0.2)
    system.add(dx.Plane(label="end"), frame=Frame(z=0.3, yaw=yaw))

    final = system.build(record=record).run().final

    for value in (final.opl, final.frame.x, final.frame.z):
        assert not np.iscomplexobj(np.asarray(value))
    # The tilted plane is met off its origin, so the path differs from 0.3 m by the tilt.
    np.testing.assert_allclose(np.asarray(final.opl), 0.3, rtol=1e-12 if yaw == 0.0 else 1e-2)


def test_free_space_after_a_tilted_interface_follows_the_refracted_beam():
    """Flat interface n = 1.5 at 45 degrees, then 0.1 m along the refracted direction."""
    n, tilt, before, after = 1.5, 45 * deg, 0.1, 0.1
    q0 = 0.04j
    refracted = tilt - np.arcsin(np.sin(tilt) / n)  # beam direction in x-z after the face
    hit = Frame(z=before)
    target = Frame(x=after * np.sin(refracted), z=before + after * np.cos(refracted), yaw=tilt)
    elements = [(dx.Interface(n1=1.0, n2=n), Frame(z=hit.z, yaw=tilt)), (dx.Plane(), target)]

    out = _through(GaussianBeam.from_q(q0, wavelength=1064 * nm), elements).final

    np.testing.assert_allclose(float(out.opl), before + n * after, rtol=1e-12)
    cos_i, cos_t = np.cos(tilt), np.cos(tilt - refracted)
    np.testing.assert_allclose(out.qx, n * (cos_t / cos_i) ** 2 * (q0 + before) + after, rtol=1e-10)
    np.testing.assert_allclose(out.qy, n * (q0 + before) + after, rtol=1e-10)
    np.testing.assert_allclose(out.centroid, 0.0, atol=1e-12)
    axis = np.asarray(out.frame.rotation_matrix(), dtype=float)[:, 2]
    np.testing.assert_allclose(axis, [np.sin(refracted), 0.0, np.cos(refracted)], atol=1e-12)


def test_tilted_window_shifts_the_beam_and_restores_its_shape():
    """A plane-parallel window at 45 degrees gives the textbook lateral shift and no astigmatism."""
    n, tilt, thickness = 1.5, 45 * deg, 10 * mm
    q0 = 0.04j
    front = Frame(z=50 * mm, yaw=tilt)
    elements = [
        (dx.Interface(n1=1.0, n2=n), front),
        (dx.Interface(n1=n, n2=1.0), front.translated(dz=thickness)),
        (dx.Plane(), Frame(z=200 * mm)),
    ]

    out = _through(GaussianBeam.from_q(q0, wavelength=1064 * nm), elements).final

    theta_t = np.arcsin(np.sin(tilt) / n)
    shift = thickness * np.sin(tilt - theta_t) / np.cos(theta_t)
    np.testing.assert_allclose(out.centroid, [shift, 0.0, 0.0, 0.0], rtol=1e-10, atol=1e-12)
    inside = thickness / np.cos(theta_t)
    outside = 200 * mm - (50 * mm + inside * np.cos(tilt - theta_t))
    np.testing.assert_allclose(out.opl, 50 * mm + n * inside + outside, rtol=1e-10)
    np.testing.assert_allclose(out.qy, q0 + 50 * mm + inside / n + outside, rtol=1e-10)
    stretch = (np.cos(tilt) / np.cos(theta_t)) ** 2
    np.testing.assert_allclose(out.qx, q0 + 50 * mm + stretch * inside / n + outside, rtol=1e-10)


@pytest.mark.parametrize("name", ["lens_x", "mirror_yaw"])
def test_centroid_gradient_with_respect_to_an_element_pose(name):
    """AD through the pose of a lens, and of a fold mirror whose output lies along the x axis."""
    beam = GaussianBeam.from_waist(w0=0.5 * mm, wavelength=1064 * nm)
    system = dx.System(source=beam)
    if name == "lens_x":
        value = Parameter(1 * mm, name=name).variable()
        system.add(dx.ThinLens(f=50 * mm), frame=Frame(x=value, z=100 * mm))
    else:
        value = Parameter(45 * deg, name=name).variable()
        system.add(dx.Mirror(), z=100 * mm, angle=value)
    system.add(dx.Plane(), d=80 * mm)
    simulation = system.build(record="final")

    def position(theta):
        out = simulation.run(theta).final
        return out.centroid[0] + out.frame.x + 0.3 * out.frame.z

    theta = np.asarray(simulation._initial_values, dtype=float)
    step = 1e-6
    expected = (float(position(theta + step)) - float(position(theta - step))) / (2 * step)
    np.testing.assert_allclose(grad(position)(xp.asarray(theta)), [expected], rtol=1e-5)


@pytest.mark.parametrize(
    "element, turn",  # A small tilt turns a refracted beam by yaw * (1 - n1 / n2), a plane not at all.
    [(dx.Interface(n1=1.0, n2=1.5), 1.0 - 1.0 / 1.5), (dx.Plane(), 0.0)],
    ids=["interface", "plane"],
)
def test_gradient_of_a_tilt_that_starts_at_zero(element, turn):
    """A variable angle must count, even while it is zero and nothing is rotated yet."""
    yaw = Parameter(0.0, name="yaw").variable()
    system = dx.System(source=GaussianBeam.from_waist(w0=0.5 * mm, wavelength=1064 * nm))
    system.add(element, frame=Frame(z=100 * mm, yaw=yaw))
    simulation = system.build(record="all")  # keeps the plane in the compiled stages

    def direction(theta):  # x component of the outgoing beam axis
        return xp.sin(simulation.run(theta).final.frame.yaw)

    theta = np.asarray(simulation._initial_values, dtype=float)
    gradient = np.asarray(grad(direction)(xp.asarray(theta)), dtype=float)

    np.testing.assert_allclose(np.abs(gradient), [turn], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("frame", [
    Frame(z=100 * mm),
    Frame(z=100 * mm, yaw=20 * deg),
    Frame(z=100 * mm, yaw=20 * deg, pitch=-15 * deg, roll=40 * deg),
], ids=["normal", "yaw", "posed"])
def test_mirror_turns_polarization_as_for_a_ray(frame):
    """In the mirrored frame a perfect mirror keeps the x and flips the y Jones component."""
    jones = np.array([0.6, 0.8])
    element = [(dx.Mirror(), frame)]

    gaussian = _through(GaussianBeam.from_waist(w0=0.5 * mm, wavelength=1064 * nm, jones=jones), element).final
    geometric = _through(dx.Ray(wavelength=1064 * nm, jones=jones), element).final

    np.testing.assert_allclose(gaussian.jones, [0.6, -0.8], atol=1e-12)
    np.testing.assert_allclose(gaussian.jones, geometric.jones, atol=1e-12)


@pytest.mark.parametrize("element, unfolded", [
    (dx.Mirror(R=400 * mm), dx.Mirror(R=-400 * mm)),
    (dx.Interface(n1=1.0, n2=1.5, R=400 * mm), dx.Interface(n1=1.0, n2=1.5, R=-400 * mm)),
], ids=["mirror", "interface"])
def test_curved_surface_hit_from_behind(element, unfolded):
    """A surface whose frame faces along the beam is seen from behind: its curvature changes sign."""
    beam = GaussianBeam.from_waist(w0=0.5 * mm, wavelength=1064 * nm, centroid=[0.3 * mm, -0.2 * mm, 0.0, 0.0])
    behind = [(element, Frame(z=100 * mm, yaw=180 * deg))]
    front = [(unfolded, Frame(z=100 * mm))]

    out = _through(beam, behind)[element].after
    expected = _through(beam, front)[unfolded].after
    geometric = _through(dx.Ray(x=0.3 * mm, y=-0.2 * mm, wavelength=1064 * nm), behind)[element].after

    np.testing.assert_allclose(out.Q_inv, expected.Q_inv, rtol=1e-12, atol=1e-12)
    # The two results are given in different frames, so compare the directions in space.
    ray_direction = np.asarray(geometric.frame.rotation_matrix() @ geometric.direction, dtype=float)
    beam_direction = np.asarray(out.frame.rotation_matrix(), dtype=float) @ [*out.centroid[2:].real, 1.0]
    np.testing.assert_allclose(
        beam_direction[:2] / beam_direction[2], ray_direction[:2] / ray_direction[2], rtol=1e-3, atol=1e-12
    )


def test_angles_of_a_beam_frame_are_those_of_its_rotation_matrix():
    source = dx.GaussianBeam.from_waist(w0=1e-3, wavelength=1e-6, n=1.0)
    system = dx.System(source=source)
    system.add(dx.Mirror(), frame=dx.Frame(z=0.1, yaw=0.7, pitch=0.2))
    end = dx.Plane()
    system.add(end, d=0.1)
    frame = system.build().run()[end].before.frame

    again = dx.Frame(yaw=float(frame.yaw), pitch=float(frame.pitch), roll=float(frame.roll)).numeric()
    np.testing.assert_allclose(np.asarray(again.rotation_matrix()), np.asarray(frame.rotation_matrix()), atol=1e-12)
