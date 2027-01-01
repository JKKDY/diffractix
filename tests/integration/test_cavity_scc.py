"""Unit and integration tests for Tarjan SCC condensation and steady-state linear cavity solving."""

from __future__ import annotations

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import grad, jit
from diffractix.compiler.scc import condense_sccs
from diffractix.graph import Parameter
from diffractix.kernels.observables import Z_VAC
from diffractix.states import Field, GaussianBeam, ModalBeam, MomentBeam, PlaneWave, RayBundle
from diffractix.units import deg, mm, nm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _airy_rt(R1: float, R2: float, phi: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Exact Airy transmission T(phi) and reflection R(phi) for lossless cavity with phase phi."""
    r12 = np.sqrt(R1 * R2)
    denom = 1.0 + R1 * R2 - 2.0 * r12 * np.cos(phi)
    T = ((1.0 - R1) * (1.0 - R2)) / denom
    R = (R1 + R2 - 2.0 * r12 * np.cos(phi)) / denom
    return T, R


def _resonant_half_wave_length(approx_length: float, wavelength: float) -> float:
    """Return a length near ``approx_length`` satisfying ``2 * k * L + pi == 0 (mod 2*pi)``."""
    m = round(approx_length / (0.5 * wavelength))
    return m * (0.5 * wavelength) + 0.25 * wavelength


# ---------------------------------------------------------------------------
# 1. Tarjan SCC unit behavior & Fabry-Perot analytical Airy verification
# ---------------------------------------------------------------------------


def test_condense_sccs_topological_order_and_cycle_detection():
    """condense_sccs orders condensed components topologically and flags self-loops vs multi-node SCCs."""
    # Graph: 0 -> 1 <-> 2 -> 3 -> 3 (self-loop) -> 4
    node_ids = [0, 1, 2, 3, 4]
    adj = {0: [1], 1: [2], 2: [1, 3], 3: [3, 4], 4: []}
    sccs = condense_sccs(node_ids, adj)
    assert [(s.nodes, s.is_cyclic) for s in sccs] == [
        ((0,), False),
        ((1, 2), True),
        ((3,), True),
        ((4,), False),
    ]


def test_fabry_perot_airy_sweep_finesse_and_conservation():
    """Asymmetric Fabry-Perot sweep matches exact Airy T(phi), R(phi), T+R=1, peak, and FWHM finesse."""
    wl = 1064 * nm
    k = 2.0 * np.pi / wl
    R1, R2 = 0.85, 0.92
    L0 = 10 * mm
    L = Parameter(L0, name="L").variable(bounds=(L0 - wl, L0 + wl))

    ic = dx.BeamSplitter(R=R1, angle=0.0, label="IC")
    oc = dx.BeamSplitter(R=R2, angle=0.0, label="OC")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    sys = dx.System()
    src = sys.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl), label="laser")
    sys.connect(src, ic.in_a, d=5 * mm)
    sys.connect(ic.transmitted, oc.in_a, d=L)
    sys.connect(oc.reflected, ic.in_b, d=L)
    sys.connect(oc.transmitted, det_t, d=5 * mm)
    sys.connect(ic.reflected, det_r, d=5 * mm)

    sim = sys.build(record="all")
    p_in = float(sim.run().source.irradiance)

    # Sweep round-trip phase phi in [0, 2*pi] (default BS phase=pi/2 adds pi to 2*k*L)
    L_res = _resonant_half_wave_length(L0, wl)
    L_grid = np.linspace(L_res, L_res + 0.5 * wl, 129)
    T_sim = np.empty_like(L_grid)
    R_sim = np.empty_like(L_grid)
    for idx, lv in enumerate(L_grid):
        res = sim.run(np.array([lv]))
        assert res[ic].diagnostics.method == "steady_state_scc"
        assert res[oc].diagnostics.method == "steady_state_scc"
        T_sim[idx] = float(res[det_t].after.irradiance) / p_in
        R_sim[idx] = float(res[det_r].after.irradiance) / p_in

    phi_grid = 2.0 * k * L_grid + np.pi
    T_exact, R_exact = _airy_rt(R1, R2, phi_grid)
    np.testing.assert_allclose(T_sim, T_exact, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(R_sim, R_exact, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(T_sim + R_sim, 1.0, rtol=1e-11)

    # Verify resonance peak and reflection dip
    r12 = np.sqrt(R1 * R2)
    T_peak_expected = ((1.0 - R1) * (1.0 - R2)) / ((1.0 - r12) ** 2)
    R_min_expected = ((np.sqrt(R1) - np.sqrt(R2)) ** 2) / ((1.0 - r12) ** 2)
    np.testing.assert_allclose(T_sim[0], T_peak_expected, rtol=1e-9)
    np.testing.assert_allclose(R_sim[0], R_min_expected, rtol=1e-9)

    # Fine scan around resonance to measure FWHM and finesse
    phi_span = 0.25
    dL_fine = np.linspace(-phi_span / (2.0 * k), phi_span / (2.0 * k), 401)
    T_fine = np.array([
        float(sim.run(np.array([L_res + dl]))[det_t].after.irradiance) / p_in
        for dl in dL_fine
    ])
    half_val = 0.5 * (T_peak_expected + np.min(T_sim))
    above = np.where(T_fine >= half_val)[0]
    phi_fwhm_meas = 2.0 * k * (dL_fine[above[-1]] - dL_fine[above[0]])
    finesse_meas = (2.0 * np.pi) / phi_fwhm_meas
    finesse_airy = (np.pi * (R1 * R2) ** 0.25) / (1.0 - r12)
    finesse_exact = (2.0 * np.pi) / (4.0 * np.arcsin((1.0 - r12) / (2.0 * (R1 * R2) ** 0.25)))
    np.testing.assert_allclose(finesse_meas, finesse_exact, rtol=5e-3)
    np.testing.assert_allclose(finesse_meas, finesse_airy, rtol=1e-2)


def test_fabry_perot_high_finesse_macroscopic_reduced_phasor():
    """High-finesse (R=0.99, F~312) 1 m cavity preserves accuracy via reduced_phasor and shows ~100x buildup."""
    wl = 1064 * nm
    R = 0.99
    L_res = _resonant_half_wave_length(1.0, wl)
    assert abs(L_res - 1.0) < wl
    finesse = np.pi * np.sqrt(R) / (1.0 - R)
    assert 310.0 < finesse < 315.0

    L = Parameter(L_res, name="L").variable(bounds=(0.99, 1.01))
    ic = dx.BeamSplitter(R=R, angle=0.0, label="IC")
    oc = dx.BeamSplitter(R=R, angle=0.0, label="OC")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    sys = dx.System()
    src = sys.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys.connect(src, ic.in_a, d=10 * mm)
    sys.connect(ic.transmitted, oc.in_a, d=L)
    sys.connect(oc.reflected, ic.in_b, d=L)
    sys.connect(oc.transmitted, det_t, d=10 * mm)
    sys.connect(ic.reflected, det_r, d=10 * mm)

    sim = sys.build(record=[ic, det_t, det_r])

    # On resonance: ~100x circulating power buildup and T ~ 1
    res_on = sim.run(np.array([L_res]))
    p_in = float(res_on.source.irradiance)
    p_t = float(res_on[det_t].after.irradiance)
    p_r = float(res_on[det_r].after.irradiance)
    p_circ = float(res_on[ic].after.irradiance)

    np.testing.assert_allclose(p_circ / p_in, 1.0 / (1.0 - R), rtol=1e-4)
    np.testing.assert_allclose(p_t / p_in, 1.0, rtol=1e-6)
    np.testing.assert_allclose(p_r / p_in, 0.0, atol=1e-6)
    np.testing.assert_allclose(p_t + p_r, p_in, rtol=1e-10)

    # Quarter-wave detuning to anti-resonance
    res_off = sim.run(np.array([L_res + 0.25 * wl]))
    p_t_off = float(res_off[det_t].after.irradiance)
    p_r_off = float(res_off[det_r].after.irradiance)
    p_circ_off = float(res_off[ic].after.irradiance)
    np.testing.assert_allclose(p_t_off / p_in, ((1.0 - R) ** 2) / ((1.0 + R) ** 2), rtol=1e-6)
    np.testing.assert_allclose(p_circ_off / p_in, (1.0 - R) / ((1.0 + R) ** 2), rtol=1e-6)
    np.testing.assert_allclose(p_t_off + p_r_off, p_in, rtol=1e-10)


def test_fabry_perot_solver_length_slab_and_circulating_power_constraint():
    """Solver optimizes cavity length and slab refractive index with intra-cavity circulating power constraints."""
    wl = 1064 * nm
    R = 0.9

    # 1. Cavity length optimization with intra-cavity circulating power lower-bound constraint
    L_init = 10 * mm + 0.1 * wl
    L_var = Parameter(L_init, name="L").variable(bounds=(10 * mm - wl, 10 * mm + wl))
    ic = dx.BeamSplitter(R=R, angle=0.0, label="IC")
    oc = dx.BeamSplitter(R=R, angle=0.0, label="OC")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    sys = dx.System()
    src = sys.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys.connect(src, ic.in_a, d=5 * mm)
    sys.connect(ic.transmitted, oc.in_a, d=L_var)
    sys.connect(oc.reflected, ic.in_b, d=L_var)
    sys.connect(oc.transmitted, det_t, d=5 * mm)
    sys.connect(ic.reflected, det_r, d=5 * mm)

    sim = sys.build(record="all")
    p_in = float(sim.run().source.irradiance)
    expected_buildup = p_in / (1.0 - R)

    sol_peak = (
        dx.Solver(sim)
        .target(value=sim.symbolic[det_t].after.irradiance, target=p_in, scale=0.01 * p_in)
        .require(sim.symbolic[ic].after.irradiance >= 0.95 * expected_buildup)
        .solve(optimizer="scipy")
    )
    assert sol_peak.success
    res_peak = sol_peak.run()
    np.testing.assert_allclose(float(res_peak[det_t].after.irradiance), p_in, rtol=1e-4)
    np.testing.assert_allclose(float(res_peak[det_r].after.irradiance), 0.0, atol=1e-3 * p_in)
    assert float(res_peak[ic].after.irradiance) >= 0.95 * expected_buildup - 1e-6 * p_in

    # 2. Target intermediate transmission (T = 0.5) with circulating power upper bound
    sol_half = (
        dx.Solver(sim)
        .target(value=sim.symbolic[det_t].after.irradiance, target=0.5 * p_in, scale=0.01 * p_in)
        .require(sim.symbolic[ic].after.irradiance <= 0.6 * expected_buildup)
        .solve(optimizer="scipy")
    )
    assert sol_half.success
    res_half = sol_half.run()
    np.testing.assert_allclose(float(res_half[det_t].after.irradiance), 0.5 * p_in, rtol=1e-4)
    assert float(res_half[ic].after.irradiance) <= 0.6 * expected_buildup + 1e-6 * p_in

    # 3. Optimize intra-cavity Slab refractive index to lock to a specific target transmission
    n_slab = Parameter(1.45, name="n_slab").variable(bounds=(1.449, 1.451))
    slab = dx.Slab(d=1.0 * mm, n=n_slab, label="EOM_slab")
    ic_s = dx.BeamSplitter(R=0.8, angle=0.0, label="IC_s")
    oc_s = dx.BeamSplitter(R=0.8, angle=0.0, label="OC_s")
    det_ts = dx.Plane(label="det_ts")

    sys_slab = dx.System()
    s_slab = sys_slab.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys_slab.connect(s_slab, ic_s.in_a, d=5 * mm)
    sys_slab.connect(ic_s.transmitted, slab, d=5 * mm)
    sys_slab.connect(slab, oc_s.in_a, d=5 * mm)
    sys_slab.connect(oc_s.reflected, ic_s.in_b, d=11 * mm)
    sys_slab.connect(oc_s.transmitted, det_ts, d=5 * mm)

    sim_slab = sys_slab.build(record=[ic_s, det_ts])
    p_in_s = float(sim_slab.run().source.irradiance)
    t_target = 0.4 * p_in_s
    sol_slab = (
        dx.Solver(sim_slab)
        .target(value=sim_slab.symbolic[det_ts].after.irradiance, target=t_target, scale=0.01 * p_in_s)
        .solve(optimizer="scipy")
    )
    assert sol_slab.success
    res_slab = sol_slab.run()
    np.testing.assert_allclose(float(res_slab[det_ts].after.irradiance), t_target, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. Polarization & Jones cavities
# ---------------------------------------------------------------------------


def test_polarized_cavity_retarder_splitting_and_polarizer():
    """Intracavity Retarder induces birefringent resonance splitting; Polarizer selects single eigenmode."""
    wl = 1064 * nm
    k = 2.0 * np.pi / wl
    R = 0.9
    L0 = _resonant_half_wave_length(10 * mm, wl)

    # 1. Cavity with half-wave Retarder (angle=0, retardance=pi) splits x and y resonances by pi
    L_var = Parameter(L0, name="L").variable(bounds=(L0 - wl, L0 + wl))
    ic = dx.BeamSplitter(R=R, angle=0.0, label="IC")
    oc = dx.BeamSplitter(R=R, angle=0.0, label="OC")
    hwp = dx.Retarder(angle=0.0, retardance=np.pi, label="HWP")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    sys_ret = dx.System()
    s_diag = sys_ret.add_source(
        PlaneWave(kx=0.0, ky=0.0, wavelength=wl, jones=[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)])
    )
    sys_ret.connect(s_diag, ic.in_a, d=5 * mm)
    sys_ret.connect(ic.transmitted, hwp, d=0.5 * L_var)
    sys_ret.connect(hwp, oc.in_a, d=0.5 * L_var)
    sys_ret.connect(oc.reflected, ic.in_b, d=L_var)
    sys_ret.connect(oc.transmitted, det_t, d=5 * mm)
    sys_ret.connect(ic.reflected, det_r, d=5 * mm)

    sim_ret = sys_ret.build(record=[det_t, det_r])
    p_in = float(sim_ret.run().source.irradiance)

    # Sweep phase across [0, 2*pi] and check exact polarized Airy splitting + T+R=1
    L_sweep = np.linspace(L0, L0 + 0.5 * wl, 33)
    for lv in L_sweep:
        res = sim_ret.run(np.array([lv]))
        st_t = res[det_t].after
        st_r = res[det_r].after
        p_t = float(st_t.irradiance)
        p_r = float(st_r.irradiance)
        np.testing.assert_allclose(p_t + p_r, p_in, rtol=1e-10)

        phi_x = 2.0 * k * lv + np.pi
        phi_y = phi_x + np.pi
        tx_exp, _ = _airy_rt(R, R, phi_x)
        ty_exp, _ = _airy_rt(R, R, phi_y)
        # |amplitude * jones|^2 gives per-component irradiance share
        j_t = np.asarray(st_t.jones, dtype=complex)
        frac_x = float(np.abs(j_t[0]) ** 2 / np.sum(np.abs(j_t) ** 2))
        frac_y = float(np.abs(j_t[1]) ** 2 / np.sum(np.abs(j_t) ** 2))
        np.testing.assert_allclose((p_t / p_in) * frac_x, 0.5 * tx_exp, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose((p_t / p_in) * frac_y, 0.5 * ty_exp, rtol=1e-8, atol=1e-12)

    # At x-resonance (L0): transmitted field is x-dominated; shifted by wl/4: y-dominated
    res_x = sim_ret.run(np.array([L0]))
    jx = np.asarray(res_x[det_t].after.jones, dtype=complex)
    assert np.abs(jx[0]) ** 2 > 100.0 * np.abs(jx[1]) ** 2

    res_y = sim_ret.run(np.array([L0 + 0.25 * wl]))
    jy = np.asarray(res_y[det_t].after.jones, dtype=complex)
    assert np.abs(jy[1]) ** 2 > 100.0 * np.abs(jy[0]) ** 2

    # 2. Quarter-wave Retarder splits x and y resonances by pi/2 (dl = wl / 8)
    ic_q = dx.BeamSplitter(R=R, angle=0.0)
    oc_q = dx.BeamSplitter(R=R, angle=0.0)
    qwp = dx.Retarder(angle=0.0, retardance=np.pi / 2, label="QWP")
    det_tq = dx.Plane(label="det_tq")
    L_q = Parameter(L0, name="L_q").variable(bounds=(L0 - wl, L0 + wl))

    sys_q = dx.System()
    sq = sys_q.add_source(
        PlaneWave(kx=0.0, ky=0.0, wavelength=wl, jones=[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)])
    )
    sys_q.connect(sq, ic_q.in_a, d=5 * mm)
    sys_q.connect(ic_q.transmitted, qwp, d=0.5 * L_q)
    sys_q.connect(qwp, oc_q.in_a, d=0.5 * L_q)
    sys_q.connect(oc_q.reflected, ic_q.in_b, d=L_q)
    sys_q.connect(oc_q.transmitted, det_tq, d=5 * mm)

    sim_q = sys_q.build(record=[det_tq])
    # At L0 + 3*wl/8 (2*k*dL = 3*pi/2 => phi_y = phi_x + pi/2 = 0 mod 2*pi), y resonates while x is off-resonance
    res_q_x = sim_q.run(np.array([L0]))
    res_q_y = sim_q.run(np.array([L0 + 0.375 * wl]))
    jq_x = np.asarray(res_q_x[det_tq].after.jones, dtype=complex)
    jq_y = np.asarray(res_q_y[det_tq].after.jones, dtype=complex)
    assert np.abs(jq_x[0]) ** 2 > 100.0 * np.abs(jq_x[1]) ** 2
    assert np.abs(jq_y[1]) ** 2 > 100.0 * np.abs(jq_y[0]) ** 2

    # 3. Intracavity Polarizer at angle=0 transmits x-component cleanly on resonance and absorbs y-component
    ic_p = dx.BeamSplitter(R=0.8, angle=0.0)
    oc_p = dx.BeamSplitter(R=0.8, angle=0.0)
    pol = dx.Polarizer(angle=0.0, label="Pol_H")
    det_tp = dx.Plane(label="det_tp")
    det_rp = dx.Plane(label="det_rp")

    sys_pol = dx.System()
    sp = sys_pol.add_source(
        PlaneWave(kx=0.0, ky=0.0, wavelength=wl, jones=[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)])
    )
    sys_pol.connect(sp, ic_p.in_a, d=5 * mm)
    sys_pol.connect(ic_p.transmitted, pol, d=0.5 * L0)
    sys_pol.connect(pol, oc_p.in_a, d=0.5 * L0)
    sys_pol.connect(oc_p.reflected, ic_p.in_b, d=L0)
    sys_pol.connect(oc_p.transmitted, det_tp, d=5 * mm)
    sys_pol.connect(ic_p.reflected, det_rp, d=5 * mm)

    res_pol = sys_pol.build(record=[det_tp, det_rp]).run()
    p_tp = float(res_pol[det_tp].after.irradiance)
    p_rp = float(res_pol[det_rp].after.irradiance)
    # Only the x-polarized half (0.5 * P_in) survives the intracavity polarizer and resonates (T_x = 1)
    np.testing.assert_allclose(p_tp, 0.5 * p_in, rtol=1e-8)
    # Uncoupled y-component reflects off IC immediately (0.5 * R * P_in), while resonant x has 0 reflection
    np.testing.assert_allclose(p_rp, 0.5 * 0.8 * p_in, rtol=1e-8)
    assert p_tp + p_rp < p_in
    jp = np.asarray(res_pol[det_tp].after.jones, dtype=complex)
    assert abs(jp[1]) < 1e-12


# ---------------------------------------------------------------------------
# 3. 3-mirror & 4-mirror ring cavities (3D geometry & closure)
# ---------------------------------------------------------------------------


def test_ring_cavities_3_mirror_and_4_mirror_closure_and_airy():
    """3-mirror triangular and 4-mirror square ring cavities verify 3D closure, Airy resonance, and T+R=1."""
    wl = 1064 * nm
    k = 2.0 * np.pi / wl

    # 1. 3-mirror equilateral triangular ring with IC + OC + M1 and auto-solved closing distance d=None
    L_tri = 60 * mm
    R1, R2 = 0.85, 0.92
    ic3 = dx.BeamSplitter(R=R1, angle=-30 * deg, label="IC3")
    oc3 = dx.BeamSplitter(R=R2, angle=30 * deg, label="OC3")
    m1 = dx.Mirror(label="M1")
    det3_t = dx.Plane(label="det3_t")
    det3_r = dx.Plane(label="det3_r")

    sys3 = dx.System()
    s3 = sys3.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys3.connect(s3, ic3.in_a, d=20 * mm)
    sys3.connect(ic3.transmitted, oc3.in_a, d=L_tri)
    sys3.connect(oc3.reflected, m1, d=L_tri, angle=30 * deg)
    sys3.connect(m1, ic3.in_b)  # Auto-solve closing distance d=None
    sys3.connect(oc3.transmitted, det3_t, d=10 * mm)
    sys3.connect(ic3.reflected, det3_r, d=10 * mm)

    res3 = sys3.build(record="all").run()
    p3_in = float(res3.source.irradiance)
    p3_t = float(res3[det3_t].after.irradiance)
    p3_r = float(res3[det3_r].after.irradiance)
    np.testing.assert_allclose(p3_t + p3_r, p3_in, rtol=1e-10)
    # Single Mirror adds pi phase, cancelling the pi phase from r_ab(IC)*r_ba(OC) => net phase shift = 0
    t3_exp, r3_exp = _airy_rt(R1, R2, k * 3.0 * L_tri)
    np.testing.assert_allclose(p3_t / p3_in, t3_exp, rtol=1e-8)
    np.testing.assert_allclose(p3_r / p3_in, r3_exp, rtol=1e-8)

    # Check 3D positions form an equilateral triangle of side L_tri
    pos_ic3 = np.asarray(res3.stage(ic3).frame.position(), dtype=float)
    pos_oc3 = np.asarray(res3.stage(oc3).frame.position(), dtype=float)
    pos_m1 = np.asarray(res3.stage(m1).frame.position(), dtype=float)
    np.testing.assert_allclose(np.linalg.norm(pos_oc3 - pos_ic3), L_tri, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(pos_m1 - pos_oc3), L_tri, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(pos_ic3 - pos_m1), L_tri, rtol=1e-12)

    # 2. 4-mirror square ring cavity (IC -> M1 -> OC -> M2 -> IC) verifying 3D square geometry & Airy sweep
    L_sq = 50 * mm
    d_cell = 10 * mm
    n_ring = Parameter(1.0, name="n_ring").variable(bounds=(1.0, 1.0 + 2.0 * wl / d_cell))
    R4_1, R4_2 = 0.9, 0.8
    ic4 = dx.BeamSplitter(R=R4_1, angle=-45 * deg, label="IC4")
    m4_1 = dx.Mirror(label="M4_1")
    oc4 = dx.BeamSplitter(R=R4_2, angle=45 * deg, label="OC4")
    m4_2 = dx.Mirror(label="M4_2")
    det4_t = dx.Plane(label="det4_t")
    det4_r = dx.Plane(label="det4_r")

    leg_cell = dx.Segment(label="ring_phase_cell")
    leg_cell.add(dx.Space(d=d_cell, n=n_ring))
    leg_cell.add(dx.Space(d=L_sq - d_cell, n=1.0))

    sys4 = dx.System()
    s4 = sys4.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys4.connect(s4, ic4.in_a, d=15 * mm)
    sys4.connect(ic4.transmitted, m4_1, d=L_sq, angle=45 * deg)
    sys4.connect(m4_1, leg_cell)
    sys4.connect(leg_cell, oc4.in_a)
    sys4.connect(oc4.reflected, m4_2, d=L_sq, angle=45 * deg)
    sys4.connect(m4_2, ic4.in_b, d=L_sq)
    sys4.connect(oc4.transmitted, det4_t, d=10 * mm)
    sys4.connect(ic4.reflected, det4_r, d=10 * mm)

    sim4 = sys4.build(record="all")
    res4_0 = sim4.run()
    p4_in = float(res4_0.source.irradiance)

    # Verify exact 3D square coordinates of the 4 cavity elements
    p_ic4 = np.asarray(res4_0.stage(ic4).frame.position(), dtype=float)
    p_m41 = np.asarray(res4_0.stage(m4_1).frame.position(), dtype=float)
    p_oc4 = np.asarray(res4_0.stage(oc4).frame.position(), dtype=float)
    p_m42 = np.asarray(res4_0.stage(m4_2).frame.position(), dtype=float)
    np.testing.assert_allclose(p_ic4, [0.0, 0.0, 15 * mm], atol=1e-12)
    np.testing.assert_allclose(p_m41, [0.0, 0.0, 15 * mm + L_sq], atol=1e-12)
    np.testing.assert_allclose(p_oc4, [-L_sq, 0.0, 15 * mm + L_sq], atol=1e-12)
    np.testing.assert_allclose(p_m42, [-L_sq, 0.0, 15 * mm], atol=1e-12)

    # Sweep ring round-trip phase over a full 2*pi period via n_ring
    for nv in np.linspace(1.0, 1.0 + wl / d_cell, 17):
        r4 = sim4.run(np.array([nv]))
        assert r4[m4_1].diagnostics.method == "steady_state_scc"
        pt = float(r4[det4_t].after.irradiance)
        pr = float(r4[det4_r].after.irradiance)
        opl_ring = 4.0 * L_sq + (nv - 1.0) * d_cell
        t4_exp, r4_exp = _airy_rt(R4_1, R4_2, k * opl_ring + np.pi)
        np.testing.assert_allclose(pt / p4_in, t4_exp, rtol=1e-8)
        np.testing.assert_allclose(pr / p4_in, r4_exp, rtol=1e-8)
        np.testing.assert_allclose(pt + pr, p4_in, rtol=1e-10)


# ---------------------------------------------------------------------------
# 4. Coupled cavities & Power-Recycled Michelson (multi-loop SCC)
# ---------------------------------------------------------------------------


def test_three_mirror_coupled_cavity_mode_splitting():
    """3-mirror coupled Fabry-Perot (2 coupled loops in 1 SCC) conserves energy and exhibits mode splitting."""
    wl = 1064 * nm
    k = 2.0 * np.pi / wl
    R_ext = 0.9
    R_mid = 0.92
    L0 = _resonant_half_wave_length(10 * mm, wl)
    L = Parameter(L0, name="L").variable(bounds=(L0 - wl, L0 + wl))

    m1 = dx.BeamSplitter(R=R_ext, angle=0.0, label="M1")
    m2 = dx.BeamSplitter(R=R_mid, angle=0.0, label="M2")
    m3 = dx.BeamSplitter(R=R_ext, angle=0.0, label="M3")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    sys = dx.System()
    src = sys.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys.connect(src, m1.in_a, d=5 * mm)
    sys.connect(m1.transmitted, m2.in_a, d=L)
    sys.connect(m2.reflected, m1.in_b, d=L)
    sys.connect(m2.transmitted, m3.in_a, d=L)
    sys.connect(m3.reflected, m2.in_b, d=L)
    sys.connect(m3.transmitted, det_t, d=5 * mm)
    sys.connect(m1.reflected, det_r, d=5 * mm)

    sim = sys.build(record=[m1, m2, m3, det_t, det_r])
    p_in = float(sim.run().source.irradiance)

    # Sweep around the uncoupled resonance L0 across +-0.04 * wl (fine enough to resolve split peaks)
    dL_grid = np.linspace(-0.04 * wl, 0.04 * wl, 201)
    T_vals = np.empty_like(dL_grid)
    R_vals = np.empty_like(dL_grid)

    # Exact 3-mirror analytical transfer for symmetric coupled cavities (r_ab = r_ba = i*sqrt(R))
    t_e, r_e = np.sqrt(1.0 - R_ext), 1j * np.sqrt(R_ext)
    t_m, r_m = np.sqrt(1.0 - R_mid), 1j * np.sqrt(R_mid)
    for idx, dl in enumerate(dL_grid):
        lv = L0 + dl
        res = sim.run(np.array([lv]))
        assert res[m2].diagnostics.method == "steady_state_scc"
        pt = float(res[det_t].after.irradiance) / p_in
        pr = float(res[det_r].after.irradiance) / p_in
        T_vals[idx] = pt
        R_vals[idx] = pr
        np.testing.assert_allclose(pt + pr, 1.0, rtol=1e-10)

        p = np.exp(1j * k * lv)
        # Coupled 2-loop steady-state solution for a = [m1_t, m2_t, m3_t, m1_r, m2_r, m3_r]
        # Eliminating internal amplitudes: t_tot = t_e^2 * t_m * p^2 / ((1 - r_e*r_m*p^2)^2 - r_e^2 * t_m^2 * p^4)
        denom = (1.0 - r_e * r_m * p * p) ** 2 - (r_e * r_e * t_m * t_m * (p ** 4))
        t_ana = (t_e * t_e * t_m * p * p) / denom
        np.testing.assert_allclose(pt, np.abs(t_ana) ** 2, rtol=1e-8)

    # Mode splitting check: central uncoupled resonance (dl=0) is a local dip,
    # flanked by two symmetric unit-transmission peaks on left and right.
    center_idx = len(dL_grid) // 2
    assert T_vals[center_idx] < 0.2
    left_peak = np.max(T_vals[:center_idx])
    right_peak = np.max(T_vals[center_idx + 1 :])
    assert left_peak > 0.99
    assert right_peak > 0.99
    np.testing.assert_allclose(left_peak, right_peak, rtol=1e-4)


def test_power_recycled_michelson_dark_port_lock_and_solver():
    """Power-recycled Michelson builds up ~38x circulating power at dark-port lock and optimizes via Solver."""
    wl = 1064 * nm
    R_prm = 0.9
    m_arm = round((80 * mm) / (0.5 * wl))
    L1 = m_arm * (0.5 * wl)
    L2_lock = L1 + 0.25 * wl
    m_prc = round((20 * mm) / (0.5 * wl))
    d_prc_lock = m_prc * (0.5 * wl) + 0.125 * wl

    def _build_prm(d_prc_val, L2_val):
        prm = dx.BeamSplitter(R=R_prm, angle=0.0, label="PRM")
        bs = dx.BeamSplitter(R=0.5, angle=np.pi / 4, label="BS")
        bs_ret = bs.reverse()
        m1 = dx.Mirror(label="M1")
        m2 = dx.Mirror(label="M2")
        det_dark = dx.Plane(label="det_dark")
        det_refl = dx.Plane(label="det_refl")

        arm1 = dx.Segment().add(m1, d=L1, angle=0.0).add(dx.Space(d=L1))
        arm2 = dx.Segment().add(m2, d=L2_val, angle=0.0).add(dx.Space(d=L2_val))

        sys = dx.System()
        s = sys.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
        sys.connect(s, prm.in_a, d=20 * mm)
        sys.connect(prm.transmitted, bs.in_a, d=d_prc_val)
        sys.connect(bs.transmitted, arm1)
        sys.connect(bs.reflected, arm2)
        sys.connect(arm1, bs_ret.in_a)
        sys.connect(arm2, bs_ret.in_b)
        sys.connect(bs_ret.reflected, det_dark, d=20 * mm)
        sys.connect(bs_ret.transmitted, prm.in_b, d=d_prc_val)
        sys.connect(prm.reflected, det_refl, d=20 * mm)
        return sys, prm, det_dark, det_refl

    # 1. Exact analytical dark-port & recycling cavity resonance lock
    sys_lock, prm_lock, dd_lock, dr_lock = _build_prm(d_prc_lock, L2_lock)
    res_lock = sys_lock.build(record=[prm_lock, dd_lock, dr_lock]).run()
    p_in = float(res_lock.source.irradiance)
    p_dark = float(res_lock[dd_lock].after.irradiance)
    p_refl = float(res_lock[dr_lock].after.irradiance)
    p_circ = float(res_lock[prm_lock].after.irradiance)

    expected_buildup = (1.0 + np.sqrt(R_prm)) / (1.0 - np.sqrt(R_prm))
    np.testing.assert_allclose(p_dark / p_in, 0.0, atol=1e-10)
    np.testing.assert_allclose(p_refl / p_in, 1.0, rtol=1e-10)
    np.testing.assert_allclose(p_circ / p_in, expected_buildup, rtol=1e-6)

    # 2. Solver starting detuned optimizes d_prc and L2 to lock dark port and maximize recycling buildup
    d_prc_var = Parameter(d_prc_lock + 0.06 * wl, name="d_prc").variable(
        bounds=(d_prc_lock - 0.5 * wl, d_prc_lock + 0.5 * wl)
    )
    L2_var = Parameter(L2_lock - 0.06 * wl, name="L2").variable(
        bounds=(L2_lock - 0.5 * wl, L2_lock + 0.5 * wl)
    )
    sys_opt, prm_opt, dd_opt, dr_opt = _build_prm(d_prc_var, L2_var)
    sim_opt = sys_opt.build(record=[prm_opt, dd_opt, dr_opt])

    sol = (
        dx.Solver(sim_opt)
        .target(value=sim_opt.symbolic[dd_opt].after.irradiance, target=0.0, scale=0.01 * p_in)
        .target(
            value=sim_opt.symbolic[prm_opt].after.irradiance,
            target=expected_buildup * p_in,
            scale=0.1 * expected_buildup * p_in,
        )
        .solve(optimizer="scipy")
    )
    assert sol.success
    res_opt = sol.run()
    p_d_opt = float(res_opt[dd_opt].after.irradiance)
    p_r_opt = float(res_opt[dr_opt].after.irradiance)
    p_c_opt = float(res_opt[prm_opt].after.irradiance)
    np.testing.assert_allclose(p_d_opt + p_r_opt, p_in, rtol=1e-10)
    assert p_d_opt < 1e-3 * p_in
    assert p_c_opt / p_in > 0.99 * expected_buildup


def test_sequential_uncoupled_cavities_independent_sccs():
    """Two sequential uncoupled cavities condense into two independent SCCs whose transmissions multiply."""
    wl = 1064 * nm
    k = 2.0 * np.pi / wl
    R1, R2 = 0.8, 0.88
    L1 = 15 * mm + 0.1 * wl
    L2 = 25 * mm + 0.18 * wl

    c1_ic = dx.BeamSplitter(R=R1, angle=0.0, label="C1_IC")
    c1_oc = dx.BeamSplitter(R=R1, angle=0.0, label="C1_OC")
    c2_ic = dx.BeamSplitter(R=R2, angle=0.0, label="C2_IC")
    c2_oc = dx.BeamSplitter(R=R2, angle=0.0, label="C2_OC")
    det_c1_r = dx.Plane(label="det_c1_r")
    det_c2_r = dx.Plane(label="det_c2_r")
    det_c2_t = dx.Plane(label="det_c2_t")
    downstream = dx.Space(d=30 * mm, label="downstream")

    sys = dx.System()
    src = sys.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys.connect(src, c1_ic.in_a, d=10 * mm)
    sys.connect(c1_ic.transmitted, c1_oc.in_a, d=L1)
    sys.connect(c1_oc.reflected, c1_ic.in_b, d=L1)
    sys.connect(c1_ic.reflected, det_c1_r, d=10 * mm)
    sys.connect(c1_oc.transmitted, c2_ic.in_a, d=20 * mm)
    sys.connect(c2_ic.transmitted, c2_oc.in_a, d=L2)
    sys.connect(c2_oc.reflected, c2_ic.in_b, d=L2)
    sys.connect(c2_ic.reflected, det_c2_r, d=10 * mm)
    sys.connect(c2_oc.transmitted, downstream, d=10 * mm)
    sys.connect(downstream, det_c2_t, d=0.0)

    res = sys.build(record="all").run()
    p_in = float(res.source.irradiance)
    p_r1 = float(res[det_c1_r].after.irradiance)
    p_r2 = float(res[det_c2_r].after.irradiance)
    p_t2 = float(res[det_c2_t].after.irradiance)

    T1_exp, R1_exp = _airy_rt(R1, R1, 2.0 * k * L1 + np.pi)
    T2_exp, R2_exp = _airy_rt(R2, R2, 2.0 * k * L2 + np.pi)

    np.testing.assert_allclose(p_r1 / p_in, R1_exp, rtol=1e-9)
    np.testing.assert_allclose(p_r2 / p_in, T1_exp * R2_exp, rtol=1e-9)
    np.testing.assert_allclose(p_t2 / p_in, T1_exp * T2_exp, rtol=1e-9)
    np.testing.assert_allclose(p_r1 + p_r2 + p_t2, p_in, rtol=1e-10)
    assert res[c1_ic].diagnostics.method == "steady_state_scc"
    assert res[c2_ic].diagnostics.method == "steady_state_scc"


# ---------------------------------------------------------------------------
# 5. Coherence & multi-source inside cavities
# ---------------------------------------------------------------------------


def test_cavity_multi_source_incoherent_vs_coherent():
    """Incoherent sources entering opposite cavity ports add powers; coherent sources interfere."""
    wl = 1064 * nm
    L = 10 * mm
    g_a = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    g_b = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)

    # 1. Validation: distinct coherence_id requires escalate=True; incoherent PlaneWaves are rejected
    for src_a, src_b, esc in (
        (g_a, g_b, False),
        (PlaneWave(kx=0.0, ky=0.0, wavelength=wl), PlaneWave(kx=0.0, ky=0.0, wavelength=wl), True),
    ):
        ic_v = dx.BeamSplitter(R=0.8, angle=0.0)
        oc_v = dx.BeamSplitter(R=0.8, angle=0.0)
        sys_v = dx.System()
        sa_v = sys_v.add_source(src_a, frame=dx.Frame.identity(), coherence_id="A")
        sb_v = sys_v.add_source(src_b, frame=dx.Frame(z=L + 5 * mm, yaw=np.pi), coherence_id="B")
        sys_v.connect(sa_v, ic_v.in_a, d=0.0)
        sys_v.connect(ic_v.transmitted, oc_v.in_a, d=L)
        sys_v.connect(oc_v.reflected, ic_v.in_b, d=L)
        sys_v.connect(sb_v, oc_v.in_b, d=5 * mm)
        with pytest.raises(dx.SystemValidationError):
            sys_v.build(escalate=esc)

    # 2. Opposite-port GaussianBeam injection: single A, single B, incoherent A+B, coherent A+B
    def _run_two_port(use_a: bool, use_b: bool, coh_a: str = "A", coh_b: str = "B", amp_b: complex = 1.0):
        ic = dx.BeamSplitter(R=0.8, angle=0.0)
        oc = dx.BeamSplitter(R=0.8, angle=0.0)
        det_t = dx.Plane(label="det_t")
        det_r = dx.Plane(label="det_r")
        sys = dx.System()
        if use_a:
            sa = sys.add_source(g_a, frame=dx.Frame.identity(), coherence_id=coh_a)
            sys.connect(sa, ic.in_a, d=0.0)
        if use_b:
            gb_amp = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl, amplitude=amp_b)
            sb = sys.add_source(gb_amp, frame=dx.Frame(z=L + 5 * mm, yaw=np.pi), coherence_id=coh_b)
            sys.connect(sb, oc.in_b, d=5 * mm)
        sys.connect(ic.transmitted, oc.in_a, d=L)
        sys.connect(oc.reflected, ic.in_b, d=L)
        sys.connect(oc.transmitted, det_t, d=5 * mm)
        sys.connect(ic.reflected, det_r, d=5 * mm)
        res = sys.build(escalate=True, record=[det_t, det_r]).run()
        st_t = res[det_t].after
        st_r = res[det_r].after
        pt = float(st_t.power)
        pr = float(st_r.power)
        if not isinstance(st_t, Field):
            pt = pt / (2.0 * Z_VAC)
            pr = pr / (2.0 * Z_VAC)
        return st_t, pt, pr

    _, pA_t, pA_r = _run_two_port(True, False)
    _, pB_t, pB_r = _run_two_port(False, True)

    st_inc, p_inc_t, p_inc_r = _run_two_port(True, True, coh_a="A", coh_b="B")
    assert isinstance(st_inc, Field)
    assert st_inc.psi.shape[0] == 2
    assert st_inc.coherence_ids == ("A", "B")
    np.testing.assert_allclose(p_inc_t, pA_t + pB_t, rtol=1e-6)
    np.testing.assert_allclose(p_inc_r, pA_r + pB_r, rtol=1e-6)

    # Coherent sources with opposite phases interfere and redistribute power between det_t and det_r
    _, p_coh_plus_t, p_coh_plus_r = _run_two_port(True, True, coh_a="A", coh_b="A", amp_b=1.0)
    _, p_coh_minus_t, p_coh_minus_r = _run_two_port(True, True, coh_a="A", coh_b="A", amp_b=-1.0)
    assert abs(p_coh_plus_t - p_coh_minus_t) > 0.2 * (pA_t + pB_t)
    np.testing.assert_allclose(p_coh_plus_t + p_coh_plus_r, p_inc_t + p_inc_r, rtol=1e-6)
    np.testing.assert_allclose(p_coh_minus_t + p_coh_minus_r, p_inc_t + p_inc_r, rtol=1e-6)


# ---------------------------------------------------------------------------
# 6. GaussianBeam & ModalBeam cavities
# ---------------------------------------------------------------------------


def test_gaussian_cavity_gouy_phase_resonance_shift():
    """Mode-matched GaussianBeam cavity exhibits exact Gouy phase resonance shift relative to PlaneWave."""
    wl = 1064 * nm
    R = 0.9
    L_pw = _resonant_half_wave_length(50 * mm, wl)
    # Choose z_r = L_pw / 2 => f = L_pw / 2 mode-matches waist at IC & OC with round-trip Gouy phase = pi
    z_r = 0.5 * L_pw
    w0 = np.sqrt(z_r * wl / np.pi)
    f_match = 0.25 * L_pw + (z_r * z_r) / L_pw

    def _run_gauss_lens_cavity(L_val: float) -> tuple[float, float]:
        g = GaussianBeam.from_waist(w0=w0, wavelength=wl)
        ic = dx.BeamSplitter(R=R, angle=0.0, label="IC")
        oc = dx.BeamSplitter(R=R, angle=0.0, label="OC")
        l1 = dx.ThinLens(f=f_match, label="L1")
        l2 = dx.ThinLens(f=f_match, label="L2")
        det_t = dx.Plane(label="det_t")
        det_r = dx.Plane(label="det_r")

        sys = dx.System()
        s = sys.add_source(g)
        sys.connect(s, ic.in_a, d=0.0)
        sys.connect(ic.transmitted, l1, d=0.5 * L_val)
        sys.connect(l1, oc.in_a, d=0.5 * L_val)
        sys.connect(oc.reflected, l2, d=0.5 * L_val)
        sys.connect(l2, ic.in_b, d=0.5 * L_val)
        sys.connect(oc.transmitted, det_t, d=0.0)
        sys.connect(ic.reflected, det_r, d=0.0)

        res = sys.build(escalate=False, record=[det_t, det_r]).run()
        assert isinstance(res[det_t].after, GaussianBeam)
        p_in = float(res.source.power)
        return float(res[det_t].after.power) / p_in, float(res[det_r].after.power) / p_in

    # At PlaneWave resonance L_pw, GaussianBeam is shifted by Gouy phase pi -> anti-resonant!
    t_at_pw, r_at_pw = _run_gauss_lens_cavity(L_pw)
    t_anti_exp, r_anti_exp = _airy_rt(R, R, np.pi)
    np.testing.assert_allclose(t_at_pw, t_anti_exp, rtol=1e-6)
    np.testing.assert_allclose(r_at_pw, r_anti_exp, rtol=1e-6)

    # Shifting cavity length by wl/4 compensates the pi Gouy phase -> exact Gaussian resonance (T = 1)!
    t_at_gouy, r_at_gouy = _run_gauss_lens_cavity(L_pw + 0.25 * wl)
    np.testing.assert_allclose(t_at_gouy, 1.0, rtol=1e-5)
    np.testing.assert_allclose(r_at_gouy, 0.0, atol=1e-5)
    np.testing.assert_allclose(t_at_gouy + r_at_gouy, 1.0, rtol=1e-8)

    # Also verify mode-matched plano-concave Gaussian + curved Mirror cavity conserves power and builds up at Gouy shift
    z_r_pc = L_pw
    w0_pc = np.sqrt(z_r_pc * wl / np.pi)
    R_curv = L_pw + (z_r_pc * z_r_pc) / L_pw  # 2 * L_pw => round-trip Gouy phase = pi/2
    g_pc = GaussianBeam.from_waist(w0=w0_pc, wavelength=wl)

    def _run_plano_concave(L_val: float) -> float:
        ic_pc = dx.BeamSplitter(R=R, angle=0.0)
        m_end = dx.Mirror(R=R_curv)
        det_rpc = dx.Plane(label="det_rpc")
        sys_pc = dx.System()
        spc = sys_pc.add_source(g_pc)
        sys_pc.connect(spc, ic_pc.in_a, d=0.0)
        sys_pc.connect(ic_pc.transmitted, m_end, d=L_val)
        sys_pc.connect(m_end, ic_pc.in_b, d=L_val)
        sys_pc.connect(ic_pc.reflected, det_rpc, d=10 * mm)
        res_pc = sys_pc.build(record=[ic_pc, det_rpc]).run()
        np.testing.assert_allclose(float(res_pc[det_rpc].after.power), float(res_pc.source.power), rtol=1e-6)
        return float(res_pc[ic_pc].after.power) / float(res_pc.source.power)

    # In plano-concave cavity (1 BS + 1 Mirror), BS adds +pi/2 and Gouy phase (z_r=L_pw) subtracts pi/2 => net shift=0.
    # At L_pw (2*k*L_pw = pi) it is anti-resonant; shifting by wl/4 hits exact circulating resonance (~38x).
    circ_pw = _run_plano_concave(L_pw)
    circ_gouy = _run_plano_concave(L_pw + 0.25 * wl)
    assert circ_gouy > 100.0 * circ_pw
    np.testing.assert_allclose(circ_gouy, (1.0 + np.sqrt(R)) / (1.0 - np.sqrt(R)), rtol=1e-4)


def test_gaussian_mode_mismatched_rejection_and_escalation():
    """Mode-mismatched flat-flat Gaussian cavity raises SystemValidationError(escalate=False) and escalates to ModalBeam."""
    wl = 1064 * nm
    g = GaussianBeam.from_waist(w0=0.2 * mm, wavelength=wl)
    ic = dx.BeamSplitter(R=0.9, angle=0.0)
    oc = dx.BeamSplitter(R=0.9, angle=0.0)
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    sys = dx.System()
    s = sys.add_source(g)
    sys.connect(s, ic.in_a, d=0.0)
    sys.connect(ic.transmitted, oc.in_a, d=50 * mm)
    sys.connect(oc.reflected, ic.in_b, d=50 * mm)
    sys.connect(oc.transmitted, det_t, d=10 * mm)
    sys.connect(ic.reflected, det_r, d=10 * mm)

    with pytest.raises(dx.SystemValidationError, match="ModalBeam"):
        sys.build(escalate=False)

    res = sys.build(escalate=True, record=[det_t, det_r]).run()
    assert isinstance(res[det_t].after, ModalBeam)
    assert isinstance(res[det_r].after, ModalBeam)
    p_t = float(res[det_t].after.power)
    p_r = float(res[det_r].after.power)
    assert np.isfinite(p_t) and p_t > 0.0
    np.testing.assert_allclose(p_t + p_r, float(res.source.power), rtol=1e-3)


def test_modal_beam_hg_and_lg_cavities_with_lens_aperture_and_ad():
    """ModalBeam HG and LG cavities verify higher-order transverse mode Gouy resonance, Aperture loss, and AD gradients."""
    wl = 1064 * nm
    R = 0.9
    L_pw = _resonant_half_wave_length(50 * mm, wl)
    z_r = 0.5 * L_pw
    w0 = np.sqrt(z_r * wl / np.pi)
    f_match = 0.25 * L_pw + (z_r * z_r) / L_pw

    # 1. HG_{0,0}, HG_{1,0}, HG_{1,1} in mode-matched ThinLens cavity:
    # Single-mode round-trip Gouy phase is pi*(m+n+1) => HG_{1,0} (2*pi) resonates at L_pw while HG_{0,0} & HG_{1,1} resonate at L_pw + wl/4
    def _run_hg(mx: int, my: int, L_val: float) -> tuple[float, float]:
        mb = ModalBeam.hg(mx, my, w0=w0, wavelength=wl, max_order=2)
        ic = dx.BeamSplitter(R=R, angle=0.0)
        oc = dx.BeamSplitter(R=R, angle=0.0)
        l1 = dx.ThinLens(f=f_match)
        l2 = dx.ThinLens(f=f_match)
        det_t = dx.Plane(label="det_t")
        det_r = dx.Plane(label="det_r")
        sys = dx.System()
        s = sys.add_source(mb)
        sys.connect(s, ic.in_a, d=0.0)
        sys.connect(ic.transmitted, l1, d=0.5 * L_val)
        sys.connect(l1, oc.in_a, d=0.5 * L_val)
        sys.connect(oc.reflected, l2, d=0.5 * L_val)
        sys.connect(l2, ic.in_b, d=0.5 * L_val)
        sys.connect(oc.transmitted, det_t, d=0.0)
        sys.connect(ic.reflected, det_r, d=0.0)
        res = sys.build(record=[det_t, det_r]).run()
        assert isinstance(res[det_t].after, ModalBeam)
        p_in = float(res.source.power)
        return float(res[det_t].after.power) / p_in, float(res[det_r].after.power) / p_in

    t00_pw, r00_pw = _run_hg(0, 0, L_pw)
    t10_pw, r10_pw = _run_hg(1, 0, L_pw)
    t11_pw, r11_pw = _run_hg(1, 1, L_pw)
    np.testing.assert_allclose(t10_pw, 1.0, rtol=1e-6)
    assert t00_pw < 0.01 and t11_pw < 0.01
    np.testing.assert_allclose(t10_pw + r10_pw, 1.0, rtol=1e-8)

    t00_sh, _ = _run_hg(0, 0, L_pw + 0.25 * wl)
    t10_sh, _ = _run_hg(1, 0, L_pw + 0.25 * wl)
    t11_sh, _ = _run_hg(1, 1, L_pw + 0.25 * wl)
    np.testing.assert_allclose(t00_sh, 1.0, rtol=1e-5)
    np.testing.assert_allclose(t11_sh, 1.0, rtol=1e-5)
    assert t10_sh < 0.01

    # 2. LG_{0,1} (order 2p+|l| = 1 => Gouy factor 2*pi at L_pw) in mode-matched ThinLens cavity + Aperture cavity
    mb_lg = ModalBeam.lg(0, 1, w0=w0, wavelength=wl, max_order=3)
    ic_l = dx.BeamSplitter(R=R, angle=0.0)
    oc_l = dx.BeamSplitter(R=R, angle=0.0)
    l1_l = dx.ThinLens(f=f_match)
    l2_l = dx.ThinLens(f=f_match)
    det_lg = dx.Plane(label="det_lg")
    det_lg_r = dx.Plane(label="det_lg_r")
    sys_lg = dx.System()
    s_lg = sys_lg.add_source(mb_lg)
    sys_lg.connect(s_lg, ic_l.in_a, d=0.0)
    sys_lg.connect(ic_l.transmitted, l1_l, d=0.5 * L_pw)
    sys_lg.connect(l1_l, oc_l.in_a, d=0.5 * L_pw)
    sys_lg.connect(oc_l.reflected, l2_l, d=0.5 * L_pw)
    sys_lg.connect(l2_l, ic_l.in_b, d=0.5 * L_pw)
    sys_lg.connect(oc_l.transmitted, det_lg, d=0.0)
    sys_lg.connect(ic_l.reflected, det_lg_r, d=0.0)
    res_lg = sys_lg.build(record=[det_lg, det_lg_r]).run()
    assert isinstance(res_lg[det_lg].after, ModalBeam)
    np.testing.assert_allclose(float(res_lg[det_lg].after.power), float(res_lg.source.power), rtol=1e-6)
    np.testing.assert_allclose(
        float(res_lg[det_lg].after.power) + float(res_lg[det_lg_r].after.power),
        float(res_lg.source.power),
        rtol=1e-8,
    )

    # LG_{0,1} cavity with intracavity Aperture (triggers LG->HG quadrature mask path)
    mb_lg_ap = ModalBeam.lg(0, 1, w0=0.4 * mm, wavelength=wl, max_order=3)
    ic_ap = dx.BeamSplitter(R=0.85, angle=0.0)
    oc_ap = dx.BeamSplitter(R=0.85, angle=0.0)
    ap = dx.Aperture(radius=1.2 * mm)
    det_ap = dx.Plane(label="det_ap")
    sys_ap = dx.System()
    s_ap = sys_ap.add_source(mb_lg_ap)
    sys_ap.connect(s_ap, ic_ap.in_a, d=0.0)
    sys_ap.connect(ic_ap.transmitted, ap, d=10 * mm)
    sys_ap.connect(ap, oc_ap.in_a, d=10 * mm)
    sys_ap.connect(oc_ap.reflected, ic_ap.in_b, d=20 * mm)
    sys_ap.connect(oc_ap.transmitted, det_ap, d=5 * mm)
    res_ap = sys_ap.build(record=[det_ap]).run()
    assert isinstance(res_ap[det_ap].after, ModalBeam)
    assert 0.0 < float(res_ap[det_ap].after.power) < float(res_ap.source.power)

    # 3. Finite & accurate AD gradients for ModalBeam HG_{1,0} and LG_{0,1} w.r.t. cavity length L and lens focal length f
    for beam_ad in (
        ModalBeam.hg(1, 0, w0=w0, wavelength=wl, max_order=2),
        ModalBeam.lg(0, 1, w0=w0, wavelength=wl, max_order=2),
    ):
        L_ad = Parameter(L_pw + 0.08 * wl, name="L_ad").variable()
        f_ad = Parameter(f_match, name="f_ad").variable()
        ic_m = dx.BeamSplitter(R=R, angle=0.0)
        oc_m = dx.BeamSplitter(R=R, angle=0.0)
        l1_m = dx.ThinLens(f=f_ad)
        l2_m = dx.ThinLens(f=f_ad)
        det_m = dx.Plane(label="det_m")
        sys_m = dx.System()
        sm = sys_m.add_source(beam_ad)
        sys_m.connect(sm, ic_m.in_a, d=0.0)
        sys_m.connect(ic_m.transmitted, l1_m, d=0.5 * L_ad)
        sys_m.connect(l1_m, oc_m.in_a, d=0.5 * L_ad)
        sys_m.connect(oc_m.reflected, l2_m, d=0.5 * L_ad)
        sys_m.connect(l2_m, ic_m.in_b, d=0.5 * L_ad)
        sys_m.connect(oc_m.transmitted, det_m, d=0.0)
        sim_m = sys_m.build(record=[det_m])

        def _loss_modal(theta):
            return sim_m.run(theta)[det_m].after.power

        theta0 = np.array([float(p.value) for p in sim_m.parameter_data], dtype=float)
        g_ad = np.asarray(grad(_loss_modal)(theta0), dtype=float)
        assert np.all(np.isfinite(g_ad))
        eps = np.array([1e-11 if p.name == "L_ad" else 1e-6 for p in sim_m.parameter_data], dtype=float)
        g_fd = np.zeros(2, dtype=float)
        for i in range(2):
            dp = np.zeros(2, dtype=float)
            dp[i] = eps[i]
            g_fd[i] = (float(_loss_modal(theta0 + dp)) - float(_loss_modal(theta0 - dp))) / (2.0 * eps[i])
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-10)


def test_gaussian_cavity_splitter_port_mirroring_and_polarization():
    """Cyclic cavities mirror reflected GaussianBeam Q_inv, centroid, and Jones polarization identically to acyclic splitters."""
    wl = 1064 * nm
    k = 2.0 * np.pi / wl

    def _acyclic_reflected(beam: GaussianBeam, *, angle: float, d_in: float, d_out: float):
        s_ac = dx.System()
        src = s_ac.add_source(beam)
        bs = dx.BeamSplitter(R=0.85, angle=angle)
        det = dx.Plane(label="det")
        s_ac.connect(src, bs.in_a, d=d_in)
        s_ac.connect(bs.reflected, det, d=d_out)
        return s_ac.build(record=[det]).run()[det].after

    # 1. 4-mirror square ring cavity (4f-matched, M_rt = +I) with polarized, rotated-astigmatic,
    #    decentered and tilted GaussianBeam + AD gradient w.r.t. input coupler reflectivity.
    f4 = 20 * mm
    rot = 30 * deg
    c_r, s_r = np.cos(rot), np.sin(rot)
    R_rot = np.array([[c_r, -s_r], [s_r, c_r]])
    g_base = GaussianBeam.from_waist(w0=(0.4 * mm, 0.9 * mm), wavelength=wl)
    Q_rot = R_rot @ np.asarray(g_base.Q_inv) @ R_rot.T
    beam4 = GaussianBeam(
        Q_inv=Q_rot,
        centroid=[0.3 * mm, -0.2 * mm, 2e-3, -1e-3],
        wavelength=wl,
        jones=[0.6, 0.8],
    )
    expected_r4 = _acyclic_reflected(beam4, angle=-45 * deg, d_in=10 * mm, d_out=15 * mm)

    R_var = Parameter(0.85, name="R_ic").variable(bounds=(0.1, 0.99))
    ic4 = dx.BeamSplitter(R=R_var, angle=-45 * deg, label="IC4")
    m4_1 = dx.Mirror(label="M4_1")
    oc4 = dx.BeamSplitter(R=0.90, angle=45 * deg, label="OC4")
    m4_2 = dx.Mirror(label="M4_2")
    det4_t = dx.Plane(label="det4_t")
    det4_r = dx.Plane(label="det4_r")

    sys4 = dx.System()
    s4 = sys4.add_source(beam4)
    sys4.connect(s4, ic4.in_a, d=10 * mm)
    leg1 = dx.Segment().add(dx.ThinLens(f=f4), d=f4).add(m4_1, d=f4, angle=45 * deg)
    leg2 = dx.Segment().add(dx.ThinLens(f=f4), d=f4)
    leg3 = dx.Segment().add(dx.ThinLens(f=f4), d=f4).add(m4_2, d=f4, angle=45 * deg)
    leg4 = dx.Segment().add(dx.ThinLens(f=f4), d=f4)
    sys4.connect(ic4.transmitted, leg1)
    sys4.connect(leg1, leg2)
    sys4.connect(leg2, oc4.in_a, d=f4)
    sys4.connect(oc4.reflected, leg3)
    sys4.connect(leg3, leg4)
    sys4.connect(leg4, ic4.in_b, d=f4)
    sys4.connect(oc4.transmitted, det4_t, d=15 * mm)
    sys4.connect(ic4.reflected, det4_r, d=15 * mm)

    sim4 = sys4.build(escalate=False, record=[det4_t, det4_r])
    res4 = sim4.run()
    out4_t = res4[det4_t].after
    out4_r = res4[det4_r].after
    assert isinstance(out4_t, GaussianBeam) and isinstance(out4_r, GaussianBeam)

    p4_in = float(res4.source.power)
    np.testing.assert_allclose(float(out4_t.power) + float(out4_r.power), p4_in, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(out4_r.Q_inv), np.asarray(expected_r4.Q_inv), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(out4_r.centroid), np.asarray(expected_r4.centroid), rtol=1e-11, atol=1e-12)
    j4_r = np.asarray(out4_r.jones, dtype=complex)
    j4_exp = np.asarray(expected_r4.jones, dtype=complex)
    np.testing.assert_allclose(j4_r / j4_r[0], j4_exp / j4_exp[0], rtol=1e-11, atol=1e-12)

    def _loss_ring(theta):
        return sim4.run(theta)[det4_t].after.power

    th0 = np.array([float(p.value) for p in sim4.parameter_data], dtype=float)
    g_ad = np.asarray(grad(_loss_ring)(th0), dtype=float)
    eps = 1e-6
    g_fd = (float(_loss_ring(th0 + eps)) - float(_loss_ring(th0 - eps))) / (2.0 * eps)
    assert np.all(np.isfinite(g_ad))
    np.testing.assert_allclose(g_ad, [g_fd], rtol=1e-5, atol=1e-14)

    # 2. 3-mirror triangular ring cavity (4f-matched, M_rt = -I) with polarized astigmatic beam:
    #    odd number (3) of reflections splits s (y) and p (x) resonances by pi, while conserving T + R = 1.
    L_tri = 40 * mm
    f3 = 0.75 * L_tri
    R3_1, R3_2 = 0.85, 0.90
    beam3 = GaussianBeam.from_waist(w0=(0.4 * mm, 0.9 * mm), wavelength=wl, jones=[0.6, 0.8])
    expected_r3 = _acyclic_reflected(beam3, angle=-30 * deg, d_in=10 * mm, d_out=15 * mm)

    ic3 = dx.BeamSplitter(R=R3_1, angle=-30 * deg, label="IC3")
    oc3 = dx.BeamSplitter(R=R3_2, angle=30 * deg, label="OC3")
    m3 = dx.Mirror(label="M3")
    det3_t = dx.Plane(label="det3_t")
    det3_r = dx.Plane(label="det3_r")

    leg3_12 = dx.Segment().add(dx.ThinLens(f=f3), d=0.75 * L_tri).add(dx.Space(d=0.25 * L_tri))
    leg3_23 = dx.Segment().add(m3, d=L_tri, angle=30 * deg).add(dx.ThinLens(f=f3), d=0.25 * L_tri)

    sys3 = dx.System()
    s3 = sys3.add_source(beam3)
    sys3.connect(s3, ic3.in_a, d=10 * mm)
    sys3.connect(ic3.transmitted, leg3_12)
    sys3.connect(leg3_12, oc3.in_a)
    sys3.connect(oc3.reflected, leg3_23)
    sys3.connect(leg3_23, ic3.in_b)
    sys3.connect(oc3.transmitted, det3_t, d=15 * mm)
    sys3.connect(ic3.reflected, det3_r, d=15 * mm)

    res3 = sys3.build(escalate=False, record=[det3_t, det3_r]).run()
    out3_t = res3[det3_t].after
    out3_r = res3[det3_r].after
    p3_in = float(res3.source.power)
    p3_t = float(out3_t.power)
    p3_r = float(out3_r.power)
    np.testing.assert_allclose(p3_t + p3_r, p3_in, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(out3_r.Q_inv), np.asarray(expected_r3.Q_inv), rtol=1e-11, atol=1e-11)

    j3_t = np.asarray(out3_t.jones, dtype=complex)
    tx_meas = (p3_t / p3_in) * float(np.abs(j3_t[0]) ** 2 / np.sum(np.abs(j3_t) ** 2))
    ty_meas = (p3_t / p3_in) * float(np.abs(j3_t[1]) ** 2 / np.sum(np.abs(j3_t) ** 2))
    tx_exp, _ = _airy_rt(R3_1, R3_2, k * 3.0 * L_tri)
    ty_exp, _ = _airy_rt(R3_1, R3_2, k * 3.0 * L_tri + np.pi)
    np.testing.assert_allclose(tx_meas, 0.36 * tx_exp, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(ty_meas, 0.64 * ty_exp, rtol=1e-7, atol=1e-12)

    # 3. Plano-concave Fabry-Perot with polarized GaussianBeam: BS port reflection cancels end-mirror
    #    Jones flip so x and y polarizations resonate together without spurious pi splitting.
    L_pw = _resonant_half_wave_length(50 * mm, wl)
    z_r_pc = L_pw
    w0_pc = np.sqrt(z_r_pc * wl / np.pi)
    R_curv = L_pw + (z_r_pc * z_r_pc) / L_pw
    beam_pc = GaussianBeam.from_waist(w0=w0_pc, wavelength=wl, jones=[0.6, 0.8])
    ic_pc = dx.BeamSplitter(R=0.9, angle=0.0)
    m_pc = dx.Mirror(R=R_curv)
    det_pc = dx.Plane(label="det_pc")

    sys_pc = dx.System()
    spc = sys_pc.add_source(beam_pc)
    sys_pc.connect(spc, ic_pc.in_a, d=0.0)
    sys_pc.connect(ic_pc.transmitted, m_pc, d=L_pw + 0.25 * wl)
    sys_pc.connect(m_pc, ic_pc.in_b, d=L_pw + 0.25 * wl)
    sys_pc.connect(ic_pc.reflected, det_pc, d=10 * mm)
    res_pc = sys_pc.build(record=[ic_pc, det_pc]).run()
    np.testing.assert_allclose(float(res_pc[det_pc].after.power), float(res_pc.source.power), rtol=1e-6)
    j_pc_r = np.asarray(res_pc[det_pc].after.jones, dtype=complex)
    np.testing.assert_allclose(j_pc_r / j_pc_r[0], [1.0, -0.8 / 0.6], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(
        float(res_pc[ic_pc].after.power) / float(res_pc.source.power),
        (1.0 + np.sqrt(0.9)) / (1.0 - np.sqrt(0.9)),
        rtol=1e-4,
    )


# ---------------------------------------------------------------------------
# 7. AD gradient parity & validation / unsupported family error guards
# ---------------------------------------------------------------------------


def test_cavity_ad_gradient_parity_reflectivity_and_length():
    """AD gradients of cavity transmission w.r.t. reflectivity R and cavity length L match central FD to < 1e-5."""
    wl = 1064 * nm
    k = 2.0 * np.pi / wl
    R0 = 0.85
    L_res = _resonant_half_wave_length(10 * mm, wl)
    L0 = L_res + 0.04 * wl  # Off-resonance slope where both dT/dR and dT/dL are large

    R_var = Parameter(R0, name="R").variable(bounds=(0.05, 0.995))
    L_var = Parameter(L0, name="L").variable(bounds=(10 * mm - wl, 10 * mm + wl))

    ic = dx.BeamSplitter(R=R_var, angle=0.0, label="IC")
    oc = dx.BeamSplitter(R=R_var, angle=0.0, label="OC")
    det_t = dx.Plane(label="det_t")

    sys = dx.System()
    src = sys.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys.connect(src, ic.in_a, d=5 * mm)
    sys.connect(ic.transmitted, oc.in_a, d=L_var)
    sys.connect(oc.reflected, ic.in_b, d=L_var)
    sys.connect(oc.transmitted, det_t, d=5 * mm)

    sim = sys.build(record=[det_t])
    p_in = float(sim.run().source.irradiance)

    def _transmission(theta):
        return sim.run(theta)[det_t].after.irradiance / p_in

    theta0 = np.array([float(p.value) for p in sim.parameter_data], dtype=float)
    g_ad = np.asarray(grad(_transmission)(theta0), dtype=float)

    # Central finite differences (index step sizes by parameter name, not position)
    eps = np.array([1e-6 if p.name == "R" else 1e-11 for p in sim.parameter_data], dtype=float)
    g_fd = np.zeros(2, dtype=float)
    for i in range(2):
        dp = np.zeros(2, dtype=float)
        dp[i] = eps[i]
        g_fd[i] = (float(_transmission(theta0 + dp)) - float(_transmission(theta0 - dp))) / (2.0 * eps[i])

    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-12)

    # Analytical derivatives of Airy T(R, L) = (1-R)^2 / (1 + R^2 - 2*R*cos(phi)) where phi = 2*k*L + pi
    r_idx = [i for i, p in enumerate(sim.parameter_data) if p.name == "R"][0]
    l_idx = [i for i, p in enumerate(sim.parameter_data) if p.name == "L"][0]
    phi = 2.0 * k * L0 + np.pi
    denom = 1.0 + R0 * R0 - 2.0 * R0 * np.cos(phi)
    dT_dR_ana = (-2.0 * (1.0 - R0) * denom - ((1.0 - R0) ** 2) * (2.0 * R0 - 2.0 * np.cos(phi))) / (denom ** 2)
    dT_dL_ana = -((1.0 - R0) ** 2) * (2.0 * R0 * np.sin(phi) * 2.0 * k) / (denom ** 2)
    np.testing.assert_allclose(g_ad[r_idx], dT_dR_ana, rtol=1e-6)
    np.testing.assert_allclose(g_ad[l_idx], dT_dL_ana, rtol=1e-6)


def test_cyclic_scc_validation_errors():
    """Zero-length self-loops, skew/misaligned 3D loops, and unsupported families raise SystemValidationError."""
    wl = 1064 * nm

    # 1. Direct zero-length self-loops (both in_a and in_b)
    for port_name in ("in_a", "in_b"):
        bs = dx.BeamSplitter(R=0.5, angle=0.0)
        sys_sl = dx.System()
        s = sys_sl.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
        if port_name == "in_b":
            sys_sl.connect(s, bs.in_a, d=10 * mm)
            sys_sl.connect(bs.transmitted, bs.in_b)
        else:
            sys_sl.connect(s, bs.in_b, d=10 * mm)
            sys_sl.connect(bs.transmitted, bs.in_a)
        with pytest.raises(dx.SystemValidationError, match="self-loop"):
            sys_sl.build()

    # 2. Misaligned planar loop (auto-solved d=None fails 3D physical closure)
    ic = dx.BeamSplitter(R=0.5, angle=np.pi / 4)
    m = dx.Mirror()
    sys_bad = dx.System()
    s_bad = sys_bad.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys_bad.connect(s_bad, ic.in_a, d=10 * mm)
    sys_bad.connect(ic.transmitted, m, d=20 * mm, angle=0.1)
    sys_bad.connect(m, ic.in_b)
    with pytest.raises(dx.SystemValidationError, match="closure"):
        sys_bad.build()

    # 3. 3D out-of-plane skew loop (pitch != 0 misses closing BS frame)
    ic_skew = dx.BeamSplitter(R=0.5, angle=-30 * deg)
    m_skew = dx.Mirror()
    sys_skew = dx.System()
    s_skew = sys_skew.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys_skew.connect(s_skew, ic_skew.in_a, d=10 * mm)
    sys_skew.connect(ic_skew.transmitted, m_skew, frame=dx.Frame(z=40 * mm, yaw=30 * deg, pitch=0.15))
    sys_skew.connect(m_skew, ic_skew.in_b)
    with pytest.raises(dx.SystemValidationError, match="closure"):
        sys_skew.build()

    # 4. Explicit closing distance mismatch (non-closing position offset)
    ic_off = dx.BeamSplitter(R=0.9, angle=0.0)
    oc_off = dx.BeamSplitter(R=0.9, angle=0.0)
    sys_off = dx.System()
    s_off = sys_off.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys_off.connect(s_off, ic_off.in_a, d=5 * mm)
    sys_off.connect(ic_off.transmitted, oc_off.in_a, d=10 * mm)
    sys_off.connect(oc_off.reflected, ic_off.in_b, d=15 * mm)
    with pytest.raises(dx.SystemValidationError, match="closure"):
        sys_off.build()

    # 5. Unsupported families (RayBundle, MomentBeam, Field) entering cyclic SCC
    for bad_src in (
        RayBundle.parallel(radius=1 * mm, count=5, wavelength=wl),
        MomentBeam.from_m2(wx=1.0 * mm, wy=1.0 * mm, M2_x=1.5, M2_y=1.5, wavelength=wl),
        Field(GaussianBeam.from_waist(w0=1 * mm, wavelength=wl), width=6 * mm, samples=16),
    ):
        ic_u = dx.BeamSplitter(R=0.5, angle=0.0)
        oc_u = dx.BeamSplitter(R=0.5, angle=0.0)
        sys_u = dx.System()
        su = sys_u.add_source(bad_src)
        sys_u.connect(su, ic_u.in_a, d=10 * mm)
        sys_u.connect(ic_u.transmitted, oc_u.in_a, d=10 * mm)
        sys_u.connect(oc_u.reflected, ic_u.in_b, d=10 * mm)
        with pytest.raises(dx.SystemValidationError, match="PlaneWave, GaussianBeam, and ModalBeam"):
            sys_u.build()


def test_modal_mismatched_hg_jit_grad_and_lg_cavity():
    """Mode-mismatched HG cavity differentiates through _hg_overlap_1d under jit+grad, and LG mode-mismatch works."""
    wl = 1064 * nm
    L_var = Parameter(10 * mm, name="L").variable(bounds=(5 * mm, 15 * mm))
    mb_hg = ModalBeam.hg(0, 0, w0=0.2 * mm, wavelength=wl, max_order=2)

    ic = dx.BeamSplitter(R=0.85, angle=0.0, label="IC")
    oc = dx.BeamSplitter(R=0.85, angle=0.0, label="OC")
    det_t = dx.Plane(label="det_t")

    sys_hg = dx.System()
    s_hg = sys_hg.add_source(mb_hg)
    sys_hg.connect(s_hg, ic.in_a, d=0.0)
    sys_hg.connect(ic.transmitted, oc.in_a, d=L_var)
    sys_hg.connect(oc.reflected, ic.in_b, d=L_var)
    sys_hg.connect(oc.transmitted, det_t, d=0.0)
    sim_hg = sys_hg.build(record=[det_t])

    fn = jit(lambda theta: sim_hg.run(theta)[det_t].after.power)
    theta0 = np.array([float(p.value) for p in sim_hg.parameter_data], dtype=float)
    g_ad = float(np.asarray(grad(fn)(theta0), dtype=float).item())
    eps = 1e-11
    g_fd = (float(fn(theta0 + eps)) - float(fn(theta0 - eps))) / (2.0 * eps)
    assert np.isfinite(g_ad) and abs(g_ad) > 0.0
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-10)

    # Mode-mismatched LG ModalBeam cavity
    mb_lg = ModalBeam.lg(0, 1, w0=0.2 * mm, wavelength=wl, max_order=2)
    ic_lg = dx.BeamSplitter(R=0.85, angle=0.0)
    oc_lg = dx.BeamSplitter(R=0.85, angle=0.0)
    det_lg = dx.Plane(label="det_lg")
    sys_lg = dx.System()
    s_lg = sys_lg.add_source(mb_lg)
    sys_lg.connect(s_lg, ic_lg.in_a, d=0.0)
    sys_lg.connect(ic_lg.transmitted, oc_lg.in_a, d=10 * mm)
    sys_lg.connect(oc_lg.reflected, ic_lg.in_b, d=10 * mm)
    sys_lg.connect(oc_lg.transmitted, det_lg, d=0.0)
    res_lg = sys_lg.build(record=[det_lg]).run()
    assert isinstance(res_lg[det_lg].after, ModalBeam)
    assert res_lg[det_lg].after.basis == "lg"
    assert 0.0 < float(res_lg[det_lg].after.power) <= float(res_lg.source.power) + 1e-12


def test_mixed_gaussian_modal_and_polarized_modal_and_singular_resonance():
    """Mixed {Gaussian, Modal} escalation, orthogonal polarized ModalBeam, and lossless R=1 singularity guard."""
    wl = 1064 * nm

    # 1. Mixed {GaussianBeam, ModalBeam} with escalate=True
    g = GaussianBeam.from_waist(w0=0.5 * mm, wavelength=wl)
    mb = ModalBeam.hg(0, 0, w0=0.5 * mm, wavelength=wl, max_order=2, amplitude=0.5)
    ic = dx.BeamSplitter(R=0.8, angle=0.0)
    oc = dx.BeamSplitter(R=0.8, angle=0.0)
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    sys_mix = dx.System()
    s1 = sys_mix.add_source(g, coherence_id="laser")
    s2 = sys_mix.add_source(mb, frame=dx.Frame(z=1 * mm, yaw=np.pi), coherence_id="laser")
    sys_mix.connect(s1, ic.in_a, d=0.0)
    sys_mix.connect(s2, oc.in_b, d=0.0)
    sys_mix.connect(ic.transmitted, oc.in_a, d=1 * mm)
    sys_mix.connect(oc.reflected, ic.in_b, d=1 * mm)
    sys_mix.connect(oc.transmitted, det_t, d=0.0)
    sys_mix.connect(ic.reflected, det_r, d=0.0)
    res_mix = sys_mix.build(escalate=True, record=[det_t, det_r]).run()
    assert isinstance(res_mix[det_t].after, ModalBeam)
    assert res_mix[det_t].after.coeffs.shape == (3, 3)

    # 2. Polarized ModalBeam:
    # (a) Mode-matched curved cavity with orthogonal jones=[1/sqrt(2), 1/sqrt(2)] and no JonesMask
    #     preserves rank-1 polarization without losing jones or false interference
    L_mm = 100 * mm
    w0_m = 0.2 * mm
    z_r_m = np.pi * w0_m * w0_m / wl
    R_curv_m = L_mm + (z_r_m * z_r_m) / L_mm
    mb_diag = ModalBeam.hg(
        0, 0, w0=w0_m, wavelength=wl, max_order=2, jones=[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)]
    )
    ic_p = dx.BeamSplitter(R=0.85, angle=0.0)
    m_end_p = dx.Mirror(R=R_curv_m)
    det_pr = dx.Plane(label="det_pr")

    sys_pol = dx.System()
    sp = sys_pol.add_source(mb_diag)
    sys_pol.connect(sp, ic_p.in_a, d=0.0)
    sys_pol.connect(ic_p.transmitted, m_end_p, d=L_mm)
    sys_pol.connect(m_end_p, ic_p.in_b, d=L_mm)
    sys_pol.connect(ic_p.reflected, det_pr, d=0.0)
    res_pol = sys_pol.build(record=[det_pr]).run()
    out_pol = res_pol[det_pr].after
    assert isinstance(out_pol, ModalBeam) and out_pol.jones is not None
    np.testing.assert_allclose(float(out_pol.power), float(res_pol.source.power), rtol=1e-5)
    np.testing.assert_allclose(np.abs(out_pol.jones[0]), np.abs(out_pol.jones[1]), rtol=1e-5)

    # (b) Spatially mismatched x and y beams create a rank-2 vector mode -> rejected explicitly
    mb_x = ModalBeam.hg(0, 0, w0=0.5 * mm, wavelength=wl, max_order=2, jones=[1.0, 0.0])
    mb_y = ModalBeam.hg(0, 0, w0=0.5 * mm, wavelength=wl, max_order=2, jones=[0.0, 1.0])
    ic_v = dx.BeamSplitter(R=0.8, angle=0.0)
    oc_v = dx.BeamSplitter(R=0.8, angle=0.0)
    sys_vec = dx.System()
    sv1 = sys_vec.add_source(mb_x, coherence_id="laser")
    sv2 = sys_vec.add_source(mb_y, frame=dx.Frame(z=5 * mm, yaw=np.pi), coherence_id="laser")
    sys_vec.connect(sv1, ic_v.in_a, d=0.0)
    sys_vec.connect(sv2, oc_v.in_b, d=0.0)
    sys_vec.connect(ic_v.transmitted, oc_v.in_a, d=5 * mm)
    sys_vec.connect(oc_v.reflected, ic_v.in_b, d=5 * mm)
    sim_vec = sys_vec.build()
    with pytest.raises(ValueError, match="non-separable"):
        sim_vec.run()

    # 3. Lossless R=1.0 exact resonance raises clear singular-system ValueError
    L_res = 0.25 * wl
    ic_s = dx.BeamSplitter(R=1.0, angle=0.0)
    oc_s = dx.BeamSplitter(R=1.0, angle=0.0)
    sys_sing = dx.System()
    ss = sys_sing.add_source(PlaneWave(kx=0.0, ky=0.0, wavelength=wl))
    sys_sing.connect(ss, ic_s.in_a, d=5 * mm)
    sys_sing.connect(ic_s.transmitted, oc_s.in_a, d=L_res)
    sys_sing.connect(oc_s.reflected, ic_s.in_b, d=L_res)
    sim_sing = sys_sing.build()
    with pytest.raises(ValueError, match="singular"):
        sim_sing.run()
