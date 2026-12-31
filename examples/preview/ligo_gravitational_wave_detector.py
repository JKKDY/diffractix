"""LIGO-style Power-Recycled Fabry-Perot Michelson Gravitational-Wave Detector.

Demonstrates:
- A complete Power-Recycled Fabry-Perot Michelson Interferometer (PR-FPMI)
  compiled as a single coupled 3-loop strongly connected component (SCC) with
  exact 3D pose closure via ``BeamSplitter.reverse()`` and ``reduced_phasor``
  precision over macroscopic 40 m arms.
- Part 1: Unperturbed (h = 0, DC readout bias) vs gravitational-wave strain
  perturbation (h != 0) on the same compiled ``Simulation``, exact AD strain
  responsivity dP_dark/dh, and comparison against a bare 40 m Michelson.
- Part 2: Inverse design via ``Solver`` co-optimizing (R_prm, R_itm, dL_prc,
  dL_arm) from a detuned initial guess to maximize the dark-port GW signal
  subject to an intracavity thermal power cap P_arm <= 100 W per 1 W input.
"""

from __future__ import annotations

import time
import numpy as np

import diffractix as dx
from diffractix.backend import grad
from diffractix.graph import Parameter
from diffractix.kernels.observables import Z_VAC
from diffractix.states import PlaneWave
from diffractix.units import mm, nm


WL = 1064.0 * nm
L_ARM_0 = round(40.0 / (0.5 * WL)) * (0.5 * WL) + 0.25 * WL
D_MICH_X = round((100.0 * mm) / (0.5 * WL)) * (0.5 * WL)
D_MICH_Y = D_MICH_X + 0.25 * WL  # Quarter-wave asymmetry locks dark port
D_PRC_0 = round((100.0 * mm) / (0.5 * WL)) * (0.5 * WL)
D_CELL = 10.0 * mm


def _make_source():
    """1064 nm, 1 W (unit-irradiance) plane-wave laser source."""
    return PlaneWave(
        kx=0.0,
        ky=0.0,
        amplitude=float(np.sqrt(2.0 * Z_VAC)),
        wavelength=WL,
    )


def _arm_segment(name: str, *, l_arm: float, d_arm_offset, d_gw) -> dx.Segment:
    """Build one pass of a 40 m Fabry-Perot arm with tuning and GW strain cells."""
    return (
        dx.Segment(label=name)
        .add(dx.Space(d=l_arm - 2.0 * D_CELL, label=f"{name}_macro"))
        .add(dx.Space(d=D_CELL + d_arm_offset, label=f"{name}_offset"))
        .add(dx.Space(d=D_CELL + d_gw, label=f"GW_strain_{name}"))
    )


def build_pr_fpmi(
    *,
    r_prm,
    r_itm,
    r_etm: float,
    d_prc_offset,
    d_arm_offset,
    d_dc: float,
    d_gw_x,
    d_gw_y,
    l_arm: float = L_ARM_0,
):
    """Build a Power-Recycled Fabry-Perot Michelson Interferometer (3-loop SCC)."""
    prm = dx.BeamSplitter(R=r_prm, angle=0.0, label="PRM")
    bs = dx.BeamSplitter(R=0.5, angle=np.pi / 4, label="BS")
    bs_ret = bs.reverse(label="BS_return")
    itmx = dx.BeamSplitter(R=r_itm, angle=0.0, label="ITMX")
    etmx = dx.BeamSplitter(R=r_etm, angle=0.0, label="ETMX")
    itmy = dx.BeamSplitter(R=r_itm, angle=0.0, label="ITMY")
    etmy = dx.BeamSplitter(R=r_etm, angle=0.0, label="ETMY")

    det_dark = dx.Plane(label="dark_det")
    det_refl = dx.Plane(label="refl_det")
    det_etmx = dx.Plane(label="etmx_trans")
    det_etmy = dx.Plane(label="etmy_trans")

    x_fwd = _arm_segment("X_fwd", l_arm=l_arm, d_arm_offset=d_arm_offset + d_dc, d_gw=d_gw_x)
    x_ret = _arm_segment("X_ret", l_arm=l_arm, d_arm_offset=d_arm_offset + d_dc, d_gw=d_gw_x)
    y_fwd = _arm_segment("Y_fwd", l_arm=l_arm, d_arm_offset=d_arm_offset - d_dc, d_gw=d_gw_y)
    y_ret = _arm_segment("Y_ret", l_arm=l_arm, d_arm_offset=d_arm_offset - d_dc, d_gw=d_gw_y)

    d_prc = D_PRC_0 + d_prc_offset
    sys = dx.System(ambient_n=1.0)
    laser = sys.add_source(_make_source(), label="laser")
    sys.connect(laser, prm.in_a, d=20.0 * mm)
    sys.connect(prm.transmitted, bs.in_a, d=d_prc)
    sys.connect(prm.reflected, det_refl, d=20.0 * mm)

    # X-arm Fabry-Perot cavity + return to BS
    sys.connect(bs.transmitted, itmx.in_a, d=D_MICH_X)
    sys.connect(itmx.transmitted, x_fwd)
    sys.connect(x_fwd, etmx.in_a, d=0.0)
    sys.connect(etmx.reflected, x_ret)
    sys.connect(x_ret, itmx.in_b, d=0.0)
    sys.connect(etmx.transmitted, det_etmx, d=10.0 * mm)
    sys.connect(itmx.reflected, bs_ret.in_a, d=D_MICH_X)

    # Y-arm Fabry-Perot cavity + return to BS
    sys.connect(bs.reflected, itmy.in_a, d=D_MICH_Y)
    sys.connect(itmy.transmitted, y_fwd)
    sys.connect(y_fwd, etmy.in_a, d=0.0)
    sys.connect(etmy.reflected, y_ret)
    sys.connect(y_ret, itmy.in_b, d=0.0)
    sys.connect(etmy.transmitted, det_etmy, d=10.0 * mm)
    sys.connect(itmy.reflected, bs_ret.in_b, d=D_MICH_Y)

    # Recombination at BS: antisymmetric dark readout + symmetric PRC feedback
    sys.connect(bs_ret.reflected, det_dark, d=20.0 * mm)
    sys.connect(bs_ret.transmitted, prm.in_b, d=d_prc)

    elements = (prm, bs, itmx, etmx, itmy, etmy, det_dark, det_refl, det_etmx, det_etmy)
    return sys, elements


def build_bare_michelson(*, d_dc: float, d_gw_x: float, d_gw_y: float, l_arm: float = L_ARM_0):
    """Build a bare 40 m Michelson interferometer (no PRM, no Fabry-Perot arms)."""
    bs = dx.BeamSplitter(R=0.5, angle=np.pi / 4, label="BS_bare")
    bs_ret = bs.reverse(label="BS_bare_return")
    mx = dx.Mirror(label="MX")
    my = dx.Mirror(label="MY")
    det_dark = dx.Plane(label="bare_dark_det")
    det_refl = dx.Plane(label="bare_refl_det")

    lx = D_MICH_X + l_arm + d_dc + d_gw_x
    ly = D_MICH_Y + l_arm - d_dc + d_gw_y
    arm_x = dx.Segment(label="bare_X").add(mx, d=lx, angle=0.0).add(dx.Space(d=lx))
    arm_y = dx.Segment(label="bare_Y").add(my, d=ly, angle=0.0).add(dx.Space(d=ly))

    sys = dx.System(ambient_n=1.0)
    laser = sys.add_source(_make_source(), label="laser")
    sys.connect(laser, bs.in_a, d=20.0 * mm)
    sys.connect(bs.transmitted, arm_x)
    sys.connect(bs.reflected, arm_y)
    sys.connect(arm_x, bs_ret.in_a)
    sys.connect(arm_y, bs_ret.in_b)
    sys.connect(bs_ret.reflected, det_dark, d=20.0 * mm)
    sys.connect(bs_ret.transmitted, det_refl, d=20.0 * mm)
    return sys, det_dark, det_refl


def _evaluate_strain_response(
    *,
    r_prm: float,
    r_itm: float,
    r_etm: float,
    d_prc_offset: float,
    d_arm_offset: float,
    d_dc: float,
    h_gw: float,
) -> dict[str, float]:
    """Evaluate a PR-FPMI configuration at h = 0 and h = h_gw."""
    h_param = Parameter(0.0, name="h_gw").variable(bounds=(-1e-9, 1e-9))
    sys, elems = build_pr_fpmi(
        r_prm=r_prm,
        r_itm=r_itm,
        r_etm=r_etm,
        d_prc_offset=d_prc_offset,
        d_arm_offset=d_arm_offset,
        d_dc=d_dc,
        d_gw_x=0.5 * h_param * L_ARM_0,
        d_gw_y=-0.5 * h_param * L_ARM_0,
    )
    prm, _, itmx, _, itmy, _, det_dark, det_refl, det_etmx, det_etmy = elems
    sim = sys.build(record=[prm, itmx, itmy, det_dark, det_refl, det_etmx, det_etmy])
    res_0 = sim.run(np.array([0.0]))
    res_h = sim.run(np.array([h_gw]))
    p_dark_0 = float(res_0[det_dark].after.irradiance)
    p_dark_h = float(res_h[det_dark].after.irradiance)
    dp = p_dark_h - p_dark_0
    return {
        "p_prc": float(res_0[prm].after.irradiance),
        "p_arm_x": float(res_0[itmx].after.irradiance),
        "p_arm_y": float(res_0[itmy].after.irradiance),
        "p_refl": float(res_0[det_refl].after.irradiance),
        "p_dark_0": p_dark_0,
        "p_dark_h": p_dark_h,
        "delta_p": dp,
        "fom": abs(dp) / np.sqrt(max(p_dark_0, 1e-30)),
    }


def main():
    r_etm = 0.995
    d_dc = 0.02 * nm
    h_signal = 1.0e-13  # dL_gw = +- 2.0 pm on a 40 m arm

    # =========================================================================
    # Part 1: Unperturbed vs Gravitational-Wave Perturbed PR-FPMI Simulation
    # =========================================================================
    r_itm_1 = 0.88
    r_fp_0 = (np.sqrt(r_etm) - np.sqrt(r_itm_1)) / (1.0 - np.sqrt(r_itm_1 * r_etm))
    r_prm_1 = float(r_fp_0 ** 2)  # Impedance-matched PRM

    h_var = Parameter(0.0, name="gw_strain").variable(bounds=(-1e-9, 1e-9))
    sys_1, elems_1 = build_pr_fpmi(
        r_prm=r_prm_1,
        r_itm=r_itm_1,
        r_etm=r_etm,
        d_prc_offset=0.0,
        d_arm_offset=0.0,
        d_dc=d_dc,
        d_gw_x=0.5 * h_var * L_ARM_0,
        d_gw_y=-0.5 * h_var * L_ARM_0,
    )
    prm, bs, itmx, etmx, itmy, etmy, det_dark, det_refl, det_etmx, det_etmy = elems_1
    sim_1 = sys_1.build(record="all")

    res_0 = sim_1.run(np.array([0.0]))
    res_h = sim_1.run(np.array([h_signal]))

    # Verify all coupled mirrors/BS solve as steady-state cyclic SCC + energy conservation
    for el in (prm, bs, itmx, etmx, itmy, etmy):
        assert res_0[el].diagnostics.method == "steady_state_scc"
    p_in = float(res_0.source.irradiance)
    p_out_0 = sum(
        float(res_0[d].after.irradiance) for d in (det_dark, det_refl, det_etmx, det_etmy)
    )
    np.testing.assert_allclose(p_out_0, p_in, rtol=1e-10)

    print("Part 1: Power-Recycled Fabry-Perot Michelson (L_arm = 40.0 m, lambda = 1064 nm)")
    print("3D Physical Layout (coupled 3-loop SCC):")
    print(f"  {'Element':<10} {'x [m]':>10} {'y [m]':>8} {'z [m]':>10} {'yaw [deg]':>10}")
    print("  " + "-" * 52)
    for el in (prm, bs, itmx, etmx, itmy, etmy, det_dark, det_refl):
        pos = res_0[el].frame.position()
        yaw_deg = float(res_0[el].frame.yaw) * 180.0 / np.pi
        print(
            f"  {el.label:<10} {float(pos[0]):10.4f} {float(pos[1]):8.4f} "
            f"{float(pos[2]):10.4f} {yaw_deg:10.2f}"
        )

    p_prc = float(res_0[prm].after.irradiance)
    p_arm_x = float(res_0[itmx].after.irradiance)
    p_arm_y = float(res_0[itmy].after.irradiance)
    p_dark_0 = float(res_0[det_dark].after.irradiance)
    p_dark_h = float(res_h[det_dark].after.irradiance)
    dp_dark = p_dark_h - p_dark_0
    fom_pr = abs(dp_dark) / np.sqrt(p_dark_0)
    dp_dh_ad = float(
        grad(lambda th: sim_1.run(th)[det_dark].after.irradiance)(np.array([0.0]))[0]
    )

    # Bare 40 m Michelson comparison (same L_arm, same d_dc, same strain h_signal)
    sys_b0, dd_b0, dr_b0 = build_bare_michelson(d_dc=d_dc, d_gw_x=0.0, d_gw_y=0.0)
    sys_bh, dd_bh, dr_bh = build_bare_michelson(
        d_dc=d_dc, d_gw_x=0.5 * h_signal * L_ARM_0, d_gw_y=-0.5 * h_signal * L_ARM_0
    )
    res_b0 = sys_b0.build(record=[dd_b0, dr_b0]).run()
    res_bh = sys_bh.build(record=[dd_bh, dr_bh]).run()
    p_bare_0 = float(res_b0[dd_b0].after.irradiance)
    p_bare_h = float(res_bh[dd_bh].after.irradiance)
    dp_bare = p_bare_h - p_bare_0
    fom_bare = abs(dp_bare) / np.sqrt(p_bare_0)

    print(f"\nOperating point: R_prm={r_prm_1:.4f} (matched), R_itm={r_itm_1:.2f}, R_etm={r_etm:.3f}, d_dc={d_dc/nm:.2f} nm")
    print(f"  PRC circulating power   : {p_prc:8.3f} W  (PRC gain = {p_prc / p_in:.2f}x)")
    print(f"  Arm circulating power   : {p_arm_x:8.3f} W  (X), {p_arm_y:8.3f} W (Y)")
    print(f"  Energy conservation     : {p_out_0:.12f} W == {p_in:.1f} W")
    print(f"  Dark port P_dark(h=0)   : {p_dark_0:.4e} W")
    print(f"  Dark port P_dark(h={h_signal:.0e}): {p_dark_h:.4e} W")
    print(f"  GW signal Delta P_dark  : {dp_dark:.4e} W  (|dP/h| = {abs(dp_dark)/h_signal:.3e} W/strain, AD dP/dh(0) = {dp_dh_ad:.3e})")
    print(f"  Bare 40 m Michelson     : P_dark(0) = {p_bare_0:.4e} W, Delta P = {dp_bare:.4e} W")
    print(f"  PR-FPMI vs Bare Mich    : {abs(dp_dark / dp_bare):7.1f}x optical gain, {fom_pr / fom_bare:5.1f}x shot-noise SNR")

    # =========================================================================
    # Part 2: Inverse Design Challenge ("Design a Better Gravitational-Wave Detector")
    # =========================================================================
    r_prm_init, r_itm_init = 0.25, 0.70
    d_prc_init, d_arm_init = 0.12 * WL, 0.015 * WL
    p_max_arm = 100.0  # W per 1 W input (thermal lensing / coating damage cap)

    r_prm_var = Parameter(r_prm_init, name="R_prm").variable(bounds=(0.05, 0.98))
    r_itm_var = Parameter(r_itm_init, name="R_itm").variable(bounds=(0.50, 0.95))
    d_prc_var = Parameter(d_prc_init, name="dL_prc").variable(bounds=(-0.25 * WL, 0.25 * WL))
    d_arm_var = Parameter(d_arm_init, name="dL_arm").variable(bounds=(-0.05 * WL, 0.05 * WL))

    sys_opt, elems_opt = build_pr_fpmi(
        r_prm=r_prm_var,
        r_itm=r_itm_var,
        r_etm=r_etm,
        d_prc_offset=d_prc_var,
        d_arm_offset=d_arm_var,
        d_dc=d_dc,
        d_gw_x=0.5 * h_signal * L_ARM_0,
        d_gw_y=-0.5 * h_signal * L_ARM_0,
    )
    prm_o, _, itmx_o, _, itmy_o, _, dd_o, _, _, _ = elems_opt
    sim_opt = sys_opt.build(record=[prm_o, itmx_o, itmy_o, dd_o])

    t0 = time.perf_counter()
    sol = (
        dx.Solver(sim_opt)
        .target(
            value=sim_opt.symbolic[dd_o].after.irradiance,
            target=p_in,
            scale=0.01 * p_in,
            label="Maximize GW dark-port signal",
        )
        .require(sim_opt.symbolic[itmx_o].after.irradiance <= p_max_arm, label="X-arm power cap")
        .require(sim_opt.symbolic[itmy_o].after.irradiance <= p_max_arm, label="Y-arm power cap")
        .solve(optimizer="scipy")
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert sol.success

    r_prm_opt = float(sol.value(r_prm_var))
    r_itm_opt = float(sol.value(r_itm_var))
    d_prc_opt = float(sol.value(d_prc_var))
    d_arm_opt = float(sol.value(d_arm_var))

    init_eval = _evaluate_strain_response(
        r_prm=r_prm_init,
        r_itm=r_itm_init,
        r_etm=r_etm,
        d_prc_offset=d_prc_init,
        d_arm_offset=d_arm_init,
        d_dc=d_dc,
        h_gw=h_signal,
    )
    opt_eval = _evaluate_strain_response(
        r_prm=r_prm_opt,
        r_itm=r_itm_opt,
        r_etm=r_etm,
        d_prc_offset=d_prc_opt,
        d_arm_offset=d_arm_opt,
        d_dc=d_dc,
        h_gw=h_signal,
    )
    r_mich_opt = ((np.sqrt(r_etm) - np.sqrt(r_itm_opt)) / (1.0 - np.sqrt(r_itm_opt * r_etm))) ** 2

    print(
        f"\nPart 2: Inverse Design Challenge (P_arm <= {p_max_arm:.0f} W cap): "
        f"success={sol.success}, iters={sol.iterations}, time={dt_ms:.1f} ms"
    )
    print(f"  {'Metric':<30} {'Initial':>14} {'Optimized':>14} {'Bare Mich':>14}")
    print("  " + "-" * 74)
    print(f"  {'R_prm':<30} {r_prm_init:14.4f} {r_prm_opt:14.4f} {'-':>14}")
    print(f"  {'R_itm':<30} {r_itm_init:14.4f} {r_itm_opt:14.4f} {'-':>14}")
    print(f"  {'dL_prc [nm]':<30} {d_prc_init/nm:14.3f} {d_prc_opt/nm:14.3f} {'-':>14}")
    print(f"  {'dL_arm [nm]':<30} {d_arm_init/nm:14.3f} {d_arm_opt/nm:14.4f} {'-':>14}")
    print(f"  {'PRC gain [x]':<30} {init_eval['p_prc']:14.3f} {opt_eval['p_prc']:14.3f} {1.0:14.3f}")
    print(f"  {'Arm circulating power [W]':<30} {init_eval['p_arm_x']:14.3f} {opt_eval['p_arm_x']:14.3f} {0.5:14.3f}")
    print(f"  {'Power cap margin [W]':<30} {p_max_arm - init_eval['p_arm_x']:14.3f} {p_max_arm - opt_eval['p_arm_x']:14.3f} {'-':>14}")
    print(f"  {'Dark port P_dark(h=0) [W]':<30} {init_eval['p_dark_0']:14.3e} {opt_eval['p_dark_0']:14.3e} {p_bare_0:14.3e}")
    print(f"  {'GW signal Delta P_dark [W]':<30} {init_eval['delta_p']:14.3e} {opt_eval['delta_p']:14.3e} {dp_bare:14.3e}")
    print(f"  {'Shot-noise FOM [W^0.5]':<30} {init_eval['fom']:14.3e} {opt_eval['fom']:14.3e} {fom_bare:14.3e}")
    print(f"  Impedance match check : R_prm={r_prm_opt:.5f} vs analytical R_mich={r_mich_opt:.5f}")
    print(
        f"  Gain over initial     : {opt_eval['delta_p'] / init_eval['delta_p']:.1f}x signal, "
        f"{opt_eval['fom'] / init_eval['fom']:.1f}x shot-noise SNR"
    )
    print(
        f"  Gain over bare Mich   : {opt_eval['delta_p'] / dp_bare:.1f}x signal, "
        f"{opt_eval['fom'] / fom_bare:.1f}x shot-noise SNR"
    )


if __name__ == "__main__":
    main()
