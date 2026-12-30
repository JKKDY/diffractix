"""Mach-Zehnder interferometer with a variable-index dielectric Slab in one arm.

Demonstrates:
- Composable ``Segment`` arms + unitary 4-port ``BeamSplitter`` splitter/combiner.
- Automatic 3D physical layout solving (exact ``x, y, z, yaw, pitch, roll`` for every element).
- Inserting a ``Slab(d=..., n=...)`` into one arm and sweeping / optimizing its
  refractive index ``n`` to lock the interferometer to a dark fringe or quadrature.
- Exact Redheffer Fabry-Perot transmission + phase through the slab (``PlaneWave``),
  plus 2D wave-optics ``Field`` verification.
"""

from __future__ import annotations

import time
import numpy as np

import diffractix as dx
from diffractix.graph import Parameter
from diffractix.states import Field, GaussianBeam, PlaneWave
from diffractix.units import deg, mm, nm


def build_mz_with_slab(source, *, slab_d, slab_n):
    bs1 = dx.BeamSplitter(R=0.5, label="BS1")
    bs2 = dx.BeamSplitter(R=0.5, label="BS2")
    m1 = dx.Mirror(label="M1")
    m2 = dx.Mirror(label="M2")
    slab = dx.Slab(d=slab_d, n=slab_n, ambient_n=1.0, label="SampleSlab")
    det_t = dx.Plane(label="det_t")
    det_r = dx.Plane(label="det_r")

    # Arm 1 (reference): BS1 -> M1 (80 mm) -> BS2 (auto-solved 80 mm)
    arm1 = dx.Segment(label="reference_arm")
    arm1.add(m1, d=80 * mm, angle=45 * deg)

    # Arm 2 (sample): BS1 -> M2 (80 mm) -> SampleSlab (at +20 mm) -> BS2 (auto-solved remaining drift)
    arm2 = dx.Segment(label="sample_arm")
    arm2.add(m2, d=80 * mm, angle=-45 * deg)
    arm2.add(slab, d=20 * mm)

    sys = dx.System(ambient_n=1.0)
    laser = sys.add_source(source, label="laser")
    sys.connect(laser, bs1.in_a, d=40 * mm)
    sys.connect(bs1.transmitted, arm1)
    sys.connect(bs1.reflected, arm2)
    sys.connect(arm1, bs2.in_a)
    sys.connect(arm2, bs2.in_b)
    sys.connect(bs2.transmitted, det_t, d=40 * mm)
    sys.connect(bs2.reflected, det_r, d=40 * mm)
    return sys, (bs1, m1, m2, slab, bs2, det_t, det_r)


def main():
    wl = 1064.0 * nm
    slab_d = 1.0 * mm
    n0 = 1.50000

    # 1. PlaneWave: exact Fabry-Perot + optical path interference vs slab refractive index n
    pw = PlaneWave(kx=0.0, ky=0.0, wavelength=wl)
    n_param = Parameter(n0, name="n_slab").variable(bounds=(n0 - 1e-3, n0 + 1e-3))
    sys_pw, (bs1, m1, m2, slab, bs2, det_t, det_r) = build_mz_with_slab(
        pw, slab_d=slab_d, slab_n=n_param
    )
    sim_pw = sys_pw.build(record="all")
    res0 = sim_pw.run()

    # Print exact 3D physical layout
    print("3D Physical Layout (derived automatically):")
    print(f"  {'Element':<12} {'x [mm]':>9} {'y [mm]':>8} {'z [mm]':>9} {'yaw [deg]':>10}")
    print("  " + "-" * 52)
    for el in (bs1, m1, m2, bs2, det_t, det_r):
        pos = res0[el].frame.position()
        yaw_deg = float(res0[el].frame.yaw) * 180.0 / np.pi
        print(f"  {el.label:<12} {pos[0]/mm:9.3f} {pos[1]/mm:8.3f} {pos[2]/mm:9.3f} {yaw_deg:10.2f}")

    # Sweep refractive index over one full fringe: dn_fringe = lambda / slab_d = 1.064e-3
    dn_fringe = wl / slab_d
    i_in = float(res0.source.irradiance)
    print(f"\nFringe sweep over 1 full period (dn = lambda/L = {dn_fringe:.6f}):")
    print(f"  {'dn [1e-4]':>10} {'T_port [%]':>12} {'R_port [%]':>12} {'Sum [%]':>10}")
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        dn = frac * dn_fringe
        r = sim_pw.run(np.array([n0 + dn]))
        pt = 100.0 * float(r[det_t].after.irradiance) / i_in
        pr = 100.0 * float(r[det_r].after.irradiance) / i_in
        print(f"  {dn*1e4:10.3f} {pt:12.4f} {pr:12.4f} {pt+pr:10.4f}")

    # 2. Inverse design: lock det_t to dark fringe starting 0.22 fringes away
    n_opt_param = Parameter(n0 + 0.22 * dn_fringe, name="n_slab").variable(
        bounds=(n0 - dn_fringe, n0 + dn_fringe)
    )
    sys_opt, (_, _, _, _, _, det_t_opt, det_r_opt) = build_mz_with_slab(
        pw, slab_d=slab_d, slab_n=n_opt_param
    )
    sim_opt = sys_opt.build(record=[det_t_opt, det_r_opt])
    t0 = time.perf_counter()
    sol = (
        dx.Solver(sim_opt)
        .target(value=sim_opt.symbolic[det_t_opt].after.irradiance, target=0.0, scale=0.05 * i_in)
        .solve(optimizer="scipy")
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    res_opt = sol.run()
    pt_init = 100.0 * float(sim_opt.run()[det_t_opt].after.irradiance) / i_in
    pt_opt = 100.0 * float(res_opt[det_t_opt].after.irradiance) / i_in
    pr_opt = 100.0 * float(res_opt[det_r_opt].after.irradiance) / i_in
    print(f"\nSolver (PlaneWave dark-fringe lock): success={sol.success}, iters={sol.iterations}, time={dt_ms:.1f} ms")
    print(f"  n_slab : {n0 + 0.22 * dn_fringe:.7f} -> {float(sol.value(n_opt_param)):.7f}")
    print(f"  T_port : {pt_init:.4f}% -> {pt_opt:.6f}%  (R_port = {pr_opt:.4f}%)")

    # 3. Wave-optics Field verification at solved n_slab
    field_src = Field(GaussianBeam.from_waist(w0=0.8 * mm, wavelength=wl), width=6 * mm, samples=32)
    sys_fld, (_, _, _, _, _, det_tf, det_rf) = build_mz_with_slab(
        field_src, slab_d=slab_d, slab_n=float(sol.value(n_opt_param))
    )
    res_fld = sys_fld.build(record=[det_tf, det_rf]).run()
    p_in_f = float(res_fld.source.power)
    print(
        f"  Field 32x32 verification at solved n_slab: "
        f"T_port={100.0 * float(res_fld[det_tf].after.power) / p_in_f:.4f}%, "
        f"R_port={100.0 * float(res_fld[det_rf].after.power) / p_in_f:.4f}%"
    )


if __name__ == "__main__":
    main()
