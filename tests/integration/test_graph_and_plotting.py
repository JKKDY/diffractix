"""Integration and edge-case tests for optical graphs, constraints, and the plotting pipeline."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractix import (
    BeamSplitter,
    Beamlets,
    Field,
    Frame,
    GaussianBeam,
    Mirror,
    MomentBeam,
    Plane,
    RayBundle,
    Segment,
    Slab,
    Space,
    System,
    SystemValidationError,
    ThinLens,
)
from diffractix.graph import Parameter
from diffractix.plotting import plot, plot_field, plot_layout, plot_spot, plot_system
from diffractix.units import mm, nm


def test_graph_constraints_collected_and_enforced():
    """System.constraints walks graph sources, segments, beam splitters, and frames."""
    R_p = Parameter(0.5, name="R").variable()
    f_p = Parameter(50 * mm, name="f").variable()
    bs = BeamSplitter(R=R_p, label="BS")
    lens = ThinLens(f=f_p, label="L1")
    seg = Segment(label="arm").add(lens, d=20 * mm)
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=532 * nm)

    sys = System()
    src = sys.add_source(beam)
    sys.connect(src, bs.in_a, d=10 * mm)
    sys.connect(bs.transmitted, seg)

    labels = [getattr(c, "label", None) for c in sys.constraints if getattr(c, "label", None)]
    assert any("R >= 0" in lbl for lbl in labels)
    assert any("R <= 1" in lbl for lbl in labels)
    assert "Optical Graph System" in str(sys)
    assert "BS.in_a" in str(sys)


def test_nested_segment_preserves_placements_and_connection_poses():
    """Nested Segment.add(sub_segment) preserves d/angle/frame, and connect(angle/frame) works on Segments."""
    inner = Segment(label="inner")
    inner.add(ThinLens(f=50 * mm, label="L1"), d=30 * mm)
    inner.add(Space(d=20 * mm))

    outer = Segment(label="outer")
    outer.add(inner)
    assert len(outer.placements) == 2
    assert outer.placements[0].d == 30 * mm

    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=532 * nm)
    sys_seg = System(source=beam).add(outer)
    sys_ref = System(source=beam).add(ThinLens(f=50 * mm), d=30 * mm).add(Space(d=20 * mm))
    np.testing.assert_allclose(
        float(sys_seg.build().run().final.w),
        float(sys_ref.build().run().final.w),
        rtol=1e-12,
    )

    # Connection with angle= targeting a Segment
    det = Plane(label="det")
    seg_t = Segment(label="tilted").add(Space(d=40 * mm)).add(det)
    sys_ang = System()
    s0 = sys_ang.add_source(beam)
    sys_ang.connect(s0, seg_t, angle=np.pi / 4)
    res_ang = sys_ang.build(record="all").run()
    pos = np.asarray(res_ang.stage(det).frame.position(), dtype=float)
    np.testing.assert_allclose(pos[0], 40 * mm * np.sin(np.pi / 4), atol=1e-6)
    np.testing.assert_allclose(pos[2], 40 * mm * np.cos(np.pi / 4), atol=1e-6)


def test_graph_validation_errors():
    """Graph compiler rejects variable ray intersections, conflicting wavelengths, and disallowed escalation."""
    wl1, wl2 = 532 * nm, 1064 * nm
    b1 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl1)
    b2 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl2)

    # 1. Conflicting WAVELENGTH across sources
    bs = BeamSplitter(R=0.5, label="BS")
    sys_wl = System()
    s1 = sys_wl.add_source(b1, frame=Frame.identity())
    s2 = sys_wl.add_source(b2, frame=Frame(x=40 * mm, z=40 * mm, yaw=-np.pi / 2))
    sys_wl.connect(s1, bs.in_a)
    sys_wl.connect(s2, bs.in_b)
    with pytest.raises(SystemValidationError, match="Conflicting binding"):
        sys_wl.build(escalate=True)

    # 2. Variable upstream pose in auto ray-intersection
    d_var = Parameter(40 * mm, name="d_var").variable()
    bs_v = BeamSplitter(R=0.5, label="BS_v")
    sys_var = System()
    sv1 = sys_var.add_source(b1, frame=Frame.identity())
    sv2 = sys_var.add_source(b1, frame=Frame(x=d_var, z=40 * mm, yaw=-np.pi / 2))
    sys_var.connect(sv1, bs_v.in_a)
    sys_var.connect(sv2, bs_v.in_b)
    with pytest.raises(SystemValidationError, match="variable Parameters"):
        sys_var.build()

    # 3. Distinct coherence IDs at combiner with escalate=False
    bs_c = BeamSplitter(R=0.5, label="BS_c")
    sys_coh = System()
    sc1 = sys_coh.add_source(b1, frame=Frame.identity(), coherence_id="laser_1")
    sc2 = sys_coh.add_source(b1, frame=Frame(x=40 * mm, z=40 * mm, yaw=-np.pi / 2), coherence_id="laser_2")
    sys_coh.connect(sc1, bs_c.in_a)
    sys_coh.connect(sc2, bs_c.in_b)
    with pytest.raises(SystemValidationError, match="escalate=True"):
        sys_coh.build(escalate=False)

    # 4. Constraint referencing variable parameter outside optical model
    outside_p = Parameter(1.0, name="outside").variable()
    sys_out = System()
    so = sys_out.add_source(b1)
    sys_out.connect(so, Plane(label="det"), d=10 * mm)
    sys_out.require(outside_p > 0.0)
    with pytest.raises(ValueError, match="outside the optical model"):
        sys_out.build()


def test_asymmetric_gaussian_slab_mach_zehnder_escalation_and_reflected_sink():
    """Mach-Zehnder with GaussianBeam + thick Slab in one arm escalates cleanly when escalate=True."""
    wl = 1064 * nm
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    bs1 = BeamSplitter(R=0.5, angle=np.pi / 4, label="BS1")
    bs2 = BeamSplitter(R=0.5, angle=np.pi / 4, label="BS2")
    m1 = Mirror(label="M1")
    m2 = Mirror(label="M2")
    det_r = Plane(label="det_r")

    L = 50 * mm
    d_slab = 4 * mm
    arm_t = Segment(label="arm_t")
    arm_t.add(Slab(d=d_slab, n=1.5, label="slab"), d=10 * mm)
    arm_t.add(m1, d=L - 10 * mm - d_slab, angle=np.pi / 4)
    arm_t.add(Space(d=L))

    arm_r = Segment(label="arm_r")
    arm_r.add(m2, d=L, angle=-np.pi / 4)
    arm_r.add(Space(d=L))

    sys = System()
    src = sys.add_source(beam)
    sys.connect(src, bs1.in_a, d=20 * mm)
    sys.connect(bs1.transmitted, arm_t)
    sys.connect(bs1.reflected, arm_r)
    sys.connect(arm_t, bs2.in_a)
    sys.connect(arm_r, bs2.in_b)
    # Connect ONLY the reflected output port -> tests reflected-only sink selection + downstream Field handoff
    sys.connect(bs2.reflected, det_r, d=20 * mm)

    res = sys.build(escalate=True, record="all").run()
    assert isinstance(res.final, Field)
    assert np.isfinite(float(res.final.power)) and float(res.final.power) >= 0.0


def test_plotting_pipeline_all_state_types():
    """Smoke-test plot_layout, plot_field, plot_spot, plot_system, and plot() across state types."""
    wl = 532 * nm

    # 1. GaussianBeam linear + dashboard
    g = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    res_g = System(source=g).add(ThinLens(f=50 * mm, label="L1"), d=20 * mm).add(Plane(label="det"), d=50 * mm).build().run()
    for fn in (plot, plot_layout, plot_system):
        fig, _ = fn(res_g)
        plt.close(fig)
    fig, _ = plot_spot(res_g.final)
    plt.close(fig)

    # 2. RayBundle
    rb = RayBundle.parallel(radius=2.0 * mm, count=7, wavelength=wl)
    res_r = System(source=rb).add(ThinLens(f=50 * mm, label="L1"), d=10 * mm).add(Plane(label="det"), d=50 * mm).build().run()
    fig, _ = plot_layout(res_r)
    plt.close(fig)
    fig, _ = plot_spot(res_r.final)
    plt.close(fig)

    # 3. MomentBeam
    mb = MomentBeam.from_m2(1.0 * mm, M2_x=1.5, wavelength=wl)
    res_m = System(source=mb).add(ThinLens(f=50 * mm)).add(Space(d=40 * mm)).build().run()
    fig, _ = plot_spot(res_m.final)
    plt.close(fig)

    # 4. Beamlets (3D Q_inv must NOT trigger Gaussian 2x2 path!)
    bl = Beamlets.from_gaussian_lattice(w0=1.0 * mm, wavelength=wl, n_grid=3)
    res_bl = System(source=bl).add(Space(d=20 * mm)).add(Plane(label="det")).build().run()
    fig, _ = plot_layout(res_bl)
    plt.close(fig)
    fig, _ = plot_spot(res_bl.final)
    plt.close(fig)

    # 5. Field (Cartesian + radial + irradiance/amplitude/phase)
    f_cart = Field(g, width=6 * mm, samples=16)
    for mode in ("irradiance", "amplitude", "phase"):
        fig, _ = plot_field(f_cart, mode=mode)
        plt.close(fig)
    f_rad = Field(g, width=6 * mm, samples=16, layout="radial")
    fig, _ = plot_field(f_rad, mode="irradiance")
    plt.close(fig)
    fig, _ = plot_spot(f_cart)
    plt.close(fig)

    # 6. Folded 2D layout
    res_fold = (
        System(source=g)
        .add(Mirror(label="M1"), d=30 * mm, angle=np.pi / 4)
        .add(Plane(label="det"), d=30 * mm)
        .build()
        .run()
    )
    fig, _ = plot_layout(res_fold, plane="xz")
    plt.close(fig)
