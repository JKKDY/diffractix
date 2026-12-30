"""Slice 4C end-to-end FieldFamily integration & top-level public API tests."""

from __future__ import annotations

import numpy as np

import diffractix as dx
from diffractix.units import deg, mm, nm


def test_public_api_exports_and_families_namespace():
    # Core geometry
    for name in (
        "Frame",
        "Surface",
        "PlaneSurface",
        "Sphere",
        "Cylinder",
        "Conic",
        "Asphere",
        "Symmetry",
    ):
        assert hasattr(dx, name), f"Missing dx.{name}"

    # States & beams
    for name in (
        "OpticalState",
        "Beam",
        "Family",
        "PlaneWave",
        "GaussianBeam",
        "MomentBeam",
        "ModalBeam",
        "Beamlets",
        "Ray",
        "RayBundle",
        "Field",
    ):
        assert hasattr(dx, name), f"Missing dx.{name}"

    # Grouped families namespace
    for fname in ("plane_wave", "gaussian", "moment", "modal", "beamlet", "field", "ray"):
        fam = getattr(dx.families, fname)
        assert isinstance(fam, dx.Family)


def test_field_family_coating_flat_stack_redheffer():
    wl = 633 * nm
    gauss = dx.GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl, n=1.0)
    field = dx.Field(gauss, width=8 * mm, samples=32)
    p_in = float(field.power)

    # Quarter-wave AR coating from n=1.0 to n=1.5: n_ar = sqrt(1.5), d = wl / (4 n_ar)
    n_ar = float(np.sqrt(1.5))
    d_ar = wl / (4.0 * n_ar)
    ar = dx.Coating([(n_ar, d_ar)], ambient_n=1.0, substrate_n=1.5, label="AR")

    sys = dx.System(source=field, ambient_n=1.0)
    sys.add(ar)
    sim = sys.build(record="all")
    res = sim.run()

    # Paraxial AR coating transmits ~100% of incident power
    p_out = float(res.final.power)
    np.testing.assert_allclose(p_out, p_in, rtol=5e-3)
    assert float(res.final.n) == 1.5


def test_field_family_tilted_detector_plane():
    wl = 1064 * nm
    gauss = dx.GaussianBeam.from_waist(w0=0.8 * mm, wavelength=wl, n=1.0)
    field = dx.Field(gauss, width=8 * mm, samples=48)

    det = dx.Plane(label="TiltedDet")
    sys = dx.System(source=field, ambient_n=1.0)
    sys.add(det, frame=dx.Frame.in_xz(x=0.0, z=10 * mm, angle=20 * deg))

    sim = sys.build(record="all")
    res = sim.run()
    assert res[det].diagnostics.method == "field.tilted_plane"
    assert res[det].diagnostics.valid is True
    assert res.final.domain == "space"
    # Tilted plane stretches the Gaussian intensity footprint along x by ~1/cos(20 deg)
    from diffractix.kernels.observables import second_moment_width

    intensity = np.sum(np.abs(np.asarray(res.final.psi)) ** 2, axis=(0, 1))
    _, wx, wy, valid = second_moment_width(intensity, res.final.x, res.final.y)
    assert bool(valid)
    assert float(wx) > float(wy)
    np.testing.assert_allclose(float(wx) / float(wy), 1.0 / np.cos(20 * deg), rtol=2e-2)


def test_field_family_curved_interface_lpia_and_paired_trace_propagation():
    wl = 1064 * nm
    gauss = dx.GaussianBeam.from_waist(w0=0.8 * mm, wavelength=wl, n=1.0)
    field = dx.Field(gauss, width=6 * mm, samples=24)
    p_in = float(field.power)

    # Weakly curved spherical interface followed by free space in glass
    iface = dx.Interface(n1=1.0, n2=1.5, R=500 * mm, label="FrontFace")
    sys = dx.System(source=field, ambient_n=1.0)
    sys.add(dx.Space(d=5 * mm))
    sys.add(iface)
    sys.add(dx.Space(d=10 * mm, n=1.5))

    sim = sys.build(record="probes")
    res = sim.run()

    # Check outgoing field is on a planar surface after B_{g,n} reconstruction + propagation
    assert res.final.surface.is_planar
    assert float(res.final.n) == 1.5
    p_out = float(res.final.power)
    # Fresnel transmission at normal incidence: 4 n1 n2 / (n1 + n2)^2 = 0.96
    np.testing.assert_allclose(p_out / p_in, 0.96, rtol=3e-2)


def test_field_family_radial_qdht_and_symmetry_breaking_promotion():
    wl = 1064 * nm
    gauss = dx.GaussianBeam.from_waist(w0=0.6 * mm, wavelength=wl, n=1.0)
    f_rad = dx.Field(gauss, width=6 * mm, samples=96, layout="radial")
    f_cart = dx.Field(gauss, width=6 * mm, samples=64, layout="cartesian")

    lens = dx.ThinLens(f=400 * mm, label="Lens")
    gap = dx.Space(d=80 * mm, label="Gap")

    # Coaxial axisymmetric system stays in 1D radial layout
    sys_rad = dx.System(lens, gap, source=f_rad, ambient_n=1.0)
    res_rad = sys_rad.build(record="all").run()
    assert res_rad.final.layout == "radial"
    assert res_rad[gap].diagnostics.method == "field.radial_qdht"

    # Compare on-axis peak amplitude against 2D Cartesian ASM
    sys_cart = dx.System(lens, gap, source=f_cart, ambient_n=1.0)
    res_cart = sys_cart.build(record="all").run()
    peak_rad = float(np.max(np.abs(np.asarray(res_rad.final.psi))))
    peak_cart = float(np.max(np.abs(np.asarray(res_cart.final.E))))
    np.testing.assert_allclose(peak_rad, peak_cart, rtol=5e-2)

    # Adding a symmetry-breaking CylindricalLens automatically promotes radial -> cartesian
    cyl = dx.CylindricalLens(fx=120 * mm, fy=np.inf, label="Cyl")
    sys_break = dx.System(lens, gap, cyl, dx.Space(d=20 * mm), source=f_rad, ambient_n=1.0)
    res_break = sys_break.build(record="all").run()
    assert res_break.final.layout == "cartesian"
    wx, wy = res_break.final.beam_width
    assert abs(float(wx) - float(wy)) / max(float(wx), float(wy)) > 0.05
