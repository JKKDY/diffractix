"""Unit and edge-case tests for optical states, Field physics, coherence, and beam combination."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from diffractix import (
    ABCD,
    Aperture,
    Beamlets,
    Cylinder,
    Field,
    Frame,
    GaussianBeam,
    Interface,
    Mirror,
    ModalBeam,
    MomentBeam,
    OpticalState,
    Plane,
    PlaneWave,
    Polarizer,
    Ray,
    RayBundle,
    Space,
    Sphere,
    System,
    SystemValidationError,
)
from diffractix.states.combine import combine_states, scale_state
from diffractix.units import mm, nm


def test_field_h_property_with_k1_and_k2_curved_paired_traces():
    """Field.H unpacks paired_H (K, 3, Ny, Nx) along axis 1 for K=1 and K=2 without crashing."""
    wl = 1064 * nm
    b1 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl, jones=(1.0, 0.0))
    b2 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl, jones=(0.0, 1.0))

    for field in (
        Field(b1, width=6 * mm, samples=16),
        Field(b1, b2, coherent=False, width=6 * mm, samples=16),
    ):
        k_expected = int(field.psi.shape[0])
        sys = System(source=field).add(Interface(n1=1.0, n2=1.5, surface=Sphere(R=100 * mm)))
        res = sys.build().run()
        out = res.final
        assert out.paired_H is not None
        assert out.paired_E is not None
        assert out.paired_E.shape == (k_expected, 3, 16, 16)
        Hx, Hy, Hz = out.H
        assert Hx.shape == (k_expected, 16, 16)
        assert Hy.shape == (k_expected, 16, 16)
        assert Hz.shape == (k_expected, 16, 16)
        assert np.all(np.isfinite(np.asarray(Hx)))

        # Propagating onward calls _ensure_domain("spectrum") using full 3-component paired_E
        sys2 = (
            System(source=field)
            .add(Interface(n1=1.0, n2=1.5, surface=Sphere(R=100 * mm)))
            .add(Space(d=10 * mm))
        )
        res2 = sys2.build().run()
        assert res2.final.paired_E is None
        assert res2.final.paired_H is None
        assert np.isfinite(float(res2.final.power)) and float(res2.final.power) > 0.0


def test_flat_mirror_pi_phase_flip_consistency():
    """Flat PEC mirror applies a consistent -1 (pi) amplitude phase flip on PlaneWave and Field."""
    wl = 532 * nm
    pw = PlaneWave(kx=0.0, ky=0.0, wavelength=wl, amplitude=1.0 + 0.0j)
    res_pw = System(source=pw).add(Mirror(reflectivity=1.0)).build().run()
    np.testing.assert_allclose(complex(res_pw.final.amplitude), -1.0 + 0.0j, atol=1e-12)

    g = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    f0 = Field(g, width=6 * mm, samples=16)
    res_f = System(source=f0).add(Mirror(reflectivity=1.0)).build().run()
    f_after = res_f.final.to_domain("space")
    np.testing.assert_allclose(np.asarray(f_after.psi), -np.asarray(f0.psi), rtol=1e-6, atol=1e-8)


def test_field_coherent_constructor_respects_relative_opl_phase():
    """Field(b1, b2, coherent=True) applies relative OPL phase (constructive at 0, destructive at lambda/2)."""
    wl = 1000 * nm
    b0 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    b_same = replace(b0.numeric(), opl=0.0)
    b_half = replace(b0.numeric(), opl=0.5 * wl)

    f_const = Field(b_same, b_same, coherent=True, width=6 * mm, samples=16)
    f_destr = Field(b_same, b_half, coherent=True, width=6 * mm, samples=16)

    p0 = float(Field(b_same, width=6 * mm, samples=16).power)
    np.testing.assert_allclose(float(f_const.power), 4.0 * p0, rtol=1e-5)
    np.testing.assert_allclose(float(f_destr.power), 0.0, atol=1e-10)


def test_polymorphic_scale_and_custom_state():
    """All built-in states and custom OpticalState subclasses scale polymorphically."""
    wl = 532 * nm
    coeff = 0.5 + 0.5j  # |coeff|^2 = 0.5
    f_target = Frame(z=10 * mm)

    states = [
        PlaneWave(kx=0.0, ky=0.0, wavelength=wl, n=1.0).numeric(),
        GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl).numeric(),
        ModalBeam.hg(1, 0, w0=1.0 * mm, wavelength=wl).numeric(),
        Beamlets.from_gaussian_lattice(w0=1.0 * mm, wavelength=wl, n_grid=3).numeric(),
        Ray(x=0.0, y=0.0, z=0.0, dx=0.0, dy=0.0, dz=1.0, power=2.0, n=1.0).numeric(),
        RayBundle.parallel(radius=1.0 * mm, count=5, power=2.0, n=1.0).numeric(),
        MomentBeam.from_m2(1.0 * mm, M2_x=1.5, wavelength=wl, power=2.0).numeric(),
        Field(GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl), width=6 * mm, samples=16).numeric(),
    ]
    for st in states:
        scaled = scale_state(st, coeff, frame_out=f_target)
        assert scaled.frame is f_target

    # Custom OpticalState implementing scale() works in combine_states without modifying combine.py
    @dataclass(eq=False, kw_only=True)
    class CustomState(OpticalState):
        amp: Any = 1.0

        def scale(self, c: Any, *, frame_out: Frame | None = None) -> CustomState:
            return replace(self, amp=self.amp * c, frame=self.frame if frame_out is None else frame_out)

    cs = CustomState(amp=2.0)
    out = combine_states(cs, None, 0.5j, 0.0, frame_out=f_target)
    assert isinstance(out, CustomState)
    assert out.amp == 1.0j
    assert out.frame is f_target


def test_combine_states_validation_and_edge_cases():
    """combine_states rejects mismatched grids/wavelengths/ambient n and non-FieldLike escalation."""
    wl1, wl2 = 532 * nm, 1064 * nm
    g1 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl1).numeric()
    g2 = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl2).numeric()
    with pytest.raises(ValueError, match="wavelengths"):
        combine_states(g1, g2, 0.5, 0.5)

    f_a = Field(g1, width=6 * mm, samples=16).numeric()
    f_b_grid = Field(g1, width=8 * mm, samples=16).numeric()
    with pytest.raises(ValueError, match="mismatched spatial grids"):
        combine_states(f_a, f_b_grid, 0.5, 0.5)

    f_b_n = replace(f_a, n=1.5)
    with pytest.raises(ValueError, match="ambient refractive indices"):
        combine_states(f_a, f_b_n, 0.5, 0.5)

    # MomentBeam is not FieldLike -> cannot escalate to Field
    m1 = MomentBeam.from_m2(1.0 * mm, M2_x=1.5, wavelength=wl1).numeric()
    m2 = MomentBeam.from_m2(1.0 * mm, M2_x=1.5, wavelength=wl1).numeric()
    with pytest.raises(TypeError, match="FieldLike"):
        combine_states(m1, m2, 0.5, 0.5, escalate=True)

    # escalate=False rejects distinct coherence IDs
    g_a = replace(g1, coherence_id="A")
    g_b = replace(g1, coherence_id="B")
    with pytest.raises(ValueError, match="escalate=True"):
        combine_states(g_a, g_b, 0.5, 0.5, escalate=False)


def test_modal_family_rejects_shifted_coupled_abcd_and_escalates():
    """ModalFamily rejects non-separable/shifted pure Paraxial4x4 elements (without FieldMask)."""
    from diffractix import OpticalElement
    from diffractix.backend import xp

    @dataclass(eq=False, kw_only=True)
    class ShiftedABCD(OpticalElement):
        dx: float = 1e-4

        def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
            return xp.eye(4), xp.array([self.dx, 0.0, 0.0, 0.0])

    mb = ModalBeam.hg(1, 0, w0=1.0 * mm, wavelength=532 * nm)
    sys = System(source=mb).add(ShiftedABCD())
    with pytest.raises(SystemValidationError):
        sys.build(escalate=False)

    # Separable real ABCD still runs natively in ModalFamily
    lens_abcd = ABCD(A=1.0, B=0.0, C=-1.0 / (50 * mm), D=1.0)
    res = System(source=mb).add(lens_abcd).add(Space(d=25 * mm)).build(escalate=False).run()
    assert isinstance(res.final, ModalBeam)


def test_ray_zero_direction_guard_and_cylinder_intersection():
    """Ray rejects zero direction vector; RayBundle intersects Cylinder surfaces accurately."""
    with pytest.raises(ValueError, match="non-zero"):
        Ray(dx=0.0, dy=0.0, dz=0.0)

    bundle = RayBundle.parallel(radius=2.0 * mm, count=5)
    cyl = Cylinder(R=50 * mm, axis="y")
    sys = System(source=bundle).add(Interface(n1=1.0, n2=1.5, surface=cyl)).add(Space(d=100 * mm))
    res = sys.build().run()
    assert bool(np.all(np.asarray(res.final.valid)))
    # Focusing in x only (axis='y'): rays should converge toward x=0
    x_in = np.asarray(bundle.X)[:, 0]
    x_out = np.asarray(res.final.X)[:, 0]
    assert np.std(x_out) < np.std(x_in)


def test_composite_mask_fuses_polarizer_and_aperture():
    """CompositeMaskNode fuses adjacent Polarizer (JonesMask) and Aperture (FieldMask) cleanly."""
    wl = 532 * nm
    g = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl, jones=(1.0, 0.0))
    f_cart = Field(g, width=6 * mm, samples=16)

    sys = (
        System(source=f_cart)
        .add(Polarizer(angle=np.pi / 4))
        .add(Aperture(radius=1.5 * mm))
        .add(Plane(label="det"))
    )
    res = sys.build(record="probes").run()
    # Power must be strictly less than cos^2(pi/4) = 0.5 due to aperture clipping
    assert 0.0 < float(res.final.power) < 0.5 * float(f_cart.power)

    # Radial layout with Polarizer + circular Aperture
    f_rad = Field(g, width=6 * mm, samples=16, layout="radial")
    res_rad = (
        System(source=f_rad)
        .add(Polarizer(angle=np.pi / 4))
        .add(Aperture(radius=1.5 * mm))
        .add(Plane(label="det"))
        .build(record="probes")
        .run()
    )
    assert 0.0 < float(res_rad.final.power) < 0.5 * float(f_rad.power)
