"""Unit and edge-case tests for built-in elements, protocols, composites, and public API hygiene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

import diffractix as dx
from diffractix import (
    ABCD,
    GRIN,
    Aperture,
    BeamSplitter,
    Coating,
    CylindricalLens,
    Field,
    FieldMask,
    Filter,
    FourF,
    GaussianAperture,
    GaussianBeam,
    Grating,
    Interface,
    Jones,
    JonesMask,
    Mirror,
    OpticalElement,
    Paraxial2x2,
    Paraxial4x4,
    Periodic,
    PhaseGradient,
    Plane,
    PlaneWave,
    Polarizer,
    Retarder,
    Slab,
    Solver,
    Space,
    Symmetry,
    System,
    Telescope,
    ThickLens,
    ThinLens,
    parameter,
)
from diffractix.backend import grad, xp
from diffractix.graph import Node, Parameter
from diffractix.units import mm, nm, um


def test_public_top_level_api_hygiene():
    """Compiler/simulation internals stay in submodules and do not pollute top-level __all__."""
    for leaked in (
        "CompileContext",
        "compile_system",
        "CompiledStage",
        "SimulationResultView",
        "Connection",
        "Port",
    ):
        assert leaked not in dx.__all__
        assert not hasattr(dx, leaked)


def test_beam_splitter_unitarity_ad_and_reverse():
    """BeamSplitter S^H S = I for all R in [0, 1] and phase; reverse() shares params; _paired_with hidden."""
    for R_val in (0.0, 0.25, 0.5, 0.8, 1.0):
        for phase_val in (0.0, np.pi / 4, np.pi / 2, 1.23):
            bs = BeamSplitter(R=R_val, phase=phase_val, label="BS").numeric()
            t_a, r_ab, r_ba, t_b = bs.scattering_coefficients()
            S = np.array([[t_a, r_ab], [r_ba, t_b]], dtype=complex)
            np.testing.assert_allclose(S.conj().T @ S, np.eye(2), atol=1e-12)

    R_p = Parameter(0.5, name="R").variable(bounds=(0.0, 1.0))
    bs = BeamSplitter(R=R_p, label="BS1")
    bs_ret = bs.reverse()
    assert bs_ret._paired_with is bs
    assert "_paired_with" not in repr(bs)
    assert "_paired_with" not in repr(bs_ret)
    with pytest.raises(TypeError):
        BeamSplitter(R=0.5, _paired_with=bs)  # type: ignore[call-arg]

    # Differentiability of scattering coefficients w.r.t. R
    def trans_power(r_val):
        b = BeamSplitter.numerical_type()(R=r_val, phase=np.pi / 2, angle=np.pi / 4)
        t_a, _, _, _ = b.scattering_coefficients()
        return xp.real(t_a * xp.conj(t_a))

    np.testing.assert_allclose(float(grad(trans_power)(0.3)), -1.0, atol=1e-6)


def test_grin_c2_continuity_at_g_zero():
    """GRIN B(g) = sin(g*d)/g is C^2 smooth at g = 0 (first deriv 0, second deriv -d^3/3)."""
    d_val = 20.0 * mm

    def grin_B(g_val):
        el = GRIN.numerical_type()(d=d_val, g=g_val, n=1.5)
        _, B, _, _ = el.paraxial_2x2(1.5, 532 * nm)
        return B

    np.testing.assert_allclose(float(grin_B(0.0)), d_val, rtol=1e-12)
    np.testing.assert_allclose(float(grad(grin_B)(0.0)), 0.0, atol=1e-12)
    # Compare 2nd derivative via finite difference of grad around 0
    eps = 1e-4
    d2_num = (float(grad(grin_B)(eps)) - float(grad(grin_B)(-eps))) / (2.0 * eps)
    np.testing.assert_allclose(d2_num, -(d_val**3) / 3.0, rtol=1e-4)


def test_jones_elements_protocol_separation_and_malus_law():
    """Polarizer, Retarder, and Jones implement JonesMask and NOT FieldMask."""
    pol = Polarizer(angle=np.pi / 4)
    ret = Retarder(angle=0.0, retardance=np.pi / 2)
    jm = Jones.from_matrix([[1.0, 0.0], [0.0, -1.0]])

    for el in (pol, ret, jm):
        assert isinstance(el, JonesMask)
        assert not isinstance(el, FieldMask)
        assert not hasattr(el, "mask")
        assert isinstance(el, Paraxial2x2)
        assert isinstance(el, Paraxial4x4)

    with pytest.raises(ValueError, match="shape"):
        Jones.from_matrix([1.0, 0.0])

    # Malus's law: horizontal beam -> polarizer at theta -> power = cos^2(theta) * P_in
    theta = np.pi / 6
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=532 * nm, jones=(1.0, 0.0))
    sys = System(source=beam).add(Polarizer(angle=theta))
    res = sys.build().run()
    np.testing.assert_allclose(
        float(res.final.power) / float(beam.numeric().power),
        np.cos(theta) ** 2,
        rtol=1e-12,
    )

    # Quarter-wave plate at 45 deg converts horizontal -> circular polarization
    pw = PlaneWave(kx=0.0, ky=0.0, wavelength=532 * nm, jones=(1.0, 0.0))
    sys_qwp = System(source=pw).add(Retarder(angle=np.pi / 4, retardance=np.pi / 2))
    res_qwp = sys_qwp.build().run()
    j_out = np.asarray(res_qwp.final.jones)
    np.testing.assert_allclose(np.abs(j_out[0]), np.abs(j_out[1]), rtol=1e-10)
    np.testing.assert_allclose(np.sum(np.abs(j_out) ** 2), 1.0, rtol=1e-10)


def test_cylindrical_lens_variable_angle_ad():
    """CylindricalLens has smooth finite AD gradients w.r.t. angle even at angle=0."""
    angle_p = Parameter(0.0, name="angle").variable()
    beam = GaussianBeam.from_waist(w0=(1.0 * mm, 2.0 * mm), wavelength=532 * nm)
    sys = System(source=beam).add(CylindricalLens(fx=50 * mm, angle=angle_p)).add(Space(d=40 * mm))
    sim = sys.build()

    def loss(theta):
        res = sim.run(theta)
        return res.final.wx

    g = grad(loss)(np.array([0.0]))
    assert np.all(np.isfinite(g))


def test_builtin_protocols_and_composites():
    """Check protocol membership across built-in elements and composite expansions."""
    assert isinstance(ThinLens(f=50 * mm), (Paraxial2x2, Paraxial4x4, FieldMask, PhaseGradient))
    assert isinstance(Aperture(radius=1 * mm), FieldMask)
    assert isinstance(GaussianAperture(a=1 * mm), (Paraxial2x2, Paraxial4x4, FieldMask))
    assert isinstance(Filter(transmission=0.5), FieldMask)
    assert isinstance(Grating(period=10 * um), (FieldMask, PhaseGradient, Periodic))
    assert isinstance(ABCD(A=1, B=0, C=0, D=1), (Paraxial2x2, Paraxial4x4))
    assert isinstance(Interface(n1=1.0, n2=1.5), OpticalElement)
    assert isinstance(Mirror(), OpticalElement)
    assert isinstance(Plane(), OpticalElement)

    # Composites expand cleanly and run
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=532 * nm)
    for comp in (
        Slab(d=5 * mm, n=1.5),
        ThickLens(R1=100 * mm, R2=-100 * mm, d=4 * mm, n=1.5),
        FourF(f1=50 * mm, f2=50 * mm),
        Telescope(f1=100 * mm, f2=50 * mm),
        Coating(layers=((1.38, 96 * nm),), substrate_n=1.5),
    ):
        res = System(source=beam).add(comp).build().run()
        assert np.isfinite(float(res.final.w))


def test_custom_one_class_optical_element_and_solver():
    """A user-defined 1-class OpticalElement with self.require() and non-init attrs works end-to-end."""

    @dataclass(eq=False, kw_only=True)
    class CustomAttenuator(OpticalElement):
        alpha: Node = parameter(0.5)
        tag: str = "custom"

        def __post_init__(self):
            super().__post_init__()
            if getattr(type(self), "_is_numerical", False):
                return
            self.require(self.alpha >= 0.0, label="alpha >= 0")
            self.require(self.alpha <= 1.0, label="alpha <= 1")

        @property
        def symmetries(self) -> Symmetry:
            return Symmetry.UNIFORM

        @property
        def band_limited(self) -> bool:
            return True

        def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
            return xp.sqrt(self.alpha)

    alpha_p = Parameter(0.2, name="alpha").variable(bounds=(0.01, 1.0))
    el = CustomAttenuator(alpha=alpha_p, label="att")
    beam = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=532 * nm)
    field = Field(beam, width=6 * mm, samples=16)

    sys = System(source=field).add(el)
    sim = sys.build()
    sol = (
        Solver(sim)
        .target(value=lambda r: r.final.power, target=0.64 * float(field.power))
        .solve(optimizer="scipy")
    )
    assert sol.success
    np.testing.assert_allclose(float(sol.value(alpha_p)), 0.64, rtol=1e-3)
