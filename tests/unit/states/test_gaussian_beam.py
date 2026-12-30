"""GaussianBeam 4x4 state, factories, physical domains, overlap, and backend-neutral derivatives."""

import numpy as np
import pytest

from diffractix import Frame, GaussianBeam, Parameter, Space, Symmetry, System, ThinLens
from diffractix.backend import grad, hessian, jacobian, jit, xp
from diffractix.kernels.observables import Z_VAC
from diffractix.system.symbols import WAVELENGTH


FACTORIES = (
    (GaussianBeam.from_waist, {"w0": 1e-3}),
    (GaussianBeam.from_w_and_R, {"w": 1e-3, "R": np.inf}),
    (GaussianBeam.from_divergence, {"theta": 0.01}),
    (GaussianBeam.from_fiber_tip, {"NA": 0.1}),
    (GaussianBeam.from_fiber_tip, {"MFD": 2e-3}),
)


@pytest.mark.parametrize("factory, arguments", FACTORIES, ids=["waist", "wavefront", "divergence", "NA", "MFD"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_factory_rejects_nonpositive_or_nonfinite_size(factory, arguments, value):
    arguments = dict(arguments)
    name = next(iter(arguments))
    arguments[name] = value
    with pytest.raises(ValueError, match=rf"{name}.*finite.*positive"):
        factory(wavelength=1e-6, **arguments)


@pytest.mark.parametrize("name", ["wavelength", "n"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_factories_validate_wavelength_and_medium_before_computation(name, value):
    for factory, arguments in FACTORIES:
        inputs = dict(arguments, wavelength=1e-6, n=1.5)
        inputs[name] = value
        with pytest.raises(ValueError, match=rf"{name}.*finite.*positive"):
            factory(**inputs)


@pytest.mark.parametrize("value", [True, np.bool_(True), 1j, "0.001", object()])
def test_factory_rejects_non_real_size(value):
    with pytest.raises(TypeError, match="w0.*real"):
        GaussianBeam.from_waist(value, wavelength=1e-6)


def test_factories_describe_the_same_waist_in_a_non_air_medium():
    width, wavelength, index = 8e-4, 1.064e-6, 1.5
    beams = (
        GaussianBeam.from_waist(width, wavelength, n=index),
        GaussianBeam.from_w_and_R(width, np.inf, wavelength, n=index),
        GaussianBeam.from_divergence(wavelength / (np.pi * index * width), wavelength, n=index),
        GaussianBeam.from_fiber_tip(wavelength, NA=wavelength / (np.pi * width), n=index),
        GaussianBeam.from_fiber_tip(wavelength, MFD=2 * width, n=index),
    )
    expected_q = 1j * np.pi * width**2 * index / wavelength
    for declaration in beams:
        beam = declaration.numeric()
        assert beam.q == pytest.approx(expected_q)
        assert beam.w == pytest.approx(width)
        assert beam.wx == pytest.approx(width)
        assert beam.wy == pytest.approx(width)
        assert beam.n == index
        assert beam.refractive_index == index


@pytest.mark.parametrize("radius", [0.2, -0.2, np.inf, -np.inf])
def test_wavefront_radius_allows_both_signs_and_plane_limit(radius):
    beam = GaussianBeam.from_w_and_R(1e-3, radius, 1e-6).numeric()
    expected_inverse_q = (0.0 if np.isinf(radius) else 1.0 / radius) - 1j / np.pi
    assert 1 / beam.q == pytest.approx(expected_inverse_q)


@pytest.mark.parametrize("radius", [0.0, np.nan])
def test_wavefront_radius_rejects_singular_or_nan_values(radius):
    with pytest.raises(ValueError, match="R"):
        GaussianBeam.from_w_and_R(1e-3, radius, 1e-6)


@pytest.mark.parametrize("position", [np.nan, np.inf, -np.inf])
def test_waist_position_must_be_finite(position):
    with pytest.raises(ValueError, match="z0.*finite"):
        GaussianBeam.from_waist(1e-3, 1e-6, z0=position)


def test_fiber_mode_needs_exactly_one_of_na_and_mfd():
    with pytest.raises(ValueError, match="NA.*MFD"):
        GaussianBeam.from_fiber_tip(1e-6)
    with pytest.raises(ValueError, match="not both"):
        GaussianBeam.from_fiber_tip(1e-6, NA=0.1, MFD=50e-6)
    assert GaussianBeam.from_fiber_tip(1e-6, NA=0.1).numeric().w == pytest.approx(1e-6 / (np.pi * 0.1))
    assert GaussianBeam.from_fiber_tip(1e-6, MFD=50e-6).numeric().w == pytest.approx(25e-6)


def test_astigmatic_factories_and_validation():
    beam = GaussianBeam.from_waist((5e-4, 1e-3), wavelength=1e-6, z0=(0.02, -0.03), n=1.5).numeric()
    assert beam.wx > 5e-4 and beam.wy > 1e-3
    assert beam.qx.real == pytest.approx(-0.02)
    assert beam.qy.real == pytest.approx(0.03)
    assert beam.symmetries == (Symmetry.MIRROR_X | Symmetry.MIRROR_Y | Symmetry.SEPARABLE)

    round_beam = GaussianBeam.from_waist(5e-4, wavelength=1e-6).numeric()
    assert round_beam.symmetries == (Symmetry.ROTATIONAL | Symmetry.SEPARABLE)

    off_axis = GaussianBeam.from_waist(5e-4, wavelength=1e-6, centroid=[1e-4, 0.0, 0.0, 0.0]).numeric()
    assert off_axis.symmetries is Symmetry.NONE

    with pytest.raises(ValueError, match="2-tuple"):
        GaussianBeam.from_waist((1e-3, 2e-3, 3e-3), wavelength=1e-6)
    with pytest.raises(ValueError, match="Q_inv"):
        GaussianBeam(Q_inv=np.eye(3, dtype=complex), wavelength=1e-6)
    with pytest.raises(ValueError, match="centroid"):
        GaussianBeam.from_waist(1e-3, 1e-6, centroid=[0.0, 0.0])
    with pytest.raises(ValueError, match="jones"):
        GaussianBeam.from_waist(1e-3, 1e-6, jones=[1.0])


def test_waist_factory_first_second_and_nested_derivatives_and_jit():
    w0_p = Parameter(1.2e-3).variable()
    wl_p = Parameter(0.9e-6).variable()
    n_p = Parameter(1.5).variable()
    z0_p = Parameter(-0.02).variable()

    beam = GaussianBeam.from_waist(w0_p, wl_p, z0=z0_p, n=n_p)
    sim = System(source=beam).build()
    idx = sim._optics_program.parameter_indices
    order = (idx[id(w0_p)], idx[id(wl_p)], idx[id(n_p)], idx[id(z0_p)])

    def moments(t):
        theta = xp.stack([1e-3 * t[0], 1e-6 * t[1], t[2], 0.01 * t[3]])
        ordered = xp.stack([
            theta[order.index(i)] for i in range(4)
        ])
        out = sim.run(ordered).source
        return xp.stack((xp.real(out.q) / 0.01, xp.imag(out.q) / np.pi))

    a, b, c, z = 1.2, 0.9, 1.5, -2.0
    scale_pt = xp.array([a, b, c, z])
    expected_gradient = [2 * a * c / b, -a * a * c / b**2, a * a / b, 0]
    expected_hessian = np.array([
        [2 * c / b, -2 * a * c / b**2, 2 * a / b, 0],
        [-2 * a * c / b**2, 2 * a * a * c / b**3, -a * a / b**2, 0],
        [2 * a / b, -a * a / b**2, 0, 0],
        [0, 0, 0, 0],
    ])
    f = lambda t: moments(t)[1]
    reference = lambda t: t[0] ** 2 * t[2] / t[1]
    nested = lambda function: hessian(lambda t: xp.sum(grad(function)(t) ** 2))
    for function, expected in (
        (moments, [-z, a * a * c / b]),
        (jacobian(moments), [[0, 0, 0, -1], expected_gradient]),
        (grad(f), expected_gradient),
        (hessian(f), expected_hessian),
        (nested(f), nested(reference)(scale_pt)),
    ):
        np.testing.assert_allclose(function(scale_pt), expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(jit(function)(scale_pt), expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("kind", ["wavefront", "divergence", "NA", "MFD"])
def test_other_factory_derivatives_and_jit_match_independent_formulas(kind):
    a_p = Parameter(0.3).variable()
    wl_p = Parameter(0.8).variable()
    n_p = Parameter(1.5).variable()
    r_p = Parameter(-0.2).variable()

    if kind == "wavefront":
        beam = GaussianBeam.from_w_and_R(a_p, r_p, wl_p, n=n_p)
        sim = System(source=beam).build()
        idx = sim._optics_program.parameter_indices
        order = (idx[id(a_p)], idx[id(wl_p)], idx[id(n_p)], idx[id(r_p)])
        def imaginary_q(t):
            ordered = xp.stack([t[order.index(i)] for i in range(4)])
            return xp.imag(sim.run(ordered).source.q)
        def reference(t):
            a, wavelength, n, radius = t
            return xp.imag(1 / (1 / radius - 1j * wavelength / (np.pi * n * a**2)))
        point = xp.array([0.3, 0.8, 1.5, -0.2])
    else:
        if kind == "divergence":
            beam = GaussianBeam.from_divergence(a_p, wl_p, n=n_p)
            reference = lambda t: t[1] / (np.pi * t[2] * t[0] ** 2)
        elif kind == "NA":
            beam = GaussianBeam.from_fiber_tip(wl_p, NA=a_p, n=n_p)
            reference = lambda t: t[1] * t[2] / (np.pi * t[0] ** 2)
        else:
            beam = GaussianBeam.from_fiber_tip(wl_p, MFD=a_p, n=n_p)
            reference = lambda t: np.pi * (t[0] / 2) ** 2 * t[2] / t[1]
        sim = System(source=beam).build()
        idx = sim._optics_program.parameter_indices
        order = (idx[id(a_p)], idx[id(wl_p)], idx[id(n_p)])
        def imaginary_q(t):
            ordered = xp.stack([t[order.index(i)] for i in range(3)])
            return xp.imag(sim.run(ordered).source.q)
        point = xp.array([0.3, 0.8, 1.5])

    for differentiate in (lambda f: f, grad, hessian):
        expected = differentiate(reference)(point)
        function = differentiate(imaginary_q)
        np.testing.assert_allclose(function(point), expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(jit(function)(point), expected, rtol=1e-11, atol=1e-12)


def test_gaussian_properties_follow_the_complex_q_definition_in_glass():
    wavelength, index = 1.064e-6, 1.5
    q = 0.03 + 0.04j
    beam = GaussianBeam.from_q(q, wavelength=wavelength, n=index).numeric()
    waist = np.sqrt(0.04 * wavelength / (np.pi * index))

    np.testing.assert_allclose(
        [
            beam.w, beam.beam_width, beam.R, beam.z_r, beam.z0, beam.w0,
            beam.divergence_angle, beam.NA, beam.gouy_phase,
        ],
        [
            np.sqrt(wavelength / (16 * np.pi * index)),
            np.sqrt(wavelength / (16 * np.pi * index)),
            1 / 12,
            0.04,
            -0.03,
            waist,
            wavelength / (np.pi * index * waist),
            wavelength / (np.pi * waist),
            np.arctan2(0.03, 0.04),
        ],
        rtol=1e-12,
    )
    assert beam.bindings[WAVELENGTH.key] == wavelength


@pytest.mark.parametrize("distance", [0.0, 0.08])
def test_gaussian_free_space_propagation_matches_analytical_beam_envelope(distance):
    width, wavelength, index = 0.7e-3, 1.064e-6, 1.33
    rayleigh_range = np.pi * index * width**2 / wavelength
    source = GaussianBeam.from_waist(width, wavelength, n=index)
    propagated = System(Space(d=distance), source=source, ambient_n=index).build().run().final
    expected_width = width * np.sqrt(1 + (distance / rayleigh_range) ** 2)

    assert propagated.q == pytest.approx(distance + 1j * rayleigh_range)
    assert propagated.w == pytest.approx(expected_width)
    if distance == 0:
        assert np.isinf(propagated.R)
    else:
        assert propagated.R == pytest.approx(distance + rayleigh_range**2 / distance)
    assert source.numeric().q == pytest.approx(1j * rayleigh_range)


def test_overlap_matches_waist_size_formula_and_is_symmetric():
    first_width, second_width = 0.7e-3, 1.1e-3
    first = GaussianBeam.from_waist(first_width, 1.064e-6, n=1.5).numeric()
    second = GaussianBeam.from_waist(second_width, 1.064e-6, n=1.5).numeric()
    expected = 4 * first_width**2 * second_width**2 / (first_width**2 + second_width**2) ** 2

    assert first.overlap_with(first) == pytest.approx(1.0)
    assert first.overlap_with(second) == pytest.approx(expected)
    assert second.overlap_with(first) == pytest.approx(expected)
    assert 0 < expected < 1


def test_overlap_handles_polarized_beams():
    b_x = GaussianBeam.from_waist(0.7e-3, 1.064e-6, jones=[1.0, 0.0]).numeric()
    b_y = GaussianBeam.from_waist(0.7e-3, 1.064e-6, jones=[0.0, 1.0]).numeric()
    b_diag = GaussianBeam.from_waist(0.7e-3, 1.064e-6, jones=[1.0, 1.0]).numeric()

    assert b_x.overlap_with(b_y) == pytest.approx(0.0, abs=1e-15)
    assert b_x.overlap_with(b_diag) == pytest.approx(0.5)


def test_overlap_is_preserved_by_common_lossless_lens_and_drift():
    first = GaussianBeam.from_q(0.02 + 0.04j, wavelength=1.064e-6, n=1.33)
    second = GaussianBeam.from_q(-0.01 + 0.06j, wavelength=1.064e-6, n=1.33)
    elements = (ThinLens(f=0.12), Space(d=0.03))

    propagated_first = System(*elements, source=first, ambient_n=1.33).build().run().final
    propagated_second = System(*elements, source=second, ambient_n=1.33).build().run().final

    assert propagated_first.overlap_with(propagated_second) == pytest.approx(
        float(first.numeric().overlap_with(second.numeric())), rel=1e-12,
    )


def test_waist_envelope_derivatives_remain_finite_through_plane_curvature():
    width, wavelength = 0.7e-3, 1.064e-6
    rayleigh_range = np.pi * width**2 / wavelength
    d = Parameter(0.0).variable()
    sim = System(Space(d=d), source=GaussianBeam.from_waist(width, wavelength)).build()
    envelope = lambda distance: sim.run(xp.reshape(distance, (1,))).final.w

    for function, expected in (
        (envelope, width),
        (grad(envelope), 0.0),
        (hessian(envelope), width / rayleigh_range**2),
    ):
        np.testing.assert_allclose(function(0.0), expected, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(jit(function)(0.0), expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    "q",
    [0, 1.0, -1j, 1 - 1j, complex(np.nan, 1), complex(0, np.nan), complex(np.inf, 1), complex(0, np.inf)],
)
def test_invalid_q_is_rejected_by_from_q(q):
    with pytest.raises(ValueError, match="Invalid q-parameter"):
        GaussianBeam.from_q(q, wavelength=1e-6, n=1)


def test_q_validation_accepts_small_positive_rayleigh_range_without_epsilon():
    beam = GaussianBeam.from_q(1e-20j, wavelength=1e-6, n=1).numeric()
    assert beam.w == pytest.approx(np.sqrt(1e-26 / np.pi), rel=1e-12, abs=0)
    assert np.isinf(beam.R)


def test_numerical_Q_inv_preserves_traced_derivatives():
    cls = GaussianBeam.numerical_type()

    def width(t):
        q = t[0] + 1j * t[1]
        inv_q = 1.0 / q
        Q_inv = xp.stack([xp.stack([inv_q, 0.0 + 0.0j]), xp.stack([0.0 + 0.0j, inv_q])])
        return cls(Q_inv=Q_inv, wavelength=1e-6, n=1.0).w

    point = xp.array([0.02, 0.03])
    reference = lambda t: xp.sqrt(1e-6 / np.pi * (t[0] ** 2 + t[1] ** 2) / t[1])
    for transform in (lambda f: f, grad, hessian):
        expected = transform(reference)(point)
        np.testing.assert_allclose(transform(width)(point), expected, rtol=1e-11)
        np.testing.assert_allclose(jit(transform(width))(point), expected, rtol=1e-11)


def test_factories_preserve_direct_backend_tracing_and_jit():
    def radius_from_R(R):
        return GaussianBeam.from_w_and_R(w=1e-3, R=R, wavelength=1e-6).numeric().R

    def width_from_R(R):
        return GaussianBeam.from_w_and_R(w=1e-3, R=R, wavelength=1e-6).numeric().w

    def width_from_w(w):
        return GaussianBeam.from_w_and_R(w=w, R=0.5, wavelength=1e-6).numeric().w

    def rayleigh_from_q(zr):
        return GaussianBeam.from_q(q=0.1 + 1j * zr, wavelength=1e-6).numeric().z_r

    for fn, val, expected_val, expected_grad in (
        (radius_from_R, 0.5, 0.5, 1.0),
        (width_from_R, 0.5, 1e-3, 0.0),
        (width_from_w, 1e-3, 1e-3, 1.0),
        (rayleigh_from_q, 0.5, 0.5, 1.0),
    ):
        np.testing.assert_allclose(fn(val), expected_val, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(jit(fn)(val), expected_val, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(grad(fn)(val), expected_grad, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(jit(grad(fn))(val), expected_grad, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("index_offset, compatible", [(5e-7, True), (2e-6, False)])
def test_overlap_medium_tolerance_is_one_part_per_million_and_symmetric(index_offset, compatible):
    first = GaussianBeam.from_waist(1e-3, 1e-6, n=1.0).numeric()
    second = GaussianBeam.from_waist(1e-3, 1e-6, n=1.0 + index_offset).numeric()
    for left, right in ((first, second), (second, first)):
        if compatible:
            assert left.overlap_with(right) == pytest.approx(1.0, abs=1e-6)
        else:
            with pytest.raises(ValueError, match="media"):
                left.overlap_with(right)


@pytest.mark.parametrize("wavelength", [1e-9, 1e-6, 1e-3])
@pytest.mark.parametrize("relative_difference,compatible", [(0.5e-6, True), (2e-6, False)])
def test_overlap_wavelength_tolerance_is_relative_and_symmetric(wavelength, relative_difference, compatible):
    first = GaussianBeam.from_q(1j, wavelength=wavelength, n=1).numeric()
    second = GaussianBeam.from_q(1j, wavelength=wavelength * (1 + relative_difference), n=1).numeric()
    for left, right in ((first, second), (second, first)):
        if compatible:
            assert left.overlap_with(right) == pytest.approx(1.0)
        else:
            with pytest.raises(ValueError, match="wavelength"):
                left.overlap_with(right)


def test_overlap_wavelength_tolerance_accepts_float32_rounding():
    first = GaussianBeam.from_q(1j, wavelength=1.064e-6, n=1).numeric()
    rounded = GaussianBeam.from_q(1j, wavelength=np.float32(1.064e-6), n=1).numeric()
    assert first.overlap_with(rounded) == pytest.approx(1.0)
    assert rounded.overlap_with(first) == pytest.approx(1.0)


def test_power_scale_and_field_sampling_contract():
    wl, w0 = 1.064e-6, 0.5e-3
    beam = GaussianBeam.from_waist(w0, wl, amplitude=2.0).numeric()
    expected_power = 4.0 * 0.5 * np.pi * w0 * w0
    assert beam.power == pytest.approx(expected_power, rel=1e-12)

    target_frame = Frame(z=0.1)
    scaled = beam.scale(0.5j, frame_out=target_frame)
    assert scaled.power == pytest.approx(0.25 * expected_power, rel=1e-12)
    assert scaled.frame is target_frame
    assert beam.power == pytest.approx(expected_power, rel=1e-12)

    E0 = beam.sample_field(xp.array([0.0]), xp.array([0.0]))
    np.testing.assert_allclose(np.abs(np.asarray(E0)), 2.0 * np.sqrt(2.0 * Z_VAC), rtol=1e-12)
    hint = beam.grid_hint()
    assert hint.x_bounds == pytest.approx((-4.0 * w0, 4.0 * w0))
    assert hint.y_bounds == pytest.approx((-4.0 * w0, 4.0 * w0))
