import copy
import math

import numpy as np
import pytest

from diffractix import Symmetry
from diffractix.compiler import CompileContext
from diffractix.elements import (
    ABCD,
    GRIN,
    Aperture,
    FieldMask,
    GaussianAperture,
    Interface,
    Mirror,
    Paraxial2x2,
    Paraxial4x4,
    PhaseGradient,
    Plane,
    Space,
    ThinLens,
)
from diffractix.geometry import PlaneSurface, Sphere
from diffractix.graph import (
    InputNode,
    Parameter,
    Symbol,
    compile_graph,
)
from diffractix.solver.constraint import Constraint


def evaluate_matrix(element, bindings=None, n=1.0, wavelength=1064e-9):
    """Evaluate an element's 2x2 Paraxial2x2 transfer matrix numerically."""
    num = element.numeric(bindings=bindings or {})
    a, b, c, d = num.paraxial_2x2(n, wavelength)
    return np.asarray([[a, b], [c, d]])


# ----------------------------
# VALIDATION AND DOMAIN LIMITS
# ----------------------------
@pytest.mark.parametrize("value", (0.5, -0.5, np.inf, -np.inf))
def test_thin_lens_validation_accepts_any_nonzero_focal_length(value):
    ThinLens(f=value).validate()


@pytest.mark.parametrize("zero", [0.0, -0.0, 0], ids=["0.0", "-0.0", "0"])
def test_thin_lens_validation_rejects_zero_focal_length(zero):
    with pytest.raises(ValueError, match="must not be zero"):
        ThinLens(f=zero).validate()


def test_thin_lens_validation_checks_current_value_of_variables_and_expressions():
    variable = Parameter(0.0).variable()
    with pytest.raises(ValueError, match="must not be zero"):
        ThinLens(f=variable).validate()
    with pytest.raises(ValueError, match="must not be zero"):
        ThinLens(f=2 * variable).validate()
    variable.value = 0.2
    ThinLens(f=variable).validate()


def test_thin_lens_validation_defers_values_only_known_at_build():
    ThinLens(f=Symbol("bound when the system is built")).validate()


@pytest.mark.parametrize("make, expected", [
    pytest.param(lambda: Space(d=0.1), [("d", 0.0, math.inf)], id="space"),
    pytest.param(
        lambda: Space(d=0.1, n=1.5),
        [("d", 0.0, math.inf), ("n", math.nextafter(0.0, math.inf), math.inf)],
        id="space-in-medium",
    ),
    pytest.param(
        lambda: Interface(n1=1.0, n2=1.5),
        [
            ("n1", math.nextafter(0.0, math.inf), math.inf),
            ("n2", math.nextafter(0.0, math.inf), math.inf),
        ],
        id="interface",
    ),
    pytest.param(lambda: ABCD(d=0.1), [("d", 0.0, math.inf)], id="abcd"),
    pytest.param(
        lambda: GaussianAperture(a=1e-3),
        [("a", math.nextafter(0.0, math.inf), math.inf)],
        id="aperture",
    ),
    pytest.param(
        lambda: Mirror(R=0.5),
        [("reflectivity", 0.0, math.inf), ("reflectivity", -math.inf, 1.0)],
        id="mirror",
    ),
])
def test_elements_declare_the_physical_domain_of_their_parameters(make, expected):
    """Lengths and reflectivities are bounded; indices and aperture radii are strictly positive."""
    element = make()

    assert len(element.constraints) == len(expected)
    for constraint, (name, lower, upper) in zip(element.constraints, expected):
        assert isinstance(constraint, Constraint)
        assert constraint.quantity is getattr(element, name)
        assert constraint.lower_bound == lower
        assert constraint.upper_bound == upper


@pytest.mark.parametrize("make, name, lower, position", [
    pytest.param(lambda: ABCD(d=0.1, n=1.5), "n", math.nextafter(0.0, math.inf), -1, id="abcd-index"),
    pytest.param(lambda: GRIN(d=0.02, g=10.0, n=1.5), "d", 0.0, 0, id="grin-length"),
    pytest.param(lambda: GRIN(d=0.02, g=10.0, n=1.5), "g", 0.0, 1, id="grin-gradient"),
    pytest.param(
        lambda: GRIN(d=0.02, g=10.0, n=1.5),
        "n",
        math.nextafter(0.0, math.inf),
        -1,
        id="grin-index",
    ),
])
def test_thick_elements_in_a_medium_bound_their_length_and_index(make, name, lower, position):
    element = make()
    constraint = element.constraints[position]

    assert isinstance(constraint, Constraint)
    assert constraint.quantity is getattr(element, name)
    assert constraint.lower_bound == lower
    assert constraint.upper_bound == math.inf


# ---------
# THIN LENS
# ---------
def test_thin_lens_declaration():
    lens = ThinLens(f=0.1, label="Objective")

    assert lens.parameter_names == ("f",)
    assert lens.label == "Objective"
    assert isinstance(lens.f, InputNode)
    assert isinstance(lens.f.node, Parameter)
    assert lens.f.value == 0.1

    assert lens.element_length == 0.0
    assert lens.refractive_index is None
    assert lens.band_limited is True
    assert lens.symmetries == (Symmetry.ROTATIONAL | Symmetry.SEPARABLE)
    assert isinstance(lens, (Paraxial2x2, Paraxial4x4, FieldMask, PhaseGradient))


def test_thin_lens_matrix():
    for f in [-0.5, 0.1, 1.0, np.inf]:
        lens = ThinLens(f=f)

        expected = np.array([
            [1.0, 0.0],
            [-1.0 / f, 1.0],
        ])

        np.testing.assert_allclose(
            evaluate_matrix(lens),
            expected,
        )

        m4, s4 = lens.numeric().paraxial_4x4(1.0, 1064e-9)
        np.testing.assert_allclose(np.asarray(s4), np.zeros(4))
        np.testing.assert_allclose(
            np.asarray(m4),
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-1.0 / f, 0.0, 1.0, 0.0],
                [0.0, -1.0 / f, 0.0, 1.0],
            ],
        )


def test_thin_lens_matrix_tracks_input_handle():
    """Paraxial expressions should retain the stable input handle until compilation."""
    lens = ThinLens(f=0.1)
    _, _, c, _ = lens.paraxial_2x2(1.0, 1064e-9)

    lens.f = 0.2

    assert c.value == -5.0


# -----
# SPACE
# -----
def test_space_declaration():
    space = Space(d=10.0, n=1.5, label="GlassBlock")

    assert space.parameter_names == ("d", "n")
    assert isinstance(space.d, InputNode)
    assert isinstance(space.n, InputNode)

    assert space.d.value == 10.0
    assert space.n.value == 1.5

    assert space.element_length is space.d
    assert space.medium_in is space.n
    assert space.medium_out is space.n
    assert space.refractive_index is space.n
    assert space.is_propagation is True
    assert space.symmetries is Symmetry.UNIFORM


def test_space_matrix():
    for d in [0.1, 1.0, 10.0]:
        space = Space(d=d, n=1.5)

        expected = np.array([
            [1.0, d],
            [0.0, 1.0],
        ])

        np.testing.assert_allclose(
            evaluate_matrix(space),
            expected,
        )


def test_space_can_request_refractive_index_inheritance():
    space = Space(d=1.0)

    assert isinstance(space.n, InputNode)
    assert space.n.node is None
    assert space.medium_in is None
    assert space.medium_out is None
    assert space.refractive_index is None


def test_space_refractive_index_does_not_affect_matrix():
    air = Space(d=1.0, n=1.0)
    glass = Space(d=1.0, n=1.5)

    np.testing.assert_allclose(
        evaluate_matrix(air),
        evaluate_matrix(glass),
    )


# ------
# MIRROR
# ------
def test_mirror_declaration():
    mirror = Mirror(R=0.5, label="M1")

    assert mirror.parameter_names == ("R", "reflectivity")
    assert mirror.R.value == 0.5
    assert mirror.reflectivity.value == 1.0
    assert mirror.element_length == 0.0
    assert mirror.refractive_index is None
    assert mirror.interface_branch == "r"
    assert mirror.reflects_axis is True
    assert isinstance(mirror.surface, Sphere)
    assert mirror.surface.R.value == -0.5

    flat = Mirror()
    assert isinstance(flat.surface, PlaneSurface)

    with pytest.raises(ValueError, match="either R or surface"):
        Mirror(R=0.5, surface=PlaneSurface())


def test_mirror_matrix():
    for radius in [0.5, -0.5, np.inf]:
        mirror = Mirror(R=radius)

        expected = np.array([
            [1.0, 0.0],
            [-2.0 / radius, 1.0],
        ])

        np.testing.assert_allclose(
            evaluate_matrix(mirror),
            expected,
        )

    np.testing.assert_allclose(evaluate_matrix(Mirror()), np.eye(2))


# ---------
# INTERFACE
# ---------
def test_interface_declaration():
    interface = Interface(
        n1=1.0,
        n2=1.5,
        R=0.1,
        label="FrontSurface",
    )

    assert interface.parameter_names == ("n1", "n2", "R")
    assert interface.element_length == 0.0
    assert interface.medium_in is interface.n1
    assert interface.medium_out is interface.n2
    assert interface.refractive_index is interface.n2
    assert interface.interface_branch == "t"
    assert isinstance(interface.surface, Sphere)

    flat = Interface(n1=1.0, n2=1.5)
    assert isinstance(flat.surface, PlaneSurface)

    with pytest.raises(ValueError, match="either R or surface"):
        Interface(n1=1.0, n2=1.5, R=0.1, surface=PlaneSurface())


def test_interface_matrix():
    n1 = 1.0
    n2 = 1.5
    radius = 0.05

    interface = Interface(
        n1=n1,
        n2=n2,
        R=radius,
    )

    power = (n1 - n2) / (radius * n2)

    expected = np.array([
        [1.0, 0.0],
        [power, n1 / n2],
    ])

    np.testing.assert_allclose(
        evaluate_matrix(interface),
        expected,
    )


def test_flat_interface_has_zero_power():
    for interface in (
        Interface(n1=1.0, n2=1.5),
        Interface(n1=1.0, n2=1.5, R=np.inf),
    ):
        matrix = evaluate_matrix(interface)
        assert matrix[1, 0] == 0.0
        assert matrix[1, 1] == 1.0 / 1.5


@pytest.mark.parametrize("radius", [np.inf, -np.inf, 0.1, -0.1])
@pytest.mark.filterwarnings("error:invalid value encountered:RuntimeWarning")
def test_interface_index_derivatives_match_analytical_refraction(radius):
    from diffractix.backend import hessian, jacobian, jit, xp

    n1, n2 = Parameter(1.0).variable(), Parameter(1.5).variable()
    interface = Interface(n1=n1, n2=n2, R=radius)
    ctx = CompileContext()
    slots = interface.register_roots(ctx)
    graph = compile_graph(ctx.roots)
    assert graph.parameter_indices == {id(n1): 0, id(n2): 1}

    def evaluate(theta):
        num = interface.with_values(slots, graph.evaluate(theta))
        _, _, C, D = num.paraxial_2x2(1.0, 1064e-9)
        return xp.stack([C, D])

    curvature = 1 / radius
    for first, second in ((1.0, 1.5), (1.4, 1.1)):
        theta = xp.array([first, second])
        expected = [curvature * (first / second - 1), first / second]
        ratio_gradient = np.array([1 / second, -first / second**2])
        ratio_hessian = np.array([[0, -1 / second**2], [-1 / second**2, 2 * first / second**3]])
        for function in (evaluate, jit(evaluate)):
            np.testing.assert_allclose(function(theta), expected, atol=1e-14)
        for function in (jacobian(evaluate), jit(jacobian(evaluate))):
            np.testing.assert_allclose(function(theta), [curvature * ratio_gradient, ratio_gradient], atol=1e-14)
        for index, factor in enumerate((curvature, 1.0)):
            derivative = hessian(lambda values: evaluate(values)[index])
            for function in (derivative, jit(derivative)):
                np.testing.assert_allclose(function(theta), factor * ratio_hessian, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("radius", [0.1, -0.1])
def test_curved_interface_retains_radius_derivatives(radius):
    from diffractix.backend import grad, hessian, jit

    interface = Interface(n1=1.0, n2=1.5, R=Parameter(radius).variable())
    ctx = CompileContext()
    slots = interface.register_roots(ctx)
    graph = compile_graph(ctx.roots)

    def evaluate(theta):
        num = interface.with_values(slots, graph.evaluate(theta))
        _, _, C, _ = num.paraxial_2x2(1.0, 1064e-9)
        return C

    power_factor = (1.0 - 1.5) / 1.5
    for function in (grad(evaluate), jit(grad(evaluate))):
        np.testing.assert_allclose(function(np.array([radius])), [-power_factor / radius**2], rtol=1e-12)
    for function in (hessian(evaluate), jit(hessian(evaluate))):
        np.testing.assert_allclose(function(np.array([radius])), [[2 * power_factor / radius**3]], rtol=1e-12)


# ----
# ABCD
# ----
def test_abcd_declaration():
    element = ABCD(
        A=2.0,
        D=0.5,
        d=0.1,
        n=1.5,
        label="Relay",
    )

    assert element.parameter_names == (
        "A",
        "B",
        "C",
        "D",
        "d",
        "n",
    )

    assert element.A.value == 2.0
    assert element.B.value == 0.0
    assert element.C.value == 0.0
    assert element.D.value == 0.5

    assert element.element_length is element.d
    assert element.medium_out is element.n
    assert element.refractive_index is element.n


def test_abcd_matrix_is_declarative():
    element = ABCD(
        A=2.0,
        B=0.5,
        C=0.1,
        D=1.0,
    )

    a, b, c, d = element.paraxial_2x2(1.0, 1064e-9)

    assert a is element.A
    assert b is element.B
    assert c is element.C
    assert d is element.D

    np.testing.assert_allclose(
        evaluate_matrix(element),
        [[2.0, 0.5], [0.1, 1.0]],
    )


def test_abcd_matrix_override():
    matrix = np.array([
        [2.0, 0.5],
        [0.1, 1.0],
    ])

    element = ABCD.from_matrix(matrix, d=0.1, n=1.5, label="Relay")

    np.testing.assert_allclose(
        evaluate_matrix(element),
        matrix,
    )

    assert (element.d.value, element.n.value, element.label) == (0.1, 1.5, "Relay")
    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        ABCD.from_matrix(np.eye(3))


def test_abcd_coefficient_reassignment_preserves_handles():
    element = ABCD()

    handles = (
        element.A,
        element.B,
        element.C,
        element.D,
    )

    element.A = 2.0
    element.B = 3.0
    element.C = 4.0
    element.D = 5.0

    assert element.A is handles[0]
    assert element.B is handles[1]
    assert element.C is handles[2]
    assert element.D is handles[3]

    np.testing.assert_allclose(
        evaluate_matrix(element),
        [[2.0, 3.0], [4.0, 5.0]],
    )


def test_abcd_can_request_refractive_index_inheritance():
    element = ABCD(d=1.0)

    assert isinstance(element.n, InputNode)
    assert element.n.node is None
    assert element.medium_out is None
    assert element.refractive_index is None


def test_abcd_explicit_refractive_index():
    element = ABCD(n=1.5)

    assert element.n.value == 1.5
    assert element.refractive_index is element.n


def test_abcd_refractive_index_can_be_context_dependent():
    glass_n = Symbol("glass_n")
    element = ABCD(n=glass_n)

    assert element.n.node is glass_n

    compiled = compile_graph(
        [element.refractive_index],
        bindings={"glass_n": 1.5},
    )

    result = compiled.evaluate(())

    np.testing.assert_allclose(result, [1.5])


@pytest.mark.parametrize("shape", [(2,), (3, 3), (2, 3)])
def test_abcd_from_matrix_rejects_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        ABCD.from_matrix(np.zeros(shape))


# -------------------------
# APERTURE & GAUSSIAN APERTURE
# -------------------------
def test_gaussian_aperture_declaration():
    aperture = GaussianAperture(a=1e-3)

    assert aperture.parameter_names == ("a",)
    assert aperture.a.value == 1e-3
    assert aperture.element_length == 0.0
    assert aperture.refractive_index is None
    assert aperture.band_limited is True
    assert aperture.symmetries == (Symmetry.ROTATIONAL | Symmetry.SEPARABLE)
    assert isinstance(aperture, (Paraxial2x2, Paraxial4x4, FieldMask))


def test_gaussian_aperture_matrix():
    radius = 1e-3
    wavelength = 1064e-9

    aperture = GaussianAperture(a=radius)

    for index in (1.0, 1.5):
        matrix = evaluate_matrix(
            aperture,
            n=index,
            wavelength=wavelength,
        )

        expected = np.array([
            [1.0, 0.0],
            [
                -1j * wavelength / (np.pi * index * radius**2),
                1.0,
            ],
        ])

        np.testing.assert_allclose(matrix, expected)

    x = np.array([0.0, radius])
    y = np.array([0.0, 0.0])
    np.testing.assert_allclose(
        np.asarray(aperture.numeric().mask(x, y, wavelength)),
        [1.0, np.exp(-1.0)],
    )


def test_gaussian_aperture_instances_are_independent_and_scale_with_wavelength_and_medium():
    first = GaussianAperture(a=1e-3)
    second = GaussianAperture(a=2e-3)

    assert first.a.node is not second.a.node
    assert evaluate_matrix(first, n=1.0, wavelength=1e-6)[1, 0] == pytest.approx(-1j / np.pi)
    assert evaluate_matrix(second, n=1.0, wavelength=1e-6)[1, 0] == pytest.approx(-1j / (4 * np.pi))
    assert evaluate_matrix(first, n=1.5, wavelength=1e-6)[1, 0] == pytest.approx(-1j / (1.5 * np.pi))


def test_hard_aperture_validation_symmetries_and_mask():
    circular = Aperture(radius=1e-3).numeric()
    assert circular.band_limited is False
    assert circular.symmetries == Symmetry.ROTATIONAL
    np.testing.assert_array_equal(
        np.asarray(circular.mask(np.array([0.0, 2e-3]), np.array([0.0, 0.0]), 1064e-9)),
        [1.0, 0.0],
    )

    rect = Aperture(width=2e-3, height=4e-3).numeric()
    assert rect.symmetries == (Symmetry.MIRROR_X | Symmetry.MIRROR_Y | Symmetry.SEPARABLE)
    np.testing.assert_array_equal(
        np.asarray(rect.mask(np.array([0.5e-3, 1.5e-3]), np.array([1.5e-3, 0.0]), 1064e-9)),
        [1.0, 0.0],
    )

    with pytest.raises(ValueError, match="either radius or"):
        Aperture(radius=1e-3, width=1e-3)
    with pytest.raises(ValueError, match="requires either"):
        Aperture()


# ----
# GRIN
# ----
def test_grin_declaration():
    element = GRIN(d=0.02, g=10.0, n=1.5)

    assert element.parameter_names == ("d", "g", "n")
    assert element.element_length is element.d
    assert element.medium_in is element.n
    assert element.medium_out is element.n
    assert element.refractive_index is element.n
    assert (element.d.value, element.g.value, element.n.value) == (0.02, 10.0, 1.5)


def test_grin_matrix():
    d = 0.02
    g = 10.0
    element = GRIN(d=d, g=g, n=1.5)

    matrix = evaluate_matrix(element)

    phase = g * d
    expected = np.array([
        [np.cos(phase), np.sin(phase) / g],
        [-g * np.sin(phase), np.cos(phase)],
    ])

    np.testing.assert_allclose(matrix, expected)


def test_grin_zero_gradient_matrix_is_free_space_limit():
    element = GRIN(d=0.02, g=0.0, n=1.5)

    np.testing.assert_allclose(
        evaluate_matrix(element),
        [[1.0, 0.02], [0.0, 1.0]],
    )


@pytest.mark.parametrize("order,expected", [
    pytest.param(1, 0.0, id="slope"),
    pytest.param(2, -0.02**3 / 3, id="curvature"),
])
def test_grin_sinc_derivatives_at_zero_match_taylor_limit(order, expected):
    from diffractix.backend import grad, hessian, jit

    element = GRIN(d=0.02, g=Parameter(0.0, variable=True), n=1.5)
    ctx = CompileContext()
    slots = element.register_roots(ctx)
    compiled = compile_graph(ctx.roots)

    def eval_b(theta):
        num = element.with_values(slots, compiled.evaluate(theta))
        _, b, _, _ = num.paraxial_2x2(1.0, 1064e-9)
        return b

    # sin(g*d)/g = d - g^2*d^3/6 + O(g^4), so B''(0) = -d^3/3.
    differentiate = grad if order == 1 else hessian
    derivative = differentiate(eval_b)
    for evaluate in (derivative, jit(derivative)):
        np.testing.assert_allclose(
            evaluate(np.array([0.0])),
            np.full((1,) * order, expected),
            rtol=1e-12,
            atol=1e-15,
        )


@pytest.mark.parametrize("element", [ThinLens(f=-0.1), Plane()],
                         ids=["thin-lens", "plane"])
def test_powered_and_reference_elements_have_no_local_solver_constraints(element):
    assert element.constraints == ()


def test_plane_has_no_optical_power_length_or_independent_parameters():
    plane = Plane(label="Reference")

    np.testing.assert_array_equal(evaluate_matrix(plane), np.eye(2))
    assert plane.element_length == 0.0
    assert plane.refractive_index is None
    assert plane.parameters == ()
    assert plane.is_probe is True
    assert plane.symmetries is Symmetry.UNIFORM


@pytest.mark.parametrize("factory, field", [
    (lambda: Space(d=0.1), "d"),
    (lambda: ABCD(d=0.1), "d"),
    (lambda: GRIN(d=0.1, g=2.0, n=1.5), "d"),
    (lambda: GaussianAperture(a=1e-3), "a"),
])
def test_physical_domain_constraints_follow_reassignment(factory, field):
    element = factory()
    handle = getattr(element, field)
    constraint = next(item for item in element.constraints if item.quantity is handle)

    setattr(element, field, -0.1)

    assert getattr(element, field) is handle
    assert constraint.quantity is handle
    assert constraint.quantity.evaluate() == -0.1
    assert constraint.lower_bound >= 0.0


def test_elements_can_be_deep_copied_into_independent_parameters():
    lens = ThinLens(f=0.1)   # a number becomes a Parameter owned by the lens
    lens.f.variable(bounds=(0.05, 0.2))
    clone = copy.deepcopy(lens)
    assert clone.f.node is not lens.f.node
    assert (clone.f.value, clone.f.is_variable, clone.f.bounds) == (0.1, True, (0.05, 0.2))
    clone.f.value = 0.15
    assert lens.f.value == 0.1
    assert clone.f.node.owner is clone and lens.f.node.owner is lens
    clone.label = "Copy"
    assert clone.f.full_name == "Copy.f" and lens.f.full_name != "Copy.f"
