"""Complete optical callbacks, including JIT and nested derivatives."""
import numpy as np
import pytest

from diffractix import GaussianBeam, Parameter, Solver, Space, System
from diffractix.backend import grad, hessian, jacobian, jit, xp
from diffractix.solver import Constraint, Objective
from diffractix.solver import solver as solver_module


def test_whole_solver_callbacks_jit_and_nested_derivatives(monkeypatch):
    distance = Parameter(0.03).variable(bounds=(0.01, 0.06))
    space = Space(d=distance)
    simulation = System(space, source=GaussianBeam.from_waist(0.0005, 1.064e-6)).build()
    solver = Solver(simulation)
    solver.target(Objective(lambda sim: sim[space].after.w * 1000, scale=1))
    solver.require(Constraint(lambda sim: sim[space].after.w * 1000,
                              lower_bound=0.1, upper_bound=2.0))
    captured = {}

    class Captured(Exception):
        pass

    def capture(problem, **kwargs):
        captured['problem'] = problem.unscale()
        raise Captured

    monkeypatch.setattr(solver_module, 'solve_scipy', capture)
    with pytest.raises(Captured):
        solver.solve(optimizer="scipy")
    problem = captured['problem']
    theta = xp.array([0.03])
    for function in (problem.objective, problem.gradient, problem.constraints,
                     problem.jacobian, problem.objective_hessian,
                     hessian(lambda t: xp.sum(grad(problem.objective)(t)**2))):
        eager = function(theta)
        compiled = jit(function)(theta)
        assert np.all(np.isfinite(eager))
        assert np.all(np.isfinite(compiled))
        np.testing.assert_allclose(compiled, eager, rtol=2e-10, atol=1e-12)

    # Independent paraxial free-space formula, not another compiled execution.
    k = 1.064e-6 / (np.pi * 0.0005)
    np.testing.assert_allclose(problem.objective(theta),
                               1e6 * (0.0005**2 + (k * theta[0])**2), rtol=1e-12)
    np.testing.assert_allclose(problem.gradient(theta), [2e6 * k*k * 0.03], rtol=1e-12)
    np.testing.assert_allclose(problem.objective_hessian(theta), [[2e6*k*k]], rtol=1e-12)
    multipliers = xp.array([2.0])
    np.testing.assert_allclose(jit(problem.constraint_hessian)(theta, multipliers),
                               problem.constraint_hessian(theta, multipliers), rtol=1e-11)


def test_gaussian_curvature_factories_are_traceable_at_waist():
    cls = GaussianBeam.numerical_type()

    def curvature(t):
        q = t[0] + 1j
        inv_q = 1.0 / q
        Q_inv = xp.stack([xp.stack([inv_q, 0.0 + 0.0j]), xp.stack([0.0 + 0.0j, inv_q])])
        log_a = -1j * xp.arctan2(t[0], 1.0)
        beam = cls(Q_inv=Q_inv, log_a=log_a, wavelength=1e-6, n=1.0)
        return xp.stack((beam.w, beam.gouy_phase))
    theta = xp.array([0.0])
    for derivative in (jacobian(curvature), hessian(lambda t: xp.sum(curvature(t)**2))):
        actual = jit(derivative)(theta)
        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, derivative(theta), rtol=1e-12, atol=1e-12)
    assert GaussianBeam.from_w_and_R(0.001, np.inf, 1e-6).numeric().w == pytest.approx(0.001)
    for radius in (0.2, -0.2):
        r_param = Parameter(radius).variable()
        sim = System(source=GaussianBeam.from_w_and_R(0.001, r_param, 1e-6)).build()
        value = jit(lambda r: sim.run(xp.reshape(r, (1,))).source.w)(radius)
        assert value == pytest.approx(0.001)


def test_gaussian_concrete_domain_validation_remains_active():
    first = GaussianBeam.from_q(1j, wavelength=1e-6, n=1.0).numeric()
    with pytest.raises(ValueError, match='media'):
        first.overlap_with(GaussianBeam.from_q(1j, wavelength=1e-6, n=1.5).numeric())
    with pytest.raises(ValueError, match='wavelength'):
        first.overlap_with(GaussianBeam.from_q(1j, wavelength=2e-6, n=1.0).numeric())
    with pytest.raises(ValueError, match='Invalid q-parameter'):
        GaussianBeam.from_q(-1j, 1e-6, 1.0)


@pytest.mark.parametrize('kind', ['ray', 'bundle', 'custom'])
def test_jit_propagation_preserves_python_and_custom_states(kind):
    from dataclasses import dataclass
    from diffractix import OpticalState, Ray, RayBundle, families
    from diffractix.states.protocols import RayState

    @dataclass(eq=False, kw_only=True)
    class CustomState(OpticalState):
        x: object
        theta: object
        native_family = families.ray

        def ray_state(self):
            sin_t = xp.sin(self.theta)
            cos_t = xp.cos(self.theta)
            return RayState(
                X=xp.stack([1.0 * self.x, 0.0 * self.x, 0.0 * self.x])[None, :],
                d=xp.stack([sin_t, 0.0 * sin_t, cos_t])[None, :],
                opl=xp.array([0.0]),
                power=xp.array([1.0]),
            )

    if kind == 'ray':
        source = Ray.from_angle(x=0.001, theta=0.02)
    elif kind == 'bundle':
        X = xp.array([[0.001, 0.0, 0.0], [0.002, 0.0, 0.0]])
        d = xp.array([[np.sin(0.02), 0.0, np.cos(0.02)], [np.sin(-0.01), 0.0, np.cos(-0.01)]])
        source = RayBundle(X=X, d=d)
    else:
        source = CustomState(x=0.001, theta=0.02)

    distance = Parameter(0.03).variable()
    simulation = System(Space(d=distance), source=source).build()

    def values(theta):
        final = simulation.run(theta).final
        if kind == 'bundle':
            return xp.stack((final.X[:, 0], xp.arctan2(final.d[:, 0], final.d[:, 2])))
        return xp.stack((final.x, final.theta))

    theta = xp.array([0.03])
    for function in (values, jacobian(values), hessian(lambda t: xp.sum(values(t)**2))):
        actual = jit(function)(theta)
        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, function(theta), rtol=1e-12, atol=1e-14)


@pytest.mark.filterwarnings(
    "ignore:Casting complex values to real discards the imaginary part"
)
def test_complex_optical_derivatives_against_central_differences():
    from diffractix import GaussianAperture, ThinLens

    distance = Parameter(0.03).variable()
    focal_length = Parameter(0.12).variable()
    simulation = System(Space(d=distance), ThinLens(f=focal_length),
                        GaussianAperture(a=0.001), Space(d=0.04),
                        source=GaussianBeam.from_waist(0.0005, 1.064e-6)).build()

    def values(theta):
        state = simulation.run(theta).final
        return xp.stack((1000*xp.real(state.w), xp.real(state.q), xp.imag(state.q)))

    def cost(theta):
        return xp.sum(values(theta)**2)

    theta = simulation.initial_values.values
    indices = simulation._optics_program.parameter_indices
    theta[indices[id(distance)]], theta[indices[id(focal_length)]] = 0.03, 0.12
    step = 1e-6
    differences = np.eye(2) * step
    numerical_jacobian = np.stack([(values(theta+d) - values(theta-d))/(2*step)
                                   for d in differences], axis=1)
    numerical_gradient = np.array([(cost(theta+d)-cost(theta-d))/(2*step)
                                   for d in differences])
    numerical_hessian = np.stack([(grad(cost)(theta+d)-grad(cost)(theta-d))/(2*step)
                                  for d in differences], axis=1)
    for actual, expected in ((jacobian(values)(theta), numerical_jacobian),
                             (grad(cost)(theta), numerical_gradient),
                             (hessian(cost)(theta), numerical_hessian)):
        assert np.all(np.isfinite(actual))
        assert np.all(np.isfinite(expected))
        np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=1e-8)


def test_stack_of_plain_numbers_is_that_of_numpy():
    from diffractix.backend import xp

    for values in ([1.0, 2.0], (1.0, 2j), [np.float64(1.0), np.complex128(2.0)], [np.array([1.0, 2.0]), np.array([3, 4])], [1, 2.0]):
        for axis in (0, -1):
            got, want = np.asarray(xp.stack(values, axis=axis)), np.stack(values, axis=axis)
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)
