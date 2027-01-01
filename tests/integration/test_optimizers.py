"""Real optimization backends; optional packages skip per test."""

from __future__ import annotations

import importlib
from dataclasses import replace
import numpy as np
import pytest
from tests.helpers.optimization import constrained_problem, quadratic_problem


@pytest.mark.scipy
def test_variable_constraint_scaling_scipy_constrained_quadratic():
    from diffractix.solver.optimizers.scipy import solve_scipy

    # Project the unconstrained optimum [2, 1] onto x[0] + x[1] >= 4.
    problem = replace(constrained_problem(), constraint_lower=np.array([4.0]))
    result = solve_scipy(problem.scale(), method="SLSQP", options={"ftol": 1e-12})
    physical = problem.scaling.unscale(result)

    assert physical.success, physical.message
    np.testing.assert_allclose(physical.x, [2.5, 1.5], atol=1e-7)
    np.testing.assert_allclose(physical.cost, 0.5, atol=1e-10)
    values = problem.constraints(physical.x)
    assert np.all(values >= problem.constraint_lower - 1e-8)
    assert np.all(values <= problem.constraint_upper + 1e-8)


@pytest.mark.scipy
def test_real_scipy_backend_smoke():
    pytest.importorskip("scipy")
    from diffractix.solver.optimizers.scipy import solve_scipy

    result = solve_scipy(
        quadratic_problem(),
        method="trust-constr",
        options={"gtol": 1e-10},
    )

    assert result.success
    np.testing.assert_allclose(result.x, [2.0], atol=1e-5)
    assert result.cost == pytest.approx(0.0, abs=1e-10)


@pytest.mark.nlopt
def test_real_nlopt_backend_smoke():
    pytest.importorskip("nlopt")
    backend = importlib.reload(
        importlib.import_module("diffractix.solver.optimizers.nlopt")
    )

    problem = replace(constrained_problem(), constraint_lower=np.array([4.0]))
    result = backend.solve_nlopt(
        problem,
        method="LD_SLSQP",
        options={"xtol_rel": 1e-9},
    )

    assert result.success
    np.testing.assert_allclose(result.x, [2.5, 1.5], atol=1e-5)
    assert result.cost == pytest.approx(0.5, abs=1e-5)
    values = problem.constraints(result.x)
    assert np.all(values >= problem.constraint_lower - 1e-7)
    assert np.all(values <= problem.constraint_upper + 1e-7)


@pytest.mark.nlopt
@pytest.mark.parametrize("optimizer", [None, "nlopt"])
def test_solver_uses_stopping_defaults_for_nlopt(optimizer):
    nlopt = pytest.importorskip("nlopt")
    from diffractix import Parameter, Ray, Solver, System

    x = Parameter(0.5).variable(bounds=(0.0, 2.0))
    solver = Solver(System(source=Ray.from_angle(x=x, theta=0, n=1))).target(x - 1.25)

    solution = solver.solve(optimizer=optimizer)

    assert solution.success, solution.message
    assert 0 < solution.function_evaluations <= 500
    assert solution.value(x) == pytest.approx(1.25)
    assert solution._result.raw["algorithm"] == nlopt.opt(nlopt.LD_SLSQP, 1).get_algorithm_name()


@pytest.mark.ipopt
def test_real_ipopt_backend_smoke():
    pytest.importorskip("cyipopt")
    backend = importlib.reload(
        importlib.import_module("diffractix.solver.optimizers.ipopt")
    )

    problem = replace(constrained_problem(), constraint_lower=np.array([4.0]))
    result = backend.solve_ipopt(
        problem,
        options={"print_level": 0},
    )

    assert result.success
    np.testing.assert_allclose(result.x, [2.5, 1.5], atol=1e-5)
    assert result.cost == pytest.approx(0.5, abs=1e-5)
    values = problem.constraints(result.x)
    assert np.all(values >= problem.constraint_lower - 1e-7)
    assert np.all(values <= problem.constraint_upper + 1e-7)



@pytest.mark.scipy
@pytest.mark.parametrize("method", ["SLSQP", "trust-constr"])
def test_native_scipy_solves_scaled_mixed_equality_and_inequality_constraints(method):
    from diffractix.solver.problem import Problem
    from diffractix.solver.optimizers.scipy import solve_scipy

    # Projection onto sum >= 4 and difference == 1 is uniquely (2.5, 1.5).
    problem = Problem(
        x0=np.array([2., 1.]), x_lower=np.array([0., 0.]), x_upper=np.array([5., 5.]),
        objective=lambda x: (x[0]-2)**2 + (x[1]-1)**2,
        gradient=lambda x: 2*(x-np.array([2., 1.])),
        objective_hessian=lambda x: 2*np.eye(2),
        constraints=lambda x: np.array([x[0]+x[1], x[0]-x[1]]),
        jacobian=lambda x: np.array([[1., 1.], [1., -1.]]),
        constraint_hessian=lambda x, multipliers: np.zeros((2, 2)),
        constraint_lower=np.array([4., 1.]), constraint_upper=np.array([np.inf, 1.]),
    )
    options = {"ftol": 1e-12} if method == "SLSQP" else {"gtol": 1e-10}
    result = solve_scipy(problem.scale(), method=method, options=options)
    physical = problem.scaling.unscale(result)
    assert physical.success, physical.message
    np.testing.assert_allclose(physical.x, [2.5, 1.5], atol=2e-4)
    assert abs(physical.x[0]-physical.x[1]-1) < 1e-8
    assert sum(physical.x) >= 4-1e-8
    assert physical.cost == pytest.approx(0.5, abs=3e-4)
    assert options == ({"ftol": 1e-12} if method == "SLSQP" else {"gtol": 1e-10})


@pytest.mark.scipy
def test_native_iteration_limit_is_reported_as_unsuccessful_result():
    from diffractix.solver.optimizers.scipy import solve_scipy
    result = solve_scipy(quadratic_problem(), method="SLSQP", options={"maxiter": 1})
    assert not result.success
    assert "iteration" in result.message.lower()
    assert np.all(np.isfinite(result.x))
    assert np.isfinite(result.cost)


def _lens_and_ray(**bounds):
    from diffractix import Plane, Ray, Solver, System, ThinLens

    lens = ThinLens(f=0.2).variable(**bounds)
    detector = Plane(label="detector")
    system = System(source=Ray(x=0.01, wavelength=1e-6))
    system.add(lens, z=0.1).add(detector, z=0.2)
    simulation = system.build()
    return Solver(simulation), lens, simulation.symbolic[detector].after


@pytest.mark.nlopt
def test_nlopt_reports_a_requirement_that_cannot_be_met_as_a_failed_solve():
    pytest.importorskip("nlopt")
    solver, lens, after = _lens_and_ray(f=(0.05, 0.5))
    solver.require(after.x >= 1.0)  # the lens reaches a few centimetres at most
    solver.target(after.x)

    solution = solver.solve(optimizer="nlopt")

    assert not solution.success and not solution.feasible
    assert "NLopt" in solution.message
    assert 0.05 <= solution.value(lens.f) <= 0.5


@pytest.mark.nlopt
def test_nlopt_reports_a_search_into_non_finite_values_as_a_failed_solve():
    pytest.importorskip("nlopt")
    from diffractix.backend import xp

    solver, lens, after = _lens_and_ray()
    # The target drives the search past the point where the logarithm exists.
    solver.target(value=lambda result: xp.log(result[lens].after.dx + 0.06), target=-50.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        solution = solver.solve(optimizer="nlopt")

    assert not solution.success
    assert "non-finite" in solution.message
    assert np.isfinite(solution.cost) and np.isfinite(solution.value(lens.f))


@pytest.mark.nlopt
def test_nlopt_still_raises_for_a_non_finite_starting_point():
    pytest.importorskip("nlopt")
    from diffractix.backend import xp

    solver, lens, after = _lens_and_ray()
    solver.target(value=lambda result: xp.log(result[lens].after.dx - 1.0), target=0.0)

    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="non-finite"):
        solver.solve(optimizer="nlopt")
