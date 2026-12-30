"""Vectorized traces agree with independently propagated rays."""
import numpy as np
import pytest
from diffractix import Interface, Parameter, Ray, RayBundle, Slab, Space, System, ThickLens, ThinLens
from diffractix.backend import grad, hessian, jacobian, jit, xp


@pytest.mark.parametrize("kind", ["space", "lens", "planar", "curved", "slab", "thick-lens", "chain"])
def test_bundle_trace_matches_independent_rays(kind):
    factories = {
        "space": lambda: (Space(d=0.025),),
        "lens": lambda: (ThinLens(f=0.12),),
        "planar": lambda: (Interface(n1=1.33, n2=1.52),),
        "curved": lambda: (Interface(n1=1.33, n2=1.52, R=0.08),),
        "slab": lambda: (Slab(d=0.008, n=1.52),),
        "thick-lens": lambda: (ThickLens(d=0.006, n=1.52, R1=0.08, R2=-0.11),),
        "chain": lambda: (Space(d=0.025), ThinLens(f=0.12), Slab(d=0.008, n=1.52), Interface(n1=1.33, n2=1.45), Space(d=0.01)),
    }
    elements = factories[kind]()
    x = np.array([-0.0012, 0.0, 0.0009])
    angles = np.array([0.018, 0.0, -0.012])
    X = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1)
    d = np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=-1)
    source = RayBundle(X=X, d=d, wavelength=1064e-9, n=1.33)
    result = System(*elements, source=source, ambient_n=1.33).build().run()
    references = [
        System(*elements, source=Ray.from_angle(x=a, theta=b, wavelength=1064e-9, n=1.33), ambient_n=1.33).build().run()
        for a, b in zip(x, angles)
    ]
    actual_X = xp.stack([state.X for state in result.states])
    actual_d = xp.stack([state.d for state in result.states])
    expected_X = xp.stack([xp.stack([state.position for state in ray.states]) for ray in references], axis=1)
    expected_d = xp.stack([xp.stack([state.direction for state in ray.states]) for ray in references], axis=1)
    np.testing.assert_allclose(actual_X, expected_X, atol=1e-15)
    np.testing.assert_allclose(actual_d, expected_d, atol=1e-15)
    for reference in references:
        np.testing.assert_allclose([s.n for s in result.states], [s.n for s in reference.states])
        np.testing.assert_allclose([s.frame.z for s in result.states], [s.frame.z for s in reference.states])
    np.testing.assert_array_equal(source.X[:, 0], x)


@pytest.mark.parametrize("count", [0, 1])
def test_empty_and_single_bundle_systems(count):
    X = xp.zeros((count, 3)) if count == 0 else xp.array([[0.001, 0.0, 0.0]])
    d = xp.zeros((count, 3)) if count == 0 else xp.array([[np.sin(0.01), 0.0, np.cos(0.01)]])
    source = RayBundle(X=X, d=d, wavelength=1064e-9)
    result = System(Slab(d=0.01, n=1.5), source=source).build().run()
    assert all(s.X.shape == (count, 3) and s.d.shape == (count, 3) for s in result.states)
    assert len(result.states) == 4
    if count == 1:
        dx_in = d[0, 0] / 1.5
        dz_in = np.sqrt(1.0 - dx_in**2)
        np.testing.assert_allclose(result.final.X[:, 0], source.X[:, 0] + 0.01 * dx_in / dz_in, atol=1e-15)


def test_bundle_derivatives_match_analytical_lens_chain():
    d, f = Parameter(0.02).variable(), Parameter(0.1).variable()
    x = xp.array([-0.001, 0.002])
    angles = xp.array([0.01, -0.02])
    X = xp.stack([x, xp.zeros(2), xp.zeros(2)], axis=-1)
    dirs = xp.stack([xp.sin(angles), xp.zeros(2), xp.cos(angles)], axis=-1)
    simulation = System(Space(d=d), ThinLens(f=f), source=RayBundle(X=X, d=dirs, wavelength=1064e-9)).build()
    mapping = simulation._optics_program.parameter_indices
    dx0, dz0 = dirs[:, 0], dirs[:, 2]

    def actual(theta):
        final = simulation.run(theta).final
        return xp.stack([final.X[:, 0], final.d[:, 0]])

    def expected(theta):
        height = x + (theta[mapping[id(d)]] / dz0) * dx0
        return xp.stack([height, dx0 - height / theta[mapping[id(f)]]])

    theta = xp.array(simulation.initial_values.values)
    for transform in (lambda fun: fun, jacobian, lambda fun: grad(lambda t: xp.sum(fun(t) ** 2)), lambda fun: hessian(lambda t: xp.sum(fun(t) ** 2))):
        function, reference = transform(actual), transform(expected)
        np.testing.assert_allclose(function(theta), reference(theta), atol=1e-12)
        np.testing.assert_allclose(jit(function)(theta), reference(theta), atol=1e-12)


def test_converging_bundle_reaches_a_common_focus_through_the_system():
    focus = 0.08
    source = RayBundle.converging(radius=2e-3, focus=focus, count=7)
    result = System(Space(d=focus), Space(d=0.02), source=source).build().run()
    np.testing.assert_allclose(result.states[1].X[:, 0], 0.0, atol=1e-15)
    np.testing.assert_allclose(result.final.X[:, 0], -0.02 * source.X[:, 0] / focus, atol=1e-15)
    assert result.final.size == 7
