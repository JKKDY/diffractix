"""Graph conversion, numerical optical states, and backend transformations compose."""

import numpy as np
import pytest

from diffractix import GaussianBeam, Interface, Parameter, Ray, RayBundle, Space, Symbol, System, ThinLens
from diffractix.backend import grad, hessian, jacobian, jit, xp


@pytest.mark.parametrize("kind", ["ray", "bundle", "gaussian"])
def test_numerical_inputs_follow_an_analytic_chain_and_preserve_type(kind):
    x = np.array([1.2e-3, -0.9e-3]) if kind == "bundle" else 1.2e-3
    angle = np.array([-0.018, 0.012]) if kind == "bundle" else -0.018
    q = 0.01 + 0.03j
    wavelength = 1.064e-6
    if kind == "gaussian":
        declaration = GaussianBeam.from_q(q, wavelength=wavelength)
    elif kind == "bundle":
        X = xp.stack([xp.array(x), xp.zeros(2), xp.zeros(2)], axis=-1)
        d = xp.stack([xp.sin(xp.array(angle)), xp.zeros(2), xp.cos(xp.array(angle))], axis=-1)
        declaration = RayBundle(X=X, d=d, wavelength=wavelength)
    else:
        declaration = Ray.from_angle(x=x, theta=angle, wavelength=wavelength)

    distance, focal, output_index = 0.025, 0.12, 1.5
    result = System(
        Space(d=distance),
        ThinLens(f=focal),
        Interface(n1=1.0, n2=output_index),
        source=declaration,
        ambient_n=1.0,
    ).build().run()

    source = result.initial
    spaced = result.stages[0].after
    focused = result.stages[1].after
    final = result.final

    assert all(type(state) is declaration.numerical_type() for state in (source, spaced, focused, final))
    assert final.parameter_names == ()
    assert final.n == output_index
    assert source.n == 1.0
    if kind == "gaussian":
        expected_q = output_index * (q + distance) / (1 - (q + distance) / focal)
        np.testing.assert_allclose(final.q, expected_q, rtol=1e-13)
        expected_width = np.sqrt(-wavelength / (np.pi * output_index * np.imag(1 / expected_q)))
        np.testing.assert_allclose(final.w, expected_width, rtol=1e-13)
        assert source.q == pytest.approx(q)
        assert final.wavelength == wavelength
    else:
        expected_x = x + distance * np.tan(angle)
        expected_dx = (np.sin(angle) - expected_x / focal) / output_index
        expected_theta = np.arcsin(expected_dx)
        if kind == "bundle":
            np.testing.assert_allclose(final.X[:, 0], expected_x, rtol=1e-13)
            np.testing.assert_allclose(np.arctan2(final.d[:, 0], final.d[:, 2]), expected_theta, rtol=1e-13)
            np.testing.assert_allclose(source.X[:, 0], x, atol=1e-15)
            np.testing.assert_allclose(np.arctan2(source.d[:, 0], source.d[:, 2]), angle, atol=1e-15)
        else:
            np.testing.assert_allclose(final.x, expected_x, rtol=1e-13)
            np.testing.assert_allclose(final.theta, expected_theta, rtol=1e-13)
            assert source.x == pytest.approx(x)
            assert source.theta == pytest.approx(angle)


def test_numerical_gaussian_factory_and_complex_propagation_derivatives():
    numerical_gaussian = GaussianBeam.numerical_type()
    width, wavelength, distance = 0.5e-3, 1e-6, 0.04
    q0 = 1j * np.pi * width**2 / wavelength
    assert numerical_gaussian.from_waist(width, wavelength, n=1.0).q == pytest.approx(q0)

    focal_param = Parameter(0.12).variable()
    simulation = System(
        ThinLens(f=focal_param),
        Space(d=distance),
        source=GaussianBeam.from_waist(width, wavelength, n=1.0),
    ).build()

    def trace(focal):
        propagated = simulation.run(xp.reshape(focal, (1,))).final
        return xp.stack((xp.real(propagated.q), xp.imag(propagated.q)))

    def cost(focal):
        return xp.sum(trace(focal) ** 2)

    focal = 0.12
    q = focal * q0 / (focal - q0) + distance
    first = -q0**2 / (focal - q0) ** 2
    second = 2 * q0**2 / (focal - q0) ** 3
    for function, expected in (
        (trace, [q.real, q.imag]),
        (jacobian(trace), [first.real, first.imag]),
        (grad(cost), 2 * np.real(np.conj(q) * first)),
        (hessian(cost), 2 * abs(first) ** 2 + 2 * np.real(np.conj(q) * second)),
    ):
        np.testing.assert_allclose(function(focal), expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(jit(function)(focal), expected, rtol=1e-12, atol=1e-14)


def test_numerical_gaussian_state_preserves_complex_tracers():
    wavelength, index, rayleigh = 1e-6, 1.5, 0.03
    coefficient = wavelength / (np.pi * index * rayleigh)
    cls = GaussianBeam.numerical_type()

    def width_squared(position):
        q = position + 1j * rayleigh
        inv_q = 1.0 / q
        Q_inv = xp.stack([xp.stack([inv_q, 0.0 + 0.0j]), xp.stack([0.0 + 0.0j, inv_q])])
        numerical = cls(Q_inv=Q_inv, wavelength=wavelength, n=index)
        return numerical.w**2

    position = 0.01
    for function, expected in (
        (width_squared, coefficient * (position**2 + rayleigh**2)),
        (grad(width_squared), 2 * coefficient * position),
        (hessian(width_squared), 2 * coefficient),
    ):
        np.testing.assert_allclose(function(position), expected, rtol=1e-12)
        np.testing.assert_allclose(jit(function)(position), expected, rtol=1e-12)


def test_bindings_through_numeric_and_propagation_keep_nested_derivatives():
    angle = Parameter(0.02).variable()
    position_p = Parameter(1e-3).variable()
    index_p = Parameter(1.2).variable()
    distance_p = Parameter(0.025).variable()
    declaration = Ray.from_angle(x=Symbol("position"), theta=angle)
    output_index = 1.5
    simulation = System(
        Interface(n1=Symbol("ambient_n"), n2=output_index),
        Space(d=distance_p),
        source=declaration,
        ambient_n=index_p,
    ).bind("position", position_p).build()

    indices = simulation._optics_program.parameter_indices
    order = (indices[id(position_p)], indices[id(index_p)], indices[id(distance_p)], indices[id(angle)])
    angle_val = float(angle.value)

    def trace(values):
        position, index, distance = values[0], values[1], values[2]
        full = xp.stack([position, index, distance, angle_val])
        ordered = xp.stack([full[order.index(i)] for i in range(4)])
        final = simulation.run(ordered).final
        return xp.stack([final.x, final.dx])

    point = xp.array([1e-3, 1.2, 0.025])
    position, index, distance = np.asarray(point)
    sin_a = np.sin(angle_val)
    dx_out = index * sin_a / output_index
    dz_out = np.sqrt(1.0 - dx_out**2)
    d_dx_out_dn = sin_a / output_index
    d_slope_dn = d_dx_out_dn / (dz_out**3)
    d2_slope_dn2 = 3.0 * dx_out * (d_dx_out_dn**2) / (dz_out**5)

    expected = [position + distance * dx_out / dz_out, dx_out]
    expected_jacobian = np.array([
        [1.0, distance * d_slope_dn, dx_out / dz_out],
        [0.0, d_dx_out_dn, 0.0],
    ])
    expected_hessian = np.zeros((3, 3))
    expected_hessian[1, 1] = distance * d2_slope_dn2
    expected_hessian[1, 2] = expected_hessian[2, 1] = d_slope_dn
    nested = jacobian(grad(lambda values: trace(values)[0]))
    for function, answer in (
        (trace, expected),
        (jacobian(trace), expected_jacobian),
        (hessian(lambda values: trace(values)[0]), expected_hessian),
        (nested, expected_hessian),
    ):
        np.testing.assert_allclose(function(point), answer, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(jit(function)(point), answer, rtol=1e-12, atol=1e-14)
    assert angle.is_variable
    assert isinstance(declaration.x.node, Symbol)
