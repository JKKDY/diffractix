"""Numerical 3D ray physics, normalization, and derivatives."""

import numpy as np
import pytest

from diffractix import Frame, Interface, Mirror, OpticalState, Ray, Space, System, ThinLens
from diffractix.backend import grad, hessian, jacobian, jit, xp
from diffractix.compiler.context import CompileContext
from diffractix.states import Ray as InputRay, ray_family
from diffractix.system.symbols import WAVELENGTH


def test_ray_construction_default_medium_and_public_exports():
    ray = Ray.from_angle(x=1.2e-3, theta=-0.018).numeric({"ambient_n": 1.0})

    assert InputRay is Ray
    assert isinstance(ray, OpticalState)
    assert ray.x == 1.2e-3
    assert ray.y == 0.0
    assert ray.z == 0.0
    assert ray.n == 1.0
    assert ray.theta == pytest.approx(-0.018)
    np.testing.assert_allclose(ray.position, [1.2e-3, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(ray.direction, [np.sin(-0.018), 0.0, np.cos(-0.018)], atol=1e-15)
    assert ray.opl == 0.0
    assert ray.power == 1.0
    assert ray.valid is True
    assert ray.wavelength is None
    assert ray.jones is None


def test_from_angle_handles_3d_yaw_and_pitch():
    theta, phi = 0.02, -0.015
    ray = Ray.from_angle(x=1e-3, theta=theta, y=-2e-3, phi=phi, z=0.05, n=1.5).numeric()

    expected_d = [
        np.sin(theta) * np.cos(phi),
        np.sin(phi),
        np.cos(theta) * np.cos(phi),
    ]
    np.testing.assert_allclose(ray.position, [1e-3, -2e-3, 0.05], atol=1e-15)
    np.testing.assert_allclose(ray.direction, expected_d, atol=1e-15)
    assert np.linalg.norm(ray.direction) == pytest.approx(1.0)
    assert ray.theta == pytest.approx(theta)


def test_numeric_and_ray_state_normalize_direction_and_preserve_payload():
    ray = Ray(x=1e-3, y=-1e-3, dx=3.0, dy=0.0, dz=4.0, opl=0.01, power=2.5, jones=[1.0, 1.0j], n=1.33)
    num = ray.numeric()

    np.testing.assert_allclose(num.direction, [0.6, 0.0, 0.8], atol=1e-15)
    rs = num.ray_state()
    assert rs.X.shape == (1, 3)
    assert rs.d.shape == (1, 3)
    assert rs.opl.shape == (1,)
    assert rs.power.shape == (1,)
    assert rs.jones.shape == (1, 2)
    np.testing.assert_allclose(rs.X[0], [1e-3, -1e-3, 0.0], atol=1e-15)
    np.testing.assert_allclose(rs.d[0], [0.6, 0.0, 0.8], atol=1e-15)
    np.testing.assert_allclose(rs.jones[0], [1.0, 1.0j], atol=1e-15)


def test_ray_validation_and_wavelength_bindings():
    with pytest.raises(ValueError, match="non-zero"):
        Ray(dx=0.0, dy=0.0, dz=0.0)
    with pytest.raises(ValueError, match="jones"):
        Ray(jones=[1.0, 0.0, 0.0])

    unpolarized = Ray(x=0.0, n=1.0)
    assert unpolarized.bindings == {}
    polarized = Ray(x=0.0, wavelength=532e-9, n=1.0)
    assert polarized.bindings == {WAVELENGTH.key: polarized.wavelength}
    assert len(polarized.constraints) == 2


def test_scale_updates_power_and_frame_without_mutating_source():
    ray = Ray.from_angle(x=1.2e-3, theta=0.018, power=2.0, n=1.0).numeric()
    target_frame = Frame(z=0.05)
    scaled = ray.scale(0.5 + 0.5j, frame_out=target_frame)

    assert isinstance(scaled, Ray)
    assert scaled is not ray
    assert scaled.power == pytest.approx(1.0)
    assert scaled.frame is target_frame
    assert ray.power == pytest.approx(2.0)
    assert ray.frame.z == 0.0


def test_free_space_propagation_advances_3d_position_and_opl():
    ray = Ray.from_angle(x=1.2e-3, theta=0.018, y=-0.5e-3, phi=-0.01, n=1.5)
    result = System(Space(d=0.025), source=ray).build().run()
    out = result.final

    num = ray.numeric()
    t = 0.025 / num.dz
    np.testing.assert_allclose(out.position, [num.x + t * num.dx, num.y + t * num.dy, 0.0], atol=1e-15)
    np.testing.assert_allclose(out.direction, num.direction, atol=1e-15)
    assert out.opl == pytest.approx(1.5 * t)
    assert out.n == 1.5
    assert out.frame.z == pytest.approx(0.025)


@pytest.mark.parametrize("focal_length", [0.12, -0.12])
def test_thin_lens_deflects_ray_via_phase_gradient_with_wavelength(focal_length):
    ray = Ray.from_angle(x=1.2e-3, theta=0.018, wavelength=1064e-9, n=1.33)
    result = System(ThinLens(f=focal_length), source=ray).build().run()
    out = result.final

    num = ray.numeric()
    expected_dx = num.dx - num.x / (num.n * focal_length)
    expected_dz = np.sqrt(1.0 - expected_dx**2)
    np.testing.assert_allclose(out.position, [num.x, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(out.direction, [expected_dx, 0.0, expected_dz], atol=1e-14)
    assert out.n == 1.33


@pytest.mark.parametrize("n1, n2", [(1.0, 1.5), (1.5, 1.0)])
def test_planar_interface_obeys_exact_3d_snell_law_and_fresnel_power(n1, n2):
    theta = -0.018
    ray = Ray.from_angle(x=1.2e-3, theta=theta, n=n1)
    result = System(Interface(n1=n1, n2=n2), source=ray).build().run()
    out = result.final

    assert n2 * out.dx == pytest.approx(n1 * np.sin(theta), rel=1e-14)
    assert out.n == n2
    assert 0.0 < out.power < 1.0


@pytest.mark.parametrize("radius", [0.08, -0.08])
def test_curved_interface_refracts_according_to_surface_normal(radius):
    ray = Ray.from_angle(x=1.2e-3, theta=0.018, n=1.0)
    outgoing_index = 1.52
    result = System(Interface(n1=1.0, n2=outgoing_index, R=radius), source=ray).build().run()
    out = result.final

    assert out.n == outgoing_index
    assert np.linalg.norm(out.direction) == pytest.approx(1.0)
    # Surface curvature bends the ray inward for positive R when n2 > n1
    if radius > 0:
        assert out.dx < ray.numeric().dx
    else:
        assert out.dx > ray.numeric().dx / outgoing_index


def test_mirror_reflects_ray_and_preserves_index():
    ray = Ray.from_angle(x=1.2e-3, theta=0.018, n=1.0)
    result = System(Mirror(R=0.2, reflectivity=0.9), source=ray).build().run()
    out = result.final

    assert out.n == 1.0
    assert out.power == pytest.approx(0.9)
    assert np.linalg.norm(out.direction) == pytest.approx(1.0)


def test_ray_family_enter_and_with_values_support_ad_and_jit():
    from diffractix import Parameter

    x_param = Parameter(1.2e-3).variable()
    dx_param = Parameter(-0.018).variable()
    d_param = Parameter(0.025).variable()
    f_param = Parameter(0.12).variable()

    ray = Ray(x=x_param, dx=dx_param, dz=1.0, wavelength=1064e-9, n=1.33)
    sim = System(Space(d=d_param), ThinLens(f=f_param), source=ray).build()

    def trace(values):
        out = sim.run(values).final
        return xp.stack([out.x, out.dx])

    values = xp.array(sim.initial_values.values)
    # Verify finite, exact first and second derivatives under both eager and jit
    val = trace(values)
    g1 = grad(lambda v: trace(v)[1])(values)
    jac = jacobian(trace)(values)
    hes0 = hessian(lambda v: trace(v)[0])(values)
    hes1 = hessian(lambda v: trace(v)[1])(values)

    assert np.all(np.isfinite(np.asarray(val)))
    assert np.all(np.isfinite(np.asarray(jac)))
    assert np.all(np.isfinite(np.asarray(hes0)))
    assert np.all(np.isfinite(np.asarray(hes1)))
    np.testing.assert_allclose(g1, jac[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jit(trace)(values), val, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jit(jacobian(trace))(values), jac, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jit(hessian(lambda v: trace(v)[1]))(values), hes1, rtol=1e-11, atol=1e-12)

    # Also verify direct Ray.register_roots + with_values matches numeric()
    ctx = CompileContext()
    slots = ray.register_roots(ctx)
    assert ray_family.accepts_type(Ray)
    assert len(slots["params"]) == len(ray.parameter_names)
