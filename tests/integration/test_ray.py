"""Physical-angle ray traces through compiled optical elements."""
import numpy as np
import pytest
from diffractix import FourF, Interface, Mirror, Parameter, Ray, Slab, Space, System, Telescope, ThickLens, ThinLens
from diffractix.backend import jacobian, hessian, jit, xp


@pytest.mark.parametrize("f", [0.12, -0.12])
def test_space_lens_space_analytical_trace(f):
    first, lens, last = Space(d=0.025), ThinLens(f=f), Space(d=0.015)
    ray = Ray.from_angle(x=0.0012, theta=0.018, wavelength=1064e-9, n=1.33)
    result = System(first, lens, last, source=ray).build().run()
    height = 0.0012 + 0.025 * np.tan(0.018)
    dx_after = np.sin(0.018) - height / (1.33 * f)
    dz_after = np.sqrt(1.0 - dx_after**2)
    angle = np.arctan2(dx_after, dz_after)
    x_final = height + 0.015 * dx_after / dz_after
    np.testing.assert_allclose([s.x for s in result.states], [0.0012, height, height, x_final])
    np.testing.assert_allclose([s.theta for s in result.states], [0.018, 0.018, angle, angle])
    np.testing.assert_allclose([s.n for s in result.states], [1.33]*4)
    np.testing.assert_allclose(
        [result.initial.frame.z, result[first].z_end, result[lens].z_end, result[last].z_end],
        [0, 0.025, 0.025, 0.04],
    )
    assert result[lens].before is result.states[1]
    assert result[lens].after is result.states[2]


@pytest.mark.parametrize("radius", [np.inf, 0.08, -0.08])
def test_interface_physical_angle_and_index(radius):
    interface = Interface(n1=1.33, n2=1.52, R=radius)
    result = System(interface, source=Ray.from_angle(x=0.0012, theta=0.018, n=1.33)).build().run()
    paraxial_angle = (1.33 * 0.018 - (1.52 - 1.33) * 0.0012 / radius) / 1.52
    np.testing.assert_allclose(result.final.x, 0.0012, atol=1e-6)
    np.testing.assert_allclose(result.final.theta, paraxial_angle, atol=1e-4)
    assert np.linalg.norm(result.final.direction) == pytest.approx(1.0)
    # Exact Snell's law in 3D: n1 * (d_in x N) == n2 * (d_out x N)
    N = np.asarray(interface.numeric().surface.normal(result.final.x, result.final.y)) if np.isfinite(radius) else np.array([0.0, 0.0, 1.0])
    d_in = np.asarray(result.initial.direction)
    d_out = np.asarray(result.final.direction)
    np.testing.assert_allclose(1.33 * np.cross(d_in, N), 1.52 * np.cross(d_out, N), atol=1e-14)
    assert result[interface].before.n == pytest.approx(1.33)
    assert result[interface].after.n == pytest.approx(1.52)
    assert result[interface].z_start == result[interface].z_end == 0


@pytest.mark.parametrize("curved", [False, True])
def test_composite_matches_two_refractions_and_physical_translation(curved):
    d, n, r1, r2 = 0.006, 1.52, 0.08, -0.11
    element = ThickLens(d=d, n=n, R1=r1, R2=r2) if curved else Slab(d=d, n=n)
    source = Ray.from_angle(x=0.0012, theta=0.018, n=1.33)
    result = System(element, source=source, ambient_n=1.33).build().run()
    ref = System(element.front, element.body, element.back, source=source, ambient_n=1.33).build().run()
    np.testing.assert_allclose(result.final.position, ref.final.position, atol=1e-15)
    np.testing.assert_allclose(result.final.direction, ref.final.direction, atol=1e-15)
    np.testing.assert_allclose([s.n for s in result.states], [1.33, n, n, 1.33])
    np.testing.assert_allclose(result[element.front].before.position, result.initial.position, atol=1e-15)
    np.testing.assert_allclose(result[element.front].before.direction, result.initial.direction, atol=1e-15)
    np.testing.assert_allclose(result[element.back].after.position, result.final.position, atol=1e-15)
    np.testing.assert_allclose(result[element.back].after.direction, result.final.direction, atol=1e-15)


def test_planar_interface_index_derivatives_remain_finite_under_jit():
    n = Parameter(1.5).variable(bounds=(1.1, 2))
    simulation = System(
        Interface(n1=1, n2=n), Space(d=0.02),
        source=Ray.from_angle(x=0.0012, theta=0.018),
    ).build()
    vector = lambda theta: xp.stack([simulation.run(theta).final.x, simulation.run(theta).final.theta])
    angle = lambda theta: simulation.run(theta).final.theta
    sin_in = np.sin(0.018)
    for medium in (1.2, 1.8):
        point = xp.array([medium])
        dx = sin_in / medium
        dz = np.sqrt(1.0 - dx**2)
        expected = [0.0012 + 0.02 * dx / dz, np.arcsin(dx)]
        d_dx_dn = -sin_in / (medium**2)
        d_theta_dn = d_dx_dn / dz
        d_x_dn = 0.02 * d_dx_dn / (dz**3)
        d2_theta_dn2 = (2.0 * sin_in / (medium**3) * dz + dx * (d_dx_dn**2) / dz) / (dz**2)
        np.testing.assert_allclose(vector(point), expected)
        np.testing.assert_allclose(jit(vector)(point), expected)
        np.testing.assert_allclose(jit(jacobian(vector))(point), [[d_x_dn], [d_theta_dn]])
        np.testing.assert_allclose(jit(hessian(angle))(point), [[d2_theta_dn2]])


@pytest.mark.parametrize("radius", [0.2, -0.3, np.inf])
def test_mirror_reflects_3d_frame_and_preserves_index(radius):
    first, mirror, last = Space(d=0.1), Mirror(R=radius), Space(d=0.05)
    result = System(first, mirror, last, source=Ray.from_angle(x=0.001, theta=0.002, n=1)).build().run()
    height = 0.001 + 0.1 * np.tan(0.002)
    paraxial_angle = 0.002 - 2 * height / radius
    # Mirror reflects optical axis by yaw=-pi, so local x and theta invert sign relative to world +x/+z.
    np.testing.assert_allclose(result[mirror].after.x, -height, atol=1e-6)
    np.testing.assert_allclose(result[mirror].after.theta, -paraxial_angle, atol=1e-5)
    np.testing.assert_allclose(result.final.x, -(height + 0.05 * paraxial_angle), atol=1e-5)
    np.testing.assert_allclose(result[mirror].frame_out.rotation_matrix(), np.diag([-1.0, 1.0, -1.0]), atol=1e-14)
    assert result[mirror].frame_out.z == pytest.approx(0.1)
    assert result[last].frame_out.z == pytest.approx(0.05)
    assert result.final.n == 1


@pytest.mark.parametrize("composite, matrix, length", [
    (lambda: Telescope(f1=0.1, f2=0.2), [[-2.0, 0.3], [0.0, -0.5]], 0.3),
    (lambda: Telescope(f1=-0.05, f2=0.2), [[4.0, 0.15], [0.0, 0.25]], 0.15),
    (lambda: FourF(f1=0.1, f2=0.2), [[-2.0, 0.0], [0.0, -0.5]], 0.6),
], ids=["keplerian", "galilean", "four-f"])
def test_relay_composites_trace_their_independent_matrices(composite, matrix, length):
    element = composite()
    source = np.array([0.001, 0.01])
    result = System(
        element,
        source=Ray.from_angle(x=source[0], theta=source[1], wavelength=1064e-9, n=1),
    ).build().run()
    np.testing.assert_allclose([result.final.x, result.final.theta], np.array(matrix) @ source, atol=1e-4)
    assert result.final.frame.z == pytest.approx(length)
    np.testing.assert_allclose(result[element.leaf_elements[0]].before.position, result.initial.position, atol=1e-15)
    np.testing.assert_allclose(result[element.leaf_elements[0]].before.direction, result.initial.direction, atol=1e-15)


@pytest.mark.parametrize("composite", [lambda: Telescope(f1=-0.2, f2=0.1), lambda: FourF(f1=-0.2, f2=0.1)],
                         ids=["telescope", "four-f"])
def test_relay_with_negative_total_spacing_is_infeasible_at_build(composite):
    with pytest.raises(ValueError, match="unsatisfiable"):
        System(composite(), source=Ray.from_angle(x=0.001, theta=0.01, wavelength=1064e-9, n=1)).build()
