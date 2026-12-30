"""Numerical 3D RayBundle physics, shape contracts, factories, and derivatives."""

import numpy as np
import pytest

from diffractix import Frame, Interface, Parameter, Ray, RayBundle, Space, System, ThinLens
from diffractix.backend import grad, hessian, jacobian, jit, xp
from diffractix.system.symbols import WAVELENGTH


@pytest.fixture
def bundle():
    X = xp.array([
        [-1.2e-3, 0.0, 0.0],
        [0.0, 0.5e-3, 0.0],
        [0.9e-3, -0.4e-3, 0.0],
        [2.0e-3, 0.2e-3, 0.0],
    ])
    d = xp.array([
        [0.018, 0.0, 1.0],
        [0.0, -0.01, 1.0],
        [-0.012, 0.008, 1.0],
        [0.006, 0.0, 1.0],
    ])
    return RayBundle(X=X, d=d, n=1.33).numeric()


def test_bundle_construction_default_medium_size_and_normalization():
    X = xp.array([[-1.2e-3, 0.0, 0.0], [0.0, 0.5e-3, 0.0], [0.9e-3, -0.3e-3, 0.0]])
    d_raw = xp.array([[0.0, 0.0, 2.0], [3.0, 0.0, 4.0], [0.0, 0.0, 1.0]])
    bundle = RayBundle(X=X, d=d_raw).numeric({"ambient_n": 1.0})

    assert bundle.n == 1.0
    assert bundle.size == 3
    assert bundle.X.shape == (3, 3)
    assert bundle.d.shape == (3, 3)
    assert bundle.opl.shape == (3,)
    assert bundle.power.shape == (3,)
    assert bundle.valid.shape == (3,)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(bundle.d), axis=-1), np.ones(3), atol=1e-15)
    np.testing.assert_array_equal(bundle.X, X)


@pytest.mark.parametrize("count", [0, 1])
def test_empty_and_single_ray_bundles_preserve_3d_shapes(count):
    X = xp.zeros((count, 3)) if count == 0 else xp.array([[1.2e-3, -0.5e-3, 0.0]])
    d = xp.zeros((count, 3)) if count == 0 else xp.array([[-0.018, 0.01, 1.0]])
    bundle = RayBundle(X=X, d=d)
    result = System(Interface(n1=1.0, n2=1.52), source=bundle, ambient_n=1.0).build().run()
    propagated = result.final

    assert bundle.size == propagated.size == count
    assert propagated.X.shape == propagated.d.shape == (count, 3)
    assert propagated.opl.shape == propagated.power.shape == propagated.valid.shape == (count,)
    assert propagated.n == 1.52
    if count == 1:
        single_ray = Ray(x=float(X[0, 0]), y=float(X[0, 1]), z=float(X[0, 2]),
                         dx=float(d[0, 0]), dy=float(d[0, 1]), dz=float(d[0, 2]), n=1.0)
        single_out = System(Interface(n1=1.0, n2=1.52), source=single_ray).build().run().final
        np.testing.assert_allclose(propagated.X[0], single_out.position, atol=1e-15)
        np.testing.assert_allclose(propagated.d[0], single_out.direction, atol=1e-15)
        assert propagated.power[0] == pytest.approx(single_out.power)
        np.testing.assert_allclose(bundle.numeric({"ambient_n": 1.0}).centroid, X[0], atol=1e-15)
        assert bundle.numeric({"ambient_n": 1.0}).spot_radius == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    "X_shape, d_shape, message",
    [
        ((2, 2), (2, 2), "shape \\(N, 3\\)"),
        ((3,), (3,), "shape \\(N, 3\\)"),
        ((2, 3), (3, 3), "match X shape"),
        ((2, 3), (2, 2), "match X shape"),
    ],
)
def test_bundle_rejects_mismatched_or_non_3d_shapes(X_shape, d_shape, message):
    with pytest.raises(ValueError, match=message):
        RayBundle(X=np.zeros(X_shape), d=np.array([[0.0, 0.0, 1.0]]) if d_shape == (1, 3) else np.ones(d_shape))


def test_bundle_trace_matches_independent_rays_and_does_not_mutate_source(bundle):
    X_orig = np.array(bundle.X, copy=True)
    d_orig = np.array(bundle.d, copy=True)
    elements = (
        Space(d=0.025),
        ThinLens(f=0.12),
        Interface(n1=1.33, n2=1.52, R=0.08),
        Space(d=0.01),
        Interface(n1=1.52, n2=1.0),
    )

    bundle_src = RayBundle(X=bundle.X, d=bundle.d, wavelength=1064e-9, n=1.33)
    bundle_out = System(*elements, source=bundle_src, ambient_n=1.33).build().run().final

    ray_outs = [
        System(
            *elements,
            source=Ray(x=float(X_orig[i, 0]), y=float(X_orig[i, 1]), z=float(X_orig[i, 2]),
                       dx=float(d_orig[i, 0]), dy=float(d_orig[i, 1]), dz=float(d_orig[i, 2]),
                       wavelength=1064e-9, n=1.33),
            ambient_n=1.33,
        ).build().run().final
        for i in range(bundle.size)
    ]

    assert isinstance(bundle_out, RayBundle)
    np.testing.assert_allclose(bundle_out.X, np.stack([r.position for r in ray_outs]), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(bundle_out.d, np.stack([r.direction for r in ray_outs]), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(bundle_out.opl, [r.opl for r in ray_outs], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(bundle_out.power, [r.power for r in ray_outs], rtol=1e-13, atol=1e-15)
    assert bundle_out.n == 1.0
    np.testing.assert_array_equal(bundle.X, X_orig)
    np.testing.assert_array_equal(bundle.d, d_orig)


def test_bundle_source_and_optical_derivatives_have_independent_ray_axes():
    d_param = Parameter(0.025).variable()
    f_param = Parameter(0.12).variable()
    X = xp.array([[-1.2e-3, 0.0, 0.0], [0.9e-3, 0.0, 0.0], [2.0e-3, 0.0, 0.0]])
    d = xp.array([[0.018, 0.0, 1.0], [-0.012, 0.0, 1.0], [0.006, 0.0, 1.0]])
    source = RayBundle(X=X, d=d, wavelength=1064e-9, n=1.33)
    sim = System(Space(d=d_param), ThinLens(f=f_param), source=source).build()

    def trace_x(values):
        return sim.run(values).final.X[:, 0]

    def trace_dx(values):
        return sim.run(values).final.d[:, 0]

    values = xp.array(sim.initial_values.values)
    for fn in (trace_x, trace_dx):
        val = fn(values)
        jac = jacobian(fn)(values)
        hes = hessian(lambda v: xp.sum(fn(v) ** 2))(values)
        assert np.all(np.isfinite(np.asarray(val)))
        assert np.all(np.isfinite(np.asarray(jac)))
        assert np.all(np.isfinite(np.asarray(hes)))
        np.testing.assert_allclose(jit(fn)(values), val, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jit(jacobian(fn))(values), jac, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jit(hessian(lambda v: xp.sum(fn(v) ** 2)))(values), hes, rtol=1e-11, atol=1e-12)


def test_parallel_factory_samples_aperture_and_preserves_medium():
    bundle = RayBundle.parallel(radius=2e-3, count=5, y=1e-3, n=1.33).numeric()

    assert bundle.size == 5
    assert bundle.n == 1.33
    np.testing.assert_allclose(bundle.X[:, 0], [-2e-3, -1e-3, 0.0, 1e-3, 2e-3], atol=1e-15)
    np.testing.assert_allclose(bundle.X[:, 1], np.full(5, 1e-3), atol=1e-15)
    np.testing.assert_array_equal(bundle.X[:, 2], np.zeros(5))
    np.testing.assert_allclose(bundle.d, np.tile([0.0, 0.0, 1.0], (5, 1)), atol=1e-15)


def test_grid_factory_samples_2d_aperture():
    bundle = RayBundle.grid(width=2e-3, height=4e-3, count=(3, 2), n=1.5).numeric()

    assert bundle.size == 6
    assert bundle.n == 1.5
    assert np.min(bundle.X[:, 0]) == pytest.approx(-1e-3)
    assert np.max(bundle.X[:, 0]) == pytest.approx(1e-3)
    assert np.min(bundle.X[:, 1]) == pytest.approx(-2e-3)
    assert np.max(bundle.X[:, 1]) == pytest.approx(2e-3)
    np.testing.assert_allclose(bundle.d, np.tile([0.0, 0.0, 1.0], (6, 1)), atol=1e-15)


def test_converging_factory_points_all_rays_toward_common_focus():
    focus = 0.05
    bundle = RayBundle.converging(radius=2e-3, focus=focus, count=5)
    num = bundle.numeric({"ambient_n": 1.0})

    assert num.size == 5
    assert num.n == 1.0
    np.testing.assert_allclose(num.X[:, 0], [-2e-3, -1e-3, 0.0, 1e-3, 2e-3], atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(num.d), axis=-1), np.ones(5), atol=1e-15)

    at_focus = System(Space(d=focus), source=bundle).build().run().final
    np.testing.assert_allclose(at_focus.X[:, 0], np.zeros(5), atol=1e-15)
    assert at_focus.spot_radius == pytest.approx(0.0, abs=1e-15)


def test_bundle_statistics_and_validity_weighting():
    X = xp.array([[1e-3, 0.0, 0.0], [2e-3, 0.0, 0.0], [4e-3, 0.0, 0.0], [99.0, 0.0, 0.0]])
    d = xp.tile(xp.array([0.0, 0.0, 1.0]), (4, 1))
    power = xp.array([1.0, 1.0, 1.0, 10.0])
    valid = xp.array([True, True, True, False])
    bundle = RayBundle(X=X, d=d, power=power, valid=valid).numeric({"ambient_n": 1.0})

    assert bundle.total_power == pytest.approx(3.0)
    np.testing.assert_allclose(bundle.centroid, [7e-3 / 3, 0.0, 0.0], atol=1e-15)
    assert bundle.spot_radius == pytest.approx(np.sqrt(14) * 1e-3 / 3)


def test_bundle_statistics_derivatives_and_jit_away_from_zero_spread():
    def metrics(xs):
        X = xp.stack([xs, xp.zeros(3), xp.zeros(3)], axis=-1)
        d = xp.broadcast_to(xp.array([[0.0, 0.0, 1.0]]), (3, 3))
        bundle = RayBundle.numerical_type()(X=X, d=d, n=1.0)
        return xp.stack((bundle.centroid[0], bundle.spot_radius, bundle.total_power))

    xs = xp.array([1e-3, 2e-3, 4e-3])
    xs_np = np.asarray(xs)
    centered = xs_np - xs_np.mean()
    spread = np.linalg.norm(centered) / np.sqrt(3)
    expected_jacobian = np.zeros((3, 3))
    expected_jacobian[0, :] = 1.0 / 3.0
    expected_jacobian[1, :] = centered / (3.0 * spread)

    for function, expected in (
        (metrics, [xs_np.mean(), spread, 3.0]),
        (jacobian(metrics), expected_jacobian),
        (grad(lambda v: metrics(v)[1]), expected_jacobian[1]),
        (hessian(lambda v: metrics(v)[1] ** 2), 2.0 * (np.eye(3) / 3.0 - np.ones((3, 3)) / 9.0)),
    ):
        np.testing.assert_allclose(function(xs), expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(jit(function)(xs), expected, rtol=1e-11, atol=1e-12)


def test_bundle_scale_jones_and_wavelength_bindings():
    bundle = RayBundle.parallel(radius=1e-3, count=3, power=2.0, jones=[1.0, 0.0], wavelength=532e-9, n=1.0)
    assert bundle.bindings == {WAVELENGTH.key: bundle.wavelength}
    assert bundle.jones.shape == (3, 2)

    num = bundle.numeric()
    target_frame = Frame(z=0.1)
    scaled = num.scale(0.5 + 0.5j, frame_out=target_frame)
    np.testing.assert_allclose(scaled.power, np.ones(3), atol=1e-15)
    assert scaled.frame is target_frame
    np.testing.assert_allclose(num.power, np.full(3, 2.0), atol=1e-15)

    rs = num.ray_state()
    assert rs.X.shape == (3, 3) and rs.d.shape == (3, 3) and rs.jones.shape == (3, 2)


# ------------------------------
# FACTORY VALIDATION
# ------------------------------
@pytest.mark.parametrize(
    "factory",
    [
        lambda **kw: RayBundle.parallel(radius=1e-3, **kw),
        lambda **kw: RayBundle.converging(radius=1e-3, focus=0.1, **kw),
        lambda **kw: RayBundle.grid(width=1e-3, **kw),
    ],
)
@pytest.mark.parametrize(
    "count, error",
    [
        (0, ValueError),
        (-1, ValueError),
        (2.5, TypeError),
        (True, TypeError),
        ("3", TypeError),
    ],
)
def test_factories_reject_invalid_counts(factory, count, error):
    with pytest.raises(error, match="count"):
        factory(count=count)


def test_converging_rejects_zero_focus_and_grid_rejects_bad_tuple_length():
    with pytest.raises(ValueError, match="focus"):
        RayBundle.converging(radius=1e-3, focus=0.0, count=3)
    with pytest.raises(ValueError, match="count"):
        RayBundle.grid(width=1e-3, count=(2, 2, 2))


def test_factories_accept_degenerate_but_meaningful_geometry():
    np.testing.assert_allclose(RayBundle.parallel(radius=0, count=3).X[:, 0], [0, 0, 0])
    assert RayBundle.parallel(radius=1e-3, count=1).size == 1
    assert RayBundle.parallel(radius=1e-3, count=np.int64(4)).size == 4
    diverging = RayBundle.converging(radius=1e-3, focus=-0.1, count=3)
    assert diverging.d[0, 0] < 0 < diverging.d[-1, 0]
    assert np.all(diverging.d[:, 2] > 0)


@pytest.mark.parametrize(
    "make",
    [
        lambda: RayBundle.parallel(radius=2e-3, count=1, n=1.0),
        lambda: RayBundle.converging(radius=2e-3, focus=0.05, count=1, n=1.0),
        lambda: RayBundle.grid(width=2e-3, count=1, n=1.0),
    ],
    ids=["parallel", "converging", "grid"],
)
def test_a_single_ray_is_on_the_axis(make):
    bundle = make().numeric()
    np.testing.assert_allclose(bundle.X, [[0.0, 0.0, 0.0]], atol=1e-15)
    np.testing.assert_allclose(bundle.d, [[0.0, 0.0, 1.0]], atol=1e-15)
