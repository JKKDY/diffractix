"""Tests for Part 1A: OpticalBase tuple/children/label updates, backend.custom_vjp, and geometry."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pytest

from diffractix.backend import current_backend, custom_vjp, grad, xp
from diffractix.core import OpticalBase
from diffractix.geometry import (
    Asphere,
    Conic,
    Cylinder,
    Frame,
    PlaneSurface,
    RelativePose,
    Sphere,
    Surface,
    SurfaceHit,
    Symmetry,
)
from diffractix.graph import InputNode, Literal, Node, Parameter, compile_graph


class _MockCompileContext:
    """Minimal CompileContext stand-in for testing register_roots + compile_graph."""

    def __init__(self, bindings=None):
        self.roots: list[Node] = []
        self.bindings = bindings or {}

    def add_root(self, value) -> int:
        node = value if isinstance(value, Node) else Literal(value)
        idx = len(self.roots)
        self.roots.append(node)
        return idx


# ------------------------------------
# 1. OpticalBase updates
# ------------------------------------


def test_optical_base_auto_label_opt_out():
    before = dict(OpticalBase._instance_counts)
    f1 = Frame.along_z(0.1)
    f2 = Frame.along_z(0.2)
    s1 = PlaneSurface()
    s2 = Sphere(R=0.5)
    c1 = Conic(c=0.1)
    a1 = Asphere(c=0.1, coeffs=(1e-4, 2e-6))

    for obj in (f1, f2, s1, s2, c1, a1):
        assert obj.label is None
    assert OpticalBase._instance_counts == before


def test_optical_base_tuple_node_field_asphere():
    asphere = Asphere(c=0.1, kappa=-0.5, coeffs=(1e-4, -2e-6))
    assert asphere.parameter_names == ("c", "kappa", "coeffs")
    assert isinstance(asphere.coeffs, tuple)
    assert len(asphere.coeffs) == 2
    assert all(isinstance(h, InputNode) for h in asphere.coeffs)
    assert all(isinstance(h.node, Parameter) for h in asphere.coeffs)
    assert asphere.coeffs[0].node.owner is asphere
    assert asphere.coeffs[0].node.name == "coeffs[0]"
    assert asphere.coeffs[1].node.name == "coeffs[1]"
    assert len(asphere.parameters) == 4
    assert asphere.values == (0.1, -0.5, 1e-4, -2e-6)

    # In-place handle stability when reassigning same-length tuple
    h0, h1 = asphere.coeffs
    asphere.coeffs = [3e-4, -4e-6]
    assert asphere.coeffs[0] is h0
    assert asphere.coeffs[1] is h1
    assert asphere.values == (0.1, -0.5, 3e-4, -4e-6)

    # Reassigning different length replaces tuple
    asphere.coeffs = (5e-4,)
    assert len(asphere.coeffs) == 1
    assert asphere.values == (0.1, -0.5, 5e-4)

    # Non-tuple/list rejected
    with pytest.raises(TypeError):
        asphere.coeffs = 1.0

    # variable() / fixed() on tuple fields and all fields
    asphere.variable("coeffs")
    assert not asphere.c.is_variable
    assert asphere.coeffs[0].is_variable

    asphere.fixed("coeffs")
    assert not asphere.coeffs[0].is_variable

    asphere.variable(coeffs=(-1e-2, 1e-2))
    assert asphere.coeffs[0].is_variable
    assert asphere.coeffs[0].node.bounds == (-1e-2, 1e-2)

    asphere.fixed()
    assert not asphere.c.is_variable
    assert not asphere.coeffs[0].is_variable

    # __deepcopy__ updates owner weakrefs on both scalar and tuple fields
    cloned = copy.deepcopy(asphere)
    assert cloned is not asphere
    assert cloned.c.node.owner is cloned
    assert cloned.coeffs[0].node.owner is cloned
    assert asphere.coeffs[0].node.owner is asphere


def test_optical_base_iter_optical_children_nested_and_cyclic():
    @dataclass(eq=False, kw_only=True)
    class Holder(OpticalBase):
        frame: Frame
        surface: Surface
        items: tuple[OpticalBase, ...] = ()
        other: object = None

    frame = Frame.along_z(0.1)
    sphere = Sphere(R=0.2)
    conic = Conic(c=0.3)
    plane = PlaneSurface()
    holder = Holder(frame=frame, surface=sphere, items=(conic, plane))
    # Introduce a cycle
    holder.other = holder

    children = list(holder.iter_optical_children())
    assert children == [frame, sphere, conic, plane]

    # Cycle between two OpticalBase objects
    @dataclass(eq=False, kw_only=True)
    class NodeObj(OpticalBase):
        nxt: object = None

    n1 = NodeObj()
    n2 = NodeObj()
    n1.nxt = n2
    n2.nxt = n1
    assert list(n1.iter_optical_children()) == [n2]
    assert list(n2.iter_optical_children()) == [n1]


# ------------------------------------
# 2. Symmetry
# ------------------------------------


def test_symmetry_bitwise_algebra():
    for s in Symmetry.__members__.values():
        assert (s & Symmetry.UNIFORM) == s

    assert (Symmetry.TRANSLATIONAL_X | Symmetry.TRANSLATIONAL_Y) in Symmetry.UNIFORM
    assert (Symmetry.TRANSLATIONAL_X | Symmetry.TRANSLATIONAL_Y) not in Symmetry.ROTATIONAL
    assert (Symmetry.ROTATIONAL & Symmetry.TRANSLATIONAL_X) == Symmetry.MIRROR_X
    assert (Symmetry.ROTATIONAL & Symmetry.TRANSLATIONAL_Y) == Symmetry.MIRROR_Y
    assert (Symmetry.TRANSLATIONAL_X & Symmetry.TRANSLATIONAL_Y) == Symmetry.SEPARABLE
    assert (Symmetry.ROTATIONAL & Symmetry.NONE) == Symmetry.NONE


# ------------------------------------
# 3. Frame
# ------------------------------------


def test_frame_factories_composition_and_relative_pose():
    ident = Frame.identity().numeric()
    np.testing.assert_allclose(ident.position(), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(ident.rotation_matrix(), np.eye(3))

    az = Frame.along_z(0.5).numeric()
    np.testing.assert_allclose(az.position(), [0.0, 0.0, 0.5])

    # in_xz: yaw about y maps +z to (sin(angle), 0, cos(angle))
    angle = 0.3
    xz = Frame.in_xz(0.1, 0.2, angle=angle).numeric()
    np.testing.assert_allclose(
        xz.rotation_matrix() @ np.array([0.0, 0.0, 1.0]),
        [np.sin(angle), 0.0, np.cos(angle)],
        atol=1e-14,
    )

    # Local translation along tilted z-axis
    step = 0.4
    advanced = xz.translated(dz=step)
    np.testing.assert_allclose(
        advanced.position(),
        [0.1 + step * np.sin(angle), 0.0, 0.2 + step * np.cos(angle)],
        atol=1e-14,
    )

    # Rotation convention R = Rz(roll) @ Ry(yaw) @ Rx(pitch)
    yaw, pitch, roll = 0.2, -0.15, 0.35
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    f3d = Frame(x=0.1, y=-0.2, z=0.3, yaw=yaw, pitch=pitch, roll=roll).numeric()
    np.testing.assert_allclose(f3d.rotation_matrix(), rz @ ry @ rx, atol=1e-14)

    # Compose and relative_to round-trip
    f_delta = Frame(x=0.05, y=0.02, z=0.1, yaw=0.1, pitch=0.05, roll=-0.2).numeric()
    composed = f3d.compose(f_delta)
    rel = composed.relative_to(f3d)
    assert isinstance(rel, RelativePose)
    np.testing.assert_allclose(rel.r, f_delta.position(), atol=1e-13)
    np.testing.assert_allclose(rel.R, f_delta.rotation_matrix(), atol=1e-13)

    # Symbolic planar composition preserves parameter expressions
    sym_a = Frame.in_xz(0.0, 0.1, angle=0.2)
    sym_b = Frame.in_xz(0.0, 0.3, angle=0.4)
    sym_c = sym_a.compose(sym_b)
    assert isinstance(sym_c, Frame)
    np.testing.assert_allclose(
        sym_c.numeric().position(),
        [0.3 * np.sin(0.2), 0.0, 0.1 + 0.3 * np.cos(0.2)],
        atol=1e-14,
    )
    np.testing.assert_allclose(sym_c.numeric().yaw, 0.6, atol=1e-14)


def test_frame_register_roots_with_values_and_gradients():
    frame = Frame(x=0.1, y=0.0, z=0.2, yaw=0.3).variable("x", "z", "yaw")
    ref = Frame.in_xz(0.0, 0.0, angle=0.1)

    ctx = _MockCompileContext()
    f_slots = frame.register_roots(ctx)
    ref_slots = ref.register_roots(ctx)
    program = compile_graph(ctx.roots, bindings=ctx.bindings)

    def objective(theta):
        vals = program.evaluate(theta)
        f_num = frame.with_values(f_slots, vals)
        r_num = ref.with_values(ref_slots, vals)
        rel = f_num.relative_to(r_num)
        # Scalar objective involving position and rotated z-axis
        return xp.sum(rel.r ** 2) + rel.R[0, 2]

    theta0 = xp.array([0.1, 0.2, 0.3])
    g = np.asarray(grad(objective)(theta0))

    # Compare against central finite differences
    eps = 1e-6
    g_fd = np.zeros(3)
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        g_fd[i] = (float(objective(xp.array(np.asarray(theta0) + d))) - float(objective(xp.array(np.asarray(theta0) - d)))) / (2 * eps)
    np.testing.assert_allclose(g, g_fd, rtol=1e-6, atol=1e-7)


# ------------------------------------
# 4. Surface & built-ins
# ------------------------------------


def test_surfaces_properties_normals_and_curvatures():
    plane = PlaneSurface()
    assert plane.is_planar
    assert plane.is_paraxial_exact
    assert plane.symmetries == Symmetry.UNIFORM
    assert float(plane.height(0.1, -0.2)) == 0.0
    np.testing.assert_allclose(plane.normal(0.1, -0.2), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(plane.curvature(), np.zeros((2, 2)))

    sphere = Sphere(R=0.5)
    assert not sphere.is_planar
    assert sphere.is_paraxial_exact
    assert sphere.symmetries == Symmetry.ROTATIONAL
    x, y = 0.03, -0.04
    r2 = x**2 + y**2
    expected_h = (2.0 * r2) / (1.0 + np.sqrt(1.0 - 4.0 * r2))
    np.testing.assert_allclose(sphere.height(x, y), expected_h, atol=1e-14)
    np.testing.assert_allclose(sphere.curvature(), [[2.0, 0.0], [0.0, 2.0]], atol=1e-14)
    n_sp = np.asarray(sphere.normal(x, y))
    np.testing.assert_allclose(np.linalg.norm(n_sp), 1.0, atol=1e-14)
    # Compare normal against AD gradient of height
    eps = 1e-6
    hx_fd = (float(sphere.height(x + eps, y)) - float(sphere.height(x - eps, y))) / (2 * eps)
    hy_fd = (float(sphere.height(x, y + eps)) - float(sphere.height(x, y - eps))) / (2 * eps)
    n_fd = np.array([-hx_fd, -hy_fd, 1.0]) / np.sqrt(1 + hx_fd**2 + hy_fd**2)
    np.testing.assert_allclose(n_sp, n_fd, atol=1e-8)

    # Flat limit R = inf
    flat_sphere = Sphere(R=np.inf)
    np.testing.assert_allclose(flat_sphere.height(0.1, 0.2), 0.0)
    np.testing.assert_allclose(flat_sphere.normal(0.1, 0.2), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(flat_sphere.curvature(), np.zeros((2, 2)))

    # Cylinder along y and x
    cyl_y = Cylinder(R=0.25, axis="y")
    assert not cyl_y.is_planar
    assert cyl_y.is_paraxial_exact
    assert Symmetry.TRANSLATIONAL_Y in cyl_y.symmetries
    assert Symmetry.TRANSLATIONAL_X not in cyl_y.symmetries
    np.testing.assert_allclose(cyl_y.curvature(), [[4.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(cyl_y.height(0.02, 0.99), cyl_y.height(0.02, -0.5), atol=1e-15)

    cyl_x = Cylinder(R=0.25, axis="x")
    assert Symmetry.TRANSLATIONAL_X in cyl_x.symmetries
    np.testing.assert_allclose(cyl_x.curvature(), [[0.0, 0.0], [0.0, 4.0]])

    # Conic (paraboloid kappa=-1)
    parab = Conic(c=0.4, kappa=-1.0)
    assert not parab.is_paraxial_exact
    np.testing.assert_allclose(parab.height(0.05, -0.03), 0.5 * 0.4 * (0.05**2 + 0.03**2), atol=1e-15)
    np.testing.assert_allclose(parab.curvature(), [[0.4, 0.0], [0.0, 0.4]])
    n_p = np.asarray(parab.normal(0.05, -0.03))
    hx_p, hy_p = 0.4 * 0.05, 0.4 * (-0.03)
    np.testing.assert_allclose(n_p, np.array([-hx_p, -hy_p, 1.0]) / np.sqrt(1 + hx_p**2 + hy_p**2), atol=1e-14)

    # Asphere
    asph = Asphere(c=0.2, kappa=-0.5, coeffs=(1.5e-2, -2.0e-3))
    r2_a = 0.05**2 + 0.02**2
    expected_asph = Conic(c=0.2, kappa=-0.5).height(0.05, 0.02) + 1.5e-2 * r2_a**2 - 2.0e-3 * r2_a**3
    np.testing.assert_allclose(asph.height(0.05, 0.02), expected_asph, atol=1e-15)
    np.testing.assert_allclose(asph.curvature(), [[0.2, 0.0], [0.0, 0.2]])
    n_a = np.asarray(asph.normal(0.05, 0.02))
    hx_fd = (float(asph.height(0.05 + eps, 0.02)) - float(asph.height(0.05 - eps, 0.02))) / (2 * eps)
    hy_fd = (float(asph.height(0.05, 0.02 + eps)) - float(asph.height(0.05, 0.02 - eps))) / (2 * eps)
    np.testing.assert_allclose(n_a, np.array([-hx_fd, -hy_fd, 1.0]) / np.sqrt(1 + hx_fd**2 + hy_fd**2), atol=1e-8)

    # Batched normal shape
    xs = xp.array([0.0, 0.02, -0.03])
    ys = xp.array([0.01, -0.02, 0.04])
    assert np.asarray(asph.normal(xs, ys)).shape == (3, 3)


def test_conic_citardauq_intersection_all_regimes():
    conic = Conic(c=0.5, kappa=-0.4)

    # 1. dz > 0
    origin_pos = xp.array([0.1, -0.05, -0.5])
    d_pos = xp.array([0.05, -0.02, 1.0])
    d_pos = d_pos / xp.sqrt(xp.sum(d_pos**2))
    hit_pos = conic.intersect(origin_pos, d_pos)
    assert isinstance(hit_pos, SurfaceHit)
    assert bool(hit_pos.valid)
    z_hit = float(origin_pos[2] + hit_pos.t * d_pos[2])
    np.testing.assert_allclose(z_hit, float(conic.height(hit_pos.x, hit_pos.y)), atol=1e-13)

    # 2. dz < 0 (backward-facing propagation hitting front branch)
    origin_neg = xp.array([0.1, -0.05, 0.5])
    d_neg = xp.array([0.03, 0.02, -1.0])
    d_neg = d_neg / xp.sqrt(xp.sum(d_neg**2))
    hit_neg = conic.intersect(origin_neg, d_neg)
    assert bool(hit_neg.valid)
    z_hit_neg = float(origin_neg[2] + hit_neg.t * d_neg[2])
    np.testing.assert_allclose(z_hit_neg, float(conic.height(hit_neg.x, hit_neg.y)), atol=1e-13)

    # 3. c -> 0 limit (exact flat plane without division by zero)
    flat_conic = Conic(c=0.0, kappa=-1.0)
    hit_flat = flat_conic.intersect(origin_pos, d_pos)
    assert bool(hit_flat.valid)
    np.testing.assert_allclose(hit_flat.t, -float(origin_pos[2]) / float(d_pos[2]), atol=1e-14)

    # Derivative wrt c at c = 0 must be exact: dt/dc = (x0^2 + y0^2) / (2 * dz)
    c_conic = Conic(c=0.0).variable("c")
    ctx = _MockCompileContext()
    slots = c_conic.register_roots(ctx)
    prog = compile_graph(ctx.roots)

    def hit_t(theta):
        vals = prog.evaluate(theta)
        return c_conic.with_values(slots, vals).intersect(origin_pos, d_pos).t

    t0 = -float(origin_pos[2]) / float(d_pos[2])
    x0 = float(origin_pos[0]) + t0 * float(d_pos[0])
    y0 = float(origin_pos[1]) + t0 * float(d_pos[1])
    expected_dt_dc = (x0**2 + y0**2) / (2.0 * float(d_pos[2]))
    dt_dc = float(grad(hit_t)(xp.array([0.0]))[0])
    np.testing.assert_allclose(dt_dc, expected_dt_dc, atol=1e-12)

    # 4. dz == 0 (ray parallel to vertex plane intersecting curved bowl)
    sphere_conic = Conic(c=1.0, kappa=0.0)
    # At z = 0.5, r = sqrt(3)/2 ≈ 0.8660254
    origin_dz0 = xp.array([-1.5, 0.0, 0.5])
    d_dz0 = xp.array([1.0, 0.0, 0.0])
    hit_dz0 = sphere_conic.intersect(origin_dz0, d_dz0)
    assert bool(hit_dz0.valid)
    np.testing.assert_allclose(hit_dz0.x, -np.sqrt(3.0) / 2.0, atol=1e-13)
    np.testing.assert_allclose(hit_dz0.t, 1.5 - np.sqrt(3.0) / 2.0, atol=1e-13)

    # 5. Misses & backward hits report valid=False
    miss_hit = sphere_conic.intersect(xp.array([2.0, 0.0, -0.5]), xp.array([0.0, 0.0, 1.0]))
    assert not bool(miss_hit.valid)
    back_hit = sphere_conic.intersect(xp.array([0.0, 0.0, 0.5]), xp.array([0.0, 0.0, 1.0]))
    assert not bool(back_hit.valid)


def test_asphere_newton_intersection_and_gradients():
    asph = Asphere(c=0.3, kappa=-0.6, coeffs=(0.05, -0.01)).variable("c", "coeffs")
    ctx = _MockCompileContext()
    slots = asph.register_roots(ctx)
    prog = compile_graph(ctx.roots)

    origin = xp.array([0.2, -0.15, -0.8])
    direction = xp.array([0.1, 0.05, 1.0])
    direction = direction / xp.sqrt(xp.sum(direction**2))

    theta0 = xp.array([0.3, 0.05, -0.01])
    vals0 = prog.evaluate(theta0)
    hit = asph.with_values(slots, vals0).intersect(origin, direction)
    assert bool(hit.valid)
    z_hit = float(origin[2] + hit.t * direction[2])
    np.testing.assert_allclose(z_hit, float(asph.height(hit.x, hit.y)), atol=1e-13)

    def hit_t(theta):
        vals = prog.evaluate(theta)
        return asph.with_values(slots, vals).intersect(origin, direction).t

    g = np.asarray(grad(hit_t)(theta0))
    eps = 1e-6
    g_fd = np.zeros(3)
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        g_fd[i] = (float(hit_t(xp.array(np.asarray(theta0) + d))) - float(hit_t(xp.array(np.asarray(theta0) - d)))) / (2 * eps)
    np.testing.assert_allclose(g, g_fd, rtol=1e-6, atol=1e-8)


def test_custom_two_line_user_surface_defaults():
    @dataclass(eq=False, kw_only=True)
    class SaddleSurface(Surface):
        a: Node = 0.0

        def height(self, x, y):
            return 0.5 * self.a * (x**2 - y**2)

    surf = SaddleSurface(a=0.4).variable("a")
    assert surf.label is None
    assert not surf.is_planar
    assert not surf.is_paraxial_exact
    assert surf.symmetries == Symmetry.NONE

    # Default AD curvature & normal
    np.testing.assert_allclose(surf.curvature(), [[0.4, 0.0], [0.0, -0.4]], atol=1e-12)
    n = np.asarray(surf.normal(0.1, -0.2))
    hx, hy = 0.4 * 0.1, -0.4 * (-0.2)
    np.testing.assert_allclose(n, np.array([-hx, -hy, 1.0]) / np.sqrt(1 + hx**2 + hy**2), atol=1e-12)

    # Default Newton intersect + register_roots/with_values + gradient wrt `a`
    ctx = _MockCompileContext()
    slots = surf.register_roots(ctx)
    prog = compile_graph(ctx.roots)

    origin = xp.array([0.15, -0.1, -0.5])
    direction = xp.array([0.05, 0.02, 1.0])
    direction = direction / xp.sqrt(xp.sum(direction**2))

    def hit_t(theta):
        vals = prog.evaluate(theta)
        return surf.with_values(slots, vals).intersect(origin, direction).t

    theta0 = xp.array([0.4])
    surf_num = surf.with_values(slots, prog.evaluate(theta0))
    hit = surf_num.intersect(origin, direction)
    assert bool(hit.valid)
    np.testing.assert_allclose(
        float(origin[2] + hit.t * direction[2]),
        float(surf_num.height(hit.x, hit.y)),
        atol=1e-12,
    )

    da = float(grad(hit_t)(theta0)[0])
    eps = 1e-6
    da_fd = (float(hit_t(xp.array([0.4 + eps]))) - float(hit_t(xp.array([0.4 - eps])))) / (2 * eps)
    np.testing.assert_allclose(da, da_fd, rtol=1e-6, atol=1e-8)


# ------------------------------------
# 5. backend.custom_vjp
# ------------------------------------


def test_backend_custom_vjp_dot_test():
    assert current_backend() in ("autograd", "jax", "casadi")

    # Vector-input, vector-output custom VJP checked via adjoint dot-test <J v, w> == <v, J^T w>
    def mat_op(x, scale):
        return xp.stack([x[0] * scale + x[1] ** 2, xp.sin(x[0]) * x[1]])

    def mat_op_fwd(x, scale):
        return mat_op(x, scale), (x, scale)

    def mat_op_bwd(res, g):
        x, scale = res
        gx0 = g[0] * scale + g[1] * xp.cos(x[0]) * x[1]
        gx1 = g[0] * 2.0 * x[1] + g[1] * xp.sin(x[0])
        gscale = g[0] * x[0]
        return (xp.stack([gx0, gx1]), gscale)

    wrapped = custom_vjp(mat_op, mat_op_fwd, mat_op_bwd)

    x0 = xp.array([0.7, -1.2])
    s0 = 1.5
    np.testing.assert_allclose(wrapped(x0, s0), mat_op(x0, s0))

    w = xp.array([0.4, -0.9])
    gx, gs = grad(lambda x, s: xp.sum(w * wrapped(x, s)))(x0, s0), grad(lambda s, x: xp.sum(w * wrapped(x, s)))(s0, x0)

    # Compare <v, J^T w> against directional finite-difference <J v, w>
    vx = np.array([0.3, -0.5])
    vs = 0.2
    eps = 1e-6
    y_plus = np.asarray(wrapped(xp.array(np.asarray(x0) + eps * vx), s0 + eps * vs))
    y_minus = np.asarray(wrapped(xp.array(np.asarray(x0) - eps * vx), s0 - eps * vs))
    jv = (y_plus - y_minus) / (2 * eps)

    lhs = float(np.dot(jv, np.asarray(w)))
    rhs = float(np.dot(vx, np.asarray(gx)) + vs * float(gs))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-7, atol=1e-9)

    # Tuple output custom_vjp
    def pair_op(x):
        return (x * x, 3.0 * x)

    def pair_fwd(x):
        return pair_op(x), x

    def pair_bwd(res, g):
        return (2.0 * res * g[0] + 3.0 * g[1],)

    pair_wrapped = custom_vjp(pair_op, pair_fwd, pair_bwd)
    np.testing.assert_allclose(grad(lambda x: pair_wrapped(x)[0] + pair_wrapped(x)[1])(2.5), 8.0)


def test_optical_base_optional_tuple_and_atomic_setattr():
    @dataclass(eq=False, kw_only=True)
    class OptTupleObj(OpticalBase):
        weights: tuple[Node, ...] | None = None

    obj = OptTupleObj()
    assert obj.weights is None
    assert obj.parameters == ()
    obj.weights = (1.0, 2.0)
    assert len(obj.parameters) == 2

    # Atomic tuple assignment: invalid second item leaves first item untouched
    with pytest.raises(TypeError):
        obj.weights = (9.0, "bad")
    assert obj.values == (1.0, 2.0)

    obj.weights = None
    assert obj.weights is None
    assert obj.parameters == ()
    obj.variable()

    # Non-optional tuple still rejects None
    asph = Asphere(c=0.1, coeffs=(1.0,))
    with pytest.raises(TypeError):
        asph.coeffs = None


def test_frame_extract_euler_gimbal_no_nan_grad():
    f_fold = Frame(yaw=np.pi / 2).variable("yaw")
    f_delta = Frame(z=0.1)

    ctx = _MockCompileContext()
    s_fold = f_fold.register_roots(ctx)
    s_delta = f_delta.register_roots(ctx)
    prog = compile_graph(ctx.roots)

    def composed_yaw(theta):
        vals = prog.evaluate(theta)
        c = f_fold.with_values(s_fold, vals).compose(f_delta.with_values(s_delta, vals))
        return c.yaw + c.pitch + c.roll

    g = np.asarray(grad(composed_yaw)(xp.array([np.pi / 2])))
    assert np.all(np.isfinite(g))


def test_optical_state_tuple_node_field():
    from diffractix.states import OpticalState

    @dataclass(eq=False, kw_only=True)
    class TupleState(OpticalState):
        coeffs: tuple[Node, ...] = ()

    st = TupleState(n=1.0, coeffs=(0.2, 0.4)).variable("coeffs")
    assert "coeffs=(0.2, 0.4)" in st._describe_fields()
    st_num = st.numeric()
    assert st_num.coeffs == (0.2, 0.4)

    ctx = _MockCompileContext()
    slots = st.register_roots(ctx)
    prog = compile_graph(ctx.roots)
    vals = prog.evaluate(xp.array([0.5, 0.7]))
    st_eval = st.with_values(slots, vals)
    np.testing.assert_allclose(st_eval.coeffs, (0.5, 0.7))
