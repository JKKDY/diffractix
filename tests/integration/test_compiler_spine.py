"""End-to-end tests for Part 1C: Compiler Spine, System, Simulation, and Solver integration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import xp
from diffractix.compiler import (
    AtomicNode,
    CompileContext,
    CompositeMaskNode,
    EnterNode,
    FlatStackNode,
    IRSegment,
    collapse_flat_stacks,
    fuse_masks,
)
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import FieldMask, Paraxial2x2, Paraxial4x4
from diffractix.geometry import Frame, Surface
from diffractix.graph import Node, Parameter
from diffractix.simulation import CompiledStage
from diffractix.states import Diagnostics, Family, OpticalState


# ---------------------------------------------------------------------------
# Third-party custom Surface, Operator, Element, State, and Family (0 core edits)
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class _CustomBumpSurface(Surface):
    """Third-party quadratic surface with tunable curvature parameter ``k``."""

    k: Node = 0.0

    def height(self, x, y):
        return 0.5 * self.k * (x * x + y * y)


@dataclass(eq=False, kw_only=True)
class _CustomKickElement(dx.OpticalElement):
    """Third-party element applying a position-proportional kick via a custom Surface."""

    surface: _CustomBumpSurface
    gain: Node = 1.0

    def paraxial_4x4(self, n, wavelength):
        curv = self.surface.curvature()
        c = -self.gain * curv[0, 0]
        mat = xp.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [c, 0.0, 1.0, 0.0],
            [0.0, c, 0.0, 1.0],
        ])
        return mat, xp.zeros(4)


@runtime_checkable
class _ToyRayLike(Protocol):
    def toy_ray(self) -> tuple[Any, Any]:
        ...


@dataclass(eq=False, kw_only=True)
class _CustomStateA(OpticalState):
    """Third-party geometric state tracked by ``_CustomFamilyA``."""

    x: Node = 0.0
    theta: Node = 0.0

    def toy_ray(self) -> tuple[Any, Any]:
        return (self.x, self.theta)


@dataclass(eq=False, kw_only=True)
class _CustomStateB(OpticalState):
    """Higher-fidelity third-party state tracked by ``_CustomFamilyB``."""

    x: Node = 0.0
    theta: Node = 0.0
    attenuation: Node = 1.0
    stack_count: int = 0


class _CustomFamilyB(Family):
    """Fallback family that handles Paraxial4x4, FieldMask, and FlatStackNode."""

    name = "custom_b"
    produces: ClassVar[type[OpticalState]] = _CustomStateB
    fallback: Family | None = None

    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        return issubclass(state_cls, _CustomStateB) or issubclass(state_cls, _ToyRayLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        return isinstance(element, (Paraxial4x4, FieldMask)) or element.interface_branch in ("t", "r")

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        nodes = collapse_flat_stacks(segment.nodes)
        nodes = fuse_masks(nodes)
        enter = EnterNode(
            source_family=segment.source_family,
            target_family=self,
            label="enter_custom_b",
        )
        return IRSegment(
            family=self,
            nodes=(enter, *nodes),
            source_family=segment.source_family,
        )

    def lower(self, node: Any, slots: Any, ctx: Any) -> CompiledStage:
        if isinstance(node, EnterNode):
            def enter_exec(state: OpticalState, values):
                if isinstance(state, _CustomStateB):
                    return state, Diagnostics(method="custom_b.enter", valid=True)
                x, theta = state.toy_ray()  # type: ignore[attr-defined]
                return (
                    _CustomStateB.numerical_type()(
                        x=x,
                        theta=theta,
                        attenuation=1.0,
                        stack_count=0,
                        n=state.n,
                        frame=state.frame,
                        label=state.label,
                    ),
                    Diagnostics(method="custom_b.handoff", valid=True),
                )

            return CompiledStage(execute=enter_exec, label=node.label)

        if isinstance(node, FlatStackNode):
            def stack_exec(state: OpticalState, values):
                total_d = sum((values[d_slot] for _, d_slot in slots["layers"]), 0.0)
                n_out = values[slots["n_out"]]
                next_state = replace(
                    state,
                    x=state.x + total_d * state.theta,  # type: ignore[attr-defined]
                    n=n_out,
                    stack_count=state.stack_count + 1,  # type: ignore[attr-defined]
                )
                return next_state, Diagnostics(
                    method="custom_b.flat_stack",
                    metrics={"layers": len(slots["layers"])},
                )

            return CompiledStage(execute=stack_exec, label=node.label)

        if isinstance(node, CompositeMaskNode):
            elements = node.elements

            def comp_mask_exec(state: OpticalState, values):
                # Apply in order m1 then m2 -> cumulative scalar/2x2 attenuation
                att = state.attenuation  # type: ignore[attr-defined]
                for el, el_slots in zip(elements, slots["elements"], strict=True):
                    el_num = el.with_values(el_slots, values)
                    m = el_num.mask(state.x, 0.0, 1e-6)  # type: ignore[attr-defined]
                    att = att * xp.real(m)
                return replace(state, attenuation=att), Diagnostics(method="custom_b.composite_mask")

            return CompiledStage(execute=comp_mask_exec, label=node.label)

        assert isinstance(node, AtomicNode)
        el = node.element
        el_slots = slots["element"]
        n_out_slot = slots["n_out"]

        if isinstance(el, Paraxial4x4):
            def abcd_exec(state: OpticalState, values):
                n_val = values[n_out_slot]
                el_num = el.with_values(el_slots, values)
                mat, offset = el_num.paraxial_4x4(n_val, 1e-6)
                x_new = mat[0, 0] * state.x + mat[0, 2] * state.theta + offset[0]  # type: ignore[attr-defined]
                t_new = mat[2, 0] * state.x + mat[2, 2] * state.theta + offset[2]  # type: ignore[attr-defined]
                return (
                    replace(state, x=x_new, theta=t_new, n=n_val),
                    Diagnostics(method="custom_b.abcd", valid=True),
                )

            return CompiledStage(execute=abcd_exec, label=node.label)

        if isinstance(el, FieldMask):
            def mask_exec(state: OpticalState, values):
                el_num = el.with_values(el_slots, values)
                m = el_num.mask(state.x, 0.0, 1e-6)
                att = state.attenuation * xp.real(m)  # type: ignore[attr-defined]
                return (
                    replace(state, attenuation=att),
                    Diagnostics(method="custom_b.mask", valid=True),
                )

            return CompiledStage(execute=mask_exec, label=node.label)

        raise NotImplementedError(f"Unsupported element {type(el).__name__}")


_CUSTOM_FAMILY_B = _CustomFamilyB()


class _CustomFamilyA(Family):
    """Lightweight family that only handles ``Paraxial4x4`` and escalates to ``_CustomFamilyB``."""

    name = "custom_a"
    produces: ClassVar[type[OpticalState]] = _CustomStateA
    fallback: Family | None = _CUSTOM_FAMILY_B

    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        return issubclass(state_cls, _ToyRayLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        return isinstance(element, Paraxial4x4)

    def lower(self, node: Any, slots: Any, ctx: Any) -> CompiledStage:
        assert isinstance(node, AtomicNode)
        el = node.element
        el_slots = slots["element"]
        n_out_slot = slots["n_out"]

        def exec_stage(state: OpticalState, values):
            n_val = values[n_out_slot]
            el_num = el.with_values(el_slots, values)
            mat, offset = el_num.paraxial_4x4(n_val, 1e-6)  # type: ignore[attr-defined]
            x_new = mat[0, 0] * state.x + mat[0, 2] * state.theta + offset[0]  # type: ignore[attr-defined]
            t_new = mat[2, 0] * state.x + mat[2, 2] * state.theta + offset[2]  # type: ignore[attr-defined]
            return (
                replace(state, x=x_new, theta=t_new, n=n_val),
                Diagnostics(method="custom_a.abcd", valid=True, metrics={"n_out": n_val}),
            )

        return CompiledStage(execute=exec_stage, label=node.label)


_CUSTOM_FAMILY_A = _CustomFamilyA()
_CustomStateA.native_family = _CUSTOM_FAMILY_A
_CustomStateB.native_family = _CUSTOM_FAMILY_B


# ---------------------------------------------------------------------------
# 1. Third-party CustomFamily + CustomState + CustomOperator + CustomSurface + Solver
# ---------------------------------------------------------------------------


def test_third_party_family_compile_run_and_solve():
    surf = _CustomBumpSurface(k=2.0).variable(k=(0.5, 20.0))

    kick = _CustomKickElement(surface=surf, gain=1.0, label="Kick")
    space = dx.Space(d=0.1, label="Drift")
    src = _CustomStateA(x=1e-3, theta=0.0)

    system = dx.System(kick, space, source=src)
    sim = system.build()

    # Run and inspect before / after / frame / diagnostics
    res = sim.run()
    assert res.source.x == pytest.approx(1e-3)
    assert res[kick].before.x == pytest.approx(1e-3)
    assert res[kick].after.theta == pytest.approx(-2.0 * 1e-3)
    assert res[kick].diagnostics is not None
    assert res[kick].diagnostics.method == "custom_a.abcd"
    assert res[kick].diagnostics.valid is True
    np.testing.assert_allclose(res[kick].frame.position(), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(res[space].frame_out.position(), [0.0, 0.0, 0.1])

    # Optimize k so that the ray crosses x = 0 after d = 0.1 m -> k = 1 / 0.1 = 10.0
    solver = dx.Solver(sim).target(value=sim.symbolic.final.x, target=0.0, scale=1e-3)
    solution = solver.solve(optimizer="scipy")
    assert solution.success
    np.testing.assert_allclose(float(solution.value(surf.k)), 10.0, rtol=1e-5)
    np.testing.assert_allclose(float(solution.simulation.run().final.x), 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. Escalation (escalate=False vs escalate=True + compile-time produces/accepts_type)
# ---------------------------------------------------------------------------


def test_escalation_explicit_and_compile_time_handoff_check():
    lens = dx.ThinLens(f=0.1, label="L1")
    ap = dx.Aperture(radius=5e-3, label="Stop")
    drift = dx.Space(d=0.1, label="D1")
    src = _CustomStateA(x=1e-3, theta=0.0)

    system = dx.System(lens, ap, drift, source=src)

    # escalate=False must fail naming the unsupported element and active family
    with pytest.raises(dx.SystemValidationError) as exc_info:
        system.build(escalate=False)
    msg = str(exc_info.value)
    assert "Stop" in msg
    assert "custom_a" in msg

    # escalate=True escalates from _CustomFamilyA -> _CustomFamilyB cleanly
    sim = system.build(escalate=True)
    res = sim.run()
    assert isinstance(res[lens].after, _CustomStateA)
    assert isinstance(res[ap].before, _CustomStateB)
    assert isinstance(res.final, _CustomStateB)
    assert float(res[ap].after.attenuation) == pytest.approx(1.0)
    np.testing.assert_allclose(float(res.final.x), 0.0, atol=1e-12)

    # Incompatible fallback (produces -> accepts_type fails at compile time!)
    @dataclass(eq=False, kw_only=True)
    class _UnrelatedState(OpticalState):
        val: Node = 0.0

    class _StrictIncompatibleFallback(Family):
        name = "strict_incompatible"
        produces: ClassVar[type[OpticalState]] = _UnrelatedState
        fallback: Family | None = None

        def accepts_type(self, state_cls: type[OpticalState]) -> bool:
            return issubclass(state_cls, _UnrelatedState)

        def supports(self, element: OpticalElement, ctx: Any) -> bool:
            return True

        def lower(self, node: Any, slots: Any, ctx: Any) -> CompiledStage:
            raise AssertionError("Should never reach lower()")

    class _BadEscalationSourceFamily(_CustomFamilyA):
        name = "bad_source"
        fallback = _StrictIncompatibleFallback()

    with pytest.raises(dx.SystemValidationError) as bad_exc:
        system.build(model=_BadEscalationSourceFamily(), escalate=True)
    assert "does not accept" in str(bad_exc.value)


# ---------------------------------------------------------------------------
# 3. Record modes, clear KeyError, Coating flat-stack collapse, mask fusion
# ---------------------------------------------------------------------------


def test_record_modes_keyerror_and_coating_flat_stack_collapse():
    lens = dx.ThinLens(f=0.1, label="L1")
    probe = dx.Plane(label="P1")
    drift = dx.Space(d=0.05, label="S1")
    src = _CustomStateA(x=2e-3, theta=0.0)

    system = dx.System(lens, drift, probe, dx.Space(d=0.05, label="S2"), source=src)

    # record="probes": only Plane is recorded; indexing lens gives helpful KeyError
    sim_probes = system.build(record="probes")
    res_probes = sim_probes.run()
    assert len(res_probes.stages) == 1
    assert res_probes[probe].after.x == pytest.approx(1e-3)
    with pytest.raises(KeyError) as err:
        _ = res_probes[lens]
    assert "record='all'" in str(err.value)

    # record="final": no intermediate probes recorded; final still works
    sim_final = system.build(record="final")
    res_final = sim_final.run()
    assert len(res_final.stages) == 0
    assert float(res_final.final.x) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(KeyError) as err_final:
        _ = res_final[probe]
    assert "record='all'" in str(err_final.value)

    # record=[lens]: only lens is recorded
    sim_explicit = system.build(record=[lens])
    res_explicit = sim_explicit.run()
    assert len(res_explicit.stages) == 1
    assert res_explicit[lens].after.theta == pytest.approx(-2e-2)
    with pytest.raises(KeyError):
        _ = res_explicit[probe]

    # Coating(record_internals=False) collapses into FlatStackNode even under record="all"!
    coating = dx.Coating(
        layers=[(1.38, 100e-9), (2.35, 60e-9)],
        ambient_n=1.0,
        substrate_n=1.5,
        label="AR",
    )
    coat_sys = dx.System(coating, source=_CustomStateB(x=0.0, theta=0.01, n=1.0))
    coat_sim = coat_sys.build(model=_CUSTOM_FAMILY_B, record="all")
    coat_res = coat_sim.run()
    # Coating internals were not recorded, so FlatStackNode collapsed them into 1 stack stage!
    assert coat_res.final.stack_count == 1
    assert float(coat_res.final.n) == pytest.approx(1.5)
    assert float(coat_res.final.x) == pytest.approx((100e-9 + 60e-9) * 0.01)
    with pytest.raises(KeyError) as coat_err:
        _ = coat_res[coating.layer_0]
    assert "record=" in str(coat_err.value)


def test_fuse_masks_preserves_non_commutative_order():
    f1 = Frame.identity()
    n_node = dx.graph.Literal(1.0)
    p1 = dx.Polarizer(angle=0.0, label="Pol0")
    p2 = dx.Polarizer(angle=np.pi / 4, label="Pol45")
    n1 = AtomicNode(element=p1, frame_in=f1, frame_out=f1, n_in=n_node, n_out=n_node, label="Pol0")
    n2 = AtomicNode(element=p2, frame_in=f1, frame_out=f1, n_in=n_node, n_out=n_node, label="Pol45")

    fused = fuse_masks((n1, n2))
    assert len(fused) == 1
    assert isinstance(fused[0], CompositeMaskNode)
    # Order preserved: (m1, m2) so m2 @ m1 applies m1 first, then m2
    assert fused[0].elements == (p1, p2)


# ---------------------------------------------------------------------------
# 4. 2D/3D Frame placement, Mirror reflection, media tracking, variable z optimization
# ---------------------------------------------------------------------------


def test_frame_placements_mirror_reflection_and_mutual_exclusion():
    lens1 = dx.ThinLens(f=0.2, label="L1")
    mirror = dx.Mirror(label="M1")
    lens2 = dx.ThinLens(f=0.2, label="L2")
    det = dx.Plane(label="Det")

    # Mutual exclusion checks
    s_bad = dx.System(source=_CustomStateA())
    with pytest.raises(ValueError):
        s_bad.add(lens1, z=0.1, d=0.05)
    with pytest.raises(ValueError):
        s_bad.add(lens1, frame=Frame.along_z(0.1), z=0.1)
    with pytest.raises(ValueError):
        s_bad.add(lens1, frame=Frame.along_z(0.1), angle=0.1)

    # 1D z=, 2D x=/z=/angle=, Mirror 45 deg reflection + relative d=, explicit 3D Frame
    system = dx.System(source=_CustomStateA(x=1e-3, theta=0.0))
    system.add(lens1, z=0.05)
    system.add(mirror, x=0.0, z=0.12, angle=np.pi / 4)
    system.add(lens2, d=0.08)
    system.add(det, frame=Frame(x=-0.10, y=0.02, z=0.12, yaw=-np.pi / 2))

    sim = system.build()
    res = sim.run()

    np.testing.assert_allclose(res[lens1].frame.position(), [0.0, 0.0, 0.05], atol=1e-14)
    np.testing.assert_allclose(res[mirror].frame.position(), [0.0, 0.0, 0.12], atol=1e-14)
    # 45 deg mirror reflects +z into -x, so d=0.08 lands at (-0.08, 0, 0.12)
    np.testing.assert_allclose(res[lens2].frame.position(), [-0.08, 0.0, 0.12], atol=1e-14)
    np.testing.assert_allclose(res[det].frame.position(), [-0.10, 0.02, 0.12], atol=1e-14)


def test_refractive_index_mismatch_and_variable_position_optimization():
    # Fixed refractive index mismatch raises SystemValidationError
    bad_sys = dx.System(
        dx.Interface(n1=1.5, n2=1.0, label="BadIface"),
        source=_CustomStateA(n=1.0),
    )
    with pytest.raises(dx.SystemValidationError) as exc_info:
        bad_sys.build()
    assert "Refractive index mismatch" in str(exc_info.value)

    # Variable position optimization via Solver:
    # Ray starts at x=1 mm, theta=0; ThinLens(f=0.1) at z=0.05; detector Plane at variable z_det.
    # Focal plane is at z_det = 0.05 + 0.1 = 0.15 m.
    z_det = Parameter(0.10, name="z_det").variable(bounds=(0.06, 0.30))
    lens = dx.ThinLens(f=0.1, label="Lens")
    det = dx.Plane(label="Det")

    system = dx.System(source=_CustomStateA(x=1e-3, theta=0.0))
    system.add(lens, z=0.05)
    system.add(det, z=z_det)

    sim = system.build()
    solver = dx.Solver(sim).target(value=sim.symbolic[det].after.x, target=0.0, scale=1e-3)
    sol = solver.solve(optimizer="scipy")
    assert sol.success
    np.testing.assert_allclose(float(sol.value(z_det)), 0.15, rtol=1e-5)
    np.testing.assert_allclose(float(sol.simulation.run()[det].frame.z), 0.15, rtol=1e-5)


def test_mirror_reflect_abcd_focusing_sign_and_filter_zero_grad():
    from diffractix.backend import grad

    # Mirror(R=0.5) is concave focusing: C = -2 / R = -4.0
    m = dx.Mirror(R=0.5)
    assert m.reflects_axis is True
    assert m.is_probe is False
    assert dx.Plane().is_probe is True

    ctx = CompileContext()
    slots = m.register_roots(ctx)
    prog = dx.graph.compile_graph(ctx.roots)
    vals = prog.evaluate(xp.array([]))
    mat, _ = m.with_values(slots, vals).paraxial_4x4(1.0, 1e-6)
    np.testing.assert_allclose(np.asarray(mat)[2, 0], -4.0, atol=1e-14)

    # Filter safe sqrt gradient at tau == 0
    tau = Parameter(0.0, name="tau").variable()
    filt = dx.Filter(transmission=tau, phase=0.0)
    fctx = CompileContext()
    fslots = filt.register_roots(fctx)
    fprog = dx.graph.compile_graph(fctx.roots)

    def mask_real(theta):
        fvals = fprog.evaluate(theta)
        return xp.real(filt.with_values(fslots, fvals).mask(0.0, 0.0, 1e-6))

    g = np.asarray(grad(mask_real)(xp.array([0.0])))
    assert np.all(np.isfinite(g))


def test_compiler_fixes_fallback_gap_rounding_folded_pose_and_fusion():
    from diffractix.compiler import fuse_spaces_and_identities

    # 1. Folded mirror: omitted z/angle inherited from current_frame; tiny -2e-16 gap treated as 0
    mirror = dx.Mirror(label="M")
    det = dx.Plane(label="Det")
    sys_fold = dx.System(source=_CustomStateA(x=1e-3, theta=0.0))
    sys_fold.add(mirror, z=0.10, angle=np.pi / 4)
    # After 45 deg mirror at (0, 0, 0.10), axis points along -x. Placing at x=-0.05 omits z and angle.
    sys_fold.add(det, x=-0.05)
    sim_fold = sys_fold.build()
    res_fold = sim_fold.run()
    np.testing.assert_allclose(res_fold[det].frame.position(), [-0.05, 0.0, 0.10], atol=1e-14)
    np.testing.assert_allclose(float(res_fold[det].frame.yaw), -np.pi / 2, atol=1e-14)

    # Rounding dust -2e-16 behind preceding element does not insert negative AutoSpace
    sys_dust = dx.System(source=_CustomStateA(x=1e-3, theta=0.0))
    sys_dust.add(dx.ThinLens(f=0.1, label="L1"), z=0.1)
    sys_dust.add(dx.Plane(label="P1"), z=0.1 - 2e-16)
    sim_dust = sys_dust.build()
    assert [ed.type_name for ed in sim_dust.element_data] == ["Space", "ThinLens", "Plane"]

    # 2. fuse_spaces_and_identities handles InputNode(None) on Space(d=0.1).n
    f0 = Frame.identity()
    f1 = Frame.along_z(0.1)
    f2 = Frame.along_z(0.2)
    n1 = dx.graph.Literal(1.0)
    sp1 = dx.Space(d=0.1)
    sp2 = dx.Space(d=0.1, n=1.0)
    fused = fuse_spaces_and_identities((
        AtomicNode(element=sp1, frame_in=f0, frame_out=f1, n_in=n1, n_out=n1, label="S1"),
        AtomicNode(element=sp2, frame_in=f1, frame_out=f2, n_in=n1, n_out=n1, label="S2"),
    ))
    assert len(fused) == 1
    assert fused[0].element.medium_in is not None

    # 3. collapse_flat_stacks requires _same_frame (not just _same_orientation)
    f_shifted = Frame(x=0.05, z=0.1)
    n15 = dx.graph.Literal(1.5)
    r1 = AtomicNode(element=dx.Interface(n1=1.0, n2=1.5), frame_in=f0, frame_out=f0, n_in=n1, n_out=n15)
    p_shift = AtomicNode(element=dx.Space(d=0.1, n=1.5), frame_in=f_shifted, frame_out=Frame(x=0.05, z=0.2), n_in=n15, n_out=n15)
    r2 = AtomicNode(element=dx.Interface(n1=1.5, n2=1.0), frame_in=Frame(x=0.05, z=0.2), frame_out=Frame(x=0.05, z=0.2), n_in=n15, n_out=n1)
    collapsed = collapse_flat_stacks((r1, p_shift, r2))
    assert len(collapsed) == 3

    # 4. partition_by_family skipped fallback checks current_family.produces -> final candidate
    @dataclass(eq=False, kw_only=True)
    class _MidState(OpticalState):
        v: Node = 0.0

    class _FinalFamily(Family):
        name = "final_ok"
        produces: ClassVar[type[OpticalState]] = _CustomStateA

        def accepts_type(self, state_cls: type[OpticalState]) -> bool:
            return issubclass(state_cls, _ToyRayLike)

        def supports(self, element: OpticalElement, ctx: Any) -> bool:
            return True

        def lower(self, node: Any, slots: Any, ctx: Any) -> CompiledStage:
            return CompiledStage(execute=lambda s, v: (s, Diagnostics()), label=node.label)

    class _SkippedMidFamily(Family):
        name = "mid_skip"
        produces: ClassVar[type[OpticalState]] = _MidState
        fallback: Family | None = _FinalFamily()

        def accepts_type(self, state_cls: type[OpticalState]) -> bool:
            return issubclass(state_cls, _ToyRayLike)

        def supports(self, element: OpticalElement, ctx: Any) -> bool:
            return False

        def lower(self, node: Any, slots: Any, ctx: Any) -> CompiledStage:
            raise AssertionError("Should be skipped")

    class _StartFamily(_CustomFamilyA):
        name = "start_a"
        fallback = _SkippedMidFamily()

    ap = dx.Aperture(radius=5e-3, label="Ap")
    sys_esc = dx.System(dx.ThinLens(f=0.1, label="L"), ap, source=_CustomStateA())
    sim_esc = sys_esc.build(model=_StartFamily(), escalate=True)
    assert sim_esc is not None


def test_paraxial_2x2_and_single_class_custom_element():
    """Built-in isotropic elements expose consistent paraxial_2x2 / paraxial_4x4, and 1-class custom elements work directly."""
    wl = 532e-9
    elements = [
        dx.Space(d=0.05),
        dx.ThinLens(f=0.1),
        dx.Interface(n1=1.0, n2=1.5, R=0.08),
        dx.Mirror(R=0.2),
        dx.GRIN(d=0.02, g=3.0, n=1.5),
        dx.GaussianAperture(a=2e-3),
    ]
    for el in elements:
        assert isinstance(el, Paraxial2x2)
        assert isinstance(el, Paraxial4x4)
        el_num = el.numeric()
        A, B, C, D = el_num.paraxial_2x2(1.0, wl)
        M, _ = el_num.paraxial_4x4(1.0, wl)
        M_np = np.asarray(M)
        np.testing.assert_allclose(M_np[0, 0], complex(A), atol=1e-14)
        np.testing.assert_allclose(M_np[0, 2], complex(B), atol=1e-14)
        np.testing.assert_allclose(M_np[2, 0], complex(C), atol=1e-14)
        np.testing.assert_allclose(M_np[2, 2], complex(D), atol=1e-14)

    # Single-class custom FieldMask element (no Operator wrapper, no register_roots)
    @dataclass(eq=False, kw_only=True)
    class _PhaseAxicon(OpticalElement):
        alpha: Node = 0.01

        @property
        def band_limited(self) -> bool:
            return True

        def mask(self, x, y, wavelength):
            k = 2.0 * np.pi / wavelength
            r = xp.sqrt(x * x + y * y + 1e-24)
            return xp.exp(-1j * k * self.alpha * r)

    ax = _PhaseAxicon(alpha=0.005, label="Axicon")
    assert isinstance(ax, FieldMask)
    assert not isinstance(ax, Paraxial4x4)
    src = dx.Field(dx.GaussianBeam.from_waist(w0=1e-3, wavelength=wl), width=6e-3, samples=32)
    sim = dx.System(ax, dx.Space(d=0.02), source=src).build()
    res = sim.run()
    assert float(res.final.power) > 0.0


def test_mirror_follows_the_yaw_of_the_light_when_it_changes_after_the_build():
    def build(yaw):
        angle = Parameter(yaw, name="yaw").variable()
        system = dx.System(source=dx.GaussianBeam.from_waist(w0=1e-3, wavelength=1e-6, n=1.0))
        system.add(dx.Plane(), frame=Frame(z=0.1, yaw=angle))
        # Only a value says how far this one is, so the light comes to it in a frame that is made from another frame.
        system.add(dx.Mirror(), frame=Frame(x=0.01 * np.sin(angle), z=0.2, yaw=np.pi / 4))
        end = dx.Plane()
        system.add(end, d=0.1)
        sim = system.build()
        return sim, end, [d.parameter_index for d in sim.parameter_data if d.parameter_id == id(angle)]

    sim, end, (at,) = build(0.0)
    values = np.array(sim.initial_values.values, dtype=float)
    values[at] = 0.02
    other, other_end, _ = build(0.02)
    got, want = sim.run(values)[end].before.frame, other.run()[other_end].before.frame
    np.testing.assert_allclose(np.asarray(got.rotation_matrix()), np.asarray(want.rotation_matrix()), atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.position()), np.asarray(want.position()), atol=1e-12)
    # A tilted plane does not turn the light: it meets the mirror along z.
    np.testing.assert_allclose(float(got.yaw), -np.pi / 2, atol=1e-12)
