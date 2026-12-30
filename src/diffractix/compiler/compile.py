"""Core family-agnostic compiler pipeline: flatten -> IR -> fuse -> partition -> optimize -> lower."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any, Literal as TypingLiteral

import numpy as np

from diffractix.compiler.context import CompileContext
from diffractix.compiler.flatten import ResolvedSystem, flatten_and_resolve
from diffractix.compiler.fuse import fuse_spaces_and_identities
from diffractix.compiler.ir import (
    AtomicNode,
    CompositeMaskNode,
    EnterNode,
    FlatStackNode,
    IRNode,
    IRSegment,
)
from diffractix.graph import InputNode, Parameter, compile_graph, walk_ast
from diffractix.simulation.info import CompiledStage, SimulationInput
from diffractix.simulation.result import SimulationResultTracer
from diffractix.simulation.simulation import Simulation
from diffractix.states.family import Family
from diffractix.system.errors import SystemValidationError
from diffractix.system.info import ParameterData


def build_atomic_ir(resolved: ResolvedSystem) -> tuple[AtomicNode, ...]:
    """Emit atomic IR nodes directly from ``resolved.leaves``."""
    return tuple(
        AtomicNode(
            element=leaf.element,
            frame_in=leaf.frame_in,
            frame_out=leaf.frame_out,
            n_in=leaf.n_in,
            n_out=leaf.n_out,
            probe_index=leaf.probe_index,
            record_before=(leaf.probe_index is not None),
            record_after=(leaf.probe_index is not None),
            label=leaf.element.label or type(leaf.element).__name__,
            path=leaf.path,
        )
        for leaf in resolved.leaves
    )


def partition_by_family(
    nodes: tuple[IRNode, ...],
    resolved: ResolvedSystem,
    ctx: CompileContext,
    *,
    model: Family | None = None,
    escalate: bool = False,
) -> tuple[IRSegment, ...]:
    """Partition atomic IR nodes into contiguous per-family segments."""
    source_cls = type(resolved.source)
    family = model if model is not None else getattr(source_cls, "native_family", None)
    if family is None:
        raise SystemValidationError([
            f"Source {source_cls.__name__} defines no native_family and no explicit model= was provided."
        ])
    if not isinstance(family, Family):
        raise TypeError(f"model must be a Family instance or None, got {type(family).__name__}.")
    if not family.accepts_type(source_cls):
        raise SystemValidationError([
            f"Family '{family.name}' does not accept source type {source_cls.__name__}."
        ])

    segments: list[IRSegment] = []
    current_family: Family = family
    current_source_family: Family | None = None
    current_nodes: list[IRNode] = []

    for node in nodes:
        if not isinstance(node, AtomicNode):
            current_nodes.append(node)
            continue

        if current_family.supports(node.element, ctx):
            current_nodes.append(node)
            continue

        el_desc = f"{type(node.element).__name__} '{node.label}'"

        if not escalate:
            raise SystemValidationError([
                f"Element {el_desc} is not supported by "
                f"family '{current_family.name}'. Pass escalate=True or an explicit model= to System.build()."
            ])

        # Follow fallback chain, verifying produces -> accepts_type at compile time
        prev_family = current_family
        candidate = prev_family.fallback
        visited: set[int] = {id(prev_family)}

        while candidate is not None:
            if id(candidate) in visited:
                raise SystemValidationError([
                    f"Cyclic family fallback chain detected starting from '{current_family.name}'."
                ])
            visited.add(id(candidate))

            handoff_cls = current_family.produces if current_nodes else source_cls
            if not candidate.accepts_type(handoff_cls):
                raise SystemValidationError([
                    f"Cannot escalate from family '{current_family.name}' (produces "
                    f"{handoff_cls.__name__}) to fallback family '{candidate.name}' "
                    f"at {el_desc}: '{candidate.name}' does not accept {handoff_cls.__name__}."
                ])

            if candidate.supports(node.element, ctx):
                break

            prev_family = candidate
            candidate = prev_family.fallback

        if candidate is None:
            raise SystemValidationError([
                f"Element {el_desc} is not supported by "
                f"family '{current_family.name}' or any family in its fallback chain."
            ])

        if current_nodes:
            segments.append(
                IRSegment(
                    family=current_family,
                    nodes=tuple(current_nodes),
                    source_family=current_source_family,
                )
            )
            current_source_family = current_family
        else:
            current_source_family = None

        current_family = candidate
        current_nodes = [node]

    segments.append(
        IRSegment(
            family=current_family,
            nodes=tuple(current_nodes),
            source_family=current_source_family,
        )
    )
    return tuple(segments)


def _register_ir_node_roots(node: IRNode, ctx: CompileContext) -> Any:
    if isinstance(node, AtomicNode):
        return {
            "element": node.element.register_roots(ctx),
            "frame_in": node.frame_in.register_roots(ctx),
            "frame_out": node.frame_out.register_roots(ctx),
            "n_in": ctx.add_root(node.n_in),
            "n_out": ctx.add_root(node.n_out),
        }
    if isinstance(node, EnterNode):
        return {
            "frame": None if node.frame is None else node.frame.register_roots(ctx),
            "n": None if node.n is None else ctx.add_root(node.n),
        }
    if isinstance(node, FlatStackNode):
        return {
            "n_in": ctx.add_root(node.n_in),
            "n_out": ctx.add_root(node.n_out),
            "layers": tuple((ctx.add_root(n_l), ctx.add_root(d_l)) for n_l, d_l in node.layers),
            "frame_in": node.frame_in.register_roots(ctx),
            "frame_out": node.frame_out.register_roots(ctx),
        }
    if isinstance(node, CompositeMaskNode):
        return {
            "elements": tuple(el.register_roots(ctx) for el in node.elements),
            "frame": node.frame.register_roots(ctx),
            "n": ctx.add_root(node.n),
        }
    register_fn = getattr(node, "register_roots", None)
    if callable(register_fn):
        return register_fn(ctx)
    return None


def register_all_roots(
    segments: tuple[tuple[Family, IRSegment], ...],
    resolved: ResolvedSystem,
    ctx: CompileContext,
) -> dict[str, Any]:
    """Register all State, Frame, Surface, Operator, and Element roots on ``ctx`` before ``compile_graph``."""
    source_slots = resolved.source.register_roots(ctx)

    segment_slots: list[tuple[Any, ...]] = []
    for _, segment in segments:
        node_slots = tuple(_register_ir_node_roots(node, ctx) for node in segment.nodes)
        segment_slots.append(node_slots)

    probe_frames = tuple(
        (
            leaf.frame_in,
            leaf.frame_in.register_roots(ctx),
            leaf.frame_out,
            leaf.frame_out.register_roots(ctx),
            leaf.element_data,
        )
        for leaf in resolved.probe_leaves
    )

    compiled_element_data = []
    for leaf in resolved.leaves:
        param_indices: list[int] = []
        for name in leaf.element_data.parameter_names:
            attr = getattr(leaf.element, name)
            if isinstance(attr, tuple):
                param_indices.extend(
                    ctx.add_root(item)
                    for item in attr
                    if isinstance(item, InputNode) and item.node is not None
                )
            elif isinstance(attr, InputNode) and attr.node is not None:
                param_indices.append(ctx.add_root(attr))
        compiled_element_data.append(
            replace(leaf.element_data, parameter_indices=tuple(param_indices))
        )

    # Ensure variable parameters appearing only in continuity constraints enter theta
    known_params = {
        id(node)
        for node in walk_ast(ctx.roots, ctx.bindings)
        if isinstance(node, Parameter) and node.is_variable
    }
    continuity_roots = (req.quantity for req in resolved.continuity_constraints)
    for node in walk_ast(continuity_roots, ctx.bindings):
        if isinstance(node, Parameter) and node.is_variable and id(node) not in known_params:
            known_params.add(id(node))
            ctx.add_root(node)

    return {
        "source": source_slots,
        "segments": tuple(segment_slots),
        "probe_frames": probe_frames,
        "element_data": tuple(compiled_element_data),
    }


def lower_to_simulation(
    segments: tuple[tuple[Family, IRSegment], ...],
    slots: dict[str, Any],
    optics_program: Any,
    resolved: ResolvedSystem,
    ctx: CompileContext,
) -> Simulation:
    """Lower optimized IR segments into ``CompiledStage``s and assemble a ``Simulation``."""
    from diffractix.solver.constraint import prepare_constraints

    stages: list[CompiledStage] = []
    for (family, segment), node_slots_tuple in zip(segments, slots["segments"], strict=True):
        for node, node_slots in zip(segment.nodes, node_slots_tuple, strict=True):
            stage = family.lower(node, node_slots, ctx)
            if not isinstance(stage, CompiledStage):
                raise TypeError(
                    f"Family '{family.name}'.lower() must return a CompiledStage, "
                    f"got {type(stage).__name__}."
                )
            if (
                isinstance(node, AtomicNode)
                and node.probe_index is not None
                and stage.probe_index is None
            ):
                stage = replace(
                    stage,
                    probe_index=node.probe_index,
                    record_before=node.record_before,
                    record_after=node.record_after,
                    label=stage.label or node.label,
                )
            stages.append(stage)

    parameters = {
        id(node): node
        for node in walk_ast(ctx.roots, ctx.bindings)
        if isinstance(node, Parameter) and node.is_variable
    }
    parameter_data = tuple(
        ParameterData(
            parameter_id=pid,
            name=param.name,
            value=param.value,
            lower_bound=param.lower_bound,
            upper_bound=param.upper_bound,
            parameter_index=optics_program.parameter_indices[pid],
            parameter=param,
        )
        for pid, param in sorted(
            parameters.items(),
            key=lambda item: optics_program.parameter_indices[item[0]],
        )
    )

    init_theta = np.array([p.value for p in parameter_data], dtype=float)
    init_values = optics_program.evaluate(init_theta)
    initial_state = resolved.source.with_values(slots["source"], init_values)
    sim_input = SimulationInput(
        source_state=resolved.source,
        slots=slots["source"],
        initial_state=initial_state,
    )

    element_data = slots["element_data"]
    tracer = SimulationResultTracer(element_data, initial_state)
    all_constraints = (*resolved.constraints, *resolved.continuity_constraints)
    constraint_program, constraint_descriptors, callable_constraints = prepare_constraints(
        all_constraints,
        tracer=tracer,
        bindings=resolved.bindings,
    )
    if not constraint_program.parameter_indices.keys() <= optics_program.parameter_indices.keys():
        raise ValueError("Constraints reference variable Parameters outside the optical model.")

    return Simulation(
        element_data=element_data,
        parameter_data=parameter_data,
        callable_constraints=callable_constraints,
        constraint_descriptors=constraint_descriptors,
        constraint_program=constraint_program,
        optics_program=optics_program,
        stages=tuple(stages),
        optical_inputs=(sim_input,),
        bindings=resolved.bindings,
        probe_frames=slots["probe_frames"],
    )


def compile_system(
    system: Any,
    *,
    model: Family | None = None,
    escalate: bool = False,
    record: TypingLiteral["all", "probes", "final"] | Iterable[Any] = "all",
) -> Simulation:
    """Compile a declarative ``System`` into a physics-agnostic ``Simulation``."""
    resolved = flatten_and_resolve(system, record=record)
    ctx = CompileContext(bindings=resolved.bindings, ambient_n=resolved.ambient_n)
    nodes = build_atomic_ir(resolved)
    nodes = fuse_spaces_and_identities(nodes)
    segments = partition_by_family(nodes, resolved, ctx, model=model, escalate=escalate)
    optimized = tuple((seg.family, seg.family.optimize(seg, ctx)) for seg in segments)
    slots = register_all_roots(optimized, resolved, ctx)
    optics_program = compile_graph(ctx.roots, bindings=ctx.bindings)
    if optics_program.runtime_symbols:
        raise ValueError(
            f"Unresolved optical Symbol bindings: {tuple(optics_program.runtime_symbols)!r}."
        )
    return lower_to_simulation(optimized, slots, optics_program, resolved, ctx)
