"""Core family-agnostic compiler pipeline: flatten -> IR -> fuse -> partition -> optimize -> lower."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Literal as TypingLiteral

import numpy as np

from diffractix.compiler.context import CompileContext
from diffractix.compiler.flatten import ResolvedSystem, flatten_and_resolve
from diffractix.compiler.fuse import fuse_spaces_and_identities
from diffractix.compiler.ir import (
    AtomicNode,
    EnterNode,
    IRNode,
    IRSegment,
)
from diffractix.graph import InputNode, Literal, Parameter, Program, compile_graph, fuse, optimize, remap_parameters, remap_runtime_symbols, walk_ast
from diffractix.simulation.info import CompiledStage, SimulationInput
from diffractix.simulation.result import ProbeRecord, SimulationResult, SimulationResultTracer
from diffractix.simulation.simulation import Simulation
from diffractix.states.family import Family
from diffractix.states.protocols import Diagnostics
from diffractix.system.errors import SystemValidationError
from diffractix.system.info import ParameterData
from diffractix.system.symbols import WAVELENGTH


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
    resolved: ResolvedSystem | type[Any],
    ctx: CompileContext,
    *,
    model: Family | None = None,
    escalate: bool = False,
) -> tuple[IRSegment, ...]:
    """Partition atomic IR nodes into contiguous per-family segments."""
    source_cls = resolved if isinstance(resolved, type) else type(resolved.source)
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


def _is_result_callable_constraint(item: Any) -> bool:
    from diffractix.solver.constraint import Constraint
    from diffractix.solver.utils import callable_arity

    return isinstance(item, Constraint) and callable(item.quantity) and callable_arity(item.quantity) == 1


def _split_result_constraints(constraints: Iterable[Any]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    non_result: list[Any] = []
    result_callables: list[Any] = []
    for item in constraints:
        if _is_result_callable_constraint(item):
            result_callables.append(item)
        else:
            non_result.append(item)
    return tuple(non_result), tuple(result_callables)


def _program_output_keys(prog: Program) -> tuple[Any, ...]:
    from diffractix.graph import Constant, Input, Register, UnaryInstruction

    reg_keys: dict[int, Any] = {}

    def read_key(op: Any) -> Any:
        if isinstance(op, Input):
            return ("in", op.index)
        if isinstance(op, Constant):
            val = op.value
            if isinstance(val, np.ndarray):
                return ("arr", val.dtype.str, val.shape, val.tobytes())
            return ("const", type(val).__name__, repr(val))
        if isinstance(op, Register):
            return reg_keys[op.index]
        return ("other", repr(op))

    for inst in prog._instructions:
        if isinstance(inst, UnaryInstruction):
            reg_keys[inst.dst] = (inst.op, read_key(inst.src))
        else:
            reg_keys[inst.dst] = (inst.op, read_key(inst.left), read_key(inst.right))

    return tuple(read_key(out) for out in prog._outputs)


def _merge_channel_diagnostics(
    diags: list[Diagnostics | None],
    xp: Any,
) -> Diagnostics | None:
    non_null = [d for d in diags if d is not None]
    if not non_null:
        return None
    merged_metrics: dict[str, Any] = {}
    if any(d.metrics for d in non_null):
        for key in {k for d in non_null for k in d.metrics}:
            vals = [d.metrics[key] for d in non_null if key in d.metrics]
            if len(vals) == 1:
                merged_metrics[key] = vals[0]
            elif key == "near_critical":
                acc = vals[0]
                for v in vals[1:]:
                    if hasattr(acc, "shape") or hasattr(v, "shape"):
                        acc = xp.logical_or(acc, v)
                    else:
                        acc = bool(acc or v)
                merged_metrics[key] = acc
            elif key in ("tir_fraction", "eta_loss"):
                acc = vals[0]
                for v in vals[1:]:
                    acc = xp.maximum(acc, v)
                merged_metrics[key] = acc
            elif key in ("mu_t", "mu_g"):
                acc = vals[0]
                for v in vals[1:]:
                    acc = xp.minimum(acc, v)
                merged_metrics[key] = acc
            else:
                merged_metrics[key] = vals[0]
        merged_metrics["by_wavelength"] = tuple(
            {} if d is None else dict(d.metrics) for d in diags
        )
    return Diagnostics(
        method=non_null[0].method,
        approximations=tuple(dict.fromkeys(a for d in non_null for a in d.approximations)),
        valid=all(d.valid for d in non_null),
        grad_valid=all(d.grad_valid for d in non_null),
        warnings=tuple(dict.fromkeys(w for d in non_null for w in d.warnings)),
        metrics=MappingProxyType(merged_metrics),
    )


def assemble_polychromatic_simulation(
    channel_sims: tuple[Simulation, ...],
    poly_source: Any,
    *,
    extra_constraints: tuple[Any, ...] = (),
    bindings: dict[Any, Any] | None = None,
) -> Simulation:
    """Combine per-wavelength sub-``Simulation``s into a single polychromatic ``Simulation``."""
    from diffractix.backend import xp
    from diffractix.solver.constraint import Constraint, prepare_constraints
    from diffractix.states.polychromatic import Polychromatic

    if not channel_sims:
        raise ValueError("assemble_polychromatic_simulation requires at least one channel simulation.")

    n_probes = len(channel_sims[0]._probe_frames)
    for idx, ch_sim in enumerate(channel_sims[1:], start=1):
        if len(ch_sim._probe_frames) != n_probes:
            raise SystemValidationError([
                f"Polychromatic channel {idx} produced {len(ch_sim._probe_frames)} recorded "
                f"stages, expected {n_probes}."
            ])

    union_params: list[ParameterData] = []
    pid_to_union_idx: dict[int, int] = {}
    for ch_sim in channel_sims:
        for pdata in ch_sim.parameter_data:
            if pdata.parameter_id not in pid_to_union_idx:
                idx = len(union_params)
                pid_to_union_idx[pdata.parameter_id] = idx
                union_params.append(replace(pdata, parameter_index=idx))
    parameter_data = tuple(union_params)
    gather_indices = tuple(
        np.array([pid_to_union_idx[p.parameter_id] for p in ch_sim.parameter_data], dtype=int)
        for ch_sim in channel_sims
    )

    optics_program = Program(
        parameter_indices=dict(pid_to_union_idx),
        runtime_symbols={},
        _instructions=(),
        _outputs=(),
        _register_count=0,
    )

    element_data = channel_sims[0].element_data
    probe_frames = channel_sims[0]._probe_frames
    wavelengths = poly_source.wavelengths
    weights = poly_source.weights
    poly_initial = Polychromatic._from_numerical_states(
        tuple(ch._optical_inputs[0].initial_state for ch in channel_sims),
        wavelengths=wavelengths,
        weights=weights,
        label=poly_source.label,
        coherence_id=poly_source.coherence_id,
    )
    sim_input = SimulationInput(
        source_state=poly_source,
        slots={},
        initial_state=poly_initial,
    )

    tracer = SimulationResultTracer(element_data, poly_initial)
    extra_program, extra_descriptors, extra_callables = prepare_constraints(
        extra_constraints,
        tracer=tracer,
        bindings={} if bindings is None else bindings,
    )
    if not extra_program.parameter_indices.keys() <= pid_to_union_idx.keys():
        raise ValueError("Constraints reference variable Parameters outside the optical model.")

    # Collect and deduplicate graph constraints across channels, plus extra result constraints.
    union_runtime_symbols: dict[Any, int] = {}
    for ch_sim in channel_sims:
        for key in ch_sim._constraint_program.runtime_symbols:
            if key not in union_runtime_symbols:
                union_runtime_symbols[key] = len(union_runtime_symbols)
    for key in extra_program.runtime_symbols:
        if key not in union_runtime_symbols:
            union_runtime_symbols[key] = len(union_runtime_symbols)

    kept_programs: list[Program] = []
    kept_descriptors: list[Any] = []
    seen_constraints: set[tuple[Any, ...]] = set()
    pos_counter = 0

    for ch_sim in channel_sims:
        c_prog = remap_parameters(ch_sim._constraint_program, pid_to_union_idx)
        c_prog = remap_runtime_symbols(c_prog, union_runtime_symbols)
        out_keys = _program_output_keys(c_prog)
        kept_outs = []
        for out_op, out_key, desc in zip(
            c_prog._outputs, out_keys, ch_sim._constraint_descriptors, strict=True
        ):
            sig = (desc.lower_bound, desc.upper_bound, desc.label, desc.description, out_key)
            if sig in seen_constraints:
                continue
            seen_constraints.add(sig)
            kept_outs.append(out_op)
            kept_descriptors.append(replace(desc, position=pos_counter))
            pos_counter += 1
        if kept_outs:
            kept_programs.append(replace(c_prog, _outputs=tuple(kept_outs)))

    remapped_extra = remap_runtime_symbols(
        remap_parameters(extra_program, pid_to_union_idx),
        union_runtime_symbols,
    )
    if remapped_extra._outputs or not kept_programs:
        kept_programs.append(remapped_extra)
        for desc in extra_descriptors:
            kept_descriptors.append(replace(desc, position=pos_counter))
            pos_counter += 1

    constraint_program = optimize(fuse(*kept_programs))

    callable_constraints: list[tuple[int, Constraint]] = []
    for ch_idx, ch_sim in enumerate(channel_sims):
        for _, ch_c in ch_sim._callable_constraints:
            wrapped = Constraint(
                lambda view, fn=ch_c.quantity, idx=ch_idx: fn(view.by_wavelength[idx]),
                lower_bound=ch_c.lower_bound,
                upper_bound=ch_c.upper_bound,
                label=ch_c.label,
            )
            callable_constraints.append((pos_counter, wrapped))
            pos_counter += 1
    for _, ex_c in extra_callables:
        callable_constraints.append((pos_counter, ex_c))
        pos_counter += 1

    def run_polychromatic(theta: Any) -> SimulationResult:
        theta_arr = theta if hasattr(theta, "shape") else xp.asarray(theta)
        if xp.ndim(theta_arr) != 1 or len(theta_arr) != len(parameter_data):
            raise ValueError(
                f"Expected a 1D parameter vector of length {len(parameter_data)}, "
                f"got shape {getattr(theta_arr, 'shape', np.shape(theta_arr))}."
            )
        channel_results = tuple(
            ch_sim.run(theta_arr[idx])
            for ch_sim, idx in zip(channel_sims, gather_indices, strict=True)
        )
        poly_src = Polychromatic._from_numerical_states(
            tuple(r.source for r in channel_results),
            wavelengths=wavelengths,
            weights=weights,
            label=poly_source.label,
            coherence_id=poly_source.coherence_id,
        )
        poly_fin = Polychromatic._from_numerical_states(
            tuple(r.final for r in channel_results),
            wavelengths=wavelengths,
            weights=weights,
            label=poly_source.label,
            coherence_id=poly_source.coherence_id,
        )
        probe_records: list[ProbeRecord] = []
        for p_idx in range(n_probes):
            rec0 = channel_results[0]._probe_records[p_idx]
            before_poly = Polychromatic._from_numerical_states(
                tuple(r._probe_records[p_idx].before for r in channel_results),
                wavelengths=wavelengths,
                weights=weights,
            )
            after_poly = Polychromatic._from_numerical_states(
                tuple(r._probe_records[p_idx].after for r in channel_results),
                wavelengths=wavelengths,
                weights=weights,
            )
            diags = [r._probe_records[p_idx].diagnostics for r in channel_results]
            merged_diag = _merge_channel_diagnostics(diags, xp)
            probe_records.append(
                ProbeRecord(
                    before=before_poly,
                    after=after_poly,
                    frame=rec0.frame,
                    frame_out=rec0.frame_out,
                    diagnostics=merged_diag,
                    element_data=rec0.element_data,
                )
            )

        final_recorded = bool(probe_records) and all(
            r._probe_records[-1].after is r.final for r in channel_results
        )
        if final_recorded:
            poly_fin = probe_records[-1].after
        states = [poly_src, *(rec.after for rec in probe_records)]
        if not final_recorded:
            states.append(poly_fin)

        return SimulationResult(
            theta=theta_arr,
            parameter_data=parameter_data,
            element_data=element_data,
            optical_values=channel_results[0]._optical_values,
            source=poly_src,
            final=poly_fin,
            states=tuple(states),
            probe_records=tuple(probe_records),
            by_wavelength=channel_results,
            wavelengths=wavelengths,
        )

    return Simulation(
        element_data=element_data,
        parameter_data=parameter_data,
        callable_constraints=tuple(callable_constraints),
        constraint_descriptors=tuple(kept_descriptors),
        constraint_program=constraint_program,
        optics_program=optics_program,
        stages=(),
        optical_inputs=(sim_input,),
        bindings=bindings,
        probe_frames=probe_frames,
        polychromatic_runner=run_polychromatic,
    )


def _compile_polychromatic_system(
    system: Any,
    poly_source: Any,
    *,
    model: Family | None,
    escalate: bool,
    record: TypingLiteral["all", "probes", "final"] | Iterable[Any],
) -> Simulation:
    non_result_constraints, result_callables = _split_result_constraints(system._constraints)
    channel_sims: list[Simulation] = []
    for st_i, wl_i in zip(poly_source.states, poly_source.wavelengths, strict=True):
        ch_sys = object.__new__(type(system))
        ch_sys.__dict__.update(system.__dict__)
        ch_sys._inputs = [st_i]
        ch_sys._constraints = list(non_result_constraints)
        ch_bindings = dict(system._bindings)
        if WAVELENGTH.key in st_i.bindings:
            ch_bindings.pop(WAVELENGTH.key, None)
        else:
            ch_bindings[WAVELENGTH.key] = Literal(wl_i)
        ch_sys._bindings = ch_bindings
        channel_sims.append(compile_system(ch_sys, model=model, escalate=escalate, record=record))

    return assemble_polychromatic_simulation(
        tuple(channel_sims),
        poly_source,
        extra_constraints=result_callables,
        bindings=system._bindings,
    )


def compile_system(
    system: Any,
    *,
    model: Family | None = None,
    escalate: bool = False,
    record: TypingLiteral["all", "probes", "final"] | Iterable[Any] = "all",
) -> Simulation:
    """Compile a declarative ``System`` into a physics-agnostic ``Simulation``."""
    from diffractix.states.polychromatic import Polychromatic

    if system._inputs and isinstance(system._inputs[0], Polychromatic):
        return _compile_polychromatic_system(
            system,
            system._inputs[0],
            model=model,
            escalate=escalate,
            record=record,
        )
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
