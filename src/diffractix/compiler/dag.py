"""Multi-source, multi-branch optical-graph 3D layout solver and DAG compiler."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

import numpy as np

from diffractix.compiler.compile import (
    _register_ir_node_roots,
    _split_result_constraints,
    assemble_polychromatic_simulation,
    partition_by_family,
)
from diffractix.compiler.context import CompileContext
from diffractix.compiler.flatten import (
    _as_node,
    _concrete,
    _diffract_axis_frame,
    _normalize_record_mode,
    _reflect_axis_frame,
    _should_record,
    _unwrap,
    _walk_composite,
)
from diffractix.compiler.fuse import fuse_spaces_and_identities
from diffractix.compiler.ir import AtomicNode
from diffractix.compiler.scc import (
    SCC,
    _NormEdge,
    _ResolvedBS,
    _ResolvedLinearSegment,
    _eval_program_for_ctx,
    _frame_has_variable_params,
    compile_cyclic_scc,
    condense_sccs,
    resolve_cyclic_scc_poses,
)
from diffractix.composites.composite import CompositeElement
from diffractix.elements.beam_splitter import BeamSplitter, Port
from diffractix.elements.element import OpticalElement
from diffractix.elements.mirror import Mirror
from diffractix.elements.plane import Plane
from diffractix.elements.space import Space
from diffractix.geometry.frame import Frame, _extract_euler_np
from diffractix.graph import Literal, Node, Parameter, compile_graph, walk_ast
from diffractix.simulation.info import CompiledStage, SimulationInput
from diffractix.simulation.result import SimulationResultTracer
from diffractix.simulation.simulation import Simulation
from diffractix.states.combine import combine_states
from diffractix.states.family import Family
from diffractix.states.field import Field
from diffractix.states.gaussian import GaussianBeam
from diffractix.states.moment import MomentBeam
from diffractix.states.protocols import Diagnostics
from diffractix.states.ray_bundle import RayBundle
from diffractix.states.state import OpticalState
from diffractix.system.errors import SystemValidationError
from diffractix.system.info import ElementData, ParameterData, Placement
from diffractix.system.segment import Connection, Segment, SourceNode
from diffractix.system.symbols import WAVELENGTH


def _resolve_initial_family(source: OpticalState, model: Family | None) -> Family:
    family = type(source).native_family if model is None else model
    if not family.accepts_type(type(source)):
        raise SystemValidationError([
            f"Family {family.name!r} does not accept source type {type(source).__name__}."
        ])
    return family


def _make_element_data(
    element: OpticalElement,
    position: int,
    path: tuple[str, ...] | None,
    probe_index: int | None,
) -> ElementData:
    return ElementData(
        element_id=id(element),
        position=position,
        type_name=type(element).__name__,
        label=element.label,
        path=path,
        variable_parameter_ids=frozenset(),
        element=element,
        probe_index=probe_index,
    )


def _normalize_endpoint(ep: Any, *, is_src: bool) -> tuple[Any, str]:
    if isinstance(ep, Port):
        return ep.node, ep.name
    if isinstance(ep, BeamSplitter):
        return ep, ("transmitted" if is_src else "in_a")
    if isinstance(ep, (SourceNode, Segment, OpticalElement, CompositeElement)):
        return ep, ("out" if is_src else "in")
    raise TypeError(f"Invalid optical graph endpoint of type {type(ep).__name__}.")


def _frame_from_pos_and_normal(pos: np.ndarray, normal: np.ndarray, ref_y: np.ndarray | None = None) -> Frame:
    """Build a right-handed 3D ``Frame`` centered at ``pos`` whose local ``+z`` equals ``normal``."""
    z_axis = normal / max(float(np.linalg.norm(normal)), 1e-15)
    up = np.array([0.0, 1.0, 0.0]) if ref_y is None else ref_y
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-15)
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    yaw, pitch, roll = _extract_euler_np(R)
    return Frame(
        x=float(pos[0]),
        y=float(pos[1]),
        z=float(pos[2]),
        yaw=float(yaw),
        pitch=float(pitch),
        roll=float(roll),
    )


def _rotate_frame_yaw(frame: Frame, ang: Any, bindings: dict[Any, Any]) -> Frame:
    p = _concrete(frame.pitch, bindings)
    r = _concrete(frame.roll, bindings)
    if p is not None and p == 0.0 and r is not None and r == 0.0:
        return Frame(
            x=frame.x,
            y=frame.y,
            z=frame.z,
            yaw=frame.yaw + ang,
            pitch=frame.pitch,
            roll=frame.roll,
        )
    try:
        return frame.rotated(yaw=ang)
    except NotImplementedError as exc:
        raise SystemValidationError([
            f"Cannot compose variable 3D rotation around yaw={ang!r} on non-planar frame."
        ]) from exc


def _solve_ray_intersection(
    f_a: Frame,
    f_b: Frame,
    bindings: dict[Any, Any],
    *,
    label: str,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Solve 3D closest-approach intersection between two incoming optical axes.

    Returns ``(t_a, t_b, p_meet, d_a, d_b)``. Raises ``SystemValidationError`` if
    the axes are skew, parallel and offset, intersect behind an incoming segment,
    or depend on variable ``Parameter``s.
    """
    if _frame_has_variable_params(f_a, bindings) or _frame_has_variable_params(f_b, bindings):
        raise SystemValidationError([
            f"Combiner '{label}': cannot auto-solve 3D ray intersection when upstream "
            "frame poses depend on variable Parameters. Specify explicit connection distances d=."
        ])
    na = f_a.numeric(bindings)
    nb = f_b.numeric(bindings)
    p_a = np.asarray(na.position(), dtype=float)
    p_b = np.asarray(nb.position(), dtype=float)
    d_a = np.asarray(na.rotation_matrix(), dtype=float)[:, 2]
    d_b = np.asarray(nb.rotation_matrix(), dtype=float)[:, 2]
    d_a = d_a / max(float(np.linalg.norm(d_a)), 1e-15)
    d_b = d_b / max(float(np.linalg.norm(d_b)), 1e-15)

    w = p_a - p_b
    b = float(np.dot(d_a, d_b))
    d = float(np.dot(d_a, w))
    e = float(np.dot(d_b, w))
    denom = 1.0 - b * b

    if denom < 1e-10:
        dist = float(np.linalg.norm(w))
        if dist <= 1e-4:
            return 0.0, 0.0, 0.5 * (p_a + p_b), d_a, d_b
        raise SystemValidationError([
            f"Combiner '{label}': incoming optical axes are parallel and separated by {dist * 1e3:.3f} mm; "
            "cannot form a physically valid 3D intersection."
        ])

    t_a = (b * e - d) / denom
    t_b = (e - b * d) / denom
    q_a = p_a + t_a * d_a
    q_b = p_b + t_b * d_b
    miss = float(np.linalg.norm(q_a - q_b))

    if miss > 1e-4:
        raise SystemValidationError([
            f"Combiner '{label}': incoming 3D optical axes are skew and miss by {miss * 1e3:.3f} mm; "
            "cannot form a physically valid 3D layout."
        ])
    if t_a < -1e-9 or t_b < -1e-9:
        raise SystemValidationError([
            f"Combiner '{label}': 3D intersection lies behind an incoming segment "
            f"(t_a={t_a * 1e3:.3f} mm, t_b={t_b * 1e3:.3f} mm)."
        ])

    t_a = max(0.0, t_a)
    t_b = max(0.0, t_b)
    return t_a, t_b, 0.5 * (q_a + q_b), d_a, d_b


def _resolve_placement_chain(
    placements: tuple[Placement, ...],
    start_frame: Frame,
    start_n: Node,
    bindings: dict[Any, Any],
    record_mode: str,
    record_ids: frozenset[int],
    probe_counter: list[int],
    element_data_out: list[ElementData],
    probe_frames_out: list[tuple[Frame, Frame, ElementData]],
) -> tuple[list[tuple[OpticalElement, Frame, Frame, Node, Node, int | None, ElementData]], Frame, Node]:
    """Resolve a linear chain of ``Placement``s starting at ``(start_frame, start_n)``."""
    leaves: list[tuple[OpticalElement, Frame, Frame, Node, Node, int | None, ElementData]] = []
    cur_frame = start_frame
    cur_n = start_n

    for placement in placements:
        el_obj = placement.element
        if isinstance(el_obj, CompositeElement):
            expanded = [
                (child, path, allowed, idx == 0)
                for idx, (path, child, allowed) in enumerate(_walk_composite(el_obj, (), True))
            ]
        else:
            assert isinstance(el_obj, OpticalElement)
            expanded = [(el_obj, None, True, True)]

        for leaf, path, record_allowed, is_first in expanded:
            if is_first:
                if placement.frame is not None:
                    target_frame = placement.frame
                    if _frame_has_variable_params(cur_frame, bindings) or _frame_has_variable_params(target_frame, bindings):
                        raise SystemValidationError([
                            f"Element '{leaf.label or type(leaf).__name__}': cannot compute static along-axis gap "
                            "to explicit frame= when frame poses depend on variable Parameters."
                        ])
                    # Compute along-axis gap if needed
                    cur_num = cur_frame.numeric(bindings)
                    tgt_num = target_frame.numeric(bindings)
                    delta = np.asarray(tgt_num.position(), dtype=float) - np.asarray(cur_num.position(), dtype=float)
                    axis_z = np.asarray(cur_num.rotation_matrix(), dtype=float)[:, 2]
                    gap_val = float(np.dot(delta, axis_z))
                    if gap_val > 1e-12:
                        gap_sp = Space(d=gap_val, label="_gap")
                        gap_end = cur_frame.translated(dz=gap_val)
                        ed = _make_element_data(gap_sp, len(element_data_out), None, None)
                        element_data_out.append(ed)
                        leaves.append((gap_sp, cur_frame, gap_end, cur_n, cur_n, None, ed))
                    frame_in = target_frame
                else:
                    if placement.d is not None:
                        d_conc = _concrete(placement.d, bindings)
                        if d_conc is None or d_conc > 1e-12:
                            gap_sp = Space(d=placement.d, label="_gap")
                            gap_end = cur_frame.translated(dz=placement.d)
                            ed = _make_element_data(gap_sp, len(element_data_out), None, None)
                            element_data_out.append(ed)
                            leaves.append((gap_sp, cur_frame, gap_end, cur_n, cur_n, None, ed))
                            cur_frame = gap_end
                    if placement.angle is not None:
                        frame_in = _rotate_frame_yaw(cur_frame, placement.angle, bindings)
                    else:
                        frame_in = cur_frame
            else:
                frame_in = cur_frame

            length = leaf.element_length
            length_conc = _concrete(length, bindings)
            if leaf.diffraction_order_params is not None:
                frame_out = _diffract_axis_frame(cur_frame, frame_in, leaf, cur_n, bindings)
            elif leaf.reflects_axis:
                frame_out = _reflect_axis_frame(cur_frame, frame_in, bindings)
            elif length_conc is not None and length_conc == 0.0:
                frame_out = frame_in
            else:
                frame_out = frame_in.translated(dz=length)

            n_in = cur_n
            m_out = _unwrap(leaf.medium_out)
            n_out = cur_n if m_out is None else _as_node(m_out)

            rec = _should_record(record_mode, record_ids, leaf, record_allowed, False)
            p_idx: int | None = None
            if rec:
                p_idx = probe_counter[0]
                probe_counter[0] += 1
            ed = _make_element_data(leaf, len(element_data_out), path, p_idx)
            element_data_out.append(ed)
            if p_idx is not None:
                probe_frames_out.append((frame_in, frame_out, ed))

            leaves.append((leaf, frame_in, frame_out, n_in, n_out, p_idx, ed))
            cur_frame = frame_out
            cur_n = n_out

    return leaves, cur_frame, cur_n


def _tag_coherence(state: OpticalState, coherence_id: Any) -> OpticalState:
    """Attach ``coherence_id`` (and ``coherence_ids`` on ``Field``) to a numeric state."""
    if isinstance(state, Field):
        k_count = int(state.psi.shape[0])
        cids = (coherence_id,) if k_count == 1 else tuple((coherence_id, i) for i in range(k_count))
        return replace(state, coherence_id=coherence_id, coherence_ids=cids)
    return replace(state, coherence_id=coherence_id)


def _compile_linear_chain(
    leaves: list[tuple[OpticalElement, Frame, Frame, Node, Node, int | None, ElementData]],
    start_family: Family,
    ctx: CompileContext,
    *,
    escalate: bool,
) -> tuple[list[tuple[CompiledStage, Any]], Family]:
    """Compile one linear leaf sequence through the standard fuse -> partition -> optimize -> lower pipeline."""
    if not leaves:
        return [], start_family

    atomic_nodes = tuple(
        AtomicNode(
            element=leaf,
            frame_in=f_in,
            frame_out=f_out,
            n_in=n_in,
            n_out=n_out,
            probe_index=p_idx,
            record_before=p_idx is not None,
            record_after=p_idx is not None,
            label=leaf.label or type(leaf).__name__,
        )
        for leaf, f_in, f_out, n_in, n_out, p_idx, _ in leaves
    )
    cleaned = fuse_spaces_and_identities(atomic_nodes)
    segments = partition_by_family(cleaned, start_family.produces, ctx, model=start_family, escalate=escalate)
    optimized = tuple(seg.family.optimize(seg, ctx) for seg in segments)

    compiled: list[tuple[CompiledStage, Any]] = []
    out_family = start_family
    for seg in optimized:
        out_family = seg.family
        for ir_node in seg.nodes:
            slots = _register_ir_node_roots(ir_node, ctx)
            stage = seg.family.lower(ir_node, slots, ctx)
            if isinstance(ir_node, AtomicNode) and ir_node.probe_index is not None:
                stage = CompiledStage(
                    execute=stage.execute,
                    probe_index=ir_node.probe_index,
                    record_before=ir_node.record_before,
                    record_after=ir_node.record_after,
                    label=stage.label or ir_node.label,
                )
            compiled.append((stage, ir_node))
    return compiled, out_family


def _compile_polychromatic_graph_system(
    system: Any,
    *,
    model: Family | None = None,
    escalate: bool = False,
    record: Any = "all",
) -> Simulation:
    from diffractix.states.polychromatic import Polychromatic

    if not isinstance(system.sources[0].state, Polychromatic):
        raise SystemValidationError([
            "When a graph System contains a Polychromatic source, the primary source (sources[0]) "
            "must be Polychromatic."
        ])
    for src in system.sources:
        if isinstance(src.state, Polychromatic):
            continue
        wl_attr = getattr(src.state, "wavelength", None)
        wl_node = wl_attr.node if hasattr(wl_attr, "node") else wl_attr
        if wl_node is not None:
            raise SystemValidationError([
                f"Graph source '{src.label or type(src.state).__name__}' is monochromatic with a "
                "defined wavelength; all wavelength-bearing sources in a polychromatic graph System "
                "must be Polychromatic with matching wavelengths and weights."
            ])

    poly_sources = [src for src in system.sources if isinstance(src.state, Polychromatic)]
    ref_poly = poly_sources[0].state
    assert isinstance(ref_poly, Polychromatic)
    for src in poly_sources[1:]:
        other = src.state
        assert isinstance(other, Polychromatic)
        if len(other.wavelengths) != len(ref_poly.wavelengths) or not (
            np.allclose(other.wavelengths, ref_poly.wavelengths, rtol=1e-12, atol=1e-18)
            and np.allclose(other.weights, ref_poly.weights, rtol=1e-12, atol=1e-15)
        ):
            raise SystemValidationError([
                "All Polychromatic sources in a graph System must share the same wavelengths and weights."
            ])

    non_result_constraints, result_callables = _split_result_constraints(system._constraints)
    channel_sims: list[Simulation] = []
    for ch_idx, wl_i in enumerate(ref_poly.wavelengths):
        ch_sys = object.__new__(type(system))
        ch_sys.__dict__.update(system.__dict__)
        src_map: dict[int, SourceNode] = {}
        new_sources: list[SourceNode] = []
        for src in system.sources:
            if isinstance(src.state, Polychromatic):
                new_src = replace(src, state=src.state.states[ch_idx])
            else:
                new_src = src
            src_map[id(src)] = new_src
            new_sources.append(new_src)
        ch_sys._sources = new_sources
        ch_sys._inputs = [s.state for s in new_sources]
        ch_sys._connections = [
            replace(
                conn,
                src=src_map.get(id(conn.src), conn.src),
                dst=src_map.get(id(conn.dst), conn.dst),
            )
            for conn in system.connections
        ]
        ch_sys._constraints = list(non_result_constraints)
        ch_bindings = dict(system._bindings)
        if any(WAVELENGTH.key in s.state.bindings for s in new_sources):
            ch_bindings.pop(WAVELENGTH.key, None)
        else:
            ch_bindings[WAVELENGTH.key] = Literal(wl_i)
        ch_sys._bindings = ch_bindings
        channel_sims.append(compile_graph_system(ch_sys, model=model, escalate=escalate, record=record))

    return assemble_polychromatic_simulation(
        tuple(channel_sims),
        ref_poly,
        extra_constraints=result_callables,
        bindings=system._bindings,
    )


def _splitter_port_stages(
    family: Family,
    f_in: Frame,
    bs_frame: Frame,
    f_out: Frame,
    n: Node,
    *,
    reflect: bool,
    ctx: CompileContext,
    bindings: dict[Any, Any],
) -> list[CompiledStage]:
    """Stages that take light arriving along ``f_in`` out of a splitter, along ``f_out``.

    A reflecting port acts as a flat mirror in the splitter plane, a transmitting
    one as a plane. No stages are returned if that does not lead along ``f_out``
    (as for collinear inputs): the light is then only given the output frame.
    """
    steps = []
    if reflect:
        mirrored = _reflect_axis_frame(f_in, bs_frame, bindings)
        steps.append((Mirror(label="_bs_mirror"), bs_frame, mirrored))
        f_in = mirrored
    z_in, z_out = (
        np.asarray(f.numeric(bindings).rotation_matrix(), dtype=float)[:, 2] for f in (f_in, f_out)
    )
    if np.dot(z_in, z_out) < 1.0 - 1e-6:
        return []
    steps.append((Plane(label="_bs_port"), f_out, f_out))

    stages = []
    for element, frame_in, frame_out in steps:
        node = AtomicNode(
            element=element, frame_in=frame_in, frame_out=frame_out, n_in=n, n_out=n,
            probe_index=None, record_before=False, record_after=False, label=element.label,
        )
        stages.append(family.lower(node, _register_ir_node_roots(node, ctx), ctx))
    return stages


def compile_graph_system(
    system: Any,
    *,
    model: Family | None = None,
    escalate: bool = False,
    record: Any = "all",
) -> Simulation:
    """Validate, 3D-pose-solve, and compile a multi-source / multi-branch graph ``System``."""
    from diffractix.states.polychromatic import Polychromatic

    if not system.sources:
        raise SystemValidationError([
            "Graph System requires at least one source added via system.add_source(...)."
        ])
    if any(isinstance(src.state, Polychromatic) for src in system.sources):
        return _compile_polychromatic_graph_system(
            system,
            model=model,
            escalate=escalate,
            record=record,
        )

    record_mode, record_ids = _normalize_record_mode(record)

    # 1. Collect all graph nodes and normalized edges
    nodes_by_id: dict[int, Any] = {}
    for src in system.sources:
        nodes_by_id[id(src)] = src

    edges: list[_NormEdge] = []
    in_edges: dict[int, dict[str, _NormEdge]] = {}
    out_edges: dict[int, list[_NormEdge]] = {}

    for conn in system.connections:
        assert isinstance(conn, Connection)
        src_obj, src_port = _normalize_endpoint(conn.src, is_src=True)
        dst_obj, dst_port = _normalize_endpoint(conn.dst, is_src=False)
        sid, did = id(src_obj), id(dst_obj)
        nodes_by_id[sid] = src_obj
        nodes_by_id[did] = dst_obj

        port_map = in_edges.setdefault(did, {})
        if dst_port in port_map:
            raise SystemValidationError([
                f"Duplicate connection into {dst_obj!r} port {dst_port!r}."
            ])
        edge = _NormEdge(
            src_id=sid,
            src_port=src_port,
            dst_id=did,
            dst_port=dst_port,
            d=conn.d,
            angle=conn.angle,
            frame=conn.frame,
        )
        port_map[dst_port] = edge
        out_edges.setdefault(sid, []).append(edge)
        edges.append(edge)

    # 2. Tarjan SCC condensation (preserving paired BS ordering for Michelson)
    adj: dict[int, list[int]] = {nid: [] for nid in nodes_by_id}
    for edge in edges:
        adj[edge.src_id].append(edge.dst_id)
    for nid, obj in nodes_by_id.items():
        if isinstance(obj, BeamSplitter) and obj._paired_with is not None:
            pid = id(obj._paired_with)
            if pid in nodes_by_id and nid not in adj[pid]:
                adj[pid].append(nid)

    condensed_sccs: list[SCC] = condense_sccs(list(nodes_by_id), adj)
    node_order = [nid for scc in condensed_sccs for nid in scc.nodes]

    # 3. Collect bindings from all sources and validate all graph elements/composites
    bindings: dict[Any, Any] = {}
    for src in system.sources:
        for k, v in src.state.bindings.items():
            if k in bindings:
                existing = bindings[k]
                if existing is not v:
                    c_old = _concrete(existing, bindings)
                    c_new = _concrete(v, src.state.bindings)
                    if c_old is None or c_new is None or not np.isclose(c_old, c_new, rtol=1e-12, atol=1e-15):
                        raise SystemValidationError([
                            f"Conflicting binding for {k!r} across graph sources: {existing!r} vs {v!r}."
                        ])
            else:
                bindings[k] = v
    for k, v in system._bindings.items():
        bindings[k] = v

    validation_errors: list[str] = []
    validated_ids: set[int] = set()

    def _validate_obj(obj: Any) -> None:
        if id(obj) in validated_ids:
            return
        validated_ids.add(id(obj))
        if isinstance(obj, Segment):
            for p in obj.placements:
                _validate_obj(p.element)
            return
        if isinstance(obj, SourceNode):
            _validate_obj(obj.state)
            return
        if hasattr(obj, "validate"):
            try:
                obj.validate()
            except Exception as exc:
                validation_errors.append(str(exc))
        if isinstance(obj, CompositeElement):
            for child in obj.elements:
                _validate_obj(child)

    for obj in nodes_by_id.values():
        _validate_obj(obj)
    if validation_errors:
        raise SystemValidationError(validation_errors)

    # 4. Walk condensed SCCs in topological order to resolve exact 3D Frames & validate physical closure
    port_out_pose: dict[tuple[int, str], tuple[Frame, Node]] = {}
    resolved_linear: dict[int, _ResolvedLinearSegment] = {}
    resolved_bs: dict[int, _ResolvedBS] = {}
    probe_counter = [0]
    element_data_all: list[ElementData] = []
    probe_frames_raw: list[tuple[Frame, Frame, ElementData]] = []

    def _resolve_bs_node(nid: int, seed_port: str | None = None) -> None:
        obj = nodes_by_id[nid]
        assert isinstance(obj, BeamSplitter)
        inc = in_edges.get(nid, {})
        ea = inc.get("in_a")
        eb = inc.get("in_b")
        if ea is None and eb is None:
            raise SystemValidationError([f"BeamSplitter '{obj.label}' has no incoming connections."])

        bs_label = obj.label or "BeamSplitter"
        paired_bs = resolved_bs.get(id(obj._paired_with)) if obj._paired_with is not None else None

        if seed_port == "in_a" or (seed_port is None and ea is not None and eb is None):
            assert ea is not None
            fa_in, na_in = port_out_pose[(ea.src_id, ea.src_port)]
            fa_at = fa_in.translated(dz=ea.d) if ea.d is not None else fa_in
            if paired_bs is not None:
                bs_frame = paired_bs.frame
            elif ea.frame is not None:
                bs_frame = ea.frame
            else:
                ang = obj.angle if ea.angle is None else ea.angle
                bs_frame = _rotate_frame_yaw(fa_at, ang, bindings)
            frame_t = fa_at
            frame_r = _reflect_axis_frame(fa_at, bs_frame, bindings)
            n_out = na_in

        elif seed_port == "in_b" or (seed_port is None and eb is not None and ea is None):
            assert eb is not None
            fb_in, nb_in = port_out_pose[(eb.src_id, eb.src_port)]
            fb_at = fb_in.translated(dz=eb.d) if eb.d is not None else fb_in
            if paired_bs is not None:
                bs_frame = paired_bs.frame
            elif eb.frame is not None:
                bs_frame = eb.frame
            else:
                ang = obj.angle if eb.angle is None else eb.angle
                bs_frame = _rotate_frame_yaw(fb_at, ang, bindings)
            frame_r = fb_at
            frame_t = _reflect_axis_frame(fb_at, bs_frame, bindings)
            n_out = nb_in

        else:
            # Two-input combiner: enforce physical 3D closure!
            assert ea is not None and eb is not None
            fa_in, na_in = port_out_pose[(ea.src_id, ea.src_port)]
            fb_in, nb_in = port_out_pose[(eb.src_id, eb.src_port)]

            if paired_bs is not None:
                bs_frame = paired_bs.frame
                fa_at = fa_in.translated(dz=ea.d) if ea.d is not None else fa_in
                fb_at = fb_in.translated(dz=eb.d) if eb.d is not None else fb_in
                p_bs = np.asarray(bs_frame.numeric(bindings).position(), dtype=float)
                pa = np.asarray(fa_at.numeric(bindings).position(), dtype=float)
                pb = np.asarray(fb_at.numeric(bindings).position(), dtype=float)
                if float(np.linalg.norm(pa - p_bs)) > 1e-3 or float(np.linalg.norm(pb - p_bs)) > 1e-3:
                    raise SystemValidationError([
                        f"Return BeamSplitter '{bs_label}': incoming arms do not meet at the physical "
                        f"beam splitter position (offsets {np.linalg.norm(pa - p_bs)*1e3:.3f} mm, "
                        f"{np.linalg.norm(pb - p_bs)*1e3:.3f} mm)."
                    ])
                frame_t = Frame(
                    x=bs_frame.x, y=bs_frame.y, z=bs_frame.z,
                    yaw=fa_at.yaw, pitch=fa_at.pitch, roll=fa_at.roll,
                )
                frame_r = Frame(
                    x=bs_frame.x, y=bs_frame.y, z=bs_frame.z,
                    yaw=fb_at.yaw, pitch=fb_at.pitch, roll=fb_at.roll,
                )
            elif ea.d is None and eb.d is None:
                t_a, t_b, p_meet, d_a, d_b = _solve_ray_intersection(
                    fa_in, fb_in, bindings, label=bs_label
                )
                if t_a > 1e-12:
                    ea = replace(ea, d=t_a)
                    inc["in_a"] = ea
                if t_b > 1e-12:
                    eb = replace(eb, d=t_b)
                    inc["in_b"] = eb
                diff = d_b - d_a
                if float(np.linalg.norm(diff)) < 1e-10:
                    bs_frame = _rotate_frame_yaw(
                        Frame(
                            x=float(p_meet[0]), y=float(p_meet[1]), z=float(p_meet[2]),
                            yaw=fa_in.yaw, pitch=fa_in.pitch, roll=fa_in.roll,
                        ),
                        obj.angle,
                        bindings,
                    )
                else:
                    bs_frame = _frame_from_pos_and_normal(p_meet, diff)
                frame_t = Frame(
                    x=bs_frame.x, y=bs_frame.y, z=bs_frame.z,
                    yaw=fa_in.yaw, pitch=fa_in.pitch, roll=fa_in.roll,
                )
                frame_r = Frame(
                    x=bs_frame.x, y=bs_frame.y, z=bs_frame.z,
                    yaw=fb_in.yaw, pitch=fb_in.pitch, roll=fb_in.roll,
                )
            else:
                fa_at = fa_in.translated(dz=ea.d) if ea.d is not None else fa_in
                fb_at = fb_in.translated(dz=eb.d) if eb.d is not None else fb_in
                pa = np.asarray(fa_at.numeric(bindings).position(), dtype=float)
                pb = np.asarray(fb_at.numeric(bindings).position(), dtype=float)
                gap_ab = float(np.linalg.norm(pa - pb))
                if gap_ab > 1e-3:
                    raise SystemValidationError([
                        f"Combiner '{bs_label}': incoming arm endpoints are separated by {gap_ab * 1e3:.3f} mm "
                        "and do not meet at a single physical 3D beam splitter."
                    ])
                p_meet = 0.5 * (pa + pb)
                d_a = np.asarray(fa_at.numeric(bindings).rotation_matrix(), dtype=float)[:, 2]
                d_b = np.asarray(fb_at.numeric(bindings).rotation_matrix(), dtype=float)[:, 2]
                diff = d_b - d_a
                if ea.frame is not None:
                    bs_frame = ea.frame
                elif eb.frame is not None:
                    bs_frame = eb.frame
                elif float(np.linalg.norm(diff)) < 1e-10:
                    bs_frame = _rotate_frame_yaw(
                        Frame(
                            x=float(p_meet[0]), y=float(p_meet[1]), z=float(p_meet[2]),
                            yaw=fa_at.yaw, pitch=fa_at.pitch, roll=fa_at.roll,
                        ),
                        obj.angle,
                        bindings,
                    )
                else:
                    bs_frame = _frame_from_pos_and_normal(p_meet, diff)
                frame_t = Frame(
                    x=bs_frame.x, y=bs_frame.y, z=bs_frame.z,
                    yaw=fa_at.yaw, pitch=fa_at.pitch, roll=fa_at.roll,
                )
                frame_r = Frame(
                    x=bs_frame.x, y=bs_frame.y, z=bs_frame.z,
                    yaw=fb_at.yaw, pitch=fb_at.pitch, roll=fb_at.roll,
                )
            n_out = na_in

        rec = _should_record(record_mode, record_ids, obj, True, False)
        p_idx: int | None = None
        if rec:
            p_idx = probe_counter[0]
            probe_counter[0] += 1
        ed = _make_element_data(obj, len(element_data_all), None, p_idx)
        element_data_all.append(ed)
        if p_idx is not None:
            probe_frames_raw.append((bs_frame, frame_t, ed))

        resolved_bs[nid] = _ResolvedBS(
            node_id=nid,
            element=obj,
            frame=bs_frame,
            frame_t=frame_t,
            frame_r=frame_r,
            n_out=n_out,
            probe_index=p_idx,
            element_data=ed,
        )
        port_out_pose[(nid, "transmitted")] = (frame_t, n_out)
        port_out_pose[(nid, "reflected")] = (frame_r, n_out)

    def _resolve_linear_node(nid: int) -> None:
        obj = nodes_by_id[nid]
        inc = in_edges.get(nid, {})
        if "in" not in inc:
            raise SystemValidationError([f"Graph node {obj!r} has no incoming connection."])
        edge_in = inc["in"]
        f_start, n_start = port_out_pose[(edge_in.src_id, edge_in.src_port)]

        if isinstance(obj, Segment):
            placements = obj.placements
            if edge_in.frame is not None:
                if placements and any(
                    v is not None for v in (placements[0].frame, placements[0].d, placements[0].z, placements[0].x, placements[0].angle)
                ):
                    raise SystemValidationError([
                        f"Segment '{obj.label or 'Segment'}': connection frame= conflicts with pose on first element."
                    ])
                if placements:
                    placements = (replace(placements[0], frame=edge_in.frame), *placements[1:])
                else:
                    f_start = edge_in.frame
            else:
                if edge_in.d is not None:
                    placements = (Placement(element=Space(d=edge_in.d, label="_conn_gap")), *placements)
                if edge_in.angle is not None:
                    if placements and placements[0].frame is not None:
                        raise SystemValidationError([
                            f"Segment '{obj.label or 'Segment'}': connection angle= conflicts with explicit frame= on first element."
                        ])
                    f_start = _rotate_frame_yaw(f_start, edge_in.angle, bindings)
        else:
            placements = (
                Placement(
                    element=obj,
                    d=edge_in.d,
                    angle=edge_in.angle,
                    frame=edge_in.frame,
                ),
            )

        leaves, f_end, n_end = _resolve_placement_chain(
            placements,
            f_start,
            n_start,
            bindings,
            record_mode,
            record_ids,
            probe_counter,
            element_data_all,
            probe_frames_raw,
        )
        resolved_linear[nid] = _ResolvedLinearSegment(
            node_id=nid,
            leaves=leaves,
            frame_out=f_end,
            n_out=n_end,
        )
        port_out_pose[(nid, "out")] = (f_end, n_end)

    for scc in condensed_sccs:
        if scc.is_cyclic:
            resolve_cyclic_scc_poses(
                scc,
                nodes_by_id,
                in_edges,
                bindings,
                port_out_pose,
                resolved_bs,
                _resolve_bs_node,
                _resolve_linear_node,
            )
            continue

        nid = scc.nodes[0]
        obj = nodes_by_id[nid]
        if isinstance(obj, SourceNode):
            src_frame = obj.frame if obj.frame is not None else obj.state.frame
            n_raw = _unwrap(obj.state.n)
            n_start = system.ambient_n if n_raw is None else _as_node(n_raw)
            if isinstance(n_start, Node) and getattr(n_start, "key", None) == "ambient_n":
                n_start = system.ambient_n
            port_out_pose[(nid, "out")] = (src_frame, n_start)
        elif isinstance(obj, BeamSplitter):
            _resolve_bs_node(nid, None)
        else:
            _resolve_linear_node(nid)

    # 5. Compile all nodes and register all roots on one shared CompileContext
    ctx = CompileContext(bindings=bindings, ambient_n=system.ambient_n)

    source_inputs: dict[int, tuple[SimulationInput, Any]] = {}
    source_poses: dict[int, tuple[Frame, Any]] = {}
    node_out_family: dict[tuple[int, str], Family] = {}
    node_out_coherence: dict[tuple[int, str], frozenset[Any]] = {}

    for src in system.sources:
        sid = id(src)
        src_slots = src.state.register_roots(ctx)
        sim_input = SimulationInput(
            source_state=src.state,
            slots=src_slots,
            initial_state=src.state,
        )
        source_inputs[sid] = (sim_input, src.coherence_id)
        if src.frame is not None:
            source_poses[sid] = (src.frame, src.frame.register_roots(ctx))
        node_out_family[(sid, "out")] = _resolve_initial_family(src.state, model)
        node_out_coherence[(sid, "out")] = frozenset((src.coherence_id,))

    compiled_linear: dict[int, list[CompiledStage]] = {}
    compiled_edge_drifts: dict[tuple[int, str], list[CompiledStage]] = {}
    compiled_ports: dict[tuple[int, str, str], list[CompiledStage]] = {}
    compiled_bs: dict[int, tuple[BeamSplitter, dict[str, Any], Frame, Any, Frame, Any, int | None]] = {}
    scc_runners: dict[
        int,
        Callable[[tuple[Any, ...], list[Any], list[Any], list[Any], dict[tuple[int, str], OpticalState | None]], OpticalState | None],
    ] = {}
    primary_source_id = id(system.sources[0])

    def _execute_trivial_node(
        nid: int,
        values: tuple[Any, ...],
        probe_before: list[Any],
        probe_after: list[Any],
        probe_diagnostics: list[Any],
        port_states: dict[tuple[int, str], OpticalState | None],
    ) -> tuple[OpticalState | None, OpticalState | None]:
        obj = nodes_by_id[nid]

        if isinstance(obj, SourceNode):
            sim_in, cid = source_inputs[nid]
            st = _tag_coherence(sim_in.construct(values), cid)
            if nid in source_poses:
                # add_source(frame=) places the light: its state is relative to that frame.
                frame, frame_slots = source_poses[nid]
                st = replace(st, frame=frame.with_values(frame_slots, values))
            port_states[(nid, "out")] = st
            return (st if nid == primary_source_id else None), st

        if isinstance(obj, BeamSplitter):
            bs_el, bs_slots, ft, ft_slots, fr, fr_slots, p_idx = compiled_bs[nid]
            inc = in_edges[nid]

            def _fetch_in(port_name: str) -> OpticalState | None:
                if port_name not in inc:
                    return None
                edge = inc[port_name]
                st = port_states.get((edge.src_id, edge.src_port))
                if st is None:
                    return None
                cid = getattr(st, "coherence_id", 0)
                for stage in compiled_edge_drifts.get((nid, port_name), ()):
                    st, _ = stage.execute(st, values)
                    st = _tag_coherence(st, cid) if not isinstance(st, Field) else st
                return st

            st_a = _fetch_in("in_a")
            st_b = _fetch_in("in_b")
            bs_num = bs_el.with_values(bs_slots, values)
            t_a, r_ab, r_ba, t_b = bs_num.scattering_coefficients()
            frame_t_num = ft.with_values(ft_slots, values)
            frame_r_num = fr.with_values(fr_slots, values)

            def _combine_port(out_port: str, c_a: Any, c_b: Any, frame: Frame) -> OpticalState | None:
                states = []
                staged = False
                for port_name, st in (("in_a", st_a), ("in_b", st_b)):
                    stages = compiled_ports.get((nid, port_name, out_port), ())
                    if st is not None:
                        cid = getattr(st, "coherence_id", 0)
                        for stage in stages:
                            st, _ = stage.execute(st, values)
                            st = _tag_coherence(st, cid)
                        staged = staged or bool(stages)
                    states.append(st)
                # A single beam that was taken to the port keeps its own frame.
                if staged and (states[0] is None or states[1] is None):
                    frame = None
                return combine_states(*states, c_a, c_b, frame_out=frame, escalate=escalate)

            out_t = _combine_port("transmitted", t_a, r_ab, frame_t_num)
            out_r = _combine_port("reflected", r_ba, t_b, frame_r_num)

            port_states[(nid, "transmitted")] = out_t
            port_states[(nid, "reflected")] = out_r

            if p_idx is not None:
                probe_before[p_idx] = st_a if st_a is not None else st_b
                probe_after[p_idx] = out_t if out_t is not None else out_r
                probe_diagnostics[p_idx] = Diagnostics(method="beam_splitter", valid=True)
            return None, (out_t if out_t is not None else out_r)

        edge_in = in_edges[nid]["in"]
        st = port_states[(edge_in.src_id, edge_in.src_port)]
        assert st is not None
        cid = getattr(st, "coherence_id", 0)
        for stage in compiled_linear[nid]:
            if stage.probe_index is not None and stage.record_before:
                probe_before[stage.probe_index] = st
            st, diag = stage.execute(st, values)
            if not isinstance(st, Field):
                st = _tag_coherence(st, cid)
            if stage.probe_index is not None and stage.record_after:
                probe_after[stage.probe_index] = st
                probe_diagnostics[stage.probe_index] = diag
        port_states[(nid, "out")] = st
        return None, st

    probe_port_states: dict[tuple[int, str], OpticalState | None] = {}
    probed_up_to_scc = 0

    for scc_idx, scc in enumerate(condensed_sccs):
        if scc.is_cyclic:
            probe_values = _eval_program_for_ctx(ctx, bindings)
            dummy_before = [None] * probe_counter[0]
            dummy_after = [None] * probe_counter[0]
            dummy_diag = [None] * probe_counter[0]
            while probed_up_to_scc < scc_idx:
                prev_scc = condensed_sccs[probed_up_to_scc]
                if prev_scc.is_cyclic:
                    scc_runners[probed_up_to_scc](
                        probe_values, dummy_before, dummy_after, dummy_diag, probe_port_states
                    )
                else:
                    _execute_trivial_node(
                        prev_scc.nodes[0], probe_values, dummy_before, dummy_after, dummy_diag, probe_port_states
                    )
                probed_up_to_scc += 1

            clean_probes = {k: v for k, v in probe_port_states.items() if v is not None}
            scc_runners[scc_idx] = compile_cyclic_scc(
                scc,
                nodes_by_id,
                in_edges,
                bindings,
                port_out_pose,
                resolved_linear,
                resolved_bs,
                ctx,
                node_out_family,
                node_out_coherence,
                compiled_linear,
                compiled_edge_drifts,
                compiled_bs,
                element_data_all,
                _compile_linear_chain,
                _make_element_data,
                _tag_coherence,
                _splitter_port_stages,
                clean_probes,
                escalate=escalate,
            )
            continue

        nid = scc.nodes[0]
        obj = nodes_by_id[nid]
        if isinstance(obj, SourceNode):
            continue

        if isinstance(obj, BeamSplitter):
            inc = in_edges[nid]
            rbs = resolved_bs[nid]
            in_fams: list[Family] = []
            in_cohs: list[frozenset[Any]] = []
            for port_name in ("in_a", "in_b"):
                if port_name not in inc:
                    continue
                edge = inc[port_name]
                fam_in = node_out_family[(edge.src_id, edge.src_port)]
                in_fams.append(fam_in)
                in_cohs.append(node_out_coherence[(edge.src_id, edge.src_port)])
                if edge.d is not None:
                    d_conc = _concrete(edge.d, bindings)
                    if d_conc is None or d_conc > 1e-12:
                        f0, n0 = port_out_pose[(edge.src_id, edge.src_port)]
                        f1 = f0.translated(dz=edge.d)
                        sp = Space(d=edge.d, label="_bs_gap")
                        ed = _make_element_data(sp, len(element_data_all), None, None)
                        stages_d, fam_after = _compile_linear_chain(
                            [(sp, f0, f1, n0, n0, None, ed)],
                            fam_in,
                            ctx,
                            escalate=escalate,
                        )
                        compiled_edge_drifts[(nid, port_name)] = [st for st, _ in stages_d]
                        in_fams[-1] = fam_after

                # A splitter mirrors what it reflects: beams and rays are re-expressed for each port.
                if in_fams[-1].produces in (GaussianBeam, MomentBeam, RayBundle):
                    f_in, n_in = port_out_pose[(edge.src_id, edge.src_port)]
                    if edge.d is not None:
                        f_in = f_in.translated(dz=edge.d)
                    for out_port, f_out, reflect in (
                        ("transmitted", rbs.frame_t, port_name == "in_b"),
                        ("reflected", rbs.frame_r, port_name == "in_a"),
                    ):
                        compiled_ports[(nid, port_name, out_port)] = _splitter_port_stages(
                            in_fams[-1], f_in, rbs.frame, f_out, n_in,
                            reflect=reflect, ctx=ctx, bindings=bindings,
                        )

            bs_slots = obj.register_roots(ctx)
            ft_slots = rbs.frame_t.register_roots(ctx)
            fr_slots = rbs.frame_r.register_roots(ctx)
            compiled_bs[nid] = (obj, bs_slots, rbs.frame_t, ft_slots, rbs.frame_r, fr_slots, rbs.probe_index)

            # Determine outgoing family at combiner
            out_fam = in_fams[0]
            merged_coh = frozenset().union(*in_cohs)
            if len(in_fams) == 2:
                from diffractix.states.field import field_family

                needs_escalation = (in_fams[0] is not in_fams[1]) or (in_cohs[0] != in_cohs[1])
                if needs_escalation:
                    if not escalate:
                        raise SystemValidationError([
                            f"Combiner '{obj.label or 'BeamSplitter'}': combining mixed families "
                            f"({in_fams[0].name!r}, {in_fams[1].name!r}) or distinct coherence groups "
                            "requires escalate=True."
                        ])
                    for fam in in_fams:
                        if not field_family.accepts_type(fam.produces):
                            raise SystemValidationError([
                                f"Combiner '{obj.label or 'BeamSplitter'}': cannot escalate family "
                                f"'{fam.name}' (produces {fam.produces.__name__}) to FieldFamily."
                            ])
                    out_fam = field_family
                elif (
                    escalate
                    and out_fam is not field_family
                    and field_family.accepts_type(out_fam.produces)
                    and out_edges.get(nid)
                ):
                    out_fam = field_family
            node_out_family[(nid, "transmitted")] = out_fam
            node_out_family[(nid, "reflected")] = out_fam
            node_out_coherence[(nid, "transmitted")] = merged_coh
            node_out_coherence[(nid, "reflected")] = merged_coh
            continue

        # Linear node
        edge_in = in_edges[nid]["in"]
        fam_in = node_out_family[(edge_in.src_id, edge_in.src_port)]
        rlin = resolved_linear[nid]
        stages_with_ir, fam_out = _compile_linear_chain(rlin.leaves, fam_in, ctx, escalate=escalate)
        compiled_linear[nid] = [st for st, _ in stages_with_ir]
        node_out_family[(nid, "out")] = fam_out
        node_out_coherence[(nid, "out")] = node_out_coherence[(edge_in.src_id, edge_in.src_port)]

    # Register probe frame roots
    probe_frames: list[tuple[Frame, Any, Frame, Any, ElementData]] = []
    for f_in, f_out, ed in probe_frames_raw:
        probe_frames.append((f_in, f_in.register_roots(ctx), f_out, f_out.register_roots(ctx), ed))

    # Compile optics program & constraint program
    from diffractix.solver.constraint import prepare_constraints

    optics_program = compile_graph(ctx.roots, bindings=bindings)

    parameters = {
        id(node): node
        for node in walk_ast(ctx.roots, bindings)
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
    primary_source_id = id(system.sources[0])
    primary_sim_in, primary_cid = source_inputs[primary_source_id]
    initial_state = _tag_coherence(primary_sim_in.construct(init_values), primary_cid)

    tracer = SimulationResultTracer(tuple(element_data_all), initial_state)
    constraint_program, constraint_descriptors, callable_constraints = prepare_constraints(
        tuple(system.constraints),
        tracer=tracer,
        bindings=bindings,
    )
    if not constraint_program.parameter_indices.keys() <= optics_program.parameter_indices.keys():
        raise ValueError("Constraints reference variable Parameters outside the optical model.")

    # 6. Build SCC-condensed DAG executor closure
    sink_ids = [nid for nid in node_order if not out_edges.get(nid)]

    def dag_runner(
        values: tuple[Any, ...],
        probe_before: list[Any],
        probe_after: list[Any],
        probe_diagnostics: list[Any],
    ) -> tuple[OpticalState, OpticalState]:
        port_states: dict[tuple[int, str], OpticalState | None] = {}
        primary_src_state: OpticalState | None = None
        last_state: OpticalState | None = None

        for scc_idx, scc in enumerate(condensed_sccs):
            if scc.is_cyclic:
                res_last = scc_runners[scc_idx](
                    values, probe_before, probe_after, probe_diagnostics, port_states
                )
                if res_last is not None:
                    last_state = res_last
            else:
                src_st, node_last = _execute_trivial_node(
                    scc.nodes[0], values, probe_before, probe_after, probe_diagnostics, port_states
                )
                if src_st is not None:
                    primary_src_state = src_st
                if node_last is not None:
                    last_state = node_last

        final_state = last_state
        for sid in reversed(sink_ids):
            for port_name in ("out", "transmitted", "reflected"):
                cand = port_states.get((sid, port_name))
                if cand is not None:
                    final_state = cand
                    break
            else:
                continue
            break
        assert primary_src_state is not None and final_state is not None
        return primary_src_state, final_state

    return Simulation(
        element_data=element_data_all,
        parameter_data=parameter_data,
        callable_constraints=callable_constraints,
        constraint_descriptors=constraint_descriptors,
        constraint_program=constraint_program,
        optics_program=optics_program,
        stages=(),
        optical_inputs=[source_inputs[id(s)][0] for s in system.sources],
        bindings=bindings,
        probe_frames=probe_frames,
        dag_runner=dag_runner,
    )
