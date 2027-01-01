"""Tarjan SCC condensation, 3D cycle closure, and steady-state linear cavity solver."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import heapq
import math
from typing import Any

import numpy as np

from diffractix.backend import tracing_errors, xp
from diffractix.compiler.context import CompileContext
from diffractix.compiler.flatten import _concrete
from diffractix.elements.beam_splitter import BeamSplitter
from diffractix.elements.element import OpticalElement
from diffractix.elements.space import Space
from diffractix.geometry.frame import Frame
from diffractix.graph import Node, Parameter, compile_graph, walk_ast
from diffractix.kernels.modal import (
    _beam_w_and_inv_r,
    convert_hg_to_lg,
    convert_lg_to_hg,
)
from diffractix.kernels.phase import reduced_phasor
from diffractix.simulation.info import CompiledStage
from diffractix.states.field import Field, field_family
from diffractix.states.gaussian import GaussianBeam, gaussian_family
from diffractix.states.modal import ModalBeam, _make_numeric_modal, modal_family
from diffractix.states.plane_wave import PlaneWave, _make_numeric_plane_wave
from diffractix.states.protocols import Diagnostics
from diffractix.states.state import OpticalState
from diffractix.system.errors import SystemValidationError
from diffractix.system.info import ElementData


@dataclass(frozen=True)
class SCC:
    """One strongly connected component in topological condensation order."""

    nodes: tuple[int, ...]
    is_cyclic: bool


@dataclass(frozen=True)
class _NormEdge:
    src_id: int
    src_port: str
    dst_id: int
    dst_port: str
    d: Any
    angle: Any
    frame: Frame | None


@dataclass
class _ResolvedLinearSegment:
    node_id: int
    leaves: list[tuple[OpticalElement, Frame, Frame, Node, Node, int | None, ElementData]]
    frame_out: Frame
    n_out: Node


@dataclass
class _ResolvedBS:
    node_id: int
    element: BeamSplitter
    frame: Frame
    frame_t: Frame
    frame_r: Frame
    n_out: Node
    probe_index: int | None
    element_data: ElementData


def condense_sccs(
    node_ids: Sequence[int],
    adj: Mapping[int, Sequence[int]],
) -> list[SCC]:
    """Decompose a directed graph into topologically ordered SCCs via Tarjan's algorithm."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    raw_comps: list[tuple[int, ...]] = []

    for start in node_ids:
        if start in indices:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nbr_idx = call_stack[-1]
            nbrs = adj.get(v, ())
            if nbr_idx < len(nbrs):
                call_stack[-1] = (v, nbr_idx + 1)
                w = nbrs[nbr_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    raw_comps.append(tuple(comp))

    pos_map = {nid: idx for idx, nid in enumerate(node_ids)}
    ordered_comps = [tuple(sorted(c, key=lambda nid: pos_map[nid])) for c in raw_comps]
    scc_of: dict[int, int] = {}
    for cid, comp in enumerate(ordered_comps):
        for nid in comp:
            scc_of[nid] = cid

    n_scc = len(ordered_comps)
    dag_adj: list[list[int]] = [[] for _ in range(n_scc)]
    dag_seen: list[set[int]] = [set() for _ in range(n_scc)]
    in_deg = [0] * n_scc

    for u in node_ids:
        cu = scc_of[u]
        for v in adj.get(u, ()):
            cv = scc_of[v]
            if cu != cv and cv not in dag_seen[cu]:
                dag_seen[cu].add(cv)
                dag_adj[cu].append(cv)
                in_deg[cv] += 1

    heap: list[tuple[int, int]] = [
        (pos_map[ordered_comps[cid][0]], cid) for cid in range(n_scc) if in_deg[cid] == 0
    ]
    heapq.heapify(heap)
    result: list[SCC] = []
    while heap:
        _, cid = heapq.heappop(heap)
        comp = ordered_comps[cid]
        is_cyclic = len(comp) > 1 or (comp[0] in adj.get(comp[0], ()))
        result.append(SCC(nodes=comp, is_cyclic=is_cyclic))
        for nxt in dag_adj[cid]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(heap, (pos_map[ordered_comps[nxt][0]], nxt))

    return result


# ---------------------------------------------------------------------------
# Helpers for pose closure, probing, and array construction
# ---------------------------------------------------------------------------


def _unwrap_primal(val: Any) -> Any:
    while hasattr(val, "_value") or hasattr(val, "primal"):
        val = val._value if hasattr(val, "_value") else val.primal
    return val


def _arrays_close_concrete(a: Any, b: Any, *, rtol: float = 1e-4, atol: float = 1e-7) -> bool:
    """Return True only if both values are concrete (untraced) and close within tolerance."""
    try:
        a_np = np.asarray(_unwrap_primal(a))
        b_np = np.asarray(_unwrap_primal(b))
    except (*tracing_errors(), TypeError, ValueError):
        return False
    if a_np.dtype == object or b_np.dtype == object:
        return False
    return bool(np.allclose(a_np, b_np, rtol=rtol, atol=atol))


def _eval_node_or_val(value: Any, bindings: dict[Any, Any]) -> Any:
    return value.evaluate(bindings=bindings) if isinstance(value, Node) else value


def _frame_has_variable_params(frame: Frame, bindings: dict[Any, Any]) -> bool:
    roots = tuple(
        v for v in (frame.x, frame.y, frame.z, frame.yaw, frame.pitch, frame.roll)
        if isinstance(v, Node)
    )
    if not roots:
        return False
    return any(
        isinstance(node, Parameter) and node.is_variable
        for node in walk_ast(roots, bindings)
    )


def _eval_program_for_ctx(ctx: CompileContext, bindings: dict[Any, Any]) -> tuple[Any, ...]:
    if not ctx.roots:
        return ()
    prog = compile_graph(ctx.roots, bindings=bindings)
    params = {
        id(node): node
        for node in walk_ast(ctx.roots, bindings)
        if isinstance(node, Parameter) and node.is_variable
    }
    theta = np.zeros(len(prog.parameter_indices), dtype=float)
    for pid, idx in prog.parameter_indices.items():
        if pid in params:
            theta[idx] = float(params[pid].value)
    return prog.evaluate(theta)


def _validate_back_edge_closure(
    bs_id: int,
    port_name: str,
    edge: _NormEdge,
    rbs: _ResolvedBS,
    port_out_pose: Mapping[tuple[int, str], tuple[Frame, Node]],
    in_edges: dict[int, dict[str, _NormEdge]],
    bindings: dict[Any, Any],
) -> None:
    """Validate 3D position + optical-axis alignment for a cycle-closing edge into a BeamSplitter."""
    bs_label = rbs.element.label or "BeamSplitter"
    if edge.src_id == bs_id:
        d_conc = _concrete(edge.d, bindings) if edge.d is not None else 0.0
        if edge.d is None or (d_conc is not None and d_conc <= 1e-9):
            raise SystemValidationError([
                f"BeamSplitter '{bs_label}': direct zero-length self-loop cycle into {port_name!r} "
                "is physically impossible."
            ])

    f_src, _ = port_out_pose[(edge.src_id, edge.src_port)]
    expected_frame = rbs.frame_t if port_name == "in_a" else rbs.frame_r

    if edge.d is None:
        if _frame_has_variable_params(f_src, bindings) or _frame_has_variable_params(rbs.frame, bindings):
            raise SystemValidationError([
                f"BeamSplitter '{bs_label}': cannot auto-solve cycle closing distance into {port_name!r} "
                "when poses depend on variable Parameters. Specify explicit d=."
            ])
        f_src_num = f_src.numeric(bindings)
        rbs_num = rbs.frame.numeric(bindings)
        exp_num = expected_frame.numeric(bindings)
        p_src = np.asarray(f_src_num.position(), dtype=float)
        d_src = np.asarray(f_src_num.rotation_matrix(), dtype=float)[:, 2]
        d_src = d_src / max(float(np.linalg.norm(d_src)), 1e-15)
        p_tgt = np.asarray(rbs_num.position(), dtype=float)
        d_exp = np.asarray(exp_num.rotation_matrix(), dtype=float)[:, 2]
        d_exp = d_exp / max(float(np.linalg.norm(d_exp)), 1e-15)

        t = float(np.dot(p_tgt - p_src, d_src))
        miss = float(np.linalg.norm((p_src + t * d_src) - p_tgt))
        align = float(np.dot(d_src, d_exp))

        if t <= 1e-9 or miss > 1e-4 or align <= 0.999:
            raise SystemValidationError([
                f"BeamSplitter '{bs_label}': cycle closing edge into {port_name!r} fails 3D physical closure "
                f"(t={t * 1e3:.3f} mm, miss={miss * 1e3:.3f} mm, axis alignment={align:.4f})."
            ])
        in_edges[bs_id][port_name] = replace(edge, d=t)
        return

    f_end = f_src.translated(dz=edge.d)
    f_end_num = f_end.numeric(bindings)
    rbs_num = rbs.frame.numeric(bindings)
    exp_num = expected_frame.numeric(bindings)
    p_end = np.asarray(f_end_num.position(), dtype=float)
    d_end = np.asarray(f_end_num.rotation_matrix(), dtype=float)[:, 2]
    d_end = d_end / max(float(np.linalg.norm(d_end)), 1e-15)
    p_tgt = np.asarray(rbs_num.position(), dtype=float)
    d_exp = np.asarray(exp_num.rotation_matrix(), dtype=float)[:, 2]
    d_exp = d_exp / max(float(np.linalg.norm(d_exp)), 1e-15)

    miss = float(np.linalg.norm(p_end - p_tgt))
    align = float(np.dot(d_end, d_exp))
    if miss > 1e-3 or align <= 0.999:
        raise SystemValidationError([
            f"BeamSplitter '{bs_label}': cycle closing edge into {port_name!r} fails 3D physical closure "
            f"(position offset={miss * 1e3:.3f} mm, axis alignment={align:.4f})."
        ])


def resolve_cyclic_scc_poses(
    scc: SCC,
    nodes_by_id: Mapping[int, Any],
    in_edges: dict[int, dict[str, _NormEdge]],
    bindings: dict[Any, Any],
    port_out_pose: dict[tuple[int, str], tuple[Frame, Node]],
    resolved_bs: dict[int, _ResolvedBS],
    resolve_bs_fn: Callable[[int, str | None], None],
    resolve_linear_fn: Callable[[int], None],
) -> None:
    """Resolve 3D frames inside a cyclic SCC via prioritized spanning tree and validate cycle closure."""
    scc_set = frozenset(scc.nodes)
    has_external_entry = any(
        edge.src_id not in scc_set
        for nid in scc.nodes
        for edge in in_edges.get(nid, {}).values()
    )
    if not has_external_entry:
        raise SystemValidationError([
            "Optical graph contains an unreachable cycle with no incoming source."
        ])

    resolved_in_scc: set[int] = set()
    validated_ports: set[tuple[int, str]] = set()

    def _paired_ready(obj: BeamSplitter) -> bool:
        if obj._paired_with is None:
            return True
        pid = id(obj._paired_with)
        return (pid not in scc_set) or (pid in resolved_in_scc)

    while len(resolved_in_scc) < len(scc.nodes):
        chosen: int | None = None
        chosen_kind: str = ""
        chosen_seed_port: str | None = None

        # Priority 1: Linear node whose incoming source pose is resolved.
        for nid in scc.nodes:
            if nid in resolved_in_scc:
                continue
            obj = nodes_by_id[nid]
            if isinstance(obj, BeamSplitter):
                continue
            inc = in_edges.get(nid, {})
            if "in" not in inc:
                raise SystemValidationError([f"Graph node {obj!r} has no incoming connection."])
            edge_in = inc["in"]
            if (edge_in.src_id, edge_in.src_port) in port_out_pose:
                chosen, chosen_kind = nid, "linear"
                break

        # Priority 2: BeamSplitter whose ALL incoming edges have resolved sources.
        if chosen is None:
            for nid in scc.nodes:
                if nid in resolved_in_scc:
                    continue
                obj = nodes_by_id[nid]
                if not isinstance(obj, BeamSplitter) or not _paired_ready(obj):
                    continue
                inc = in_edges.get(nid, {})
                if inc and all((e.src_id, e.src_port) in port_out_pose for e in inc.values()):
                    chosen, chosen_kind = nid, "bs_all"
                    break

        # Priority 3: BeamSplitter with at least one resolved incoming edge (preferring external entries).
        if chosen is None:
            fallback_seed: tuple[int, str] | None = None
            for nid in scc.nodes:
                if nid in resolved_in_scc:
                    continue
                obj = nodes_by_id[nid]
                if not isinstance(obj, BeamSplitter) or not _paired_ready(obj):
                    continue
                inc = in_edges.get(nid, {})
                for port_name in ("in_a", "in_b"):
                    edge = inc.get(port_name)
                    if edge is not None and (edge.src_id, edge.src_port) in port_out_pose:
                        if edge.src_id not in scc_set:
                            chosen, chosen_kind, chosen_seed_port = nid, "bs_seed", port_name
                            break
                        if fallback_seed is None:
                            fallback_seed = (nid, port_name)
                if chosen is not None:
                    break
            if chosen is None and fallback_seed is not None:
                chosen, chosen_kind, chosen_seed_port = fallback_seed[0], "bs_seed", fallback_seed[1]

        if chosen is None:
            raise SystemValidationError([
                "Optical graph contains a cycle that cannot be resolved from any incoming source."
            ])

        if chosen_kind == "linear":
            resolve_linear_fn(chosen)
        elif chosen_kind == "bs_all":
            resolve_bs_fn(chosen, None)
            for pname in in_edges.get(chosen, {}):
                validated_ports.add((chosen, pname))
        else:
            resolve_bs_fn(chosen, chosen_seed_port)
            assert chosen_seed_port is not None
            validated_ports.add((chosen, chosen_seed_port))

        resolved_in_scc.add(chosen)

        for bs_id in tuple(resolved_in_scc):
            if not isinstance(nodes_by_id[bs_id], BeamSplitter):
                continue
            rbs = resolved_bs[bs_id]
            for pname, edge in list(in_edges.get(bs_id, {}).items()):
                if (bs_id, pname) in validated_ports:
                    continue
                if (edge.src_id, edge.src_port) in port_out_pose:
                    _validate_back_edge_closure(
                        bs_id, pname, edge, rbs, port_out_pose, in_edges, bindings
                    )
                    validated_ports.add((bs_id, pname))


# ---------------------------------------------------------------------------
# Modal overlap projection (envelope-free Gauss-Hermite, pure xp)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _gh_nodes_weights(n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    xi, w = np.polynomial.hermite.hermgauss(int(n_quad))
    return xi, w


def _hermite_norm_poly(max_order: int, xi_arg: Any) -> Any:
    """Evaluate normalized Hermite polynomials ``H_m(xi) / sqrt(2^m m! sqrt(pi))`` without exponentials."""
    p0 = 0.0 * xi_arg + (math.pi ** -0.25)
    if max_order == 0:
        return xp.expand_dims(p0, axis=0)
    p1 = math.sqrt(2.0) * xi_arg * p0
    polys = [p0, p1]
    prev2, prev1 = p0, p1
    for n in range(1, max_order):
        nxt = math.sqrt(2.0 / (n + 1)) * xi_arg * prev1 - math.sqrt(n / (n + 1)) * prev2
        polys.append(nxt)
        prev2, prev1 = prev1, nxt
    return xp.stack(polys, axis=0)


def _hg_overlap_1d(q_out: Any, q_dst: Any, k: Any, n_modes: int, n_quad: int = 24) -> Any:
    """Exact 1D HG overlap ``O[m', m] = <v_m'(q_dst) | u_m(q_out)>`` via combined-width GH quadrature."""
    max_ord = n_modes - 1
    n_q = max(int(n_quad), max_ord + 8)
    xi_np, w_np = _gh_nodes_weights(n_q)
    xi = xp.asarray(xi_np)
    w_q = xp.asarray(w_np)

    w_dst, inv_r_dst = _beam_w_and_inv_r(q_dst, k)
    w_out, inv_r_out = _beam_w_and_inv_r(q_out, k)
    w_eff = xp.sqrt(2.0 / (1.0 / (w_dst * w_dst) + 1.0 / (w_out * w_out)))
    x_q = (w_eff / math.sqrt(2.0)) * xi

    phi_dst = _hermite_norm_poly(max_ord, (math.sqrt(2.0) / w_dst) * x_q)
    phi_out = _hermite_norm_poly(max_ord, (math.sqrt(2.0) / w_out) * x_q)
    scale = w_eff / xp.sqrt(w_dst * w_out)
    weight = scale * w_q * xp.exp(0.5j * k * (inv_r_out - inv_r_dst) * x_q * x_q)
    return xp.einsum("aq,bq,q->ab", phi_dst, phi_out, weight)


def _gaussian_to_modal(g: GaussianBeam, max_order: int = 6) -> ModalBeam:
    """Promote an on-axis, non-rotated ``GaussianBeam`` to an energy-equivalent ``ModalBeam``."""
    try:
        c_np = np.asarray(_unwrap_primal(g.centroid))
        if np.max(np.abs(c_np)) > 1e-9:
            raise SystemValidationError([
                "Cannot promote off-axis GaussianBeam (nonzero centroid) to ModalBeam in cyclic cavity."
            ])
        q_np = np.asarray(_unwrap_primal(g.Q_inv))
        if abs(complex(q_np[0, 1])) > 1e-9 or abs(complex(q_np[1, 0])) > 1e-9:
            raise SystemValidationError([
                "Cannot promote rotated astigmatic GaussianBeam (nonzero off-diagonal Q_inv) "
                "to ModalBeam in cyclic cavity."
            ])
    except (*tracing_errors(), TypeError, ValueError):
        pass

    # g.amplitude already incorporates accumulated exp(d_log_a) from upstream propagation;
    # scale by sqrt(pi / (2 * sqrt(det M_I))) so ModalBeam.power equals GaussianBeam.power.
    M_I = g._intensity_matrix()
    det_M_I = M_I[0, 0] * M_I[1, 1] - M_I[0, 1] * M_I[1, 0]
    amp_scale = xp.sqrt(np.pi / (2.0 * xp.sqrt(det_M_I)))
    c00 = g.amplitude * amp_scale
    e00 = np.zeros((max_order + 1, max_order + 1), dtype=complex)
    e00[0, 0] = 1.0 + 0.0j
    coeffs = xp.asarray(e00) * c00
    qx = 1.0 / g.Q_inv[0, 0]
    qy = 1.0 / g.Q_inv[1, 1]
    return _make_numeric_modal(
        basis="hg",
        coeffs=coeffs,
        qx=qx,
        qy=qy,
        opl=g.opl,
        jones=g.jones,
        wavelength=g.wavelength,
        n=g.n,
        frame=g.frame,
        label=g.label,
    )


def _run_stages_quiet(stages: Sequence[CompiledStage], state: OpticalState, values: tuple[Any, ...]) -> OpticalState:
    cur = state
    for stage in stages:
        cur, _ = stage.execute(cur, values)
    return cur


def _assemble_block_matrix(blocks: list[list[Any]], block_dim: int) -> Any:
    if block_dim == 1:
        rows = [xp.stack(row, axis=0) for row in blocks]
        return xp.stack(rows, axis=0)
    rows = [xp.concatenate(row, axis=1) for row in blocks]
    return xp.concatenate(rows, axis=0)


def _assemble_block_vector(vecs: list[Any], block_dim: int) -> Any:
    if block_dim == 1:
        return xp.stack(vecs, axis=0)
    return xp.concatenate(vecs, axis=0)


# ---------------------------------------------------------------------------
# Cyclic SCC compiler & steady-state linear solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _InternalEdgeSpec:
    src_bs_id: int
    src_port: str
    dst_bs_id: int
    dst_port: str
    lin_ids: tuple[int, ...]
    drift_key: tuple[int, str]


@dataclass(frozen=True)
class _ExternalEntrySpec:
    src_id: int
    src_port: str
    dst_bs_id: int
    dst_port: str


def _compile_scc_chains(
    bs_nodes: list[int],
    lin_order: list[int],
    in_edges: dict[int, dict[str, _NormEdge]],
    resolved_linear: Mapping[int, _ResolvedLinearSegment],
    port_out_pose: Mapping[tuple[int, str], tuple[Frame, Node]],
    bindings: dict[Any, Any],
    scc_fam: Any,
    ctx: CompileContext,
    compile_chain_fn: Callable[..., tuple[list[tuple[CompiledStage, Any]], Any]],
    make_ed_fn: Callable[..., ElementData],
    element_data_all: list[ElementData],
    *,
    escalate: bool,
) -> tuple[
    dict[int, list[CompiledStage]],
    dict[tuple[int, str], list[CompiledStage]],
    Any,
]:
    """Compile all linear segments and BS input drifts in an SCC under ``scc_fam``."""
    lin_stages: dict[int, list[CompiledStage]] = {}
    drift_stages: dict[tuple[int, str], list[CompiledStage]] = {}
    out_fam = scc_fam

    for lid in lin_order:
        rlin = resolved_linear[lid]
        stages_with_ir, fam_after = compile_chain_fn(rlin.leaves, scc_fam, ctx, escalate=escalate)
        if fam_after.produces not in (PlaneWave, GaussianBeam, ModalBeam):
            out_fam = fam_after
        lin_stages[lid] = [st for st, _ in stages_with_ir]

    for bs_id in bs_nodes:
        inc = in_edges.get(bs_id, {})
        for pname in ("in_a", "in_b"):
            if pname not in inc:
                continue
            edge = inc[pname]
            if edge.d is None:
                continue
            d_conc = _concrete(edge.d, bindings)
            if d_conc is None or d_conc > 1e-12:
                f0, n0 = port_out_pose[(edge.src_id, edge.src_port)]
                f1 = f0.translated(dz=edge.d)
                sp = Space(d=edge.d, label="_bs_gap")
                ed = make_ed_fn(sp, len(element_data_all), None, None)
                stages_d, fam_after = compile_chain_fn(
                    [(sp, f0, f1, n0, n0, None, ed)],
                    scc_fam,
                    ctx,
                    escalate=escalate,
                )
                if fam_after.produces not in (PlaneWave, GaussianBeam, ModalBeam):
                    out_fam = fam_after
                drift_stages[(bs_id, pname)] = [st for st, _ in stages_d]

    return lin_stages, drift_stages, out_fam


def _compile_scc_port_stages(
    bs_nodes: list[int],
    in_edges: dict[int, dict[str, _NormEdge]],
    port_out_pose: Mapping[tuple[int, str], tuple[Frame, Node]],
    resolved_bs: Mapping[int, _ResolvedBS],
    bindings: dict[Any, Any],
    fam: Any,
    ctx: CompileContext,
    splitter_port_stages_fn: Callable[..., list[CompiledStage]],
) -> dict[tuple[int, str, str], list[CompiledStage]]:
    """Compile splitter port mirroring/projection stages for every incoming port in an SCC."""
    ports: dict[tuple[int, str, str], list[CompiledStage]] = {}
    if fam.produces is not GaussianBeam:
        return ports
    for bs_id in bs_nodes:
        inc = in_edges.get(bs_id, {})
        rbs = resolved_bs[bs_id]
        for pname in ("in_a", "in_b"):
            if pname not in inc:
                continue
            edge = inc[pname]
            f_in, n_in = port_out_pose[(edge.src_id, edge.src_port)]
            if edge.d is not None:
                f_in = f_in.translated(dz=edge.d)
            for out_port, f_out, reflect in (
                ("transmitted", rbs.frame_t, pname == "in_b"),
                ("reflected", rbs.frame_r, pname == "in_a"),
            ):
                ports[(bs_id, pname, out_port)] = splitter_port_stages_fn(
                    fam,
                    f_in,
                    rbs.frame,
                    f_out,
                    n_in,
                    reflect=reflect,
                    ctx=ctx,
                    bindings=bindings,
                )
    return ports


def _apply_port_stages(
    ports_map: Mapping[tuple[int, str, str], Sequence[CompiledStage]],
    bs_id: int,
    in_port: str,
    out_port: str,
    state: OpticalState,
    values: tuple[Any, ...],
    fallback_frame: Frame,
) -> OpticalState:
    stages = ports_map.get((bs_id, in_port, out_port), ())
    if stages:
        return _run_stages_quiet(stages, state, values)
    return replace(state, frame=fallback_frame)


def _validate_entry_consistency(entries: Sequence[OpticalState], family_kind: str) -> None:
    """Validate that all external entries entering a cyclic SCC share consistent mode parameters."""
    ref = entries[0]
    for st in entries[1:]:
        if not _arrays_close_concrete(st.wavelength, ref.wavelength, rtol=1e-6, atol=1e-15):
            raise SystemValidationError([
                "External sources entering a cyclic optical cavity must share the same wavelength."
            ])
        if not _arrays_close_concrete(st.n, ref.n, rtol=1e-6, atol=1e-12):
            raise SystemValidationError([
                "External sources entering a cyclic optical cavity must share the same ambient refractive index."
            ])
        if family_kind == "plane_wave":
            assert isinstance(st, PlaneWave) and isinstance(ref, PlaneWave)
            if not (
                _arrays_close_concrete(st.kx, ref.kx, rtol=1e-6, atol=1e-9)
                and _arrays_close_concrete(st.ky, ref.ky, rtol=1e-6, atol=1e-9)
            ):
                raise SystemValidationError([
                    "PlaneWave sources entering a cyclic optical cavity must share the same (kx, ky) wavevector."
                ])
        elif family_kind == "modal":
            assert isinstance(st, ModalBeam) and isinstance(ref, ModalBeam)
            if st.coeffs.shape != ref.coeffs.shape:
                raise SystemValidationError([
                    f"ModalBeam sources entering a cyclic cavity must have matching coeffs shapes; "
                    f"got {st.coeffs.shape} vs {ref.coeffs.shape}."
                ])


def compile_cyclic_scc(
    scc: SCC,
    nodes_by_id: Mapping[int, Any],
    in_edges: dict[int, dict[str, _NormEdge]],
    bindings: dict[Any, Any],
    port_out_pose: Mapping[tuple[int, str], tuple[Frame, Node]],
    resolved_linear: Mapping[int, _ResolvedLinearSegment],
    resolved_bs: Mapping[int, _ResolvedBS],
    ctx: CompileContext,
    node_out_family: dict[tuple[int, str], Any],
    node_out_coherence: dict[tuple[int, str], frozenset[Any]],
    compiled_linear: dict[int, list[CompiledStage]],
    compiled_edge_drifts: dict[tuple[int, str], list[CompiledStage]],
    compiled_bs: dict[int, Any],
    element_data_all: list[ElementData],
    compile_chain_fn: Callable[..., tuple[list[tuple[CompiledStage, Any]], Any]],
    make_ed_fn: Callable[..., ElementData],
    tag_coherence_fn: Callable[[OpticalState, Any], OpticalState],
    splitter_port_stages_fn: Callable[..., list[CompiledStage]],
    probe_port_states: Mapping[tuple[int, str], OpticalState],
    *,
    escalate: bool,
) -> Callable[[tuple[Any, ...], list[Any], list[Any], list[Any], dict[tuple[int, str], OpticalState | None]], OpticalState | None]:
    """Compile a cyclic SCC and return its steady-state linear-solve runtime executor."""
    scc_set = frozenset(scc.nodes)
    bs_nodes = [nid for nid in scc.nodes if isinstance(nodes_by_id[nid], BeamSplitter)]
    bs_set = frozenset(bs_nodes)
    if not bs_nodes:
        raise SystemValidationError([
            "Optical graph contains a cycle without any BeamSplitter coupler."
        ])

    # Topological order for linear nodes inside SCC (all cycles pass through >= 1 BeamSplitter).
    lin_nodes_set = {nid for nid in scc.nodes if nid not in bs_set}
    lin_order: list[int] = []
    seen_lin: set[int] = set()
    while len(lin_order) < len(lin_nodes_set):
        progressed = False
        for lid in scc.nodes:
            if lid not in lin_nodes_set or lid in seen_lin:
                continue
            edge_in = in_edges[lid]["in"]
            if edge_in.src_id in bs_set or edge_in.src_id in seen_lin or edge_in.src_id not in scc_set:
                lin_order.append(lid)
                seen_lin.add(lid)
                progressed = True
        if not progressed:
            raise SystemValidationError([
                "Optical graph contains an unseeded linear cycle."
            ])

    # Identify external entry edges and internal BS-to-BS edges.
    ext_entries: list[_ExternalEntrySpec] = []
    int_edges: list[_InternalEdgeSpec] = []

    for bs_id in bs_nodes:
        inc = in_edges.get(bs_id, {})
        for pname in ("in_a", "in_b"):
            if pname not in inc:
                continue
            edge = inc[pname]
            if edge.src_id not in scc_set:
                ext_entries.append(_ExternalEntrySpec(edge.src_id, edge.src_port, bs_id, pname))
            else:
                chain: list[int] = []
                cur_id, cur_port = edge.src_id, edge.src_port
                while cur_id not in bs_set:
                    chain.append(cur_id)
                    pe = in_edges[cur_id]["in"]
                    cur_id, cur_port = pe.src_id, pe.src_port
                chain.reverse()
                int_edges.append(
                    _InternalEdgeSpec(cur_id, cur_port, bs_id, pname, tuple(chain), (bs_id, pname))
                )

    # Validate incoming families & coherence groups.
    entry_fams = [node_out_family[(e.src_id, e.src_port)] for e in ext_entries]
    entry_cohs = [node_out_coherence[(e.src_id, e.src_port)] for e in ext_entries]
    for fam in entry_fams:
        if fam.produces not in (PlaneWave, GaussianBeam, ModalBeam):
            raise SystemValidationError([
                f"Cyclic steady-state cavities support PlaneWave, GaussianBeam, and ModalBeam; "
                f"got {fam.produces.__name__} ({fam.name!r})."
            ])

    unique_fams = {fam.produces for fam in entry_fams}
    if len(unique_fams) > 1:
        if escalate and unique_fams == {GaussianBeam, ModalBeam}:
            base_fam = modal_family
        else:
            names = ", ".join(sorted(f.__name__ for f in unique_fams))
            raise SystemValidationError([
                f"Cannot combine incompatible families ({names}) inside a cyclic optical cavity."
            ])
    else:
        base_fam = entry_fams[0]

    merged_coh = frozenset().union(*entry_cohs)
    if len(merged_coh) > 1 and not escalate:
        raise SystemValidationError([
            "Combining distinct coherence groups inside a cyclic optical cavity requires escalate=True."
        ])
    if len(merged_coh) > 1 and base_fam.produces is PlaneWave:
        raise SystemValidationError([
            "Cannot auto-escalate multiple incoherent PlaneWave sources inside a cyclic cavity to a finite Field grid."
        ])

    # Infer modal order from any ModalBeam entry (needed for mixed {GaussianBeam, ModalBeam} escalation).
    promoted_max_order = 6
    for ext in ext_entries:
        st_ext = probe_port_states[(ext.src_id, ext.src_port)]
        if isinstance(st_ext, ModalBeam):
            promoted_max_order = (
                st_ext.coeffs.shape[0] - 1 if st_ext.basis == "hg" else (st_ext.coeffs.shape[1] - 1) // 2
            )
            break

    # Probe Gaussian mode-matching on a temporary CompileContext before committing roots to ctx.
    effective_fam = base_fam
    if base_fam.produces is GaussianBeam:
        probe_ctx = CompileContext(bindings=bindings, ambient_n=ctx.ambient_n)
        needs_modal = False
        try:
            p_lin, p_drift, p_out_fam = _compile_scc_chains(
                bs_nodes, lin_order, in_edges, resolved_linear, port_out_pose,
                bindings, gaussian_family, probe_ctx, compile_chain_fn, make_ed_fn,
                [], escalate=False,
            )
            if p_out_fam.produces is not GaussianBeam:
                needs_modal = True
        except SystemValidationError:
            needs_modal = True

        if not needs_modal:
            p_ports = _compile_scc_port_stages(
                bs_nodes, in_edges, port_out_pose, resolved_bs, bindings,
                gaussian_family, probe_ctx, splitter_port_stages_fn,
            )
            p_values = _eval_program_for_ctx(probe_ctx, bindings)
            port_g_ref: dict[tuple[int, str], GaussianBeam] = {}
            ext_drifted: list[tuple[_ExternalEntrySpec, GaussianBeam]] = []
            for ext in ext_entries:
                st = probe_port_states[(ext.src_id, ext.src_port)]
                assert isinstance(st, GaussianBeam)
                st_d = _run_stages_quiet(p_drift.get((ext.dst_bs_id, ext.dst_port), ()), st, p_values)
                ext_drifted.append((ext, st_d))
                rbs = resolved_bs[ext.dst_bs_id]
                ft_num = rbs.frame_t.numeric(bindings)
                fr_num = rbs.frame_r.numeric(bindings)
                for out_port, f_num in (("transmitted", ft_num), ("reflected", fr_num)):
                    if (ext.dst_bs_id, out_port) not in port_g_ref:
                        out_st = _apply_port_stages(
                            p_ports, ext.dst_bs_id, ext.dst_port, out_port, st_d, p_values, f_num
                        )
                        assert isinstance(out_st, GaussianBeam)
                        port_g_ref[(ext.dst_bs_id, out_port)] = out_st

            changed = True
            while changed:
                changed = False
                for ie in int_edges:
                    src_key = (ie.src_bs_id, ie.src_port)
                    if src_key not in port_g_ref:
                        continue
                    cur = port_g_ref[src_key]
                    for lid in ie.lin_ids:
                        cur = _run_stages_quiet(p_lin[lid], cur, p_values)
                    cur = _run_stages_quiet(p_drift.get(ie.drift_key, ()), cur, p_values)
                    rbs_dst = resolved_bs[ie.dst_bs_id]
                    ft_num = rbs_dst.frame_t.numeric(bindings)
                    fr_num = rbs_dst.frame_r.numeric(bindings)
                    for out_port, f_num in (("transmitted", ft_num), ("reflected", fr_num)):
                        if (ie.dst_bs_id, out_port) not in port_g_ref:
                            out_st = _apply_port_stages(
                                p_ports, ie.dst_bs_id, ie.dst_port, out_port, cur, p_values, f_num
                            )
                            assert isinstance(out_st, GaussianBeam)
                            port_g_ref[(ie.dst_bs_id, out_port)] = out_st
                            changed = True

            # Validate every external entry and every internal edge against port_g_ref.
            for ext, st_d in ext_drifted:
                rbs = resolved_bs[ext.dst_bs_id]
                ft_num = rbs.frame_t.numeric(bindings)
                fr_num = rbs.frame_r.numeric(bindings)
                for out_port, f_num in (("transmitted", ft_num), ("reflected", fr_num)):
                    cand = _apply_port_stages(
                        p_ports, ext.dst_bs_id, ext.dst_port, out_port, st_d, p_values, f_num
                    )
                    ref = port_g_ref[(ext.dst_bs_id, out_port)]
                    if not (
                        _arrays_close_concrete(cand.Q_inv, ref.Q_inv, rtol=1e-4, atol=1e-7)
                        and _arrays_close_concrete(cand.centroid, ref.centroid, rtol=1e-4, atol=1e-7)
                    ):
                        needs_modal = True
                        break
                if needs_modal:
                    break

            if not needs_modal:
                for ie in int_edges:
                    cur = port_g_ref[(ie.src_bs_id, ie.src_port)]
                    for lid in ie.lin_ids:
                        cur = _run_stages_quiet(p_lin[lid], cur, p_values)
                    cur = _run_stages_quiet(p_drift.get(ie.drift_key, ()), cur, p_values)
                    rbs_dst = resolved_bs[ie.dst_bs_id]
                    ft_num = rbs_dst.frame_t.numeric(bindings)
                    fr_num = rbs_dst.frame_r.numeric(bindings)
                    for out_port, f_num in (("transmitted", ft_num), ("reflected", fr_num)):
                        cand = _apply_port_stages(
                            p_ports, ie.dst_bs_id, ie.dst_port, out_port, cur, p_values, f_num
                        )
                        ref = port_g_ref[(ie.dst_bs_id, out_port)]
                        if not (
                            _arrays_close_concrete(cand.Q_inv, ref.Q_inv, rtol=1e-4, atol=1e-7)
                            and _arrays_close_concrete(cand.centroid, ref.centroid, rtol=1e-4, atol=1e-7)
                        ):
                            needs_modal = True
                            break
                    if needs_modal:
                        break

        if needs_modal:
            if not escalate:
                raise SystemValidationError([
                    "GaussianBeam round-trip Q_inv or centroid is not preserved in this cyclic cavity. "
                    "Use a mode-matched cavity, ModalBeam, or pass escalate=True."
                ])
            effective_fam = modal_family

    escalated_from_gaussian = (GaussianBeam in unique_fams) and (effective_fam.produces is ModalBeam)

    # Compile all linear nodes, BS input drifts, and BSs onto the real CompileContext.
    scc_lin, scc_drifts, scc_out_fam = _compile_scc_chains(
        bs_nodes, lin_order, in_edges, resolved_linear, port_out_pose,
        bindings, effective_fam, ctx, compile_chain_fn, make_ed_fn,
        element_data_all, escalate=escalate,
    )
    if scc_out_fam.produces not in (PlaneWave, GaussianBeam, ModalBeam):
        raise SystemValidationError([
            f"Element inside cyclic cavity escalated to unsupported family {scc_out_fam.name!r}."
        ])

    compiled_linear.update(scc_lin)
    compiled_edge_drifts.update(scc_drifts)
    scc_ports = _compile_scc_port_stages(
        bs_nodes, in_edges, port_out_pose, resolved_bs, bindings,
        effective_fam, ctx, splitter_port_stages_fn,
    )

    for bs_id in bs_nodes:
        obj = nodes_by_id[bs_id]
        assert isinstance(obj, BeamSplitter)
        rbs = resolved_bs[bs_id]
        bs_slots = obj.register_roots(ctx)
        ft_slots = rbs.frame_t.register_roots(ctx)
        fr_slots = rbs.frame_r.register_roots(ctx)
        compiled_bs[bs_id] = (obj, bs_slots, rbs.frame_t, ft_slots, rbs.frame_r, fr_slots, rbs.probe_index)

    def _run_internal_edge(ie: _InternalEdgeSpec, state: OpticalState, values: tuple[Any, ...]) -> OpticalState:
        cur = state
        for lid in ie.lin_ids:
            cur = _run_stages_quiet(compiled_linear[lid], cur, values)
        return _run_stages_quiet(compiled_edge_drifts.get(ie.drift_key, ()), cur, values)

    # Probe compiled SCC on initial parameter values to determine polarization / modal basis settings.
    init_values = _eval_program_for_ctx(ctx, bindings)

    def _prepare_entry_state(st: OpticalState) -> OpticalState:
        if escalated_from_gaussian and isinstance(st, GaussianBeam):
            return _gaussian_to_modal(st, max_order=promoted_max_order)
        return st

    probed_entries = [
        _run_stages_quiet(
            scc_drifts.get((ext.dst_bs_id, ext.dst_port), ()),
            _prepare_entry_state(probe_port_states[(ext.src_id, ext.src_port)]),
            init_values,
        )
        for ext in ext_entries
    ]
    family_kind = (
        "plane_wave" if effective_fam.produces is PlaneWave
        else ("gaussian" if effective_fam.produces is GaussianBeam else "modal")
    )
    if family_kind == "modal" and escalated_from_gaussian:
        probed_entries = [
            st.to_basis("hg") if isinstance(st, ModalBeam) and st.basis == "lg" else st
            for st in probed_entries
        ]
    _validate_entry_consistency(probed_entries, family_kind)

    use_jones = False
    modal_basis: str = "hg"
    modal_shape: tuple[int, int] = (1, 1)
    modal_has_jones = False

    if family_kind == "plane_wave":
        use_jones = any(getattr(st, "jones", None) is not None for st in probed_entries)
        if not use_jones:
            pw0 = probed_entries[0]
            assert isinstance(pw0, PlaneWave)
            for ie in int_edges:
                f_src, n_src = port_out_pose[(ie.src_bs_id, ie.src_port)]
                st_p = _make_numeric_plane_wave(
                    kx=pw0.kx, ky=pw0.ky, amplitude=1.0 + 0j, jones=None,
                    carrier=0.0, wavelength=pw0.wavelength,
                    n=_eval_node_or_val(n_src, bindings), frame=f_src.numeric(bindings),
                )
                if getattr(_run_internal_edge(ie, st_p, init_values), "jones", None) is not None:
                    use_jones = True
                    break
        block_dim = 2 if use_jones else 1

    elif family_kind == "gaussian":
        use_jones = any(getattr(st, "jones", None) is not None for st in probed_entries)
        if not use_jones:
            g0 = probed_entries[0]
            assert isinstance(g0, GaussianBeam)
            for ie in int_edges:
                f_src, n_src = port_out_pose[(ie.src_bs_id, ie.src_port)]
                st_p = replace(
                    g0, amplitude=1.0 + 0j, log_a=0.0j, opl=0.0, jones=None,
                    n=_eval_node_or_val(n_src, bindings), frame=f_src.numeric(bindings),
                )
                if getattr(_run_internal_edge(ie, st_p, init_values), "jones", None) is not None:
                    use_jones = True
                    break
        block_dim = 2 if use_jones else 1

    else:
        m0 = probed_entries[0]
        assert isinstance(m0, ModalBeam)
        modal_basis = "hg" if escalated_from_gaussian else m0.basis
        modal_shape = tuple(m0.coeffs.shape)
        if modal_basis == "lg":
            for ie in int_edges:
                f_src, n_src = port_out_pose[(ie.src_bs_id, ie.src_port)]
                st_p: OpticalState = replace(
                    m0, opl=0.0, jones=None,
                    n=_eval_node_or_val(n_src, bindings), frame=f_src.numeric(bindings),
                )
                out_p = _run_internal_edge(ie, st_p, init_values)
                assert isinstance(out_p, ModalBeam)
                if out_p.basis == "hg":
                    modal_basis = "hg"
                    modal_shape = tuple(out_p.coeffs.shape)
                    break

        modal_has_jones = any(getattr(st, "jones", None) is not None for st in probed_entries)
        if not modal_has_jones:
            for ie in int_edges:
                f_src, n_src = port_out_pose[(ie.src_bs_id, ie.src_port)]
                st_p = replace(
                    m0, opl=0.0, jones=None,
                    n=_eval_node_or_val(n_src, bindings), frame=f_src.numeric(bindings),
                )
                if modal_basis == "hg" and st_p.basis == "lg":
                    st_p = st_p.to_basis("hg")
                if getattr(_run_internal_edge(ie, st_p, init_values), "jones", None) is not None:
                    modal_has_jones = True
                    break

        n_modes = modal_shape[0] * modal_shape[1]
        block_dim = (2 * n_modes) if modal_has_jones else n_modes

    # Cache concrete grid width for incoherent multi-source Field escalation under tracing.
    cached_field_width: list[tuple[float, float] | None] = [None]
    if len(merged_coh) > 1 and family_kind != "plane_wave":
        try:
            h0 = probed_entries[0].grid_hint()  # type: ignore[attr-defined]
            cached_field_width[0] = (h0.x_bounds[1] - h0.x_bounds[0], h0.y_bounds[1] - h0.y_bounds[0])
        except (*tracing_errors(), TypeError, ValueError):
            pass

    out_fam_for_downstream = field_family if (len(merged_coh) > 1 and escalate) else effective_fam
    for bs_id in bs_nodes:
        for pname in ("transmitted", "reflected"):
            node_out_family[(bs_id, pname)] = out_fam_for_downstream
            node_out_coherence[(bs_id, pname)] = merged_coh
    for lid in lin_order:
        node_out_family[(lid, "out")] = out_fam_for_downstream
        node_out_coherence[(lid, "out")] = merged_coh

    port_list = [(bs_id, p) for bs_id in bs_nodes for p in ("transmitted", "reflected")]
    port_idx = {key: idx for idx, key in enumerate(port_list)}
    n_ports = len(port_list)
    sys_dim = n_ports * block_dim

    def scc_runner(
        values: tuple[Any, ...],
        probe_before: list[Any],
        probe_after: list[Any],
        probe_diagnostics: list[Any],
        port_states: dict[tuple[int, str], OpticalState | None],
    ) -> OpticalState | None:
        # 1. Fetch & drift-propagate external entries, group by coherence_id.
        entries_by_cid: dict[Any, list[tuple[int, str, OpticalState]]] = {}
        entry_modes_by_port: dict[tuple[int, str], list[OpticalState]] = {}
        cid_order: list[Any] = []
        all_entry_states: list[tuple[int, str, OpticalState]] = []

        for ext in ext_entries:
            st = port_states.get((ext.src_id, ext.src_port))
            if st is None:
                continue
            cid = getattr(st, "coherence_id", 0)
            st = _prepare_entry_state(st)
            if family_kind == "modal" and modal_basis == "hg" and isinstance(st, ModalBeam) and st.basis == "lg":
                st = st.to_basis("hg")
            st_d = _run_stages_quiet(compiled_edge_drifts.get((ext.dst_bs_id, ext.dst_port), ()), st, values)
            if cid not in entries_by_cid:
                entries_by_cid[cid] = []
                cid_order.append(cid)
            entries_by_cid[cid].append((ext.dst_bs_id, ext.dst_port, st_d))
            entry_modes_by_port.setdefault((ext.dst_bs_id, ext.dst_port), []).append(st_d)
            all_entry_states.append((ext.dst_bs_id, ext.dst_port, st_d))

        if not all_entry_states:
            return None

        primary_entry = all_entry_states[0][2]

        # 2. Propagate reference probe state along SCC spanning tree to get per-port frames/n/Q_inv/qx/qy.
        port_ref: dict[tuple[int, str], OpticalState] = {}
        for bs_id, dst_port, st_d in all_entry_states:
            _, _, ft, ft_slots, fr, fr_slots, _ = compiled_bs[bs_id]
            ft_num = ft.with_values(ft_slots, values)
            fr_num = fr.with_values(fr_slots, values)
            for out_port, f_num in (("transmitted", ft_num), ("reflected", fr_num)):
                if (bs_id, out_port) not in port_ref:
                    port_ref[(bs_id, out_port)] = (
                        _apply_port_stages(scc_ports, bs_id, dst_port, out_port, st_d, values, f_num)
                        if family_kind == "gaussian"
                        else replace(st_d, frame=f_num)
                    )

        changed = True
        while changed:
            changed = False
            for ie in int_edges:
                src_key = (ie.src_bs_id, ie.src_port)
                if src_key not in port_ref:
                    continue
                if (ie.dst_bs_id, "transmitted") in port_ref and (ie.dst_bs_id, "reflected") in port_ref:
                    continue
                cur = _run_internal_edge(ie, port_ref[src_key], values)
                _, _, ft, ft_slots, fr, fr_slots, _ = compiled_bs[ie.dst_bs_id]
                ft_num = ft.with_values(ft_slots, values)
                fr_num = fr.with_values(fr_slots, values)
                for out_port, f_num in (("transmitted", ft_num), ("reflected", fr_num)):
                    if (ie.dst_bs_id, out_port) not in port_ref:
                        port_ref[(ie.dst_bs_id, out_port)] = (
                            _apply_port_stages(scc_ports, ie.dst_bs_id, ie.dst_port, out_port, cur, values, f_num)
                            if family_kind == "gaussian"
                            else replace(cur, frame=f_num)
                        )
                        changed = True

        # 3. Extract (block_dim, block_dim) linear transfer matrix T for each internal edge & output port.
        edge_blocks: dict[tuple[int, str, int, str], tuple[Any, Any]] = {}
        wl_ref = primary_entry.wavelength
        k_vac = (2.0 * np.pi) / wl_ref

        if family_kind == "plane_wave":
            assert isinstance(primary_entry, PlaneWave)
            c_ref = primary_entry.carrier
            for ie in int_edges:
                ref_src = port_ref[(ie.src_bs_id, ie.src_port)]
                assert isinstance(ref_src, PlaneWave)
                if not use_jones:
                    unit_pw = _make_numeric_plane_wave(
                        kx=ref_src.kx, ky=ref_src.ky, amplitude=1.0 + 0j, jones=None,
                        carrier=0.0, wavelength=wl_ref, n=ref_src.n, frame=ref_src.frame,
                    )
                    out = _run_internal_edge(ie, unit_pw, values)
                    assert isinstance(out, PlaneWave)
                    phasor, _ = reduced_phasor(out.carrier, 0.0)
                    T_blk = out.amplitude * phasor
                else:
                    cols: list[Any] = []
                    for j_vec in (
                        xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])),
                        xp.asarray(np.array([0.0 + 0j, 1.0 + 0j])),
                    ):
                        unit_pw = _make_numeric_plane_wave(
                            kx=ref_src.kx, ky=ref_src.ky, amplitude=1.0 + 0j, jones=j_vec,
                            carrier=0.0, wavelength=wl_ref, n=ref_src.n, frame=ref_src.frame,
                        )
                        out = _run_internal_edge(ie, unit_pw, values)
                        assert isinstance(out, PlaneWave)
                        phasor, _ = reduced_phasor(out.carrier, 0.0)
                        j_out = xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])) if out.jones is None else out.jones
                        cols.append((out.amplitude * phasor) * j_out)
                    T_blk = xp.stack(cols, axis=1)
                edge_blocks[(ie.src_bs_id, ie.src_port, ie.dst_bs_id, ie.dst_port)] = (T_blk, T_blk)

        elif family_kind == "gaussian":
            assert isinstance(primary_entry, GaussianBeam)
            opl_ref = primary_entry.opl
            for ie in int_edges:
                ref_src = port_ref[(ie.src_bs_id, ie.src_port)]
                assert isinstance(ref_src, GaussianBeam)
                _, _, ft, ft_slots, fr, fr_slots, _ = compiled_bs[ie.dst_bs_id]
                ft_num = ft.with_values(ft_slots, values)
                fr_num = fr.with_values(fr_slots, values)
                if not use_jones:
                    unit_g = replace(ref_src, amplitude=1.0 + 0j, log_a=0.0j, opl=0.0, jones=None)
                    cur = _run_internal_edge(ie, unit_g, values)
                    out_t = _apply_port_stages(scc_ports, ie.dst_bs_id, ie.dst_port, "transmitted", cur, values, ft_num)
                    out_r = _apply_port_stages(scc_ports, ie.dst_bs_id, ie.dst_port, "reflected", cur, values, fr_num)
                    assert isinstance(out_t, GaussianBeam) and isinstance(out_r, GaussianBeam)
                    phasor_t, _ = reduced_phasor(k_vac * out_t.opl, 0.0)
                    phasor_r, _ = reduced_phasor(k_vac * out_r.opl, 0.0)
                    T_blk_t = out_t.amplitude * phasor_t
                    T_blk_r = out_r.amplitude * phasor_r
                else:
                    cols_t: list[Any] = []
                    cols_r: list[Any] = []
                    for j_vec in (
                        xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])),
                        xp.asarray(np.array([0.0 + 0j, 1.0 + 0j])),
                    ):
                        unit_g = replace(ref_src, amplitude=1.0 + 0j, log_a=0.0j, opl=0.0, jones=j_vec)
                        cur = _run_internal_edge(ie, unit_g, values)
                        for out_port, f_num, cols_out in (
                            ("transmitted", ft_num, cols_t),
                            ("reflected", fr_num, cols_r),
                        ):
                            out_p = _apply_port_stages(
                                scc_ports, ie.dst_bs_id, ie.dst_port, out_port, cur, values, f_num
                            )
                            assert isinstance(out_p, GaussianBeam)
                            phasor, _ = reduced_phasor(k_vac * out_p.opl, 0.0)
                            j_out = xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])) if out_p.jones is None else out_p.jones
                            cols_out.append((out_p.amplitude * phasor) * j_out)
                    T_blk_t = xp.stack(cols_t, axis=1)
                    T_blk_r = xp.stack(cols_r, axis=1)
                edge_blocks[(ie.src_bs_id, ie.src_port, ie.dst_bs_id, ie.dst_port)] = (T_blk_t, T_blk_r)

        else:
            assert isinstance(primary_entry, ModalBeam)
            opl_ref = primary_entry.opl
            M_rows, N_cols = modal_shape
            n_modes = M_rows * N_cols
            for ie in int_edges:
                ref_src = port_ref[(ie.src_bs_id, ie.src_port)]
                ref_dst = port_ref[(ie.dst_bs_id, "transmitted")]
                assert isinstance(ref_src, ModalBeam) and isinstance(ref_dst, ModalBeam)
                k_med = 2.0 * np.pi * ref_dst.n / wl_ref
                same_q = (
                    _arrays_close_concrete(ref_src.qx, ref_dst.qx, rtol=1e-6, atol=1e-9)
                    and _arrays_close_concrete(ref_src.qy, ref_dst.qy, rtol=1e-6, atol=1e-9)
                )

                def _eval_modal_col(m_flat: int, j_vec: Any | None) -> Any:
                    e_np = np.zeros((M_rows, N_cols), dtype=complex)
                    e_np.ravel()[m_flat] = 1.0 + 0j
                    unit_m = _make_numeric_modal(
                        basis=modal_basis, coeffs=xp.asarray(e_np),
                        qx=ref_src.qx, qy=ref_src.qy, opl=0.0, jones=j_vec,
                        wavelength=wl_ref, n=ref_src.n, frame=ref_src.frame,
                    )
                    out = _run_internal_edge(ie, unit_m, values)
                    assert isinstance(out, ModalBeam)
                    if modal_basis == "hg" and out.basis == "lg":
                        out = out.to_basis("hg")
                    phasor, _ = reduced_phasor(k_vac * out.opl, 0.0)
                    c_out = out.coeffs * phasor
                    out_matches_dst = same_q and (
                        _arrays_close_concrete(out.qx, ref_dst.qx, rtol=1e-6, atol=1e-9)
                        and _arrays_close_concrete(out.qy, ref_dst.qy, rtol=1e-6, atol=1e-9)
                    )
                    if not out_matches_dst:
                        if modal_basis == "lg":
                            c_hg = convert_lg_to_hg(c_out)
                            n_hg = c_hg.shape[0]
                            Ox = _hg_overlap_1d(out.qx, ref_dst.qx, k_med, n_hg)
                            Oy = _hg_overlap_1d(out.qy, ref_dst.qy, k_med, n_hg)
                            c_out = convert_hg_to_lg(xp.dot(Ox, xp.dot(c_hg, Oy.T)))
                        else:
                            Ox = _hg_overlap_1d(out.qx, ref_dst.qx, k_med, M_rows)
                            Oy = _hg_overlap_1d(out.qy, ref_dst.qy, k_med, N_cols)
                            c_out = xp.dot(Ox, xp.dot(c_out, Oy.T))
                    c_flat = xp.reshape(c_out, (n_modes,))
                    if not modal_has_jones:
                        return c_flat
                    j_out = xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])) if out.jones is None else out.jones
                    return xp.concatenate([c_flat * j_out[0], c_flat * j_out[1]], axis=0)

                if not modal_has_jones:
                    cols = [_eval_modal_col(m_idx, None) for m_idx in range(n_modes)]
                else:
                    cols = [
                        _eval_modal_col(m_idx, j_vec)
                        for j_vec in (
                            xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])),
                            xp.asarray(np.array([0.0 + 0j, 1.0 + 0j])),
                        )
                        for m_idx in range(n_modes)
                    ]
                T_blk_m = xp.stack(cols, axis=1)
                edge_blocks[(ie.src_bs_id, ie.src_port, ie.dst_bs_id, ie.dst_port)] = (T_blk_m, T_blk_m)

        # 4. Assemble block matrix M of shape (sys_dim, sys_dim).
        zero_blk = 0.0 + 0.0j if block_dim == 1 else np.zeros((block_dim, block_dim), dtype=complex)
        blocks: list[list[Any]] = [[zero_blk for _ in range(n_ports)] for _ in range(n_ports)]

        bs_coeffs: dict[int, tuple[Any, Any, Any, Any]] = {}
        for bs_id in bs_nodes:
            bs_el, bs_slots, *_ = compiled_bs[bs_id]
            bs_coeffs[bs_id] = bs_el.with_values(bs_slots, values).scattering_coefficients()

        for ie in int_edges:
            T_blk_t, T_blk_r = edge_blocks[(ie.src_bs_id, ie.src_port, ie.dst_bs_id, ie.dst_port)]
            t_a, r_ab, r_ba, t_b = bs_coeffs[ie.dst_bs_id]
            c_col = port_idx[(ie.src_bs_id, ie.src_port)]
            row_t = port_idx[(ie.dst_bs_id, "transmitted")]
            row_r = port_idx[(ie.dst_bs_id, "reflected")]
            w_t, w_r = (t_a, r_ba) if ie.dst_port == "in_a" else (r_ab, t_b)
            blocks[row_t][c_col] = blocks[row_t][c_col] + w_t * T_blk_t
            blocks[row_r][c_col] = blocks[row_r][c_col] + w_r * T_blk_r

        M_mat = _assemble_block_matrix(blocks, block_dim)
        A_mat = np.eye(sys_dim, dtype=complex) - M_mat

        # 5. Assemble RHS vector(s) B per coherence_id and solve (I - M) a = b.
        def _entry_to_vec(st: OpticalState) -> Any:
            if family_kind == "plane_wave":
                assert isinstance(st, PlaneWave)
                phasor, _ = reduced_phasor(st.carrier, c_ref)
                amp = st.amplitude * phasor
                if not use_jones:
                    return amp
                j_v = xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])) if st.jones is None else st.jones
                return amp * j_v
            if family_kind == "gaussian":
                assert isinstance(st, GaussianBeam)
                phasor, _ = reduced_phasor(k_vac * st.opl, k_vac * opl_ref)
                amp = st.amplitude * phasor
                if not use_jones:
                    return amp
                j_v = xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])) if st.jones is None else st.jones
                return amp * j_v
            assert isinstance(st, ModalBeam)
            phasor, _ = reduced_phasor(k_vac * st.opl, k_vac * opl_ref)
            c_flat = xp.reshape(st.coeffs * phasor, (modal_shape[0] * modal_shape[1],))
            if not modal_has_jones:
                return c_flat
            j_v = xp.asarray(np.array([1.0 + 0j, 0.0 + 0j])) if st.jones is None else st.jones
            return xp.concatenate([c_flat * j_v[0], c_flat * j_v[1]], axis=0)

        zero_vec = 0.0 + 0.0j if block_dim == 1 else np.zeros((block_dim,), dtype=complex)
        b_cols: list[Any] = []
        for cid in cid_order:
            b_vecs = [zero_vec for _ in range(n_ports)]
            for bs_id, dst_port, st_d in entries_by_cid[cid]:
                t_a, r_ab, r_ba, t_b = bs_coeffs[bs_id]
                row_t = port_idx[(bs_id, "transmitted")]
                row_r = port_idx[(bs_id, "reflected")]
                w_t, w_r = (t_a, r_ba) if dst_port == "in_a" else (r_ab, t_b)
                if family_kind == "gaussian":
                    _, _, ft, ft_slots, fr, fr_slots, _ = compiled_bs[bs_id]
                    st_t = _apply_port_stages(
                        scc_ports, bs_id, dst_port, "transmitted", st_d, values, ft.with_values(ft_slots, values)
                    )
                    st_r = _apply_port_stages(
                        scc_ports, bs_id, dst_port, "reflected", st_d, values, fr.with_values(fr_slots, values)
                    )
                    b_vecs[row_t] = b_vecs[row_t] + w_t * _entry_to_vec(st_t)
                    b_vecs[row_r] = b_vecs[row_r] + w_r * _entry_to_vec(st_r)
                else:
                    v_in = _entry_to_vec(st_d)
                    b_vecs[row_t] = b_vecs[row_t] + w_t * v_in
                    b_vecs[row_r] = b_vecs[row_r] + w_r * v_in
            b_cols.append(_assemble_block_vector(b_vecs, block_dim))

        B_solve = b_cols[0] if len(cid_order) == 1 else xp.stack(b_cols, axis=1)

        # Concrete singularity / ill-conditioning check (skipped under JAX/CasADi symbolic tracing).
        try:
            A_np = np.asarray(_unwrap_primal(A_mat))
            B_np = np.asarray(_unwrap_primal(B_solve))
        except (*tracing_errors(), TypeError, ValueError):
            A_np = None
            B_np = None

        if A_np is not None and B_np is not None and A_np.dtype != object and B_np.dtype != object:
            try:
                sol_np = np.linalg.solve(A_np, B_np)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Steady-state cavity linear system (I - M) is singular "
                    "(e.g. lossless exact resonance or decoupled loop)."
                ) from exc
            if not np.all(np.isfinite(sol_np)) or np.linalg.cond(A_np) > 1e14:
                raise ValueError(
                    "Steady-state cavity linear system (I - M) is singular or ill-conditioned "
                    "(e.g. lossless exact resonance or decoupled loop)."
                )

        try:
            A_sol = xp.linalg.solve(A_mat, B_solve)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "Steady-state cavity linear system (I - M) is singular "
                "(e.g. lossless exact resonance or decoupled loop)."
            ) from exc

        a_cols = [A_sol] if len(cid_order) == 1 else [A_sol[:, k] for k in range(len(cid_order))]

        # 6. Reconstruct solved OpticalStates on every BS port for each coherence mode.
        def _vec_to_state(vec: Any, ref_st: OpticalState, cid: Any) -> OpticalState:
            if family_kind == "plane_wave":
                assert isinstance(ref_st, PlaneWave)
                if not use_jones:
                    out_st = replace(ref_st, amplitude=vec, jones=None, carrier=c_ref)
                else:
                    out_st = replace(ref_st, amplitude=1.0 + 0j, jones=vec, carrier=c_ref)
                return tag_coherence_fn(out_st, cid)
            if family_kind == "gaussian":
                assert isinstance(ref_st, GaussianBeam)
                if not use_jones:
                    out_st = replace(ref_st, amplitude=vec, jones=None, opl=opl_ref)
                else:
                    out_st = replace(ref_st, amplitude=1.0 + 0j, jones=vec, opl=opl_ref)
                return tag_coherence_fn(out_st, cid)
            assert isinstance(ref_st, ModalBeam)
            n_modes = modal_shape[0] * modal_shape[1]
            if not modal_has_jones:
                c_out = xp.reshape(vec, modal_shape)
                out_st = _make_numeric_modal(
                    basis=modal_basis, coeffs=c_out, qx=ref_st.qx, qy=ref_st.qy,
                    opl=opl_ref, jones=None, wavelength=wl_ref,
                    n=ref_st.n, frame=ref_st.frame, label=ref_st.label,
                )
            else:
                cx = vec[:n_modes]
                cy = vec[n_modes:]
                try:
                    cx_np = np.asarray(_unwrap_primal(cx))
                    cy_np = np.asarray(_unwrap_primal(cy))
                    if cx_np.dtype != object and cy_np.dtype != object:
                        nx2 = float(np.real(np.vdot(cx_np, cx_np)))
                        ny2 = float(np.real(np.vdot(cy_np, cy_np)))
                        tot_c = nx2 + ny2
                        if tot_c > 1e-24 and nx2 > 0.0 and ny2 > 0.0:
                            cross_sq = float(abs(np.vdot(cx_np, cy_np)) ** 2)
                            if (nx2 * ny2 - cross_sq) > 1e-6 * (tot_c * tot_c):
                                raise ValueError(
                                    "ModalBeam cannot represent non-separable spatially varying polarization "
                                    "(rank-2 vector mode); use uniform polarization or Field."
                                )
                except (*tracing_errors(), TypeError):
                    pass

                nx_sq = xp.real(xp.sum(xp.conj(cx) * cx))
                ny_sq = xp.real(xp.sum(xp.conj(cy) * cy))
                tot_sq = nx_sq + ny_sq
                safe_tot = xp.where(tot_sq > 1e-30, tot_sq, 1.0)
                rx = nx_sq / safe_tot
                ry = ny_sq / safe_tot
                rx_pos = rx > 1e-30
                ry_pos = ry > 1e-30
                jx_mag = xp.where(rx_pos, xp.sqrt(xp.where(rx_pos, rx, 1.0)), 0.0)
                jy_mag = xp.where(ry_pos, xp.sqrt(xp.where(ry_pos, ry, 1.0)), 0.0)
                dot_xy = xp.sum(xp.conj(cx) * cy)
                abs_dot = xp.abs(dot_xy)
                dot_pos = abs_dot > 1e-30
                phase_y = xp.where(dot_pos, dot_xy / xp.where(dot_pos, abs_dot, 1.0), 1.0 + 0j)
                c_comb = xp.reshape(cx * jx_mag + (cy * xp.conj(phase_y)) * jy_mag, modal_shape)
                jones_out = xp.stack([1.0 * jx_mag + 0j, jy_mag * phase_y])
                out_st = _make_numeric_modal(
                    basis=modal_basis, coeffs=c_comb, qx=ref_st.qx, qy=ref_st.qy,
                    opl=opl_ref, jones=jones_out, wavelength=wl_ref,
                    n=ref_st.n, frame=ref_st.frame, label=ref_st.label,
                )
            return tag_coherence_fn(out_st, cid)

        def _combine_coherence_modes(states_k: list[OpticalState]) -> OpticalState:
            if len(states_k) == 1:
                return states_k[0]
            ref_k0 = states_k[0]
            try:
                hint = ref_k0.grid_hint()  # type: ignore[attr-defined]
                width = (hint.x_bounds[1] - hint.x_bounds[0], hint.y_bounds[1] - hint.y_bounds[0])
                cached_field_width[0] = width
            except (*tracing_errors(), TypeError, ValueError):
                width = cached_field_width[0]
                if width is None:
                    raise
            fields = [Field.from_states(sk, width=width, samples=64) for sk in states_k]
            psis = xp.concatenate([f.psi for f in fields], axis=0)
            cids_out = tuple(getattr(sk, "coherence_id", cid) for sk, cid in zip(states_k, cid_order, strict=True))
            return replace(
                fields[0],
                psi=psis,
                coherence_ids=cids_out,
                coherence_id=cids_out[0],
            )

        port_mode_states: dict[tuple[int, str], list[OpticalState]] = {}
        last_state: OpticalState | None = None

        for p_i, (bs_id, out_port) in enumerate(port_list):
            sl = slice(p_i * block_dim, (p_i + 1) * block_dim)
            ref_p = port_ref[(bs_id, out_port)]
            modes_k: list[OpticalState] = []
            for k_idx, cid in enumerate(cid_order):
                vec_k = a_cols[k_idx][p_i] if block_dim == 1 else a_cols[k_idx][sl]
                modes_k.append(_vec_to_state(vec_k, ref_p, cid))
            port_mode_states[(bs_id, out_port)] = modes_k
            st_combined = _combine_coherence_modes(modes_k)
            port_states[(bs_id, out_port)] = st_combined
            last_state = st_combined

        # Run linear nodes inside SCC on all solved steady-state modes to populate port_states and probes.
        for lid in lin_order:
            edge_in = in_edges[lid]["in"]
            in_modes = port_mode_states[(edge_in.src_id, edge_in.src_port)]
            stages_lin = compiled_linear[lid]
            probed_before_k: dict[int, list[OpticalState]] = {
                st.probe_index: [] for st in stages_lin if st.probe_index is not None and st.record_before
            }
            probed_after_k: dict[int, list[OpticalState]] = {
                st.probe_index: [] for st in stages_lin if st.probe_index is not None and st.record_after
            }

            out_modes: list[OpticalState] = []
            for k_idx, st_k in enumerate(in_modes):
                cur = st_k
                cid = cid_order[k_idx]
                for stage in stages_lin:
                    if stage.probe_index is not None and stage.record_before:
                        probed_before_k[stage.probe_index].append(cur)
                    cur, _ = stage.execute(cur, values)
                    cur = tag_coherence_fn(cur, cid) if not isinstance(cur, Field) else cur
                    if stage.probe_index is not None and stage.record_after:
                        probed_after_k[stage.probe_index].append(cur)
                out_modes.append(cur)

            for p_idx, m_list in probed_before_k.items():
                probe_before[p_idx] = _combine_coherence_modes(m_list)
            for p_idx, m_list in probed_after_k.items():
                probe_after[p_idx] = _combine_coherence_modes(m_list)
                probe_diagnostics[p_idx] = Diagnostics(method="steady_state_scc", valid=True)

            port_mode_states[(lid, "out")] = out_modes
            st_combined = _combine_coherence_modes(out_modes)
            port_states[(lid, "out")] = st_combined
            last_state = st_combined

        # Populate BeamSplitter probes inside SCC using per-mode steady-state input & output fields.
        for bs_id in bs_nodes:
            _, _, _, _, _, _, p_idx = compiled_bs[bs_id]
            if p_idx is None:
                continue
            inc = in_edges[bs_id]
            st_in_a: OpticalState | None = None
            st_in_b: OpticalState | None = None
            for pname in ("in_a", "in_b"):
                if pname not in inc:
                    continue
                edge = inc[pname]
                if edge.src_id not in scc_set:
                    modes_in = entry_modes_by_port.get((bs_id, pname), [])
                    st_at = _combine_coherence_modes(modes_in) if modes_in else None
                else:
                    modes_src = port_mode_states[(edge.src_id, edge.src_port)]
                    drift = compiled_edge_drifts.get((bs_id, pname), ())
                    modes_at = [_run_stages_quiet(drift, m, values) for m in modes_src]
                    st_at = _combine_coherence_modes(modes_at)
                if pname == "in_a":
                    st_in_a = st_at
                else:
                    st_in_b = st_at
            probe_before[p_idx] = st_in_a if st_in_a is not None else st_in_b
            probe_after[p_idx] = port_states[(bs_id, "transmitted")]
            probe_diagnostics[p_idx] = Diagnostics(method="steady_state_scc", valid=True)

        return last_state

    return scc_runner
