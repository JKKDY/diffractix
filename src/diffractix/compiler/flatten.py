"""Flatten composites, resolve 3D frames, insert gaps, and track refractive indices."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from diffractix.composites.composite import CompositeElement
from diffractix.core.base import OpticalBase
from diffractix.elements.element import OpticalElement
from diffractix.elements.space import Space
from diffractix.geometry.frame import Frame, _extract_euler_np, _is_fixed_zero
from diffractix.graph import InputNode, Literal, Node, Parameter, clone_ast, evaluate_ast, walk_ast
from diffractix.states.state import OpticalState
from diffractix.system.errors import SystemValidationError
from diffractix.system.info import CallSite, ElementData, Placement
from diffractix.system.symbols import WAVELENGTH


@dataclass(frozen=True)
class ResolvedLeaf:
    """One resolved leaf element (or generated gap) with its 3D frames and media."""

    element: OpticalElement
    frame_in: Frame
    frame_out: Frame
    n_in: Node
    n_out: Node
    probe_index: int | None
    path: tuple[str, ...] | None
    call_site: CallSite | None
    element_data: ElementData


@dataclass(frozen=True)
class ResolvedSystem:
    """Output of ``flatten_and_resolve`` ready for IR construction and compilation."""

    source: OpticalState
    ambient_n: Node
    bindings: dict[Any, Any]
    leaves: tuple[ResolvedLeaf, ...]
    element_data: tuple[ElementData, ...]
    probe_leaves: tuple[ResolvedLeaf, ...]
    constraints: tuple[Any, ...]
    continuity_constraints: tuple[Any, ...]


@dataclass(frozen=True)
class _ExpandedPlacement:
    element: OpticalElement
    placement: Placement
    path: tuple[str, ...] | None
    record_allowed: bool
    is_first_in_placement: bool


def _unwrap(value: Any) -> Any:
    while isinstance(value, InputNode):
        value = value.node
    return value


def _as_node(value: Any) -> Node:
    return value if isinstance(value, Node) else Literal(value)


def _concrete(value: Any, bindings: dict[Any, Any]) -> float | None:
    """Return a concrete float if `value` has no variable parameters or unbound symbols."""
    if not isinstance(value, Node):
        return float(value)
    try:
        if value.has_variable_parameters(bindings):
            return None
        return float(value.evaluate(bindings=bindings))
    except KeyError:
        return None


def _is_zero_value(value: Any, bindings: dict[Any, Any]) -> bool:
    val = _concrete(value, bindings)
    return val is not None and val == 0.0


def _reflect_axis_frame(
    incoming_frame: Frame,
    mirror_frame: Frame,
    bindings: dict[Any, Any],
) -> Frame:
    """Compute outgoing optical-axis Frame after reflection by a mirror at ``mirror_frame``."""
    if (
        _is_fixed_zero(incoming_frame.pitch)
        and _is_fixed_zero(incoming_frame.roll)
        and _is_fixed_zero(mirror_frame.pitch)
        and _is_fixed_zero(mirror_frame.roll)
    ):
        yaw_out = 2.0 * mirror_frame.yaw - incoming_frame.yaw - np.pi
        return Frame(
            x=mirror_frame.x,
            y=mirror_frame.y,
            z=mirror_frame.z,
            yaw=yaw_out,
            pitch=0.0,
            roll=0.0,
        )

    r_in = np.asarray(incoming_frame.numeric(bindings).rotation_matrix(), dtype=float)
    r_m = np.asarray(mirror_frame.numeric(bindings).rotation_matrix(), dtype=float)
    n_vec = r_m[:, 2]
    householder = np.eye(3) - 2.0 * np.outer(n_vec, n_vec)
    r_out = householder @ r_in @ np.diag([-1.0, 1.0, 1.0])
    yaw_out, pitch_out, roll_out = _extract_euler_np(r_out)
    return Frame(
        x=mirror_frame.x,
        y=mirror_frame.y,
        z=mirror_frame.z,
        yaw=yaw_out,
        pitch=pitch_out,
        roll=roll_out,
    )


def _diffract_axis_frame(
    incoming_frame: Frame,
    grating_frame: Frame,
    element: OpticalElement,
    n_cur: Node,
    bindings: dict[Any, Any],
) -> Frame:
    """Compute nominal outgoing optical-axis Frame after a single-order grating."""
    params = element.diffraction_order_params
    assert params is not None
    period_node, order, reflective = params
    if order == 0:
        if reflective:
            return _reflect_axis_frame(incoming_frame, grating_frame, bindings)
        return Frame(
            x=grating_frame.x,
            y=grating_frame.y,
            z=grating_frame.z,
            yaw=incoming_frame.yaw,
            pitch=incoming_frame.pitch,
            roll=incoming_frame.roll,
        )

    fallback = (
        _reflect_axis_frame(incoming_frame, grating_frame, bindings)
        if reflective
        else Frame(
            x=grating_frame.x,
            y=grating_frame.y,
            z=grating_frame.z,
            yaw=incoming_frame.yaw,
            pitch=incoming_frame.pitch,
            roll=incoming_frame.roll,
        )
    )
    wl_node = bindings.get(WAVELENGTH.key)
    if wl_node is None:
        return fallback
    try:
        wl_val = float(evaluate_ast(_as_node(wl_node), bindings))
        n_val = float(evaluate_ast(_as_node(n_cur), bindings))
        p_val = float(evaluate_ast(_as_node(period_node), bindings))
        r_in = np.asarray(incoming_frame.numeric(bindings).rotation_matrix(), dtype=float)
        r_g = np.asarray(grating_frame.numeric(bindings).rotation_matrix(), dtype=float)
    except (KeyError, TypeError, ValueError):
        return fallback

    if p_val <= 0.0 or n_val <= 0.0:
        return fallback

    r_in_local = r_g.T @ r_in
    e1_in, e2_in, s_in = r_in_local[:, 0], r_in_local[:, 1], r_in_local[:, 2]
    sx_out = float(s_in[0]) + (order * wl_val) / (n_val * p_val)
    sy_out = float(s_in[1])
    sz_out_sq = 1.0 - sx_out * sx_out - sy_out * sy_out
    if sz_out_sq <= 0.0:
        return fallback

    sz_sign = (-1.0 if reflective else 1.0) if s_in[2] >= 0.0 else (1.0 if reflective else -1.0)
    s_out = np.array([sx_out, sy_out, sz_sign * np.sqrt(sz_out_sq)], dtype=float)
    if reflective:
        e1_m = np.array([-e1_in[0], -e1_in[1], e1_in[2]], dtype=float)
        e2_m = np.array([e2_in[0], e2_in[1], -e2_in[2]], dtype=float)
        s_m = np.array([s_in[0], s_in[1], -s_in[2]], dtype=float)
    else:
        e1_m, e2_m, s_m = e1_in, e2_in, s_in

    s_sum = s_m + s_out
    denom = 0.5 * float(np.dot(s_sum, s_sum))
    if denom > 1e-12:
        e1_out = e1_m - (float(np.dot(e1_m, s_out)) / denom) * s_sum
        e2_out = e2_m - (float(np.dot(e2_m, s_out)) / denom) * s_sum
    else:
        e1_out = -e1_m
        e2_out = e2_m
    r_out = r_g @ np.column_stack([e1_out, e2_out, s_out])
    yaw_out, pitch_out, roll_out = _extract_euler_np(r_out)
    return Frame(
        x=grating_frame.x,
        y=grating_frame.y,
        z=grating_frame.z,
        yaw=yaw_out,
        pitch=pitch_out,
        roll=roll_out,
    )


def _walk_composite(
    composite: CompositeElement,
    prefix: tuple[str, ...],
    record_allowed: bool,
) -> list[tuple[tuple[str, ...], OpticalElement, bool]]:
    """Recursively expand a CompositeElement while tracking ``record_internals``."""
    allowed = record_allowed and bool(type(composite).record_internals)
    items: list[tuple[tuple[str, ...], OpticalElement, bool]] = []
    for name, child in composite.named_elements:
        child_path = (*prefix, name)
        if isinstance(child, CompositeElement):
            items.extend(_walk_composite(child, child_path, allowed))
        else:
            items.append((child_path, child, allowed))
    return items


def _collect_bindings(system) -> dict[Any, Any]:
    bindings: dict[Any, Any] = {}
    seen: set[int] = set()

    def add_binding(source_map):
        for key, value in source_map.items():
            if key in bindings:
                raise ValueError(f"Duplicate symbol binding for {key!r}.")
            bindings[key] = value

    for optical_input in system._inputs:
        add_binding(optical_input.bindings)

    for element in system.elements:
        leaves = element.leaf_elements if isinstance(element, CompositeElement) else (element,)
        for leaf in leaves:
            if id(leaf) not in seen:
                seen.add(id(leaf))
                add_binding(leaf.bindings)

    add_binding(system._bindings)
    return bindings


def _validate_system(system) -> None:
    errors: list[str] = []

    if not system._inputs:
        errors.append(
            "No source has been set. Pass source= to System or call set_source() before build()."
        )

    for i, placement in enumerate(system.placements):
        if isinstance(placement.element, CompositeElement):
            for path, leaf in placement.element.walk():
                try:
                    leaf.validate()
                except Exception as exc:
                    errors.append(
                        f"{placement.describe(i)}, child {path!r} "
                        f"({type(leaf).__name__} '{leaf.label}'): {exc}"
                    )
        elif isinstance(placement.element, OpticalElement):
            try:
                placement.element.validate()
            except Exception as exc:
                errors.append(f"{placement.describe(i)}: {exc}")

    if errors:
        raise SystemValidationError(errors)


def _normalize_record_mode(record: Any) -> tuple[str, frozenset[int]]:
    if isinstance(record, str):
        if record not in ("all", "probes", "final"):
            raise ValueError(
                f"record must be 'all', 'probes', 'final', or an iterable of OpticalElements; got {record!r}."
            )
        return record, frozenset()
    if isinstance(record, Iterable):
        ids: set[int] = set()
        for item in record:
            if isinstance(item, CompositeElement):
                ids.update(id(leaf) for leaf in item.leaf_elements)
            elif isinstance(item, OpticalElement):
                ids.add(id(item))
            else:
                raise TypeError(
                    f"record iterable must contain OpticalElement or CompositeElement instances; "
                    f"got {type(item).__name__}."
                )
        return "explicit", frozenset(ids)
    raise TypeError(
        f"record must be 'all', 'probes', 'final', or an iterable of OpticalElements; "
        f"got {type(record).__name__}."
    )


def _should_record(
    mode: str,
    explicit_ids: frozenset[int],
    element: OpticalElement,
    record_allowed: bool,
    is_generated_gap: bool,
) -> bool:
    if mode == "explicit":
        return id(element) in explicit_ids
    if mode == "final":
        return False
    if mode == "probes":
        return (not is_generated_gap) and record_allowed and element.is_probe
    # mode == "all"
    return record_allowed


def _collect_all_constraints(
    system,
    extra_objects: Iterable[OpticalBase],
) -> tuple[Any, ...]:
    from diffractix.solver.constraint import label_constraints

    constraints: list[Any] = list(system._constraints)
    seen: set[int] = set()

    def visit(obj: OpticalBase) -> None:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        constraints.extend(obj.constraints)
        if isinstance(obj, CompositeElement):
            for child in obj.elements:
                visit(child)
        for nested in obj.iter_optical_children():
            visit(nested)

    for optical_input in system._inputs:
        visit(optical_input)
    for placement in system.placements:
        visit(placement.element)
        if placement.frame is not None:
            visit(placement.frame)
    for obj in extra_objects:
        visit(obj)

    constraints.extend(label_constraints((system.ambient_n > 0,), "Ambient refractive index > 0"))
    return tuple(constraints)


def flatten_and_resolve(system, record: Any = "all") -> ResolvedSystem:
    """Validate, expand composites, resolve 3D Frames, insert gaps, and track media."""
    from diffractix.solver.constraint import Constraint

    record_mode, explicit_record_ids = _normalize_record_mode(record)
    _validate_system(system)

    memo: dict[int, Any] = {}
    bindings = {
        key: clone_ast(value, memo) if isinstance(value, Node) else value
        for key, value in _collect_bindings(system).items()
    }

    source: OpticalState = system._inputs[0]
    ambient_n: Node = system.ambient_n

    # 1. Expand composites (respecting record_internals)
    expanded: list[_ExpandedPlacement] = []
    for placement in system.placements:
        if isinstance(placement.element, OpticalElement):
            expanded.append(
                _ExpandedPlacement(
                    element=placement.element,
                    placement=placement,
                    path=placement.path,
                    record_allowed=True,
                    is_first_in_placement=True,
                )
            )
        elif isinstance(placement.element, CompositeElement):
            has_pos = any(
                v is not None
                for v in (placement.z, placement.x, placement.angle, placement.d, placement.frame)
            )
            leaves = _walk_composite(
                placement.element,
                (placement.element.label or type(placement.element).__name__,),
                record_allowed=True,
            )
            if has_pos and not leaves:
                raise ValueError(
                    f"{placement.describe()}: an empty composite has no front to place."
                )
            for idx, (leaf_path, leaf, rec_allowed) in enumerate(leaves):
                expanded.append(
                    _ExpandedPlacement(
                        element=leaf,
                        placement=placement,
                        path=leaf_path,
                        record_allowed=rec_allowed,
                        is_first_in_placement=(idx == 0),
                    )
                )
        else:
            raise TypeError(
                f"{placement.describe()}: expected OpticalElement or CompositeElement, "
                f"got {type(placement.element).__name__}."
            )

    # 2. Resolve 3D frames, insert gap Propagates, and track refractive indices
    current_frame: Frame = source.frame
    current_n_raw = _unwrap(source.n)
    current_n: Node = ambient_n if current_n_raw is None else _as_node(current_n_raw)

    leaves_out: list[ResolvedLeaf] = []
    element_data_out: list[ElementData] = []
    probe_leaves_out: list[ResolvedLeaf] = []
    continuity_constraints: list[Any] = []
    generated_objects: list[OpticalBase] = []

    def append_leaf(
        element: OpticalElement,
        frame_in: Frame,
        frame_out: Frame,
        path: tuple[str, ...] | None,
        call_site: CallSite | None,
        describe_str: str,
        record_allowed: bool,
        is_generated_gap: bool,
    ) -> None:
        nonlocal current_n

        req_in = _unwrap(element.medium_in)
        out_n = _unwrap(element.medium_out)

        if req_in is not None:
            req_node = _as_node(req_in)
            residual = current_n - req_node
            try:
                is_var = residual.has_variable_parameters(bindings)
            except KeyError as error:
                raise SystemValidationError([
                    f"{describe_str}: refractive index has an unbound Symbol. "
                    f"{error.args[0]} Bind it with system.bind(key, value)."
                ]) from None

            if is_var:
                continuity_constraints.append(
                    Constraint(
                        residual,
                        lower_bound=0.0,
                        upper_bound=0.0,
                        label=f"Refractive index continuity at {describe_str}",
                    )
                )
            elif not np.isclose(evaluate_ast(residual, bindings), 0.0):
                incoming = float(evaluate_ast(current_n, bindings))
                required = float(evaluate_ast(req_node, bindings))
                origin = "the source" if not leaves_out else "the preceding element"
                hint = (
                    " Give the source a matching n, or change the system's ambient_n."
                    if not leaves_out
                    else ""
                )
                raise SystemValidationError([
                    f"Refractive index mismatch at {describe_str}: the light arrives "
                    f"in n = {incoming:.6g} (from {origin}) but "
                    f"{type(element).__name__} '{element.label}' expects n = {required:.6g}.{hint}"
                ])

        n_in = current_n
        n_out = current_n if out_n is None else _as_node(out_n)
        current_n = n_out

        recorded = _should_record(
            record_mode,
            explicit_record_ids,
            element,
            record_allowed,
            is_generated_gap,
        )
        probe_idx = len(probe_leaves_out) if recorded else None

        param_names: list[str] = []
        all_roots: list[InputNode] = []
        for name in element.parameter_names:
            attr = getattr(element, name)
            if isinstance(attr, tuple):
                items = [h for h in attr if isinstance(h, InputNode) and h.node is not None]
                if items:
                    param_names.append(name)
                    all_roots.extend(items)
            elif isinstance(attr, InputNode) and attr.node is not None:
                param_names.append(name)
                all_roots.append(attr)
        for child in element.iter_optical_children():
            all_roots.extend(
                h for h in child.parameters if isinstance(h, InputNode) and h.node is not None
            )
        all_roots.extend(
            h for h in frame_in.parameters if isinstance(h, InputNode) and h.node is not None
        )
        variable_ids = frozenset(
            id(node)
            for node in walk_ast(all_roots, bindings)
            if isinstance(node, Parameter) and node.is_variable
        )

        el_data = ElementData(
            element_id=id(element),
            position=len(leaves_out),
            type_name=type(element).__name__,
            label=element.label,
            path=path,
            variable_parameter_ids=variable_ids,
            parameter_names=tuple(param_names),
            element=element,
            probe_index=probe_idx,
        )
        leaf = ResolvedLeaf(
            element=element,
            frame_in=frame_in,
            frame_out=frame_out,
            n_in=n_in,
            n_out=n_out,
            probe_index=probe_idx,
            path=path,
            call_site=call_site,
            element_data=el_data,
        )
        leaves_out.append(leaf)
        element_data_out.append(el_data)
        if recorded:
            probe_leaves_out.append(leaf)

    for item in expanded:
        element = item.element
        placement = item.placement
        desc = placement.describe()

        if item.is_first_in_placement and (
            placement.frame is not None
            or placement.d is not None
            or placement.z is not None
            or placement.x is not None
            or placement.angle is not None
        ):
            if placement.frame is not None:
                target_frame = placement.frame
                rel = target_frame.relative_to(current_frame)
                gap = rel.r[2]
            elif placement.d is not None:
                gap = placement.d
                target_frame = current_frame.translated(dz=gap)
                if placement.angle is not None:
                    target_frame = target_frame.rotated(yaw=placement.angle)
            else:
                # 1D z= or 2D x=, z=, angle= (inheriting omitted pose components from current_frame)
                x_val = placement.x if placement.x is not None else current_frame.x
                z_val = placement.z if placement.z is not None else current_frame.z
                yaw_val = placement.angle if placement.angle is not None else current_frame.yaw
                target_frame = Frame(
                    x=x_val,
                    y=current_frame.y,
                    z=z_val,
                    yaw=yaw_val,
                    pitch=current_frame.pitch,
                    roll=current_frame.roll,
                )
                if (
                    _is_fixed_zero(current_frame.yaw)
                    and _is_fixed_zero(current_frame.pitch)
                    and _is_fixed_zero(current_frame.roll)
                ):
                    gap = target_frame.z - current_frame.z
                else:
                    gap = target_frame.relative_to(current_frame).r[2]

            gap_concrete = _concrete(gap, bindings)
            if gap_concrete is not None and gap_concrete < -1e-15:
                raise ValueError(
                    f"{desc} lies {-gap_concrete:.6g} m behind the preceding element along the optical axis."
                )

            if gap_concrete is None or abs(gap_concrete) > 1e-15:
                spacer = Space(d=gap, label=f"AutoSpace_to_{element.label}")
                spacer._constraints.clear()
                spacer.require(
                    spacer.d >= 0,
                    label=f"Gap before {type(element).__name__} '{element.label}'",
                )
                generated_objects.append(spacer)
                gap_frame_out = current_frame.translated(dz=gap)
                append_leaf(
                    element=spacer,
                    frame_in=current_frame,
                    frame_out=gap_frame_out,
                    path=None,
                    call_site=placement.call_site,
                    describe_str=f"AutoSpace before {desc}",
                    record_allowed=False,
                    is_generated_gap=True,
                )
                current_frame = gap_frame_out

            frame_in = target_frame
        else:
            frame_in = current_frame

        # Compute outgoing axis frame
        if element.diffraction_order_params is not None:
            frame_out = _diffract_axis_frame(current_frame, frame_in, element, current_n, bindings)
        elif element.reflects_axis:
            frame_out = _reflect_axis_frame(current_frame, frame_in, bindings)
        elif not _is_zero_value(element.element_length, bindings):
            frame_out = frame_in.translated(dz=element.element_length)
        else:
            frame_out = frame_in

        append_leaf(
            element=element,
            frame_in=frame_in,
            frame_out=frame_out,
            path=item.path,
            call_site=placement.call_site,
            describe_str=desc,
            record_allowed=item.record_allowed,
            is_generated_gap=False,
        )
        current_frame = frame_out

    all_constraints = _collect_all_constraints(system, generated_objects)

    return ResolvedSystem(
        source=source,
        ambient_n=ambient_n,
        bindings=bindings,
        leaves=tuple(leaves_out),
        element_data=tuple(element_data_out),
        probe_leaves=tuple(probe_leaves_out),
        constraints=all_constraints,
        continuity_constraints=tuple(continuity_constraints),
    )
