"""IR fusion passes: pre-partition cleanup and shared per-family helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from diffractix.compiler.ir import AtomicNode, CompositeMaskNode, FlatStackNode, IRNode
from diffractix.elements.protocols import FieldMask, JonesMask, _is_unset, is_identity_element
from diffractix.elements.space import Space
from diffractix.geometry import Frame, Symmetry
from diffractix.graph import InputNode, Literal, Node, Parameter


def _unwrap_node(value: Any) -> Any:
    while isinstance(value, InputNode):
        value = value.node
    return value


def _same_static_or_identity(a: Any, b: Any) -> bool:
    """Return True if two Nodes/scalars are provably identical without runtime branching."""
    ua = _unwrap_node(a)
    ub = _unwrap_node(b)
    if ua is ub:
        return True
    if isinstance(ua, Literal) and isinstance(ub, Literal):
        return ua.value == ub.value
    if (
        isinstance(ua, Parameter)
        and isinstance(ub, Parameter)
        and not ua.is_variable
        and not ub.is_variable
    ):
        return ua.value == ub.value
    if isinstance(ua, Literal) and isinstance(ub, Parameter) and not ub.is_variable:
        return ua.value == ub.value
    if isinstance(ub, Literal) and isinstance(ua, Parameter) and not ua.is_variable:
        return ub.value == ua.value
    return False


def _same_frame(f1: Frame, f2: Frame) -> bool:
    if f1 is f2:
        return True
    return (
        _same_static_or_identity(f1.x, f2.x)
        and _same_static_or_identity(f1.y, f2.y)
        and _same_static_or_identity(f1.z, f2.z)
        and _same_static_or_identity(f1.yaw, f2.yaw)
        and _same_static_or_identity(f1.pitch, f2.pitch)
        and _same_static_or_identity(f1.roll, f2.roll)
    )


def _same_orientation(f1: Frame, f2: Frame) -> bool:
    if f1 is f2:
        return True
    return (
        _same_static_or_identity(f1.yaw, f2.yaw)
        and _same_static_or_identity(f1.pitch, f2.pitch)
        and _same_static_or_identity(f1.roll, f2.roll)
    )


def _is_zero_length(element: Any) -> bool:
    length = _unwrap_node(element.element_length)
    if isinstance(length, Literal):
        return length.value == 0
    if isinstance(length, Parameter) and not length.is_variable:
        return length.value == 0
    return not isinstance(length, Node) and length == 0


def _is_identity_probe(element: Any) -> bool:
    return is_identity_element(element) and _is_zero_length(element)


def fuse_spaces_and_identities(nodes: Sequence[IRNode]) -> tuple[IRNode, ...]:
    """Pre-partition cleanup: drop unprobed Identities and merge unprobed aligned same-medium Spaces."""
    result: list[IRNode] = []

    for node in nodes:
        if isinstance(node, AtomicNode) and node.probe_index is None:
            if _is_identity_probe(node.element):
                continue

            if (
                type(node.element) is Space
                and result
                and isinstance(result[-1], AtomicNode)
                and result[-1].probe_index is None
                and type(result[-1].element) is Space
                and _same_frame(result[-1].frame_out, node.frame_in)
                and _same_orientation(result[-1].frame_in, node.frame_in)
                and _same_static_or_identity(result[-1].n_out, node.n_in)
            ):
                prev = result[-1]
                prev_n = prev.element.medium_out
                merged_n = node.element.medium_out if _is_unset(prev_n) else prev_n
                merged_el = Space(
                    d=prev.element.element_length + node.element.element_length,
                    n=merged_n,
                    label=f"{prev.label}+{node.label}" if prev.label and node.label else (prev.label or node.label),
                )
                result[-1] = AtomicNode(
                    element=merged_el,
                    frame_in=prev.frame_in,
                    frame_out=node.frame_out,
                    n_in=prev.n_in,
                    n_out=node.n_out,
                    probe_index=None,
                    record_before=False,
                    record_after=False,
                    label=merged_el.label or "",
                )
                continue

        result.append(node)

    return tuple(result)


def fuse_masks(nodes: Sequence[IRNode]) -> tuple[IRNode, ...]:
    """Merge unprobed adjacent ``FieldMask``/``JonesMask`` elements into ``CompositeMaskNode`` preserving ``m2 @ m1`` order."""
    result: list[IRNode] = []

    def is_unprobed_mask(node: IRNode) -> bool:
        return (
            isinstance(node, AtomicNode)
            and node.probe_index is None
            and isinstance(node.element, (FieldMask, JonesMask))
            and _is_zero_length(node.element)
        )

    i = 0
    n = len(nodes)
    while i < n:
        node = nodes[i]
        if is_unprobed_mask(node):
            assert isinstance(node, AtomicNode)
            run: list[AtomicNode] = [node]
            j = i + 1
            while (
                j < n
                and is_unprobed_mask(nodes[j])
                and _same_frame(run[-1].frame_out, nodes[j].frame_in)  # type: ignore[union-attr]
                and _same_static_or_identity(run[-1].n_out, nodes[j].n_in)  # type: ignore[union-attr]
            ):
                run.append(nodes[j])  # type: ignore[arg-type]
                j += 1

            if len(run) > 1:
                elements = tuple(item.element for item in run)
                sym = Symmetry.UNIFORM
                for el in elements:
                    sym = sym & el.symmetries
                band_limited = all(getattr(el, "band_limited", True) for el in elements)
                label = "+".join(item.label for item in run if item.label)
                result.append(
                    CompositeMaskNode(
                        elements=elements,
                        frame=run[0].frame_in,
                        n=run[0].n_in,
                        band_limited=band_limited,
                        symmetries=sym,
                        label=label,
                    )
                )
            else:
                result.append(node)
            i = j
        else:
            result.append(node)
            i += 1

    return tuple(result)


def collapse_flat_stacks(nodes: Sequence[IRNode]) -> tuple[IRNode, ...]:
    """Collapse unprobed contiguous planar refractive ``Interface`` + ``Space`` + ... + ``Interface`` into ``FlatStackNode``."""
    result: list[IRNode] = []

    def is_unprobed_planar_refract(node: IRNode) -> bool:
        return (
            isinstance(node, AtomicNode)
            and node.probe_index is None
            and node.element.interface_branch == "t"
            and not isinstance(node.element, (FieldMask, JonesMask))
            and getattr(node.element, "surface", None) is not None
            and node.element.surface.is_planar  # type: ignore[attr-defined]
        )

    def is_unprobed_propagate(node: IRNode) -> bool:
        return (
            isinstance(node, AtomicNode)
            and node.probe_index is None
            and node.element.is_propagation
        )

    i = 0
    n = len(nodes)
    while i < n:
        node = nodes[i]
        if is_unprobed_planar_refract(node):
            assert isinstance(node, AtomicNode)
            run: list[AtomicNode] = [node]
            layers: list[tuple[Node, Node]] = []
            j = i + 1
            while (
                j + 1 < n
                and is_unprobed_propagate(nodes[j])
                and is_unprobed_planar_refract(nodes[j + 1])
            ):
                prop = nodes[j]
                refr = nodes[j + 1]
                assert isinstance(prop, AtomicNode) and isinstance(refr, AtomicNode)
                if not (
                    _same_frame(run[-1].frame_out, prop.frame_in)
                    and _same_frame(prop.frame_out, refr.frame_in)
                ):
                    break
                length_val = prop.element.element_length
                length_node = length_val if isinstance(length_val, Node) else Literal(length_val)
                layers.append((prop.n_in, length_node))
                run.append(prop)
                run.append(refr)
                j += 2

            if layers:
                label = "+".join(item.label for item in run if item.label)
                result.append(
                    FlatStackNode(
                        n_in=run[0].n_in,
                        n_out=run[-1].n_out,
                        layers=tuple(layers),
                        frame_in=run[0].frame_in,
                        frame_out=run[-1].frame_out,
                        nodes=tuple(run),
                        label=label,
                    )
                )
                i = j
                continue

        result.append(node)
        i += 1

    return tuple(result)
