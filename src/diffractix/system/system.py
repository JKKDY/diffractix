"""Declarative optical System container."""

from __future__ import annotations

import inspect
import operator
from collections.abc import Hashable, Iterable
from numbers import Real
from types import MappingProxyType
from typing import Any, Literal as TypingLiteral

import numpy as np

from diffractix.composites import CompositeElement
from diffractix.core import OpticalBase
from diffractix.elements import OpticalElement
from diffractix.geometry import Frame
from diffractix.graph import ComplexParameter, InputNode, Literal, Node, Parameter, Scalar
from diffractix.states.family import Family
from diffractix.states.state import OpticalState

from .info import CallSite, Placement
from .segment import Connection, Segment, SourceNode
from .symbols import AMBIENT_N


def _validate_coord(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (Node, Real)):
        raise TypeError(f"{name} must be a Node, Real, or None; got {type(value).__name__}.")
    if isinstance(value, Real) and not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")


class System:
    """A declarative sequence of optical elements, poses, source, and design constraints.

    :meth:`build` compiles this system into a physics-agnostic :class:`Simulation`.
    """

    def __init__(
        self,
        *elements: OpticalBase | Iterable[OpticalBase],
        source: OpticalState | None = None,
        ambient_n: Scalar | Parameter = 1.0,
    ):
        self._placements: list[Placement] = []
        self._constraints: list[Any] = []
        self._execution_counts: dict[tuple[str, int], int] = {}
        self._bindings: dict[Hashable, Any] = {}

        self._ambient_n: Parameter | None = None
        self.set_ambient_n(ambient_n)

        self._inputs: list[OpticalState] = []
        self._sources: list[SourceNode] = []
        self._connections: list[Connection] = []

        if elements:
            self.add(*elements)
        if source is not None:
            self.set_source(source)

    def _capture_call_site(self) -> CallSite:
        frame = inspect.currentframe().f_back.f_back
        if frame.f_code is System.__init__.__code__:
            frame = frame.f_back
        filename = frame.f_code.co_filename
        lineno = frame.f_lineno

        key = (filename, lineno)
        call_index = self._execution_counts.get(key, 0)
        self._execution_counts[key] = call_index + 1

        return CallSite(file=filename, line=lineno, call_index=call_index)

    def set_ambient_n(self, ambient_n: Real | Parameter) -> System:
        """Set the ambient refractive index."""
        if not isinstance(ambient_n, Parameter):
            ambient_n = Parameter(value=ambient_n, name="ambient_n")

        value = ambient_n.value
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Ambient refractive index must be finite and positive, got {value!r}.")

        self._ambient_n = ambient_n
        self.bind(AMBIENT_N.key, ambient_n)
        return self

    @property
    def ambient_n(self) -> Parameter:
        """Ambient refractive index around the elements."""
        assert self._ambient_n is not None
        return self._ambient_n

    # ------------
    # ADD ELEMENTS
    # ------------
    @property
    def placements(self) -> tuple[Placement, ...]:
        """Placements in propagation order."""
        return tuple(self._placements)

    @property
    def elements(self) -> tuple[OpticalBase, ...]:
        """Added elements and composites in propagation order (unexpanded)."""
        return tuple(placement.element for placement in self._placements)

    def add(
        self,
        *elements: OpticalBase | Iterable[OpticalBase],
        z: Node | Real | None = None,
        x: Node | Real | None = None,
        angle: Node | Real | None = None,
        d: Node | Real | None = None,
        frame: Frame | None = None,
        at: str | OpticalBase | Node | Real | None = None,
        index: int | None = None,
    ) -> System:
        """Add elements with optional 1D (``z``), 2D (``x, z, angle``), relative (``d``), or 3D (``frame``) pose."""
        def flatten(items):
            for element in items:
                if isinstance(element, Segment):
                    yield element
                elif isinstance(element, (OpticalElement, CompositeElement)):
                    yield element
                elif isinstance(element, Iterable) and not isinstance(element, (str, bytes)):
                    yield from flatten(element)
                else:
                    raise TypeError(
                        "Expected an OpticalElement, CompositeElement, Segment, or iterable of elements, "
                        f"got {type(element).__name__}."
                    )

        raw_items = tuple(flatten(elements))
        if not raw_items:
            raise ValueError("At least one element is required.")

        # If any Segment is passed to System.add(), splice its placements directly
        if any(isinstance(item, Segment) for item in raw_items):
            if any(v is not None for v in (z, x, angle, d, frame, at)):
                raise ValueError("Cannot attach a single pose to a Segment in System.add(); set poses inside the Segment.")
            for item in raw_items:
                if isinstance(item, Segment):
                    for p in item.placements:
                        if index is None:
                            self._placements.append(p)
                        else:
                            self._placements.insert(index, p)
                            index += 1
                else:
                    self.add(item, index=index)
                    if index is not None:
                        index += 1
            return self

        flat_elements = raw_items

        # Mutual-exclusion checks
        if frame is not None and any(v is not None for v in (z, x, angle, d, at)):
            raise ValueError("frame cannot be combined with z, x, angle, d, or at.")
        if d is not None and any(v is not None for v in (z, x, frame)):
            raise ValueError("d cannot be combined with z, x, or frame.")
        if at is not None and z is None:
            raise ValueError("at requires an absolute position z.")
        if len(flat_elements) > 1 and any(v is not None for v in (z, x, angle, d, frame)):
            raise ValueError("A position or pose can only be set for one element.")

        if index is not None:
            if isinstance(index, (bool, np.bool_)):
                raise TypeError("index must be an integer.")
            try:
                index = operator.index(index)
            except TypeError:
                raise TypeError("index must be an integer.") from None
            if index < 0:
                index = max(0, len(self._placements) + index)
            else:
                index = min(index, len(self._placements))

        if frame is not None:
            if not isinstance(frame, Frame):
                raise TypeError(f"frame must be a Frame or None; got {type(frame).__name__}.")
        if x is not None:
            _validate_coord("x", x)
        if angle is not None:
            _validate_coord("angle", angle)
        if d is not None:
            _validate_coord("d", d)
            if isinstance(d, Real) and d < 0:
                raise ValueError(f"Relative distance d cannot be negative, got {d!r}.")
        if z is not None:
            _validate_coord("z", z)
            if isinstance(at, str):
                points = {
                    "front": lambda length: 0,
                    "center": lambda length: length / 2,
                    "back": lambda length: length,
                }
                if at not in points:
                    raise ValueError(f"at must be one of {tuple(points)}, got {at!r}.")
                at = points[at](flat_elements[0].element_length)
            elif isinstance(at, (OpticalElement, CompositeElement)):
                leaves = (
                    flat_elements[0].leaf_elements
                    if isinstance(flat_elements[0], CompositeElement)
                    else ()
                )
                first = at.leaf_elements[:1] if isinstance(at, CompositeElement) else (at,)
                matches = [i for i, leaf in enumerate(leaves) if first and leaf is first[0]]
                if at is flat_elements[0] or not matches:
                    raise ValueError(f"{at!r} is not part of {flat_elements[0]!r}.")
                if len(matches) > 1:
                    raise ValueError(
                        f"{at!r} appears more than once in {flat_elements[0]!r}; its position is ambiguous."
                    )
                at = sum(leaf.element_length for leaf in leaves[: matches[0]])
            if at is not None:
                if isinstance(at, bool) or not isinstance(at, (Node, Real)):
                    raise TypeError(
                        f'at must be "front", "center", "back", an element or a length; got {type(at).__name__}.'
                    )
                if isinstance(at, Real) and not np.isfinite(at):
                    raise ValueError(f"at must be finite, got {at!r}.")
                if not (isinstance(at, Real) and at == 0):
                    z = z - at
            if isinstance(z, Real) and x is None and angle is None and z < 0:
                raise ValueError(
                    f"Absolute position z cannot be negative, got {z!r}"
                    + ("" if at is None else " for the element's front (after applying at)")
                    + "."
                )

        for element in flat_elements:
            dataclass_params = getattr(type(element), "__dataclass_params__", None)
            if dataclass_params is not None and dataclass_params.eq:
                raise TypeError(f"{type(element).__name__} must use @dataclass(eq=False).")

        call_site = self._capture_call_site()
        for element in flat_elements:
            placement = Placement(
                element=element,
                z=z,
                x=x,
                angle=angle,
                d=d,
                frame=frame,
                at=at,
                call_site=call_site,
            )
            if index is None:
                self._placements.append(placement)
            else:
                self._placements.insert(index, placement)
                index += 1

        return self

    def set_source(self, source: OpticalState) -> System:
        """Set the light state entering the system, replacing any earlier source."""
        if not isinstance(source, OpticalState):
            raise TypeError(f"Expected an OpticalState, got {type(source).__name__}.")
        if getattr(type(source), "_is_numerical", False):
            raise TypeError("System requires a declarative source, not a numerical state.")
        self._inputs = [source]
        return self

    # --------------------
    # GRAPH / MULTI-SOURCE
    # --------------------
    @property
    def is_graph(self) -> bool:
        """True when this system uses multi-source or multi-branch ``connect()`` graph topology."""
        return bool(self._connections) or len(self._sources) > 0

    @property
    def sources(self) -> tuple[SourceNode, ...]:
        """Registered graph sources added via :meth:`add_source`."""
        return tuple(self._sources)

    @property
    def connections(self) -> tuple[Connection, ...]:
        """Registered graph edges added via :meth:`connect`."""
        return tuple(self._connections)

    def add_source(
        self,
        source: OpticalState,
        *,
        frame: Frame | None = None,
        coherence_id: Any = None,
        label: str | None = None,
    ) -> SourceNode:
        """Register an optical input source for graph / multi-source systems.

        Each source receives a unique ``coherence_id`` by default so independent
        sources combine incoherently as distinct coherence modes ``u_k``. Pass a
        shared ``coherence_id`` to model mutually coherent (phase-locked) sources.
        """
        if not isinstance(source, OpticalState):
            raise TypeError(f"Expected an OpticalState, got {type(source).__name__}.")
        if getattr(type(source), "_is_numerical", False):
            raise TypeError("System requires a declarative source, not a numerical state.")
        if frame is not None and not isinstance(frame, Frame):
            raise TypeError(f"frame must be a Frame or None; got {type(frame).__name__}.")
        cid = f"source_{len(self._sources)}" if coherence_id is None else coherence_id
        node = SourceNode(
            state=source,
            frame=frame,
            coherence_id=cid,
            label=label or source.label or f"source_{len(self._sources)}",
        )
        self._sources.append(node)
        self._inputs.append(source)
        return node

    def connect(
        self,
        src: Any,
        dst: Any,
        *,
        d: Node | Real | None = None,
        angle: Node | Real | None = None,
        frame: Frame | None = None,
    ) -> System:
        """Connect two optical graph endpoints (``SourceNode``, ``Segment``, ``Port``, or ``OpticalElement``).

        Optional ``d=`` inserts a free-space drift between ``src`` and ``dst``;
        optional ``angle=`` or ``frame=`` sets the destination coupler/element orientation.
        """
        if d is not None:
            _validate_coord("d", d)
            if isinstance(d, Real) and d < 0:
                raise ValueError(f"Connection distance d cannot be negative, got {d!r}.")
        if angle is not None:
            _validate_coord("angle", angle)
        if frame is not None and not isinstance(frame, Frame):
            raise TypeError(f"frame must be a Frame or None; got {type(frame).__name__}.")
        self._connections.append(Connection(src=src, dst=dst, d=d, angle=angle, frame=frame))
        return self

    # --------
    # BINDINGS
    # --------
    @property
    def bindings(self):
        """Values the system provides for Symbols, by key."""
        return MappingProxyType(self._bindings)

    def bind(self, key: Hashable, value: Node | Scalar) -> System:
        """Provide a value for a ``Symbol``."""
        try:
            hash(key)
        except TypeError:
            raise TypeError(
                f"Compile context key must be hashable, got {type(key).__name__}."
            ) from None

        if not isinstance(value, (Node, Scalar)) or isinstance(value, bool):
            raise TypeError(
                f"Compile context value must be a Node or numeric scalar, got {type(value).__name__}."
            )

        if not isinstance(value, Node):
            if isinstance(value, Real):
                value = Parameter(value, name=key if isinstance(key, str) else None)
            elif isinstance(value, Scalar):
                value = Literal(value)

        self._bindings[key] = value
        return self

    # -----------
    # CONSTRAINTS
    # -----------
    @property
    def system_constraints(self) -> tuple[Any, ...]:
        """Constraints added directly to this system with :meth:`require`."""
        return tuple(self._constraints)

    @property
    def constraints(self) -> tuple[Any, ...]:
        """Constraints of the system, its source, its elements, and nested OpticalBase children."""
        from diffractix.solver.constraint import label_constraints

        constraints = list(self._constraints)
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

        for optical_input in self._inputs:
            visit(optical_input)
        for placement in self._placements:
            visit(placement.element)
            if placement.frame is not None:
                visit(placement.frame)

        from diffractix.elements.beam_splitter import Port

        def visit_graph_endpoint(ep: Any) -> None:
            node = ep.node if isinstance(ep, Port) else ep
            if isinstance(node, SourceNode):
                visit(node.state)
                if node.frame is not None:
                    visit(node.frame)
            elif isinstance(node, Segment):
                for p in node.placements:
                    visit(p.element)
                    if p.frame is not None:
                        visit(p.frame)
            elif isinstance(node, OpticalBase):
                visit(node)

        for src in self._sources:
            visit_graph_endpoint(src)
        for conn in self._connections:
            visit_graph_endpoint(conn.src)
            visit_graph_endpoint(conn.dst)
            if conn.frame is not None:
                visit(conn.frame)

        constraints.extend(label_constraints((self.ambient_n > 0,), "Ambient refractive index > 0"))
        return tuple(constraints)

    def require(self, *constraints, label: str | None = None) -> System:
        """Attach design constraints that must hold during optimization."""
        from diffractix.solver.constraint import label_constraints

        self._constraints.extend(label_constraints(constraints, label))
        return self

    # -----
    # BUILD
    # -----
    def build(
        self,
        *,
        model: Family | None = None,
        escalate: bool = False,
        record: TypingLiteral["all", "probes", "final"] | Iterable[OpticalBase] = "all",
    ):
        """Validate and compile this system into a :class:`Simulation`."""
        if self.is_graph:
            from diffractix.compiler.dag import compile_graph_system

            return compile_graph_system(self, model=model, escalate=escalate, record=record)

        from diffractix.compiler import compile_system

        return compile_system(self, model=model, escalate=escalate, record=record)

    # ------
    # OUTPUT
    # ------
    def __str__(self) -> str:
        def format_node(val):
            if isinstance(val, InputNode):
                val = val.node
            if val is None:
                return "-"
            if isinstance(val, (Parameter, ComplexParameter, Literal)):
                return f"{val.value:.4g}"
            return f"{val:.4g}" if isinstance(val, Real) else str(val)

        def format_pose(p: Placement) -> str:
            if p.frame is not None:
                return "Frame(...)"
            if p.d is not None:
                return f"+d={format_node(p.d)}"
            if p.z is not None or p.x is not None or p.angle is not None:
                parts = []
                if p.x is not None:
                    parts.append(f"x={format_node(p.x)}")
                if p.z is not None:
                    parts.append(f"z={format_node(p.z)}")
                if p.angle is not None:
                    parts.append(f"angle={format_node(p.angle)}")
                return "@" + ",".join(parts)
            return "relative"

        if self.is_graph:
            from diffractix.elements.beam_splitter import Port

            def format_ep(ep: Any) -> str:
                if isinstance(ep, Port):
                    name = getattr(ep.node, "label", None) or type(ep.node).__name__
                    return f"{name}.{ep.name}"
                if isinstance(ep, SourceNode):
                    return ep.label or f"Source({type(ep.state).__name__})"
                return getattr(ep, "label", None) or type(ep).__name__

            def format_conn_pose(c: Connection) -> str:
                if c.frame is not None:
                    return "Frame(...)"
                parts = []
                if c.d is not None:
                    parts.append(f"+d={format_node(c.d)}")
                if c.angle is not None:
                    parts.append(f"angle={format_node(c.angle)}")
                return ", ".join(parts) if parts else "-"

            rows = [
                (str(i), f"{format_ep(c.src)} -> {format_ep(c.dst)}", format_conn_pose(c))
                for i, c in enumerate(self._connections)
            ]
            headers = ("#", "Connection", "Pose")
            widths = [
                max(len(h), *(len(r[c]) for r in rows)) if rows else len(h)
                for c, h in enumerate(headers)
            ]

            def format_row(row):
                return "    ".join(value.ljust(width) for value, width in zip(row, widths))

            divider = "-" * (sum(widths) + 4 * (len(widths) - 1))
            src_desc = ", ".join(
                f"{s.label or type(s.state).__name__}({type(s.state).__name__})"
                for s in self._sources
            ) or "-"
            lines = [
                "Optical Graph System",
                "",
                format_row(headers),
                divider,
                *(format_row(r) for r in rows),
                divider,
                "",
                f"Sources: {src_desc}",
                f"Ambient n: {self.ambient_n.value:.4g}",
                f"Constraints: {len(self.constraints)}",
            ]
            return "\n".join(lines)

        rows = [
            (
                str(i),
                format_pose(p),
                type(p.element).__name__,
                getattr(p.element, "label", None) or "-",
            )
            for i, p in enumerate(self.placements)
        ]

        headers = ("#", "Pose", "Type", "Label")
        widths = [
            max(len(h), *(len(r[c]) for r in rows)) if rows else len(h)
            for c, h in enumerate(headers)
        ]

        def format_row(row):
            return "    ".join(value.ljust(width) for value, width in zip(row, widths))

        divider = "-" * (sum(widths) + 4 * (len(widths) - 1))
        sources = ", ".join(type(source).__name__ for source in self._inputs) or "-"

        lines = [
            "Optical System",
            "",
            format_row(headers),
            divider,
            *(format_row(r) for r in rows),
            divider,
            "",
            f"Source: {sources}",
            f"Ambient n: {self.ambient_n.value:.4g}",
            f"Constraints: {len(self.constraints)}",
        ]
        return "\n".join(lines)
