"""Optical-axis ``Segment``, multi-source ``SourceNode``, and graph ``Connection``."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from diffractix.composites import CompositeElement
from diffractix.core import OpticalBase
from diffractix.elements import OpticalElement
from diffractix.geometry import Frame
from diffractix.graph import Node
from diffractix.states.state import OpticalState

from .info import Placement


def _validate_coord(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (Node, Real)):
        raise TypeError(f"{name} must be a Node, Real, or None; got {type(value).__name__}.")
    if isinstance(value, Real) and not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")


class Segment:
    """Reusable linear chain of optical elements positioned along a local optical axis.

    Elements are placed relative to the segment's local axis via ``d=`` (distance
    from the previous element) or ``angle=`` (local tilt / mirror fold), and the
    segment can be appended to a linear :class:`System` via ``sys.add(segment)``
    or wired into a multi-branch graph via ``sys.connect(...)``.
    """

    def __init__(
        self,
        *elements: OpticalBase | Iterable[OpticalBase],
        label: str | None = None,
    ):
        self.label = label
        self._placements: list[Placement] = []
        if elements:
            self.add(*elements)

    @property
    def placements(self) -> tuple[Placement, ...]:
        """Element placements along this segment in propagation order."""
        return tuple(self._placements)

    @property
    def elements(self) -> tuple[OpticalBase, ...]:
        """Elements and composites in this segment."""
        return tuple(p.element for p in self._placements)

    def add(
        self,
        *elements: OpticalBase | Iterable[OpticalBase],
        d: Node | Real | None = None,
        z: Node | Real | None = None,
        x: Node | Real | None = None,
        angle: Node | Real | None = None,
        frame: Frame | None = None,
    ) -> Segment:
        """Append element(s) along this segment's optical axis."""
        def flatten(items):
            for el in items:
                if isinstance(el, Segment):
                    yield from el._placements
                elif isinstance(el, (OpticalElement, CompositeElement)):
                    yield Placement(element=el)
                elif isinstance(el, Iterable) and not isinstance(el, (str, bytes)):
                    yield from flatten(el)
                else:
                    raise TypeError(
                        "Expected an OpticalElement, CompositeElement, Segment, or iterable; "
                        f"got {type(el).__name__}."
                    )

        flat_placements = tuple(flatten(elements))
        if not flat_placements:
            raise ValueError("At least one element is required.")

        has_pose = any(v is not None for v in (z, x, angle, d, frame))
        if frame is not None and any(v is not None for v in (z, x, angle, d)):
            raise ValueError("frame cannot be combined with z, x, angle, or d.")
        if d is not None and any(v is not None for v in (z, x, frame)):
            raise ValueError("d cannot be combined with z, x, or frame.")
        if len(flat_placements) > 1 and has_pose:
            raise ValueError("A position or pose can only be set for one element.")

        if frame is not None and not isinstance(frame, Frame):
            raise TypeError(f"frame must be a Frame or None; got {type(frame).__name__}.")
        if x is not None:
            _validate_coord("x", x)
        if z is not None:
            _validate_coord("z", z)
        if angle is not None:
            _validate_coord("angle", angle)
        if d is not None:
            _validate_coord("d", d)
            if isinstance(d, Real) and d < 0:
                raise ValueError(f"Relative distance d cannot be negative, got {d!r}.")

        if has_pose:
            p0 = flat_placements[0]
            if any(v is not None for v in (p0.z, p0.x, p0.angle, p0.d, p0.frame)):
                raise ValueError("Placement already specifies a position or pose.")
            self._placements.append(
                Placement(element=p0.element, z=z, x=x, angle=angle, d=d, frame=frame)
            )
        else:
            self._placements.extend(flat_placements)
        return self

    def __repr__(self) -> str:
        name = f"'{self.label}' " if self.label else ""
        return f"Segment({name}{len(self._placements)} elements)"


@dataclass(frozen=True)
class SourceNode:
    """Registered optical input source in a multi-source / graph :class:`System`."""

    state: OpticalState
    frame: Frame | None = None
    coherence_id: Any = 0
    label: str | None = None


@dataclass(frozen=True)
class Connection:
    """Directed edge in a :class:`System` optical-component graph."""

    src: Any
    dst: Any
    d: Node | Real | None = None
    angle: Node | Real | None = None
    frame: Frame | None = None
