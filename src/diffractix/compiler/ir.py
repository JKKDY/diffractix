"""Frozen intermediate representation (IR) nodes for the multi-fidelity compiler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from diffractix.geometry import Frame, Symmetry
from diffractix.graph import Node

if TYPE_CHECKING:
    from diffractix.elements.element import OpticalElement
    from diffractix.states.family import Family


@dataclass(frozen=True)
class IRNode:
    """Base class for frozen compiler IR nodes."""


@dataclass(frozen=True)
class AtomicNode(IRNode):
    """Single atomic optical element positioned between two 3D frames."""

    element: OpticalElement
    frame_in: Frame
    frame_out: Frame
    n_in: Node
    n_out: Node
    probe_index: int | None = None
    record_before: bool = False
    record_after: bool = False
    label: str = ""
    path: tuple[str, ...] | None = None


@dataclass(frozen=True)
class EnterNode(IRNode):
    """Entry or handoff node prepended by a Family's ``optimize`` pass."""

    source_family: Family | None = None
    target_family: Family | None = None
    layout: Any = None
    frame: Frame | None = None
    n: Node | None = None
    label: str = ""


@dataclass(frozen=True)
class FlatStackNode(IRNode):
    """Collapsed contiguous planar ``Interface`` + ``Space`` + ... + ``Interface`` stack."""

    n_in: Node
    n_out: Node
    layers: tuple[tuple[Node, Node], ...]
    frame_in: Frame
    frame_out: Frame
    nodes: tuple[AtomicNode, ...] = ()
    label: str = ""

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        return {
            "n_in": ctx.add_root(self.n_in),
            "n_out": ctx.add_root(self.n_out),
            "layers": tuple((ctx.add_root(n_l), ctx.add_root(d_l)) for n_l, d_l in self.layers),
            "frame_in": self.frame_in.register_roots(ctx),
            "frame_out": self.frame_out.register_roots(ctx),
        }


@dataclass(frozen=True)
class CompositeMaskNode(IRNode):
    """Merged unprobed adjacent mask elements in application order ``(m1, m2, ...)``."""

    elements: tuple[OpticalElement, ...]
    frame: Frame
    n: Node
    band_limited: bool = True
    symmetries: Symmetry = Symmetry.NONE
    label: str = ""

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        return {
            "elements": tuple(el.register_roots(ctx) for el in self.elements),
            "frame": self.frame.register_roots(ctx),
            "n": ctx.add_root(self.n),
        }


@dataclass(frozen=True)
class IRSegment:
    """Contiguous sequence of IR nodes assigned to a single propagation ``Family``."""

    family: Family
    nodes: tuple[IRNode, ...]
    source_family: Family | None = None
