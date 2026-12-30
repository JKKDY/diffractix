"""Open polymorphic Family compiler target contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from diffractix.compiler.context import CompileContext
    from diffractix.compiler.ir import IRNode, IRSegment
    from diffractix.elements.element import OpticalElement
    from diffractix.simulation.info import CompiledStage
    from diffractix.states.state import OpticalState


class Family(ABC):
    """Open compiler target for a propagation family (4-method contract).

    New propagation models subclass ``Family``, define their own State Protocol
    and runtime state class (``produces``), and plug directly into
    :func:`compile_system` with zero core compiler edits.
    """

    name: str
    produces: ClassVar[type[OpticalState]]
    fallback: Family | None = None

    @abstractmethod
    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        """Compile-time structural check: does ``state_cls`` satisfy this family's State Protocol?"""
        raise NotImplementedError

    @abstractmethod
    def supports(self, element: OpticalElement, ctx: CompileContext) -> bool:
        """Structural check against ``element`` and its representation protocols."""
        raise NotImplementedError

    def optimize(self, segment: IRSegment, ctx: CompileContext) -> IRSegment:
        """Family-specific IR passes (may prepend an ``Enter`` IR node)."""
        return segment

    @abstractmethod
    def lower(self, node: IRNode, slots: Any, ctx: CompileContext) -> CompiledStage:
        """Lower one IR node to a physics-agnostic :class:`CompiledStage`."""
        raise NotImplementedError
