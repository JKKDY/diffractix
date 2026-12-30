"""Free-space / homogeneous medium propagation element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import _is_unset, abcd_4x4_from_2x2


@dataclass(eq=False, kw_only=True)
class Space(OpticalElement):
    """Homogeneous propagation over a distance ``d`` in medium ``n``."""

    d: Node
    n: Node | None = None

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        self.require(self.d >= 0, label=f"{self.label}: d >= 0")
        if not _is_unset(self.n):
            self.require(self.n > 0, label=f"{self.label}: n > 0")

    @property
    def element_length(self) -> Node:
        return self.d

    @property
    def medium_in(self) -> Node | None:
        return None if _is_unset(self.n) else self.n

    @property
    def medium_out(self) -> Node | None:
        return None if _is_unset(self.n) else self.n

    @property
    def is_propagation(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.UNIFORM

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        return (1.0, self.d, 0.0, 1.0)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        return abcd_4x4_from_2x2(1.0, self.d, 0.0, 1.0)
