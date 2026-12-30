"""Named observation plane (probe) element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..geometry.symmetry import Symmetry
from .element import OpticalElement
from .protocols import abcd_identity_4x4


@dataclass(eq=False, kw_only=True)
class Plane(OpticalElement):
    """Named observation plane that leaves the light unchanged."""

    @property
    def is_probe(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.UNIFORM

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        return (1.0, 0.0, 0.0, 1.0)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        return abcd_identity_4x4()
