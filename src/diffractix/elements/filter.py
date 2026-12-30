"""Uniform optical filter (attenuator / phase plate) element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import abcd_identity_4x4


@dataclass(eq=False, kw_only=True)
class Filter(OpticalElement):
    """Spatially uniform filter with power transmission ``transmission`` and phase ``phase``."""

    transmission: Node = 1.0
    phase: Node = 0.0

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        self.require(self.transmission >= 0, label=f"{self.label}: transmission >= 0")
        self.require(self.transmission <= 1, label=f"{self.label}: transmission <= 1")

    @property
    def band_limited(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.UNIFORM

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        return (1.0, 0.0, 0.0, 1.0)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        return abcd_identity_4x4()

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        tau = self.transmission
        amp = xp.where(tau > 0.0, xp.sqrt(xp.where(tau > 0.0, tau, 1.0)), 0.0)
        return amp * xp.exp(1j * self.phase) * xp.ones_like(x)
