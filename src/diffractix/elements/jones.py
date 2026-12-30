"""Local polarization elements: Polarizer, Retarder, and general Jones matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import abcd_identity_4x4


def _rot2(angle: Any) -> Any:
    c = xp.cos(angle)
    s = xp.sin(angle)
    return xp.stack([xp.stack([c, -s]), xp.stack([s, c])])


@dataclass(eq=False, kw_only=True)
class Polarizer(OpticalElement):
    """Ideal linear polarizer with transmission axis at ``angle`` [rad] from ``+x``."""

    angle: Node = 0.0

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

    def jones(self, x: Any, y: Any, wavelength: Any) -> Any:
        c = xp.cos(self.angle)
        s = xp.sin(self.angle)
        return xp.stack([xp.stack([c * c, c * s]), xp.stack([c * s, s * s])])

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        return self.jones(x, y, wavelength)


@dataclass(eq=False, kw_only=True)
class Retarder(OpticalElement):
    """Ideal waveplate / retarder with fast axis ``angle`` [rad] and ``retardance`` [rad]."""

    angle: Node = 0.0
    retardance: Node = 0.0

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

    def jones(self, x: Any, y: Any, wavelength: Any) -> Any:
        R = _rot2(self.angle)
        R_inv = _rot2(-self.angle)
        z = 0.0 * self.retardance
        o = 1.0 + z
        phase = xp.exp(1j * self.retardance)
        D = xp.stack([xp.stack([o + 0.0j, z + 0.0j]), xp.stack([z + 0.0j, phase])])
        return xp.matmul(xp.matmul(R, D), R_inv)

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        return self.jones(x, y, wavelength)


@dataclass(eq=False, kw_only=True)
class Jones(OpticalElement):
    """Arbitrary uniform ``2x2`` complex Jones matrix element."""

    j00: Node = 1.0
    j01: Node = 0.0
    j10: Node = 0.0
    j11: Node = 1.0

    @classmethod
    def from_matrix(cls, matrix: Any, *, label: str | None = None) -> Jones:
        arr = np.asarray(matrix)
        if arr.shape != (2, 2):
            raise ValueError(f"Jones matrix must have shape (2, 2), got {arr.shape}.")
        return cls(
            j00=arr[0, 0].item(),
            j01=arr[0, 1].item(),
            j10=arr[1, 0].item(),
            j11=arr[1, 1].item(),
            label=label,
        )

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

    def jones(self, x: Any, y: Any, wavelength: Any) -> Any:
        return xp.stack([
            xp.stack([self.j00, self.j01]),
            xp.stack([self.j10, self.j11]),
        ])

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        return self.jones(x, y, wavelength)
