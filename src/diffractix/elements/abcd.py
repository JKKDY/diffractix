"""Arbitrary first-order ABCD matrix element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import _is_unset, abcd_4x4_from_2x2


@dataclass(eq=False, kw_only=True)
class ABCD(OpticalElement):
    """Generic isotropic first-order element given by its 2x2 ``(A, B, C, D)`` matrix."""

    A: Node = 1.0
    B: Node = 0.0
    C: Node = 0.0
    D: Node = 1.0
    d: Node = 0.0
    n: Node | None = None

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        self.require(self.d >= 0, label=f"{self.label}: d >= 0")
        if not _is_unset(self.n):
            self.require(self.n > 0, label=f"{self.label}: n > 0")

    @classmethod
    def from_matrix(cls, matrix: Any, *, d: float = 0.0, n: Any = None, label: str | None = None) -> ABCD:
        arr = np.asarray(matrix)
        if arr.shape != (2, 2):
            raise ValueError(f"ABCD matrix must have shape (2, 2), got {arr.shape}.")
        return cls(
            A=arr[0, 0].item(),
            B=arr[0, 1].item(),
            C=arr[1, 0].item(),
            D=arr[1, 1].item(),
            d=d,
            n=n,
            label=label,
        )

    @property
    def element_length(self) -> Node:
        return self.d

    @property
    def medium_out(self) -> Node | None:
        return None if _is_unset(self.n) else self.n

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.ROTATIONAL | Symmetry.SEPARABLE

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        return (self.A, self.B, self.C, self.D)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        return abcd_4x4_from_2x2(self.A, self.B, self.C, self.D)
