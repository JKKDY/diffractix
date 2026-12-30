"""Metadata dataclasses for declarative placements and compiled elements/parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any

from diffractix.core import OpticalBase
from diffractix.geometry import Frame
from diffractix.graph import Node, Parameter

if TYPE_CHECKING:
    from diffractix.elements import OpticalElement


@dataclass(eq=False, frozen=True)
class CallSite:
    """Location in user code where an element was added, used in error messages."""

    file: str
    line: int
    call_index: int

    def __str__(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass(frozen=True)
class ElementData:
    """Resolved element metadata; parameter indices address optics-program outputs."""

    element_id: int
    position: int
    type_name: str
    label: str | None
    path: tuple[str, ...] | None
    variable_parameter_ids: frozenset[int]
    parameter_names: tuple[str, ...] = ()
    parameter_indices: tuple[int, ...] = ()
    element: OpticalBase | None = field(default=None, repr=False, compare=False)
    probe_index: int | None = None


@dataclass(frozen=True)
class ParameterData:
    parameter_id: int
    name: str | None
    value: float
    lower_bound: float
    upper_bound: float
    parameter_index: int | None
    parameter: Parameter | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ComplexParameterData:
    """Grouped reporting data for the real and imaginary theta entries."""

    real: ParameterData
    imag: ParameterData

    @property
    def name(self) -> str | None:
        return self.real.name.removesuffix(".real") if self.real.name is not None else None

    @property
    def value(self) -> complex:
        return complex(self.real.value, self.imag.value)

    @property
    def bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return (
            (self.real.lower_bound, self.real.upper_bound),
            (self.imag.lower_bound, self.imag.upper_bound),
        )


@dataclass(frozen=True)
class Placement:
    """An element added to a system, including its requested position/pose and call site."""

    element: OpticalBase
    z: Node | Real | None = None
    x: Node | Real | None = None
    angle: Node | Real | None = None
    d: Node | Real | None = None
    frame: Frame | None = None
    at: Any = None
    call_site: CallSite | None = None
    path: tuple[str, ...] | None = None

    def describe(self, index: int | None = None) -> str:
        element_type = type(self.element).__name__
        label = getattr(self.element, "label", None)

        index_part = f" #{index}" if index is not None else ""
        label_part = f" '{label}'" if label else ""
        site_part = f" added at {self.call_site.file}:{self.call_site.line}" if self.call_site else ""

        return f"Placement{index_part} ({element_type}{label_part}){site_part}"


@dataclass(frozen=True)
class ResolvedPlacement:
    """A placement with its propagation medium resolved."""

    placement: Placement
    refractive_index: Node

    @property
    def element(self) -> OpticalElement:
        return self.placement.element  # type: ignore[return-value]
