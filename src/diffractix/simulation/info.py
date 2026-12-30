"""Compiled stage and input descriptors for physics-agnostic Simulation execution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from diffractix.states.protocols import Diagnostics
from diffractix.states.state import OpticalState


@dataclass(frozen=True)
class CompiledStage:
    """One compiled execution stage produced by ``Family.lower``."""

    execute: Callable[[OpticalState, tuple[Any, ...]], tuple[OpticalState, Diagnostics | None]]
    probe_index: int | None = None
    record_before: bool = False
    record_after: bool = False
    label: str = ""


@dataclass(frozen=True)
class SimulationInput:
    """Construct a numerical input state from compiled graph outputs."""

    source_state: OpticalState
    slots: Any
    initial_state: OpticalState

    def construct(self, values: tuple[Any, ...]) -> OpticalState:
        """Build a lightweight numerical copy of the source state from ``values``."""
        return self.source_state.with_values(self.slots, values)
