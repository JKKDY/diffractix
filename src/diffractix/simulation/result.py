"""Numerical and symbolic simulation results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from inspect import getattr_static
from numbers import Integral
from typing import TYPE_CHECKING, Any

from diffractix.backend import xp
from diffractix.geometry import Frame
from diffractix.graph import Symbol, SymbolicControlFlowError
from diffractix.states.protocols import Diagnostics
from diffractix.states.state import OpticalState

if TYPE_CHECKING:
    from diffractix.system.info import ElementData, ParameterData


@dataclass(frozen=True)
class ProbeRecord:
    """Recorded states, frames, and diagnostics for one probed element."""

    before: OpticalState
    after: OpticalState
    frame: Frame
    frame_out: Frame
    diagnostics: Diagnostics | None
    element_data: ElementData


def _lookup_probe_index(
    recorded_positions: dict[int, list[int]],
    unrecorded_ids: frozenset[int],
    element: Any,
    occurrence: int | None,
) -> int:
    el_id = id(element)
    if el_id not in recorded_positions:
        if el_id in unrecorded_ids:
            label = getattr(element, "label", None)
            name = f"{type(element).__name__} '{label}'" if label else repr(element)
            raise KeyError(
                f"Element {name} was not recorded (it was fused away or excluded by the "
                "record mode). Pass record='all' or record=[element] to System.build() "
                "to record it."
            )
        raise KeyError(f"Element {element!r} is not part of this simulation.")

    locations = recorded_positions[el_id]
    if occurrence is None:
        if len(locations) > 1:
            raise ValueError(
                f"Element {element!r} occurs {len(locations)} times in this simulation. "
                "Specify occurrence= to select one."
            )
        return locations[0]
    if isinstance(occurrence, bool) or not isinstance(occurrence, Integral):
        raise TypeError(f"occurrence must be an integer, got {type(occurrence).__name__}.")
    if occurrence < 0 or occurrence >= len(locations):
        raise IndexError(
            f"Element {element!r} has {len(locations)} occurrence(s); "
            f"occurrence {occurrence} is out of range."
        )
    return locations[occurrence]


class SimulationResult:
    """Numerical optical states, frames, and diagnostics produced by running a `Simulation`."""

    class Stage:
        """One recorded element's stage: states entering and leaving it, pose, and diagnostics."""

        def __init__(self, record: ProbeRecord):
            self._record = record

        @property
        def before(self) -> OpticalState:
            """Optical state entering the element."""
            return self._record.before

        @property
        def after(self) -> OpticalState:
            """Optical state leaving the element."""
            return self._record.after

        @property
        def frame(self) -> Frame:
            """World 3D Frame at the element's input."""
            return self._record.frame

        @property
        def frame_out(self) -> Frame:
            """World 3D Frame at the element's output."""
            return self._record.frame_out

        @property
        def diagnostics(self) -> Diagnostics | None:
            """Optional diagnostics emitted by the compiled stage."""
            return self._record.diagnostics

        @property
        def z_start(self) -> Any:
            """Input z-coordinate [m]."""
            return self._record.frame.z

        @property
        def z_end(self) -> Any:
            """Output z-coordinate [m]."""
            return self._record.frame_out.z

    def __init__(
        self,
        *,
        theta: Any,
        parameter_data: Sequence[ParameterData],
        element_data: Sequence[ElementData],
        optical_values: Sequence[Any],
        source: OpticalState,
        final: OpticalState,
        states: Sequence[OpticalState],
        probe_records: Sequence[ProbeRecord],
        by_wavelength: Sequence[SimulationResult] | None = None,
        wavelengths: Sequence[float] | None = None,
    ):
        self.theta = xp.array(theta)
        self.parameter_data = tuple(parameter_data)
        self.element_data = tuple(element_data)
        self._optical_values = tuple(optical_values)
        self._source = source
        self._final = final
        self.states = tuple(states)
        self._probe_records = tuple(probe_records)
        self._by_wavelength = None if by_wavelength is None else tuple(by_wavelength)
        self._wavelengths = None if wavelengths is None else tuple(float(w) for w in wavelengths)

        if len(self.theta) != len(self.parameter_data):
            raise ValueError("theta and parameter_data must have the same length.")

        self._recorded_positions: dict[int, list[int]] = {}
        unrecorded: set[int] = set()
        for el in self.element_data:
            if el.probe_index is not None:
                self._recorded_positions.setdefault(el.element_id, []).append(el.probe_index)
            else:
                unrecorded.add(el.element_id)
        self._unrecorded_ids: frozenset[int] = frozenset(
            unrecorded - set(self._recorded_positions)
        )

    @property
    def source(self) -> OpticalState:
        """Optical state at the beginning of the simulation."""
        return self._source

    @property
    def initial(self) -> OpticalState:
        """Alias for ``source``."""
        return self._source

    @property
    def final(self) -> OpticalState:
        """Optical state at the end of the simulation."""
        return self._final

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Recorded stages in propagation order."""
        return tuple(self.Stage(record) for record in self._probe_records)

    @property
    def by_wavelength(self) -> tuple[SimulationResult, ...]:
        """Per-wavelength ``SimulationResult``s (length 1 for monochromatic runs)."""
        return (self,) if self._by_wavelength is None else self._by_wavelength

    @property
    def wavelengths(self) -> tuple[float, ...]:
        """Wavelengths [m] simulated in this result."""
        if self._wavelengths is not None:
            return self._wavelengths
        wl = getattr(self._source, "wavelength", None)
        return () if wl is None else (wl,)

    def view(self) -> SimulationResultView:
        """Return a read-only view of this result for solver callbacks."""
        return SimulationResultView(self)

    def stage(self, element: Any, occurrence: int | None = None) -> Stage:
        """Return the recorded stage for ``element``."""
        idx = _lookup_probe_index(
            self._recorded_positions, self._unrecorded_ids, element, occurrence
        )
        return self.Stage(self._probe_records[idx])

    def __getitem__(self, key: Any) -> Stage:
        if isinstance(key, tuple):
            if len(key) != 2:
                raise TypeError("Expected result[element] or result[element, occurrence].")
            element, occurrence = key
            return self.stage(element, occurrence=occurrence)
        return self.stage(key)

    def __str__(self) -> str:
        source_name = type(self._source).__name__
        final_name = type(self._final).__name__
        return (
            f"SimulationResult(source={source_name}, final={final_name}, "
            f"recorded_stages={len(self._probe_records)}, states={len(self.states)})"
        )


@dataclass(frozen=True)
class SimulationResultView:
    """Restricted read-only interface to a ``SimulationResult`` for solver callbacks."""

    _result: SimulationResult

    @property
    def source(self) -> OpticalState:
        return self._result.source

    @property
    def initial(self) -> OpticalState:
        return self._result.initial

    @property
    def final(self) -> OpticalState:
        return self._result.final

    @property
    def stages(self) -> tuple[SimulationResult.Stage, ...]:
        return self._result.stages

    @property
    def by_wavelength(self) -> tuple[SimulationResultView, ...]:
        return tuple(res.view() for res in self._result.by_wavelength)

    @property
    def wavelengths(self) -> tuple[float, ...]:
        return self._result.wavelengths

    def __getitem__(self, key: Any) -> SimulationResult.Stage:
        return self._result[key]


class ResultSymbolKind(Enum):
    """Which part of a ``SimulationResult`` a result Symbol stands for."""

    INITIAL = auto()
    FINAL = auto()
    BEFORE = auto()
    AFTER = auto()
    Z_START = auto()
    Z_END = auto()


@dataclass(frozen=True)
class ResultSymbolKey:
    """Key of a Symbol produced by ``SimulationResultTracer``."""

    kind: ResultSymbolKind
    index: int | None = None
    name: str | None = None
    channel: int | None = None


def resolve_symbol(key: Any, result: SimulationResult) -> Any:
    """Return the value a result Symbol's key stands for in a ``SimulationResult``."""
    if not isinstance(key, ResultSymbolKey):
        raise KeyError(f"Unsupported runtime Symbol: {key!r}.")

    if key.channel is not None:
        result = result.by_wavelength[key.channel]

    if key.kind is ResultSymbolKind.INITIAL:
        return getattr(result.initial, key.name)
    if key.kind is ResultSymbolKind.FINAL:
        return getattr(result.final, key.name)
    if key.kind is ResultSymbolKind.BEFORE:
        return getattr(result.stages[key.index].before, key.name)
    if key.kind is ResultSymbolKind.AFTER:
        return getattr(result.stages[key.index].after, key.name)
    if key.kind is ResultSymbolKind.Z_START:
        return result.stages[key.index].z_start
    if key.kind is ResultSymbolKind.Z_END:
        return result.stages[key.index].z_end

    raise KeyError(f"Unknown result Symbol: {key!r}.")


class _ResultSymbol(Symbol):
    def __getitem__(self, index):
        raise SymbolicControlFlowError(
            "Indexing symbolic result values requires runtime evaluation."
        )


class SimulationResultTracer:
    """Symbolic ``SimulationResult`` for writing ``Solver`` objectives and constraints."""

    class SymbolicState:
        """Symbolic state whose attribute reads emit ``ResultSymbolKey`` Symbols."""

        def __init__(
            self,
            state: OpticalState,
            kind: ResultSymbolKind,
            index: int | None = None,
            channel: int | None = None,
        ):
            self._state = state
            self._kind = kind
            self._index = index
            self._channel = channel

        def __getattr__(self, name: str):
            state_type = type(self._state).__name__
            if name.startswith("_"):
                raise AttributeError(
                    f"Private state attribute {state_type}.{name} cannot be traced."
                )
            try:
                attribute = getattr_static(self._state, name)
            except AttributeError:
                if getattr_static(type(self._state), "__getattr__", None) is not None:
                    raise SymbolicControlFlowError(
                        f"Dynamic state attribute {state_type}.{name} requires runtime evaluation."
                    ) from None
                raise AttributeError(
                    f"State {state_type} has no attribute {name!r}."
                ) from None
            if callable(attribute):
                raise SymbolicControlFlowError(
                    f"State method {state_type}.{name} requires runtime evaluation."
                )
            return _ResultSymbol(ResultSymbolKey(self._kind, self._index, name, self._channel))

        def __bool__(self):
            raise SymbolicControlFlowError("Symbolic values cannot be used as Python booleans.")

        def __eq__(self, other):
            raise SymbolicControlFlowError(
                "Symbolic states cannot be compared in Python control flow."
            )

        def __ne__(self, other):
            raise SymbolicControlFlowError(
                "Symbolic states cannot be compared in Python control flow."
            )

    class OpticalStage:
        """Symbolic stage mirroring ``SimulationResult.Stage``."""

        def __init__(self, state: OpticalState, index: int, channel: int | None = None):
            self._state = state
            self._index = index
            self._channel = channel

        @property
        def before(self):
            return SimulationResultTracer.SymbolicState(
                self._state, ResultSymbolKind.BEFORE, self._index, self._channel
            )

        @property
        def after(self):
            return SimulationResultTracer.SymbolicState(
                self._state, ResultSymbolKind.AFTER, self._index, self._channel
            )

        @property
        def z_start(self):
            return Symbol(ResultSymbolKey(ResultSymbolKind.Z_START, self._index, channel=self._channel))

        @property
        def z_end(self):
            return Symbol(ResultSymbolKey(ResultSymbolKind.Z_END, self._index, channel=self._channel))

        def __bool__(self):
            raise SymbolicControlFlowError("Symbolic values cannot be used as Python booleans.")

        def __eq__(self, other):
            raise SymbolicControlFlowError(
                "Symbolic stages cannot be compared in Python control flow."
            )

        def __ne__(self, other):
            raise SymbolicControlFlowError(
                "Symbolic stages cannot be compared in Python control flow."
            )

    def __init__(
        self,
        element_data: Sequence[ElementData],
        state: OpticalState,
        *,
        channel: int | None = None,
    ):
        self._element_data = tuple(element_data)
        self._state = state
        self._channel = channel
        self._recorded_positions: dict[int, list[int]] = {}
        unrecorded: set[int] = set()
        stage_count = 0
        for el in element_data:
            if el.probe_index is not None:
                self._recorded_positions.setdefault(el.element_id, []).append(el.probe_index)
                stage_count = max(stage_count, el.probe_index + 1)
            else:
                unrecorded.add(el.element_id)
        self._unrecorded_ids: frozenset[int] = frozenset(
            unrecorded - set(self._recorded_positions)
        )
        self._stage_count = stage_count

    @property
    def source(self):
        return self.SymbolicState(self._state, ResultSymbolKind.INITIAL, channel=self._channel)

    @property
    def initial(self):
        return self.SymbolicState(self._state, ResultSymbolKind.INITIAL, channel=self._channel)

    @property
    def final(self):
        return self.SymbolicState(self._state, ResultSymbolKind.FINAL, channel=self._channel)

    @property
    def stages(self):
        return tuple(
            self.OpticalStage(self._state, index, channel=self._channel)
            for index in range(self._stage_count)
        )

    @property
    def by_wavelength(self) -> tuple[SimulationResultTracer, ...]:
        from diffractix.states.polychromatic import Polychromatic

        if self._channel is None and isinstance(self._state, Polychromatic):
            return tuple(
                SimulationResultTracer(self._element_data, st, channel=i)
                for i, st in enumerate(self._state.states)
            )
        return (self,)

    @property
    def wavelengths(self) -> tuple[float, ...]:
        from diffractix.states.polychromatic import Polychromatic

        if self._channel is None and isinstance(self._state, Polychromatic):
            return self._state.wavelengths
        wl = getattr(self._state, "wavelength", None)
        return () if wl is None else (wl,)

    def __getitem__(self, key: Any):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise TypeError("Expected result[element] or result[element, occurrence].")
            element, occurrence = key
        else:
            element, occurrence = key, None
        idx = _lookup_probe_index(
            self._recorded_positions, self._unrecorded_ids, element, occurrence
        )
        return self.OpticalStage(self._state, idx, channel=self._channel)
