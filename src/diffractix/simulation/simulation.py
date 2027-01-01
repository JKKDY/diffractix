"""Physics-agnostic compiled Simulation executing CompiledStages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from diffractix.geometry.frame import Frame, FrameSlots
from diffractix.graph import ComplexParameter, InputNode, Parameter, Program
from diffractix.system.info import ComplexParameterData

from .info import CompiledStage, SimulationInput
from .result import ProbeRecord, SimulationResult, SimulationResultTracer

if TYPE_CHECKING:
    from diffractix.solver.constraint import Constraint, ConstraintDescriptor
    from diffractix.system.info import ElementData, ParameterData


class InitialValues:
    """Editable copy of theta, the variable Parameters' values, indexed by ``Parameter``."""

    def __init__(self, values: Sequence[float], parameter_indices: Mapping[int, int]):
        self.values = np.array(values, dtype=float, copy=True)
        self._parameter_indices = dict(parameter_indices)

    def _index(self, parameter: Parameter) -> int:
        if not isinstance(parameter, Parameter):
            raise TypeError(
                "Initial values can only be indexed by a Parameter or its direct InputNode handle."
            )
        if id(parameter) not in self._parameter_indices:
            raise KeyError(f"Parameter {parameter!r} is not part of this Simulation's theta.")
        return self._parameter_indices[id(parameter)]

    def __getitem__(self, parameter: Parameter | ComplexParameter | InputNode):
        if isinstance(parameter, InputNode):
            parameter = parameter.node
        if isinstance(parameter, ComplexParameter):
            return complex(
                self.values[self._index(parameter.real)],
                self.values[self._index(parameter.imag)],
            )
        return self.values[self._index(parameter)]

    def __setitem__(self, parameter: Parameter | ComplexParameter | InputNode, value):
        if isinstance(parameter, InputNode):
            parameter = parameter.node
        if isinstance(parameter, ComplexParameter):
            real, imag = self._index(parameter.real), self._index(parameter.imag)
            value = parameter._validate_value(value)
            self.values[[real, imag]] = (value.real, value.imag)
            return
        index = self._index(parameter)
        value = np.asarray(value)
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise TypeError("An initial value must be a real numeric scalar.")
        if not np.isfinite(value):
            raise ValueError("An initial value must be finite.")
        self.values[index] = value


class Simulation:
    """A compiled optical system, ready to run and optimize."""

    def __init__(
        self,
        *,
        element_data: Sequence[ElementData],
        parameter_data: Sequence[ParameterData],
        callable_constraints: Sequence[tuple[int, Constraint]],
        constraint_descriptors: Sequence[ConstraintDescriptor],
        constraint_program: Program,
        optics_program: Program,
        stages: Sequence[CompiledStage],
        optical_inputs: Sequence[SimulationInput],
        bindings: Mapping[Any, Any] | None = None,
        probe_frames: Sequence[tuple[Frame, FrameSlots, Frame, FrameSlots, ElementData]] = (),
        dag_runner: Any = None,
        polychromatic_runner: Any = None,
    ):
        self.element_data = tuple(element_data)
        self.parameter_data = tuple(parameter_data)
        self._callable_constraints = tuple(callable_constraints)
        self._constraint_descriptors = tuple(constraint_descriptors)
        self._constraint_program = constraint_program
        self._optics_program = optics_program
        self._stages = tuple(stages)
        self._optical_inputs = tuple(optical_inputs)
        self._probe_frames = tuple(probe_frames)
        self._dag_runner = dag_runner
        self._polychromatic_runner = polychromatic_runner
        self.bindings = MappingProxyType(dict(bindings) if bindings is not None else {})

        self._execution_cache: dict[Any, Any] = {}

    @property
    def stages(self) -> tuple[CompiledStage, ...]:
        """Compiled execution stages in propagation order."""
        return self._stages

    @cached_property
    def symbolic(self) -> SimulationResultTracer:
        """Symbolic result for writing ``Solver`` objectives and constraints."""
        if len(self._optical_inputs) < 1:
            raise ValueError("Simulation.symbolic requires at least one source.")
        return SimulationResultTracer(self.element_data, self._optical_inputs[0].initial_state)

    @cached_property
    def grouped_parameter_data(self) -> tuple[ParameterData | ComplexParameterData, ...]:
        """Display metadata with each complete complex pair grouped together."""
        by_id = {info.parameter_id: info for info in self.parameter_data}
        groups: list[ParameterData | ComplexParameterData] = []
        paired_ids: set[int] = set()
        for info in self.parameter_data:
            if info.parameter_id in paired_ids:
                continue
            pair = getattr(info.parameter, "_complex_parameter", None)
            if pair is not None and id(pair.real) in by_id and id(pair.imag) in by_id:
                groups.append(ComplexParameterData(by_id[id(pair.real)], by_id[id(pair.imag)]))
                paired_ids.update((id(pair.real), id(pair.imag)))
            else:
                groups.append(info)
        return tuple(groups)

    @cached_property
    def _initial_values(self) -> np.ndarray:
        """Initial theta in canonical parameter order."""
        values = np.array([parameter.value for parameter in self.parameter_data], dtype=float)
        values.setflags(write=False)
        return values

    @property
    def initial_values(self) -> InitialValues:
        """Editable copy of build-time variable parameter values."""
        return InitialValues(self._initial_values, self._optics_program.parameter_indices)

    def run(self, theta=None) -> SimulationResult:
        """Evaluate ``optics_program(theta)`` once and execute all compiled stages."""
        if self._polychromatic_runner is not None:
            if theta is None:
                theta = self._initial_values
            elif isinstance(theta, InitialValues):
                theta = theta.values
            return self._polychromatic_runner(theta)
        if self._dag_runner is None and len(self._optical_inputs) != 1:
            raise ValueError("Simulation.run() requires exactly one source.")
        if theta is None:
            theta = self._initial_values
        elif isinstance(theta, InitialValues):
            theta = theta.values

        values = self._optics_program.evaluate(theta)
        n_probes = len(self._probe_frames)
        probe_before: list[Any] = [None] * n_probes
        probe_after: list[Any] = [None] * n_probes
        probe_diagnostics: list[Any] = [None] * n_probes

        if self._dag_runner is not None:
            source, state = self._dag_runner(values, probe_before, probe_after, probe_diagnostics)
        else:
            source = self._optical_inputs[0].construct(values)
            state = source

            for stage in self._stages:
                if stage.probe_index is not None and stage.record_before:
                    probe_before[stage.probe_index] = state
                state, diagnostics = stage.execute(state, values)
                if stage.probe_index is not None and stage.record_after:
                    probe_after[stage.probe_index] = state
                    probe_diagnostics[stage.probe_index] = diagnostics

        probe_records: list[ProbeRecord] = []
        for idx, (frame_in, slots_in, frame_out, slots_out, el_data) in enumerate(self._probe_frames):
            probe_records.append(
                ProbeRecord(
                    before=probe_before[idx],
                    after=probe_after[idx],
                    frame=frame_in.with_values(slots_in, values),
                    frame_out=frame_out.with_values(slots_out, values),
                    diagnostics=probe_diagnostics[idx],
                    element_data=el_data,
                )
            )

        states = [source, *(rec.after for rec in probe_records)]
        if not probe_records or probe_records[-1].after is not state:
            states.append(state)

        return SimulationResult(
            theta=theta,
            parameter_data=self.parameter_data,
            element_data=self.element_data,
            optical_values=values,
            source=source,
            final=state,
            states=tuple(states),
            probe_records=tuple(probe_records),
        )

    def __str__(self) -> str:
        def render_table(headers, rows):
            widths = [
                max([len(header), *(len(row[i]) for row in rows)])
                for i, header in enumerate(headers)
            ]

            def format_row(row):
                return "    ".join(value.ljust(width) for value, width in zip(row, widths))

            divider = "-" * (sum(widths) + 4 * (len(widths) - 1))
            return [format_row(headers), divider, *(format_row(row) for row in rows)]

        has_paths = any(element.path for element in self.element_data)
        headers = ["#", "Type", "Label", *(["Path"] if has_paths else []), "Recorded"]
        rows = [
            (
                str(element.position),
                element.type_name,
                element.label or "-",
                *([".".join(element.path) if element.path else "-"] if has_paths else []),
                "yes" if element.probe_index is not None else "no",
            )
            for element in self.element_data
        ]

        def source_name(state):
            kind = type(state)
            return kind.__bases__[0].__name__ if getattr(kind, "_is_numerical", False) else kind.__name__

        sources = ", ".join(source_name(item.initial_state) for item in self._optical_inputs) or "-"
        lines = [
            "Compiled Simulation",
            "",
            *(render_table(headers, rows) if rows else ["(no elements)"]),
            "",
            f"Source: {sources}",
            f"Stages: {len(self._stages)}",
            f"Variables: {len(self.parameter_data)}",
            f"Constraints: {len(self._constraint_descriptors) + len(self._callable_constraints)}",
        ]
        return "\n".join(lines)
