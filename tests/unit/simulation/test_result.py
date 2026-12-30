"""Boundary views use frozen element identity and preserve trace ordering."""

import numpy as np
import pytest

from diffractix import Frame
from diffractix.backend import grad, jit, xp
from diffractix.graph import Symbol, SymbolicControlFlowError, precompile
from diffractix.simulation.result import (
    ProbeRecord,
    ResultSymbolKey,
    ResultSymbolKind,
    SimulationResult,
    SimulationResultTracer,
    SimulationResultView,
)
from diffractix.states import Diagnostics, Ray, RayBundle
from diffractix.system.info import ElementData, ParameterData


def make_result(elements, *, positions=None, states=None, unrecorded=()):
    elements = tuple(elements)
    if states is None:
        states = tuple(
            Ray.numerical_type()(x=0.001 * index, dx=0.01 * index, dz=1.0, n=1.0)
            for index in range(len(elements) + 1)
        )
    if positions is None:
        positions = list(range(len(states)))

    data = []
    probe_records = []
    probe_idx = 0
    for index, element in enumerate(elements):
        is_recorded = element not in unrecorded
        assigned_probe = probe_idx if is_recorded else None
        el_data = ElementData(
            id(element),
            index,
            "Lens",
            f"Lens {index}",
            None,
            frozenset(),
            ("f",),
            (0,),
            probe_index=assigned_probe,
        )
        data.append(el_data)
        if is_recorded:
            probe_records.append(
                ProbeRecord(
                    before=states[index],
                    after=states[index + 1],
                    frame=Frame(z=float(positions[index])).numeric(),
                    frame_out=Frame(z=float(positions[index + 1])).numeric(),
                    diagnostics=Diagnostics(method="test", valid=True),
                    element_data=el_data,
                )
            )
            probe_idx += 1

    return SimulationResult(
        theta=[],
        parameter_data=(),
        element_data=tuple(data),
        optical_values=(0.1,),
        source=states[0],
        final=states[-1],
        states=states,
        probe_records=tuple(probe_records),
    )


def test_stage_views_align_states_positions_and_metadata():
    first, second = object(), object()
    result = make_result((first, second), positions=[0.0, 0.1, 0.1])
    assert result.source is result.initial is result.states[0]
    assert result.final is result.states[2]
    assert len(result.stages) == 2
    expected_z = [(0.0, 0.1), (0.1, 0.1)]
    for index, element in enumerate((first, second)):
        view = result[element]
        assert view.before is result.states[index]
        assert view.after is result.states[index + 1]
        assert result.stage(element).before is result.stages[index].before is view.before
        assert view.z_start == view.frame.z == pytest.approx(expected_z[index][0])
        assert view.z_end == view.frame_out.z == pytest.approx(expected_z[index][1])
        assert view.diagnostics == Diagnostics(method="test", valid=True)
        info = result.element_data[index]
        assert info.element_id == id(element)
        assert dict(zip(info.parameter_names, (result._optical_values[i] for i in info.parameter_indices))) == {"f": 0.1}


def test_repeated_element_occurrences_select_distinct_boundary_pairs():
    repeated, middle = object(), object()
    result = make_result((repeated, middle, repeated), positions=[0.0, 0.1, 0.1, 0.4])
    for occurrence, index, z_pair in ((0, 0, (0.0, 0.1)), (1, 2, (0.1, 0.4))):
        view = result[repeated, occurrence]
        assert view.before is result.states[index]
        assert view.after is result.states[index + 1]
        assert result.stage(repeated, occurrence).after is view.after
        assert view.z_start == pytest.approx(z_pair[0])
        assert view.z_end == pytest.approx(z_pair[1])


def test_unrecorded_element_explains_record_mode():
    recorded, fused = object(), object()
    result = make_result((recorded, fused), unrecorded=(fused,))
    assert len(result.stages) == 1
    assert result[recorded].before is result.initial
    with pytest.raises(KeyError, match="was not recorded"):
        result[fused]


def test_result_view_exposes_stages_and_preserves_lookup_errors():
    repeated = object()
    result = make_result((repeated, repeated), positions=[0.0, 0.1, 0.2])
    view = result.view()
    assert isinstance(view, SimulationResultView)
    assert view.source is result.source
    assert view.initial is result.initial
    assert view.final is result.final
    assert view[repeated, 1].before is result.states[1]
    assert view[repeated, 1].after is result.final
    assert view[repeated, 1].z_start == pytest.approx(0.1)
    assert view[repeated, 1].z_end == pytest.approx(0.2)
    with pytest.raises(ValueError, match="occurs"):
        view[repeated]
    with pytest.raises(IndexError, match="occurrence"):
        view[repeated, 2]
    with pytest.raises(KeyError, match="not part"):
        view[object()]
    with pytest.raises(AttributeError):
        view.plot()
    with pytest.raises(AttributeError):
        view.initial = result.final
    with pytest.raises(AttributeError):
        view._result = result


def test_result_view_preserves_derivatives_and_jit():
    element = object()

    def evaluate(x):
        states = (
            Ray.numerical_type()(x=x, dx=0.0, dz=1.0, n=1.0),
            Ray.numerical_type()(x=x**2, dx=0.0, dz=1.0, n=1.0),
        )
        return make_result((element,), states=states).view()[element].after.x

    assert grad(evaluate)(2.0) == pytest.approx(4.0)
    assert jit(grad(evaluate))(2.0) == pytest.approx(4.0)


def test_result_tracer_builds_deduplicated_symbols_for_each_access():
    first, second = object(), object()
    result = make_result((first, second, first))
    trace = SimulationResultTracer(result.element_data, result.initial)
    keys = [
        trace.initial.x.key,
        trace.final.dx.key,
        trace[first, 0].before.x.key,
        trace[first, 1].after.dx.key,
        trace[second].z_start.key,
        trace[second].z_end.key,
    ]
    assert keys == [
        ResultSymbolKey(ResultSymbolKind.INITIAL, name="x"),
        ResultSymbolKey(ResultSymbolKind.FINAL, name="dx"),
        ResultSymbolKey(ResultSymbolKind.BEFORE, 0, "x"),
        ResultSymbolKey(ResultSymbolKind.AFTER, 2, "dx"),
        ResultSymbolKey(ResultSymbolKind.Z_START, 1),
        ResultSymbolKey(ResultSymbolKind.Z_END, 1),
    ]
    assert trace.source.x.key == trace.initial.x.key
    assert isinstance(trace[second].after.x, Symbol)
    assert trace[second].after.x.key == trace[second, 0].after.x.key
    program = precompile((trace[second].after.x + trace[second].after.x,))
    assert len(program.runtime_symbols) == 1
    assert program.evaluate([], {trace[second].after.x.key: 3.0}) == (6.0,)


def test_result_tracer_matches_view_lookup_errors_and_rejects_truth_testing():
    element = object()
    result = make_result((element, element))
    trace = SimulationResultTracer(result.element_data, result.initial)
    for accessor in (result.view(), trace):
        with pytest.raises(ValueError, match="occurs"):
            accessor[element]
        with pytest.raises(IndexError, match="occurrence"):
            accessor[element, 2]
        with pytest.raises(TypeError, match="occurrence"):
            accessor[element, True]
        with pytest.raises(KeyError, match="not part"):
            accessor[object()]
        with pytest.raises(TypeError, match="Expected result"):
            accessor[element, 0, 1]
    for symbolic in (trace.initial, trace[element, 0], trace.final.x):
        with pytest.raises(SymbolicControlFlowError):
            bool(symbolic)


def test_result_tracer_attribute_checks_and_unsupported_operations():
    element = object()
    result = make_result((element,))
    trace = SimulationResultTracer(result.element_data, result.initial)
    assert isinstance(trace.final, SimulationResultTracer.SymbolicState)
    assert isinstance(trace[element], SimulationResultTracer.OpticalStage)
    assert hasattr(trace.final, "x") == hasattr(result.view().final, "x")
    assert getattr(trace.final, "missing", 7) == getattr(result.view().final, "missing", 7)
    with pytest.raises(AttributeError, match=r"Ray.*missing"):
        trace.final.missing
    with pytest.raises(SymbolicControlFlowError):
        trace.final == trace.final
    with pytest.raises(SymbolicControlFlowError):
        trace.initial != trace.final
    with pytest.raises(SymbolicControlFlowError):
        trace[element] == trace[element]
    with pytest.raises(SymbolicControlFlowError):
        trace.final.position[0]
    with pytest.raises(SymbolicControlFlowError, match=r"State method .*Ray.scale"):
        trace.final.scale(1.0)


def test_result_tracer_falls_back_for_dynamic_state_attributes():
    class DynamicState:
        def __getattr__(self, name):
            if name == "power":
                return 3.0
            raise AttributeError(name)

    trace = SimulationResultTracer((), DynamicState())
    with pytest.raises(SymbolicControlFlowError, match=r"Dynamic state attribute DynamicState.power"):
        trace.final.power


def test_ambiguous_or_unknown_element_has_useful_lookup_errors():
    repeated = object()
    result = make_result((repeated, repeated))
    with pytest.raises(ValueError, match="occurs 2 times.*Specify occurrence"):
        result.stage(repeated)
    with pytest.raises(KeyError, match="not part"):
        result.stage(object())


@pytest.mark.parametrize(
    "occurrence,error",
    [
        (-1, IndexError),
        (2, IndexError),
        (True, TypeError),
        (1.5, TypeError),
        ("1", TypeError),
    ],
)
def test_invalid_occurrence_is_rejected(occurrence, error):
    element = object()
    result = make_result((element, element))
    with pytest.raises(error, match="occurrence"):
        result.stage(element, occurrence)


def test_numpy_integer_occurrence_and_tuple_lookup_work_but_numerical_index_does_not():
    element = object()
    result = make_result((element, element))
    assert result[element, np.int64(1)].after is result.final
    assert result.stages[0].before is result.initial
    with pytest.raises(KeyError, match="not part"):
        result[0]


@pytest.mark.parametrize("key", [(), (object(),), (object(), 0, "extra")])
def test_malformed_subscript_tuple_is_rejected(key):
    result = make_result(())
    with pytest.raises(TypeError, match="Expected result"):
        result[key]


def test_constructor_rejects_mismatched_theta_and_parameter_data():
    source = make_result((object(),))
    with pytest.raises(ValueError, match="theta and parameter_data"):
        SimulationResult(
            theta=[1.0],
            parameter_data=(),
            element_data=source.element_data,
            optical_values=source._optical_values,
            source=source.source,
            final=source.final,
            states=source.states,
            probe_records=source._probe_records,
        )


def test_result_snapshots_sequence_containers_and_theta_not_live_parameter_values():
    source = make_result((object(),))
    theta = np.array([0.2])
    parameters = [ParameterData(123, "f", 0.1, 0.0, 1.0, 0)]
    elements = list(source.element_data)
    states = list(source.states)
    records = list(source._probe_records)
    values = [0.1]
    result = SimulationResult(
        theta=theta,
        parameter_data=parameters,
        element_data=elements,
        optical_values=values,
        source=states[0],
        final=states[-1],
        states=states,
        probe_records=records,
    )
    theta[:] = 0.9
    for sequence in (parameters, elements, states, records, values):
        sequence.clear()
    np.testing.assert_array_equal(result.theta, [0.2])
    assert result.parameter_data[0].value == 0.1
    assert len(result.element_data) == len(result._optical_values) == len(result.stages) == 1
    assert len(result.states) == 2


@pytest.mark.parametrize("state_kind", ["ray", "bundle"])
def test_string_result_reports_source_final_stages_and_states(state_kind):
    element = object()
    if state_kind == "bundle":
        states = tuple(
            RayBundle.numerical_type()(
                X=xp.array([[0.001 + offset, 0.0, 0.0], [0.002 + offset, 0.0, 0.0]]),
                d=xp.array([[0.01, 0.0, 1.0], [0.02, 0.0, 1.0]]),
                n=1.0,
            )
            for offset in (0.0, 0.001)
        )
    else:
        states = None
    result = make_result((element,), states=states)
    text = str(result)
    assert "SimulationResult(" in text
    assert "recorded_stages=1" in text
    assert "states=2" in text
    assert result[element].after is result.final


@pytest.mark.parametrize("name", ["at", "after", "z_at", "z_after"])
def test_removed_position_probing_accessors_stay_absent(name):
    """Interior probing is unsupported; use indexed stage boundary views."""
    assert not hasattr(make_result((object(),)), name)


def test_symbolic_and_numerical_results_expose_the_same_stages():
    first, second = object(), object()
    result = make_result((first, second, first))
    trace = SimulationResultTracer(result.element_data, result.initial)
    assert len(trace.stages) == len(result.stages) == len(result.view().stages) == 3
    assert all(a.after is b.after for a, b in zip(result.view().stages, result.stages))
    keys = [stage.after.x.key for stage in trace.stages]
    assert keys == [ResultSymbolKey(ResultSymbolKind.AFTER, index, "x") for index in range(3)]
    assert [stage.z_end.key for stage in trace.stages] == [
        ResultSymbolKey(ResultSymbolKind.Z_END, index) for index in range(3)
    ]


def test_symbolic_stages_of_an_empty_system_are_empty():
    trace = SimulationResultTracer((), make_result(()).initial)
    assert trace.stages == ()


def test_runtime_symbol_resolution_rejects_keys_it_did_not_create():
    from diffractix.simulation.result import resolve_symbol

    result = make_result((object(),))
    assert resolve_symbol(ResultSymbolKey(ResultSymbolKind.Z_END, 0), result) == 1.0
    with pytest.raises(KeyError, match="Unsupported runtime Symbol: 'x'"):
        resolve_symbol("x", result)
    with pytest.raises(KeyError, match="Unknown result Symbol"):
        resolve_symbol(ResultSymbolKey("not a kind", 0, "x"), result)


def test_symbolic_states_hide_private_attributes_and_stages_cannot_be_compared():
    trace = SimulationResultTracer(make_result((object(),)).element_data, make_result(()).initial)
    with pytest.raises(AttributeError, match="Private state attribute .*_hidden cannot be traced"):
        trace.final._hidden
    stage = trace.stages[0]
    for compare in (lambda: stage == stage, lambda: stage != 1):
        with pytest.raises(SymbolicControlFlowError, match="stages cannot be compared"):
            compare()
