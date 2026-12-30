"""Compiled optical execution, numerical source reconstruction and metadata."""

from dataclasses import dataclass, field

import numpy as np
import pytest

from diffractix import (
    Beamlets,
    Frame,
    GaussianAperture,
    GaussianBeam,
    ModalBeam,
    MomentBeam,
    OpticalState,
    Ray,
    RayBundle,
    Space,
    System,
)
from diffractix.backend import grad, hessian, jacobian, jit, xp
from diffractix.compiler.context import CompileContext
from diffractix.graph import ComplexParameter, Literal, Node, Parameter, Program, compile_graph
from diffractix.simulation.info import CompiledStage, SimulationInput
from diffractix.simulation.result import SimulationResult
from diffractix.simulation.simulation import Simulation
from diffractix.solver.constraint import Constraint, ConstraintDescriptor
from diffractix.states import Diagnostics
from diffractix.system.info import ComplexParameterData, ElementData, ParameterData


@dataclass(eq=False, kw_only=True)
class RecordingState(OpticalState):
    n: Node = 1.0
    value: Node = 0.0
    calls: tuple = ()


def make_simulation(
    roots=(),
    stages=(),
    *,
    source=None,
    parameters=(),
    probe_frames=(),
    bindings=None,
):
    ctx = CompileContext()
    for r in roots:
        ctx.add_root(r if isinstance(r, Node) else Literal(r))
    source = RecordingState(n=1.0, value=0.0) if source is None else source
    source_slots = source.register_roots(ctx)
    program = compile_graph(ctx.roots)

    parameters_by_id = {id(parameter): parameter for parameter in parameters}
    parameter_data = tuple(
        ParameterData(
            pid,
            parameters_by_id[pid].name,
            parameters_by_id[pid].value,
            parameters_by_id[pid].lower_bound,
            parameters_by_id[pid].upper_bound,
            index,
            parameter=parameters_by_id[pid],
        )
        for pid, index in sorted(program.parameter_indices.items(), key=lambda item: item[1])
    )
    elements = tuple(
        ElementData(
            index,
            index,
            "CustomElement",
            f"Stage {index}",
            None,
            frozenset(),
            probe_index=stage.probe_index,
        )
        for index, stage in enumerate(stages)
    )
    init_theta = np.array([p.value for p in parameter_data], dtype=float)
    init_values = program.evaluate(init_theta)
    initial_state = source.with_values(source_slots, init_values)
    sim_input = SimulationInput(source_state=source, slots=source_slots, initial_state=initial_state)
    return Simulation(
        element_data=elements,
        parameter_data=parameter_data,
        callable_constraints=(),
        constraint_descriptors=(),
        constraint_program=compile_graph(()),
        optics_program=program,
        stages=stages,
        optical_inputs=(sim_input,),
        bindings=bindings,
        probe_frames=probe_frames,
    )


def test_constructor_owns_sequence_containers_and_retains_programs_and_bindings():
    simulation = make_simulation()
    elements, parameters, sources, stages = [], [], list(simulation._optical_inputs), []
    descriptors = [ConstraintDescriptor(0, 0, 1, "graph", "bounded graph")]
    deferred = [(1, Constraint(lambda result: result.final.value, label="deferred"))]
    raw_bindings = {"k": Parameter(1.0)}
    copied = Simulation(
        element_data=elements,
        parameter_data=parameters,
        callable_constraints=deferred,
        constraint_descriptors=descriptors,
        constraint_program=simulation._constraint_program,
        optics_program=simulation._optics_program,
        stages=stages,
        optical_inputs=sources,
        bindings=raw_bindings,
    )
    sources.clear()
    deferred.clear()
    descriptors.clear()
    elements.append(object())
    parameters.append(object())
    stages.append(object())
    raw_bindings["extra"] = Parameter(2.0)

    assert copied._optics_program is simulation._optics_program
    assert copied._constraint_program is simulation._constraint_program
    assert copied.element_data == copied.parameter_data == copied.stages == ()
    assert len(copied._optical_inputs) == len(copied._callable_constraints) == len(copied._constraint_descriptors) == 1
    assert "extra" not in copied.bindings
    assert all(
        isinstance(value, tuple)
        for value in (
            copied.element_data,
            copied.parameter_data,
            copied._optical_inputs,
            copied.stages,
            copied._callable_constraints,
            copied._constraint_descriptors,
        )
    )


def test_zero_stage_run_returns_an_independent_numerical_source():
    source = RecordingState(value=3.0)
    simulation = make_simulation(source=source)

    result = simulation.run()

    assert isinstance(result, SimulationResult)
    assert result.source is result.initial is result.final
    assert result.source is not source
    assert result.source.value == 3.0
    assert result.states == (result.source, result.final)
    assert result.stages == ()


@pytest.mark.parametrize("count", [0, 2])
def test_run_requires_exactly_one_optical_input(count):
    simulation = make_simulation()
    simulation._optical_inputs = simulation._optical_inputs * count

    with pytest.raises(ValueError, match="exactly one source"):
        simulation.run()


def test_run_evaluates_the_program_once_and_obeys_noncontiguous_stage_indices(monkeypatch):
    ctx = CompileContext()
    slots = [ctx.add_root(v) for v in (10.0, 20.0, 1.5, 0.25, 30.0, 40.0)]
    frame_in = Frame(z=0.0)
    frame_out = Frame(z=Literal(0.25))
    f_in_slots = frame_in.register_roots(ctx)
    f_out_slots = frame_out.register_roots(ctx)

    def exec_stage(state, values):
        A, B, C, D, n = values[slots[4]], values[slots[1]], values[slots[5]], values[slots[0]], values[slots[2]]
        next_state = RecordingState.numerical_type()(
            n=n,
            value=state.value + A + 2 * B + 3 * C + 4 * D + 5 * n,
            calls=(*state.calls, (A, B, C, D, n)),
        )
        return next_state, Diagnostics(method="custom", valid=True)

    stage = CompiledStage(execute=exec_stage, probe_index=0, record_before=True, record_after=True, label="Stage 0")
    el_data = ElementData(1, 0, "CustomElement", "Stage 0", None, frozenset(), probe_index=0)
    source = RecordingState(n=1.0, value=0.0)
    src_slots = source.register_roots(ctx)
    program = compile_graph(ctx.roots)
    init_vals = program.evaluate(())
    sim_input = SimulationInput(source, src_slots, source.with_values(src_slots, init_vals))

    simulation = Simulation(
        element_data=(el_data,),
        parameter_data=(),
        callable_constraints=(),
        constraint_descriptors=(),
        constraint_program=compile_graph(()),
        optics_program=program,
        stages=(stage,),
        optical_inputs=(sim_input,),
        probe_frames=((frame_in, f_in_slots, frame_out, f_out_slots, el_data),),
    )

    calls = []
    evaluate = Program.evaluate

    def counted(prog, theta, bindings={}):
        calls.append((prog, theta))
        return evaluate(prog, theta, bindings)

    monkeypatch.setattr(Program, "evaluate", counted)
    result = simulation.run()

    assert len(calls) == 1 and calls[0][0] is simulation._optics_program
    assert result.final.calls == ((30.0, 20.0, 40.0, 10.0, 1.5),)
    assert result.final.value == 237.5
    assert result.stages[0].z_start == pytest.approx(0.0)
    assert result.stages[0].z_end == pytest.approx(0.25)
    assert result.stages[0].diagnostics == Diagnostics(method="custom", valid=True)
    assert result.element_data is simulation.element_data


def test_stages_propagate_sequentially_and_keep_zero_length_boundary_samples():
    ctx = CompileContext()
    p0 = [ctx.add_root(v) for v in (1.0, 2.0, 3.0, 4.0, 1.0)]
    p1 = [ctx.add_root(v) for v in (5.0, 6.0, 7.0, 8.0, 1.5)]
    f0_in, f0_out = Frame(z=0.0), Frame(z=0.1)
    f1_in, f1_out = Frame(z=0.1), Frame(z=0.1)
    sf0_in, sf0_out = f0_in.register_roots(ctx), f0_out.register_roots(ctx)
    sf1_in, sf1_out = f1_in.register_roots(ctx), f1_out.register_roots(ctx)

    def make_exec(s_idx):
        def fn(state, values):
            A, B, C, D, n = (values[i] for i in s_idx)
            return (
                RecordingState.numerical_type()(
                    n=n,
                    value=state.value + A + 2 * B + 3 * C + 4 * D + 5 * n,
                    calls=(*state.calls, (A, B, C, D, n)),
                ),
                None,
            )
        return fn

    stages = (
        CompiledStage(execute=make_exec(p0), probe_index=0, record_before=True, record_after=True, label="S0"),
        CompiledStage(execute=make_exec(p1), probe_index=1, record_before=True, record_after=True, label="S1"),
    )
    el_data = (
        ElementData(1, 0, "Custom", "S0", None, frozenset(), probe_index=0),
        ElementData(2, 1, "Custom", "S1", None, frozenset(), probe_index=1),
    )
    source = RecordingState(n=1.0, value=3.0)
    src_slots = source.register_roots(ctx)
    program = compile_graph(ctx.roots)
    init_vals = program.evaluate(())
    sim_input = SimulationInput(source, src_slots, source.with_values(src_slots, init_vals))

    simulation = Simulation(
        element_data=el_data,
        parameter_data=(),
        callable_constraints=(),
        constraint_descriptors=(),
        constraint_program=compile_graph(()),
        optics_program=program,
        stages=stages,
        optical_inputs=(sim_input,),
        probe_frames=(
            (f0_in, sf0_in, f0_out, sf0_out, el_data[0]),
            (f1_in, sf1_in, f1_out, sf1_out, el_data[1]),
        ),
    )
    result = simulation.run()

    assert result.states[1].calls == ((1.0, 2.0, 3.0, 4.0, 1.0),)
    assert result.final.calls == ((1.0, 2.0, 3.0, 4.0, 1.0), (5.0, 6.0, 7.0, 8.0, 1.5))
    assert result.states[1].value == 38.0
    assert result.final.value == 115.5
    assert source.value.value == 3.0 and source.calls == ()
    assert [s.z_start for s in result.stages] == [0.0, 0.1]
    assert [s.z_end for s in result.stages] == [0.1, 0.1]


def test_initial_guesses_are_independent_of_defaults_and_live_parameters():
    distance = Parameter(0.1, name="distance").variable(bounds=(0.0, 1.0))
    simulation = System(Space(d=distance), source=Ray(x=0.0, n=1.0)).build()
    original = simulation.initial_values
    changed = simulation.initial_values
    changed[distance] = 0.4
    distance.value = 0.9
    distance.fixed()

    assert changed[distance] == 0.4
    assert original[distance] == 0.1
    np.testing.assert_allclose(simulation.initial_values.values, [0.1])
    assert not simulation._initial_values.flags.writeable
    with pytest.raises(ValueError):
        simulation._initial_values[0] = 0.3
    assert simulation.run().stages[0].z_end == pytest.approx(0.1)
    assert simulation.run(changed.values).stages[0].z_end == pytest.approx(0.4)
    assert distance.value == 0.9 and not distance.is_variable


def test_repeated_runs_do_not_reuse_mutable_state_objects_or_change_theta():
    parameter = Parameter(2.0).variable()
    simulation = System(Space(d=parameter), source=Ray(x=0.0, n=1.0)).build()
    theta = np.array([7.0])

    first, second = simulation.run(theta), simulation.run()

    assert first.source is not second.source
    assert first.final is not second.final
    assert first.stages[0].z_end == pytest.approx(7.0)
    assert second.stages[0].z_end == pytest.approx(2.0)
    np.testing.assert_array_equal(theta, [7.0])
    np.testing.assert_array_equal(simulation.initial_values.values, [2.0])
    assert parameter.value == 2.0


def test_source_reconstruction_uses_outputs_and_recomputes_derived_fields():
    @dataclass(eq=False, kw_only=True)
    class DerivedState(OpticalState):
        n: Node = 1.0
        value: Node = 2.0
        doubled: float = field(init=False)

        def __post_init__(self):
            super().__post_init__()
            self.doubled = 2 * self.value

    source = DerivedState(value=2.0)
    ctx = CompileContext()
    slots = source.register_roots(ctx)
    init = source.numeric()
    specification = SimulationInput(source, slots, init)

    values = [0.0] * len(ctx.roots)
    values[slots["params"]["n"]] = 1.0
    values[slots["params"]["value"]] = 5.0
    reconstructed = specification.construct(tuple(values))

    assert type(reconstructed) is DerivedState.numerical_type()
    assert reconstructed.value == 5.0 and reconstructed.doubled == 10.0
    assert reconstructed.parameter_names == ()
    assert source.value.value == 2.0


def test_native_roots_keep_wavelength_real_beside_complex_propagation_coefficients():
    wavelength = Parameter(1e-6, name="wavelength").variable()
    source = GaussianBeam.from_q(0.02j, wavelength=wavelength, n=1.0)
    simulation = System(GaussianAperture(a=1e-3), source=source).build()

    result = simulation.run(xp.array([0.8e-6]))

    assert not np.iscomplexobj(result.source.wavelength)
    assert np.iscomplexobj(result.final.Q_inv)
    expected_q = 0.02j / (1 + (-1j * 0.8e-6 / (np.pi * 1e-6)) * 0.02j)
    assert result.final.q == pytest.approx(expected_q)
    assert result.source.wavelength == result.final.wavelength == 0.8e-6

    width_squared = lambda theta: simulation.run(theta).final.w**2
    coefficient = 0.02 / (np.pi * 1e-6)
    denominator = 1 + coefficient * 0.8e-6
    for function, expected in (
        (grad(width_squared), [0.02 / (np.pi * denominator**2)]),
        (hessian(width_squared), [[-2 * 0.02 * coefficient / (np.pi * denominator**3)]]),
    ):
        np.testing.assert_allclose(function(xp.array([0.8e-6])), expected, rtol=1e-11)
        np.testing.assert_allclose(jit(function)(xp.array([0.8e-6])), expected, rtol=1e-11)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_runtime_source_array_dtype_survives_scalar_roots(dtype):
    source = RayBundle(
        X=xp.array([[1e-3, 0.0, 0.0], [-2e-3, 0.0, 0.0]], dtype=dtype),
        d=xp.array([[0.01, 0.0, 1.0], [0.02, 0.0, 1.0]], dtype=dtype),
        n=1.0,
    )
    simulation = System(Space(d=0.1), source=source).build()
    result = simulation.run()
    assert result.source.X.dtype == np.dtype(dtype)
    np.testing.assert_allclose(result.final.X[:, 0], [2e-3, 0.0], atol=1e-6)


def test_source_and_optics_share_theta_with_analytical_derivatives_and_jit():
    distance = Parameter(0.2).variable()
    initial_x = Parameter(0.001).variable()
    source = Ray.from_angle(x=initial_x, theta=0.0, n=1.0)
    # Give Ray a small non-zero dx via direct construction so exact x + d*dx/dz is clean
    source = Ray(x=initial_x, dx=0.01, dz=1.0, n=1.0)
    simulation = System(Space(d=distance), source=source).build()
    idx = simulation._optics_program.parameter_indices
    d_idx, x_idx = idx[id(distance)], idx[id(initial_x)]

    dx_dz = 0.01 / 1.0

    def outputs(theta):
        result = simulation.run(theta)
        return xp.stack((result.source.x, result.final.x, result.stages[0].z_end))

    def cost(theta):
        return simulation.run(theta).final.x**2

    point = xp.array([0.0, 0.0])
    point = point.copy() if hasattr(point, "copy") else np.array([0.0, 0.0])
    point_np = np.zeros(2)
    point_np[d_idx] = 0.3
    point_np[x_idx] = 0.002
    point = xp.array(point_np)

    direction = np.zeros(2)
    direction[d_idx] = dx_dz
    direction[x_idx] = 1.0

    jac_expected = np.zeros((3, 2))
    jac_expected[0, x_idx] = 1.0
    jac_expected[1, d_idx] = dx_dz
    jac_expected[1, x_idx] = 1.0
    jac_expected[2, d_idx] = 1.0

    final_x_expected = 0.002 + 0.3 * dx_dz
    for function, expected in (
        (outputs, [0.002, final_x_expected, 0.3]),
        (jacobian(outputs), jac_expected),
        (grad(cost), 2 * final_x_expected * direction),
        (hessian(cost), 2 * np.outer(direction, direction)),
        (grad(lambda t: xp.sum(grad(cost)(t) ** 2)), 8 * final_x_expected * np.dot(direction, direction) * direction),
    ):
        np.testing.assert_allclose(function(point), expected, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(jit(function)(point), expected, rtol=1e-11, atol=1e-13)


def test_string_summary_reads_frozen_values_without_mutating_them():
    simulation = System(Space(d=0.1, label="Gap"), source=Ray(x=0.0, n=1.0)).build()
    before = simulation._optics_program.evaluate([])

    text = str(simulation)

    assert "Compiled Simulation" in text
    assert "Space" in text and "Gap" in text
    assert "Source: Ray" in text
    assert "Stages: 2" in text
    assert "Variables: 0" in text
    assert "Constraints: 0" in text
    assert simulation._optics_program.evaluate([]) == before


def test_grouped_parameter_data_groups_complex_pairs_and_keeps_singles():
    c_param = ComplexParameter(0.5 + 0.25j, name="c").variable()
    scalar_var = Parameter(1.0, name="scalar").variable()

    sim = make_simulation(
        roots=(c_param, scalar_var),
        parameters=(c_param.real, c_param.imag, scalar_var),
    )
    groups = sim.grouped_parameter_data
    assert len(groups) == 2
    assert isinstance(groups[0], ComplexParameterData)
    assert groups[0].name == "c"
    assert groups[0].value == 0.5 + 0.25j
    assert isinstance(groups[1], ParameterData)
    assert groups[1].name == "scalar"


def test_result_columns_are_existing_quantities_on_each_numerical_state():
    states = (
        GaussianBeam.from_waist(1e-3, 1e-6, n=1.0).numeric(),
        MomentBeam.from_m2(1e-3, M2_x=1.2, wavelength=1e-6, n=1.0).numeric(),
        ModalBeam.hg(0, 0, w0=1e-3, wavelength=1e-6).numeric({"ambient_n": 1.0}),
        Beamlets.from_gaussian_lattice(w0=1e-3, wavelength=1e-6, n_grid=3).numeric(),
    )
    for state in states:
        assert state.result_columns
        for name in state.result_columns:
            value = getattr(state, name)
            assert np.shape(value) in ((), (1,))


def test_symbolic_result_requires_at_least_one_optical_input():
    simulation = make_simulation()
    simulation._optical_inputs = ()
    with pytest.raises(ValueError, match="at least one source"):
        simulation.symbolic


@pytest.mark.parametrize("theta", [np.array([[0.1]]), np.array(0.1), 0.1])
def test_run_rejects_theta_that_is_not_one_dimensional(theta):
    simulation = System(Space(d=Parameter(0.1).variable()), source=Ray(x=0, n=1)).build()
    with pytest.raises(ValueError, match="one-dimensional array of 1 variable values, got shape"):
        simulation.run(theta)
