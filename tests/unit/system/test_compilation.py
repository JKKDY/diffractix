"""System build passes with real graph programs, multi-fidelity compilation, and resolved metadata."""

from dataclasses import replace

import numpy as np
import pytest

from diffractix import BeamSplitter, GaussianBeam, Ray, RayBundle, System, SystemValidationError
from diffractix.backend import grad, jit, xp
from diffractix.compiler import (
    build_atomic_ir,
    compile_system,
    flatten_and_resolve,
    fuse_spaces_and_identities,
    lower_to_simulation,
    partition_by_family,
    register_all_roots,
)
from diffractix.compiler.context import CompileContext
from diffractix.composites import CompositeElement, Slab
from diffractix.elements import Aperture, GaussianAperture, Interface, Plane, Space, ThinLens
from diffractix.graph import Literal, Parameter, Symbol, compile_graph
from diffractix.solver.constraint import Constraint, prepare_constraints
from diffractix.system.info import ParameterData


class NestedComposite(CompositeElement):
    def __init__(self):
        self.lens = ThinLens(f=0.1, label="Focus")
        self.slab = Slab(d=0.01, n=1.5)
        super().__init__()


@pytest.mark.parametrize(
    "source",
    [
        Ray.from_angle(x=0.01, theta=0.02),
        GaussianBeam(Q_inv=np.array([[-1.0j, 0.0], [0.0, -1.0j]]), wavelength=1e-6),
    ],
)
@pytest.mark.parametrize("with_element", [False, True])
def test_input_without_index_uses_ambient_in_numerical_source(source, with_element):
    ambient = Parameter(1.33).variable()
    system = System(source=source, ambient_n=ambient)
    if with_element:
        system.add(Space(d=0.1))
    simulation = system.build()

    assert isinstance(source.n.node, Symbol)
    assert simulation.run().source.n == pytest.approx(1.33)
    guess = simulation.initial_values
    guess[ambient] = 1.5
    result = simulation.run(guess.values)
    assert result.source.n == pytest.approx(1.5)
    assert result.final.n == pytest.approx(1.5)
    assert isinstance(source.n.node, Symbol)


def test_inherited_input_index_remains_differentiable():
    ambient = Parameter(1.33).variable()
    simulation = System(source=Ray(x=0), ambient_n=ambient).build()
    index = lambda theta: simulation.run(theta).source.n
    theta = xp.array([1.5])
    np.testing.assert_allclose(grad(index)(theta), [1.0])
    np.testing.assert_allclose(jit(grad(index))(theta), [1.0])


def test_flattening_preserves_paths_identity_call_site_and_first_absolute_position():
    relay = NestedComposite()
    system = System(source=Ray(x=0, n=1)).add(relay, z=0.5)
    original = system.placements[0]
    resolved = flatten_and_resolve(system)
    name = relay.label
    # leaves[0] is the generated AutoSpace to z=0.5; leaves[1:] are relay's leaves.
    relay_leaves = resolved.leaves[1:]
    assert [leaf.path for leaf in relay_leaves] == [
        (name, "lens"),
        (name, "slab", "front"),
        (name, "slab", "body"),
        (name, "slab", "back"),
    ]
    assert all(leaf.element is target for leaf, target in zip(relay_leaves, relay.leaf_elements))
    assert leaf_z(relay_leaves[0].frame_in.z) == pytest.approx(0.5)
    assert all(leaf.call_site is original.call_site for leaf in resolved.leaves)
    assert system.placements == (original,) and original.element is relay and original.z == 0.5
    assert relay.element_names == ("lens", "slab")


def leaf_z(value):
    return value.evaluate() if hasattr(value, "evaluate") else value


def test_layout_accounts_for_lengths_and_multiple_absolute_positions():
    first, middle, last = Space(d=0.2), Space(d=0.1), ThinLens(f=0.1)
    system = System(first, source=Ray(x=0, n=1)).add(middle, z=0.5).add(last, z=1.0)
    original = system.placements
    resolved = flatten_and_resolve(system)
    leaves = resolved.leaves
    assert [type(leaf.element).__name__ for leaf in leaves] == ["Space", "Space", "Space", "Space", "ThinLens"]
    assert leaves[0].element is first and leaves[2].element is middle and leaves[4].element is last
    assert leaves[1].element.d.evaluate() == pytest.approx(0.3)
    assert leaves[3].element.d.evaluate() == pytest.approx(0.4)
    assert [leaf.element_data.position for leaf in leaves] == list(range(5))
    assert system.placements == original and original[1].z == 0.5


def test_symbolic_gap_tracks_absolute_position_and_upstream_length():
    distance, target = Parameter(0.2).variable(), Parameter(0.5).variable()
    system = System(Space(d=distance), source=Ray(x=0, n=1)).add(Plane(label="Target"), z=target)
    resolved = flatten_and_resolve(system)
    gap = resolved.leaves[1].element
    assert gap.d.evaluate() == pytest.approx(0.3)
    assert resolved.leaves[1].element_data.variable_parameter_ids == frozenset((id(distance), id(target)))
    distance.value, target.value = 0.3, 0.7
    assert gap.d.evaluate() == pytest.approx(0.4) and gap.label == "AutoSpace_to_Target"


def test_layout_preserves_paths_and_call_site_on_generated_space():
    slab = Slab(d=0.01, n=1.5)
    system = System(source=Ray(x=0, n=1)).add(slab, z=0.1)
    original = system.placements[0]
    resolved = flatten_and_resolve(system)
    expected = [None, (slab.label, "front"), (slab.label, "body"), (slab.label, "back")]
    assert [leaf.path for leaf in resolved.leaves] == expected
    assert all(leaf.call_site is original.call_site for leaf in resolved.leaves)
    assert [info.path for info in resolved.element_data] == expected
    assert all(info.element_id == id(leaf.element) for info, leaf in zip(resolved.element_data, resolved.leaves))


@pytest.mark.parametrize("source_n, ambient_n", [(1.5, 1.0), (1.0, 1.33)])
def test_source_medium_wins_and_inherited_element_field_is_not_assigned(source_n, ambient_n):
    source = Ray(x=0, n=source_n)
    space = Space(d=0.1)
    system = System(space, source=source, ambient_n=ambient_n)
    resolved = flatten_and_resolve(system)
    assert resolved.leaves[0].n_in.evaluate(bindings=resolved.bindings) == source_n
    assert resolved.leaves[0].n_out.evaluate(bindings=resolved.bindings) == source_n
    assert resolved.continuity_constraints == () and space.n.node is None


@pytest.mark.parametrize("source", [Ray(x=0, n=None), Ray(x=0)])
def test_absent_or_ambient_symbol_source_index_resolves_to_ambient(source):
    system = System(Plane(), source=source, ambient_n=1.33)
    resolved = flatten_and_resolve(system)
    assert resolved.leaves[0].n_out.evaluate(bindings=resolved.bindings) == 1.33
    assert resolved.continuity_constraints == ()


def test_interface_changes_medium_and_downstream_elements_inherit_it():
    source = Ray(x=0, n=1.0)
    front, body, back = Interface(n1=1.0, n2=1.5), Space(d=0.01, n=1.5), Interface(n1=1.5, n2=1.0)
    system = System(front, body, back, Plane(), source=source)
    resolved = flatten_and_resolve(system)
    assert [leaf.n_out.evaluate(bindings=resolved.bindings) for leaf in resolved.leaves] == [1.5, 1.5, 1.0, 1.0]
    assert resolved.continuity_constraints == ()
    assert all(leaf.element is declared for leaf, declared in zip(resolved.leaves, system.elements))


@pytest.mark.parametrize("element", [Space(d=0.1, n=1.5), Interface(n1=1.5, n2=1.6)])
def test_fixed_medium_mismatch_fails_during_resolution_with_location(element):
    system = System(element, source=Ray(x=0, n=1.0))
    with pytest.raises(SystemValidationError, match="Refractive index mismatch at Placement"):
        flatten_and_resolve(system)


def test_variable_continuity_is_an_equality_even_when_initially_unsatisfied():
    source_n, required_n = Parameter(1.0).variable(), Parameter(1.5).variable()
    space = Space(d=0.1, n=required_n, label="Glass")
    system = System(space, source=Ray(x=0, n=source_n))
    resolved = flatten_and_resolve(system)
    assert len(resolved.continuity_constraints) == 1
    constraint = resolved.continuity_constraints[0]
    assert constraint.lower_bound == constraint.upper_bound == 0.0
    assert "Refractive index continuity at" in constraint.label
    assert constraint.quantity.evaluate() == -0.5
    source_n.value = 1.5
    assert constraint.quantity.evaluate() == 0.0


def test_continuity_binding_reaches_variable_parameter_through_symbol():
    index = Parameter(1.5).variable()
    element = Space(d=0.1, n=Symbol("glass"))
    system = System(element, source=Ray(x=0, n=1.5)).bind("glass", index)
    resolved = flatten_and_resolve(system)
    assert len(resolved.continuity_constraints) == 1
    assert resolved.continuity_constraints[0].quantity.evaluate(bindings=resolved.bindings) == 0.0


def test_optics_deduplicates_shared_parameters_and_preserves_canonical_order():
    distance = Parameter(0.1, name="distance").variable(bounds=(0.01, 0.2))
    focal = Parameter(0.2, name="focal").variable()
    unused = Parameter(99.0).variable()
    source = Ray(x=distance * 0.01, dx=0.01, dz=1.0, wavelength=1064e-9, n=1.0)
    lens1, lens2 = ThinLens(f=focal), ThinLens(f=focal)
    system = System(Space(d=distance), lens1, lens2, source=source)
    system.bind("unused", unused)
    sim = system.build()

    assert sim._optics_program.parameter_indices == {id(distance): 0, id(focal): 1}
    assert [info.parameter_id for info in sim.parameter_data] == [id(distance), id(focal)]
    assert [info.parameter_index for info in sim.parameter_data] == [0, 1]
    assert all(isinstance(info, ParameterData) for info in sim.parameter_data)
    assert sim.parameter_data[0].value == 0.1
    assert (sim.parameter_data[0].lower_bound, sim.parameter_data[0].upper_bound) == (0.01, 0.2)

    values = sim._optics_program.evaluate([0.15, 0.3])
    assert values[sim.element_data[0].parameter_indices[0]] == pytest.approx(0.15)
    assert values[sim.element_data[1].parameter_indices[0]] == pytest.approx(0.3)
    result = sim.run([0.15, 0.3])
    assert result.source.x == pytest.approx(0.0015)
    assert result[lens1].z_end == pytest.approx(0.15)
    assert len(sim.element_data) == 3


def test_fixed_parameters_stay_outside_theta_but_have_inspection_outputs():
    distance = Parameter(0.05).variable()
    lens, space = ThinLens(f=0.2, label="Focus"), Space(d=2 * distance)
    sim = System(lens, space, source=Ray(x=0, wavelength=1064e-9, n=1.0)).build()
    values = sim._optics_program.evaluate([0.08])

    assert [info.parameter_id for info in sim.parameter_data] == [id(distance)]
    assert sim.element_data[0].parameter_names == ("f",)
    assert sim.element_data[0].variable_parameter_ids == frozenset()
    assert sim.element_data[1].parameter_names == ("d",)
    assert sim.element_data[1].variable_parameter_ids == frozenset((id(distance),))
    assert values[sim.element_data[0].parameter_indices[0]] == 0.2
    assert values[sim.element_data[1].parameter_indices[0]] == pytest.approx(0.16)
    assert sim.element_data[0].label == "Focus" and sim.element_data[0].type_name == "ThinLens"


def test_continuity_only_dependencies_extend_theta_after_optical_roots():
    distance = Parameter(0.1).variable()
    additional = Parameter(1.5, name="continuity_only").variable()
    continuity = Constraint(additional - 1.5, lower_bound=0, upper_bound=0)
    system = System(Space(d=distance), source=Ray(x=0, n=1.0))
    resolved = replace(flatten_and_resolve(system), continuity_constraints=(continuity,))
    ctx = CompileContext(bindings=resolved.bindings, ambient_n=resolved.ambient_n)
    nodes = fuse_spaces_and_identities(build_atomic_ir(resolved))
    segments = partition_by_family(nodes, resolved, ctx)
    optimized = tuple((seg.family, seg.family.optimize(seg, ctx)) for seg in segments)
    slots = register_all_roots(optimized, resolved, ctx)
    program = compile_graph(ctx.roots, bindings=ctx.bindings)
    sim = lower_to_simulation(optimized, slots, program, resolved, ctx)

    assert sim._optics_program.parameter_indices == {id(distance): 0, id(additional): 1}
    assert [info.parameter_id for info in sim.parameter_data] == [id(distance), id(additional)]
    assert sim._optics_program.evaluate([0.2, 1.6])[-1] == 1.6


def test_compilation_snapshots_values_membership_handles_and_binding_expressions():
    fixed = Parameter(0.1)
    variable = Parameter(0.2).variable(bounds=(0.05, 0.5))
    lens = ThinLens(f=Symbol("focal"))
    system = System(Space(d=fixed), lens, source=Ray(x=0, n=1.0))
    expression = 2 * variable
    system.bind("focal", expression)
    sim = system.build()

    fixed.value = 9.0
    variable.fixed().bounds = (0.1, 0.3)
    expression.right = Parameter(9.0)
    lens.f = 8.0
    system.bind("focal", 10.0)

    values = sim._optics_program.evaluate([0.25])
    assert values[sim.element_data[0].parameter_indices[0]] == 0.1
    assert values[sim.element_data[1].parameter_indices[0]] == 0.5
    assert sim.parameter_data[0].value == 0.2
    assert (sim.parameter_data[0].lower_bound, sim.parameter_data[0].upper_bound) == (0.05, 0.5)
    assert sim._optics_program.parameter_indices == {id(variable): 0}


def test_source_snapshot_reconstructs_graph_fields_without_live_mutations():
    positions = np.array([[-0.001, 0.0, 0.0], [0.002, 0.0, 0.0]])
    directions = np.array([[0.01, 0.0, 1.0], [-0.02, 0.0, 1.0]])
    index = Parameter(1.5).variable()
    source = RayBundle(X=positions, d=directions, n=index)
    sim = System(Plane(), source=source).build()

    source.n = 2.0
    result = sim.run([1.6])
    np.testing.assert_allclose(result.source.X, positions)
    assert result.source.n == 1.6
    assert sim.parameter_data[0].value == 1.5
    assert result.source.parameter_names == ()


def test_complex_aperture_roots_preserve_real_source_wavelength():
    source = GaussianBeam.from_q(0.02j, wavelength=1.064e-6, n=1.5)
    sim = System(GaussianAperture(a=0.001), source=source).build()
    res = sim.run()
    expected_q = 0.02j / (1 + (-1j * 1.064e-6 / (np.pi * 1.5 * 0.001**2)) * 0.02j)
    assert res.final.q == pytest.approx(expected_q)
    assert not np.iscomplexobj(res.source.wavelength) and res.source.wavelength == 1.064e-6


def test_unresolved_optical_symbol_is_rejected():
    system = System(ThinLens(f=Symbol("missing_focal")), source=Ray(x=0, n=1.0))
    with pytest.raises(ValueError, match="Unresolved optical Symbol.*missing_focal"):
        compile_system(system)


def test_repeated_elements_keep_separate_stages_and_metadata_but_one_theta_slot():
    lens = ThinLens(f=0.1).variable("f")
    system = System(lens, Space(d=0.05), lens, source=Ray(x=1e-3, wavelength=1064e-9, n=1.0))
    sim = system.build()
    assert len(sim.element_data) == 3 and len(sim.parameter_data) == 1
    assert [data.element_id for data in sim.element_data] == [id(lens), id(system.elements[1]), id(lens)]
    res = sim.run([0.2])
    # Both occurrences of lens use the updated focal length f=0.2
    assert res[lens, 0].after.dx == pytest.approx(-1e-3 / 0.2, rel=1e-4)
    assert res[lens, 1].after.dx < res[lens, 1].before.dx


@pytest.mark.parametrize("constant, lower, upper", [(2.0, 1.0, 3.0), (2.0, 2.0, 2.0), (0.0, 0.0, np.inf)])
def test_satisfied_fixed_constraints_are_removed_including_exact_boundaries(constant, lower, upper):
    expression = Parameter(constant) * 2 - constant
    constraint = Constraint(expression, lower, upper, label="constant")
    program, descriptors, callables = prepare_constraints((constraint,), tracer=None, bindings={})
    assert program.evaluate([]) == () and descriptors == () and callables == ()
    assert constraint.quantity is expression and expression.left.left.value == constant


@pytest.mark.parametrize("value", [-1.0, 3.0])
def test_violated_fixed_constraint_is_reported_as_unsatisfiable(value):
    constraint = Constraint(Parameter(value), 0.0, 2.0, label="fixed clearance")
    with pytest.raises(ValueError, match="fixed clearance.*unsatisfiable constant constraint"):
        prepare_constraints((constraint,), tracer=None, bindings={})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_fixed_constraint_fails_preparation(value):
    with pytest.raises(ValueError, match="finite check.*non-finite constant"):
        prepare_constraints((Constraint(Literal(value), label="finite check"),), tracer=None, bindings={})


def test_variable_constraint_can_start_unsatisfied_and_retains_bounds():
    variable = Parameter(-1.0).variable()
    constraint = Constraint(variable, 0.0, 2.0, label="clearance")
    program, descriptors, callables = prepare_constraints((constraint,), tracer=None, bindings={})
    assert program.evaluate([-1.0]) == (-1.0,) and program.evaluate([1.0]) == (1.0,)
    assert descriptors[0].lower_bound == 0.0 and descriptors[0].upper_bound == 2.0
    assert descriptors[0].label == "clearance" and callables == ()


@pytest.mark.parametrize("through_symbol", [False, True])
def test_constraints_cannot_introduce_variables_outside_model_theta(through_symbol):
    external = Parameter(1.0, name="external").variable()
    expression = Symbol("external") if through_symbol else external + 1
    system = System(Space(d=0.1), source=Ray(x=0, n=1.0)).require(expression >= 0)
    if through_symbol:
        system.bind("external", 2 * external)
    with pytest.raises(ValueError, match="outside the optical model"):
        system.build()


def test_constraint_symbols_need_explicit_compile_bindings():
    with pytest.raises(ValueError, match="unresolved Symbol binding.*missing"):
        prepare_constraints((Symbol("missing") >= 0,), tracer=None, bindings={})


def test_bound_symbol_resolves_and_fixed_external_parameter_is_allowed():
    variable = Parameter(2.0).variable()
    bindings = {"gain": variable * 2, "offset": Parameter(1.0)}
    program, descriptors, _ = prepare_constraints(
        (Symbol("gain") - Symbol("offset") >= 0,), tracer=None, bindings=bindings,
    )
    assert program.evaluate([3.0]) == (5.0,) and descriptors[0].lower_bound == 0


def test_graph_and_callable_positions_preserve_interleaving_without_tracing():
    variable = Parameter(2.0).variable()
    calls = []

    def dynamic(context):
        calls.append(context)
        return variable

    deferred = Constraint(dynamic, lower_bound=1, label="dynamic")
    first = Constraint(variable * 2, upper_bound=5, label="first graph")
    last = Constraint(variable - 1, lower_bound=0, label="last graph")
    program, descriptors, callables = prepare_constraints((first, deferred, last), tracer=None, bindings={})
    assert calls == []
    assert [data.position for data in descriptors] == [0, 2]
    assert [data.label for data in descriptors] == ["first graph", "last graph"]
    assert callables[0][0] == 1 and callables[0][1] is deferred
    assert program.evaluate([2.0]) == (4.0, 1.0)


def test_constraint_program_local_order_does_not_change_model_order():
    first, second = Parameter(1.0).variable(), Parameter(2.0).variable()
    program, _, _ = prepare_constraints((second - 2 * first >= 0,), tracer=None, bindings={})
    assert program.parameter_indices == {id(second): 0, id(first): 1}
    assert program.evaluate([7.0, 3.0]) == (1.0,)


def test_zero_argument_constraint_is_normalized_once_and_graph_snapshotted():
    parameter = Parameter(2.0).variable()
    calls = []

    def declaration():
        calls.append(True)
        return parameter >= 1.0

    program, descriptors, _ = prepare_constraints((declaration,), tracer=None, bindings={})
    assert calls == [True] and descriptors[0].lower_bound == 1.0
    parameter.fixed()
    assert program.evaluate([3.0]) == (3.0,)


@pytest.mark.parametrize("invalid", [object(), True, None, lambda: 1.0, lambda context: context])
def test_malformed_constraints_fail_normalization(invalid):
    with pytest.raises(TypeError):
        prepare_constraints((invalid,), tracer=None, bindings={})


def test_generated_gap_constraints_are_collected_and_reversed_fixed_layout_is_rejected():
    system = System(Space(d=0.2), source=Ray(x=0, n=1.0)).add(Plane(), z=0.3)
    resolved = flatten_and_resolve(system)
    # source n > 0, Space d >= 0, generated gap d >= 0, ambient n > 0
    assert len(resolved.constraints) == 4
    assert resolved.constraints[2] is resolved.leaves[1].element.constraints[0]
    assert len(system.constraints) == 3

    reversed_layout = System(Space(d=0.2), source=Ray(x=0, n=1.0)).add(Plane(), z=0.1)
    with pytest.raises(ValueError, match=r"0\.1 m behind the preceding element along the optical axis"):
        flatten_and_resolve(reversed_layout)


def test_variable_gap_constraint_remains_live_for_later_values():
    distance = Parameter(0.1).variable()
    system = System(Space(d=distance), source=Ray(x=0, n=1.0)).add(Plane(), z=0.2)
    resolved = flatten_and_resolve(system)
    program, descriptors, _ = prepare_constraints(resolved.constraints, tracer=None, bindings=resolved.bindings)
    np.testing.assert_allclose(program.evaluate([0.1]), [0.1, 0.1])
    np.testing.assert_allclose(program.evaluate([0.3]), [0.3, -0.1])
    assert [data.lower_bound for data in descriptors] == [0.0, 0.0]


def test_build_handoff_retains_order_and_does_not_mutate_declarations():
    distance = Parameter(0.1).variable()
    space, source = Space(d=distance), Ray(x=0, n=1.0)
    graph_constraint = Constraint(distance, upper_bound=0.5, label="system limit")
    deferred = Constraint(lambda result: 1.0 if result.final.x > 0 else -1.0, label="deferred")
    system = System(space, source=source).require(graph_constraint, deferred)
    before_system, before_element = system.system_constraints, space.constraints
    first, second = system.build(), system.build()
    assert [data.label for data in first._constraint_descriptors] == ["system limit", f"{space.label}: d >= 0"]
    assert [data.position for data in first._constraint_descriptors] == [0, 3]
    assert first._callable_constraints[0][0] == 1 and first._callable_constraints[0][1] is deferred
    assert len(first._constraint_descriptors) == len(second._constraint_descriptors)
    assert system.system_constraints == before_system and space.constraints == before_element
    assert space.d.node is distance and distance.value == 0.1 and distance.is_variable


@pytest.mark.parametrize("owner", ["system", "element"])
def test_malformed_attached_constraint_is_rejected_during_build(owner):
    space = Space(d=0.1)
    system = System(space, source=Ray(x=0, n=1.0))
    (system if owner == "system" else space).require(object())
    with pytest.raises(TypeError, match="Constraint"):
        system.build()


def test_metadata_holds_the_parameter_and_element_objects_it_indexes_by_id():
    """Equality and hashing of the metadata must not depend on these references."""
    import gc
    import weakref

    distance = Parameter(0.1).variable()
    space = Space(d=distance)
    sim = System(space, source=Ray(x=0, n=1.0)).build()
    references = weakref.ref(distance), weakref.ref(space)
    held_parameters, held_metadata = sim.parameter_data, sim.element_data
    del distance, space, sim
    gc.collect()
    assert all(reference() is not None for reference in references)
    assert held_parameters[0].parameter is references[0]() and held_metadata[0].element is references[1]()
    assert hash(held_parameters[0]) == hash(
        ParameterData(
            held_parameters[0].parameter_id,
            held_parameters[0].name,
            held_parameters[0].value,
            held_parameters[0].lower_bound,
            held_parameters[0].upper_bound,
            held_parameters[0].parameter_index,
        )
    )


def test_require_label_names_a_single_comparison_on_systems_elements_and_composites():
    distance = Parameter(0.05).variable(bounds=(0.01, 0.1))
    space = Space(d=distance)
    slab = Slab(d=0.01, n=1.5)
    slab.d.variable(bounds=(0.001, 0.02))
    system = System(space, slab, source=Ray(x=0, n=1))
    assert system.require(distance >= 0.02, label="system limit") is system
    space.require(distance <= 0.08, label="element limit")
    slab.require(slab.d >= 0.005, label="composite limit")
    labels = [entry.label for entry in system.build()._constraint_descriptors]
    assert {"system limit", "element limit", "composite limit"} <= set(labels)


@pytest.mark.parametrize("owner", ["system", "element"])
def test_require_label_rejects_multiple_or_prebuilt_constraints_without_changing_state(owner):
    distance = Parameter(0.05)
    space = Space(d=distance)
    target = System(space, source=Ray(x=0, n=1)) if owner == "system" else space
    before = list(target._constraints)
    for args in ((), (distance >= 0, distance <= 1), (Constraint(distance, lower_bound=0),)):
        with pytest.raises(ValueError, match="label requires a single comparison"):
            target.require(*args, label="ambiguous")
    assert target._constraints == before


def test_index_mismatch_reports_both_indices_and_where_the_light_comes_from():
    slab = Slab(d=0.01, n=1.5)
    with pytest.raises(
        SystemValidationError,
        match=r"arrives in n = 1 \(from the source\).*expects n = 1\.33.*ambient_n",
    ) as first:
        System(slab, ambient_n=1.33, source=GaussianBeam.from_waist(1e-3, 1e-6)).build()
    assert "Interface" in str(first.value)
    with pytest.raises(
        SystemValidationError,
        match=r"arrives in n = 1 \(from the preceding element\).*expects n = 1\.5",
    ):
        System(Space(d=0.1), Space(d=0.1, n=1.5), source=Ray(x=0, n=1.0)).build()


def test_simulation_bindings_are_a_build_time_structural_snapshot():
    from diffractix import Solver

    variable = Parameter(0.2).variable(bounds=(0.05, 0.5))
    lens = ThinLens(f=Symbol("focal"))
    system = System(Space(d=0.1), lens, source=Ray(x=1e-3, wavelength=1064e-9, n=1.0))
    expression = 2 * variable
    system.bind("focal", expression)
    simulation = system.build()

    expression.right = Parameter(9.0)
    system.bind("focal", 10.0)

    bound = simulation.bindings["focal"]
    assert bound is not expression
    assert bound.right is variable
    assert bound.evaluate() == pytest.approx(0.4)
    solver = Solver(simulation).target(value=Symbol("focal"), target=0.3)
    solution = solver.solve()
    assert solution.value(variable) == pytest.approx(0.15, rel=1e-4)
    assert solution.value(Symbol("focal")) == pytest.approx(0.3, rel=1e-4)


def test_element_paths_start_with_the_top_level_composite_and_are_none_for_direct_elements_and_gaps():
    from diffractix.composites import Telescope

    telescope = Telescope(f1=0.05, f2=0.1, label="Relay")

    class Module(CompositeElement):
        def __init__(self):
            super().__init__(label="Module")
            self.inner = Telescope(f1=0.02, f2=0.02, label="Inner")

    module = Module()
    first = Space(d=0.01)
    system = System(first, telescope, source=Ray(x=0.001)).add(module, z=0.5)
    paths = {info.label: info.path for info in system.build().element_data}
    assert paths[first.label] is None
    assert paths[f"AutoSpace_to_{module.inner.lens1.label}"] is None
    assert paths[telescope.lens1.label] == ("Relay", "lens1")
    assert paths[module.inner.lens1.label] == ("Module", "inner", "lens1")


def test_an_empty_composite_cannot_be_placed_at_a_position():
    class Empty(CompositeElement):
        pass

    system = System(source=Ray(x=0, n=1)).add(Empty(), z=0.1)
    with pytest.raises(ValueError, match="empty composite has no front to place"):
        system.build()


def test_an_unbound_symbol_in_a_refractive_index_names_the_placement():
    system = System(Interface(n1=Symbol("glass"), n2=1.5, label="Entry"), source=Ray(x=0, n=1))
    with pytest.raises(SystemValidationError, match=r"Interface 'Entry'.*unbound Symbol.*'glass'.*system\.bind"):
        system.build()
    assert system.bind("glass", 1.0).build()


def test_simulation_summary_names_the_source_type_without_internal_prefixes():
    distance = Parameter(0.1).variable()
    simulation = System(Space(d=distance), source=Ray(x=0, n=1)).build()
    text = str(simulation)
    assert "Source: Ray" in text and "NumericalRay" not in text and "Input:" not in text


def test_record_modes_and_escalation_control_compiled_stages():
    beam = GaussianBeam.from_waist(1e-3, 1064e-9)
    ap = Aperture(radius=0.5e-3, label="Pin")
    det = Plane(label="Det")
    system = System(Space(d=0.05), ap, Space(d=0.05), det, source=beam)

    with pytest.raises(SystemValidationError, match="escalate=True"):
        system.build(escalate=False)

    sim_probes = system.build(escalate=True, record="probes")
    assert [d.label for d in sim_probes.element_data if d.probe_index is not None] == ["Det"]

    sim_final = system.build(escalate=True, record="final")
    assert sim_final.run().stages == ()

    sim_explicit = system.build(escalate=True, record=[ap])
    res_explicit = sim_explicit.run()
    assert len(res_explicit.stages) == 1
    assert res_explicit[ap].after is not None


def test_graph_system_builds_via_dag_compiler():
    from diffractix import Frame

    s1 = GaussianBeam.from_waist(1e-3, 1064e-9, amplitude=1.0)
    s2 = GaussianBeam.from_waist(1e-3, 1064e-9, amplitude=1.0)
    bs = BeamSplitter(R=0.5)
    det = Plane(label="Out")
    sys = System()
    n1 = sys.add_source(s1)
    n2 = sys.add_source(s2, frame=Frame(x=-0.05, z=0.05, yaw=np.pi / 2))
    sys.connect(n1, bs.in_a, d=0.05)
    sys.connect(n2, bs.in_b, d=0.05)
    sys.connect(bs.transmitted, det, d=0.05)

    sim = sys.build(escalate=True)
    res = sim.run()
    assert res.final is not None
    assert float(res[det].after.power) > 0.0
