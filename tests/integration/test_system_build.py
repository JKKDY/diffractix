"""Layout, binding and requirement compilation across the public System API."""
import numpy as np
import pytest
from diffractix import GaussianBeam, GRIN, Interface, Parameter, Ray, Slab, Space, System, SystemValidationError, ThinLens
from diffractix.composites import CompositeElement
from diffractix.graph import Symbol


class Relay(CompositeElement):
    def __init__(self, distance):
        self.window = Slab(d=distance, n=1.5)
        self.output = Space(d=distance)
        super().__init__()


def test_nested_composite_paths_shared_theta_and_absolute_gap():
    distance = Parameter(0.01).variable(bounds=(0.005, 0.02))
    relay = Relay(distance)
    target = ThinLens(f=0.1, label="target")
    system = System(relay, source=Ray(x=0.001, dx=0.01, dz=1.0, wavelength=1064e-9))
    system.add(target, z=0.05)
    simulation = system.build()
    result = simulation.run()
    assert len(simulation.parameter_data) == 1
    assert [info.path for info in simulation.element_data[:4]] == [
        (relay.label, "window", "front"), (relay.label, "window", "body"), (relay.label, "window", "back"), (relay.label, "output")]
    assert result[target].z_start == pytest.approx(0.05)
    dx_in = (0.01 / np.sqrt(1.0 + 0.01**2)) / 1.5
    dz_in = np.sqrt(1.0 - dx_in**2)
    assert result.final.x == pytest.approx(0.001 + 0.01 * dx_in / dz_in + 0.04 * 0.01)
    guess = simulation.initial_values
    guess[distance] = 0.02
    changed = simulation.run(guess.values)
    assert changed[target].z_start == pytest.approx(0.05)
    assert changed.final.x == pytest.approx(0.001 + 0.02 * dx_in / dz_in + 0.03 * 0.01)
    assert len(system.placements) == 2
    # The generated gap before the target depends on the relay length 2*distance.
    for value in (0.01, 0.02):
        guess[distance] = value
        outputs = simulation._constraint_program.evaluate(guess.values)
        gaps = [output for output, entry in zip(outputs, simulation._constraint_descriptors)
                if entry.lower_bound == 0 and output == pytest.approx(0.05 - 2 * value)]
        assert gaps, "generated gap constraint missing"


@pytest.mark.parametrize("attach", ["system", "element"])
def test_unsatisfiable_fixed_constraints_fail_build(attach):
    element = Space(d=0.01)
    system = System(element, source=Ray.from_angle(x=0, theta=0))
    (system if attach == "system" else element).require(element.d >= 0.02)
    with pytest.raises(ValueError, match="unsatisfiable"):
        system.build()


def test_binding_aliases_capture_shared_parameter_once():
    p = Parameter(0.02).variable()
    element = Space(d=Symbol("length"))
    system = System(element, source=Ray.from_angle(x=0.001, theta=0.01)).bind("length", 2 * p)
    simulation = system.build()
    assert len(simulation.parameter_data) == 1
    assert simulation.run().final.frame.z == pytest.approx(0.04)
    p.value = 0.08
    assert simulation.run().final.frame.z == pytest.approx(0.04)
    assert system.build().run().final.frame.z == pytest.approx(0.16)


@pytest.mark.parametrize("case,error,message", [
    ("missing-input", SystemValidationError, "No source"),
    ("unresolved", ValueError, "Unresolved optical Symbol.*missing"),
    ("external-variable", ValueError, "outside the optical model"),
    ("fixed-medium-mismatch", ValueError, "Refractive index mismatch"),
])
def test_invalid_models_fail_before_propagation(case, error, message):
    if case == "missing-input":
        system = System(Space(d=0.01))
    elif case == "unresolved":
        system = System(Space(d=Symbol("missing")), source=Ray.from_angle(x=0, theta=0))
    elif case == "external-variable":
        system = System(Space(d=0.01), source=Ray.from_angle(x=0, theta=0))
        system.require(Parameter(0.1).variable() >= 0)
    else:
        system = System(Interface(n1=1.5, n2=1), source=Ray.from_angle(x=0, theta=0, n=1))
    with pytest.raises(error, match=message):
        system.build()


@pytest.mark.parametrize("factory", [
    lambda: Interface(n1=1.5, n2=1.5),
    lambda: GRIN(d=0.01, g=2.0, n=1.5),
    lambda: Space(d=0.01, n=1.5),
], ids=["interface", "grin", "space"])
def test_explicit_element_index_must_match_incoming_medium(factory):
    """Explicit medium_in elements validate continuity against incoming medium."""
    with pytest.raises(ValueError, match="Refractive index mismatch"):
        System(factory(), source=GaussianBeam.from_q(0.04j, wavelength=1e-6, n=1)).build()
    result = System(factory(), source=GaussianBeam.from_q(0.04j, wavelength=1e-6, n=1.5)).build().run()
    assert result.final.n == pytest.approx(1.5)


@pytest.mark.parametrize("factory", [
    lambda n: Space(d=0.01, n=n),
    lambda n: GRIN(d=0.01, g=2.0, n=n),
], ids=["space", "grin"])
def test_variable_explicit_index_becomes_a_continuity_equality(factory):
    index = Parameter(1.5).variable(bounds=(1.0, 2.0))
    simulation = System(factory(index), source=GaussianBeam.from_q(0.04j, wavelength=1e-6, n=1)).build()
    equalities = [entry for entry in simulation._constraint_descriptors
                  if entry.lower_bound == entry.upper_bound == 0]
    assert len(equalities) == 1 and "continuity" in equalities[0].label
    guess = simulation.initial_values
    for value, residual in ((1.5, 0.5), (1.0, 0.0)):
        guess[index] = value
        outputs = simulation._constraint_program.evaluate(guess.values)
        position = simulation._constraint_descriptors.index(equalities[0])
        assert abs(outputs[position]) == pytest.approx(residual)


def test_requirement_order_survives_nested_and_repeated_components_without_mutation():
    from diffractix import Constraint
    p = Parameter(0.01).variable()
    relay = Relay(p)
    system = System(relay, relay, source=Ray.from_angle(x=0, theta=0, wavelength=1064e-9))
    system.require(Constraint(p, upper_bound=0.1, label="system"))
    relay.require(Constraint(p, lower_bound=0.001, label="composite"))
    relay.window.body.require(Constraint(p, upper_bound=0.02, label="child"))
    original = (system.system_constraints, relay.constraints, relay.window.body.constraints)
    simulation = system.build()
    named = [entry.label for entry in simulation._constraint_descriptors if entry.label]
    user_named = [label for label in named if label in ("system", "composite", "child")]
    assert user_named == ["system", "composite", "child"]
    assert named.count("child") == named.count("composite") == 1
    assert len(simulation.parameter_data) == 1
    assert len(simulation.element_data) == 8
    assert (system.system_constraints, relay.constraints, relay.window.body.constraints) == original
    second = system.build()
    assert len(second._constraint_descriptors) == len(simulation._constraint_descriptors)


@pytest.mark.parametrize("variable", [False, True])
def test_negative_generated_gap_is_fixed_infeasibility_or_optimizable_constraint(variable):
    upstream = Parameter(0.01)
    if variable:
        upstream.variable(bounds=(0, 0.02))
    system = System(Space(d=upstream), source=Ray.from_angle(x=0, theta=0.01, wavelength=1064e-9))
    system.add(ThinLens(f=0.1), z=0.005)
    if not variable:
        with pytest.raises(ValueError, match=r"lies 0\.005 m behind the preceding element"):
            system.build()
        return
    simulation = system.build()
    descriptors = simulation._constraint_descriptors
    outputs = simulation._constraint_program.evaluate(simulation.initial_values.values)
    assert any(value < entry.lower_bound for value, entry in zip(outputs, descriptors))
    guess = simulation.initial_values
    guess[upstream] = 0.002
    values = simulation._constraint_program.evaluate(guess.values)
    assert all(entry.lower_bound <= value <= entry.upper_bound for value, entry in zip(values, descriptors))


def test_element_inspection_parameters_are_evaluated_expressions_not_live_fields():
    p = Parameter(0.02).variable()
    element = Space(d=2 * p)
    simulation = System(element, source=Ray.from_angle(x=0, theta=0)).build()
    result = simulation.run([0.03])
    info = result.element_data[0]
    parameters = dict(zip(info.parameter_names, [result._optical_values[i] for i in info.parameter_indices]))
    assert parameters["d"] == pytest.approx(0.06)
    assert "n" not in parameters
    element.d = 0.9
    assert simulation.run([0.03]).final.frame.z == pytest.approx(0.06)
