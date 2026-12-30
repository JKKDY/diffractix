"""Compiled propagation, trace lookup and custom component integration."""
from dataclasses import dataclass
import numpy as np
import pytest
from diffractix import Family, OpticalState, Parameter, Ray, Space, System, ThinLens
from diffractix.backend import xp
from diffractix.elements import OpticalElement, Paraxial2x2
from diffractix.graph import Node
from diffractix.simulation.info import CompiledStage


def test_repeated_component_trace_and_occurrence_errors():
    distance = Parameter(0.02).variable()
    repeated = Space(d=distance)
    lens = ThinLens(f=0.1)
    simulation = System(
        repeated, lens, repeated,
        source=Ray.from_angle(x=0.001, theta=0.01, wavelength=1064e-9),
    ).build()
    guess = simulation.initial_values
    guess[distance] = 0.03
    result = simulation.run(guess.values)
    np.testing.assert_allclose([s.frame.z for s in result.states], [0, 0.03, 0.03, 0.06])
    assert result[repeated, 0].before.x == pytest.approx(result.initial.x)
    assert result[repeated, 0].before.theta == pytest.approx(result.initial.theta)
    assert result[repeated, 1].after is result.final
    assert result[repeated, 1].z_start == pytest.approx(0.03)
    assert result[repeated, 1].z_end == pytest.approx(0.06)
    assert len(simulation.parameter_data) == 1
    with pytest.raises(ValueError, match="occurs"):
        result[repeated]
    with pytest.raises(KeyError):
        result[Space(d=0.02)]
    with pytest.raises(IndexError):
        result[repeated, 2]
    with pytest.raises(TypeError):
        result[repeated, True]
    assert simulation.initial_values[distance] == 0.02


@dataclass(eq=False, kw_only=True)
class CustomState(OpticalState):
    height: Node
    slope: Node
    n: Node = 1.0

    @property
    def refractive_index(self):
        return self.n


@dataclass(eq=False, kw_only=True)
class CustomTranslation(OpticalElement):
    distance: Node

    def paraxial_2x2(self, n, wavelength):
        return (1.0, self.distance, 0.0, 1.0)

    @property
    def element_length(self):
        return self.distance


class CustomFamily(Family):
    name = "custom"
    produces = CustomState

    def accepts_type(self, state_cls):
        return issubclass(state_cls, CustomState)

    def supports(self, element, ctx):
        return isinstance(element, Paraxial2x2)

    def lower(self, node, slots, ctx):
        el = node.element
        el_slots = slots["element"]
        n_out_slot = slots["n_out"]

        def execute(state, values):
            el_num = el.with_values(el_slots, values)
            a, b, c, d = el_num.paraxial_2x2(state.n, None)
            frame_out = node.frame_out.with_values(slots["frame_out"], values)
            out = CustomState.numerical_type()(
                height=a * state.height + b * state.slope,
                slope=c * state.height + d * state.slope,
                n=values[n_out_slot],
                frame=frame_out,
            )
            return out, None

        return CompiledStage(execute=execute, label=node.label)


CustomState.native_family = CustomFamily()


def test_custom_state_and_element_use_same_compilation_pipeline():
    parameter = Parameter(0.2).variable()
    source = CustomState(height=0.001, slope=0.01)
    simulation = System(CustomTranslation(distance=parameter), source=source).build()
    result = simulation.run(xp.array([0.3]))
    assert isinstance(result.final, CustomState)
    assert type(result.final) is CustomState.numerical_type()
    assert result.final.height == pytest.approx(0.004)
    assert result.final.slope == pytest.approx(0.01)
    assert result.final.frame.z == pytest.approx(0.3)
    assert source.height.evaluate() == 0.001


def test_empty_path_and_invalid_theta_do_not_corrupt_next_run():
    p = Parameter(0.001).variable()
    simulation = System(source=Ray.from_angle(x=p, theta=0.01)).build()
    with pytest.raises(ValueError, match="Expected 1"):
        simulation.run([])
    result = simulation.run([0.002])
    assert result.final.x == pytest.approx(0.002)
    assert result.stages == ()
    np.testing.assert_array_equal([s.frame.z for s in result.states], [0, 0])
    assert simulation.run().final.x == pytest.approx(0.001)


def test_symbolic_result_follows_the_numerical_result_lookup():
    from diffractix.simulation.result import ResultSymbolKey, ResultSymbolKind
    lens = ThinLens(f=0.1)
    simulation = System(Space(d=0.02), lens, source=Ray.from_angle(x=0.001, theta=0.01, wavelength=1064e-9)).build()
    sim = simulation.symbolic
    assert sim is simulation.symbolic
    assert sim[lens].after.x.key == ResultSymbolKey(ResultSymbolKind.AFTER, 1, "x")
    assert sim[lens].z_start.key == ResultSymbolKey(ResultSymbolKind.Z_START, 1)
    assert sim.final.theta.key == ResultSymbolKey(ResultSymbolKind.FINAL, name="theta")
    with pytest.raises(KeyError, match="not part"):
        sim[ThinLens(f=0.1)]
