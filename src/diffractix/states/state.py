"""Declarative optical inputs and their numerical counterparts."""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field, fields
from functools import cache
from typing import Any, ClassVar, Self

import numpy as np

from diffractix.core import OpticalBase
from diffractix.geometry import Frame, Symmetry
from diffractix.graph import ComplexParameter, InputNode, Literal, Node, Parameter, Symbol
from diffractix.states.family import Family


@cache
def _numerical_type(input_type):
    """Create a subclass without parameter wrapping."""
    if input_type.__dict__.get("_is_numerical", False):
        return input_type
    return type(
        f"Numerical{input_type.__name__}",
        (input_type,),
        {
            "__module__": input_type.__module__,
            "_is_numerical": True,
            "__setattr__": object.__setattr__,
            "parameter_names": property(lambda self: ()),
        },
    )


@dataclass(eq=False, kw_only=True)
class OpticalState(OpticalBase, ABC):
    """Neutral root for any light state (geometric or wave)."""

    n: Node = field(default_factory=lambda: Symbol("ambient_n"))
    frame: Frame = field(default_factory=Frame.identity)
    label: str | None = None
    coherence_id: Any = 0

    native_family: ClassVar[Family]

    def __post_init__(self):
        self._init_label(self.label)
        if not getattr(type(self), "_is_numerical", False):
            if isinstance(self.n, InputNode) and self.n.node is not None:
                self.require(self.n > 0)

    @property
    def symmetries(self) -> Symmetry:
        """Spatial symmetry of this optical state."""
        return Symmetry.NONE

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> OpticalState:
        """Scale this state by a complex field amplitude ``coeff`` (power by ``|coeff|^2``)."""
        raise TypeError(f"Cannot scale optical state of type {type(self).__name__}.")

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register `frame` and all `Node` parameter roots on `ctx`."""
        def register_handle(handle: Any) -> int | None:
            if isinstance(handle, InputNode):
                return None if handle.node is None else ctx.add_root(handle.node)
            if isinstance(handle, Node):
                return ctx.add_root(handle)
            return None

        frame_slots = self.frame.register_roots(ctx)
        param_slots: dict[str, int | None | tuple[int | None, ...]] = {}
        for name in self.parameter_names:
            attr = getattr(self, name)
            if isinstance(attr, tuple):
                param_slots[name] = tuple(register_handle(item) for item in attr)
            else:
                param_slots[name] = register_handle(attr)
        return {"frame": frame_slots, "params": param_slots}

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Construct a numerical copy of this state from compiled `values`."""
        frame = self.frame.with_values(slots["frame"], values)
        param_slots = slots["params"]
        kwargs: dict[str, Any] = {}
        for item in fields(self):
            if not item.init:
                continue
            if item.name == "frame":
                kwargs["frame"] = frame
            elif item.name in param_slots:
                slot = param_slots[item.name]
                if isinstance(slot, tuple):
                    kwargs[item.name] = tuple(None if s is None else values[s] for s in slot)
                else:
                    kwargs[item.name] = None if slot is None else values[slot]
            else:
                kwargs[item.name] = getattr(self, item.name)
        return self.numerical_type()(**kwargs)

    @classmethod
    def numerical_type(cls):
        """Return the numerical version of this class: the same state with numeric values instead of graph expressions."""
        return _numerical_type(cls)

    def numeric(self, bindings: dict[Any, Any] | None = None):
        """Return a numerical copy of this state, with every field evaluated now."""
        bindings = {} if bindings is None else bindings
        constructor_fields = tuple(item for item in fields(self) if item.init)
        constructor_names = {item.name for item in constructor_fields}
        parameters = {
            name: getattr(self, name)
            for name in self.parameter_names
            if name in constructor_names
        }

        values = {}
        for item in constructor_fields:
            if item.name in parameters:
                attr = parameters[item.name]
                if attr is None:
                    values[item.name] = None
                elif isinstance(attr, tuple):
                    values[item.name] = tuple(
                        None if h.node is None else h.evaluate(bindings=bindings)
                        for h in attr
                    )
                else:
                    values[item.name] = None if attr.node is None else attr.evaluate(bindings=bindings)
            else:
                value = getattr(self, item.name)
                if hasattr(value, "numeric"):
                    values[item.name] = value.numeric(bindings=bindings)
                else:
                    values[item.name] = value

        return self.numerical_type()(**values)

    def _for_display(self):
        """Return this state as numbers, or None if a field has no value yet."""
        if getattr(type(self), "_is_numerical", False):
            return self
        if any(handle.node is None for handle in self.parameters):
            return None
        try:
            return self.numeric()
        except KeyError:
            return None

    def _describe_fields(self) -> str:
        """Describe the fields as written, for states that cannot be evaluated yet."""
        def number(value):
            if value is None:
                return "-"
            return f"{value:.4g}" if np.ndim(value) == 0 else f"array(shape={np.shape(value)})"

        def describe(node):
            if node is None:
                return "-"
            if isinstance(node, Symbol):
                return str(node.key)
            if isinstance(node, (Parameter, ComplexParameter, Literal)):
                return number(node.value)
            return repr(node)

        param_names = set(self.parameter_names)
        parts = []
        for item in fields(self):
            if not item.init or item.name in ("label", "frame"):
                continue
            value = getattr(self, item.name)
            if item.name in param_names:
                if value is None:
                    text = "-"
                elif isinstance(value, tuple):
                    text = f"({', '.join(describe(h.node) for h in value)})"
                else:
                    text = describe(value.node)
            else:
                text = number(value)
            parts.append(f"{item.name}={text}")
        return f"{type(self).__name__}({', '.join(parts)})"


@dataclass(eq=False, kw_only=True)
class Beam(OpticalState, ABC):
    """Optical state with a defined vacuum wavelength."""

    wavelength: Node

    def __post_init__(self):
        super().__post_init__()
        if not getattr(type(self), "_is_numerical", False):
            if isinstance(self.wavelength, InputNode) and self.wavelength.node is not None:
                self.require(self.wavelength > 0)
