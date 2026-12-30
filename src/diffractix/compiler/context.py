"""Shared compilation context for root registration."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Complex, Real
from types import MappingProxyType
from typing import Any

from diffractix.graph import InputNode, Literal, Node


class CompileContext:
    """Shared compilation context passed to Frames, Surfaces, Operators, States, and Families."""

    def __init__(
        self,
        bindings: Mapping[Any, Any] | None = None,
        ambient_n: Node | Real = 1.0,
    ):
        self.bindings: Mapping[Any, Any] = MappingProxyType(dict(bindings or {}))
        self.ambient_n: Node = (
            ambient_n if isinstance(ambient_n, Node) else Literal(ambient_n)
        )
        self._roots: list[Node] = []

    def add_root(self, value: Node | Real | Complex | Any) -> int:
        """Register a Node or scalar before ``compile_graph``; returns its slot index."""
        if isinstance(value, InputNode):
            if value.node is None:
                raise ValueError("Cannot register an unset InputNode as a graph root.")
            node: Node = value
        elif isinstance(value, Node):
            node = value
        else:
            node = Literal(value)
        index = len(self._roots)
        self._roots.append(node)
        return index

    @property
    def roots(self) -> tuple[Node, ...]:
        """Registered graph roots in slot order."""
        return tuple(self._roots)
