"""Defines the `Coating` multilayer thin-film composite element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from .composite import CompositeElement
from ..elements.interface import Interface
from ..elements.space import Space
from ..graph import Node, Parameter
from ..system.symbols import AMBIENT_N


class Coating(CompositeElement):
    """A multilayer thin-film coating stack on a substrate.

    Expands into alternating planar :class:`Interface` and :class:`Space` layers
    from ``ambient_n`` through each ``(n, d)`` layer into ``substrate_n``.

    Parameters
    ----------
    layers : Sequence of (n, d)
        Thin-film layers in propagation order, each given as ``(index, thickness)``.
    ambient_n : float or Node, optional
        Incident medium refractive index. Defaults to ``AMBIENT_N``.
    substrate_n : float or Node, optional
        Outgoing substrate refractive index. Defaults to ``AMBIENT_N``.
    label : str, optional
        Name used in results and messages.
    """

    record_internals: ClassVar[bool] = False

    ambient_n: Node
    substrate_n: Node

    def __init__(
        self,
        layers: Sequence[tuple[float | Node, float | Node]] = (),
        *,
        ambient_n: float | Node = AMBIENT_N,
        substrate_n: float | Node = AMBIENT_N,
        label: str | None = None,
    ):
        super().__init__(label)
        self.ambient_n = ambient_n
        self.substrate_n = substrate_n

        prev_n: Node = self.ambient_n
        layer_list = tuple(layers)
        for index, layer in enumerate(layer_list):
            if len(layer) != 2:
                raise ValueError(
                    f"Coating layer {index} must be a (n, d) pair, got length {len(layer)}."
                )
            n_val, d_val = layer
            layer_n = (
                n_val if isinstance(n_val, Node)
                else Parameter(value=n_val, name=f"n_{index}", owner=self)
            )
            layer_d = (
                d_val if isinstance(d_val, Node)
                else Parameter(value=d_val, name=f"d_{index}", owner=self)
            )
            iface = Interface(n1=prev_n, n2=layer_n, label=f"{self.label}_iface_{index}")
            space = Space(d=layer_d, n=layer_n, label=f"{self.label}_layer_{index}")
            setattr(self, f"iface_{index}", iface)
            setattr(self, f"layer_{index}", space)
            prev_n = layer_n

        exit_index = len(layer_list)
        exit_iface = Interface(
            n1=prev_n,
            n2=self.substrate_n,
            label=f"{self.label}_iface_{exit_index}",
        )
        setattr(self, f"iface_{exit_index}", exit_iface)
