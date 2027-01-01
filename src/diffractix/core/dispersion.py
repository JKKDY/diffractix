"""Symbolic chromatic dispersion models (Sellmeier and Cauchy)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Real
from typing import Any

from ..graph import Literal, Node
from ..system.symbols import WAVELENGTH


def _as_real_or_node(value: Any, name: str) -> float | Node:
    if isinstance(value, Node):
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar or Node, got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _as_wavelength_node(wavelength: Any) -> Node:
    if isinstance(wavelength, Node):
        return wavelength
    if isinstance(wavelength, bool) or not isinstance(wavelength, Real):
        raise TypeError(
            f"wavelength must be a positive real scalar or Node, got {type(wavelength).__name__}."
        )
    val = float(wavelength)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"wavelength must be finite and positive, got {wavelength!r}.")
    return Literal(val)


def _is_literal_zero(value: Any) -> bool:
    if isinstance(value, Literal):
        inner = value.value
        return isinstance(inner, Real) and not isinstance(inner, bool) and float(inner) == 0.0
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value) == 0.0
    return False


def sellmeier(
    B: Iterable[float | Node],
    C: Iterable[float | Node],
    *,
    wavelength: float | Node = WAVELENGTH,
) -> Node:
    """Symbolic Sellmeier refractive index ``sqrt(1 + sum(B_i * lambda^2 / (lambda^2 - C_i)))``.

    Parameters
    ----------
    B : iterable of float or Node
        Dimensionless Sellmeier oscillator strengths ``B_i``.
    C : iterable of float or Node
        Resonance wavelengths squared ``C_i`` in SI ``[m^2]``.
    wavelength : float or Node, optional
        Vacuum wavelength in SI ``[m]``. Defaults to ``WAVELENGTH``.

    Returns
    -------
    Node
        Symbolic graph expression for ``n(wavelength)``.
    """
    if isinstance(B, (str, bytes)) or isinstance(C, (str, bytes)):
        raise TypeError("B and C must be iterables of real scalars or Nodes.")
    B_seq = tuple(B)
    C_seq = tuple(C)
    if len(B_seq) == 0 or len(B_seq) != len(C_seq):
        raise ValueError(
            f"B and C must have the same non-zero length, got {len(B_seq)} and {len(C_seq)}."
        )

    b_vals = tuple(_as_real_or_node(b, f"B[{i}]") for i, b in enumerate(B_seq))
    c_vals = tuple(_as_real_or_node(c, f"C[{i}]") for i, c in enumerate(C_seq))
    if not isinstance(wavelength, Node) and all(not isinstance(c, Node) for c in c_vals):
        wl_sq_val = float(wavelength) ** 2
        for i, c_i in enumerate(c_vals):
            if wl_sq_val == float(c_i):
                raise ValueError(
                    f"Sellmeier resonance singularity at C[{i}]={c_i!r} for wavelength={wavelength!r} "
                    "(C_i must be in SI m^2)."
                )
        if all(not isinstance(b, Node) for b in b_vals):
            n_sq = 1.0 + sum(
                float(b_i) * wl_sq_val / (wl_sq_val - float(c_i))
                for b_i, c_i in zip(b_vals, c_vals, strict=True)
            )
            if n_sq <= 0.0:
                raise ValueError(
                    f"Sellmeier expression yields non-positive n^2={n_sq!r} at wavelength={wavelength!r}; "
                    "check that B and C (in SI m^2) are in valid units."
                )
    wl = _as_wavelength_node(wavelength)
    wl_sq = wl * wl

    total: Any = None
    for b_i, c_i in zip(b_vals, c_vals, strict=True):
        term = (b_i * wl_sq) / (wl_sq - c_i)
        total = term if total is None else (total + term)

    return (1.0 + total).sqrt()


def cauchy(
    A: float | Node,
    B: float | Node = 0.0,
    C: float | Node = 0.0,
    *,
    wavelength: float | Node = WAVELENGTH,
) -> Node:
    """Symbolic Cauchy refractive index ``A + B / lambda^2 + C / lambda^4``.

    Parameters
    ----------
    A : float or Node
        Constant Cauchy coefficient (dimensionless).
    B : float or Node, optional
        Second-order coefficient in SI ``[m^2]``. Literal ``0`` is omitted.
    C : float or Node, optional
        Fourth-order coefficient in SI ``[m^4]``. Literal ``0`` is omitted.
    wavelength : float or Node, optional
        Vacuum wavelength in SI ``[m]``. Defaults to ``WAVELENGTH``.

    Returns
    -------
    Node
        Symbolic graph expression for ``n(wavelength)``.
    """
    a_val = _as_real_or_node(A, "A")
    b_val = _as_real_or_node(B, "B")
    c_val = _as_real_or_node(C, "C")
    wl = _as_wavelength_node(wavelength)

    expr: Any = a_val if isinstance(a_val, Node) else Literal(a_val)
    b_zero = _is_literal_zero(b_val)
    c_zero = _is_literal_zero(c_val)
    if not b_zero or not c_zero:
        wl_sq = wl * wl
        if not b_zero:
            expr = expr + b_val / wl_sq
        if not c_zero:
            expr = expr + c_val / (wl_sq * wl_sq)

    return expr if isinstance(expr, Node) else Literal(expr)
