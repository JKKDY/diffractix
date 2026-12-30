"""Float64 phase reduction with wrap-free carrier tracking (Core Invariant C2)."""

from __future__ import annotations

from typing import Any

import numpy as np

from diffractix.backend import custom_vjp, xp

# Cody-Waite split of 2*pi in float64 for full precision at macroscopic phases.
_TWO_PI = float(2.0 * np.pi)
_TWO_PI_HI = 6.283185307179586
_TWO_PI_LO = 2.4492935982947064e-16


def _reduce_to_shape(arr: Any, target_shape: tuple[int, ...]) -> Any:
    """Sum a broadcast gradient array back down to ``target_shape``."""
    arr_shape = xp.shape(arr)
    if arr_shape == target_shape:
        return arr
    if not target_shape:
        return xp.sum(arr)
    ndim_diff = len(arr_shape) - len(target_shape)
    axes: list[int] = list(range(ndim_diff))
    for idx, dim in enumerate(target_shape):
        if dim == 1 and arr_shape[ndim_diff + idx] != 1:
            axes.append(ndim_diff + idx)
    reduced = xp.sum(arr, axis=tuple(axes)) if axes else arr
    return xp.reshape(reduced, target_shape)


def _as_float64(value: Any) -> Any:
    """Promote to float64 without calling ``xp.asarray`` on Autograd ArrayBoxes."""
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return xp.asarray(value, dtype=xp.float64)
    if dtype == np.float64:
        return value
    return value.astype(np.float64)


def _cast_float_like(value: Any, ref: Any) -> Any:
    """Cast a real cotangent back to ``ref``'s floating dtype when applicable."""
    dtype = getattr(ref, "dtype", None)
    if dtype is not None and xp.issubdtype(dtype, xp.floating):
        val_dtype = getattr(value, "dtype", None)
        if val_dtype == dtype:
            return value
        if hasattr(value, "astype"):
            return value.astype(dtype)
        return xp.asarray(value, dtype=dtype)
    return value


def _reduced_phasor_primal(phi: Any, carrier: Any) -> tuple[Any, Any]:
    phi_64 = _as_float64(phi)
    car_64 = _as_float64(carrier)
    phi_res = phi_64 - car_64
    n_cycles = xp.round(phi_res / _TWO_PI)
    phi_red = (phi_res - n_cycles * _TWO_PI_HI) - n_cycles * _TWO_PI_LO
    phasor = xp.cos(phi_red) + 1j * xp.sin(phi_red)
    return phasor, car_64


def _reduced_phasor_fwd(phi: Any, carrier: Any) -> tuple[tuple[Any, Any], tuple[Any, Any, Any]]:
    phasor, new_carrier = _reduced_phasor_primal(phi, carrier)
    return (phasor, new_carrier), (phasor, phi, carrier)


def _reduced_phasor_bwd(
    res: tuple[Any, Any, Any],
    cotangent: tuple[Any, Any],
) -> tuple[Any, Any]:
    phasor, phi, carrier = res
    g_h_bilin, g_c_out = cotangent
    if g_h_bilin is None:
        g_phi_res = xp.zeros_like(xp.real(phasor), dtype=xp.float64)
    else:
        # Both Autograd and JAX pass real-bilinear cotangents: g_h = conj(g_h_bilin).
        # Unwrapped physical differential: g_phi_res = -Im(conj(g_h) * h).
        g_h = xp.conj(g_h_bilin)
        g_phi_res = -xp.imag(xp.conj(g_h) * phasor)
    g_c_term = 0.0 if g_c_out is None else g_c_out
    g_phi = _cast_float_like(_reduce_to_shape(g_phi_res, xp.shape(phi)), phi)
    g_carrier = _cast_float_like(
        g_c_term + _reduce_to_shape(-g_phi_res, xp.shape(carrier)),
        carrier,
    )
    return (g_phi, g_carrier)


def reduced_phasor(phi: Any, carrier: Any = 0.0) -> tuple[Any, Any]:
    """Evaluate ``exp(i * (phi - carrier))`` with float64 reduction and wrap-free VJP.

    Parameters
    ----------
    phi : array_like
        Unwrapped phase [rad].
    carrier : array_like, optional
        Macroscopic reference carrier phase [rad] tracked separately. Defaults to ``0.0``.

    Returns
    -------
    phasor : array_like
        Complex128 unit phasor ``cos(phi_red) + 1j * sin(phi_red)``.
    new_carrier : array_like
        Float64 carrier such that ``exp(i * new_carrier) * phasor == exp(i * phi)``.
    """
    return _reduced_phasor_vjp(phi, carrier)


_reduced_phasor_vjp = custom_vjp(
    _reduced_phasor_primal,
    _reduced_phasor_fwd,
    _reduced_phasor_bwd,
)
