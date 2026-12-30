"""Coherent and incoherent multi-beam state scaling and combination for couplers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from diffractix.backend import tracing_errors, xp
from diffractix.geometry import Frame
from diffractix.kernels.phase import reduced_phasor
from diffractix.states.field import Field, _ensure_domain, _expand_to_vector
from diffractix.states.gaussian import GaussianBeam
from diffractix.states.plane_wave import PlaneWave
from diffractix.states.protocols import FieldLike
from diffractix.states.state import OpticalState


def _phase_factor(dphi: Any) -> Any:
    """Range-reduced differentiable ``exp(i * dphi)`` (works on Autograd, JAX, CasADi)."""
    phasor, _ = reduced_phasor(dphi, 0.0)
    return phasor


def _unwrap_primal(val: Any) -> Any:
    while hasattr(val, "_value"):
        val = val._value
    return val


def _arrays_close_or_traced(a: Any, b: Any, *, rtol: float = 1e-6, atol: float = 1e-9) -> bool:
    try:
        return bool(np.allclose(np.asarray(_unwrap_primal(a)), np.asarray(_unwrap_primal(b)), rtol=rtol, atol=atol))
    except (*tracing_errors(), TypeError, ValueError):
        return True


def _coherence_id_of(state: OpticalState) -> Any:
    return getattr(state, "coherence_id", 0)


def _field_coherence_ids(state: Field) -> tuple[Any, ...]:
    k_count = int(state.psi.shape[0])
    cids = getattr(state, "coherence_ids", None)
    if cids is not None and len(cids) == k_count:
        return tuple(cids)
    cid = _coherence_id_of(state)
    if k_count == 1:
        return (cid,)
    return tuple((cid, idx) for idx in range(k_count))


def scale_state(
    state: OpticalState,
    coeff: Any,
    *,
    frame_out: Frame | None = None,
) -> OpticalState:
    """Scale ``state`` by a complex field amplitude ``coeff`` (power by ``|coeff|^2``)."""
    return state.scale(coeff, frame_out=frame_out)


def _promote_to_common_fields(
    state_a: OpticalState,
    state_b: OpticalState,
    *,
    samples: int = 64,
) -> tuple[Field, Field]:
    """Promote two states onto a shared Cartesian ``Field`` grid preserving coherence IDs."""
    for st in (state_a, state_b):
        if not isinstance(st, Field) and not isinstance(st, FieldLike):
            raise TypeError(
                f"Cannot escalate {type(st).__name__} to Field for beam combination: "
                "state does not implement FieldLike."
            )
    if isinstance(state_a, Field) and isinstance(state_b, Field):
        fa = state_a.to_cartesian() if state_a.layout == "radial" else state_a
        fb = state_b.to_cartesian() if state_b.layout == "radial" else state_b
        return fa, fb

    if isinstance(state_a, Field):
        fa = state_a.to_cartesian() if state_a.layout == "radial" else state_a
        hint = fa.grid_hint()
        width = (hint.x_bounds[1] - hint.x_bounds[0], hint.y_bounds[1] - hint.y_bounds[0])
        fb = Field.from_states(state_b, width=width, samples=(int(fa.psi.shape[-1]), int(fa.psi.shape[-2])))
        return fa, fb

    if isinstance(state_b, Field):
        fb = state_b.to_cartesian() if state_b.layout == "radial" else state_b
        hint = fb.grid_hint()
        width = (hint.x_bounds[1] - hint.x_bounds[0], hint.y_bounds[1] - hint.y_bounds[0])
        fa = Field.from_states(state_a, width=width, samples=(int(fb.psi.shape[-1]), int(fb.psi.shape[-2])))
        return fa, fb

    ha = state_a.grid_hint()  # type: ignore[attr-defined]
    hb = state_b.grid_hint()  # type: ignore[attr-defined]
    lx = max(ha.x_bounds[1] - ha.x_bounds[0], hb.x_bounds[1] - hb.x_bounds[0])
    ly = max(ha.y_bounds[1] - ha.y_bounds[0], hb.y_bounds[1] - hb.y_bounds[0])
    fa = Field.from_states(state_a, width=(lx, ly), samples=samples)
    fb = Field.from_states(state_b, width=(lx, ly), samples=samples)
    return fa, fb


def _combine_fields(
    fa: Field,
    fb: Field,
    c_a: Any,
    c_b: Any,
    *,
    frame_out: Frame | None = None,
) -> Field:
    """Combine two ``Field`` states: coherent sum for matching ``coherence_ids``, incoherent stack otherwise."""
    fa = _ensure_domain(fa.to_cartesian() if fa.layout == "radial" else fa, "space")
    fb = _ensure_domain(fb.to_cartesian() if fb.layout == "radial" else fb, "space")

    if fa.psi.shape[-2:] != fb.psi.shape[-2:]:
        raise ValueError(
            f"Cannot combine Fields with different grid shapes: {fa.psi.shape[-2:]} vs {fb.psi.shape[-2:]}."
        )
    if not (
        _arrays_close_or_traced(fa.x, fb.x, rtol=1e-6, atol=1e-12)
        and _arrays_close_or_traced(fa.y, fb.y, rtol=1e-6, atol=1e-12)
        and _arrays_close_or_traced(fa.dx, fb.dx, rtol=1e-6, atol=1e-12)
        and _arrays_close_or_traced(fa.dy, fb.dy, rtol=1e-6, atol=1e-12)
    ):
        raise ValueError("Cannot combine Fields with mismatched spatial grids (x, y, dx, dy).")
    if not _arrays_close_or_traced(fa.wavelength, fb.wavelength, rtol=1e-6, atol=1e-15):
        raise ValueError("Cannot combine Fields with different wavelengths.")
    if not _arrays_close_or_traced(fa.n, fb.n, rtol=1e-6, atol=1e-12):
        raise ValueError("Cannot combine Fields with different ambient refractive indices.")

    use_vector = (fa.pol_mode != "scalar") or (fb.pol_mode != "scalar")
    psi_a = _expand_to_vector(fa.psi, fa.pol_mode, fa.jones_vec) if use_vector else fa.psi
    psi_b = _expand_to_vector(fb.psi, fb.pol_mode, fb.jones_vec) if use_vector else fb.psi

    dphi = fb.carrier - fa.carrier
    phase_b = _phase_factor(dphi)

    ids_a = _field_coherence_ids(fa)
    ids_b = _field_coherence_ids(fb)
    b_map = {cid: idx for idx, cid in enumerate(ids_b)}

    out_modes = []
    out_ids = []
    used_b: set[int] = set()

    for ia, cid in enumerate(ids_a):
        mode_a = c_a * psi_a[ia]
        if cid in b_map:
            ib = b_map[cid]
            used_b.add(ib)
            out_modes.append(mode_a + (c_b * phase_b) * psi_b[ib])
        else:
            out_modes.append(mode_a)
        out_ids.append(cid)

    for ib, cid in enumerate(ids_b):
        if ib not in used_b:
            out_modes.append((c_b * phase_b) * psi_b[ib])
            out_ids.append(cid)

    psi_out = xp.stack(out_modes, axis=0)
    return replace(
        fa,
        psi=psi_out,
        domain="space",
        pol_mode="vector" if use_vector else "scalar",
        jones_vec=None,
        coherence_ids=tuple(out_ids),
        coherence_id=out_ids[0],
        frame=fa.frame if frame_out is None else frame_out,
    )


def combine_states(
    state_a: OpticalState | None,
    state_b: OpticalState | None,
    c_a: Any,
    c_b: Any,
    *,
    frame_out: Frame | None = None,
    escalate: bool = True,
) -> OpticalState | None:
    """Combine two incoming beam states with complex scattering weights ``(c_a, c_b)``.

    - Matching ``coherence_id`` -> coherent interference (exact carrier / OPL phase).
    - Distinct ``coherence_id`` -> incoherent superposition (stacked coherence modes ``K``).
    """
    if state_a is None and state_b is None:
        return None
    if state_b is None:
        assert state_a is not None
        return scale_state(state_a, c_a, frame_out=frame_out)
    if state_a is None:
        return scale_state(state_b, c_b, frame_out=frame_out)

    target_frame = state_a.frame if frame_out is None else frame_out
    wl_a = getattr(state_a, "wavelength", None)
    wl_b = getattr(state_b, "wavelength", None)
    if wl_a is not None and wl_b is not None and not _arrays_close_or_traced(wl_a, wl_b, rtol=1e-6, atol=1e-15):
        raise ValueError("Cannot combine states with different wavelengths.")
    same_coh = _coherence_id_of(state_a) == _coherence_id_of(state_b)

    # 1. Mode-matched coherent PlaneWave interference
    if isinstance(state_a, PlaneWave) and isinstance(state_b, PlaneWave) and same_coh:
        try:
            k_ref = max(float(np.abs(np.asarray(_unwrap_primal(state_a.k)))), 1.0)
        except (*tracing_errors(), TypeError, ValueError):
            k_ref = 1.0
        same_k = _arrays_close_or_traced(state_a.kx, state_b.kx, atol=1e-9 * k_ref) and _arrays_close_or_traced(
            state_a.ky, state_b.ky, atol=1e-9 * k_ref
        )
        if same_k:
            dphi = state_b.carrier - state_a.carrier
            phase_b = _phase_factor(dphi)
            if state_a.jones is None and state_b.jones is None:
                amp_out = c_a * state_a.amplitude + (c_b * phase_b) * state_b.amplitude
                return replace(
                    state_a,
                    amplitude=amp_out,
                    carrier=state_a.carrier,
                    frame=target_frame,
                )
            j_a = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if state_a.jones is None else state_a.jones
            j_b = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if state_b.jones is None else state_b.jones
            e_out = (c_a * state_a.amplitude) * j_a + (c_b * phase_b * state_b.amplitude) * j_b
            return replace(
                state_a,
                amplitude=1.0 + 0.0j,
                jones=e_out,
                carrier=state_a.carrier,
                frame=target_frame,
            )

    # 2. Mode-matched coherent GaussianBeam interference
    if isinstance(state_a, GaussianBeam) and isinstance(state_b, GaussianBeam) and same_coh:
        mode_matched = _arrays_close_or_traced(state_a.Q_inv, state_b.Q_inv, rtol=1e-5, atol=1e-9) and _arrays_close_or_traced(
            state_a.centroid, state_b.centroid, rtol=1e-5, atol=1e-9
        )
        if mode_matched:
            k_vac = (2.0 * np.pi) / state_a.wavelength
            dphi = k_vac * (state_b.opl - state_a.opl)
            phase_b = _phase_factor(dphi)
            if state_a.jones is None and state_b.jones is None:
                amp_out = c_a * state_a.amplitude + (c_b * phase_b) * state_b.amplitude
                return replace(state_a, amplitude=amp_out, frame=target_frame)
            j_a = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if state_a.jones is None else state_a.jones
            j_b = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if state_b.jones is None else state_b.jones
            j_out = (c_a * state_a.amplitude) * j_a + (c_b * phase_b * state_b.amplitude) * j_b
            return replace(state_a, amplitude=1.0 + 0.0j, jones=j_out, frame=target_frame)

    # 3. General Field combination (coherent per matching coherence_id, incoherent stack for distinct IDs)
    if isinstance(state_a, Field) and isinstance(state_b, Field):
        return _combine_fields(state_a, state_b, c_a, c_b, frame_out=target_frame)

    if escalate:
        fa, fb = _promote_to_common_fields(state_a, state_b)
        return _combine_fields(fa, fb, c_a, c_b, frame_out=target_frame)

    raise ValueError(
        f"Cannot combine {type(state_a).__name__} (coherence_id={_coherence_id_of(state_a)!r}) "
        f"and {type(state_b).__name__} (coherence_id={_coherence_id_of(state_b)!r}) without escalate=True."
    )
