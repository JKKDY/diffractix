"""General wave field state (``Field``) and planar wave ``FieldFamily``."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, ClassVar, Literal

import numpy as np

from diffractix.backend import tracing_errors, xp
from diffractix.compiler.fuse import _same_frame, collapse_flat_stacks, fuse_masks
from diffractix.compiler.ir import (
    AtomicNode,
    CompositeMaskNode,
    EnterNode,
    FlatStackNode,
    IRNode,
    IRSegment,
)
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import FieldMask, JonesMask, is_identity_element
from diffractix.geometry import Frame, PlaneSurface, Surface, Symmetry
from diffractix.graph import InputNode, Symbol
from diffractix.kernels.curved import lpia_weighted_reflect, lpia_weighted_refract
from diffractix.kernels.fresnel import coated_stack_fresnel_with_diag
from diffractix.kernels.nufft import propagate_tilted_plane
from diffractix.kernels.observables import (
    Z_VAC,
    degree_of_polarization as _dop_kernel,
    poynting_flux,
    reconstruct_H_k,
    reconstruct_ez,
    second_moment_width,
    stokes_parameters,
)
from diffractix.kernels.phase import reduced_phasor
from diffractix.kernels.planar import (
    asm_padding_bound,
    fft2_scaled,
    ifft2_scaled,
    project_spectrum,
    propagate_asm,
    propagate_bl_asm,
    spatial_freq_grid,
)
from diffractix.kernels.radial import propagate_radial_qdht, qdht_setup
from diffractix.kernels.reconstruct import (
    reconstruct_paired_trace_scalar,
    reconstruct_paired_trace_vector,
)
from diffractix.kernels.zernike import (
    compute_mtf,
    mtf_slices as _mtf_slices_kernel,
    strehl_from_rms,
    zernike_fit,
)
from diffractix.simulation.info import CompiledStage
from diffractix.states.family import Family
from diffractix.states.protocols import Diagnostics, FieldGridHint, FieldLike
from diffractix.states.state import Beam, OpticalState
from diffractix.system.symbols import WAVELENGTH


# ---------------------------------------------------------------------------
# Family-private IR nodes (registered generically via core compiler hook)
# ---------------------------------------------------------------------------


# Backwards-compatible alias for core EnterNode
FieldEnterNode = EnterNode


@dataclass(frozen=True)
class DomainSwitchNode(IRNode):
    """Lazy ``space <-> spectrum`` transform emitted only when an op requires it."""

    target: Literal["space", "spectrum"]
    label: str = ""


@dataclass(frozen=True)
class ProjectSpectrumNode(IRNode):
    """Spectral cone projection ``Q_Omega`` inserted after non-band-limited masks."""

    label: str = "project_spectrum"


@dataclass(frozen=True)
class LayoutConvertNode(IRNode):
    """Promote a symmetry-reduced ``Field`` layout (e.g. radial) to Cartesian."""

    target: Literal["cartesian"] = "cartesian"
    label: str = "to_cartesian"


@dataclass(frozen=True)
class WeightedInterfaceNode(IRNode):
    """Fused ``Propagate(g) + Refract/Reflect(g)`` -> ``W_{g,b} F`` on a curved surface."""

    propagate_node: AtomicNode
    interface_node: AtomicNode
    branch: Literal["t", "r"]
    label: str = "weighted_interface"

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        def _reg_atomic(node: AtomicNode) -> dict[str, Any]:
            return {
                "element": node.element.register_roots(ctx),
                "frame_in": node.frame_in.register_roots(ctx),
                "frame_out": node.frame_out.register_roots(ctx),
                "n_in": ctx.add_root(node.n_in),
                "n_out": ctx.add_root(node.n_out),
            }

        return {
            "prop": _reg_atomic(self.propagate_node),
            "iface": _reg_atomic(self.interface_node),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _unwrap_node(value: Any) -> Any:
    return value.node if isinstance(value, InputNode) else value


def _to_host_float(val: Any) -> float:
    while hasattr(val, "_value") or hasattr(val, "primal"):
        val = val._value if hasattr(val, "_value") else val.primal
    return float(val)


def _parse_samples(samples: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(samples, tuple):
        if len(samples) != 2:
            raise ValueError(f"samples must be an int or (Nx, Ny) tuple, got {samples!r}.")
        nx, ny = int(samples[0]), int(samples[1])
    else:
        nx = ny = int(samples)
    if nx < 2 or ny < 2:
        raise ValueError(f"samples must be >= 2 along each axis, got {(nx, ny)!r}.")
    return nx, ny


def _extract_beam_bounds(
    beams: tuple[Any, ...],
    width: float | tuple[float, float] | None,
) -> tuple[tuple[float, float], tuple[float, float], float | None]:
    hints: list[FieldGridHint] = []
    if width is None:
        for beam in beams:
            hints.append(beam.grid_hint())
        x_lo = min(h.x_bounds[0] for h in hints)
        x_hi = max(h.x_bounds[1] for h in hints)
        y_lo = min(h.y_bounds[0] for h in hints)
        y_hi = max(h.y_bounds[1] for h in hints)
        nu_max: float | None = max(h.max_freq for h in hints)
        return (x_lo, x_hi), (y_lo, y_hi), nu_max

    if isinstance(width, tuple):
        lx, ly = float(width[0]), float(width[1])
    else:
        lx = ly = float(width)
    if lx <= 0.0 or ly <= 0.0:
        raise ValueError(f"width must be positive, got {width!r}.")
    max_freqs: list[float] = []
    for beam in beams:
        try:
            max_freqs.append(float(beam.grid_hint().max_freq))
        except (ValueError, *tracing_errors()):
            continue
    nu_max = max(max_freqs) if max_freqs else None
    return (-0.5 * lx, 0.5 * lx), (-0.5 * ly, 0.5 * ly), nu_max


def _sample_single_beam(beam: Any, X: Any, Y: Any) -> tuple[Any, Any | None, str]:
    """Return ``(psi_b, jones_b, mode)`` with ``psi_b`` shaped ``(Kb, Pb, Ny, Nx)``."""
    raw = _as_array(beam.sample_field(X, Y))
    ny, nx = X.shape
    jones = getattr(beam, "jones", None)

    if raw.ndim == 2:
        psi_b = raw[None, None, :, :]
        if jones is not None:
            j = (_as_array(jones) + 0.0j).reshape(1, 2)
            return psi_b, j, "uniform_jones"
        return psi_b, None, "scalar"
    if raw.ndim == 3:
        if raw.shape[0] == 2 and raw.shape[1:] == (ny, nx):
            return raw[None, :, :, :], None, "vector"
        if jones is not None:
            j = xp.broadcast_to((_as_array(jones) + 0.0j).reshape(1, 2), (raw.shape[0], 2))
            return raw[:, None, :, :], j, "uniform_jones"
        return raw[:, None, :, :], None, "scalar"
    if raw.ndim == 4:
        if raw.shape[1] == 2:
            return raw, None, "vector"
        if jones is not None:
            j = xp.broadcast_to((_as_array(jones) + 0.0j).reshape(1, 2), (raw.shape[0], 2))
            return raw, j, "uniform_jones"
        return raw, None, "scalar"
    raise ValueError(f"sample_field returned unexpected shape {raw.shape} for grid {(ny, nx)}.")


def _expand_to_vector(psi: Any, pol_mode: str, jones_vec: Any | None) -> Any:
    """Materialize ``(K, 2, Ny, Nx)`` vector components from any polarization storage."""
    if psi.shape[1] == 2:
        return psi
    if pol_mode == "uniform_jones" and jones_vec is not None:
        return psi * jones_vec[:, :, None, None]
    zeros = 0.0 * psi
    return xp.concatenate([psi, zeros], axis=1)


def _as_array(value: Any) -> Any:
    """Preserve existing arrays / Autograd ArrayBoxes without calling ``xp.asarray``."""
    return value if hasattr(value, "shape") else xp.asarray(value)


def _apply_uniform_jones(state: Field, J: Any) -> Field:
    """Apply a spatially uniform 2x2 Jones matrix without promoting scalar grids to (K, 2, Ny, Nx)."""
    J_arr = _as_array(J)
    if state.pol_mode == "vector" or state.psi.shape[1] == 2:
        psi_new = xp.einsum("ij,kjyx->kiyx", J_arr, state.psi)
        return replace(state, psi=psi_new, pol_mode="vector", jones_vec=None)

    k_count = state.psi.shape[0]
    if state.pol_mode == "uniform_jones" and state.jones_vec is not None:
        j_in = state.jones_vec
    else:
        j_in = xp.broadcast_to(xp.array([[1.0 + 0.0j, 0.0 + 0.0j]]), (k_count, 2))
    j_out = xp.einsum("ij,kj->ki", J_arr, j_in)
    return replace(state, pol_mode="uniform_jones", jones_vec=j_out)


def _apply_mask_value(state: Field, mask: Any) -> Field:
    """Apply a scalar, uniform 2x2, or spatially varying 2x2xNyxNx mask value to ``state``."""
    m_arr = _as_array(mask)
    if m_arr.ndim == 2 and m_arr.shape == (2, 2):
        return _apply_uniform_jones(state, m_arr)
    if m_arr.ndim == 4 and m_arr.shape[:2] == (2, 2):
        vec = _expand_to_vector(state.psi, state.pol_mode, state.jones_vec)
        psi_new = xp.einsum("ijyx,kjyx->kiyx", m_arr, vec)
        return replace(state, psi=psi_new, pol_mode="vector", jones_vec=None)
    return replace(state, psi=state.psi * m_arr)


def _ensure_domain(state: Field, target: Literal["space", "spectrum"]) -> Field:
    if state.layout == "radial":
        return state
    if target == "spectrum" and not state.surface.is_planar and (
        state.paired_H is not None or state.paired_D is not None
    ):
        ny, nx = state.psi.shape[-2], state.psi.shape[-1]
        kx, ky = spatial_freq_grid(nx, ny, state.dx, state.dy)
        X, Y = xp.meshgrid(state.x, state.y, indexing="xy")
        h = state.surface.height(X, Y)
        N = state.surface.normal(X, Y)
        N_3yx = xp.moveaxis(N, -1, 0)
        w_pq = xp.ones_like(h) * (state.dx * state.dy)
        k = state.k
        if state.paired_H is not None:
            E_full = state.paired_E if state.paired_E is not None else state.psi
            if E_full.shape[1] == 2:
                # Reconstruct 3-component surface E if only transverse stored
                E_full = xp.concatenate([E_full, xp.zeros_like(E_full[:, :1, :, :])], axis=1)
            psi_k = reconstruct_paired_trace_vector(
                E_full,
                state.paired_H,
                kx,
                ky,
                k,
                state.k_vac,
                state.x,
                state.y,
                h,
                w_pq,
                N=N_3yx,
                dx=state.dx,
                dy=state.dy,
                x0=state.x[0],
                y0=state.y[0],
                carrier=state.carrier,
            )
            return replace(
                state,
                psi=psi_k,
                domain="spectrum",
                surface=PlaneSurface(),
                paired_E=None,
                paired_H=None,
                paired_D=None,
                pol_mode="vector",
                jones_vec=None,
            )
        # Scalar paired trace (U, D_N)
        psi_k = reconstruct_paired_trace_scalar(
            state.psi,
            state.paired_D,
            kx,
            ky,
            k,
            state.x,
            state.y,
            h,
            w_pq,
            N=N_3yx,
            dx=state.dx,
            dy=state.dy,
            x0=state.x[0],
            y0=state.y[0],
            carrier=state.carrier,
        )
        return replace(
            state,
            psi=psi_k,
            domain="spectrum",
            surface=PlaneSurface(),
            paired_H=None,
            paired_D=None,
        )
    if state.domain == target:
        return state
    ny, nx = state.psi.shape[-2], state.psi.shape[-1]
    kx, ky = spatial_freq_grid(nx, ny, state.dx, state.dy)
    x0 = state.x[0]
    y0 = state.y[0]
    if target == "spectrum":
        new_psi = fft2_scaled(state.psi, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
    else:
        new_psi = ifft2_scaled(state.psi, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
    return replace(state, psi=new_psi, domain=target)


# ---------------------------------------------------------------------------
# Field state
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True, init=False)
class Field(Beam):
    """Sampled transverse wave field with optional uniform or vector polarization."""

    psi: Any = None
    x: Any = None
    y: Any = None
    dx: float = 0.0
    dy: float = 0.0
    domain: Literal["space", "spectrum"] = "space"
    carrier: Any = 0.0
    surface: Surface = field(default_factory=PlaneSurface)
    nu_max: float | None = None
    layout: str = "cartesian"
    pol_mode: Literal["scalar", "uniform_jones", "vector"] = "scalar"
    jones_vec: Any | None = None
    paired_E: Any | None = None
    paired_H: Any | None = None
    paired_D: Any | None = None
    radial_data: dict[str, Any] | None = None
    coherence_ids: tuple[Any, ...] | None = None

    native_family: ClassVar[Family]

    def __init__(
        self,
        *beams: FieldLike,
        coherent: bool = False,
        width: float | tuple[float, float] | None = None,
        samples: int | tuple[int, int] = 128,
        psi: Any = None,
        x: Any = None,
        y: Any = None,
        dx: float | None = None,
        dy: float | None = None,
        domain: Literal["space", "spectrum"] = "space",
        carrier: Any = 0.0,
        surface: Surface | None = None,
        nu_max: float | None = None,
        layout: str = "cartesian",
        pol_mode: Literal["scalar", "uniform_jones", "vector"] = "scalar",
        jones_vec: Any | None = None,
        paired_E: Any | None = None,
        paired_H: Any | None = None,
        paired_D: Any | None = None,
        radial_data: dict[str, Any] | None = None,
        coherence_ids: tuple[Any, ...] | None = None,
        coherence_id: Any = 0,
        wavelength: Any = None,
        n: Any = None,
        frame: Frame | None = None,
        label: str | None = None,
    ):
        is_num = bool(getattr(type(self), "_is_numerical", False))

        if beams:
            if psi is not None:
                raise ValueError("Pass either positional beam states or explicit psi=, not both.")
            built = Field._build_fields_from_states(
                beams,
                coherent=coherent,
                width=width,
                samples=samples,
                surface=surface,
                nu_max=nu_max,
                layout=layout,
                wavelength=wavelength,
                n=n,
                frame=frame,
                label=label,
            )
            psi = built["psi"]
            x = built["x"]
            y = built["y"]
            dx = built["dx"]
            dy = built["dy"]
            domain = "space"
            carrier = built["carrier"]
            surface = built["surface"]
            nu_max = built["nu_max"]
            pol_mode = built["pol_mode"]
            jones_vec = built["jones_vec"]
            radial_data = built.get("radial_data")
            wavelength = built["wavelength"]
            n = built["n"]
            frame = built["frame"]
            label = built["label"]
            if coherence_ids is None:
                coherence_ids = built.get("coherence_ids")
            coherence_id = built.get("coherence_id", coherence_id)
        else:
            if surface is None:
                surface = PlaneSurface()
            if frame is None:
                frame = Frame.identity()
            if n is None:
                n = 1.0 if is_num else Symbol("ambient_n")
            if dx is None:
                dx = float(x[1] - x[0]) if x is not None and len(x) > 1 else 0.0
            if dy is None:
                dy = float(y[1] - y[0]) if y is not None and len(y) > 1 else 0.0

        object.__setattr__(self, "psi", psi)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "dx", float(dx))
        object.__setattr__(self, "dy", float(dy))
        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "carrier", carrier)
        object.__setattr__(self, "surface", surface)
        object.__setattr__(self, "nu_max", nu_max)
        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "pol_mode", pol_mode)
        object.__setattr__(self, "jones_vec", jones_vec)
        object.__setattr__(self, "paired_E", paired_E)
        object.__setattr__(self, "paired_H", paired_H)
        object.__setattr__(self, "paired_D", paired_D)
        object.__setattr__(self, "radial_data", radial_data)
        object.__setattr__(self, "coherence_ids", coherence_ids)
        object.__setattr__(self, "coherence_id", coherence_id)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "label", label)
        if is_num:
            object.__setattr__(self, "wavelength", wavelength)
            object.__setattr__(self, "n", n)
        else:
            self.wavelength = wavelength
            self.n = n
            self.__post_init__()

    @staticmethod
    def _build_fields_from_states(
        beams: tuple[Any, ...],
        *,
        coherent: bool,
        width: float | tuple[float, float] | None,
        samples: int | tuple[int, int],
        surface: Surface | None,
        nu_max: float | None,
        layout: str,
        wavelength: Any,
        n: Any,
        frame: Frame | None,
        label: str | None,
    ) -> dict[str, Any]:
        nx, ny = _parse_samples(samples)
        (x_lo, x_hi), (y_lo, y_hi), _hint_nu = _extract_beam_bounds(beams, width)

        if layout == "radial":
            r_max = float(max(abs(x_lo), abs(x_hi), abs(y_lo), abs(y_hi)))
            n_rad = nx
            r_nodes, nu_nodes, T_mat, scale_r, scale_nu, orth_defect = qdht_setup(0, r_max, n_rad)
            r_xp = xp.asarray(r_nodes, dtype=xp.float64)
            z_xp = xp.zeros_like(r_xp)
            rad_parts = []
            for b in beams:
                raw = _as_array(b.sample_field(r_xp, z_xp))
                if raw.ndim == 1:
                    raw = raw[None, None, :]
                elif raw.ndim == 2:
                    raw = raw[:, None, :]
                rad_parts.append(raw)
            psi = sum(rad_parts) if coherent else xp.concatenate(rad_parts, axis=0)
            first = beams[0]
            if wavelength is None:
                wavelength = _unwrap_node(getattr(first, "wavelength", None))
            if n is None:
                n_raw = _unwrap_node(getattr(first, "n", None))
                n = n_raw if n_raw is not None else Symbol("ambient_n")
            if frame is None:
                frame = getattr(first, "frame", Frame.identity())
            if surface is None:
                surface = PlaneSurface()
            carrier_rad: Any = 0.0
            if len(beams) == 1:
                opl = getattr(first, "opl", None)
                if opl is not None:
                    opl_val = opl.evaluate() if hasattr(opl, "evaluate") else opl
                    wl_num = wavelength.evaluate() if hasattr(wavelength, "evaluate") else wavelength
                    if wl_num is not None:
                        carrier_rad = (2.0 * np.pi / wl_num) * opl_val
            return {
                "psi": psi,
                "x": r_xp,
                "y": z_xp,
                "dx": float(r_max / n_rad),
                "dy": float(r_max / n_rad),
                "carrier": carrier_rad,
                "surface": surface,
                "nu_max": float(np.max(nu_nodes)) if nu_max is None else float(nu_max),
                "pol_mode": "scalar",
                "jones_vec": None,
                "radial_data": {
                    "r": r_nodes,
                    "nu": nu_nodes,
                    "T_matrix": T_mat,
                    "scale_r": scale_r,
                    "scale_nu": scale_nu,
                    "r_max": r_max,
                    "n": n_rad,
                    "order": 0,
                    "orth_defect": orth_defect,
                },
                "wavelength": wavelength,
                "n": n,
                "frame": frame,
                "label": label,
            }

        dx = (x_hi - x_lo) / nx
        dy = (y_hi - y_lo) / ny
        x = xp.asarray(x_lo + np.arange(nx, dtype=np.float64) * dx, dtype=xp.float64)
        y = xp.asarray(y_lo + np.arange(ny, dtype=np.float64) * dy, dtype=xp.float64)
        X, Y = xp.meshgrid(x, y, indexing="xy")

        first = beams[0]
        if wavelength is None:
            wl_raw = _unwrap_node(getattr(first, "wavelength", None))
            wavelength = wl_raw
        if n is None:
            n_raw = _unwrap_node(getattr(first, "n", None))
            n = n_raw if n_raw is not None else Symbol("ambient_n")
        if frame is None:
            frame = getattr(first, "frame", Frame.identity())
        if surface is None:
            surface = PlaneSurface()

        def _beam_opl(b: Any) -> Any:
            opl = getattr(b, "opl", None)
            if opl is None:
                return 0.0
            return opl.evaluate() if hasattr(opl, "evaluate") else opl

        wl_num = wavelength.evaluate() if hasattr(wavelength, "evaluate") else wavelength
        opl0 = _beam_opl(first)
        carrier: Any = (2.0 * np.pi / wl_num) * opl0 if wl_num is not None else 0.0

        parts = [_sample_single_beam(b, X, Y) for b in beams]
        if coherent and len(beams) > 1 and wl_num is not None:
            phased_parts = []
            for b, (p, j, m) in zip(beams, parts, strict=True):
                d_opl = _beam_opl(b) - opl0
                dphi = (2.0 * np.pi / wl_num) * d_opl
                phasor, _ = reduced_phasor(dphi, 0.0)
                phased_parts.append((p * phasor, j, m))
            parts = phased_parts
        modes = {m for _, _, m in parts}

        if coherent:
            if modes == {"scalar"}:
                psi = sum(p for p, _, _ in parts)
                pol_mode = "scalar"
                jones_vec = None
            else:
                psi = sum(_expand_to_vector(p, m, j) for p, j, m in parts)
                pol_mode = "vector"
                jones_vec = None
        else:
            if modes == {"scalar"}:
                psi = xp.concatenate([p for p, _, _ in parts], axis=0)
                pol_mode = "scalar"
                jones_vec = None
            elif "vector" not in modes:
                psis = [p for p, _, _ in parts]
                jvecs = [
                    j if j is not None else xp.broadcast_to(xp.array([[1.0 + 0.0j, 0.0 + 0.0j]]), (p.shape[0], 2))
                    for p, j, _ in parts
                ]
                psi = xp.concatenate(psis, axis=0)
                jones_vec = xp.concatenate(jvecs, axis=0)
                pol_mode = "uniform_jones"
            else:
                psi = xp.concatenate([_expand_to_vector(p, m, j) for p, j, m in parts], axis=0)
                pol_mode = "vector"
                jones_vec = None

        k_val: float | None = None
        try:
            wl_eval = wavelength.evaluate() if hasattr(wavelength, "evaluate") else wavelength
            n_eval = n.evaluate() if hasattr(n, "evaluate") else n
            if wl_eval is not None and n_eval is not None:
                k_val = float(2.0 * np.pi * _to_host_float(n_eval) / _to_host_float(wl_eval))
        except (KeyError, TypeError, ValueError, *tracing_errors()):
            k_val = None

        nyquist = float(min(np.pi / dx, np.pi / dy))
        if nu_max is not None:
            eff_nu = float(nu_max) if k_val is None else min(float(nu_max), 0.999999 * k_val)
        else:
            eff_nu = nyquist if k_val is None else min(nyquist, 0.999999 * k_val)

        first_cid = getattr(first, "coherence_id", 0)
        if coherent:
            out_cids: tuple[Any, ...] = (first_cid,)
        else:
            raw_cids: list[Any] = []
            for idx_b, b in enumerate(beams):
                b_cids = getattr(b, "coherence_ids", None)
                if b_cids is not None:
                    raw_cids.extend(b_cids)
                else:
                    raw_cids.append(getattr(b, "coherence_id", idx_b))
            out_cids = tuple(raw_cids) if len(raw_cids) == int(psi.shape[0]) else tuple(range(int(psi.shape[0])))

        return {
            "psi": psi,
            "x": x,
            "y": y,
            "dx": dx,
            "dy": dy,
            "carrier": carrier,
            "surface": surface,
            "nu_max": eff_nu,
            "pol_mode": pol_mode,
            "jones_vec": jones_vec,
            "coherence_ids": out_cids,
            "coherence_id": first_cid,
            "wavelength": wavelength,
            "n": n,
            "frame": frame,
            "label": label,
        }

    @classmethod
    def from_states(
        cls,
        *beams: FieldLike,
        coherent: bool = False,
        width: float | tuple[float, float] | None = None,
        samples: int | tuple[int, int] = 128,
        surface: Surface | None = None,
        nu_max: float | None = None,
        layout: str = "cartesian",
        wavelength: Any = None,
        n: Any = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> Field:
        """Construct a ``Field`` by sampling one or more ``FieldLike`` states."""
        if not beams:
            raise ValueError("Field.from_states requires at least one FieldLike state.")
        all_numerical = all(getattr(type(b), "_is_numerical", False) for b in beams)
        target_cls = cls.numerical_type() if all_numerical else cls
        return target_cls(
            *beams,
            coherent=coherent,
            width=width,
            samples=samples,
            surface=surface,
            nu_max=nu_max,
            layout=layout,
            wavelength=wavelength,
            n=n,
            frame=frame,
            label=label,
        )

    def to_cartesian(self, samples: int = 64) -> Field:
        """Promote a 1D radial ``Field`` onto a 2D Cartesian grid."""
        if self.layout == "cartesian":
            return self
        if self.layout != "radial" or self.radial_data is None:
            raise ValueError(f"Cannot convert layout {self.layout!r} to cartesian.")
        r_max = float(self.radial_data["r_max"])
        r_nodes = np.asarray(self.radial_data["r"], dtype=np.float64)
        dx = (2.0 * r_max) / samples
        x_np = -r_max + np.arange(samples, dtype=np.float64) * dx
        X_np, Y_np = np.meshgrid(x_np, x_np, indexing="xy")
        R_np = np.sqrt(X_np * X_np + Y_np * Y_np)
        idx_hi = np.clip(np.searchsorted(r_nodes, R_np, side="right"), 1, len(r_nodes) - 1)
        idx_lo = idx_hi - 1
        r_lo = r_nodes[idx_lo]
        r_hi = r_nodes[idx_hi]
        t = np.clip((R_np - r_lo) / np.maximum(r_hi - r_lo, 1e-30), 0.0, 1.0)
        inside = (R_np <= r_max).astype(np.float64)
        w_lo = xp.asarray((1.0 - t) * inside)
        w_hi = xp.asarray(t * inside)
        psi_2d = self.psi[..., idx_lo] * w_lo + self.psi[..., idx_hi] * w_hi
        x_xp = xp.asarray(x_np, dtype=xp.float64)
        return replace(
            self,
            psi=psi_2d,
            x=x_xp,
            y=x_xp,
            dx=dx,
            dy=dx,
            layout="cartesian",
            domain="space",
            radial_data=None,
        )

    @property
    def bindings(self) -> dict[Any, Any]:
        """Expose wavelength binding for elements referencing ``WAVELENGTH``."""
        wl = _unwrap_node(self.wavelength)
        if wl is None:
            return {}
        return {WAVELENGTH.key: self.wavelength}

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register ``frame``, ``surface``, and ``Node`` parameter roots."""
        base_slots = super().register_roots(ctx)
        base_slots["surface"] = self.surface.register_roots(ctx)
        return base_slots

    def with_values(self, slots: dict[str, Any], values: Any) -> Field:
        """Build a numeric ``Field`` copy from compiled graph ``values``."""
        frame = self.frame.with_values(slots["frame"], values)
        surface = self.surface.with_values(slots["surface"], values)
        param_slots = slots["params"]
        kwargs: dict[str, Any] = {}
        for item in fields(self):
            if item.name == "frame":
                kwargs["frame"] = frame
            elif item.name == "surface":
                kwargs["surface"] = surface
            elif item.name in param_slots:
                slot = param_slots[item.name]
                kwargs[item.name] = None if slot is None else values[slot]
            else:
                kwargs[item.name] = getattr(self, item.name)
        return self.numerical_type()(**kwargs)

    # ------------------------------------------------------------------
    # FieldLike compliance
    # ------------------------------------------------------------------

    def grid_hint(self) -> FieldGridHint:
        """Return spatial and spectral bounds matching this field's grid."""
        x0 = float(self.x[0])
        y0 = float(self.y[0])
        nx = int(self.psi.shape[-1])
        ny = int(self.psi.shape[-2])
        nyquist = float(min(np.pi / self.dx, np.pi / self.dy))
        max_freq = float(self.nu_max) if self.nu_max is not None else nyquist
        return FieldGridHint(
            x_bounds=(x0, x0 + nx * self.dx),
            y_bounds=(y0, y0 + ny * self.dy),
            max_freq=max_freq,
        )

    def sample_field(self, x: Any, y: Any) -> Any:
        """Return the spatial field array if ``(x, y)`` matches this field's grid."""
        spatial = self.to_domain("space")
        if xp.shape(x) == (spatial.psi.shape[-2], spatial.psi.shape[-1]):
            try:
                same_grid = bool(
                    np.allclose(np.asarray(x[0, :]), np.asarray(spatial.x))
                    and np.allclose(np.asarray(y[:, 0]), np.asarray(spatial.y))
                )
            except (*tracing_errors(), TypeError, ValueError):
                same_grid = True
            if same_grid:
                return _expand_to_vector(spatial.psi, spatial.pol_mode, spatial.jones_vec)
        raise NotImplementedError("Resampling Field onto a different grid is not yet implemented.")

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> Field:
        """Scale field amplitude by ``coeff`` and optionally update ``frame``."""
        return replace(self, psi=self.psi * coeff, frame=self.frame if frame_out is None else frame_out)

    # ------------------------------------------------------------------
    # Domain & observable properties
    # ------------------------------------------------------------------

    def to_domain(self, domain: Literal["space", "spectrum"]) -> Field:
        """Return this field in ``'space'`` or ``'spectrum'`` domain."""
        if domain not in ("space", "spectrum"):
            raise ValueError(f"domain must be 'space' or 'spectrum', got {domain!r}.")
        return _ensure_domain(self, domain)

    @property
    def k_vac(self) -> Any:
        """Vacuum wavenumber ``2 * pi / wavelength`` [rad/m]."""
        return 2.0 * np.pi / self.wavelength

    @property
    def k(self) -> Any:
        """Medium wavenumber ``n * k_vac`` [rad/m]."""
        return self.n * self.k_vac

    @property
    def spectrum(self) -> Any:
        """Continuous-scaled angular spectrum ``(K, P, Ny, Nx)`` in unshifted FFT order."""
        return _ensure_domain(self, "spectrum").psi

    def _numeric_state(self) -> Field:
        return self if getattr(type(self), "_is_numerical", False) else self.numeric()

    def _vector_spectrum(self) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return ``(Ex_k, Ey_k, kx, ky, kz, mask)`` on the propagating cone."""
        state = self._numeric_state()
        spec = _expand_to_vector(state.spectrum, state.pol_mode, state.jones_vec)
        ny, nx = spec.shape[-2], spec.shape[-1]
        kx, ky = spatial_freq_grid(nx, ny, state.dx, state.dy)
        nu_sq = kx * kx + ky * ky
        k_val = state.k
        mask = (k_val * k_val - nu_sq) > 0.0
        if state.nu_max is not None:
            mask = mask & (nu_sq <= state.nu_max * state.nu_max)
        rad_safe = xp.where(mask, k_val * k_val - nu_sq, 1.0)
        kz = xp.where(mask, xp.sqrt(rad_safe), 0.0)
        Ex_k = xp.where(mask, spec[:, 0, :, :], 0.0)
        Ey_k = xp.where(mask, spec[:, 1, :, :], 0.0)
        return Ex_k, Ey_k, kx, ky, kz, mask

    @property
    def E(self) -> tuple[Any, Any, Any]:
        """Full 3D electric field ``(Ex, Ey, Ez)`` in space with carrier restored."""
        state = self._numeric_state()
        Ex_k, Ey_k, kx, ky, kz, mask = state._vector_spectrum()
        Ez_k = reconstruct_ez(Ex_k, Ey_k, kx, ky, kz, mask=mask)
        x0, y0 = state.x[0], state.y[0]
        if state.domain == "space":
            trans = _expand_to_vector(state.psi, state.pol_mode, state.jones_vec)
            Ex = trans[:, 0, :, :]
            Ey = trans[:, 1, :, :]
        else:
            Ex = ifft2_scaled(Ex_k, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
            Ey = ifft2_scaled(Ey_k, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
        Ez = ifft2_scaled(Ez_k, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
        phase, _ = reduced_phasor(state.carrier, 0.0)
        return (Ex * phase, Ey * phase, Ez * phase)

    @property
    def H(self) -> tuple[Any, Any, Any]:
        """Full 3D magnetic field ``(Hx, Hy, Hz)`` in space with carrier restored."""
        state = self._numeric_state()
        phase, _ = reduced_phasor(state.carrier, 0.0)
        if state.paired_H is not None:
            return (
                state.paired_H[:, 0] * phase,
                state.paired_H[:, 1] * phase,
                state.paired_H[:, 2] * phase,
            )
        Ex_k, Ey_k, kx, ky, kz, mask = state._vector_spectrum()
        Ez_k = reconstruct_ez(Ex_k, Ey_k, kx, ky, kz, mask=mask)
        Hx_k, Hy_k, Hz_k = reconstruct_H_k(Ex_k, Ey_k, Ez_k, kx, ky, kz, state.k_vac, Z_VAC)
        x0, y0 = state.x[0], state.y[0]
        Hx = ifft2_scaled(Hx_k, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
        Hy = ifft2_scaled(Hy_k, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
        Hz = ifft2_scaled(Hz_k, state.dx, state.dy, kx=kx, ky=ky, x0=x0, y0=y0)
        return (Hx * phase, Hy * phase, Hz * phase)

    @property
    def poynting(self) -> tuple[Any, Any]:
        """Return ``(I_z, P_z_spectral)`` from the exact Parseval Poynting flux."""
        state = self._numeric_state()
        spec = state.spectrum
        ny, nx = spec.shape[-2], spec.shape[-1]
        kx, ky = spatial_freq_grid(nx, ny, state.dx, state.dy)
        if state.pol_mode == "uniform_jones" and state.jones_vec is not None:
            spec = _expand_to_vector(spec, state.pol_mode, state.jones_vec)
        return poynting_flux(
            spec,
            kx,
            ky,
            state.k,
            state.dx,
            state.dy,
            state.k_vac,
            Z_VAC,
            x0=state.x[0],
            y0=state.y[0],
            nu_max=state.nu_max,
        )

    @property
    def irradiance(self) -> Any:
        """Spatial normal Poynting irradiance ``I_z(y, x)`` [W/m^2]."""
        I_z, _ = self.poynting
        return I_z

    @property
    def power(self) -> Any:
        """Total power ``P_z`` [W] computed via the exact Parseval spectral form."""
        _, P_z = self.poynting
        return P_z

    @property
    def stokes(self) -> tuple[Any, Any, Any, Any]:
        """Local transverse Stokes parameters ``(S0, S1, S2, S3)`` in space."""
        spatial = _ensure_domain(self, "space")
        vec = _expand_to_vector(spatial.psi, spatial.pol_mode, spatial.jones_vec)
        return stokes_parameters(vec)

    @property
    def degree_of_polarization(self) -> tuple[Any, Any, Any]:
        """Return ``(D, D_sq, valid_mask)`` from the local Stokes parameters."""
        return _dop_kernel(*self.stokes)

    @property
    def centroid(self) -> Any:
        """ISO 11146 irradiance-weighted beam centroid ``[x_bar, y_bar]`` [m]."""
        centroid, _, _, _ = second_moment_width(self.irradiance, self.x, self.y)
        return centroid

    @property
    def beam_width(self) -> Any:
        """ISO 11146 second-moment beam radii ``[wx, wy]`` [m]."""
        _, wx, wy, _ = second_moment_width(self.irradiance, self.x, self.y)
        return xp.stack([wx, wy])

    @property
    def psf(self) -> Any:
        """Normalized 2D spatial irradiance ``I_z / sum(I_z)``."""
        irr = self.irradiance
        total = xp.sum(irr)
        valid = total > 1e-30
        total_safe = xp.where(valid, total, 1.0)
        return xp.where(valid, irr / total_safe, 0.0)

    def mtf(self) -> tuple[Any, Any, Any]:
        """Return centered 2D MTF ``(mtf_2d, fx, fy)`` with ``fx, fy`` in cycles/m."""
        return compute_mtf(self.irradiance, self.dx, self.dy)

    def mtf_slices(self) -> tuple[Any, Any, Any, Any]:
        """Return 1D tangential and sagittal MTF slices ``(fx_pos, mtf_x, fy_pos, mtf_y)``."""
        return _mtf_slices_kernel(self.irradiance, self.dx, self.dy)

    def zernike(self, radius: float, *, max_order: int = 4) -> tuple[Any, tuple[tuple[int, int], ...]]:
        """Fit Zernike OPD coefficients [m] (``phase / k_vac``) to the dominant spatial mode inside ``radius``.

        Operates on wrapped principal-value phase (valid for ``< +-pi`` peak-to-valley
        deviation after global piston removal; no 2D phase unwrapping is performed).
        """
        state = self._numeric_state()
        spatial = _ensure_domain(state, "space")
        if spatial.layout == "radial":
            spatial = spatial.to_cartesian()

        psi = spatial.psi
        if psi.ndim == 2:
            u = psi
        elif psi.ndim == 3:
            k_idx = 0
            if psi.shape[0] > 1:
                e_k = xp.sum(xp.real(psi) ** 2 + xp.imag(psi) ** 2, axis=(1, 2))
                try:
                    k_idx = int(np.argmax([_to_host_float(e_k[i]) for i in range(psi.shape[0])]))
                except (TypeError, ValueError, *tracing_errors()):
                    k_idx = 0
            u = psi[k_idx]
        else:
            k_idx = 0
            p_idx = 0
            if psi.shape[0] > 1:
                e_k = xp.sum(xp.real(psi) ** 2 + xp.imag(psi) ** 2, axis=(1, 2, 3))
                try:
                    k_idx = int(np.argmax([_to_host_float(e_k[i]) for i in range(psi.shape[0])]))
                except (TypeError, ValueError, *tracing_errors()):
                    k_idx = 0
            if psi.shape[1] > 1:
                e_p = xp.sum(xp.real(psi[k_idx]) ** 2 + xp.imag(psi[k_idx]) ** 2, axis=(1, 2))
                try:
                    p_idx = int(np.argmax([_to_host_float(e_p[i]) for i in range(psi.shape[1])]))
                except (TypeError, ValueError, *tracing_errors()):
                    p_idx = 0
            u = psi[k_idx, p_idx]

        mag_sq = xp.real(u) ** 2 + xp.imag(u) ** 2
        peak = xp.max(mag_sq)
        dark_mask = mag_sq > (1e-24 * xp.where(peak > 0.0, peak, 1.0))

        X, Y = xp.meshgrid(spatial.x, spatial.y, indexing="xy")
        inv_r = 1.0 / radius
        in_pupil = ((X * inv_r) ** 2 + (Y * inv_r) ** 2) <= 1.0
        pupil_mask = dark_mask & in_pupil
        pupil_w = xp.where(pupil_mask, 1.0, 0.0)

        mean_c = xp.sum(u * pupil_w)
        mean_mag_sq = xp.real(mean_c) ** 2 + xp.imag(mean_c) ** 2
        mean_valid = mean_mag_sq > 1e-30
        mean_mag = xp.where(mean_valid, xp.sqrt(xp.where(mean_valid, mean_mag_sq, 1.0)), 1.0)
        mean_c_safe = xp.where(mean_valid, mean_c, 1.0 + 0.0j)
        mean_phasor = mean_c_safe / mean_mag
        phi_mean = xp.arctan2(xp.imag(mean_c_safe), xp.real(mean_c_safe))

        u_centered = xp.where(dark_mask, u * xp.conj(mean_phasor), 1.0 + 0.0j)
        phase = xp.arctan2(xp.imag(u_centered), xp.real(u_centered)) + phi_mean
        opd = phase / spatial.k_vac

        return zernike_fit(opd, X, Y, radius, max_order=max_order, mask=dark_mask)

    def strehl(self, radius: float, *, max_order: int = 4) -> Any:
        """Compute Marechal Strehl ratio from piston/tilt-removed Zernike RMS OPD (``n >= 2``)."""
        state = self._numeric_state()
        coeffs, _ = state.zernike(radius, max_order=max_order)
        if int(xp.shape(coeffs)[0]) <= 3:
            return 1.0 + 0.0 * xp.sum(coeffs)
        ho = coeffs[3:]
        rms_sq = xp.sum(ho * ho)
        pos = rms_sq > 0.0
        rms_opd = xp.where(pos, xp.sqrt(xp.where(pos, rms_sq, 1.0)), 0.0)
        return strehl_from_rms(rms_opd, state.wavelength)


# ---------------------------------------------------------------------------
# FieldFamily
# ---------------------------------------------------------------------------


def _apply_flat_refract(state: Field, n1: Any, n2: Any) -> tuple[Field, Diagnostics]:
    """Apply singularity-free bare Cartesian Fresnel transmission on a planar interface."""
    ny, nx = state.psi.shape[-2], state.psi.shape[-1]
    kx, ky = spatial_freq_grid(nx, ny, state.dx, state.dy)
    nu_sq = kx * kx + ky * ky
    k_vac = state.k_vac
    ki = n1 * k_vac
    kt = n2 * k_vac
    ki_sq = ki * ki
    kt_sq = kt * kt

    di = ki_sq - nu_sq
    dt = kt_sq - nu_sq
    in_cone = di > 0.0
    if state.nu_max is not None:
        in_cone = in_cone & (nu_sq <= state.nu_max * state.nu_max)
    valid = in_cone & (dt > 0.0)

    K0 = xp.where(in_cone, xp.sqrt(xp.where(in_cone, di, 1.0)), 1.0)
    K1 = xp.where(valid, xp.sqrt(xp.where(valid, dt, 1.0)), 1.0)

    t_s = 2.0 * K0 / (K0 + K1)
    denom = kt_sq * K0 + ki_sq * K1
    beta = 2.0 * K0 * (K0 - K1) / denom

    vec = _expand_to_vector(state.psi, state.pol_mode, state.jones_vec)
    Ex_i = vec[:, 0, :, :]
    Ey_i = vec[:, 1, :, :]
    Ez_i = reconstruct_ez(Ex_i, Ey_i, kx, ky, K0, mask=in_cone)

    Ex_t = xp.where(valid, t_s * Ex_i + beta * Ez_i * kx, 0.0)
    Ey_t = xp.where(valid, t_s * Ey_i + beta * Ez_i * ky, 0.0)
    psi_t = xp.stack([Ex_t, Ey_t], axis=1)

    di_active = xp.where(in_cone, di, ki_sq)
    min_di = xp.min(di_active)
    mu_g = xp.where(min_di > 0.0, xp.sqrt(xp.where(min_di > 0.0, min_di, 1.0)) / ki, 0.0)

    dt_active = xp.where(in_cone, dt, kt_sq)
    min_dt = xp.min(dt_active)
    mu_t = xp.where(min_dt > 0.0, xp.sqrt(xp.where(min_dt > 0.0, min_dt, 1.0)) / kt, 0.0)

    K1_cone = xp.where(valid, K1, 0.0)
    near_crit_xp = xp.any(in_cone & ((xp.abs(K1_cone) / kt) < 1e-3))
    try:
        near_critical: Any = bool(near_crit_xp)
    except (TypeError, ValueError, *tracing_errors()):
        near_critical = near_crit_xp

    energy_k = xp.sum(
        xp.real(Ex_i) ** 2 + xp.imag(Ex_i) ** 2 + xp.real(Ey_i) ** 2 + xp.imag(Ey_i) ** 2,
        axis=0,
    )
    total_in = xp.sum(xp.where(in_cone, energy_k, 0.0))
    tir_in = xp.sum(xp.where(in_cone & (~valid), energy_k, 0.0))
    tir_fraction = xp.where(total_in > 0.0, tir_in / xp.where(total_in > 0.0, total_in, 1.0), 0.0)

    new_nu_max = state.nu_max
    if new_nu_max is not None:
        try:
            new_nu_max = min(float(new_nu_max), 0.999999 * float(kt))
        except (TypeError, ValueError, *tracing_errors()):
            pass
    new_state = replace(
        state,
        psi=psi_t,
        n=n2,
        domain="spectrum",
        pol_mode="vector",
        jones_vec=None,
        nu_max=new_nu_max,
    )
    return new_state, Diagnostics(
        method="field.flat_refract",
        valid=True,
        metrics={
            "mu_t": mu_t,
            "mu_g": mu_g,
            "near_critical": near_critical,
            "tir_fraction": tir_fraction,
        },
    )


def _apply_flat_stack(
    state: Field,
    n_in: Any,
    n_out: Any,
    n_layers: tuple[Any, ...],
    d_layers: tuple[Any, ...],
) -> tuple[Field, Diagnostics]:
    """Apply Redheffer S-matrix multilayer transmission on a flat dielectric stack."""
    spec_state = _ensure_domain(state, "spectrum")
    ny, nx = spec_state.psi.shape[-2], spec_state.psi.shape[-1]
    kx, ky = spatial_freq_grid(nx, ny, spec_state.dx, spec_state.dy)
    nu_sq = kx * kx + ky * ky
    k_vac = spec_state.k_vac
    ki = n_in * k_vac
    kt = n_out * k_vac
    in_cone = (ki * ki - nu_sq) > 0.0
    if spec_state.nu_max is not None:
        in_cone = in_cone & (nu_sq <= spec_state.nu_max * spec_state.nu_max)
    K0 = xp.where(in_cone, xp.sqrt(xp.where(in_cone, ki * ki - nu_sq, 1.0)), 1.0)
    valid = in_cone & ((kt * kt - nu_sq) > 0.0)

    k_i_grid = xp.stack([kx, ky, K0], axis=-1)
    N_grid = xp.broadcast_to(xp.array([0.0, 0.0, 1.0]), k_i_grid.shape)
    _, _, _, _, _, _, _, _, C_t_apply, _, diag = coated_stack_fresnel_with_diag(
        k_i_grid,
        N_grid,
        n_in,
        n_out,
        n_layers,
        d_layers,
        spec_state.wavelength,
    )

    vec = _expand_to_vector(spec_state.psi, spec_state.pol_mode, spec_state.jones_vec)
    Ex_i = vec[:, 0, :, :]
    Ey_i = vec[:, 1, :, :]
    Ez_i = reconstruct_ez(Ex_i, Ey_i, kx, ky, K0, mask=in_cone)
    E_i = xp.stack([Ex_i, Ey_i, Ez_i], axis=-1)  # (K, Ny, Nx, 3)
    E_t = C_t_apply(E_i)
    Ex_t = xp.where(valid, E_t[..., 0], 0.0)
    Ey_t = xp.where(valid, E_t[..., 1], 0.0)
    psi_t = xp.stack([Ex_t, Ey_t], axis=1)

    new_nu_max = spec_state.nu_max
    if new_nu_max is not None:
        try:
            new_nu_max = min(float(new_nu_max), 0.999999 * float(kt))
        except (TypeError, ValueError, *tracing_errors()):
            pass
    new_state = replace(
        spec_state,
        psi=psi_t,
        n=n_out,
        domain="spectrum",
        pol_mode="vector",
        jones_vec=None,
        nu_max=new_nu_max,
    )
    return new_state, Diagnostics(
        method="field.flat_stack",
        valid=True,
        metrics={"near_critical": diag.get("near_critical", False)},
    )


def _apply_curved_interface(
    state: Field,
    surface: Surface,
    n_in: Any,
    n_out: Any,
    branch: Literal["t", "r"],
    reflectivity: Any = 1.0,
) -> tuple[Field, Diagnostics]:
    """Evaluate curved-surface LPIA refraction or reflection (W_{g,b} F)."""
    spec_state = _ensure_domain(state, "spectrum")
    ny, nx = spec_state.psi.shape[-2], spec_state.psi.shape[-1]
    kx, ky = spatial_freq_grid(nx, ny, spec_state.dx, spec_state.dy)
    X, Y = xp.meshgrid(spec_state.x, spec_state.y, indexing="xy")
    h = surface.height(X, Y)
    N = surface.normal(X, Y)
    nz_safe = xp.where(xp.abs(N[..., 2]) > 1e-12, N[..., 2], 1.0)
    hx = -N[..., 0] / nz_safe
    hy = -N[..., 1] / nz_safe

    is_pol = spec_state.pol_mode != "scalar"
    psi_in = (
        _expand_to_vector(spec_state.psi, spec_state.pol_mode, spec_state.jones_vec)
        if is_pol
        else spec_state.psi[:, 0, :, :]
    )

    fn = lpia_weighted_refract if branch == "t" else lpia_weighted_reflect
    out_primary, out_paired, new_carrier, diag = fn(
        psi_in,
        kx,
        ky,
        n_in,
        n_out,
        spec_state.wavelength,
        spec_state.x,
        spec_state.y,
        h,
        hx=hx,
        hy=hy,
        dx=spec_state.dx,
        dy=spec_state.dy,
        x0=spec_state.x[0],
        y0=spec_state.y[0],
        carrier=spec_state.carrier,
        polarized=is_pol,
    )
    if branch == "r":
        r_pos = reflectivity > 0.0
        sqrt_r = xp.where(r_pos, xp.sqrt(xp.where(r_pos, reflectivity, 1.0)), 0.0)
        out_primary = out_primary * sqrt_r
        out_paired = out_paired * sqrt_r

    if is_pol:
        # out_primary has shape (K, 3, Ny, Nx); store transverse (K, 2, Ny, Nx) in psi
        # and full 3-component surface E in paired_E alongside paired_H for exact reconstruction.
        psi_out = out_primary[:, :2, :, :]
        new_state = replace(
            spec_state,
            psi=psi_out,
            n=n_out if branch == "t" else n_in,
            domain="space",
            carrier=new_carrier,
            surface=surface,
            pol_mode="vector",
            jones_vec=None,
            paired_E=out_primary,
            paired_H=out_paired,
            paired_D=None,
        )
    else:
        psi_out = out_primary[:, None, :, :] if out_primary.ndim == 3 else out_primary
        paired_d = out_paired[:, None, :, :] if out_paired.ndim == 3 else out_paired
        new_state = replace(
            spec_state,
            psi=psi_out,
            n=n_out if branch == "t" else n_in,
            domain="space",
            carrier=new_carrier,
            surface=surface,
            paired_H=None,
            paired_D=paired_d,
        )
    return new_state, Diagnostics(
        method=f"field.lpia_{'refract' if branch == 't' else 'reflect'}",
        valid=bool(diag.get("lpia_valid", True)) if isinstance(diag.get("lpia_valid", True), (bool, np.bool_)) else True,
        metrics={
            "eta_kappa": diag.get("eta_kappa", 0.0),
            "mu_g": diag.get("mu_g", 1.0),
            "mu_t": diag.get("mu_t", 1.0),
        },
    )


class FieldFamily(Family):
    """Wave-optics propagation family operating on ``Field`` states."""

    name = "field"
    produces: ClassVar[type[OpticalState]] = Field
    fallback: Family | None = None

    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        return issubclass(state_cls, FieldLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        if is_identity_element(element) or element.is_propagation:
            return True
        if element.interface_branch in ("t", "r"):
            return getattr(element, "surface", None) is not None
        return isinstance(element, (FieldMask, JonesMask))

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        # 1. Collapse flat multilayer stacks (Coating / Slab) via Redheffer S-matrices
        nodes = collapse_flat_stacks(segment.nodes)
        # 2. Fuse adjacent unprobed masks
        nodes = fuse_masks(nodes)
        # 3. Fuse unprobed Space + curved Interface/Mirror -> WeightedInterfaceNode
        fused_curved: list[IRNode] = []
        i = 0
        while i < len(nodes):
            cur = nodes[i]
            if (
                i + 1 < len(nodes)
                and isinstance(cur, AtomicNode)
                and cur.element.is_propagation
                and not cur.record_after
                and isinstance(nodes[i + 1], AtomicNode)
                and nodes[i + 1].element.interface_branch in ("t", "r")
                and getattr(nodes[i + 1].element, "surface", None) is not None
                and not nodes[i + 1].element.surface.is_planar  # type: ignore[attr-defined]
                and not nodes[i + 1].record_before
                and _same_frame(cur.frame_out, nodes[i + 1].frame_in)
            ):
                nxt = nodes[i + 1]
                branch: Literal["t", "r"] = nxt.element.interface_branch  # type: ignore[assignment]
                fused_curved.append(
                    WeightedInterfaceNode(
                        propagate_node=cur,
                        interface_node=nxt,
                        branch=branch,
                        label=f"weighted_{nxt.label or branch}",
                    )
                )
                i += 2
                continue
            fused_curved.append(cur)
            i += 1

        out: list[IRNode] = [EnterNode(source_family=segment.source_family, target_family=self, label="field_enter")]
        domain: Literal["space", "spectrum"] = "space"
        layout_converted = False

        def ensure(target: Literal["space", "spectrum"]) -> None:
            nonlocal domain
            if domain != target:
                out.append(DomainSwitchNode(target=target, label=f"to_{target}"))
                domain = target

        def maybe_break_radial(sym: Symmetry) -> None:
            nonlocal layout_converted
            if not layout_converted and Symmetry.ROTATIONAL not in sym:
                out.append(LayoutConvertNode(target="cartesian"))
                layout_converted = True

        for node in fused_curved:
            if isinstance(node, FlatStackNode):
                ensure("spectrum")
                out.append(node)
                continue

            if isinstance(node, WeightedInterfaceNode):
                maybe_break_radial(Symmetry.NONE)
                ensure("spectrum")
                out.append(node)
                domain = "space"
                continue

            if isinstance(node, CompositeMaskNode):
                maybe_break_radial(node.symmetries)
                if Symmetry.UNIFORM not in node.symmetries:
                    ensure("space")
                out.append(node)
                if not node.band_limited:
                    ensure("spectrum")
                    out.append(ProjectSpectrumNode())
                continue

            if not isinstance(node, AtomicNode):
                out.append(node)
                continue

            el = node.element
            if is_identity_element(el):
                out.append(node)
                if not _same_frame(node.frame_in, node.frame_out):
                    domain = "space"
            elif el.is_propagation:
                ensure("spectrum")
                out.append(node)
            elif el.interface_branch in ("t", "r"):
                if not el.surface.is_planar:  # type: ignore[attr-defined]
                    maybe_break_radial(Symmetry.NONE)
                    ensure("spectrum")
                    out.append(node)
                    domain = "space"
                else:
                    ensure("spectrum")
                    out.append(node)
            elif isinstance(el, (FieldMask, JonesMask)):
                maybe_break_radial(el.symmetries)
                is_uniform = Symmetry.UNIFORM in el.symmetries
                if not is_uniform:
                    ensure("space")
                out.append(node)
                band_limited = bool(getattr(el, "band_limited", False))
                if not band_limited:
                    ensure("spectrum")
                    out.append(ProjectSpectrumNode())
            else:
                out.append(node)

        return IRSegment(
            family=self,
            nodes=tuple(out),
            source_family=segment.source_family,
        )

    def lower(self, node: IRNode, slots: Any, ctx: Any) -> CompiledStage:
        if isinstance(node, LayoutConvertNode):
            def layout_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                if state.layout == "cartesian":
                    return state, Diagnostics(method="field.layout_noop", valid=True)
                return state.to_cartesian(), Diagnostics(method="field.to_cartesian", valid=True)

            return CompiledStage(execute=layout_exec, label=node.label)

        if isinstance(node, FlatStackNode):
            def flat_stack_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                if state.layout == "radial":
                    state = state.to_cartesian()
                n_in = values[slots["n_in"]]
                n_out = values[slots["n_out"]]
                n_layers = tuple(values[ns] for ns, _ in slots["layers"])
                d_layers = tuple(values[ds] for _, ds in slots["layers"])
                out_state, diag = _apply_flat_stack(state, n_in, n_out, n_layers, d_layers)
                f_out = node.frame_out.with_values(slots["frame_out"], values)
                return replace(out_state, frame=f_out), diag

            return CompiledStage(execute=flat_stack_exec, label=node.label)

        if isinstance(node, WeightedInterfaceNode):
            prop_el = node.propagate_node.element
            iface_el = node.interface_node.element
            branch = node.branch

            def weighted_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                if state.layout == "radial":
                    state = state.to_cartesian()
                p_slots = slots["prop"]
                i_slots = slots["iface"]
                prop_num = prop_el.with_values(p_slots["element"], values)
                d = prop_num.element_length
                n_in = values[p_slots["n_out"]]
                spec_state = _ensure_domain(state, "spectrum")
                ny, nx = spec_state.psi.shape[-2], spec_state.psi.shape[-1]
                Lx = float(nx) * spec_state.dx
                Ly = float(ny) * spec_state.dy
                kx, ky = spatial_freq_grid(nx, ny, spec_state.dx, spec_state.dy)
                k = 2.0 * np.pi * n_in / spec_state.wavelength
                use_asm = False
                if spec_state.nu_max is not None:
                    try:
                        bx = asm_padding_bound(Lx, Lx, d, spec_state.nu_max, k)
                        by = asm_padding_bound(Ly, Ly, d, spec_state.nu_max, k)
                        use_asm = bool(Lx >= float(bx) and Ly >= float(by))
                    except (*tracing_errors(), TypeError, ValueError):
                        use_asm = False
                if use_asm:
                    psi_p, new_carrier = propagate_asm(
                        spec_state.psi,
                        kx,
                        ky,
                        k,
                        d,
                        nu_max=spec_state.nu_max,
                        carrier=spec_state.carrier,
                    )
                else:
                    psi_p, new_carrier = propagate_bl_asm(
                        spec_state.psi,
                        kx,
                        ky,
                        k,
                        d,
                        Lx,
                        Ly,
                        carrier=spec_state.carrier,
                        nu_max=spec_state.nu_max,
                    )
                spec_state = replace(spec_state, psi=psi_p, n=n_in, carrier=new_carrier, domain="spectrum")
                iface_num = iface_el.with_values(i_slots["element"], values)
                surface_num = iface_num.surface  # type: ignore[attr-defined]
                n_out = values[i_slots["n_out"]]
                refl = iface_num.reflectivity if branch == "r" else 1.0  # type: ignore[attr-defined]
                return _apply_curved_interface(spec_state, surface_num, n_in, n_out, branch, refl)

            return CompiledStage(
                execute=weighted_exec,
                probe_index=node.interface_node.probe_index,
                record_before=node.propagate_node.record_before,
                record_after=node.interface_node.record_after,
                label=node.label,
            )

        if isinstance(node, EnterNode):
            cached_width: list[tuple[float, float] | None] = [None]

            def enter_exec(state: OpticalState, values: tuple[Any, ...]):
                if isinstance(state, Field):
                    return state, Diagnostics(method="field.enter", valid=True)
                try:
                    hint = state.grid_hint()  # type: ignore[attr-defined]
                    cached_width[0] = (
                        hint.x_bounds[1] - hint.x_bounds[0],
                        hint.y_bounds[1] - hint.y_bounds[0],
                    )
                    field_state = Field.from_states(state)
                except tracing_errors():
                    if cached_width[0] is None:
                        raise
                    field_state = Field.from_states(state, width=cached_width[0])
                return field_state, Diagnostics(method="field.handoff", valid=True)

            return CompiledStage(execute=enter_exec, label=node.label)

        if isinstance(node, DomainSwitchNode):
            target = node.target

            def switch_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                if state.domain == target:
                    return state, Diagnostics(method="field.domain_noop", valid=True)
                return _ensure_domain(state, target), Diagnostics(
                    method=f"field.to_{target}",
                    valid=True,
                )

            return CompiledStage(execute=switch_exec, label=node.label)

        if isinstance(node, ProjectSpectrumNode):
            def project_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                spec_state = _ensure_domain(state, "spectrum")
                ny, nx = spec_state.psi.shape[-2], spec_state.psi.shape[-1]
                kx, ky = spatial_freq_grid(nx, ny, spec_state.dx, spec_state.dy)
                nu_max = spec_state.nu_max if spec_state.nu_max is not None else spec_state.k
                proj, eta_loss = project_spectrum(spec_state.psi, kx, ky, nu_max)
                return (
                    replace(spec_state, psi=proj, domain="spectrum"),
                    Diagnostics(
                        method="field.project_spectrum",
                        valid=True,
                        metrics={"eta_loss": eta_loss},
                    ),
                )

            return CompiledStage(execute=project_exec, label=node.label)

        if isinstance(node, CompositeMaskNode):
            elements = node.elements
            is_all_uniform = Symmetry.UNIFORM in node.symmetries

            def comp_mask_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                if state.layout == "radial":
                    cur = state
                    r_xp = cur.x
                    z_xp = xp.zeros_like(r_xp)
                    for el, el_slots in zip(elements, slots["elements"], strict=True):
                        el_num = el.with_values(el_slots, values)
                        if isinstance(el, JonesMask) and Symmetry.UNIFORM in el.symmetries:
                            J = el_num.jones(0.0, 0.0, cur.wavelength)
                            cur = _apply_uniform_jones(cur, J)
                        elif isinstance(el, FieldMask):
                            m = el_num.mask(r_xp, z_xp, cur.wavelength)
                            m_arr = _as_array(m)
                            if m_arr.ndim == 2 and m_arr.shape == (2, 2):
                                cur = _apply_uniform_jones(cur, m_arr)
                            else:
                                cur = replace(cur, psi=cur.psi * m_arr)
                    return cur, Diagnostics(method="field.radial_composite_mask", valid=True)
                cur = state if is_all_uniform else _ensure_domain(state, "space")
                X, Y = (0.0, 0.0) if is_all_uniform else xp.meshgrid(cur.x, cur.y, indexing="xy")
                for el, el_slots in zip(elements, slots["elements"], strict=True):
                    el_num = el.with_values(el_slots, values)
                    if isinstance(el, JonesMask) and Symmetry.UNIFORM in el.symmetries:
                        J = el_num.jones(0.0, 0.0, cur.wavelength)
                        cur = _apply_uniform_jones(cur, J)
                    elif isinstance(el, JonesMask):
                        J = el_num.jones(X, Y, cur.wavelength)
                        cur = _apply_mask_value(cur, J)
                    elif isinstance(el, FieldMask):
                        m = el_num.mask(X, Y, cur.wavelength)
                        cur = _apply_mask_value(cur, m)
                return cur, Diagnostics(method="field.composite_mask", valid=True)

            return CompiledStage(execute=comp_mask_exec, label=node.label)

        assert isinstance(node, AtomicNode)
        el = node.element
        el_slots = slots["element"]
        n_in_slot = slots["n_in"]
        n_out_slot = slots["n_out"]
        frame_in_template = node.frame_in
        frame_out_template = node.frame_out
        frame_in_slots = slots.get("frame_in")
        frame_out_slots = slots.get("frame_out")

        if is_identity_element(el):
            def id_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                if frame_in_template is not None and frame_in_slots is not None:
                    f_target = frame_in_template.with_values(frame_in_slots, values)
                    rel = f_target.relative_to(state.frame)
                    try:
                        tilted = float(np.max(np.abs(np.asarray(rel.R) - np.eye(3)))) > 1e-12
                    except (TypeError, ValueError, *tracing_errors()):
                        tilted = True
                    if tilted:
                        if state.layout == "radial":
                            state = state.to_cartesian()
                        spec_state = _ensure_domain(state, "spectrum")
                        ny, nx = spec_state.psi.shape[-2], spec_state.psi.shape[-1]
                        kx, ky = spatial_freq_grid(nx, ny, spec_state.dx, spec_state.dy)
                        is_pol = spec_state.pol_mode != "scalar"
                        psi_in = (
                            _expand_to_vector(spec_state.psi, spec_state.pol_mode, spec_state.jones_vec)
                            if is_pol
                            else spec_state.psi
                        )
                        psi_out, new_carrier = propagate_tilted_plane(
                            psi_in,
                            kx,
                            ky,
                            spec_state.k,
                            rel.r,
                            rel.R,
                            spec_state.x,
                            spec_state.y,
                            spec_state.dx,
                            spec_state.dy,
                            carrier=spec_state.carrier,
                            polarized=is_pol,
                        )
                        return (
                            replace(
                                spec_state,
                                psi=psi_out,
                                domain="space",
                                carrier=new_carrier,
                                frame=f_target,
                                pol_mode="vector" if is_pol else "scalar",
                                jones_vec=None,
                            ),
                            Diagnostics(method="field.tilted_plane", valid=True),
                        )
                return state, Diagnostics(method="field.identity", valid=True)

            return CompiledStage(execute=id_exec, label=node.label)

        if el.is_propagation:
            def prop_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                el_num = el.with_values(el_slots, values)
                d = el_num.element_length
                n_out = values[n_out_slot]
                if state.layout == "radial" and state.radial_data is not None:
                    k = 2.0 * np.pi * n_out / state.wavelength
                    psi_out, new_carrier = propagate_radial_qdht(
                        state.psi,
                        state.radial_data["order"],
                        state.radial_data["r_max"],
                        state.radial_data["n"],
                        k,
                        d,
                        carrier=state.carrier,
                    )
                    f_out = (
                        frame_out_template.with_values(frame_out_slots, values)
                        if frame_out_template is not None and frame_out_slots is not None
                        else state.frame
                    )
                    return (
                        replace(state, psi=psi_out, n=n_out, carrier=new_carrier, frame=f_out),
                        Diagnostics(method="field.radial_qdht", valid=True),
                    )
                spec_state = _ensure_domain(state, "spectrum")
                ny, nx = spec_state.psi.shape[-2], spec_state.psi.shape[-1]
                Lx = float(nx) * spec_state.dx
                Ly = float(ny) * spec_state.dy
                kx, ky = spatial_freq_grid(nx, ny, spec_state.dx, spec_state.dy)
                k = 2.0 * np.pi * n_out / spec_state.wavelength
                f_out = (
                    frame_out_template.with_values(frame_out_slots, values)
                    if frame_out_template is not None and frame_out_slots is not None
                    else spec_state.frame
                )

                use_asm = False
                if spec_state.nu_max is not None:
                    try:
                        bx = asm_padding_bound(Lx, Lx, d, spec_state.nu_max, k)
                        by = asm_padding_bound(Ly, Ly, d, spec_state.nu_max, k)
                        use_asm = bool(Lx >= float(bx) and Ly >= float(by))
                    except (*tracing_errors(), TypeError, ValueError):
                        use_asm = False

                if use_asm:
                    psi_out, new_carrier = propagate_asm(
                        spec_state.psi,
                        kx,
                        ky,
                        k,
                        d,
                        nu_max=spec_state.nu_max,
                        carrier=spec_state.carrier,
                    )
                    method = "field.asm"
                else:
                    psi_out, new_carrier = propagate_bl_asm(
                        spec_state.psi,
                        kx,
                        ky,
                        k,
                        d,
                        Lx,
                        Ly,
                        carrier=spec_state.carrier,
                        nu_max=spec_state.nu_max,
                    )
                    method = "field.bl_asm"

                return (
                    replace(
                        spec_state,
                        psi=psi_out,
                        n=n_out,
                        carrier=new_carrier,
                        domain="spectrum",
                        frame=f_out,
                    ),
                    Diagnostics(method=method, valid=True),
                )

            return CompiledStage(execute=prop_exec, label=node.label)

        if el.interface_branch == "t":
            def refract_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                n1 = values[n_in_slot]
                n2 = values[n_out_slot]
                f_out = (
                    frame_out_template.with_values(frame_out_slots, values)
                    if frame_out_template is not None and frame_out_slots is not None
                    else state.frame
                )
                if not el.surface.is_planar:  # type: ignore[attr-defined]
                    if state.layout == "radial":
                        state = state.to_cartesian()
                    el_num = el.with_values(el_slots, values)
                    out_state, diag = _apply_curved_interface(state, el_num.surface, n1, n2, "t")  # type: ignore[attr-defined]
                    return replace(out_state, frame=f_out), diag
                spec_state = _ensure_domain(state, "spectrum")
                out_state, diag = _apply_flat_refract(spec_state, n1, n2)
                return replace(out_state, frame=f_out), diag

            return CompiledStage(execute=refract_exec, label=node.label)

        if el.interface_branch == "r":
            def reflect_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                el_num = el.with_values(el_slots, values)
                r = el_num.reflectivity  # type: ignore[attr-defined]
                f_out = (
                    frame_out_template.with_values(frame_out_slots, values)
                    if frame_out_template is not None and frame_out_slots is not None
                    else state.frame
                )
                if not el.surface.is_planar:  # type: ignore[attr-defined]
                    if state.layout == "radial":
                        state = state.to_cartesian()
                    n1 = values[n_in_slot]
                    out_state, diag = _apply_curved_interface(state, el_num.surface, n1, n1, "r", r)  # type: ignore[attr-defined]
                    return replace(out_state, frame=f_out), diag
                spec_state = _ensure_domain(state, "spectrum")
                r_pos = r > 0.0
                sqrt_r = xp.where(r_pos, xp.sqrt(xp.where(r_pos, r, 1.0)), 0.0)
                return (
                    replace(spec_state, psi=-spec_state.psi * sqrt_r, domain="spectrum", frame=f_out),
                    Diagnostics(method="field.flat_reflect", valid=True),
                )

            return CompiledStage(execute=reflect_exec, label=node.label)

        if isinstance(el, JonesMask) and Symmetry.UNIFORM in el.symmetries:
            def jones_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                el_num = el.with_values(el_slots, values)
                J = el_num.jones(0.0, 0.0, state.wavelength)
                return _apply_uniform_jones(state, J), Diagnostics(method="field.jones", valid=True)

            return CompiledStage(execute=jones_exec, label=node.label)

        if isinstance(el, FieldMask):
            is_uniform = Symmetry.UNIFORM in el.symmetries

            def mask_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                el_num = el.with_values(el_slots, values)
                if state.layout == "radial":
                    m = el_num.mask(state.x, xp.zeros_like(state.x), state.wavelength)
                    m_arr = _as_array(m)
                    if m_arr.ndim == 2 and m_arr.shape == (2, 2):
                        return _apply_uniform_jones(state, m_arr), Diagnostics(method="field.radial_jones", valid=True)
                    return replace(state, psi=state.psi * m_arr), Diagnostics(method="field.radial_mask", valid=True)
                if is_uniform:
                    m = el_num.mask(0.0, 0.0, state.wavelength)
                    return _apply_mask_value(state, m), Diagnostics(method="field.mask", valid=True)
                state = _ensure_domain(state, "space")
                X, Y = xp.meshgrid(state.x, state.y, indexing="xy")
                m = el_num.mask(X, Y, state.wavelength)
                return _apply_mask_value(state, m), Diagnostics(method="field.mask", valid=True)

            return CompiledStage(execute=mask_exec, label=node.label)

        if isinstance(el, JonesMask):
            def jones_spatial_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, Field)
                state = _ensure_domain(state, "space")
                X, Y = xp.meshgrid(state.x, state.y, indexing="xy")
                el_num = el.with_values(el_slots, values)
                J = el_num.jones(X, Y, state.wavelength)
                return _apply_mask_value(state, J), Diagnostics(method="field.jones_spatial", valid=True)

            return CompiledStage(execute=jones_spatial_exec, label=node.label)

        raise NotImplementedError(f"Unsupported element {type(el).__name__} in FieldFamily.")


field_family = FieldFamily()
FIELD_FAMILY = field_family
Field.native_family = field_family
