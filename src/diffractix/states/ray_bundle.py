"""3D geometric ``RayBundle`` state and exact differentiable ``RayFamily``."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any, ClassVar, Self

import numpy as np

from diffractix.backend import tracing_errors, xp
from diffractix.compiler.fuse import collapse_flat_stacks
from diffractix.compiler.ir import AtomicNode, EnterNode, FlatStackNode, IRNode, IRSegment
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import (
    FieldMask,
    JonesMask,
    PhaseGradient,
    is_identity_element,
)
from diffractix.geometry import Asphere, Conic, Frame, PlaneSurface, Sphere, Surface, ZernikeSurface
from diffractix.graph import InputNode, Node, Symbol
from diffractix.kernels.abcd import diffraction_order_step
from diffractix.kernels.fresnel import (
    _outgoing_sqrt,
    _safe_denom,
    bare_fresnel_cartesian,
    coated_stack_fresnel_with_diag,
)
from diffractix.kernels.rays import (
    diffraction_order_deflect,
    intersect_asphere,
    intersect_conic,
    intersect_implicit_surface,
    intersect_plane,
    ray_mask_deflect,
    snell_vector,
)
from diffractix.kernels.zernike import zernike_fit
from diffractix.simulation.info import CompiledStage
from diffractix.states.family import Family
from diffractix.states.gaussian import _beam_frame
from diffractix.states.protocols import Diagnostics, RayLike, RayState
from diffractix.states.state import OpticalState
from diffractix.system.symbols import WAVELENGTH


def _as_array(value: Any) -> Any:
    return value if hasattr(value, "shape") else xp.asarray(value)


def _dot(a: Any, b: Any, *, keepdims: bool = False) -> Any:
    return xp.sum(a * b, axis=-1, keepdims=keepdims)


def _safe_sqrt(value: Any) -> Any:
    positive = value > 0.0
    return xp.where(positive, xp.sqrt(xp.where(positive, value, 1.0)), 0.0)


def _normalize_directions(d: Any) -> Any:
    d_arr = _as_array(d)
    norm_sq = _dot(d_arr, d_arr, keepdims=True)
    return d_arr / xp.sqrt(xp.where(norm_sq > 0.0, norm_sq, 1.0))


def _make_numeric_ray_bundle(
    *,
    X: Any,
    d: Any,
    opl: Any,
    power: Any,
    wavelength: Any | None,
    jones: Any | None,
    valid: Any,
    n: Any,
    frame: Frame,
    label: str | None = None,
) -> RayBundle:
    num_cls = RayBundle.numerical_type()
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "X", X)
    object.__setattr__(inst, "d", d)
    object.__setattr__(inst, "opl", opl)
    object.__setattr__(inst, "power", power)
    object.__setattr__(inst, "wavelength", wavelength)
    object.__setattr__(inst, "jones", jones)
    object.__setattr__(inst, "valid", valid)
    object.__setattr__(inst, "n", n)
    object.__setattr__(inst, "frame", frame)
    return inst


def _expand_jones(jones: Any | None, n_rays: int) -> Any | None:
    if jones is None:
        return None
    j_arr = _as_array(jones)
    if j_arr.ndim == 1 and j_arr.shape == (2,):
        return xp.broadcast_to(j_arr[None, :], (n_rays, 2))
    return j_arr


def _jones_to_e3(d: Any, jones: Any) -> Any:
    """Reconstruct transverse 3D electric vector ``E`` perpendicular to unit ray ``d``."""
    jx = 1.0 * jones[..., 0] + 0.0j
    jy = 1.0 * jones[..., 1] + 0.0j
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    dz_safe = _safe_denom(dz)
    ez = -(dx * jx + dy * jy) / dz_safe
    return xp.stack([jx, jy, ez], axis=-1)


def _normalize_jones_vec(e_trans: Any) -> Any:
    mag_sq = xp.real(e_trans[..., 0] * xp.conj(e_trans[..., 0]) + e_trans[..., 1] * xp.conj(e_trans[..., 1]))
    nz = mag_sq > 1e-30
    mag = xp.sqrt(xp.where(nz, mag_sq, 1.0))
    mask = xp.where(nz, 1.0, 0.0)
    return (mask[..., None] * e_trans) / mag[..., None]


def _transform_to_frame(
    X: Any,
    d: Any,
    jones: Any | None,
    frame_src: Frame,
    frame_dst: Frame,
) -> tuple[Any, Any, Any | None]:
    """Express ray positions, unit directions, and optional transverse Jones in ``frame_dst``."""
    rel = frame_dst.relative_to(frame_src)
    r = rel.r
    R = rel.R
    X_dst = xp.dot(X - r[None, :], R)
    d_dst = _normalize_directions(xp.dot(d, R))
    if jones is None:
        return X_dst, d_dst, None
    e_src = _jones_to_e3(d, jones)
    e_dst = xp.dot(e_src, R)
    return X_dst, d_dst, _normalize_jones_vec(e_dst[..., :2])


def _is_traced(value: Any) -> bool:
    try:
        np.asarray(value)
        return False
    except (*tracing_errors(), TypeError, ValueError):
        return True


def _intersect_surface(surface: Surface, X: Any, d: Any) -> tuple[Any, Any, Any]:
    """Intersect ray(s) with ``surface``, using closed forms and implicit AD where needed."""
    if isinstance(surface, PlaneSurface):
        return intersect_plane(
            X, d, xp.array([0.0, 0.0, 0.0]), xp.array([0.0, 0.0, 1.0]), allow_backward=True
        )
    if isinstance(surface, Conic):
        return intersect_conic(X, d, surface.c, surface.kappa, allow_backward=True)
    if isinstance(surface, Sphere):
        return intersect_conic(X, d, 1.0 / surface.R, 0.0, allow_backward=True)
    if isinstance(surface, Asphere):
        return intersect_asphere(
            X, d, surface.c, surface.kappa, surface.coeffs, allow_backward=True
        )
    if isinstance(surface, ZernikeSurface):
        hit = surface.intersect(X, d, allow_backward=True)
        X_arr = _as_array(X)
        d_arr = _as_array(d)
        return hit.t, X_arr + hit.t[..., None] * d_arr, hit.valid
    hit = surface.intersect(X, d)
    return intersect_implicit_surface(
        X, d, hit.t, surface.height, surface.normal, allow_backward=True
    )


# ---------------------------------------------------------------------------
# RayBundle state
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class RayBundle(OpticalState):
    """Batch of 3D geometric rays traced together through an optical system."""

    X: Any
    d: Any
    opl: Any = None
    power: Any = None
    wavelength: Node | None = None
    jones: Any | None = None
    valid: Any = None

    native_family: ClassVar[Family]

    def __post_init__(self):
        super().__post_init__()
        is_num = bool(getattr(type(self), "_is_numerical", False))
        if not is_num and isinstance(self.wavelength, InputNode) and self.wavelength.node is not None:
            self.require(self.wavelength > 0)

        X_arr = _as_array(self.X)
        d_arr = _normalize_directions(_as_array(self.d))
        if X_arr.ndim != 2 or X_arr.shape[1] != 3:
            raise ValueError(f"X must have shape (N, 3), got {X_arr.shape}.")
        if d_arr.shape != X_arr.shape:
            raise ValueError(f"d must match X shape {X_arr.shape}, got {d_arr.shape}.")
        n_rays = int(X_arr.shape[0])

        opl_arr = xp.zeros(n_rays, dtype=xp.float64) if self.opl is None else _as_array(self.opl)
        pow_arr = xp.ones(n_rays, dtype=xp.float64) if self.power is None else _as_array(self.power)
        val_arr = xp.ones(n_rays, dtype=bool) if self.valid is None else _as_array(self.valid)
        j_arr = None if self.jones is None else _expand_jones(self.jones, n_rays)

        object.__setattr__(self, "X", X_arr)
        object.__setattr__(self, "d", d_arr)
        object.__setattr__(self, "opl", opl_arr)
        object.__setattr__(self, "power", pow_arr)
        object.__setattr__(self, "valid", val_arr)
        object.__setattr__(self, "jones", j_arr)

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> RayBundle:
        """Scale ray powers by ``|coeff|^2`` and optionally update ``frame``."""
        power_scale = xp.real(coeff * xp.conj(coeff))
        return replace(self, power=self.power * power_scale, frame=self.frame if frame_out is None else frame_out)

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @staticmethod
    def _check_count(count: int) -> int:
        if isinstance(count, bool) or not isinstance(count, Integral):
            raise TypeError(f"count must be an integer, got {count!r}.")
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}.")
        return int(count)

    @classmethod
    def parallel(
        cls,
        radius: float,
        count: int,
        *,
        y: float = 0.0,
        n: Any = None,
        wavelength: Any = None,
        jones: Any | None = None,
        power: float = 1.0,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> RayBundle:
        """Create a 1D fan of ``count`` collimated rays along ``x`` in ``[-radius, radius]``."""
        cnt = cls._check_count(count)
        xs = np.linspace(-radius, radius, cnt, dtype=np.float64) if cnt > 1 else np.zeros(1, dtype=np.float64)
        ys = np.full(cnt, float(y), dtype=np.float64)
        zs = np.zeros(cnt, dtype=np.float64)
        X = xp.asarray(np.stack([xs, ys, zs], axis=-1), dtype=xp.float64)
        d = xp.asarray(np.tile([0.0, 0.0, 1.0], (cnt, 1)), dtype=xp.float64)
        kwargs: dict[str, Any] = {
            "X": X,
            "d": d,
            "opl": xp.zeros(cnt, dtype=xp.float64),
            "power": xp.full(cnt, float(power), dtype=xp.float64),
            "wavelength": wavelength,
            "jones": jones,
            "label": label,
            "n": Symbol("ambient_n") if n is None else n,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    @classmethod
    def grid(
        cls,
        width: float,
        count: int | tuple[int, int],
        *,
        height: float | None = None,
        n: Any = None,
        wavelength: Any = None,
        jones: Any | None = None,
        power: float = 1.0,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> RayBundle:
        """Create a 2D collimated rectangular grid of rays in ``[-width/2, width/2] x [-height/2, height/2]``."""
        if isinstance(count, tuple):
            if len(count) != 2:
                raise ValueError(f"count must be an int or (nx, ny) tuple, got {count!r}.")
            nx = cls._check_count(count[0])
            ny = cls._check_count(count[1])
        else:
            nx = ny = cls._check_count(count)
        h = width if height is None else height
        xs = np.linspace(-0.5 * width, 0.5 * width, nx, dtype=np.float64) if nx > 1 else np.zeros(1, dtype=np.float64)
        ys = np.linspace(-0.5 * h, 0.5 * h, ny, dtype=np.float64) if ny > 1 else np.zeros(1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        xf = gx.reshape(-1)
        yf = gy.reshape(-1)
        zf = np.zeros_like(xf)
        n_rays = xf.size
        X = xp.asarray(np.stack([xf, yf, zf], axis=-1), dtype=xp.float64)
        d = xp.asarray(np.tile([0.0, 0.0, 1.0], (n_rays, 1)), dtype=xp.float64)
        kwargs: dict[str, Any] = {
            "X": X,
            "d": d,
            "opl": xp.zeros(n_rays, dtype=xp.float64),
            "power": xp.full(n_rays, float(power), dtype=xp.float64),
            "wavelength": wavelength,
            "jones": jones,
            "label": label,
            "n": Symbol("ambient_n") if n is None else n,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    @classmethod
    def converging(
        cls,
        radius: float,
        focus: float,
        count: int,
        *,
        n: Any = None,
        wavelength: Any = None,
        jones: Any | None = None,
        power: float = 1.0,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> RayBundle:
        """Create a 1D fan of rays spanning ``[-radius, radius]`` aimed at ``(0, 0, focus)``."""
        cnt = cls._check_count(count)
        if focus == 0:
            raise ValueError("focus must be nonzero.")
        xs = np.linspace(-radius, radius, cnt, dtype=np.float64) if cnt > 1 else np.zeros(1, dtype=np.float64)
        ys = np.zeros(cnt, dtype=np.float64)
        zs = np.zeros(cnt, dtype=np.float64)
        X = xp.asarray(np.stack([xs, ys, zs], axis=-1), dtype=xp.float64)
        dirs = np.stack([-xs / float(focus), ys, np.ones(cnt, dtype=np.float64)], axis=-1)
        dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
        d = xp.asarray(dirs, dtype=xp.float64)
        kwargs: dict[str, Any] = {
            "X": X,
            "d": d,
            "opl": xp.zeros(cnt, dtype=xp.float64),
            "power": xp.full(cnt, float(power), dtype=xp.float64),
            "wavelength": wavelength,
            "jones": jones,
            "label": label,
            "n": Symbol("ambient_n") if n is None else n,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    # ------------------------------------------------------------------
    # Compilation & numeric conversion
    # ------------------------------------------------------------------

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Build a numeric ``RayBundle`` preserving array payloads directly."""
        frame = self.frame.with_values(slots["frame"], values)
        ps = slots["params"]
        wl_slot = ps["wavelength"]
        return _make_numeric_ray_bundle(
            X=self.X,
            d=self.d,
            opl=self.opl,
            power=self.power,
            wavelength=None if wl_slot is None else values[wl_slot],
            jones=self.jones,
            valid=self.valid,
            n=values[ps["n"]],
            frame=frame,
            label=self.label,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        bindings = {} if bindings is None else bindings
        """Return a numeric copy evaluating ``n``, ``wavelength``, and ``frame``."""
        if getattr(type(self), "_is_numerical", False):
            return self
        wl = None if self.wavelength.node is None else self.wavelength.evaluate(bindings=bindings)
        return _make_numeric_ray_bundle(
            X=self.X,
            d=self.d,
            opl=self.opl,
            power=self.power,
            wavelength=wl,
            jones=self.jones,
            valid=self.valid,
            n=self.n.evaluate(bindings=bindings),
            frame=self.frame.numeric(bindings=bindings),
            label=self.label,
        )

    # ------------------------------------------------------------------
    # State protocol & observables
    # ------------------------------------------------------------------

    def ray_state(self) -> RayState:
        """Return the frozen ``RayState`` carrier struct."""
        return RayState(
            X=self.X,
            d=self.d,
            opl=self.opl,
            power=self.power,
            jones=self.jones,
        )

    @property
    def bindings(self) -> dict[Any, Any]:
        """Expose ``WAVELENGTH`` binding when ``wavelength`` is set."""
        wl = self.wavelength.node if isinstance(self.wavelength, InputNode) else self.wavelength
        if wl is None:
            return {}
        return {WAVELENGTH.key: self.wavelength}

    @property
    def size(self) -> int:
        """Number of rays in this bundle."""
        return int(self.X.shape[0])

    @property
    def total_power(self) -> Any:
        """Total power of valid rays."""
        w = xp.where(self.valid, self.power, 0.0)
        return xp.sum(w)

    @property
    def centroid(self) -> Any:
        """Power-weighted 3D centroid ``[x_bar, y_bar, z_bar]`` of valid rays."""
        w = xp.where(self.valid, self.power, 0.0)
        total = xp.sum(w)
        safe_total = xp.where(total > 0.0, total, 1.0)
        return xp.sum(w[:, None] * self.X, axis=0) / safe_total

    @property
    def spot_radius(self) -> Any:
        """Power-weighted transverse RMS spot radius around :attr:`centroid`."""
        w = xp.where(self.valid, self.power, 0.0)
        total = xp.sum(w)
        safe_total = xp.where(total > 0.0, total, 1.0)
        c = xp.sum(w[:, None] * self.X, axis=0) / safe_total
        dx = self.X[:, 0] - c[0]
        dy = self.X[:, 1] - c[1]
        var = xp.sum(w * (dx * dx + dy * dy)) / safe_total
        return _safe_sqrt(var)

    def zernike(self, radius: float, *, max_order: int = 4) -> tuple[Any, tuple[tuple[int, int], ...]]:
        """Fit Zernike OPD coefficients [m] to ``self.opl`` over valid rays inside ``radius``."""
        return zernike_fit(
            self.opl,
            self.X[:, 0],
            self.X[:, 1],
            radius,
            max_order=max_order,
            mask=self.valid,
        )


# ---------------------------------------------------------------------------
# RayFamily
# ---------------------------------------------------------------------------


def _unpack_ray_state(state: OpticalState) -> tuple[Any, Any, Any, Any, Any | None, Any, bool, Any, Any, Frame, str | None]:
    """Extract batched ``(X, d, opl, power, jones, valid, is_single, n, wl, frame, label)``."""
    rs = state.ray_state()  # type: ignore[attr-defined]
    is_single = rs.X.shape[0] == 1 and not isinstance(state, RayBundle)
    valid = getattr(state, "valid", None)
    if valid is None:
        valid = xp.ones(int(rs.X.shape[0]), dtype=bool)
    elif xp.ndim(valid) == 0:
        valid = xp.broadcast_to(_as_array(valid), (int(rs.X.shape[0]),))
    n_rays = int(rs.X.shape[0])
    jones = None if rs.jones is None else _expand_jones(rs.jones, n_rays)
    return (
        rs.X,
        _normalize_directions(rs.d),
        rs.opl,
        rs.power,
        jones,
        valid,
        is_single,
        state.n,
        getattr(state, "wavelength", None),
        state.frame,
        state.label,
    )


def _pack_ray_state(
    *,
    X: Any,
    d: Any,
    opl: Any,
    power: Any,
    jones: Any | None,
    valid: Any,
    is_single: bool,
    n: Any,
    wavelength: Any | None,
    frame: Frame,
    label: str | None,
) -> OpticalState:
    if is_single:
        from diffractix.states.ray import _make_numeric_ray

        return _make_numeric_ray(
            x=X[0, 0],
            y=X[0, 1],
            z=X[0, 2],
            dx=d[0, 0],
            dy=d[0, 1],
            dz=d[0, 2],
            opl=opl[0],
            power=power[0],
            wavelength=wavelength,
            jones=None if jones is None else jones[0],
            valid=valid[0],
            n=n,
            frame=frame,
            label=label,
        )
    return _make_numeric_ray_bundle(
        X=X,
        d=d,
        opl=opl,
        power=power,
        wavelength=wavelength,
        jones=jones,
        valid=valid,
        n=n,
        frame=frame,
        label=label,
    )


class RayFamily(Family):
    """Differentiable 3D geometric ray-tracing family."""

    name = "ray"
    produces: ClassVar[type[OpticalState]] = RayBundle
    fallback: Family | None = None

    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        return issubclass(state_cls, RayLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        if is_identity_element(element) or element.is_propagation:
            return True
        if element.interface_branch in ("t", "r"):
            return getattr(element, "surface", None) is not None
        if element.diffraction_order_params is not None:
            return True
        return isinstance(element, (PhaseGradient, FieldMask, JonesMask))

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        """Collapse flat multilayer stacks via Redheffer S-matrix and prepend ``EnterNode``."""
        collapsed = collapse_flat_stacks(segment.nodes)
        nodes: list[IRNode] = []
        if not collapsed or not isinstance(collapsed[0], EnterNode):
            nodes.append(
                EnterNode(
                    source_family=segment.source_family,
                    target_family=self,
                    label="enter_ray",
                )
            )
        nodes.extend(collapsed)
        return replace(segment, nodes=tuple(nodes))

    def lower(self, node: IRNode, slots: Any, ctx: Any) -> CompiledStage:
        if isinstance(node, EnterNode):
            def enter_exec(state: OpticalState, values: tuple[Any, ...]):
                if isinstance(state, RayBundle):
                    return state, Diagnostics(method="ray.enter", valid=True)
                X, d, opl, power, jones, valid, is_single, n_val, wl, frame, label = _unpack_ray_state(state)
                out = _pack_ray_state(
                    X=X, d=d, opl=opl, power=power, jones=jones, valid=valid,
                    is_single=is_single, n=n_val, wavelength=wl, frame=frame, label=label,
                )
                return out, Diagnostics(method="ray.enter", valid=True)

            return CompiledStage(execute=enter_exec, label=node.label or "enter_ray")

        if isinstance(node, FlatStackNode):
            def stack_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, _, wl, frame, label = _unpack_ray_state(state)
                if wl is None:
                    raise ValueError(
                        "FlatStackNode (Coating/Slab) in RayFamily requires Ray/RayBundle wavelength= to be set."
                    )
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                n_in = values[slots["n_in"]]
                n_out = values[slots["n_out"]]
                n_layers = tuple(values[ns] for ns, _ in slots["layers"])
                d_layers = tuple(values[ds] for _, ds in slots["layers"])

                X_in, d_in, j_in = _transform_to_frame(X, d, jones, frame, frame_in)
                N_local = xp.array([0.0, 0.0, 1.0])
                t_hit, X_hit, hit_valid = intersect_plane(
                    X_in, d_in, xp.array([0.0, 0.0, 0.0]), N_local, allow_backward=True
                )
                d_t, _, tir = snell_vector(d_in, N_local, n_in, n_out)

                k_vac = (2.0 * np.pi) / wl
                k_i = (n_in * k_vac) * d_in
                sign_d = xp.where(d_in[..., 2] >= 0.0, 1.0, -1.0)
                N_fres = xp.stack([0.0 * sign_d, 0.0 * sign_d, sign_d], axis=-1)
                t_s, t_p, _, _, _, _, _, _, ct_apply, _, diag = coated_stack_fresnel_with_diag(
                    k_i, N_fres, n_in, n_out, n_layers, d_layers, wl
                )

                # Accumulate exact optical path and lateral shift across flat stack layers.
                k_par = diag["k_par"]
                kappa_sq = diag["kappa_par_sq"]
                dx_stack = 0.0 * k_par[..., 0]
                dy_stack = 0.0 * k_par[..., 1]
                dz_stack = 0.0 * dx_stack
                opl_stack = 0.0 * dx_stack
                for n_l, d_l in zip(n_layers, d_layers, strict=True):
                    kl_sq = (n_l * k_vac) * (n_l * k_vac)
                    rad_l = kl_sq - kappa_sq
                    ok_l = xp.real(rad_l) > 0.0
                    K_l = _outgoing_sqrt(rad_l)
                    K_l_safe = _safe_denom(xp.real(K_l))
                    m_l = xp.where(ok_l, 1.0, 0.0)
                    dx_stack = dx_stack + m_l * (k_par[..., 0] * d_l / K_l_safe)
                    dy_stack = dy_stack + m_l * (k_par[..., 1] * d_l / K_l_safe)
                    dz_stack = dz_stack + sign_d * d_l
                    opl_stack = opl_stack + m_l * (kl_sq * d_l / (k_vac * K_l_safe))

                X_exit = xp.stack(
                    [X_hit[..., 0] + dx_stack, X_hit[..., 1] + dy_stack, X_hit[..., 2] + dz_stack],
                    axis=-1,
                )
                K0 = xp.real(diag["K0"])
                K1 = xp.real(diag["K1"])
                K0_safe = _safe_denom(xp.abs(K0))
                prop_mask = xp.where((~tir) & hit_valid, 1.0, 0.0)
                if j_in is not None:
                    e_i = _jones_to_e3(d_in, j_in)
                    e_t = ct_apply(e_i)
                    ein_sq = xp.real(xp.sum(e_i * xp.conj(e_i), axis=-1))
                    et_sq = xp.real(xp.sum(e_t * xp.conj(e_t), axis=-1))
                    trans = prop_mask * (xp.abs(K1) / K0_safe) * et_sq / _safe_denom(ein_sq)
                    j_exit = _normalize_jones_vec(e_t[..., :2])
                else:
                    ts_sq = xp.real(t_s * xp.conj(t_s))
                    tp_sq = xp.real(t_p * xp.conj(t_p))
                    trans = prop_mask * 0.5 * (xp.abs(K1) / K0_safe) * (ts_sq + tp_sq)
                    j_exit = None

                new_valid = valid & hit_valid & (~tir)
                new_power = power * trans
                new_opl = opl + n_in * t_hit + opl_stack
                X_out, d_out, j_out = _transform_to_frame(X_exit, d_t, j_exit, frame_in, frame_out)

                out = _pack_ray_state(
                    X=X_out, d=d_out, opl=new_opl, power=new_power, jones=j_out,
                    valid=new_valid, is_single=is_single, n=n_out, wavelength=wl,
                    frame=frame_out, label=label,
                )
                diag_valid = bool(np.all(np.asarray(new_valid))) if not _is_traced(new_valid) else True
                grad_valid = bool(np.all(np.asarray(diag["grad_valid"]))) if not _is_traced(diag["grad_valid"]) else True
                return out, Diagnostics(
                    method="ray.coated_stack",
                    valid=diag_valid,
                    grad_valid=grad_valid,
                    metrics={"is_tir": tir, "near_critical": diag["near_critical"]},
                )

            return CompiledStage(execute=stack_exec, label=node.label or "coated_stack")

        assert isinstance(node, AtomicNode)
        el = node.element
        el_slots = slots["element"]
        n_in_slot = slots["n_in"]
        n_out_slot = slots["n_out"]

        if is_identity_element(el):
            def id_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, n_val, wl, frame, label = _unpack_ray_state(state)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                X_out, d_out, j_out = _transform_to_frame(X, d, jones, frame, frame_out)
                return (
                    _pack_ray_state(
                        X=X_out, d=d_out, opl=opl, power=power, jones=j_out,
                        valid=valid, is_single=is_single, n=n_val, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(method="ray.identity", valid=True),
                )

            return CompiledStage(execute=id_exec, label=node.label)

        if el.is_propagation:
            def prop_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, _, wl, frame, label = _unpack_ray_state(state)
                n_out = values[n_out_slot]
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                X_f, d_f, j_f = _transform_to_frame(X, d, jones, frame, frame_out)
                t_hit, X_hit, hit_valid = intersect_plane(
                    X_f, d_f, xp.array([0.0, 0.0, 0.0]), xp.array([0.0, 0.0, 1.0]), allow_backward=True
                )
                new_valid = valid & hit_valid
                new_opl = opl + n_out * t_hit
                new_power = power * xp.where(hit_valid, 1.0, 0.0)
                return (
                    _pack_ray_state(
                        X=X_hit, d=d_f, opl=new_opl, power=new_power, jones=j_f,
                        valid=new_valid, is_single=is_single, n=n_out, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(method="ray.propagate", valid=True),
                )

            return CompiledStage(execute=prop_exec, label=node.label)

        if el.interface_branch == "t":
            def refract_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, _, wl, frame, label = _unpack_ray_state(state)
                el_num = el.with_values(el_slots, values)
                surface = el_num.surface  # type: ignore[attr-defined]
                n1 = values[n_in_slot]
                n2 = values[n_out_slot]
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)

                X_in, d_in, j_in = _transform_to_frame(X, d, jones, frame, frame_in)
                t_hit, X_hit, hit_valid = _intersect_surface(surface, X_in, d_in)
                N = surface.normal(X_hit[..., 0], X_hit[..., 1])
                c_raw = _dot(d_in, N, keepdims=True)
                flip = xp.where(c_raw >= 0.0, 1.0, -1.0)
                N_eff = flip * N

                d_t, _, tir = snell_vector(d_in, N_eff, n1, n2)
                k_i = n1 * d_in
                dummy_e = xp.stack([1.0 + 0.0 * d_in[..., 0], 0.0 * d_in[..., 0], 0.0 * d_in[..., 0]], axis=-1)
                e_i = dummy_e if j_in is None else _jones_to_e3(d_in, j_in)
                e_t, _, _, _, fdiag = bare_fresnel_cartesian(e_i, k_i, N_eff, n1, n2)

                K0 = xp.real(fdiag["K0"])
                K1 = xp.real(fdiag["K1"])
                K0_safe = _safe_denom(xp.abs(K0))
                prop_mask = xp.where((~tir) & hit_valid, 1.0, 0.0)
                if j_in is not None:
                    ein_sq = xp.real(xp.sum(e_i * xp.conj(e_i), axis=-1))
                    et_sq = xp.real(xp.sum(e_t * xp.conj(e_t), axis=-1))
                    trans = prop_mask * (xp.abs(K1) / K0_safe) * et_sq / _safe_denom(ein_sq)
                    j_exit = _normalize_jones_vec(e_t[..., :2])
                else:
                    ts = fdiag["t_s"]
                    tp = fdiag["t_p"]
                    trans = prop_mask * 0.5 * (xp.abs(K1) / K0_safe) * (
                        xp.real(ts * xp.conj(ts)) + xp.real(tp * xp.conj(tp))
                    )
                    j_exit = None

                new_valid = valid & hit_valid & (~tir)
                new_power = power * trans
                new_opl = opl + n1 * t_hit
                X_out, d_out, j_out = _transform_to_frame(X_hit, d_t, j_exit, frame_in, frame_out)

                diag_valid = bool(np.all(np.asarray(new_valid))) if not _is_traced(new_valid) else True
                grad_valid = bool(np.all(np.asarray(fdiag["grad_valid"]))) if not _is_traced(fdiag["grad_valid"]) else True
                return (
                    _pack_ray_state(
                        X=X_out, d=d_out, opl=new_opl, power=new_power, jones=j_out,
                        valid=new_valid, is_single=is_single, n=n2, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(
                        method="ray.refract",
                        valid=diag_valid,
                        grad_valid=grad_valid,
                        metrics={"is_tir": tir, "near_critical": fdiag["near_critical"]},
                    ),
                )

            return CompiledStage(execute=refract_exec, label=node.label)

        if el.interface_branch == "r":
            def reflect_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, n_val, wl, frame, label = _unpack_ray_state(state)
                el_num = el.with_values(el_slots, values)
                surface = el_num.surface  # type: ignore[attr-defined]
                refl = el_num.reflectivity  # type: ignore[attr-defined]
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)

                X_in, d_in, j_in = _transform_to_frame(X, d, jones, frame, frame_in)
                t_hit, X_hit, hit_valid = _intersect_surface(surface, X_in, d_in)
                N = surface.normal(X_hit[..., 0], X_hit[..., 1])
                c_raw = _dot(d_in, N, keepdims=True)
                flip = xp.where(c_raw >= 0.0, 1.0, -1.0)
                N_eff = flip * N

                _, d_r, _ = snell_vector(d_in, N_eff, n_val, n_val)
                if j_in is not None:
                    e_i = _jones_to_e3(d_in, j_in)
                    n_dot_e = _dot(N_eff, e_i, keepdims=True)
                    e_r = -e_i + 2.0 * n_dot_e * N_eff
                    j_exit = _normalize_jones_vec(e_r[..., :2])
                else:
                    j_exit = None

                new_valid = valid & hit_valid
                new_power = power * refl * xp.where(hit_valid, 1.0, 0.0)
                new_opl = opl + n_val * t_hit
                X_out, d_out, j_out = _transform_to_frame(X_hit, d_r, j_exit, frame_in, frame_out)
                diag_valid = bool(np.all(np.asarray(new_valid))) if not _is_traced(new_valid) else True
                return (
                    _pack_ray_state(
                        X=X_out, d=d_out, opl=new_opl, power=new_power, jones=j_out,
                        valid=new_valid, is_single=is_single, n=n_val, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(method="ray.reflect", valid=diag_valid),
                )

            return CompiledStage(execute=reflect_exec, label=node.label)

        if el.diffraction_order_params is not None:
            def diffract_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, n_val, wl, frame, label = _unpack_ray_state(state)
                el_num = el.with_values(el_slots, values)
                period, order, reflective = el_num.diffraction_order_params  # type: ignore[misc]
                if wl is None and order != 0:
                    raise ValueError(
                        f"Element {type(el).__name__} requires Ray/RayBundle wavelength=."
                    )
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out_nominal = node.frame_out.with_values(slots["frame_out"], values)

                X_in, d_in, j_in = _transform_to_frame(X, d, jones, frame, frame_in)
                t_hit, X_hit, hit_valid = intersect_plane(
                    X_in, d_in, xp.array([0.0, 0.0, 0.0]), xp.array([0.0, 0.0, 1.0]), allow_backward=True
                )
                d_new, cone_valid = diffraction_order_deflect(
                    d_in, n_val, wl, period, order, reflective
                )

                F = frame.rotation_matrix()
                G = frame_in.rotation_matrix()
                R_out_local, _, _ = diffraction_order_step(
                    xp.dot(G.T, F),
                    n_val,
                    n_val,
                    0.0 if wl is None else wl,
                    period,
                    order,
                    reflective,
                    require_propagating=False,
                )
                R_out_world = xp.dot(G, R_out_local)
                frame_out = _beam_frame(
                    frame_in.position(),
                    (R_out_world[:, 0], R_out_world[:, 1], R_out_world[:, 2]),
                    frame_out_nominal,
                )

                new_valid = valid & hit_valid & cone_valid
                new_power = power * xp.where(hit_valid & cone_valid, 1.0, 0.0)
                new_opl = opl + n_val * t_hit

                X_out, d_out, _ = _transform_to_frame(X_hit, d_new, None, frame_in, frame_out)
                if j_in is not None:
                    e_i = _jones_to_e3(d_in, j_in)
                    if reflective:
                        d_m = xp.stack([d_in[..., 0], d_in[..., 1], -d_in[..., 2]], axis=-1)
                        e_m = xp.stack([-e_i[..., 0], -e_i[..., 1], e_i[..., 2]], axis=-1)
                    else:
                        d_m = d_in
                        e_m = e_i
                    d_sum = d_m + d_new
                    denom = 0.5 * _dot(d_sum, d_sum, keepdims=True)
                    ok = denom > 1e-12
                    denom_safe = xp.where(ok, denom, 1.0)
                    e_rot = xp.where(
                        ok,
                        e_m - (_dot(e_m, d_new, keepdims=True) / denom_safe) * d_sum,
                        -e_m,
                    )
                    e_3d_out = xp.where(cone_valid[..., None], e_rot, e_m)
                    rel_out = frame_out.relative_to(frame_in)
                    e_out = xp.dot(e_3d_out, rel_out.R)
                    j_out = _normalize_jones_vec(e_out[..., :2])
                else:
                    j_out = None

                diag_valid = bool(np.all(np.asarray(new_valid))) if not _is_traced(new_valid) else True
                return (
                    _pack_ray_state(
                        X=X_out, d=d_out, opl=new_opl, power=new_power, jones=j_out,
                        valid=new_valid, is_single=is_single, n=n_val, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(method="ray.diffraction_order", valid=diag_valid),
                )

            return CompiledStage(execute=diffract_exec, label=node.label)

        if isinstance(el, PhaseGradient):
            def phase_grad_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, n_val, wl, frame, label = _unpack_ray_state(state)
                if wl is None:
                    raise ValueError(
                        f"Element {type(el).__name__} implements PhaseGradient and requires Ray/RayBundle wavelength=."
                    )
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                X_in, d_in, j_in = _transform_to_frame(X, d, jones, frame, frame_in)
                t_hit, X_hit, hit_valid = intersect_plane(
                    X_in, d_in, xp.array([0.0, 0.0, 0.0]), xp.array([0.0, 0.0, 1.0]), allow_backward=True
                )
                el_num = el.with_values(el_slots, values)
                gpx, gpy = el_num.phase_gradient(X_hit[..., 0], X_hit[..., 1], wl)
                d_new, cone_valid = ray_mask_deflect(d_in, n_val, wl, gpx, gpy)
                new_power = power * xp.where(hit_valid & cone_valid, 1.0, 0.0)
                if isinstance(el, FieldMask):
                    m = el_num.mask(X_hit[..., 0], X_hit[..., 1], wl)
                    m_arr = _as_array(m)
                    if m_arr.ndim == 0 or m_arr.shape == (X_hit.shape[0],):
                        new_power = new_power * xp.real(m_arr * xp.conj(m_arr))
                new_valid = valid & hit_valid & cone_valid
                new_opl = opl + n_val * t_hit
                X_out, d_out, j_out = _transform_to_frame(X_hit, d_new, j_in, frame_in, frame_out)
                return (
                    _pack_ray_state(
                        X=X_out, d=d_out, opl=new_opl, power=new_power, jones=j_out,
                        valid=new_valid, is_single=is_single, n=n_val, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(method="ray.phase_mask", valid=True),
                )

            return CompiledStage(execute=phase_grad_exec, label=node.label)

        if isinstance(el, JonesMask):
            def jones_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, n_val, wl, frame, label = _unpack_ray_state(state)
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                X_in, d_in, j_in = _transform_to_frame(X, d, jones, frame, frame_in)
                t_hit, X_hit, hit_valid = intersect_plane(
                    X_in, d_in, xp.array([0.0, 0.0, 0.0]), xp.array([0.0, 0.0, 1.0]), allow_backward=True
                )
                el_num = el.with_values(el_slots, values)
                J = _as_array(el_num.jones(X_hit[..., 0], X_hit[..., 1], wl))
                if j_in is None:
                    j_in = xp.broadcast_to(xp.array([[1.0 + 0.0j, 0.0 + 0.0j]]), (int(X_hit.shape[0]), 2))
                if J.ndim == 2:
                    j_raw = xp.einsum("ij,nj->ni", J, j_in)
                else:
                    j_raw = xp.einsum("ijn,nj->ni", J, j_in)
                in_sq = xp.real(xp.sum(j_in * xp.conj(j_in), axis=-1))
                out_sq = xp.real(xp.sum(j_raw * xp.conj(j_raw), axis=-1))
                trans = out_sq / _safe_denom(in_sq)
                new_power = power * trans * xp.where(hit_valid, 1.0, 0.0)
                new_valid = valid & hit_valid
                new_opl = opl + n_val * t_hit
                X_out, d_out, j_out = _transform_to_frame(
                    X_hit, d_in, _normalize_jones_vec(j_raw), frame_in, frame_out
                )
                return (
                    _pack_ray_state(
                        X=X_out, d=d_out, opl=new_opl, power=new_power, jones=j_out,
                        valid=new_valid, is_single=is_single, n=n_val, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(method="ray.jones", valid=True),
                )

            return CompiledStage(execute=jones_exec, label=node.label)

        if isinstance(el, FieldMask):
            def mask_exec(state: OpticalState, values: tuple[Any, ...]):
                X, d, opl, power, jones, valid, is_single, n_val, wl, frame, label = _unpack_ray_state(state)
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                X_in, d_in, j_in = _transform_to_frame(X, d, jones, frame, frame_in)
                t_hit, X_hit, hit_valid = intersect_plane(
                    X_in, d_in, xp.array([0.0, 0.0, 0.0]), xp.array([0.0, 0.0, 1.0]), allow_backward=True
                )
                el_num = el.with_values(el_slots, values)
                m = _as_array(el_num.mask(X_hit[..., 0], X_hit[..., 1], wl))
                if m.ndim >= 2 and m.shape[:2] == (2, 2):
                    if j_in is None:
                        j_in = xp.broadcast_to(xp.array([[1.0 + 0.0j, 0.0 + 0.0j]]), (int(X_hit.shape[0]), 2))
                    if m.ndim == 2:
                        j_raw = xp.einsum("ij,nj->ni", m, j_in)
                    else:
                        j_raw = xp.einsum("ijn,nj->ni", m, j_in)
                    in_sq = xp.real(xp.sum(j_in * xp.conj(j_in), axis=-1))
                    out_sq = xp.real(xp.sum(j_raw * xp.conj(j_raw), axis=-1))
                    new_power = power * (out_sq / _safe_denom(in_sq)) * xp.where(hit_valid, 1.0, 0.0)
                    j_exit = _normalize_jones_vec(j_raw)
                    new_valid = valid & hit_valid
                else:
                    trans = xp.real(m * xp.conj(m))
                    clipped = trans <= 0.0
                    new_power = power * trans * xp.where(hit_valid, 1.0, 0.0)
                    j_exit = j_in
                    new_valid = valid & hit_valid & (~clipped)
                new_opl = opl + n_val * t_hit
                X_out, d_out, j_out = _transform_to_frame(X_hit, d_in, j_exit, frame_in, frame_out)
                return (
                    _pack_ray_state(
                        X=X_out, d=d_out, opl=new_opl, power=new_power, jones=j_out,
                        valid=new_valid, is_single=is_single, n=n_val, wavelength=wl,
                        frame=frame_out, label=label,
                    ),
                    Diagnostics(method="ray.mask", valid=True),
                )

            return CompiledStage(execute=mask_exec, label=node.label)

        raise NotImplementedError(f"Unsupported element {type(el).__name__} in RayFamily.")


ray_family = RayFamily()
RAY_FAMILY = ray_family
RayBundle.native_family = ray_family
