"""Single 3D differentiable geometric ``Ray`` state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np

from diffractix.backend import xp
from diffractix.graph import InputNode, Node
from diffractix.states.family import Family
from diffractix.states.protocols import RayState
from diffractix.states.state import OpticalState
from diffractix.system.symbols import WAVELENGTH


def _eval_entry(entry: Any, bindings: dict[Any, Any]) -> Any:
    if isinstance(entry, Node):
        return entry.evaluate(bindings=bindings)
    return entry


def _normalize_jones_init(jones: Any | None) -> Any | None:
    if jones is None:
        return None
    j_arr = np.asarray(jones, dtype=object)
    if j_arr.shape != (2,):
        raise ValueError(f"jones must have shape (2,), got {j_arr.shape}.")
    if not any(isinstance(v, Node) for v in j_arr.flat):
        j_arr = np.asarray(jones, dtype=complex)
    return j_arr


def _make_numeric_ray(
    *,
    x: Any,
    y: Any,
    z: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    opl: Any,
    power: Any,
    wavelength: Any | None,
    jones: Any | None,
    valid: Any,
    n: Any,
    frame: Any,
    label: str | None = None,
) -> Ray:
    num_cls = Ray.numerical_type()
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "x", x)
    object.__setattr__(inst, "y", y)
    object.__setattr__(inst, "z", z)
    object.__setattr__(inst, "dx", dx)
    object.__setattr__(inst, "dy", dy)
    object.__setattr__(inst, "dz", dz)
    object.__setattr__(inst, "opl", opl)
    object.__setattr__(inst, "power", power)
    object.__setattr__(inst, "wavelength", wavelength)
    object.__setattr__(inst, "jones", jones)
    object.__setattr__(inst, "valid", valid)
    object.__setattr__(inst, "n", n)
    object.__setattr__(inst, "frame", frame)
    return inst


@dataclass(eq=False, kw_only=True)
class Ray(OpticalState):
    """Single 3D geometric ray with position, unit direction, OPL, power, and optional polarization."""

    x: Node = 0.0
    y: Node = 0.0
    z: Node = 0.0
    dx: Node = 0.0
    dy: Node = 0.0
    dz: Node = 1.0
    opl: Node = 0.0
    power: Node = 1.0
    wavelength: Node | None = None
    jones: Any | None = None
    valid: Any = True

    native_family: ClassVar[Family]

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        object.__setattr__(self, "jones", _normalize_jones_init(self.jones))
        if isinstance(self.wavelength, InputNode) and self.wavelength.node is not None:
            self.require(self.wavelength > 0)
        vals = (self.dx, self.dy, self.dz)
        if all(isinstance(v, InputNode) and v.node is not None and not getattr(v.node, "is_variable", False) for v in vals):
            try:
                norm_sq = sum(float(v.evaluate()) ** 2 for v in vals)
                if norm_sq <= 0.0:
                    raise ValueError("Ray direction (dx, dy, dz) must be non-zero.")
            except (KeyError, TypeError, ValueError) as exc:
                if "must be non-zero" in str(exc):
                    raise

    def scale(self, coeff: Any, *, frame_out: Any = None) -> Ray:
        """Scale ray power by ``|coeff|^2`` and optionally update ``frame``."""
        from dataclasses import replace

        power_scale = xp.real(coeff * xp.conj(coeff))
        return replace(self, power=self.power * power_scale, frame=self.frame if frame_out is None else frame_out)

    @classmethod
    def from_angle(
        cls,
        x: Any = 0.0,
        theta: Any = 0.0,
        y: Any = 0.0,
        phi: Any = 0.0,
        *,
        z: Any = 0.0,
        opl: Any = 0.0,
        power: Any = 1.0,
        wavelength: Any = None,
        jones: Any | None = None,
        n: Any = None,
        frame: Any = None,
        label: str | None = None,
    ) -> Ray:
        """Construct a ray from position ``(x, y, z)`` and angles ``(theta, phi)`` [rad]."""
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        sin_p = np.sin(phi)
        cos_p = np.cos(phi)
        dx = sin_t * cos_p
        dy = sin_p
        dz = cos_t * cos_p
        kwargs: dict[str, Any] = {
            "x": x,
            "y": y,
            "z": z,
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "opl": opl,
            "power": power,
            "wavelength": wavelength,
            "jones": jones,
            "label": label,
        }
        if n is not None:
            kwargs["n"] = n
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    # ------------------------------------------------------------------
    # Compilation & numeric conversion
    # ------------------------------------------------------------------

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register ``frame``, scalar parameters, and optional ``jones``."""
        base_slots = super().register_roots(ctx)
        jones_slots = (
            None
            if self.jones is None
            else (ctx.add_root(self.jones[0]), ctx.add_root(self.jones[1]))
        )
        return {**base_slots, "jones": jones_slots}

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Build a lightweight numeric ``Ray`` with unit-normalized direction."""
        frame = self.frame.with_values(slots["frame"], values)
        ps = slots["params"]
        dx_raw = 1.0 * values[ps["dx"]]
        dy_raw = 1.0 * values[ps["dy"]]
        dz_raw = 1.0 * values[ps["dz"]]
        inv_norm = 1.0 / xp.sqrt(dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw)
        if slots["jones"] is None:
            jones = None
        else:
            j0, j1 = slots["jones"]
            jones = xp.stack([1.0 * values[j0] + 0.0j, 1.0 * values[j1] + 0.0j])
        wl_slot = ps["wavelength"]
        return _make_numeric_ray(
            x=1.0 * values[ps["x"]],
            y=1.0 * values[ps["y"]],
            z=1.0 * values[ps["z"]],
            dx=dx_raw * inv_norm,
            dy=dy_raw * inv_norm,
            dz=dz_raw * inv_norm,
            opl=1.0 * values[ps["opl"]],
            power=1.0 * values[ps["power"]],
            wavelength=None if wl_slot is None else values[wl_slot],
            jones=jones,
            valid=self.valid,
            n=values[ps["n"]],
            frame=frame,
            label=self.label,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        bindings = {} if bindings is None else bindings
        """Evaluate all ``Node`` expressions into a numerical ``Ray``."""
        if getattr(type(self), "_is_numerical", False):
            return self
        dx_raw = float(self.dx.evaluate(bindings=bindings))
        dy_raw = float(self.dy.evaluate(bindings=bindings))
        dz_raw = float(self.dz.evaluate(bindings=bindings))
        inv_norm = 1.0 / float(np.sqrt(dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw))
        if self.jones is None:
            jones = None
        else:
            jones = xp.array(
                [
                    complex(_eval_entry(self.jones[0], bindings)),
                    complex(_eval_entry(self.jones[1], bindings)),
                ],
                dtype=complex,
            )
        wl = None if self.wavelength.node is None else self.wavelength.evaluate(bindings=bindings)
        return _make_numeric_ray(
            x=float(self.x.evaluate(bindings=bindings)),
            y=float(self.y.evaluate(bindings=bindings)),
            z=float(self.z.evaluate(bindings=bindings)),
            dx=dx_raw * inv_norm,
            dy=dy_raw * inv_norm,
            dz=dz_raw * inv_norm,
            opl=float(self.opl.evaluate(bindings=bindings)),
            power=float(self.power.evaluate(bindings=bindings)),
            wavelength=wl,
            jones=jones,
            valid=self.valid,
            n=self.n.evaluate(bindings=bindings),
            frame=self.frame.numeric(bindings=bindings),
            label=self.label,
        )

    # ------------------------------------------------------------------
    # State protocol & convenience properties
    # ------------------------------------------------------------------

    def ray_state(self) -> RayState:
        """Return a 1-ray ``RayState`` with unit-normalized direction ``(1, 3)``."""
        d_raw = xp.stack([1.0 * self.dx, 1.0 * self.dy, 1.0 * self.dz])
        norm = xp.sqrt(xp.sum(d_raw * d_raw))
        d_unit = d_raw / norm
        X = xp.stack([1.0 * self.x, 1.0 * self.y, 1.0 * self.z])[None, :]
        opl = xp.reshape(1.0 * self.opl, (1,))
        power = xp.reshape(1.0 * self.power, (1,))
        jones = None if self.jones is None else xp.reshape(
            self.jones if hasattr(self.jones, "shape") else xp.asarray(self.jones), (1, 2)
        )
        return RayState(X=X, d=d_unit[None, :], opl=opl, power=power, jones=jones)

    @property
    def bindings(self) -> dict[Any, Any]:
        """Expose ``WAVELENGTH`` binding when ``wavelength`` is set."""
        wl = self.wavelength.node if isinstance(self.wavelength, InputNode) else self.wavelength
        if wl is None:
            return {}
        return {WAVELENGTH.key: self.wavelength}

    @property
    def position(self) -> Any:
        """3D ray position ``[x, y, z]`` in ``self.frame``."""
        return xp.stack([1.0 * self.x, 1.0 * self.y, 1.0 * self.z])

    @property
    def direction(self) -> Any:
        """3D ray unit direction ``[dx, dy, dz]`` in ``self.frame``."""
        return xp.stack([1.0 * self.dx, 1.0 * self.dy, 1.0 * self.dz])

    @property
    def theta(self) -> Any:
        """In-plane angle ``atan2(dx, dz)`` [rad] in the x-z plane."""
        return xp.arctan2(self.dx, self.dz)


from diffractix.states.ray_bundle import ray_family  # noqa: E402

Ray.native_family = ray_family
