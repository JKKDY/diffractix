"""3D Euclidean reference frames and relative poses."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, ClassVar

import numpy as np

from diffractix.backend import xp
from diffractix.core.base import OpticalBase
from diffractix.graph import InputNode, Literal, Node, Parameter


@cache
def _numerical_type(input_type):
    """Create a lightweight subclass without parameter wrapping."""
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


def _is_fixed_zero(handle: Any) -> bool:
    if not isinstance(handle, Node):
        return handle == 0
    # A frame made from another frame holds handles to its handles.
    inner = handle
    while isinstance(inner, InputNode):
        inner = inner.node
    if isinstance(inner, Parameter):
        return (not inner.is_variable) and inner.value == 0
    if isinstance(inner, Literal):
        return inner.value == 0
    return False


def _rotation_matrix_xp(yaw, pitch, roll):
    """Build R = Rz(roll) @ Ry(yaw) @ Rx(pitch) using backend `xp`."""
    cy, sy = xp.cos(yaw), xp.sin(yaw)
    cp, sp = xp.cos(pitch), xp.sin(pitch)
    cr, sr = xp.cos(roll), xp.sin(roll)

    # Written out: this runs at every posed element, and three matrices cost more than one.
    return xp.stack([
        xp.stack([cr * cy, cr * sy * sp - sr * cp, cr * sy * cp + sr * sp]),
        xp.stack([sr * cy, sr * sy * sp + cr * cp, sr * sy * cp - cr * sp]),
        xp.stack([-sy, cy * sp, cy * cp]),
    ])


def _rotation_matrix_symbolic(yaw, pitch, roll):
    """Build R = Rz(roll) @ Ry(yaw) @ Rx(pitch) as a 3x3 object array of Nodes."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=object)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=object)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=object)
    return rz @ (ry @ rx)


def _extract_euler_xp(R):
    """Extract (yaw, pitch, roll) from R = Rz(roll) @ Ry(yaw) @ Rx(pitch) using `xp`."""
    r2 = R[2, 1] * R[2, 1] + R[2, 2] * R[2, 2]
    r2_pos = r2 > 0.0
    cos_yaw = xp.where(r2_pos, xp.sqrt(xp.where(r2_pos, r2, 1.0)), 0.0)
    yaw = xp.arctan2(-R[2, 0], cos_yaw)
    regular = cos_yaw > 1e-12
    pitch_reg = xp.arctan2(xp.where(regular, R[2, 1], 0.0), xp.where(regular, R[2, 2], 1.0))
    roll_reg = xp.arctan2(xp.where(regular, R[1, 0], 0.0), xp.where(regular, R[0, 0], 1.0))
    pitch_gimbal = 0.0 * yaw
    roll_gimbal = xp.arctan2(xp.where(regular, 0.0, -R[0, 1]), xp.where(regular, 1.0, R[1, 1]))
    pitch = xp.where(regular, pitch_reg, pitch_gimbal)
    roll = xp.where(regular, roll_reg, roll_gimbal)
    return yaw, pitch, roll


def _extract_euler_np(R):
    """Extract concrete (yaw, pitch, roll) floats from a 3x3 NumPy rotation matrix."""
    cos_yaw = float(np.hypot(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(-R[2, 0], cos_yaw))
    if cos_yaw > 1e-12:
        pitch = float(np.arctan2(R[2, 1], R[2, 2]))
        roll = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        pitch = 0.0
        roll = float(np.arctan2(-R[0, 1], R[1, 1]))
    return yaw, pitch, roll


def _make_numeric_frame(
    x=0.0, y=0.0, z=0.0, yaw=0.0, pitch=0.0, roll=0.0, *, label=None, upright=False
) -> Frame:
    num_cls = _numerical_type(Frame)
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "x", x)
    object.__setattr__(inst, "y", y)
    object.__setattr__(inst, "z", z)
    object.__setattr__(inst, "yaw", yaw)
    object.__setattr__(inst, "pitch", pitch)
    object.__setattr__(inst, "roll", roll)
    object.__setattr__(inst, "_upright", upright)
    return inst


class _OnDemand:
    """An angle of a `_TurnedFrame`. Once it is set or computed, the instance has it."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, frame, owner=None):
        if frame is None:
            return self
        angles = frame.__dict__.pop("_angles")()
        for name, angle in zip(("yaw", "pitch", "roll"), angles, strict=True):
            frame.__dict__.setdefault(name, angle)
        return frame.__dict__[self.name]


@cache
def _turned_frame_type():
    """Numeric frames that know their rotation matrix, and compute their angles when these are read."""
    angles = {name: _OnDemand() for name in ("yaw", "pitch", "roll")}
    return type("NumericalFrame", (_numerical_type(Frame),), {"__module__": Frame.__module__, "_is_numerical": True, **angles})


def _make_turned_frame(x, y, z, R, angles, *, label=None) -> Frame:
    """Numeric frame with the rotation matrix ``R``. ``angles()`` gives its yaw, pitch and roll."""
    inst = object.__new__(_turned_frame_type())
    inst.__dict__.update(
        _constraints=(), label=label, x=x, y=y, z=z, _upright=False, _angles=angles, rotation_matrix=lambda: R
    )
    return inst


@dataclass(frozen=True)
class RelativePose:
    """Pose of a target frame expressed in a reference frame."""

    r: Any  # 3-vector in reference frame
    R: Any  # 3x3 rotation matrix (SO(3))


@dataclass(frozen=True)
class FrameSlots:
    """Slot indices for a Frame's compiled parameters in `optics_program` values."""

    x: int
    y: int
    z: int
    yaw: int
    pitch: int
    roll: int
    upright: bool = False


@dataclass(eq=False, kw_only=True)
class Frame(OpticalBase):
    """3D Euclidean pose.

    Rotation convention: ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)``.
    """

    # True only on a compiled frame whose three angles are known at build time to be zero.
    _upright: ClassVar[bool] = False

    _auto_label: ClassVar[bool] = False

    x: Node = 0.0
    y: Node = 0.0
    z: Node = 0.0
    yaw: Node = 0.0       # rotation about y (2D optical-table angle in x-z plane)
    pitch: Node = 0.0     # rotation about x
    roll: Node = 0.0      # rotation about z

    def __post_init__(self):
        self._init_label()

    @property
    def _is_num(self) -> bool:
        return bool(getattr(type(self), "_is_numerical", False))

    def position(self):
        """Return the 3-vector position ``[x, y, z]``."""
        if self._is_num:
            return xp.stack([1.0 * self.x, 1.0 * self.y, 1.0 * self.z])
        return np.array([self.x, self.y, self.z], dtype=object)

    def rotation_matrix(self):
        """Return the 3x3 rotation matrix ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)``."""
        if self._is_num:
            if self._upright:  # A constant, so nothing is traced for it.
                return np.eye(3)
            return _rotation_matrix_xp(1.0 * self.yaw, 1.0 * self.pitch, 1.0 * self.roll)
        return _rotation_matrix_symbolic(self.yaw, self.pitch, self.roll)

    def translated(self, dx=0.0, dy=0.0, dz=0.0) -> Frame:
        """Return a new Frame translated by ``(dx, dy, dz)`` in this frame's local axes."""
        if self._is_num:
            return self.compose(_make_numeric_frame(x=dx, y=dy, z=dz))
        return self.compose(Frame(x=dx, y=dy, z=dz))

    def rotated(self, yaw=0.0, pitch=0.0, roll=0.0) -> Frame:
        """Return a new Frame rotated by ``(yaw, pitch, roll)`` in this frame's local axes."""
        if self._is_num:
            return self.compose(_make_numeric_frame(yaw=yaw, pitch=pitch, roll=roll))
        return self.compose(Frame(yaw=yaw, pitch=pitch, roll=roll))

    def compose(self, other: Frame, bindings: dict[Any, Any] | None = None) -> Frame:
        """Compose ``self`` with local transform ``other``: ``T_self @ T_other``."""
        bindings = {} if bindings is None else bindings
        if self._is_num or other._is_num:
            lhs = self if self._is_num else self.numeric(bindings=bindings)
            rhs = other if other._is_num else other.numeric(bindings=bindings)
            r_new = lhs.position() + xp.dot(lhs.rotation_matrix(), rhs.position())
            R_new = xp.dot(lhs.rotation_matrix(), rhs.rotation_matrix())
            yaw, pitch, roll = _extract_euler_xp(R_new)
            return _make_numeric_frame(
                x=r_new[0], y=r_new[1], z=r_new[2],
                yaw=yaw, pitch=pitch, roll=roll,
            )

        # Symbolic composition
        if _is_fixed_zero(self.yaw) and _is_fixed_zero(self.pitch) and _is_fixed_zero(self.roll):
            r_new = (self.x + other.x, self.y + other.y, self.z + other.z)
            angles = (other.yaw, other.pitch, other.roll)
        else:
            r_vec = self.position() + self.rotation_matrix() @ other.position()
            r_new = (r_vec[0], r_vec[1], r_vec[2])
            if _is_fixed_zero(other.yaw) and _is_fixed_zero(other.pitch) and _is_fixed_zero(other.roll):
                angles = (self.yaw, self.pitch, self.roll)
            elif (
                _is_fixed_zero(self.pitch) and _is_fixed_zero(self.roll)
                and _is_fixed_zero(other.pitch) and _is_fixed_zero(other.roll)
            ):
                angles = (self.yaw + other.yaw, 0.0, 0.0)
            elif (
                _is_fixed_zero(self.yaw) and _is_fixed_zero(self.roll)
                and _is_fixed_zero(other.yaw) and _is_fixed_zero(other.roll)
            ):
                angles = (0.0, self.pitch + other.pitch, 0.0)
            elif (
                _is_fixed_zero(self.yaw) and _is_fixed_zero(self.pitch)
                and _is_fixed_zero(other.yaw) and _is_fixed_zero(other.pitch)
            ):
                angles = (0.0, 0.0, self.roll + other.roll)
            else:
                has_vars = any(
                    isinstance(h, Node) and h.has_variable_parameters()
                    for h in (*self.parameters, *other.parameters)
                )
                if has_vars:
                    raise NotImplementedError(
                        "Symbolic composition of general non-planar variable 3D rotations is not supported; "
                        "use numeric Frame.with_values() or relative_to()."
                    )
                try:
                    lhs = self.numeric(bindings=bindings)
                    rhs = other.numeric(bindings=bindings)
                except KeyError as exc:
                    raise NotImplementedError(
                        "Symbolic composition with unbound Symbols requires planar or single-axis rotations."
                    ) from exc
                R_new = np.asarray(lhs.rotation_matrix(), dtype=float) @ np.asarray(rhs.rotation_matrix(), dtype=float)
                angles = _extract_euler_np(R_new)

        return Frame(
            x=r_new[0], y=r_new[1], z=r_new[2],
            yaw=angles[0], pitch=angles[1], roll=angles[2],
        )

    def relative_to(self, ref: Frame, bindings: dict[Any, Any] | None = None) -> RelativePose:
        """Compute pose of ``self`` in ``ref``'s coordinates: ``(R_ref^T (r - r_ref), R_ref^T R)``."""
        bindings = {} if bindings is None else bindings
        if self._is_num or ref._is_num:
            lhs = self if self._is_num else self.numeric(bindings=bindings)
            rhs = ref if ref._is_num else ref.numeric(bindings=bindings)
            R_ref = rhs.rotation_matrix()
            r_rel = xp.dot(R_ref.T, lhs.position() - rhs.position())
            R_rel = xp.dot(R_ref.T, lhs.rotation_matrix())
            return RelativePose(r=r_rel, R=R_rel)

        R_ref = ref.rotation_matrix()
        r_rel = R_ref.T @ (self.position() - ref.position())
        R_rel = R_ref.T @ self.rotation_matrix()
        return RelativePose(r=r_rel, R=R_rel)

    def register_roots(self, ctx) -> FrameSlots:
        """Register all 6 pose parameters in `ctx` and return `FrameSlots`."""
        return FrameSlots(
            x=ctx.add_root(self.x),
            y=ctx.add_root(self.y),
            z=ctx.add_root(self.z),
            yaw=ctx.add_root(self.yaw),
            pitch=ctx.add_root(self.pitch),
            roll=ctx.add_root(self.roll),
            upright=all(_is_fixed_zero(angle) for angle in (self.yaw, self.pitch, self.roll)),
        )

    def with_values(self, slots: FrameSlots, values) -> Frame:
        """Return a lightweight numeric Frame populated from compiled `values`."""
        return _make_numeric_frame(
            x=values[slots.x],
            y=values[slots.y],
            z=values[slots.z],
            yaw=values[slots.yaw],
            pitch=values[slots.pitch],
            roll=values[slots.roll],
            label=self.label,
            upright=slots.upright,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Frame:
        """Return a numeric copy of this Frame, evaluating all Node fields."""
        bindings = {} if bindings is None else bindings
        if self._is_num:
            return self
        return _make_numeric_frame(
            x=self.x.evaluate(bindings=bindings),
            y=self.y.evaluate(bindings=bindings),
            z=self.z.evaluate(bindings=bindings),
            yaw=self.yaw.evaluate(bindings=bindings),
            pitch=self.pitch.evaluate(bindings=bindings),
            roll=self.roll.evaluate(bindings=bindings),
            label=self.label,
        )

    @classmethod
    def identity(cls) -> Frame:
        """Return the identity frame at the origin."""
        return cls()

    @classmethod
    def along_z(cls, z: Node | float) -> Frame:
        """Return a frame translated along the global z-axis."""
        return cls(z=z)

    @classmethod
    def in_xz(cls, x: Node | float, z: Node | float, angle: Node | float = 0.0) -> Frame:
        """Return a frame in the x-z optical table plane with yaw ``angle``."""
        return cls(x=x, z=z, yaw=angle)
