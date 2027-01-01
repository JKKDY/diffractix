"""Local surface shapes h(x, y) and ray-surface intersections."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Complex, Real
from typing import Any, ClassVar, Literal

import numpy as np

from diffractix.backend import grad, hessian, xp
from diffractix.core.base import OpticalBase
from diffractix.graph import ComplexParameter, InputNode, Node
from diffractix.kernels.rays import _implicit_polish_2, _stop_gradient
from diffractix.kernels.zernike import (
    _radial_poly_coeffs,
    validate_zernike_nm,
    zernike_modes_and_grad,
    zernike_norm,
)

from .frame import _numerical_type
from .symmetry import Symmetry


@dataclass(frozen=True)
class SurfaceHit:
    """Result of intersecting a ray (or batch of rays) with a `Surface`."""

    t: Any      # ray parameter (distance along unit direction)
    x: Any      # local surface x
    y: Any      # local surface y
    valid: Any  # boolean mask (False on miss or backward hit)


def _safe_sqrt(value):
    """Differentiable sqrt returning 0 for non-positive inputs without NaN gradients."""
    positive = value > 0.0
    safe = xp.where(positive, value, 1.0)
    return xp.where(positive, xp.sqrt(safe), 0.0)


def _solve_conic_raw(c, kappa, ox, oy, oz, dx, dy, dz):
    """Closed-form Citardauq conic root (t, geom_valid) before t >= 0 filtering."""
    dz_nz = xp.abs(dz) > 1e-12
    dz_safe = xp.where(dz_nz, dz, 1.0)
    t0 = -oz / dz_safe
    x0 = ox + t0 * dx
    y0 = oy + t0 * dy

    a1 = c * (dx * dx + dy * dy + (1.0 + kappa) * dz_safe * dz_safe)
    b1 = 2.0 * (c * (x0 * dx + y0 * dy) - dz_safe)
    c1 = c * (x0 * x0 + y0 * y0)
    delta1 = b1 * b1 - 4.0 * a1 * c1
    sqrt_d1 = _safe_sqrt(delta1)
    sign_dz = xp.where(dz_safe >= 0.0, 1.0, -1.0)
    denom1 = -b1 + sign_dz * sqrt_d1
    near_cancel = xp.abs(denom1) < 1e-12 * (xp.abs(b1) + sqrt_d1)
    a1_nz = xp.abs(a1) > 1e-30
    use_fallback = near_cancel & a1_nz

    denom1_nz = xp.abs(denom1) > 1e-30
    denom1_safe = xp.where(denom1_nz, denom1, 1.0)
    t_cit = (2.0 * c1) / denom1_safe

    a1_safe = xp.where(a1_nz, a1, 1.0)
    t_quad = (-b1 - sign_dz * sqrt_d1) / (2.0 * a1_safe)

    t_rel = xp.where(use_fallback, t_quad, t_cit)
    t1 = t0 + t_rel
    valid1 = dz_nz & (delta1 >= 0.0) & (denom1_nz | use_fallback)

    # Branch 2: dz == 0 — unshifted quadratic directly in t
    a0 = c * (dx * dx + dy * dy)
    b0 = 2.0 * c * (ox * dx + oy * dy)
    c0 = c * (ox * ox + oy * oy + (1.0 + kappa) * oz * oz) - 2.0 * oz
    delta0 = b0 * b0 - 4.0 * a0 * c0
    sqrt_d0 = _safe_sqrt(delta0)
    a0_nz = xp.abs(a0) > 1e-30
    a0_safe = xp.where(a0_nz, a0, 1.0)
    t_minus = (-b0 - sqrt_d0) / (2.0 * a0_safe)
    t_plus = (-b0 + sqrt_d0) / (2.0 * a0_safe)
    t_lo = xp.minimum(t_minus, t_plus)
    t_hi = xp.maximum(t_minus, t_plus)
    t2 = xp.where(t_lo >= 0.0, t_lo, t_hi)
    valid2 = (~dz_nz) & a0_nz & (delta0 >= 0.0)

    t = xp.where(dz_nz, t1, t2)
    geom_valid = xp.where(dz_nz, valid1, valid2)
    return t, geom_valid


def _intersect_conic(c, kappa, origin, direction) -> SurfaceHit:
    ox = 1.0 * origin[..., 0]
    oy = 1.0 * origin[..., 1]
    oz = 1.0 * origin[..., 2]
    dx = 1.0 * direction[..., 0]
    dy = 1.0 * direction[..., 1]
    dz = 1.0 * direction[..., 2]

    t, geom_valid = _solve_conic_raw(c, kappa, ox, oy, oz, dx, dy, dz)
    x = ox + t * dx
    y = oy + t * dy
    z = oz + t * dz
    on_branch = (1.0 - (1.0 + kappa) * c * z) >= 0.0
    valid = geom_valid & (t >= 0.0) & on_branch
    return SurfaceHit(t=t, x=x, y=y, valid=valid)


def _intersect_cylinder(c, axis: Literal["x", "y"], origin, direction) -> SurfaceHit:
    ox = 1.0 * origin[..., 0]
    oy = 1.0 * origin[..., 1]
    oz = 1.0 * origin[..., 2]
    dx = 1.0 * direction[..., 0]
    dy = 1.0 * direction[..., 1]
    dz = 1.0 * direction[..., 2]

    ou, du = (ox, dx) if axis == "y" else (oy, dy)

    dz_nz = xp.abs(dz) > 1e-12
    dz_safe = xp.where(dz_nz, dz, 1.0)
    t0 = -oz / dz_safe
    u0 = ou + t0 * du

    a1 = c * (du * du + dz_safe * dz_safe)
    b1 = 2.0 * (c * u0 * du - dz_safe)
    c1 = c * (u0 * u0)
    delta1 = b1 * b1 - 4.0 * a1 * c1
    sqrt_d1 = _safe_sqrt(delta1)
    sign_dz = xp.where(dz_safe >= 0.0, 1.0, -1.0)
    denom1 = -b1 + sign_dz * sqrt_d1
    near_cancel = xp.abs(denom1) < 1e-12 * (xp.abs(b1) + sqrt_d1)
    a1_nz = xp.abs(a1) > 1e-30
    use_fallback = near_cancel & a1_nz

    denom1_nz = xp.abs(denom1) > 1e-30
    denom1_safe = xp.where(denom1_nz, denom1, 1.0)
    t_cit = (2.0 * c1) / denom1_safe

    a1_safe = xp.where(a1_nz, a1, 1.0)
    t_quad = (-b1 - sign_dz * sqrt_d1) / (2.0 * a1_safe)

    t1 = t0 + xp.where(use_fallback, t_quad, t_cit)
    valid1 = dz_nz & (delta1 >= 0.0) & (denom1_nz | use_fallback)

    # Branch 2: dz == 0
    a0 = c * du * du
    b0 = 2.0 * c * ou * du
    c0 = c * (ou * ou + oz * oz) - 2.0 * oz
    delta0 = b0 * b0 - 4.0 * a0 * c0
    sqrt_d0 = _safe_sqrt(delta0)
    a0_nz = xp.abs(a0) > 1e-30
    a0_safe = xp.where(a0_nz, a0, 1.0)
    t_minus = (-b0 - sqrt_d0) / (2.0 * a0_safe)
    t_plus = (-b0 + sqrt_d0) / (2.0 * a0_safe)
    t_lo = xp.minimum(t_minus, t_plus)
    t_hi = xp.maximum(t_minus, t_plus)
    t2 = xp.where(t_lo >= 0.0, t_lo, t_hi)
    valid2 = (~dz_nz) & a0_nz & (delta0 >= 0.0)

    t = xp.where(dz_nz, t1, t2)
    x = ox + t * dx
    y = oy + t * dy
    z = oz + t * dz
    on_branch = (1.0 - c * z) >= 0.0
    valid = xp.where(dz_nz, valid1, valid2) & (t >= 0.0) & on_branch
    return SurfaceHit(t=t, x=x, y=y, valid=valid)


@dataclass(eq=False, kw_only=True)
class Surface(OpticalBase, ABC):
    """Local surface shape h(x, y) in its own frame.

    Custom surfaces only need `Node` dataclass fields and :meth:`height`.
    :meth:`normal`, :meth:`curvature`, :meth:`intersect`, :meth:`register_roots`,
    and :meth:`with_values` all have default implementations; analytic surfaces
    override closed forms.
    """

    _auto_label: ClassVar[bool] = False

    def __post_init__(self):
        self._init_label()

    @property
    def _is_num(self) -> bool:
        return bool(getattr(type(self), "_is_numerical", False))

    @property
    def is_planar(self) -> bool:
        """Whether the surface is translationally invariant in both x and y."""
        return (Symmetry.TRANSLATIONAL_X | Symmetry.TRANSLATIONAL_Y) in self.symmetries

    @property
    def is_paraxial_exact(self) -> bool:
        """Whether first-order ABCD curvature captures this surface without higher-order aberration."""
        return False

    @property
    def symmetries(self) -> Symmetry:
        """Spatial symmetry flags of this surface."""
        return Symmetry.NONE

    @abstractmethod
    def height(self, x, y):
        """Return local sag ``h(x, y)``."""
        ...

    def normal(self, x, y):
        """Return unit surface normal ``(-h_x, -h_y, 1) / sqrt(1 + h_x^2 + h_y^2)``."""
        surface = self if self._is_num else self.numeric()
        x_f = 1.0 * x
        y_f = 1.0 * y
        zero = 0.0 * (x_f + y_f)
        xb = x_f + zero
        yb = y_f + zero
        hx = grad(lambda x_: xp.sum(surface.height(x_, yb)))(xb)
        hy = grad(lambda y_: xp.sum(surface.height(xb, y_)))(yb)
        inv_norm = 1.0 / xp.sqrt(1.0 + hx * hx + hy * hy)
        nz = 0.0 * hx + 1.0
        return xp.stack([-hx * inv_norm, -hy * inv_norm, nz * inv_norm], axis=-1)

    def curvature(self):
        """Return the 2x2 curvature (Hessian) matrix of ``h(x, y)`` at ``(0, 0)``."""
        surface = self if self._is_num else self.numeric()
        origin = xp.array([0.0, 0.0])
        return hessian(lambda xy: surface.height(xy[0], xy[1]))(origin)

    def intersect(self, origin, direction) -> SurfaceHit:
        """Intersect ray(s) ``origin + t * direction`` with ``z = h(x, y)`` via Newton iteration."""
        surface = self if self._is_num else self.numeric()
        ox = 1.0 * origin[..., 0]
        oy = 1.0 * origin[..., 1]
        oz = 1.0 * origin[..., 2]
        dx = 1.0 * direction[..., 0]
        dy = 1.0 * direction[..., 1]
        dz = 1.0 * direction[..., 2]

        dz_nz = xp.abs(dz) > 1e-12
        dz_safe = xp.where(dz_nz, dz, 1.0)
        t = xp.where(dz_nz, -oz / dz_safe, 0.0)

        for _ in range(8):
            x = ox + t * dx
            y = oy + t * dy
            z = oz + t * dz
            f_val = z - surface.height(x, y)
            hx = grad(lambda x_: xp.sum(surface.height(x_, y)))(x)
            hy = grad(lambda y_: xp.sum(surface.height(x, y_)))(y)
            ft = dz - hx * dx - hy * dy
            ft_nz = xp.abs(ft) > 1e-12
            ft_safe = xp.where(ft_nz, ft, 1.0)
            t = xp.where(ft_nz, t - f_val / ft_safe, t)

        x = ox + t * dx
        y = oy + t * dy
        z = oz + t * dz
        f_final = z - surface.height(x, y)
        hx = grad(lambda x_: xp.sum(surface.height(x_, y)))(x)
        hy = grad(lambda y_: xp.sum(surface.height(x, y_)))(y)
        ft_final = dz - hx * dx - hy * dy
        valid = (t >= 0.0) & (xp.abs(f_final) < 1e-7) & (xp.abs(ft_final) > 1e-12)
        return SurfaceHit(t=t, x=x, y=y, valid=valid)

    def register_roots(self, ctx) -> dict[str, int | None | tuple[int | None, ...]]:
        """Register all `Node` (and `tuple[Node, ...]`) parameters in `ctx`."""
        slots: dict[str, int | None | tuple[int | None, ...]] = {}
        for name in self.parameter_names:
            attr = getattr(self, name)
            if attr is None or (isinstance(attr, InputNode) and attr.node is None):
                slots[name] = None
            elif isinstance(attr, tuple):
                slots[name] = tuple(
                    None if (item is None or (isinstance(item, InputNode) and item.node is None)) else ctx.add_root(item)
                    for item in attr
                )
            else:
                slots[name] = ctx.add_root(attr)
        return slots

    def with_values(self, slots: dict[str, int | None | tuple[int | None, ...]], values):
        """Return a lightweight numeric copy populated from compiled `values`."""
        num_cls = _numerical_type(type(self))
        inst = object.__new__(num_cls)
        object.__setattr__(inst, "_constraints", ())
        object.__setattr__(inst, "label", self.label)
        param_set = set(self.parameter_names)
        for key, val in self.__dict__.items():
            if key not in param_set and key not in ("_constraints", "label"):
                object.__setattr__(inst, key, val)
        for name, slot in slots.items():
            if slot is None:
                object.__setattr__(inst, name, None)
            elif isinstance(slot, tuple):
                object.__setattr__(inst, name, tuple(None if i is None else values[i] for i in slot))
            else:
                object.__setattr__(inst, name, values[slot])
        return inst

    def numeric(self, bindings: dict[Any, Any] | None = None):
        """Return a numeric copy of this Surface, evaluating all Node fields."""
        bindings = {} if bindings is None else bindings
        if self._is_num:
            return self
        num_cls = _numerical_type(type(self))
        inst = object.__new__(num_cls)
        object.__setattr__(inst, "_constraints", ())
        object.__setattr__(inst, "label", self.label)
        param_set = set(self.parameter_names)
        for key, val in self.__dict__.items():
            if key not in param_set and key not in ("_constraints", "label"):
                object.__setattr__(inst, key, val)
        for name in self.parameter_names:
            attr = getattr(self, name)
            if attr is None:
                object.__setattr__(inst, name, None)
            elif isinstance(attr, tuple):
                object.__setattr__(
                    inst,
                    name,
                    tuple(None if (h is None or h.node is None) else h.evaluate(bindings=bindings) for h in attr),
                )
            else:
                object.__setattr__(
                    inst,
                    name,
                    None if attr.node is None else attr.evaluate(bindings=bindings),
                )
        return inst


@dataclass(eq=False, kw_only=True)
class PlaneSurface(Surface):
    """Flat surface ``h(x, y) = 0``."""

    @property
    def is_paraxial_exact(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.UNIFORM

    def height(self, x, y):
        return 0.0 * x + 0.0 * y

    def normal(self, x, y):
        z = 0.0 * x + 0.0 * y
        return xp.stack([z, z, z + 1.0], axis=-1)

    def curvature(self):
        return xp.array([[0.0, 0.0], [0.0, 0.0]])

    def intersect(self, origin, direction) -> SurfaceHit:
        ox = 1.0 * origin[..., 0]
        oy = 1.0 * origin[..., 1]
        oz = 1.0 * origin[..., 2]
        dx = 1.0 * direction[..., 0]
        dy = 1.0 * direction[..., 1]
        dz = 1.0 * direction[..., 2]

        dz_nz = xp.abs(dz) > 1e-12
        dz_safe = xp.where(dz_nz, dz, 1.0)
        t = xp.where(dz_nz, -oz / dz_safe, 0.0)
        x = ox + t * dx
        y = oy + t * dy
        valid = dz_nz & (t >= 0.0)
        return SurfaceHit(t=t, x=x, y=y, valid=valid)


@dataclass(eq=False, kw_only=True)
class Sphere(Surface):
    """Spherical surface with signed radius of curvature ``R`` (``R=inf`` is flat)."""

    R: Node = np.inf

    @property
    def is_paraxial_exact(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.ROTATIONAL

    def height(self, x, y):
        surface = self if self._is_num else self.numeric()
        c = 1.0 / surface.R
        r2 = x * x + y * y
        s = _safe_sqrt(1.0 - c * c * r2)
        return (c * r2) / (1.0 + s)

    def normal(self, x, y):
        surface = self if self._is_num else self.numeric()
        c = 1.0 / surface.R
        r2 = x * x + y * y
        nz = _safe_sqrt(1.0 - c * c * r2) + 0.0 * (x + y)
        nx = -c * x + 0.0 * y
        ny = -c * y + 0.0 * x
        return xp.stack([nx, ny, nz], axis=-1)

    def curvature(self):
        surface = self if self._is_num else self.numeric()
        c = 1.0 / surface.R
        z = 0.0 * c
        return xp.stack([xp.stack([c, z]), xp.stack([z, c])])

    def intersect(self, origin, direction) -> SurfaceHit:
        surface = self if self._is_num else self.numeric()
        return _intersect_conic(1.0 / surface.R, 0.0, origin, direction)


@dataclass(eq=False, kw_only=True)
class Cylinder(Surface):
    """Cylindrical surface with radius ``R`` and generator along ``axis`` (``'x'`` or ``'y'``)."""

    R: Node = np.inf
    axis: Literal["x", "y"] = "y"

    def __post_init__(self):
        super().__post_init__()
        if self.axis not in ("x", "y"):
            raise ValueError(f"Cylinder axis must be 'x' or 'y', got {self.axis!r}.")

    @property
    def is_paraxial_exact(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        if self.axis == "y":
            return Symmetry.TRANSLATIONAL_Y | Symmetry.MIRROR_X
        return Symmetry.TRANSLATIONAL_X | Symmetry.MIRROR_Y

    def height(self, x, y):
        surface = self if self._is_num else self.numeric()
        c = 1.0 / surface.R
        u, v = (x, y) if self.axis == "y" else (y, x)
        u2 = u * u
        s = _safe_sqrt(1.0 - c * c * u2)
        return (c * u2) / (1.0 + s) + 0.0 * v

    def normal(self, x, y):
        surface = self if self._is_num else self.numeric()
        c = 1.0 / surface.R
        zero = 0.0 * (x + y)
        if self.axis == "y":
            nz = _safe_sqrt(1.0 - c * c * x * x) + zero
            return xp.stack([-c * x + zero, zero, nz], axis=-1)
        nz = _safe_sqrt(1.0 - c * c * y * y) + zero
        return xp.stack([zero, -c * y + zero, nz], axis=-1)

    def curvature(self):
        surface = self if self._is_num else self.numeric()
        c = 1.0 / surface.R
        z = 0.0 * c
        if self.axis == "y":
            return xp.stack([xp.stack([c, z]), xp.stack([z, z])])
        return xp.stack([xp.stack([z, z]), xp.stack([z, c])])

    def intersect(self, origin, direction) -> SurfaceHit:
        surface = self if self._is_num else self.numeric()
        return _intersect_cylinder(1.0 / surface.R, self.axis, origin, direction)


@dataclass(eq=False, kw_only=True)
class Conic(Surface):
    """Rotational conic surface parameterized by signed curvature ``c`` and conic constant ``kappa``."""

    c: Node = 0.0
    kappa: Node = 0.0

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.ROTATIONAL

    def height(self, x, y):
        surface = self if self._is_num else self.numeric()
        c = surface.c
        kappa = surface.kappa
        r2 = x * x + y * y
        s = _safe_sqrt(1.0 - (1.0 + kappa) * c * c * r2)
        return (c * r2) / (1.0 + s)

    def normal(self, x, y):
        surface = self if self._is_num else self.numeric()
        c = surface.c
        kappa = surface.kappa
        r2 = x * x + y * y
        s = _safe_sqrt(1.0 - (1.0 + kappa) * c * c * r2)
        inv_norm = 1.0 / _safe_sqrt(1.0 - kappa * c * c * r2)
        zero = 0.0 * (x + y)
        return xp.stack([(-c * x + zero) * inv_norm, (-c * y + zero) * inv_norm, (s + zero) * inv_norm], axis=-1)

    def curvature(self):
        surface = self if self._is_num else self.numeric()
        c = 1.0 * surface.c
        z = 0.0 * c
        return xp.stack([xp.stack([c, z]), xp.stack([z, c])])

    def intersect(self, origin, direction) -> SurfaceHit:
        surface = self if self._is_num else self.numeric()
        return _intersect_conic(surface.c, surface.kappa, origin, direction)


@dataclass(eq=False, kw_only=True)
class Asphere(Surface):
    """Even rotational asphere: conic ``(c, kappa)`` plus ``sum_i coeffs[i] * r^(2i + 4)``."""

    c: Node = 0.0
    kappa: Node = 0.0
    coeffs: tuple[Node, ...] = ()

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.ROTATIONAL

    def _sag_and_grad(self, x, y):
        c = self.c
        kappa = self.kappa
        r2 = x * x + y * y
        s = _safe_sqrt(1.0 - (1.0 + kappa) * c * c * r2)
        sag = (c * r2) / (1.0 + s)
        s_safe = xp.where(s > 0.0, s, 1.0)
        slope = xp.where(s > 0.0, c / s_safe, 0.0)
        if self.coeffs:
            poly = 0.0
            for coeff in reversed(self.coeffs):
                poly = poly * r2 + coeff
            sag = sag + r2 * r2 * poly

            dpoly = 0.0
            for i in range(len(self.coeffs) - 1, -1, -1):
                dpoly = dpoly * r2 + (2 * i + 4) * self.coeffs[i]
            slope = slope + r2 * dpoly

        hx = x * slope + 0.0 * y
        hy = y * slope + 0.0 * x
        return sag, hx, hy

    def height(self, x, y):
        surface = self if self._is_num else self.numeric()
        c = surface.c
        kappa = surface.kappa
        r2 = x * x + y * y
        s = _safe_sqrt(1.0 - (1.0 + kappa) * c * c * r2)
        sag = (c * r2) / (1.0 + s)
        if surface.coeffs:
            poly = 0.0
            for coeff in reversed(surface.coeffs):
                poly = poly * r2 + coeff
            sag = sag + r2 * r2 * poly
        return sag

    def normal(self, x, y):
        surface = self if self._is_num else self.numeric()
        _, hx, hy = surface._sag_and_grad(x, y)
        inv_norm = 1.0 / xp.sqrt(1.0 + hx * hx + hy * hy)
        nz = 0.0 * hx + 1.0
        return xp.stack([-hx * inv_norm, -hy * inv_norm, nz * inv_norm], axis=-1)

    def curvature(self):
        surface = self if self._is_num else self.numeric()
        c = 1.0 * surface.c
        z = 0.0 * c
        return xp.stack([xp.stack([c, z]), xp.stack([z, c])])

    def intersect(self, origin, direction) -> SurfaceHit:
        surface = self if self._is_num else self.numeric()
        ox = 1.0 * origin[..., 0]
        oy = 1.0 * origin[..., 1]
        oz = 1.0 * origin[..., 2]
        dx = 1.0 * direction[..., 0]
        dy = 1.0 * direction[..., 1]
        dz = 1.0 * direction[..., 2]

        t, _ = _solve_conic_raw(surface.c, surface.kappa, ox, oy, oz, dx, dy, dz)

        for _ in range(6):
            x = ox + t * dx
            y = oy + t * dy
            z = oz + t * dz
            sag, hx, hy = surface._sag_and_grad(x, y)
            f_val = z - sag
            ft = dz - hx * dx - hy * dy
            ft_nz = xp.abs(ft) > 1e-12
            ft_safe = xp.where(ft_nz, ft, 1.0)
            t = xp.where(ft_nz, t - f_val / ft_safe, t)

        x = ox + t * dx
        y = oy + t * dy
        z = oz + t * dz
        sag, hx, hy = surface._sag_and_grad(x, y)
        f_final = z - sag
        ft_final = dz - hx * dx - hy * dy
        r2 = x * x + y * y
        radicand = 1.0 - (1.0 + surface.kappa) * surface.c * surface.c * r2
        valid = (t >= 0.0) & (radicand >= 0.0) & (xp.abs(f_final) < 1e-7) & (xp.abs(ft_final) > 1e-12)
        return SurfaceHit(t=t, x=x, y=y, valid=valid)


def _zernike_sag_and_grad(x, y, c, kappa, radius, modes, coeffs, normalized):
    """Evaluate base conic plus Zernike sag ``h(x, y)`` and Cartesian derivatives ``(hx, hy)``."""
    r2 = x * x + y * y
    s = _safe_sqrt(1.0 - (1.0 + kappa) * c * c * r2)
    sag_conic = (c * r2) / (1.0 + s)
    s_safe = xp.where(s > 0.0, s, 1.0)
    slope = xp.where(s > 0.0, c / s_safe, 0.0)
    hx_conic = x * slope + 0.0 * y
    hy_conic = y * slope + 0.0 * x

    sag_z, hx_z, hy_z = zernike_modes_and_grad(
        modes, coeffs, x, y, radius, normalized=normalized
    )
    return sag_conic + sag_z, hx_conic + hx_z, hy_conic + hy_z


@dataclass(eq=False, kw_only=True, init=False)
class ZernikeSurface(Surface):
    """Freeform surface: optional conic ``(c, kappa)`` plus Zernike polynomials on pupil ``radius``."""

    radius: Node
    coeffs: tuple[Node, ...] = ()
    modes: tuple[tuple[int, int], ...] = ()
    c: Node = 0.0
    kappa: Node = 0.0
    normalized: bool = True

    def __init__(
        self,
        *,
        radius: Node | float,
        coeffs: Mapping[tuple[int, int], Any] | Sequence[tuple[int, int, Any]] | Sequence[Any] = (),
        modes: Sequence[tuple[int, int]] = (),
        c: Node | float = 0.0,
        kappa: Node | float = 0.0,
        normalized: bool = True,
        label: str | None = None,
    ) -> None:
        if isinstance(coeffs, Mapping):
            if modes:
                raise ValueError("Pass either a dict for coeffs or separate modes and coeffs, not both.")
            parsed_modes = tuple(validate_zernike_nm(n, m) for n, m in coeffs.keys())
            parsed_coeffs: tuple[Any, ...] = tuple(coeffs.values())
        elif isinstance(coeffs, (tuple, list)):
            if modes:
                parsed_modes = tuple(validate_zernike_nm(n, m) for n, m in modes)
                if len(coeffs) != len(parsed_modes):
                    raise ValueError(
                        f"coeffs length ({len(coeffs)}) must match modes length ({len(parsed_modes)})."
                    )
                parsed_coeffs = tuple(coeffs)
            elif len(coeffs) == 0:
                parsed_modes = ()
                parsed_coeffs = ()
            else:
                mode_list: list[tuple[int, int]] = []
                coeff_list: list[Any] = []
                for item in coeffs:
                    if not isinstance(item, (tuple, list)) or len(item) != 3:
                        raise TypeError(
                            "Each item in coeffs must be a (n, m, value) 3-tuple when modes is omitted."
                        )
                    n, m, val = item
                    mode_list.append(validate_zernike_nm(n, m))
                    coeff_list.append(val)
                parsed_modes = tuple(mode_list)
                parsed_coeffs = tuple(coeff_list)
        else:
            raise TypeError(
                f"coeffs must be a dict[(n, m), value] or sequence of (n, m, value), got {type(coeffs).__name__}."
            )

        if isinstance(radius, (bool, np.bool_)):
            raise TypeError(f"ZernikeSurface radius must be a positive finite real scalar, got bool ({radius!r}).")
        if isinstance(radius, ComplexParameter) or (
            isinstance(radius, (Complex, np.complexfloating)) and not isinstance(radius, (Real, np.floating, np.integer))
        ):
            raise TypeError(f"ZernikeSurface radius must be real, got complex ({radius!r}).")
        if not isinstance(radius, Node):
            if hasattr(radius, "shape") and getattr(radius, "shape", None) == () and hasattr(radius, "dtype"):
                r_arr = np.asarray(radius)
                if r_arr.dtype.kind == "b":
                    raise TypeError("ZernikeSurface radius must be real, got bool.")
                if r_arr.dtype.kind == "c":
                    raise TypeError("ZernikeSurface radius must be real, got complex.")
                radius_scalar = float(r_arr.item())
                if not math.isfinite(radius_scalar) or radius_scalar <= 0.0:
                    raise ValueError(f"ZernikeSurface radius must be finite and positive, got {radius!r}.")
            elif isinstance(radius, (Real, np.number)):
                radius_scalar = float(radius)
                if not math.isfinite(radius_scalar) or radius_scalar <= 0.0:
                    raise ValueError(f"ZernikeSurface radius must be finite and positive, got {radius!r}.")

        self.modes = parsed_modes
        self.normalized = bool(normalized)
        self.radius = radius
        self.coeffs = parsed_coeffs
        self.c = c
        self.kappa = kappa
        self._init_label(label)
        self.__post_init__()

    def __post_init__(self):
        super().__post_init__()
        if not self._is_num and isinstance(self.radius, InputNode) and self.radius.node is not None:
            self.require(self.radius > 0)

    @property
    def is_planar(self) -> bool:
        return False

    @property
    def is_paraxial_exact(self) -> bool:
        return False

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.NONE

    def _sag_and_grad(self, x, y):
        return _zernike_sag_and_grad(
            x, y, self.c, self.kappa, self.radius, self.modes, self.coeffs, self.normalized
        )

    def height(self, x, y):
        surface = self if self._is_num else self.numeric()
        sag, _, _ = surface._sag_and_grad(x, y)
        return sag

    def gradient(self, x, y):
        """Return exact analytical Cartesian slopes ``(dh/dx, dh/dy)``."""
        surface = self if self._is_num else self.numeric()
        _, hx, hy = surface._sag_and_grad(x, y)
        return hx, hy

    def normal(self, x, y):
        surface = self if self._is_num else self.numeric()
        _, hx, hy = surface._sag_and_grad(x, y)
        inv_norm = 1.0 / xp.sqrt(1.0 + hx * hx + hy * hy)
        nz = 0.0 * hx + 1.0
        return xp.stack([-hx * inv_norm, -hy * inv_norm, nz * inv_norm], axis=-1)

    def curvature(self):
        surface = self if self._is_num else self.numeric()
        hxx = 1.0 * surface.c
        hyy = 1.0 * surface.c
        hxy = 0.0 * surface.c
        inv_r2 = 1.0 / (surface.radius * surface.radius)
        for (n, m), coeff in zip(surface.modes, surface.coeffs):
            if n < 2 or abs(m) not in (0, 2):
                continue
            norm = zernike_norm(n, m) if surface.normalized else 1.0
            if m == 0:
                c1 = float(_radial_poly_coeffs(n, 0)[-2])
                d2 = 2.0 * c1 * norm * coeff * inv_r2
                hxx = hxx + d2
                hyy = hyy + d2
            elif m == 2:
                c0 = float(_radial_poly_coeffs(n, 2)[-1])
                d2 = 2.0 * c0 * norm * coeff * inv_r2
                hxx = hxx + d2
                hyy = hyy - d2
            else:
                c0 = float(_radial_poly_coeffs(n, 2)[-1])
                d2 = 2.0 * c0 * norm * coeff * inv_r2
                hxy = hxy + d2
        return xp.stack([xp.stack([hxx, hxy]), xp.stack([hxy, hyy])])

    def intersect(self, origin, direction, *, allow_backward: bool = False) -> SurfaceHit:
        surface = self if self._is_num else self.numeric()
        ox = 1.0 * origin[..., 0]
        oy = 1.0 * origin[..., 1]
        oz = 1.0 * origin[..., 2]
        dx = 1.0 * direction[..., 0]
        dy = 1.0 * direction[..., 1]
        dz = 1.0 * direction[..., 2]

        ox_p = _stop_gradient(ox)
        oy_p = _stop_gradient(oy)
        oz_p = _stop_gradient(oz)
        dx_p = _stop_gradient(dx)
        dy_p = _stop_gradient(dy)
        dz_p = _stop_gradient(dz)
        c_p = _stop_gradient(surface.c)
        kappa_p = _stop_gradient(surface.kappa)
        radius_p = _stop_gradient(surface.radius)
        coeffs_p = tuple(_stop_gradient(v) for v in surface.coeffs)

        t_p, _ = _solve_conic_raw(c_p, kappa_p, ox_p, oy_p, oz_p, dx_p, dy_p, dz_p)
        for _ in range(8):
            xp_cur = ox_p + t_p * dx_p
            yp_cur = oy_p + t_p * dy_p
            zp_cur = oz_p + t_p * dz_p
            sag_p, hx_p, hy_p = _zernike_sag_and_grad(
                xp_cur, yp_cur, c_p, kappa_p, radius_p, surface.modes, coeffs_p, surface.normalized
            )
            f_p = zp_cur - sag_p
            ft_p = dz_p - hx_p * dx_p - hy_p * dy_p
            ft_nz = xp.abs(ft_p) > 1e-12
            ft_safe = xp.where(ft_nz, ft_p, 1.0)
            t_p = xp.where(ft_nz, t_p - f_p / ft_safe, t_p)

        def _res_ft(t_val, x0, y0, z0, vx, vy, vz):
            xh = x0 + t_val * vx
            yh = y0 + t_val * vy
            zh = z0 + t_val * vz
            sag, hx, hy = surface._sag_and_grad(xh, yh)
            return zh - sag, vz - hx * vx - hy * vy

        t = _implicit_polish_2(t_p, ox, oy, oz, dx, dy, dz, _res_ft)
        x = ox + t * dx
        y = oy + t * dy
        z = oz + t * dz
        sag_f, hx_f, hy_f = surface._sag_and_grad(x, y)
        f_final = z - sag_f
        ft_final = dz - hx_f * dx - hy_f * dy
        r2 = x * x + y * y
        radicand = 1.0 - (1.0 + surface.kappa) * surface.c * surface.c * r2
        valid = (radicand >= 0.0) & (xp.abs(f_final) < 1e-7) & (xp.abs(ft_final) > 1e-12)
        if not allow_backward:
            valid = valid & (t >= 0.0)
        return SurfaceHit(t=t, x=x, y=y, valid=valid)
