"""Spatial symmetry flags for surfaces, operators, and optical states."""

from enum import Flag


class Symmetry(Flag):
    """Bitwise spatial symmetry flags.

    Composite flags include their implied lower symmetries so bitwise
    intersection (``a & b``) and containment checks (``a in b``) hold
    directly:

    - ``ROTATIONAL`` implies ``MIRROR_X | MIRROR_Y``
    - ``TRANSLATIONAL_X`` implies ``MIRROR_X | SEPARABLE``
    - ``TRANSLATIONAL_Y`` implies ``MIRROR_Y | SEPARABLE``
    - ``UNIFORM`` is the union of all symmetries, so ``(s & UNIFORM) == s``
    """

    NONE            = 0
    MIRROR_X        = 1 << 0    # even under x -> -x
    MIRROR_Y        = 1 << 1    # even under y -> -y
    SEPARABLE       = 1 << 2    # factors into f(x) * g(y)
    ROTATIONAL      = (1 << 3) | MIRROR_X | MIRROR_Y
    TRANSLATIONAL_X = (1 << 4) | MIRROR_X | SEPARABLE
    TRANSLATIONAL_Y = (1 << 5) | MIRROR_Y | SEPARABLE
    # Bitwise union so (beam_sym & UNIFORM) == beam_sym
    UNIFORM         = ROTATIONAL | TRANSLATIONAL_X | TRANSLATIONAL_Y | SEPARABLE
