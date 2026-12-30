# Declaring a system

A design consists of a **source**, the light entering the system, and a sequence of
**elements** along the optical axis. A `System` collects them, together with the
requirements the design must meet. Declaring computes nothing: it only describes the
design, which [`build()`](building.md) later checks and compiles.

## Sources

The source is the light at the start of the system, `z = 0`. Diffractix provides
light states spanning geometric, paraxial, modal, and wave-optics models:

| State | Describes | Typical construction |
| --- | --- | --- |
| `Ray` | one 3D ray: position `(x, y, z)` and unit direction `(dx, dy, dz)` | `Ray.from_angle(x=1 * mm, theta=0.0, wavelength=633 * nm)` |
| `RayBundle` | many 3D rays traced together | `RayBundle.parallel(radius=2 * mm, count=11, wavelength=633 * nm)` |
| `GaussianBeam` | a 4×4 general astigmatic Gaussian beam | `GaussianBeam.from_waist(w0=0.5 * mm, wavelength=633 * nm)` |
| `PlaneWave` | a monochromatic plane wave `(kx, ky)` | `PlaneWave(kx=0.0, ky=0.0, wavelength=633 * nm)` |
| `MomentBeam` | an $M^2$ beam via 4×4 second-moment covariance `V` | `MomentBeam.from_m2(w0=0.5 * mm, M2=1.5, wavelength=1064 * nm)` |
| `ModalBeam` | HG or LG transverse modal superposition | `ModalBeam(coeffs=[[1.0]], qx=..., qy=..., wavelength=633 * nm)` |
| `Beamlets` | coherent Gaussian beamlet decomposition | `Beamlets.from_gaussian_lattice(...)` |
| `Field` | a sampled 2D transverse wave field | `Field(beam, samples=128)` |

A Gaussian beam can also be created from its complex beam parameter
(`GaussianBeam.from_q`), its radius and curvature (`GaussianBeam.from_w_and_R`), its
divergence (`from_divergence`), or a fiber's mode (`from_fiber_tip`). A ray bundle can
be parallel (`RayBundle.parallel`), a 2D rectangular grid (`RayBundle.grid`),
converging (`RayBundle.converging`), or built from arrays `X` and `d`.

A linear system has one source, passed as `System(source=...)` or set later with
`system.set_source(...)`. Multi-source and multi-branch graph topologies use
`system.add_source(...)` and `system.connect(...)`.

## Elements

An element transforms the light through one or more physical representations (paraxial
ABCD matrices, phase gradients, Jones matrices, or 2D field masks), and may have a
length or surface geometry. All elements take keyword arguments and an optional `label`,
which names them in printed summaries and error messages.

| Element | Effect |
| --- | --- |
| `Space(d=...)` | free propagation over a distance `d` |
| `ThinLens(f=...)` | an ideal thin lens with focal length `f` |
| `CylindricalLens(f=..., axis=...)` | a cylindrical lens focusing along one transverse axis |
| `Mirror(R=...)` | a flat or curved mirror; the path is unfolded, so light keeps travelling in `+z` |
| `Interface(n1=..., n2=..., R=...)` | refraction from index `n1` into `n2` at a flat or curved surface |
| `BeamSplitter(R=..., phase=...)` | unitary 4-port beam splitter / combiner for graph topologies |
| `GRIN(d=..., g=..., n=...)` | a gradient-index medium |
| `Aperture(radius=...)` | a hard circular or rectangular aperture |
| `GaussianAperture(a=...)` | a soft aperture with Gaussian transmission |
| `Filter(transmission=...)` | a uniform amplitude/phase filter |
| `Grating(period=..., order=...)` | a periodic diffraction grating |
| `Polarizer(angle=...)`, `Retarder(retardance=..., angle=...)`, `Jones(matrix=...)` | polarization optics |
| `Plane()` | a named position that leaves the light unchanged, useful to read the light there |
| `ABCD(A=..., B=..., C=..., D=...)` | any element given by its matrix, also from an array with `ABCD.from_matrix` |

## Composites

A **composite** is a group of elements used as one: `Slab` (a block of material),
`ThickLens`, `Telescope` (two lenses, `f1 + f2` apart), `FourF` (a 4f relay), and
`Coating` (a multilayer thin-film stack). Its parts are available as attributes, so you
can read the light at each one, or constrain them:

```python
from diffractix import Ray, System, Telescope
from diffractix.units import mm

telescope = Telescope(f1=50 * mm, f2=100 * mm, label="Expander")
print(telescope.lens1.label, telescope.space.label, telescope.lens2.label)
```

```text title="Output"
Expander_L1 Expander_Drift Expander_L2
```

The build replaces a composite by its parts, but results can be looked up for the
composite's parts as for any other element. To write your own composite, subclass
`CompositeElement`; its API page shows how.

## Arranging elements

Elements are placed one after another along the axis in the order you give them. You
can do this in two ways, and mix them.

**In sequence.** Pass the elements in order, with explicit `Space` elements between
them. Each element starts where the previous one ends:

```python
from diffractix import Plane, Space, ThinLens
from diffractix.units import nm

lens = ThinLens(f=100 * mm)
image = Plane(label="Image")
system = System(Space(d=50 * mm), lens, Space(d=100 * mm), image,
                source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=633 * nm))
```

**By position.** Add an element at an absolute position `z` (or 2D pose `x, z, angle`,
relative distance `d`, or 3D `Frame`). The build fills each gap with a `Space`:

```python
system = System(source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=633 * nm))
system.add(lens, z=50 * mm)
system.add(image, z=150 * mm)
```

By default `z` is the position of the element's front. With `at="center"` or
`at="back"` it refers to the middle or the back instead; for a composite, `at` can also
be one of its parts. An element placed before the end of the previous one is an
error, and the build names the call that placed it.

The same element object may appear more than once, for example a lens passed twice in
a folded design. Each appearance is a separate stage of the simulation, and results
tell them apart by [occurrence](results.md#looking-up-the-light).

## Media and refractive index

The light always travels in some medium. Its refractive index starts at the source's
index, which defaults to the system's **ambient index** (`System(ambient_n=...)`,
default 1). An element without an index of its own inherits the medium it is in; a
`Space(d=...)` without `n` propagates in the current medium.

An `Interface` changes the medium from `n1` to `n2`. A `Slab` or `ThickLens` contains
its own interfaces, so it enters its material and returns to the surrounding medium
on its own. When an element declares an index that does not match the medium the light
is in, the build fails, or, if the indices are variable, adds a constraint that they
match.

## Requirements

A requirement is a constraint that is part of the design, such as a minimum distance
or a maximum focal length. Attach it to the system, or to an element:

```python
system.require(lens.f >= 80 * mm, label="Minimum focal length")
```

Requirements, and how they are checked, are covered in
[Parameters and expressions](parameters.md#requirements).

## Printing a design

`print(system)` shows the declared design: every placement, its parameters (marked as
variable, fixed or an expression) and the requirements. After the build,
`print(simulation)` shows the resolved layout with absolute positions and the
generated spaces.
