# Diffractix documentation export

Published documentation, combined in the navigation order from `zensical.toml`. Links point to the published site.

### Diffractix

Trace rays and Gaussian beams through an optical system in Python. See where
the light lands, then use an optimizer to find lens positions, focal lengths,
or other values that meet your design goals.

Diffractix uses a single optical axis and the small-angle approximation.
The [optical model](https://jkkdy.github.io/diffractix/guide/overview/#the-optical-model) explains how it
represents light and optical elements.

### Installation {#installation}

Diffractix needs Python 3.11 or newer.

```bash
pip install diffractix
```

### Trace a ray {#quick-start}

Start with a ray 10 mm above the optical axis and parallel to it. Put a lens
at 100 mm and an image plane at 200 mm. Diffractix fills the gaps between
these positions with spaces when you build the system.

```python
from diffractix import Plane, Ray, System, ThinLens
from diffractix.units import mm

ray = Ray.from_angle(x=10 * mm, theta=0.0, wavelength=1064e-9)
lens = ThinLens(f=200 * mm).variable(f=(50 * mm, 500 * mm))
image_plane = Plane(label="Image plane")

system = System(source=ray)
system.add(lens, z=100 * mm)
system.add(image_plane, z=200 * mm)
simulation = system.build()

result = simulation.run()
print(f"Image height: {result[image_plane].after.x / mm:.1f} mm")
```

Output
```text
Image height: 5.0 mm
```

`result[image_plane].after.x` gives the ray height after the image plane.
The ray is still above the axis.

### Choose a focal length {#choose-a-focal-length}

The lens starts at 200 mm. Marking it variable before the build lets the solver
choose a focal length between 50 and 500 mm. Set a target of zero for the ray
height at the image plane. A scale of 10 mm gives a residual of one in magnitude
when the ray misses the target by 10 mm. Use `simulation.symbolic` to refer to
the ray height as the solver varies the focal length.

```python
from diffractix import Solver

sim = simulation.symbolic
solver = Solver(simulation)
solver.target(value=sim[image_plane].after.x, target=0.0, scale=10 * mm)
solution = solver.solve()

print(f"Focal length: {solution.value(lens.f) / mm:.1f} mm")
```

Output
```text
Focal length: 100.5 mm
```

The solved focal length is close to the 100 mm distance from the lens to the image plane
(a ray is not limited to small angles, so it is not exactly that).
[Focus a ray](https://jkkdy.github.io/diffractix/examples/focus-a-ray/) shows the ray path before and after the solve.

### Where to go next {#where-to-go-next}

- [How Diffractix works](https://jkkdy.github.io/diffractix/guide/overview/) explains the whole workflow on one page.
  Start here.
- The guide then goes through each step in detail:
  [declaring a system](https://jkkdy.github.io/diffractix/guide/declaring/),
  [parameters and expressions](https://jkkdy.github.io/diffractix/guide/parameters/),
  [building](https://jkkdy.github.io/diffractix/guide/building/),
  [running and reading results](https://jkkdy.github.io/diffractix/guide/results/),
  [solving](https://jkkdy.github.io/diffractix/guide/solving/) and
  [backends](https://jkkdy.github.io/diffractix/guide/backends/).
- The [API reference](https://jkkdy.github.io/diffractix/api/) documents every public class and function.
- The [examples](https://jkkdy.github.io/diffractix/examples/) are complete
  designs: beam focusing, a beam expander, fiber mode matching and more.

### Optional packages {#optional-packages}

The base install uses Autograd for derivatives and NLopt for optimization.
Install `diffractix[jax]` or `diffractix[casadi]` for an optional backend, and
`diffractix[plot]` for plotting. Install `diffractix[scipy]` for SciPy's
optimizers and HiGHS affine analysis, or `diffractix[ipopt]` for IPOPT.
`diffractix[all-solvers]` installs both extras.
The [backends guide](https://jkkdy.github.io/diffractix/guide/backends/) explains how to choose a numerical backend.

## Guide

### How Diffractix works

Diffractix answers two questions about a paraxial optical system: where does the light
go, and which design makes it go where you want? It answers the first by propagating a
ray, a ray bundle or a Gaussian beam through the system with ABCD matrices. It answers
the second with gradient-based optimization over the parameters you mark as variable.

This page gives the whole picture. The pages that follow go into each part in detail.

### From design to results {#the-four-steps}

Declare the design, build it once, then run it to see how the light propagates.
If you want to choose parameter values to meet a goal, pass the built simulation
to a solver.

| Step | You write | You get |
| --- | --- | --- |
| Declare | elements, a source, parameters and requirements, collected in a `System` | a description of the design |
| Build | `system.build()` | a `Simulation`: the design compiled into a function of the variables |
| Run | `simulation.run()` | a `SimulationResult`: the light before and after every element |
| Solve (optional) | objectives and constraints on a `Solver`, then `solver.solve()` | a `Solution`: the optimized variables and a report |

The build checks the design and prepares it for repeated runs. The solver runs
the same simulation with different values. It returns the values it found in a
`Solution` and leaves the declared design unchanged.

### An example {#an-example}

Focus a Gaussian beam that starts at a waist radius of 0.75 mm. The goal is a
30 µm waist at a workpiece 150 mm from the source. A lens sits between the two.
Its position and focal length can vary. It must stay at least 50 mm from the
workpiece.

**Declare** the source, the elements in order along the axis, and the requirement:

```python
from diffractix import GaussianBeam, Plane, Solver, Space, System, ThinLens, units
from diffractix.units import mm, nm, um

source = GaussianBeam.from_waist(w0=0.75 * mm, wavelength=1064 * nm)
gap = Space(d=60 * mm, label="Gap").variable(d=(40 * mm, 100 * mm))
lens = ThinLens(f=45 * mm, label="Lens").variable(f=(35 * mm, 110 * mm))
working = Space(d=150 * mm - gap.d, label="Working distance")
workpiece = Plane(label="Workpiece")

system = System(gap, lens, working, workpiece, source=source)
system.require(working.d >= 50 * mm)
```

The working distance is not a number but an expression, `150 * mm - gap.d`. Whatever
value the optimizer gives the gap, the workpiece stays at 150 mm.

**Build** the system and **run** it with the starting values:

```python
simulation = system.build()
result = simulation.run()
print("Spot radius:", units.format(result[workpiece].after.w, um))
```

Output
```text
Spot radius: 750.1 um
```

**Solve** for a 30 um spot radius, with the beam's waist on the workpiece:

```python
sim = simulation.symbolic
solver = Solver(simulation)
solver.target(value=sim[workpiece].after.w, target=30 * um)
solver.target(value=sim[workpiece].after.z0, target=0.0, scale=1 * mm)
solution = solver.solve()

print("Gap:", units.format(solution.value(gap.d), mm))
print("Focal length:", units.format(solution.value(lens.f), mm, digits=3))
print("Spot radius:", units.format(solution.run()[workpiece].after.w, um))
```

Output
```text
Gap: 83.54 mm
Focal length: 66.4 mm
Spot radius: 30 um
```

### The optical model {#the-optical-model}

Light is described by a **state** at one position on the optical axis: a `Ray` (a
height and an angle), a `RayBundle` (many rays) or a `GaussianBeam` (its complex beam
parameter `q`). An **element** transforms a state with its ABCD matrix: a `Space`
propagates it, a `ThinLens` focuses it, an `Interface` refracts it into another medium.
A **composite**, such as a `Telescope` or a `ThickLens`, is a group of elements used as
one.

A system is a single sequence of elements along one axis, starting at the source.
Running it applies each element in turn and records the state before and after every
element. All values are in SI units; `diffractix.units` provides constants such as
`mm` to write them readably.

### Parameters and the graph {#parameters-and-the-graph}

Real scalar fields such as a lens focal length can be **parameters**. The solver
can change them only if you mark them variable. You can also set bounds.
Arithmetic on parameters, such as `150 * mm - gap.d`, builds an **expression**, and a comparison,
such as `working.d >= 50 * mm`, builds a **constraint**. Diffractix records these as a
graph of operations instead of computing them straight away.

The graph is what makes the build step possible. When you call `build()`, Diffractix
reads the graph once and:

- gives each variable parameter one entry in a vector, `theta`. The optimizer only sees
  `theta`, so a relation such as the working distance holds by construction;
- turns fixed parameters into constants and checks every constraint that no longer
  depends on a variable. A violated one fails the build with an error that names it,
  before any optimization starts;
- compiles the propagation, and later the objectives and constraints, into programs
  that evaluate quickly and that the backend can differentiate.

The build rejects fixed requirements that cannot hold. The solver checks
requirements that depend on the variables as it searches for a solution.

### Numbers and expressions in results {#numbers-and-expressions-in-results}

`simulation.run()` returns numerical values, such as the beam radius at the workpiece.
`simulation.symbolic` has the same structure, but returns expressions:
`sim[workpiece].after.w` is the beam radius at the workpiece as a function of `theta`.
Objectives and constraints are made from these expressions. A function of the result,
such as `lambda sim: sim[workpiece].after.w`, works as well; Diffractix turns it into
an expression where it can.

### Derivatives and backends {#derivatives-and-backends}

Optimization needs derivatives of the objectives and constraints with respect to
`theta`. Diffractix computes them by automatic differentiation, with Autograd, JAX, or
CasADi. Autograd is included in the base install. JAX and CasADi are available
as separate extras.

### Where to go next {#where-to-go-next}

- [Declaring a system](https://jkkdy.github.io/diffractix/guide/declaring/): elements, composites, sources and placement.
- [Parameters and expressions](https://jkkdy.github.io/diffractix/guide/parameters/): variables, bounds, shared and derived
  values, requirements.
- [Building](https://jkkdy.github.io/diffractix/guide/building/): what `build()` checks and produces.
- [Running and reading results](https://jkkdy.github.io/diffractix/guide/results/): looking up states, plotting.
- [Solving](https://jkkdy.github.io/diffractix/guide/solving/): objectives, constraints, optimizers and the solution.
- [Backends](https://jkkdy.github.io/diffractix/guide/backends/): choosing a numerical backend and writing custom code.

### Declaring a system

A design consists of a **source**, the light entering the system, and a sequence of
**elements** along the optical axis. A `System` collects them, together with the
requirements the design must meet. Declaring computes nothing: it only describes the
design, which [`build()`](https://jkkdy.github.io/diffractix/guide/building/) later checks and compiles.

### Sources {#sources}

The source is the light at the start of the system, `z = 0`. Diffractix has three kinds
of light state:

| State | Describes | Typical construction |
| --- | --- | --- |
| `Ray` | one ray: height `x` [m] and angle `theta` [rad] | `Ray.from_angle(x=1 * mm, theta=0.0, wavelength=1064e-9)` |
| `RayBundle` | many rays traced together | `RayBundle.parallel(radius=2 * mm, count=11)` |
| `GaussianBeam` | a fundamental Gaussian beam, by its complex beam parameter `q` | `GaussianBeam.from_waist(w0=0.5 * mm, wavelength=633 * nm)` |

A Gaussian beam can also be created from its radius and curvature
(`GaussianBeam.from_w_and_R`), its divergence (`from_divergence`) or a fiber's mode
(`from_fiber_tip`). A ray bundle can be parallel (`RayBundle.parallel`), converging
(`RayBundle.converging`), or built from arrays of heights and angles.

A system has exactly one source, passed as `System(source=...)` or set later with
`system.set_source(...)`.

### Elements {#elements}

An element changes the light by its ray-transfer (ABCD) matrix, and may have a length.
All elements take keyword arguments and an optional `label`, which names them in
printed summaries and error messages.

| Element | Effect |
| --- | --- |
| `Space(d=...)` | free propagation over a distance `d` |
| `ThinLens(f=...)` | an ideal thin lens with focal length `f` |
| `Mirror(R=...)` | a flat or curved mirror; the path is unfolded, so light keeps travelling in `+z` |
| `Interface(n1=..., n2=..., R=...)` | refraction from index `n1` into `n2` at a flat or curved surface |
| `GRIN(d=..., g=..., n=...)` | a gradient-index medium |
| `GaussianAperture(a=...)` | a soft aperture with Gaussian transmission |
| `Plane()` | a named position that leaves the light unchanged, useful to read the light there |
| `ABCD(A=..., B=..., C=..., D=...)` | any element given by its matrix, also from an array with `ABCD.from_matrix` |

### Composites {#composites}

A **composite** is a group of elements used as one: `Slab` (a block of material),
`ThickLens`, `Telescope` (two lenses, `f1 + f2` apart) and `FourF` (a 4f relay). Its
parts are available as attributes, so you can read the light at each one, or constrain
them:

```python
from diffractix import Ray, System, Telescope
from diffractix.units import mm

telescope = Telescope(f1=50 * mm, f2=100 * mm, label="Expander")
print(telescope.lens1.label, telescope.space.label, telescope.lens2.label)
```

Output
```text
Expander_L1 Expander_Drift Expander_L2
```

The build replaces a composite by its parts, but results can be looked up for the
composite's parts as for any other element. To write your own composite, subclass
`CompositeElement`; its API page shows how.

### Arranging elements {#arranging-elements}

Elements are placed one after another along the axis in the order you give them. You
can do this in two ways, and mix them.

**In sequence.** Pass the elements in order, with explicit `Space` elements between
them. Each element starts where the previous one ends:

```python
from diffractix import Plane, Space, ThinLens

lens = ThinLens(f=100 * mm)
image = Plane(label="Image")
system = System(Space(d=50 * mm), lens, Space(d=100 * mm), image,
                source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=1064e-9))
```

**By position.** Add an element at an absolute position `z`. The build fills each gap
with a `Space`:

```python
system = System(source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=1064e-9))
system.add(lens, z=50 * mm)
system.add(image, z=150 * mm)
```

By default `z` is the position of the element's front. With `at="center"` or
`at="back"` it refers to the middle or the back instead; for a composite, `at` can also
be one of its parts. An element placed before the end of the previous one is an
error, and the build names the call that placed it.

The same element object may appear more than once, for example a lens passed twice in
a folded design. Each appearance is a separate stage of the simulation, and results
tell them apart by [occurrence](https://jkkdy.github.io/diffractix/guide/results/#looking-up-the-light).

### Media and refractive index {#media-and-refractive-index}

The light always travels in some medium. Its refractive index starts at the source's
index, which defaults to the system's **ambient index** (`System(ambient_n=...)`,
default 1). An element without an index of its own inherits the medium it is in; a
`Space(d=...)` without `n` propagates in the current medium.

An `Interface` changes the medium from `n1` to `n2`. A `Slab` or `ThickLens` contains
its own interfaces, so it enters its material and returns to the surrounding medium
on its own. When an element declares an index that does not match the medium the light
is in, the build fails, or, if the indices are variable, adds a constraint that they
match.

### Requirements {#requirements}

A requirement is a constraint that is part of the design, such as a minimum distance
or a maximum focal length. Attach it to the system, or to an element:

```python
system.require(lens.f >= 80 * mm, label="Minimum focal length")
```

Requirements, and how they are checked, are covered in
[Parameters and expressions](https://jkkdy.github.io/diffractix/guide/parameters/#requirements).

### Printing a design {#printing-a-design}

`print(system)` shows the declared design: every placement, its parameters (marked as
variable, fixed or an expression) and the requirements. After the build,
`print(simulation)` shows the resolved layout with absolute positions and the
generated spaces.

### Parameters and expressions

Every number in a design, such as a focal length, a distance or a ray's height, is a
**parameter**. Parameters are what the optimizer can change. Arithmetic on them builds
**expressions**, and comparisons build **constraints**. Together they form a graph that
the [build](https://jkkdy.github.io/diffractix/guide/building/) turns into a function of the variable parameters.

### Fixed and variable parameters {#fixed-and-variable-parameters}

A parameter is fixed unless you mark it variable. An element's parameters are its
attributes; mark them variable on the element, by name, with optional bounds:

```python
from diffractix import Parameter, Ray, Space, System, ThinLens
from diffractix.units import mm

lens = ThinLens(f=100 * mm).variable(f=(50 * mm, 200 * mm))
print(lens.f.value, lens.f.is_variable, lens.f.bounds)
```

Output
```text
0.1 True (0.05, 0.2)
```

`lens.variable("f")` marks `f` variable without changing its bounds,
`lens.f.variable(bounds=(...))` does the same through the parameter itself, and
`lens.fixed("f")` fixes it again. Bounds are a `(lower, upper)` pair; a `None` end keeps
the current bound, which is unbounded by default. The starting value must lie within
the bounds.

Light states have parameters too. A ray's `x`, `theta` and `n` and a Gaussian beam's
`q`, wavelength and index can all vary. A ray bundle's arrays of heights and angles
stay fixed.

### Complex parameters {#complex-parameters}

A `ComplexParameter` stores a real and an imaginary `Parameter`. Use a pair of
intervals `((real_lower, real_upper), (imag_lower, imag_upper))` to bound them.
For a Gaussian beam's `q`, use a positive lower bound on the imaginary part so
the optimizer evaluates valid beam states.

```python
from diffractix import ComplexParameter, GaussianBeam

q = ComplexParameter(0.02 + 0.04j, name="source_q")
q.variable(bounds=((-0.1, 0.1), (0.01, 0.2)))
beam = GaussianBeam.from_q(q, wavelength=1e-6, n=1)
simulation = System(Space(d=0.03), source=beam).build()
guess = simulation.initial_values
guess[q] = 0.01 + 0.03j
print(guess[q])
print(guess.values.tolist())
```

Output
```text
(0.01+0.03j)
[0.01, 0.03]
```

Pass a `ComplexParameter` to `GaussianBeam.from_q(q, ...)` when you want `q` to vary.
Assigning `q.real = 0.01` or `q.imag = 0.06` updates the existing component's value
and keeps its bounds and variable status. On the beam itself, `beam.q` is a derived
property; `beam.numeric().q` and `simulation.run().initial.q` are numerical values.
Use `GaussianBeam.numerical_type()` when constructing a numerical state from
backend tracers inside a differentiated function.

Both components have entries in theta and `simulation.parameter_data`.
`simulation.grouped_parameter_data` shows the pair together for display.
`solution.value(q)` returns the solved complex value. To write real objectives
or constraints on a complex expression, use its `.real` or `.imag` part, or
`abs(expression)` for its magnitude.

### Shared parameters {#shared-parameters}

To use one value in several places, create a `Parameter` and pass it where a number is
expected. It is one design variable, wherever it appears:

```python
gap = Parameter(20 * mm, name="gap").variable(bounds=(5 * mm, 50 * mm))
system = System(Space(d=gap), ThinLens(f=100 * mm), Space(d=gap),
                source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=1064e-9))
print(len(system.build().parameter_data))
```

Output
```text
1
```

### Expressions {#expressions}

Arithmetic on parameters gives an expression: a value that is computed from other
values. An expression can be passed wherever a number is expected:

```python
distance = Space(d=2 * gap + 10 * mm)
print(distance.d)
print(distance.d.evaluate())
```

Output
```text
((2 * gap=0.02[V]) + 0.01)
0.05
```

The printed form shows each parameter with its current value, marked `[V]` if it is
variable and `[F]` if it is fixed. The distance is not a design variable of its own:
it follows `gap`. This is how you express relations in a design, such as a total
length that must stay constant, or two lenses that must have the same focal length.

Expressions support the arithmetic operators, `abs`, and methods such as `sqrt()`,
`exp()`, `sin()`, `maximum()` and `minimum()`. NumPy functions such as `np.sqrt` and
`np.abs` work on them as well.

An expression has no truth value, because its value is not known until the design is
evaluated: `if lens.f > 0:` raises a `SymbolicControlFlowError`. Use
`expression.evaluate()` to compute its current value, or turn the condition into a
requirement.

### Requirements {#requirements}

A comparison of expressions is a constraint. Attach it to the system or to an element
with `require`, so it becomes part of the design:

```python
lens = ThinLens(f=100 * mm, label="Lens").variable(f=(50 * mm, 200 * mm))
lens.require(lens.f >= 2 * gap, label="Focal length")
```

The comparisons `<=`, `>=` and `==` are supported; give each side of a range as its
own comparison, since a chained comparison such as `a < x < b` is not. Requirements on
results, such as a maximum beam radius at some element, are added to the solver
instead; see [Solving](https://jkkdy.github.io/diffractix/guide/solving/).

The build checks every requirement. One that depends on a variable parameter is
handed to the optimizer, and may be violated by the starting values. One that does not
is checked once: if it holds it is dropped, and if it does not the build fails with an
error that names it. A design with a contradiction in its fixed values therefore never
reaches the optimizer.

Some requirements are added for you. Every `Space` requires `d >= 0`, every source
requires a positive refractive index (and a Gaussian beam a positive wavelength and
positive imaginary part of `q`), and
generated gaps must not be negative.

### Values provided by the system {#values-provided-by-the-system}

A few values are not set on an element but provided by the system at build: the
ambient refractive index, and the source's wavelength, which a `GaussianAperture` uses.
These are `Symbol`s, placeholders that the build replaces with the system's values.
You rarely need them directly; `System.bind` sets a value for your own symbols.

### Building a simulation

`system.build()` turns a declared design into a `Simulation`. The build checks the
design, resolves everything that is known before any optimization, and compiles the
rest into a function of the variable parameters. Running and solving then start from
the Simulation and never repeat this work.

### What the build does {#what-the-build-does}

In order, the build:

1. checks that the system has a source and valid elements;
2. replaces composites by their parts and resolves absolute positions, inserting a
   `Space` for each gap;
3. follows the refractive index along the path, and checks that each element matches
   the medium it is in;
4. collects the variable parameters into the vector `theta`;
5. compiles the propagation and the requirements, replacing fixed parameters by
   constants and the system's symbols by their values;
6. checks the requirements that no longer depend on a variable, and drops the ones
   that hold.

Any problem found along the way raises an error that names the element, placement or
requirement involved, and for a placement the line of code that added it.

### The variable vector theta {#the-variable-vector-theta}

`theta` is the vector of all variable parameters, one entry for each. A parameter used
in several places has one entry, and an expression has none, since it is computed from
its parameters. `theta` is the only input of the simulation, and what the optimizer
changes.

`simulation.parameter_data` describes the entries in their order, with each one's
name, starting value and bounds:

```python
from diffractix import Plane, Ray, Space, System, ThinLens
from diffractix.units import mm

gap = Space(d=50 * mm, label="Gap").variable(d=(10 * mm, 100 * mm))
lens = ThinLens(f=100 * mm, label="Lens").variable(f=(50 * mm, 200 * mm))
image = Plane(label="Image")
system = System(gap, lens, Space(d=100 * mm), image, source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=1064e-9))

simulation = system.build()
for entry in simulation.parameter_data:
    print(entry.parameter_index, entry.name, entry.value, entry.lower_bound, entry.upper_bound)
```

Output
```text
0 d 0.05 0.01 0.1
1 f 0.1 0.05 0.2
```

Do not rely on a particular order. To set values, use `simulation.initial_values`,
which is indexed by parameter instead of position; see
[Running and reading results](https://jkkdy.github.io/diffractix/guide/results/#running-with-other-values).

### The Simulation is a snapshot {#the-simulation-is-a-snapshot}

The compiled optical model uses the values, bounds, and layout from build time.
For example, changing a declared focal length leaves the existing simulation's
starting value in place:

```python
lens.f.value = 150 * mm
print(simulation.parameter_data[1].value, system.build().parameter_data[1].value)
```

Output
```text
0.1 0.15
```

Build again to use a changed design. A constraint that runs as a Python function
can still read objects from outside that function. Keep those objects unchanged
if you want repeated solves to use the same constraint.

### If the build fails {#if-the-build-fails}

- **Refractive index mismatch.** The error gives the incoming and expected
  indices. Check the source or preceding element and the index required at the
  flagged element. If there is a physical change of medium, add an `Interface`
  with matching input and output indices.
  See [Media and refractive index](https://jkkdy.github.io/diffractix/guide/declaring/#media-and-refractive-index).
- **Unsatisfiable constant constraint.** The constraint cannot hold with the
  fixed values in the design. Check the expression and its units. Correct a
  fixed value or, if the design allows it, mark a parameter in that expression
  variable before you build again.

### Printing a simulation {#printing-a-simulation}

`print(simulation)` shows the resolved layout: each stage with its absolute position,
type, label, length and refractive index, including the generated spaces, followed by
the variables and the requirements that remain for the optimizer.

### Running and reading results

`simulation.run()` propagates the source through the system and returns a
`SimulationResult`: the light state before and after every element, with its position.
A result holds numbers. For the same structure as expressions, used in objectives and
constraints, see [Results as expressions](https://jkkdy.github.io/diffractix/guide/results/#results-as-expressions) below.

### Running {#running}

Start with a design and call `System.build()`. See [Building a simulation](https://jkkdy.github.io/diffractix/guide/building/)
for what the build checks. The example below uses a ray and a thin lens.

```python
from diffractix import Plane, Ray, Space, System, ThinLens
from diffractix.units import mm

gap = Space(d=50 * mm, label="Gap").variable(d=(10 * mm, 100 * mm))
lens = ThinLens(f=100 * mm, label="Lens").variable(f=(50 * mm, 200 * mm))
image = Plane(label="Image")
system = System(gap, lens, Space(d=100 * mm), image, source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=1064e-9))
simulation = system.build()

result = simulation.run()
print(f"{result.final.x / mm:.4f} mm")
```

Output
```text
-0.0001 mm
```

Without arguments, `run()` uses the starting values of the variables.

### Running with other values {#running-with-other-values}

`simulation.initial_values` returns a copy of the starting values that you can change
by parameter. Pass it to `run()` to try a different design. You can also pass a
vector in build order, called [theta](https://jkkdy.github.io/diffractix/guide/building/#the-variable-vector-theta).
Here `theta` refers to the design variables. On a ray, `ray.theta` is its angle
in radians.

```python
values = simulation.initial_values
values[lens.f] = 120 * mm
print(f"{simulation.run(values).final.x / mm:.4f} mm")
```

Output
```text
0.1666 mm
```

Changing the copy does not change the Simulation or the declared objects. Running only
evaluates the design: it does not check bounds or requirements, which is the solver's
task.

### Looking up the light {#looking-up-the-light}

Index a result by an element to get its **stage**: the state entering it (`before`), the
state leaving it (`after`), and the positions where it starts and ends:

```python
stage = result[lens]
print(f"{stage.before.x} {stage.after.theta:.5f} {stage.z_start} {stage.z_end}")
```

Output
```text
0.001 -0.01000 0.05 0.05
```

A stage of an element inside a composite is looked up by that element, for example
`result[telescope.lens1]`. An element that appears more than once needs its
occurrence, counted from zero: `result[lens, 1]`.

The whole trace is also available in order:

- `result.source` and `result.final`: the first and last state;
- `result.states`: the source, then the state after each stage;
- `result.z`: the position of each of those states;
- `result.stages`: every stage in propagation order, including generated spaces.

Each state has the quantities of its kind: `x` and `theta` for rays and bundles, and
for a Gaussian beam its radius `w`, curvature radius `R`, waist radius `w0`, distance
to the waist `z0`, Rayleigh range `z_r`, Gouy phase and more. The
[states API page](https://jkkdy.github.io/diffractix/api/states/) lists them all.

`print(result)` shows the trace as a table.

### Plotting {#plotting}

Install `diffractix[plot]` to use the plotting functions.

`plot_layout(result)` draws the light along the system, with the elements marked, and
returns the Matplotlib figure and axes:

```python
from diffractix.plotting import plot_layout

figure, axes = plot_layout(result)
```

It does not show or save the figure; call `matplotlib.pyplot.show()` or
`figure.savefig(...)` for that. Rays are drawn as lines and a Gaussian beam as its
radius; the beam is drawn exactly inside spaces, while thick elements such as a `GRIN`
medium show only their boundary states.

### Results as expressions {#results-as-expressions}

`simulation.symbolic` has the same structure as a result, but every quantity is an
expression in the variables instead of a number:

```python
sim = simulation.symbolic
height = sim[image].after.x
```

`height` is the ray height at the image as a function of `theta`. Expressions like it
are what objectives and constraints are made of, see [Solving](https://jkkdy.github.io/diffractix/guide/solving/). They can
be combined like any other expression, for example `sim[image].z_start - sim[lens].z_end`
for a distance between two elements.

### Solving

A `Solver` finds the values of the variable parameters that best meet your
**objectives**, while satisfying the **constraints**. Mark the parameters you want to
vary, then [build the simulation](https://jkkdy.github.io/diffractix/guide/building/). Those parameters form the
[theta vector](https://jkkdy.github.io/diffractix/guide/building/#the-variable-vector-theta).
The solver includes the design constraints from the build. Add the goals and
any extra constraints for this solve.

```python
from diffractix import Constraint, GaussianBeam, Plane, Solver, Space, System, ThinLens, units
from diffractix.units import mm, mrad, nm, um

source = GaussianBeam.from_waist(w0=0.75 * mm, wavelength=1064 * nm)
gap = Space(d=60 * mm, label="Gap").variable(d=(40 * mm, 100 * mm))
lens = ThinLens(f=45 * mm, label="Lens").variable(f=(35 * mm, 110 * mm))
working = Space(d=150 * mm - gap.d, label="Working distance")
workpiece = Plane(label="Workpiece")
system = System(gap, lens, working, workpiece, source=source)
system.require(working.d >= 50 * mm)

simulation = system.build()
sim = simulation.symbolic
solver = Solver(simulation)
```

### Objectives {#objectives}

An objective is a quantity to bring close to a target. `target` adds one:

```python
solver.target(value=sim[workpiece].after.w, target=30 * um, label="Spot radius")
solver.target(value=sim[workpiece].after.z0, target=0.0, scale=1 * mm, label="Focus position")
```

Each objective contributes the squared residual `((value - target) / scale)**2`,
multiplied by its `weight` (default 1), to the cost that the optimizer minimizes.

The `scale` sets what counts as a large error. It defaults to the size of the target,
so the first objective above measures a relative error. A target of zero has no size,
so give it a scale explicitly: here, an error of 1 mm in the focus position costs as
much as a spot radius that is off by 100 %. Choose scales so that the residuals you care
about are of order one; the weights then express how important each objective is.

`target(residual)` without `value` minimizes the square of an expression directly. An
`Objective` holds a residual with a weight and a label, and can be passed to `target`
as well.

### Constraints {#constraints}

A constraint must hold at the solution. `require` adds one, as a comparison:

```python
solver.require(sim[lens].after.divergence_angle <= 20 * mrad, label="Paraxial divergence")
solver.require(sim[lens].after.w <= 1 * mm, label="Lens aperture")
```

Constraints added here belong to this optimization only; the requirements of the
design were attached before the build and are included automatically. For a quantity
with both a lower and an upper bound, use `Constraint(quantity, lower_bound=...,
upper_bound=...)`. Bounds on single variables are given when you mark them variable,
not as constraints.

### Quantities as functions {#quantities-as-functions}

The value of an objective or constraint can also be a function that receives the
result, which is convenient for longer calculations:

```python
def mean_radius(sim):
    return (sim[lens].after.w + sim[workpiece].after.w) / 2

solver.require(Constraint(mean_radius, upper_bound=0.5 * mm, label="Mean radius"))
```

Diffractix first calls the function with the symbolic result, to turn it into an
expression. If the function cannot run on expressions, because it uses an `if` on a
result value, or a function that only accepts numbers, Diffractix instead calls it with
the numerical result each time the optimizer needs its value. It must then return
numbers, and remain differentiable by the backend (see [Backends](https://jkkdy.github.io/diffractix/guide/backends/)). With
JAX, a function that uses `if` on a result value also needs `solve(jit=False)`.
CasADi still traces derivatives with `jit=False`, so use `xp.where` for
choices that depend on a result value. Expressions compile with the rest of the model.

### Running the optimization {#running-the-optimization}

```python
solution = solver.solve()
print(solution.success, solution.feasible)
print("Gap:", units.format(solution.value(gap.d), mm))
print("Focal length:", units.format(solution.value(lens.f), mm, digits=3))
```

Output
```text
True True
Gap: 83.54 mm
Focal length: 66.4 mm
```

`solve()` uses NLopt's SLSQP by default. Passing a method on its own, such as
`method="trust-constr"`, selects SciPy and requires the `diffractix[scipy]` extra.
Use `optimizer="scipy"`, `optimizer="ipopt"`, or `optimizer="nlopt"` to select an
optimizer explicitly. `options` passes backend-specific settings to the chosen
optimizer. For NLopt, it overrides the default settings
`ftol_rel=1e-12`, `xtol_rel=1e-12`, and `maxeval=500`.
`x0`, `x_lower` and `x_upper` override the starting values and bounds for one solve.

For repeated solves, pass the previous answer as `proximal`, for example
`solver.solve(x0=previous.x, proximal=previous.x, proximal_weight=0.01)`.
`x0` is where the optimizer starts. `proximal` is the point it prefers to stay
near. Both use physical parameter values in theta order.

The optimizer adds `proximal_weight` times squared distance to the reference
in solver-scaled coordinates. Pinned coordinates are excluded. With only hard
goals, the penalty prefers the nearest feasible point the optimizer finds.
With soft goals, it trades goal fit against movement. Start with a small weight
relative to the soft-goal costs when goal fit matters most. When you provide a
reference, the weight must be positive and defaults to 1. Omit the reference
to disable the penalty.

Both arguments can change between calls without recompiling the CasADi NLP.
`solution.cost` and `solution.objectives` report the original goal costs.
`solution.proximal_cost` reports the movement penalty separately.

With the CasADi numerical backend, `solver.solve(optimizer="casadi")` runs
the optimization in compiled CasADi code. The default is `sqpmethod` with
the `qrqp` QP solver and a convexified Hessian. If a QP is infeasible, elastic
mode lets SQP relax the linearized constraints while keeping the parameter
bounds. Other installed `nlpsol` plugins, such as
`method="ipopt"`, can be selected explicitly. `options` takes CasADi's
`nlpsol` options. The first solve compiles the objective and constraints.
Later solves with the same method and options reuse it with updated starting
values and bounds. A reduced constraint row is disabled through its bounds so
changes in the reduction do not require another compilation.
If CasADi stops because the SQP step is too small, Diffractix checks feasibility
and the first-order optimality conditions at the returned point before reporting
success.

For any optimizer, if the returned iterate leaves the parameter bounds by more
than rounding error, Diffractix projects it onto the bounds and sets
`solution.success` to false. The projected point is a candidate you can use as a
starting point for another solve. Its costs and constraint violations describe
that point, and `solution.feasible` still tells you whether it satisfies the hard
constraints.

The objectives and constraints are fixed at the first `solve()`. Later calls can use
other starting values, bounds or optimizers, but a different problem needs a new
`Solver`.

By default, `constraint_reduction="auto"` analyzes the bounds of each solve to
remove redundant constraints. For repeated solves, `constraint_reduction="declared"`
reuses a reduction computed over the Simulation's original parameter bounds.
Temporary bounds inside that range, including pinned values, can share this
reduction. Bounds outside the declared range use per-solve analysis. Use
`constraint_reduction="off"` to send every constraint to the optimizer. Affine
analysis uses SciPy's HiGHS when available and a small NumPy solver otherwise.
Both propose certificates that Diffractix checks with exact rational arithmetic.
If a certificate cannot be verified, the constraint is kept for the optimizer.

`solution.feasible` and `solution.violations` are evaluated only on access.
They include all original constraints, even when the optimizer solved a reduced
problem. When the optimizer evaluated the full constraint vector at exactly the
returned point, Diffractix can reuse those values for reporting.

#### Try another starting point {#try-another-starting-point}

To repeat the same optimization from a different starting point, edit a copy
of the simulation's initial values by parameter and pass it as `x0`. Here the
lens starts at 75 mm and the gap keeps its original starting value.

```python
guess = simulation.initial_values
guess[lens.f] = 75 * mm
retry = solver.solve(x0=guess)
print(retry.success, retry.feasible)
```

Output
```text
True True
```

### Reading the solution {#reading-the-solution}

A `Solution` reports what the optimizer found:

- `success`: whether the optimizer reported success, and `message`, its reason for
  stopping;
- `feasible`: whether every constraint and bound holds within a tolerance. Check both:
  an optimizer can stop successfully at an infeasible point, and the other way round;
- `solution.value(quantity)`: the solved value of a parameter or any expression of
  parameters, such as `solution.value(working.d)`;
- `solution.run()`: the result of the simulation at the solution;
- `x`, `cost`, `objectives`, `constraints` and `violations`: the solution vector and
  the evaluated objectives and constraints.

`print(solution)` shows all of this as a report. The declared objects are not changed:
`lens.f.value` is still the starting value. `solution.simulation` is a copy of the
Simulation with the solved values as starting values, for a follow-up optimization.

### If the solve fails {#if-the-solve-fails}

- **No variable parameters.** Mark a parameter used by the optical model with
  `variable()`, then [build the simulation again](https://jkkdy.github.io/diffractix/guide/building/) and create a new
  `Solver`.
- **Starting values outside the bounds.** Check that each starting value is
  between its lower and upper bounds, including any bounds passed to `solve()`.
  Pass a valid starting point as `x0`. See
  [Try another starting point](https://jkkdy.github.io/diffractix/guide/solving/#try-another-starting-point).
- **The optimizer returns a solution that misses a constraint.** Read
  `solution.message` for the reason it stopped. Inspect `solution.violations`
  for the constraints and parameter bounds it missed. Check units and limits,
  then [try another starting point](https://jkkdy.github.io/diffractix/guide/solving/#try-another-starting-point).

### Backends

Diffractix computes derivatives by automatic differentiation, with one of three
numerical backends:

- **Autograd** is included in the base install. It differentiates eager numerical
  evaluation and treats `jit` as an identity operation.
- **JAX** is available with `pip install "diffractix[jax]"`. It supports just-in-time
  compilation (JIT), which can speed up repeated numerical evaluations.
- **CasADi** is available with `pip install "diffractix[casadi]"`. It traces
  numerical functions with SX symbols and compiles their values and derivatives
  for repeated evaluation.

The examples in this documentation run on all three backends. Use the
[backend's numerical functions](https://jkkdy.github.io/diffractix/guide/backends/#writing-numerical-code) in custom code
that needs to run across backends.

### Choosing a backend {#choosing-a-backend}

By default Diffractix uses JAX if it is installed, and Autograd otherwise. Set
`DIFFRACTIX_BACKEND` to `jax`, `autograd`, `casadi`, or `auto` before starting Python.
To choose from Python, import `backend` from `diffractix` and call
`backend.configure("autograd")` before the first numerical calculation. The
call takes precedence over the environment variable.

The first numerical calculation fixes the backend for that Python process.
`backend.configure()` raises an error after that point. To check which backend
is active, call `backend.current_backend()`. It returns `None` before the first
numerical calculation.

Diffractix enables double precision for JAX by default. Set `JAX_ENABLE_X64`
before the first numerical calculation to choose the precision setting explicitly.

### Derivatives of your own functions {#derivatives-of-your-own-functions}

Use `grad`, `jacobian`, and `hessian` from `diffractix.backend` to differentiate
functions that use operations supported by the active backend. This example
uses the selected backend to find how the ray height changes with each
variable in [the design vector `theta`](https://jkkdy.github.io/diffractix/guide/building/#the-variable-vector-theta).

```python
from diffractix import Plane, Ray, Space, System, ThinLens
from diffractix.backend import grad
from diffractix.units import mm

gap = Space(d=50 * mm).variable(d=(10 * mm, 100 * mm))
lens = ThinLens(f=100 * mm).variable(f=(50 * mm, 200 * mm))
image = Plane(label="Image")
simulation = System(gap, lens, Space(d=100 * mm), image,
                    source=Ray.from_angle(x=1 * mm, theta=0.0, wavelength=1064e-9)).build()

def height(theta):
    return simulation.run(theta)[image].after.x

print(grad(height)(simulation.initial_values.values))
```

Output
```text
[0.        0.0100015]
```

### Writing numerical code {#writing-numerical-code}

Objectives and constraints written as [expressions](https://jkkdy.github.io/diffractix/guide/parameters/#expressions) need
no care: Diffractix compiles them for the backend. Code that runs on numbers, such as
a function of the result that cannot be turned into an expression, a custom element,
or a function you differentiate yourself, must be differentiable by the backend:

- use `diffractix.backend.xp` for array functions (`xp.exp`, `xp.where`, ...). It is
  `jax.numpy`, `autograd.numpy`, or the CasADi NumPy interface;
- avoid in-place array changes. During differentiation, keep values in the
  backend rather than converting them with `float()` or `np.asarray()`;
- with JAX and JIT, an `if` cannot depend on a computed value. Use `xp.where`, or
  solve with `solve(jit=False)`.

The [backend API page](https://jkkdy.github.io/diffractix/api/backend/) documents `xp`, the derivative functions
and `jit`.

### CasADi tracing {#casadi-tracing}

Pass positional numerical inputs with fixed shapes to a transformed function.
Scalars, vectors and numerical arrays keep their shapes at the function boundary.
SX arithmetic uses double precision and rejects integer inputs outside its exact
integer range.
`grad` and `hessian` require a real scalar result. `jacobian` accepts a real
scalar or array result. Derivatives use one real floating-point input selected by
`argnum`. `jit` also accepts complex numerical results and returns ordinary complex
values. Use `static_argnums` for hashable arguments that should stay as Python
values during tracing.

Traced values work with these `xp` operations.

- Arithmetic, comparisons, Boolean logic, `abs`, `square`, `sqrt`, `exp`, `log`,
  `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `arctan2`, `minimum`,
  `maximum`, `isfinite`, `isinf`, and `isnan`.
- `array`, `asarray`, `stack`, `concatenate`, `ravel`, `reshape`, `full`,
  `linspace` with scalar endpoints, `sum`, `all`, `mean`, `std`, `dot` on
  vectors and matrices, and `where`. The reductions operate over the whole array.
- Addition, subtraction, multiplication, division, negation, squaring, `abs`,
  `sin`, `real`, `imag`, and `conj` for complex traced values. These cover
  Gaussian propagation and observables, including complex ABCD coefficients.

Use concrete indices and write choices that depend on traced values with
`xp.where`. Python branching, conversion to a host scalar or array, and
unsupported traced operations raise a tracing error. A transformed function can
read a `SimulationResult` during tracing and must return numerical data.

The solver first tries to build symbolic expressions from callables and defers
those that only work on numerical results. CasADi still traces any deferred
callables it needs to differentiate, including with `solve(jit=False)`. Write
both branches of `xp.where` so they are safe to evaluate.

## Examples

### Examples

Each example is a complete Python script. Start with the ray example to learn
the workflow, then choose a design or a plotting example.

| Example | What it shows |
| --- | --- |
| [Focus a ray](https://jkkdy.github.io/diffractix/examples/focus-a-ray/) | Build a system, choose a focal length, and read the solution. |
| [Plot a propagation trace](https://jkkdy.github.io/diffractix/examples/plotting/) | Compare a ray, a ray bundle, and a Gaussian beam in the same system. |
| [Expand a Gaussian beam](https://jkkdy.github.io/diffractix/examples/beam-expander/) | Match two beam properties while limiting length and beam radius at the lenses. |
| [Focus a Gaussian beam](https://jkkdy.github.io/diffractix/examples/beam-focusing/) | Move a lens while keeping the workpiece at a fixed position. |
| [Match two fiber modes](https://jkkdy.github.io/diffractix/examples/fiber-mode-matching/) | Build a reusable lens package and compare mode overlap before and after optimization. |
| [Deliver a beam to several stations](https://jkkdy.github.io/diffractix/examples/multistation-delivery/) | Optimize a larger system with fixed stations, movable lenses, and shared limits. |

Install Diffractix with `python -m pip install diffractix`. Download the script
linked on the example page and run it with Python. You can also run the commands
shown on each page from the repository root.

### Focus a ray

Find the focal length that brings a ray onto the optical axis at an image plane.
The ray starts 10 mm above the axis and travels parallel to it.

### Run the example {#run-the-example}

[View the full script on GitHub](https://github.com/JKKDY/diffractix/blob/main/examples/readme_example.py).

```console
python examples/readme_example.py
```

The walkthrough below shows selected parts of the script.

### Set up the design {#set-up-the-design}

Place the thin lens at 100 mm and the image plane at 200 mm. Pass these absolute
positions to `System.add()`. When you build the system, Diffractix inserts the
spaces before the lens and between the lens and the plane.

```py
from diffractix import Plane, Ray, Solver, System, ThinLens
from diffractix.units import mm

# An off-axis ray, parallel to the axis, and a lens whose focal length may vary.
ray = Ray.from_angle(x=10 * mm, theta=0.0, wavelength=1064e-9)
lens = ThinLens(f=200 * mm).variable(f=(50 * mm, 500 * mm))
image_plane = Plane(label="Image plane")

# Place the elements at absolute positions; the gaps become Spaces automatically.
system = System(source=ray)
system.add(lens, z=100 * mm)
system.add(image_plane, z=200 * mm)

simulation = system.build()
initial = simulation.run()
```

### Choose a focal length {#choose-a-focal-length}

Mark the lens focal length as variable, with bounds of 50 to 500 mm. Use
`sim[image_plane].after.x` in a solver target to ask for zero ray height.
The scale is 10 mm, so a miss of 10 mm gives a residual with magnitude one.

```py
# Ask for zero ray height at the image plane.
solver = Solver(simulation)
solver.target(
    value=lambda sim: sim[image_plane].after.x,
    target=0.0,
    scale=10 * mm,
)
solution = solver.solve()
optimized = solution.run()
```

### Read the result {#read-the-result}

The focal length changes from 200 mm to about 100 mm, the distance from the lens
to the image plane. The image height changes from 5 mm to about 0 mm.
Use `solution.value(lens.f)` to read the optimized focal length and
`solution.run()` to trace the optimized ray.

```py
print(f"Focal length: {lens.f.value / mm:.1f} -> {solution.value(lens.f) / mm:.1f} mm")
print(f"Image height: {initial[image_plane].after.x / mm:.1f} -> "
      f"{optimized[image_plane].after.x / mm:.1f} mm")
```

![The optimized ray crosses the optical axis at the image plane.](https://jkkdy.github.io/diffractix/assets/examples/focus-a-ray.png)

### Plot a propagation trace

Trace a single ray, a parallel ray bundle, and a Gaussian beam through the same
lens system. The lens has a focal length of 80 mm, with 60 mm of free space before
it and 180 mm after it.

### Run the example {#run-the-example}

[View the full script on GitHub](https://github.com/JKKDY/diffractix/blob/main/examples/plotting.py).

```console
python examples/plotting.py
```

The walkthrough below shows selected parts of the script.

### Make and customize the plots {#make-and-customize-the-plots}

Build and run a separate system for each source. A single ray gives one path,
the bundle gives 15 paths, and the Gaussian beam gives an envelope. This lets
you compare what each source model tells you about the same layout.

```py
from diffractix import GaussianBeam, Ray, RayBundle, Space, System, ThinLens
from diffractix.plotting import plot_layout
from diffractix.units import mm, mrad, nm

def make_plots():
    sources = {
        "Single ray": Ray.from_angle(x=-0.5 * mm, theta=15 * mrad, wavelength=1064e-9),
        "Parallel ray bundle": RayBundle.parallel(radius=1.3 * mm, count=15),
        "Gaussian beam": GaussianBeam.from_waist(w0=0.3 * mm, wavelength=1064 * nm),
    }
    figures = []
    for title, source in sources.items():
        system = System(
            Space(d=60 * mm),
            ThinLens(f=80 * mm, label="Focus"),
            Space(d=180 * mm),
            source=source,
        )
        figure, axes = plot_layout(system.build().run(), title=title)
        figures.append(figure)
    return figures
```

### Display the figures {#display-the-figures}

`plot_layout(system.build().run())` returns the Matplotlib figure and axes. The script
sets a title on each axes and calls `plt.show()` once to display all three
figures. You can use `figure.savefig("trace.png")` to save a figure.

```py
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    make_plots()
    plt.show()
```

![The lens bends a single off-axis ray toward the optical axis.](https://jkkdy.github.io/diffractix/assets/examples/single-ray.png)

![Parallel rays converge after the lens and then spread out.](https://jkkdy.github.io/diffractix/assets/examples/ray-bundle.png)

![The Gaussian beam envelope narrows near the focus and widens again.](https://jkkdy.github.io/diffractix/assets/examples/gaussian-beam.png)

### Expand a Gaussian beam

Expand a 1064 nm Gaussian beam from a radius of 0.5 mm to about 2 mm. A negative
lens causes the beam to spread. A second lens reduces its divergence.

### Run the example {#run-the-example}

[View the full script on GitHub](https://github.com/JKKDY/diffractix/blob/main/examples/beam_expander.py).

```console
python examples/beam_expander.py
```

The walkthrough below shows selected parts of the script.

### Choose what to vary {#choose-what-to-vary}

Keep the first focal length at −20 mm. Let the solver adjust the spacing and the
second focal length. Measure the output after a 10 mm drift.

```py
from diffractix import GaussianBeam, Plane, Solver, Space, System, ThinLens, units
from diffractix.units import mm, mrad, nm

WAVELENGTH = 1064 * nm
INPUT_RADIUS = 0.5 * mm
EXPANSION = 4.0
OUTPUT_DRIFT = 10 * mm
MAX_OPTICAL_LENGTH = 100 * mm

# Illustrative clear apertures. We keep the beam radius below a quarter of each
# diameter (two beam radii of clearance); clipping itself is not modelled.
LENS_DIAMETERS = {"Diverging lens": 4 * mm, "Collimating lens": 10 * mm}

# ------
# DESIGN
# ------
source = GaussianBeam.from_waist(w0=INPUT_RADIUS, wavelength=WAVELENGTH)

# Deliberately poor starting values, still inside every limit.
lens1 = ThinLens(f=-20 * mm, label="Diverging lens")
spacing = Space(d=80 * mm, label="Lens spacing").variable(d=(60 * mm, 90 * mm))
lens2 = ThinLens(f=100 * mm, label="Collimating lens").variable(f=(75 * mm, 125 * mm))
output = Plane(label="Output")

system = System(
    lens1,
    spacing,
    lens2,
    Space(d=OUTPUT_DRIFT, label="Output drift"),
    output,
    source=source,
)
optical_length = sum(element.element_length for element in system.elements)
system.require(optical_length <= MAX_OPTICAL_LENGTH)

simulation = system.build()
initial = simulation.run()

input_beam = initial.source
target_radius = EXPANSION * input_beam.w
target_divergence = input_beam.divergence_angle / EXPANSION
```

### Match radius and divergence {#match-radius-and-divergence}

Target both the output radius and one quarter of the input divergence.
The radius alone can match while the beam is still spreading too quickly.
Limit total length to 100 mm and keep the beam radius at each lens below one
quarter of its clear diameter. These limits check clearance in the model.
They do not simulate clipping.

```py
solver = Solver(simulation)
sim = simulation.symbolic  # the result as expressions, for objectives and constraints

# Matching the radius alone would not make the expanded beam collimated. The default
# scale of a target is its own size, so both are relative errors.
solver.target(value=sim[output].after.w, target=target_radius, label="Output beam radius")
solver.target(value=sim[output].after.divergence_angle, target=target_divergence,
              label="Output divergence")

for lens in (lens1, lens2):
    solver.require(sim[lens].after.w <= LENS_DIAMETERS[lens.label] / 4,
                   label=f"{lens.label} aperture clearance")

solution = solver.solve(method="SLSQP")
optimized = solution.run()
```

### Read the result {#read-the-result}

Compare the expansion factor and divergence in the printed output. A typical
solve gives about 4× expansion and a divergence of about 0.169 mrad. The lens
spacing is about 60 mm, and the total length is about 70 mm.

```py
before, after = initial[output].after, optimized[output].after
table("Output beam")
row("Radius", before.w, after.w, mm)
row("Expansion factor", before.w / input_beam.w, after.w / input_beam.w)
row("Divergence", before.divergence_angle, after.divergence_angle, mrad)
print(f"Targets: {units.format(target_radius, mm)}, {units.format(target_divergence, mrad)}")
```

![The optimized beam exits with a smaller radius than the initial design.](https://jkkdy.github.io/diffractix/assets/examples/beam-expander.png)

### Focus a Gaussian beam

Focus a 1064 nm Gaussian beam to a waist radius of 30 µm at a workpiece 150 mm
from the source. The solver adjusts the lens position and focal length.

### Run the example {#run-the-example}

[View the full script on GitHub](https://github.com/JKKDY/diffractix/blob/main/examples/beam_focusing.py).

```console
python examples/beam_focusing.py
```

The walkthrough below shows selected parts of the script.

### Keep the workpiece fixed {#keep-the-workpiece-fixed}

Define the working distance as `SYSTEM_LENGTH - input_gap.d`. Moving the lens
changes both gaps in opposite directions. Require at least 50 mm between the
lens and the workpiece.

```py
from diffractix import GaussianBeam, Plane, Solver, Space, System, ThinLens, units
from diffractix.units import mm, mrad, nm, um

WAVELENGTH = 1064 * nm
INPUT_RADIUS = 0.75 * mm
TARGET_WAIST_RADIUS = 30 * um
SYSTEM_LENGTH = 150 * mm
MIN_WORKING_DISTANCE = 50 * mm
LENS_CLEAR_DIAMETER = 4 * mm
MAX_DIVERGENCE = 30 * mrad  # Gaussian far-field half-angle: paraxial limit
DEFOCUS = 2 * mm            # Workpiece positioning error to inspect

# ------
# DESIGN
# ------
# The input beam has its waist at the source. The lens position and focal
# length start from deliberately poor values.
source = GaussianBeam.from_waist(w0=INPUT_RADIUS, wavelength=WAVELENGTH)
target_focus = GaussianBeam.from_waist(w0=TARGET_WAIST_RADIUS, wavelength=WAVELENGTH).numeric()

input_gap = Space(d=60 * mm, label="Source to lens").variable(d=(40 * mm, None))
lens = ThinLens(f=45 * mm, label="Focusing lens").variable(f=(35 * mm, 110 * mm))
working_distance = Space(d=SYSTEM_LENGTH - input_gap.d, label="Working distance")
workpiece = Plane(label="Workpiece")

system = System(input_gap, lens, working_distance, workpiece, source=source)
system.require(working_distance.d >= MIN_WORKING_DISTANCE)

simulation = system.build()
initial = simulation.run()
```

### Set the focus targets {#set-the-focus-targets}

At the workpiece, target the beam radius and a zero waist offset. A beam can
have the right radius at a plane while its waist is somewhere else. The waist
offset target uses the target beam's Rayleigh range as its scale. This is the
distance from the waist over which the beam's cross-sectional area doubles.
The solver also checks beam radius and divergence at the lens.

```py
solver = Solver(simulation)
sim = simulation.symbolic  # the result as expressions, for objectives and constraints

# The spot must have the target radius (a relative error, since the default scale of a
# target is its own size), and the waist must sit on the workpiece, within one
# Rayleigh range of scale.
solver.target(value=sim[workpiece].after.w, target=target_focus.w, label="Spot radius at workpiece")
solver.target(value=sim[workpiece].after.z0, target=0.0, scale=target_focus.z_r,
              label="Waist position at workpiece")

# Only the lens changes the beam's divergence, so checking after the lens keeps
# the whole system within the paraxial limit. The lens aperture keeps two beam
# radii of clearance; clipping and aberrations are not modelled.
solver.require(sim[lens].after.divergence_angle <= MAX_DIVERGENCE, label="Paraxial divergence after lens")
solver.require(sim[lens].after.w <= LENS_CLEAR_DIAMETER / 4, label="Lens aperture clearance")

solution = solver.solve(method="SLSQP")
optimized = solution.run()
```

### Read the result {#read-the-result}

Compare the before and after plots and check both the spot radius and the waist
offset in the printed results. The script also reports the radius 2 mm on either
side of the workpiece to show how sensitive the spot is to placement.

```py
before, after = initial[workpiece].after, optimized[workpiece].after
table("Focus at the workpiece")
row("Spot radius", before.w, after.w, um)
row("Waist offset", before.z0, after.z0, mm)
row("Waist radius", before.w0, after.w0, um)
row("Confocal parameter", before.b, after.b, mm)
row(f"Spot {units.format(DEFOCUS, mm)} before", before.w_at_z(-DEFOCUS), after.w_at_z(-DEFOCUS), um)
row(f"Spot {units.format(DEFOCUS, mm)} after", before.w_at_z(DEFOCUS), after.w_at_z(DEFOCUS), um)
print(f"Target waist radius: {units.format(target_focus.w, um)}")
```

![The optimized beam narrows at the workpiece instead of focusing upstream.](https://jkkdy.github.io/diffractix/assets/examples/beam-focusing.png)

### Match two fiber modes

Couple a Gaussian beam between two single-mode fibers at 1550 nm. Their mode
field diameters are 10.4 µm and 9.2 µm.

### Run the example {#run-the-example}

[View the full script on GitHub](https://github.com/JKKDY/diffractix/blob/main/examples/fiber_mode_matching.py).

```console
python examples/fiber_mode_matching.py
```

The walkthrough below shows selected parts of the script.

### Model the lens packages {#model-the-lens-packages}

Each package is a composite made of a thin lens between two equal spaces. Its
length stays fixed while its focal length can vary.

```py
from diffractix import (
    CompositeElement, GaussianBeam, Node, Plane, Solver, Space, System, ThinLens, units,
)
from diffractix.units import mm, mrad, nm, um

WAVELENGTH = 1550 * nm
LENS_LENGTH = 4 * mm
MAX_PACKAGE_LENGTH = 30 * mm
PREFERRED_PACKAGE_LENGTH = 25 * mm
MAX_DIVERGENCE = 150 * mrad      # Gaussian far-field half-angle: paraxial limit
LENS_CLEAR_DIAMETER = 4 * mm     # Illustrative clear aperture

class PackagedThinLens(CompositeElement):
    """An ideal thin lens centred in a housing of fixed length."""

    f: Node

    def __init__(self, f, length, label):
        self.f = f
        self.label = label
        self.front = Space(d=length / 2, label=f"{label} front")
        self.lens = ThinLens(f=self.f, label=label)
        self.back = Space(d=length / 2, label=f"{label} back")
        super().__init__()
```

### Build the assembly {#build-the-assembly}

The solver adjusts the two focal lengths and three air gaps.

```py
source = GaussianBeam.from_fiber_tip(wavelength=WAVELENGTH, MFD=10.4 * um)
target_mode = GaussianBeam.from_fiber_tip(wavelength=WAVELENGTH, MFD=9.2 * um).numeric()
if max(source.numeric().divergence_angle, target_mode.divergence_angle) > MAX_DIVERGENCE:
    raise ValueError("A fiber mode exceeds the paraxial divergence limit.")

# A poor starting design (about 7% overlap) that still respects every limit.
input_gap = Space(d=5 * mm, label="Input gap")
lens1 = PackagedThinLens(f=5 * mm, length=LENS_LENGTH, label="Lens 1")
middle_gap = Space(d=5 * mm, label="Lens spacing")
lens2 = PackagedThinLens(f=5 * mm, length=LENS_LENGTH, label="Lens 2")
output_gap = Space(d=5 * mm, label="Output gap")
target = Plane(label="Target fiber")

for gap in (input_gap, middle_gap, output_gap):
    gap.variable("d")  # Space already requires d >= 0.
for package in (lens1, lens2):
    package.variable(f=(4 * mm, 15 * mm))

system = System(input_gap, lens1, middle_gap, lens2, output_gap, target, source=source)
package_length = sum(element.element_length for element in system.elements)
system.require(package_length <= MAX_PACKAGE_LENGTH)

simulation = system.build()
initial = simulation.run()
```

### Match the target mode {#match-the-target-mode}

At the target fiber face, match the target mode radius and put the waist on
the face. Keep the assembly within 30 mm and add a penalty for length beyond
25 mm. Beam radius and divergence limits apply at each lens.

```py
solver = Solver(simulation)
sim = simulation.symbolic  # the result as expressions, for objectives and constraints

# Match the target fiber's mode: same radius (a relative error, since the default scale
# of a target is its own size), and the waist on the fiber face within one Rayleigh range.
solver.target(value=sim[target].after.w, target=target_mode.w, label="Mode radius")
solver.target(value=sim[target].after.z0, target=0.0, scale=target_mode.z_r, label="Waist position")
# A soft preference: penalize only the length beyond 25 mm (hard limit 30 mm), per millimetre.
solver.target(
    ((package_length - PREFERRED_PACKAGE_LENGTH) / mm).maximum(0.0),
    label="Package length over 25 mm",
)

# Only the lenses change the divergence, so checking after each lens covers the
# whole path. Each lens also keeps two beam radii of aperture clearance.
for package in (lens1, lens2):
    solver.require(sim[package.lens].after.divergence_angle <= MAX_DIVERGENCE,
                   label=f"Paraxial divergence after {package.label}")
    solver.require(sim[package.lens].after.w <= LENS_CLEAR_DIAMETER / 4,
                   label=f"{package.label} aperture clearance")

solution = solver.solve(method="SLSQP", options={"maxiter": 300})
optimized = solution.run()
```

### Read the result {#read-the-result}

Use `overlap_with(target_mode)` on the beam at the target fiber to compare
coupling before and after optimization. The result is the fraction of the beam
power that couples into the target mode. A typical run gives nearly 100% in the
Gaussian model, which excludes losses such as reflections and clipping.

```py
before, after = initial[target].after, optimized[target].after
table("Coupling into the target fiber")
row("Beam radius", before.w, after.w, um)
row("Waist offset", before.z0, after.z0, um)
row("Mode overlap [%]", 100 * before.overlap_with(target_mode), 100 * after.overlap_with(target_mode))
print(f"Target mode radius: {units.format(target_mode.w, um)}")
```

![The optimized beam focuses at the target fiber face.](https://jkkdy.github.io/diffractix/assets/examples/fiber-mode-matching.png)

### Deliver a beam to several stations

Send a 1064 nm Gaussian beam through two modulators and a scanner, then focus it
to a 45 µm waist at a workpiece. The stations have fixed positions. The model
treats the modulator crystals as passive slabs.

### Run the example {#run-the-example}

[View the full script on GitHub](https://github.com/JKKDY/diffractix/blob/main/examples/multistation_delivery.py).

```console
python examples/multistation_delivery.py
```

The walkthrough below shows selected parts of the script.

### Model the modulators {#model-the-modulators}

Each crystal sits between two air gaps. As the crystal thickness changes, both
gaps adjust to keep the module length fixed.

```py
class CrystalModule(CompositeElement):
    """A passive crystal centred in a module of fixed length, between two station planes."""

    d: Node  # crystal thickness

    def __init__(self, d, n, length, label):
        self.d = d
        self.label = label
        self.entrance = Plane(label=f"{label} entrance")
        self.air_before = Space(d=(length - self.d) / 2)
        self.crystal = Slab(d=self.d, n=n, label=f"{label} crystal")
        self.air_after = Space(d=(length - self.d) / 2)
        self.exit = Plane(label=f"{label} exit")
        super().__init__()
```

### Separate fixed stations from adjustable optics {#separate-fixed-stations-from-adjustable-optics}

Place the modulators, scanner, and workpiece at absolute positions. Use
variable parameters for the six lens positions, then let Diffractix fill the
gaps during build. The solver can also vary the negative focal lengths, the
radii and thicknesses of the thick lenses, and the crystal thicknesses.

```py
expander1_z = Parameter(135 * mm, name="Expander 1 position").variable()
relay1_z = Parameter(270 * mm, name="Relay 1 position").variable()
expander2_z = Parameter(365 * mm, name="Expander 2 position").variable()
relay2_z = Parameter(500 * mm, name="Relay 2 position").variable()
expander3_z = Parameter(675 * mm, name="Expander 3 position").variable()
focusing_z = Parameter(720 * mm, name="Focusing lens position").variable()
positions = (expander1_z, relay1_z, expander2_z, relay2_z, expander3_z, focusing_z)

system = System(source=source)
system.add(expander1, z=expander1_z)
system.add(aom, z=AOM_Z)
system.add(relay1, z=relay1_z)
system.add(expander2, z=expander2_z)
system.add(eom, z=EOM_Z)
system.add(relay2, z=relay2_z)
system.add(scanner, z=SCANNER_Z)
system.add(expander3, z=expander3_z)
system.add(focusing_lens, z=focusing_z)
system.add(workpiece, z=WORKPIECE_Z)

simulation = system.build()
initial = simulation.run()
```

### Set the beam targets {#set-the-beam-targets}

Set beam-radius targets at the stations and target both the spot radius and
waist position at the workpiece.

```py
solver = Solver(simulation)
sim = simulation.symbolic  # the result as expressions, for objectives and constraints

# Beam radius at every station, then a focused spot with its waist on the workpiece.
# The default scale of a target is its own size, so these are relative errors.
for station, radius in stations:
    solver.target(value=sim[station].after.w, target=radius, label=f"{station.label} beam radius")
solver.target(value=sim[workpiece].after.w, target=FOCUS_RADIUS, label="Workpiece spot radius")
solver.target(value=sim[workpiece].after.z0, target=0.0, scale=target_focus.z_r,
              label="Workpiece waist position")

# Soft manufacturing preferences remove otherwise arbitrary freedom: symmetric
# biconvex lenses, about 6 mm centre thickness, familiar crystal lengths. Symmetry
# targets zero, which has no size of its own, so it states the asymmetry that counts
# as a full error (100 mm); the others are relative to their target by default.
for lens in thick_lenses:
    solver.target(value=lens.R1 + lens.R2, target=0, scale=100 * mm, label=f"{lens.label} surface symmetry")
    solver.target(value=lens.d, target=6 * mm, label=f"{lens.label} preferred thickness")
solver.target(value=aom.d, target=10 * mm, label="AOM preferred crystal thickness")
solver.target(value=eom.d, target=14 * mm, label="EOM preferred crystal thickness")
```

### Enforce the design limits {#enforce-the-design-limits}

Use hard constraints for aperture clearance,
divergence, and minimum distances. For example, the working distance is the
workpiece's `z_start` minus the final lens's rear surface `z_end`.

```py
# Air gaps, measured on the result so they follow every thickness and position.
solver.require(sim[expander2].z_start - sim[relay1.back].z_end >= MIN_LENS_GAP,
               label="Relay 1 to expander 2 gap")
solver.require(sim[workpiece].z_start - sim[focusing_lens.back].z_end >= MIN_WORKING_DISTANCE,
               label="Working distance")

# Paraxial limit: the Gaussian divergence stays below the limit after every element.
for stage in sim.stages:
    solver.require(stage.after.divergence_angle <= MAX_DIVERGENCE)

# Apertures. Between a module's entrance and exit the beam has no power, so
# checking both stations bounds it inside the module as well.
apertures = (
    (expander1, FIRST_LENS_DIAMETER),
    (expander2, THIN_LENS_DIAMETER),
    (expander3, THIN_LENS_DIAMETER),
    (relay1.front, THICK_LENS_DIAMETER),
    (relay1.back, THICK_LENS_DIAMETER),
    (relay2.front, THICK_LENS_DIAMETER),
    (relay2.back, THICK_LENS_DIAMETER),
    (focusing_lens.front, THICK_LENS_DIAMETER),
    (focusing_lens.back, THICK_LENS_DIAMETER),
    (aom.entrance, AOM_DIAMETER),
    (aom.exit, AOM_DIAMETER),
    (eom.entrance, EOM_DIAMETER),
    (eom.exit, EOM_DIAMETER),
    (scanner, SCANNER_DIAMETER),
)
for element, diameter in apertures:
    solver.require(sim[element].after.w <= diameter / 4, label=f"{element.label} aperture")

solution = solver.solve(method=SOLVER_METHOD, options=SOLVER_OPTIONS[SOLVER_METHOD])
optimized = solution.run()
```

### Read the result {#read-the-result}

Check that the solver reports convergence and that all requirements hold.
Compare station radii and the focus in the before and after plots.

```py
status = "converged" if solution.success else "did not converge"
feasibility = "all requirements hold" if solution.feasible else f"{len(solution.violations)} violated"
print(f"Optimization {status}, {feasibility} ({SOLVER_METHOD}, {solution.iterations} iterations, "
      f"{len(solution.x)} design variables)")
print(f"  {solution.message}")

heading("Design goals")
for station, radius in stations:
    goal(f"{station.label} beam radius", initial[station].after.w, optimized[station].after.w,
         lambda w, r=radius: near(w, r, GOAL_TOLERANCE * r), f"{units.format(radius, mm)} ± 1 %", mm)
goal("Workpiece spot radius", initial[workpiece].after.w, optimized[workpiece].after.w,
     lambda w: near(w, FOCUS_RADIUS, GOAL_TOLERANCE * FOCUS_RADIUS),
     f"{units.format(FOCUS_RADIUS, um)} ± 1 %", um)
goal("Workpiece waist offset", initial[workpiece].after.z0, optimized[workpiece].after.z0,
     lambda z0: near(z0, 0.0, GOAL_TOLERANCE * target_focus.z_r),
     f"0 ± {units.format(GOAL_TOLERANCE * target_focus.z_r, mm, 2)} (1 % of the Rayleigh range)", mm)
```

![The beam before and after optimization, with station targets, aperture limits, and a close-up of the workpiece focus.](https://jkkdy.github.io/diffractix/assets/examples/multistation-delivery.png)

### Wiki

The wiki will cover the optics behind Diffractix. It will start with Maxwell's
equations, then explain the approximations that lead to ray optics and Gaussian
beams. It will connect those models through ABCD matrices and show how spaces,
lenses, and refractive interfaces change the light.

For a short introduction to the model used in Diffractix, see
[The optical model](https://jkkdy.github.io/diffractix/guide/overview/#the-optical-model).

## API reference

### API reference

| To… | See |
| --- | --- |
| Assemble a design, attach a source, and build it | [System](https://jkkdy.github.io/diffractix/api/system/) |
| Model optical components | [Elements](https://jkkdy.github.io/diffractix/api/elements/) and [Composites](https://jkkdy.github.io/diffractix/api/composites/) |
| Define the input light | [Sources and states](https://jkkdy.github.io/diffractix/api/states/) |
| Share parameters and write symbolic expressions | [Parameters and symbols](https://jkkdy.github.io/diffractix/api/graph/) |
| Run a design and inspect propagation | [Simulation](https://jkkdy.github.io/diffractix/api/simulation/) and [Simulation result](https://jkkdy.github.io/diffractix/api/simulation-result/) |
| Set up an optimization and inspect its outcome | [Solver](https://jkkdy.github.io/diffractix/api/solver/), [Objectives and constraints](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/), and [Solution](https://jkkdy.github.io/diffractix/api/solution/) |
| Choose a numerical backend | [Numerical backend](https://jkkdy.github.io/diffractix/api/backend/) |
| Draw a propagation trace | [Plotting](https://jkkdy.github.io/diffractix/api/plotting/) |

### System

Describe an optical design, then build it into a [Simulation](https://jkkdy.github.io/diffractix/api/simulation/).

- [Add elements](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.add) and [set the source](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.set_source).
- [Bind symbols](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.bind) and [add constraints](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.require).
- [Build the system](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build).

Use the [declaring guide](https://jkkdy.github.io/diffractix/guide/declaring/) to assemble your first system.

### `diffractix.System` {#diffractix.System}

A sequence of elements that light propagates through, together with design constraints.

A system specifies the optical design; [`build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build) turns it into a [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)
that can be run and optimized. Elements without a position follow the
previous element directly. Elements given a position with `z` start there.
The gap before them is filled with a [`Space`](https://jkkdy.github.io/diffractix/api/elements/#diffractix.Space) in the medium the light is already in.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*elements` | `OpticalElement, CompositeElement or iterable of them` | Elements to add, in propagation order. See [`add`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.add). | `()` |
| `source` | `(Ray, RayBundle or GaussianBeam)` | Light entering the system. See [`set_source`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.set_source). Defaults to `None`; one is required before [`build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build). | `None` |
| `ambient_n` | `float or Parameter` | Ambient refractive index: the medium around the elements. Defaults to 1.0. | `1.0` |

Examples:

```pycon
>>> from diffractix import Ray, Space, System, ThinLens
>>> from diffractix.units import mm
>>> system = System(
...     ThinLens(f=100 * mm), Space(d=100 * mm),
...     source=Ray.from_angle(x=1 * mm, theta=0, wavelength=1064e-9),
... )
>>> round(float(system.build().run().final.x), 9)
0.0
```

#### `ambient_n`

`property` {#diffractix.System.ambient_n}

Ambient refractive index: the medium around the elements.

Composites use it as their default `ambient_n`, and light entering the
system without its own `n` starts in it.

#### `placements`

`property` {#diffractix.System.placements}

Placements: one entry per added element or composite, with its requested position, in propagation order.

#### `elements`

`property` {#diffractix.System.elements}

Elements: the added elements and composites, in propagation order.

Composites are not expanded into their constituent parts.

#### `bindings`

`property` {#diffractix.System.bindings}

Bindings: values the system provides for Symbols, by key.

This includes `"ambient_n"`. Elements and the input add their own bindings
at [`build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build).

#### `system_constraints`

`property` {#diffractix.System.system_constraints}

Constraints: those added to the system with [`require`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.require).

#### `constraints`

`property` {#diffractix.System.constraints}

Constraints: those of the system, its input, and its elements and their parts.

Constraints that [`build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build) generates, such as refractive index continuity,
are not included.

#### `set_ambient_n(ambient_n)` {#diffractix.System.set_ambient_n}

Set the ambient refractive index.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `ambient_n` | `float or Parameter` | Refractive index of the medium around the elements. A number becomes a fixed [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) named `"ambient_n"`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `System` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If the index is not finite and positive. |

#### `add(*elements, z=None, at=None, index=None)` {#diffractix.System.add}

Add elements, optionally at an absolute position.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*elements` | `OpticalElement, CompositeElement or iterable of them` | Elements to add, in propagation order. A list or tuple is unpacked into its elements, so passing one is the same as passing its contents directly. | `()` |
| `z` | `float or Node` | Position along the axis [m] of one point of the element, chosen by `at`. Requires a single element. Defaults to `None`: the element follows the previous one directly. | `None` |
| `at` | `(str, OpticalElement, CompositeElement, float or Node)` | Which point of the element `z` refers to: `"front"`, `"center"` or `"back"`; a part of the added composite, meaning that part's front; or a length [m] measured from the element's front. Requires `z`. Defaults to `"front"`. | `None` |
| `index` | `int` | Position in the list of placements to insert at; negative values count from the end. Defaults to appending. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `System` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If an item is not an element or composite, or if `z`, `at` or `index` has the wrong type. |
| `ValueError` | If no element is given, `z` is given with several elements, `at` is given without `z`, `at` is not part of the added composite, or the resulting front position is negative. |

Notes

A position given with `z` must not lie before the end of the preceding
element: [`build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build) raises an error if the gap before it would be
negative.

Examples:

A lens placed at an absolute position gets a generated gap in front of it:

```pycon
>>> from diffractix import Ray, System, ThinLens
>>> from diffractix.units import mm
>>> lens = ThinLens(f=50 * mm)
>>> system = System(source=Ray.from_angle(x=0, theta=0, wavelength=1064e-9)).add(lens, z=30 * mm)
>>> round(float(system.build().run()[lens].z_start) / mm, 9)
30.0
```

#### `set_source(source)` {#diffractix.System.set_source}

Set the light entering the system, replacing any earlier source.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `source` | `(Ray, RayBundle or GaussianBeam)` | The light state at the start of the system. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `System` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `source` is not a [`Ray`](https://jkkdy.github.io/diffractix/api/ray/#diffractix.Ray), [`RayBundle`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle) or [`GaussianBeam`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam), or is a numerical state rather than one built by the user. |

#### `bind(key, value)` {#diffractix.System.bind}

Provide a value for a [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol).

Elements can depend on values that are only known in the system, such as the
ambient index or the wavelength; they refer to them with a [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol), which is
replaced by the bound value at [`build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `hashable` | Key of the [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol), for example `"wavelength"`. | *required* |
| `value` | `(float, complex or Node)` | The value. A real number becomes a fixed [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) named after a string key; a complex number becomes a constant. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `System` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `key` is not hashable or [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is not a number or [`Node`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.Node). |

#### `require(*constraints, label=None)` {#diffractix.System.require}

Attach constraints that must hold in any optimization of this system.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*constraints` | `(Comparison, Constraint or callable)` | Comparisons such as `space.d <= 100 * mm`, [`Constraint`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Constraint) objects, or callables without arguments that return a comparison. | `()` |
| `label` | `str` | Name for a single comparison, used in reports. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `System` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `label` is given with several constraints or with a [`Constraint`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Constraint). |

Notes

Callables must be differentiable by the numerical backend; diffractix does
not check this.

#### `build()` {#diffractix.System.build}

Validate the system and compile it into a simulation.

Returns:

| Type | Description |
| --- | --- |
| `Simulation` | The compiled system. It is a snapshot: later changes to the system, its elements or their parameters do not affect it. Call `build` again to reflect those changes. |

Raises:

| Type | Description |
| --- | --- |
| `[\`SystemValidationError\`][diffractix.system.errors.SystemValidationError]` | If the system has no input or an element is invalid. All problems are listed together. |
| `ValueError` | If the refractive index the light arrives in does not match what an element expects, two sources bind the same [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol), a [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol) has no value, or a constraint is constant and violated. |

### `diffractix.SystemValidationError` {#diffractix.SystemValidationError}

Bases: `ValueError`

Raised by [`System.build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build) when the system is invalid, listing every problem found.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `errors` | `tuple of str` | One message per problem. |

## Elements

### Built-in elements

Use these elements directly in a [System](https://jkkdy.github.io/diffractix/api/system/). To define your own, see [Custom elements](https://jkkdy.github.io/diffractix/api/custom-elements/).

### Free space and media {#free-space-and-media}

#### `diffractix.Space`

`dataclass` {#diffractix.Space}

Bases: `OpticalElement`

Free propagation through a homogeneous medium.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `d` | `float or Node` | Length [m]. | *required* |
| `n` | `float or Node` | Refractive index of the medium inside the space. Defaults to `None`: the medium before the space continues. | `None` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Space1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `d` is a negative number. |

Notes

Requires `d >= 0` and `n > 0`, which matters when they are variable.

##### `matrix`

`property` {#diffractix.Space.matrix}

Ray-transfer matrix: `((1, d), (0, 1))`.

##### `element_length`

`property` {#diffractix.Space.element_length}

Element length [m]: `d`.

##### `refractive_index`

`property` {#diffractix.Space.refractive_index}

Refractive index: `n`, the medium inside the space, or `None` to continue the medium before it.

#### `diffractix.Interface`

`dataclass` {#diffractix.Interface}

Bases: `OpticalElement`

A flat or curved boundary between two media, where light refracts.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n1` | `float or Node` | Refractive index before the interface. | *required* |
| `n2` | `float or Node` | Refractive index after the interface. | *required* |
| `R` | `float or Node` | Radius of curvature [m]: positive when the centre of curvature lies after the interface (convex towards the incoming light), negative when it lies before. Defaults to `inf`, a flat interface. | `inf` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Interface1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `R` is zero when the system is built. |

Notes

Requires `n1 > 0` and `n2 > 0`. `n1` must match the medium the light
arrives in, or the system cannot be built.

##### `matrix`

`property` {#diffractix.Interface.matrix}

Ray-transfer matrix: `((1, 0), ((n1 - n2) / (n2 * R), n1 / n2))`, for physical angles.

##### `element_length`

`property` {#diffractix.Interface.element_length}

Element length [m]: 0.

##### `refractive_index`

`property` {#diffractix.Interface.refractive_index}

Refractive index: `n2`, the medium after the interface.

##### `validate()` {#diffractix.Interface.validate}

Check the element, and that the radius is not zero.

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `R` is zero. |

#### `diffractix.GRIN`

`dataclass` {#diffractix.GRIN}

Bases: `OpticalElement`

A gradient-index (GRIN) medium with a parabolic index profile.

The index falls off with distance `r` from the axis as
`n(r) = n * (1 - (g * r)**2 / 2)`. Rays follow sine-shaped paths about the
axis with period `2 * pi / g`, so the medium acts like a sequence of lenses.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `d` | `float or Node` | Length [m]. | *required* |
| `g` | `float or Node` | Gradient constant [1/m]. | *required* |
| `n` | `float or Node` | Refractive index on the axis. | *required* |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"GRIN1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `d` is a negative number. |

Notes

Requires `d >= 0` and `n > 0`. To enter or leave the medium from a
different index, place an [`Interface`](https://jkkdy.github.io/diffractix/api/elements/#diffractix.Interface) on each side.

##### `matrix`

`property` {#diffractix.GRIN.matrix}

Ray-transfer matrix: `((cos(g d), sin(g d) / g), (-g sin(g d), cos(g d)))`.

##### `element_length`

`property` {#diffractix.GRIN.element_length}

Element length [m]: `d`.

##### `refractive_index`

`property` {#diffractix.GRIN.refractive_index}

Refractive index: `n`, the on-axis index inside the medium.

### Focusing and reflection {#focusing-and-reflection}

#### `diffractix.ThinLens`

`dataclass` {#diffractix.ThinLens}

Bases: `OpticalElement`

An ideal thin lens.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `float or Node` | Focal length [m]: positive for a converging lens, negative for a diverging one. Must not be zero. | *required* |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"ThinLens1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `f` is zero when the system is built. |

Examples:

A ray parallel to the axis crosses it one focal length behind the lens:

```pycon
>>> from diffractix import Ray, Space, System, ThinLens
>>> from diffractix.units import mm
>>> system = System(ThinLens(f=100 * mm), Space(d=100 * mm), source=Ray.from_angle(x=1 * mm, theta=0, wavelength=1064e-9))
>>> round(float(system.build().run().final.x) / mm, 9)
0.0
```

##### `matrix`

`property` {#diffractix.ThinLens.matrix}

Ray-transfer matrix: `((1, 0), (-1/f, 1))`.

##### `element_length`

`property` {#diffractix.ThinLens.element_length}

Element length [m]: 0.

##### `validate()` {#diffractix.ThinLens.validate}

Check the element, and that the focal length is not zero.

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `f` is zero. |

#### `diffractix.Mirror`

`dataclass` {#diffractix.Mirror}

Bases: `OpticalElement`

A flat or curved mirror.

The optical path is unfolded: after the mirror, light keeps travelling in +z,
so a reflecting system is laid out as a straight line.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `R` | `float or Node` | Radius of curvature [m]: positive for a concave (focusing) mirror, negative for a convex one. Defaults to `inf`, a flat mirror. The focal length is `R / 2`. | `inf` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Mirror1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `R` is zero when the system is built. |

##### `matrix`

`property` {#diffractix.Mirror.matrix}

Ray-transfer matrix: `((1, 0), (-2/R, 1))`.

##### `element_length`

`property` {#diffractix.Mirror.element_length}

Element length [m]: 0.

##### `validate()` {#diffractix.Mirror.validate}

Check the element, and that the radius is not zero.

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `R` is zero. |

### Apertures and observation {#apertures-and-observation}

#### `diffractix.GaussianAperture`

`dataclass` {#diffractix.GaussianAperture}

Bases: `OpticalElement`

A soft aperture with Gaussian amplitude transmission `exp(-r**2 / a**2)`.

It narrows a Gaussian beam. Use it with [`GaussianBeam`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam) inputs only; the
transmitted power is not tracked.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `a` | `float or Node` | Radius [m] at which the amplitude transmission falls to 1/e. | *required* |
| `wavelength` | `float or Node` | Vacuum wavelength [m]. Defaults to the wavelength of the beam. | `make_symbol(WAVELENGTH)` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"GaussianAperture1"`. | `None` |

Notes

Requires `a > 0`, which matters when it is variable.

##### `matrix`

`property` {#diffractix.GaussianAperture.matrix}

Ray-transfer matrix in a medium of index 1: `((1, 0), (-1j * wavelength / (pi * a**2), 1))`.

In a simulation, the index of the surrounding medium is used instead of 1.

##### `element_length`

`property` {#diffractix.GaussianAperture.element_length}

Element length [m]: 0.

#### `diffractix.Plane`

`dataclass` {#diffractix.Plane}

Bases: `OpticalElement`

A reference plane: a named position with no effect on the light.

Use it to read results at a position, or to place targets and constraints there.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Plane1"`. | `None` |

##### `matrix`

`property` {#diffractix.Plane.matrix}

Ray-transfer matrix: the identity.

##### `element_length`

`property` {#diffractix.Plane.element_length}

Element length [m]: 0.

### Matrix-defined elements {#matrix-defined-elements}

#### `diffractix.ABCD`

`dataclass` {#diffractix.ABCD}

Bases: `OpticalElement`

An element with a given ray-transfer matrix.

Give the entries `A`, `B`, `C`, `D`, or the whole matrix with [`from_matrix`](https://jkkdy.github.io/diffractix/api/elements/#diffractix.ABCD.from_matrix).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `A` | `(float, complex or Node)` | Matrix entries, acting on `[x, theta]`: `B` in [m], `C` in [1/m]. Default to the identity. | `1.0` |
| `B` | `(float, complex or Node)` | Matrix entries, acting on `[x, theta]`: `B` in [m], `C` in [1/m]. Default to the identity. | `1.0` |
| `C` | `(float, complex or Node)` | Matrix entries, acting on `[x, theta]`: `B` in [m], `C` in [1/m]. Default to the identity. | `1.0` |
| `D` | `(float, complex or Node)` | Matrix entries, acting on `[x, theta]`: `B` in [m], `C` in [1/m]. Default to the identity. | `1.0` |
| `d` | `float or Node` | Element length [m]. Defaults to 0. | `0.0` |
| `n` | `float or Node` | Refractive index after the element. Defaults to `None`: the medium is unchanged. | `None` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"ABCD1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `d` is a negative number. |

Notes

When `n` is given, requires `n > 0`, which matters when it is variable.

##### `matrix`

`property`
`writable` {#diffractix.ABCD.matrix}

Ray-transfer matrix: `((A, B), (C, D))`. Can also be set from a `(2, 2)` array.

##### `element_length`

`property` {#diffractix.ABCD.element_length}

Element length [m]: `d`.

##### `refractive_index`

`property` {#diffractix.ABCD.refractive_index}

Refractive index: `n`, or `None` to keep the medium before the element.

##### `from_matrix(matrix, *, d=0.0, n=None, label=None)`

`classmethod` {#diffractix.ABCD.from_matrix}

Create an element from a whole ray-transfer matrix.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `matrix` | `array_like` | The matrix `((A, B), (C, D))`, shape `(2, 2)`. | *required* |
| `d` | `float or Node` | Element length [m]. Defaults to 0. | `0.0` |
| `n` | `float or Node` | Refractive index after the element. Defaults to `None`: the medium is unchanged. | `None` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `ABCD` | The new element. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If [`matrix`](https://jkkdy.github.io/diffractix/api/elements/#diffractix.ABCD.matrix) is not 2 x 2, or `d` is a negative number. |

Examples:

```pycon
>>> from diffractix import ABCD
>>> lens = ABCD.from_matrix([[1.0, 0.0], [-10.0, 1.0]])
>>> float(lens.C.value)
-10.0
```

### Custom elements

Subclass `OpticalElement` to define an optical transformation. `OpticalBase` provides shared parameter and constraint handling.

### `diffractix.OpticalElement`

`dataclass` {#diffractix.OpticalElement}

Bases: `OpticalBase`, `ABC`

Base class for elements: optical components described by a ray-transfer (ABCD) matrix and a length.

Notes

To write a custom element, subclass it with `@dataclass(eq=False, kw_only=True)`,
declare parameters as fields annotated with `Node`, and implement [`matrix`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalElement.matrix)
and [`element_length`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalElement.element_length). Override [`refractive_index`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalBase.refractive_index) if the element sets the
medium after it. When overriding `__post_init__`, call
`super().__post_init__()`.

Matrices act on `[x, theta]` with the physical angle `theta`, not the
reduced angle `n * theta`.

#### `matrix`

`abstractmethod`
`property` {#diffractix.OpticalElement.matrix}

Ray-transfer matrix: `((A, B), (C, D))`, with numbers or graph expressions as entries.

#### `element_length`

`abstractmethod`
`property` {#diffractix.OpticalElement.element_length}

Element length [m]: the distance along the axis the element occupies.

#### `validate()` {#diffractix.OpticalElement.validate}

Check the matrix, length and refractive index before the system is built.

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If an entry, the length or the index has the wrong type. |
| `ValueError` | If the matrix is not 2 x 2. |

#### `__str__()` {#diffractix.OpticalElement.__str__}

Return a readable summary: type, label, length and parameters.

### `diffractix.OpticalBase` {#diffractix.OpticalBase}

Base class for elements, composites and light states, providing their parameters, labels and constraints.

A field annotated with `Node` (or declared with [`parameter`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.parameter)) is a
parameter. Parameters can be made variable and optimized in inverse
design. By default they are fixed and act as constants. Assigning a number
creates a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) or [`ComplexParameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.ComplexParameter) named after the field.
Assigning a graph expression uses it as is. The attribute is a handle to that
value, so `lens.f.variable()` and `lens.f.value` work, and assigning
`lens.f = 0.2` later replaces what the handle points to.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Slab1"`. | `None` |

#### `bindings`

`property` {#diffractix.OpticalBase.bindings}

Bindings: values this provides for Symbols, by key. Empty by default.

#### `refractive_index`

`property` {#diffractix.OpticalBase.refractive_index}

Refractive index: the medium the light is in after this element or state, or `None` if the medium does not change.

For an element with a length, such as a [`Space`](https://jkkdy.github.io/diffractix/api/elements/#diffractix.Space), this is also the medium inside it.

#### `parameter_names`

`property` {#diffractix.OpticalBase.parameter_names}

[`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) names: the parameter fields of this class, in declaration order.

#### `parameters`

`property` {#diffractix.OpticalBase.parameters}

Parameters: the handle of each parameter, in the order of [`parameter_names`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalBase.parameter_names).

#### `values`

`property` {#diffractix.OpticalBase.values}

Values: the current value of each parameter, or `None` where it has none (for example an unbound [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol)).

#### `constraints`

`property` {#diffractix.OpticalBase.constraints}

Constraints: those attached with [`require`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalBase.require).

#### `require(*constraints, label=None)` {#diffractix.OpticalBase.require}

Attach constraints that must hold in any optimization of a system containing this object.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*constraints` | `(Comparison, Constraint or callable)` | Comparisons such as `lens.f > 0`, [`Constraint`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Constraint) objects, or callables without arguments that return a comparison. | `()` |
| `label` | `str` | Name for a single comparison, used in reports. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `OpticalBase` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `label` is given with several constraints or with a [`Constraint`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Constraint). |

Notes

Callables must be differentiable by the numerical backend; diffractix does
not check this.

#### `variable(*parameter_names, **bounds)` {#diffractix.OpticalBase.variable}

Mark parameters as optimization variables, optionally with new bounds.

Parameters are fixed until marked variable. Call with no arguments to mark
every parameter of this object as variable.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*parameter_names` | `str` | Names of parameters to mark variable. Their bounds stay as they are (default: (-inf, +inf)). | `()` |
| `**bounds` | `tuple` | Parameters to mark variable with new bounds, as `name=(lower, upper)`. A `None` endpoint keeps the current one. For a [`ComplexParameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.ComplexParameter), supply a pair of intervals in real, imaginary order. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `OpticalBase` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If a name is unknown, given both plainly and with bounds, or a bounds pair is invalid or excludes the current value. |
| `TypeError` | If a named parameter holds an expression rather than a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter). |

Notes

The call is atomic: if anything is invalid, no parameter changes.

Examples:

```pycon
>>> from diffractix import ThickLens
>>> from diffractix.units import mm
>>> lens = ThickLens(d=6 * mm, n=1.5, R1=100 * mm, R2=-100 * mm)
>>> lens = lens.variable(R1=(50 * mm, 200 * mm), d=(3 * mm, 10 * mm))
>>> lens.R1.node.is_variable, lens.R2.node.is_variable
(True, False)
```

```pycon
>>> from diffractix import GaussianBeam
>>> beam = GaussianBeam(q=0.02 + 0.04j, wavelength=1e-6)
>>> _ = beam.variable(q=((-0.1, 0.1), (0.01, 0.2)))
>>> beam.q.bounds
((-0.1, 0.1), (0.01, 0.2))
```

#### `fixed(*parameter_names)` {#diffractix.OpticalBase.fixed}

Mark parameters as fixed, so the optimizer does not change them.

Parameters are fixed by default; use this to undo [`variable`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalBase.variable). Call with
no arguments to fix every parameter of this object that holds a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*parameter_names` | `str` | Names of parameters to fix. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `OpticalBase` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If a name is unknown. |
| `TypeError` | If a named parameter holds an expression rather than a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter). |

### `diffractix.parameter(default=None)` {#diffractix.parameter}

Declare a dataclass field as a parameter.

Fields annotated with `Node` are parameters automatically. Use this for a
parameter whose annotation is something else.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `(float, complex or Node)` | Default value. Defaults to `None`, meaning no value. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Field` | The field, marked as a parameter. |

Examples:

```pycon
>>> from dataclasses import dataclass
>>> from diffractix import OpticalElement, parameter
>>> @dataclass(eq=False, kw_only=True)
... class Lens(OpticalElement):
...     f: float = parameter(0.1)
...
...     @property
...     def matrix(self):
...         return ((1, 0), (-1 / self.f, 1))
...
...     @property
...     def element_length(self):
...         return 0.0
>>> Lens().f.value
0.1
```

## Composites

### Built-in composites

Use these assemblies as elements in a [System](https://jkkdy.github.io/diffractix/api/system/). See [Custom composites](https://jkkdy.github.io/diffractix/api/custom-composites/) to define an assembly.

### Lenses and slabs {#lenses-and-slabs}

#### `diffractix.ThickLens` {#diffractix.ThickLens}

Bases: `CompositeElement`

A lens with thickness and two curved surfaces.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `d` | `float or Node` | Centre thickness [m]. | *required* |
| `n` | `float or Node` | Refractive index of the lens material. | *required* |
| `R1` | `float or Node` | Radius of curvature of the front surface [m]. Defaults to `inf`, flat. | `inf` |
| `R2` | `float or Node` | Radius of curvature of the back surface [m]. Defaults to `inf`, flat. | `inf` |
| `ambient_n` | `float or Node` | Refractive index outside the lens. Defaults to the system's ambient index. | `AMBIENT_N` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"ThickLens1"`. | `None` |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `front` | `Interface` | Front surface, radius `R1`. |
| `body` | `Space` | The lens material, of length `d`. |
| `back` | `Interface` | Back surface, radius `R2`. |

Notes

A radius is positive when its centre of curvature lies after the surface, so a
biconvex lens has `R1 > 0` and `R2 < 0`.

#### `diffractix.Slab` {#diffractix.Slab}

Bases: `CompositeElement`

A block of material with flat faces, such as a window, filter or crystal.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `d` | `float or Node` | Thickness [m]. | *required* |
| `n` | `float or Node` | Refractive index of the material. | *required* |
| `ambient_n` | `float or Node` | Refractive index outside the block. Defaults to the system's ambient index. | `AMBIENT_N` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Slab1"`. | `None` |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `front` | `Interface` | Entry face, from `ambient_n` to `n`. |
| `body` | `Space` | The material, of length `d`. |
| `back` | `Interface` | Exit face, from `n` to `ambient_n`. |

### Relays {#relays}

#### `diffractix.Telescope` {#diffractix.Telescope}

Bases: `CompositeElement`

Two thin lenses spaced `f1 + f2` apart: an afocal telescope.

A collimated input leaves collimated, with its radius scaled by `f2 / f1`.
With two positive lenses it is a Keplerian telescope (the image is inverted);
with a negative first lens, a Galilean one.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f1` | `float or Node` | Focal length of the first lens [m]. | *required* |
| `f2` | `float or Node` | Focal length of the second lens [m]. | *required* |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Telescope1"`. | `None` |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `lens1` | `ThinLens` | First lens, focal length `f1`. |
| `space` | `Space` | Gap of length `f1 + f2`. |
| `lens2` | `ThinLens` | Second lens, focal length `f2`. |

Examples:

```pycon
>>> from diffractix import Ray, System, Telescope
>>> from diffractix.units import mm
>>> system = System(Telescope(f1=50 * mm, f2=100 * mm), source=Ray.from_angle(x=1 * mm, theta=0, wavelength=1064e-9))
>>> round(float(system.build().run().final.x) / mm, 9)
-2.0
```

#### `diffractix.FourF` {#diffractix.FourF}

Bases: `CompositeElement`

A 4f relay: a telescope with one focal length of space before and after it.

The input plane is imaged onto the output plane with magnification
`-f2 / f1`, and its Fourier transform lies inside the telescope, `f1` after
the first lens.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f1` | `float or Node` | Focal length of the first lens [m]. | *required* |
| `f2` | `float or Node` | Focal length of the second lens [m]. | *required* |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"FourF1"`. | `None` |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `input_space` | `Space` | Gap of length `f1` before the telescope. |
| `telescope` | `Telescope` | The two lenses, `f1 + f2` apart: `telescope.lens1`, `telescope.space` and `telescope.lens2`. |
| `output_space` | `Space` | Gap of length `f2` after the telescope. |

### Custom composites

Subclass `CompositeElement` to assemble named elements into a reusable component.

### `diffractix.CompositeElement` {#diffractix.CompositeElement}

Bases: `OpticalBase`, `Sequence`

Base class for composites: a sequence of named elements, used as one unit.

A composite is added to a system like an element. Its constituents are the public
attributes that hold elements or composites, in the order they were assigned,
which is the order light passes through them. Composites may contain further composites.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Slab1"`. | `None` |

Notes

To write a composite, subclass it and in `__init__`: call
`super().__init__(label)` first, assign the parameters (fields annotated
with `Node`), then assign the parts as attributes in propagation order.

Examples:

```pycon
>>> from diffractix import CompositeElement, Node, Space, ThinLens
>>> class Relay(CompositeElement):
...     f: Node
...
...     def __init__(self, *, f, label=None):
...         super().__init__(label)
...         self.f = f
...         self.lens = ThinLens(f=self.f)
...         self.gap = Space(d=2 * self.f)
>>> relay = Relay(f=0.1)
>>> relay.parameter_names, relay.element_names
(('f',), ('lens', 'gap'))
```

Both parts follow the parameter:

```pycon
>>> relay.f = 0.2
>>> float(relay.gap.d.value)
0.4
```

#### `named_elements`

`property` {#diffractix.CompositeElement.named_elements}

Named parts: `(attribute name, part)` pairs of the direct parts, in propagation order.

#### `elements`

`property` {#diffractix.CompositeElement.elements}

Direct parts: the elements and composites assigned directly, in propagation order.

#### `element_names`

`property` {#diffractix.CompositeElement.element_names}

Direct part names: the attribute names of the direct parts, in propagation order.

#### `bindings`

`property` {#diffractix.CompositeElement.bindings}

Bindings: values the elements inside provide for Symbols, by key.

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If two different elements provide a value for the same [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol). |

#### `leaf_elements`

`property` {#diffractix.CompositeElement.leaf_elements}

Elements: every element inside, nested composites included, in propagation order.

#### `element_length`

`property` {#diffractix.CompositeElement.element_length}

Element length [m]: the sum of the lengths of the elements inside.

#### `walk(prefix='')` {#diffractix.CompositeElement.walk}

Yield every element inside, nested composites included, with its path.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `prefix` | `str` | Path to put in front of every path. Defaults to `""`. | `''` |

Yields:

| Name | Type | Description |
| --- | --- | --- |
| `path` | `str` | Attribute names joined by dots, for example `"relay.lens"`. |
| `element` | `OpticalElement` | The element. |

Examples:

```pycon
>>> from diffractix import FourF
>>> [path for path, _ in FourF(f1=0.1, f2=0.2).walk()]
['input_space', 'telescope.lens1', 'telescope.space', 'telescope.lens2', 'output_space']
```

#### `__len__()` {#diffractix.CompositeElement.__len__}

Return the number of direct parts.

#### `__iter__()` {#diffractix.CompositeElement.__iter__}

Iterate over the direct parts, in propagation order.

#### `__getitem__(index)` {#diffractix.CompositeElement.__getitem__}

Return a direct part by position.

## Sources and states

### Overview

Pass a [Ray](https://jkkdy.github.io/diffractix/api/ray/), [RayBundle](https://jkkdy.github.io/diffractix/api/ray-bundle/), or [GaussianBeam](https://jkkdy.github.io/diffractix/api/gaussian-beam/) to a [System](https://jkkdy.github.io/diffractix/api/system/) as its source. A [Simulation result](https://jkkdy.github.io/diffractix/api/simulation-result/) exposes numerical states at each stage.

The base classes below define numerical conversion and paraxial propagation.

### `diffractix.OpticalState`

`dataclass` {#diffractix.OpticalState}

Bases: `OpticalBase`

Base class for the light at one position on the optical axis.

Fields may be numbers or graph expressions (Parameters, Symbols), which are
evaluated when the system is built and run. Results hold numerical copies,
made by [`numeric`](https://jkkdy.github.io/diffractix/api/states/#diffractix.OpticalState.numeric).

Notes

To write a custom input, subclass [`ParaxialState`](https://jkkdy.github.io/diffractix/api/states/#diffractix.ParaxialState) with `@dataclass`. Fields
annotated with `Node` (or declared with `parameter()`) accept numbers or
graph expressions, as for elements; other fields stay plain values.

#### `numerical_type()`

`classmethod` {#diffractix.OpticalState.numerical_type}

Return the numerical version of this class: the same state, built from numbers instead of graph expressions.

#### `numeric(bindings={})` {#diffractix.OpticalState.numeric}

Return a numerical copy of this state, with every field evaluated now.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `bindings` | `Mapping` | Values for Symbols, by key. Defaults to `{}`. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `OpticalState` | The same state holding numbers. Parameters use their current values, variable ones included. |

### `diffractix.ParaxialState`

`dataclass` {#diffractix.ParaxialState}

Bases: `OpticalState`, `ABC`

Base class for light described by ray-transfer (ABCD) matrices.

[`Ray`](https://jkkdy.github.io/diffractix/api/ray/#diffractix.Ray), [`RayBundle`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle) and [`GaussianBeam`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam) are the built-in kinds. Subclass it to
add another.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `result_columns` | `tuple of str` | Quantities shown for each stage when a result is printed. |

#### `propagate(A, B, C, D, n)`

`abstractmethod` {#diffractix.ParaxialState.propagate}

Return the state after a first-order (ABCD) transformation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `A` | `float` | Elements of the ray-transfer matrix. | *required* |
| `B` | `float` | Elements of the ray-transfer matrix. | *required* |
| `C` | `float` | Elements of the ray-transfer matrix. | *required* |
| `D` | `float` | Elements of the ray-transfer matrix. | *required* |
| `n` | `float` | Refractive index after the transformation. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `ParaxialState` | The new state, of the same type; `self` is unchanged. |

### Ray

Trace one paraxial ray.

### `diffractix.Ray`

`dataclass` {#diffractix.Ray}

Bases: `ParaxialState`

A single paraxial ray: its height and angle at one position on the optical axis.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `float or Node` | Transverse position [m], measured from the optical axis. | *required* |
| `theta` | `float or Node` | Angle to the optical axis [rad]: the physical angle in the ray's medium, not the reduced angle `n * theta` used in some texts. | *required* |
| `n` | `float or Node` | Refractive index of the medium. Defaults to the system's ambient index (`System(ambient_n=...)`). | `make_symbol(AMBIENT_N)` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"Ray1"`. | `None` |

See Also

[`RayBundle`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle) : Many rays traced together.
[`GaussianBeam`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam) : A beam with a finite width and diffraction.

Examples:

```pycon
>>> from diffractix import Ray, Space, System
>>> from diffractix.units import mm, mrad
>>> ray = Ray.from_angle(x=1 * mm, theta=2 * mrad, wavelength=1064e-9)
>>> result = System(Space(d=100 * mm), source=ray).build().run()
>>> round(float(result.final.x) / mm, 6)
1.2
```

#### `refractive_index`

`property` {#diffractix.Ray.refractive_index}

Refractive index: the medium the ray is in (the same as `n`).

#### `vector`

`property` {#diffractix.Ray.vector}

Ray vector: the array `[x, theta]`, in [m] and [rad].

#### `propagate(A, B, C, D, n)` {#diffractix.Ray.propagate}

Return the ray after a first-order (ABCD) transformation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `A` | `float` | Elements of the ray-transfer matrix, acting on `[x, theta]`. | *required* |
| `B` | `float` | Elements of the ray-transfer matrix, acting on `[x, theta]`. | *required* |
| `C` | `float` | Elements of the ray-transfer matrix, acting on `[x, theta]`. | *required* |
| `D` | `float` | Elements of the ray-transfer matrix, acting on `[x, theta]`. | *required* |
| `n` | `float` | Refractive index after the transformation. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Ray` | The new ray, of the same type; `self` is unchanged. |

#### `x_at_z(z)` {#diffractix.Ray.x_at_z}

Return the transverse position after free propagation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `z` | `float` | Distance [m] along the axis from the ray's position; negative values look back. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `float` | Transverse position [m]: `x + z * theta`. `theta` is the physical angle, so the index does not enter. Assumes a homogeneous medium with no elements in between. |

#### `__str__()` {#diffractix.Ray.__str__}

Return a readable summary of the ray.

### RayBundle

Trace a group of rays and inspect their distribution.

### `diffractix.RayBundle`

`dataclass` {#diffractix.RayBundle}

Bases: `ParaxialState`

Many paraxial rays traced together through the same system.

Usually created with [`parallel`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle.parallel) or [`converging`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle.converging).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `array_like` | Transverse position of each ray [m], one-dimensional. | *required* |
| `theta` | `array_like` | Angle of each ray to the optical axis [rad]: the physical angle in the rays' medium, not the reduced angle `n * theta`. Same shape as [`x`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.x). | *required* |
| `n` | `float or Node` | Refractive index of the medium. Defaults to the system's ambient index. | `make_symbol(AMBIENT_N)` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"RayBundle1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If [`x`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.x) and `theta` differ in shape or are not one-dimensional. |

See Also

Ray : A single ray.

Examples:

```pycon
>>> from diffractix import RayBundle
>>> from diffractix.units import mm
>>> bundle = RayBundle.parallel(radius=2 * mm, count=5)
>>> [round(float(x) / mm, 6) for x in bundle.x]
[-2.0, -1.0, 0.0, 1.0, 2.0]
```

#### `refractive_index`

`property` {#diffractix.RayBundle.refractive_index}

Refractive index: the medium the rays are in (the same as `n`).

#### `size`

`property` {#diffractix.RayBundle.size}

Size: the number of rays.

#### `vectors`

`property` {#diffractix.RayBundle.vectors}

Ray vectors: an array of shape `(2, size)`, positions [m] then angles [rad].

#### `centroid`

`property` {#diffractix.RayBundle.centroid}

Centroid [m]: the mean ray position. NaN for an empty bundle.

#### `mean_angle`

`property` {#diffractix.RayBundle.mean_angle}

Mean angle [rad]: the mean ray angle. NaN for an empty bundle.

#### `position_spread`

`property` {#diffractix.RayBundle.position_spread}

Position spread [m]: the standard deviation of the positions. NaN for an empty bundle.

#### `angular_spread`

`property` {#diffractix.RayBundle.angular_spread}

Angular spread [rad]: the standard deviation of the angles. NaN for an empty bundle.

#### `rms_x`

`property` {#diffractix.RayBundle.rms_x}

RMS height [m]: the root-mean-square distance from the axis. NaN for an empty bundle.

#### `parallel(radius, count, n=1.0)`

`classmethod` {#diffractix.RayBundle.parallel}

Create evenly spaced rays parallel to the axis.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `radius` | `float` | Half-width of the bundle [m]: the rays span `-radius` to `+radius`. Zero puts every ray on the axis. | *required* |
| `count` | `int` | Number of rays, at least 1. A single ray is on the axis. | *required* |
| `n` | `float` | Refractive index of the medium. Defaults to 1, not to the system's ambient index. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `RayBundle` | The new bundle. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `count` is not an integer. |
| `ValueError` | If `count` is less than 1, or `radius` is negative or not finite. |

#### `converging(radius, count, focal_distance, n=1.0)`

`classmethod` {#diffractix.RayBundle.converging}

Create evenly spaced rays aimed at a point on the axis.

The ray at height `x` gets the angle `-x / focal_distance`, so all rays
cross the axis at `focal_distance` ahead of where the bundle starts.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `radius` | `float` | Half-width of the bundle [m]. | *required* |
| `count` | `int` | Number of rays, at least 1. A single ray is on the axis. | *required* |
| `focal_distance` | `float` | Distance to the crossing point [m]. Negative values give rays diverging from a point behind the start; `inf` gives parallel rays. | *required* |
| `n` | `float` | Refractive index of the medium. Defaults to 1, not to the system's ambient index. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `RayBundle` | The new bundle. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `count` is not an integer. |
| `ValueError` | If `count` is less than 1, `radius` is negative or not finite, or `focal_distance` is zero or NaN. |

#### `propagate(A, B, C, D, n)` {#diffractix.RayBundle.propagate}

Return the bundle after a first-order (ABCD) transformation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `A` | `float` | Elements of the ray-transfer matrix, acting on each `[x, theta]`. | *required* |
| `B` | `float` | Elements of the ray-transfer matrix, acting on each `[x, theta]`. | *required* |
| `C` | `float` | Elements of the ray-transfer matrix, acting on each `[x, theta]`. | *required* |
| `D` | `float` | Elements of the ray-transfer matrix, acting on each `[x, theta]`. | *required* |
| `n` | `float` | Refractive index after the transformation. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `RayBundle` | The new bundle, of the same type; `self` is unchanged. |

#### `x_at_z(z)` {#diffractix.RayBundle.x_at_z}

Return the transverse positions after free propagation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `z` | `float or array_like` | Distance [m] along the axis from the bundle's position; negative values look back. An array of shape `(k, 1)` gives positions at `k` distances. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `ndarray` | Transverse positions [m]: `x + z * theta` per ray. `theta` is the physical angle, so the index does not enter. Assumes a homogeneous medium with no elements in between. |

#### `__str__()` {#diffractix.RayBundle.__str__}

Return a readable summary of the bundle.

### GaussianBeam

Create and propagate a Gaussian beam or compare it with a target mode.

### `diffractix.GaussianBeam`

`dataclass` {#diffractix.GaussianBeam}

Bases: `ParaxialState`

A fundamental (TEM00) Gaussian beam at one position on the optical axis.

The beam is canonically described by its complex beam parameter `q`. It is
usually created with a factory rather than from `q` directly:
[`from_waist`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.from_waist), [`from_w_and_R`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.from_w_and_R), [`from_divergence`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.from_divergence) or
[`from_fiber_tip`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.from_fiber_tip).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `q` | `complex or Node` | Complex beam parameter [m]: `q = z + i z_R`, where `z` is the distance past the waist and `z_R` the Rayleigh range. Its imaginary part must be positive. A declared beam exposes this field as an [`InputNode`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.graph.InputNode); use [`GaussianBeam.numeric`](https://jkkdy.github.io/diffractix/api/states/#diffractix.OpticalState.numeric) for a numerical copy. | *required* |
| `wavelength` | `float or Node` | Vacuum wavelength [m]. | *required* |
| `n` | `float or Node` | Refractive index of the medium. Defaults to the system's ambient index (`System(ambient_n=...)`). | `make_symbol(AMBIENT_N)` |
| `label` | `str` | Name used in results and messages. Defaults to an automatic name such as `"GaussianBeam1"`. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `q` is not finite or its imaginary part is not positive. Checked only for concrete values, not inside JIT-compiled code. |

See Also

Ray, [`RayBundle`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle) : Geometric rays.

Notes

Width and curvature follow from `1/q = 1/R - i * wavelength / (pi * n * w**2)`.
A transformation with ray-transfer matrix `[[A, B], [C, D]]` maps `q` to
`(A q + B) / (C q + D)`.

Signs: `R > 0` for a diverging beam and `R < 0` for a converging one;
`z0 > 0` when the waist lies ahead.

Examples:

```pycon
>>> from diffractix import GaussianBeam, units
>>> from diffractix.units import mm, mrad, nm
>>> beam = GaussianBeam.from_waist(w0=0.5 * mm, wavelength=1064 * nm)
>>> units.format(beam.numeric().divergence_angle, mrad)
'0.6774 mrad'
```

#### `refractive_index`

`property` {#diffractix.GaussianBeam.refractive_index}

Refractive index: the medium the beam is in (the same as `n`).

#### `bindings`

`property` {#diffractix.GaussianBeam.bindings}

Bindings: values this beam provides to the system, namely its wavelength for elements that need it.

#### `w`

`property` {#diffractix.GaussianBeam.w}

Beam radius [m]: where the intensity falls to 1/e² of its peak.

#### `R`

`property` {#diffractix.GaussianBeam.R}

Wavefront radius of curvature [m]: positive when diverging, negative when converging, `inf` at the waist.

#### `z_r`

`property` {#diffractix.GaussianBeam.z_r}

Rayleigh range [m]: the distance from the waist over which the area doubles.

#### `z0`

`property` {#diffractix.GaussianBeam.z0}

Waist position [m]: distance to the waist, positive ahead (converging), negative behind (diverging).

#### `w0`

`property` {#diffractix.GaussianBeam.w0}

Waist radius [m]: the smallest radius the beam reaches.

#### `divergence_angle`

`property` {#diffractix.GaussianBeam.divergence_angle}

Divergence [rad]: the far-field half-angle, `wavelength / (pi * n * w0)`.

#### `NA`

`property` {#diffractix.GaussianBeam.NA}

Numerical aperture: `n * divergence_angle`, for matching fibers or objectives.

#### `gouy_phase`

`property` {#diffractix.GaussianBeam.gouy_phase}

Gouy phase [rad]: `arctan(z / z_R)`, with `z` the distance past the waist.

#### `b`

`property` {#diffractix.GaussianBeam.b}

Confocal parameter [m]: twice the Rayleigh range.

#### `propagate(A, B, C, D, n)` {#diffractix.GaussianBeam.propagate}

Return the beam after a first-order (ABCD) transformation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `A` | `float` | Elements of the ray-transfer matrix. | *required* |
| `B` | `float` | Elements of the ray-transfer matrix. | *required* |
| `C` | `float` | Elements of the ray-transfer matrix. | *required* |
| `D` | `float` | Elements of the ray-transfer matrix. | *required* |
| `n` | `float` | Refractive index after the transformation. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `GaussianBeam` | The new beam, with `q' = (A q + B) / (C q + D)`; `self` is unchanged. |

#### `R_at_z(z)` {#diffractix.GaussianBeam.R_at_z}

Return the wavefront radius of curvature after free propagation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `z` | `float` | Distance [m] along the axis from the beam's position; negative values look back. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `float` | Radius of curvature [m]. Assumes a homogeneous medium with no elements in between. |

#### `w_at_z(z)` {#diffractix.GaussianBeam.w_at_z}

Return the beam radius after free propagation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `z` | `float` | Distance [m] along the axis from the beam's position; negative values look back. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `float` | Beam radius [m]. Assumes a homogeneous medium with no elements in between. |

#### `overlap_with(other)` {#diffractix.GaussianBeam.overlap_with}

Return the power coupling efficiency between this beam and another one.

Both beams must be described at the same position, for example a beam
arriving at a fiber and the fiber's mode.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `GaussianBeam` | The beam to couple into, at the same position. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `float` | Fraction of the power coupled, between 0 and 1: `4 Im(1/q1) Im(1/q2) / |conj(1/q1) - 1/q2|**2`. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If the beams are in media of different index, or their wavelengths differ by more than a relative 1e-6. |

#### `w_R_from_q(q, wavelength, n)`

`staticmethod` {#diffractix.GaussianBeam.w_R_from_q}

Return the beam radius and radius of curvature for a complex beam parameter.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `q` | `complex` | Complex beam parameter [m], with a positive imaginary part. | *required* |
| `wavelength` | `float` | Vacuum wavelength [m]. | *required* |
| `n` | `float` | Refractive index of the medium. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `w, R : float` | Beam radius [m] and radius of curvature [m] (`inf` for a flat wavefront), from `1/q = 1/R - i * wavelength / (pi * n * w**2)`. |

#### `from_waist(w0, wavelength, z0=0.0, n=1.0)`

`classmethod` {#diffractix.GaussianBeam.from_waist}

Create a beam from its waist radius and the waist position.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `w0` | `float` | Waist radius [m]. | *required* |
| `wavelength` | `float` | Vacuum wavelength [m]. | *required* |
| `z0` | `float` | Waist position [m] relative to where the beam starts: 0 (the default) starts the beam at its waist, a positive value puts the waist ahead, a negative one behind. The new beam reports it as [`z0`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.z0). | `0.0` |
| `n` | `float` | Refractive index of the medium. Defaults to 1, not to the system's ambient index. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `GaussianBeam` | The new beam. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If an argument is not a real number. |
| `ValueError` | If [`w0`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.w0), `wavelength` or `n` is not positive and finite, or [`z0`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.z0) is not finite. |

#### `from_w_and_R(w, R, wavelength, n=1.0)`

`classmethod` {#diffractix.GaussianBeam.from_w_and_R}

Create a beam from its radius and wavefront curvature where it starts.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `w` | `float` | Beam radius [m] where the beam starts. | *required* |
| `R` | `float` | Wavefront radius of curvature [m] where the beam starts: positive when diverging, negative when converging, `inf` at the waist. | *required* |
| `wavelength` | `float` | Vacuum wavelength [m]. | *required* |
| `n` | `float` | Refractive index of the medium. Defaults to 1, not to the system's ambient index. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `GaussianBeam` | The new beam. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If [`w`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.w), `wavelength` or `n` is not positive and finite, or [`R`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.R) is zero or NaN. |

#### `from_divergence(theta, wavelength, n=1.0)`

`classmethod` {#diffractix.GaussianBeam.from_divergence}

Create a beam at its waist from its far-field divergence.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `theta` | `float` | Far-field divergence half-angle [rad]. | *required* |
| `wavelength` | `float` | Vacuum wavelength [m]. | *required* |
| `n` | `float` | Refractive index of the medium. Defaults to 1, not to the system's ambient index. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `GaussianBeam` | The new beam, at its waist, with `w0 = wavelength / (pi * n * theta)`. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If an argument is not positive and finite. |

#### `from_fiber_tip(wavelength, NA=None, MFD=None, n=1.0)`

`classmethod` {#diffractix.GaussianBeam.from_fiber_tip}

Create the beam leaving a single-mode fiber, at its waist on the fiber face.

Give either the numerical aperture or the mode field diameter, not both.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `wavelength` | `float` | Vacuum wavelength [m]. | *required* |
| `NA` | `float` | Numerical aperture of the mode (1/e² far-field): `w0 = wavelength / (pi * NA)`. | `None` |
| `MFD` | `float` | Mode field diameter [m]: `w0 = MFD / 2`. | `None` |
| `n` | `float` | Refractive index of the medium. Defaults to 1, not to the system's ambient index. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `GaussianBeam` | The new beam. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If neither or both of [`NA`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam.NA) and `MFD` are given, or a value is not positive and finite. |

#### `__str__()` {#diffractix.GaussianBeam.__str__}

Return a readable summary: wavelength, radius and curvature here, and the waist.

#### `plot(span=None, points=200)` {#diffractix.GaussianBeam.plot}

Plot this beam's envelope around its position and show it.

For whole systems use `diffractix.plotting.plot_layout(result)` instead.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `span` | `float` | Length of axis to plot [m], centred on the beam's position. Defaults to four times the larger of the Rayleigh range and the distance to the waist. | `None` |
| `points` | `int` | Number of samples. Defaults to 200. | `200` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If a field has no value yet, such as an `n` left to the system's ambient index; give it a value, or plot the result of a run. |
| `ImportError` | If Matplotlib cannot be imported. |

## Graph

### Parameters and symbols

Use `Parameter` for a real design value, `ComplexParameter` for a complex design value, and `Symbol` for a value supplied through a binding. See [Expressions](https://jkkdy.github.io/diffractix/api/expressions/) for the nodes these values form.

### `diffractix.Parameter` {#diffractix.Parameter}

Bases: `Node`

A mutable, real-valued scalar design quantity.

Parameters are fixed by default i.e. excluded from optimization.
Mark one variable with [`variable`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter.variable) to make it an optimizable degree of freedom.
A `Parameter` may stand alone or come from an [`OpticalBase`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalBase) field that was
assigned a number.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `float` | Initial value. Must not be NaN. | *required* |
| `name` | `str` | Name used in [`full_name`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter.full_name) and in messages. Defaults to `None`: no name. | `None` |
| `variable` | `bool` | Whether this `Parameter` is variable. Defaults to `False`. | `False` |
| `bounds` | `tuple of (float or None, float or None)` | `(lower, upper)`; see [`bounds`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter.bounds). Defaults to unbounded. | `None` |
| `owner` | `OpticalElement` | The element this `Parameter` belongs to. Only used to name it, in [`full_name`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter.full_name) and so in its repr and error messages. Held weakly. Defaults to `None`: it stands alone. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is not a real scalar. |
| `ValueError` | If [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is NaN. |

Examples:

```pycon
>>> from diffractix import Parameter
>>> p = Parameter(0.5).variable(bounds=(0.0, 1.0))
>>> p.is_variable, p.bounds
(True, (0.0, 1.0))
```

#### `bounds`

`property`
`writable` {#diffractix.Parameter.bounds}

Bounds: the interval `(lower, upper)` this [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter)'s value must lie
in; infinities mean unbounded.

Assign a `(lower, upper)` pair to change it. A `None` endpoint keeps
the current bound; use `-inf`/`inf` to remove one.

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If the assigned value is not a `(lower, upper)` pair, a bound is NaN, the bounds are not ordered, or the current value lies outside them. |
| `TypeError` | If a bound is not a real scalar. |

#### `is_variable`

`property` {#diffractix.Parameter.is_variable}

Whether this [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) is currently a degree of freedom.

#### `owner`

`property` {#diffractix.Parameter.owner}

Owner: the element this [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) belongs to, or `None` if it stands
alone or the element has been garbage-collected.

#### `full_name`

`property` {#diffractix.Parameter.full_name}

Full name: the owner's label (or type name), joined to this
[`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter)'s name by a dot if it has one, else just the label; just the
name, or `"<parameter>"`, if it has no owner.

#### `variable(*, bounds=None)` {#diffractix.Parameter.variable}

Mark this [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) variable.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `bounds` | `tuple of (float or None, float or None)` | New bounds; see [`bounds`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter.bounds). Defaults to leaving the current bounds. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Parameter` | `self`, so calls can be chained. |

#### `fixed()` {#diffractix.Parameter.fixed}

Mark this [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) fixed and return it.

Returns:

| Type | Description |
| --- | --- |
| `Parameter` | `self`, so calls can be chained. |

### `diffractix.ComplexParameter` {#diffractix.ComplexParameter}

Bases: `BinaryOp`

A complex design value backed by two real Parameters.

Its graph expression is `real + 1j * imag`. The real and imaginary
components occupy separate entries in theta when variable.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `complex` | Initial value. Both components must be finite. | *required* |
| `name` | `str` | Name used in reports. The components take the suffixes `.real` and `.imag`. Defaults to no name. | `None` |
| `bounds` | `tuple of two pairs` | Real bounds and imaginary bounds, in that order. Each pair is `(lower, upper)` and follows the rules of [`Parameter.bounds`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter.bounds). Defaults to two unbounded intervals. | `None` |
| `variable` | `bool` | Whether both components vary. Defaults to `False`. | `False` |
| `owner` | `OpticalBase` | Element or state that owns the components. Defaults to no owner. | `None` |

#### `bounds`

`property`
`writable` {#diffractix.ComplexParameter.bounds}

Real and imaginary bound pairs, in that order.

#### `real`

`property`
`writable` {#diffractix.ComplexParameter.real}

Real component. Assign a finite real number to update its value.

#### `imag`

`property`
`writable` {#diffractix.ComplexParameter.imag}

Imaginary component. Assign a finite real number to update its value.

#### `value`

`property`
`writable` {#diffractix.ComplexParameter.value}

Current complex value.

#### `variable(*, bounds=None)` {#diffractix.ComplexParameter.variable}

Mark both components variable, optionally replacing their bounds.

#### `fixed()` {#diffractix.ComplexParameter.fixed}

Mark both components fixed.

### `diffractix.Symbol` {#diffractix.Symbol}

Bases: `Node`

Reference to an external value, resolved from compile-time bindings or
runtime bindings.

Elements can depend on values that are only known elsewhere, such as the system's
ambient index or wavelength, by using a `Symbol` with an agreed-on key; the
System or [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) supplies the value through bindings at compile time, or the
value is supplied at runtime (e.g. traced Constraints).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `hashable` | Identifies this `Symbol`; Symbols with the same key are interchangeable. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If [`key`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol.key) is not hashable. |

#### `key`

`property` {#diffractix.Symbol.key}

Key: identifies this [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol).

#### `is_variable`

`property` {#diffractix.Symbol.is_variable}

Always `False`.

#### `value`

`property` {#diffractix.Symbol.value}

A [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol) has no standalone value; resolve it through bindings instead.

Raises:

| Type | Description |
| --- | --- |
| `RuntimeError` | Always. |

### Expressions

Arithmetic on [parameters and symbols](https://jkkdy.github.io/diffractix/api/graph/) creates expressions. A comparison can define a constraint.

### Evaluation {#evaluation}

#### `diffractix.Node` {#diffractix.Node}

Base class for a node in diffractix's expression graph.

Arithmetic between Nodes and numbers builds a graph rather than computing a
result immediately: `2 * x + 1` returns a new `Node`. [`Literal`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.graph.Literal), [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter),
[`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol), [`InputNode`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.graph.InputNode), [`UnaryOp`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.graph.UnaryOp) and [`BinaryOp`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.graph.BinaryOp) are its concrete subclasses.
Comparisons such as `x <= 1` return a [`Comparison`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.graph.Comparison), for use in constraints,
not a Python bool.

Notes

Beyond the usual operators, a `Node` supports `sigmoid`, `exp`, `log`,
`sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `sinc`
(unnormalized: `sinc(x) = sin(x) / x`), and `maximum`/`minimum` with
another `Node` or number.

##### `evaluate(*, bindings={}, parameter_values=None)` {#diffractix.Node.evaluate}

Evaluate this graph.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `bindings` | `Mapping` | The value of each [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol) in the graph, keyed by [`Symbol.key`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol.key), such as `{"wavelength": 1.064e-6}`. A value can also be an expression, such as `{"k": 2 * p}`, which is evaluated as part of the graph. Defaults to `{}`. | `{}` |
| `parameter_values` | `Mapping` | Values to use instead of the Parameters' current values, keyed by `id(parameter)`. If given, it must cover every [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) in the graph. Defaults to `None`: each [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter)'s current [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is used. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `float or array_like` | The result. |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If a [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol) in the graph has no binding, or `parameter_values` is given and misses a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) in the graph. |

Examples:

```pycon
>>> from diffractix import Parameter, Symbol
>>> p = Parameter(2.0)
>>> expression = p * Symbol("k")
>>> float(expression.evaluate(bindings={"k": 3.0}))
6.0
>>> float(expression.evaluate(bindings={"k": 3.0}, parameter_values={id(p): 5.0}))
15.0
```

##### `has_variable_parameters(bindings={})` {#diffractix.Node.has_variable_parameters}

Check whether this graph contains a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter).

Symbols are resolved recursively through `bindings` along the way.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `bindings` | `Mapping` | Values for Symbols, by key, resolved recursively. Defaults to `{}`. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | Whether a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) was reached. |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If a reached [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol) has no entry in `bindings`. |

#### `diffractix.SymbolicControlFlowError` {#diffractix.SymbolicControlFlowError}

Bases: `TypeError`

Raised when a symbolic comparison is used as Python control flow.

### Values and handles {#values-and-handles}

#### `diffractix.graph.Literal` {#diffractix.graph.Literal}

Bases: `Node`

An immutable numeric constant embedded in an expression.

An ordinary number used as an operand in an expression, such as the `2` in
`2 * x`, is wrapped in one of these automatically.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `complex or array_like.` | An array is stored as an owned, read-only copy; a zero-dimensional array is reduced to a plain scalar. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If [`value`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.graph.Literal.value) is not a numeric scalar or array, or an array does not have a numeric dtype. |

##### `value`

`property` {#diffractix.graph.Literal.value}

Value: the constant.

##### `is_variable`

`property` {#diffractix.graph.Literal.is_variable}

Always `False`.

#### `diffractix.graph.InputNode` {#diffractix.graph.InputNode}

Bases: `Node`

Stable handle to another node, whose underlying node can be replaced
without rebuilding expressions that reference the handle.

A [`Node`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.Node)-annotated field on an element, composite or state is exposed as one
of these: assigning a number creates a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) inside it; assigning an
expression stores that expression. Attribute access and assignment on the
handle are forwarded to the underlying node, so `lens.f.value` and
`lens.f.variable()` work directly, and `lens.f = 0.2` later replaces what
the handle points to.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `node` | `Node or None` | The underlying node. `None` for an empty handle, which has no attributes and cannot be evaluated or compiled. | *required* |

##### `is_variable`

`property` {#diffractix.graph.InputNode.is_variable}

Whether the underlying node reaches a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter); `False` if
the handle is empty.

### Operations and comparisons {#operations-and-comparisons}

#### `diffractix.graph.UnaryOp` {#diffractix.graph.UnaryOp}

Bases: `Node`

A unary operation, such as `-a` or `a.sqrt()`, built automatically by
arithmetic on a [`Node`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.Node).

##### `value`

`property` {#diffractix.graph.UnaryOp.value}

Value: the operation applied to the operand's current value.

##### `is_variable`

`property` {#diffractix.graph.UnaryOp.is_variable}

Whether the operand reaches a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter).

#### `diffractix.graph.BinaryOp` {#diffractix.graph.BinaryOp}

Bases: `Node`

A binary operation, such as `a + b`, built automatically by arithmetic
between Nodes.

##### `value`

`property` {#diffractix.graph.BinaryOp.value}

Value: the operation applied to the operands' current values.

##### `is_variable`

`property` {#diffractix.graph.BinaryOp.is_variable}

Whether either operand reaches a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter).

#### `diffractix.graph.Comparison` {#diffractix.graph.Comparison}

Symbolic relation between two graph expressions.

## Simulation

### Simulation

Build a [System](https://jkkdy.github.io/diffractix/api/system/) to obtain a simulation. Use `initial_values` to prepare a parameter vector and `run()` to get a [Simulation result](https://jkkdy.github.io/diffractix/api/simulation-result/). For optimization expressions, see [Symbolic results](https://jkkdy.github.io/diffractix/api/symbolic-results/).

### `diffractix.Simulation` {#diffractix.Simulation}

A compiled optical system, ready to run and optimize.

[`System.build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build) produces a Simulation. It is a snapshot: later changes
to the System, its elements or their parameters do not reach it.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `element_data` | `tuple of ElementData` | Resolved elements, generated gaps included, in propagation order. |
| `parameter_data` | `tuple of ParameterData` | Variable Parameters in theta order, with their names, initial values and bounds. |
| `bindings` | `Mapping` | Values bound for Symbols, by key, captured at [`System.build`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.build). |

Notes

The values of the variable Parameters, in `parameter_data` order, form one
1-D array called *theta*. [`run`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.run) takes a theta, the Solver searches for
the best one, and [`initial_values`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.initial_values) holds the build-time theta.

See Also

System.build : Produces a `Simulation`.

#### `symbolic`

`cached`
`property` {#diffractix.Simulation.symbolic}

Symbolic result: this [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)'s result as graph expressions, for
writing [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) objectives and constraints.

Its values depend on the variable Parameters instead of being fixed
numbers. For example, `simulation.symbolic[lens].after.w <= 1 * mm`
is a constraint on the beam radius after `lens`, which the [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) checks
each time it runs the simulation. Use it only with a [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) for this
same [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation).

Returns:

| Type | Description |
| --- | --- |
| `[\`SimulationResultTracer\`][diffractix.simulation.result.SimulationResultTracer]` | The symbolic result. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation) does not have exactly one source. |

#### `grouped_parameter_data`

`cached`
`property` {#diffractix.Simulation.grouped_parameter_data}

Display metadata with each complete complex pair grouped together.

Real entries have the same records as `Simulation.parameter_data`.
Grouped complex entries expose a complex `value`, two `bounds`
intervals and the original `real` and `imag` records. Parameter
indices on those records still address the ordinary real theta vector.

#### `initial_values`

`property` {#diffractix.Simulation.initial_values}

Initial values: the variable Parameters' build-time values (theta; see
[`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)), as an editable copy.

Edits do not change the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation) or its Parameters; pass the edited
`InitialValues.values` to [`run`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.run).

Returns:

| Type | Description |
| --- | --- |
| `InitialValues` | The editable copy. |

#### `run(theta=None)` {#diffractix.Simulation.run}

Run the simulation: propagate the optical source through every element.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `theta` | `array_like or InitialValues` | Values for the variable Parameters, in the order of `parameter_data`, such as an edited [`initial_values`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.initial_values). Defaults to the build-time values. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `SimulationResult` | The states and positions along the system, for this theta. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation) does not have exactly one source, or `theta` is not a one-dimensional array with one value per variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter). |

Notes

[`run`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.run) only evaluates the model: it does not check `theta` against bounds
or constraints, so values outside them (a zero focal length, a negative
distance) give whatever the equations give, including `inf` or `nan`.
The [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) enforces bounds and constraints; [`Solution.violations`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.violations)
reports them.

Examples:

```pycon
>>> from diffractix import Ray, Space, System, ThinLens
>>> from diffractix.units import mm
>>> system = System(ThinLens(f=100 * mm), Space(d=100 * mm), source=Ray.from_angle(x=1 * mm, theta=0, wavelength=1064e-9))
>>> result = system.build().run()
>>> round(float(result.final.x), 9)
0.0
```

#### `__str__()` {#diffractix.Simulation.__str__}

Return a readable summary of the simulation (compiled system) and its variables and constraints.

### `diffractix.simulation.simulation.InitialValues` {#diffractix.simulation.simulation.InitialValues}

Editable copy of theta, the variable Parameters' values, indexed by [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter).

Returned by [`Simulation.initial_values`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.initial_values); see [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation) for theta. It lets
you read or set a value by its [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter), as in `guess[lens.f] = 0.2`,
instead of by its position in theta. Its `values` attribute holds the plain
array, to pass to [`Simulation.run`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.run). Editing it does not change the
[`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation) or the Parameters it was built from.

Examples:

```pycon
>>> from diffractix import Parameter, Ray, Space, System
>>> space = Space(d=Parameter(0.05).variable())
>>> simulation = System(space, source=Ray.from_angle(x=0, theta=0, wavelength=1064e-9)).build()
>>> guess = simulation.initial_values
>>> guess[space.d] = 0.08
>>> float(simulation.run(theta=guess.values)[space].z_end)
0.08
```

#### `__getitem__(parameter)` {#diffractix.simulation.simulation.InitialValues.__getitem__}

Return the current value of a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `parameter` | `(Parameter, ComplexParameter or InputNode)` | A variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) in this theta, or its direct handle (for example `lens.f`). For a complex parameter, both components must be in theta. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `float or complex` | The current value. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If [`parameter`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.parameter) is not a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) or one of its direct handles. |
| `KeyError` | If [`parameter`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.parameter) is not part of this Simulation's theta. |

#### `__setitem__(parameter, value)` {#diffractix.simulation.simulation.InitialValues.__setitem__}

Set the value of a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `parameter` | `(Parameter, ComplexParameter or InputNode)` | A variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) in this theta, or its direct handle. For a complex parameter, both components must be in theta. | *required* |
| `value` | `float or complex` | The new value. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If [`parameter`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.parameter) is not a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) or one of its direct handles, or [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is not a compatible numeric scalar. |
| `ValueError` | If [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is not finite. |
| `KeyError` | If [`parameter`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.parameter) is not part of this Simulation's theta. |

### Simulation result

Inspect the numerical result of [Simulation.run()](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.run). Use `result[element]` to inspect a stage and its incoming and outgoing states.

The [results guide](https://jkkdy.github.io/diffractix/guide/results/) shows how to run a system, read its stages, and plot the trace.

### `diffractix.SimulationResult` {#diffractix.SimulationResult}

Numerical optical states and positions produced by running a [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation).

Produced by [`Simulation.run`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.run). Index it with a resolved element to get the
states and positions at its boundaries.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `theta` | `array_like` | The variable Parameters' values used for this run, in `parameter_data` order; see [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation). |
| `parameter_data` | `tuple of ParameterData` | Variable Parameters in theta order, with their names and bounds. Their [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) fields are the build-time defaults, not this run's values; read those from `theta`. |
| `element_data` | `tuple of ElementData` | Resolved elements, generated gaps included, in propagation order. |
| `z` | `array_like` | Position [m] at the input and after every element. |
| `states` | `tuple of ParaxialState` | Optical state at the input and after every element. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `z` and `states` have different lengths, `states` is empty, `states` does not hold exactly one entry per `element_data` entry plus the input, `optical_stages` and `element_data` have different lengths, or `theta` and `parameter_data` have different lengths. |

#### `source`

`property` {#diffractix.SimulationResult.source}

Source: the optical state at the beginning of the simulation. Same as [`initial`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult.initial).

#### `initial`

`property` {#diffractix.SimulationResult.initial}

Initial: the optical state at the beginning of the simulation.

#### `final`

`property` {#diffractix.SimulationResult.final}

Final: the optical state at the end of the simulation.

#### `stages`

`property` {#diffractix.SimulationResult.stages}

Stages: one per resolved element, generated gaps included, in propagation order.

#### `Stage` {#diffractix.SimulationResult.Stage}

One element's stage: the optical states entering and leaving it, and
where it starts and ends.

##### `before`

`property` {#diffractix.SimulationResult.Stage.before}

Before: the optical state entering the element.

##### `after`

`property` {#diffractix.SimulationResult.Stage.after}

After: the optical state leaving the element.

##### `z_start`

`property` {#diffractix.SimulationResult.Stage.z_start}

Position [m]: where the element starts.

##### `z_end`

`property` {#diffractix.SimulationResult.Stage.z_end}

Position [m]: where the element ends.

#### `view()` {#diffractix.SimulationResult.view}

Return a read-only view of this result, for use in callable [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) objectives and constraints.

Returns:

| Type | Description |
| --- | --- |
| `SimulationResultView` | The view. |

#### `stage(element, occurrence=None)` {#diffractix.SimulationResult.stage}

Return a stage for a resolved element, selecting an occurrence if it repeats.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `element` | `OpticalElement` | An element of the built system. Composites are resolved to their leaf elements, so look up the leaf, for example `relay.lens1`. | *required* |
| `occurrence` | `int` | Which occurrence to select when `element` appears more than once. Required in that case. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Stage` | The stage. |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If `element` is not part of this simulation. |
| `TypeError` | If `occurrence` is given and is not an integer. |
| `IndexError` | If `occurrence` is out of range. |
| `ValueError` | If `element` occurs more than once and `occurrence` is not given. |

#### `__getitem__(key)` {#diffractix.SimulationResult.__getitem__}

Return a stage for a resolved element; see [`stage`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult.stage).

Notes

Index with `result[element]`, or `result[element, occurrence]` for a
repeated element.

Examples:

```pycon
>>> from diffractix import Ray, Space, System, ThinLens
>>> lens = ThinLens(f=0.1)
>>> result = System(lens, source=Ray.from_angle(x=1e-3, theta=0, wavelength=1064e-9)).build().run()
>>> float(result[lens].before.x), float(result[lens].after.x)
(0.001, 0.001)
```

#### `plot(ax=None, *, show_elements=True, show_axis=True)` {#diffractix.SimulationResult.plot}

Plot a concrete 2D trace of this result.

Only known homogeneous Spaces are sampled between boundaries; see Notes.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `ax` | `Axes` | Axes to draw on. Defaults to `None`: a new figure and axes are created. | `None` |
| `show_elements` | `bool` | Whether to draw and label the elements. Defaults to `True`. | `True` |
| `show_axis` | `bool` | Whether to draw the optical axis. Defaults to `True`. | `True` |

Returns:

| Type | Description |
| --- | --- |
| `tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)` | Neither is shown or saved; call `fig.savefig(...)` or `plt.show()` yourself. |

Raises:

| Type | Description |
| --- | --- |
| `ImportError` | If Matplotlib cannot be imported. |

Notes

Supports [`Ray`](https://jkkdy.github.io/diffractix/api/ray/#diffractix.Ray), [`RayBundle`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle) and [`GaussianBeam`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam) results; a bundle shows up
to 41 rays. A thick element such as [`GRIN`](https://jkkdy.github.io/diffractix/api/elements/#diffractix.GRIN) retains only its boundary
states; the interior is not sampled. General probing at an arbitrary z
is not supported.

#### `__str__()` {#diffractix.SimulationResult.__str__}

Return a readable summary of the states and positions along the trace.

### `diffractix.SimulationResultView`

`dataclass` {#diffractix.SimulationResultView}

Restricted interface to a [`SimulationResult`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult) for solver callbacks.

Exposes the initial and final states and the element stages.
The underlying numerical states are shared with the result,
not copied, and remain mutable.

Callbacks should treat the provided states as read-only.
Mutating them can affect subsequent calculations.

#### `initial`

`property` {#diffractix.SimulationResultView.initial}

Initial: the optical state at the beginning of the simulation.

#### `final`

`property` {#diffractix.SimulationResultView.final}

Final: the optical state at the end of the simulation.

#### `stages`

`property` {#diffractix.SimulationResultView.stages}

Stages: one per resolved element, generated gaps included, in propagation order.

#### `__getitem__(key)` {#diffractix.SimulationResultView.__getitem__}

Return a stage for a resolved element; see [`SimulationResult.__getitem__`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult.__getitem__).

### Symbolic results

Use `simulation.symbolic` to refer to states and stage positions in objectives and constraints.

### `diffractix.simulation.result.SimulationResultTracer` {#diffractix.simulation.result.SimulationResultTracer}

Symbolic [`SimulationResult`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult), for writing [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) objectives and constraints.

Returned by [`Simulation.symbolic`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation.symbolic). It has the same interface as
[`SimulationResult`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult): [`initial`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.initial), [`final`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.final), [`stages`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.stages) and indexing by element.
But every value is a graph expression instead of a number. The [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver)
evaluates these expressions each time it runs the simulation with new
values for the variable Parameters.

Examples:

Find the distance after a lens where a ray crosses the axis:

```pycon
>>> from diffractix import Parameter, Ray, Solver, Space, System, ThinLens
>>> space = Space(d=Parameter(0.05).variable())
>>> system = System(ThinLens(f=0.1), space, source=Ray.from_angle(x=1e-3, theta=0, wavelength=1064e-9))
>>> simulation = system.build()
>>> sim = simulation.symbolic
>>> solver = Solver(simulation).target(value=sim.final.x, target=0.0, scale=1e-3)
>>> solution = solver.solve()
>>> round(float(solution.value(space.d)), 6)
0.1
```

See Also

[`SimulationResult`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult) : The numerical result this mirrors.
[`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation).symbolic : Returns a tracer bound to a [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation).

#### `initial`

`property` {#diffractix.simulation.result.SimulationResultTracer.initial}

Initial: the optical state at the beginning of the simulation, as a symbolic state.

#### `final`

`property` {#diffractix.simulation.result.SimulationResultTracer.final}

Final: the optical state at the end of the simulation, as a symbolic state.

#### `stages`

`property` {#diffractix.simulation.result.SimulationResultTracer.stages}

Symbolic stages: one per resolved element, generated gaps included, in propagation order.

#### `SymbolicState` {#diffractix.simulation.result.SimulationResultTracer.SymbolicState}

Symbolic state: the light at one point of the system, with each field
as a graph expression.

Produced by the tracer's `initial` and `final`, and by a stage's `before`
and `after`. It holds no values: reading a field, such as `x` or `w`,
produces a Symbol that the [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver) fills in when it runs the simulation.

Raises:

| Type | Description |
| --- | --- |
| `AttributeError` | If the state has no such attribute. |
| `SymbolicControlFlowError` | If the attribute is a method, such as [`Ray.x_at_z`](https://jkkdy.github.io/diffractix/api/ray/#diffractix.Ray.x_at_z), or a dynamic attribute computed from the backend's own control flow; call it on the numerical result instead, or use a callable constraint. |

#### `OpticalStage` {#diffractix.simulation.result.SimulationResultTracer.OpticalStage}

Symbolic stage: one element's passage, that is the light entering and
leaving it, and where it starts and ends.

Produced by indexing the tracer, as in `sim[lens]`, or by its `stages`.
[`before`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.OpticalStage.before) and [`after`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.OpticalStage.after) give a [`SymbolicState`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.SymbolicState) (a whole state); [`z_start`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.OpticalStage.z_start)
and [`z_end`](https://jkkdy.github.io/diffractix/api/symbolic-results/#diffractix.simulation.result.SimulationResultTracer.OpticalStage.z_end) give graph expressions. Mirrors [`SimulationResult.Stage`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult.Stage).

##### `before`

`property` {#diffractix.simulation.result.SimulationResultTracer.OpticalStage.before}

Before: the optical state entering the element, as a symbolic state.

##### `after`

`property` {#diffractix.simulation.result.SimulationResultTracer.OpticalStage.after}

After: the optical state leaving the element, as a symbolic state.

##### `z_start`

`property` {#diffractix.simulation.result.SimulationResultTracer.OpticalStage.z_start}

Position [m]: where the element starts, as a graph expression.

##### `z_end`

`property` {#diffractix.simulation.result.SimulationResultTracer.OpticalStage.z_end}

Position [m]: where the element ends, as a graph expression.

#### `__getitem__(key)` {#diffractix.simulation.result.SimulationResultTracer.__getitem__}

Return a symbolic stage for a resolved element.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `OpticalElement or tuple of (OpticalElement, int)` | An element of the built system, or `(element, occurrence)` to select one occurrence of an element that appears more than once. Composites are resolved to their leaf elements, so look up the leaf, for example `relay.lens1`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `OpticalStage` | The symbolic stage. |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If the element is not part of this simulation. |
| `TypeError` | If `key` is not an element or an `(element, occurrence)` pair, or the occurrence is not an integer. |
| `IndexError` | If the occurrence is out of range. |
| `ValueError` | If the element occurs more than once and no occurrence is given. |

## Solver

### Solver

Set up an optimization, add objectives and constraints, and choose an optimizer.
See [Objectives and constraints](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/) for the objects
accepted by `target()` and `require()`. See [Solution](https://jkkdy.github.io/diffractix/api/solution/) for the result
returned by `solve()`.

The [solving guide](https://jkkdy.github.io/diffractix/guide/solving/) walks through a complete optimization.

### `diffractix.Solver` {#diffractix.Solver}

An optimization model built from a [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation), with objectives and constraints solved together for one theta.

Add objectives with [`target`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.target) and hard constraints with [`require`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.require),
then call [`solve`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.solve). The model is fixed at the first [`solve`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.solve); add
more objectives or constraints to a new `Solver` instead.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `simulation` | `Simulation or System` | The optical model to optimize. A System is built first. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If [`simulation`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.simulation) is not a [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation) or System. |

Notes

A traceable objective or constraint (a graph expression, or a callable that
returns one from `simulation.symbolic`) is compiled with the rest of the
model. A callable that cannot be traced, because its Python control flow
depends on result values or because it raises a `TypeError` on graph
expressions (as JAX functions do), is deferred: it receives a numerical
[`SimulationResultView`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResultView) instead and must return numerical scalars or arrays.
It still needs a gradient, so it must be differentiable by the numerical
backend. NumPy functions such as `np.sqrt` work on graph expressions and
keep a callable traceable.

Examples:

```pycon
>>> from diffractix import Parameter, Ray, Solver, Space, System
>>> from diffractix.units import mm
>>> distance = Parameter(0.05).variable()
>>> solver = Solver(System(Space(d=distance), source=Ray.from_angle(x=0, theta=0.01, n=1, wavelength=1064e-9)))
>>> solver = solver.target(value=lambda sim: sim.final.x, target=2 * mm)
>>> solution = solver.solve()
>>> round(float(solution.value(distance)), 6)
0.2
```

#### `simulation`

`property` {#diffractix.Solver.simulation}

[`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation): the optical model this Solver optimizes.

#### `target(*objectives, value=None, target=None, scale=None, weight=None, label=None)` {#diffractix.Solver.target}

Add residual objectives, or match a value to a target.

Pass [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) and `target` to match a single quantity, or pass [`Objective`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Objective)
instances, graph expressions or zero-argument callables as `*objectives`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*objectives` | `(Node, Objective or callable)` | Residuals to minimize, each contributing `weight * sum(residual**2)` to the total cost. A graph expression, a zero-argument callable returning one, or a callable accepting the result (traceable, or deferred if it branches on result values); a plain callable is wrapped in an [`Objective`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Objective) with the given `weight` and `label`. Combining these with [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is not allowed. | `()` |
| `value` | `Node or callable` | Quantity to match to `target`: a graph expression, or a callable accepting the result. Requires `target`. | `None` |
| `target` | `float or array_like` | Target value for [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value); must be finite. Required together with [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value). | `None` |
| `scale` | `float or array_like` | Scale for the residual `(value - target) / scale`. Defaults to `abs(target)` where nonzero and to 1 where `target` is zero; give it explicitly for a zero target. Must be finite and nonzero. | `None` |
| `weight` | `float` | Multiplies the squared residual in the total cost; applies to [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) or to a single objective in `*objectives`. Defaults to 1. | `None` |
| `label` | `str` | Name for a single objective, used in reports; applies to [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) or to a single objective in `*objectives`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Solver` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `RuntimeError` | If the model is already fixed by a previous [`solve`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.solve). |
| `TypeError` | If [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is given but is not a graph expression or callable. |
| `ValueError` | If [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) is combined with `*objectives`, `target` or `scale` is given without [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value), `target` is not finite, `scale` is zero or not finite, or `label` or `weight` is given together with more than one objective in `*objectives`, or with a single objective that is already an [`Objective`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Objective) instance. |

Notes

A deferred callable must be differentiable by the numerical backend;
diffractix does not check this.

#### `require(*constraints, label=None)` {#diffractix.Solver.require}

Add hard optimization constraints, on top of the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)'s own contstraints.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*constraints` | `(Comparison, Constraint or callable)` | Comparisons such as `sim[lens].after.w <= 1 * mm`, [`Constraint`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Constraint) objects, or callables without arguments that return a comparison. | `()` |
| `label` | `str` | Name for a single comparison, used in reports. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Solver` | `self`, so calls can be chained. |

Raises:

| Type | Description |
| --- | --- |
| `RuntimeError` | If the model is already fixed by a previous [`solve`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.solve). |
| `ValueError` | If `label` is given with several comparisons or with a [`Constraint`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Constraint). |

Notes

A deferred callable must be differentiable by the numerical backend;
diffractix does not check this.

#### `solve(*, optimizer=None, method=None, options=None, feasibility_tolerance=DEFAULT_FEASIBILITY_TOLERANCE, constraint_reduction='auto', jit=True, x0=None, x_lower=None, x_upper=None, proximal=None, proximal_weight=1.0)` {#diffractix.Solver.solve}

Solve the optimization problem.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `optimizer` | `Optimizer or str` | Backend to use. With neither an optimizer nor a method specified, uses NLopt's SLSQP when installed and SciPy's SLSQP otherwise. A method supplied on its own selects SciPy. `"casadi"` requires the CasADi numerical backend and runs a compiled NLP. | `None` |
| `method` | `str` | Backend-specific algorithm name. Defaults to the backend's own default. For the CasADi optimizer, the default is `"sqpmethod"` with `"qrqp"`. | `None` |
| `options` | `dict` | Backend-specific options. NLopt defaults to `ftol_rel=1e-12`, `xtol_rel=1e-12`, and `maxeval=500`. | `None` |
| `feasibility_tolerance` | `float` | Maximum constraint or bound violation still counted as feasible. Defaults to `DEFAULT_FEASIBILITY_TOLERANCE`. | `DEFAULT_FEASIBILITY_TOLERANCE` |
| `constraint_reduction` | `str` | `"auto"` (default) reduces constraints for the bounds of this solve. `"declared"` reuses a reduction over the Simulation's declared bounds when this solve stays inside them, and uses `"auto"` otherwise. `"off"` passes all constraints to the optimizer. | `'auto'` |
| `jit` | `bool` | Whether to just-in-time compile the objective and constraints. Defaults to `True`; pass `False` if a deferred callable's control flow cannot be traced. | `True` |
| `x0` | `array_like or InitialValues` | Starting point, in `simulation.parameter_data` order, such as an edited `simulation.initial_values`. Defaults to the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)'s initial values. | `None` |
| `x_lower` | `array_like` | [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) bounds, in `simulation.parameter_data` order. Default to the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)'s own bounds. | `None` |
| `x_upper` | `array_like` | [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) bounds, in `simulation.parameter_data` order. Default to the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)'s own bounds. | `None` |
| `proximal` | `array_like or InitialValues` | Reference point in physical units and `simulation.parameter_data` order. Defaults to `None`, which disables the movement penalty. Fixed coordinates (equal solve-time bounds) do not contribute. | `None` |
| `proximal_weight` | `float` | Multiplier on squared distance to `proximal` in scaled coordinates. Defaults to 1 and must be positive when `proximal` is supplied. Use a small weight relative to soft objectives when preserving their fit matters. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `Solution` | The returned values and model evaluations. If the optimizer's point exceeds the parameter bounds by more than rounding error, the returned point is projected onto the bounds and [`Solution.success`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.success) is false. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `optimizer` is not a supported name, [`feasibility_tolerance`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.feasibility_tolerance) is not finite or is negative, the model has no variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter), the model has no objective, constraint or active proximal term, `x0`, `x_lower` or `x_upper` has the wrong shape, `x0` is non-finite, `x_lower` or `x_upper` is NaN, `x_lower` exceeds `x_upper`, or `x0` lies outside the bounds. Also raised for a non-finite or negative `proximal_weight`, a zero weight with a `proximal` point, or a point with the wrong shape or non-finite coordinates. |
| `TypeError` | If [`feasibility_tolerance`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.feasibility_tolerance), `proximal_weight` or `jit` has the wrong type, or the model contains something other than [`Objective`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Objective) or [`Constraint`](https://jkkdy.github.io/diffractix/api/objectives-and-constraints/#diffractix.Constraint) instances. |

Notes

The first `solve` fixes the model; later calls reuse its compiled program and
may use different `x0`, bounds or `optimizer`.

### `diffractix.Optimizer` {#diffractix.Optimizer}

Bases: `str`, `Enum`

Optimization libraries supported by [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver); strings such as `"scipy"` are accepted too.

### Objectives and constraints

Use an `Objective` for a residual the optimizer should minimize. Use a `Constraint`
for a quantity that must stay within its bounds. Add them to a [Solver](https://jkkdy.github.io/diffractix/api/solver/).

### `diffractix.Objective`

`dataclass` {#diffractix.Objective}

A soft optimization objective: one or more residuals, weighted in the total cost.

Pass it to [`Solver.target`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.target). The total cost is the sum, over every
objective, of `weight * sum(residual**2)`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `quantity` | `Node or callable` | The residual: a graph expression, or a callable accepting the result (traceable, or deferred if it branches on result values). | *required* |
| `weight` | `float` | Multiplies the squared residual in the total cost. Defaults to 1. | `1.0` |
| `label` | `str` | Name used in reports. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `quantity` is not a [`Node`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.Node) or callable. |
| `ValueError` | If `weight` is not finite, or is negative. |

Notes

A deferred callable must be differentiable by the numerical backend;
diffractix does not check this.

### `diffractix.Constraint`

`dataclass` {#diffractix.Constraint}

A hard optimization constraint: a quantity kept between a lower and an upper bound.

Pass it to [`Solver.require`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.require), [`System.require`](https://jkkdy.github.io/diffractix/api/system/#diffractix.System.require) or [`OpticalBase.require`](https://jkkdy.github.io/diffractix/api/custom-elements/#diffractix.OpticalBase.require),
or build one from a comparison such as `space.d <= 100 * mm`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `quantity` | `Node or callable` | The constrained quantity: a graph expression, or a callable accepting the result (traceable, or deferred if it branches on result values). | *required* |
| `lower_bound` | `float` | Lower bound. Defaults to `-inf`: no lower bound. | `-inf` |
| `upper_bound` | `float` | Upper bound. Defaults to `inf`: no upper bound. | `inf` |
| `label` | `str` | Name used in reports. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `quantity` is not a [`Node`](https://jkkdy.github.io/diffractix/api/expressions/#diffractix.Node) or callable. |
| `ValueError` | If `lower_bound` or `upper_bound` is NaN, or `lower_bound` exceeds `upper_bound`. |

Notes

A deferred callable must be differentiable by the numerical backend;
diffractix does not check this.

### Solution

Inspect the result of [Solver.solve()](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.solve). Check
`success` and `feasible` before using the solved values.

### `diffractix.Solution` {#diffractix.Solution}

Solved [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) values, and the model's objectives, constraints and bounds evaluated there.

Returned by [`Solver.solve`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.solve). All quantities are in physical SI
coordinates, regardless of the optimizer's internal scaling.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `result` | `SolverResult` | The optimizer result in physical coordinates after any bound correction. | *required* |
| `problem` | `Problem` | The optimization problem in physical coordinates. | *required* |
| `simulation` | `Simulation` | The [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation) the Solver optimized. | *required* |
| `objective_program` | `Program` | Compiled graph-expression objectives and constraints. | *required* |
| `constraint_program` | `Program` | Compiled graph-expression objectives and constraints. | *required* |
| `objective_descriptors` | `tuple` | Metadata for the compiled objectives and constraints. | *required* |
| `constraint_descriptors` | `tuple` | Metadata for the compiled objectives and constraints. | *required* |
| `callable_objectives` | `tuple` | Deferred objective and constraint callables, with their declaration positions. | *required* |
| `callable_constraints` | `tuple` | Deferred objective and constraint callables, with their declaration positions. | *required* |
| `feasibility_tolerance` | `float` | Maximum constraint or bound violation still counted as feasible. Defaults to `DEFAULT_FEASIBILITY_TOLERANCE`. | `DEFAULT_FEASIBILITY_TOLERANCE` |
| `constraint_values` | `tuple of ndarray` | Constraint program outputs already evaluated at `result.x`, in `constraint_descriptors` order. Defaults to evaluating the program when constraints are first requested. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If [`feasibility_tolerance`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.feasibility_tolerance) is not a real numeric scalar. |
| `ValueError` | If [`feasibility_tolerance`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.feasibility_tolerance) is not finite or is negative, or the backend result does not match [`simulation`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.simulation). |

Examples:

```pycon
>>> from diffractix import Parameter, Ray, Solver, Space, System
>>> from diffractix.units import mm
>>> distance = Parameter(0.05).variable()
>>> solver = Solver(System(Space(d=distance), source=Ray.from_angle(x=0, theta=0.01, n=1, wavelength=1064e-9)))
>>> solver = solver.target(value=lambda sim: sim.final.x, target=2 * mm)
>>> solution = solver.solve()
>>> solution.success, round(float(solution.value(distance)), 6)
(True, 0.2)
```

### Status {#status}

#### `diffractix.Solution.success`

`property` {#diffractix.Solution.success}

Whether the optimizer converged and the returned point needed no substantial bound correction.

#### `diffractix.Solution.feasible`

`property` {#diffractix.Solution.feasible}

Feasible: whether the solution has no [`violations`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.violations).

#### `diffractix.Solution.message`

`property` {#diffractix.Solution.message}

Termination message, including any projection onto the parameter bounds.

#### `diffractix.Solution.cost`

`cached`
`property` {#diffractix.Solution.cost}

Cost: the total goal cost at the solution, excluding [`proximal_cost`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.proximal_cost).

#### `diffractix.Solution.proximal_cost`

`property` {#diffractix.Solution.proximal_cost}

Weighted squared distance to the reference in solver-scaled coordinates.

#### `diffractix.Solution.iterations`

`property` {#diffractix.Solution.iterations}

Iterations: optimizer iterations, or `None` if the backend does not report them.

#### `diffractix.Solution.function_evaluations`

`property` {#diffractix.Solution.function_evaluations}

Function evaluations: objective evaluations, or `None` if the backend does not report them.

#### `diffractix.Solution.feasibility_tolerance`

`property` {#diffractix.Solution.feasibility_tolerance}

Feasibility tolerance: the maximum constraint or bound violation still counted as feasible.

### Reports {#reports}

#### `diffractix.Solution.objectives`

`cached`
`property` {#diffractix.Solution.objectives}

Objectives: one [`ObjectiveResult`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.solver.solution.ObjectiveResult) per objective, evaluated at the solution.

#### `diffractix.Solution.constraints`

`cached`
`property` {#diffractix.Solution.constraints}

Constraints: one [`ConstraintResult`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.solver.solution.ConstraintResult) per constraint, evaluated at the solution.

Includes the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)'s own generated constraints, such as refractive
index continuity.

#### `diffractix.Solution.violations`

`cached`
`property` {#diffractix.Solution.violations}

Violations: constraints and [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) bounds the solution does not satisfy within [`feasibility_tolerance`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.feasibility_tolerance).

Violated constraints come first, as [`ConstraintResult`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.solver.solution.ConstraintResult), followed by violated
[`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) bounds as [`ParameterBoundResult`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.solver.solution.ParameterBoundResult).

### Working with the solution {#working-with-the-solution}

#### `diffractix.Solution.value(quantity)` {#diffractix.Solution.value}

Return a design [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter), or an expression of them, evaluated at the solution.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `quantity` | `(Parameter, ComplexParameter, InputNode or Node)` | A variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) in the model (or its direct handle) to read its solved value, or any other graph expression to evaluate, such as a derived gap. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `(float, complex or array_like)` | The value. Solved values replace the model's variable Parameters, fixed Parameters keep their current value, and the [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation)'s bindings resolve its Symbols. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `quantity` is not a [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) or graph expression. |
| `KeyError` | If `quantity` depends on a variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter) outside the model, an unbound [`Symbol`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Symbol), or a runtime result quantity; read that from [`run`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.run). |

#### `diffractix.Solution.run()` {#diffractix.Solution.run}

Evaluate the simulation at the solved parameter vector.

Returns:

| Type | Description |
| --- | --- |
| `SimulationResult` | The result; cached, so repeated calls return the same object. |

#### `diffractix.Solution.simulation`

`property` {#diffractix.Solution.simulation}

[`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation): a copy of the optimized [`Simulation`](https://jkkdy.github.io/diffractix/api/simulation/#diffractix.Simulation), with the solved values as initial values and the current bounds.

#### `diffractix.Solution.x`

`property` {#diffractix.Solution.x}

x: the solved values of the variable Parameters (theta), in
`simulation.parameter_data` order.

### Report entries {#report-entries}

#### `diffractix.solver.solution.ObjectiveResult`

`dataclass` {#diffractix.solver.solution.ObjectiveResult}

One objective's value, weight and cost, at the solution.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `position` | `int` | Index of the objective in the order it was given to [`Solver.target`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver.target). |
| `label` | `str or None` | Name given to the objective, or `None`. |
| `value` | `array_like` | The residual's value at the solution. |
| `weight` | `float` | Weight used in the total cost. |
| `cost` | `float` | `weight * sum(value**2)`. |

#### `diffractix.solver.solution.ConstraintResult`

`dataclass` {#diffractix.solver.solution.ConstraintResult}

One constraint's value and feasibility, at the solution.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `position` | `int` | Index of the constraint among all the solved problem's constraints: the System's first, then the [`Solver`](https://jkkdy.github.io/diffractix/api/solver/#diffractix.Solver)'s, each in the order they were given. |
| `label` | `str or None` | Name given to the constraint, or `None`. |
| `description` | `str` | Readable description, used when `label` is `None`. |
| `value` | `array_like` | The constrained quantity's value at the solution. |
| `lower_bound` | `float` | Lower bound. |
| `upper_bound` | `float` | Upper bound. |
| `violation` | `array_like` | How far [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) lies outside the bounds; 0 where it is within them. |
| `margin` | `array_like` | How far [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) lies inside the bounds; negative where it violates them. |
| `satisfied` | `bool` | Whether `violation` is within the solution's [`feasibility_tolerance`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.feasibility_tolerance). |

#### `diffractix.solver.solution.ParameterBoundResult`

`dataclass` {#diffractix.solver.solution.ParameterBoundResult}

One variable [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter)'s bound violation, at the solution.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `parameter` | `ParameterData` | The [`Parameter`](https://jkkdy.github.io/diffractix/api/graph/#diffractix.Parameter)'s metadata, including its name. |
| `value` | `float` | Solved value. |
| `lower_bound` | `float` | Lower bound. |
| `upper_bound` | `float` | Upper bound. |
| `violation` | `float` | How far [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) lies outside the bounds; 0 where it is within them. |
| `margin` | `float` | How far [`value`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.value) lies inside the bounds; negative where it violates them. |
| `satisfied` | `bool` | Whether the bound holds. Always `False` here, since a `ParameterBoundResult` is only created for a violated bound; the field matches [`ConstraintResult`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.solver.solution.ConstraintResult), so every entry of [`Solution.violations`](https://jkkdy.github.io/diffractix/api/solution/#diffractix.Solution.violations) has it. |

### Numerical backend

Use the same numerical and differentiation functions with Autograd, JAX, or
CasADi. The [backends guide](https://jkkdy.github.io/diffractix/guide/backends/) covers installation, selection,
and each backend's execution model.

### `diffractix.backend` {#diffractix.backend}

Process-wide numerical backend selection for Diffractix.

The default preference (`auto`) selects JAX when installed, otherwise
Autograd. Set `DIFFRACTIX_BACKEND` or call `configure(name)` before the
first numerical operation to select `auto`, `jax`, `autograd` or `casadi`.

`xp` provides the selected backend's differentiable NumPy interface:
`jax.numpy`, `autograd.numpy` or the CasADi NumPy interface.

Importing this module, `xp`, or a differentiation wrapper does not initialize
the backend. The first `xp` attribute access or derivative/JIT construction
resolves and permanently freezes the backend for the current Python process.

Numerical modules should use::

```text
import numpy as np
from diffractix.backend import (
    xp,
    grad,
    jacobian,
    hessian,
    jit,
    require,
)
```

Do not bind `xp` attributes into module-level registries during import;
resolve those attributes lazily when preparing compiled numerical instructions.

#### `configure(name)` {#diffractix.backend.configure}

Choose the numerical backend. Must be run before first use.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `name` | `str` | `"auto"`, `"jax"`, `"autograd"` or `"casadi"`. Overrides `DIFFRACTIX_BACKEND` for this process. Does not import a backend. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If `name` is not a string. |
| `ValueError` | If `name` is not one of the supported choices. |
| `RuntimeError` | If a backend is already initialized; restart Python to change it. |

#### `current_backend()` {#diffractix.backend.current_backend}

Return the active backend's name, or `None` before the first numerical use.

Returns:

| Type | Description |
| --- | --- |
| `str or None` | The backend's name, or `None` if it has not yet been initialized. |

#### `grad(fun, *args, **kwargs)` {#diffractix.backend.grad}

Construct the gradient of `fun`, using the selected backend.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fun` | `callable` | Function to differentiate. | *required* |
| `*args` | `Any` | Passed on to the backend's own gradient constructor. | `()` |
| `**kwargs` | `Any` | Passed on to the backend's own gradient constructor. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `callable` | The gradient function. |

#### `jacobian(fun, *args, **kwargs)` {#diffractix.backend.jacobian}

Construct the Jacobian of `fun` using the selected backend.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fun` | `callable` | Function to differentiate. | *required* |
| `*args` | `Any` | Passed on to the backend's own Jacobian constructor. | `()` |
| `**kwargs` | `Any` | Passed on to the backend's own Jacobian constructor. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `callable` | The Jacobian function. |

#### `hessian(fun, *args, **kwargs)` {#diffractix.backend.hessian}

Construct the Hessian of `fun`, using the selected backend.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fun` | `callable` | Function to differentiate. | *required* |
| `*args` | `Any` | Passed on to the backend's own Hessian constructor. | `()` |
| `**kwargs` | `Any` | Passed on to the backend's own Hessian constructor. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `callable` | The Hessian function. |

#### `jit(fun=None, **kwargs)` {#diffractix.backend.jit}

Compile `fun` under JAX or CasADi, or return it unchanged under Autograd.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fun` | `callable` | Function to compile. Omit it to use `jit` as a decorator factory, as in `@jit(static_argnums=...)`. | `None` |
| `**kwargs` | `Any` | JAX compilation options, or `static_argnums` under CasADi. Autograd accepts and ignores these options. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `callable` | The compiled function, or a decorator if `fun` was omitted. |

#### `tracing_errors()` {#diffractix.backend.tracing_errors}

Exception types raised when JIT tracing cannot give a concrete value
where one is needed.

Returns:

| Type | Description |
| --- | --- |
| `tuple of type` | Empty under Autograd, which never traces abstractly. |

#### `require(condition, message)` {#diffractix.backend.require}

Require a scalar numerical condition to be true.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `condition` | `Any` | The condition. | *required* |
| `message` | `str` | Error message if `condition` is false. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `condition` is false and can be checked; see Notes. |

Notes

During JAX JIT or CasADi SX tracing, the inputs are symbolic placeholders.
Predicates that depend on them are skipped. Concrete predicates are checked
during compilation. Eager calls check every condition.

### Plotting

Plot a propagation trace from a [Simulation result](https://jkkdy.github.io/diffractix/api/simulation-result/).

### `diffractix.plotting.plot(result, ax=None, *, show_elements=True, show_axis=True)` {#diffractix.plotting.plot}

Plot a concrete 2D trace of a result.

Equivalent to [`SimulationResult.plot`](https://jkkdy.github.io/diffractix/api/simulation-result/#diffractix.SimulationResult.plot); only known homogeneous Spaces
are sampled between boundaries; see Notes.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `result` | `SimulationResult` | The result to plot. | *required* |
| `ax` | `Axes` | Axes to draw on. Defaults to `None`: a new figure and axes are created. | `None` |
| `show_elements` | `bool` | Whether to draw and label the elements. Defaults to `True`. | `True` |
| `show_axis` | `bool` | Whether to draw the optical axis. Defaults to `True`. | `True` |

Returns:

| Type | Description |
| --- | --- |
| `tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)` | Neither is shown or saved; call `fig.savefig(...)` or `plt.show()` yourself. |

Raises:

| Type | Description |
| --- | --- |
| `ImportError` | If Matplotlib cannot be imported. |

Notes

`z` is shown in metres, transverse quantities in millimetres. Supports
[`Ray`](https://jkkdy.github.io/diffractix/api/ray/#diffractix.Ray), [`RayBundle`](https://jkkdy.github.io/diffractix/api/ray-bundle/#diffractix.RayBundle) and [`GaussianBeam`](https://jkkdy.github.io/diffractix/api/gaussian-beam/#diffractix.GaussianBeam) results; a bundle shows up to 41 rays. A
thick element such as [`GRIN`](https://jkkdy.github.io/diffractix/api/elements/#diffractix.GRIN) retains only its boundary states; the interior
is not sampled. General probing at an arbitrary z is not supported.
