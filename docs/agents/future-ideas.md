# Future ideas

Ideas for after 0.1.0. None of these are designed or scheduled; they record intent
so the current architecture can avoid closing doors. Names and code below are
illustrative, not agreed API.

## Direction

Diffractix should become a multi-fidelity, differentiable optical simulation and
inverse-design framework: it compiles a declarative optical system into a specialized
numerical program. Users start with a cheap analytical paraxial model and raise the
fidelity where they need it, without paying for physics they do not use. Every
simulation method takes part in the same parameter, graph and solver infrastructure.

Invariants that every idea below keeps:

- One physical design has one canonical design vector `theta`. Shared Parameters are
  not duplicated between beams, segments or simulation models.
- Building, simulating and optimizing never modify the declared objects.
- Source-dependent values (wavelength, the source's medium) are runtime symbols, so
  several sources can run through the same compiled optics.
- The numerical contract stays `result = simulation.run(theta)`. The solver does not
  need to know whether the result came from Gaussian propagation, ray tracing, field
  propagation or a steady-state solve.
- A quantity that was not computed is never returned as if it were valid.

The current linear paraxial system stays the simplest special case of everything
below. Adding a simulation method should mean adding a state representation, kernels
for the elements it supports, validity rules and derivatives, not rewriting the
parameter system, the topology handling or the solver.

# Architecture

## 1. Simulation models and the propagation compiler

Today an element has one ABCD matrix and a state knows how to apply it. To support
several methods, an element should describe its physical properties (focal length,
surface shape, material) and not prescribe a numerical method. Each propagation model
provides the numerical kernel for the elements it supports. A `ThinLens` is an ABCD
transformation for Gaussian beams, an affine map for paraxial rays, a direction change
or two real surfaces for exact rays, and a quadratic phase for a sampled field. An
element does not have to implement every model.

The build then consists of two cooperating compilers:

- the **parameter compiler**, which exists today: graph resolution, theta, constant
  folding, runtime symbols, local theta mappings;
- a **propagation compiler**: selects the model and a kernel for each element,
  specializes the kernels to the enabled capabilities (idea 2), checks which state
  quantities stay valid (idea 3) and composes the operations into one numerical
  function `theta + incoming state + execution context -> outgoing state`.

This needs no source-code generation. Function factories and closures with static
configuration are enough, and JAX then traces only the branches that are enabled:

```python
def compile_interface(config):
    def propagate(state, params):
        position, direction = refract(state, params)
        opl = optical_path(state, position) if config.optical_path else None
        return RayBundle(position, direction, opl=opl)
    return propagate
```

An element compiles to zero, one or many operations: a `Plane` to a probe marker, a
lens to one transformation, a GRIN medium to many split-step operations. Kernels must
not read the mutable declared objects after the build.

What the build fixes, and what it leaves to run time:

| Input | At build |
| --- | --- |
| Topology, element types, models, capabilities | Select and specialize kernels |
| Fixed Parameters | Constant-fold |
| Variable Parameters | Reference `theta` |
| Runtime symbols (wavelength, ...) | Stay execution-context inputs |
| Grid size, ray count | Fix array shapes |

Changing a variable value never requires a rebuild; changing the topology, a model,
a capability or an array shape does.

Later compiler optimizations, none required at first: multiplying contiguous ABCD
operations, merging phase masks, Collins/LCT propagation through ABCD sections
(idea 8), precomputing fixed Fourier or Hankel transforms, reusing kernels across
sources, batching wavelengths and tolerance samples, dropping unused outputs, and
checkpointing expensive operations.

Open questions: how kernels are registered for (model, element) pairs (a table,
multiple dispatch or methods on the model); whether JAX replaces Autograd and CasADi
as the only backend for the heavy methods or they stay side by side.

## 2. Choosing models and capabilities

The user states, on the System and before the build, which models may be used and
which extra quantities they must carry. States are not configured individually.

```python
system = System(
    models=[
        Paraxial(),
        GeometricOptics(optical_path=True, polarization=False),
        WaveOptics(propagator=AngularSpectrum(), grid=grid),
    ],
)
```

Separate settings, which should not be mixed into one switch:

| Setting | Decides |
| --- | --- |
| Model | the physical approximation |
| Capabilities | extra quantities kept during propagation (polarization, optical path, power) |
| Discretization | ray count, grid, sampling, modal order |
| Model assignment | which model runs where (idea 4) |
| Execution strategy | direct propagation, steady state, eigenmode, transient (idea 14) |
| Recording | which intermediate states are kept |

Allowing a model makes it available; assignment decides where it runs. One model for
the whole system is a fine start.

For the analytical paraxial engine (idea 5) every cheap capability is on by default:
carrying a Jones vector or an optical path costs almost nothing. For expensive models
the user chooses what to compute. A capability can be required by another one, and
the build must tell apart leaving out an unused calculation from choosing a simpler
physical approximation: polarization cannot be switched off while still claiming
polarization-dependent transmission.

The solver checks its objectives and constraints against what the build provides. A
target that needs a quantity the compiled model does not keep fails with a message
that says what to enable and that a rebuild is needed:

```text
WavefrontError requires optical path information. The compiled GeometricOptics
model does not keep optical paths. Enable optical_path and rebuild the simulation.
```

Explicit configuration is enough at first; inferring capabilities from named targets
can come later.

**Optimization runs and diagnostic runs.** During optimization only the objective and
constraint values are needed, so intermediate states need not be kept. After the
solve, `solution.run()` produces the full result for inspection. The physical
approximation must be the same in both. Open question: whether recording is fixed at
build or chosen per run.

## 3. Optical states, validity and conversions

States should have stable, documented structures, not user-configured collections of
attributes. Each model supports some state types. Candidates (names illustrative):

| State | Holds |
| --- | --- |
| `GaussianBeam` | complex 2x2 `Q`, centroid, Jones amplitude, wavelength, n, optical path |
| `ParaxialRay`, `ParaxialRayBundle` | transverse positions and reduced directions |
| `RayBundle` (exact) | 3D positions, directions, weights, optical paths, polarization |
| `MomentBeam` | centroid and spatial-angular covariance (M² beams) |
| `ModalBeam` | a basis and complex modal coefficients |
| `GaussianBeamletField` | coherent Gaussian beamlets |
| `ScalarField`, `VectorField` | sampled complex field(s) and their grid |
| `CoherentModeEnsemble`, `SpectralField` | weighted coherent fields; fields over wavelengths |

User-facing properties are derived, not stored twice (`beam.wx`, `beam.wy`,
`beam.ellipse_angle`, `beam.power`, `beam.stokes`, ...). With coupled transverse axes,
`wx`, `wy` and the like need a documented coordinate convention. An ideal
`GaussianBeam` stays a coherent fundamental Gaussian; a beam with M² > 1 is a
`MomentBeam`, not a Gaussian with a modified wavelength.

**Validity.** Even with fixed structures, not every quantity stays valid through a
system: polarization is lost after an interface whose kernel does not compute it. A
kernel declares which quantities it needs, updates, keeps or invalidates, so the build
knows what is available where. A property is then available, not computed (switched
off), invalidated (upstream no longer kept it) or unsupported (the representation
cannot describe it). Never patch shared state classes globally, since two simulations
with different configurations can exist at once. Options: guarded accessors, `None`
for unavailable fields, static validity metadata, or result views that only expose
valid properties. Immutable JAX PyTree states keep a fixed structure per compiled
program without allocating arrays for switched-off quantities.

**Conversions** between representations are explicit operations, because they can
approximate or lose information. A Gaussian becomes a sampled field exactly; a field
becomes a single Gaussian only by fitting or moment matching. Two different Gaussian
beams do not add up to a Gaussian, so coherent combination may need a modal basis,
beamlets or a sampled field.

## 4. Mixed and hybrid models

Different models in different parts of one system: ABCD where the paraxial
approximation holds, a more expensive method where diffraction or aberrations matter,
joined by explicit state conversions (idea 3). The most valuable case is hybrid
ray-wave simulation: exact rays through a lens assembly, including aberrations and
optical path differences, then the exit pupil turned into a complex field and
propagated with a diffraction method. Gaussian beamlets are another bridge between
geometric optics and fields.

Starts with the user assigning models to segments by hand; choosing the model
automatically comes much later, if at all. Depends on ideas 1 and 12.

# Physics

## 5. A comprehensive analytical paraxial engine

The next large step for the current engine. Instead of many small variants, one
first-order engine with nearly all cheap capabilities on by default, since they only
need small matrices, vectors and scalars:

- a generalized affine transverse map `r' = M r + b`, with `r = (x, y, n*theta_x,
  n*theta_y)` and a 4x4 matrix `M`. It covers the usual 2x2 ABCD case, astigmatism,
  coupled axes, and decentering, tilt and alignment errors (`b`) in one form;
- general astigmatic Gaussian beams: a complex symmetric 2x2 `Q`, propagated as
  `Q' = (A Q + B)(C Q + D)^-1` with the 2x2 blocks of `M` in reduced-angle
  coordinates;
- paraxial ray bundles in x and y;
- a complex Jones amplitude for polarization, power and coherent phase; Fresnel
  coefficients at interfaces; absorption;
- optical path length and accumulated Gouy phase (an ABCD matrix alone does not fix
  the optical phase, so both need explicit bookkeeping);
- dispersion, group delay and GDD through wavelength-dependent materials (idea 11);
- Gaussian apertures, as today.

A smaller first step is possible: elliptical beams with independent `q_x` and `q_y`,
and elements with a matrix per axis (cylindrical lenses, anamorphic prism pairs,
mirrors at an angle), which already covers circularizing a diode beam. It must be
built so that the 4x4 form replaces it without breaking its API. Open questions:
whether `Ray` and `RayBundle` gain a y coordinate, and how plots show two axes.

## 6. Analytical and modal extensions

Methods that share the paraxial infrastructure but need other states or analysis:

- second-moment (covariance) propagation: widths, divergence, M², beam parameter
  product;
- Hermite-Gaussian and Laguerre-Gaussian modes, and modal coupling through
  misalignment, apertures and mode converters;
- Gaussian cavity eigenmodes and resonator stability (see idea 14 for general
  resonators);
- Seidel (third-order) aberrations, computed from paraxial traces and the surface
  geometry, not a separate propagation engine;
- higher-order ray transfer (perturbative nonlinear ray maps) and Gaussian beamlet
  decomposition of arbitrary fields.

## 7. Geometric optics

- Exact 2D meridional and 3D sequential ray tracing: real surface intersections,
  skew rays, spherical, aspheric and freeform surfaces, clipping.
- Polarized ray tracing and optical path tracking, for wavefronts and phase.
- Non-sequential tracing (stray light, arbitrary paths) later: changes in which
  surface a ray hits, visibility and branching make it discontinuous.

Exact tracing should stay differentiable where possible. Surface intersections can
use implicit differentiation or custom derivative rules instead of differentiating
every iteration of the intersection solver.

## 8. Scalar wave optics

Propagating sampled complex fields instead of analytical envelopes:

- 1D Fourier propagation (slits, one-dimensional systems) and radial Hankel (QDHT)
  propagation for rotationally symmetric systems. Real diffraction at a fraction of
  the cost: 256 samples instead of 256 x 256 = 65,536, when the symmetry holds. The
  most attractive first wave-optics step;
- Fresnel and Fraunhofer propagation, the angular spectrum method (and its
  band-limited form), Rayleigh-Sommerfeld as a reference;
- Collins integral / linear canonical transform, which propagates an arbitrary
  paraxial field through a whole ABCD section at once;
- beam and wave propagation methods (BPM, WPM) for media with a distributed index;
  nonlinear BPM (Kerr effects) later.

## 9. Vectorial, partially coherent and temporal optics

Long-term: vector angular spectrum for non-paraxial vector fields, Richards-Wolf
(Debye) high-NA focal fields, Mueller and Stokes calculus for partial polarization,
coherent-mode decomposition for partially coherent light, Fox-Li iteration for general
resonator modes, frequency-domain propagation and temporal pulse propagation.

## 10. Device-level electromagnetics through integrations

RCWA, eigenmode expansion, FDFD, FDTD and FEM are for gratings, metasurfaces,
waveguides and similar devices. They should not shape the core architecture. Support
them through integrations with specialized tools, whose results enter a Diffractix
system as component models: scattering operators or mode-coupling matrices.
Diffractix is not meant to replace electromagnetic solvers.

## 11. More elements, and materials

Elements to add over time, each realized by the models that support it (idea 1):

| Family | Elements |
| --- | --- |
| Lenses | cylindrical, toroidal, aspheric, freeform, achromat |
| Mirrors | cylindrical, parabolic, off-axis parabolic |
| Interfaces | conic, aspheric, freeform |
| Apertures | circular, rectangular, annular, slit, iris |
| Polarization | polarizer, waveplate, retarder, Faraday rotator, isolator |
| Beam routing | beam splitter, PBS, dichroic, prism, wedge (see idea 12) |
| Diffractive | grating, axicon, zone plate, DOE, SLM, phase mask |
| Media | absorbing media, index distributions |
| Guided | fiber, waveguide, mode converter |
| Detection | camera, beam profiler, power meter, quadrant detector |
| Coupling | fiber port, spatial filter |

Composites (doublets, telescopes, thick lenses) stay the declarative building blocks.

**Materials** as a reusable abstraction: refractive index, and later absorption,
dispersion, anisotropy, nonlinear coefficients and coatings.

```python
lens = ThickLens(n=materials.N_BK7.n(WAVELENGTH), ...)
```

The index stays an expression in the runtime wavelength symbol, so several
wavelengths can run through the same compiled optics with the same design variables.

# Topology

## 12. Multi-beam systems and segments

A **segment** is an atomic ordered chain of elements: a state that enters a segment
traverses every element in it, in order. Segments let a system have several sources
and wavelengths, branching paths, shared optics and combined beams. The current
system is a single segment.

- Segments can be found as maximal linear chains, with extra boundaries set by the
  user or needed by the build.
- Shared optics are not duplicated because several beams pass through them. A
  segment is compiled once per numerical specialization, not once per source, and
  run as `segment.execute(local_theta, input_state, execution_context)`; its local
  variables are a projection of the global `theta`, and the context carries
  source-dependent values such as the wavelength.
- Graph connectivity does not define physical interaction. Routing one state into
  several paths, or several states independently through shared optics, is plain
  topology. A physical beam splitter, coherent combination (adding compatible complex
  fields), incoherent combination (adding intensities or statistics) and nonlinear
  interaction are explicit operations with correct amplitude, phase and power
  relations.

Open questions: how segments connect (named junctions, or the ports of idea 14), and
how results and symbolic quantities address a stage of a particular path and source.
Idea 13 is a nearer step that covers several sources through shared optics.

## 13. Solving several simulations together

Let one `Solver` optimize several Simulations at once, coupled by shared Parameters
and shared elements: for example the same optics at several wavelengths, a system
used with two different sources, or one design checked at several focus positions.
Objectives and constraints can then combine quantities from different simulations,
such as the difference between two beams' focus positions.

The variables would be the union of the simulations' variable Parameters, matched by
identity, so a shared Parameter has one entry in the combined theta. Each
simulation's programs are remapped into that order, as objectives and constraints are
today. Each simulation keeps its own symbolic result, and `Solution` reports values
and runs per simulation.

This is likely a prerequisite for idea 12: several paths through shared elements are
several coupled simulations, until segments compile them into one.

Open questions: how a user addresses a simulation's result in an objective (one
symbolic result per simulation, or one combined object); how `solution.run()` and
`solution.simulation` look for several simulations; and how a shared element that
appears in several systems with different positions is handled.

## 14. Feedback, resonators and steady-state simulation

Fabry-Perot interferometers, ring resonators, recycling interferometers and coupled
cavities contain feedback, which sequential propagation cannot solve. The declared
optical network should therefore be allowed to contain cycles, while the compiled
execution graph stays acyclic.

- **Ports.** Elements get optical ports with incoming and outgoing states. A partly
  transmitting mirror relates the outgoing amplitudes on both sides to the incoming
  ones by a local scattering matrix (`b1 = r1 a1 + t21 a2`, `b2 = t12 a1 + r2 a2`).
- **Coupled blocks.** The build finds strongly connected components in the directed
  dependency graph of ports (not in the undirected physical connectivity) and groups
  each into one execution block. The blocks form a DAG, run in topological order.
- **Strategies per block:** direct propagation for sequential segments; a linear
  solve for linear feedback, `(I - T(theta)) a = b(theta)` for the field or modal
  amplitudes `a`, matrix-free for large fields; nonlinear root finding; an eigenmode
  solve for undriven resonators; transient integration for time-dependent systems.
  Steady state, eigenmodes and transients are different problems, and finding a
  coupled block does not mean a unique or stable solution exists.
- A full cavity round trip compiles into one reusable operator, so the unknowns
  reduce to a few feedback boundaries instead of every internal plane.
- **Derivatives** through the solve are implicit: for `A(theta) x = b(theta)`,
  `A dx/dtheta_i = db/dtheta_i - dA/dtheta_i x`, without differentiating every solver
  iteration. The same applies to nonlinear roots and suitable eigenproblems.

A small steady-state modal network solver can come well before general matrix-free
field solves.

## 15. 2D and 3D layouts

The current one-dimensional view (a single axis, positions by `z`) is probably the
right canonical description of an optical path. Real optical benches span a plane
and are sometimes three-dimensional, so layouts should be supported, including
layout optimization (positions and angles as design variables).

The approach is open. It relates to idea 12 (paths placed in a plane, folded by
mirrors), to the coordinate frames of ports (idea 14), and to the alignment terms of
the affine paraxial map (idea 5).

## 16. Element-relative symbols

Today a Symbol is bound by a key that is the same for the whole system
(`ambient_n`, the wavelength), and an element can only read its own incoming medium
through the special handling of its refractive index. An element cannot ask for
"the focal length of the element before me" or "the index I am leaving".

Idea: special symbols whose meaning depends on where the element sits, which the
System binds per placement while it resolves the layout. For example
`previous("f")` or `incoming("n")`, resolved at build to the expression of the
preceding element's parameter, or the medium on either side. An element could then
declare relations to its neighbours (an air-spaced doublet matching curvatures, a
coating or aperture sized from the surface before it, a compensator that mirrors
another element) without the user wiring the Parameters together by hand.

This would also give the existing special case a general form: the incoming
refractive index, currently resolved by dedicated code in the build, would be one
such symbol.

A concrete case that exists today: `GaussianAperture._matrix_in_medium(n)`. The
aperture's matrix depends on the index of the medium it sits in, which the element
does not know when it is declared, so the element has a second matrix method that
the build calls with the resolved index (a TODO in the code asks to remove it).
With an element-relative symbol, for instance one generated per element key, the
ordinary `matrix` property would simply use `incoming("n")`, and the build would
bind it like any other symbol. No element would need a special method, and the
build would not need to know which elements have one.

Open questions: what "preceding" means inside composites and for generated gaps
(the leaf before, or the element the user added); how a repeated element gets a
different binding at each placement, since bindings are keyed per system today;
whether to allow reaching further than the direct neighbour (by label or type); and
what happens at the ends of the system and when the neighbour lacks the parameter.
Relates to idea 12, where "preceding" depends on the path.

# Inverse design and analysis

## 17. Observables and analyses

Many features are calculations on states, traces or whole systems, not simulation
methods. They should work with every compatible model and be usable directly as
objectives and constraints:

| Category | Calculations |
| --- | --- |
| Beam geometry | width, waist, curvature, divergence, ellipticity, orientation |
| Alignment | centroid, pointing, displacement, angular mismatch |
| Beam quality | M², second moments, beam parameter product |
| Power | transmission, reflection, absorption, clipping loss |
| Polarization | Jones vector, Stokes parameters, polarization ellipse |
| Phase and interference | optical path, OPD, Gouy phase, relative phase, fringe visibility |
| Coupling and modes | Gaussian and fiber overlap, mode decomposition, mode purity |
| Imaging | PSF, MTF, Strehl ratio, encircled energy |
| Aberrations | Seidel and Zernike coefficients, wavefront error |
| Rays | RMS spot size, spot diagrams, vignetting, ray fans |
| Spectral and temporal | chromatic focal shift, dispersion, group delay, GDD |
| Resonators | stability, eigenmodes, linewidth, finesse, circulating power |

Each calculation declares what it needs from the simulation (RMS spot size: ray
positions; wavefront error: optical paths and a reference wavefront). Some can be
computed afterwards from the states that exist; others need a capability kept during
propagation (idea 2). That difference matters for performance and for the
"not available" errors of idea 2.

## 18. Sensitivity, tolerances and robust design

Finding an optimum is often only half the problem in optical engineering. A utility
for evaluating a design under parameter perturbations, including Monte Carlo
samples, would be genuinely useful (what happens to the spot size if a distance is
off by 50 um?), together with sensitivities (Jacobians of results with respect to
`theta`). It should stay separate from `Solver` rather than complicate
optimization; it only needs `Simulation.run(theta)`, which is already
differentiable and cheap to call repeatedly (JAX could vectorize it).

Later, tolerances can enter the optimization itself: minimize the expected loss over
perturbations `delta` (manufacturing, alignment, temperature), `E_delta[L(theta,
delta)]`, or the worst case or yield, instead of only the nominal `L(theta)`.
Wavelengths, tolerance samples and source configurations are all evaluations of the
same design with the same `theta`.

## 19. Derivatives at scale

The solver builds dense derivatives: the full constraint Jacobian (`m x n`), the
objective Hessian and the multiplier-weighted constraint Hessian (`n x n` each),
with reverse-mode Jacobians and full Hessians from the backend. That cost grows
quickly with the number of variables `n` and constraints `m`, while the matrices
are often mostly zeros: a constraint on one lens's thickness depends on one
variable, an aperture limit only on the parameters upstream of that element.
`solver/problem.py` already carries a TODO for this. A full Hessian should not be
required for every problem.

Directions, roughly in order of effort:

- Know the sparsity pattern for free. The compiled graph programs record which
  theta entries each output depends on, so the structural pattern of the Jacobian
  (and of the Hessian, from pairs that meet in a nonlinear operation) can be read
  off the program instead of being detected numerically. Runtime result quantities
  depend on everything upstream of their stage, which gives a block-triangular
  pattern along the optical path.
- Hand the pattern to optimizers that use it. IPOPT takes the Jacobian and Hessian
  structure and only the nonzero values; SciPy's trust-constr accepts sparse
  matrices and linear operators. SLSQP is dense by design and would stay as it is.
- Compute fewer derivative passes. With the pattern known, graph colouring lets
  one forward or reverse pass recover several columns or rows at once (compressed
  Jacobians), instead of one pass per variable.
- Avoid forming Hessians at all where possible: Hessian-vector products
  (a forward pass over the gradient) for methods that only need products, or
  quasi-Newton approximations (IPOPT's limited-memory mode) for large problems.
  Wave propagation creates dense global dependencies, so for those models
  Hessian-vector products and limited-memory methods matter more than sparsity.

Open questions: where the dense-to-sparse switch should happen automatically (small
problems are faster dense); how sparse results pass through the variable and
constraint scaling and the constraint reduction, which assume dense arrays today;
and how the pattern survives JIT, since JAX needs static shapes for the nonzeros.
Several independent paths (idea 12) make the matrices block structured, which is
where sparsity pays most.

## 20. Array parameters and large-scale optimization

Today every Parameter is a scalar and problems have tens of variables, solved with
SLSQP, trust-constr or IPOPT. Phase-mask pixels, freeform height maps and index
distributions have thousands to millions of variables and need gradient-only or
approximate second-order methods (L-BFGS, Adam, matrix-free methods), possibly with
large structured constraints. Both kinds of problem should share the same Parameter,
objective, constraint and Solution abstractions.

This needs array-valued Parameters, with the build keeping the map between the
domain values and the flat optimizer vector. Open question: a generalized
`Parameter` or a separate array type. Depends on the wave-optics methods (idea 8)
for most uses.

## 21. Objective norms

Every objective adds `weight * sum(residual**2)` to the cost, a squared L2 norm.
Let the user choose the norm per objective, for example L1 (robust to outliers,
favours exact zeros) or L-infinity (worst case, such as the largest beam radius
along a system). Both are non-smooth, so they need care with gradient-based
optimizers: a smooth approximation, or the usual reformulation with auxiliary
variables and constraints (`|r| <= t`, minimize `t`). Open question: whether the
norm belongs on `Objective` or on `Solver.target`.

## 22. Better optimization diagnostics

Complex inverse-design problems fail for many reasons: incompatible constraints,
poor initialization, unattainable targets, numerical difficulties. Automatically
reporting the worst constraint violations, the largest objective contributions and
the termination details would help enormously. `Solution` already holds most of the
data (`objectives`, `constraints`, `violations`, `iterations`, `message`), so this is
mostly presentation: for example a `solution.diagnose()` report or an extended
`str(solution)`, not a major API addition.

## 23. Watching an optimization: an iteration callback

Let `Solver.solve()` take one optional callback, for example `on_iteration`, that is
called after each optimizer iteration with a copy of the current design vector `theta`
in physical SI units. The user can record it, run `simulation.run(theta)` on it, or
update a plot or UI. This makes it possible to replay how an optical system converges:
lenses moving, waists changing, constraints becoming active. It also shows parameter
coupling and why a solve stalls, which complements idea 22 (diagnostics).

`Simulation.run(theta)` already accepts any parameter vector, so no change to the
graph compiler or the simulation is needed. The change is in the optimizer layer:

- SciPy: `minimize` takes a `callback` for both SLSQP and trust-constr. It receives
  the scaled variables `y`, which must be converted back with `x = x_center +
  x_scale * y` (`Scaling.unscale`) before the user's callback sees them.
- IPOPT: the adapter already has an `intermediate` callback that counts iterations,
  so it is the natural hook. Whether the current iterate can be read there depends on
  the CyIpopt version; check before relying on it.
- NLopt: only objective evaluations are visible, with no accepted-iteration callback.
  Calling the user's function there would mix trial points with real iterations, so
  either skip NLopt or say plainly what the callback receives.

Keep it to the single callback. No generators, asynchronous solver classes or event
architecture. The callback does not report the starting and final designs, so a
history that wants both adds them itself (`x0` and `solution.x`).

Open questions: the exact name and signature (only `theta`, or also the iteration
number and cost); what happens when the callback raises (stop the solve, or let the
error out); and how to say that intermediate designs can violate constraints and may
give non-finite results, so a UI should treat them as candidates, not solutions.

A browser UI could first record the vectors and replay them at a chosen speed, since
many optical solves finish in 5 to 20 iterations, too fast to watch live.

## 24. A global solve: several starting points

A slower solve that tries several initial guesses and keeps the best feasible result,
reporting the others (a design can meet its goals in several ways, and users may want to
see them). Allowed to take seconds.

- Where the guesses come from is pluggable: random or Latin-hypercube samples within the
  bounds to start, later a model trained on past designs, an LLM, or a decision model
  choosing among strategies.
- Starts are independent, so they can run in parallel (processes natively, workers in
  Studio), and stop early once a good enough result is found.
- Results come back ranked, with which are distinct solutions and which are the same
  optimum found twice.

## 25. One system at two fidelities

For simulations too slow to solve interactively (field propagation, higher-order methods),
describe the same system at two fidelities that share their Parameters: a cheap model
(Gaussian/paraxial) and the full one. A solution of one is a valid starting point for the
other, parameter for parameter. With elements that describe physics rather than a
method (idea 1), both come from one description and cannot drift apart; an element
says what it means at each fidelity, or that it has no cheap counterpart.

- A corrected cheap model: goal values of the cheap model plus the difference to the full
  model at the last full evaluation (`full(x0) - cheap(x0)`, optionally the gradient
  difference too). Near `x0` the two then agree, so a design solved on the cheap model
  lands close to the full model's answer. Known as output space mapping or a corrected
  surrogate.
- Studio would solve drag frames on the corrected cheap model and run full solves when the
  user lets go: one warm-started from the dragged state, one from the design before the
  drag, keeping the better (not a blend: halfway between two optima is generally neither).

## 26. Black-box inverse design

Describe the outcomes an unknown optical system should produce, then infer the
properties the black box must have to achieve them. The desired outcomes could
cover several inputs or operating conditions, so the inferred properties explain
how the black box behaves across cases rather than matching one measurement.

# API, tooling and Studio

## 27. Gaussian beam factories that follow the ambient index

`GaussianBeam.from_waist`, `from_w_and_R`, `from_divergence` and `from_fiber_tip`
default to `n=1`, while the plain constructor (and `Ray`, `RayBundle`) default to
the system's ambient index. The factories need `n` as a number because the waist
radius fixes `q` only together with the index (`z_R = pi * n * w0**2 / wavelength`).
Following the ambient index would mean keeping the factory inputs (`w0`, waist
position, ...) and computing `q` at build time once `ambient_n` is known, which
changes how `GaussianBeam` stores its state. Kept at `n=1` for 0.1.0, documented,
with the index-mismatch error naming the fix. `ComplexParameter` (a graph-backed
`q`) may make this simpler: `q` could be an expression in `ambient_n`.

## 28. Elements that describe themselves

Each element and source states what its fields are: dimension (length, angle,
refractive index, dimensionless, ...), default, valid domain (`f != 0`, `n > 0`,
`d >= 0`) and a one-line description. For example
`f: Node = field(metadata={"dimension": "length", "description": "Focal length"})`,
readable through one small public function such as `describe(ThinLens)`.

Why: a UI (Diffractix Studio) can then generate its element forms, units and input
checks from Diffractix instead of keeping a hand-written copy, so a new element shows
up there with working fields before anyone draws it. It is also the basis for idea 29
(dimension-checked units).

Keep it to data on the existing dataclass fields. No registry of element classes and
no metaclass: the caller passes the classes it wants described.

## 29. Dimension-checked units

`diffractix.core.units` (0.1.0) only scales numbers: `50 * mm` is the float 0.05 and
nothing checks dimensions. A later step could check them without putting unit
objects into the numerics: quantities are converted to SI at the API boundary, and
their dimensions are kept as metadata on Parameters and element parameters (`f` is a
length, `n` is dimensionless), as described in idea 28. The graph would infer
dimensions at compile time, so `lens.f + space.d` is valid while `lens.f + lens.n` is
rejected, and the compiled program stays plain floats for the backends.

Open questions: how plain floats (currently SI by convention) take part, since
existing code such as `ThinLens(f=0.05)` must keep working; and how far inference
reaches into user callables. Quantity objects inside the numerical backends
(Pint/Astropy style) are ruled out because they break tracing.

## 30. Serialising a model: `to_dict()` and `from_dict()`

A `System` (elements in order, source, labels, Parameters with their values, bounds and
variable flags) and a `Solver` (objectives and constraints with targets, scales,
weights and labels) written to plain JSON-compatible data, and read back.

- Expressions are written as trees (operator and operands), not as Python source
  strings, so another program can read and evaluate them without parsing Python.
- Objectives and constraints are included, not only the System, so a reader does not
  have to translate goals by hand.
- A Parameter used in several places is written once and referenced wherever it is
  used. For example, `gap = Parameter(0.05)` used by two Spaces must come back as one
  Parameter shared by both (one theta entry), not as two independent copies that
  happen to start at the same value.
- No promise of compatibility between Diffractix versions. A program that reads the
  format (such as Studio) supports one Diffractix version at a time and moves to a
  new one deliberately, since new versions may bring features its UI must learn
  first. The data says which Diffractix version wrote it, so a mismatch is reported
  rather than misread.

Deferred callables (objectives or constraints that cannot be traced) cannot be serialised;
`to_dict()` should say so clearly rather than drop them.

## 31. Knowing where things were created

Elements, Parameters, objectives and constraints record where they were created: the
file, line and column of the call (Python 3.11 and later report columns), and the
order of creation. Read it through a small public attribute or function.

Why: a UI showing a script beside a drawing can then edit the script exactly. To
change a focal length it finds the `ThinLens(f=100 * mm)` call, parses that one call
with `ast`, and rewrites only the `100 * mm`, so comments and layout survive. Errors
and selection can point at script lines too. Objects created in a loop or a helper
share one call site; a UI shows those values as computed ("edit in the script")
rather than patching them.

Cost to watch: inspecting the caller's frame on every construction. It should be
cheap (one frame lookup) and must not change behaviour or results.

## 32. Resumable solvers and cooperative yielding

Run numerical solvers incrementally, yielding after a chosen iteration count, a
cooperative time budget, or another numerically meaningful checkpoint. Preserve
the solver state between chunks, including parameter values, Jacobians, damping
coefficients and convergence history where applicable. Callers can inspect
intermediate results, resume, interrupt or cancel the solve.

Yielding control and publishing intermediate results are separate operations, so
callers need not generate or serialize results at every checkpoint. Keep the
blocking `solve()` API, implemented if useful by driving the resumable solver
until completion. Time budgets are cooperative: one numerical operation may run
past the requested budget because it cannot be interrupted.

This supports adaptive scheduling, progressive optimization, responsive
interactive inverse design in Diffractix Studio, progress monitoring and
external computational orchestration.

## 33. Assumptions Studio should not make

Studio can expose only today's linear paraxial features at first, as long as its data
model does not rule out the ideas above. It should not assume that:

- a system is one global list of elements, or cannot contain cycles;
- every element has exactly one input and one output, or an ABCD matrix;
- every source passes through every element;
- every state is a Gaussian beam, or every parameter a scalar;
- every result is available, or every simulation finishes almost instantly.

What makes that possible: inspectors generated from schemas (idea 28), stable object
identities, structured parameter editors, visualizations registered per state type,
and explicit property availability (idea 3). Later it needs editors for branched and
cyclic networks, ports and connections, 2D and 3D layouts, per-model simulation
settings, results per source and segment, and views for fields, polarization and
modes.

# Order

**Studio-related ideas**, by what each unlocks in Studio. A graph-backed complex `q`
is done (`ComplexParameter`). Next: idea 28 (cheapest,
and it removes Studio's hand-written element mapping), then 30 (opening scripts in
Studio, a format Studio and LLM tools can share), then 31 (only needed for two-way
script editing).

**Simulation roadmap**, ordered by dependencies, effort and inverse-design value. Not
strict: for example, a small steady-state modal solver can come much earlier than
general matrix-free field solves. What matters is fixing the architectural boundaries
before building the expensive physics.

1. Architecture: the propagation compiler, stable state schemas, model configuration,
   JAX-compatible states, optional derivative strategies (ideas 1 to 3).
2. The comprehensive paraxial engine (idea 5).
3. Analytical extensions: M², moments, HG/LG modes, Seidel, overlaps, sensitivity and
   tolerances (ideas 6, 17, 18).
4. Networks: ports, several sources, shared segments, branching, coherent combination,
   Gaussian resonators (ideas 12 to 14).
5. Reduced-dimensional wave optics: 1D Fourier and radial Hankel (idea 8).
6. Exact geometric optics (idea 7).
7. General scalar wave optics and large-scale inverse design (ideas 8, 20).
8. General coupled execution: SCCs, matrix-free cavity solves, implicit
   differentiation (idea 14).
9. Hybrid and advanced optics (ideas 4, 9).
10. Specialized extensions: partial coherence, nonlinear and transient optics,
    electromagnetic integrations (ideas 9, 10).

Some limits stay whatever the architecture: hard aperture clipping and changing ray
topology are discontinuous, sampled fields have sampling errors, and resonators can
be unstable or have no unique steady state. Each needs deliberate treatment.
