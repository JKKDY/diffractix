# Diffractix

[![codecov](https://codecov.io/gh/JKKDY/diffractix/graph/badge.svg?token=5Q03OMG1NX)](https://codecov.io/gh/JKKDY/diffractix)

Diffractix is a Python framework for differentiable optical simulation and inverse design. Users describe the optical setup, desired properties and constraints declaratively; Diffractix compiles this description into an efficient, differentiable numerical program that can then be used to simulate the system and solve for optimal design parameters.

The current implementation focuses on paraxial optics, modelling the propagation of rays and Gaussian beams using ABCD matrices. More general optical models and propagation methods are planned (see [Roadmap](#roadmap)).

<!-- [**Documentation**](https://jkkdy.github.io/diffractix/) | [**API Reference**](https://jkkdy.github.io/diffractix/api/) | [**Examples**](https://jkkdy.github.io/diffractix/examples/) -->

## Installation

Diffractix requires Python 3.11 or newer. Until the first release on PyPI, it can be installed from source:

```bash
git clone https://github.com/JKKDY/diffractix.git
cd diffractix
python -m pip install ".[standard]"
```

Diffractix supports multiple numerical backends and optimizers to accommodate different execution environments (for example, browser-based execution through Pyodide) and the capabilities of the individual libraries.

- Numerical backends: Autograd, JAX, CasADi
- Optimizers: NLopt, SciPy, IPOPT, CasADi

The standard installation profile includes JAX (which enables JIT compilation), SciPy and Matplotlib for visualization. A minimal installation (`python -m pip install .`) uses Autograd and NLopt for differentiation and optimization, respectively.

For other installation configurations, see the [documentation](https://jkkdy.github.io/diffractix/#optional-packages).

## Quick start

This simple example demonstrates how to optimize the focal length of a lens such that an off-axis ray crosses the optical axis at a specified image plane:

```python
from diffractix import Plane, Ray, Solver, System, ThinLens
from diffractix.units import mm, nm

# Define the source and optical elements.
ray = Ray.from_angle(x=10 * mm, theta=0.0, wavelength=1064 * nm)
lens = ThinLens(f=200 * mm).variable(f=(50 * mm, 500 * mm))
image_plane = Plane(label="Image plane")

# Place the elements along the optical axis.
system = System(source=ray)
system.add(lens, z=100 * mm)
system.add(image_plane, z=200 * mm)

simulation = system.build()
initial = simulation.run()

# Optimize the focal length for zero ray height at the image plane.
sim = simulation.symbolic

solver = Solver(simulation)
solver.target(value=sim[image_plane].after.x, target=0.0)
solution = solver.solve()
optimized = solution.run()

print(f"Focal length: {lens.f.value / mm:.1f} -> "
      f"{solution.value(lens.f) / mm:.1f} mm")
print(f"Image height: {initial[image_plane].after.x / mm:.1f} -> "
      f"{optimized[image_plane].after.x / mm:.1f} mm")
```

Expected Output:
```text
Focal length: 200.0 -> 100.5 mm
Image height: 5.0 -> 0.0 mm
```

The solved focal length is slightly longer than the 100 mm paraxial distance because `Ray` uses
exact non-paraxial deflection rather than the small-angle approximation.

## Programming model

Diffractix separates optical modelling, simulation and optimization into three stages:

- `System`: specification of the optical setup; its elements, light source, design variables (degrees of freedom) and constraints.
- `Simulation`: compiled, differentiable and runnable representation of the optical system.
- `Solver`: formulation and solution of an optimization problem over the simulation's design variables.

### System

During system assembly, no numerical simulation is performed. Optical elements and sources can be composed, parameters marked as variable and relationships between parameters expressed symbolically. Parameters can also be shared across elements, allowing design dependencies to be incorporated directly into the optical model.

The build step resolves element positions, refractive indices and symbolic dependencies, validates the optical system and compiles the underlying expression graph into a numerical program.

### Simulation

Conceptually, a simulation is a function mapping the vector of independent parameters $\boldsymbol{\theta}$ to the optical states throughout the system:

$$
\mathcal{S}: \boldsymbol{\theta} \mapsto (\mathbf{s}_0, \ldots, \mathbf{s}_N)
$$

It can be evaluated repeatedly for different parameter values without rebuilding or modifying the declared system. This makes the same simulation suitable for forward modelling, parameter studies and gradient-based optimization.

### Solver

A solver is constructed and specialized for a particular simulation. Additional objectives and constraints can be expressed in terms of both design parameters and symbolic simulation results (e.g. setting constraints on the beam at a particular stage).

The solution provides access to the optimized parameter values, solver diagnostics and a new simulation with updated design parameters.

Repeated solves with different initial guesses and parameter bounds reuse the compiled optimization problem, avoiding repeated compilation and reducing the overhead of successive solves. This does not require retaining the internal state of the optimizer between solves.



## Examples

The documentation contains several complete optical design problems, including:

- [Gaussian beam expansion](https://jkkdy.github.io/diffractix/examples/beam-expander/): matching beam radius and divergence under geometric and aperture constraints.
- [Gaussian beam focusing](https://jkkdy.github.io/diffractix/examples/beam-focusing/): optimizing lens position and focal length for a prescribed waist at a fixed workpiece.
- [Fiber mode matching](https://jkkdy.github.io/diffractix/examples/fiber-mode-matching/): optimizing a lens assembly to couple light between two single-mode fibers.
- [Multi-station beam delivery](https://jkkdy.github.io/diffractix/examples/multistation-delivery/): jointly optimizing lens positions, focal lengths, surface curvatures and component thicknesses to satisfy optical and geometric requirements across a larger system.

<!-- ![Multi-station optical system before and after optimization](https://jkkdy.github.io/diffractix/assets/examples/multistation-delivery.png) -->

The corresponding Python scripts are available in the [examples directory](https://github.com/JKKDY/diffractix/tree/main/examples).

## Roadmap

Version 0.1.0 is the first planned release of Diffractix. The API may evolve throughout subsequent 0.x releases.

The long-term goal of Diffractix is to provide a multi-fidelity optical simulation and inverse-design framework, allowing different physical models and levels of approximation to be used within the same optical system and optimization problem.

The main areas of planned development are:

- **Extended paraxial optics:** Generalized 4×4 transfer matrices and affine transformations to model astigmatism, coupled transverse axes, elliptical beams and alignment errors. Additional capabilities include polarization, power, optical phase, dispersion and beam quality analysis.
- **Additional simulation methods:** Exact geometric ray tracing, modal propagation and numerical wave optics, with the ability to combine different propagation methods within one system.
- **General optical networks:** Multiple sources and wavelengths, branching optical paths, shared optics, beam splitting and combination, and optical resonators.
- **Spatial layouts:** Composable two- and three-dimensional optical layouts, with component positions and orientations included as design variables in the optimization problem.
- **Advanced inverse design:** Sensitivity and tolerance analysis, robust optimization, multi-fidelity optimization and support for large-scale design problems.

All simulation methods are intended to share the same declarative modelling, parameter and optimization infrastructure.

## License

Diffractix is licensed under the GNU Affero General Public License v3.0 or later. See [LICENSE](https://github.com/JKKDY/diffractix/blob/main/LICENSE).