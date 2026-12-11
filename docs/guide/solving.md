# Solving

A `Solver` finds the values of the variable parameters that best meet your
**objectives**, while satisfying the **constraints**. Mark the parameters you want to
vary, then [build the simulation](building.md). Those parameters form the
[theta vector](building.md#the-variable-vector-theta).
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

## Objectives

An objective is a quantity to bring close to a target. `target` adds one:

```python
solver.target(value=sim[workpiece].after.w, target=30 * um, scale=30 * um, label="Spot radius")
solver.target(value=sim[workpiece].after.z0, target=0.0, scale=1 * mm, label="Focus position")
```

Each objective contributes `weight * sum((residual / scale)**2)` to the cost
that the optimizer minimizes. The residual here is `value - target`, and the
weight defaults to 1.

When you omit `scale`, the solver uses the absolute residual at the first solve's
starting point. For an array, it does this separately for each component. A zero
or non-finite initial residual gives a scale of 1 for that component. Later
solves reuse the same scales.

Set a scale explicitly when you know what error should count as large. Here,
a 1 mm focus error costs as much as a 30 µm spot-radius error. An explicit scalar
scale applies to every component. An array can give each component its own scale.

Use `target(residual)` to supply the residual directly. For a residual with a
specified scale, weight, or label, pass an `Objective` to `target`.

## Constraints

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

## Quantities as functions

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
numbers, and remain differentiable by the backend (see [Backends](backends.md)). With
JAX, a function that uses `if` on a result value also needs `solve(jit=False)`.
CasADi still traces derivatives with `jit=False`, so use `xp.where` for
choices that depend on a result value. Expressions compile with the rest of the model.

## Running the optimization

```python
solution = solver.solve()
print(solution.success, solution.feasible)
print("Gap:", units.format(solution.value(gap.d), mm))
print("Focal length:", units.format(solution.value(lens.f), mm, digits=3))
```

```text title="Output"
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

### Try another starting point

To repeat the same optimization from a different starting point, edit a copy
of the simulation's initial values by parameter and pass it as `x0`. Here the
lens starts at 75 mm and the gap keeps its original starting value.

```python
guess = simulation.initial_values
guess[lens.f] = 75 * mm
retry = solver.solve(x0=guess)
print(retry.success, retry.feasible)
```

```text title="Output"
True True
```

## Reading the solution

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

## If the solve fails

- **No variable parameters.** Mark a parameter used by the optical model with
  `variable()`, then [build the simulation again](building.md) and create a new
  `Solver`.
- **Starting values outside the bounds.** Check that each starting value is
  between its lower and upper bounds, including any bounds passed to `solve()`.
  Pass a valid starting point as `x0`. See
  [Try another starting point](#try-another-starting-point).
- **The optimizer returns a solution that misses a constraint.** Read
  `solution.message` for the reason it stopped. Inspect `solution.violations`
  for the constraints and parameter bounds it missed. Check units and limits,
  then [try another starting point](#try-another-starting-point).
