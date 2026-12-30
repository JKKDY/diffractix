"""Focus a Gaussian laser beam onto a workpiece at a fixed position.

The optimizer moves a single lens and chooses its focal length so that the beam
waist lands on the workpiece with the requested spot radius. The workpiece stays
at the same absolute position because the working distance is defined as the
remaining system length. Values are written with unit constants; diffractix
computes in SI.
"""

# --8<-- [start:setup]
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
# --8<-- [end:setup]


# ------------
# OPTIMIZATION
# ------------
# --8<-- [start:targets]
solver = Solver(simulation)
sim = simulation.symbolic  # the result as expressions, for objectives and constraints

# Measure the spot error relative to the target radius and the waist offset
# in Rayleigh ranges.
solver.target(value=sim[workpiece].after.w, target=target_focus.w, scale=target_focus.w,
              label="Spot radius at workpiece")
solver.target(value=sim[workpiece].after.z0, target=0.0, scale=target_focus.z_r,
              label="Waist position at workpiece")

# Only the lens changes the beam's divergence, so checking after the lens keeps
# the whole system within the paraxial limit. The lens aperture keeps two beam
# radii of clearance; clipping and aberrations are not modelled.
solver.require(sim[lens].after.divergence_angle <= MAX_DIVERGENCE, label="Paraxial divergence after lens")
solver.require(sim[lens].after.w <= LENS_CLEAR_DIAMETER / 4, label="Lens aperture clearance")

solution = solver.solve(method="SLSQP")
optimized = solution.run()
# --8<-- [end:targets]


# -------
# RESULTS
# -------
def table(title):
    print(f"\n{title}")
    print(f"{'':26} {'Initial':>12} {'Optimized':>12}")
    print("-" * 56)


def row(label, before, after, unit=None):
    """A row of values in unit (a unit constant), or as plain numbers without one."""
    scale, symbol = (unit, unit.symbol) if unit is not None else (1.0, "")
    print(f"{label:<26} {float(before) / scale:>12.4f} {float(after) / scale:>12.4f} {symbol}")


print(f"Optimization: success={solution.success}, feasible={solution.feasible}, "
      f"cost={solution.cost:.3e}, iterations={solution.iterations}, "
      f"evaluations={solution.function_evaluations}")
print(f"  {solution.message}")

table("Design")
row("Source to lens", input_gap.d.value, solution.value(input_gap.d), mm)
row("Lens focal length", lens.f.value, solution.value(lens.f), mm)
row("Working distance", working_distance.d.value, solution.value(working_distance.d), mm)
row("System length", initial[workpiece].frame.z, optimized[workpiece].frame.z, mm)
print(f"Minimum working distance: {units.format(MIN_WORKING_DISTANCE, mm)}")

# --8<-- [start:results]
before, after = initial[workpiece].after, optimized[workpiece].after
table("Focus at the workpiece")
row("Spot radius", before.w, after.w, um)
row("Waist offset", before.z0, after.z0, mm)
row("Waist radius", before.w0, after.w0, um)
row("Confocal parameter", 2 * before.z_r, 2 * after.z_r, mm)
row(f"Spot {units.format(DEFOCUS, mm)} before",
    before.w0 * (1.0 + ((-DEFOCUS - before.z0) / before.z_r) ** 2) ** 0.5,
    after.w0 * (1.0 + ((-DEFOCUS - after.z0) / after.z_r) ** 2) ** 0.5, um)
row(f"Spot {units.format(DEFOCUS, mm)} after",
    before.w0 * (1.0 + ((DEFOCUS - before.z0) / before.z_r) ** 2) ** 0.5,
    after.w0 * (1.0 + ((DEFOCUS - after.z0) / after.z_r) ** 2) ** 0.5, um)
print(f"Target waist radius: {units.format(target_focus.w, um)}")
# --8<-- [end:results]

table("Model checks")
row("Beam radius at lens", initial[lens].after.w, optimized[lens].after.w, mm)
row("Divergence after lens", initial[lens].after.divergence_angle,
    optimized[lens].after.divergence_angle, mrad)
print(f"Limits: radius {units.format(LENS_CLEAR_DIAMETER / 4, mm)}, "
      f"divergence {units.format(MAX_DIVERGENCE, mrad)}")

print("\nObjectives at the optimum")
for objective in solution.objectives:
    print(f"  {objective.label}: residual={objective.value:.3e}, cost={objective.cost:.3e}")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from diffractix.plotting import plot_layout

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    figure.suptitle("Beam focusing")
    plot_layout(initial, ax=axes[0], title="Before optimization")
    plot_layout(optimized, ax=axes[1], title="After optimization")
    axes[0].set_xlabel("")
    plt.show()
