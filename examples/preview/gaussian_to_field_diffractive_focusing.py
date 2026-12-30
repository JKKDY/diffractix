"""Automatic Gaussian-to-Field escalation and diffractive focusing through a stop.

A 1064 nm Gaussian beam propagates analytically through a focusing thin lens,
then encounters a hard circular aperture. Because a hard edge cannot be
represented by a paraxial Gaussian ABCD step, ``System.build(escalate=True)``
automatically escalates the optical state into a sampled wave-optics ``Field``
at the aperture, conserves power across the handoff, propagates the clipped
field via angular-spectrum diffraction, and differentiates right across the
model boundary to optimize the lens focal length.
"""

from diffractix import (
    Aperture,
    GaussianBeam,
    Parameter,
    Plane,
    Solver,
    Space,
    System,
    ThinLens,
)
from diffractix.backend import xp
from diffractix.units import mm, nm, um

WAVELENGTH = 1064 * nm
INPUT_WAIST = 0.6 * mm
APERTURE_RADIUS = 0.75 * mm
PROPAGATION_DISTANCE = 60 * mm


# ------
# DESIGN
# ------
source = GaussianBeam.from_waist(w0=INPUT_WAIST, wavelength=WAVELENGTH, amplitude=1.0)

f_lens = Parameter(120 * mm, name="f_lens").variable(bounds=(30 * mm, 250 * mm))
lens = ThinLens(f=f_lens, label="Focusing lens")
stop = Aperture(radius=APERTURE_RADIUS, label="Hard aperture")
drift = Space(d=PROPAGATION_DISTANCE, label="Diffraction drift")
target = Plane(label="Target")

system = System(source=source, ambient_n=1.0)
system.add(lens, z=10 * mm)
system.add(stop, z=10 * mm)
system.add(drift)
system.add(target)

# Escalate automatically from GaussianBeam -> Field at the hard Aperture.
simulation = system.build(escalate=True, record="all")
initial = simulation.run()


# ------------
# OPTIMIZATION
# ------------
solver = Solver(simulation)
solver.target(
    value=lambda res: xp.sqrt(0.5 * xp.sum(res[target].after.beam_width**2)),
    target=0.0,
    scale=INPUT_WAIST,
    label="Diffractive spot width",
)

solution = solver.solve(optimizer="scipy", method="SLSQP", jit=False)
optimized = solution.run()


# -------
# RESULTS
# -------
def rms_width(field):
    w = field.beam_width
    return float(xp.sqrt(0.5 * (w[0] ** 2 + w[1] ** 2)))


def row(label, before, after, unit=None):
    scale, symbol = (unit, unit.symbol) if unit is not None else (1.0, "")
    print(f"{label:<30} {float(before) / scale:>11.4f} {float(after) / scale:>11.4f} {symbol}")


print(f"Optimization: success={solution.success}, cost={solution.cost:.3e}, iterations={solution.iterations}")
print("\nState families across the system:")
print(f"  After lens  : {type(optimized[lens].after).__name__}")
print(f"  Before stop : {type(optimized[stop].before).__name__}")
print(f"  At target   : {type(optimized[target].after).__name__}")

p_in = float(optimized[lens].after.power)
p_handoff = float(optimized[stop].before.power)
p_clipped = float(optimized[stop].after.power)

print(f"\n{'Parameter / Observable':<30} {'Initial':>11} {'Optimized':>11}")
print("-" * 58)
row("Lens focal length f", f_lens.value, solution.value(f_lens), mm)
row("Diffractive spot width", rms_width(initial[target].after), rms_width(optimized[target].after), um)
row("Aperture transmittance [%]", 100 * float(initial[stop].after.power) / p_handoff, 100 * p_clipped / p_handoff)
print(f"\nPower handoff conservation (Gaussian -> Field): {100 * p_handoff / p_in:.2f}%")
