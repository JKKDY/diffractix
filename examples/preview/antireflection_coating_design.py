"""Optimize a two-layer antireflection coating at oblique incidence.

A 550 nm polarized plane wave strikes an N-BK7 glass substrate (n = 1.52) at
30 degrees incidence. A two-layer MgF2 / ZrO2 V-coat ``Coating`` compiles into
a fused Redheffer scattering-matrix stack, allowing exact gradient-based
optimization of both thin-film thicknesses to suppress Fresnel reflection.
"""

import numpy as np

from diffractix import (
    Coating,
    Interface,
    Parameter,
    PlaneWave,
    Solver,
    System,
)
from diffractix.units import deg, mm, nm

WAVELENGTH = 550 * nm
INCIDENCE_ANGLE = 30 * deg
N_AIR = 1.0
N_GLASS = 1.52
N_LOW = 1.38   # MgF2 outer layer
N_HIGH = 2.05  # ZrO2 inner layer


# ------
# DESIGN
# ------
k0 = 2.0 * np.pi / WAVELENGTH
source = PlaneWave(
    wavelength=WAVELENGTH,
    kx=N_AIR * k0 * np.sin(INCIDENCE_ANGLE),
    ky=0.0,
    amplitude=1.0,
    jones=[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)],  # Equal p- and s-polarization
    n=N_AIR,
)

# Baseline bare air-glass interface for comparison.
bare_sim = System(Interface(n1=N_AIR, n2=N_GLASS), source=source, ambient_n=N_AIR).build()
bare_res = bare_sim.run()
p_inc = float(bare_res.source.irradiance)
t_bare = float(bare_res.final.irradiance) / p_inc

# Two-layer V-coat starting from rough quarter-wave guesses.
d_low = Parameter(120 * nm, name="d_MgF2").variable(bounds=(10 * nm, 300 * nm))
d_high = Parameter(40 * nm, name="d_ZrO2").variable(bounds=(10 * nm, 300 * nm))

coating = Coating(
    [(N_LOW, d_low), (N_HIGH, d_high)],
    ambient_n=N_AIR,
    substrate_n=N_GLASS,
    label="AR_V_coat",
)

system = System(source=source, ambient_n=N_AIR)
system.add(coating, z=1 * mm)

simulation = system.build(record="final")
initial = simulation.run()


# ------------
# OPTIMIZATION
# ------------
solver = Solver(simulation)
solver.target(
    value=simulation.symbolic.final.irradiance,
    target=p_inc,
    scale=p_inc,
    label="Transmitted irradiance",
)

solution = solver.solve(optimizer="scipy", method="SLSQP")
optimized = solution.run()


# -------
# RESULTS
# -------
t_init = float(initial.final.irradiance) / p_inc
t_opt = float(optimized.final.irradiance) / p_inc

print(f"Optimization: success={solution.success}, cost={solution.cost:.3e}, iterations={solution.iterations}")
print(f"\n{'Metric':<28} {'Bare':>10} {'Initial':>10} {'Optimized':>10}")
print("-" * 62)
print(f"{'Transmittance [%]':<28} {100 * t_bare:>10.4f} {100 * t_init:>10.4f} {100 * t_opt:>10.4f}")
print(f"{'Reflectance [%]':<28} {100 * (1 - t_bare):>10.4f} {100 * (1 - t_init):>10.4f} {100 * (1 - t_opt):>10.4f}")

print("\nOptimized layer thicknesses:")
print(f"  MgF2 (n={N_LOW:.2f}): {float(d_low.value) / nm:6.2f} nm -> {float(solution.value(d_low)) / nm:6.2f} nm")
print(f"  ZrO2 (n={N_HIGH:.2f}): {float(d_high.value) / nm:6.2f} nm -> {float(solution.value(d_high)) / nm:6.2f} nm")
