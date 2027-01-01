# Sources and states

Pass a [Ray](ray.md), [RayBundle](ray-bundle.md), [GaussianBeam](gaussian-beam.md), [PlaneWave](plane-wave.md), [MomentBeam](moment-beam.md), [ModalBeam](modal-beam.md), [Beamlets](beamlets.md), [Field](field.md), or `Polychromatic` source to a [System](system.md) as its source. A [Simulation result](simulation-result.md) exposes numerical states at each stage.

Each state belongs to a native propagation `Family` (available via `families`), which compiles elements through its protocol contract.

::: diffractix.OpticalState

::: diffractix.Beam

::: diffractix.Family

::: diffractix.families

::: diffractix.Diagnostics

::: diffractix.Polychromatic
