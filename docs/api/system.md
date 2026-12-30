# System

Describe an optical design, then build it into a [Simulation](simulation.md).

- [Add elements](#diffractix.System.add) and [set the source](#diffractix.System.set_source), or wire multi-branch topologies with [add_source](#diffractix.System.add_source), [connect](#diffractix.System.connect), and `Segment`.
- [Bind symbols](#diffractix.System.bind) and [add constraints](#diffractix.System.require).
- [Build the system](#diffractix.System.build).

Use the [declaring guide](../guide/declaring.md) to assemble your first system.

::: diffractix.System
    options:
      show_root_toc_entry: false

::: diffractix.Segment

::: diffractix.SourceNode

::: diffractix.SystemValidationError
