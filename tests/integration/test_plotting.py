"""Plot actual compiled optical results with the public Matplotlib interface."""
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from diffractix import GRIN, GaussianBeam, Plane, Ray, RayBundle, Space, System, ThickLens, ThinLens
from diffractix.plotting import plot, plot_field, plot_layout, plot_spot, plot_system
from diffractix.plotting._utils import PALETTE, to_numpy


def element_names(ax):
    """Text annotations on the axes that label the elements."""
    return [text.get_text() for text in ax.texts]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("kind", ["ray", "bundle", "beam"])
def test_result_plot_uses_existing_axes_and_preserves_simulation(kind, monkeypatch):
    sources = {
        "ray": Ray.from_angle(x=0.001, theta=0.01, wavelength=1064e-9),
        "bundle": RayBundle.parallel(radius=0.001, count=3, wavelength=1064e-9),
        "beam": GaussianBeam.from_waist(0.0003, 1.064e-6),
    }
    simulation = System(
        Space(d=0.02), ThinLens(f=0.1), Space(d=0.03),
        source=sources[kind],
    ).build()
    result = simulation.run()
    before_z = [float(stage.z_start) for stage in result.stages]
    fig, ax = plt.subplots()
    ax.set_title("User title")
    ax.set_xlim(-10.0, 60.0)
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("plot must not show figures"))
    assert plot(result, ax=ax) == (fig, ax)
    assert ax.lines
    assert ax.get_title() == "User title"
    np.testing.assert_allclose(ax.get_xlim(), [-10.0, 60.0])
    assert [float(stage.z_start) for stage in result.stages] == before_z
    assert [float(stage.z_start) for stage in simulation.run().stages] == before_z


def test_ray_plot_follows_physical_angles_on_both_sides_of_lens():
    lens = ThinLens(f=0.1)
    result = System(
        Space(d=0.02), lens, Space(d=0.03),
        source=Ray.from_angle(x=0.001, theta=0.01, wavelength=1064e-9),
    ).build().run()
    _, ax = plot_layout(result, show_labels=False)
    ray_lines = [line for line in ax.lines if line.get_color() == PALETTE["ray"]]
    assert len(ray_lines) == 2
    entrance, exit_seg = ray_lines
    np.testing.assert_allclose(entrance.get_xdata(), [0.0, 20.0], atol=1e-12)
    np.testing.assert_allclose(entrance.get_ydata(), [1.0, float(result[lens].before.x) * 1e3], atol=1e-12)
    np.testing.assert_allclose(exit_seg.get_xdata(), [20.0, 50.0], atol=1e-12)
    np.testing.assert_allclose(
        exit_seg.get_ydata(),
        [float(result[lens].after.x) * 1e3, float(result.final.x) * 1e3],
        atol=1e-12,
    )


def test_empty_path_plot_does_not_invent_trajectory():
    result = System(source=Ray.from_angle(x=0.001, theta=0.01)).build().run()
    _, ax = plot(result)
    assert not ax.lines
    assert not ax.patches
    assert ax.collections


def test_thick_grin_plot_renders_block_and_gaussian_envelope():
    grin = GRIN(d=0.03, g=2, n=1, label="GRIN_rod")
    result = System(
        Space(d=0.02), grin, Space(d=0.04),
        source=GaussianBeam.from_waist(3e-4, 1.064e-6, n=1),
    ).build().run()
    _, ax = plot_layout(result)
    assert "GRIN_rod" in element_names(ax)
    assert any(
        len(getattr(patch, "get_xy", lambda: [])()) >= 4
        for patch in ax.patches
    )
    assert len(ax.patches) >= 4


def test_gaussian_layout_plots_analytic_envelope_in_millimetres():
    waist, wavelength = 3e-4, 1.064e-6
    result = System(
        Space(d=0.05),
        source=GaussianBeam.from_waist(waist, wavelength),
    ).build().run()
    _, ax = plot_layout(result, show_labels=False)
    rayleigh = np.pi * waist**2 / wavelength
    expected_w_mm = waist * np.sqrt(1 + (0.05 / rayleigh) ** 2) * 1e3
    beam_edges = [line for line in ax.lines if line.get_color() == PALETTE["beam_edge"]]
    assert len(beam_edges) == 2
    plotted = np.concatenate([np.abs(line.get_ydata()) for line in beam_edges])
    assert plotted.max() == pytest.approx(expected_w_mm, rel=1e-12)


def test_plot_without_axes_creates_and_returns_a_new_figure():
    result = System(Space(d=0.02), source=Ray.from_angle(x=0.001, theta=0.01)).build().run()
    existing = plt.figure()
    fig, ax = plot(result)
    assert fig is not existing and ax.figure is fig
    assert plot_layout(result)[0] is not fig


@pytest.mark.parametrize("show_labels", [False, True])
@pytest.mark.parametrize("show_beam", [False, True])
def test_element_labels_and_beam_overlays_are_optional(show_labels, show_beam):
    lens = ThinLens(f=0.1, label="Objective")
    result = System(
        Space(d=0.05), lens, Space(d=0.05),
        source=Ray.from_angle(x=0.001, theta=0.0, wavelength=1064e-9),
    ).build().run()
    _, ax = plot_layout(result, show_labels=show_labels, show_beam=show_beam)
    assert ("Objective" in element_names(ax)) is show_labels
    ray_lines = [line for line in ax.lines if line.get_color() == PALETTE["ray"]]
    assert bool(ray_lines) is show_beam


@pytest.mark.parametrize("count", [5, 41, 42, 100])
def test_bundle_plot_shows_at_most_41_rays(count):
    result = System(
        Space(d=0.05),
        source=RayBundle.parallel(radius=1e-3, count=count),
    ).build().run()
    _, ax = plot_layout(result, show_labels=False)
    ray_lines = [line for line in ax.lines if line.get_color() == PALETTE["ray"]]
    assert len(ray_lines) == min(count, 41)


def test_composites_and_dashboard_plot_labels_spot_and_field():
    from diffractix import Field

    first = ThinLens(f=0.1, label="Objective")
    lens = ThickLens(d=0.01, n=1.5, R1=0.1, R2=-0.1, label="Doublet")
    second = ThinLens(f=0.2, label="Tube lens")
    result = System(
        Space(d=0.02), first, Space(d=0.02), lens, Space(d=0.02), second,
        Space(d=0.02), Plane(label="Camera"),
        source=GaussianBeam.from_waist(3e-4, 1.064e-6),
    ).build().run()
    _, ax = plot_layout(result)
    names = element_names(ax)
    assert "Objective" in names
    assert "Tube lens" in names
    assert "Camera" in names
    assert any("Doublet" in name for name in names)

    fig_sys, (ax_layout, ax_spot) = plot_system(result)
    assert fig_sys is ax_layout.figure and fig_sys is ax_spot.figure

    fig_spot, _ = plot_spot(result.final)
    assert fig_spot is not None

    field = Field(GaussianBeam.from_waist(3e-4, 1.064e-6), width=3e-3, samples=16)
    fig_field, _ = plot_field(field, mode="irradiance")
    assert fig_field is not None


def test_complex_values_without_an_imaginary_part_plot_as_real():
    converted = to_numpy(np.array([1 + 0j, 2 + 0j]), dtype=float)
    assert converted.dtype.kind == "f" and converted.tolist() == [1.0, 2.0]


def test_plotting_rejects_invalid_plane_and_mode():
    result = System(Space(d=0.02), source=GaussianBeam.from_waist(3e-4, 1.064e-6)).build().run()
    with pytest.raises(ValueError, match="plane must be 'xz' or 'yz'"):
        plot_layout(result, plane="xy")
    from diffractix import Field
    field = Field(GaussianBeam.from_waist(3e-4, 1.064e-6), width=3e-3, samples=16)
    with pytest.raises(ValueError, match="mode must be"):
        plot_field(field, mode="invalid")
