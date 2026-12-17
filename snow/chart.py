from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum, auto
from itertools import cycle, pairwise
from pathlib import Path
from textwrap import fill
from typing import Any, Final

import numpy as np
import polars as pl
from matplotlib import rc_context
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import STEP_LOOKUP_MAP
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import ScaledTranslation

from snow._theme import MATPLOTLIB_SETTINGS, Color, Font, LineWidth, Surface

POINT_LABEL: Final = "snow.point_label"


class Layout(Enum):
    CARTESIAN = auto()
    CATEGORICAL = auto()
    HEATMAP = auto()


class LegendCorner(Enum):
    UPPER_LEFT = "upper left"
    UPPER_RIGHT = "upper right"
    LOWER_LEFT = "lower left"
    LOWER_RIGHT = "lower right"


class Objective(Enum):
    MINIMIZE = auto()
    MAXIMIZE = auto()


class Scale(Enum):
    LINEAR = "linear"
    LOG = "log"
    SYMLOG = "symlog"


@dataclass(frozen=True)
class ChartLayer:
    """
    A description of one thing to draw. Nothing is drawn until `render` calls `draw_on` with a plot area.
    """

    draw_on: Callable[[Axes], None]


@dataclass(frozen=True)
class ColorBy:
    """
    A different color for each category of `column`. `colors` fixes the color of the listed categories;
    the rest follow palette order.
    """

    column: str
    colors: Mapping[Any, Color] | None = None

    def groups(self, data: pl.DataFrame) -> Iterator[tuple[pl.DataFrame, dict[str, Any]]]:
        """
        One group of rows per category of `column`, in order of first appearance, with its color and label.
        """

        used = set((self.colors or {}).values())
        palette = cycle([color for color in Color if color not in used] or list(Color))
        for (category,), group in data.group_by(self.column, maintain_order=True):
            assigned = (self.colors or {}).get(category) or next(palette)
            yield group, {"color": assigned.value, "label": str(category)}


@dataclass(frozen=True, kw_only=True)
class Axis:
    """
    The label, scale, and range of one axis. `limits` is in data units: numbers, or dates on a date axis.
    """

    label: str | None = None
    scale: Scale = Scale.LINEAR
    limits: tuple[float, float] | tuple[date, date] | None = None


@dataclass(frozen=True, kw_only=True)
class Panel:
    """
    A description of one plot area: its layers and its y-axis.
    Layers are drawn in order, so later layers sit on top.
    """

    layers: tuple[ChartLayer, ...]
    y_axis: Axis = Axis()


@dataclass(frozen=True, kw_only=True)
class Chart:
    """
    A description of a whole chart: panels stacked top to bottom on one shared x-axis, and the text
    around them. The legend is drawn on the top panel only. Nothing is drawn until `render`.
    """

    panels: tuple[Panel, ...]
    layout: Layout = Layout.CARTESIAN
    title: str | None = None
    x_axis: Axis = Axis()
    caption: str | None = None
    legend_corner: LegendCorner = LegendCorner.UPPER_LEFT


def _place_point_labels(ax: Axes) -> bool:
    labels = [text for text in ax.texts if text.get_gid() == POINT_LABEL]
    if not labels:
        return False

    from adjustText import adjust_text

    points = [
        collection.get_offset_transform().transform(collection.get_offsets())
        for collection in ax.collections
        if isinstance(collection, PathCollection)
    ]
    lines = [
        line.get_transform().transform(np.column_stack(STEP_LOOKUP_MAP[line.get_drawstyle()](*line.get_data(False))))
        for line in ax.lines
        if line.get_linestyle() != "None"
    ]
    traced_lines = [
        np.linspace(start, end, max(1, int(np.hypot(*(end - start)) / 8)), endpoint=False)
        for line in lines
        for start, end in pairwise(line[np.isfinite(line).all(axis=1)])
    ]
    obstacles = np.vstack([np.empty((0, 2)), *points, *traced_lines])
    obstacles = ax.transData.inverted().transform(obstacles[np.isfinite(obstacles).all(axis=1)])

    _, arrows = adjust_text(
        labels,
        x=obstacles[:, 0],
        y=obstacles[:, 1],
        ax=ax,
        expand=(1.08, 1.25),
        force_text=(0.15, 0.25),
        force_static=(0.15, 0.25),
        force_pull=(0.04, 0.04),
        force_explode=(0.05, 0.15),
        pull_threshold=6,
        ensure_inside_axes=True,
        iter_lim=300,
        min_arrow_len=0,
        arrowprops={
            "arrowstyle": "-",
            "color": Surface.ERROR_BAR.value,
            "linewidth": LineWidth.LEADER_LINE.value,
            "shrinkA": 2,
            "shrinkB": 4,
        },
    )

    points_per_pixel = 72 / ax.figure.dpi
    for label, arrow in zip(labels, arrows):
        _, target = arrow._posA_posB
        px, py = ax.transData.transform(target)
        bbox = label.get_window_extent()
        gap_pt = np.hypot(max(bbox.x0 - px, 0.0, px - bbox.x1), max(bbox.y0 - py, 0.0, py - bbox.y1)) * points_per_pixel
        if gap_pt < 10:
            arrow.remove()

    return True


def render(chart: Chart) -> Figure:
    """
    Create a new matplotlib figure, call each layer's `draw_on` in order, and place all text by the layout.
    """

    with rc_context(MATPLOTLIB_SETTINGS):
        width = 8.4 if chart.layout is Layout.HEATMAP else 9.0
        panel_height = 6.2 if chart.layout is Layout.HEATMAP else 4.0
        figure = Figure(figsize=(width, 1.4 + panel_height * len(chart.panels)), layout="constrained")

        backdrop = figure.add_axes((0, 0, 1, 1), zorder=-100, in_layout=False)
        backdrop.set_axis_off()
        backdrop_image = AxesImage(backdrop, extent=(0, 1, 0, 1), interpolation="bilinear", zorder=-100)
        backdrop_image.set_data(
            np.linspace(to_rgb(Surface.CHROME_TOP.value), to_rgb(Surface.CHROME_BOTTOM.value), 256)[:, None, :]
        )
        backdrop.add_image(backdrop_image)

        axes = figure.subplots(len(chart.panels), sharex=True, squeeze=False)[:, 0]
        top, bottom = axes[0], axes[-1]

        bottom.set_xscale(chart.x_axis.scale.value)
        if chart.x_axis.limits is not None:
            bottom.set_xlim(chart.x_axis.limits)
        legend_entries: dict[str, Artist] = {}

        for ax, panel in zip(axes, chart.panels):
            match chart.layout:
                case Layout.CATEGORICAL:
                    ax.tick_params(length=0)
                case Layout.HEATMAP:
                    ax.grid(False)
                    ax.tick_params(length=0)

            ax.set_yscale(panel.y_axis.scale.value)
            if panel.y_axis.limits is not None:
                ax.set_ylim(panel.y_axis.limits)
            for layer in panel.layers:
                layer.draw_on(ax)
            ax.set_ylabel(panel.y_axis.label)

            for handle, label in zip(*ax.get_legend_handles_labels()):
                legend_entries.setdefault(label, handle)

        top.set_title(chart.title)
        bottom.set_xlabel(chart.x_axis.label)

        if legend_entries:
            legend = top.legend(legend_entries.values(), legend_entries.keys(), loc=chart.legend_corner.value)
            frame = legend.get_frame()
            frame.set_boxstyle("round,pad=0.35,rounding_size=0.14")
            frame.set_linewidth(LineWidth.BORDER.value)
            for handle in legend.legend_handles:
                if handle is not None:
                    handle.set_alpha(1.0)

        caption = (
            figure.supxlabel(
                chart.caption,
                x=0,
                ha="left",
                fontsize=Font.CAPTION_SIZE.value,
                color=Font.CAPTION_COLOR.value,
            )
            if chart.caption is not None
            else None
        )

        figure.draw_without_rendering()
        panel_width = bottom.get_window_extent().width
        label_bounds = [
            (top.title, panel_width),
            (bottom.xaxis.label, panel_width),
            *((ax.yaxis.label, 0.95 * ax.get_window_extent().height) for ax in axes),
        ]
        if caption is not None:
            label_bounds.append((caption, panel_width))

        wrapped = False
        for text, max_extent in label_bounds:
            content = text.get_text()
            bbox = text.get_window_extent()
            extent = bbox.width if text.get_rotation() % 180 == 0 else bbox.height
            if content and extent > max_extent:
                longest = max(len(line) for line in content.split("\n"))
                limit = max(1, int(longest * max_extent / extent))
                text.set_text("\n".join(fill(line, width=limit) for line in content.split("\n")))
                wrapped = True

        if wrapped:
            figure.draw_without_rendering()

        placed_labels = False
        for ax in axes:
            if _place_point_labels(ax):
                placed_labels = True
        if placed_labels:
            figure.draw_without_rendering()

        if caption is not None:
            caption.set_x(bottom.get_position().x0)

        fig_w, fig_h = figure.get_size_inches()
        panel_gradient = np.linspace(to_rgb(Surface.PANEL_TOP.value), to_rgb(Surface.PANEL_BOTTOM.value), 256)[
            :, None, :
        ]

        for ax in axes:
            pos = ax.get_position()
            width_in, height_in = pos.width * fig_w, pos.height * fig_h
            frame_kwargs = {
                "boxstyle": f"round,pad=0,rounding_size={Surface.CORNER_RADIUS_INCHES.value / width_in}",
                "mutation_aspect": width_in / height_in,
                "facecolor": "none",
                "linewidth": LineWidth.BORDER.value,
                "clip_on": False,
            }

            ax.patch.set_visible(False)
            border = FancyBboxPatch(
                (0, 0), 1, 1, transform=ax.transAxes, edgecolor=Surface.BORDER.value, zorder=4, **frame_kwargs
            )
            bevel = FancyBboxPatch(
                (0, 0),
                1,
                1,
                transform=ax.transAxes + ScaledTranslation(0, -0.8 / 72, figure.dpi_scale_trans),
                edgecolor=Surface.PANEL_TOP.value,
                alpha=0.85,
                zorder=3.9,
                **frame_kwargs,
            )
            ax.add_patch(border)
            ax.add_patch(bevel)

            if chart.layout is Layout.HEATMAP:
                for image in ax.images:
                    image.set_clip_path(border)
            else:
                panel_fill = AxesImage(
                    backdrop, extent=(pos.x0, pos.x1, pos.y0, pos.y1), interpolation="bilinear", zorder=-50
                )
                panel_fill.set_data(panel_gradient)
                panel_fill.set_clip_path(border)
                backdrop.add_image(panel_fill)

                for line in ax.yaxis.get_gridlines():
                    line.set_clip_path(border)

    return figure


def save(chart: Chart, path: str | Path, **matplotlib_kwargs: Any) -> Path:
    """
    Render the chart, write it to `path`, and return the resolved path.
    """

    path = Path(path).resolve()

    with rc_context(MATPLOTLIB_SETTINGS):
        render(chart).savefig(path, **matplotlib_kwargs)

    return path
