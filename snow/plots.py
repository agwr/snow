from typing import Any

import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.colors import CenteredNorm, to_rgb, to_rgba
from matplotlib.image import AxesImage
from matplotlib.path import Path as MplPath

from snow._theme import Alpha, Color, Colormap, Font, LineWidth, Surface
from snow.chart import POINT_LABEL, ChartLayer, ColorBy


def scatter(
    data: pl.DataFrame,
    *,
    x: str,
    y: str,
    point_labels: str | None = None,
    y_low: str | None = None,
    y_high: str | None = None,
    color: Color | ColorBy = Color.BLUE,
    **matplotlib_kwargs: Any,
) -> ChartLayer:
    """
    One point per row, with optional text labels and error bars.
    Labels stack in one column on the right side of the panel, each joined to its point by a line.
    """

    def draw_on(ax: Axes) -> None:
        defaults = {
            "alpha": Alpha.POINT.value,
            "edgecolors": Surface.PANEL_TOP.value,
            "linewidths": LineWidth.MARKER_EDGE.value,
        }

        for group, style in color.groups(data):
            ax.scatter(group[x], group[y], **(defaults | style | matplotlib_kwargs))

            if y_low is not None and y_high is not None:
                ax.errorbar(
                    group[x],
                    group[y],
                    yerr=(group[y] - group[y_low], group[y_high] - group[y]),
                    fmt="none",
                    ecolor=Surface.ERROR_BAR.value,
                    alpha=Alpha.ERROR_BAR.value,
                    elinewidth=LineWidth.ERROR_BAR.value,
                    capsize=1.8,
                    capthick=LineWidth.ERROR_BAR.value,
                    zorder=0.9,
                )

        if point_labels is not None:
            for label, point_x, point_y in zip(data[point_labels], ax.convert_xunits(data[x]), data[y]):
                if label is not None:
                    ax.text(
                        point_x,
                        point_y,
                        str(label),
                        fontsize=Font.POINT_LABEL_SIZE.value,
                        color=Font.LABEL_COLOR.value,
                        va="center_baseline",
                        zorder=5,
                        in_layout=False,
                        gid=POINT_LABEL,
                    )

    return ChartLayer(draw_on=draw_on)


def line(
    data: pl.DataFrame,
    *,
    x: str,
    y: str,
    y_low: str | None = None,
    y_high: str | None = None,
    color: Color | ColorBy = Color.BLUE,
    **matplotlib_kwargs: Any,
) -> ChartLayer:
    """
    One line, or one per category when `color` is a `ColorBy`, with an optional shaded band from `y_low` to `y_high`.
    """

    def draw_on(ax: Axes) -> None:
        defaults = {"linewidth": LineWidth.LINE.value}

        for group, style in color.groups(data):
            ax.plot(group[x], group[y], **(defaults | style | matplotlib_kwargs))

            if y_low is not None and y_high is not None:
                ax.fill_between(
                    group[x], group[y_low], group[y_high], color=style["color"], alpha=Alpha.BAND.value, linewidth=0
                )

    return ChartLayer(draw_on=draw_on)


def histogram(
    data: pl.DataFrame,
    *,
    x: str,
    bins: int = 50,
    density: bool = False,
    color: Color | ColorBy = Color.BLUE,
    **matplotlib_kwargs: Any,
) -> ChartLayer:
    """
    The distribution of `x`, or one per category when `color` is a `ColorBy`.
    """

    def draw_on(ax: Axes) -> None:
        edges = np.histogram_bin_edges(data[x], bins=bins)

        sheen = np.zeros((64, 1, 4))
        ramp = np.linspace(0.0, 1.0, 64)
        sheen[:, 0, :3] = np.where(ramp[:, None] < 0.55, 1.0, 0.0)
        sheen[:, 0, 3] = np.where(ramp < 0.55, 0.28 * (1.0 - ramp / 0.55), 0.12 * (ramp - 0.55) / 0.45)

        for group, style in color.groups(data):
            defaults = {"alpha": Alpha.HISTOGRAM.value, "edgecolor": to_rgba(style["color"], 0.4), "linewidth": 0.6}
            _, _, patches = ax.hist(group[x], bins=edges, density=density, **(defaults | style | matplotlib_kwargs))
            non_empty = [patch for patch in patches if patch.get_height() > 0]
            if not non_empty:
                continue

            clip_path = MplPath.make_compound_path(
                *(patch.get_path().transformed(patch.get_patch_transform()) for patch in non_empty)
            )
            bbox = clip_path.get_extents()
            overlay = AxesImage(
                ax,
                extent=(bbox.x0, bbox.x1, bbox.y0, bbox.y1),
                interpolation="bilinear",
                zorder=non_empty[0].get_zorder() + 0.05,
                in_layout=False,
            )
            overlay.set_data(sheen)
            overlay.set_clip_path(clip_path, ax.transData)
            ax.add_image(overlay)

    return ChartLayer(draw_on=draw_on)


def boxplot(data: pl.DataFrame, *, x: str, y: str, color: Color = Color.BLUE, **matplotlib_kwargs: Any) -> ChartLayer:
    """
    One box per category of `x`, summarizing the distribution of `y`.
    """

    def draw_on(ax: Axes) -> None:
        groups = data.partition_by(x, maintain_order=True, as_dict=True)

        result = ax.boxplot(
            [group[y] for group in groups.values()],
            tick_labels=[str(category) for (category,) in groups],
            patch_artist=True,
            boxprops={"facecolor": "none", "edgecolor": color.value, "linewidth": 1.2},
            whiskerprops={"color": color.value, "linewidth": 1.1},
            capprops={"color": color.value, "linewidth": 1.1},
            medianprops={"color": color.value, "linewidth": 1.9},
            flierprops={"markeredgecolor": color.value, "markeredgewidth": 1.0, "markersize": 4.5, "alpha": 0.75},
            **matplotlib_kwargs,
        )

        base = np.array(to_rgb(color.value))
        gradient = np.linspace(0.88 + 0.12 * base, 0.68 + 0.32 * base, 64)[:, None, :]

        for box in result["boxes"]:
            bbox = box.get_path().get_extents()
            box_fill = AxesImage(
                ax,
                extent=(bbox.x0, bbox.x1, bbox.y0, bbox.y1),
                interpolation="bilinear",
                zorder=box.get_zorder() - 0.1,
                in_layout=False,
            )
            box_fill.set_data(gradient)
            box_fill.set_clip_path(box)
            ax.add_image(box_fill)

    return ChartLayer(draw_on=draw_on)


def heatmap(
    values: np.ndarray,
    *,
    row_tick_labels: list[str] | None = None,
    column_tick_labels: list[str] | None = None,
    midpoint: float | None = None,
    hidden_cells: np.ndarray | None = None,
    colorbar_label: str | None = None,
    **matplotlib_kwargs: Any,
) -> ChartLayer:
    """
    A 2D array as colored cells. `midpoint` selects the diverging colormap.
    """

    def draw_on(ax: Axes) -> None:
        colormap, norm = (
            (Colormap.SEQUENTIAL, None) if midpoint is None else (Colormap.DIVERGING, CenteredNorm(vcenter=midpoint))
        )
        cmap = colormap.value.with_extremes(bad=Surface.MUTED.value)

        image = ax.imshow(
            np.ma.masked_array(values, mask=hidden_cells),
            cmap=cmap,
            norm=norm,
            aspect="auto",
            interpolation="nearest",
            **matplotlib_kwargs,
        )
        colorbar = ax.figure.colorbar(image, ax=ax, label=colorbar_label, pad=0.025, fraction=0.036)
        colorbar.outline.set_edgecolor(Surface.BORDER.value)
        colorbar.outline.set_linewidth(LineWidth.BORDER.value)
        colorbar.ax.tick_params(length=2.5, color=Surface.BORDER.value, labelcolor=Font.TICK_COLOR.value)

        if row_tick_labels is not None:
            ax.set_yticks(range(len(row_tick_labels)), row_tick_labels)

        if column_tick_labels is not None:
            ax.set_xticks(range(len(column_tick_labels)), column_tick_labels, rotation=90)

    return ChartLayer(draw_on=draw_on)
