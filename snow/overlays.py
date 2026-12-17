from typing import Any

import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgb
from matplotlib.image import AxesImage
from matplotlib.lines import STEP_LOOKUP_MAP
from matplotlib.path import Path as MplPath

from snow._theme import Alpha, Color, LineWidth
from snow.chart import ChartLayer, Objective


def _convert_x_to_floats(ax: Axes, data: pl.DataFrame, x: str) -> np.ndarray:
    ax.xaxis.update_units(data[x])
    return np.asarray(ax.convert_xunits(data[x]), dtype=float)


def trendline(
    data: pl.DataFrame,
    *,
    x: str,
    y: str,
    ci: float | None = 0.95,
    pi: float | None = None,
    color: Color = Color.BLUE,
    **matplotlib_kwargs: Any,
) -> ChartLayer:
    """
    The least-squares line through the points, with a CI band and an optional prediction interval.
    Fades the scatter points drawn before it.
    """

    def draw_on(ax: Axes) -> None:
        for collection in ax.collections:
            if isinstance(collection, PathCollection):
                collection.set_alpha(Alpha.POINT_UNDER_OVERLAY.value)

        xs, ys = _convert_x_to_floats(ax, data, x), data[y].to_numpy()
        slope, intercept = np.polyfit(xs, ys, 1)
        has_data = ax.has_data()
        x_low, x_high = ax.get_xlim() if has_data else (float(xs.min()), float(xs.max()))
        grid = np.linspace(x_low, x_high, 200)
        fitted = intercept + slope * grid

        ax.plot(
            grid,
            fitted,
            color=color.value,
            linewidth=LineWidth.TRENDLINE.value,
            zorder=3,
            scalex=not has_data,
            **matplotlib_kwargs,
        )

        if ci is not None or pi is not None:
            from scipy.stats import t

            n = len(xs)
            residual_std = np.sqrt(np.sum((ys - intercept - slope * xs) ** 2) / (n - 2))
            leverage = 1 / n + (grid - xs.mean()) ** 2 / np.sum((xs - xs.mean()) ** 2)

            for level, noise in ((ci, 0), (pi, 1)):
                if level is not None:
                    half_width = t.ppf((1 + level) / 2, n - 2) * residual_std * np.sqrt(noise + leverage)
                    band_alpha = Alpha.BAND.value if noise == 0 else Alpha.BAND.value * 0.55
                    ax.fill_between(
                        grid,
                        fitted - half_width,
                        fitted + half_width,
                        color=color.value,
                        alpha=band_alpha,
                        linewidth=0,
                        zorder=0.8 - 0.05 * noise,
                    )

        if has_data:
            ax.set_xlim(x_low, x_high)

    return ChartLayer(draw_on=draw_on)


def frontier(
    data: pl.DataFrame,
    *,
    x: str,
    y: str,
    x_objective: Objective = Objective.MINIMIZE,
    y_objective: Objective = Objective.MAXIMIZE,
    color: Color = Color.BLUE,
    **matplotlib_kwargs: Any,
) -> ChartLayer:
    """
    The staircase through the points that no other point beats on both x and y.
    Fades the scatter points drawn before it.
    """

    def draw_on(ax: Axes) -> None:
        for collection in ax.collections:
            if isinstance(collection, PathCollection):
                collection.set_alpha(Alpha.POINT_UNDER_OVERLAY.value)

        xs, ys = _convert_x_to_floats(ax, data, x), data[y].to_numpy()

        x_cost = xs if x_objective is Objective.MINIMIZE else -xs
        y_score = ys if y_objective is Objective.MAXIMIZE else -ys

        order = np.lexsort((-y_score, x_cost))
        best_before = np.concatenate(([-np.inf], np.maximum.accumulate(y_score[order])[:-1]))
        on_frontier = order[y_score[order] > best_before]
        fx, fy = xs[on_frontier], ys[on_frontier]

        has_data = ax.has_data()
        step_x, step_y = STEP_LOOKUP_MAP["steps-post"](fx, fy)
        if has_data and len(fx) >= 1:
            x_low, x_high = ax.get_xlim()
            left_x, right_x = (x_low, x_high) if x_objective is Objective.MINIMIZE else (x_high, x_low)
            step_x = np.concatenate(([left_x], step_x, [right_x]))
            step_y = np.concatenate(([fy[0]], step_y, [fy[-1]]))

        ax.plot(
            step_x,
            step_y,
            color=color.value,
            linewidth=LineWidth.FRONTIER.value,
            alpha=0.88,
            solid_joinstyle="miter",
            zorder=0.95,
            scalex=not has_data,
            scaley=not has_data,
            **matplotlib_kwargs,
        )

        if len(step_x) >= 2:
            y_low, y_high = ax.get_ylim()
            base_y = y_low if y_objective is Objective.MAXIMIZE else y_high
            peak_y = float(fy.max()) if y_objective is Objective.MAXIMIZE else float(fy.min())

            polygon = np.vstack(([step_x[0], base_y], np.column_stack((step_x, step_y)), [step_x[-1], base_y]))
            gradient = np.zeros((128, 1, 4))
            gradient[:, 0, :3] = to_rgb(color.value)
            ramp = np.linspace(1.0, 0.0, 128) ** 1.4
            gradient[:, 0, 3] = 0.13 * (ramp[::-1] if y_objective is Objective.MINIMIZE else ramp)

            extent = (min(step_x[0], step_x[-1]), max(step_x[0], step_x[-1]), min(base_y, peak_y), max(base_y, peak_y))
            wash = AxesImage(ax, extent=extent, interpolation="bilinear", zorder=0.6, in_layout=False)
            wash.set_data(gradient)
            wash.set_clip_path(MplPath(polygon), ax.transData)
            ax.add_image(wash)

    return ChartLayer(draw_on=draw_on)


def horizontal_line(y: float, *, color: Color = Color.GRAY, **matplotlib_kwargs: Any) -> ChartLayer:
    """
    A dotted line across the plot area at `y`.
    """

    def draw_on(ax: Axes) -> None:
        ax.axhline(
            y,
            color=color.value,
            linestyle=":",
            linewidth=LineWidth.GUIDE_LINE.value,
            alpha=Alpha.GUIDE_LINE.value,
            zorder=0.9,
            **matplotlib_kwargs,
        )

    return ChartLayer(draw_on=draw_on)


def vertical_line(x: float, *, color: Color = Color.GRAY, **matplotlib_kwargs: Any) -> ChartLayer:
    """
    A dotted line across the plot area at `x`.
    """

    def draw_on(ax: Axes) -> None:
        ax.axvline(
            x,
            color=color.value,
            linestyle=":",
            linewidth=LineWidth.GUIDE_LINE.value,
            alpha=Alpha.GUIDE_LINE.value,
            zorder=0.9,
            **matplotlib_kwargs,
        )

    return ChartLayer(draw_on=draw_on)
