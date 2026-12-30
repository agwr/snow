from collections.abc import Iterator, Mapping
from enum import Enum
from types import MappingProxyType
from typing import Any, Final

import polars as pl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap


class Color(Enum):
    BLUE = "#2574E8"
    ORANGE = "#DF8438"
    GREEN = "#279B82"
    RED = "#D64550"
    PURPLE = "#6E63C4"
    BROWN = "#7D7470"
    PINK = "#C75B90"
    GRAY = "#566373"
    YELLOW = "#C4A53B"
    CYAN = "#2AA6C8"

    def groups(self, data: pl.DataFrame) -> Iterator[tuple[pl.DataFrame, dict[str, Any]]]:
        yield data, {"color": self.value}


class Surface(Enum):
    CHROME_TOP = "#F3F5F8"
    CHROME_BOTTOM = "#E4E8EF"
    PANEL_TOP = "#FFFFFF"
    PANEL_BOTTOM = "#F2F5FA"
    LEGEND = "#FAFBFD"
    MUTED = "#E6EAF0"
    GRID = "#E3E7EE"
    BORDER = "#BFC6D1"
    ERROR_BAR = "#8C96A6"
    CORNER_RADIUS_INCHES = 0.065


class Font(Enum):
    FAMILY = "Palatino"
    COLOR = "#1E2229"
    LABEL_COLOR = "#3A414C"
    TICK_COLOR = "#5A6270"
    CAPTION_COLOR = "#6B7380"
    TICK_SIZE = 8.8
    CAPTION_SIZE = 8.5
    POINT_LABEL_SIZE = 9.0


class LineWidth(Enum):
    LINE = 1.5
    TRENDLINE = 1.3
    FRONTIER = 1.2
    ERROR_BAR = 0.65
    GUIDE_LINE = 0.8
    LEADER_LINE = 0.6
    MARKER_EDGE = 0.75
    BORDER = 0.8


class Alpha(Enum):
    POINT = 0.92
    POINT_UNDER_OVERLAY = 0.88
    ERROR_BAR = 0.55
    BAND = 0.08
    HISTOGRAM = 0.72
    GUIDE_LINE = 0.6
    LEADER_LINE = 0.7


class Colormap(Enum):
    SEQUENTIAL = LinearSegmentedColormap.from_list("snow_sequential", ("#F6F8FB", "#C2D6ED", "#4984D6", "#163669"))
    DIVERGING = LinearSegmentedColormap.from_list(
        "snow_diverging", ("#1C529C", "#7BAEE0", "#F6F8FB", "#D999A1", "#A83646")
    )


MATPLOTLIB_SETTINGS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "figure.facecolor": Surface.CHROME_BOTTOM.value,
        "figure.dpi": 150,
        "figure.constrained_layout.h_pad": 0.14,
        "figure.constrained_layout.w_pad": 0.14,
        "axes.facecolor": Surface.PANEL_TOP.value,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.xmargin": 0.04,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.prop_cycle": cycler(color=[color.value for color in Color]),
        "axes.titlesize": 13.5,
        "axes.titlepad": 12,
        "axes.labelsize": 10,
        "axes.labelpad": 8,
        "axes.labelcolor": Font.LABEL_COLOR.value,
        "axes.formatter.use_mathtext": False,
        "lines.markersize": 5.8,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "grid.color": Surface.GRID.value,
        "grid.linewidth": 0.65,
        "text.color": Font.COLOR.value,
        "xtick.color": Surface.BORDER.value,
        "ytick.color": Surface.BORDER.value,
        "xtick.labelcolor": Font.TICK_COLOR.value,
        "ytick.labelcolor": Font.TICK_COLOR.value,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": LineWidth.BORDER.value,
        "ytick.major.width": LineWidth.BORDER.value,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "xtick.labelsize": Font.TICK_SIZE.value,
        "ytick.labelsize": Font.TICK_SIZE.value,
        "font.family": Font.FAMILY.value,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": Surface.LEGEND.value,
        "legend.edgecolor": Surface.BORDER.value,
        "legend.framealpha": 0.88,
        "legend.fancybox": True,
        "legend.borderpad": 0.55,
        "legend.borderaxespad": 1.15,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.38,
        "path.simplify": False,
        "savefig.dpi": 350,
        "savefig.facecolor": Surface.CHROME_BOTTOM.value,
    }
)
