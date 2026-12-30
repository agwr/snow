from datetime import date
from pathlib import Path
from urllib.request import urlopen

import polars as pl

import snow

# Color the major labs, and group the rest as "Other"
lab_colors = {
    "Anthropic": snow.Color.BLUE,
    "Google DeepMind": snow.Color.ORANGE,
    "OpenAI": snow.Color.GREEN,
    "xAI": snow.Color.RED,
    "Meta AI": snow.Color.PURPLE,
    "Other": snow.Color.GRAY,
}

# Fetch ECI scores from Epoch AI
history = pl.read_csv(urlopen("https://epoch.ai/data/eci_scores.csv").read(), try_parse_dates=True).select(
    model_name=pl.col("Model").replace("Gemini 2.5 Pro (Mar 2025)", "Gemini 2.5 Pro"),
    release_date="date",
    eci="eci",
    lab=pl.when(pl.col("Organization").is_in(list(lab_colors))).then("Organization").otherwise(pl.lit("Other")),
)

# Label only the models that set a new all-time ECI record when released
previous_best = pl.col("eci").cum_max().shift(1, fill_value=float("-inf"))
history = history.with_columns(
    frontier_label=pl.when(pl.col("eci") > previous_best)
    .then("model_name")
    .over(order_by=["release_date", -pl.col("eci")])
)

# Show models released since 2025 with "Other" last, and start the frontier from the record holder before then
start = date(2025, 1, 1)
scores = history.filter(pl.col("release_date") >= start).sort(pl.col("lab") == "Other", maintain_order=True)
records = history.filter(
    pl.col("frontier_label").is_not_null(), pl.col("eci") >= pl.col("eci").filter(pl.col("release_date") < start).max()
)

# Plot the scores, and the record frontier on top
points = snow.scatter(
    scores,
    x="release_date",
    y="eci",
    point_labels="frontier_label",
    color=snow.ColorBy("lab", colors=lab_colors),
)
frontier = snow.frontier(records, x="release_date", y="eci")

# Build the chart with a single panel
panel = snow.Panel(layers=(points, frontier), y_axis=snow.Axis(label="ECI"))
chart = snow.Chart(panels=(panel,), title="Epoch Capabilities Index Over Time", x_axis=snow.Axis(label="Release Date"))

print(snow.save(chart, Path(__file__).with_suffix(".png")))
