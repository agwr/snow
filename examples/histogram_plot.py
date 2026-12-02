from pathlib import Path

import numpy as np
import polars as pl

import snow

# Synthesize score distributions for a control and treatment evaluation run
rng = np.random.default_rng(42)
scores = pl.DataFrame(
    {
        "score": np.concatenate((rng.normal(0.0, 1.0, 400), rng.normal(1.8, 0.8, 400))),
        "group": ["Control"] * 400 + ["Treatment"] * 400,
    }
)

# Plot overlapping histograms on shared bins
counts = snow.histogram(scores, x="score", bins=30, color=snow.ColorBy("group"))

# Build the chart with a single panel
panel = snow.Panel(layers=(counts,), y_axis=snow.Axis(label="Count"))
chart = snow.Chart(panels=(panel,), title="Score Distribution Comparison", x_axis=snow.Axis(label="Score"))

print(snow.save(chart, Path(__file__).with_suffix(".png")))
