# Snow

Snow is an opinionated, functional data visualization library for machine learning experiments and evaluation. Snow does not provide first-class options to alter themes, layouts, fonts, or rendering. Snow is built on top of matplotlib.

## Examples

A heatmap, from [`examples/heatmap_plot.py`](examples/heatmap_plot.py):

```python
cells = snow.heatmap(logits, row_tick_labels=tokens, column_tick_labels=tokens, midpoint=0, hidden_cells=causal_mask, colorbar_label="Logit")

panel = snow.Panel(layers=(cells,), y_axis=snow.Axis(label="Query token"))
chart = snow.Chart(panels=(panel,), layout=snow.Layout.HEATMAP, title="Attention Logits, Layer 12 Head 7", x_axis=snow.Axis(label="Key token"))

snow.save(chart, "heatmap_plot.png")
```

![Attention logits heatmap](examples/heatmap_plot.png)

A histogram, from [`examples/histogram_plot.py`](examples/histogram_plot.py):

```python
counts = snow.histogram(scores, x="score", bins=30, color=snow.ColorBy("group"))

panel = snow.Panel(layers=(counts,), y_axis=snow.Axis(label="Count"))
chart = snow.Chart(panels=(panel,), title="Score Distribution Comparison", x_axis=snow.Axis(label="Score"))

snow.save(chart, "histogram_plot.png")
```

![Score distribution comparison](examples/histogram_plot.png)

A scatter plot with a frontier, from [`examples/frontier_scatter_plot.py`](examples/frontier_scatter_plot.py):

```python
points = snow.scatter(scores, x="release_date", y="eci", y_low="eci_low", y_high="eci_high", color=snow.ColorBy("lab", colors=lab_colors))
frontier = snow.frontier(scores, x="release_date", y="eci")

panel = snow.Panel(layers=(points, frontier), y_axis=snow.Axis(label="ECI"))
chart = snow.Chart(panels=(panel,), title="Epoch Capabilities Index Over Time", x_axis=snow.Axis(label="Release Date"))

snow.save(chart, "frontier_scatter_plot.png")
```

![Epoch Capabilities Index over time](examples/frontier_scatter_plot.png)

## Skill

We provide an [agent skill](.agents/skills/plot/SKILL.md) for plotting with snow.
