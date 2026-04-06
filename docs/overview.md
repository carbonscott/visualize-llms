# visualize-llms

Interactive marimo notebooks for visualizing token embeddings and transformer internals.

## Notebooks

### `embedding_strips.py` — Full Exploration Notebook

A comprehensive notebook with multiple visualization approaches for 384-dimensional token embeddings.

**Sections:**

1. **Color Strip Heatmap** — Each token is a horizontal row, each of the 384 dimensions is a column, color encodes the value. Controls for colormap, token count, and sorting (by mean, norm, or first principal component).

2. **Parallel Coordinates** (wigglystuff) — Subsampled dimensions shown as interactive parallel axes. Brush to filter tokens, drag axes to reorder. Supports "evenly spaced" or "highest variance" dimension selection.

3. **Single Transformer Block** — Simulates one attention + FFN block using einops. Visualizes the residual (the nudge) as a diverging heatmap, parallel coordinates, and a magnitude ratio bar chart.

4. **Multi-Layer Residual Evolution** — Stacks N transformer blocks (slider: 2-8) and tracks how the residual changes across depth. Tabbed heatmaps per layer, a line chart of residual norms over layers, and parallel coordinates of per-layer norms.

5. **Radial Embedding Strings** (plotly) — All 384 dimensions arranged around a circle. Each token becomes a closed loop. Interactive: hover for values, click legend to toggle, zoom/pan.

**Run:**
```
uvx marimo edit embedding_strips.py --no-token --headless
```

### `radial_residual.py` — Side-by-Side Residual Focus

A focused notebook showing the transformer residual story through radial visualizations.

**Two interactive polar charts side by side:**
- **Left:** Full representation after layer k (`input + residual`)
- **Right:** Just the residual at layer k (the nudge)

**Key design decisions:**
- Radial distance = absolute value of each dimension (no normalization). Both charts share the same radial range, so the residual is visibly smaller than the full representation.
- Residual scaled by `0.1` in the simulation to mimic trained transformer behavior (small corrections, not rewrites).
- Token selection via `mo.ui.multiselect` persists across layer slider changes.
- Single shared legend with `legendgroup` — toggling a token affects both charts.
- Per-token distinct colors (plotly Dark24 palette) with translucent fills (0.15 alpha) and semi-transparent lines (0.7 alpha).

**Run:**
```
uvx marimo edit radial_residual.py --no-token --headless
```

## Dependencies

All managed via inline PEP 723 script metadata (`# /// script` blocks). No venv setup needed — `uvx` handles everything.

| Package | Purpose |
|---------|---------|
| marimo | Reactive notebook runtime |
| numpy | Numerical computation |
| matplotlib | Static heatmaps and charts |
| einops | Readable tensor operations for transformer simulation |
| plotly | Interactive radial/polar charts |
| polars | DataFrame for wigglystuff widgets |
| wigglystuff | ParallelCoordinates (HiPlot-powered) |

## Architecture Notes

### Transformer Simulation

The transformer block is implemented with einops for readability:

```python
Q = einsum(x, W_q, "tokens dim, dim head -> tokens head")
K = einsum(x, W_k, "tokens dim, dim head -> tokens head")
V = einsum(x, W_v, "tokens dim, dim head -> tokens head")
# ... softmax, project, FFN
res = (attn_proj + ffn_out) * 0.1  # trained-scale residual
output = input + res
```

Weights are Xavier-initialized random (not trained). The `* 0.1` scaling makes residuals realistically small (~5-15% of input norm).

### Embedding Data

Currently uses synthetic clustered data (4 Gaussian clusters in 384-dim space). To plug in real embeddings, replace the data cell in either notebook — everything downstream reacts automatically via marimo's cell dependency graph.

### marimo Gotchas Encountered

- **Unique variable names across cells:** Imports used in multiple cells must be `_`-prefixed (e.g., `import polars as _pl`) to avoid marimo's duplicate-definition error.
- **No branched output:** `if/else` blocks can't have the last expression as output. Assign the figure outside the branch and display it at the end.
- **`uvx` for CLI tools:** Use `uvx marimo edit ...` (not `uv run marimo ...`), since `uv run` runs the script directly rather than invoking the marimo CLI.
