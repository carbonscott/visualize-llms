# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy==2.2.4",
#     "plotly",
#     "torch",
#     "tokenizers",
#     "huggingface_hub",
# ]
# ///

import marimo

__generated_with = "0.22.4"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    from guppy_bridge import load_guppy_model, forward_with_intermediates

    return forward_with_intermediates, load_guppy_model, mo, np


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Radial Side-by-Side: GuppyLM Representations

    Visualizing **GuppyLM** (8.7M-param transformer) internals. A transformer
    block computes `output = input + block(input)`. The left chart shows the
    **full representation** after each layer. The right chart shows **only the
    residual** — the nudge that layer applied. Step through layers to watch the
    representation evolve while seeing each layer's unique contribution.
    """)
    return


@app.cell
def _(load_guppy_model):
    model, tokenizer = load_guppy_model()
    return model, tokenizer


@app.cell
def _(mo):
    text_input = mo.ui.text_area(
        value="The quick brown fox jumps over the lazy dog",
        label="Enter text to visualize",
        full_width=True,
    )
    text_input
    return (text_input,)


@app.cell
def _(forward_with_intermediates, model, text_input, tokenizer):
    _result = forward_with_intermediates(model, tokenizer, text_input.value)
    token_names = _result["token_names"]
    outputs_per_layer = _result["outputs_per_layer"]
    residuals_per_layer = _result["residuals_per_layer"]
    return outputs_per_layer, residuals_per_layer, token_names


@app.cell
def _(mo, token_names):
    # Token picker — persists across layer slider changes
    _options = {name: i for i, name in enumerate(token_names)}
    # Default: pick first 6
    _default = list(_options.keys())[:6]
    token_picker = mo.ui.multiselect(
        options=_options, value=_default, label="Select tokens"
    )
    token_picker
    return (token_picker,)


@app.cell
def _(mo):
    layer_slider = mo.ui.slider(
        start=0, stop=5, value=0, step=1,
        label="Inspect layer",
    )
    layer_slider
    return (layer_slider,)


@app.cell
def _(
    layer_slider, mo, np,
    outputs_per_layer, residuals_per_layer, token_names, token_picker,
):
    import plotly.graph_objects as _go
    import plotly.colors as _pc
    from plotly.subplots import make_subplots as _make_subplots

    _PALETTE = _pc.qualitative.Dark24
    _LINE_ALPHA = 0.7
    _FILL_ALPHA = 0.15

    _indices = list(token_picker.value)
    _n_show = len(_indices)

    _n_dims = outputs_per_layer[0].shape[1]
    _theta = [f"d{i}" for i in range(_n_dims)]

    _layer_k = layer_slider.value
    _full = outputs_per_layer[_layer_k + 1]
    _resid = residuals_per_layer[_layer_k]

    # Absolute values — no normalization, shared radial range
    _full_abs = np.abs(_full[_indices]) if _indices else np.abs(_full[:1])
    _resid_abs = np.abs(_resid[_indices]) if _indices else np.abs(_resid[:1])
    _r_max = max(_full_abs.max(), _resid_abs.max()) * 1.05

    def _rgba(hex_or_rgb, alpha):
        """Convert a palette color string to rgba with given alpha."""
        c = hex_or_rgb
        if c.startswith("#"):
            r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
            return f"rgba({r},{g},{b},{alpha})"
        if c.startswith("rgb("):
            return c.replace("rgb(", "rgba(").replace(")", f",{alpha})")
        return c

    _fig = _make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "polar"}, {"type": "polar"}]],
        subplot_titles=[
            f"Layer {_layer_k} output (input + residual)",
            f"Layer {_layer_k} residual (the nudge)",
        ],
    )

    for _k in range(_n_show):
        _idx = _indices[_k]
        _name = token_names[_idx]
        _base_color = _PALETTE[_k % len(_PALETTE)]
        _line_color = _rgba(_base_color, _LINE_ALPHA)
        _fill_color = _rgba(_base_color, _FILL_ALPHA)

        # Left: full representation (absolute values)
        _vals_full = _full_abs[_k].tolist()
        _raw_full = _full[_idx].tolist()
        _fig.add_trace(
            _go.Scatterpolar(
                r=_vals_full + [_vals_full[0]],
                theta=_theta + [_theta[0]],
                name=_name,
                legendgroup=_name,
                line=dict(width=1.3, color=_line_color),
                fill="toself",
                fillcolor=_fill_color,
                customdata=[[f"{_raw_full[i]:.3f}"] for i in range(_n_dims)] + [[f"{_raw_full[0]:.3f}"]],
                hovertemplate="%{theta}<br>value: %{customdata[0]}<br>|value|: %{r:.3f}<extra>%{fullData.name}</extra>",
            ),
            row=1, col=1,
        )

        # Right: residual (absolute values, same legend group)
        _vals_res = _resid_abs[_k].tolist()
        _raw_res = _resid[_idx].tolist()
        _fig.add_trace(
            _go.Scatterpolar(
                r=_vals_res + [_vals_res[0]],
                theta=_theta + [_theta[0]],
                name=_name,
                legendgroup=_name,
                showlegend=False,
                line=dict(width=1.3, color=_line_color),
                fill="toself",
                fillcolor=_fill_color,
                customdata=[[f"{_raw_res[i]:.3f}"] for i in range(_n_dims)] + [[f"{_raw_res[0]:.3f}"]],
                hovertemplate="%{theta}<br>value: %{customdata[0]}<br>|value|: %{r:.3f}<extra>%{fullData.name}</extra>",
            ),
            row=1, col=2,
        )

    _polar_axis = dict(
        radialaxis=dict(visible=False, range=[0, _r_max]),
        angularaxis=dict(
            tickmode="array",
            tickvals=[f"d{i}" for i in range(0, _n_dims, 32)],
            ticktext=[str(i) for i in range(0, _n_dims, 32)],
            tickfont=dict(size=9),
        ),
    )
    _fig.update_layout(
        polar=_polar_axis,
        polar2=_polar_axis,
        legend=dict(
            font=dict(size=9),
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        height=600,
        margin=dict(t=60, b=20, l=30, r=30),
    )

    mo.ui.plotly(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **What to look for**: The left shape (full representation) evolves
    subtly across layers — early and late layers produce similar silhouettes
    because the residual is small relative to the accumulated representation.
    The right shape (residual only) reveals each layer's unique fingerprint:
    which dimensions it chose to push and by how much. Compare across layers
    to see how the transformer distributes its work.
    """)
    return


if __name__ == "__main__":
    app.run()
