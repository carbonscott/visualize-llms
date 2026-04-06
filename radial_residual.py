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
    from guppy_bridge import load_guppy_model, forward_with_intermediates, generate_with_embeddings

    return (
        forward_with_intermediates,
        generate_with_embeddings,
        load_guppy_model,
        mo,
        np,
    )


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
    layer_slider,
    mo,
    np,
    outputs_per_layer,
    residuals_per_layer,
    token_names,
    token_picker,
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


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Watch the Model Talk

    Each token gets its own polar chart — a 384-dim fingerprint. **Gray**
    charts are the prompt tokens (always visible). Advance the slider to
    generate tokens one at a time — each new **colored** chart is a word
    the model just produced.
    """)
    return


@app.cell
def _(generate_with_embeddings, model, text_input, tokenizer):
    _gen = generate_with_embeddings(model, tokenizer, text_input.value, max_tokens=32)
    gen_prompt_tokens = _gen["prompt_tokens"]
    gen_prompt_embeddings = _gen["prompt_embeddings"]
    gen_tokens = _gen["generated_tokens"]
    gen_embeddings = _gen["generated_embeddings"]
    return gen_embeddings, gen_prompt_embeddings, gen_prompt_tokens, gen_tokens


@app.cell
def _(gen_tokens, mo):
    gen_slider = mo.ui.slider(
        start=0, stop=len(gen_tokens), value=min(5, len(gen_tokens)), step=1,
        label="Generation step",
    )
    cols_slider = mo.ui.slider(
        start=3, stop=16, value=5, step=1,
        label="Charts per row",
    )
    mo.hstack([gen_slider, cols_slider], justify="start", gap=1)
    return cols_slider, gen_slider


@app.cell
def _(gen_prompt_tokens, gen_slider, gen_tokens, mo):
    import plotly.colors as _pc2

    _PALETTE = _pc2.qualitative.Dark24
    _parts = []
    for _tok in gen_prompt_tokens:
        _parts.append(
            f'<span style="color:#999;margin-right:2px">{_tok}</span>'
        )
    for _k in range(gen_slider.value):
        _base = _PALETTE[_k % len(_PALETTE)]
        _parts.append(
            f'<span style="color:{_base};font-weight:bold;margin-right:2px">'
            f'{gen_tokens[_k]}</span>'
        )
    mo.Html(
        '<div style="font-family:monospace;font-size:14px;padding:8px;'
        'background:#f8f8f8;border-radius:6px;line-height:1.8">'
        + "".join(_parts) + "</div>"
    )
    return


@app.cell
def _(
    cols_slider,
    gen_embeddings,
    gen_prompt_embeddings,
    gen_prompt_tokens,
    gen_slider,
    gen_tokens,
    mo,
    np,
):
    import math as _math
    import plotly.graph_objects as _go
    import plotly.colors as _pc
    from plotly.subplots import make_subplots as _make_subplots

    _PALETTE = _pc.qualitative.Dark24
    _COLS = cols_slider.value
    _n_show = gen_slider.value
    _n_prompt = len(gen_prompt_tokens)
    _n_total = _n_prompt + len(gen_tokens)
    _n_rows = _math.ceil(_n_total / _COLS) if _n_total > 0 else 1

    _d = gen_prompt_embeddings.shape[1]
    _theta = [f"d{i}" for i in range(_d)]

    # Build subplot titles: prompt tokens + generated tokens shown so far
    _titles = list(gen_prompt_tokens) + list(gen_tokens[:_n_show]) + [""] * (len(gen_tokens) - _n_show)
    # Pad to fill the grid
    _titles += [""] * (_n_rows * _COLS - len(_titles))

    _specs = [[{"type": "polar"} for _ in range(_COLS)] for _ in range(_n_rows)]

    _fig = _make_subplots(
        rows=_n_rows, cols=_COLS,
        specs=_specs,
        subplot_titles=_titles,
    )

    # Compute shared radial range across all visible tokens
    _all_embs = list(gen_prompt_embeddings)
    if _n_show > 0:
        _all_embs.extend(gen_embeddings[:_n_show])
    _r_max = max(np.abs(e).max() for e in _all_embs) * 1.05

    # Prompt tokens — gray mini polar charts
    for _i in range(_n_prompt):
        _row = _i // _COLS + 1
        _col = _i % _COLS + 1
        _emb = gen_prompt_embeddings[_i]
        _vals = np.abs(_emb).tolist()
        _raw = _emb.tolist()
        _tok = gen_prompt_tokens[_i]
        _fig.add_trace(
            _go.Scatterpolar(
                r=_vals + [_vals[0]],
                theta=_theta + [_theta[0]],
                name=_tok,
                showlegend=False,
                line=dict(width=1, color="rgba(150,150,150,0.5)"),
                fill="toself",
                fillcolor="rgba(150,150,150,0.08)",
                hovertemplate=(
                    f"<b>{_tok}</b> (prompt [{_i}])<br>"
                    "%{theta}: %{r:.3f}<extra></extra>"
                ),
            ),
            row=_row, col=_col,
        )

    # Generated tokens — colored mini polar charts
    for _k in range(_n_show):
        _idx = _n_prompt + _k
        _row = _idx // _COLS + 1
        _col = _idx % _COLS + 1
        _emb = gen_embeddings[_k]
        _vals = np.abs(_emb).tolist()
        _raw = _emb.tolist()
        _tok = gen_tokens[_k]
        _base = _PALETTE[_k % len(_PALETTE)]
        _fig.add_trace(
            _go.Scatterpolar(
                r=_vals + [_vals[0]],
                theta=_theta + [_theta[0]],
                name=_tok,
                showlegend=False,
                line=dict(width=1.3, color=_base),
                fill="toself",
                fillcolor=_base.replace("rgb(", "rgba(").replace(")", ",0.15)")
                    if _base.startswith("rgb(")
                    else _base,
                hovertemplate=(
                    f"<b>{_tok}</b> (generated [{_idx}])<br>"
                    "%{theta}: %{r:.3f}<extra></extra>"
                ),
            ),
            row=_row, col=_col,
        )

    # Apply shared polar axis settings to all subplots
    _polar_kw = dict(
        radialaxis=dict(visible=False, range=[0, _r_max]),
        angularaxis=dict(showticklabels=False),
    )
    _layout_updates = {"polar": _polar_kw}
    for _s in range(2, _n_total + 1):
        _layout_updates[f"polar{_s}"] = _polar_kw

    _fig.update_layout(
        **_layout_updates,
        height=220 * _n_rows,
        margin=dict(t=40, b=20, l=20, r=20),
        showlegend=False,
    )

    mo.ui.plotly(_fig)
    return


if __name__ == "__main__":
    app.run()
