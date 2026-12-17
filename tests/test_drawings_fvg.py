"""
test_drawings_fvg.py

Visual mock tests for FVG drawing in trade_drawings.py.
Uses a real BTC 1-min segment (random slice from data/btc_1m.parquet).
Mirrors the exact webviewer_v2.py call path.

Run: pytest tests/test_drawings_fvg.py -s
HTML output: tests/drawings/fvg_bull.html, fvg_bear.html
"""
from __future__ import annotations

import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import pytest

pytestmark = pytest.mark.drawing

from src.view.trade_drawings import batch_extract_contexts, draw_trade_context
from tests.fixtures_drawings import add_fvg_columns, load_btc_segment

_FONT    = "'JetBrains Mono', monospace"
_C_GREEN = "rgba(166,227,161,0.9)"
_C_RED   = "rgba(243,139,168,0.9)"
_OUT_DIR = Path(__file__).parent / "drawings"

PADDING = 60
SEED    = 13  # seed 13 contains both bull and bear FVGs in the window
N_BARS  = 400


# ── Entry-point finder ─────────────────────────────────────────────────────────

def _find_entry_with_active_fvg(df: pl.DataFrame, direction: str) -> int | None:
    """
    Returns the first bar index (>= PADDING, <= height-PADDING-1) where the
    given FVG direction is active. Needs enough room for a trade window.
    """
    top_col = f"active_{direction}_fvg_top"
    bot_col = f"active_{direction}_fvg_bottom"
    if top_col not in df.columns:
        return None
    top_arr = df[top_col].to_numpy()
    bot_arr = df[bot_col].to_numpy()
    n = df.height
    for i in range(PADDING, n - PADDING):
        if not np.isnan(top_arr[i]) and not np.isnan(bot_arr[i]):
            return i
    return None


# ── Shared chart helpers ───────────────────────────────────────────────────────

def _make_candle_fig(win: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure(go.Candlestick(
        x=win["t"], open=win["o"], high=win["h"],
        low=win["l"], close=win["c"],
        name="Price 1m", showlegend=False,
        increasing_line_color=_C_GREEN,
        decreasing_line_color=_C_RED,
    ))
    fig.update_layout(
        paper_bgcolor="#080b0d", plot_bgcolor="#080b0d",
        font=dict(color="#cdd6f4", family=_FONT, size=11),
        title=dict(text=title, font=dict(color="#cba6f7", size=13)),
        xaxis=dict(gridcolor="#1e1e2e", zeroline=False,
                   rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="#1e1e2e", zeroline=False, side="right"),
        margin=dict(t=50, b=40, l=10, r=120),
        showlegend=False,
    )
    return fig


def _add_entry_marker(
    fig: go.Figure,
    t_entry: pd.Timestamp,
    ep: float,
    sl_p: float,
    tp_p: float,
) -> None:
    """Entry / SL / TP lines without an exit — used when exit is the window end."""
    lw = 1.2
    fig.add_shape(type="line",
                  x0=t_entry, x1=t_entry, y0=sl_p, y1=tp_p,
                  line=dict(color="rgba(200,200,200,0.4)", width=lw, dash="dot"))
    fig.add_annotation(x=t_entry, y=tp_p, xanchor="left", yanchor="bottom",
                       text=f"  TP {tp_p:.1f}", showarrow=False,
                       font=dict(color="#3dd68c", size=9, family=_FONT),
                       bgcolor="#080b0d")
    fig.add_annotation(x=t_entry, y=sl_p, xanchor="left", yanchor="top",
                       text=f"  SL {sl_p:.1f}", showarrow=False,
                       font=dict(color="#e05c5c", size=9, family=_FONT),
                       bgcolor="#080b0d")
    fig.add_trace(go.Scatter(
        x=[t_entry], y=[ep],
        mode="markers",
        marker=dict(symbol="triangle-right", color="#cba6f7", size=10,
                    line=dict(width=1, color="#111")),
        showlegend=False,
        hovertemplate=f"Entry {ep:.2f}<extra></extra>",
    ))


def _run_scenario(
    final_df: pl.DataFrame,
    entry_idx: int,
    title: str,
    out_name: str,
) -> tuple[dict, go.Figure, int, int]:
    """
    Webviewer-Call-Path:
        batch_extract_contexts → slice window → candlestick → draw_trade_context

    Returns (context, fig, n_shapes_before, n_annotations_before).
    """
    raw_t    = final_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    contexts = batch_extract_contexts(final_df, [entry_idx])
    context  = contexts[0]

    i0     = max(0, entry_idx - PADDING)
    i1     = min(final_df.height - 1, entry_idx + PADDING)
    win_pl = final_df.slice(i0, i1 - i0 + 1)
    win    = (
        win_pl
        .select(["t", "o", "h", "l", "c"])
        .with_columns(pl.col("t").cast(pl.Datetime("us")))
        .to_pandas()
    )

    t_entry = pd.Timestamp(int(raw_t[entry_idx]), unit="us")
    t_win_e = pd.Timestamp(int(raw_t[i1]),         unit="us")
    ep      = float(final_df["c"][entry_idx])
    atr     = float((final_df["h"] - final_df["l"]).mean())
    sl_p    = ep - 1.5 * atr
    tp_p    = ep + 2.5 * atr

    fig = _make_candle_fig(win, title)
    _add_entry_marker(fig, t_entry, ep, sl_p, tp_p)

    n_shapes_before = len(fig.layout.shapes)
    n_ann_before    = len(fig.layout.annotations)

    draw_trade_context(fig, context, win_pl, t_win_e)

    _OUT_DIR.mkdir(exist_ok=True)
    out = _OUT_DIR / out_name
    fig.write_html(str(out))
    print(f"\n→ {out}")
    webbrowser.open(out.as_uri())

    print(f"Entry bar: {entry_idx}  t={t_entry}")
    print(f"Context keys: {list(context.keys())}")
    print(f"Shapes  before/after: {n_shapes_before} / {len(fig.layout.shapes)}")
    print(f"Annotations before/after: {n_ann_before} / {len(fig.layout.annotations)}")

    return context, fig, n_shapes_before, n_ann_before


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_fvg_bull():
    """
    Bull FVG active at entry bar.
    Asserts: fvg_bull in context, rect drawn at correct y-range, no FVG label.
    """
    df = add_fvg_columns(load_btc_segment(n=N_BARS, seed=SEED))

    entry_idx = _find_entry_with_active_fvg(df, "bull")
    assert entry_idx is not None, \
        f"No active bull FVG found in BTC segment (seed={SEED}). Try a different seed."

    fvg_top = float(df["active_bull_fvg_top"][entry_idx])
    fvg_bot = float(df["active_bull_fvg_bottom"][entry_idx])

    ctx, fig, sh_before, ann_before = _run_scenario(
        final_df  = df,
        entry_idx = entry_idx,
        title     = f"Bull FVG Drawing  ·  BTC 1m  ·  seed={SEED}  [mock]",
        out_name  = "fvg_bull.html",
    )

    # Context has FVG values
    assert "fvg_bull" in ctx, f"fvg_bull missing. Keys: {list(ctx.keys())}"
    assert abs(float(ctx["fvg_bull"]["v"]["top"])    - fvg_top) < 0.01
    assert abs(float(ctx["fvg_bull"]["v"]["bottom"]) - fvg_bot) < 0.01

    # FVG rect present in added shapes
    added_shapes = list(fig.layout.shapes)[sh_before:]
    fvg_rects = [
        s for s in added_shapes
        if abs((s.y0 or 0) - fvg_bot) < 0.5
        and abs((s.y1 or 0) - fvg_top) < 0.5
    ]
    assert len(fvg_rects) == 1, \
        f"Expected 1 FVG rect (y0≈{fvg_bot:.1f}, y1≈{fvg_top:.1f}), got {len(fvg_rects)}"

    # No "FVG" label annotation
    added_anns = list(fig.layout.annotations)[ann_before:]
    fvg_labels = [a for a in added_anns if "FVG" in (a.text or "")]
    assert len(fvg_labels) == 0, \
        f"FVG drawing added unexpected label(s): {[a.text for a in fvg_labels]}"


def test_fvg_bear():
    """
    Bear FVG active at entry bar.
    Asserts: fvg_bear in context, rect drawn at correct y-range, no FVG label.
    """
    df = add_fvg_columns(load_btc_segment(n=N_BARS, seed=SEED))

    entry_idx = _find_entry_with_active_fvg(df, "bear")
    assert entry_idx is not None, \
        f"No active bear FVG found in BTC segment (seed={SEED}). Try a different seed."

    fvg_top = float(df["active_bear_fvg_top"][entry_idx])
    fvg_bot = float(df["active_bear_fvg_bottom"][entry_idx])

    ctx, fig, sh_before, ann_before = _run_scenario(
        final_df  = df,
        entry_idx = entry_idx,
        title     = f"Bear FVG Drawing  ·  BTC 1m  ·  seed={SEED}  [mock]",
        out_name  = "fvg_bear.html",
    )

    # Context has FVG values
    assert "fvg_bear" in ctx, f"fvg_bear missing. Keys: {list(ctx.keys())}"
    assert abs(float(ctx["fvg_bear"]["v"]["top"])    - fvg_top) < 0.01
    assert abs(float(ctx["fvg_bear"]["v"]["bottom"]) - fvg_bot) < 0.01

    # FVG rect present
    added_shapes = list(fig.layout.shapes)[sh_before:]
    fvg_rects = [
        s for s in added_shapes
        if abs((s.y0 or 0) - fvg_bot) < 0.5
        and abs((s.y1 or 0) - fvg_top) < 0.5
    ]
    assert len(fvg_rects) == 1, \
        f"Expected 1 FVG rect (y0≈{fvg_bot:.1f}, y1≈{fvg_top:.1f}), got {len(fvg_rects)}"

    # No "FVG" label annotation
    added_anns = list(fig.layout.annotations)[ann_before:]
    fvg_labels = [a for a in added_anns if "FVG" in (a.text or "")]
    assert len(fvg_labels) == 0, \
        f"FVG drawing added unexpected label(s): {[a.text for a in fvg_labels]}"
