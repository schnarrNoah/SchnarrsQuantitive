"""
test_drawings_htf.py

Visual mock test for HTF level drawing in trade_drawings.py.
Verifies:
  - HTF high/low lines start at the exact 1-min pivot candle (_ts precision)
  - compute_window() extends the left boundary so the pivot candle is visible
  - Tick marker is drawn at the pivot candle (origin marker "über die candle")

Run: pytest tests/test_drawings_htf.py -s
HTML output: tests/drawings/htf.html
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

from src.view.trade_drawings import (
    batch_extract_contexts,
    compute_window,
    draw_trade_context,
)
from tests.fixtures_drawings import add_htf_columns, load_btc_segment

_FONT    = "'JetBrains Mono', monospace"
_C_GREEN = "rgba(166,227,161,0.9)"
_C_RED   = "rgba(243,139,168,0.9)"
_OUT_DIR = Path(__file__).parent / "drawings"

SEED    = 1
N_BARS  = 300
PADDING = 60


def _find_htf_entry(df: pl.DataFrame) -> int | None:
    """First bar >= PADDING where htf_1h_high is non-null."""
    if "htf_1h_high" not in df.columns:
        return None
    arr = df["htf_1h_high"].to_numpy()
    for i in range(PADDING, df.height - PADDING):
        if not np.isnan(arr[i]):
            return i
    return None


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
        margin=dict(t=50, b=40, l=10, r=140),
        showlegend=False,
    )
    return fig


def test_htf_drawing():
    """
    HTF 1h high/low lines with exact pivot-candle tick markers.
    Asserts:
      - htf:htf_1h_high and htf:htf_1h_low in context
      - _ts timestamps present → compute_window extends left boundary
      - At least 2 shapes (HTF high + HTF low lines)
      - At least 2 new traces (tick markers at pivot candles)
      - Pivot candles are within the (possibly extended) window
    """
    df = add_htf_columns(load_btc_segment(n=N_BARS, seed=SEED))

    entry_idx = _find_htf_entry(df)
    assert entry_idx is not None, \
        f"No bar with htf_1h_high found (seed={SEED}, n={N_BARS})"

    raw_t    = df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    contexts = batch_extract_contexts(df, [entry_idx])
    ctx      = contexts[0]

    # ── compute_window extends left to include HTF pivot candles ───────────────
    i0, i1 = compute_window(df, entry_idx, entry_idx, ctx, padding=PADDING)

    win_pl = df.slice(i0, i1 - i0 + 1)
    win    = (
        win_pl
        .select(["t", "o", "h", "l", "c"])
        .with_columns(pl.col("t").cast(pl.Datetime("us")))
        .to_pandas()
    )

    t_entry = pd.Timestamp(int(raw_t[entry_idx]), unit="us")
    t_win_e = pd.Timestamp(int(raw_t[i1]),         unit="us")
    t_win_s = pd.Timestamp(int(raw_t[i0]),         unit="us")

    ep  = float(df["c"][entry_idx])
    atr = float((df["h"] - df["l"]).mean())

    fig = _make_candle_fig(
        win,
        f"HTF 1h Drawing  ·  BTC 1m  ·  seed={SEED}"
        f"  ·  window {t_win_s.strftime('%H:%M')}–{t_win_e.strftime('%H:%M UTC')}  [mock]",
    )
    fig.add_trace(go.Scatter(
        x=[t_entry], y=[ep],
        mode="markers",
        marker=dict(symbol="triangle-right", color="#cba6f7", size=10,
                    line=dict(width=1, color="#111")),
        showlegend=False,
        hovertemplate=f"Entry {ep:.0f}<extra></extra>",
    ))

    n_shapes_before = len(fig.layout.shapes)
    n_traces_before = len(fig.data)
    n_ann_before    = len(fig.layout.annotations)

    draw_trade_context(fig, ctx, win_pl, t_win_e)

    added_shapes = list(fig.layout.shapes)[n_shapes_before:]
    added_traces = list(fig.data)[n_traces_before:]
    added_anns   = list(fig.layout.annotations)[n_ann_before:]

    # ── Save & open ───────────────────────────────────────────────────────────
    _OUT_DIR.mkdir(exist_ok=True)
    out = _OUT_DIR / "htf.html"
    fig.write_html(str(out))
    print(f"\n→ {out}")
    webbrowser.open(out.as_uri())

    print(f"Entry bar: {entry_idx}  t={t_entry}")
    print(f"Window: i0={i0} ({t_win_s})  i1={i1} ({t_win_e})")
    print(f"Default i0 would be: {max(0, entry_idx - PADDING)}")
    print(f"Window extended by: {max(0, entry_idx - PADDING) - i0} bars leftward")
    print(f"Context HTF keys: {[k for k in ctx if k.startswith('htf')]}")
    print(f"Shapes added: {len(added_shapes)}")
    print(f"Traces added: {len(added_traces)}")
    print(f"Annotations added: {len(added_anns)}")

    # ── Assertions ────────────────────────────────────────────────────────────
    assert "htf:htf_1h_high" in ctx, f"htf:htf_1h_high missing. Keys: {list(ctx.keys())}"
    assert "htf:htf_1h_low"  in ctx, f"htf:htf_1h_low missing. Keys: {list(ctx.keys())}"
    assert "htf_ts:htf_1h_high" in ctx, "htf_ts:htf_1h_high missing — _ts columns not computed"
    assert "htf_ts:htf_1h_low"  in ctx, "htf_ts:htf_1h_low missing — _ts columns not computed"

    # Window was extended to include pivot candles
    for ts_key in ("htf_ts:htf_1h_high", "htf_ts:htf_1h_low"):
        pivot_ts = pd.Timestamp(int(ctx[ts_key]["v"]), unit="us")
        assert pivot_ts >= t_win_s, \
            f"Pivot {pivot_ts} is before window start {t_win_s} — compute_window failed"

    # HTF lines drawn (2 shapes: high + low)
    htf_shapes = [s for s in added_shapes if s.line.dash == "dashdot"]
    assert len(htf_shapes) >= 2, \
        f"Expected ≥2 HTF dashdot lines, got {len(htf_shapes)}"

    # Tick markers at pivot candles (at least 2 new traces)
    assert len(added_traces) >= 2, \
        f"Expected ≥2 origin tick marker traces, got {len(added_traces)}"

    # Labels at right edge
    htf_anns = [a for a in added_anns if "HTF" in (a.text or "")]
    assert len(htf_anns) >= 2, \
        f"Expected ≥2 HTF label annotations, got {len(htf_anns)}"
