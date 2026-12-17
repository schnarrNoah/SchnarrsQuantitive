"""
test_drawings_sessions.py

Visual mock test for session-level drawing in trade_drawings.py.
Uses a real BTC 1-min segment (1500 bars = ~25h) so all 4 sessions
(LO, NY, AS, SY) have completed at least once and appear in context.

Run: pytest tests/test_drawings_sessions.py -s
HTML output: tests/drawings/sessions.html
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
from tests.fixtures_drawings import add_session_columns, load_btc_segment

_FONT    = "'JetBrains Mono', monospace"
_C_GREEN = "rgba(166,227,161,0.9)"
_C_RED   = "rgba(243,139,168,0.9)"
_OUT_DIR = Path(__file__).parent / "drawings"

PADDING = 60
SEED    = 1
N_BARS  = 1500

SESSION_COLS = [
    "lo_high", "lo_low",
    "ny_high", "ny_low",
    "as_high", "as_low",
    "sy_high", "sy_low",
]


# ── Helper ─────────────────────────────────────────────────────────────────────

def _find_entry_with_all_sessions(df: pl.DataFrame) -> int | None:
    """First bar >= PADDING where all 8 session columns are non-null."""
    arrs = {c: df[c].to_numpy() for c in SESSION_COLS if c in df.columns}
    if len(arrs) < len(SESSION_COLS):
        return None
    for i in range(PADDING, df.height - PADDING):
        if all(not np.isnan(float(v[i])) for v in arrs.values()):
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


# ── Test ───────────────────────────────────────────────────────────────────────

def test_sessions_all():
    """
    All 4 session high/low levels drawn as dashed horizontal lines.
    Asserts: all 8 context keys present, 8 shapes added, all dash="dash".
    """
    df = add_session_columns(load_btc_segment(n=N_BARS, seed=SEED))

    entry_idx = _find_entry_with_all_sessions(df)
    assert entry_idx is not None, \
        f"No bar with all 4 sessions found (seed={SEED}, n={N_BARS})"

    # ── Webviewer call path ────────────────────────────────────────────────────
    raw_t    = df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    contexts = batch_extract_contexts(df, [entry_idx])
    ctx      = contexts[0]

    i0     = max(0, entry_idx - PADDING)
    i1     = min(df.height - 1, entry_idx + PADDING)
    win_pl = df.slice(i0, i1 - i0 + 1)
    win    = (
        win_pl
        .select(["t", "o", "h", "l", "c"])
        .with_columns(pl.col("t").cast(pl.Datetime("us")))
        .to_pandas()
    )

    t_entry = pd.Timestamp(int(raw_t[entry_idx]), unit="us")
    t_win_e = pd.Timestamp(int(raw_t[i1]),         unit="us")

    fig = _make_candle_fig(
        win,
        f"Session Drawings  ·  BTC 1m  ·  seed={SEED}  ·  entry={t_entry.strftime('%H:%M UTC')}  [mock]",
    )

    # Entry marker
    ep  = float(df["c"][entry_idx])
    atr = float((df["h"] - df["l"]).mean())
    fig.add_trace(go.Scatter(
        x=[t_entry], y=[ep],
        mode="markers",
        marker=dict(symbol="triangle-right", color="#cba6f7", size=10,
                    line=dict(width=1, color="#111")),
        showlegend=False,
        hovertemplate=f"Entry {ep:.0f}<extra></extra>",
    ))

    n_shapes_before = len(fig.layout.shapes)
    n_ann_before    = len(fig.layout.annotations)

    draw_trade_context(fig, ctx, win_pl, t_win_e)

    added_shapes = list(fig.layout.shapes)[n_shapes_before:]
    added_anns   = list(fig.layout.annotations)[n_ann_before:]

    # ── Save & open ───────────────────────────────────────────────────────────
    _OUT_DIR.mkdir(exist_ok=True)
    out = _OUT_DIR / "sessions.html"
    fig.write_html(str(out))
    print(f"\n→ {out}")
    webbrowser.open(out.as_uri())

    print(f"Entry bar: {entry_idx}  t={t_entry}")
    print(f"Context keys: {[k for k in ctx if k.startswith('session_')]}")
    print(f"Shapes  added: {len(added_shapes)}")
    print(f"Annotations added: {len(added_anns)}")
    for k, v in ctx.items():
        if k.startswith("session_"):
            print(f"  {k}: {v['v']:.2f}")

    # ── Assertions ────────────────────────────────────────────────────────────
    for s in ("lo", "ny", "as", "sy"):
        assert f"session_{s}_high" in ctx, f"session_{s}_high missing from context"
        assert f"session_{s}_low"  in ctx, f"session_{s}_low missing from context"

    # 8 lines: 2 per session × 4 sessions
    assert len(added_shapes) == 8, \
        f"Expected 8 session lines, got {len(added_shapes)}"

    # 8 label annotations
    assert len(added_anns) == 8, \
        f"Expected 8 session labels, got {len(added_anns)}"

    # All lines are dashed
    for shape in added_shapes:
        assert shape.line.dash == "dash", \
            f"Expected dash='dash', got '{shape.line.dash}'"
