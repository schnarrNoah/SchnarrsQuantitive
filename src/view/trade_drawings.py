"""
trade_drawings.py — Per-Trade Level Overlay System

Extracts the levels active at entry_idx and draws them onto a Plotly figure.
Only draws what triggered the trade — not all historical levels in the chart.
Each level line/box starts at the candle where it was created, not at the
left edge of the window.

Public API:
    batch_extract_contexts(final_df, entry_indices) -> list[dict]
    draw_trade_context(fig, context, window_df, t_win_end) -> None
    compute_window(final_df, entry_idx, exit_idx, context, *, padding) -> (i0, i1)

Context format:
    {key: {"v": float | dict, "col": str}}
    "col" is the source DataFrame column used to find the level's origin bar.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl



# ── Color palette ──────────────────────────────────────────────────────────────

_BG   = "rgba(8,11,13,0.75)"
_FONT = "'JetBrains Mono', monospace"

_C = {
    "fvg_bull_label": "#3dd68c",
    "fvg_bull_fill":  "rgba(61,214,140,0.12)",
    "fvg_bull_line":  "rgba(61,214,140,0.55)",
    "fvg_bear_label": "#e05c5c",
    "fvg_bear_fill":  "rgba(224,92,92,0.12)",
    "fvg_bear_line":  "rgba(224,92,92,0.55)",
    "swing":          "#8888ff",
    "swing_high":     "#f38ba8",
    "swing_low":      "#a6e3a1",
    "session_lo":     "#ffaa00",
    "session_ny":     "#cc88ff",
    "session_as":     "#00aaff",
    "session_sy":     "#445566",
    "htf":            "#4499bb",
    "vp_poc":         "#cccccc",
    "vp_va":          "#555566",
}

_SESSION_ABBR = {"lo": "LO", "ny": "NY", "as": "AS", "sy": "SY"}


# ── Column patterns ────────────────────────────────────────────────────────────

_HTF_RE    = re.compile(r"^htf_(.+)_(high|low)$")
_HTF_TS_RE = re.compile(r"^htf_(.+)_(high|low)_ts$")

_STATIC_LEVEL_COLS = frozenset({
    "active_bull_fvg_top", "active_bull_fvg_bottom",
    "active_bear_fvg_top", "active_bear_fvg_bottom",
    "last_swing_high", "last_swing_low",
    "lo_high", "lo_low", "ny_high", "ny_low",
    "as_high", "as_low", "sy_high", "sy_low",
    "prev_day_vah", "prev_day_val", "prev_day_poc",
})


def _level_columns(df_cols: set[str]) -> list[str]:
    keep = list(_STATIC_LEVEL_COLS & df_cols)
    for col in df_cols:
        if _HTF_RE.match(col) or _HTF_TS_RE.match(col):
            keep.append(col)
    return keep


# ── Public: batch extraction ───────────────────────────────────────────────────

def batch_extract_contexts(
    final_df: pl.DataFrame,
    entry_indices: list[int],
) -> list[dict]:
    """
    Extracts level snapshots for all trades in one batch operation.
    Returns list[dict], one per trade. Each entry: {key: {"v": value, "col": src_col}}.
    O(len(entry_indices) * n_level_cols) — no full-DataFrame scans.
    """
    if not entry_indices:
        return []

    df_cols = set(final_df.columns)
    keep    = _level_columns(df_cols)
    if not keep:
        return [{} for _ in entry_indices]

    n    = final_df.height
    safe = [max(0, min(n - 1, i)) for i in entry_indices]

    snapshot = final_df[safe].select(keep)
    return [_context_from_row(row) for row in snapshot.iter_rows(named=True)]


def _context_from_row(row: dict) -> dict:
    ctx: dict = {}

    def _entry(key: str, value, col: str):
        ctx[key] = {"v": value, "col": col}

    def _flt(col: str):
        v = row.get(col)
        return None if v is None else float(v)

    # FVG zones — use top column as origin reference
    for direction in ("bull", "bear"):
        top_col = f"active_{direction}_fvg_top"
        bot_col = f"active_{direction}_fvg_bottom"
        top = _flt(top_col)
        bot = _flt(bot_col)
        if top is not None and bot is not None:
            _entry(f"fvg_{direction}", {"top": top, "bottom": bot}, top_col)

    # Swing levels
    for col in ("last_swing_high", "last_swing_low"):
        v = _flt(col)
        if v is not None:
            _entry(col, v, col)

    # Session levels
    for s in ("lo", "ny", "as", "sy"):
        for side in ("high", "low"):
            src = f"{s}_{side}"
            v   = _flt(src)
            if v is not None:
                _entry(f"session_{s}_{side}", v, src)

    # Volume profile
    for col in ("prev_day_vah", "prev_day_val", "prev_day_poc"):
        v = _flt(col)
        if v is not None:
            _entry(col, v, col)

    # Dynamic: HTF levels and their exact pivot timestamps
    for col, v_raw in row.items():
        if v_raw is None:
            continue
        if _HTF_RE.match(col):
            _entry(f"htf:{col}", float(v_raw), col)
        elif _HTF_TS_RE.match(col):
            # col = "htf_1h_high_ts" → key maps to "htf_ts:htf_1h_high"
            _entry(f"htf_ts:{col[:-3]}", int(v_raw), col)

    return ctx


# ── Public: window bounds ─────────────────────────────────────────────────────

def compute_window(
    final_df: pl.DataFrame,
    entry_idx: int,
    exit_idx: int,
    context: dict,
    *,
    padding: int = 60,
) -> tuple[int, int]:
    """
    Returns (i0, i1) window slice bounds.

    The left boundary is extended to include any HTF pivot candles stored in
    context as htf_ts:* timestamps — so the exact minute where the HTF high/low
    was made is always visible in the chart.

    No new columns or memory: uses timestamps already present in context.
    """
    i0 = max(0, entry_idx - padding)
    i1 = min(final_df.height - 1, exit_idx + padding)

    htf_ts_vals = [int(v["v"]) for k, v in context.items() if k.startswith("htf_ts:")]
    if htf_ts_vals:
        raw_t = final_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
        for ts in htf_ts_vals:
            pivot_idx = int(np.searchsorted(raw_t, ts))
            i0 = max(0, min(i0, pivot_idx - 2))

    return i0, i1


# ── Public: drawing ────────────────────────────────────────────────────────────

def draw_trade_context(
    fig: go.Figure,
    context: dict,
    window_df: pl.DataFrame,
    t_win_end,
    *,
    row: int | None = None,
    draw_htf: bool = True,
    skip_sessions: bool = False,
) -> None:
    """
    Draws level overlays onto fig. Each level starts at the bar where it
    was created within window_df, not at the left edge of the window.

    Args:
        fig:           Plotly Figure (candlestick chart already added).
        context:       Output of batch_extract_contexts — {key: {"v": val, "col": src}}.
        window_df:     Full Polars DataFrame slice for the trade window (all columns).
        t_win_end:     Timestamp at the right edge of the window.
        row:           Subplot row (1-indexed). None = single-panel figure.
        draw_htf:      If False, HTF level drawings are skipped.
        skip_sessions: If True, session level drawings are skipped (draw them
                       separately on an HTF panel via draw_sessions()).
    """
    if window_df.is_empty():
        return

    t_win_start = _ts_at(window_df, 0)

    _draw_fvg(fig, context, window_df, t_win_end, t_win_start, row=row)
    _draw_swings(fig, context, window_df, t_win_end, t_win_start, row=row)
    if not skip_sessions:
        _draw_sessions(fig, context, window_df, t_win_end, t_win_start, row=row)
    if draw_htf:
        _draw_htf(fig, context, window_df, t_win_end, t_win_start, row=row)
    _draw_volume_profile(fig, context, window_df, t_win_end, t_win_start, row=row)


def draw_sessions(
    fig: go.Figure,
    context: dict,
    t_win_start,
    t_win_end,
    *,
    row: int | None = None,
    col: int = 1,
) -> None:
    """Draws session level lines (LO/NY/AS/SY) on a specific subplot panel.

    Use this to place sessions on an HTF panel instead of the 1m base panel.
    t_win_start / t_win_end should be the actual time range of that panel's data.
    """
    _draw_sessions(fig, context, None, t_win_end, t_win_start, row=row, col=col)


# ── Internal: origin detection ─────────────────────────────────────────────────

def _ts_at(window_df: pl.DataFrame, row_idx: int) -> pd.Timestamp:
    t_val = window_df["t"].cast(pl.Datetime("us")).cast(pl.Int64)[row_idx]
    return pd.Timestamp(int(t_val), unit="us")


def _find_origin_idx(
    window_df: pl.DataFrame,
    col: str,
    value: float,
) -> int | None:
    """Row-Index des letzten Übergangs auf `value` in `col`."""
    if col not in window_df.columns:
        return None
    col_arr  = window_df[col].to_numpy(allow_copy=True).astype(np.float64)
    tol      = max(abs(value) * 1e-6, 1e-9)
    is_match = np.abs(col_arr - value) <= tol
    if not np.any(is_match):
        return None
    prev_match  = np.concatenate([[False], is_match[:-1]])
    transitions = np.where(is_match & ~prev_match)[0]
    return int(transitions[-1]) if len(transitions) else int(np.where(is_match)[0][0])


def _find_origin_ts(
    window_df: pl.DataFrame,
    col: str,
    value: float,
    t_win_start: pd.Timestamp,
) -> pd.Timestamp | None:
    """
    Returns the timestamp of the first bar in window_df where `col` equals `value`
    (float comparison with tolerance). Returns None if not found in the window —
    caller should skip drawing in that case (origin not visible).
    """
    idx = _find_origin_idx(window_df, col, value)
    if idx is None:
        return None
    t_int = window_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    return pd.Timestamp(int(t_int[idx]), unit="us")


def _find_first_touch_idx(
    window_df: pl.DataFrame,
    level: float,
    price_col: str,
    *,
    after_idx: int,
    above: bool,
) -> int | None:
    """
    Erster Bar-Index >= after_idx wo price_col >= level (above=True)
    oder price_col <= level (above=False).
    """
    arr = window_df[price_col].to_numpy(allow_copy=True).astype(np.float64)
    tol = max(abs(level) * 1e-6, 1e-9)
    for j in range(after_idx, len(arr)):
        if above and arr[j] >= level - tol:
            return j
        if not above and arr[j] <= level + tol:
            return j
    return None


def _find_price_idx(arr: np.ndarray, level: float, before_idx: int) -> int | None:
    """Sucht rückwärts ab before_idx die Bar wo arr[j] == level (Float-Toleranz)."""
    tol = max(abs(level) * 1e-6, 1e-9)
    for j in range(before_idx - 1, max(before_idx - 80, -1), -1):
        if abs(arr[j] - level) <= tol:
            return j
    return None


# ── Internal: shape primitives ─────────────────────────────────────────────────

def _hline(fig, y, t0, t1, *, color, dash="dash", width=0.9, label="", row=None, col=1):
    _rk = {"row": row, "col": col} if row is not None else {}
    fig.add_shape(
        type="line", x0=t0, x1=t1, y0=y, y1=y,
        line=dict(color=color, width=width, dash=dash),
        layer="above", **_rk,
    )
    if label:
        fig.add_annotation(
            x=t1, y=y, text=f"  {label}",
            xanchor="left", yanchor="middle", showarrow=False,
            font=dict(color=color, size=9, family=_FONT),
            bgcolor=_BG, **_rk,
        )


# ── Internal: per-category drawing ─────────────────────────────────────────────

def _draw_fvg(fig, ctx, window_df, t_end, t_win_start, row=None, col=1):
    _rk = {"row": row, "col": col} if row is not None else {}
    for direction in ("bull", "bear"):
        key = f"fvg_{direction}"
        if key not in ctx:
            continue
        item  = ctx[key]
        zone  = item["v"]

        origin_idx = _find_origin_idx(window_df, item["col"], zone["top"])
        if origin_idx is None:
            continue
        t_org = _ts_at(window_df, origin_idx)

        # Extend until first touch: bull → low ≤ top, bear → high ≥ bottom
        if direction == "bull":
            touch_idx = _find_first_touch_idx(
                window_df, zone["top"], "l", after_idx=origin_idx + 1, above=False
            )
        else:
            touch_idx = _find_first_touch_idx(
                window_df, zone["bottom"], "h", after_idx=origin_idx + 1, above=True
            )
        t_stop = _ts_at(window_df, touch_idx) if touch_idx is not None else t_end

        fill  = _C[f"fvg_{direction}_fill"]
        line  = _C[f"fvg_{direction}_line"]
        lc    = _C[f"fvg_{direction}_label"]

        fig.add_shape(
            type="rect", layer="below",
            x0=t_org, x1=t_stop,
            y0=zone["bottom"], y1=zone["top"],
            fillcolor=fill,
            line=dict(color=line, width=0.8),
            **_rk,
        )

        # Tick marker at the origin candle — shows exactly which bar created the FVG
        anchor_y = zone["top"] if direction == "bull" else zone["bottom"]
        fig.add_trace(go.Scatter(
            x=[t_org], y=[anchor_y],
            mode="markers",
            marker=dict(symbol="line-ew-open", color=lc, size=10,
                        line=dict(width=1.5, color=lc)),
            showlegend=False,
            hovertemplate=f"{'Bull' if direction == 'bull' else 'Bear'} FVG {anchor_y:.2f}<extra></extra>",
        ), **_rk)


def _draw_swings(fig, ctx, window_df, t_end, t_win_start, row=None, col=1):
    for key in ("last_swing_high", "last_swing_low"):
        if key not in ctx:
            continue
        level = float(ctx[key]["v"])
        _draw_swing_level(fig, window_df, key, level, row=row, col_idx=col)
    _draw_sweeps(fig, window_df, row=row, col=col)


def _draw_sweeps(fig: go.Figure, window_df: pl.DataFrame, row=None, col=1) -> None:
    """
    Horizontale Linie vom Pivot-Bar bis zum Sweep-Bar.
    Nur für Sweep-Events auf Levels die bereits als context-aktiv in window_df vorhanden sind.
    """
    n     = window_df.height
    ts    = window_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    h_arr = window_df["h"].to_numpy(allow_copy=True).astype(float)
    l_arr = window_df["l"].to_numpy(allow_copy=True).astype(float)
    c_arr = window_df["c"].to_numpy(allow_copy=True).astype(float)

    checks = []
    if "last_swing_high" in window_df.columns:
        sh = window_df["last_swing_high"].to_numpy(allow_copy=True).astype(float)
        checks.append(("high", sh, h_arr, _C["swing_high"]))
    if "last_swing_low" in window_df.columns:
        sl = window_df["last_swing_low"].to_numpy(allow_copy=True).astype(float)
        checks.append(("low",  sl, l_arr, _C["swing_low"]))

    for kind, level_arr, pivot_price_arr, color in checks:
        for i in range(1, n):
            level = level_arr[i]
            if np.isnan(level):
                continue
            is_sweep = (
                (kind == "high" and h_arr[i] > level and c_arr[i] < level) or
                (kind == "low"  and l_arr[i] < level and c_arr[i] > level)
            )
            if not is_sweep:
                continue
            pivot_idx = _find_price_idx(pivot_price_arr, level, i)
            t0 = pd.Timestamp(int(ts[pivot_idx]), unit="us") if pivot_idx is not None \
                 else pd.Timestamp(int(ts[max(i - 1, 0)]), unit="us")
            t1 = pd.Timestamp(int(ts[i]), unit="us")
            _hline(fig, level, t0, t1, color=color, dash="solid", width=1.2, row=row, col=col)


def _draw_swing_level(
    fig: go.Figure,
    window_df: pl.DataFrame,
    col: str,
    level: float,
    row=None,
    col_idx: int = 1,
) -> None:
    """
    ▼/▲ Marker + optionales HH/LL-Label für einen einzelnen aktiven Swing-Level.
    Sucht rückwärts nach der tatsächlichen Pivot-Bar (h/l == level).
    Vergleicht mit dem vorherigen Level-Wert um HH/LL zu erkennen.
    """
    n = window_df.height
    if n < 2 or col not in window_df.columns:
        return

    is_high    = col == "last_swing_high"
    price_col  = "h" if is_high else "l"
    kind       = "SH" if is_high else "SL"
    symbol     = "triangle-down" if is_high else "triangle-up"
    color      = _C["swing_high"] if is_high else _C["swing_low"]
    text_pos   = "top center"    if is_high else "bottom center"

    ts     = window_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    prices = window_df[price_col].to_numpy(allow_copy=True).astype(float)
    levels = window_df[col].to_numpy(allow_copy=True).astype(float)
    tol    = max(abs(level) * 1e-6, 1e-9)

    # Find origin index (last transition to `level`)
    origin_idx = _find_origin_idx(window_df, col, level)
    if origin_idx is None:
        return

    # Find previous level for HH/LL detection
    prev_level = np.nan
    for k in range(origin_idx - 1, -1, -1):
        v = levels[k]
        if not np.isnan(v) and abs(v - level) > tol:
            prev_level = v
            break

    # Find actual pivot bar (h/l == level, searching backward from origin)
    pivot_j = _find_price_idx(prices, level, origin_idx + 1)
    if pivot_j is None:
        return

    y_offset = level * (1.0008 if is_high else 0.9992)
    x_ts     = pd.Timestamp(int(ts[pivot_j]), unit="us")

    if not np.isnan(prev_level):
        if is_high and level > prev_level + tol:
            label = f"HH {level:.4f}"
        elif not is_high and level < prev_level - tol:
            label = f"LL {level:.4f}"
        else:
            label = ""
    else:
        label = ""

    _rk = {"row": row, "col": col_idx} if row is not None else {}
    fig.add_trace(go.Scatter(
        x=[x_ts], y=[y_offset],
        mode="markers+text",
        text=[label],
        textposition=text_pos,
        textfont=dict(color=color, size=9, family=_FONT),
        marker=dict(symbol=symbol, color=color, size=11, line=dict(width=0)),
        showlegend=False,
        hovertemplate=f"{kind} {level:.5f}<extra></extra>",
    ), **_rk)


def _draw_sessions(fig, ctx, window_df, t_end, t_win_start, row=None, col=1):
    # Session levels span the full window — no single origin candle.
    for key, item in ctx.items():
        if not key.startswith("session_"):
            continue
        rest  = key[len("session_"):]       # "lo_high"
        parts = rest.split("_", 1)
        if len(parts) != 2:
            continue
        s, side = parts
        color = _C.get(f"session_{s}", "#666677")
        abbr  = _SESSION_ABBR.get(s, s.upper())
        _hline(fig, item["v"], t_win_start, t_end,
               color=color, dash="dash", width=0.7, label=f"{abbr} {side.title()}",
               row=row, col=col)


def _draw_htf(fig, ctx, window_df, t_end, t_win_start, row=None, col=1):
    color = _C["htf"]
    for key, item in ctx.items():
        if not key.startswith("htf:"):
            continue
        src   = item["col"]
        level = item["v"]

        ts_key = f"htf_ts:{src}"
        if ts_key in ctx:
            pivot_ts = pd.Timestamp(int(ctx[ts_key]["v"]), unit="us")
            t_org    = pivot_ts if pivot_ts >= t_win_start else t_win_start
        else:
            t_org = _find_origin_ts(window_df, src, level, t_win_start)
            if t_org is None:
                continue

        m     = _HTF_RE.match(src)
        label = f"HTF {m.group(1)} {m.group(2).title()}" if m else src
        _hline(fig, level, t_org, t_end,
               color=color, dash="dashdot", width=0.9, label=label, row=row, col=col)

        _rk = {"row": row, "col": col} if row is not None else {}
        if ts_key in ctx:
            pivot_ts_exact = pd.Timestamp(int(ctx[ts_key]["v"]), unit="us")
            if pivot_ts_exact >= t_win_start:
                fig.add_trace(go.Scatter(
                    x=[pivot_ts_exact], y=[level],
                    mode="markers",
                    marker=dict(symbol="line-ew-open", color=color, size=12,
                                line=dict(width=2.0, color=color)),
                    showlegend=False,
                    hovertemplate=f"{label} {level:.2f}<extra></extra>",
                ), **_rk)


def _draw_volume_profile(fig, ctx, window_df, t_end, t_win_start, row=None, col=1):
    vp = {
        "prev_day_vah": ("VAH", _C["vp_va"],  "dot",  0.7),
        "prev_day_val": ("VAL", _C["vp_va"],  "dot",  0.7),
        "prev_day_poc": ("POC", _C["vp_poc"], "dot",  0.9),
    }
    for key, (label, color, dash, width) in vp.items():
        if key not in ctx:
            continue
        item  = ctx[key]
        t_org = _find_origin_ts(window_df, item["col"], item["v"], t_win_start)
        if t_org is None:
            continue
        _hline(fig, item["v"], t_org, t_end,
               color=color, dash=dash, width=width, label=label, row=row, col=col)


# ── Public: multi-panel utilities ─────────────────────────────────────────────

_HTF_CTX_RE = re.compile(r"^htf:htf_(.+)_(high|low)$")


def tf_to_minutes(tf: str) -> int:
    """Konvertiert einen TF-String in Minuten.
    Unterstützt Asset-API-Format ("5", "30") und Polars-Format ("5m", "1h")."""
    if tf.endswith("d"): return int(tf[:-1]) * 1440
    if tf.endswith("h"): return int(tf[:-1]) * 60
    if tf.endswith("m"): return int(tf[:-1])
    if tf.endswith("s"): return max(1, int(tf[:-1]) // 60)
    try:
        return int(tf)
    except ValueError:
        return 1


def tf_to_polars(tf: str) -> str:
    """Konvertiert Asset-API-TF-Format in Polars-Duration-String.
    "5" → "5m", "30" → "30m", "1h" → "1h" (unverändert)."""
    if tf.endswith(("d", "h", "m", "s", "w")):
        return tf
    try:
        int(tf)
        return f"{tf}m"
    except ValueError:
        return tf


def extract_htf_tfs(context: dict) -> list[str]:
    """
    Gibt die im Trade-Context aktiven HTF-Timeframes zurück, absteigend sortiert
    (größter TF zuerst → erscheint oben im Multi-Panel-Chart).

    Erkennt Keys der Form "htf:htf_{tf}_{high|low}" aus batch_extract_contexts().
    """
    tfs = {m.group(1) for k in context if (m := _HTF_CTX_RE.match(k))}
    return sorted(tfs, key=tf_to_minutes, reverse=True)


def draw_htf_panel(
    fig: go.Figure,
    context: dict,
    tf: str,
    t_win_s,
    t_win_e,
    *,
    row: int,
    col: int = 1,
) -> None:
    """
    Zeichnet die HTF-High/Low-Levels für einen einzelnen Timeframe auf dessen
    dediziertes Subplot-Panel (row, col).

    Reusable von jedem Viewer der make_subplots() verwendet.
    """
    color = _C["htf"]
    for side in ("high", "low"):
        key = f"htf:htf_{tf}_{side}"
        if key not in context:
            continue
        level  = float(context[key]["v"])
        ts_key = f"htf_ts:htf_{tf}_{side}"
        if ts_key in context:
            t_org = pd.Timestamp(int(context[ts_key]["v"]), unit="us")
            t_org = t_org if t_org >= t_win_s else t_win_s
        else:
            t_org = t_win_s
        fig.add_shape(
            type="line", x0=t_org, x1=t_win_e, y0=level, y1=level,
            line=dict(color=color, width=0.9, dash="dashdot"),
            layer="above", row=row, col=col,
        )
        fig.add_annotation(
            x=t_win_e, y=level, text=f"  {tf} {side}",
            xanchor="left", yanchor="middle", showarrow=False,
            font=dict(color=color, size=9, family=_FONT),
            bgcolor=_BG, row=row, col=col,
        )
