"""
chart_builder.py — Chart-Methoden für Dashboard V2.

Enthält alle _section_* und _build_* Methoden sowie die modul-globalen
Chart-Hilfsfunktionen für den Trade-Panel.

Wird von VisualizerV2 instanziiert.  Kein Dash-App-State hier.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
from dash import dash_table, dcc, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.view.theme import (
    style_analytics as _style_fig,
    style_trade as _style_trade_chart,
    to_pct_return,
    C_BG as _C_BG, C_BLUE as _C_BLUE, C_GOLD as _C_GOLD, C_GRAY as _C_GRAY,
    C_GREEN as _C_GREEN, C_LINE as _C_LINE, C_MUTED as _C_MUTED,
    C_ORANGE as _C_ORANGE, C_PURPLE as _C_PURPLE, C_RED as _C_RED,
    C_TEAL as _C_TEAL, C_YELLOW as _C_YELLOW,
    EQUITY_COLORS as _EQUITY_COLORS,
    FONT as _FONT, FS as _FS, FS_SM as _FS_SM,
)
from src.analytics.downsample import resample_ohlc
from src.view.trade_drawings import (
    compute_window,
    draw_trade_context,
    draw_htf_panel,
    draw_sessions,
    extract_htf_tfs,
    tf_to_minutes,
    tf_to_polars,
)


# ── Abgeleitete Styles (Design-Konstanten kommen aus theme.py) ─────────────────

_BTN_STYLE = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "background": "#161b22", "color": "#cccccc",
    "border": f"1px solid #2a2a2a", "padding": "4px 14px",
    "cursor": "pointer", "letterSpacing": "0.05em",
}

_EXIT_SYMBOLS_V2 = {
     1: ("triangle-up",    "#3dd68c", "TP"),
    -1: ("x",              "#e05c5c", "SL"),
     0: ("circle",         "#888888", "Timeout"),
     2: ("diamond",        "#ffaa00", "Break-Even"),
     3: ("triangle-right", "#00aaff", "Trailing"),
     4: ("star",           "#cc88ff", "Partial TP"),
}

_EXIT_MAP = {
    1: "TP", -1: "SL", 0: "Timeout",
    2: "Break-Even", 3: "Trailing", 4: "Partial TP",
}

_CELL = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "backgroundColor": _C_BG, "color": "#cccccc",
    "border": f"1px solid {_C_LINE}",
    "padding": "6px 10px",
    "textAlign": "right",
}
_HEADER = {
    **_CELL,
    "color": "#aaaaaa", "fontWeight": "600",
    "borderBottom": f"1px solid {_C_GRAY}",
}

# Sidebar-Item-Styles — geteilt zwischen build_sidebar() und den
# Highlight-Callbacks der Viewer (v2: callbacks.py, v3: webviewer_v3.py).
SIDEBAR_ITEM_STYLE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
    "display": "block", "width": "100%", "textAlign": "left",
    "border": "none", "borderRadius": "0", "padding": "7px 16px",
    "background": "transparent", "color": _C_GRAY, "letterSpacing": "0.04em",
}
SIDEBAR_ITEM_STYLE_ACTIVE = {**SIDEBAR_ITEM_STYLE,
                             "color": "#f18e00", "background": "#0d1013"}
SIDEBAR_CHILD_STYLE = {**SIDEBAR_ITEM_STYLE,
                       "paddingLeft": "28px", "fontSize": "10px"}
SIDEBAR_CHILD_STYLE_ACTIVE = {**SIDEBAR_CHILD_STYLE,
                              "color": "#f18e00", "background": "#0d1013"}

SIDEBAR_SECTION_LABEL_STYLE = {
    "color": _C_GRAY, "fontSize": "10px", "letterSpacing": "1px",
    "padding": "12px", "borderBottom": f"1px solid {_C_LINE}",
}


def sidebar_section_label(text: str) -> html.Div:
    """Einheitlicher Abschnitts-Header aller Sidebars (DEV/RESEARCH/LIVE/
    PORTFOLIO) — nicht klickbar, reines Label. Siehe sidebar_header_with_add()
    für dieselbe Optik mit rechtsbündigem "+"-Button (DEV/RESEARCH)."""
    return html.Div(text, style=SIDEBAR_SECTION_LABEL_STYLE)


_SIDEBAR_ADD_BTN_STYLE = {
    "background": "transparent", "color": _C_ORANGE,
    "border": f"1px solid {_C_ORANGE}", "width": "18px", "height": "18px",
    "lineHeight": "1", "fontFamily": _FONT, "fontSize": "12px",
    "cursor": "pointer", "padding": "0", "flexShrink": "0",
}


def sidebar_header_with_add(text: str, *, button_id, title: "str | None" = None) -> html.Div:
    """Abschnitts-Header wie sidebar_section_label(), plus rechtsbündiger
    "+"-Button zum Anlegen eines neuen Eintrags (DEV: Strategie, RESEARCH:
    Hypothese) — ein einheitliches Muster statt eines separaten
    Vollbreite-Buttons pro Sidebar."""
    return html.Div([
        html.Span(text),
        html.Button("+", id=button_id, n_clicks=0, title=title,
                    style=_SIDEBAR_ADD_BTN_STYLE, className="v3-icon-btn"),
    ], style={
        **SIDEBAR_SECTION_LABEL_STYLE,
        "display": "flex", "alignItems": "center", "justifyContent": "space-between",
    })


# Lebenszyklus-Status → Farbe (dieselbe Palette wie die Wallet-Tabelle).
# Bewusst keine Kopplung an gates.STRATEGY_STATUSES — nur ein String-Key,
# unbekannte/fehlende Status fallen auf _C_MUTED zurück. Die vier
# Vor-Code-Stufen (gates.LIFECYCLE_STAGES, vor "coded") sind hier mit
# aufgenommen statt in einer zweiten Tabelle — chart_builder.py bleibt die
# alleinige Quelle für Status-Farbe/Sortierung, gates.py entscheidet nur
# *welche* Stufe zutrifft. Jede Stufe bekommt eine eigene Farbe (siehe
# test_sidebar_consistency.py) — daher drei neue Akzentfarben in theme.py.
SIDEBAR_STATUS_COLORS = {
    "idea": _C_BLUE, "scanning": _C_TEAL, "validated_signal": _C_PURPLE,
    "coded": _C_GOLD,
    "candidate": _C_MUTED, "validated": _C_YELLOW, "paper": _C_ORANGE,
    "deployed": _C_GREEN, "retired": _C_GRAY,
}
# Sortierreihenfolge "nach Status": am weitesten fortgeschritten zuerst,
# retired immer zuletzt (unabhängig davon wie weit es vorher kam).
SIDEBAR_STATUS_SORT_RANK = {
    "deployed": 0, "paper": 1, "validated": 2, "candidate": 3,
    "coded": 4, "validated_signal": 5, "scanning": 6, "idea": 7,
    "retired": 8,
}


# ── Hilfsfunktionen (Modul-Ebene) ──────────────────────────────────────────────

def _status_label(sharpe: float, n_trades: int) -> str:
    if sharpe <= 0.0 or n_trades < 10:
        return "KRITISCH"
    if sharpe < 0.5 or n_trades < 30:
        return "PRÜFEN"
    return "BEREIT"


def correlation_heatmap_figure(*, strats: list) -> "go.Figure | None":
    """Korrelations-Heatmap der Equity-Änderungen aller Portfolio-Strategien
    (Legs ausgenommen). None bei < 2 Strategien. Geteilt von v2 COMPARE und
    v3 WALLET."""
    port_strats = [s for s in strats if s.get("role") != "leg"]
    n = len(port_strats)
    if n < 2:
        return None

    names  = [s["name"] for s in port_strats]
    matrix = np.eye(n)

    for i in range(n):
        for j in range(i + 1, n):
            a = np.diff(port_strats[i]["eq_ds"])
            b = np.diff(port_strats[j]["eq_ds"])
            min_len = min(len(a), len(b))
            if min_len >= 10:
                cc = np.corrcoef(a[-min_len:], b[-min_len:])
                val = float(cc[0, 1]) if np.isfinite(cc[0, 1]) else 0.0
                matrix[i, j] = matrix[j, i] = val

    text = [[f"{matrix[i][j]:.2f}" for j in range(n)] for i in range(n)]

    fig = go.Figure(go.Heatmap(
        z=matrix.tolist(), x=names, y=names,
        text=text, texttemplate="%{text}",
        colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
        showscale=False,
        hovertemplate="%{y}  ×  %{x}: %{text}<extra></extra>",
    ))

    n_px = max(180, n * 60)
    fig.update_layout(
        paper_bgcolor=_C_BG, plot_bgcolor=_C_BG,
        font=dict(family=_FONT, size=11, color=_C_GRAY),
        margin=dict(l=140, r=20, t=20, b=100),
        height=n_px,
    )
    fig.update_xaxes(gridcolor=_C_LINE, tickangle=-30)
    fig.update_yaxes(gridcolor=_C_LINE)
    return fig


def _section(title: str, content) -> html.Div:
    return html.Div([
        _label(title),
        content,
        html.Div(style={"height": "28px"}),
    ])


def _label(text: str) -> html.Div:
    return html.Div(text, style={
        "fontSize": _FS_SM, "color": _C_GRAY,
        "letterSpacing": "0.08em", "marginBottom": "8px",
    })


def _kpi(label: str, value: str, color: str = "#cccccc") -> html.Div:
    return html.Div([
        html.Div(label, style={"fontSize": _FS_SM, "color": _C_GRAY}),
        html.Div(value, style={"fontSize": _FS, "color": color, "marginTop": "4px"}),
    ], style={
        "borderLeft": f"1px solid {_C_LINE}",
        "paddingLeft": "16px",
        "marginRight": "32px",
    })


def _find(strats: list[dict], name: str) -> dict | None:
    for s in strats:
        if s["name"] == name:
            return s
    return strats[0] if strats else None


# ── Trade-Panel Chart-Funktionen (Modul-Ebene) ─────────────────────────────────

def _axis_key(row: int, col: int, n_cols: int) -> str:
    idx = (row - 1) * n_cols + col
    return "xaxis" if idx == 1 else f"xaxis{idx}"


def build_overview_chart(
    final_df: "pl.DataFrame",
    tlog,
    raw_t: "np.ndarray",
) -> go.Figure:
    n    = final_df.height
    step = max(1, n // 2_000)
    ov   = (
        final_df
        .select(["t", "o", "h", "l", "c"])
        .gather_every(step)
        .with_columns(pl.col("t").cast(pl.Datetime("us")))
        .to_pandas()
    )
    fig = go.Figure(go.Candlestick(
        x=ov["t"], open=ov["o"], high=ov["h"], low=ov["l"], close=ov["c"],
        name="Price", showlegend=False,
        increasing_line_color=_C_GREEN, decreasing_line_color=_C_RED,
    ))
    _style_trade_chart(fig, title="OVERVIEW  ·  alle Trades")

    if tlog is None or tlog.is_empty():
        return fig

    exit_idx = tlog["exit_idx"].to_numpy().astype(int)
    exit_t   = pd.to_datetime(raw_t[exit_idx].astype("int64"), unit="us")
    exit_p   = tlog["exit_price"].to_numpy().astype(float)
    reasons  = tlog["exit_reason"].to_numpy().astype(int)

    for reason, (sym, col, lbl) in _EXIT_SYMBOLS_V2.items():
        mask = reasons == reason
        if mask.any():
            fig.add_trace(go.Scatter(
                x=exit_t[mask], y=exit_p[mask],
                mode="markers", name=lbl,
                marker=dict(symbol=sym, color=col, size=7,
                            line=dict(width=0.5, color="#111")),
                showlegend=False,
            ))
    return fig


def build_focused_chart(
    final_df: "pl.DataFrame",
    tlog,
    raw_t: "np.ndarray",
    contexts: "list[dict]",
    trade_idx: int,
    n_trades: int,
) -> "tuple[go.Figure, dict | None]":
    context = contexts[trade_idx] if trade_idx < len(contexts) else {}

    e_idx   = int(tlog["entry_idx"][trade_idx])
    x_idx   = int(tlog["exit_idx"][trade_idx])
    i0, i1  = compute_window(final_df, e_idx, x_idx, context, padding=60)

    # Cap to 100 candles: keep 20 bars before entry, rest after
    _MAX_C = 100
    if i1 - i0 + 1 > _MAX_C:
        pre = min(20, e_idx - i0)
        i0  = e_idx - pre
        i1  = min(final_df.height - 1, i0 + _MAX_C - 1)

    win_pl   = final_df.slice(i0, i1 - i0 + 1)
    win_1m   = win_pl.select(["t", "o", "h", "l", "c"]).with_columns(
        pl.col("t").cast(pl.Datetime("us"))
    )
    win_pd   = win_1m.to_pandas()

    direction   = int(tlog["direction"][trade_idx])
    ep          = float(tlog["entry_price"][trade_idx])
    sl          = float(tlog["sl_price"][trade_idx])
    tp          = float(tlog["tp_price"][trade_idx])
    exit_p      = float(tlog["exit_price"][trade_idx])
    exit_reason = int(tlog["exit_reason"][trade_idx])
    dir_label   = "LONG" if direction == 1 else "SHORT"

    t_entry = pd.Timestamp(int(raw_t[e_idx]), unit="us")
    t_exit  = pd.Timestamp(int(raw_t[x_idx]), unit="us")
    t_win_s = pd.Timestamp(int(raw_t[i0]),    unit="us")
    t_win_e = pd.Timestamp(int(raw_t[i1]),    unit="us")

    htf_tfs = extract_htf_tfs(context)

    if htf_tfs:
        n_htf        = len(htf_tfs)
        n_cols       = 2
        total_panels = n_htf + 1
        n_rows       = math.ceil(total_panels / 2)
        base_idx     = n_htf
        base_row     = base_idx // 2 + 1
        base_col     = base_idx % 2 + 1

        specs = []
        for _r in range(n_rows):
            row_spec = []
            for _c in range(2):
                row_spec.append({} if _r * 2 + _c < total_panels else None)
            specs.append(row_spec)

        fig = make_subplots(
            rows=n_rows, cols=2,
            shared_xaxes=False,
            specs=specs,
            row_heights=[1] * n_rows,
            vertical_spacing=0.04,
            horizontal_spacing=0.06,
        )

        # Sessions go on highest HTF panel that is ≤ 4h (htf_tfs already sorted desc)
        _SESSION_MAX_MIN = 240
        session_row, session_col = base_row, base_col
        for _i, _tf in enumerate(htf_tfs):
            if tf_to_minutes(_tf) <= _SESSION_MAX_MIN:
                session_row = (_i // 2) + 1
                session_col = (_i % 2) + 1
                break

        for i, tf in enumerate(htf_tfs):
            htf_row = (i // 2) + 1
            htf_col = (i % 2) + 1

            # Independent window per HTF: ~80 candles of that TF
            tf_min  = tf_to_minutes(tf)
            i0_htf  = max(0, x_idx - 80 * tf_min)
            i1_htf  = min(final_df.height - 1, x_idx + tf_min * 2)
            win_htf = (
                final_df.slice(i0_htf, i1_htf - i0_htf + 1)
                .select(["t", "o", "h", "l", "c"])
                .with_columns(pl.col("t").cast(pl.Datetime("us")))
            )
            try:
                htf_raw = resample_ohlc(win_htf, every=tf_to_polars(tf))
                if htf_raw.height > 80:
                    htf_raw = htf_raw.tail(80)
                htf_pd = htf_raw.with_columns(
                    pl.col("t").cast(pl.Datetime("us"))
                ).to_pandas()
            except Exception:
                htf_pd = None

            if htf_pd is not None and len(htf_pd) > 0:
                fig.add_trace(go.Candlestick(
                    x=htf_pd["t"], open=htf_pd["o"], high=htf_pd["h"],
                    low=htf_pd["l"], close=htf_pd["c"],
                    name=tf, showlegend=False,
                    increasing_line_color=_C_GREEN, decreasing_line_color=_C_RED,
                    xperiod=tf_to_minutes(tf) * 60_000,
                    xperiodalignment="start",
                ), row=htf_row, col=htf_col)
                t_htf_s = pd.Timestamp(htf_pd.iloc[0]["t"])
                t_htf_e = pd.Timestamp(htf_pd.iloc[-1]["t"])
            else:
                fig.add_trace(go.Scatter(
                    x=[t_win_s, t_win_e], y=[0, 0],
                    mode="lines", opacity=0, showlegend=False,
                    line=dict(color="rgba(0,0,0,0)"),
                ), row=htf_row, col=htf_col)
                t_htf_s, t_htf_e = t_win_s, t_win_e

            draw_htf_panel(fig, context, tf, t_htf_s, t_htf_e, row=htf_row, col=htf_col)

            if htf_row == session_row and htf_col == session_col:
                draw_sessions(fig, context, t_htf_s, t_htf_e,
                              row=session_row, col=session_col)

            tf_label = f"{tf}m" if tf.isdigit() else tf.upper()
            fig.update_yaxes(title_text=tf_label, title_font=dict(color="#c8a84b", size=9),
                             row=htf_row, col=htf_col)

        fig.add_trace(go.Candlestick(
            x=win_pd["t"], open=win_pd["o"], high=win_pd["h"],
            low=win_pd["l"], close=win_pd["c"],
            name="1m", showlegend=False,
            increasing_line_color=_C_GREEN, decreasing_line_color=_C_RED,
            xperiod=60_000,
            xperiodalignment="start",
        ), row=base_row, col=base_col)
        fig.update_yaxes(title_text="1m", title_font=dict(color="#c8a84b", size=9),
                         row=base_row, col=base_col)

        _style_trade_chart(fig, title=f"TRADE {trade_idx + 1} / {n_trades}  ·  {dir_label}", n_rows=n_rows)

        meta = {
            "all_axes": [
                {"key": _axis_key(base_row, base_col, 2), "span_ms": (i1 - i0 + 1) * 60_000},
            ] + [
                {
                    "key": _axis_key((i // 2) + 1, (i % 2) + 1, 2),
                    "span_ms": 80 * tf_to_minutes(tf) * 60_000,
                }
                for i, tf in enumerate(htf_tfs)
            ],
        }
        _bkw = {"row": base_row, "col": base_col}

    else:
        fig = go.Figure(go.Candlestick(
            x=win_pd["t"], open=win_pd["o"], high=win_pd["h"],
            low=win_pd["l"], close=win_pd["c"],
            name="Price 1m", showlegend=False,
            increasing_line_color=_C_GREEN, decreasing_line_color=_C_RED,
            xperiod=60_000,
            xperiodalignment="start",
        ))
        base_row = None
        meta     = None
        _bkw = {}
        _style_trade_chart(fig, title=f"TRADE {trade_idx + 1} / {n_trades}  ·  1m  ·  {dir_label}")

    # Entry / SL / TP box
    a_fill, a_line, lw = 0.18, 0.80, 1.5
    r_lo, r_hi = (ep, tp) if direction == 1 else (tp, ep)
    s_lo, s_hi = (sl, ep) if direction == 1 else (ep, sl)
    col_e = "rgba(61,214,140,0.9)" if direction == 1 else "rgba(224,92,92,0.9)"
    fig.add_shape(type="rect", layer="below",
                  x0=t_entry, x1=t_exit, y0=r_lo, y1=r_hi,
                  fillcolor=f"rgba(61,214,140,{a_fill})",
                  line=dict(color=f"rgba(61,214,140,{a_line})", width=lw), **_bkw)
    fig.add_shape(type="rect", layer="below",
                  x0=t_entry, x1=t_exit, y0=s_lo, y1=s_hi,
                  fillcolor=f"rgba(224,92,92,{a_fill})",
                  line=dict(color=f"rgba(224,92,92,{a_line})", width=lw), **_bkw)
    fig.add_shape(type="line",
                  x0=t_entry, x1=t_exit, y0=ep, y1=ep,
                  line=dict(color=col_e, width=lw, dash="dot"), **_bkw)

    # Price labels
    fig.add_annotation(x=t_exit,  y=tp, xanchor="left",  yanchor="middle",
                       text=f"  TP  {tp:.4f}", showarrow=False,
                       font=dict(color="#3dd68c", size=10, family=_FONT),
                       bgcolor="#080b0d", **_bkw)
    fig.add_annotation(x=t_exit,  y=sl, xanchor="left",  yanchor="middle",
                       text=f"  SL  {sl:.4f}", showarrow=False,
                       font=dict(color="#e05c5c", size=10, family=_FONT),
                       bgcolor="#080b0d", **_bkw)
    fig.add_annotation(x=t_entry, y=ep, xanchor="right", yanchor="middle",
                       text=f"{ep:.4f}  ", showarrow=False,
                       font=dict(color="#cccccc", size=10, family=_FONT),
                       bgcolor="#080b0d", **_bkw)

    # Exit marker
    sym, col_x, lbl = _EXIT_SYMBOLS_V2.get(exit_reason, ("circle", "#888888", "Exit"))
    fig.add_trace(go.Scatter(
        x=[t_exit], y=[exit_p],
        mode="markers", name=lbl,
        marker=dict(symbol=sym, color=col_x, size=13,
                    line=dict(width=1.5, color="#111")),
        showlegend=False,
    ), **_bkw)

    # Level overlays on base panel (HTF + sessions handled by dedicated panels above)
    draw_trade_context(fig, context, win_pl, t_win_e,
                       row=base_row, draw_htf=not htf_tfs,
                       skip_sessions=bool(htf_tfs))

    # Center y-axis on the trade zone so RRR box is always visible without panning
    zone_lo = min(sl, ep, tp)
    zone_hi = max(sl, ep, tp)
    pad = (zone_hi - zone_lo) * 0.5
    y_range = [zone_lo - pad, zone_hi + pad]
    if base_row is not None:
        fig.update_yaxes(range=y_range, row=base_row, col=base_col)
    else:
        fig.update_yaxes(range=y_range)

    return fig, meta


# ── ChartBuilder Klasse ────────────────────────────────────────────────────────

class ChartBuilder:
    """
    Alle _section_* und _build_* Chart-Methoden für VisualizerV2.

    Wird mit dem geteilten Daten-State (strats-Liste) instanziiert.
    Kein Dash-App-State.
    """

    def __init__(self, strats: list[dict]) -> None:
        self._strats = strats

    # ── Tab 1: VERGLEICH ───────────────────────────────────────────────────────

    def tab_compare(self) -> html.Div:
        port_strats = [s for s in self._strats if s.get("role") != "leg"]
        rows = sorted(
            [
                {
                    "status":   _status_label(s["sharpe"], s["n_trades"]),
                    "name":     s["name"],
                    "sharpe":   round(s["sharpe"],    2),
                    "win_rate": round(s["win_rate"],   1),
                    "pf":       round(s["pf"],         2),
                    "max_dd":   round(-s["max_dd"],    1),
                    "net_pnl":  round(s["net_pnl"],    0),
                    "n_trades": s["n_trades"],
                }
                for s in port_strats
            ],
            key=lambda r: r["sharpe"],
            reverse=True,
        )
        best_sharpe = rows[0]["sharpe"] if rows else 0.0

        cond = [
            {"if": {"filter_query": f"{{sharpe}} = {best_sharpe}"}, "color": _C_GREEN},
            {"if": {"filter_query": "{sharpe} < 0"},                "color": _C_RED},
            {"if": {"filter_query": "{status} = 'BEREIT'",  "column_id": "status"}, "color": _C_GREEN},
            {"if": {"filter_query": "{status} = 'PRÜFEN'",  "column_id": "status"}, "color": _C_ORANGE},
            {"if": {"filter_query": "{status} = 'KRITISCH'","column_id": "status"}, "color": _C_RED},
            {"if": {"column_id": ["name", "status"]},               "textAlign": "left"},
        ]

        table = dash_table.DataTable(
            columns=[
                {"name": "",           "id": "status",   "type": "text"},
                {"name": "STRATEGIE",  "id": "name",     "type": "text"},
                {"name": "SHARPE",     "id": "sharpe",   "type": "numeric",
                 "format": {"specifier": ".2f"}},
                {"name": "WIN RATE %", "id": "win_rate", "type": "numeric",
                 "format": {"specifier": ".1f"}},
                {"name": "PF",         "id": "pf",       "type": "numeric",
                 "format": {"specifier": ".2f"}},
                {"name": "MAX DD %",   "id": "max_dd",   "type": "numeric",
                 "format": {"specifier": ".1f"}},
                {"name": "NET PNL",    "id": "net_pnl",  "type": "numeric",
                 "format": {"specifier": ",.0f"}},
                {"name": "TRADES",     "id": "n_trades", "type": "numeric"},
            ],
            data=rows,
            sort_action="native",
            style_cell=_CELL,
            style_header={**_HEADER, "textAlign": "right"},
            style_header_conditional=[
                {"if": {"column_id": ["name", "status"]}, "textAlign": "left"}
            ],
            style_data_conditional=cond,
            style_table={"width": "100%"},
        )

        # Überlagerte normalisierte Equity-Kurven
        fig_eq = go.Figure()
        for i, s in enumerate(port_strats):
            if len(s["t_ds"]) == 0:
                continue
            t_dates = pd.to_datetime(s["t_ds"].astype("int64"), unit="us")
            fig_eq.add_trace(go.Scatter(
                x=t_dates, y=s["eq_ds"],
                mode="lines", name=s["name"],
                line=dict(color=_EQUITY_COLORS[i % len(_EQUITY_COLORS)], width=1.5),
            ))
        fig_eq.add_hline(y=0, line_color=_C_LINE, line_width=1)
        _style_fig(fig_eq, height=280, legend=True)

        children: list = [
            table,
            html.Div(style={"height": "20px"}),
            _label("EQUITY  %"),
            dcc.Graph(figure=fig_eq, config={"displayModeBar": False}),
        ]

        # Korrelations-Heatmap (nur bei ≥ 2 Strategien)
        corr_fig = self.build_correlation_heatmap()
        if corr_fig:
            children += [
                html.Div(style={"height": "16px"}),
                _label("KORRELATION"),
                dcc.Graph(figure=corr_fig, config={"displayModeBar": False}),
            ]

        return html.Div(children)

    def build_correlation_heatmap(self) -> "go.Figure | None":
        # Lazy cache: correlation matrix is O(n²) and the underlying eq_ds arrays
        # are fixed for the lifetime of ChartBuilder, so compute once and reuse.
        if hasattr(self, "_corr_heatmap_cache"):
            return self._corr_heatmap_cache  # type: ignore[return-value]
        self._corr_heatmap_cache = correlation_heatmap_figure(strats=self._strats)
        return self._corr_heatmap_cache

    # ── Tab 2: ANALYSE ─────────────────────────────────────────────────────────

    def tab_analyse_content(self, name: str) -> html.Div:
        s = _find(self._strats, name)
        if s is None:
            return html.Div("Keine Daten.", style={"color": _C_GRAY, "fontSize": _FS_SM})

        children: list = []

        # 1. EDGE: OOS Equity + Monte Carlo
        edge = self.section_edge(s)
        if edge:
            children.append(edge)

        # 2. PARAMETER QUALITÄT
        pq = self.section_param_quality(s)
        if pq:
            children.append(pq)

        # 3. WFO SPLITS
        wfo_section = self.section_wfo_splits(s)
        if wfo_section:
            children.append(wfo_section)

        # 4. MARKTBEDINGUNGEN
        mkt = self.section_market_conditions(s)
        if mkt:
            children.append(mkt)

        # 5. TRADE FORENSICS
        forensics = self.section_fingerprint(s)
        if forensics:
            children.append(forensics)

        if not children:
            return html.Div(
                "Keine Analyse-Daten — WFO und Monte Carlo müssen aktiviert sein.",
                style={"color": _C_GRAY, "fontSize": _FS_SM},
            )
        return html.Div(children)

    def section_edge(self, s: dict) -> "html.Div | None":
        wfo = s.get("wfo")
        mc  = s.get("mc") or {}
        pnl_key = s["pnl_key"]

        oos_chart = self._build_oos_chart(wfo, pnl_key)
        mc_block  = self._build_mc_block(mc)

        if oos_chart is None and mc_block is None:
            return None

        row_items = []
        if oos_chart:
            row_items.append(oos_chart)
        if mc_block:
            row_items.append(mc_block)

        return _section("EDGE  —  OOS Equity  &  Monte Carlo",
                        html.Div(row_items, style={"display": "flex", "gap": "16px"}))

    def _build_oos_chart(self, wfo, pnl_key) -> "html.Div | None":
        if not wfo:
            return None
        oos_map = wfo.get("oos_equity") or {}
        oos_raw = oos_map.get(pnl_key)
        if oos_raw is None:
            return None

        # oos_equity[key] = {"t": np.ndarray (int64 µs), "pnl": np.ndarray}
        pnl_raw = oos_raw.get("pnl")
        t_raw   = oos_raw.get("t")
        arr = np.asarray(pnl_raw if pnl_raw is not None else [], dtype=np.float64)
        t   = np.asarray(t_raw   if t_raw   is not None else [], dtype=np.int64)
        if len(arr) == 0:
            return None

        start   = float(arr[0]) if arr[0] != 0.0 else 1.0
        pct     = to_pct_return(arr, start)
        t_dates = pd.to_datetime(t.astype("int64"), unit="us")
        step    = max(1, len(pct) // 5_000)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=t_dates[::step], y=pct[::step], mode="lines",
            line=dict(color=_C_GREEN, width=1.5), showlegend=False,
        ))
        fig.add_hline(y=0, line_color=_C_LINE, line_width=1)
        _style_fig(fig, height=260, legend=False)

        return html.Div([
            html.Div("OOS EQUITY", style={"fontSize": _FS_SM, "color": _C_GRAY, "marginBottom": "6px"}),
            dcc.Graph(figure=fig, config={"displayModeBar": False}),
        ], style={"flex": "1"})

    def _build_mc_block(self, mc: dict) -> "html.Div | None":
        mode_data = (mc.get("boot") or mc.get("perm")) if mc else None
        if mode_data is None:
            return None

        p05  = mode_data.get("p05")
        p25  = mode_data.get("p25")
        p75  = mode_data.get("p75")
        p95  = mode_data.get("p95")
        real = mode_data.get("real_equity")

        if p05 is None or len(p05) == 0:
            return None

        p05, p25, p75, p95 = (
            np.asarray(p05, dtype=np.float64),
            np.asarray(p25, dtype=np.float64),
            np.asarray(p75, dtype=np.float64),
            np.asarray(p95, dtype=np.float64),
        )
        ref   = float(real[0]) if real is not None and len(real) > 0 and real[0] != 0 else float(p05[0]) if p05[0] != 0 else 1.0
        norm  = lambda a: to_pct_return(a, ref)
        x     = np.arange(len(p05))
        ruin  = float(mode_data.get("ruin_probability", 0.0)) * 100.0
        rank  = float(mode_data.get("percentile_rank",  0.0))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([norm(p95), norm(p05)[::-1]]),
            fill="toself", fillcolor="rgba(138,138,138,0.07)",
            line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([norm(p75), norm(p25)[::-1]]),
            fill="toself", fillcolor="rgba(138,138,138,0.16)",
            line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip",
        ))
        if real is not None:
            line_color = _C_GREEN if rank >= 50 else _C_RED
            fig.add_trace(go.Scatter(
                x=x, y=norm(real), mode="lines",
                line=dict(color=line_color, width=2), showlegend=False,
            ))
        fig.add_hline(y=0, line_color=_C_LINE, line_width=1)
        _style_fig(fig, height=210, legend=False)

        ruin_color = _C_RED if ruin > 5.0 else _C_GREEN
        rank_color = _C_GREEN if rank >= 50.0 else _C_RED

        return html.Div([
            html.Div("MONTE CARLO", style={"fontSize": _FS_SM, "color": _C_GRAY, "marginBottom": "6px"}),
            html.Div([
                _kpi("RUIN", f"{ruin:.1f} %", ruin_color),
                _kpi("RANG", f"{rank:.0f} %",  rank_color),
            ], style={"display": "flex", "marginBottom": "8px"}),
            dcc.Graph(figure=fig, config={"displayModeBar": False}),
        ], style={"flex": "0 0 42%"})

    def section_param_quality(self, s: dict) -> "html.Div | None":
        wfo     = s.get("wfo")
        pnl_key = s["pnl_key"]
        if not wfo:
            return None

        stab_dict = (wfo.get("aggregated_params") or {}).get(pnl_key, {}).get("stability") or {}
        splits    = wfo.get("splits") or []
        if not stab_dict or len(splits) < 2:
            return None

        # Importance = |Pearson r| between param value and OOS sharpe across splits
        param_vals: dict[str, list[float]] = {}
        oos_sharpes: list[float] = []
        for sp in splits:
            sharpe = ((sp.get("oos_metrics") or {}).get(pnl_key) or {}).get("sharpe")
            params = (sp.get("best_params") or {}).get(pnl_key) or {}
            if sharpe is None:
                continue
            oos_sharpes.append(float(sharpe))
            for k, v in params.items():
                param_vals.setdefault(k, [])
                try:
                    param_vals[k].append(float(v))
                except (TypeError, ValueError):
                    param_vals[k].append(float("nan"))

        importance: dict[str, float] = {}
        for k, vals in param_vals.items():
            v_arr = np.array(vals, dtype=np.float64)
            s_arr = np.array(oos_sharpes[: len(vals)], dtype=np.float64)
            mask  = np.isfinite(v_arr) & np.isfinite(s_arr)
            if mask.sum() >= 3:
                cc = np.corrcoef(v_arr[mask], s_arr[mask])
                importance[k] = abs(float(cc[0, 1])) if np.isfinite(cc[0, 1]) else 0.0
            else:
                importance[k] = 0.0

        param_names = sorted(stab_dict.keys())
        x_vals = [float(stab_dict.get(k, 0)) for k in param_names]
        y_vals = [float(importance.get(k, 0)) for k in param_names]
        colors = [
            _C_GREEN  if (x >= 0.5 and y >= 0.5) else
            _C_RED    if (x <  0.5 and y >= 0.5) else
            _C_GRAY
            for x, y in zip(x_vals, y_vals)
        ]

        fig = go.Figure()
        # Quadrant backgrounds
        fig.add_shape(type="rect", x0=0.5, x1=1.02, y0=0.5, y1=1.02,
                      fillcolor="rgba(76,175,125,0.05)", line_width=0, layer="below")
        fig.add_shape(type="rect", x0=-0.02, x1=0.5, y0=0.5, y1=1.02,
                      fillcolor="rgba(224,92,92,0.05)", line_width=0, layer="below")
        fig.add_shape(type="line", x0=0.5, x1=0.5, y0=-0.02, y1=1.02,
                      line=dict(color=_C_LINE, width=1, dash="dot"))
        fig.add_shape(type="line", x0=-0.02, x1=1.02, y0=0.5, y1=0.5,
                      line=dict(color=_C_LINE, width=1, dash="dot"))

        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="markers+text",
            text=[k.upper() for k in param_names],
            textposition="top center",
            textfont=dict(size=9, family=_FONT, color=_C_GRAY),
            marker=dict(color=colors, size=12, line=dict(width=0)),
            hovertemplate="%{text}<br>Stabilität: %{x:.2f}<br>Wichtigkeit: %{y:.2f}<extra></extra>",
            showlegend=False,
        ))

        fig.add_annotation(x=0.75, y=0.98, xref="paper", yref="paper",
                           text="STABIL + WICHTIG", font=dict(size=9, color=_C_GREEN),
                           showarrow=False, xanchor="center")
        fig.add_annotation(x=0.25, y=0.98, xref="paper", yref="paper",
                           text="OVERFITTING-RISIKO", font=dict(size=9, color=_C_RED),
                           showarrow=False, xanchor="center")

        _style_fig(fig, height=300, legend=False)
        fig.update_xaxes(range=[-0.02, 1.02], title_text="STABILITÄT", ticksuffix="")
        fig.update_yaxes(range=[-0.02, 1.02], title_text="WICHTIGKEIT", ticksuffix="")

        return _section("PARAMETER-QUALITÄT",
                        dcc.Graph(figure=fig, config={"displayModeBar": False}))

    def section_wfo_splits(self, s: dict) -> "html.Div | None":
        wfo = s.get("wfo")
        if not wfo or "splits" not in wfo:
            return None

        splits   = wfo["splits"]
        pnl_key  = s["pnl_key"]
        agg_vals = (wfo.get("aggregated_params") or {}).get(pnl_key, {}).get("values") or {}

        param_keys: list[str] = []
        for sp in splits:
            for k in (sp.get("best_params") or {}).get(pnl_key) or {}:
                if k not in param_keys:
                    param_keys.append(k)

        best_sp = max(
            splits,
            key=lambda sp: ((sp.get("oos_metrics") or {}).get(pnl_key) or {}).get("sharpe", -999.0),
        )

        rows = []
        for sp in splits:
            m     = (sp.get("oos_metrics") or {}).get(pnl_key) or {}
            p     = (sp.get("best_params") or {}).get(pnl_key) or {}
            oos_p = sp.get("oos_period") or ("", "")
            row   = {
                "split":   sp.get("split", "?"),
                "periode": f"{str(oos_p[0])[:10]}  –  {str(oos_p[1])[:10]}",
                "sharpe":  round(float(m.get("sharpe", 0.0)), 2),
                "max_dd":  round(-abs(float(m.get("max_dd", 0.0))), 1),
            }
            for k in param_keys:
                row[k] = p.get(k, "—")
            rows.append(row)

        med_row = {
            "split":   "Median",
            "periode": "(Empfehlung)",
            "sharpe":  round(float(np.median([r["sharpe"] for r in rows])), 2),
            "max_dd":  round(float(np.median([r["max_dd"]  for r in rows])), 1),
        }
        for k in param_keys:
            v = agg_vals.get(k)
            med_row[k] = v if v is not None else "—"

        cols = [
            {"name": "SPLIT",       "id": "split",   "type": "text"},
            {"name": "OOS PERIODE", "id": "periode",  "type": "text"},
            {"name": "SHARPE",      "id": "sharpe",   "type": "numeric",
             "format": {"specifier": ".2f"}},
            {"name": "MAX DD %",    "id": "max_dd",   "type": "numeric",
             "format": {"specifier": ".1f"}},
        ] + [{"name": k.upper(), "id": k} for k in param_keys]

        best_n = best_sp.get("split", "")
        # Beste-Kombination-Card
        bp  = (best_sp.get("best_params") or {}).get(pnl_key) or {}
        bm  = (best_sp.get("oos_metrics") or {}).get(pnl_key) or {}
        bsh = float(bm.get("sharpe", 0.0))
        bdd = -abs(float(bm.get("max_dd", 0.0)))

        def _chip(lbl, val, color="#cccccc"):
            return html.Div([
                html.Span(lbl,      style={"color": _C_GRAY, "marginRight": "6px"}),
                html.Span(str(val), style={"color": color}),
            ], style={
                "border": f"1px solid {_C_LINE}", "padding": "3px 10px",
                "marginRight": "8px", "marginBottom": "6px",
                "fontSize": _FS_SM, "display": "inline-block",
            })

        card = html.Div([
            html.Div(f"BESTE KOMBINATION  —  SPLIT {best_n}",
                     style={"fontSize": _FS_SM, "color": _C_GREEN,
                            "letterSpacing": "0.08em", "marginBottom": "12px"}),
            html.Div(
                [_chip("Sharpe", f"{bsh:+.2f}", _C_GREEN),
                 _chip("Max DD", f"{bdd:.1f} %", _C_RED)]
                + ([_chip(k, v) for k, v in bp.items()]
                   if bp else [_chip("Parameter", "— kein valider Trial", _C_GRAY)]),
                style={"display": "flex", "flexWrap": "wrap"},
            ),
        ], style={"borderTop": f"1px solid {_C_GREEN}", "padding": "12px 0", "marginBottom": "16px"})

        cond = [
            {"if": {"filter_query": f"{{split}} = {best_n}"},  "color": _C_GREEN},
            {"if": {"filter_query": "{split} = 'Median'"},      "color": "#00aaff"},
            {"if": {"filter_query": "{sharpe} < 0"},           "color": _C_RED},
            {"if": {"column_id": ["split", "periode"]},         "textAlign": "left"},
        ]

        return _section("WFO OOS-SPLITS", html.Div([
            card,
            dash_table.DataTable(
                columns=cols, data=rows + [med_row],
                style_cell=_CELL,
                style_header={**_HEADER, "textAlign": "right"},
                style_header_conditional=[
                    {"if": {"column_id": ["split", "periode"]}, "textAlign": "left"}
                ],
                style_data_conditional=cond,
                style_table={"width": "100%"},
            ),
        ]))

    def section_market_conditions(self, s: dict) -> "html.Div | None":
        regime = s.get("regime")
        if not regime or not isinstance(regime, dict):
            return None
        try:
            rows = []
            for rname, metrics in regime.items():
                if rname == "summary":
                    continue
                if not isinstance(metrics, dict) or not metrics:
                    continue
                rows.append({
                    "regime":   rname.upper().replace("_", " "),
                    "trades":   int(metrics.get("n_trades", 0)),
                    "win_rate": round(float(metrics.get("win_rate", 0)) * 100, 1),
                    "sharpe":   round(float(metrics.get("sharpe_trades", metrics.get("sharpe", 0))), 2),
                    "pf":       round(float(metrics.get("pf", 0) or metrics.get("profit_factor", 0)), 2),
                })
            if not rows:
                return None

            cond = [
                {"if": {"filter_query": "{sharpe} < 0",  "column_id": "sharpe"}, "color": _C_RED},
                {"if": {"filter_query": "{sharpe} >= 1", "column_id": "sharpe"}, "color": _C_GREEN},
                {"if": {"column_id": "regime"}, "textAlign": "left"},
            ]
            tbl = dash_table.DataTable(
                columns=[
                    {"name": "MARKTPHASE", "id": "regime",   "type": "text"},
                    {"name": "TRADES",     "id": "trades",   "type": "numeric"},
                    {"name": "WIN %",      "id": "win_rate", "type": "numeric",
                     "format": {"specifier": ".1f"}},
                    {"name": "SHARPE",     "id": "sharpe",   "type": "numeric",
                     "format": {"specifier": ".2f"}},
                    {"name": "PF",         "id": "pf",       "type": "numeric",
                     "format": {"specifier": ".2f"}},
                ],
                data=rows,
                style_cell=_CELL,
                style_header={**_HEADER, "textAlign": "right"},
                style_header_conditional=[{"if": {"column_id": "regime"}, "textAlign": "left"}],
                style_data_conditional=cond,
                style_table={"width": "100%"},
            )
            return _section("MARKTBEDINGUNGEN", tbl)
        except Exception:
            return None

    def section_fingerprint(self, s: dict) -> "html.Div | None":
        report = s.get("fingerprint")
        if report is None:
            return None
        try:
            from src.view.fingerprint_charts import ranked_contexts, surface3d_expectancy
            fig_rank = ranked_contexts(report)
            fig_3d   = surface3d_expectancy(report)
            return _section(
                "TRADE FORENSICS  —  Kontext-Analyse",
                html.Div([
                    html.Div([
                        html.Div(
                            dcc.Graph(figure=fig_rank,
                                      config={"displayModeBar": False}),
                            style={"flex": "1"},
                        ),
                        html.Div(
                            dcc.Graph(id="surface3d-graph", figure=fig_3d,
                                      config={"displayModeBar": True}),
                            style={"flex": "1"},
                        ),
                    ], style={"display": "flex", "gap": "16px"}),
                ]),
            )
        except Exception:
            return None

    # ── Tab 3: TRADES ──────────────────────────────────────────────────────────

    def tab_trades_content(self, name: str) -> html.Div:
        s = _find(self._strats, name)
        if s is None:
            return html.Div("Keine Daten.", style={"color": _C_GRAY, "fontSize": _FS_SM})

        kpis = s["kpis"]
        tm   = s["tm"]
        net  = float(kpis.get("net_profit", 0.0))
        sh   = float(kpis.get("sharpe",     0.0))
        dd   = float(kpis.get("max_dd",     0.0))
        wr   = float(tm.get("win_rate",     0.0))
        pf   = float(tm.get("profit_factor",0.0))

        kpi_row = html.Div([
            _kpi("NET PNL",  f"{net:+,.0f}",   _C_GREEN if net >= 0 else _C_RED),
            _kpi("SHARPE",   f"{sh:+.2f}",      _C_GREEN if sh  >= 0 else _C_RED),
            _kpi("WIN RATE", f"{wr * 100:.1f} %"),
            _kpi("MAX DD",   f"−{dd:.1f} %",   _C_RED),
            _kpi("PF",       f"{pf:.2f}"),
        ], style={"display": "flex", "padding": "16px 0", "marginBottom": "8px"})

        # Equity + Drawdown
        fig_eq = make_subplots(rows=2, cols=1, shared_xaxes=True,
                               row_heights=[0.72, 0.28], vertical_spacing=0.03)
        if len(s["t_ds"]) > 0:
            t_dates = pd.to_datetime(s["t_ds"].astype("int64"), unit="us")
            eq      = s["eq_ds"]
            fig_eq.add_trace(go.Scatter(
                x=t_dates, y=eq, mode="lines",
                line=dict(color=_C_GREEN, width=1.5), showlegend=False,
            ), row=1, col=1)
            eq_norm = eq + 100.0
            peak    = np.maximum.accumulate(eq_norm)
            dd_arr  = np.where(peak > 0, (eq_norm / peak - 1.0) * 100.0, 0.0)
            fig_eq.add_trace(go.Scatter(
                x=t_dates, y=dd_arr, mode="lines", fill="tozeroy",
                line=dict(color=_C_RED, width=0.5),
                fillcolor="rgba(224,92,92,0.12)", showlegend=False,
            ), row=2, col=1)
        fig_eq.add_hline(y=0, line_color=_C_LINE, line_width=1, row=1, col=1)
        _style_fig(fig_eq, height=360, legend=False)

        # Trade-Tabelle zuerst
        trade_section = self.build_trade_table(s)

        equity_div = dcc.Graph(figure=fig_eq, config={"displayModeBar": False})

        sections: list = [kpi_row]
        if trade_section:
            sections.append(trade_section)
        sections.append(html.Div(style={"height": "16px"}))

        # MAE/MFE links neben Equity+DD in einer Reihe
        mae_fig = self.build_mae_mfe(s)
        if mae_fig:
            sections.append(html.Div([
                html.Div([
                    _label("MAE  /  MFE  (in R)"),
                    dcc.Graph(figure=mae_fig, config={"displayModeBar": False}),
                ], style={"width": "360px", "flexShrink": "0"}),
                html.Div(equity_div, style={"flex": "1", "minWidth": "0"}),
            ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start"}))
        else:
            sections.append(equity_div)

        # Monatliche Returns (volle Breite)
        monthly_fig = self.build_monthly_returns(s)
        if monthly_fig:
            sections += [
                html.Div(style={"height": "16px"}),
                _label("MONATLICHE RETURNS  %"),
                dcc.Graph(figure=monthly_fig, config={"displayModeBar": False}),
            ]

        return html.Div(sections)

    def build_monthly_returns(self, s: dict) -> "go.Figure | None":
        eq_df = s.get("eq_df")
        if eq_df is None or eq_df.height < 2:
            return None
        try:
            monthly = (
                eq_df
                .with_columns([
                    pl.col("t").cast(pl.Datetime("us")).dt.year().alias("year"),
                    pl.col("t").cast(pl.Datetime("us")).dt.month().alias("month"),
                ])
                .group_by(["year", "month"])
                .agg(
                    pl.col("eq").first().alias("open_eq"),
                    pl.col("eq").last().alias("close_eq"),
                )
                .with_columns(
                    ((pl.col("close_eq") / pl.col("open_eq") - 1) * 100).round(1).alias("ret")
                )
                .sort(["year", "month"])
            )

            years  = sorted(monthly["year"].unique().to_list())
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

            z    = [[None] * 12 for _ in years]
            text = [[""] * 12 for _ in years]
            for row in monthly.iter_rows(named=True):
                yi = years.index(row["year"])
                mi = row["month"] - 1
                z[yi][mi]    = row["ret"]
                text[yi][mi] = f"{row['ret']:+.1f}" if row["ret"] is not None else ""

            height = max(120, len(years) * 42)
            fig = go.Figure(go.Heatmap(
                z=z, x=months, y=[str(y) for y in years],
                text=text, texttemplate="%{text}",
                colorscale="RdYlGn", zmid=0,
                showscale=False,
                hovertemplate="%{y} %{x}: %{text}%<extra></extra>",
            ))
            fig.update_layout(
                paper_bgcolor=_C_BG, plot_bgcolor=_C_BG,
                font=dict(family=_FONT, size=11, color=_C_GRAY),
                margin=dict(l=50, r=20, t=10, b=40),
                height=height,
            )
            fig.update_xaxes(gridcolor=_C_LINE)
            fig.update_yaxes(gridcolor=_C_LINE)
            return fig
        except Exception:
            return None

    def build_mae_mfe(self, s: dict) -> "go.Figure | None":
        tlog = s.get("tlog")
        if tlog is None or tlog.is_empty():
            return None
        if "mae_r" not in tlog.columns or "mfe_r" not in tlog.columns:
            return None
        try:
            mae    = tlog["mae_r"].to_numpy().astype(np.float64)
            mfe    = tlog["mfe_r"].to_numpy().astype(np.float64)
            exits  = tlog["exit_reason"].to_numpy() if "exit_reason" in tlog.columns else np.zeros(len(mae))
            colors = [
                _C_GREEN if r == 1 else
                _C_RED   if r == -1 else
                _C_GRAY
                for r in exits.astype(int)
            ]
            hover_text = [_EXIT_MAP.get(int(r), str(r)) for r in exits.astype(int)]

            fig = go.Figure(go.Scatter(
                x=mae, y=mfe, mode="markers",
                marker=dict(color=colors, size=6, opacity=0.7),
                text=hover_text,
                hovertemplate="MAE: %{x:.2f}R  MFE: %{y:.2f}R  %{text}<extra></extra>",
                showlegend=False,
            ))
            # Diagonal (MAE == MFE → break-even on entry)
            lim = max(float(np.nanmax(np.abs(mae))), float(np.nanmax(mfe)), 1.0)
            fig.add_shape(type="line", x0=0, x1=lim, y0=0, y1=lim,
                          line=dict(color=_C_LINE, width=1, dash="dot"))
            fig.update_layout(
                paper_bgcolor=_C_BG, plot_bgcolor=_C_BG,
                font=dict(family=_FONT, size=11, color=_C_GRAY),
                margin=dict(l=50, r=20, t=10, b=40),
                width=360, height=360,
                xaxis=dict(title_text="MAE (R)", gridcolor=_C_LINE, zeroline=False),
                yaxis=dict(title_text="MFE (R)", gridcolor=_C_LINE, zeroline=False,
                           scaleanchor="x", scaleratio=1),
            )
            return fig
        except Exception:
            return None

    def build_trade_table(self, s: dict) -> "html.Div | None":
        tlog = s.get("tlog")
        if tlog is None or tlog.is_empty():
            return None
        cols_want = ["entry_idx", "direction", "entry_price", "exit_price", "pnl", "exit_reason"]
        available = [c for c in cols_want if c in tlog.columns]
        tl = tlog.select(available)

        trade_data = []
        for i, row in enumerate(tl.iter_rows(named=True)):
            pnl    = float(row.get("pnl", 0))
            dir_v  = row.get("direction", 1)
            reason = _EXIT_MAP.get(int(row.get("exit_reason", 0)),
                                   str(row.get("exit_reason", "")))
            trade_data.append({
                "trade_nr": i + 1,
                "dir":      "LONG"  if dir_v == 1 else "SHORT",
                "entry":    f"{float(row.get('entry_price', 0)):,.2f}",
                "exit_p":   f"{float(row.get('exit_price',  0)):,.2f}",
                "pnl":      round(pnl, 2),
                "reason":   reason,
            })

        if not trade_data:
            return None

        tcond = [
            {"if": {"filter_query": "{pnl} > 0", "column_id": "pnl"}, "color": _C_GREEN},
            {"if": {"filter_query": "{pnl} < 0", "column_id": "pnl"}, "color": _C_RED},
            {"if": {"column_id": ["dir", "entry", "exit_p", "reason"]}, "textAlign": "left"},
        ]

        return html.Div([
            _label(f"TRADES  ({len(trade_data)})"),
            dash_table.DataTable(
                columns=[
                    {"name": "#",     "id": "trade_nr", "type": "numeric"},
                    {"name": "DIR",   "id": "dir",      "type": "text"},
                    {"name": "ENTRY", "id": "entry",  "type": "text"},
                    {"name": "EXIT",  "id": "exit_p", "type": "text"},
                    {"name": "PNL",   "id": "pnl",    "type": "numeric",
                     "format": {"specifier": "+,.2f"}},
                    {"name": "GRUND", "id": "reason", "type": "text"},
                ],
                data=trade_data,
                sort_action="native",
                filter_action="native",
                page_size=20,
                style_cell=_CELL,
                style_header={**_HEADER, "textAlign": "right"},
                style_header_conditional=[
                    {"if": {"column_id": ["dir", "entry", "exit_p", "reason"]},
                     "textAlign": "left"}
                ],
                style_data_conditional=tcond,
                style_table={"width": "100%"},
            ),
        ])

    # ── Sidebar ────────────────────────────────────────────────────────────────

    def build_sidebar(self, *, show_compare_button: bool = True,
                       show_wallet_button: bool = False) -> html.Div:
        _si = SIDEBAR_ITEM_STYLE
        _si_compare = {**_si, "color": "#aabbcc",  "marginBottom": "4px",
                       "borderBottom": f"1px solid {_C_LINE}"}
        _si_folder  = {**_si, "color": "#ccd6f6", "fontWeight": "500", "paddingTop": "12px"}
        _si_child   = {**SIDEBAR_CHILD_STYLE, "lineHeight": "1.8"}

        # v2 erreicht COMPARE über die Sidebar; v3 hat den Tab-Strip dafür
        # und ruft mit show_compare_button=False auf.
        # WALLET ist das v3-Gegenstück: kein Top-Tab mehr, sondern der
        # oberste Sidebar-Eintrag (show_wallet_button=True, nur von v3
        # gesetzt — v2 kennt WALLET nicht und lässt den Default False).
        # Ganz normaler Sidebar-Eintrag, keine Sonderoptik — nur an erster
        # Stelle in der Liste.
        items: list = []
        if show_wallet_button:
            items.append(html.Button(
                "WALLET", id={"type": "sidebar-item", "name": "wallet"},
                style=_si, n_clicks=0,
            ))
        if show_compare_button:
            items.append(html.Button(
                "COMPARE",
                id={"type": "sidebar-item", "name": "compare"},
                style=_si_compare, n_clicks=0,
            ))

        # Group by base strategy name (everything before " [")
        groups: dict[str, list] = {}
        for s in self._strats:
            base = s["name"].split(" [")[0]
            groups.setdefault(base, []).append(s)

        # Sortierung: weitest fortgeschrittener Lebenszyklus-Status zuerst
        # (deployed > paper > validated > candidate > retired), dann
        # alphabetisch — dieselbe Rangfolge wie das RANK-Feld im Wallet.
        def _rep_status(members: list) -> "str | None":
            rep = next((m for m in members if m.get("role") != "leg"), members[0])
            return rep.get("status")

        sorted_groups = sorted(
            groups.items(),
            key=lambda kv: (SIDEBAR_STATUS_SORT_RANK.get(_rep_status(kv[1]), 99), kv[0]),
        )

        for base_name, members in sorted_groups:
            if len(members) == 1:
                items.append(html.Button(
                    base_name,
                    id={"type": "sidebar-item", "name": members[0]["name"]},
                    style=_si, n_clicks=0,
                ))
            else:
                legs = [m for m in members if m.get("role") == "leg"]
                port = [m for m in members if m.get("role") != "leg"]
                child_btns = []
                for m in legs + port:
                    label = m["name"].split("[")[-1].rstrip("]") if "[" in m["name"] else m["name"]
                    child_btns.append(html.Button(
                        label,
                        id={"type": "sidebar-item", "name": m["name"]},
                        style=_si_child, n_clicks=0,
                    ))
                items.append(html.Div([
                    html.Button(
                        base_name,
                        id={"type": "sidebar-folder", "name": base_name},
                        style=_si_folder, n_clicks=0,
                    ),
                    html.Div(
                        child_btns,
                        id={"type": "sidebar-folder-children", "name": base_name},
                        style={"display": "none",
                               "borderLeft": f"2px solid {_C_LINE}",
                               "marginLeft": "16px"},
                    ),
                ]))

        return html.Div(items, id="sidebar-inner",
                        style={"overflowY": "auto", "flex": "1"})
