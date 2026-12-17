"""
wallet.py — WALLET tab of the v3 portfolio mode (formerly dashboard v4).

Layout: header (total equity, return %, run id) · KPI strip (portfolio
Sharpe/MaxDD/WinRate/PF/trades) · overlaid equity curves · allocation bar
(net_pnl per strategy) · strategy table (with lifecycle STATUS +
promotion EMPFEHLUNG, rows clickable → ANALYSE) · correlation heatmap
(absorbed from the former COMPARE tab) · last ~20 trades.

register_wallet_callbacks(app) wires the table click; everything else is
static.

The wallet never touches final_df — artifact StratViews (from
result_store.load_run) have final_df=None, trade_contexts=[], raw_t empty.
Manifest data (config balance, portfolio_validation) comes from
VisualizerV3._manifest, filled in both channel and artifact mode.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from dash import dash_table, dcc, html

from src.core.log import get_logger

_log = get_logger("view.tabs.wallet")

from src.view.theme import (
    C_BG as _C_BG, C_GRAY as _C_GRAY, C_GREEN as _C_GREEN,
    C_LINE as _C_LINE, C_MUTED as _C_MUTED, C_RED as _C_RED, C_TEXT as _C_TEXT,
    EQUITY_COLORS as _EQUITY_COLORS,
    FONT as _FONT, FS as _FS, FS_SM as _FS_SM,
    empty_figure, style_equity,
)

_EXIT_MAP = {1: "TP", -1: "SL", 0: "Timeout", 2: "Break-Even", 3: "Trailing", 4: "Partial TP"}

_CELL = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "backgroundColor": _C_BG, "color": _C_TEXT,
    "border": f"1px solid {_C_LINE}",
    "padding": "6px 10px",
    "textAlign": "right",
}
_HEADER = {
    **_CELL,
    "color": _C_GRAY, "fontWeight": "600",
    "borderBottom": f"1px solid {_C_GRAY}",
}

_KPI_BOX = {
    "fontFamily": _FONT, "padding": "10px 18px", "borderRight": f"1px solid {_C_LINE}",
    "display": "flex", "flexDirection": "column", "gap": "4px",
}
_KPI_LABEL = {"fontSize": "10px", "color": _C_GRAY, "letterSpacing": "0.08em"}
_KPI_VALUE = {"fontSize": "18px", "color": _C_TEXT, "fontWeight": "600"}


def _kpi(label: str, value: str, *, color: str = _C_TEXT) -> html.Div:
    return html.Div([
        html.Div(label, style=_KPI_LABEL),
        html.Div(value, style={**_KPI_VALUE, "color": color}),
    ], style=_KPI_BOX)


def _tone(value: float) -> str:
    return _C_GREEN if value >= 0 else _C_RED


def wallet_layout(strats, *, manifest: dict) -> html.Div:
    """Builds the WALLET tab. `strats` may be the v3 dict (name -> StratView)
    or a plain StratView list; `manifest` provides config balance and
    portfolio_validation (empty dicts are fine)."""
    if isinstance(strats, dict):
        strats = list(strats.values())
    if not strats:
        return _empty_state()

    manifest = manifest or {}
    config = manifest.get("config") or {}
    balance = float(config.get("backtest", {}).get("balance", 0.0) or 0.0)
    portfolio_validation = manifest.get("portfolio_validation") or {}
    run_id = manifest.get("_run_id", "")

    non_leg = [s for s in strats if s.get("role") != "leg"]
    total_net_pnl = sum(float(s.get("net_pnl", 0.0)) for s in non_leg)
    total_equity = balance + total_net_pnl
    total_return_pct = (total_net_pnl / balance * 100.0) if balance else 0.0

    from src.view.gates import resolve_gate_targets
    targets = resolve_gate_targets(config=config)

    children = [
        _header(total_equity, total_return_pct, run_id),
        html.Div(style={"height": "16px"}),
        _kpi_strip(non_leg, portfolio_validation),
        html.Div(style={"height": "20px"}),
        _section_label("EQUITY  %"),
        dcc.Graph(id="wallet-equity-chart", figure=_equity_figure(strats),
                  config={"displayModeBar": False}),
        html.Div(style={"height": "20px"}),
        _section_label("ALLOCATION  ·  NET PNL"),
        dcc.Graph(id="wallet-allocation-chart", figure=_allocation_figure(non_leg),
                  config={"displayModeBar": False}),
        html.Div(style={"height": "20px"}),
        _section_label("STRATEGIEN"),
        _strategy_table(strats, targets=targets,
                        rolling_by_strategy=_rolling_by_strategy(strats, targets)),
        html.Div("", id="wallet-status-feedback", style={
            "fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_GREEN,
            "padding": "6px 0",
        }),
    ]

    # Korrelations-Heatmap — übernommen aus dem aufgelösten COMPARE-Tab,
    # nur sinnvoll ab 2 Portfolio-Strategien.
    from src.view.chart_builder import correlation_heatmap_figure
    corr_fig = correlation_heatmap_figure(strats=strats)
    if corr_fig is not None:
        children += [
            html.Div(style={"height": "20px"}),
            _section_label("KORRELATION"),
            dcc.Graph(id="wallet-correlation-chart", figure=corr_fig,
                      config={"displayModeBar": False}),
        ]

    children += [
        html.Div(style={"height": "20px"}),
        _section_label("LETZTE TRADES"),
        _trades_table(strats),
    ]

    return html.Div(
        style={"backgroundColor": _C_BG,
               "fontFamily": _FONT, "color": _C_TEXT},
        children=children,
    )


def _empty_state() -> html.Div:
    return html.Div(
        html.Div([
            html.Div("WALLET", style={
                "fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_GRAY,
                "letterSpacing": "0.2em", "marginBottom": "12px",
            }),
            html.Div("Keine Runs gefunden — führe zuerst einen Backtest aus.",
                     id="wallet-empty-state",
                     style={"fontFamily": _FONT, "fontSize": _FS, "color": _C_TEXT}),
        ], style={"textAlign": "center"}),
        style={
            "backgroundColor": _C_BG, "minHeight": "60vh",
            "display": "flex", "alignItems": "center", "justifyContent": "center",
            "color": _C_TEXT,
        },
    )


def _section_label(text: str) -> html.Div:
    return html.Div(text, style={
        "fontFamily": _FONT, "fontSize": "10px", "color": _C_GRAY,
        "letterSpacing": "0.12em", "marginBottom": "8px",
    })


def _header(total_equity: float, total_return_pct: float, run_id: str) -> html.Div:
    return html.Div([
        html.Div([
            html.Span("WALLET", style={
                "fontFamily": _FONT, "fontSize": _FS, "color": _C_GRAY,
                "letterSpacing": "0.1em",
            }),
            html.Span(f"Run  {run_id}" if run_id else "", style={
                "fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_GRAY,
            }),
        ], style={"display": "flex", "justifyContent": "space-between"}),
        html.Div([
            html.Span(f"{total_equity:,.2f}", style={
                "fontFamily": _FONT, "fontSize": "32px", "fontWeight": "700",
                "color": _C_TEXT, "marginRight": "16px",
            }),
            html.Span(f"{total_return_pct:+.2f} %", style={
                "fontFamily": _FONT, "fontSize": "18px",
                "color": _tone(total_return_pct),
            }),
        ], style={"marginTop": "6px"}),
    ], id="wallet-header", style={
        "padding": "12px 20px", "borderBottom": f"1px solid {_C_LINE}",
    })


def _kpi_strip(non_leg: list, portfolio_validation: dict) -> html.Div:
    if not non_leg:
        return _kpi_strip_empty()

    n = len(non_leg)
    avg_sharpe = sum(float(s.get("sharpe", 0.0)) for s in non_leg) / n
    avg_max_dd = max((float(s.get("max_dd", 0.0)) for s in non_leg), default=0.0)
    avg_win_rate = sum(float(s.get("win_rate", 0.0)) for s in non_leg) / n
    avg_pf = sum(float(s.get("pf", 0.0)) for s in non_leg) / n
    n_trades = sum(int(s.get("n_trades", 0)) for s in non_leg)

    # PortfolioValidator.run() emits FLAT keys (portfolio_sharpe,
    # portfolio_max_dd, ...) — there is no nested "metrics" dict and no
    # portfolio-level win_rate/pf (those aren't meaningful at the
    # portfolio level, so we never fake them from an override).
    pv = portfolio_validation if isinstance(portfolio_validation, dict) else {}
    has_portfolio_sharpe = "portfolio_sharpe" in pv
    has_portfolio_max_dd = "portfolio_max_dd" in pv
    sharpe = float(pv["portfolio_sharpe"]) if has_portfolio_sharpe else avg_sharpe
    max_dd = float(pv["portfolio_max_dd"]) if has_portfolio_max_dd else avg_max_dd
    sharpe_label = "SHARPE" if has_portfolio_sharpe else "Ø SHARPE"
    max_dd_label = "MAX DD %" if has_portfolio_max_dd else "Ø MAX DD %"

    return html.Div([
        _kpi(sharpe_label, f"{sharpe:.2f}", color=_tone(sharpe)),
        _kpi(max_dd_label, f"{max_dd:.1f}", color=_C_RED if max_dd else _C_TEXT),
        _kpi("Ø WIN RATE %", f"{avg_win_rate:.1f}"),
        _kpi("Ø PROFIT FACTOR", f"{avg_pf:.2f}", color=_tone(avg_pf - 1.0)),
        _kpi("TRADES", f"{n_trades}"),
    ], id="wallet-kpi-strip", style={"display": "flex", "flexWrap": "wrap"})


def _kpi_strip_empty() -> html.Div:
    """No non-leg strategies to aggregate — show a hint instead of an
    all-zero KPI strip that would look like a healthy but flat portfolio."""
    return html.Div(
        "Keine Portfolio-Daten — nur Leg-Strategien vorhanden.",
        id="wallet-kpi-strip",
        style={"fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_MUTED, "padding": "10px 18px"},
    )


def _equity_figure(strats: list) -> go.Figure:
    fig = go.Figure()
    plotted = False
    for i, s in enumerate(strats):
        t_ds, eq_ds = s.get("t_ds"), s.get("eq_ds")
        if t_ds is None or eq_ds is None or len(t_ds) == 0:
            continue
        t_dates = pd.to_datetime(t_ds.astype("int64"), unit="us")
        fig.add_trace(go.Scatter(
            x=t_dates, y=eq_ds, mode="lines", name=s["name"],
            line=dict(color=_EQUITY_COLORS[i % len(_EQUITY_COLORS)], width=1.5),
        ))
        plotted = True
    if not plotted:
        return empty_figure("Keine Equity-Daten")
    fig.add_hline(y=0, line_color=_C_LINE, line_width=1)
    style_equity(fig, height=300, legend=True)
    return fig


def _allocation_figure(non_leg: list) -> go.Figure:
    if not non_leg:
        return empty_figure("Keine Allokationsdaten")
    names = [s["name"] for s in non_leg]
    values = [float(s.get("net_pnl", 0.0)) for s in non_leg]
    colors = [_tone(v) for v in values]
    fig = go.Figure(go.Bar(x=names, y=values, marker_color=colors))
    style_equity(fig, height=220, legend=False)
    return fig


def _rolling_by_strategy(strats: list, targets: dict) -> dict:
    """I/O: rollierende Live-Paper-Performance je paper/deployed-Strategie —
    Grundlage für RANK-Spalte + paper<->deployed Auto-Flip in _strategy_table()."""
    from src.view.gates import collect_live_rolling
    by_name = {s["name"]: s for s in strats if s.get("role") != "leg"}
    return collect_live_rolling(
        strats=by_name, window_days=targets["deployment_transition"]["window_days"])


def _strategy_table(strats: list, *, targets: dict,
                    rolling_by_strategy: "dict | None" = None) -> "dash_table.DataTable":
    from src.view.gates import recommend_promotion
    rolling_by_strategy = rolling_by_strategy or {}
    deploy_targets = targets["deployment_transition"]
    rows = []
    for s in strats:
        rolling = rolling_by_strategy.get(s["name"])
        rec = recommend_promotion(view=s, targets=targets, rolling=rolling)

        status = rec["current"]
        promotion_label = f"→ {rec['recommended'].upper()}" if rec["recommended"] else "—"
        # paper<->deployed wird bei auto_apply sofort geschrieben (gleicher
        # Pfad wie das manuelle Dropdown) — candidate/validated bleiben
        # reine Empfehlung, der Mensch bestätigt über das Dropdown.
        if rec["recommended"] and rec["current"] in ("paper", "deployed") \
                and deploy_targets["auto_apply"]:
            if _persist_status(name=s["name"], status=rec["recommended"]):
                status = rec["recommended"]
                promotion_label = f"⚡ AUTO → {rec['recommended'].upper()}"

        score = float(s.get("sharpe", 0.0))
        if rolling and rolling.get("n_trades", 0) >= deploy_targets["min_trades"]:
            score = rolling["sharpe"]

        rows.append({
            "name":      s["name"],
            "role":      s.get("role", ""),
            "status":    status.upper(),
            "promotion": promotion_label,
            "score":     round(score, 2),
            "sharpe":    round(float(s.get("sharpe", 0.0)), 2),
            "win_rate":  round(float(s.get("win_rate", 0.0)), 1),
            "pf":        round(float(s.get("pf", 0.0)), 2),
            "max_dd":    round(float(s.get("max_dd", 0.0)), 1),
            "net_pnl":   round(float(s.get("net_pnl", 0.0)), 0),
            "n_trades":  s.get("n_trades", 0),
        })
    from src.view.gates import STRATEGY_STATUSES
    return dash_table.DataTable(
        id="wallet-strategy-table",
        editable=False,
        # STATUS ist als einzige Zelle editierbar — Dropdown schreibt via
        # apply_status_change() in die meta.json des letzten Runs (M4-Hook).
        dropdown={"status": {"options": [
            {"label": s.upper(), "value": s.upper()} for s in STRATEGY_STATUSES
        ]}},
        columns=[
            {"name": "STRATEGIE",  "id": "name",      "type": "text"},
            {"name": "ROLLE",      "id": "role",      "type": "text"},
            {"name": "STATUS",     "id": "status",    "type": "text",
             "presentation": "dropdown", "editable": True},
            {"name": "EMPFEHLUNG", "id": "promotion", "type": "text"},
            {"name": "RANK",          "id": "score",    "type": "numeric", "format": {"specifier": ".2f"}},
            # BT-Präfix: diese Spalten sind IMMER Backtest-Metriken, auch bei
            # deployed-Strategien — Live-Performance steht separat im LIVE-Modus.
            {"name": "BT SHARPE",     "id": "sharpe",   "type": "numeric", "format": {"specifier": ".2f"}},
            {"name": "BT WIN RATE %", "id": "win_rate", "type": "numeric", "format": {"specifier": ".1f"}},
            {"name": "BT PF",         "id": "pf",       "type": "numeric", "format": {"specifier": ".2f"}},
            {"name": "BT MAX DD %",   "id": "max_dd",   "type": "numeric", "format": {"specifier": ".1f"}},
            {"name": "BT NET PNL",    "id": "net_pnl",  "type": "numeric", "format": {"specifier": ",.0f"}},
            {"name": "BT TRADES",     "id": "n_trades", "type": "numeric"},
        ],
        data=rows,
        sort_action="native",
        sort_by=[{"column_id": "score", "direction": "desc"}],
        style_cell=_CELL,
        style_data={"cursor": "pointer"},
        style_header=_HEADER,
        style_data_conditional=[
            {"if": {"column_id": ["name", "role", "status", "promotion"]},
             "textAlign": "left"},
            {"if": {"filter_query": "{sharpe} < 0"}, "color": _C_RED},
            {"if": {"filter_query": '{promotion} != "—"', "column_id": "promotion"},
             "color": _C_GREEN},
        ],
        style_header_conditional=[
            {"if": {"column_id": ["name", "role", "status", "promotion"]},
             "textAlign": "left"},
        ],
        style_table={"width": "100%"},
    )


def _persist_status(*, name: str, status: str) -> bool:
    """Schreibt einen Strategie-Status auf den letzten Run — von der
    manuellen Dropdown-Änderung (apply_status_change) und vom paper<->live
    Auto-Flip (_strategy_table) genutzt."""
    from pathlib import Path
    import src.view.result_store as result_store

    run_directory = result_store.latest_run_directory(results_root=Path("results"))
    if run_directory is None:
        return False
    try:
        result_store.set_strategy_status(
            run_directory=run_directory, strategy_name=name, status=status)
    except ValueError:
        _log.warning("Status-Änderung abgelehnt: %s → %s", name, status, exc_info=True)
        return False
    return True


def apply_status_change(*, rows: list, previous_rows: list) -> "str | None":
    """Diff der STATUS-Spalte (Dropdown-Edit) → _persist_status auf dem
    letzten Run. Rückgabe: Feedback-Text oder None wenn nichts geändert."""
    for new_row, old_row in zip(rows or [], previous_rows or []):
        if new_row.get("name") != old_row.get("name"):
            continue
        new_status = str(new_row.get("status", "")).lower()
        old_status = str(old_row.get("status", "")).lower()
        if new_status == old_status or not new_status:
            continue
        if not _persist_status(name=new_row["name"], status=new_status):
            return None
        return f"{new_row['name']} → {new_status}"
    return None


def register_wallet_callbacks(app) -> None:
    """Tabellen-Klick: Zeile in der Strategie-Tabelle wählt die Strategie
    und springt nach ANALYSE — gleiche Semantik wie der Sidebar-Klick.
    Dropdown-Edit der STATUS-Spalte persistiert den Strategie-Status."""
    from dash import Input, Output, State, no_update

    @app.callback(
        Output("wallet-status-feedback", "children"),
        Input("wallet-strategy-table", "data_timestamp"),
        State("wallet-strategy-table", "data"),
        State("wallet-strategy-table", "data_previous"),
        prevent_initial_call=True,
    )
    def _apply_status_edit(_timestamp, rows, previous_rows):
        if not rows or not previous_rows:
            return no_update
        feedback = apply_status_change(rows=rows, previous_rows=previous_rows)
        return feedback if feedback is not None else no_update

    @app.callback(
        Output("v3-selected-strategy", "data", allow_duplicate=True),
        Output("v3-active-tab", "data", allow_duplicate=True),
        Input("wallet-strategy-table", "active_cell"),
        State("wallet-strategy-table", "derived_viewport_data"),
        prevent_initial_call=True,
    )
    def _select_wallet_row(active_cell, viewport_rows):
        # derived_viewport_data spiegelt die SORTIERTE Ansicht — active_cell
        # ["row"] indiziert dort hinein, nicht in die Original-Reihenfolge.
        if not active_cell:
            return no_update, no_update
        rows = viewport_rows or []
        row = active_cell.get("row")
        if row is None or not 0 <= row < len(rows):
            return no_update, no_update
        name = rows[row].get("name")
        if not name:
            return no_update, no_update
        return name, "analyse"


def _trades_table(strats: list) -> html.Div:
    rows: list[dict] = []
    for s in strats:
        tlog = s.get("tlog")
        if tlog is None or tlog.is_empty():
            continue
        for row in tlog.tail(20).iter_rows(named=True):
            rows.append({
                "strategy": s["name"],
                "entry_idx": row.get("entry_idx"),
                "direction": "LONG" if row.get("direction") == 1 else "SHORT",
                "pnl": round(float(row.get("pnl", 0.0)), 2),
                "exit_reason": _EXIT_MAP.get(row.get("exit_reason"), str(row.get("exit_reason"))),
            })
    if not rows:
        return html.Div(
            "(keine Trades)", id="wallet-trades-table",
            style={"color": _C_GRAY, "fontSize": _FS_SM, "padding": "12px"},
        )
    rows = rows[-20:]
    return dash_table.DataTable(
        id="wallet-trades-table",
        columns=[
            {"name": "STRATEGIE",   "id": "strategy",    "type": "text"},
            {"name": "ENTRY IDX",   "id": "entry_idx",   "type": "numeric"},
            {"name": "RICHTUNG",    "id": "direction",   "type": "text"},
            {"name": "PNL",         "id": "pnl",         "type": "numeric", "format": {"specifier": ",.2f"}},
            {"name": "EXIT",        "id": "exit_reason", "type": "text"},
        ],
        data=rows,
        style_cell=_CELL,
        style_header=_HEADER,
        style_data_conditional=[
            {"if": {"column_id": ["strategy", "direction", "exit_reason"]}, "textAlign": "left"},
            {"if": {"filter_query": "{pnl} < 0"}, "color": _C_RED},
            {"if": {"filter_query": "{pnl} >= 0"}, "color": _C_GREEN},
        ],
        style_header_conditional=[
            {"if": {"column_id": ["strategy", "direction", "exit_reason"]}, "textAlign": "left"},
        ],
        style_table={"width": "100%"},
    )
