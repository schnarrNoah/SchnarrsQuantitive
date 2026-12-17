"""
tabs/live_analyse.py — ANALYSE-Tab des LIVE-Modes (M6): Live-Metriken,
Equity-Kurve und Runner-Status, alle 5 s aus results/live/ neu gelesen.
Berechnung liegt in src/live/stats.py, Datenzugriff in src/live/results.py.

Zusätzlich eine Strategie-Vergleichstabelle (STATUS/RANK/EMPFEHLUNG wie im
Wallet, plus rollierende Live-Fenster-Metriken statt Backtest-Werten) — die
"Live-Wallet"-Übersicht, unabhängig vom Backtest-fokussierten Portfolio-
Wallet. Read-only: der Auto-Write-Pfad für paper<->deployed liegt allein in
wallet.py, damit es nur eine Schreibstelle gibt.
"""
from __future__ import annotations

from dash import Input, Output, dash_table, dcc, html
import plotly.graph_objects as go

import polars as pl

from src.core.log import get_logger
from src.live.decay import expected_band, rolling_window_stats
from src.live.results import load_live_status, load_live_trades
from src.live.stats import live_equity_points, live_metrics
from src.view.gates import recommend_promotion, resolve_gate_targets
from src.view.theme import (
    C_BG as _C_BG, C_GRAY as _C_GRAY, C_GREEN as _C_GREEN, C_LINE as _C_LINE,
    C_RED as _C_RED, C_TEXT as _C_TEXT,
    FONT as _FONT, FS as _FS, FS_SM as _FS_SM,
    empty_figure, style_equity,
)

_log = get_logger("view.tabs.live_analyse")

_POLL_INTERVAL_MS = 5000

_CARD_STYLE = {
    "border": f"1px solid {_C_LINE}", "padding": "12px 18px",
    "minWidth": "150px", "background": "#141414",
}
_CARD_LABEL = {"fontFamily": _FONT, "fontSize": "10px", "color": _C_GRAY,
               "letterSpacing": "0.1em", "marginBottom": "6px"}
_CARD_VALUE = {"fontFamily": _FONT, "fontSize": _FS, "color": _C_TEXT}

_STATUS_STYLE = {"fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_GRAY,
                 "marginBottom": "14px"}

_TABLE_CELL = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "backgroundColor": _C_BG, "color": _C_TEXT,
    "border": f"1px solid {_C_LINE}", "padding": "6px 10px", "textAlign": "right",
}
_TABLE_HEADER = {**_TABLE_CELL, "color": _C_GRAY, "fontWeight": "600",
                 "borderBottom": f"1px solid {_C_GRAY}"}


def live_analyse_layout() -> html.Div:
    return html.Div([
        html.Div("", id="v3-live-analyse-status", style=_STATUS_STYLE),
        html.Div(id="v3-live-analyse-metrics",
                 style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                        "marginBottom": "20px"}),
        html.Div("STRATEGIEN  ·  LIVE-FENSTER", style={
            "fontSize": _FS_SM, "color": _C_GRAY,
            "letterSpacing": "0.08em", "margin": "8px 0"}),
        dash_table.DataTable(
            id="v3-live-strategy-table",
            columns=[
                {"name": "STRATEGIE",       "id": "name",          "type": "text"},
                {"name": "STATUS",          "id": "status",        "type": "text"},
                {"name": "EMPFEHLUNG",      "id": "promotion",     "type": "text"},
                {"name": "RANK",            "id": "score",         "type": "numeric", "format": {"specifier": ".2f"}},
                {"name": "LIVE PNL",        "id": "live_pnl",      "type": "numeric", "format": {"specifier": ",.0f"}},
                {"name": "LIVE WIN RATE %", "id": "live_win_rate", "type": "numeric", "format": {"specifier": ".1f"}},
                {"name": "LIVE SHARPE",     "id": "live_sharpe",   "type": "numeric", "format": {"specifier": ".2f"}},
                {"name": "TRADES",          "id": "n_trades",      "type": "numeric"},
            ],
            data=[],
            sort_action="native",
            sort_by=[{"column_id": "score", "direction": "desc"}],
            style_cell=_TABLE_CELL,
            style_header=_TABLE_HEADER,
            style_data_conditional=[
                {"if": {"column_id": ["name", "status", "promotion"]}, "textAlign": "left"},
                {"if": {"filter_query": "{live_pnl} < 0"}, "color": _C_RED},
            ],
            style_header_conditional=[
                {"if": {"column_id": ["name", "status", "promotion"]}, "textAlign": "left"},
            ],
            style_table={"width": "100%", "marginBottom": "20px"},
        ),
        html.Div("LIVE-EQUITY", style={
            "fontSize": _FS_SM, "color": _C_GRAY,
            "letterSpacing": "0.08em", "margin": "8px 0"}),
        dcc.Graph(id="v3-live-analyse-equity",
                  figure=empty_figure("Noch keine Live-Trades"),
                  config={"displayModeBar": False}),
        html.Div("ERWARTUNGSBAND  ·  CPCV-OOS (5/50/95%)  ·  X = TRADE-INDEX",
                 style={"fontSize": _FS_SM, "color": _C_GRAY,
                        "letterSpacing": "0.08em", "margin": "20px 0 8px"}),
        dcc.Graph(id="v3-live-analyse-band",
                  figure=empty_figure("Kein CPCV-Band"),
                  config={"displayModeBar": False}),
        dcc.Interval(id="v3-live-analyse-poll", interval=_POLL_INTERVAL_MS),
    ])


def _strategy_rows(strats: "dict | None") -> list[dict]:
    """Alle Nicht-Leg-Strategien mit STATUS/RANK/EMPFEHLUNG (wie Wallet)
    plus rollierender Live-Performance (letztes Fenster) — unabhängig vom
    Backtest, nur aus results/live/. Read-only: kein Auto-Write (der Pfad
    dafür liegt in wallet.py, damit es nur eine Schreibstelle gibt)."""
    import src.config.config as cfg
    targets = resolve_gate_targets(config=getattr(cfg, "_data", {}) or {})
    dt = targets["deployment_transition"]

    rows = []
    for name, view in sorted((strats or {}).items()):
        if view.get("role") == "leg":
            continue
        try:
            rolling = rolling_window_stats(
                live_trades=load_live_trades(strategy_name=name),
                window_days=dt["window_days"])
        except Exception:
            rolling = {"n_trades": 0, "pnl": 0.0, "win_rate": 0.0, "sharpe": 0.0,
                      "window_days": dt["window_days"]}
        rec = recommend_promotion(view=view, targets=targets, rolling=rolling)
        score = rolling["sharpe"] if rolling["n_trades"] >= dt["min_trades"] \
                else float(view.get("sharpe", 0.0))
        rows.append({
            "name":          name,
            "status":        rec["current"].upper(),
            "promotion":     f"→ {rec['recommended'].upper()}" if rec["recommended"] else "—",
            "score":         round(score, 2),
            "live_pnl":      round(rolling["pnl"], 0),
            "live_win_rate": round(rolling["win_rate"], 1),
            "live_sharpe":   round(rolling["sharpe"], 2),
            "n_trades":      rolling["n_trades"],
        })
    return rows


def _metric_card(label: str, value: str, *, color: "str | None" = None) -> html.Div:
    value_style = {**_CARD_VALUE, "color": color} if color else _CARD_VALUE
    return html.Div([
        html.Div(label, style=_CARD_LABEL),
        html.Div(value, style=value_style),
    ], style=_CARD_STYLE)


def _initial_balance_per_strategy() -> float:
    """Metrik-Basis = Paper-Kapital des Live-Tests (live.paper.balance,
    erbt aus backtest:), geteilt durch die aktiven Strategien — dieselbe
    Aufteilung wie in build_live_strategies."""
    try:
        import src.config.config as cfg
        n_active = sum(1 for s in cfg.ACTIVE_STRATEGIES if s.get("active", False))
        balance = float(cfg.LIVE_CONFIG["paper"]["balance"])
        return balance / n_active if n_active else balance
    except Exception:
        return 10_000.0


def _equity_figure(points) -> go.Figure:
    if points.is_empty():
        return empty_figure("Noch keine Live-Trades")
    fig = go.Figure(go.Scatter(
        x=points["t"].to_list(), y=points["equity"].to_list(),
        mode="lines+markers", line=dict(color=_C_GREEN, width=1.5),
        marker=dict(size=4), showlegend=False,
        hovertemplate="%{y:,.2f}<extra></extra>",
    ))
    style_equity(fig, height=340)
    return fig


def band_figure(*, band: dict, live_trades: pl.DataFrame) -> go.Figure:
    """M7: CPCV-Erwartungsband (5/50/95-Perzentil der kumulierten OOS-PnL)
    über den Trade-Index, Live-Equity als Linie darüber. Ohne Band →
    Hinweis, den Backtest mit cpcv.enabled neu auszuführen."""
    if not band or not band.get("trade_index"):
        return empty_figure(
            "Kein CPCV-Band — Backtest mit validation.cpcv.enabled: true "
            "neu ausführen (RUN)")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=band["trade_index"], y=band["q95"], mode="lines",
        line=dict(color=_C_LINE, width=0.5), showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=band["trade_index"], y=band["q05"], mode="lines",
        line=dict(color=_C_LINE, width=0.5), fill="tonexty",
        fillcolor="rgba(76, 175, 125, 0.10)", showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=band["trade_index"], y=band["q50"], mode="lines",
        line=dict(color=_C_GRAY, width=1, dash="dash"), showlegend=False,
        hovertemplate="Median %{y:,.2f}<extra></extra>",
    ))
    if live_trades is not None and not live_trades.is_empty() \
            and "pnl" in live_trades.columns:
        ordered = live_trades.sort("exit_t") if "exit_t" in live_trades.columns \
                  else live_trades
        cumulative = ordered["pnl"].cast(pl.Float64).cum_sum().to_list()
        fig.add_trace(go.Scatter(
            x=list(range(1, len(cumulative) + 1)), y=cumulative,
            mode="lines+markers", line=dict(color=_C_GREEN, width=1.8),
            marker=dict(size=4), showlegend=False,
            hovertemplate="Live %{y:,.2f}<extra></extra>",
        ))
    style_equity(fig, height=300)
    fig.update_yaxes(gridcolor=_C_LINE)
    return fig


def _status_text(status: "dict | None", strategy: "str | None") -> str:
    if status is None:
        return "Runner-Status: kein status.json — Live-Test noch nicht gestartet."
    parts = [f"Läuft seit {status.get('started_at', '?')} UTC"]
    symbols = status.get("symbols") or {}
    if symbols:
        parts.append("Letzte Kerze: " + ", ".join(
            f"{s} {t}" for s, t in sorted(symbols.items())))
    errors = [f"{name}: {info['error']}"
              for name, info in (status.get("strategies") or {}).items()
              if info.get("error")]
    if errors:
        parts.append("FEHLER — " + " · ".join(errors))
    if strategy:
        parts.append(f"Filter: {strategy}")
    return "  ·  ".join(parts)


def _cpcv_for_strategy(strats: "dict | None", strategy: "str | None"):
    """CPCV-Artefakt des gewählten (oder ersten Portfolio-) StratViews."""
    if not strats:
        return None
    if strategy is not None:
        view = strats.get(strategy)
        return view.get("cpcv") if view else None
    for view in strats.values():
        if view.get("role") != "leg" and view.get("cpcv"):
            return view["cpcv"]
    return None


def register_live_analyse_callbacks(app, strats: "dict | None" = None) -> None:
    @app.callback(
        Output("v3-live-analyse-metrics", "children"),
        Output("v3-live-analyse-equity",  "figure"),
        Output("v3-live-analyse-band",    "figure"),
        Output("v3-live-analyse-status",  "children"),
        Output("v3-live-strategy-table",  "data"),
        Input("v3-live-analyse-poll",  "n_intervals"),
        Input("v3-live-selected-leg",  "data"),
    )
    def _refresh_analyse(_tick, selected_leg):
        strategy = selected_leg.get("strategy") if selected_leg else None
        try:
            trades = load_live_trades(strategy_name=strategy)
            metrics = live_metrics(trades=trades,
                                   initial_balance=_initial_balance_per_strategy())
            figure = _equity_figure(live_equity_points(trades=trades))
            band = expected_band(
                cpcv_result=_cpcv_for_strategy(strats, strategy))
            band_fig = band_figure(band=band, live_trades=trades)
            status = _status_text(load_live_status(), strategy)
            table_rows = _strategy_rows(strats)
        except Exception:
            _log.warning("Live-Analyse-Refresh fehlgeschlagen.", exc_info=True)
            return ([], empty_figure("Fehler beim Lesen von results/live/"),
                    empty_figure("Kein CPCV-Band"), "", [])

        pnl_color = _C_GREEN if metrics["total_pnl"] >= 0 else _C_RED
        cards = [
            _metric_card("TRADES", str(metrics["n_trades"])),
            _metric_card("WIN-RATE", f"{metrics['win_rate'] * 100:.1f} %"),
            _metric_card("PNL GESAMT", f"{metrics['total_pnl']:,.2f}",
                         color=pnl_color),
            _metric_card("Ø PNL / TRADE", f"{metrics['avg_pnl']:,.2f}"),
            _metric_card("MAX DRAWDOWN", f"{metrics['max_drawdown_percent']:.2f} %"),
            _metric_card("TRADE-SHARPE", f"{metrics['trade_sharpe']:.2f}"),
        ]
        return cards, figure, band_fig, status, table_rows
