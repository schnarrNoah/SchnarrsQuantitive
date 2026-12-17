"""
tabs/live_trades.py — TRADES-Tab des LIVE-Modes (M6): Tabelle aller
Live-Test-Trades (alle Strategien, neueste zuerst), 5-s-Refresh.
"""
from __future__ import annotations

from dash import Input, Output, dash_table, dcc, html
import polars as pl

from src.core.log import get_logger
from src.live.results import load_live_trades
from src.view.theme import (
    C_GRAY as _C_GRAY, C_LINE as _C_LINE, C_TEXT as _C_TEXT,
    FONT as _FONT, FS_SM as _FS_SM,
)

_log = get_logger("view.tabs.live_trades")

_POLL_INTERVAL_MS = 5000

_COLUMNS = [
    {"name": "ENTRY (UTC)", "id": "entry_t"},
    {"name": "EXIT (UTC)",  "id": "exit_t"},
    {"name": "STRATEGIE",   "id": "strategy"},
    {"name": "LEG",         "id": "leg"},
    {"name": "RICHTUNG",    "id": "direction"},
    {"name": "ENTRY",       "id": "entry_price"},
    {"name": "EXIT",        "id": "exit_price"},
    {"name": "PNL",         "id": "pnl"},
    {"name": "EXIT-GRUND",  "id": "exit_reason"},
]

_TABLE_STYLE = dict(
    style_table={"overflowX": "auto"},
    style_header={"background": "#141414", "color": _C_GRAY,
                  "fontFamily": _FONT, "fontSize": "10px",
                  "letterSpacing": "0.08em",
                  "border": f"1px solid {_C_LINE}"},
    style_cell={"background": "#0f0f0f", "color": _C_TEXT,
                "fontFamily": _FONT, "fontSize": _FS_SM,
                "border": f"1px solid {_C_LINE}", "padding": "6px 10px",
                "textAlign": "right"},
    style_data_conditional=[
        {"if": {"filter_query": "{pnl} < 0", "column_id": "pnl"},
         "color": "#e05c5c"},
        {"if": {"filter_query": "{pnl} >= 0", "column_id": "pnl"},
         "color": "#4caf7d"},
    ],
)


def live_trades_layout() -> html.Div:
    return html.Div([
        html.Div("LIVE-TRADES  ·  ALLE STRATEGIEN", style={
            "fontSize": _FS_SM, "color": _C_GRAY,
            "letterSpacing": "0.08em", "marginBottom": "10px"}),
        dash_table.DataTable(
            id="v3-live-trades-table",
            columns=_COLUMNS, data=[], page_size=25,
            sort_action="native", **_TABLE_STYLE,
        ),
        dcc.Interval(id="v3-live-trades-poll", interval=_POLL_INTERVAL_MS),
    ])


def trades_table_rows(*, trades: pl.DataFrame) -> list[dict]:
    """Formatiert Live-Trades für die DataTable (neueste zuerst)."""
    if trades.is_empty():
        return []
    present = [c["id"] for c in _COLUMNS if c["id"] in trades.columns]
    formatted = trades.select(present)
    for column in ("entry_t", "exit_t"):
        if column in formatted.columns:
            formatted = formatted.with_columns(
                pl.col(column).dt.strftime("%Y-%m-%d %H:%M").alias(column))
    if "direction" in formatted.columns:
        formatted = formatted.with_columns(
            pl.when(pl.col("direction") == 1).then(pl.lit("LONG"))
              .otherwise(pl.lit("SHORT")).alias("direction"))
    for column in ("entry_price", "exit_price", "pnl"):
        if column in formatted.columns:
            formatted = formatted.with_columns(
                pl.col(column).round(2).alias(column))
    return formatted.to_dicts()


def register_live_trades_callbacks(app) -> None:
    @app.callback(
        Output("v3-live-trades-table", "data"),
        Input("v3-live-trades-poll", "n_intervals"),
        Input("v3-live-selected-leg", "data"),
    )
    def _refresh_trades(_tick, selected_leg):
        strategy = selected_leg.get("strategy") if selected_leg else None
        try:
            return trades_table_rows(
                trades=load_live_trades(strategy_name=strategy))
        except Exception:
            _log.warning("Live-Trades-Refresh fehlgeschlagen.", exc_info=True)
            return []
