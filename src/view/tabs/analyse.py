from __future__ import annotations

from dash import html

from src.view.theme import branding_placeholder


def analyse_layout(strats: dict, *, strategy_name: "str | None" = None) -> html.Div:
    if not strats:
        return branding_placeholder(message="Kein Run geladen — RUN starten")
    if strategy_name is None or strategy_name not in strats:
        return branding_placeholder(message="Strategie in der Sidebar wählen")
    try:
        from src.view.chart_builder import ChartBuilder
        builder = ChartBuilder(list(strats.values()))
        return builder.tab_analyse_content(strategy_name)
    except Exception as e:
        return html.Div(
            f"Keine Backtest-Daten verfügbar. ({e})",
            style={"color": "#666", "fontFamily": "'JetBrains Mono', monospace", "padding": "40px"},
        )
