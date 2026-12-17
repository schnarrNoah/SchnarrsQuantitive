"""
theme.py — Gemeinsame Plotly-Design-Konstanten und Style-Helfer.

Drei Paletten:
  analytics  — #0f0f0f BG  (webviewer_v2 Analyse-Charts, Prozent-Achse)
  equity     — #0d1117 BG  (Performance-Panel, Equity-Kurven)
  trade      — #080b0d BG  (Trade-Detail, WFO-Charts, goldene Achsenticks)
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import html

from src.view.metrics import _SPIKE


def to_pct_return(arr, reference: float) -> np.ndarray:
    """Normalisiert eine Equity-Kurve auf prozentuale Rendite ab `reference`."""
    return (np.asarray(arr, dtype=np.float64) / reference - 1.0) * 100.0

# ── Farbkonstanten ─────────────────────────────────────────────────────────────

BG_ANALYTICS   = "#0f0f0f"
GRID_ANALYTICS = "#2a2a2a"
FONT_ANALYTICS = "#8a8a8a"

BG_EQUITY      = "#0d1117"
GRID_EQUITY    = "#1e2736"
FONT_EQUITY    = "#8b949e"

BG_TRADE       = "#080b0d"
GRID_TRADE     = "#0f1215"

FONT        = "'JetBrains Mono', monospace"
TICK_GOLD   = "#c8a84b"
AX_TICK     = dict(color=TICK_GOLD, size=9, family="JetBrains Mono, monospace")

# ── UI-Farben (Dashboard-Widgets, Labels, Status) ─────────────────────────────

C_GREEN  = "#4caf7d"
C_RED    = "#e05c5c"
C_ORANGE = "#ffaa00"
C_GRAY   = "#8a8a8a"
C_LINE   = "#2a2a2a"
C_TEXT   = "#cccccc"
C_GOLD   = "#c8a84b"
C_YELLOW = "#d4a843"
# Vor-Code-Stufen des Lifecycle-Modells (gates.LIFECYCLE_STAGES) — eigene,
# zur bestehenden Palette passende Akzentfarben, damit jede Stufe in
# SIDEBAR_STATUS_COLORS eine eindeutige Farbe behält (siehe
# tests/view/test_sidebar_consistency.py::…colors_known_statuses_distinctly).
C_BLUE   = "#5b8dd6"
C_TEAL   = "#4aa8a0"
C_PURPLE = "#9370c8"

C_BG       = BG_ANALYTICS   # Haupt-Hintergrund der Dashboards
C_INPUT_BG = "#1a1a1a"      # Eingabefelder
C_MODAL_BG = "#161616"      # Modals / Karten
C_LOG_BG   = "#0a0a0a"      # Log-/Terminal-Flächen
C_SURFACE  = "#141414"      # Panels (Editor, Config)
C_MUTED    = "#666666"      # abgeschwächter Text / Labels

EQUITY_COLORS = ["#4caf7d", "#00aaff", "#ffaa00", "#cc88ff", "#ff9944", "#e05c5c"]
FS       = "14px"
FS_SM    = "11px"


def empty_figure(message: str = "Keine Daten") -> go.Figure:
    """Leere Plotly-Figure mit zentrierter Fehlermeldung — statt go.Figure()."""
    fig = go.Figure()
    fig.update_layout(
        paper_bgcolor=BG_ANALYTICS,
        plot_bgcolor=BG_ANALYTICS,
        margin=dict(l=0, r=0, t=0, b=0),
        annotations=[dict(
            text=message,
            x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False,
            font=dict(color=FONT_ANALYTICS, size=12, family=FONT),
        )],
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


# ── Style-Helfer ───────────────────────────────────────────────────────────────

def style_analytics(fig: go.Figure, *, height: int, legend: bool = False) -> None:
    """Analytics-Palette: #0f0f0f BG, Prozent-Achse, JetBrains-Font."""
    fig.update_layout(
        paper_bgcolor=BG_ANALYTICS,
        plot_bgcolor=BG_ANALYTICS,
        font=dict(family=FONT, size=11, color=FONT_ANALYTICS),
        margin=dict(l=50, r=20, t=20, b=40),
        height=height,
        showlegend=legend,
        legend=dict(
            bgcolor=BG_ANALYTICS, bordercolor=GRID_ANALYTICS, borderwidth=1,
            font=dict(size=11), orientation="h", x=0, y=1.12,
        ) if legend else {},
    )
    fig.update_xaxes(gridcolor=GRID_ANALYTICS, showgrid=True, zeroline=False)
    fig.update_yaxes(gridcolor=GRID_ANALYTICS, showgrid=True, zeroline=False, ticksuffix=" %")


def style_equity(fig: go.Figure, *, height: int, legend: bool = False) -> None:
    """Equity-Panel-Palette: #0d1117 BG, hovermode=x unified."""
    fig.update_layout(
        height=height,
        margin=dict(t=8, b=0, l=0, r=0),
        paper_bgcolor=BG_EQUITY,
        plot_bgcolor=BG_EQUITY,
        font=dict(color=FONT_EQUITY, size=10),
        hovermode="x unified",
        showlegend=legend,
    )
    fig.update_xaxes(showgrid=False, color=FONT_EQUITY, zeroline=False, **_SPIKE)
    fig.update_yaxes(gridcolor=GRID_EQUITY, color=FONT_EQUITY, zeroline=False, side="right", **_SPIKE)


def style_dark(
    fig: go.Figure,
    *,
    height: int,
    margin: dict | None = None,
    hovermode: str = "x",
    legend: bool = False,
) -> None:
    """Dark-Palette für Stats/Analyse-Charts: #080b0d BG, keine gold Ticks."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=margin or dict(t=4, b=0, l=0, r=0),
        paper_bgcolor=BG_TRADE,
        plot_bgcolor=BG_TRADE,
        hovermode=hovermode,
        showlegend=legend,
    )
    fig.update_xaxes(gridcolor=GRID_TRADE, zeroline=False, **_SPIKE)
    fig.update_yaxes(gridcolor=GRID_TRADE, zeroline=False, **_SPIKE)


def style_trade(
    fig: go.Figure,
    *,
    title: str = "",
    height: int = 380,
    n_rows: int = 1,
) -> None:
    """Trade-Detail-Palette: #080b0d BG, goldene Achsenticks, pan-Modus."""
    fig.update_layout(
        template="plotly_dark",
        height=height * n_rows,
        title=dict(
            text=title, font=dict(size=10, color="#444c5c"),
            x=0.005, xanchor="left",
        ) if title else {},
        paper_bgcolor=BG_TRADE,
        plot_bgcolor=BG_TRADE,
        margin=dict(t=24 if title else 4, b=30, l=60, r=100),
        dragmode="pan",
        hovermode="x",
        showlegend=False,
    )
    fig.update_xaxes(
        gridcolor=GRID_TRADE, zeroline=False,
        tickfont=AX_TICK, tickcolor=TICK_GOLD,
        linecolor="#1e2228", rangeslider_visible=False, **_SPIKE,
    )
    fig.update_yaxes(
        gridcolor=GRID_TRADE, zeroline=False,
        tickfont=AX_TICK, tickcolor=TICK_GOLD,
        linecolor="#1e2228", fixedrange=False, side="right", **_SPIKE,
    )


def branding_placeholder(*, message: "str | None" = None) -> "html.Div":
    """Zentrales SCS-Wortzeichen für 'nichts ausgewählt'-Zustände — ersetzt
    stille Default-Auswahlen (z.B. 'erste Strategie') durch einen expliziten
    Leerzustand, konsistent über alle Tabs hinweg."""
    children = [html.Div("SCS", className="scs-placeholder-mark")]
    if message:
        children.append(html.Div(message, className="scs-placeholder-message"))
    return html.Div(children, className="scs-placeholder")
