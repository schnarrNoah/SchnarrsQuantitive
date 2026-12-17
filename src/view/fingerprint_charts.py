"""
Plotly-Charts für MarketFingerprint-Reports.

Zwei Charts:
  ranked_contexts(report)     — Alle Kontexte nach Relative-Score sortiert
  surface3d_expectancy(report) — 3D Expectancy Surface: Z = WR*(Payoff+1)-1
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.research.market_fingerprint import FingerprintReport
from src.view.theme import (
    BG_ANALYTICS as _BG, GRID_ANALYTICS as _GRID, empty_figure,
    C_TEXT as _TEXT, C_GRAY as _SUBTEXT,
    C_GOLD as _GOLD, C_GREEN as _GREEN, C_RED as _RED, C_YELLOW as _YELLOW,
)


def _relative_score(exp: float, baseline: float) -> float:
    """
    Wie viel besser/schlechter als Durchschnitt?
    Ergebnis: 0 = gleich wie Basis, +1 = doppelt so gut, -1 = doppelt so schlecht.
    """
    if abs(baseline) < 1e-9:
        return 0.0
    return (exp - baseline) / abs(baseline)


def _all_contexts(report: FingerprintReport) -> list[dict]:
    """Alle Dimensionen zusammengeführt, dedupliziert, mindestens 3 Trades."""
    seen: set[str] = set()
    rows: list[dict] = []
    sources = (
        report.by_combo, report.by_regime, report.by_session,
        report.by_weekday, report.by_direction,
        report.by_hour, report.by_exit, report.by_hmm,
    )
    for src in sources:
        for r in src:
            if r["label"] not in seen and r["n"] >= 3:
                seen.add(r["label"])
                rows.append(r)
    return rows


# ── Chart 1: Ranked Contexts ──────────────────────────────────────────────────

def ranked_contexts(report: FingerprintReport) -> go.Figure:
    """
    Horizontale Balken: alle Kontexte sortiert nach Relative Score vs Baseline.
    Baseline = gewichteter Durchschnitt der Regime-Dimensionen.

    Lesebeispiel: "+1.8×" bedeutet dieser Kontext perfornt 1.8× besser als dein
    Gesamtdurchschnitt. "−0.5×" bedeutet halb so gut.
    """
    rows = _all_contexts(report)
    if not rows:
        return empty_figure("Keine Kontext-Daten verfügbar")

    # Baseline: gewichteter Durchschnitt aller Kontexte nach N Trades
    total_n   = sum(r["n"] for r in rows)
    baseline  = sum(r["expectancy"] * r["n"] for r in rows) / total_n if total_n > 0 else 0.0

    # Relative Score berechnen, Rauschen ausblenden, sortieren
    enriched = []
    for r in rows:
        rs = _relative_score(r["expectancy"], baseline)
        enriched.append({**r, "rel_score": rs})
    enriched = [r for r in enriched if abs(r["rel_score"]) >= 0.3 and r["n"] >= 5]
    if not enriched:
        return empty_figure("Alle Kontexte unter Mindest-Schwelle (score < 0.3 oder n < 5)")
    enriched.sort(key=lambda x: x["rel_score"])

    # Nur die Extreme zeigen — ein Report kann 30+ Kontexte liefern, was den
    # Chart je nach Bildschirmgröße über die volle Seite sprengt. Bester/
    # schlechtester Rand ist ohnehin der informative Teil einer Ranking-
    # Grafik, die Mitte (nahe 0) ist Rauschen um den Durchschnitt.
    _MAX_CONTEXTS = 20
    if len(enriched) > _MAX_CONTEXTS:
        half = _MAX_CONTEXTS // 2
        enriched = enriched[:half] + enriched[-half:]

    labels  = [r["label"].replace("_", "-") for r in enriched]
    scores  = [r["rel_score"] for r in enriched]
    colors  = [_GREEN if s > 0 else _RED for s in scores]
    hover   = [
        f"<b>{r['label'].replace('_', '-')}</b><br>"
        f"Relative Score: {r['rel_score']:+.2f}×<br>"
        f"Win Rate: {r['win_rate']:.1%}<br>"
        f"Payoff: {r['payoff_ratio']:.2f}<br>"
        f"N Trades: {r['n']}"
        for r in enriched
    ]
    text_labels = [f"{s:+.1f}×" for s in scores]

    fig = go.Figure(go.Bar(
        x=scores,
        y=labels,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(width=0),
            opacity=0.85,
        ),
        text=text_labels,
        textposition="outside",
        textfont=dict(size=9, color=_TEXT),
        hovertext=hover,
        hoverinfo="text",
        showlegend=False,
    ))

    # Baseline-Linie bei 0
    fig.add_vline(x=0, line_color=_SUBTEXT, line_width=1)

    # Annotierung der Best/Worst
    if enriched:
        best  = enriched[-1]
        worst = enriched[0]
        for r, anchor in [(best, "left"), (worst, "right")]:
            fig.add_annotation(
                x=r["rel_score"],
                y=r["label"].replace("_", "-"),
                text=f"  {r['label'].replace('_', '-')}" if anchor == "left"
                     else f"{r['label'].replace('_', '-')}  ",
                showarrow=False,
                font=dict(size=9, color=_SUBTEXT),
                xanchor=anchor,
            )

    max_abs = max(abs(s) for s in scores) if scores else 1.0
    pad = max_abs * 0.25

    fig.update_layout(
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        font=dict(family="JetBrains Mono, monospace", size=11, color=_TEXT),
        margin=dict(l=160, r=60, t=40, b=24),
        height=max(240, len(labels) * 22 + 60),
        title=dict(
            text="KONTEXT-RANKING  —  Relative Score vs Durchschnitt",
            font=dict(size=11, color=_SUBTEXT),
            x=0,
        ),
        xaxis=dict(
            title=dict(
                text="Relative Score  (0 = Durchschnitt  |  +1× = doppelt so gut)",
                font=dict(size=9, color=_GOLD),
            ),
            range=[-max_abs - pad, max_abs + pad],
            showgrid=True, gridcolor=_GRID,
            zerolinecolor=_GRID,
            tickfont=dict(size=9, color=_GOLD),
            ticksuffix="×",
        ),
        yaxis=dict(
            tickfont=dict(size=9, color=_GOLD),
            automargin=True,
        ),
    )
    return fig


# ── Chart 2: Expectancy Surface ──────────────────────────────────────────────

def surface3d_expectancy(report: FingerprintReport) -> go.Figure:
    """
    3D Expectancy Surface: X = Win Rate %, Y = Payoff Ratio, Z = WR*(P+1)-1.
    Z folgt mathematisch aus X und Y — keine unabhängige dritte Dimension.

    Gelbe Kurve = Breakeven (Z=0): P = (1-WR)/WR.
    Punkte = Kontext-Labels, auf der Fläche platziert. Grün = Z>0, Rot = Z<0.
    """
    wr_vals = np.linspace(0.10, 0.90, 50)
    p_vals  = np.linspace(0.10, 6.00, 50)
    WR, P   = np.meshgrid(wr_vals, p_vals)
    Z_surf  = WR * (P + 1.0) - 1.0

    fig = go.Figure(go.Surface(
        x=wr_vals * 100,
        y=p_vals,
        z=Z_surf,
        opacity=0.35,
        colorscale=[[0, _RED], [0.5, "#1a1a1a"], [1, _GREEN]],
        cmid=0, cmin=-1, cmax=2,
        showscale=False,
        hoverinfo="skip",
    ))

    # Breakeven-Kurve bei Z=0: P = (1-WR)/WR
    be_wr  = np.linspace(0.15, 0.85, 60)
    be_p   = (1 - be_wr) / be_wr
    mask   = be_p <= 6.0
    fig.add_trace(go.Scatter3d(
        x=be_wr[mask] * 100,
        y=be_p[mask],
        z=np.zeros(int(mask.sum())),
        mode="lines",
        line=dict(color=_YELLOW, width=3),
        name="Breakeven",
        hoverinfo="skip",
        showlegend=True,
    ))

    # Kontext-Punkte auf der Fläche
    rows = _all_contexts(report)
    if rows:
        n_max  = max(r["n"] for r in rows)
        wr_pts = [r["win_rate"] * 100 for r in rows]
        p_pts  = [min(r["payoff_ratio"], 6.0) for r in rows]
        z_pts  = [r["win_rate"] * (min(r["payoff_ratio"], 6.0) + 1) - 1 for r in rows]
        sizes  = [max(4, min(14, int(r["n"] / n_max * 14))) for r in rows]
        colors = [_GREEN if z > 0 else _RED for z in z_pts]
        labels = [r["label"].replace("_", "-") for r in rows]
        hover  = [
            f"<b>{lbl}</b><br>Win Rate: {w:.1f}%<br>Payoff: {p:.2f}<br>"
            f"Expectancy (Z): {z:+.2f}<br>N Trades: {r['n']}"
            for lbl, w, p, z, r in zip(labels, wr_pts, p_pts, z_pts, rows)
        ]
        # Alle Punkte ohne Text — Hover reicht für Details
        fig.add_trace(go.Scatter3d(
            x=wr_pts, y=p_pts, z=z_pts,
            mode="markers",
            marker=dict(size=sizes, color=colors, opacity=0.95, line=dict(width=0)),
            hovertext=hover,
            hoverinfo="text",
            showlegend=False,
        ))
        # Besten + schlechtesten Kontext explizit beschriften
        best_i  = int(np.argmax(z_pts))
        worst_i = int(np.argmin(z_pts))
        for i, anchor in [(best_i, "bottom center"), (worst_i, "top center")]:
            fig.add_trace(go.Scatter3d(
                x=[wr_pts[i]], y=[p_pts[i]], z=[z_pts[i]],
                mode="markers+text",
                text=[labels[i]],
                textposition=anchor,
                textfont=dict(size=9, color=_GREEN if z_pts[i] > 0 else _RED),
                marker=dict(size=sizes[i] + 3, color=colors[i],
                            opacity=1.0, line=dict(width=1, color="#ffffff")),
                hovertext=[hover[i]],
                hoverinfo="text",
                showlegend=False,
            ))

    fig.update_layout(
        paper_bgcolor=_BG,
        font=dict(family="JetBrains Mono, monospace", size=10, color=_TEXT),
        margin=dict(l=0, r=0, t=40, b=0),
        height=480,
        title=dict(
            text="EXPECTANCY SURFACE  —  Z = WR × (Payoff + 1) − 1",
            font=dict(size=11, color=_SUBTEXT),
            x=0,
        ),
        scene=dict(
            bgcolor=_BG,
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8)),
            xaxis=dict(
                title=dict(text="Win Rate %", font=dict(color=_GOLD, size=9)),
                gridcolor=_GRID, showbackground=False,
                tickfont=dict(size=8, color=_GOLD),
            ),
            yaxis=dict(
                title=dict(text="Payoff Ratio", font=dict(color=_GOLD, size=9)),
                gridcolor=_GRID, showbackground=False,
                tickfont=dict(size=8, color=_GOLD),
            ),
            zaxis=dict(
                title=dict(text="Expectancy", font=dict(color=_GOLD, size=9)),
                gridcolor=_GRID, showbackground=False,
                tickfont=dict(size=8, color=_GOLD),
            ),
        ),
        legend=dict(font=dict(color=_SUBTEXT, size=9), bgcolor=_BG, x=0.02, y=0.98),
    )
    return fig
