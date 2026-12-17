"""
candle.py — Kerzeneigenschaften und Candlestick-Patterns

Alle Funktionen geben pl.Expr zurück und sind voll vektorisiert (kein Loop,
kein Look-Ahead). Auf L4 werden diese über asset.pattern() oder die benannten
Asset-Methoden (is_inside_bar, is_engulfing_bull …) verwendet.

── Einteilung ────────────────────────────────────────────────────────────────

  EIGENSCHAFTEN (1 Kerze)
    body_size, candle_range, upper_wick, lower_wick, body_ratio

  RICHTUNG (1 Kerze)
    is_bullish, is_bearish, is_doji

  PATTERNS — 2 KERZEN
    inside_bar          Kompression: aktuelle Range vollständig in vorheriger
    outside_bar         Expansion:   aktuelle Range überspannt vorherige komplett
    is_engulfing_bull   Bullisches Engulfing (Body-basiert)
    is_engulfing_bear   Bärisches Engulfing  (Body-basiert)
    is_pin_bar_bull     Bullischer Pin Bar / Hammer (langer unterer Wick)
    is_pin_bar_bear     Bärischer Pin Bar / Shooting Star (langer oberer Wick)

  PATTERNS — 3 KERZEN
    three_white_soldiers  3 aufeinander steigende grüne Kerzen
    three_black_crows     3 aufeinander fallende rote Kerzen
    morning_star          Bullische Umkehr: groß-rot → klein → groß-grün
    evening_star          Bärische Umkehr:  groß-grün → klein → groß-rot

── Verwendung auf L4 (via Asset) ────────────────────────────────────────────

    asset.is_inside_bar()
    asset.is_engulfing_bull()
    asset.pattern("morning_star")
    asset.pattern("inside_bar").remember_for(bars=3)

── Direkte Verwendung in prepare_features() ─────────────────────────────────

    from src.indicators.candle import inside_bar, is_engulfing_bull
    lf = lf.with_columns(inside_bar().alias("is_inside_bar"))
"""
from __future__ import annotations


import polars as pl


# ── EIGENSCHAFTEN ─────────────────────────────────────────────────────────────

def body_size() -> pl.Expr:
    """Absoluter Body |Close - Open|."""
    return (pl.col("c") - pl.col("o")).abs()


def candle_range() -> pl.Expr:
    """High - Low der Kerze."""
    return pl.col("h") - pl.col("l")


def upper_wick() -> pl.Expr:
    """Oberer Wick: High minus dem höheren von Open/Close."""
    return pl.col("h") - pl.max_horizontal("o", "c")


def lower_wick() -> pl.Expr:
    """Unterer Wick: dem niedrigeren von Open/Close minus Low."""
    return pl.min_horizontal("o", "c") - pl.col("l")


def body_ratio() -> pl.Expr:
    """Body als Anteil der Gesamtkerze (0–1). 1 = kein Wick, 0 = reiner Doji."""
    return body_size() / candle_range().replace(0, None)


# ── RICHTUNG ──────────────────────────────────────────────────────────────────

def is_bullish() -> pl.Expr:
    """Schlusskurs > Eröffnung."""
    return pl.col("c") > pl.col("o")


def is_bearish() -> pl.Expr:
    """Schlusskurs < Eröffnung."""
    return pl.col("c") < pl.col("o")


def is_doji(threshold: float = 0.1) -> pl.Expr:
    """
    Body ist kleiner als `threshold` × Gesamtrange — Unentschlossenheit.

    threshold=0.1 → Body darf max 10 % der H-L-Spanne ausmachen.
    Typischer Einsatz: Bestätigung für Umkehr-Setups oder als Momentum-Filter.
    """
    return body_ratio() < threshold


# ── PATTERNS: 2 KERZEN ────────────────────────────────────────────────────────

def inside_bar() -> pl.Expr:
    """
    Inside Bar — Kompressionsphase.

    Die aktuelle Kerze liegt vollständig innerhalb der Range der vorherigen
    (High < vorigem High UND Low > vorigem Low).

    Signal-Bedeutung:
      Markt konsolidiert, Momentum sinkt. Breakout aus der Inside-Bar-Range
      signalisiert Richtungsentscheidung — Entry bei Ausbruch über/unter
      das High/Low der Inside Bar oder der Mutter-Kerze.

    Typische Verwendung:
      asset.is_inside_bar()                          → einfache Erkennung
      asset.is_inside_bar().remember_for(bars=5)     → Setup bleibt 5 Bars aktiv
      asset.breaks_above(ref.price()) & asset.is_inside_bar().shift(n)
    """
    return (pl.col("h") < pl.col("h").shift(1)) & (pl.col("l") > pl.col("l").shift(1))


def outside_bar() -> pl.Expr:
    """
    Outside Bar — Expansionsphase.

    Die aktuelle Kerze überspannt die Range der vorherigen vollständig
    (High > vorigem High UND Low < vorigem Low).

    Signal-Bedeutung:
      Starke Volatilitätsexpansion, oft am Ende einer Konsolidierung.
      Richtung des Close entscheidet über Bias: bullischer Outside Bar
      schließt im oberen Drittel, bärischer im unteren.
    """
    return (pl.col("h") > pl.col("h").shift(1)) & (pl.col("l") < pl.col("l").shift(1))


def is_engulfing_bull() -> pl.Expr:
    """
    Bullisches Engulfing (Body-basiert, 2 Kerzen).

    Kerze 1 (shift 1): bärisch
    Kerze 2 (aktuell): bullisch, Open ≤ Close(1), Close ≥ Open(1)

    Signal-Bedeutung:
      Käufer haben Verkäufer der Vorkerze vollständig übernommen.
      Stärkstes 2-Kerzen-Umkehrmuster — besonders valide an Swing-Lows
      oder HTF-Supportzonen.
    """
    prev_o = pl.col("o").shift(1)
    prev_c = pl.col("c").shift(1)
    return (
        is_bullish()
        & (prev_c < prev_o)
        & (pl.col("c") >= prev_o)
        & (pl.col("o") <= prev_c)
    )


def is_engulfing_bear() -> pl.Expr:
    """
    Bärisches Engulfing (Body-basiert, 2 Kerzen).

    Kerze 1 (shift 1): bullisch
    Kerze 2 (aktuell): bärisch, Open ≥ Close(1), Close ≤ Open(1)

    Signal-Bedeutung:
      Verkäufer haben Käufer der Vorkerze vollständig übernommen.
      Stärkstes 2-Kerzen-Umkehrmuster — valide an Swing-Highs oder
      HTF-Resistenzzonen.
    """
    prev_o = pl.col("o").shift(1)
    prev_c = pl.col("c").shift(1)
    return (
        is_bearish()
        & (prev_c > prev_o)
        & (pl.col("c") <= prev_o)
        & (pl.col("o") >= prev_c)
    )


def is_pin_bar_bull(wick_ratio: float = 2.0) -> pl.Expr:
    """
    Bullischer Pin Bar / Hammer (1 Kerze).

    Unterer Wick ≥ wick_ratio × Body — Verkäufer wurden zurückgekauft.

    Signal-Bedeutung:
      Preis wurde nach unten gedrückt, Käufer haben jedoch das Ruder
      übernommen und den Preis zurück in Richtung Open/Close getrieben.
      Valide als Einstieg wenn an einem bekannten Supportlevel oder
      nach Liquidity Sweep unter ein Swing Low.
    """
    return lower_wick() >= body_size() * wick_ratio


def is_pin_bar_bear(wick_ratio: float = 2.0) -> pl.Expr:
    """
    Bärischer Pin Bar / Shooting Star (1 Kerze).

    Oberer Wick ≥ wick_ratio × Body — Käufer wurden zurückverkauft.

    Signal-Bedeutung:
      Symmetrisch zum bullischen Pin Bar. Valide als Short-Einstieg
      an Swing-Highs oder nach Liquidity Sweep über ein Swing High.
    """
    return upper_wick() >= body_size() * wick_ratio


# ── PATTERNS: 3 KERZEN ────────────────────────────────────────────────────────

def three_white_soldiers() -> pl.Expr:
    """
    Three White Soldiers (3 Kerzen).

    Drei aufeinanderfolgende bullische Kerzen, jede mit:
      - Close > vorherigem Close  (steigend)
      - Open innerhalb des vorherigen Bodies (kein Gap)

    Signal-Bedeutung:
      Starkes Momentum-Fortsetzungssignal nach einer Abwärtsbewegung
      oder Konsolidierung. Drei geordnete Käuferwellen ohne Unterbrechung.
      Auf höheren Timeframes (1h+) zuverlässiger als auf 1m.
    """
    c0, c1, c2 = pl.col("c"), pl.col("c").shift(1), pl.col("c").shift(2)
    o0, o1, o2 = pl.col("o"), pl.col("o").shift(1), pl.col("o").shift(2)
    return (
        is_bullish()                   # Kerze 0: grün
        & (c1 > o1)                    # Kerze 1: grün
        & (c2 > o2)                    # Kerze 2: grün
        & (c0 > c1) & (c1 > c2)        # steigend
        & (o0 >= o1) & (o0 <= c1)      # Open 0 im Body von Kerze 1
        & (o1 >= o2) & (o1 <= c2)      # Open 1 im Body von Kerze 2
    )


def three_black_crows() -> pl.Expr:
    """
    Three Black Crows (3 Kerzen).

    Drei aufeinanderfolgende bärische Kerzen, jede mit:
      - Close < vorherigem Close  (fallend)
      - Open innerhalb des vorherigen Bodies

    Signal-Bedeutung:
      Symmetrisch zu Three White Soldiers — Momentum-Fortsetzung nach
      einer Aufwärtsbewegung. Drei geordnete Verkaufswellen.
    """
    c0, c1, c2 = pl.col("c"), pl.col("c").shift(1), pl.col("c").shift(2)
    o0, o1, o2 = pl.col("o"), pl.col("o").shift(1), pl.col("o").shift(2)
    return (
        is_bearish()
        & (c1 < o1)
        & (c2 < o2)
        & (c0 < c1) & (c1 < c2)
        & (o0 <= o1) & (o0 >= c1)
        & (o1 <= o2) & (o1 >= c2)
    )


def morning_star(min_body_ratio: float = 0.5) -> pl.Expr:
    """
    Morning Star — Bullische 3-Kerzen-Umkehr.

    Kerze 2 (shift 2): große bärische Kerze (body_ratio ≥ min_body_ratio)
    Kerze 1 (shift 1): kleine Kerze / Doji (body_ratio < min_body_ratio),
                       schließt unter dem Close von Kerze 2
    Kerze 0 (aktuell): große bullische Kerze, schließt über dem Midpoint
                       von Kerze 2

    Signal-Bedeutung:
      Klassisches Umkehrmuster: Starker Abverkauf (Kerze 2), Unentschlossenheit
      (Kerze 1, "der Stern"), dann kraftvoller Käufer-Gegenstoß (Kerze 0).
      Valide an HTF-Supportzonen oder nach Liquidity Sweeps.

    Hinweis: min_body_ratio=0.5 → Kerze 2 und 0 müssen echten Body haben
             (keine Doji als Anker- oder Bestätigungskerze).
    """
    c0 = pl.col("c")
    o0 = pl.col("o")
    c1 = pl.col("c").shift(1)
    o1 = pl.col("o").shift(1)
    c2 = pl.col("c").shift(2)
    o2 = pl.col("o").shift(2)
    h2 = pl.col("h").shift(2)
    l2 = pl.col("l").shift(2)

    body_ratio_2 = (c2 - o2).abs() / (h2 - l2).replace(0, None)
    body_ratio_1 = (c1 - o1).abs() / (pl.col("h").shift(1) - pl.col("l").shift(1)).replace(0, None)

    midpoint_2 = (o2 + c2) / 2

    return (
        (c2 < o2)                          # Kerze 2: bärisch
        & (body_ratio_2 >= min_body_ratio)  # Kerze 2: großer Body
        & (body_ratio_1 < min_body_ratio)   # Kerze 1: kleiner Body (Stern)
        & (c1 < c2)                         # Stern schließt unter Kerze-2-Close
        & (c0 > o0)                         # Kerze 0: bullisch
        & (c0 > midpoint_2)                 # Kerze 0: schließt über Mitte von Kerze 2
    )


def evening_star(min_body_ratio: float = 0.5) -> pl.Expr:
    """
    Evening Star — Bärische 3-Kerzen-Umkehr.

    Kerze 2 (shift 2): große bullische Kerze (body_ratio ≥ min_body_ratio)
    Kerze 1 (shift 1): kleine Kerze / Doji, schließt über dem Close von Kerze 2
    Kerze 0 (aktuell): große bärische Kerze, schließt unter dem Midpoint
                       von Kerze 2

    Signal-Bedeutung:
      Symmetrisch zum Morning Star — Abschluss einer Aufwärtsbewegung.
      Valide an HTF-Resistenzzonen oder nach Liquidity Sweeps über Swing-Highs.
    """
    c0 = pl.col("c")
    o0 = pl.col("o")
    c1 = pl.col("c").shift(1)
    o1 = pl.col("o").shift(1)
    c2 = pl.col("c").shift(2)
    o2 = pl.col("o").shift(2)
    h2 = pl.col("h").shift(2)
    l2 = pl.col("l").shift(2)

    body_ratio_2 = (c2 - o2).abs() / (h2 - l2).replace(0, None)
    body_ratio_1 = (c1 - o1).abs() / (pl.col("h").shift(1) - pl.col("l").shift(1)).replace(0, None)

    midpoint_2 = (o2 + c2) / 2

    return (
        (c2 > o2)                           # Kerze 2: bullisch
        & (body_ratio_2 >= min_body_ratio)   # Kerze 2: großer Body
        & (body_ratio_1 < min_body_ratio)    # Kerze 1: kleiner Body (Stern)
        & (c1 > c2)                          # Stern schließt über Kerze-2-Close
        & (c0 < o0)                          # Kerze 0: bärisch
        & (c0 < midpoint_2)                  # Kerze 0: schließt unter Mitte von Kerze 2
    )
