"""
Multi-Timeframe Processor (MTF)

Resampled Candle-Daten auf beliebige Timeframes und macht den zuletzt
abgeschlossenen HTF-Candle bei jeder Basis-Kerze verfügbar.

Kausale Garantie (Look-Ahead-frei):
  Bei Candle t ist ausschließlich der letzte ABGESCHLOSSENE HTF-Candle sichtbar.
  Der aktuell formende Candle (der t enthält) ist nicht zugänglich.

  Beweis via Timestamp-Shift (offset_by) + join_asof:
    HTF-Candle [14:00–15:00) bekommt nach offset_by("1h") Key 15:00.
    t = 15:37  → join_asof(backward) findet 15:00 → Candle [14:00–15:00) ✓
    t = 15:00  → join_asof(backward) findet 15:00 → Candle [14:00–15:00) ✓
    t = 14:59  → join_asof(backward) findet 14:00 → Candle [13:00–14:00) ✓

  Gaps (Wochenenden): join_asof(backward) füllt automatisch mit dem letzten
  bekannten Wert — kein explizites forward_fill nötig.

── Timeframe-Format ──────────────────────────────────────────────────────────

  User-facing Format       Bedeutung
  ──────────────────────   ──────────────────────────────────────────
  "15s" "30s" "45s"        Sekunden   (s-Suffix)
  "1"   "5"   "15"  "30"   Minuten    (bare Zahl ohne Suffix)
  "1h"  "2h"  "4h"  "12h"  Stunden    (h-Suffix)
  "1d"                     Tag        (d-Suffix)
  "1w"                     Woche      (w-Suffix)
  "1m"                     Monat      (m-Suffix — NICHT Minute!)

  Intern wird alles in das Polars-Format konvertiert:
    "15s" → "15s"   "5" → "5m"   "15" → "15m"   "1h" → "1h"   "1m" → "1mo"

Verwendung in prepare_features():
    from src.indicators.mtf import MTFProcessor, minutes_to_tf, seconds_to_tf

    lf = MTFProcessor.resample(lf, "1h")                        # primäres Asset → htf_1h_*
    lf = MTFProcessor.resample(lf, "30s")                       # Sekunden-HTF   → htf_30s_*
    lf = MTFProcessor.resample_session(lf, "lo")                # London-Session → lo_*
    lf = MTFProcessor.resample_session(lf, "as")                # Asia-Session   → as_*
    lf = MTFProcessor.resample_context(lf, "btcusdt", "5")      # Kontext-Asset  → btcusdt_htf_5_*

    tf = minutes_to_tf(10)  # → "10"
    tf = minutes_to_tf(60)  # → "1h"
    tf = seconds_to_tf(15)  # → "15s"
    tf = seconds_to_tf(90)  # → "1m30s"
"""
from __future__ import annotations


import polars as pl


# ── Timeframe-Parsing ─────────────────────────────────────────────────────────

def _parse_timeframe(tf: str) -> str:
    """
    Konvertiert user-facing Timeframe-String in Polars group_by_dynamic /
    offset_by Format.

    User-Format → Polars-Format:
        "15s" "30s"           → "15s" "30s"            (Sekunden, direkt)
        "1"  "5"  "15"  "30"  → "1m"  "5m"  "15m"  "30m"   (Minuten)
        "1h" "2h" "4h"  "12h" → "1h"  "2h"  "4h"   "12h"   (Stunden)
        "1d"                  → "1d"                          (Tag)
        "1w"                  → "1w"                          (Woche)
        "1m"                  → "1mo"                         (Monat)

    Raises:
        ValueError bei unbekanntem Format.
    """
    tf = tf.strip()

    # s suffix → Sekunden (direkt Polars-kompatibel)
    if tf[-1] == "s" and tf[:-1].isdigit():
        return tf

    # Bare integer → Minuten
    if tf.isdigit():
        return f"{tf}m"

    # h / d / w suffix → direkt Polars-kompatibel
    if tf[-1] in ("h", "d", "w"):
        return tf

    # m suffix → Monat (NICHT Minute!)
    if tf[-1] == "m" and tf[:-1].isdigit():
        return f"{tf[:-1]}mo"

    raise ValueError(
        f"Unbekanntes Timeframe-Format: '{tf}'. "
        f"Erwartet: '15s' / '30s' (Sekunden) | '5' / '15' / '30' (Minuten) | "
        f"'1h' / '4h' (Stunden) | '1d' (Tag) | '1w' (Woche) | '1m' (Monat)"
    )


def _to_pl_duration(timeframe: str) -> str:
    """
    Alias für _parse_timeframe — gibt den Polars offset_by / group_by_dynamic
    Format-String zurück.

    Rückgabetyp ist jetzt str (nicht mehr pl.Expr).
    Verwendung: pl.col("t").dt.offset_by(_to_pl_duration(tf))
    """
    return _parse_timeframe(timeframe)


def minutes_to_tf(minutes: int) -> str:
    """
    Konvertiert Minuten-Integer in user-facing Timeframe-String.

    Beispiele:
        minutes_to_tf(5)   → "5"
        minutes_to_tf(10)  → "10"
        minutes_to_tf(60)  → "1h"
        minutes_to_tf(240) → "4h"
    """
    if minutes < 60:
        return str(minutes)
    return f"{minutes // 60}h"


def seconds_to_tf(seconds: int) -> str:
    """
    Konvertiert Sekunden-Integer in user-facing Timeframe-String.

    Beispiele:
        seconds_to_tf(15)  → "15s"
        seconds_to_tf(30)  → "30s"
        seconds_to_tf(60)  → "1"    (1 Minute → bare int Format)
        seconds_to_tf(90)  → "1m30s"
        seconds_to_tf(300) → "5"    (5 Minuten)
    """
    if seconds < 60:
        return f"{seconds}s"
    if seconds % 60 == 0:
        return minutes_to_tf(seconds // 60)
    minutes = seconds // 60
    remaining = seconds % 60
    return f"{minutes}m{remaining}s"


# ── MTFProcessor ──────────────────────────────────────────────────────────────

class MTFProcessor:
    """
    Fügt OHLC-Spalten des letzten abgeschlossenen HTF-Candles zum LazyFrame hinzu.

    Spalten pro Timeframe tf (user-facing):
        htf_{tf}_open    — Open    des letzten abgeschlossenen HTF-Candles
        htf_{tf}_high    — High    des letzten abgeschlossenen HTF-Candles
        htf_{tf}_low     — Low     des letzten abgeschlossenen HTF-Candles
        htf_{tf}_close   — Close   des letzten abgeschlossenen HTF-Candles
        htf_{tf}_high_ts — Int64μs: exakter 1-Min-Bar wo das HTF-High entstand
        htf_{tf}_low_ts  — Int64μs: exakter 1-Min-Bar wo das HTF-Low  entstand
        htf_{tf}_bull    — True wenn Close > Open (bullisch)

    Modi:
        session_aware=False (default)
            Kalender-alignierte Candles — erster Bucket nach Session-Start
            gehört zur Vorperiode (z.B. 08:00–09:00 wenn Session um 09:00 beginnt).

        session_aware=True
            Candles resetten täglich. group_by_dynamic startet am ersten Bar
            des Handelstages (start_by="datapoint"). join_asof matcht nur
            Candles desselben Tages — vor dem ersten abgeschlossenen HTF-Candle
            sind alle Werte null (kein Cross-Session-Bleed).

    Look-Ahead-Schutz (beide Modi):
        Jeder HTF-Candle wird via offset_by() um eine Periode nach vorne
        verschoben bevor er via join_asof(backward) zurückgejoint wird.
        Damit ist nur der ABGESCHLOSSENE Candle sichtbar — nie der laufende.
    """

    @staticmethod
    def resample(
        lf: pl.LazyFrame,
        timeframe: str,
        *,
        session_aware: bool = False,
    ) -> pl.LazyFrame:
        """
        Resampled den 1-Min-LazyFrame auf `timeframe` und joined den letzten
        abgeschlossenen HTF-Candle via join_asof zurück.

        Args:
            lf:             1-Min LazyFrame mit t, o, h, l, c (sortiert nach t)
            timeframe:      User-facing Timeframe-String (z.B. "1h", "5", "15", "1d")
            session_aware:  True → Candles resetten täglich, kein Cross-Session-Bleed.
                            Erfordert dass t als Datetime("us") castbar ist.
        """
        tf     = timeframe
        prefix = f"htf_{tf}"

        if f"{prefix}_close" in lf.collect_schema().names():
            return lf

        polars_tf = _parse_timeframe(tf)

        if session_aware:
            return MTFProcessor._resample_session_aware(lf, prefix, polars_tf)

        htf = (
            lf.with_columns(pl.col("t").set_sorted())
              .group_by_dynamic("t", every=polars_tf, closed="left", label="left")
              .agg([
                  pl.col("o").first().alias(f"{prefix}_open"),
                  pl.col("h").max()  .alias(f"{prefix}_high"),
                  pl.col("l").min()  .alias(f"{prefix}_low"),
                  pl.col("c").last() .alias(f"{prefix}_close"),
                  pl.col("t").cast(pl.Int64)
                    .filter(pl.col("h") == pl.col("h").max())
                    .first().alias(f"{prefix}_high_ts"),
                  pl.col("t").cast(pl.Int64)
                    .filter(pl.col("l") == pl.col("l").min())
                    .first().alias(f"{prefix}_low_ts"),
              ])
              .with_columns(pl.col("t").dt.offset_by(polars_tf).alias("t"))
              .with_columns(pl.col("t").set_sorted())
        )

        return (
            lf.with_columns(pl.col("t").set_sorted())
              .join_asof(htf, on="t", strategy="backward")
              .with_columns(
                  (pl.col(f"{prefix}_close") > pl.col(f"{prefix}_open"))
                  .alias(f"{prefix}_bull")
              )
        )

    @staticmethod
    def _resample_session_aware(
        lf: pl.LazyFrame,
        prefix: str,
        polars_tf: str,
    ) -> pl.LazyFrame:
        """
        Session-aware Variante: HTF-Candles resetten täglich.

        Mechanismus:
          1. _tday-Spalte (Datum) partitioniert die Handelstage.
          2. group_by_dynamic mit start_by="datapoint" startet den ersten
             Bucket am ersten Bar des Tages (nicht am Stunden-Raster).
          3. join_asof mit by="_tday" matcht nur Candles desselben Tages.
             → Null bis der erste HTF-Candle des Tages abgeschlossen ist.
        """
        lf_day = lf.with_columns(
            pl.col("t").cast(pl.Datetime("us")).dt.date().alias("_tday")
        )

        htf = (
            lf_day
              .with_columns(pl.col("t").set_sorted())
              .group_by_dynamic(
                  "t", every=polars_tf,
                  closed="left", label="left",
                  group_by=["_tday"],
                  start_by="datapoint",
              )
              .agg([
                  pl.col("o").first().alias(f"{prefix}_open"),
                  pl.col("h").max()  .alias(f"{prefix}_high"),
                  pl.col("l").min()  .alias(f"{prefix}_low"),
                  pl.col("c").last() .alias(f"{prefix}_close"),
                  pl.col("t").cast(pl.Int64)
                    .filter(pl.col("h") == pl.col("h").max())
                    .first().alias(f"{prefix}_high_ts"),
                  pl.col("t").cast(pl.Int64)
                    .filter(pl.col("l") == pl.col("l").min())
                    .first().alias(f"{prefix}_low_ts"),
              ])
              .with_columns(pl.col("t").dt.offset_by(polars_tf).alias("t"))
              .sort(["_tday", "t"])
        )

        return (
            lf_day
              .sort(["_tday", "t"])
              .join_asof(htf, on="t", by="_tday", strategy="backward")
              .with_columns(
                  (pl.col(f"{prefix}_close") > pl.col(f"{prefix}_open"))
                  .alias(f"{prefix}_bull")
              )
              .drop("_tday")
              .sort("t")
        )

    @staticmethod
    def resample_session(lf: pl.LazyFrame, name: str) -> pl.LazyFrame:
        """
        Resampled auf Session-Grenzen und macht den letzten abgeschlossenen
        Session-Candle bei jeder Basis-Kerze verfügbar.

        Analog zu resample() — gleiche Output-Spalten, gleiche Kausalitäts-Garantie.
        Werte sind erst ab der ersten Minute NACH Sessionende sichtbar.

        Args:
            lf:   1-Min LazyFrame mit t, t_int, o, h, l, c
            name: Session-Name: "lo", "ny", "as", "sy"

        Fügt hinzu:
            {name}_open    {name}_high    {name}_low    {name}_close
            {name}_bull    {name}_high_ts  {name}_low_ts
        """
        from src.indicators.session_extrema import SessionProcessor

        prefix = name
        if f"{prefix}_close" in lf.collect_schema().names():
            return lf

        times = SessionProcessor.SESSIONS.get(name)
        if times is None:
            raise ValueError(
                f"Unknown session '{name}'. Known: {list(SessionProcessor.SESSIONS)}"
            )

        start_sec, end_sec = times
        spans_midnight = start_sec > end_sec

        _date = "__rs_date"
        lf_dated = lf.with_columns(pl.col("t").dt.date().alias(_date))

        if spans_midnight:
            in_sess = (pl.col("t_int") >= start_sec) | (pl.col("t_int") <= end_sec)
            skey_expr = (
                pl.when(pl.col("t_int") >= start_sec)
                  .then(pl.col(_date))
                  .when(pl.col("t_int") <= end_sec)
                  .then(pl.col(_date) - pl.duration(days=1))
                  .otherwise(None)
            ).alias("_rs_skey")
        else:
            in_sess = pl.col("t_int").is_between(start_sec, end_sec)
            skey_expr = (
                pl.when(in_sess).then(pl.col(_date)).otherwise(None)
            ).alias("_rs_skey")

        sess_agg = (
            lf_dated
              .with_columns(pl.col("t").set_sorted(), skey_expr)
              .filter(pl.col("_rs_skey").is_not_null())
              .group_by("_rs_skey")
              .agg([
                  pl.col("o").sort_by("t").first()           .alias(f"{prefix}_open"),
                  pl.col("h").max()                           .alias(f"{prefix}_high"),
                  pl.col("l").min()                           .alias(f"{prefix}_low"),
                  pl.col("c").sort_by("t").last()             .alias(f"{prefix}_close"),
                  pl.col("t").max()                           .alias("_rs_t_last"),
                  pl.col("t").cast(pl.Int64)
                    .filter(pl.col("h") == pl.col("h").max())
                    .first()                                  .alias(f"{prefix}_high_ts"),
                  pl.col("t").cast(pl.Int64)
                    .filter(pl.col("l") == pl.col("l").min())
                    .first()                                  .alias(f"{prefix}_low_ts"),
              ])
              .with_columns(pl.col("_rs_t_last").dt.offset_by("1m").alias("t"))
              .sort("t")
              .with_columns(pl.col("t").set_sorted())
        )

        return (
            lf_dated
              .with_columns(pl.col("t").set_sorted())
              .join_asof(
                  sess_agg.select(
                      "t",
                      f"{prefix}_open", f"{prefix}_high", f"{prefix}_low",
                      f"{prefix}_close", f"{prefix}_high_ts", f"{prefix}_low_ts",
                  ),
                  on="t",
                  strategy="backward",
              )
              .with_columns(
                  (pl.col(f"{prefix}_close") > pl.col(f"{prefix}_open"))
                  .alias(f"{prefix}_bull")
              )
              .drop(_date)
        )

    @staticmethod
    def resample_context(
        lf: pl.LazyFrame,
        context_prefix: str,
        timeframe: str,
    ) -> pl.LazyFrame:
        """
        Resampled ein Kontext-Asset auf `timeframe`.

        Analog zu resample(), aber für Kontext-Spalten die vom Pipeline-Join
        mit einem Ticker-Prefix versehen wurden (z.B. btcusdt_o, btcusdt_h …).

        Look-Ahead-frei: identischer Shift-Mechanismus wie resample().

        Args:
            lf:             1-Min LazyFrame mit {prefix}_o/h/l/c Spalten
            context_prefix: Ticker-Prefix, z.B. "btcusdt"
            timeframe:      User-facing Timeframe-String (z.B. "5", "1h")

        Fügt hinzu (Column-Guard: überspringt bei bereits vorhandenen Spalten):
            {prefix}_htf_{tf}_open
            {prefix}_htf_{tf}_high
            {prefix}_htf_{tf}_low
            {prefix}_htf_{tf}_close
            {prefix}_htf_{tf}_bull
        """
        p       = context_prefix
        tf      = timeframe
        out_pfx = f"{p}_htf_{tf}"

        if f"{out_pfx}_bull" in lf.collect_schema().names():
            return lf

        polars_tf = _parse_timeframe(tf)

        htf = (
            lf.select(["t", f"{p}_o", f"{p}_h", f"{p}_l", f"{p}_c"])
              .with_columns(pl.col("t").set_sorted())
              .group_by_dynamic("t", every=polars_tf, closed="left", label="left")
              .agg([
                  pl.col(f"{p}_o").first().alias(f"{out_pfx}_open"),
                  pl.col(f"{p}_h").max()  .alias(f"{out_pfx}_high"),
                  pl.col(f"{p}_l").min()  .alias(f"{out_pfx}_low"),
                  pl.col(f"{p}_c").last() .alias(f"{out_pfx}_close"),
              ])
              .with_columns(pl.col("t").dt.offset_by(polars_tf).alias("t"))
              .with_columns(pl.col("t").set_sorted())
        )

        return (
            lf.with_columns(pl.col("t").set_sorted())
              .join_asof(htf, on="t", strategy="backward")
              .with_columns(
                  (pl.col(f"{out_pfx}_close") > pl.col(f"{out_pfx}_open"))
                  .alias(f"{out_pfx}_bull")
              )
        )
