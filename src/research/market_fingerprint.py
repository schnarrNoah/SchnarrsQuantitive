"""
Market Fingerprint — Trade Forensics.

Analysiert ein Trade-Log: in welchem Marktkontext performen Trades am besten?

    fp = MarketFingerprint(ohlcv_df)
    report = fp.analyze(strategy.trade_log)
    fp.print_report(report)

Dimensionen:
  volatility_regime  — low_vol / mid_vol / high_vol  (rolling realized vol)
  session            — Asia / London / NY / Off       (UTC-Stunden)
  weekday            — Mon … Fri
  direction          — Long / Short
  hour               — 00h … 23h                     (Tagesstunde des Entries)
  exit_reason        — TP / SL / Timeout / Trailing / …
  hmm_regime         — Bear / Bull  (optional, compute_hmm=True)
  vol × session      — Kombination der ersten beiden
"""

from __future__ import annotations

import polars as pl


_VOL_ORDER  = ["low_vol", "mid_vol", "high_vol"]
_WEEKDAY    = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_SESSION    = ["Asia", "London", "NY", "Off"]

_EXIT_LABELS = {
     1: "TP",
    -1: "SL",
     0: "Timeout",
     2: "Break-Even",
     3: "Trailing",
     4: "Partial-TP1",
     7: "Vel.Stall",
     8: "TP2",
}


# ── Hilfsfunktionen ────────────────────────────────────────────────────────────

def _metrics(df: pl.DataFrame) -> dict:
    """Trade-Metriken für eine Gruppe. Gibt leeres dict zurück bei <3 Trades."""
    n = len(df)
    if n < 3:
        return {}
    wins    = df.filter(pl.col("pnl") > 0)
    losses  = df.filter(pl.col("pnl") <= 0)
    nw, nl  = len(wins), len(losses)
    wr      = nw / n
    avg_win = float(wins["pnl"].mean() or 0) if nw > 0 else 0.0
    avg_los = abs(float(losses["pnl"].mean() or 0)) if nl > 0 else 0.0
    pay     = avg_win / avg_los if avg_los > 0 else 0.0
    pf      = (wr * avg_win) / ((1 - wr) * avg_los) if (1 - wr) * avg_los > 0 else 0.0
    exp     = wr * avg_win - (1 - wr) * avg_los
    return {"n": n, "win_rate": wr, "avg_win": avg_win, "avg_loss": avg_los,
            "payoff_ratio": pay, "profit_factor": pf, "expectancy": exp}


def _breakdown(tl: pl.DataFrame, col: str, order: list | None = None) -> list[dict]:
    """Breakdown nach einer Kategorie-Spalte. Filtert auf ≥3 Trades."""
    vals = tl[col].drop_nulls().unique().to_list()
    if order:
        vals = [v for v in order if v in vals] + [v for v in vals if v not in order]
    rows = []
    for val in vals:
        m = _metrics(tl.filter(pl.col(col) == val))
        if m:
            rows.append({"label": str(val), **m})
    return rows


# ── Kern-Klasse ────────────────────────────────────────────────────────────────

class MarketFingerprint:
    """
    Trade-Forensik-Analyse.

    Args:
        ohlcv:        OHLCV DataFrame (Spalten t, c; row-index-kompatibel zu entry_idx)
        vol_window:   Fensterlänge für Rolling-Realized-Volatility (Tage)
        compute_hmm:  HMM-Regime berechnen (Bear/Bull). Teuer — deaktiviert by default.
    """

    def __init__(
        self,
        ohlcv: pl.DataFrame,
        vol_window: int = 20,
        compute_hmm: bool = False,
    ):
        self._ohlcv       = ohlcv
        self._vol_window  = vol_window
        self._compute_hmm = compute_hmm
        self._enriched: pl.DataFrame | None = None

    # ── Anreicherung ──────────────────────────────────────────────────────────

    def _build_enriched(self) -> pl.DataFrame:
        df = self._ohlcv.with_row_index("_idx")

        # Volatility-Regime (Tages-Rolling-Vol → percentile-Klassifikation)
        daily = (
            df.with_columns(pl.col("t").dt.date().alias("_date"))
            .group_by("_date")
            .agg(pl.col("c").last().alias("_close"))
            .sort("_date")
            .with_columns(pl.col("_close").pct_change().alias("_ret"))
        )
        w     = self._vol_window
        daily = daily.with_columns(
            pl.col("_ret").rolling_std(window_size=w, min_samples=w // 2).alias("_rvol")
        )
        rvol  = daily["_rvol"].drop_nulls()
        if len(rvol) >= 6:
            p33 = float(rvol.quantile(0.33))
            p67 = float(rvol.quantile(0.67))
            daily = daily.with_columns(
                pl.when(pl.col("_rvol").is_null()).then(pl.lit(None))
                .when(pl.col("_rvol") <= p33).then(pl.lit("low_vol"))
                .when(pl.col("_rvol") <= p67).then(pl.lit("mid_vol"))
                .otherwise(pl.lit("high_vol"))
                .alias("volatility_regime")
            )
        else:
            daily = daily.with_columns(pl.lit("mid_vol").alias("volatility_regime"))

        df = (
            df.with_columns(pl.col("t").dt.date().alias("_date"))
            .join(daily.select(["_date", "volatility_regime"]), on="_date", how="left")
            .drop("_date")
        )

        # Session (UTC-Stunden)
        h  = pl.col("t").dt.hour()
        df = df.with_columns(
            pl.when((h >= 0)  & (h < 6)) .then(pl.lit("Asia"))
            .when((h >= 8)  & (h < 14)).then(pl.lit("London"))
            .when((h >= 14) & (h < 21)).then(pl.lit("NY"))
            .otherwise(pl.lit("Off"))
            .alias("session")
        )

        # Wochentag (ISO: 1=Mon…7=Sun)
        wd = pl.col("t").dt.weekday()
        df = df.with_columns(
            pl.when(wd == 1).then(pl.lit("Mon"))
            .when(wd == 2).then(pl.lit("Tue"))
            .when(wd == 3).then(pl.lit("Wed"))
            .when(wd == 4).then(pl.lit("Thu"))
            .when(wd == 5).then(pl.lit("Fri"))
            .when(wd == 6).then(pl.lit("Sat"))
            .otherwise(pl.lit("Sun"))
            .alias("weekday")
        )

        # Tagesstunde des Entries (00h…23h)
        df = df.with_columns(
            pl.col("t").dt.hour().cast(pl.Int32).alias("hour")
        )

        # HMM-Regime (optional — Bear / Bull)
        if self._compute_hmm:
            try:
                from src.indicators.regime_hmm import hmm_regime
                lf     = hmm_regime(df.lazy(), n_states=2, period=60)
                df     = lf.collect()
                hmm_col = "hmm_state_2_60"
                df = df.with_columns(
                    pl.when(pl.col(hmm_col) == 0).then(pl.lit("Bear"))
                    .when(pl.col(hmm_col) == 1).then(pl.lit("Bull"))
                    .otherwise(pl.lit(None))
                    .alias("hmm_regime")
                )
            except Exception:
                pass  # hmmlearn nicht installiert oder Fit-Fehler

        return df

    def _get_enriched(self) -> pl.DataFrame:
        if self._enriched is None:
            self._enriched = self._build_enriched()
        return self._enriched

    # ── Analyse ───────────────────────────────────────────────────────────────

    def analyze(self, trade_log: pl.DataFrame) -> "FingerprintReport":
        """
        Analysiert trade_log und gibt einen FingerprintReport zurück.

        Args:
            trade_log: Polars DataFrame aus strategy.trade_log.
                       Muss "entry_idx" und "pnl" enthalten.
        """
        if trade_log is None or trade_log.is_empty():
            raise ValueError("trade_log ist leer.")
        if "entry_idx" not in trade_log.columns:
            raise ValueError("trade_log braucht 'entry_idx'.")

        enriched = self._get_enriched()

        context_cols = ["_idx", "volatility_regime", "session", "weekday", "hour"]
        if "hmm_regime" in enriched.columns:
            context_cols.append("hmm_regime")

        tl = (
            trade_log
            .with_columns(pl.col("entry_idx").cast(pl.Int64))
            .join(
                enriched.select(context_cols),
                left_on="entry_idx", right_on="_idx", how="left",
            )
        )

        # Direction-Label
        if "direction" in tl.columns:
            tl = tl.with_columns(
                pl.when(pl.col("direction") > 0).then(pl.lit("Long"))
                .otherwise(pl.lit("Short"))
                .alias("dir_label")
            )
        else:
            tl = tl.with_columns(pl.lit("Unknown").alias("dir_label"))

        # Exit-Reason-Label
        if "exit_reason" in tl.columns:
            labels = pl.Series(
                "exit_reason_label",
                [_EXIT_LABELS.get(int(v), f"Code {int(v)}") for v in tl["exit_reason"].to_list()],
            )
            tl = tl.with_columns(labels)

        # Stunden-Label (00h…23h)
        tl = tl.with_columns(
            (pl.col("hour").cast(pl.Utf8).str.zfill(2) + pl.lit("h")).alias("hour_label")
        )

        # Einzelne Dimensionen
        by_regime    = _breakdown(tl, "volatility_regime", _VOL_ORDER)
        by_session   = _breakdown(tl, "session",           _SESSION)
        by_weekday   = _breakdown(tl, "weekday",           _WEEKDAY[:5])
        by_direction = _breakdown(tl, "dir_label",         ["Long", "Short"])
        by_hour      = _breakdown(tl, "hour_label",        [f"{h:02d}h" for h in range(24)])
        by_exit      = _breakdown(tl, "exit_reason_label") if "exit_reason_label" in tl.columns else []
        by_hmm       = _breakdown(tl, "hmm_regime",        ["Bear", "Bull"]) if "hmm_regime" in tl.columns else []

        # Kombination: Vol × Session
        combos = []
        for vol in _VOL_ORDER:
            for sess in _SESSION:
                m = _metrics(tl.filter(
                    (pl.col("volatility_regime") == vol) & (pl.col("session") == sess)
                ))
                if m:
                    combos.append({"label": f"{vol} + {sess}", **m})
        combos.sort(key=lambda x: x["expectancy"], reverse=True)

        return FingerprintReport(
            by_regime=by_regime,
            by_session=by_session,
            by_weekday=by_weekday,
            by_direction=by_direction,
            by_hour=by_hour,
            by_exit=by_exit,
            by_hmm=by_hmm,
            by_combo=combos,
        )

    # ── Ausgabe ───────────────────────────────────────────────────────────────

    @staticmethod
    def print_report(report: "FingerprintReport") -> None:
        def _table(title: str, rows: list[dict]) -> None:
            if not rows:
                return
            print(f"\n{'─'*62}")
            print(f"  {title}")
            print(f"{'─'*62}")
            print(f"  {'Context':<20} {'N':>4}  {'WR':>6}  {'Pay':>5}  {'PF':>5}  {'Exp':>7}")
            print(f"  {'·'*20}  {'·'*4}  {'·'*6}  {'·'*5}  {'·'*5}  {'·'*7}")
            for r in rows:
                print(
                    f"  {r['label']:<20} {r['n']:>4}  "
                    f"{r['win_rate']:>5.1%}  "
                    f"{r['payoff_ratio']:>5.2f}  "
                    f"{r['profit_factor']:>5.2f}  "
                    f"{r['expectancy']:>+7.1f}"
                )

        print("\n" + "═" * 62)
        print("  MARKET FINGERPRINT — Trade Forensics")
        print("═" * 62)
        _table("Volatility Regime",           report.by_regime)
        _table("Session (UTC)",               report.by_session)
        _table("Weekday",                     report.by_weekday)
        _table("Hour of Day",                 report.by_hour)
        _table("Direction",                   report.by_direction)
        _table("Exit Reason",                 report.by_exit)
        _table("HMM Regime",                  report.by_hmm)
        _table("Vol × Session (Top-Kontext)", report.by_combo[:8])
        print(f"\n{'═'*62}")


# ── Report-Datenstruktur ──────────────────────────────────────────────────────

class FingerprintReport:
    __slots__ = (
        "by_regime", "by_session", "by_weekday", "by_direction",
        "by_hour", "by_exit", "by_hmm", "by_combo",
    )

    def __init__(
        self,
        by_regime: list[dict],
        by_session: list[dict],
        by_weekday: list[dict],
        by_direction: list[dict],
        by_hour: list[dict],
        by_exit: list[dict],
        by_hmm: list[dict],
        by_combo: list[dict],
    ):
        self.by_regime    = by_regime
        self.by_session   = by_session
        self.by_weekday   = by_weekday
        self.by_direction = by_direction
        self.by_hour      = by_hour
        self.by_exit      = by_exit
        self.by_hmm       = by_hmm
        self.by_combo     = by_combo

    def _all(self) -> list[dict]:
        return (self.by_regime + self.by_session + self.by_weekday + self.by_direction
                + self.by_hour + self.by_exit + self.by_hmm + self.by_combo)

    def best(self, n: int = 3) -> list[dict]:
        return sorted(self._all(), key=lambda x: x["expectancy"], reverse=True)[:n]

    def worst(self, n: int = 3) -> list[dict]:
        return sorted(self._all(), key=lambda x: x["expectancy"])[:n]
