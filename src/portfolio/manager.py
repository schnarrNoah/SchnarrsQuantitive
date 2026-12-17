"""
portfolio_manager.py — Portfolio-Level Exposure-Kontrolle

Verhindert Klumpenrisiko wenn mehrere Strategien gleichzeitig auf
demselben Asset in die gleiche Richtung handeln.

Zwei Betriebsmodi:

  Backtesting (apply_signal_filter):
    Filtert Signale vor dem JIT-Simulator. Nutzt eine geschätzte Haltedauer
    um zu approximieren wann Positionen wieder geschlossen werden.
    Wenn mehrere Strategien denselben Manager teilen, akkumuliert sich
    das Exposure über alle Strategien — ein geteilter Manager verhindert
    dass London + NYSE ORB + SMC gleichzeitig 3× Long auf BTC handeln.

  Live Trading (request_entry / register_exit):
    Zustandsbehafteter Betrieb. Strategien registrieren Entries und Exits
    explizit. request_entry() gibt False zurück wenn das Exposure-Limit
    erreicht ist.

Beispiel (Backtesting, geteilter Manager):

    mgr = PortfolioExposureManager(max_exposure_per_asset=0.06, max_total_concurrent=5)

    strat_a = LondonBreakoutStrategy(..., portfolio_manager=mgr)
    strat_b = NYSEOpeningRangeStrategy(..., portfolio_manager=mgr)

    # Beide Strategien teilen denselben Exposure-Pool für BTC:
    # max 6% Gesamt-Exposure, max 5 gleichzeitige Positionen über alle Strategien.

Beispiel (Live Trading):

    mgr = PortfolioExposureManager(max_exposure_per_asset=0.06)

    if mgr.request_entry(asset="BTCUSDT", direction=1, risk_fraction=0.02):
        send_order(...)
    else:
        log("Entry blocked by portfolio exposure limit")

    # Nach Trade-Close:
    mgr.register_exit(asset="BTCUSDT", direction=1, risk_fraction=0.02)
"""

from __future__ import annotations

import numpy as np
from itertools import combinations
from numba import njit


@njit(cache=True)
def _exposure_filter(
    long_sig,
    short_sig,
    slots,                   # float64 (max_concurrent, 3): [close_at, risk_frac, asset_id]
    asset_id,                # int64
    risk_fraction,           # float64
    avg_hold_candles,        # int64
    max_exposure_per_asset,  # float64
    max_total_concurrent,    # int64
):
    """
    Numba-compiled Exposure-Filter.

    Slots-Array wird in-place modifiziert — geteilter Zustand zwischen
    mehreren Strategie-Aufrufen bleibt erhalten (Cross-Strategie-Tracking).

    Spalten: 0=close_at_candle (0=frei), 1=risk_fraction, 2=asset_id
    """
    n_slots        = slots.shape[0]
    filtered_long  = long_sig.copy()
    filtered_short = short_sig.copy()

    for i in range(len(long_sig)):
        # Abgelaufene Positionen freigeben
        for s in range(n_slots):
            if slots[s, 0] > 0.0 and slots[s, 0] <= i:
                slots[s, 0] = 0.0
                slots[s, 1] = 0.0
                slots[s, 2] = -1.0

        if not filtered_long[i] and not filtered_short[i]:
            continue

        asset_exposure = 0.0
        total_open     = 0
        for s in range(n_slots):
            if slots[s, 0] > 0.0:
                total_open += 1
                if slots[s, 2] == asset_id:
                    asset_exposure += slots[s, 1]

        if (asset_exposure + risk_fraction > max_exposure_per_asset
                or total_open >= max_total_concurrent):
            filtered_long[i]  = False
            filtered_short[i] = False
        else:
            for s in range(n_slots):
                if slots[s, 0] <= 0.0:
                    slots[s, 0] = float(i + avg_hold_candles)
                    slots[s, 1] = risk_fraction
                    slots[s, 2] = float(asset_id)
                    break

    return filtered_long, filtered_short


class PortfolioExposureManager:
    """
    Kontrolliert das Portfolio-Exposure über Strategien und Assets hinweg.

    Verhindert dass mehrere Strategien gleichzeitig auf demselben Asset
    handeln und das Risiko unkontrolliert vervielfachen.

    Args:
        max_exposure_per_asset: Maximales Gesamt-Exposure pro Asset als Anteil des
                                Kapitals. Default 0.06 = 6%.
                                Beispiel: Wenn London Breakout und NYSE ORB beide
                                mit 2% Risiko auf BTC handeln → 4% Exposure, erlaubt.
                                Wenn ein dritter Trade 3% hinzufügt → 7% > 6%, blockiert.
        max_total_concurrent:   Maximale Anzahl gleichzeitig offener Positionen über
                                alle Strategien und Assets. Default 5.
    """

    def __init__(
        self,
        *,
        max_exposure_per_asset: float = 0.06,
        max_total_concurrent:   int   = 5,
    ):
        if not 0 < max_exposure_per_asset <= 1.0:
            raise ValueError(
                f"max_exposure_per_asset muss in (0, 1] liegen, got {max_exposure_per_asset}"
            )
        if max_total_concurrent < 1:
            raise ValueError(
                f"max_total_concurrent muss >= 1 sein, got {max_total_concurrent}"
            )
        self.max_exposure_per_asset = float(max_exposure_per_asset)
        self.max_total_concurrent   = int(max_total_concurrent)

        # Live-Trading state: asset → list of risk_fractions der offenen Positionen
        self._live_positions: dict[str, list[float]] = {}

        # Backtesting state: NumPy-Slot-Array (max_concurrent, 3)
        # Spalten: [close_at_candle, risk_fraction, asset_id] — 0 = freier Slot
        self._bt_slots: np.ndarray = np.zeros((self.max_total_concurrent, 3), dtype=np.float64)
        # Asset-Name → Integer-ID für Numba-kompatibles Tracking
        self._asset_registry: dict[str, int] = {}

    # ── Live Trading API ──────────────────────────────────────────────────────

    def request_entry(
        self,
        *,
        asset:         str,
        direction:     int,
        risk_fraction: float,
    ) -> bool:
        """
        Prüft ob ein neuer Trade erlaubt ist und registriert ihn falls ja.

        Gibt False zurück wenn das Asset-Exposure-Limit oder das globale
        max_total_concurrent-Limit überschritten würde.

        Args:
            asset:         Asset-Bezeichner (z.B. "BTCUSDT")
            direction:     1 = Long, -1 = Short
            risk_fraction: Risiko dieses Trades als Anteil des Kapitals (z.B. 0.02 = 2%)

        Returns:
            True  wenn Entry erlaubt — Position wird intern registriert
            False wenn Exposure-Limit überschritten würde — kein Entry
        """
        total_open = sum(len(v) for v in self._live_positions.values())
        if total_open >= self.max_total_concurrent:
            return False

        current_exposure = sum(self._live_positions.get(asset, []))
        if current_exposure + risk_fraction > self.max_exposure_per_asset:
            return False

        self._live_positions.setdefault(asset, []).append(float(risk_fraction))
        return True

    def register_exit(
        self,
        *,
        asset:         str,
        direction:     int,
        risk_fraction: float,
    ) -> None:
        """
        Gibt Exposure nach Trade-Close frei (Live Trading).

        Args:
            asset:         Asset-Bezeichner
            direction:     1 = Long, -1 = Short
            risk_fraction: Risiko des geschlossenen Trades
        """
        positions = self._live_positions.get(asset, [])
        try:
            positions.remove(float(risk_fraction))
        except ValueError:
            pass
        if not positions:
            self._live_positions.pop(asset, None)

    def current_exposure(self) -> dict[str, float]:
        """
        Gibt das aktuelle Exposure pro Asset zurück (Live Trading).

        Returns:
            Dict mit {asset: total_risk_fraction}, z.B. {"BTCUSDT": 0.04}
        """
        return {
            asset: round(sum(fractions), 6)
            for asset, fractions in self._live_positions.items()
        }

    def reset(self) -> None:
        """
        Setzt alle Positionen zurück.

        Verwende reset() zwischen Backtest-Runs wenn derselbe Manager
        für mehrere unabhängige Tests genutzt wird.
        """
        self._live_positions.clear()
        self._bt_slots[:] = 0.0
        self._asset_registry.clear()

    # ── Backtesting API ───────────────────────────────────────────────────────

    def apply_signal_filter(
        self,
        *,
        long_sig:         np.ndarray,
        short_sig:        np.ndarray,
        asset:            str,
        risk_fraction:    float,
        avg_hold_candles: int = 50,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Filtert Signal-Arrays um Exposure-Limits einzuhalten (Backtesting).

        Simuliert das Öffnen und Schließen von Positionen candle by candle.
        Jede Position wird für avg_hold_candles Kerzen als "offen" gezählt —
        danach wird sie aus dem Exposure-Tracking entfernt.

        Wenn mehrere Strategien denselben Manager-Instance teilen und
        apply_signal_filter() sequentiell aufrufen, akkumuliert sich das
        Exposure korrekt über alle Strategien — der Slot-State in
        self._bt_slots wird in-place von der Numba-Funktion modifiziert.

        Args:
            long_sig:          Boolean-Array der Long-Signale
            short_sig:         Boolean-Array der Short-Signale
            asset:             Asset-Bezeichner (z.B. "BTCUSDT") — identisch für
                               alle Strategien auf demselben Asset
            risk_fraction:     Risiko pro Trade (self.risk_percent der Strategie)
            avg_hold_candles:  Geschätzte Haltedauer in Kerzen. Konservativ wählen
                               (lieber höher) da Unterschätzung zu wenig Filterung
                               bedeutet. Default 50 ≈ ~50min bei 1m-Kerzen.
                               Tipp: max_trade_candles // 2 als Ausgangswert.

        Returns:
            (filtered_long, filtered_short): Kopien der Signal-Arrays mit
            blockierten Signalen auf False gesetzt.
        """
        if asset not in self._asset_registry:
            self._asset_registry[asset] = len(self._asset_registry)
        asset_id = self._asset_registry[asset]

        return _exposure_filter(
            long_sig.astype(np.bool_),
            short_sig.astype(np.bool_),
            self._bt_slots,
            np.int64(asset_id),
            float(risk_fraction),
            np.int64(avg_hold_candles),
            self.max_exposure_per_asset,
            np.int64(self.max_total_concurrent),
        )

    # ── Korrelationscheck ─────────────────────────────────────────────────────

    def correlation_check(
        self,
        equity_curves: dict[str, np.ndarray],
        *,
        threshold: float = 0.7,
    ) -> dict[tuple[str, str], float]:
        """
        Berechnet paarweise Pearson-Korrelation der Equity-Kurven.

        Gibt alle Paare zurück deren Korrelation über dem Threshold liegt.
        Verwendung: PortfolioOrchestrator entscheidet welche Strategie reduziert wird.

        Args:
            equity_curves: {strategy_name: np.ndarray} — kumulierte PnL-Vektoren.
                           Unterschiedliche Längen werden auf das kürzere Array getrimmt.
            threshold:     Pearson-ρ ab dem ein Paar als hoch-korreliert gilt (default 0.7)

        Returns:
            {("StratA", "StratB"): 0.84, ...} — nur Paare über Threshold, absteigend sortiert.
            Leeres Dict wenn < 2 Strategien oder kein Paar über Threshold.
        """
        names = list(equity_curves.keys())
        if len(names) < 2:
            return {}

        correlated: dict[tuple[str, str], float] = {}
        for a, b in combinations(names, 2):
            arr_a = equity_curves[a]
            arr_b = equity_curves[b]
            n     = min(len(arr_a), len(arr_b))
            if n < 10:
                continue

            arr_a = arr_a[:n]
            arr_b = arr_b[:n]

            std_a = float(np.std(arr_a, ddof=1))
            std_b = float(np.std(arr_b, ddof=1))
            if std_a < 1e-10 or std_b < 1e-10:
                continue

            rho = float(np.corrcoef(arr_a, arr_b)[0, 1])
            if rho > threshold:
                correlated[(a, b)] = round(rho, 4)

        return dict(sorted(correlated.items(), key=lambda x: x[1], reverse=True))

    # ── Hilfsmethoden ─────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        live_total = sum(len(v) for v in self._live_positions.values())
        bt_total   = int((self._bt_slots[:, 0] > 0).sum())
        return (
            f"PortfolioExposureManager("
            f"max_exposure={self.max_exposure_per_asset:.1%}, "
            f"max_concurrent={self.max_total_concurrent}, "
            f"live_open={live_total}, bt_simulated_open={bt_total})"
        )
