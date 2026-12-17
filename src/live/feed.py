"""
feed.py — BinanceFeed: Spot-Klines via REST-Polling für den LIVE-Mode (M5).

Kein WebSocket, kein Hintergrund-Thread: jeder Fetch läuft synchron im
Dash-Callback-Tick (dcc.Interval). Der Buffer pro (symbol, interval) wird
inkrementell aktualisiert — die letzte gepufferte Kerze war beim vorherigen
Poll noch offen und wird durch die frische Version ersetzt (unique keep=last),
neuere Kerzen werden angehängt.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from urllib.parse import urlencode

import polars as pl

from src.core.log import get_logger

_log = get_logger("live.feed")

_KLINES_URL         = "https://api.binance.com/api/v3/klines"
_MAX_BUFFER_CANDLES = 500

# Von Binance direkt lieferbare Timeframes des LIVE-Charts (kein Resampling).
VALID_INTERVALS = ("1m", "5m", "15m", "1h", "4h")

_EMPTY_FRAME = pl.DataFrame(schema={
    "t": pl.Datetime("ms"),
    "o": pl.Float32, "h": pl.Float32, "l": pl.Float32,
    "c": pl.Float32, "v": pl.Float32,
})

# L0-Schema wie src/data/reader.py — der Live-Runner füttert damit denselben
# Pipeline-Pfad wie der Backtest.
_EMPTY_L0_FRAME = pl.DataFrame(schema={
    "t": pl.Datetime("ms"),
    "o": pl.Float32, "h": pl.Float32, "l": pl.Float32,
    "c": pl.Float32, "v": pl.Float32,
    "buy_vol": pl.Float32, "sell_vol": pl.Float32, "delta": pl.Float32,
    "t_int": pl.Int32,
})


def _http_get_json(url: str, *, retries: int = 1, retry_delay: float = 0.3) -> list:
    """GET + JSON-Parse mit einem stillen Retry: einzelne Timeouts/Hänger sind
    bei REST-Polling im Sekundentakt normal und sollen nicht sofort als Fehler
    geloggt werden (der Aufrufer loggt erst, wenn auch der Retry scheitert)."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "QuantProjects/1.0"})
    last_error: Exception
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.loads(response.read().decode())
        except Exception as error:
            last_error = error
            if attempt < retries:
                time.sleep(retry_delay)
    raise last_error


def klines_to_frame(raw: list) -> pl.DataFrame:
    """Binance-Kline-Rows → DataFrame t/o/h/l/c/v (Datetime ms, Float32)."""
    if not raw:
        return _EMPTY_FRAME.clone()
    return pl.DataFrame({
        "t": [int(row[0])   for row in raw],
        "o": [float(row[1]) for row in raw],
        "h": [float(row[2]) for row in raw],
        "l": [float(row[3]) for row in raw],
        "c": [float(row[4]) for row in raw],
        "v": [float(row[5]) for row in raw],
    }).with_columns(
        pl.from_epoch("t", time_unit="ms").cast(pl.Datetime("ms")).alias("t"),
        pl.col("o").cast(pl.Float32), pl.col("h").cast(pl.Float32),
        pl.col("l").cast(pl.Float32), pl.col("c").cast(pl.Float32),
        pl.col("v").cast(pl.Float32),
    )


def klines_to_l0_frame(raw: list) -> pl.DataFrame:
    """Binance-Kline-Rows → L0-Schema des Backtests (reader.py):
    t/o/h/l/c/v + buy_vol (taker buy, Feld 9), sell_vol = v − buy_vol,
    delta, t_int (Sekunden seit Mitternacht UTC, Int32)."""
    if not raw:
        return _EMPTY_L0_FRAME.clone()
    return pl.DataFrame({
        "t":       [int(row[0])   for row in raw],
        "o":       [float(row[1]) for row in raw],
        "h":       [float(row[2]) for row in raw],
        "l":       [float(row[3]) for row in raw],
        "c":       [float(row[4]) for row in raw],
        "v":       [float(row[5]) for row in raw],
        "buy_vol": [float(row[9]) for row in raw],
    }).with_columns(
        pl.from_epoch("t", time_unit="ms").cast(pl.Datetime("ms")).alias("t"),
        pl.col("o").cast(pl.Float32), pl.col("h").cast(pl.Float32),
        pl.col("l").cast(pl.Float32), pl.col("c").cast(pl.Float32),
        pl.col("v").cast(pl.Float32), pl.col("buy_vol").cast(pl.Float32),
    ).with_columns(
        (pl.col("v") - pl.col("buy_vol")).cast(pl.Float32).alias("sell_vol"),
    ).with_columns(
        (pl.col("buy_vol") - pl.col("sell_vol")).cast(pl.Float32).alias("delta"),
        (
            pl.col("t").dt.hour().cast(pl.Int32) * 3600 +
            pl.col("t").dt.minute().cast(pl.Int32) * 60 +
            pl.col("t").dt.second().cast(pl.Int32)
        ).alias("t_int"),
    )


def fetch_klines(
    *,
    symbol: str,
    interval: str,
    limit: int = _MAX_BUFFER_CANDLES,
    start_time_ms: "int | None" = None,
    to_frame=klines_to_frame,
) -> pl.DataFrame:
    """Ein REST-Aufruf GET /api/v3/klines → geparster Kerzen-Frame."""
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time_ms is not None:
        params["startTime"] = start_time_ms
    return to_frame(_http_get_json(f"{_KLINES_URL}?{urlencode(params)}"))


def fetch_history(
    *,
    symbol: str,
    interval: str,
    days: int,
    to_frame=klines_to_frame,
) -> pl.DataFrame:
    """Paginierte Warmup-Historie: lädt ab now−days in 1000er-Seiten, bis eine
    Seite kürzer als 1000 ist (= Gegenwart erreicht)."""
    start_ms = int(time.time() * 1000) - days * 86_400_000
    raw_rows: list = []
    while True:
        page = _http_get_json(
            f"{_KLINES_URL}?{urlencode({'symbol': symbol, 'interval': interval, 'limit': 1000, 'startTime': start_ms})}"
        )
        if not page:
            break
        raw_rows.extend(page)
        if len(page) < 1000:
            break
        start_ms = int(page[-1][0]) + 1
        time.sleep(0.05)   # Binance Rate-Limit: freundlich bleiben
    return to_frame(raw_rows)


def _merge_candles(
    buffered: "pl.DataFrame | None",
    fresh: pl.DataFrame,
    *,
    max_candles: int = _MAX_BUFFER_CANDLES,
) -> pl.DataFrame:
    if buffered is None or buffered.is_empty():
        merged = fresh
    elif fresh.is_empty():
        merged = buffered
    else:
        merged = pl.concat([buffered, fresh]) \
                   .unique(subset="t", keep="last").sort("t")
    if merged.height > max_candles:
        merged = merged.tail(max_candles)
    return merged


class BinanceFeed:
    """Hält pro (symbol, interval) einen Kerzen-Buffer und aktualisiert ihn
    inkrementell. Der Lock schützt die Buffer-Map — Dash-Callbacks können
    parallel laufen.

    max_candles/to_frame sind Instanz-Parameter: der Chart nutzt die Defaults
    (500 Kerzen, schlankes Schema), der LiveTestRunner eine eigene Instanz mit
    L0-Parser und Warmup-tiefem Cap."""

    def __init__(self, *, max_candles: "int | None" = None, to_frame=klines_to_frame):
        self._buffers: "dict[tuple[str, str], pl.DataFrame]" = {}
        self._lock = threading.Lock()
        # None = Modul-Default (monkeypatchbar in Tests) zur Aufruf-Zeit lesen.
        self._max_candles = max_candles
        self._to_frame = to_frame

    def _cap(self) -> int:
        return self._max_candles if self._max_candles is not None \
               else _MAX_BUFFER_CANDLES

    def seed(self, *, symbol: str, interval: str, candles: pl.DataFrame) -> None:
        """Setzt einen vorab geladenen History-Buffer (z. B. fetch_history)."""
        with self._lock:
            self._buffers[(symbol, interval)] = candles

    def update(self, *, symbol: str, interval: str) -> dict:
        """Ein Poll-Tick: Erst-Fetch der Historie, danach inkrementell ab der
        Open-Time der letzten gepufferten (noch offenen) Kerze. Bei Fehlern
        bleibt der alte Buffer stehen und `error` trägt die Meldung."""
        key = (symbol, interval)
        with self._lock:
            buffered = self._buffers.get(key)

        try:
            if buffered is None or buffered.is_empty():
                fresh = fetch_klines(symbol=symbol, interval=interval,
                                     to_frame=self._to_frame)
            else:
                last_open_ms = int(buffered["t"].cast(pl.Int64)[-1])
                fresh = fetch_klines(symbol=symbol, interval=interval,
                                     start_time_ms=last_open_ms,
                                     to_frame=self._to_frame)
        except Exception as error:
            _log.warning("BinanceFeed-Update %s/%s fehlgeschlagen: %s",
                         symbol, interval, error)
            return {"candles": buffered, "error": str(error)}

        merged = _merge_candles(buffered, fresh, max_candles=self._cap())
        with self._lock:
            self._buffers[key] = merged
        return {"candles": merged, "error": None}
