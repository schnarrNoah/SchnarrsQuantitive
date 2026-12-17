"""
M5: BinanceFeed — Spot-Klines via REST, In-Memory-Buffer, inkrementeller Merge.
HTTP ist komplett gemockt (monkeypatch auf src.live.feed._http_get_json).
"""
from __future__ import annotations

import polars as pl
import pytest


def _kline(t_ms: int, o: float, h: float, l: float, c: float, v: float = 1.0,
           buy_vol: float = 0.6) -> list:
    # Binance-Kline-Row: [openTime, open, high, low, close, volume, closeTime,
    #                     quoteVol, nTrades, takerBuyBaseVol, takerBuyQuoteVol, ignore]
    return [t_ms, str(o), str(h), str(l), str(c), str(v),
            t_ms + 59_999, "0", 0, str(buy_vol), "0", "0"]


# ── klines_to_frame ───────────────────────────────────────────────────────────

def test_klines_to_frame_schema_and_dtypes():
    from src.live.feed import klines_to_frame
    frame = klines_to_frame([_kline(1_700_000_000_000, 100, 101, 99, 100.5)])
    assert frame.columns == ["t", "o", "h", "l", "c", "v"]
    assert frame["t"].dtype == pl.Datetime("ms")
    for col in ("o", "h", "l", "c", "v"):
        assert frame[col].dtype == pl.Float32
    assert frame["c"][0] == pytest.approx(100.5)


def test_klines_to_frame_empty_input():
    from src.live.feed import klines_to_frame
    frame = klines_to_frame([])
    assert frame.is_empty()
    assert frame.columns == ["t", "o", "h", "l", "c", "v"]


# ── _http_get_json (Retry bei transienten Netzwerkfehlern) ─────────────────────

def test_http_get_json_retries_once_then_succeeds(monkeypatch):
    import json as json_module
    import src.live.feed as feed

    class _FakeResponse:
        def __init__(self, payload: bytes):
            self._payload = payload
        def read(self):
            return self._payload
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False

    calls = {"n": 0}

    def _fake_urlopen(_request, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("timed out")
        return _FakeResponse(json_module.dumps([1, 2, 3]).encode())

    monkeypatch.setattr(feed.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(feed.time, "sleep", lambda _s: None)
    result = feed._http_get_json("https://example.com")
    assert result == [1, 2, 3]
    assert calls["n"] == 2


def test_http_get_json_raises_after_retry_exhausted(monkeypatch):
    import src.live.feed as feed

    calls = {"n": 0}

    def _fake_urlopen(_request, timeout):
        calls["n"] += 1
        raise TimeoutError("timed out")

    monkeypatch.setattr(feed.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(feed.time, "sleep", lambda _s: None)
    with pytest.raises(TimeoutError):
        feed._http_get_json("https://example.com")
    assert calls["n"] == 2   # Erstversuch + ein Retry


# ── fetch_klines ──────────────────────────────────────────────────────────────

def test_fetch_klines_builds_url_with_params(monkeypatch):
    import src.live.feed as feed
    captured = {}

    def _fake(url):
        captured["url"] = url
        return [_kline(1_700_000_000_000, 1, 2, 0.5, 1.5)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    frame = feed.fetch_klines(symbol="BTCUSDT", interval="1m",
                              start_time_ms=1_700_000_000_000)
    assert "symbol=BTCUSDT" in captured["url"]
    assert "interval=1m" in captured["url"]
    assert "startTime=1700000000000" in captured["url"]
    assert frame.height == 1


# ── BinanceFeed.update ────────────────────────────────────────────────────────

def test_update_first_call_fetches_history(monkeypatch):
    import src.live.feed as feed
    calls = []

    def _fake(url):
        calls.append(url)
        return [_kline(1_700_000_000_000 + i * 60_000, 100, 101, 99, 100)
                for i in range(3)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    result = feed.BinanceFeed().update(symbol="BTCUSDT", interval="1m")
    assert result["error"] is None
    assert result["candles"].height == 3
    assert "startTime" not in calls[0]


def test_update_incremental_replaces_open_candle(monkeypatch):
    import src.live.feed as feed
    t0 = 1_700_000_000_000
    responses = [
        [_kline(t0, 100, 101, 99, 100), _kline(t0 + 60_000, 100, 102, 100, 101)],
        # Zweiter Poll: letzte Kerze (t0+60k) abgeschlossen mit neuem Close,
        # plus eine neue offene Kerze.
        [_kline(t0 + 60_000, 100, 103, 100, 102.5),
         _kline(t0 + 120_000, 102.5, 104, 102, 103)],
    ]
    urls = []

    def _fake(url):
        urls.append(url)
        return responses[len(urls) - 1]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    binance_feed = feed.BinanceFeed()
    binance_feed.update(symbol="BTCUSDT", interval="1m")
    result = binance_feed.update(symbol="BTCUSDT", interval="1m")

    candles = result["candles"]
    assert f"startTime={t0 + 60_000}" in urls[1]
    assert candles.height == 3
    # Die vormals offene Kerze wurde durch die frische Version ersetzt.
    assert candles.filter(
        pl.col("t").cast(pl.Int64) == t0 + 60_000)["c"][0] == pytest.approx(102.5)


def test_update_caps_buffer(monkeypatch):
    import src.live.feed as feed
    monkeypatch.setattr(feed, "_MAX_BUFFER_CANDLES", 5)

    def _fake(url):
        return [_kline(1_700_000_000_000 + i * 60_000, 1, 2, 0.5, 1)
                for i in range(8)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    result = feed.BinanceFeed().update(symbol="BTCUSDT", interval="1m")
    assert result["candles"].height == 5


def test_update_keeps_buffer_on_error(monkeypatch):
    import src.live.feed as feed
    state = {"fail": False}

    def _fake(url):
        if state["fail"]:
            raise OSError("network down")
        return [_kline(1_700_000_000_000, 100, 101, 99, 100)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    binance_feed = feed.BinanceFeed()
    first = binance_feed.update(symbol="BTCUSDT", interval="1m")
    state["fail"] = True
    second = binance_feed.update(symbol="BTCUSDT", interval="1m")
    assert second["error"] is not None
    assert second["candles"].height == first["candles"].height


def test_buffers_are_isolated_per_symbol_and_interval(monkeypatch):
    import src.live.feed as feed

    def _fake(url):
        return [_kline(1_700_000_000_000, 100, 101, 99, 100)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    binance_feed = feed.BinanceFeed()
    binance_feed.update(symbol="BTCUSDT", interval="1m")
    result = binance_feed.update(symbol="ETHUSDT", interval="5m")
    assert result["candles"].height == 1


# ── klines_to_l0_frame (M6) ───────────────────────────────────────────────────

def test_l0_frame_matches_reader_schema():
    from src.live.feed import klines_to_l0_frame
    # 2023-11-14 22:13:20 UTC → t_int = 22*3600 + 13*60 + 20 = 80000
    frame = klines_to_l0_frame([_kline(1_700_000_000_000, 100, 101, 99, 100.5,
                                       v=10.0, buy_vol=6.0)])
    assert frame.columns == ["t", "o", "h", "l", "c", "v",
                             "buy_vol", "sell_vol", "delta", "t_int"]
    assert frame["t"].dtype == pl.Datetime("ms")
    for col in ("o", "h", "l", "c", "v", "buy_vol", "sell_vol", "delta"):
        assert frame[col].dtype == pl.Float32, col
    assert frame["t_int"].dtype == pl.Int32
    assert frame["buy_vol"][0] == pytest.approx(6.0)
    assert frame["sell_vol"][0] == pytest.approx(4.0)   # v − buy_vol
    assert frame["delta"][0] == pytest.approx(2.0)      # buy − sell
    assert frame["t_int"][0] == 80_000


def test_l0_frame_empty_input():
    from src.live.feed import klines_to_l0_frame
    frame = klines_to_l0_frame([])
    assert frame.is_empty()
    assert frame.columns == ["t", "o", "h", "l", "c", "v",
                             "buy_vol", "sell_vol", "delta", "t_int"]


# ── fetch_history (M6) ────────────────────────────────────────────────────────

def test_fetch_history_paginates_until_short_page(monkeypatch):
    import src.live.feed as feed
    t0 = 1_700_000_000_000
    pages = [
        [_kline(t0 + i * 60_000, 1, 2, 0.5, 1) for i in range(1000)],
        [_kline(t0 + (1000 + i) * 60_000, 1, 2, 0.5, 1) for i in range(10)],
    ]
    urls = []

    def _fake(url):
        urls.append(url)
        return pages[len(urls) - 1]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    monkeypatch.setattr(feed.time, "sleep", lambda _s: None)
    frame = feed.fetch_history(symbol="BTCUSDT", interval="1m", days=30)
    assert len(urls) == 2
    assert frame.height == 1010
    # Zweite Seite setzt hinter der letzten Kerze der ersten auf.
    assert f"startTime={t0 + 999 * 60_000 + 1}" in urls[1]


# ── seed + max_candles (M6) ───────────────────────────────────────────────────

def test_seeded_buffer_updates_incrementally(monkeypatch):
    import src.live.feed as feed
    t0 = 1_700_000_000_000
    history = feed.klines_to_frame(
        [_kline(t0 + i * 60_000, 1, 2, 0.5, 1) for i in range(10)])
    urls = []

    def _fake(url):
        urls.append(url)
        return [_kline(t0 + 9 * 60_000, 1, 2, 0.5, 1.5),
                _kline(t0 + 10 * 60_000, 1.5, 2, 1, 1.6)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    binance_feed = feed.BinanceFeed(max_candles=10_000)
    binance_feed.seed(symbol="BTCUSDT", interval="1m", candles=history)
    result = binance_feed.update(symbol="BTCUSDT", interval="1m")
    assert f"startTime={t0 + 9 * 60_000}" in urls[0]
    assert result["candles"].height == 11


def test_instance_max_candles_overrides_default(monkeypatch):
    import src.live.feed as feed

    def _fake(url):
        return [_kline(1_700_000_000_000 + i * 60_000, 1, 2, 0.5, 1)
                for i in range(20)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    result = feed.BinanceFeed(max_candles=7).update(symbol="BTCUSDT", interval="1m")
    assert result["candles"].height == 7
