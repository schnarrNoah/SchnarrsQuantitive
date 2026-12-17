# M5 — LIVE-Mode Stufe 1: BinanceFeed + Live-Candlestick-Chart

Datum: 2026-07-11 · Status: freigegeben (User-Approval im Dialog)
Kontext: Dashboard-Meilensteine M1–M7; M1–M4 fertig auf `feature/result-store-wallet-v4`.
M5 liefert den Daten- und Chart-Unterbau für den LIVE-Trichterschritt — noch keine
Signale, keine Paper-Trades (das ist M6), keine Auswertung (M7).

## Ziel

Das v3-Dashboard bekommt eine vierte Trichterstufe LIVE mit einem CHART-Tab, der
Binance-Spot-Kerzen live anzeigt: Symbol wählbar, Timeframe umschaltbar
(1m/5m/15m/1h/4h), Aktualisierung per Polling alle 1,5 s.

## Komponenten

### 1. `src/live/feed.py` — BinanceFeed (neues Paket `src/live/`)

- `fetch_klines(*, symbol: str, interval: str, limit: int, start_time_ms: int | None)`
  → `GET https://api.binance.com/api/v3/klines` via `urllib.request`
  (gleiches Muster wie `src/data/external_fetcher.py`, keine neue Dependency).
  Rückgabe: Polars-DataFrame mit Spalten `t` (Datetime ms), `o/h/l/c/v` (Float32).
- Klasse `BinanceFeed`:
  - hält pro `(symbol, interval)` einen In-Memory-Buffer (max. ~500 Kerzen,
    ältere werden abgeschnitten),
  - `update(*, symbol: str, interval: str)` lädt beim ersten Aufruf die Historie
    (limit=500), danach inkrementell ab der Open-Time der letzten gepufferten
    Kerze: die letzte Kerze wird ersetzt (sie war noch nicht abgeschlossen),
    neuere werden angehängt,
  - `threading.Lock` um jede Buffer-Mutation (Dash-Callbacks laufen parallel),
  - Rückgabe von `update`: `{"candles": DataFrame, "error": str | None}` —
    bei Netzwerkfehler bleibt der alte Buffer stehen, `error` trägt die Meldung.
- Kein WebSocket, kein Hintergrund-Thread: jeder Fetch passiert synchron im
  Dash-Callback-Tick.

### 2. `src/view/tabs/live.py` — LIVE-Tab (Muster wie `tabs/trades.py`)

- `live_symbols()` leitet die Dropdown-Symbole aus den `assets:`-Einträgen der
  `active_strategies` in der config ab (`data/BTCUSDT` → `BTCUSDT`), dedupliziert
  und sortiert; Fallback `["BTCUSDT"]`, Default-Auswahl `BTCUSDT` falls
  vorhanden, sonst erstes Symbol.
- `live_layout()`:
  - Symbol-Dropdown (`dcc.Dropdown`, dunkles Theme),
  - Timeframe-Buttons `1m / 5m / 15m / 1h / 4h` im Stil der Mode-Buttons,
    aktiver TF hervorgehoben; `dcc.Store` hält den aktiven TF (Default `1m`),
  - `dcc.Graph` mit Candlestick-Chart (Theme-Farben, kein Rangeslider),
  - Status-Zeile: letzter Preis, Zeit des letzten Updates, `OFFLINE`-Hinweis
    (rot) bei Fetch-Fehler,
  - `dcc.Interval` (1500 ms) für das Polling.
- `register_live_callbacks(app)`:
  - Interval-Tick / Symbol-Wechsel / TF-Wechsel → `BinanceFeed.update()` →
    neue Figure + Status-Zeile,
  - TF-Button-Klick → Store + Button-Styles,
  - Interval-Gating: aktiv nur wenn `v3-mode == "live"` — kein Polling im
    Hintergrund, wenn ein anderer Mode offen ist.

### 3. Integration `src/view/webviewer_v3.py`

- `_MODE_TABS["live"] = [("CHART", "chart")]`, `_DEFAULT_TAB["live"] = "chart"`.
- Banner: vierter Mode-Button `LIVE` hinter `PORTFOLIO` mit Trichter-Pfeil.
- Mode-Switch-Callback, Button-Style-Callback und Content-Router um `live`
  erweitert; URL-Routing (`/live/chart`) fällt automatisch mit, da es
  `_MODE_TABS`-getrieben ist.
- Gate-Header: für `live` liefert `compute_gate_status` keine Einträge →
  leere Leiste (M7 füllt sie mit dem Decay-Wächter).
- Sidebar im LIVE-Mode: leer.
- `register_live_callbacks(app)` im bestehenden try/except-Block registrieren.
- Live-Layout wird wie die Portfolio-Tabs im `layout_cache` gehalten (das
  Layout ist statisch, alle Dynamik läuft über Callbacks).

## Fehlerbehandlung

- HTTP-Fehler/Timeout: alter Buffer + `OFFLINE`-Status, Log-Warning, kein Crash.
- Leere/ungültige API-Antwort: wie Fehlerfall behandeln.
- Kein Symbol aus der config ableitbar: Fallback `BTCUSDT`.

## Tests

- `tests/view/test_live_feed.py`: Kline-Parsing (Schema, Float32), Erst-Fetch,
  inkrementeller Merge (letzte Kerze ersetzt, neue angehängt), Buffer-Cap,
  Fehlerfall (Buffer bleibt, error gesetzt) — HTTP gemockt, keine echten Requests.
- `tests/view/test_v3_live_tab.py`: `live_symbols()`-Ableitung aus config,
  Layout enthält Dropdown/TF-Buttons/Graph/Interval, Interval-Gating-Logik,
  `_MODE_TABS`/Router kennen den live-Mode.

## Bewusst außerhalb des Scopes (YAGNI)

WebSocket-Streaming, Persistenz des Live-Buffers, L1–L4-Pipeline auf Live-Daten,
Paper-Trades, Trade-Drawings im Live-Chart, Alarme — alles M6/M7.
