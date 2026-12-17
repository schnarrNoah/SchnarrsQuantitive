"""
runner.py — LiveTestRunner (M6): Live-Test aller aktiven Strategien.

Daemon-Thread im Dash-Prozess. Pro abgeschlossener 1m-Kerze läuft für jedes
Strategie-Leg exakt der Backtest-Pfad (`strat.run_strategy()`) über den
Live-Buffer — kein zweiter Signal-Code. Der Runner repliziert nur die
Datenaufbereitung des Loaders:

    L0 (klines_to_l0_frame) → L1 (fvg_1min + SessionProcessor.extrema +
    join_external_data) → Kontext-Joins (Prefix {ticker}_, forward_fill)

Live-Trades = Trades mit Entry-Zeit ≥ Runner-Start (die Warmup-Historie
erzeugt historische Trades, die verworfen werden). Kommunikation zum UI
läuft ausschließlich über Dateien unter results/live/ — keine geteilten
Objekte zwischen Thread und Dash-Callbacks.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from src.core.log import get_logger
from src.live.feed import BinanceFeed, fetch_history, klines_to_l0_frame

_log = get_logger("live.runner")

_DEFAULT_SESSIONS = ["as", "lo", "ny", "sy"]
_DEFAULT_WARMUP_DAYS = 30
_DEFAULT_POLL_SECONDS = 2.0
_INTERVAL = "1m"   # Pipeline läuft wie der Backtest immer auf 1m.

# Bounds den gecachten Kontext-DataFrame pro Leg — der LIVE-Chart zeigt max.
# 500 Kerzen (_MAX_BUFFER_CANDLES in feed.py), 600 gibt Marge für
# Origin-Lookups nahe dem linken Fensterrand.
_CONTEXT_TAIL_ROWS = 600

# Persistierte Live-Trade-Spalten (Trade-Log + Zeit/Zuordnung).
_TRADE_KEY = ["entry_t", "direction", "leg"]


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_live_strategies(*, active_strategies: list, backtest_config: dict) -> list[dict]:
    """Baut Strategie-Instanzen für alle Einträge mit active: true —
    Standalone-Variante von Pipeline._build_strategies (ohne Orchestrator/
    PortfolioManager). Ladefehler überspringen den Eintrag, stoppen nie alle.

    Rückgabe je Eintrag: {name, strategy, legs: [{ticker, context_tickers}]}.
    """
    active = [conf for conf in (active_strategies or []) if conf.get("active", False)]
    balance_per_strategy = (
        float(backtest_config["balance"]) / len(active) if active else 0.0
    )

    entries: list[dict] = []
    for conf in active:
        name = conf.get("display_name", conf.get("class_name", "?"))
        try:
            module = importlib.import_module(conf["module_name"])
            cls = getattr(module, conf["class_name"])
            strategy = cls(
                name=name,
                initial_balance=balance_per_strategy,
                risk_percent=backtest_config["risk_percent"],
                entry_fee_rate=backtest_config["entry_fee_rate"],
                exit_fee_rate=backtest_config["exit_fee_rate"],
                slippage=backtest_config["slippage"],
                max_trade_candles=backtest_config["max_trade_candles"],
                max_leverage=backtest_config["max_leverage"],
                session=conf.get("session"),
                exclude_times=conf.get("exclude_times"),
                portfolio_manager=None,
            )
        except Exception as error:
            _log.warning("[LIVE] Strategie '%s' nicht ladbar (%s) — übersprungen.",
                         name, error)
            continue

        asset_paths = list(conf.get("assets") or [])
        all_tickers = [Path(p).name.upper() for p in asset_paths]
        trade_tickers = list(getattr(type(strategy), "TRADE_ASSETS", [])) \
                        or all_tickers[:1]
        try:
            strategy._setup_asset_properties(all_tickers)
        except Exception:
            _log.warning("[LIVE] '%s': _setup_asset_properties fehlgeschlagen.",
                         name, exc_info=True)

        legs = [{
            "ticker": ticker,
            "context_tickers": [t for t in all_tickers if t != ticker],
        } for ticker in trade_tickers if ticker in all_tickers]

        if not legs:
            _log.warning("[LIVE] '%s': keine Legs ableitbar — übersprungen.", name)
            continue
        entries.append({"name": name, "strategy": strategy, "legs": legs})

    return entries


def join_context_frames(*, primary: pl.DataFrame, contexts: dict) -> pl.DataFrame:
    """Kontext-Assets per Timestamp joinen — Spalten-Prefix {ticker}_,
    fehlende Timestamps forward-filled (wie Pipeline._join_context_assets)."""
    result = primary
    for ticker, ctx_frame in contexts.items():
        prefix = ticker.lower()
        rename = {c: f"{prefix}_{c}" for c in ctx_frame.columns if c != "t"}
        result = result.join(ctx_frame.rename(rename), on="t", how="left")
        result = result.with_columns(
            [pl.col(c).forward_fill() for c in rename.values()])
    return result


def extract_live_trades(
    *,
    trade_log: pl.DataFrame,
    equity_df: pl.DataFrame,
    started_at: datetime,
    strategy_name: str,
    leg: str,
) -> pl.DataFrame:
    """Mappt entry_idx/exit_idx auf Zeitstempel (Zeitachse = equity_df.t,
    die gefilterte Achse des Simulators) und behält nur Trades mit
    Entry ≥ started_at."""
    if trade_log is None or trade_log.is_empty() or "t" not in equity_df.columns:
        return pl.DataFrame()
    t_column = equity_df["t"]
    n = len(t_column)

    def _times(idx_col: str) -> pl.Series:
        idxs = [min(max(int(i), 0), n - 1) for i in trade_log[idx_col].to_list()]
        return pl.Series([t_column[i] for i in idxs])

    mapped = trade_log.with_columns(
        _times("entry_idx").alias("entry_t"),
        _times("exit_idx").alias("exit_t"),
        pl.lit(strategy_name).alias("strategy"),
        pl.lit(leg).alias("leg"),
    )
    return mapped.filter(pl.col("entry_t") >= pl.lit(started_at))


class LiveTestRunner:
    """Führt den Live-Test aus. `run_once()` ist ein synchron testbarer
    Poll-Zyklus; `start()` legt ihn in einen Daemon-Thread."""

    def __init__(
        self,
        *,
        project_root: Path,
        strategy_entries: list[dict],
        feed: "BinanceFeed | None" = None,
        results_root: "Path | None" = None,
        started_at: "datetime | None" = None,
        sessions: "list[str] | None" = None,
        warmup_days: int = _DEFAULT_WARMUP_DAYS,
        poll_seconds: float = _DEFAULT_POLL_SECONDS,
    ):
        self._project_root = Path(project_root)
        self._entries = strategy_entries
        self._warmup_days = warmup_days
        self._poll_seconds = poll_seconds
        self._feed = feed if feed is not None else BinanceFeed(
            max_candles=warmup_days * 1440 + 2880,
            to_frame=klines_to_l0_frame,
        )
        self._results_root = Path(results_root) if results_root is not None \
                             else self._project_root / "results" / "live"
        self._started_at = started_at or datetime.now(timezone.utc).replace(tzinfo=None)
        self._sessions = sessions if sessions is not None else _DEFAULT_SESSIONS
        self._last_closed: dict[str, object] = {}
        self._status: dict = {"strategies": {}}
        self._context_lock = threading.Lock()
        self._contexts: "dict[tuple[str, str], pl.DataFrame]" = {}
        self._thread: "threading.Thread | None" = None

    # ── Symbole ───────────────────────────────────────────────────────────────

    def _symbols(self) -> list[str]:
        symbols: set[str] = set()
        for entry in self._entries:
            for leg in entry["legs"]:
                symbols.add(leg["ticker"])
                symbols.update(leg["context_tickers"])
        return sorted(symbols)

    def get_context(self, *, strategy_name: str, ticker: str) -> "pl.DataFrame | None":
        """Letzter gecachter equity_df-Tail (≤ _CONTEXT_TAIL_ROWS Zeilen) für
        (strategy_name, ticker) — None falls noch kein Poll-Zyklus lief.
        Für das LIVE-Chart-Level-Overlay (tabs/live.py)."""
        with self._context_lock:
            return self._contexts.get((strategy_name, ticker))

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Startet den Daemon-Thread (idempotent)."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="live-test-runner")
        self._thread.start()
        _log.info("[LIVE] Runner gestartet — %d Strategien, Symbole: %s",
                  len(self._entries), ", ".join(self._symbols()))

    def _loop(self) -> None:
        try:
            self._seed_history()
        except Exception:
            _log.warning("[LIVE] Warmup-Historie fehlgeschlagen — Runner pollt weiter.",
                         exc_info=True)
        while True:
            try:
                self.run_once()
            except Exception:
                _log.warning("[LIVE] Poll-Zyklus fehlgeschlagen.", exc_info=True)
            time.sleep(self._poll_seconds)

    def _seed_history(self) -> None:
        for symbol in self._symbols():
            candles = fetch_history(symbol=symbol, interval=_INTERVAL,
                                    days=self._warmup_days,
                                    to_frame=klines_to_l0_frame)
            self._feed.seed(symbol=symbol, interval=_INTERVAL, candles=candles)
            _log.info("[LIVE] %s: %d Warmup-Kerzen geladen.", symbol, candles.height)

    # ── Ein Poll-Zyklus ───────────────────────────────────────────────────────

    def run_once(self) -> None:
        closed_by_symbol: dict[str, pl.DataFrame] = {}
        fresh_symbols: set[str] = set()

        for symbol in self._symbols():
            result = self._feed.update(symbol=symbol, interval=_INTERVAL)
            candles = result["candles"]
            if result["error"] or candles is None or candles.height < 2:
                continue
            closed = candles.head(candles.height - 1)   # letzte Kerze ist offen
            closed_by_symbol[symbol] = closed
            newest = closed["t"][-1]
            if self._last_closed.get(symbol) != newest:
                self._last_closed[symbol] = newest
                fresh_symbols.add(symbol)

        if fresh_symbols:
            l1_by_symbol = {
                symbol: self._compute_l1(symbol, closed)
                for symbol, closed in closed_by_symbol.items()
            }
            for entry in self._entries:
                self._run_entry(entry, l1_by_symbol, fresh_symbols)

        self._write_status()

    def _compute_l1(self, symbol: str, closed: pl.DataFrame) -> pl.DataFrame:
        from src.data.external_loader import join_external_data
        from src.indicators.fvg import fvg_1min
        from src.indicators.session_extrema import SessionProcessor

        lf = closed.lazy()
        lf = fvg_1min(lf)
        if self._sessions:
            lf = SessionProcessor.extrema(lf, self._sessions)
        lf = join_external_data(lf, self._project_root / "data" / symbol)
        return lf.collect()

    def _run_entry(self, entry: dict, l1_by_symbol: dict,
                   fresh_symbols: set) -> None:
        strategy = entry["strategy"]
        name = entry["name"]
        status = self._status["strategies"].setdefault(
            name, {"last_run_t": None, "n_live_trades": 0, "error": None})

        for leg in entry["legs"]:
            ticker = leg["ticker"]
            if ticker not in fresh_symbols or ticker not in l1_by_symbol:
                continue
            try:
                frame = l1_by_symbol[ticker]
                contexts = {t: l1_by_symbol[t] for t in leg["context_tickers"]
                            if t in l1_by_symbol}
                if contexts:
                    frame = join_context_frames(primary=frame, contexts=contexts)

                strategy.pnl_col = f"pnl_{strategy.name.lower()}_{ticker.lower()}"
                strategy.trade_log = pl.DataFrame()
                result = strategy.run_strategy(frame, {})
                with self._context_lock:
                    self._contexts[(name, ticker)] = \
                        result.equity_df.tail(_CONTEXT_TAIL_ROWS)

                live_trades = extract_live_trades(
                    trade_log=result.trade_log,
                    equity_df=result.equity_df,
                    started_at=self._started_at,
                    strategy_name=name,
                    leg=ticker,
                )
                appended_total = self._append_trades(name, live_trades)
                status["n_live_trades"] = appended_total
                status["last_run_t"] = str(self._last_closed.get(ticker))
                status["error"] = None
            except Exception as error:
                _log.warning("[LIVE] Strategie '%s' (%s) fehlgeschlagen: %s",
                             name, ticker, error, exc_info=True)
                status["error"] = str(error)

    # ── Persistenz ────────────────────────────────────────────────────────────

    def _append_trades(self, strategy_name: str, new_trades: pl.DataFrame) -> int:
        """Anti-Join gegen den Bestand (entry_t, direction, leg) + Append.
        Rückgabe: Gesamtzahl persistierter Live-Trades der Strategie."""
        out_dir = self._results_root / _slugify(strategy_name)
        out_path = out_dir / "trades.parquet"
        existing = pl.read_parquet(out_path) if out_path.exists() else None

        if new_trades is not None and not new_trades.is_empty():
            if existing is not None and existing.height > 0:
                fresh = new_trades.join(
                    existing.select(_TRADE_KEY), on=_TRADE_KEY, how="anti")
                combined = pl.concat([existing, fresh]) if fresh.height else existing
            else:
                combined = new_trades
            if existing is None or combined.height != existing.height:
                out_dir.mkdir(parents=True, exist_ok=True)
                combined.sort("entry_t").write_parquet(out_path, compression="lz4")
            return combined.height
        return existing.height if existing is not None else 0

    def _write_status(self) -> None:
        payload = {
            "started_at": str(self._started_at),
            "symbols": {s: str(t) for s, t in self._last_closed.items()},
            "strategies": self._status["strategies"],
            "updated_at": str(datetime.now(timezone.utc).replace(tzinfo=None)),
        }
        self._results_root.mkdir(parents=True, exist_ok=True)
        # Eindeutiger tmp-Name pro Schreibvorgang (PID + Objekt-id) — ein
        # geteilter "status.json.tmp"-Name kollidiert, sobald ein zweiter
        # Runner-Prozess denselben results_root beschreibt: beide schreiben
        # dieselbe tmp-Datei, der erste os.replace() räumt sie weg, der
        # zweite trifft auf FileNotFoundError.
        tmp_path = self._results_root / f"status.json.{os.getpid()}.{id(self)}.tmp"
        tmp_path.write_text(json.dumps(payload, indent=2))
        os.replace(tmp_path, self._results_root / "status.json")


# ── Default-Runner (Dashboard-Autostart) ──────────────────────────────────────

_default_runner: "LiveTestRunner | None" = None


def start_default_runner(*, project_root: Path) -> "LiveTestRunner | None":
    """Baut den Runner aus der config und startet ihn — idempotent.
    Wird von VisualizerV3.show() aufgerufen (nicht in _build_app, damit
    Tests keine Netzwerk-Seiteneffekte bekommen)."""
    global _default_runner
    if _default_runner is not None:
        return _default_runner

    import src.config.config as cfg
    live_config = getattr(cfg, "LIVE_CONFIG", {}) or {}
    if not live_config.get("enabled", False):
        _log.info("[LIVE] Runner deaktiviert (live.enabled: false).")
        return None

    # Paper-Konditionen (live.paper, Vererbung aus backtest:) — der Live-Test
    # tradet mit eigenem Kapital/Risiko/Fees, nie direkt mit den Backtest-Werten.
    entries = build_live_strategies(
        active_strategies=cfg.ACTIVE_STRATEGIES,
        backtest_config=live_config["paper"],
    )
    if not entries:
        _log.warning("[LIVE] Keine aktive Strategie ladbar — Runner startet nicht.")
        return None

    runner = LiveTestRunner(
        project_root=project_root,
        strategy_entries=entries,
        sessions=getattr(cfg, "SESSIONS_CONFIG", None) or _DEFAULT_SESSIONS,
        warmup_days=int(live_config.get("warmup_days", _DEFAULT_WARMUP_DAYS)),
        poll_seconds=float(live_config.get("poll_seconds", _DEFAULT_POLL_SECONDS)),
    )
    runner.start()
    _default_runner = runner
    return runner


def get_default_runner() -> "LiveTestRunner | None":
    """Die von start_default_runner() gestartete Singleton-Instanz — None
    falls noch nicht gestartet oder live.enabled: false. tabs/live.py nutzt
    dies, um den Indikator-Kontext für das Level-Overlay zu lesen."""
    return _default_runner
