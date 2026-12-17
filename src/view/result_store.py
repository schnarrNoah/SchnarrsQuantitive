"""
result_store.py — Artefakt-Schicht: persistiert Run-Ergebnisse nach
results/<run_id>/ und lädt sie wieder als StratView-Liste.

Ziel: eine leichtgewichtige "Wallet"-Dashboard-Ansicht kann starten, ohne
den Backtest neu zu rechnen. Dieses Modul ist reine Write/Load-Schicht —
der Pipeline-Hook (wann save_run() aufgerufen wird) und das Dashboard
selbst sind spätere Tasks.

Schema:
    results/<run_id>/
        manifest.json          schema_version, Config-Snapshot, Strategie-
                                Liste, portfolio_validation + orchestrator_
                                state (numpy-sanitized)
        strategies/<slug>/
            meta.json           name, role, status (Lebenszyklus, siehe
                                 gates.STRATEGY_STATUSES), pnl_key, sharpe,
                                 win_rate, pf, max_dd, net_pnl, n_trades,
                                 kpis, tm
            equity.parquet       eq_df (t, eq) — volle Kurve
            trades.parquet       tlog; fehlt wenn None
            candles.parquet      t/o/h/l/c + Level-Spalten (trade_drawings.
                                 _level_columns) für den Trade-Chart; fehlt
                                 wenn final_df kein OHLC hat (Equity-only)
            validation.pkl       {wfo, mc, regime} — numpy-lastig, daher
                                 pickle; Unpickle-Fehler ⇒ Felder None, nie
                                 fatal

run_id = UTC-Timestamp (lexikografisch sortierbar ⇒ max() = neuester Lauf).

raw_t/trade_contexts/fingerprint werden NICHT persistiert. Der Loader füllt
neutrale Platzhalter (final_df=None, raw_t=leeres int64-Array,
trade_contexts=[], fingerprint=None), damit der Wallet-Start schnell bleibt;
erst ensure_chart_data() lädt candles.parquet lazy nach und rekonstruiert
final_df/raw_t/trade_contexts für den Trade-Chart. Alle übrigen Konsumenten
sind None-geguarded (siehe callbacks.py).
"""
from __future__ import annotations

import json
import math
import pickle
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from src.view.data_prep import StratView, downsample_equity
from src.view.theme import to_pct_return

SCHEMA_VERSION = 1

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(*, name: str) -> str:
    """Filesystem-safe directory name for a strategy view, deduped by caller."""
    slug = _SLUG_RE.sub("_", name.strip().lower()).strip("_")
    return slug or "strategy"


def _make_unique_slug(*, name: str, taken: set[str]) -> str:
    base = _slugify(name=name)
    slug = base
    n = 2
    while slug in taken:
        slug = f"{base}_{n}"
        n += 1
    taken.add(slug)
    return slug


class _NumpySanitizingEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy arrays/scalars to plain Python types.

    Backstop only — _sanitize_for_json() is applied to the manifest's heavy
    sub-dicts (portfolio_validation, orchestrator_state, config_snapshot)
    BEFORE this encoder runs, so it handles the cases the encoder cannot
    (dropped DataFrames, stringified tuple-keys, NaN/Infinity -> None).
    """

    def default(self, o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        return super().default(o)


def _sanitize_for_json(value: Any) -> Any:
    """
    Recursively converts an arbitrary Python/numpy/polars/pandas value tree
    into something json.dumps can handle:
      - numpy array            -> list
      - numpy scalar            -> python scalar (.item())
      - pl.DataFrame / pd.DataFrame -> DROPPED (returns a sentinel the caller
        removes) — the wallet never needs raw frames in the manifest, and
        DataFrames are not JSON-serializable at all.
      - dict with tuple (or other non-str) keys -> stringified keys
        (tuple keys joined with "|", everything else via str())
      - set                     -> list
      - float NaN/Infinity      -> None (not valid JSON)
      - everything else is returned unchanged (backstopped by
        _NumpySanitizingEncoder at dump time).
    """
    if isinstance(value, (pl.DataFrame, pd.DataFrame)):
        return _DROP_SENTINEL
    if isinstance(value, np.ndarray):
        return _sanitize_for_json(value.tolist())
    if isinstance(value, np.generic):
        return _sanitize_for_json(value.item())
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            sanitized_v = _sanitize_for_json(v)
            if sanitized_v is _DROP_SENTINEL:
                continue
            out[_sanitize_key(k)] = sanitized_v
        return out
    if isinstance(value, (list, tuple, set)):
        items = [_sanitize_for_json(v) for v in value]
        return [v for v in items if v is not _DROP_SENTINEL]
    return value


class _DropSentinel:
    """Marker returned by _sanitize_for_json() for values to omit entirely."""


_DROP_SENTINEL = _DropSentinel()


def _sanitize_key(key: Any) -> str:
    """JSON object keys must be strings. Tuple keys (e.g. correlation_matrix's
    (strategy_a, strategy_b) pairs) become "a|b"; anything else uses str()."""
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return "|".join(str(part) for part in key)
    return str(key)


def _new_run_id() -> str:
    # microsecond precision ⇒ lexicographically unique even for fast successive calls
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def save_run(
    *,
    strategy_views:      "list[StratView]",
    portfolio_validation: dict,
    orchestrator_state:   dict,
    results_root:         Path,
    config_snapshot:      "dict | None" = None,
) -> Path:
    """
    Persists one backtest run to results_root/<run_id>/. Returns the run
    directory. run_id is a UTC timestamp, so lexicographic max == latest run.
    """
    results_root = Path(results_root)
    run_dir = results_root / _new_run_id()
    strategies_dir = run_dir / "strategies"
    strategies_dir.mkdir(parents=True, exist_ok=True)

    taken_slugs: set[str] = set()
    strategy_entries: list[dict] = []

    for view in strategy_views:
        slug = _make_unique_slug(name=view["name"], taken=taken_slugs)
        strategy_entries.append({"name": view["name"], "slug": slug})
        _save_strategy(strat_dir=strategies_dir / slug, view=view)

    manifest = {
        "schema_version":       SCHEMA_VERSION,
        "config":               _sanitize_for_json(config_snapshot or {}),
        "strategies":           strategy_entries,
        "portfolio_validation": _sanitize_for_json(portfolio_validation),
        "orchestrator_state":   _sanitize_for_json(orchestrator_state),
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, cls=_NumpySanitizingEncoder, indent=2)
    )
    return run_dir


def _save_strategy(*, strat_dir: Path, view: "StratView") -> None:
    strat_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "name":     view["name"],
        "role":     view["role"],
        # Herkunfts-Hypothese (Research-Tab-Kanban) — "" wenn ohne Hypothese
        # angelegt oder ein Alt-Run vor Einführung dieses Felds.
        "hypothesis_id": view.get("hypothesis_id") or "",
        # Lebenszyklus-Status (M4): Channel-Views tragen noch keinen.
        "status":   view.get("status") or "candidate",
        "pnl_key":  view["pnl_key"],
        "sharpe":   view["sharpe"],
        "win_rate": view["win_rate"],
        "pf":       view["pf"],
        "max_dd":   view["max_dd"],
        "net_pnl":  view["net_pnl"],
        "n_trades": view["n_trades"],
        "kpis":     view["kpis"],
        "tm":       view["tm"],
    }
    (strat_dir / "meta.json").write_text(
        json.dumps(meta, cls=_NumpySanitizingEncoder, indent=2)
    )

    view["eq_df"].write_parquet(strat_dir / "equity.parquet")

    tlog = view["tlog"]
    if tlog is not None:
        tlog.write_parquet(strat_dir / "trades.parquet")

    candles = _chart_columns_frame(final_df=view.get("final_df"))
    if candles is not None:
        candles.write_parquet(strat_dir / "candles.parquet")

    validation = {"wfo": view["wfo"], "mc": view["mc"],
                  "regime": view["regime"], "cpcv": view.get("cpcv")}
    with open(strat_dir / "validation.pkl", "wb") as fh:
        pickle.dump(validation, fh)


_CANDLE_BASE_COLS = ["t", "o", "h", "l", "c"]


def _chart_columns_frame(*, final_df: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """Reduziert final_df auf die Spalten, die der Trade-Chart braucht
    (OHLC + Level-Spalten). None wenn kein OHLC vorhanden (Equity-only)."""
    if final_df is None or not set(_CANDLE_BASE_COLS).issubset(final_df.columns):
        return None
    from src.view.trade_drawings import _level_columns
    keep = _CANDLE_BASE_COLS + sorted(_level_columns(set(final_df.columns)))
    return final_df.select(keep)


def load_run(*, run_directory: Path) -> "list[StratView]":
    """Loads all persisted strategy views from a run directory, in save order."""
    run_directory = Path(run_directory)
    manifest = load_manifest(run_directory=run_directory)
    strategies_dir = run_directory / "strategies"

    # Manifest keys strategies by slug (unique even for duplicate names);
    # fall back to a directory scan when the manifest carries no entries.
    entries = manifest.get("strategies") or [
        {"slug": p.name} for p in sorted(strategies_dir.iterdir()) if p.is_dir()
    ]
    views: list[StratView] = []
    for entry in entries:
        # A hand-edited manifest could carry an entry without a "slug" —
        # skip it rather than KeyError; the directory-scan fallback above
        # already covers "no entries at all".
        slug = entry.get("slug")
        if not slug:
            continue
        strat_dir = strategies_dir / slug
        if strat_dir.is_dir():
            views.append(_load_strategy(strat_dir=strat_dir))
    return views


def _load_strategy(*, strat_dir: Path) -> "StratView":
    meta = json.loads((strat_dir / "meta.json").read_text())
    candles_path = strat_dir / "candles.parquet"

    eq_df = pl.read_parquet(strat_dir / "equity.parquet")
    eq_arr = eq_df["eq"].to_numpy().astype(np.float64)
    t_arr = eq_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    start = float(eq_arr[0]) if len(eq_arr) > 0 and eq_arr[0] != 0.0 else 1.0
    eq_pct = to_pct_return(eq_arr, start)
    eq_ds, t_ds = downsample_equity(equity=eq_pct, timestamps=t_arr)

    trades_path = strat_dir / "trades.parquet"
    tlog = pl.read_parquet(trades_path) if trades_path.exists() else None

    wfo, mc, regime, cpcv = None, {}, None, None
    validation_path = strat_dir / "validation.pkl"
    if validation_path.exists():
        try:
            with open(validation_path, "rb") as fh:
                validation = pickle.load(fh)
            wfo = validation.get("wfo")
            mc = validation.get("mc") or {}
            regime = validation.get("regime")
            cpcv = validation.get("cpcv")   # Alt-Runs: Key fehlt ⇒ None
        except Exception:
            pass  # corrupt/unreadable pickle ⇒ degrade to neutral defaults, never raise

    return {
        "name":           meta["name"],
        "role":           meta["role"],
        "hypothesis_id":  meta.get("hypothesis_id", ""),
        "status":         meta.get("status") or "candidate",
        "pnl_key":        meta["pnl_key"],
        "sharpe":         meta["sharpe"],
        "win_rate":       meta["win_rate"],
        "pf":             meta["pf"],
        "max_dd":         meta["max_dd"],
        "net_pnl":        meta["net_pnl"],
        "n_trades":       meta["n_trades"],
        "eq_ds":          eq_ds,
        "t_ds":           t_ds,
        "eq_df":          eq_df,
        "tlog":           tlog,
        "wfo":            wfo,
        "mc":             mc,
        "regime":         regime,
        "cpcv":           cpcv,
        "kpis":           meta["kpis"],
        "tm":             meta["tm"],
        "final_df":       None,
        "raw_t":          np.empty(0, dtype=np.int64),
        "trade_contexts": [],
        "fingerprint":    None,
        "candles_path":   candles_path if candles_path.exists() else None,
    }


def set_strategy_status(*, run_directory: Path, strategy_name: str,
                        status: str) -> None:
    """Setzt den Lebenszyklus-Status einer Strategie in ihrer meta.json.

    Raises ValueError bei unbekanntem Status oder unbekannter Strategie —
    ein Tippfehler darf nie stillschweigend einen neuen Status erfinden.
    """
    from src.view.gates import STRATEGY_STATUSES
    if status not in STRATEGY_STATUSES:
        raise ValueError(
            f"Unbekannter Status {status!r} — erlaubt: {STRATEGY_STATUSES}")

    run_directory = Path(run_directory)
    manifest = load_manifest(run_directory=run_directory)
    slug = next((e.get("slug") for e in manifest.get("strategies", [])
                 if e.get("name") == strategy_name), None)
    if slug is None:
        raise ValueError(
            f"Strategie {strategy_name!r} nicht im Run {run_directory.name}")

    meta_path = run_directory / "strategies" / slug / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["status"] = status
    meta_path.write_text(json.dumps(meta, cls=_NumpySanitizingEncoder, indent=2))


_RUN_ID_RE = re.compile(r"^\d{8}T\d{12}Z$")  # z.B. 20260723T143924360026Z


def latest_run_directory(*, results_root: Path) -> "Path | None":
    """Returns the lexicographically max (= newest) run directory, or None.

    Filtert auf das run_id-Format (UTC-Timestamp) — results/ enthält seit
    M6 zusätzlich results/live/ (Live-Runner-Output, kein Backtest-Run).
    "live" sortiert lexikographisch nach jedem Timestamp (Kleinbuchstabe >
    Ziffer in ASCII) und würde ungefiltert jeden echten Run verdecken.
    """
    results_root = Path(results_root)
    if not results_root.exists():
        return None
    run_dirs = [p for p in results_root.iterdir()
                if p.is_dir() and _RUN_ID_RE.match(p.name)]
    if not run_dirs:
        return None
    return max(run_dirs, key=lambda p: p.name)


def load_manifest(*, run_directory: Path) -> dict:
    """Loads manifest.json from a run directory."""
    run_directory = Path(run_directory)
    return json.loads((run_directory / "manifest.json").read_text())


def ensure_chart_data(*, view: "StratView") -> bool:
    """Lädt Candles + Trade-Kontexte lazy in einen Artifact-StratView.

    Mutiert view IN PLACE (final_df, raw_t, trade_contexts) — dieselbe
    Instanz, die die Dash-Callbacks als Closure halten. Channel-Modus
    (final_df schon im Speicher) ist ein No-Op. Returns True, wenn danach
    Chart-Daten verfügbar sind.
    """
    if view.get("final_df") is not None:
        return True

    candles_path = view.get("candles_path")
    if candles_path is None or not Path(candles_path).exists():
        return False

    df = pl.read_parquet(candles_path)
    view["final_df"] = df
    view["raw_t"] = df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()

    tlog = view.get("tlog")
    entry_indices = (
        tlog["entry_idx"].cast(pl.Int64).to_list()
        if tlog is not None and "entry_idx" in tlog.columns
        else []
    )
    from src.view.trade_drawings import batch_extract_contexts
    view["trade_contexts"] = batch_extract_contexts(df, entry_indices)
    return True
