from __future__ import annotations

from yaml import safe_load
from pathlib import Path
from src.simulation.slippage import SlippageModel
from src.core.license import License, LicenseError
from src.core.errors import PipelineConfigError

try:
    from pydantic import BaseModel, ConfigDict, Field, ValidationError
    _PYDANTIC_AVAILABLE = True
except ImportError:
    _PYDANTIC_AVAILABLE = False

# Basis-Path dynamic
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ── Pydantic schema for critical config fields ────────────────────────────────

if _PYDANTIC_AVAILABLE:
    class _BacktestSchema(BaseModel):
        model_config = ConfigDict(extra="allow")

        balance:      float = Field(gt=0,   description="Startkapital > 0")
        risk_percent: float = Field(gt=0, le=1, description="Risiko in (0, 1]")
        slippage:     float = Field(ge=0,   description="Slippage >= 0")
        max_leverage: float = Field(ge=1,   description="Hebel >= 1")

    class _ConfigSchema(BaseModel):
        model_config = ConfigDict(extra="allow")

        backtest: _BacktestSchema


def _pydantic_validate(data: dict) -> None:
    """Pydantic-Validierung der kritischen Kern-Felder — wirft PipelineConfigError."""
    if not _PYDANTIC_AVAILABLE:
        return
    bt = data.get("backtest", {})
    # Fehlende Pflichtfelder → bereits durch _validate_config() abgefangen.
    # Hier nur type/range-Validierung für die vier kritischen Felder.
    partial = {
        "backtest": {
            "balance":      bt.get("balance",      0),
            "risk_percent": bt.get("risk_percent", 0),
            "slippage":     bt.get("slippage",     0.0),
            "max_leverage": bt.get("max_leverage", 1.0),
        }
    }
    try:
        _ConfigSchema(**partial)
    except ValidationError as e:
        # Pydantic-Fehlermeldungen in lesbares Format übersetzen
        lines = []
        for err in e.errors():
            loc  = " → ".join(str(x) for x in err["loc"])
            lines.append(f"  config.yaml → {loc}: {err['msg']}")
        raise PipelineConfigError(
            "config.yaml Validierungsfehler:\n" + "\n".join(lines)
        ) from e


def _validate_config(data: dict) -> None:
    """Frühe Validierung von config.yaml — wirft PipelineConfigError mit klarer Meldung."""
    if not isinstance(data, dict):
        raise PipelineConfigError("config.yaml ist leer oder kein gültiges YAML.")

    if "backtest" not in data:
        raise PipelineConfigError("config.yaml: Pflichtsektion 'backtest' fehlt.")
    bt = data["backtest"]
    for key in ("start_date", "end_date", "balance", "risk_percent"):
        if key not in bt:
            raise PipelineConfigError(f"config.yaml → backtest.{key} fehlt.")

    if not isinstance(bt["balance"], (int, float)) or bt["balance"] <= 0:
        raise PipelineConfigError(
            f"config.yaml → backtest.balance muss > 0 sein (aktuell: {bt['balance']!r})."
        )
    rp = bt["risk_percent"]
    if not isinstance(rp, (int, float)) or not (0 < rp <= 1):
        raise PipelineConfigError(
            f"config.yaml → backtest.risk_percent muss in (0, 1] sein (aktuell: {rp!r})."
        )

    if "active_strategies" not in data:
        raise PipelineConfigError("config.yaml: 'active_strategies' fehlt.")
    if not isinstance(data["active_strategies"], list):
        raise PipelineConfigError("config.yaml: 'active_strategies' muss eine Liste sein.")

    wfo = data.get("validation", {}).get("wfo", {})
    splits = wfo.get("splits", 5)
    if not isinstance(splits, int) or splits < 2:
        raise PipelineConfigError(
            f"config.yaml → validation.wfo.splits muss >= 2 sein (aktuell: {splits!r})."
        )

    # Pydantic-Validierung der kritischen Typen/Ranges
    _pydantic_validate(data)


def _deep_merge(base: dict, override: dict) -> dict:
    """Rekursiver Merge: override gewinnt bei Konflikten. Verschachtelte dicts
    werden gemerged, alles andere (inkl. Listen wie active_strategies) wird
    komplett ersetzt."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# load YAML
yaml_path = PROJECT_ROOT / "config.yaml"
try:
    with open(yaml_path, "r") as f:
        _data = safe_load(f)
except FileNotFoundError:
    raise PipelineConfigError(
        f"config.yaml nicht gefunden.\n  Erwarteter Pfad: {yaml_path}"
    )
except Exception as e:
    raise PipelineConfigError(f"config.yaml konnte nicht gelesen werden: {e}") from e

# config.local.yaml — lokale Overrides (z.B. private active_strategies), nie
# versioniert. Überschreibt config.yaml-Werte, sonst identisches Schema.
_local_path = PROJECT_ROOT / "config.local.yaml"
if _local_path.exists():
    try:
        with open(_local_path, "r") as f:
            _local_data = safe_load(f)
    except Exception as e:
        raise PipelineConfigError(
            f"config.local.yaml konnte nicht gelesen werden: {e}"
        ) from e
    if _local_data:
        _data = _deep_merge(_data, _local_data)

_validate_config(_data)

# Vars
START_DATE = _data['backtest']['start_date']
END_DATE   = _data['backtest']['end_date']
BALANCE          = _data['backtest']['balance']
RISK_PERCENT     = _data['backtest']['risk_percent']
ENTRY_FEE_RATE    = _data['backtest'].get('entry_fee_rate',    0.0005)
EXIT_FEE_RATE     = _data['backtest'].get('exit_fee_rate',     0.0005)
SLIPPAGE          = _data['backtest'].get('slippage',          0.0001)

_slip_cfg = _data['backtest'].get('slippage_model', None)
SLIPPAGE_MODEL = (
    SlippageModel.from_config(_slip_cfg)
    if _slip_cfg
    else SlippageModel.flat(SLIPPAGE)
)
MAX_TRADE_CANDLES = _data['backtest'].get('max_trade_candles', 390)
MAX_LEVERAGE      = _data['backtest'].get('max_leverage',      10.0)

LICENSE = License.from_config(_data)

ACTIVE_STRATEGIES = _data['active_strategies']

_wfo = _data.get('validation', {})
WFO_ENABLED    = _wfo.get('mode') == 'walk_forward'
_wfo_raw       = _wfo.get('wfo', {})
WFO_CONFIG     = {
    'splits':         _wfo_raw.get('splits',         5),
    'train_ratio':    _wfo_raw.get('train_ratio',    0.7),
    'holdout_ratio':  _wfo_raw.get('holdout_ratio',  0.0),
    'holdout_seed':   _wfo_raw.get('holdout_seed',   42),
    'n_seeds':        _wfo_raw.get('n_seeds',        0),
    'kelly_fraction': _wfo_raw.get('kelly_fraction', 0.0),
}
MC_ENABLED     = _wfo.get('monte_carlo', False)
MC_CONFIG      = {'simulations': _wfo.get('mc_simulations', 1000)} if MC_ENABLED else None

_opt           = _data.get('optimizer', {})
OPTIMIZER_CONFIG = {
    'n_trials':     _opt.get('n_trials',      50),
    'objective':    _opt.get('objective',     'sharpe'),
    'pareto_select': _opt.get('pareto_select', 'best_calmar'),
} if _opt.get('enabled', False) and WFO_ENABLED else None

_cache = _data.get('cache', {})
CACHE_CONFIG = {
    'l2_max_gb': _cache.get('l2_max_gb', 2.0),
}

_cpcv_raw = _data.get('validation', {}).get('cpcv', {})
CPCV_CONFIG = {
    'enabled':     True,
    'n_groups':    _cpcv_raw.get('n_groups',    6),
    'k_test':      _cpcv_raw.get('k_test',      2),
    'purge_gap':   _cpcv_raw.get('purge_gap',   10),
    'max_workers': _cpcv_raw.get('max_workers', None),
} if _cpcv_raw.get('enabled', False) else None

_pv = _data.get('portfolio_validation', {})
PORTFOLIO_VALIDATION_CONFIG = {
    'enabled':        _pv.get('enabled',        True),
    'mc_simulations': _pv.get('mc_simulations', 1000),
} if _pv else {'enabled': True, 'mc_simulations': 1000}

_sens = _data.get('sensitivity', {})
SENSITIVITY_CONFIG = {
    'enabled':      True,
    'deltas':       _sens.get('deltas',        [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]),
    'auto_refine':  _sens.get('auto_refine',   False),
    'refine_trials': _sens.get('refine_trials', 30),
} if _sens.get('enabled', False) else None

_port = _data.get('portfolio', None)
PORTFOLIO_CONFIG = {
    'max_exposure_per_asset':        _port.get('max_exposure_per_asset',        0.06),
    'max_total_concurrent':          _port.get('max_total_concurrent',          5),
    'correlation_threshold':         _port.get('correlation_threshold',         0.7),
    'correlation_blocking_enabled':  _port.get('correlation_blocking_enabled',  False),
} if _port else None

_rs = _data.get('risk_state', None)
RISK_STATE_CONFIG = {
    'reduce_risk_dd':    _rs.get('reduce_risk_dd',    0.10),
    'block_entries_dd':  _rs.get('block_entries_dd',  0.20),
    'kill_switch_dd':    _rs.get('kill_switch_dd',    0.30),
    'daily_heat_reduce': _rs.get('daily_heat_reduce', 0.03),
    'daily_heat_block':  _rs.get('daily_heat_block',  0.05),
    'weekly_kill':       _rs.get('weekly_kill',       0.15),
    'recovery_dd':       _rs.get('recovery_dd',       0.05),
    'recovery_days':     _rs.get('recovery_days',     3),
} if _rs else None

DASHBOARD_VERSION = _data.get('dashboard', 'v2')
DASHBOARD_PORT    = _data.get('dashboard_port', None)

_alloc = _data.get('allocation', None)
ALLOCATION_CONFIG = {
    'mode':               _alloc.get('mode',               'inverse_vol'),
    'lookback_days':      _alloc.get('lookback_days',      30),
    'min_sharpe':         _alloc.get('min_sharpe',         0.0),
    'use_wfo_allocation': _alloc.get('use_wfo_allocation', False),
} if _alloc else None

_sess = _data.get('sessions', None)
SESSIONS_CONFIG: list[str] | None = (
    list(_sess) if isinstance(_sess, (list, tuple)) else None
)

_ext = _data.get('external_data', {})
EXTERNAL_DATA_CONFIG = {
    'enabled':      _ext.get('enabled',      False),
    'sync_on_start': _ext.get('sync_on_start', True),
    'funding_rate': _ext.get('funding_rate', True),
    'hashrate':     _ext.get('hashrate',     True),
    'difficulty':   _ext.get('difficulty',   True),
} if _ext.get('enabled', False) else None

# LIVE-Test (M6): Runner-Verhalten des LIVE-Modes im Dashboard.

# Handelskonditionen, die der Strategie-Konstruktor kennt — nur diese sind
# in live.paper überschreibbar (alles andere ist ein Backtest-Konzept).
_PAPER_KEYS = ('balance', 'risk_percent', 'entry_fee_rate', 'exit_fee_rate',
               'slippage', 'max_trade_candles', 'max_leverage')


def resolve_paper_config(*, backtest: dict, paper: "dict | None") -> dict:
    """Paper-Trading-Konditionen des Live-Tests: live.paper überschreibt,
    fehlende Keys erben aus backtest:. Unbekannte Keys werden ignoriert."""
    paper = paper or {}
    return {key: paper.get(key, backtest[key]) for key in _PAPER_KEYS}


_live = _data.get('live', {}) or {}
LIVE_CONFIG = {
    'enabled':      _live.get('enabled',      True),
    'warmup_days':  _live.get('warmup_days',  30),
    'poll_seconds': _live.get('poll_seconds', 2.0),
    'paper': resolve_paper_config(
        backtest={
            'balance':           BALANCE,
            'risk_percent':      RISK_PERCENT,
            'entry_fee_rate':    ENTRY_FEE_RATE,
            'exit_fee_rate':     EXIT_FEE_RATE,
            'slippage':          SLIPPAGE,
            'max_trade_candles': MAX_TRADE_CANDLES,
            'max_leverage':      MAX_LEVERAGE,
        },
        paper=_live.get('paper'),
    ),
}