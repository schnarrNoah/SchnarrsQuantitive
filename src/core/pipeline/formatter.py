"""
formatter.py — ResultFormatter

Verantwortlich für Terminal-Output nach Strategie-Ausführung:
  - _print_summary():        Per-Strategie-Output (Signals, Exits, Performance)
  - _print_global_summary(): Globale Zusammenfassung über alle Strategien
"""

from __future__ import annotations

import polars as pl

from src.core.math.returns import equity_quick_stats


class ResultFormatter:
    """
    Formatiert und druckt Backtest-Ergebnisse in das Terminal.

    Alle Methoden sind @staticmethod — kein Instanzstatus nötig.
    """

    @staticmethod
    def print_summary(strat, processed_df: pl.DataFrame, filter_settings: dict):
        from datetime import date as _date

        start = filter_settings.get("start_date", "")[:10]
        end   = filter_settings.get("end_date",   "")[:10]
        sess  = strat.trade_window
        if isinstance(sess, list):
            sess_str = " + ".join(s.upper() for s in sess)
        elif sess:
            sess_str = sess.upper()
        else:
            sess_str = "ALL"

        try:
            n_days = (_date.fromisoformat(end) - _date.fromisoformat(start)).days
        except Exception:
            n_days = 0

        header = f"{strat.name}  ·  {sess_str}  ·  {start} → {end}"
        print(f"\n  {header}")

        if processed_df.height == 0:
            print("  Keine Daten im gewählten Zeitraum.")
            return

        tl = strat.trade_log

        n_trades = tl.height
        n_wins   = int((tl["pnl"] > 0).sum()) if n_trades > 0 else 0
        win_rate = n_wins / n_trades * 100 if n_trades > 0 else 0.0

        # ── Performance ───────────────────────────────────────────────────────
        if strat.pnl_col in processed_df.columns:
            pnl_arr   = processed_df[strat.pnl_col].to_numpy()
            start_bal = float(pnl_arr[0])
            end_bal   = float(pnl_arr[-1])
            net       = end_bal - start_bal
            roi       = (net / start_bal) * 100 if start_bal != 0 else 0.0
            stats  = equity_quick_stats(pnl_arr)
            sharpe = stats["sharpe"]
            max_dd = stats["max_dd"]

            print(f"  {n_trades:,} T\t{win_rate:.1f}% WR\tNet {net:+,.0f} USD ({roi:+.1f}%)")
            print(f"  Sharpe {sharpe:.2f}\tMaxDD {max_dd:.1f}%")

    @staticmethod
    def print_global_summary(asset_results: list):
        n = len(asset_results)
        print(f"\n  PORTFOLIO  {n} Strategien")

        total_net = 0.0
        for r in asset_results:
            df = r.final_df
            if df is None:
                continue
            strat = r.strategy
            if strat.pnl_col not in df.columns:
                continue
            arr = df[strat.pnl_col].to_numpy()
            net = float(arr[-1]) - float(arr[0])
            total_net += net
            label = f"{r.strategy_name}  [{r.ticker}]"
            print(f"  {label:<40}  {net:>+12,.0f} USD")

        print(f"  {'Total':<40}  {total_net:>+12,.0f} USD")

