"""
Shared test helpers für alle market_tools Tests.

make_ohlc  — baut einen minimalen OHLC-DataFrame aus Tupeln
evaluate   — wertet einen pl.Expr auf einem DataFrame aus
"""

from datetime import datetime, timedelta
import polars as pl


def make_ohlc(*rows: tuple) -> pl.DataFrame:
    """
    Synthetischen OHLC-DataFrame bauen.

    Jede Row: (open, high, low, close)
    t-Spalte wird automatisch mit 1-Minuten-Intervallen befüllt.

    Beispiel:
        df = make_ohlc(
            (100, 110, 90, 105),   # bullish
            (105, 108, 98, 100),   # bearish
        )
    """
    t0 = datetime(2024, 1, 1)
    return pl.DataFrame({
        "t": [t0 + timedelta(minutes=i) for i in range(len(rows))],
        "o": [float(r[0]) for r in rows],
        "h": [float(r[1]) for r in rows],
        "l": [float(r[2]) for r in rows],
        "c": [float(r[3]) for r in rows],
    })


def evaluate(df: pl.DataFrame, expr: pl.Expr) -> list:
    """
    Wertet einen pl.Expr auf einem DataFrame aus.
    Gibt die komplette Ergebnis-Spalte als Python-Liste zurück.

    Beispiel:
        result = evaluate(df, is_bullish())
        assert result[-1] == True
    """
    return df.with_columns(expr.alias("_result"))["_result"].to_list()
