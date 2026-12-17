"""Подготовка датасета: AAPL -> признаки рыночного риска -> db/data.csv.

Запускается ОДИН раз на вашем компьютере, результат (db/data.csv) коммитится в Git.
В docker compose этот скрипт не входит.

Цель high_vol: 1, если |доходность завтрашнего дня| > 1.5 * vol_20d (на конец сегодня), иначе 0.

Запуск:
    uv run --with yfinance --with pandas python prepare_data.py
Запасной вариант без yfinance (CSV с колонками Date,Open,High,Low,Close,Volume):
    uv run --with pandas python prepare_data.py --csv aapl.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TICKER = "AAPL"
START, END = "2015-01-01", "2025-12-01"
K = 1.5  # множитель порога: |ret завтра| > K * vol_20d
OUT = Path("db/data.csv")

FEATURES = [
    "ret_1d", "ret_2d", "ret_5d", "vol_5d", "vol_20d",
    "abs_ret_1d", "range_pct", "volume_ratio", "var95_60d", "weekday",
]


def load_prices(csv_path: str | None) -> pd.DataFrame:
    """Дневные цены с колонками Open, High, Low, Close, Volume и индексом-датой."""
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
    else:
        import yfinance as yf

        df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):  # новые версии yfinance: (Price, Ticker)
            df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].sort_index().dropna()
    df = df[df["Volume"] > 0]
    return df


def build_dataset(px: pd.DataFrame) -> pd.DataFrame:
    close = px["Close"]
    ret = close.pct_change()  # дневная доходность

    out = pd.DataFrame(index=px.index)
    out["ret_1d"] = ret
    out["ret_2d"] = close.pct_change(2)
    out["ret_5d"] = close.pct_change(5)
    out["vol_5d"] = ret.rolling(5).std()
    out["vol_20d"] = ret.rolling(20).std()
    out["abs_ret_1d"] = ret.abs()
    out["range_pct"] = (px["High"] - px["Low"]) / close
    out["volume_ratio"] = px["Volume"] / px["Volume"].rolling(20).mean()
    # историческая VaR 95% за 60 дней (положительное число = потеря)
    out["var95_60d"] = -ret.rolling(60).quantile(0.05)
    out["weekday"] = px.index.dayofweek

    # цель: заглядываем на день вперёд, но порог берём только из прошлого (vol_20d на сегодня)
    next_abs_ret = ret.shift(-1).abs()
    out["high_vol"] = (next_abs_ret > K * out["vol_20d"]).astype(int)
    # у последней строки нет «завтра», у первых нет окна 60 дней
    out.loc[next_abs_ret.isna(), "high_vol"] = np.nan

    out = out.dropna()
    out["high_vol"] = out["high_vol"].astype(int)
    out["weekday"] = out["weekday"].astype(int)
    out.index.name = "trade_date"
    return out[FEATURES + ["high_vol"]].round(6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="локальный CSV вместо загрузки через yfinance")
    args = parser.parse_args()

    ds = build_dataset(load_prices(args.csv))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ds.to_csv(OUT)

    print(f"Сохранено: {OUT}  строк: {len(ds)}  признаков: {len(FEATURES)}")
    print(f"Период: {ds.index.min().date()} .. {ds.index.max().date()}")
    print(f"Доля high_vol=1: {ds['high_vol'].mean():.1%}")


if __name__ == "__main__":
    main()
