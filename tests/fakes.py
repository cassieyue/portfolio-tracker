"""Deterministic, offline stand-in for MarketData (same interface)."""
from datetime import date
from typing import Literal

import hashlib

import numpy as np
import pandas as pd

from app.engine.market import (
    FACTOR_COLS, MarketDataError, align_daily, returns_from_close, slice_periods,
)

FAKE_START = "2000-01-03"
FAKE_END = "2026-11-30"
FX = {"HKD": 0.128}


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")  # stable


class FakeMarket:
    def __init__(self, prices: pd.DataFrame | None = None, meta: dict | None = None,
                 fail: bool = False, splits: dict[str, pd.Series] | None = None,
                 fund_sectors: dict | None = None):
        self._prices = prices
        self._meta = meta or {}
        self.fail = fail
        self._splits = splits or {}
        self._fund_sectors = fund_sectors or {}

    def _check(self) -> None:
        if self.fail:
            raise MarketDataError("FakeMarket configured to fail")

    def _series(self, ticker: str) -> pd.Series:
        if self._prices is not None and ticker in self._prices.columns:
            return self._prices[ticker].dropna()
        idx = pd.bdate_range(FAKE_START, FAKE_END)
        rng = np.random.default_rng(_seed(ticker))
        steps = rng.normal(0.0003, 0.012, len(idx))
        return pd.Series(100 * np.exp(np.cumsum(steps)), index=idx)

    def daily_close_local(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        self._check()
        return pd.DataFrame({t: align_daily(self._series(t), start, end) for t in tickers},
                            index=pd.bdate_range(start, end))

    def fx_to_usd(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        self._check()
        idx = pd.bdate_range(start, end)
        return pd.DataFrame({t: pd.Series(FX.get(self._currency(t), 1.0), index=idx)
                             for t in tickers}, index=idx)

    def _currency(self, ticker: str) -> str:
        """As MarketData: no metadata -> USD for a plain symbol, error for a suffixed one."""
        try:
            return self.meta(ticker)["currency"]
        except MarketDataError:
            if "." in ticker or self.fail:
                raise
            return "USD"

    def daily_close_usd(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        return self.daily_close_local(tickers, start, end) * self.fx_to_usd(tickers, start, end)

    def returns(self, tickers: list[str], start: date, end: date,
                freq: Literal["M", "W"]) -> pd.DataFrame:
        return returns_from_close(self.daily_close_usd(tickers, start, end), freq)

    def factors(self, start: date, end: date, freq: Literal["M", "W"]) -> pd.DataFrame:
        self._check()
        rule = {"M": "ME", "W": "W-FRI"}[freq]
        idx = pd.date_range(FAKE_START, FAKE_END, freq=rule)
        rng = np.random.default_rng(42)
        scale = 0.04 if freq == "M" else 0.02
        df = pd.DataFrame(rng.normal(0.005, scale, (len(idx), 4)),
                          index=idx, columns=FACTOR_COLS[:4])
        df["RF"] = 0.002 if freq == "M" else 0.0005
        df["stand_in"] = False
        return slice_periods(df, start, end, freq)

    def splits(self, ticker: str) -> pd.Series:
        self._check()
        s = self._splits.get(ticker)
        if s is None:
            return pd.Series([], index=pd.DatetimeIndex([]), dtype=float)
        return s

    def meta(self, ticker: str) -> dict:
        self._check()
        base = {"name": ticker, "quote_type": "EQUITY", "category": "",
                "sector": "Information Technology", "market_cap": 50e9,
                "currency": "HKD" if ticker.endswith(".HK") else "USD", "country": ""}
        return {**base, **self._meta.get(ticker, {})}

    def fund_sectors(self, ticker: str) -> dict[str, float]:
        self._check()
        return dict(self._fund_sectors.get(ticker, {}))

    def ticker_exists(self, ticker: str) -> bool:
        return not self.fail

    def refresh(self) -> None:
        return None
