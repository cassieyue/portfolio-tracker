"""Market data: the only module that touches the network (yfinance, Ken French).

Everything is cached as CSV/JSON under ``cache_dir`` and refreshed once per day.
"""
import json
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
import yfinance as yf

PRICE_START = "2000-01-01"
FFILL_LIMIT = 5

GICS_MAP = {
    "Technology": "Information Technology",
    "Consumer Cyclical": "Consumer Discretionary",
    "Financial Services": "Financials",
    "Basic Materials": "Materials",
    "Healthcare": "Health Care",
    "Consumer Defensive": "Consumer Staples",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
    "Communication Services": "Communication Services",
}

YAHOO_FUND_SECTORS = {
    "technology": "Information Technology",
    "financial_services": "Financials",
    "realestate": "Real Estate",
    "consumer_cyclical": "Consumer Discretionary",
    "consumer_defensive": "Consumer Staples",
    "basic_materials": "Materials",
    "healthcare": "Health Care",
    "communication_services": "Communication Services",
    "energy": "Energy",
    "industrials": "Industrials",
    "utilities": "Utilities",
}

FUND_TYPES = {"ETF", "MUTUALFUND"}
FACTOR_COLS = ["MKTRF", "SMB", "HML", "UMD", "RF"]


class MarketDataError(Exception):
    pass


class MarketUnavailable(MarketDataError):
    """The data source could not be reached (as opposed to returning no data)."""


# ---- pure helpers (shared with tests/fakes.py) ---------------------------

def align_daily(s: pd.Series, start: date, end: date) -> pd.Series:
    """Business-day index over [start, end]; forward-fill limited to 5 days."""
    idx = pd.bdate_range(start, end)
    return s.reindex(s.index.union(idx)).ffill(limit=FFILL_LIMIT).reindex(idx)


def returns_from_close(usd: pd.DataFrame, freq: Literal["M", "W"]) -> pd.DataFrame:
    rule = {"M": "ME", "W": "W-FRI"}[freq]
    return usd.resample(rule).last().pct_change().iloc[1:]


def slice_periods(df: pd.DataFrame, start: date, end: date, freq: str) -> pd.DataFrame:
    """Keep period-end rows whose period overlaps [start, end]."""
    if freq == "M":
        per = df.index.to_period("M")
        return df[(per >= pd.Period(start, "M")) & (per <= pd.Period(end, "M"))]
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return df[(df.index >= s) & (df.index <= e + pd.Timedelta(days=6))]


def _french_to_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.index, pd.PeriodIndex):
        df.index = df.index.to_timestamp(how="end").normalize()
    return df


def _french_monthly() -> pd.DataFrame:
    """FF3 + momentum monthly factors in decimals, month-end timestamp index."""
    import pandas_datareader.data as web

    ff = web.DataReader("F-F_Research_Data_Factors", "famafrench", start="2000-01-01")[0]
    mom = web.DataReader("F-F_Momentum_Factor", "famafrench", start="2000-01-01")[0]
    mom.columns = [c.strip() for c in mom.columns]
    df = ff.rename(columns={"Mkt-RF": "MKTRF"}).join(mom.rename(columns={"Mom": "UMD"})[["UMD"]])
    df = df[FACTOR_COLS].dropna() / 100
    return _french_to_timestamps(df)


class MarketData:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)

    # ---- cache plumbing ---------------------------------------------------
    def _path(self, kind: str, key: str) -> Path:
        safe = key.replace("/", "_")
        return self.cache_dir / f"{kind}_{safe}.csv"

    def _is_fresh(self, path: Path) -> bool:
        return path.exists() and date.fromtimestamp(path.stat().st_mtime) >= date.today()

    def _read_series(self, path: Path) -> pd.Series:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df.iloc[:, 0].dropna() if len(df.columns) else pd.Series(dtype=float)

    def _download_close(self, symbol: str, kind: str) -> pd.Series:
        """Full-history adjusted close for one symbol, cached daily."""
        path = self._path(kind, symbol)
        if self._is_fresh(path):
            s = self._read_series(path)
            if not s.empty:
                return s
        err, failed = "", False
        try:
            frame = yf.download(symbol, start=PRICE_START, auto_adjust=True, progress=False)
        except Exception as e:  # source unreachable
            frame, err, failed = pd.DataFrame(), f": {e}", True
        try:
            raw = frame["Close"]
            s = raw.iloc[:, 0] if isinstance(raw, pd.DataFrame) else raw
            s = s.dropna()
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
        except Exception as e:  # no data / unexpected shape (unknown ticker)
            s, err = pd.Series(dtype=float), err or f": {e}"
        if s.empty:
            if path.exists():  # stale cache beats nothing
                cached = self._read_series(path)
                if not cached.empty:
                    return cached
            raise (MarketUnavailable if failed else MarketDataError)(
                f"No price data for {symbol}{err}")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        s.rename("Close").to_csv(path)
        return s

    def _close(self, ticker: str) -> pd.Series:
        return self._download_close(ticker, "price")

    # ---- prices -----------------------------------------------------------
    def daily_close_local(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        cols = {t: align_daily(self._close(t), start, end) for t in tickers}
        return pd.DataFrame(cols, index=pd.bdate_range(start, end))

    def _fx_series(self, ccy: str) -> pd.Series:
        if ccy == "GBp":
            return self._download_close("GBPUSD=X", "fx") / 100
        return self._download_close(f"{ccy}USD=X", "fx")

    def fx_to_usd(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        idx = pd.bdate_range(start, end)
        cols = {}
        for t in tickers:
            ccy = self._currency(t)
            if ccy == "USD":
                cols[t] = pd.Series(1.0, index=idx)
            else:
                fx = self._fx_series(ccy)
                cols[t] = fx.reindex(fx.index.union(idx)).ffill().reindex(idx)
        return pd.DataFrame(cols, index=idx)

    def _currency(self, ticker: str) -> str:
        """Quote currency from metadata. Without usable metadata a plain symbol is assumed
        USD; a suffixed one (.L, .HK, ...) is never silently treated as USD."""
        try:
            return self.meta(ticker)["currency"]
        except MarketDataError:
            if "." in ticker:
                raise
            return "USD"

    def daily_close_usd(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        return self.daily_close_local(tickers, start, end) * self.fx_to_usd(tickers, start, end)

    def returns(self, tickers: list[str], start: date, end: date,
                freq: Literal["M", "W"]) -> pd.DataFrame:
        return returns_from_close(self.daily_close_usd(tickers, start, end), freq)

    # ---- factors ----------------------------------------------------------
    def _french_cached(self) -> pd.DataFrame:
        path = self._path("french", "monthly")
        if self._is_fresh(path):
            return pd.read_csv(path, index_col=0, parse_dates=True)
        try:
            df = _french_to_timestamps(_french_monthly())
        except Exception as e:
            if path.exists():
                return pd.read_csv(path, index_col=0, parse_dates=True)
            raise MarketDataError(f"No Fama-French data: {e}") from e
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
        return df

    def _monthly_rf_and_mkt(self) -> tuple[pd.DataFrame, pd.Timestamp]:
        """French months plus stand-in months (RF from ^IRX, MKTRF from VTI)."""
        fr = self._french_cached()[FACTOR_COLS].copy()
        fr["stand_in"] = False
        last = fr.index.max()
        vti = self._close("VTI").resample("ME").last().pct_change().dropna()
        new = vti[vti.index > last]
        if not new.empty:
            irx = self._close("^IRX").resample("ME").last().div(100).div(12)
            rf = irx.reindex(irx.index.union(new.index)).ffill().reindex(new.index)
            st = pd.DataFrame({"MKTRF": new - rf, "SMB": float("nan"), "HML": float("nan"),
                               "UMD": float("nan"), "RF": rf, "stand_in": True})
            fr = pd.concat([fr, st])
        return fr, last

    def factors(self, start: date, end: date, freq: Literal["M", "W"]) -> pd.DataFrame:
        monthly, last_french = self._monthly_rf_and_mkt()
        if freq == "M":
            out = monthly
        else:
            vti_w = self._close("VTI").resample("W-FRI").last().pct_change().dropna()
            me = vti_w.index.to_period("M").to_timestamp(how="end").normalize()
            rf_m = monthly["RF"].reindex(monthly.index.union(me.unique())).ffill()
            rf_w = pd.Series(((1 + rf_m.loc[me].to_numpy()) ** (12 / 52)) - 1, index=vti_w.index)
            out = pd.DataFrame({"MKTRF": vti_w - rf_w, "SMB": float("nan"), "HML": float("nan"),
                                "UMD": float("nan"), "RF": rf_w,
                                "stand_in": me > last_french})
            out["stand_in"] = out["stand_in"].astype(bool)
        out = slice_periods(out, start, end, freq)
        return out[FACTOR_COLS + ["stand_in"]]

    # ---- splits / meta ----------------------------------------------------
    def splits(self, ticker: str) -> pd.Series:
        path = self._path("splits", ticker)
        if self._is_fresh(path):
            return self._read_series(path)
        try:
            s = yf.Ticker(ticker).splits
            s = pd.Series(s, dtype=float)
            if getattr(s.index, "tz", None) is not None:
                s.index = s.index.tz_localize(None)
        except Exception as e:
            if path.exists():
                return self._read_series(path)
            raise MarketDataError(f"No split data for {ticker}: {e}") from e
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        s.rename("Splits").to_csv(path)
        return s

    def _meta_path(self) -> Path:
        return self.cache_dir / "meta.json"

    def _read_meta_cache(self) -> dict:
        p = self._meta_path()
        return json.loads(p.read_text()) if p.exists() else {}

    def meta(self, ticker: str) -> dict:
        cache = self._read_meta_cache()
        entry = cache.get(ticker)
        today = date.today().isoformat()
        if entry and entry.get("_fetched", "") >= today:
            return {k: v for k, v in entry.items() if k != "_fetched"}
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception as e:
            if entry:
                return {k: v for k, v in entry.items() if k != "_fetched"}
            raise MarketDataError(f"No metadata for {ticker}: {e}") from e
        if not info.get("quoteType") or not info.get("currency"):
            # degenerate reply (rate limit, unknown symbol): never cache it as fresh
            if entry:
                return {k: v for k, v in entry.items() if k != "_fetched"}
            raise MarketDataError(f"Incomplete metadata for {ticker} (no quote type or currency)")
        qt = info["quoteType"]
        sector = info.get("sector") or ""
        sector = "ETF/Fund" if qt in FUND_TYPES else GICS_MAP.get(sector, sector)
        out = {
            "name": info.get("longName") or info.get("shortName") or ticker,
            "quote_type": qt,
            "category": info.get("category") or "",
            "sector": sector,
            "market_cap": info.get("marketCap") or info.get("totalAssets") or None,
            "currency": info["currency"],
            "country": info.get("country") or "",
        }
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache[ticker] = {**out, "_fetched": today}
        self._meta_path().write_text(json.dumps(cache))
        return out

    def fund_sectors(self, ticker: str) -> dict[str, float]:
        try:
            raw = yf.Ticker(ticker).funds_data.sector_weightings
            out: dict[str, float] = {}
            for k, v in dict(raw).items():
                name = YAHOO_FUND_SECTORS.get(k)
                if name and v:
                    out[name] = out.get(name, 0.0) + float(v)
            return out
        except Exception:
            return {}

    def ticker_exists(self, ticker: str) -> bool:
        """False for an unknown ticker; MarketDataError if the source cannot be reached."""
        try:
            return not self._close(ticker).empty
        except MarketUnavailable as e:
            raise MarketDataError(f"Market data unavailable: {e}") from e
        except MarketDataError:
            return False

    def refresh(self) -> None:
        if self.cache_dir.exists():
            for p in self.cache_dir.iterdir():
                if p.is_file() and p.suffix in {".csv", ".json"}:
                    p.unlink()
