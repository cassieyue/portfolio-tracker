"""My Portfolio page payload: wires ledger, market data, metrics, factors, risk and
attribution into one JSON-safe dict. MarketDataError propagates to the caller."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd

from app.engine import metrics as M
from app.engine.attribution import (
    FUND_SECTOR, benchmark_weights, brinson, bucket_of, contribution, look_through,
)
from app.engine.factors import carhart
from app.engine.jsonsafe import clean
from app.engine.ledger import (
    current_holdings, current_weights, daily_state, period_returns, price_age,
)
from app.engine.market import FFILL_LIMIT, MarketDataError
from app.engine.risk import avg_correlation, correlation, diversification_read, risk_contribution
from app.models import Entry

K = {"M": 12, "W": 52}
UNIT = {"M": "monthly", "W": "weekly"}
RULE = {"M": "ME", "W": "W-FRI"}
CAP_BUCKETS = ["Large Cap", "Mid Cap", "Small Cap", "International", "Emerging Markets",
               "Bond", "Cash"]
FACTOR_NAMES = ["MKTRF", "SMB", "HML", "UMD"]
RISK_MONTHS = 60
NO_TARGETS = "Set target allocation to see attribution"
NO_HOLDINGS = "No current holdings to attribute"
_THRESHOLDS = {"total_return": 1, "ann_return": 1, "max_drawdown": 1, "ann_vol": 6,
               "sharpe": 6, "beta": 12, "treynor": 12, "tracking_error": 12,
               "information_ratio": 12}


def _iso(idx) -> list[str]:
    return [d.date().isoformat() for d in idx]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def safe_meta(market, ticker: str) -> dict:
    """Ticker metadata, or {} when it is unavailable (sector then shows as Unknown)."""
    try:
        return market.meta(ticker)
    except MarketDataError:
        return {}


def last_complete_period(today: date, freq: str) -> pd.Timestamp:
    """Label of the last completed period ending on or before today."""
    t = pd.Timestamp(today)
    if freq == "M":
        me = t + MonthEnd(0)
        return me if me == t else t - MonthEnd(1)
    return t - pd.Timedelta(days=(t.weekday() - 4) % 7)


def _compound(r: pd.Series) -> float:
    """Compounded return; NaN if empty or any period missing."""
    if r.empty or r.isna().any():
        return float("nan")
    return float((1 + r).prod() - 1)


def _compound_available(r: pd.Series) -> float:
    """Compounded return over the periods that have data (late listings); NaN if none."""
    return _compound(r.dropna())


def _aligned(state, market, freq, fetch_start, start, today) -> pd.DataFrame:
    """Portfolio, SPY and factor returns inner-joined on completed periods in [start, today].
    Columns: port, spy, rf, mkt, MKTRF, SMB, HML, UMD, stand_in."""
    port = period_returns(state, freq).rename("port")
    spy = market.returns(["SPY"], fetch_start, today, freq)["SPY"].rename("spy")
    fac = market.factors(fetch_start, today, freq)
    fac = fac.assign(rf=fac["RF"], mkt=fac["MKTRF"] + fac["RF"])
    df = pd.concat([port, spy], axis=1, join="inner").join(fac, how="inner")
    df = df.dropna(subset=["port", "spy", "rf"])
    keep = (df.index <= last_complete_period(today, freq)) & (df.index >= pd.Timestamp(start))
    return df[keep]


def _metric(fn, need: int, have: int, freq: str) -> dict:
    if have < need:
        return {"value": None, "reason": f"Needs {need} {UNIT[freq]} returns (have {have})"}
    v = fn()
    if v is None or not np.isfinite(v):
        return {"value": None, "reason": "Not defined for this data"}
    return {"value": float(v), "reason": None}


def _metrics(df: pd.DataFrame, freq: str) -> dict:
    r, rf, spy, k = df["port"], df["rf"], df["spy"], K[freq]
    fns = {
        "total_return": lambda: M.total_return(r),
        "ann_return": lambda: M.ann_return(r, k),
        "ann_vol": lambda: M.ann_vol(r, k),
        "sharpe": lambda: M.sharpe(r, rf, k),
        "max_drawdown": lambda: M.max_drawdown(r),
        "beta": lambda: M.beta(r, spy),
        "treynor": lambda: M.treynor(r, rf, spy, k),
        "tracking_error": lambda: M.tracking_error(r, spy, k),
        "information_ratio": lambda: M.information_ratio(r, spy, k),
    }
    return {name: _metric(fn, _THRESHOLDS[name], len(df), freq) for name, fn in fns.items()}


def _benchmark(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"portfolio": None, "spy": None, "excess": None, "start": None, "end": None}
    p, s = M.total_return(df["port"]), M.total_return(df["spy"])
    return {"portfolio": p, "spy": s, "excess": p - s,
            "start": df.index[0], "end": df.index[-1]}


def _risk(w: pd.Series, market, end: pd.Timestamp, notes: list[str]) -> tuple[list, dict]:
    """Risk contribution and correlation from trailing monthly returns of current holdings."""
    tickers = list(w.index)
    if len(tickers) == 0:
        return [], {"tickers": [], "matrix": [], "avg": None, "read": None}
    if len(tickers) == 1:
        return ([{"ticker": tickers[0], "weight": 1.0, "contribution": 1.0}],
                {"tickers": tickers, "matrix": [[1.0]], "avg": None, "read": None})
    rs = end - MonthEnd(RISK_MONTHS)
    rr = market.returns(tickers, (rs - pd.Timedelta(days=7)).date(), end.date(), "M")
    rr = rr[(rr.index > rs) & (rr.index <= end)][tickers].dropna()
    if len(rr) < RISK_MONTHS:
        notes.append(f"Risk uses {_plural(len(rr), 'month')} of history")
    if len(rr) < 2:
        return [], {"tickers": tickers, "matrix": [], "avg": None, "read": None}
    rc = risk_contribution(w, rr.cov())
    records = [{"ticker": t, "weight": w[t], "contribution": c} for t, c in rc.items()]
    corr = correlation(rr)
    avg = avg_correlation(corr)
    return records, {"tickers": tickers, "matrix": corr.to_numpy().tolist(), "avg": avg,
                     "read": diversification_read(avg)}


def _brinson(targets, asset_class, w, tags, comp, df, agg_total) -> list | dict:
    try:
        if not targets:
            raise ValueError
        wb = benchmark_weights(targets)
    except ValueError:
        return {"error": NO_TARGETS}
    if sum(asset_class.values()) == 0:
        return {"error": NO_HOLDINGS}
    rf_total = _compound(df["rf"]) if len(df) else 0.0
    rp = {"Cash": 0.0}   # ledger cash earns nothing; only the benchmark cash leg earns RF
    for b in ("Equity", "Bonds"):
        members = [t for t in w.index if bucket_of(t, tags) == b and np.isfinite(comp[t])]
        ww = w[members]
        rp[b] = float((ww * comp[members]).sum() / ww.sum()) if ww.sum() > 0 else 0.0
    rb = {"Equity": M.total_return(df["spy"]), "Bonds": agg_total, "Cash": rf_total}
    table = brinson(asset_class, rp, wb, rb)
    return table.rename_axis("bucket").reset_index().to_dict("records")


def _allocation(holdings: pd.DataFrame, tags: dict, targets: dict) -> list[dict]:
    actual: dict[str, float] = {}
    for t, wt in holdings["weight"].items():
        b = "Cash" if t == "CASH" else tags.get(t, {}).get("cap_bucket")
        b = b if b in CAP_BUCKETS else "Untagged"
        actual[b] = actual.get(b, 0.0) + float(wt)
    rows = [{"bucket": b, "target": targets.get(b, 0), "actual": actual.get(b, 0.0)}
            for b in CAP_BUCKETS]
    if actual.get("Untagged", 0.0):
        rows.append({"bucket": "Untagged", "target": 0, "actual": actual["Untagged"]})
    return rows


def market_inputs(entries: list[Entry], market, today: date) -> dict:
    """Prices, FX, splits and current holdings for the traded tickers of a non-empty log.
    Keys: tickers, close_local, fx, splits, holdings."""
    fetch_start = min(e.date for e in entries) - timedelta(days=10)
    tickers = sorted({e.ticker for e in entries if e.kind in ("BUY", "SELL")})
    splits = {t: market.splits(t) for t in tickers}
    close = market.daily_close_local(tickers, fetch_start, today)
    fx = market.fx_to_usd(tickers, fetch_start, today)
    return {"tickers": tickers, "close_local": close, "fx": fx, "splits": splits,
            "holdings": current_holdings(entries, close, fx, splits)}


def build_profile(entries: list[Entry], market, tags: dict, targets: dict,
                  freq: Literal["M", "W"] = "M", start: date | None = None,
                  today: date | None = None) -> dict:
    if not entries:
        return {"empty": True}
    today = today or date.today()
    first = min(e.date for e in entries)
    start = start or first
    fetch_start = first - timedelta(days=10)
    inputs = market_inputs(entries, market, today)
    close, fx, splits = inputs["close_local"], inputs["fx"], inputs["splits"]
    state = daily_state(entries, close, fx, splits=splits)
    holdings = inputs["holdings"]
    notes: list[str] = []

    df = _aligned(state, market, freq, fetch_start, start, today)
    df_m = df if freq == "M" else _aligned(state, market, "M", fetch_start, start, today)
    n = len(df)
    if n < 12:
        notes.append(f"Only {_plural(n, UNIT[freq] + ' return')} so far; "
                     "some metrics need more history")
    stand_ins = df.index[df["stand_in"].astype(bool)]
    if len(stand_ins):
        uses = "uses" if len(stand_ins) == 1 else "use"
        notes.append(f"{_plural(len(stand_ins), 'period')} {uses} RF/market stand-ins "
                     "(Fama-French data not yet published)")

    cum = lambda s: ((1 + s).cumprod() - 1).tolist()  # noqa: E731
    value = state["value"].resample(RULE[freq]).last().reindex(df.index)

    held = holdings.drop("CASH", errors="ignore")
    w = current_weights(holdings) if len(held) else pd.Series(dtype=float)
    tr = (market.returns(list(w.index), fetch_start, today, freq).reindex(df.index)
          if len(w) else pd.DataFrame(index=df.index))
    comp = pd.Series({t: _compound_available(tr[t]) for t in w.index}, dtype=float)
    for t in w.index:
        if len(df) and tr[t].iloc[0:1].isna().any() and tr[t].notna().any():
            since = close[t].first_valid_index().date().isoformat()
            notes.append(f"{t} has price history only since {since}")
    # market prices are forward-filled FFILL_LIMIT days, so a trailing gap means the
    # last real close is FFILL_LIMIT days before the first missing day
    for t, n in price_age(close, w.index).items():
        notes.append(f"{t}: last price is {n + FFILL_LIMIT} business days old")
    contrib, contrib_total = contribution(w, comp)

    asset_class = {"Equity": 0.0, "Bonds": 0.0, "Cash": 0.0}
    for t, wt in holdings["weight"].items():
        asset_class[bucket_of(t, tags)] += float(wt)

    risk_end = df_m.index[-1] if len(df_m) else last_complete_period(today, "M")
    risk_records, corr = _risk(w, market, risk_end, notes)

    metas = {t: safe_meta(market, t) for t in w.index}
    sectors = pd.Series({t: m.get("sector") or "Unknown" for t, m in metas.items()}, dtype=object)
    sector_w = w.groupby(sectors).sum().sort_values(ascending=False) if len(w) else w
    fund_sectors = {t: market.fund_sectors(t) for t, m in metas.items()
                    if m.get("sector") == FUND_SECTOR}
    bonds = frozenset(t for t, tag in tags.items() if tag.get("asset_type") == "Bond")
    lt = look_through(w, metas, fund_sectors, bonds) if len(w) else w

    if targets and sum(asset_class.values()) > 0:
        agg = market.returns(["AGG"], fetch_start, today, freq)["AGG"].reindex(df.index)
        agg_total = _compound(agg) if len(df) else 0.0
    else:
        agg_total = 0.0
    brinson_out = _brinson(targets, asset_class, w, tags, comp, df, agg_total)

    fac_ok = df_m[FACTOR_NAMES].notna().all(axis=1)
    car = carhart(df_m["port"] - df_m["rf"], df_m[FACTOR_NAMES])
    if car is None:
        car = {"error": f"Needs 24 monthly returns (have {int(fac_ok.sum())})"}

    return clean({
        "holdings": holdings.reset_index().to_dict("records"),
        "value_series": [{"date": d, "value": v} for d, v in zip(_iso(df.index), value)],
        "cumulative": {"dates": _iso(df.index), "portfolio": cum(df["port"]),
                       "spy": cum(df["spy"]), "mkt": cum(df["mkt"])},
        "metrics": _metrics(df, freq),
        "benchmark": _benchmark(df),
        "contribution": {"records": contrib.rename_axis("ticker").reset_index()
                         .to_dict("records"), "total": contrib_total},
        "concentration": M.concentration(w) if len(w) else None,
        "asset_class": asset_class,
        "risk_contribution": risk_records,
        "correlation": corr,
        "sectors": sector_w.to_dict(),
        "look_through": lt.to_dict(),
        "brinson": brinson_out,
        "carhart": car,
        "allocation": _allocation(holdings, tags, targets),
        "stand_in_periods": _iso(stand_ins),
        "notes": notes,
    })
