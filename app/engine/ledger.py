"""Trade/cash log -> daily portfolio value, time-weighted period returns, current holdings.

Valuation uses *adjusted units* = shares x price / adjusted close on the trade day
(spec "Decisions from builder review" 2), so splits and dividends need no special casing.
All money is USD: local prices x fx. Cash earns 0.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from app.models import Entry

_ZERO = 1e-9          # |units| below this counts as fully sold
_CASH_MIN = 0.005     # CASH row shown only above half a cent
_DAY_ORDER = {"DEPOSIT": 0, "SELL": 1, "BUY": 2, "WITHDRAW": 3}  # sells fund same-day buys
_HOLDING_COLS = ["shares", "avg_cost_usd", "last_price_usd", "market_value", "weight",
                 "unrealized_gain"]


def _is_trade(e: Entry) -> bool:
    return e.kind in ("BUY", "SELL")


def _price_day(e: Entry, close_local: pd.DataFrame) -> pd.Timestamp:
    """Last trading day <= entry date with a price for the entry's ticker."""
    d = pd.Timestamp(e.date)
    col = close_local[e.ticker].dropna() if e.ticker in close_local.columns else pd.Series(dtype=float)
    col = col[col.index <= d]
    if col.empty:
        raise ValueError(f"No price for {e.ticker} on or before {e.date}")
    return col.index[-1]


def _effective_day(e: Entry, close_local: pd.DataFrame) -> pd.Timestamp:
    """Trading day an entry takes effect: the day whose price it used (trades), else the
    last index day <= its date (cash; a cash entry before the index starts uses day one)."""
    if _is_trade(e):
        return _price_day(e, close_local)
    idx = close_local.index
    before = idx[idx <= pd.Timestamp(e.date)]
    return before[-1] if len(before) else idx[0]


def with_units(entries: list[Entry], close_local: pd.DataFrame) -> list[tuple[Entry, float]]:
    """Signed adjusted units per entry: BUY +, SELL -, DEPOSIT/WITHDRAW 0."""
    out = []
    for e in entries:
        if not _is_trade(e):
            out.append((e, 0.0))
            continue
        day = _price_day(e, close_local)
        units = e.shares * e.price / close_local.at[day, e.ticker]
        out.append((e, units if e.kind == "BUY" else -units))
    return out


def _units_frame(entries: list[Entry], close_local: pd.DataFrame) -> pd.DataFrame:
    """Cumulative adjusted units per ticker on every day from the first entry on."""
    start = min(_effective_day(e, close_local) for e in entries)
    idx = close_local.index[close_local.index >= start]
    tickers = sorted({e.ticker for e in entries if _is_trade(e)})
    delta = pd.DataFrame(0.0, index=idx, columns=tickers)
    for e, u in with_units(entries, close_local):
        if _is_trade(e):
            delta.at[_effective_day(e, close_local), e.ticker] += u
    units = delta.cumsum()
    return units.mask(units.abs() < _ZERO, 0.0)


def daily_state(entries: list[Entry], close_local: pd.DataFrame,
                fx: pd.DataFrame) -> pd.DataFrame:
    """Columns value (holdings USD + cash), cash, flow (deposits - withdrawals + implied
    deposits). A day's cash shortfall after all its entries becomes an implied deposit."""
    units = _units_frame(entries, close_local)
    idx, tickers = units.index, list(units.columns)
    held = units * close_local.loc[idx, tickers] * fx.loc[idx, tickers]
    holdings = held.where(units != 0, 0.0).sum(axis=1)

    by_day: dict[pd.Timestamp, list[Entry]] = {}
    for e in entries:
        by_day.setdefault(_effective_day(e, close_local), []).append(e)

    cash_col, flow_col, cash = [], [], 0.0
    for day in idx:
        flow = 0.0
        for e in sorted(by_day.get(day, []), key=lambda e: _DAY_ORDER[e.kind]):
            if e.kind == "DEPOSIT":
                cash += e.amount
                flow += e.amount
            elif e.kind == "WITHDRAW":
                cash -= e.amount
                flow -= e.amount
            else:
                usd = e.shares * e.price * fx.at[day, e.ticker]
                cash += usd if e.kind == "SELL" else -usd
        if cash < 0:
            flow -= cash   # implied deposit of the shortfall
            cash = 0.0
        cash_col.append(cash)
        flow_col.append(flow)

    cash_s = pd.Series(cash_col, index=idx)
    return pd.DataFrame({"value": holdings + cash_s, "cash": cash_s,
                         "flow": pd.Series(flow_col, index=idx)})


def period_returns(state: pd.DataFrame, freq: Literal["M", "W"]) -> pd.Series:
    """Time-weighted period returns, flows at period end: r = (V_t - F_t) / V_{t-1} - 1."""
    rule = {"M": "ME", "W": "W-FRI"}[freq]
    v = state["value"].resample(rule).last()
    f = state["flow"].resample(rule).sum()
    prev = v.shift(1)
    r = (v - f) / prev - 1
    return r[prev.notna() & (prev != 0)]


def _split_dates(s: pd.Series | None) -> list[tuple[pd.Timestamp, float]]:
    if s is None or s.empty:
        return []
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return sorted(zip(idx.normalize(), s.astype(float)))


def current_holdings(entries: list[Entry], close_local: pd.DataFrame, fx: pd.DataFrame,
                     splits: dict[str, pd.Series]) -> pd.DataFrame:
    """Index ticker (+ CASH when cash > 0.005), columns per _HOLDING_COLS. Shares are
    split-adjusted real shares; cost uses the average-cost method in USD."""
    if not entries:
        return pd.DataFrame(columns=_HOLDING_COLS, dtype=float)
    state = daily_state(entries, close_local, fx)
    units = _units_frame(entries, close_local).iloc[-1]
    last = units.name

    # Average cost: walk trades in date order, applying splits as they pass. A split dated
    # on an entry's own date is already reflected in that entry's shares.
    shares: dict[str, float] = {}
    basis: dict[str, float] = {}
    pending = {t: _split_dates(splits.get(t)) for t in units.index}
    trades = sorted((e for e in entries if _is_trade(e)),
                    key=lambda e: (e.date, _DAY_ORDER[e.kind]))
    for e in trades:
        t, d = e.ticker, pd.Timestamp(e.date)
        while pending[t] and pending[t][0][0] <= d:
            shares[t] = shares.get(t, 0.0) * pending[t].pop(0)[1]
        held = shares.get(t, 0.0)
        if e.kind == "BUY":
            shares[t] = held + e.shares
            basis[t] = basis.get(t, 0.0) + e.shares * e.price * fx.at[_price_day(e, close_local), t]
        else:
            frac = min(e.shares / held, 1.0) if held > _ZERO else 0.0
            basis[t] = basis.get(t, 0.0) * (1 - frac)
            shares[t] = held - e.shares
    for t, rest in pending.items():
        for _, ratio in rest:
            shares[t] = shares.get(t, 0.0) * ratio

    rows = {}
    for t, u in units.items():
        if abs(u) < _ZERO:
            continue
        price = close_local.at[last, t] * fx.at[last, t]
        mv = u * price
        rows[t] = {"shares": shares[t], "avg_cost_usd": basis[t] / shares[t],
                   "last_price_usd": price, "market_value": mv,
                   "unrealized_gain": mv - basis[t]}
    out = pd.DataFrame.from_dict(rows, orient="index", columns=_HOLDING_COLS, dtype=float)
    out = out.sort_values("market_value", ascending=False)
    cash = state["cash"].iloc[-1]
    if cash > _CASH_MIN:
        cash_row = pd.DataFrame({c: [np.nan] for c in _HOLDING_COLS}, index=["CASH"])
        cash_row["market_value"] = cash
        out = pd.concat([out, cash_row]) if len(out) else cash_row
    out["weight"] = out["market_value"] / out["market_value"].sum()
    out.index.name = "ticker"
    return out


def current_weights(holdings: pd.DataFrame, include_cash: bool = False) -> pd.Series:
    """Weights renormalized to sum to 1 over the included rows."""
    w = holdings["weight"] if include_cash else holdings["weight"].drop("CASH", errors="ignore")
    return w / w.sum()
