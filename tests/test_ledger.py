from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.engine import ledger as L
from app.models import Entry


def frame(start, end, **cols):
    """Business-day frame; each col value is a constant or a callable(index)->values."""
    idx = pd.bdate_range(start, end)
    return pd.DataFrame({t: (v(idx) if callable(v) else v) for t, v in cols.items()},
                        index=idx, dtype=float)


def ones_like(close):
    return pd.DataFrame(1.0, index=close.index, columns=close.columns)


def buy(d, t, sh, px):
    return Entry(date=d, kind="BUY", ticker=t, shares=sh, price=px)


def sell(d, t, sh, px):
    return Entry(date=d, kind="SELL", ticker=t, shares=sh, price=px)


def test_buy_only_log_return_equals_price_return():
    close = frame("2024-01-02", "2024-02-29",
                  AAA=lambda i: np.where(i.month == 1, 100.0, 110.0))
    st = L.daily_state([buy(date(2024, 1, 10), "AAA", 10, 100)], close, ones_like(close), splits={})
    r = L.period_returns(st, "M")
    assert list(r.index) == [pd.Timestamp("2024-02-29")]
    assert r.iloc[0] == pytest.approx(0.10)
    # implied deposit covers the buy on the trade day
    assert st.loc["2024-01-10", "flow"] == pytest.approx(1000)
    assert st["cash"].abs().max() == pytest.approx(0)


def test_deposit_is_not_return():
    close = frame("2024-01-02", "2024-03-29", AAA=100.0)
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100),
               Entry(date=date(2024, 2, 14), kind="DEPOSIT", amount=1000)]
    st = L.daily_state(entries, close, ones_like(close), splits={})
    r = L.period_returns(st, "M")
    assert r.tolist() == pytest.approx([0.0, 0.0])
    assert st.loc["2024-02-14", "flow"] == pytest.approx(1000)
    assert st["value"].iloc[-1] == pytest.approx(2000)
    w = L.period_returns(st, "W")
    assert w.abs().max() == pytest.approx(0)


def test_split_does_not_change_value():
    # adjusted history: raw 100 pre-split shows as 50 after a 2:1 split on 2024-01-16
    close = frame("2024-01-02", "2024-01-31", AAA=50.0)
    splits = {"AAA": pd.Series([2.0], index=pd.DatetimeIndex(["2024-01-16 09:30:00"]))}
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100)]
    st = L.daily_state(entries, close, ones_like(close), splits={})
    assert st["value"].diff().dropna().abs().max() == pytest.approx(0)
    assert st["value"].iloc[-1] == pytest.approx(1000)
    h = L.current_holdings(entries, close, ones_like(close), splits)
    assert h.loc["AAA", "shares"] == pytest.approx(20)
    assert h.loc["AAA", "avg_cost_usd"] == pytest.approx(50)
    assert h.loc["AAA", "market_value"] == pytest.approx(1000)
    assert h.loc["AAA", "unrealized_gain"] == pytest.approx(0)


def test_split_dated_on_entry_day_is_not_applied_to_that_entry():
    close = frame("2024-01-02", "2024-01-31", AAA=50.0)
    splits = {"AAA": pd.Series([2.0], index=pd.DatetimeIndex(["2024-01-16 09:30:00"]))}
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100), buy(date(2024, 1, 16), "AAA", 4, 50),
               sell(date(2024, 1, 20), "AAA", 12, 50)]
    h = L.current_holdings(entries, close, ones_like(close), splits)
    # 10*2 + 4 = 24 post-split shares, basis 1200; sell half -> 12 shares, basis 600
    assert h.loc["AAA", "shares"] == pytest.approx(12)
    assert h.loc["AAA", "avg_cost_usd"] == pytest.approx(50)


def test_weekend_trade_uses_prior_friday():
    # 2024-01-06 is a Saturday; Friday close 100, Monday close 120
    close = frame("2024-01-02", "2024-01-31",
                  AAA=lambda i: np.where(i <= "2024-01-05", 100.0, 120.0))
    e = buy(date(2024, 1, 6), "AAA", 10, 100)
    [(_, units)] = L.with_units([e], close, splits={})
    assert units == pytest.approx(10)
    st = L.daily_state([e], close, ones_like(close), splits={})
    assert st.index[0] == pd.Timestamp("2024-01-05")
    assert st.loc["2024-01-05", "value"] == pytest.approx(1000)
    assert st.loc["2024-01-05", "flow"] == pytest.approx(1000)
    assert st.loc["2024-01-08", "value"] == pytest.approx(1200)
    assert st.loc["2024-01-08", "flow"] == pytest.approx(0)


def test_trade_before_history_raises():
    close = frame("2024-01-02", "2024-01-31", AAA=100.0)
    with pytest.raises(ValueError, match="No price for AAA on or before 2023-12-29"):
        L.with_units([buy(date(2023, 12, 29), "AAA", 1, 100)], close, splits={})


def test_fully_sold_ticker_excluded_from_holdings_but_in_returns():
    close = frame("2024-01-02", "2024-03-29",
                  AAA=lambda i: np.where(i.month == 1, 100.0, 120.0), BBB=50.0)
    entries = [buy(date(2024, 1, 2), "AAA", 10, 100), buy(date(2024, 1, 2), "BBB", 20, 50),
               sell(date(2024, 2, 15), "AAA", 10, 120)]
    fx = ones_like(close)
    st = L.daily_state(entries, close, fx, splits={})
    r = L.period_returns(st, "M")
    assert r.loc["2024-02-29"] == pytest.approx(0.10)   # AAA's gain counts
    assert r.loc["2024-03-31"] == pytest.approx(0.0)
    assert st["cash"].iloc[-1] == pytest.approx(1200)
    h = L.current_holdings(entries, close, fx, {})
    assert "AAA" not in h.index
    assert list(h.index) == ["BBB", "CASH"]
    assert h.loc["CASH", "market_value"] == pytest.approx(1200)
    assert np.isnan(h.loc["CASH", "shares"])
    assert h.loc["BBB", "weight"] == pytest.approx(1000 / 2200)
    assert h["weight"].sum() == pytest.approx(1)
    assert L.current_weights(h).to_dict() == pytest.approx({"BBB": 1.0})
    assert L.current_weights(h, include_cash=True).sum() == pytest.approx(1)


def test_hk_ticker_converted_to_usd():
    close = frame("2024-01-02", "2024-01-31", **{"0700.HK": 400.0, "AAA": 100.0})
    fx = close.copy()
    fx["0700.HK"], fx["AAA"] = 0.128, 1.0
    entries = [buy(date(2024, 1, 3), "0700.HK", 100, 400)]
    st = L.daily_state(entries, close, fx, splits={})
    assert st.loc["2024-01-03", "flow"] == pytest.approx(5120)
    assert st["value"].iloc[-1] == pytest.approx(5120)
    h = L.current_holdings(entries, close, fx, {})
    assert h.loc["0700.HK", "last_price_usd"] == pytest.approx(51.2)
    assert h.loc["0700.HK", "avg_cost_usd"] == pytest.approx(51.2)
    assert h.loc["0700.HK", "market_value"] == pytest.approx(5120)
    assert "CASH" not in h.index


def test_same_day_sell_funds_buy_without_implied_deposit():
    close = frame("2024-01-02", "2024-01-31", AAA=100.0, BBB=50.0)
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100),
               buy(date(2024, 1, 10), "BBB", 20, 50),   # listed before the sell on purpose
               sell(date(2024, 1, 10), "AAA", 10, 100)]
    st = L.daily_state(entries, close, ones_like(close), splits={})
    assert st.loc["2024-01-10", "flow"] == pytest.approx(0)
    assert st["flow"].sum() == pytest.approx(1000)
    assert st["value"].iloc[-1] == pytest.approx(1000)


def test_withdraw_reduces_cash_and_is_negative_flow():
    close = frame("2024-01-02", "2024-01-31", AAA=100.0)
    entries = [Entry(date=date(2024, 1, 3), kind="DEPOSIT", amount=500),
               Entry(date=date(2024, 1, 5), kind="WITHDRAW", amount=200)]
    st = L.daily_state(entries, close, ones_like(close), splits={})
    assert st.loc["2024-01-05", "flow"] == pytest.approx(-200)
    assert st["cash"].iloc[-1] == pytest.approx(300)
    assert st["value"].iloc[-1] == pytest.approx(300)


def test_average_cost_partial_sell():
    close = frame("2024-01-02", "2024-01-31", AAA=200.0)
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100), buy(date(2024, 1, 4), "AAA", 10, 200),
               sell(date(2024, 1, 5), "AAA", 5, 200)]
    h = L.current_holdings(entries, close, ones_like(close), {})
    assert h.loc["AAA", "shares"] == pytest.approx(15)
    assert h.loc["AAA", "avg_cost_usd"] == pytest.approx(150)
    assert h.loc["AAA", "unrealized_gain"] == pytest.approx(h.loc["AAA", "market_value"] - 2250)


def test_full_sell_at_price_off_close_leaves_no_units():
    close = frame("2024-01-02", "2024-02-29", AAA=100.0)
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100), sell(date(2024, 2, 15), "AAA", 10, 105)]
    fx = ones_like(close)
    units = [u for _, u in L.with_units(entries, close, splits={})]
    assert units == [pytest.approx(10), -10.0]
    assert sum(units) == 0.0
    st = L.daily_state(entries, close, fx, splits={})
    assert st["value"].iloc[-1] == pytest.approx(1050)
    assert L.period_returns(st, "M").loc["2024-02-29"] == pytest.approx(0.05)  # sale proceeds
    h = L.current_holdings(entries, close, fx, {})
    assert list(h.index) == ["CASH"]


def test_full_sell_after_split_closes_position():
    close = frame("2024-01-02", "2024-01-31", AAA=50.0)
    splits = {"AAA": pd.Series([2.0], index=pd.DatetimeIndex(["2024-01-16 09:30:00"]))}
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100), sell(date(2024, 1, 22), "AAA", 20, 50)]
    units = [u for _, u in L.with_units(entries, close, splits=splits)]
    assert sum(units) == 0.0
    st = L.daily_state(entries, close, ones_like(close), splits=splits)
    assert st["value"].iloc[-1] == pytest.approx(1000)
    h = L.current_holdings(entries, close, ones_like(close), splits)
    assert list(h.index) == ["CASH"]


def test_partial_sell_of_half_keeps_half_units_and_avg_cost():
    close = frame("2024-01-02", "2024-01-31", AAA=100.0)
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100), sell(date(2024, 1, 10), "AAA", 5, 120)]
    units = [u for _, u in L.with_units(entries, close, splits={})]
    assert sum(units) == pytest.approx(5)
    h = L.current_holdings(entries, close, ones_like(close), {})
    assert h.loc["AAA", "shares"] == pytest.approx(5)
    assert h.loc["AAA", "avg_cost_usd"] == pytest.approx(100)
    assert h.loc["AAA", "market_value"] == pytest.approx(500)


def test_post_split_partial_sell_keeps_value_and_splits_are_required():
    close = frame("2024-01-02", "2024-01-31", AAA=50.0)
    splits = {"AAA": pd.Series([2.0], index=pd.DatetimeIndex(["2024-01-16 09:30:00"]))}
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100), sell(date(2024, 1, 22), "AAA", 10, 50)]
    fx = ones_like(close)
    st = L.daily_state(entries, close, fx, splits=splits)
    assert st["value"].iloc[-1] == pytest.approx(1000)
    assert st["value"].diff().dropna().abs().max() == pytest.approx(0)
    with pytest.raises(TypeError):
        L.daily_state(entries, close, fx)
    with pytest.raises(TypeError):
        L.with_units(entries, close)


def _mid_month_buy_close():
    # AAA flat at 100; BBB flat at 100 until 2024-02-14, then +4% (104)
    return frame("2024-01-02", "2024-02-29", AAA=100.0,
                 BBB=lambda i: np.where(i < "2024-02-15", 100.0, 104.0))


def test_mid_period_buy_funded_by_implied_deposit_is_daily_linked():
    close = _mid_month_buy_close()
    fx = ones_like(close)
    buy_only = [buy(date(2024, 1, 3), "AAA", 10, 100), buy(date(2024, 2, 5), "BBB", 500, 100)]
    deposit_first = [Entry(date=date(2024, 1, 3), kind="DEPOSIT", amount=50_000)] + buy_only
    r1 = L.period_returns(L.daily_state(buy_only, close, fx, splits={}), "M")
    r2 = L.period_returns(L.daily_state(deposit_first, close, fx, splits={}), "M")
    assert r1.loc["2024-02-29"] == pytest.approx(2000 / 51_000)   # ~3.92%, not +200%
    assert r2.loc["2024-02-29"] == pytest.approx(r1.loc["2024-02-29"])
    assert list(r1.index) == [pd.Timestamp("2024-02-29")]           # inception period dropped


def test_stale_price_gap_across_month_end_keeps_value():
    from app.engine.market import align_daily
    idx = pd.bdate_range("2024-01-02", "2024-03-29")
    raw = pd.Series(100.0, index=idx)
    raw = raw[(raw.index < "2024-01-22") | (raw.index > "2024-02-06")]   # 12-bday gap
    close = pd.DataFrame({"AAA": align_daily(raw, idx[0].date(), idx[-1].date())})
    st = L.daily_state([buy(date(2024, 1, 3), "AAA", 10, 100)], close, ones_like(close),
                       splits={})
    assert st["value"].min() == pytest.approx(1000)
    r = L.period_returns(st, "M")
    assert r.abs().max() == pytest.approx(0)


def test_series_ending_early_keeps_last_price():
    idx = pd.bdate_range("2024-01-02", "2024-02-29")
    close = pd.DataFrame({"AAA": 100.0, "BBB": 50.0}, index=idx)
    close.loc[close.index > "2024-02-09", "AAA"] = np.nan   # AAA stops trading
    entries = [buy(date(2024, 1, 3), "AAA", 10, 100), buy(date(2024, 1, 3), "BBB", 20, 50)]
    fx = ones_like(close)
    st = L.daily_state(entries, close, fx, splits={})
    assert st["value"].iloc[-1] == pytest.approx(2000)
    h = L.current_holdings(entries, close, fx, {})
    assert h.loc["AAA", "market_value"] == pytest.approx(1000)
    assert h["weight"].notna().all()
    assert h["weight"].sum() == pytest.approx(1)
    assert L.price_age(close, ["AAA", "BBB"]) == {"AAA": 14}
