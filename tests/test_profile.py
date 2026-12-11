import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.engine.profile import build_profile
from app.models import Entry
from tests.fakes import FakeMarket

TODAY = date(2026, 11, 30)
TAGS = {
    "AAPL": {"asset_type": "Stock", "cap_bucket": "Large Cap"},
    "MSFT": {"asset_type": "Stock", "cap_bucket": "Large Cap"},
    "AGG": {"asset_type": "Bond", "cap_bucket": "Bond"},
    "XYZ": {"asset_type": "Stock", "cap_bucket": "Small Cap"},
}
TARGETS = {"Large Cap": 0.60, "Small Cap": 0.10, "Bond": 0.25, "Cash": 0.05}
KEYS = {"holdings", "value_series", "cumulative", "metrics", "benchmark", "contribution",
        "concentration", "asset_class", "risk_contribution", "correlation", "sectors",
        "look_through", "brinson", "carhart", "allocation", "stand_in_periods", "notes"}
METRICS = {"total_return", "ann_return", "ann_vol", "sharpe", "max_drawdown", "beta",
           "treynor", "tracking_error", "information_ratio"}


def _buy(d, t, sh, px):
    return Entry(date=d, kind="BUY", ticker=t, shares=sh, price=px)


def _log():
    """Made-up 3-year log: a deposit, three kept tickers, one fully sold."""
    return [
        Entry(date=date(2023, 11, 1), kind="DEPOSIT", amount=50_000),
        _buy(date(2023, 11, 2), "AAPL", 100, 120.0),
        _buy(date(2023, 11, 2), "MSFT", 80, 110.0),
        _buy(date(2024, 1, 10), "AGG", 100, 95.0),
        _buy(date(2024, 3, 4), "XYZ", 50, 90.0),
        Entry(date=date(2025, 6, 2), kind="SELL", ticker="XYZ", shares=50, price=100.0),
    ]


def _short_log():
    return [Entry(date=date(2026, 7, 15), kind="DEPOSIT", amount=10_000),
            _buy(date(2026, 7, 15), "AAPL", 20, 100.0),
            _buy(date(2026, 7, 15), "MSFT", 20, 100.0)]


def _profile(entries=None, freq="M", targets=TARGETS, **kw):
    return build_profile(_log() if entries is None else entries, FakeMarket(), TAGS, targets,
                         freq=freq, today=TODAY, **kw)


def _period_returns(p):
    c = pd.Series(p["cumulative"]["portfolio"], dtype=float)
    v = 1 + c
    return v / v.shift(1, fill_value=1.0) - 1


def test_empty_entries():
    assert build_profile([], FakeMarket(), {}, {}) == {"empty": True}


def test_all_keys_present_and_json_safe():
    p = _profile()
    assert KEYS <= set(p)
    assert set(p["metrics"]) == METRICS
    for m in p["metrics"].values():
        assert set(m) == {"value", "reason"}
        assert m["value"] is not None and m["reason"] is None
    json.dumps(p, allow_nan=False)
    assert set(p["asset_class"]) == {"Equity", "Bonds", "Cash"}
    assert sum(p["asset_class"].values()) == pytest.approx(1)
    assert {h["ticker"] for h in p["holdings"]} == {"AAPL", "MSFT", "AGG", "CASH"}
    assert len(p["cumulative"]["dates"]) == len(p["cumulative"]["spy"]) == 36
    assert p["cumulative"]["dates"][-1] == "2026-11-30"
    assert [v["date"] for v in p["value_series"]] == p["cumulative"]["dates"]
    assert p["benchmark"]["excess"] == pytest.approx(
        p["benchmark"]["portfolio"] - p["benchmark"]["spy"])
    assert {r["ticker"] for r in p["contribution"]["records"]} == {"AAPL", "MSFT", "AGG"}
    assert sum(r["contribution"] for r in p["risk_contribution"]) == pytest.approx(1)
    assert len(p["correlation"]["matrix"]) == 3
    assert p["correlation"]["read"] in {"Strong", "Moderate", "Weak"}
    assert [r["bucket"] for r in p["brinson"]][-1] == "TOTAL"
    assert p["carhart"]["n"] == 36
    alloc = {a["bucket"]: a for a in p["allocation"]}
    assert alloc["Bond"]["target"] == pytest.approx(0.25)
    assert alloc["Emerging Markets"]["target"] == 0
    assert sum(a["target"] for a in p["allocation"]) == pytest.approx(1)
    assert sum(a["actual"] for a in p["allocation"]) == pytest.approx(1)
    assert "Untagged" not in alloc


def test_metrics_match_aligned_returns():
    p = _profile()
    r = _period_returns(p)
    assert p["metrics"]["total_return"]["value"] == pytest.approx(p["cumulative"]["portfolio"][-1])
    assert p["metrics"]["ann_vol"]["value"] == pytest.approx(r.std() * np.sqrt(12))
    assert p["metrics"]["sharpe"]["value"] == pytest.approx(
        (r - 0.002).mean() / (r - 0.002).std() * np.sqrt(12))


def test_short_log_gives_none_with_reason():
    p = _profile(_short_log())
    assert len(p["cumulative"]["dates"]) == 4
    s = p["metrics"]["sharpe"]
    assert s["value"] is None and s["reason"] == "Needs 6 monthly returns (have 4)"
    assert p["metrics"]["beta"]["reason"] == "Needs 12 monthly returns (have 4)"
    assert p["metrics"]["total_return"]["value"] is not None
    assert p["carhart"] == {"error": "Needs 24 monthly returns (have 4)"}
    json.dumps(p, allow_nan=False)


def test_weekly_uses_k52():
    pw, pm = _profile(freq="W"), _profile(freq="M")
    r = _period_returns(pw)
    assert len(r) > 150
    assert pw["metrics"]["ann_vol"]["value"] == pytest.approx(r.std() * np.sqrt(52))
    assert pw["metrics"]["ann_vol"]["value"] != pytest.approx(pm["metrics"]["ann_vol"]["value"])
    assert pw["carhart"]["n"] == 36   # Carhart stays monthly
    json.dumps(pw, allow_nan=False)


def test_brinson_error_without_targets():
    p = _profile(targets={})
    assert p["brinson"] == {"error": "Set target allocation to see attribution"}
    assert all(a["target"] == 0 for a in p["allocation"])


def test_stand_in_periods_empty_with_fake_market():
    assert _profile()["stand_in_periods"] == []


def test_start_trims_periods():
    p = _profile(start=date(2025, 12, 1))
    assert p["cumulative"]["dates"][0] == "2025-12-31"
    assert len(p["cumulative"]["dates"]) == 12


def test_in_progress_period_dropped():
    p = build_profile(_log(), FakeMarket(), TAGS, TARGETS, today=date(2026, 11, 20))
    assert p["cumulative"]["dates"][-1] == "2026-10-31"


def test_untagged_row_in_allocation():
    p = build_profile(_short_log(), FakeMarket(), {}, TARGETS, today=TODAY)
    alloc = {a["bucket"]: a["actual"] for a in p["allocation"]}
    assert alloc["Untagged"] + alloc["Cash"] == pytest.approx(1)
    assert len(p["allocation"]) == 8


def test_single_holding_risk():
    entries = [_buy(date(2024, 1, 2), "AAPL", 10, 100.0)]
    p = build_profile(entries, FakeMarket(), TAGS, TARGETS, today=TODAY)
    assert p["risk_contribution"] == [{"ticker": "AAPL", "weight": 1.0, "contribution": 1.0}]
    assert p["correlation"]["avg"] is None and p["correlation"]["read"] is None


def test_short_price_history_adds_risk_note():
    idx = pd.bdate_range("2024-06-03", "2026-11-30")
    prices = pd.DataFrame({"NEW": np.linspace(10, 20, len(idx))}, index=idx)
    entries = [_buy(date(2024, 7, 1), "NEW", 10, 10.5), _buy(date(2024, 7, 1), "AAPL", 1, 100.0)]
    p = build_profile(entries, FakeMarket(prices=prices), TAGS, TARGETS, today=TODAY)
    assert any(n.startswith("Risk uses") and "months of history" in n for n in p["notes"])


def test_fully_sold_and_withdrawn_log_does_not_raise():
    entries = [_buy(date(2025, 1, 3), "AAPL", 10, 100.0),
               Entry(date=date(2025, 6, 2), kind="SELL", ticker="AAPL", shares=10, price=110.0),
               Entry(date=date(2025, 6, 3), kind="WITHDRAW", amount=1100.0)]
    p = build_profile(entries, FakeMarket(), TAGS, {"Large Cap": 0.6, "Bond": 0.4}, today=TODAY)
    assert p["brinson"] == {"error": "No current holdings to attribute"}
    json.dumps(p, allow_nan=False)


def _late_listed_prices():
    idx = pd.bdate_range("2025-01-02", "2026-11-30")
    return pd.DataFrame({"NEW": np.linspace(10, 20, len(idx))}, index=idx)


def test_late_listed_holding_contributes_and_gets_note():
    entries = [_buy(date(2023, 11, 2), "AAPL", 10, 100.0), _buy(date(2025, 2, 3), "NEW", 10, 10.0)]
    prices = _late_listed_prices()
    p = build_profile(entries, FakeMarket(prices=prices), TAGS, TARGETS, today=TODAY)
    rec = {r["ticker"]: r for r in p["contribution"]["records"]}
    me = prices["NEW"].resample("ME").last()   # compounded over its available months
    assert rec["NEW"]["return"] == pytest.approx(me.iloc[-1] / me.iloc[0] - 1)
    assert rec["NEW"]["contribution"] is not None
    assert "NEW has price history only since 2025-01-02" in p["notes"]
    equity = next(r for r in p["brinson"] if r["bucket"] == "Equity")
    expected = (sum(r["weight"] * r["return"] for r in rec.values())
                / sum(r["weight"] for r in rec.values()))
    assert equity["rp"] == pytest.approx(expected)   # NEW not dropped from Equity


def test_brinson_cash_segment_earns_zero_for_portfolio():
    cash = next(r for r in _profile()["brinson"] if r["bucket"] == "Cash")
    assert cash["rp"] == 0
    assert cash["rb"] > 0   # benchmark cash leg compounds RF


def test_stale_last_price_note_and_value_kept():
    idx = pd.bdate_range("2024-01-02", "2026-11-13")   # stops 11 bdays before TODAY
    prices = pd.DataFrame({"OLD": np.full(len(idx), 50.0)}, index=idx)
    entries = [_buy(date(2024, 1, 3), "OLD", 10, 50.0), _buy(date(2024, 1, 3), "AAPL", 1, 100.0)]
    p = build_profile(entries, FakeMarket(prices=prices), TAGS, TARGETS, today=TODAY)
    assert "OLD: last price is 11 business days old" in p["notes"]
    old = next(h for h in p["holdings"] if h["ticker"] == "OLD")
    assert old["market_value"] == pytest.approx(500)
    assert all(h["weight"] is not None for h in p["holdings"])


def test_notes_pluralize_single_period():
    entries = [_buy(date(2026, 10, 5), "AAPL", 10, 100.0), _buy(date(2026, 10, 5), "MSFT", 1, 100.0)]
    p = build_profile(entries, FakeMarket(), TAGS, TARGETS, today=TODAY)
    assert "Only 1 monthly return so far; some metrics need more history" in p["notes"]


def test_incomplete_meta_for_one_ticker_does_not_break_profile():
    from app.engine.market import MarketDataError

    class NoMeta(FakeMarket):
        def meta(self, ticker):
            if ticker == "MSFT":
                raise MarketDataError("Incomplete metadata for MSFT")
            return super().meta(ticker)

    p = build_profile(_log(), NoMeta(), TAGS, TARGETS, today=TODAY)
    assert p["sectors"].get("Unknown", 0) > 0
