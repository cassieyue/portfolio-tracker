import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.engine import metrics as M
from app.engine import optimize
from app.engine.solver import DISCLAIMER, run_solver
from tests.fakes import FakeMarket

TICKERS = ["AAPL", "MSFT", "XOM", "AGG"]
CURRENT = pd.Series([0.4, 0.3, 0.2, 0.1], index=TICKERS)
SECTORS = {"AAPL": "Information Technology", "MSFT": "Information Technology",
           "XOM": "Energy"}
END = date(2026, 11, 30)
STRATS = {"YOURS", "NOBD", "BD", "GMVP", "ROLL_NOBD", "ROLL_BD", "EW", "MKT"}
KEYS = {"weights", "today", "cumulative", "performance", "sector_weights", "turnover",
        "carhart", "assets", "frontier", "points", "cal", "two_fund", "train_period",
        "test_period", "cap", "window", "notes", "disclaimer"}


def _inputs(years=10, tickers=TICKERS):
    m = FakeMarket()
    start = date(END.year - years, 11, 20)
    returns = m.returns(tickers, start, END, "M")
    factors = m.factors(start, END, "M")
    spy = m.returns(["SPY"], start, END, "M")["SPY"]
    return returns, factors, spy


def _split(returns, factors, spy):
    common = returns.dropna().join(factors[["RF"]].dropna(), how="inner")
    common = common.join(spy.rename("spy").dropna(), how="inner")
    n = len(common)
    return common.iloc[n // 2:]


@pytest.fixture(scope="module")
def payload():
    returns, factors, spy = _inputs()
    return run_solver(returns, factors, spy, CURRENT, SECTORS)


def test_payload_keys_and_strategies(payload):
    assert KEYS <= set(payload)
    assert "error" not in payload
    assert {r["strategy"] for r in payload["performance"]} == STRATS
    assert all(r["sample"] == "out-of-sample" for r in payload["performance"])
    names = [c["name"] for c in payload["weights"]["columns"]]
    assert names == ["YOURS", "NOBD", "BD", "GMVP", "ROLL_NOBD", "ROLL_BD", "EW"]
    assert set(payload["cumulative"]) == STRATS | {"dates"}
    assert set(payload["turnover"]) == STRATS - {"MKT"}
    assert set(payload["carhart"]) == STRATS - {"MKT"}
    assert payload["disclaimer"] == ("Historical optimization for learning purposes — not "
                                     "investment advice. Past optimal weights are not "
                                     "predictions.")
    assert payload["disclaimer"] == DISCLAIMER
    assert payload["two_fund"] is None
    assert payload["window"] == 60


def test_universe_is_current_holdings(payload):
    assert payload["weights"]["tickers"] == list(CURRENT.index)
    assert [a["ticker"] for a in payload["assets"]] == list(CURRENT.index)


def test_bd_weights_within_default_cap(payload):
    cap = payload["cap"]
    cols = {c["name"]: c for c in payload["weights"]["columns"]}
    assert max(cols["BD"]["values"]) <= cap + 1e-9
    assert max(payload["today"]["BD"].values()) <= cap + 1e-9
    assert cols["NOBD"]["fit"].endswith("(in-sample fit)")
    assert cols["ROLL_BD"]["fit"] == "rolling, applied next month"
    assert cols["YOURS"]["fit"] == "fixed"


def test_default_cap_rounded_to_2dp(payload):
    assert len(CURRENT) == 4
    assert payload["cap"] == 0.38  # round(max(0.25, 1.5 / 4), 2)
    cols = {c["name"]: c for c in payload["weights"]["columns"]}
    for name in ("BD", "GMVP"):
        assert all(v <= 0.38 + 1e-9 for v in cols[name]["values"])
    for name in ("BD", "GMVP"):
        assert all(v <= 0.38 + 1e-9 for v in payload["today"][name].values())


def test_yours_performance_matches_metrics(payload):
    returns, factors, spy = _inputs()
    test = _split(returns, factors, spy)
    expected = M.performance_table(test[TICKERS].dot(CURRENT).to_frame("YOURS"),
                                   test["RF"], 12).loc["YOURS"]
    row = next(r for r in payload["performance"] if r["strategy"] == "YOURS")
    for k, v in expected.items():
        assert row[k] == pytest.approx(v)
    assert payload["test_period"]["start"] == test.index[0].date().isoformat()


def test_frontier_points_and_cal(payload):
    assert len(payload["frontier"]) > 5
    labels = {p["label"] for p in payload["points"]}
    assert {"NOBD", "GMVP", "YOURS", "EW", *TICKERS} <= labels
    (v0, r0), (v1, r1) = [(p["ann_vol"], p["ann_ret"]) for p in payload["cal"]]
    nobd = next(p for p in payload["points"] if p["label"] == "NOBD")
    assert v0 == 0
    assert v1 == pytest.approx(1.5 * nobd["ann_vol"])
    # NOBD lies on the CAL
    slope = (r1 - r0) / v1
    assert nobd["ann_ret"] == pytest.approx(r0 + slope * nobd["ann_vol"])


def test_json_strict(payload):
    json.dumps(payload, allow_nan=False)


def test_one_ticker_error():
    returns, factors, spy = _inputs(tickers=["AAPL"])
    out = run_solver(returns, factors, spy, pd.Series([1.0], index=["AAPL"]), SECTORS)
    assert out == {"error": "Need at least 2 holdings to optimize"}


def test_cap_below_one_over_n_error():
    returns, factors, spy = _inputs()
    out = run_solver(returns, factors, spy, CURRENT, SECTORS, cap=0.1)
    assert out == {"error": "cap must be at least 1/N = 0.2500"}


def test_short_history_error():
    returns, factors, spy = _inputs()
    out = run_solver(returns.iloc[-20:], factors, spy, CURRENT, SECTORS)
    assert out == {"error": "Need at least 24 months of shared price history (have 20)"}


def test_five_years_omits_rolling():
    returns, factors, spy = _inputs(years=5)
    out = run_solver(returns, factors, spy, CURRENT, SECTORS)
    assert out["window"] == 30
    assert ("Rolling strategies omitted: the training half has only 30 months "
            "(need at least 36)") in out["notes"]
    assert not any(r["strategy"].startswith("ROLL") for r in out["performance"])
    assert "ROLL_NOBD" not in [c["name"] for c in out["weights"]["columns"]]


def test_short_window_omits_rolling_with_window_reason():
    returns, factors, spy = _inputs()
    out = run_solver(returns, factors, spy, CURRENT, SECTORS, window=24)
    assert ("Rolling strategies omitted: the rolling window is 24 months "
            "(need at least 36)") in out["notes"]


def test_rolling_nan_windows_fall_back_to_equal_weight(monkeypatch):
    real = optimize.rolling

    def fake(returns, rf, window, cap=1.0):
        w = real(returns, rf, window, cap)
        w.iloc[:-1] = np.nan  # every window fails except the last
        return w

    monkeypatch.setattr(optimize, "rolling", fake)
    returns, factors, spy = _inputs()
    out = run_solver(returns, factors, spy, CURRENT, SECTORS)
    assert "Some rolling months fell back to equal weight" in out["notes"]
    assert out["cumulative"]["ROLL_BD"][0] == pytest.approx(out["cumulative"]["EW"][0])
    json.dumps(out, allow_nan=False)


def test_two_fund_with_bond_ticker():
    returns, factors, spy = _inputs()
    out = run_solver(returns, factors, spy, CURRENT, SECTORS, bond_tickers=["AGG"])
    tf = out["two_fund"]
    assert {"max_sharpe_bond_w", "max_sharpe_reason", "min_var_bond_w"} <= set(tf)
    assert tf["bond_weights"] == {"AGG": 1.0}
    assert set(tf["stock_weights"]) == {"AAPL", "MSFT", "XOM"}
    json.dumps(out, allow_nan=False)


def test_two_fund_optimizer_failure_is_contained(monkeypatch):
    real = optimize.max_sharpe

    def fake(returns, rf, cap=1.0, allow_short=False):
        if list(returns.columns) == ["AAPL", "MSFT", "XOM"]:  # equity-subset (stock fund) fit
            raise optimize.OptimizationError("max-Sharpe optimization did not converge")
        return real(returns, rf, cap=cap, allow_short=allow_short)

    monkeypatch.setattr(optimize, "max_sharpe", fake)
    returns, factors, spy = _inputs()
    out = run_solver(returns, factors, spy, CURRENT, SECTORS, bond_tickers=["AGG"])
    assert "error" not in out
    assert out["two_fund"] is None
    assert "Stock/bond split unavailable: optimizer did not converge" in out["notes"]
    json.dumps(out, allow_nan=False)
