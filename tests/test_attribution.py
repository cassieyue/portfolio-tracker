import pandas as pd
import pytest

from app.engine.attribution import benchmark_weights, brinson, bucket_of, contribution, look_through

TAGS = {
    "AGG": {"asset_type": "Bond", "cap_bucket": "Bond"},
    "SPY": {"asset_type": "ETF", "cap_bucket": "Large Cap"},
    "MMF": {"asset_type": "Cash", "cap_bucket": "Cash"},
}


def test_contribution_sums_to_portfolio_return():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    r = pd.Series({"A": 0.10, "B": -0.05, "C": 0.02})
    df, total = contribution(w, r)
    assert total == pytest.approx(0.5 * 0.10 - 0.3 * 0.05 + 0.2 * 0.02)
    assert list(df.columns) == ["weight", "return", "contribution"]
    assert df.index[0] == "A"


def test_contribution_missing_return_excluded():
    w = pd.Series({"A": 0.5, "B": 0.5})
    df, total = contribution(w, pd.Series({"A": 0.1}))
    assert pd.isna(df.loc["B", "return"])
    assert total == pytest.approx(0.05)


def test_bucket_of():
    assert bucket_of("CASH", TAGS) == "Cash"
    assert bucket_of("AGG", TAGS) == "Bonds"
    assert bucket_of("MMF", TAGS) == "Cash"
    assert bucket_of("SPY", TAGS) == "Equity"
    assert bucket_of("ZZZ", TAGS) == "Equity"


def test_benchmark_weights():
    t = {"Large Cap": 30, "Mid Cap": 10, "Small Cap": 10, "International": 10,
         "Emerging Markets": 10, "Bond": 20, "Cash": 10}
    wb = benchmark_weights(t)
    assert wb == pytest.approx({"Equity": 0.7, "Bonds": 0.2, "Cash": 0.1})
    with pytest.raises(ValueError, match="No target allocation set"):
        benchmark_weights({})
    with pytest.raises(ValueError):
        benchmark_weights({"Bond": 0})


def test_brinson_sums_to_active_return():
    wp = {"Equity": 0.7, "Bonds": 0.2, "Cash": 0.1}
    rp = {"Equity": 0.08, "Bonds": 0.02, "Cash": 0.01}
    wb = {"Equity": 0.6, "Bonds": 0.3, "Cash": 0.1}
    rb = {"Equity": 0.07, "Bonds": 0.03, "Cash": 0.01}
    df = brinson(wp, rp, wb, rb)
    assert list(df.index) == ["Equity", "Bonds", "Cash", "TOTAL"]
    assert list(df.columns) == ["wp", "wb", "rp", "rb", "allocation", "selection", "interaction", "total"]
    Rp = 0.7 * 0.08 + 0.2 * 0.02 + 0.1 * 0.01
    Rb = 0.6 * 0.07 + 0.3 * 0.03 + 0.1 * 0.01
    t = df.loc["TOTAL"]
    assert t["allocation"] + t["selection"] + t["interaction"] == pytest.approx(Rp - Rb)
    assert t["total"] == pytest.approx(Rp - Rb)


def test_look_through_stock_and_fund():
    w = pd.Series({"XOM": 0.5, "FUND": 0.5})
    meta = {"XOM": {"sector": "Energy"}, "FUND": {"sector": "ETF/Fund"}}
    fs = {"FUND": {"Information Technology": 0.6, "Financials": 0.4}}
    s = look_through(w, meta, fs)
    assert s["Energy"] == pytest.approx(0.5)
    assert s["Information Technology"] == pytest.approx(0.3)
    assert s["Financials"] == pytest.approx(0.2)
    assert s.index[0] == "Energy"


def test_look_through_exclusions_and_no_data():
    w = pd.Series({"XOM": 0.4, "AGG": 0.2, "CASH": 0.2, "F2": 0.2})
    meta = {"XOM": {"sector": "Energy"}, "AGG": {"sector": "ETF/Fund"}, "F2": {"sector": "ETF/Fund"}}
    s = look_through(w, meta, {"AGG": {"Financials": 1.0}}, bond_tickers=frozenset({"AGG"}))
    assert s["Energy"] == pytest.approx(2 / 3)
    assert s["ETF/Fund (no look-through)"] == pytest.approx(1 / 3)
    assert s.sum() == pytest.approx(1.0)
    assert "Financials" not in s.index


def test_brinson_normalizes_non_unit_weights():
    wp = {"Equity": 0.701, "Bonds": 0.2, "Cash": 0.1}  # sums to 1.001
    wb = {"Equity": 0.6, "Bonds": 0.3, "Cash": 0.099}  # sums to 0.999
    rp = {"Equity": 0.08, "Bonds": 0.02, "Cash": 0.01}
    rb = {"Equity": 0.07, "Bonds": 0.03, "Cash": 0.01}
    df = brinson(wp, rp, wb, rb)
    t = df.loc["TOTAL"]
    assert t["wp"] == pytest.approx(1.0) and t["wb"] == pytest.approx(1.0)
    assert t["allocation"] + t["selection"] + t["interaction"] == pytest.approx(t["rp"] - t["rb"])
    with pytest.raises(ValueError):
        brinson({}, rp, wb, rb)
