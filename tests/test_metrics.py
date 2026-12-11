import numpy as np
import pandas as pd
import pytest

from app.engine import metrics as m


def S(vals):
    return pd.Series(vals, index=pd.period_range("2020-01", periods=len(vals), freq="M"), dtype=float)


def test_sharpe_matches_class_formula():
    r = S([0.01, 0.02, -0.01, 0.03])
    rf = S([0.001] * 4)
    ex = r - rf
    assert m.sharpe(r, rf, 12) == pytest.approx((ex.mean() / ex.std()) * np.sqrt(12))


def test_max_drawdown():
    assert m.max_drawdown(S([0.10, -0.20, 0.05])) == pytest.approx(-0.20)


def test_total_and_ann_return():
    r = S([0.1, 0.1])
    assert m.total_return(r) == pytest.approx(0.21)
    assert m.ann_return(r, 12) == pytest.approx(1.21 ** 6 - 1)


def test_ann_vol_and_mean():
    r = S([0.01, 0.02, -0.01, 0.03])
    assert m.ann_vol(r, 12) == pytest.approx(r.std() * np.sqrt(12))
    assert m.ann_mean(r, 12) == pytest.approx(r.mean() * 12)


def test_beta_of_benchmark_is_one():
    b = S([0.01, -0.02, 0.03, 0.01, -0.01])
    assert m.beta(b, b) == pytest.approx(1.0)


def test_beta_of_2x_is_two():
    b = S([0.01, -0.02, 0.03, 0.01, -0.01])
    assert m.beta(2 * b, b) == pytest.approx(2.0)


def test_treynor():
    b = S([0.01, -0.02, 0.03, 0.01, -0.01])
    rf = S([0.001] * 5)
    r = 2 * b
    expected = (m.ann_mean(r, 12) - m.ann_mean(rf, 12)) / 2.0
    assert m.treynor(r, rf, b, 12) == pytest.approx(expected)
    assert m.treynor(S([0.01] * 5), rf, b, 12) is None  # beta == 0


def test_tracking_error_zero_when_identical():
    b = S([0.01, -0.02, 0.03])
    assert m.tracking_error(b, b, 12) == pytest.approx(0.0)


def test_information_ratio_sign():
    b = S([0.01, -0.02, 0.03, 0.0])
    assert m.information_ratio(b + 0.001, b, 12) is None  # TE == 0
    r = b + S([0.002, 0.0, 0.003, 0.001])
    assert m.information_ratio(r, b, 12) > 0
    assert m.information_ratio(b, r, 12) < 0


def test_concentration():
    c = m.concentration(pd.Series([0.5, 0.3, 0.2], index=["A", "B", "C"]))
    assert c["hhi"] == pytest.approx(0.38)
    assert c["effective_n"] == pytest.approx(1 / 0.38)
    assert c["largest_ticker"] == "A"
    assert c["largest_weight"] == pytest.approx(0.5)
    assert c["top5"] == pytest.approx(1.0)
    assert c["top10"] == pytest.approx(1.0)


def test_turnover_q14():
    idx = pd.period_range("2020-01", periods=3, freq="M")
    targets = pd.DataFrame(0.5, index=idx, columns=["X", "Y"])
    returns = pd.DataFrame({"X": [0.1, 0.0, 0.0], "Y": [0.0, 0.0, 0.0]}, index=idx)
    t = m.turnover(targets, returns)
    assert list(t.index) == list(idx[1:])
    expected = abs(0.5 - 0.55 / 1.05) + abs(0.5 - 0.5 / 1.05)
    assert t.iloc[0] == pytest.approx(expected)


def test_performance_table_columns():
    idx = pd.period_range("2020-01", periods=6, freq="M")
    pf = pd.DataFrame({"P1": [0.01, 0.02, -0.01, 0.03, 0.0, 0.01],
                       "P2": [0.0, 0.01, 0.02, -0.02, 0.01, 0.0]}, index=idx)
    rf = pd.Series(0.001, index=idx)
    t = m.performance_table(pf, rf, 12)
    assert list(t.columns) == ["Total_Return", "Ann_Volatility", "Sharpe_Ratio", "Max_Drawdown"]
    assert list(t.index) == ["P1", "P2"]


def test_beta_uses_overlapping_rows_only():
    rng = np.random.default_rng(4)
    bench = S(rng.normal(0, 0.04, 40))
    r = (0.8 * bench + rng.normal(0, 0.01, 40)).iloc[10:]
    sub = bench.iloc[10:]
    assert m.beta(r, bench) == pytest.approx(r.cov(sub) / sub.var())
