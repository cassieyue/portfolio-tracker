import numpy as np
import pandas as pd
import pytest

from app.engine import optimize as opt


def _returns(n=120, seed=0, cols=("A", "B", "C", "D")):
    rng = np.random.default_rng(seed)
    mu = np.array([0.010, 0.008, 0.012, 0.006])[: len(cols)]
    data = rng.normal(mu, 0.04, size=(n, len(cols)))
    idx = pd.date_range("2015-01-31", periods=n, freq="ME")
    return pd.DataFrame(data, index=idx, columns=list(cols))


def _rf(df, v=0.002):
    return pd.Series(v, index=df.index)


def test_max_sharpe_matches_closed_form_with_shorts():
    df = _returns()
    rf = _rf(df)
    w = opt.max_sharpe(df, rf, allow_short=True)
    ex = df.sub(rf, axis=0)
    raw = np.linalg.solve(df.cov().values, ex.mean().values)
    expected = raw / raw.sum()
    np.testing.assert_allclose(w.values, expected, atol=1e-3)
    assert list(w.index) == list(df.columns)


def test_bd_respects_cap_and_sums_to_one():
    df = _returns()
    w = opt.max_sharpe(df, _rf(df), cap=0.3)
    assert (w <= 0.3 + 1e-6).all()
    assert (w >= -1e-9).all()
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_gmvp_two_assets_closed_form():
    rng = np.random.default_rng(1)
    n = 200000
    df = pd.DataFrame({"X": rng.normal(0, 0.1, n), "Y": rng.normal(0, 0.2, n)})
    w = opt.gmvp(df)
    assert w["X"] == pytest.approx(0.8, abs=0.01)


def test_clean_rounds_and_clips():
    w = pd.Series([-0.001, 0.334, 0.667])
    out = opt.clean(w)
    assert out.tolist() == [0.0, 0.33, 0.67]


def test_rolling_index_is_window_end():
    df = _returns(n=70)
    out = opt.rolling(df, _rf(df), window=60)
    assert len(out) == 11
    assert out.index[0] == df.index[59]
    assert out.index[-1] == df.index[-1]
    assert list(out.columns) == list(df.columns)


def test_frontier_monotone_vol_above_gmvp():
    df = _returns()
    fr = opt.frontier(df, n_points=15)
    assert list(fr.columns) == ["ann_ret", "ann_vol"]
    assert len(fr) > 2
    assert fr["ann_ret"].is_monotonic_increasing
    w = opt.gmvp(df)
    gm_vol = np.sqrt(w.values @ df.cov().values @ w.values) * np.sqrt(12)
    assert (fr["ann_vol"] >= gm_vol - 1e-4).all()
    assert fr["ann_vol"].iloc[-1] > fr["ann_vol"].iloc[0]


def test_two_fund_min_var():
    r = opt.two_fund(er_s=0.10, sd_s=0.20, er_b=0.04, sd_b=0.10, cov_sb=0.0, rf=0.02)
    assert r["min_var_bond_w"] == pytest.approx(0.04 / 0.05)
    # excess: Eb=0.02, Es=0.08 -> (0.02*0.04)/(0.02*0.04+0.08*0.01)
    assert r["max_sharpe_bond_w"] == pytest.approx(0.0008 / 0.0016)


def test_two_fund_ok_has_no_reason():
    r = opt.two_fund(er_s=0.10, sd_s=0.20, er_b=0.04, sd_b=0.10, cov_sb=0.0, rf=0.02)
    assert r["max_sharpe_reason"] is None


def test_two_fund_bond_below_rf_gives_no_max_sharpe():
    # Eb=-0.05, Es=0.08: den = -0.05*0.04 + 0.08*0.01 = -0.0012 <= 0 -> Sharpe minimum
    r = opt.two_fund(er_s=0.10, sd_s=0.20, er_b=-0.03, sd_b=0.10, cov_sb=0.0, rf=0.02)
    assert r["max_sharpe_bond_w"] is None
    assert r["max_sharpe_reason"] == opt.TWO_FUND_NO_MAX
    assert r["min_var_bond_w"] == pytest.approx(0.04 / 0.05)


def test_two_fund_stock_below_rf_also_gives_no_max_sharpe():
    # Es=-0.05, Eb=0.01, equal vols, cov 0: den = 0.01*0.01 - 0.05*0.01 < 0
    r = opt.two_fund(er_s=-0.03, sd_s=0.10, er_b=0.03, sd_b=0.10, cov_sb=0.0, rf=0.02)
    assert r["max_sharpe_bond_w"] is None
    assert r["max_sharpe_reason"] == opt.TWO_FUND_NO_MAX


def test_two_fund_no_max_reason_names_neither_fund():
    msg = opt.TWO_FUND_NO_MAX
    assert "minimum-variance" in msg and "risk-free rate" in msg
    assert "bond fund" not in msg and "no positive-Sharpe" not in msg


def test_two_fund_near_zero_denominator_is_unstable():
    # Eb=0 and cov=sd_b^2 (minus a hair): den ~ 1e-16
    r = opt.two_fund(er_s=0.10, sd_s=0.20, er_b=0.02, sd_b=0.10, cov_sb=0.01 - 1e-15, rf=0.02)
    assert r["max_sharpe_bond_w"] is None
    assert "numerically unstable" in r["max_sharpe_reason"]


def test_check_cap_raises():
    with pytest.raises(ValueError, match="cap must be at least 1/N"):
        opt.check_cap(4, 0.2)
    opt.check_cap(4, 0.25)


class _Fail:
    success = False
    message = "forced"
    x = np.zeros(4)


def test_max_sharpe_raises_on_nonconvergence(monkeypatch):
    df = _returns()
    monkeypatch.setattr(opt.sco, "minimize", lambda *a, **k: _Fail())
    with pytest.raises(opt.OptimizationError, match="forced"):
        opt.max_sharpe(df, _rf(df))


def test_rolling_nan_row_for_failed_window(monkeypatch):
    df = _returns(n=63)
    real = opt.max_sharpe
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise opt.OptimizationError("boom")
        return real(*a, **k)

    monkeypatch.setattr(opt, "max_sharpe", flaky)
    out = opt.rolling(df, _rf(df), window=60)
    assert len(out) == 4
    assert out.iloc[1].isna().all()
    assert out.drop(out.index[1]).notna().all().all()
