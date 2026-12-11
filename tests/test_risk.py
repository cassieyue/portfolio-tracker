import numpy as np
import pandas as pd

from app.engine.risk import avg_correlation, correlation, diversification_read, risk_contribution


def test_contributions_sum_to_one_sorted():
    cov = pd.DataFrame([[0.04, 0.01, 0], [0.01, 0.09, 0.02], [0, 0.02, 0.01]], index=list("ABC"), columns=list("ABC"))
    w = pd.Series([0.5, 0.3, 0.2], index=list("ABC"))
    rc = risk_contribution(w, cov)
    assert abs(rc.sum() - 1) < 1e-12
    assert list(rc) == sorted(rc, reverse=True)


def test_equal_weight_uncorrelated_equal_vol_equal_contrib():
    cov = pd.DataFrame(np.eye(4) * 0.04, index=list("ABCD"), columns=list("ABCD"))
    rc = risk_contribution(pd.Series(0.25, index=list("ABCD")), cov)
    assert np.allclose(rc, 0.25)


def test_correlation_and_avg():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(size=(50, 3)), columns=list("ABC"))
    c = correlation(r)
    assert c.shape == (3, 3) and np.allclose(np.diag(c), 1)
    off = [c.iloc[i, j] for i in range(3) for j in range(3) if i != j]
    assert abs(avg_correlation(c) - np.mean(off)) < 1e-12


def test_avg_correlation_single_asset_nan():
    assert np.isnan(avg_correlation(pd.DataFrame([[1.0]])))


def test_diversification_read():
    assert diversification_read(0.1) == "Strong"
    assert diversification_read(0.3) == "Moderate"
    assert diversification_read(0.6) == "Weak"
    assert diversification_read(0.2) == "Moderate"
    assert diversification_read(0.5) == "Moderate"


def test_diversification_read_nan_is_none():
    assert diversification_read(float("nan")) is None
