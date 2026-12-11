import numpy as np
import pandas as pd

from app.engine.factors import capm_beta, carhart


def _fac(n=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2020-01", periods=n, freq="M")
    return pd.DataFrame(rng.normal(0, 0.04, (n, 4)), index=idx, columns=["MKTRF", "SMB", "HML", "UMD"])


def test_carhart_recovers_known_betas():
    fac = _fac()
    rng = np.random.default_rng(1)
    ex = (0.005 + 1.2 * fac["MKTRF"] + 0.3 * fac["SMB"]) + rng.normal(0, 0.001, len(fac))
    res = carhart(ex, fac)
    assert res["n"] == 60
    assert abs(res["alpha"] - 0.5) < 0.05
    assert abs(res["MKTRF"] - 1.2) < 0.05
    assert abs(res["SMB"] - 0.3) < 0.05
    assert abs(res["HML"]) < 0.05
    assert abs(res["UMD"]) < 0.05
    assert set(res) == {"alpha", "alpha_p", "MKTRF", "MKTRF_p", "SMB", "SMB_p",
                        "HML", "HML_p", "UMD", "UMD_p", "adj_r2", "n"}


def test_carhart_none_with_23_rows():
    fac = _fac(23)
    assert carhart(fac["MKTRF"] * 1.1, fac) is None


def test_carhart_drops_nan_rows():
    fac = _fac(30)
    fac.iloc[-10:, 1:] = np.nan  # stand-in months
    assert carhart(fac["MKTRF"] * 1.1 + 0.001, fac) is None
    fac2 = _fac(40)
    fac2.iloc[-10:, 1:] = np.nan
    assert carhart(fac2["MKTRF"] * 1.1 + 0.001 * np.arange(40) % 3, fac2)["n"] == 30


def test_capm_beta_is_cov_over_var():
    fac = _fac()
    rng = np.random.default_rng(2)
    ex = 0.9 * fac["MKTRF"] + rng.normal(0, 0.01, len(fac))
    assert abs(capm_beta(ex, fac["MKTRF"]) - ex.cov(fac["MKTRF"]) / fac["MKTRF"].var()) < 1e-12


def test_capm_beta_uses_overlapping_rows_only():
    fac = _fac(40)
    rng = np.random.default_rng(3)
    ex = (0.9 * fac["MKTRF"] + rng.normal(0, 0.01, 40)).iloc[10:]
    sub = fac["MKTRF"].iloc[10:]
    assert abs(capm_beta(ex, fac["MKTRF"]) - ex.cov(sub) / sub.var()) < 1e-12
