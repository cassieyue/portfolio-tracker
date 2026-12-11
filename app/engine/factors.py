"""CAPM beta and Carhart 4-factor regression (percent units, as in class)."""
import pandas as pd
import statsmodels.formula.api as smf

MIN_CARHART_ROWS = 24
_FACTORS = ["MKTRF", "SMB", "HML", "UMD"]


def capm_beta(excess: pd.Series, mktrf: pd.Series) -> float:
    df = pd.concat([excess, mktrf], axis=1, join="inner").dropna()
    return float(df.iloc[:, 0].cov(df.iloc[:, 1]) / df.iloc[:, 1].var())


def carhart(excess: pd.Series, fac: pd.DataFrame) -> dict | None:
    """Regress excess returns on MKTRF, SMB, HML, UMD (both in percent).

    Rows are aligned on the common index; rows with NaN in any used column
    are dropped. Returns None with fewer than 24 usable rows.
    """
    df = fac[_FACTORS].mul(100).join(excess.mul(100).rename("ex"), how="inner").dropna()
    if len(df) < MIN_CARHART_ROWS:
        return None
    res = smf.ols("ex ~ MKTRF + SMB + HML + UMD", data=df).fit()
    out = {"alpha": float(res.params["Intercept"]), "alpha_p": float(res.pvalues["Intercept"])}
    for f in _FACTORS:
        out[f] = float(res.params[f])
        out[f + "_p"] = float(res.pvalues[f])
    out["adj_r2"] = float(res.rsquared_adj)
    out["n"] = int(len(df))
    return out
