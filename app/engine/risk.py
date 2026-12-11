"""Risk decomposition: contributions, correlation, diversification read."""
import numpy as np
import pandas as pd


def risk_contribution(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of portfolio variance from each holding; sums to 1, sorted descending."""
    mc = cov.loc[w.index, w.index] @ w
    return (w * mc / (w @ mc)).sort_values(ascending=False)


def correlation(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def avg_correlation(corr: pd.DataFrame) -> float:
    """Mean of off-diagonal entries; NaN for a 1x1 matrix (no pairs)."""
    n = len(corr)
    if n < 2:
        return float("nan")
    m = corr.to_numpy()
    return float((m.sum() - np.trace(m)) / (n * (n - 1)))


def diversification_read(avg: float) -> str | None:
    """Strong/Moderate/Weak; None when avg is NaN (e.g. single holding)."""
    if np.isnan(avg):
        return None
    if avg < 0.2:
        return "Strong"
    if avg <= 0.5:
        return "Moderate"
    return "Weak"
