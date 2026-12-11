"""Portfolio metrics on simple period returns. `k` = periods per year (12 monthly, 52 weekly)."""
import numpy as np
import pandas as pd

_EPS = 1e-12


def total_return(r):
    return (1 + r).prod() - 1


def ann_return(r, k):
    return (1 + r).prod() ** (k / len(r)) - 1


def ann_mean(r, k):
    return r.mean() * k


def ann_vol(r, k):
    return r.std() * np.sqrt(k)


def sharpe(r, rf, k):
    ex = r - rf
    return (ex.mean() / ex.std()) * np.sqrt(k)


def max_drawdown(r):
    v = (1 + r).cumprod()
    return (v / v.cummax() - 1).min()


def beta(r: pd.Series, bench: pd.Series) -> float:
    df = pd.concat([r, bench], axis=1, join="inner").dropna()
    return float(df.iloc[:, 0].cov(df.iloc[:, 1]) / df.iloc[:, 1].var())


def treynor(r, rf, bench, k) -> float | None:
    b = beta(r, bench)
    if not np.isfinite(b) or abs(b) < _EPS:
        return None
    return float((ann_mean(r, k) - ann_mean(rf, k)) / b)


def tracking_error(r, bench, k):
    return (r - bench).std() * np.sqrt(k)


def information_ratio(r, bench, k) -> float | None:
    te = tracking_error(r, bench, k)
    if not np.isfinite(te) or te < _EPS:
        return None
    return float((ann_mean(r, k) - ann_mean(bench, k)) / te)


def performance_table(portfolios: pd.DataFrame, rf: pd.Series, k: int) -> pd.DataFrame:
    rows = {
        name: {
            "Total_Return": total_return(col),
            "Ann_Volatility": ann_vol(col, k),
            "Sharpe_Ratio": sharpe(col, rf, k),
            "Max_Drawdown": max_drawdown(col),
        }
        for name, col in portfolios.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")[
        ["Total_Return", "Ann_Volatility", "Sharpe_Ratio", "Max_Drawdown"]
    ]


def concentration(weights: pd.Series) -> dict:
    w = weights.sort_values(ascending=False)
    hhi = float((w ** 2).sum())
    return {
        "hhi": hhi,
        "effective_n": 1 / hhi,
        "largest_ticker": w.index[0],
        "largest_weight": float(w.iloc[0]),
        "top5": float(w.iloc[:5].sum()),
        "top10": float(w.iloc[:10].sum()),
    }


def turnover(targets: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    t = targets.div(targets.sum(axis=1), axis=0)
    drift = t.shift(1) * (1 + returns.reindex(t.index).shift(1))
    drift = drift.div(drift.sum(axis=1), axis=0)
    return (t - drift).abs().sum(axis=1).iloc[1:]
