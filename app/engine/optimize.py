"""Historical portfolio optimizers (SLSQP, as in the course class)."""
import numpy as np
import pandas as pd
import scipy.optimize as sco

# Variances are ~1e-3, below SLSQP's default ftol; scaling keeps the minimizer, fixes early stops.
_SCALE = 1e4


class OptimizationError(ValueError):
    pass


def check_cap(n: int, cap: float) -> None:
    if cap < 1 / n - 1e-9:
        raise ValueError(f"cap must be at least 1/N = {1 / n:.4f}")


def neg_sharpe(w, returns: pd.DataFrame, rf: pd.Series, k: int = 12) -> float:
    ex = returns.values @ np.asarray(w) - rf.values
    ex = pd.Series(ex)
    return -(ex.mean() / ex.std()) * np.sqrt(k)


def _solve(fun, n, bounds, extra_constraints=(), name=None):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra_constraints]
    res = sco.minimize(fun, x0=np.full(n, 1 / n), bounds=bounds, constraints=cons)
    if name and not res.success:
        raise OptimizationError(f"{name} optimization did not converge: {res.message}")
    return res


def max_sharpe(returns, rf, cap: float = 1.0, allow_short: bool = False) -> pd.Series:
    n = returns.shape[1]
    if not allow_short:
        check_cap(n, cap)
    bounds = None if allow_short else [(0, cap)] * n
    res = _solve(lambda w: neg_sharpe(w, returns, rf), n, bounds, name="max-Sharpe")
    return pd.Series(res.x, index=returns.columns)


def gmvp(returns, cap: float = 1.0) -> pd.Series:
    n = returns.shape[1]
    check_cap(n, cap)
    cov = returns.cov().values
    res = _solve(lambda w: _SCALE * (w @ cov @ w), n, [(0, cap)] * n, name="GMVP")
    return pd.Series(res.x, index=returns.columns)


def clean(w: pd.Series) -> pd.Series:
    return w.clip(lower=0).round(2)


def rolling(returns, rf, window: int, cap: float = 1.0) -> pd.DataFrame:
    """Windowed max-Sharpe weights. A window whose solve fails gets a NaN row (no rebalance)."""
    rows = {}
    for end in range(window, len(returns) + 1):
        r = returns.iloc[end - window:end]
        try:
            w = clean(max_sharpe(r, rf.loc[r.index], cap=cap))
        except OptimizationError:
            w = pd.Series(np.nan, index=returns.columns)
        rows[returns.index[end - 1]] = w
    return pd.DataFrame.from_dict(rows, orient="index", columns=returns.columns)


def frontier(returns, n_points: int = 30, cap: float = 1.0, k: int = 12) -> pd.DataFrame:
    n = returns.shape[1]
    check_cap(n, cap)
    mu = returns.mean().values * k
    cov = returns.cov().values * k
    bounds = [(0, cap)] * n
    w0 = _solve(lambda w: _SCALE * (w @ cov @ w), n, bounds).x
    lo, hi = float(w0 @ mu), float(mu.max())
    rows = []
    for t in np.linspace(lo, hi, n_points):
        res = _solve(lambda w: _SCALE * (w @ cov @ w), n, bounds,
                     [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}])
        if res.success:
            rows.append((t, float(np.sqrt(res.x @ cov @ res.x))))
    return pd.DataFrame(rows, columns=["ann_ret", "ann_vol"])


TWO_FUND_NO_MAX = ("The minimum-variance stock/bond mix earns less than the risk-free rate "
                   "over this window, so the BKM formula lands on the lowest-Sharpe mix. The "
                   "best Sharpe here needs unlimited leverage or shorting, so no max-Sharpe "
                   "split is shown")
TWO_FUND_UNSTABLE = ("The max-Sharpe stock/bond split is numerically unstable over this window "
                     "(the two funds' excess returns are nearly proportional to their risk)")
_DEN_RTOL = 1e-9


def two_fund(er_s, sd_s, er_b, sd_b, cov_sb, rf) -> dict:
    """Annualized inputs. BKM Eq. 6.10 on excess returns; weights are for the bond fund.
    When the denominator is <= 0 the stationary point is the Sharpe minimum, and when it is
    ~0 the ratio is unstable: max_sharpe_bond_w is then None with max_sharpe_reason set."""
    es, eb = er_s - rf, er_b - rf
    num = eb * sd_s**2 - es * cov_sb
    den = eb * sd_s**2 + es * sd_b**2 - (eb + es) * cov_sb
    scale = abs(eb) * sd_s**2 + abs(es) * sd_b**2 + (abs(eb) + abs(es)) * abs(cov_sb)
    w, reason = None, None
    if abs(den) <= _DEN_RTOL * scale:
        reason = TWO_FUND_UNSTABLE
    elif den < 0:
        reason = TWO_FUND_NO_MAX
    else:
        w = num / den
    return {
        "max_sharpe_bond_w": w,
        "max_sharpe_reason": reason,
        "min_var_bond_w": (sd_s**2 - cov_sb) / (sd_s**2 + sd_b**2 - 2 * cov_sb),
    }
