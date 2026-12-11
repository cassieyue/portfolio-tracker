"""Weights Solver page payload: the Final Project strategies (NOBD, BD, rolling, EW, MKT)
plus GMVP, frontier/CAL and a two-fund stock/bond split, on the current holdings with a
train/test split. Errors come back as {"error": ...}, never as exceptions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.engine import metrics as M
from app.engine import optimize
from app.engine.factors import carhart
from app.engine.jsonsafe import clean

K = 12
MIN_MONTHS = 24
MIN_ROLL = 36
DISCLAIMER = ("Historical optimization for learning purposes — not investment advice. "
              "Past optimal weights are not predictions.")
NOTE_ROLL_EW = "Some rolling months fell back to equal weight"
NOTE_TWO_FUND = "Stock/bond split unavailable: optimizer did not converge"
COLUMN_ORDER = ["YOURS", "NOBD", "BD", "GMVP", "ROLL_NOBD", "ROLL_BD", "EW"]


def _period(idx) -> dict:
    return {"start": idx[0], "end": idx[-1]}


def _fit_static(r: pd.DataFrame, rf: pd.Series, cap: float) -> dict[str, pd.Series]:
    """NOBD (cap 1), BD (cap), GMVP (cap), cleaned (clipped at 0, rounded to 2 dp)."""
    return {
        "NOBD": optimize.clean(optimize.max_sharpe(r, rf, cap=1.0)),
        "BD": optimize.clean(optimize.max_sharpe(r, rf, cap=cap)),
        "GMVP": optimize.clean(optimize.gmvp(r, cap=cap)),
    }


def _rolling(common, tickers, rf, w_eff, cap, test_idx, ew, notes) -> dict[str, pd.DataFrame]:
    """Rolling weights over the full history, applied next month, sliced to test."""
    out, fell_back = {}, False
    for name, c in (("ROLL_NOBD", 1.0), ("ROLL_BD", cap)):
        W = optimize.rolling(common[tickers], rf, w_eff, c).ffill().shift(1).reindex(test_idx)
        missing = W.isna().any(axis=1)
        if missing.any():
            fell_back = True
            W.loc[missing] = ew.values
        out[name] = W
    if fell_back:
        notes.append(NOTE_ROLL_EW)
    return out


def _point(label, w: pd.Series, mu: pd.Series, cov: pd.DataFrame) -> dict:
    w = w.reindex(mu.index).fillna(0.0)
    return {"label": label, "ann_ret": float(w @ mu), "ann_vol": float(np.sqrt(w @ cov @ w))}


def _two_fund(window, current, bonds, rf_ann, notes) -> dict | None:
    equities = [t for t in current.index if t not in bonds]
    if not bonds or not equities:
        return None
    if len(equities) == 1:
        ws = pd.Series(1.0, index=equities)
    else:
        try:
            ws = optimize.clean(optimize.max_sharpe(window[equities], window["RF"], cap=1.0))
        except optimize.OptimizationError:
            notes.append(NOTE_TWO_FUND)
            return None
    wb = current[bonds] / current[bonds].sum()
    s, b = window[equities].dot(ws), window[bonds].dot(wb)
    res = optimize.two_fund(s.mean() * K, M.ann_vol(s, K), b.mean() * K, M.ann_vol(b, K),
                            s.cov(b) * K, rf_ann)
    return {**res, "stock_weights": ws.to_dict(), "bond_weights": wb.to_dict(),
            "stock_ann_ret": s.mean() * K, "stock_ann_vol": M.ann_vol(s, K),
            "bond_ann_ret": b.mean() * K, "bond_ann_vol": M.ann_vol(b, K), "rf": rf_ann}


def run_solver(returns: pd.DataFrame, factors: pd.DataFrame, spy: pd.Series,
               current: pd.Series, sectors: dict[str, str], cap: float | None = None,
               window: int = 60, bond_tickers: list[str] = []) -> dict:
    tickers = list(current.index)
    if set(returns.columns) != set(tickers):
        raise ValueError("returns columns must equal the current holdings")
    n_assets = len(tickers)
    if n_assets < 2:
        return {"error": "Need at least 2 holdings to optimize"}
    cap = round(max(0.25, 1.5 / n_assets), 2) if cap is None else cap
    try:
        optimize.check_cap(n_assets, cap)
    except ValueError as e:
        return {"error": str(e)}

    current = current / current.sum()
    common = (returns[tickers].dropna()
              .join(factors[["RF"]].dropna(), how="inner")
              .join(spy.rename("_SPY").dropna(), how="inner"))
    n = len(common)
    if n < MIN_MONTHS:
        return {"error": f"Need at least {MIN_MONTHS} months of shared price history (have {n})"}

    notes: list[str] = []
    rf = common["RF"]
    train, test = common.iloc[: n // 2], common.iloc[n // 2:]
    w_eff = min(window, len(train))
    recent = common.iloc[-w_eff:]
    ew = pd.Series(1 / n_assets, index=tickers)
    try:
        static = _fit_static(train[tickers], train["RF"], cap)
        today = _fit_static(recent[tickers], recent["RF"], cap)
    except optimize.OptimizationError as e:
        return {"error": f"Optimizer did not converge: {e}"}

    # Weight targets per strategy over the test period (one row per month).
    fixed = {"YOURS": current, **static, "EW": ew}
    targets = {k: pd.DataFrame([w.values] * len(test), index=test.index, columns=tickers)
               for k, w in fixed.items()}
    if w_eff < MIN_ROLL:
        why = (f"the rolling window is {window} months" if window < MIN_ROLL
               else f"the training half has only {len(train)} months")
        notes.append(f"Rolling strategies omitted: {why} (need at least {MIN_ROLL})")
    else:
        targets.update(_rolling(common, tickers, rf, w_eff, cap, test.index, ew, notes))
    names = [c for c in COLUMN_ORDER if c in targets]

    r_test = test[tickers]
    port = pd.DataFrame({k: (r_test * targets[k]).sum(axis=1) for k in names})
    port["EW"] = r_test.mean(axis=1)
    port["YOURS"] = r_test.dot(current)
    fac_test = factors.reindex(test.index)
    port["MKT"] = fac_test["MKTRF"] + fac_test["RF"]

    avg_w = {k: targets[k].mean() for k in names}  # constant for static; time-avg for ROLL
    train_fit = f"train {train.index[0].date()}–{train.index[-1].date()} (in-sample fit)"
    fit = {"YOURS": "fixed", "EW": "fixed", "NOBD": train_fit, "BD": train_fit,
           "GMVP": train_fit, "ROLL_NOBD": "rolling, applied next month",
           "ROLL_BD": "rolling, applied next month"}

    perf = M.performance_table(port, test["RF"], K).rename_axis("strategy").reset_index()
    perf["sample"] = "out-of-sample"

    sector_of = pd.Series({t: sectors.get(t) or "Unknown" for t in tickers})
    excess = port.drop(columns="MKT").sub(test["RF"], axis=0)

    mu, cov = recent[tickers].mean() * K, recent[tickers].cov() * K
    rf_ann = float(recent["RF"].mean() * K)
    nobd_pt = _point("NOBD", today["NOBD"], mu, cov)
    sr = (nobd_pt["ann_ret"] - rf_ann) / nobd_pt["ann_vol"]
    v_end = 1.5 * nobd_pt["ann_vol"]
    points = [nobd_pt, _point("GMVP", today["GMVP"], mu, cov), _point("YOURS", current, mu, cov),
              _point("EW", ew, mu, cov)]
    points += [_point(t, pd.Series({t: 1.0}), mu, cov) for t in tickers]

    bonds = [t for t in tickers if t in set(bond_tickers)]
    two_fund = _two_fund(recent, current, bonds, rf_ann, notes)
    return clean({
        "weights": {"tickers": tickers,
                    "columns": [{"name": k, "fit": fit[k], "values": avg_w[k].tolist()}
                                for k in names]},
        "today": {**{k: w.to_dict() for k, w in today.items()}, "window": _period(recent.index)},
        "cumulative": {"dates": list(test.index),
                       **{k: ((1 + port[k]).cumprod() - 1).tolist() for k in port}},
        "performance": perf.to_dict("records"),
        "sector_weights": {k: avg_w[k].groupby(sector_of).sum().to_dict() for k in names},
        "turnover": {k: float(M.turnover(targets[k], r_test).mean()) for k in names},
        "carhart": {k: carhart(excess[k], fac_test) for k in names},
        "assets": [{"ticker": t, "ann_mean": common[t].mean() * K,
                    "ann_vol": M.ann_vol(common[t], K),
                    "beta_spy": M.beta(common[t], common["_SPY"])}
                   for t in tickers],
        "frontier": optimize.frontier(recent[tickers], cap=1.0, k=K).to_dict("records"),
        "points": points,
        "cal": [{"ann_vol": 0.0, "ann_ret": rf_ann},
                {"ann_vol": v_end, "ann_ret": rf_ann + v_end * sr}],
        "two_fund": two_fund,
        "train_period": _period(train.index),
        "test_period": _period(test.index),
        "cap": cap,
        "window": w_eff,
        "notes": notes,
        "disclaimer": DISCLAIMER,
    })
