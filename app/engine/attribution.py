"""Return contribution, Brinson attribution and ETF look-through sectors (pure functions)."""
import pandas as pd

BUCKETS = ["Equity", "Bonds", "Cash"]
FUND_SECTOR = "ETF/Fund"
NO_LOOK_THROUGH = "ETF/Fund (no look-through)"
_EQUITY_TARGETS = ("Large Cap", "Mid Cap", "Small Cap", "International", "Emerging Markets")


def contribution(weights: pd.Series, period_returns: pd.Series) -> tuple[pd.DataFrame, float]:
    df = pd.DataFrame({"weight": weights.astype(float)})
    df["return"] = period_returns.reindex(df.index).astype(float)
    df["contribution"] = df["weight"] * df["return"]
    df = df.sort_values("contribution", ascending=False)
    return df, float(df["contribution"].sum())


def bucket_of(ticker: str, tags: dict) -> str:
    if ticker == "CASH":
        return "Cash"
    asset_type = tags.get(ticker, {}).get("asset_type")
    if asset_type == "Bond":
        return "Bonds"
    if asset_type == "Cash":
        return "Cash"
    return "Equity"


def benchmark_weights(targets: dict[str, float]) -> dict[str, float]:
    equity = sum(targets.get(k, 0.0) for k in _EQUITY_TARGETS)
    raw = {"Equity": equity, "Bonds": targets.get("Bond", 0.0), "Cash": targets.get("Cash", 0.0)}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("No target allocation set")
    return {k: v / total for k, v in raw.items()}


def brinson(wp: dict, rp: dict, wb: dict, rb: dict) -> pd.DataFrame:
    """Brinson attribution over Equity/Bonds/Cash plus a TOTAL row.

    Missing buckets are treated as weight 0 / return 0. Weights wp and wb are
    normalized to sum to 1 (so the identity allocation+selection+interaction
    = Rp - Rb holds); ValueError if either sums to 0.
    """
    sp = sum(wp.get(b, 0.0) for b in BUCKETS)
    sb = sum(wb.get(b, 0.0) for b in BUCKETS)
    if sp == 0 or sb == 0:
        raise ValueError("Brinson weights must not sum to zero")
    rows = {b: {"wp": wp.get(b, 0.0) / sp, "wb": wb.get(b, 0.0) / sb,
                "rp": rp.get(b, 0.0), "rb": rb.get(b, 0.0)} for b in BUCKETS}
    df = pd.DataFrame.from_dict(rows, orient="index").astype(float)
    rb_total = float((df["wb"] * df["rb"]).sum())
    df["allocation"] = (df["wp"] - df["wb"]) * (df["rb"] - rb_total)
    df["selection"] = df["wb"] * (df["rp"] - df["rb"])
    df["interaction"] = (df["wp"] - df["wb"]) * (df["rp"] - df["rb"])
    df["total"] = df[["allocation", "selection", "interaction"]].sum(axis=1)
    total = df[["allocation", "selection", "interaction", "total"]].sum()
    total["wp"], total["wb"] = df["wp"].sum(), df["wb"].sum()
    total["rp"], total["rb"] = float((df["wp"] * df["rp"]).sum()), rb_total
    df.loc["TOTAL"] = total[df.columns]
    return df


def look_through(weights: pd.Series, meta: dict[str, dict], fund_sectors: dict[str, dict],
                 bond_tickers: frozenset[str] = frozenset()) -> pd.Series:
    out: dict[str, float] = {}
    for t, w in weights.items():
        if t == "CASH" or t in bond_tickers:
            continue
        sector = meta.get(t, {}).get("sector")
        if sector == FUND_SECTOR:
            fs = fund_sectors.get(t) or {}
            fsum = sum(fs.values())
            if fsum > 0:
                for s, fw in fs.items():
                    out[s] = out.get(s, 0.0) + w * fw / fsum
            else:
                out[NO_LOOK_THROUGH] = out.get(NO_LOOK_THROUGH, 0.0) + w
        else:
            key = sector or "Unknown"
            out[key] = out.get(key, 0.0) + w
    s = pd.Series(out, dtype=float)
    if s.sum() > 0:
        s = s / s.sum()
    return s.sort_values(ascending=False)
