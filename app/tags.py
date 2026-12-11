"""Default asset_type / cap_bucket tags inferred from market metadata."""
from __future__ import annotations

from app.engine.market import MarketDataError
from app.store import Store

ASSET_TYPES = ["Stock", "ETF", "Bond", "Cash", "Other"]
CAP_BUCKETS = ["Large Cap", "Mid Cap", "Small Cap", "International", "Emerging Markets",
               "Bond"]
FALLBACK = {"asset_type": "Other", "cap_bucket": "Large Cap"}
_INTL_WORDS = ("Foreign", "World", "International", "Global")


def infer_tag(ticker: str, meta: dict) -> dict:
    qt = (meta.get("quote_type") or "").upper()
    category = meta.get("category") or ""
    if qt == "EQUITY":
        asset_type = "Stock"
    elif qt in ("ETF", "MUTUALFUND"):
        asset_type = "Bond" if "bond" in category.lower() else "ETF"
    else:
        asset_type = "Other"

    if asset_type == "Bond":
        bucket = "Bond"
    elif "Emerging" in category:
        bucket = "Emerging Markets"
    elif ("." in ticker or (meta.get("country") or "") not in ("", "United States")
          or any(w in category for w in _INTL_WORDS)):
        bucket = "International"
    elif qt == "EQUITY":
        cap = meta.get("market_cap")
        bucket = ("Large Cap" if cap is None or cap >= 10e9
                  else "Mid Cap" if cap >= 2e9 else "Small Cap")
    elif "Small" in category:
        bucket = "Small Cap"
    elif "Mid" in category:
        bucket = "Mid Cap"
    else:
        bucket = "Large Cap"
    return {"asset_type": asset_type, "cap_bucket": bucket}


def ensure_tags(store: Store, market, tickers) -> dict[str, dict]:
    """Tag any ticker lacking one and return all tags. A metadata failure yields the
    fallback tag for this response only (not saved, so it is retried next time)."""
    tags = store.tags()
    for t in sorted(set(tickers) - set(tags)):
        try:
            tag = infer_tag(t, market.meta(t))
        except MarketDataError:
            tags[t] = dict(FALLBACK)
            continue
        store.set_tag(t, tag["asset_type"], tag["cap_bucket"])
        tags[t] = tag
    return tags
