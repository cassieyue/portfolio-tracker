"""FastAPI app: JSON routes over the store, CSV import, tags/targets, the My Portfolio
profile and the Weights Solver, plus the static frontend mounted at /."""
from __future__ import annotations

import dataclasses
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from typing import Callable, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel

from app import ingest
from app.engine import profile
from app.engine.jsonsafe import clean
from app.engine.ledger import current_weights
from app.engine.market import MarketDataError
from app.engine.solver import run_solver
from app.models import Entry, Kind
from app.store import BUCKETS, Store
from app.tags import ASSET_TYPES, CAP_BUCKETS, ensure_tags

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
NO_TRADES = "Add trades to use the solver"
NO_HOLDINGS = "No current holdings to optimize — the solver uses the stocks you hold today"
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]  # DNS-rebinding guard
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
# Scripts only from this server: no third-party code can run next to your trades.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
       "frame-ancestors 'none'")


def _same_origin(request: Request) -> bool:
    """False when a state-changing request plainly comes from another site."""
    if request.headers.get("sec-fetch-site") == "cross-site":
        return False
    origin = request.headers.get("origin")
    if origin is None:
        return True  # same-origin fetches from older browsers and non-browser clients
    host = urlsplit(origin).hostname
    return host in ALLOWED_HOSTS


class EntryIn(BaseModel):
    date: date
    kind: Kind
    ticker: str | None = None
    shares: float | None = None
    price: float | None = None
    amount: float | None = None
    note: str = ""
    reason: str = ""
    thesis: str = ""

    def to_entry(self, id: int | None = None) -> Entry:
        ticker = None
        if self.kind in ("BUY", "SELL"):
            ticker = (self.ticker or "").strip().upper() or None
        return Entry(self.date, self.kind, ticker, self.shares, self.price, self.amount,
                     self.note, self.reason, self.thesis, id=id)


class TagIn(BaseModel):
    asset_type: str
    cap_bucket: str


class CommitIn(BaseModel):
    rows: list
    import_duplicates: bool = False


def _entry_json(e: Entry) -> dict:
    return clean(dataclasses.asdict(e))


def _traded(entries: list[Entry]) -> set[str]:
    return {e.ticker for e in entries if e.kind in ("BUY", "SELL") and e.ticker}


def create_app(store: Store, market, today_fn: Callable[[], date] = date.today) -> FastAPI:
    app = FastAPI(title="Portfolio Tracker")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    @app.middleware("http")
    async def origin_guard(request: Request, call_next):
        if request.method not in SAFE_METHODS and not _same_origin(request):
            return JSONResponse({"detail": "Cross-site request refused"}, status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        return response
    api = APIRouter(prefix="/api")

    @app.exception_handler(MarketDataError)
    def market_error(request: Request, exc: MarketDataError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=503)

    def tags_for(entries: list[Entry]) -> dict[str, dict]:
        return ensure_tags(store, market, _traded(entries))

    def check_log(remaining: list[Entry]) -> None:
        """422 if the remaining log would contain an infeasible sell."""
        errors = [m for m in ingest.validate([], remaining, lambda t: True, today_fn()) if m]
        if errors:
            raise HTTPException(422, f"Change would break a later entry: {errors[0]}")

    def validate_one(existing: list[Entry], e: Entry) -> None:
        msg = ingest.validate(existing, [e], market.ticker_exists, today_fn())[0]
        if msg:
            raise HTTPException(422, msg)

    def others(id: int) -> list[Entry]:
        entries = store.list()
        if not any(e.id == id for e in entries):
            raise HTTPException(404, f"Entry {id} not found")
        return [e for e in entries if e.id != id]

    # --- entries ---
    @api.get("/entries")
    def list_entries():
        return [_entry_json(e) for e in store.list()]

    @api.post("/entries")
    def add_entry(body: EntryIn):
        e = body.to_entry()
        existing = store.list()
        validate_one(existing, e)
        new_id = store.add(e)
        tags_for([e])
        return _entry_json(dataclasses.replace(e, id=new_id))

    @api.put("/entries/{id}")
    def update_entry(id: int, body: EntryIn):
        rest = others(id)
        e = body.to_entry(id)
        validate_one(rest, e)
        check_log(rest + [e])
        store.update(id, e)
        tags_for([e])
        return _entry_json(e)

    @api.delete("/entries/{id}")
    def delete_entry(id: int):
        rest = others(id)
        check_log(rest)
        store.delete(id)
        return {"ok": True}

    # --- CSV import ---
    @api.get("/template.csv")
    def template():
        return Response(ingest.TEMPLATE_CSV, media_type="text/csv", headers={
            "Content-Disposition": 'attachment; filename="trades_template.csv"'})

    @api.post("/import/preview")
    def import_preview(file: UploadFile):
        try:
            text = file.file.read().decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(422, "File is not UTF-8 text") from None
        rows = ingest.preview(text, store.list(), market.ticker_exists, today_fn())
        return clean({"rows": rows})

    @api.post("/import/commit")
    def import_commit(body: CommitIn):
        try:
            added = ingest.commit(store, body.rows, body.import_duplicates,
                                  market.ticker_exists, today_fn())
        except ValueError as ex:
            raise HTTPException(422, str(ex)) from None
        tags_for(store.list())
        return {"added": added}

    # --- holdings, tags, targets ---
    @api.get("/holdings")
    def holdings():
        entries = store.list()
        if not entries:
            return {"holdings": []}
        tags = tags_for(entries)
        h = profile.market_inputs(entries, market, today_fn())["holdings"]
        records = h.reset_index().to_dict("records")
        for r in records:
            tag = ({"asset_type": "Cash", "cap_bucket": "Cash"} if r["ticker"] == "CASH"
                   else tags.get(r["ticker"], {"asset_type": None, "cap_bucket": None}))
            r.update(tag)
        return clean({"holdings": records})

    @api.get("/tags")
    def get_tags():
        return tags_for(store.list())

    @api.put("/tags/{ticker}")
    def put_tag(ticker: str, body: TagIn):
        if body.asset_type not in ASSET_TYPES:
            raise HTTPException(422, f"asset_type must be one of {', '.join(ASSET_TYPES)}")
        if body.cap_bucket not in CAP_BUCKETS:
            raise HTTPException(422, f"cap_bucket must be one of {', '.join(CAP_BUCKETS)}")
        ticker = ticker.strip().upper()
        store.set_tag(ticker, body.asset_type, body.cap_bucket)
        return {"ticker": ticker, "asset_type": body.asset_type, "cap_bucket": body.cap_bucket}

    @api.get("/targets")
    def get_targets():
        return store.targets()

    @api.put("/targets")
    def put_targets(body: dict[str, float]):
        bad = [k for k in body if k not in BUCKETS]
        if bad:
            raise HTTPException(422, f"Unknown buckets: {', '.join(bad)}")
        if any(not 0 <= v <= 1 for v in body.values()):
            raise HTTPException(422, "Each target must be between 0% and 100%")
        if body and not 0.99 <= sum(body.values()) <= 1.01:
            raise HTTPException(422, f"Targets must sum to 100% (got {sum(body.values()):.2%})")
        store.set_targets(body)
        return body

    # --- analytics ---
    @api.get("/profile")
    def get_profile(freq: Literal["M", "W"] = "M", start: date | None = None):
        entries = store.list()
        tags = tags_for(entries)
        return profile.build_profile(entries, market, tags, store.targets(), freq, start,
                                     today_fn())

    @api.get("/solver")
    def get_solver(years: int = Query(10, ge=3, le=30),
                   cap: float | None = Query(None, gt=0, le=1),
                   window: int = Query(60, ge=12, le=120)):
        entries = store.list()
        if not entries:
            return {"error": NO_TRADES}
        today = today_fn()
        tags = tags_for(entries)
        h = profile.market_inputs(entries, market, today)["holdings"]
        tickers = [t for t in h.index if t != "CASH"]
        if not tickers:
            return {"error": NO_HOLDINGS}
        current = current_weights(h)
        start = today - timedelta(days=years * 365)
        last = profile.last_complete_period(today, "M")
        returns = market.returns(tickers, start, today, "M")
        factors = market.factors(start, today, "M")
        spy = market.returns(["SPY"], start, today, "M")["SPY"]
        sectors = {t: profile.safe_meta(market, t).get("sector") for t in tickers}
        bonds = [t for t in tickers if tags.get(t, {}).get("asset_type") == "Bond"]
        return clean(run_solver(returns[returns.index <= last][tickers],
                                factors[factors.index <= last], spy[spy.index <= last],
                                current, sectors, cap=cap, window=window,
                                bond_tickers=bonds))

    @api.post("/refresh")
    def refresh():
        market.refresh()
        return {"ok": True}

    app.include_router(api)
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app
