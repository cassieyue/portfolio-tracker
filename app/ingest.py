from __future__ import annotations

import csv
import datetime
import io
import math
from typing import Callable

from app.models import Entry
from app.store import Store

TEMPLATE_CSV = ("date,ticker,side,shares,price,amount,note,reason,thesis\n"
                "2024-01-15,AAPL,BUY,10,185.50,,,,\n"
                "2024-01-02,,DEPOSIT,,,5000,,,\n")

_SIDES = {"buy": "BUY", "b": "BUY", "bought": "BUY",
          "sell": "SELL", "s": "SELL", "sold": "SELL",
          "deposit": "DEPOSIT", "withdraw": "WITHDRAW", "withdrawal": "WITHDRAW"}
_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y")
_KIND_ORDER = {"DEPOSIT": 0, "BUY": 1, "SELL": 2, "WITHDRAW": 3}
_EPS = 1e-9


def _parse_date(s: str) -> datetime.date:
    s = s.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Invalid date '{s}' (use YYYY-MM-DD or MM/DD/YYYY)")


def _parse_number(raw: str | None, name: str) -> float | None:
    s = (raw or "").replace("$", "").replace(",", "").replace(" ", "")
    if not s:
        return None
    if s.startswith("(") and s.endswith(")"):
        raise ValueError(f"{name.capitalize()} must be positive")
    try:
        v = float(s)
    except ValueError:
        raise ValueError(f"Invalid {name} '{raw}'") from None
    if not math.isfinite(v):
        raise ValueError(f"Invalid {name} '{raw}'")
    return v


def normalize_row(raw: dict[str, str]) -> Entry:
    def get(k: str) -> str:
        return (raw.get(k) or "").strip()

    if not get("date"):
        raise ValueError("Date is required")
    date = _parse_date(get("date"))
    kind = _SIDES.get(get("side").lower())
    if kind is None:
        raise ValueError(f"Unknown side '{get('side')}'")
    text = dict(note=get("note"), reason=get("reason"), thesis=get("thesis"))
    if kind in ("DEPOSIT", "WITHDRAW"):
        amount = _parse_number(raw.get("amount"), "amount")
        if amount is None:
            raise ValueError("Amount is required")
        return Entry(date, kind, amount=amount, **text)
    ticker = get("ticker").upper()
    if not ticker:
        raise ValueError("Ticker is required")
    shares = _parse_number(raw.get("shares"), "shares")
    price = _parse_number(raw.get("price"), "price")
    if shares is None:
        raise ValueError("Shares is required")
    if price is None:
        raise ValueError("Price is required")
    return Entry(date, kind, ticker, shares, price, **text)


def validate(existing: list[Entry], new: list[Entry], exists: Callable[[str], bool],
             today: datetime.date) -> list[str | None]:
    known: dict[str, bool] = {}

    def field_error(e: Entry) -> str | None:
        if e.kind in ("BUY", "SELL"):
            if not e.ticker:
                return "Ticker is required"
            if e.shares is None or not e.shares > 0:
                return "Shares must be positive"
            if e.price is None or not e.price > 0:
                return "Price must be positive"
        elif e.amount is None or not e.amount > 0:
            return "Amount must be positive"
        return None

    msgs: list[str | None] = [None] * len(new)
    for i, e in enumerate(new):
        msgs[i] = field_error(e)
        if msgs[i] is None and e.date > today:
            msgs[i] = "Date is in the future"
        if msgs[i] is None and e.kind in ("BUY", "SELL"):
            if e.ticker not in known:
                known[e.ticker] = exists(e.ticker)
            if not known[e.ticker]:
                msgs[i] = f"Unknown ticker {e.ticker}"

    # Replay existing + new in date order (same day: buys before sells), raw share sums.
    timeline = [(e, None) for e in existing] + [(e, i) for i, e in enumerate(new)]
    timeline.sort(key=lambda p: (p[0].date, _KIND_ORDER[p[0].kind]))
    held: dict[str, float] = {}
    for e, i in timeline:
        if e.kind not in ("BUY", "SELL") or not e.ticker or not e.shares:
            continue
        if i is not None and msgs[i] is not None:
            continue
        cur = held.get(e.ticker, 0.0)
        if e.kind == "BUY":
            held[e.ticker] = cur + e.shares
        elif i is not None and e.shares > cur + _EPS:
            msgs[i] = (f"Cannot sell {e.shares:g} {e.ticker} on {e.date}: "
                       f"only {cur:g} shares held")
        else:
            held[e.ticker] = cur - e.shares
    return msgs


def _to_dict(e: Entry) -> dict:
    return {"date": e.date.isoformat(), "kind": e.kind, "ticker": e.ticker,
            "shares": e.shares, "price": e.price, "amount": e.amount,
            "note": e.note, "reason": e.reason, "thesis": e.thesis}


def _from_dict(d: dict) -> Entry:
    return Entry(datetime.date.fromisoformat(d["date"]), d["kind"], d.get("ticker"),
                 d.get("shares"), d.get("price"), d.get("amount"),
                 d.get("note") or "", d.get("reason") or "", d.get("thesis") or "")


def _key(e: Entry) -> tuple:
    return (e.date, e.kind, e.ticker, e.shares, e.price, e.amount)


def preview(csv_text: str, existing: list[Entry], exists: Callable[[str], bool],
            today: datetime.date) -> list[dict]:
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("﻿")))
    if reader.fieldnames:
        reader.fieldnames = [(h or "").strip().lower() for h in reader.fieldnames]
    out: list[dict] = []
    parsed: list[tuple[int, Entry]] = []  # (index into out, entry)
    for raw in reader:
        vals = {k: v for k, v in raw.items() if k and isinstance(v, str)}
        if not any(v.strip() for v in vals.values()):
            continue
        item = {"row": len(out) + 1, "entry": None, "error": None, "duplicate": False}
        try:
            e = normalize_row(vals)
        except ValueError as ex:
            item["error"] = str(ex)
        else:
            item["entry"] = _to_dict(e)
            parsed.append((len(out), e))
        out.append(item)
    msgs = validate(existing, [e for _, e in parsed], exists, today)
    seen = {_key(e) for e in existing}
    for (idx, e), msg in zip(parsed, msgs):
        out[idx]["error"] = msg
        out[idx]["duplicate"] = _key(e) in seen
    return out


def commit(store: Store, rows: list[dict], import_duplicates: bool,
           exists: Callable[[str], bool], today: datetime.date) -> int:
    """Rows come from the browser: rebuild and re-validate; all-or-nothing."""
    problems: list[str] = []
    entries: list[Entry] = []
    for r in rows:
        n = r.get("row")
        if r.get("error"):
            problems.append(f"Row {n}: {r['error']}")
            continue
        try:
            e = _from_dict(r["entry"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"Row {n}: invalid entry")
            continue
        if r.get("duplicate") and not import_duplicates:
            continue
        entries.append(e)
    if not problems:
        msgs = validate(store.list(), entries, exists, today)
        problems = [f"{e.date} {e.kind} {e.ticker or ''}: {m}".replace("  ", " ")
                    for e, m in zip(entries, msgs) if m]
    if problems:
        shown = "; ".join(problems[:3])
        more = f" (+{len(problems) - 3} more)" if len(problems) > 3 else ""
        raise ValueError(f"Import refused, {len(problems)} error(s): {shown}{more}")
    if entries:
        store.add_many(entries)
    return len(entries)
