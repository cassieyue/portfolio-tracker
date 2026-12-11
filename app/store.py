from __future__ import annotations

import datetime
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from app.models import Entry

BUCKETS = ["Large Cap", "Mid Cap", "Small Cap", "International",
           "Emerging Markets", "Bond", "Cash"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries(
    id INTEGER PRIMARY KEY, date TEXT, kind TEXT, ticker TEXT, shares REAL,
    price REAL, amount REAL, note TEXT, reason TEXT, thesis TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS tags(ticker TEXT PRIMARY KEY, asset_type TEXT, cap_bucket TEXT);
CREATE TABLE IF NOT EXISTS targets(bucket TEXT PRIMARY KEY, weight REAL);
"""
_COLS = "date, kind, ticker, shares, price, amount, note, reason, thesis"


def _row(e: Entry) -> tuple:
    return (e.date.isoformat(), e.kind, e.ticker, e.shares, e.price, e.amount,
            e.note, e.reason, e.thesis)


def _entry(r: tuple) -> Entry:
    return Entry(datetime.date.fromisoformat(r[1]), r[2], r[3], r[4], r[5], r[6],
                 r[7], r[8], r[9], id=r[0])


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        # One connection per call: safe across threads. Commits/rolls back on exit.
        with closing(sqlite3.connect(self.path)) as c:
            with c:
                yield c

    @staticmethod
    def _insert(c: sqlite3.Connection, e: Entry) -> int:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cur = c.execute(
            f"INSERT INTO entries({_COLS}, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (*_row(e), now))
        return cur.lastrowid

    def add(self, e: Entry) -> int:
        with self._conn() as c:
            return self._insert(c, e)

    def add_many(self, es: list[Entry]) -> list[int]:
        with self._conn() as c:
            return [self._insert(c, e) for e in es]

    def list(self) -> list[Entry]:
        with self._conn() as c:
            rows = c.execute(f"SELECT id, {_COLS} FROM entries ORDER BY date, id").fetchall()
        return [_entry(r) for r in rows]

    def get(self, id: int) -> Entry | None:
        with self._conn() as c:
            r = c.execute(f"SELECT id, {_COLS} FROM entries WHERE id=?", (id,)).fetchone()
        return _entry(r) if r else None

    def update(self, id: int, e: Entry) -> None:
        sets = ", ".join(f"{k}=?" for k in _COLS.split(", "))
        with self._conn() as c:
            cur = c.execute(f"UPDATE entries SET {sets} WHERE id=?", (*_row(e), id))
            if cur.rowcount == 0:
                raise KeyError(id)

    def delete(self, id: int) -> None:
        with self._conn() as c:
            if c.execute("DELETE FROM entries WHERE id=?", (id,)).rowcount == 0:
                raise KeyError(id)

    def tags(self) -> dict[str, dict]:
        with self._conn() as c:
            rows = c.execute("SELECT ticker, asset_type, cap_bucket FROM tags").fetchall()
        return {t: {"asset_type": a, "cap_bucket": b} for t, a, b in rows}

    def set_tag(self, ticker: str, asset_type: str, cap_bucket: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO tags VALUES (?,?,?)",
                      (ticker, asset_type, cap_bucket))

    def targets(self) -> dict[str, float]:
        with self._conn() as c:
            return dict(c.execute("SELECT bucket, weight FROM targets").fetchall())

    def set_targets(self, d: dict[str, float]) -> None:
        bad = [k for k in d if k not in BUCKETS]
        if bad:
            raise ValueError(f"unknown buckets: {bad}")
        with self._conn() as c:
            c.execute("DELETE FROM targets")
            c.executemany("INSERT INTO targets VALUES (?,?)", list(d.items()))
