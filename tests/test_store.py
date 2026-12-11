import datetime
import sqlite3
from dataclasses import replace

import pytest

from app.models import Entry
from app.store import Store

D = datetime.date


def buy(d=D(2025, 1, 2), t="AAPL"):
    return Entry(d, "BUY", ticker=t, shares=2, price=100.0, note="n", reason="r", thesis="th")


def test_creates_file_and_parent(tmp_path):
    p = tmp_path / "sub" / "t.db"
    Store(p)
    assert p.exists()


def test_add_list_get_roundtrip(tmp_path):
    s = Store(tmp_path / "t.db")
    i = s.add(buy())
    got = s.get(i)
    assert got == replace(buy(), id=i)
    assert s.get(999) is None
    dep = Entry(D(2025, 1, 1), "DEPOSIT", amount=500.0)
    j = s.add(dep)
    assert [e.id for e in s.list()] == [j, i]  # date order
    assert s.list()[0].ticker is None


def test_update_delete(tmp_path):
    s = Store(tmp_path / "t.db")
    i = s.add(buy())
    s.update(i, replace(buy(), shares=5))
    assert s.get(i).shares == 5
    s.delete(i)
    assert s.get(i) is None
    with pytest.raises(KeyError):
        s.update(i, buy())
    with pytest.raises(KeyError):
        s.delete(i)


def test_add_many_and_rollback(tmp_path):
    s = Store(tmp_path / "t.db")
    ids = s.add_many([buy(), buy(t="MSFT")])
    assert len(ids) == 2 and len(s.list()) == 2
    bad = Entry(D(2025, 1, 3), "BUY", ticker=object())  # type: ignore[arg-type]
    with pytest.raises(sqlite3.Error):
        s.add_many([buy(t="X"), bad])
    assert len(s.list()) == 2


def test_tags_and_targets(tmp_path):
    s = Store(tmp_path / "t.db")
    s.set_tag("AAPL", "Stock", "Large Cap")
    s.set_tag("AAPL", "Stock", "Mid Cap")
    assert s.tags() == {"AAPL": {"asset_type": "Stock", "cap_bucket": "Mid Cap"}}
    s.set_targets({"Large Cap": 0.6, "Bond": 0.4})
    s.set_targets({"Cash": 1.0})
    assert s.targets() == {"Cash": 1.0}
    with pytest.raises(ValueError):
        s.set_targets({"Crypto": 1.0})
    assert s.targets() == {"Cash": 1.0}
