import datetime

import pytest

from app.ingest import TEMPLATE_CSV, commit, normalize_row, preview, validate
from app.models import Entry
from app.store import Store

D = datetime.date
TODAY = D(2026, 12, 11)
KNOWN = {"AAPL", "MSFT", "0700.HK"}


def exists(t):
    return t in KNOWN


def buy(d, t="AAPL", sh=10, px=100.0):
    return Entry(d, "BUY", t, sh, px)


def sell(d, t="AAPL", sh=10, px=100.0):
    return Entry(d, "SELL", t, sh, px)


HDR = "date,ticker,side,shares,price\n"


# ---- normalize_row
def test_normalize_messy_row():
    e = normalize_row({"date": "01/15/2024", "ticker": " aapl ", "side": "Bought",
                       "shares": "10", "price": "$1,234.50"})
    assert e == Entry(D(2024, 1, 15), "BUY", "AAPL", 10.0, 1234.50)


@pytest.mark.parametrize("raw,exp", [("2024-01-15", D(2024, 1, 15)),
                                     ("1/5/24", D(2024, 1, 5)),
                                     ("01/15/2024", D(2024, 1, 15))])
def test_date_formats(raw, exp):
    e = normalize_row({"date": raw, "side": "deposit", "amount": "5"})
    assert e.date == exp


def test_invalid_date_message_lists_all_formats():
    with pytest.raises(ValueError) as ex:
        normalize_row({"date": "15.01.2024", "side": "deposit", "amount": "5"})
    assert str(ex.value) == ("Invalid date '15.01.2024' "
                             "(use YYYY-MM-DD, MM/DD/YYYY, M/D/YYYY or M/D/YY)")


@pytest.mark.parametrize("raw,kind", [("b", "BUY"), ("S", "SELL"), ("sold", "SELL"),
                                      ("Withdrawal", "WITHDRAW"), ("withdraw", "WITHDRAW")])
def test_side_map(raw, kind):
    r = {"date": "2024-01-01", "ticker": "A", "side": raw, "shares": "1", "price": "1",
         "amount": "5"}
    assert normalize_row(r).kind == kind


def test_deposit_ignores_ticker_and_requires_amount():
    e = normalize_row({"date": "2024-01-02", "ticker": "AAPL", "side": "DEPOSIT",
                       "amount": "5,000"})
    assert e.ticker is None and e.amount == 5000.0
    with pytest.raises(ValueError, match="(?i)amount"):
        normalize_row({"date": "2024-01-02", "side": "DEPOSIT"})


def test_buy_ignores_amount_and_requires_fields():
    e = normalize_row({"date": "2024-01-02", "ticker": "x.hk", "side": "buy",
                       "shares": "1", "price": "2", "amount": "99"})
    assert e.amount is None and e.ticker == "X.HK"
    with pytest.raises(ValueError, match="(?i)ticker"):
        normalize_row({"date": "2024-01-02", "side": "buy", "shares": "1", "price": "2"})


@pytest.mark.parametrize("raw", [
    {"date": "nope", "side": "buy"},
    {"date": "2024-01-02", "side": "hold"},
    {"date": "2024-01-02", "ticker": "A", "side": "buy", "shares": "abc", "price": "1"},
])
def test_normalize_errors(raw):
    with pytest.raises(ValueError):
        normalize_row(raw)


def test_parenthesized_negative_is_error():
    with pytest.raises(ValueError, match="must be positive"):
        normalize_row({"date": "2024-01-02", "side": "deposit", "amount": "(1,234.50)"})


# ---- validate
def test_validate_ok_and_future_and_unknown():
    msgs = validate([], [buy(D(2024, 1, 2)), buy(D(2027, 1, 1)), buy(D(2024, 1, 2), "ZZZ")],
                    exists, TODAY)
    assert msgs == [None, "Date is in the future", "Unknown ticker ZZZ"]


def test_validate_exists_called_once_per_ticker():
    calls = []

    def ex(t):
        calls.append(t)
        return True

    validate([], [buy(D(2024, 1, 2)), buy(D(2024, 1, 3)), sell(D(2024, 1, 4), sh=1)], ex, TODAY)
    assert calls == ["AAPL"]


def test_validate_field_rules():
    msgs = validate([], [Entry(D(2024, 1, 2), "BUY", "AAPL", 0, 1),
                         Entry(D(2024, 1, 2), "BUY", "AAPL", 1, -1),
                         Entry(D(2024, 1, 2), "DEPOSIT", amount=0),
                         Entry(D(2024, 1, 2), "WITHDRAW", amount=10)], exists, TODAY)
    assert all(m for m in msgs[:3]) and msgs[3] is None


def test_sell_order_in_file_does_not_matter():
    new = [sell(D(2024, 2, 1)), buy(D(2024, 1, 1))]
    assert validate([], new, exists, TODAY) == [None, None]


def test_sell_exceeding_holdings():
    msgs = validate([buy(D(2024, 1, 1))], [sell(D(2024, 2, 1), sh=15)], exists, TODAY)
    assert msgs == ["Cannot sell 15 AAPL on 2024-02-01: only 10 shares held"]


def test_sell_before_buy_fails_and_same_day_buy_first():
    assert validate([], [sell(D(2024, 1, 1)), buy(D(2024, 1, 2))], exists, TODAY)[0]
    assert validate([], [sell(D(2024, 1, 1)), buy(D(2024, 1, 1))], exists, TODAY) == [None, None]


# ---- preview
def test_template_previews_clean():
    rows = preview(TEMPLATE_CSV, [], lambda t: True, TODAY)
    assert [r["error"] for r in rows] == [None, None]
    assert rows[0]["entry"]["date"] == "2024-01-15"


def test_preview_messy_csv_no_error():
    csv = HDR + '01/15/2024," aapl ",Bought,10,"$1,234.50"\n'
    [r] = preview(csv, [], exists, TODAY)
    assert r["error"] is None and r["row"] == 1 and not r["duplicate"]
    assert r["entry"] == {"date": "2024-01-15", "kind": "BUY", "ticker": "AAPL", "shares": 10.0,
                          "price": 1234.5, "amount": None, "note": "", "reason": "",
                          "thesis": ""}


def test_preview_sell_above_buy_in_file_passes_and_overdraw_fails():
    csv = HDR + "2024-02-01,AAPL,SELL,10,110\n2024-01-01,AAPL,BUY,10,100\n"
    assert [r["error"] for r in preview(csv, [], exists, TODAY)] == [None, None]
    csv = HDR + "2024-02-01,AAPL,SELL,15,110\n2024-01-01,AAPL,BUY,10,100\n"
    rows = preview(csv, [], exists, TODAY)
    assert "only 10 shares held" in rows[0]["error"] and rows[1]["error"] is None


def test_preview_row_errors_do_not_abort_and_blank_lines_skipped():
    csv = HDR + "bad,AAPL,BUY,1,1\n\n2024-01-01,AAPL,BUY,1,1\n"
    rows = preview(csv, [], exists, TODAY)
    assert rows[0]["entry"] is None and rows[0]["error"]
    assert rows[1]["row"] == 2 and rows[1]["error"] is None


def test_preview_headers_case_and_optional_columns():
    csv = " Date ,Ticker,SIDE,Shares,Price,Note,Reason,Thesis\n2024-01-01,AAPL,buy,1,1,n,r,t\n"
    [r] = preview(csv, [], exists, TODAY)
    assert r["entry"]["note"] == "n" and r["entry"]["thesis"] == "t"


def test_preview_flags_duplicate():
    csv = HDR + "2024-01-01,AAPL,BUY,10,100\n"
    [r] = preview(csv, [buy(D(2024, 1, 1))], exists, TODAY)
    assert r["duplicate"] is True and r["error"] is None


# ---- commit
def make(tmp_path):
    return Store(tmp_path / "t.db")


def test_commit_all_or_nothing(tmp_path):
    s = make(tmp_path)
    rows = preview(HDR + "2024-01-01,AAPL,BUY,1,1\nbad,AAPL,BUY,1,1\n", [], exists, TODAY)
    with pytest.raises(ValueError):
        commit(s, rows, False, exists, TODAY)
    assert s.list() == []


def test_commit_adds_and_skips_duplicates(tmp_path):
    s = make(tmp_path)
    s.add(buy(D(2024, 1, 1)))
    csv = HDR + "2024-01-01,AAPL,BUY,10,100\n2024-01-02,MSFT,BUY,1,1\n"
    rows = preview(csv, s.list(), exists, TODAY)
    assert commit(s, rows, False, exists, TODAY) == 1
    assert len(s.list()) == 2
    assert commit(s, preview(csv, s.list(), exists, TODAY), True, exists, TODAY) == 2
    assert len(s.list()) == 4


def test_commit_revalidates_tampered_rows(tmp_path):
    s = make(tmp_path)
    rows = preview(HDR + "2024-01-01,AAPL,BUY,1,1\n", [], exists, TODAY)
    rows[0]["entry"]["date"] = "2099-01-01"
    with pytest.raises(ValueError, match="future"):
        commit(s, rows, False, exists, TODAY)
    rows[0]["entry"]["date"] = "garbage"
    with pytest.raises(ValueError):
        commit(s, rows, False, exists, TODAY)
    assert s.list() == []


@pytest.mark.parametrize("field,val", [("kind", "FOO"), ("shares", "5"), ("shares", float("inf")),
                                       ("price", float("nan")), ("shares", True)])
def test_commit_rejects_tampered_fields(tmp_path, field, val):
    s = make(tmp_path)
    rows = preview(HDR + "2024-01-01,AAPL,BUY,1,1\n", [], exists, TODAY)
    rows[0]["entry"][field] = val
    with pytest.raises(ValueError):
        commit(s, rows, False, exists, TODAY)
    assert s.list() == []


def test_commit_rejects_non_dict_rows(tmp_path):
    s = make(tmp_path)
    for bad in ["x", None, {"row": 1, "entry": "x"}, {"row": 1}]:
        with pytest.raises(ValueError):
            commit(s, [bad], False, exists, TODAY)


def test_commit_oversell_against_store(tmp_path):
    s = make(tmp_path)
    s.add(buy(D(2024, 1, 1)))
    rows = preview(HDR + "2024-02-01,AAPL,SELL,10,1\n", s.list(), exists, TODAY)
    assert rows[0]["error"] is None
    s.delete(s.list()[0].id)
    s.add(buy(D(2024, 1, 1), sh=5))
    with pytest.raises(ValueError, match="only 5 shares held"):
        commit(s, rows, False, exists, TODAY)
    assert len(s.list()) == 1


def test_commit_unknown_ticker_at_commit(tmp_path):
    s = make(tmp_path)
    rows = preview(HDR + "2024-01-01,AAPL,BUY,1,1\n", [], exists, TODAY)
    with pytest.raises(ValueError, match="Unknown ticker AAPL"):
        commit(s, rows, False, lambda t: False, TODAY)
    assert s.list() == []


@pytest.mark.parametrize("v", ["inf", "nan", "-inf"])
def test_normalize_rejects_non_finite(v):
    with pytest.raises(ValueError):
        normalize_row({"date": "2024-01-01", "side": "deposit", "amount": v})
