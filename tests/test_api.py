from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.models import Entry
from app.store import Store
from tests.fakes import FakeMarket

TODAY = date(2026, 11, 30)


def make_client(tmp_path, market=None, today=TODAY) -> tuple[TestClient, Store]:
    store = Store(tmp_path / "t.db")
    app = create_app(store, market or FakeMarket(), today_fn=lambda: today)
    return TestClient(app), store


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)[0]


def entry(kind="BUY", ticker="AAPL", shares=10, price=100.0, amount=None, d="2024-01-15"):
    return {"date": d, "kind": kind, "ticker": ticker, "shares": shares, "price": price,
            "amount": amount, "note": "", "reason": "", "thesis": ""}


def deposit(amount=10000.0, d="2024-01-02"):
    return entry("DEPOSIT", None, None, None, amount, d)


def test_add_buy_then_holdings_lists_it(client):
    assert client.post("/api/entries", json=deposit()).status_code == 200
    r = client.post("/api/entries", json=entry(ticker=" aapl "))
    assert r.status_code == 200
    body = r.json()
    assert body["ticker"] == "AAPL" and body["date"] == "2024-01-15" and body["id"]
    listed = client.get("/api/entries").json()
    assert [e["kind"] for e in listed] == ["DEPOSIT", "BUY"]
    holdings = client.get("/api/holdings").json()["holdings"]
    aapl = next(h for h in holdings if h["ticker"] == "AAPL")
    assert aapl["shares"] == 10
    assert aapl["asset_type"] == "Stock" and aapl["cap_bucket"] == "Large Cap"
    cash = next(h for h in holdings if h["ticker"] == "CASH")
    assert cash["cap_bucket"] == "Cash"


def test_deposit_ticker_forced_none(client):
    r = client.post("/api/entries", json={**deposit(), "ticker": "XYZ"})
    assert r.status_code == 200 and r.json()["ticker"] is None


def test_empty_holdings(client):
    assert client.get("/api/holdings").json() == {"holdings": []}


def test_invalid_sell_is_422(client):
    r = client.post("/api/entries", json=entry("SELL", shares=5))
    assert r.status_code == 422
    assert "Cannot sell 5 AAPL" in r.json()["detail"]
    assert client.get("/api/entries").json() == []


def test_future_date_is_422(client):
    r = client.post("/api/entries", json=entry(d="2026-12-25"))
    assert r.status_code == 422 and r.json()["detail"] == "Date is in the future"


def test_put_updates_and_validates(client):
    eid = client.post("/api/entries", json=entry()).json()["id"]
    r = client.put(f"/api/entries/{eid}", json=entry(shares=20))
    assert r.status_code == 200 and r.json()["shares"] == 20
    assert client.put(f"/api/entries/{eid}", json=entry(shares=-1)).status_code == 422
    assert client.put("/api/entries/999", json=entry()).status_code == 404
    assert client.delete("/api/entries/999").status_code == 404


def test_put_or_delete_breaking_later_sell_is_422(client):
    buy = client.post("/api/entries", json=entry(shares=10)).json()["id"]
    client.post("/api/entries", json=entry("SELL", shares=8, d="2024-06-03"))
    before = client.get("/api/entries").json()
    r = client.put(f"/api/entries/{buy}", json=entry(shares=5))
    assert r.status_code == 422 and "Cannot sell 8 AAPL" in r.json()["detail"]
    r = client.delete(f"/api/entries/{buy}")
    assert r.status_code == 422 and "Cannot sell 8 AAPL" in r.json()["detail"]
    assert client.get("/api/entries").json() == before


def test_delete(client):
    eid = client.post("/api/entries", json=deposit()).json()["id"]
    assert client.delete(f"/api/entries/{eid}").status_code == 200
    assert client.get("/api/entries").json() == []


def test_template_download(client):
    r = client.get("/api/template.csv")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert r.headers["content-disposition"] == 'attachment; filename="trades_template.csv"'
    assert r.text.startswith("date,ticker,side")


def test_import_preview_and_commit(client):
    csv_text = ("﻿date,ticker,side,shares,price,amount\n"
                "2024-01-02,,DEPOSIT,,,5000\n"
                "2024-01-15,msft,BUY,5,300,\n"
                "2024-02-01,MSFT,SELL,50,310,\n")
    r = client.post("/api/import/preview",
                    files={"file": ("t.csv", csv_text.encode("utf-8"), "text/csv")})
    assert r.status_code == 200
    rows = r.json()["rows"]
    assert len(rows) == 3 and rows[1]["entry"]["ticker"] == "MSFT"
    assert rows[2]["error"].startswith("Cannot sell")
    bad = client.post("/api/import/commit", json={"rows": rows, "import_duplicates": False})
    assert bad.status_code == 422 and "Import refused" in bad.json()["detail"]
    ok = client.post("/api/import/commit",
                     json={"rows": rows[:2], "import_duplicates": False})
    assert ok.status_code == 200 and ok.json() == {"added": 2}
    assert len(client.get("/api/entries").json()) == 2
    assert client.get("/api/tags").json()["MSFT"] == {"asset_type": "Stock",
                                                      "cap_bucket": "Large Cap"}


def test_default_tags_from_meta(tmp_path):
    meta = {
        "BND": {"quote_type": "ETF", "category": "Intermediate Core Bond"},
        "VWO": {"quote_type": "ETF", "category": "Diversified Emerging Mkts"},
        "VEA": {"quote_type": "ETF", "category": "Foreign Large Blend"},
        "IJR": {"quote_type": "ETF", "category": "Small Blend"},
        "IJH": {"quote_type": "ETF", "category": "Mid-Cap Blend"},
        "SPY": {"quote_type": "ETF", "category": "Large Blend"},
        "SMOL": {"market_cap": 1e9},
        "MIDC": {"market_cap": 5e9},
        "NOCAP": {"market_cap": None},
        "ASML": {"country": "Netherlands"},
        "0700.HK": {},
        "WEIRD": {"quote_type": "CRYPTOCURRENCY"},
    }
    client, _ = make_client(tmp_path, FakeMarket(meta=meta))
    for t in meta:
        assert client.post("/api/entries", json=entry(ticker=t)).status_code == 200
    tags = client.get("/api/tags").json()
    got = {t: (v["asset_type"], v["cap_bucket"]) for t, v in tags.items()}
    assert got == {
        "BND": ("Bond", "Bond"), "VWO": ("ETF", "Emerging Markets"),
        "VEA": ("ETF", "International"), "IJR": ("ETF", "Small Cap"),
        "IJH": ("ETF", "Mid Cap"), "SPY": ("ETF", "Large Cap"),
        "SMOL": ("Stock", "Small Cap"), "MIDC": ("Stock", "Mid Cap"),
        "NOCAP": ("Stock", "Large Cap"), "ASML": ("Stock", "International"),
        "0700.HK": ("Stock", "International"), "WEIRD": ("Other", "Large Cap"),
    }


def test_existing_tag_not_overwritten_and_put_tag(client):
    client.post("/api/entries", json=entry())
    r = client.put("/api/tags/aapl", json={"asset_type": "ETF", "cap_bucket": "Mid Cap"})
    assert r.status_code == 200
    assert client.get("/api/tags").json()["AAPL"] == {"asset_type": "ETF",
                                                      "cap_bucket": "Mid Cap"}
    bad = client.put("/api/tags/AAPL", json={"asset_type": "Crypto", "cap_bucket": "Mid Cap"})
    assert bad.status_code == 422
    bad = client.put("/api/tags/AAPL", json={"asset_type": "Stock", "cap_bucket": "Huge"})
    assert bad.status_code == 422


def test_targets_validation(client):
    assert client.get("/api/targets").json() == {}
    good = {"Large Cap": 0.6, "Bond": 0.3, "Cash": 0.1}
    assert client.put("/api/targets", json=good).status_code == 200
    assert client.get("/api/targets").json() == good
    for bad in ({"Large Cap": 0.5}, {"Large Cap": 1.2, "Bond": -0.2},
                {"Crypto": 1.0}, {"Large Cap": 0.995, "Bond": 0.02}):
        r = client.put("/api/targets", json=bad)
        assert r.status_code == 422, bad
        assert r.json()["detail"]
    assert client.get("/api/targets").json() == good
    assert client.put("/api/targets", json={}).status_code == 200
    assert client.get("/api/targets").json() == {}


def test_profile_returns_payload(client):
    client.post("/api/entries", json=deposit(d="2022-01-03"))
    client.post("/api/entries", json=entry(d="2022-01-10"))
    r = client.get("/api/profile?freq=M")
    assert r.status_code == 200
    body = r.json()
    for k in ("holdings", "metrics", "cumulative", "benchmark", "allocation", "notes"):
        assert k in body
    assert client.get("/api/profile?freq=W&start=2023-01-01").status_code == 200
    assert client.get("/api/profile?freq=D").status_code == 422
    assert client.get("/api/profile?start=notadate").status_code == 422


def test_profile_empty(client):
    assert client.get("/api/profile").json() == {"empty": True}


def test_solver_returns_payload(tmp_path):
    client, _ = make_client(tmp_path, today=date(2026, 11, 20))  # November incomplete
    client.post("/api/entries", json=deposit(50000.0, d="2015-01-02"))
    for t in ("AAPL", "MSFT", "JNJ"):
        client.post("/api/entries", json=entry(ticker=t, d="2015-01-05"))
    r = client.get("/api/solver?years=10&window=60")
    assert r.status_code == 200
    body = r.json()
    for k in ("weights", "performance", "frontier", "train_period", "test_period",
              "disclaimer"):
        assert k in body
    assert body["test_period"]["end"] <= "2026-10-31"
    assert set(body["weights"]["tickers"]) == {"AAPL", "MSFT", "JNJ"}
    assert client.get("/api/solver?years=10&cap=0.5").json()["cap"] == 0.5
    assert client.get("/api/solver?years=2").status_code == 422
    assert client.get("/api/solver?window=6").status_code == 422
    assert client.get("/api/solver?cap=0").status_code == 422


def test_solver_without_holdings(client):
    r = client.get("/api/solver")
    assert r.status_code == 200 and r.json() == {"error": "Add trades to use the solver"}


def test_market_failure_is_503_with_detail(tmp_path):
    client, store = make_client(tmp_path, FakeMarket(fail=True))
    store.add(Entry(date(2024, 1, 2), "DEPOSIT", amount=1000.0))
    store.add(Entry(date(2024, 1, 15), "BUY", "AAPL", 1.0, 100.0))
    r = client.get("/api/profile")
    assert r.status_code == 503
    assert r.json()["detail"] == "FakeMarket configured to fail"
    assert client.get("/api/holdings").status_code == 503


def test_refresh(client):
    assert client.post("/api/refresh").json() == {"ok": True}


def test_static_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Portfolio Tracker" in r.text


@pytest.mark.parametrize("path", ["/js/main.js", "/js/api.js", "/js/charts.js",
                                  "/js/trades.js", "/js/portfolio.js",
                                  "/css/style.css"])
def test_frontend_assets_served(client, path):
    assert client.get(path).status_code == 200


def test_index_loads_chartjs_and_main_module(client):
    html = client.get("/").text
    assert '<script src="/vendor/chart.umd.min.js"></script>' in html   # served locally
    assert "cdn.jsdelivr" not in html and "https://" not in html
    assert '<script type="module" src="/js/main.js">' in html


def test_example_csv_imports_cleanly(client):
    from pathlib import Path
    csv = (Path(__file__).resolve().parent.parent / "examples" / "example_trades.csv")
    r = client.post("/api/import/preview",
                    files={"file": ("example_trades.csv", csv.read_bytes(), "text/csv")})
    rows = r.json()["rows"]
    assert len(rows) >= 12 and not any(x["error"] for x in rows)
    assert client.post("/api/import/commit", json={"rows": rows}).json()["added"] == len(rows)
    held = {h["ticker"] for h in client.get("/api/holdings").json()["holdings"]} - {"CASH"}
    assert held == {"AAPL", "MSFT", "VOO", "AGG"}


# Verbatim from the spec (Global Constraints).
SPEC_DISCLAIMER = ("Historical optimization for learning purposes — not investment advice. "
                   "Past optimal weights are not predictions.")


# Every key static/js/portfolio.js reads from GET /api/profile.
PROFILE_KEYS = {"holdings", "value_series", "cumulative", "metrics", "benchmark",
                "contribution", "concentration", "asset_class", "risk_contribution",
                "correlation", "sectors", "look_through", "brinson", "carhart",
                "allocation", "stand_in_periods", "notes"}


@pytest.mark.parametrize("freq", ["M", "W"])
def test_profile_for_example_csv_has_every_key_the_page_reads(client, freq):
    from pathlib import Path
    csv = (Path(__file__).resolve().parent.parent / "examples" / "example_trades.csv")
    rows = client.post("/api/import/preview",
                       files={"file": ("x.csv", csv.read_bytes(), "text/csv")}).json()["rows"]
    client.post("/api/import/commit", json={"rows": rows})
    body = client.get(f"/api/profile?freq={freq}").json()
    assert PROFILE_KEYS <= set(body)
    assert set(body["cumulative"]) >= {"dates", "portfolio", "spy", "mkt"}
    assert set(body["benchmark"]) >= {"portfolio", "spy", "excess", "start", "end"}
    assert set(body["contribution"]) == {"records", "total"}
    assert set(body["correlation"]) >= {"tickers", "matrix", "avg", "read"}
    assert all(set(m) == {"value", "reason"} for m in body["metrics"].values())
    assert all({"ticker", "weight"} <= set(h) for h in body["holdings"])
    assert all(set(a) == {"bucket", "target", "actual"} for a in body["allocation"])
    # nested keys portfolio.js reads
    assert body["contribution"]["records"]
    assert all({"ticker", "weight", "return", "contribution"} <= set(r)
               for r in body["contribution"]["records"])
    assert body["risk_contribution"]
    assert all({"ticker", "weight", "contribution"} <= set(r) for r in body["risk_contribution"])
    assert body["value_series"]
    assert all(set(v) == {"date", "value"} for v in body["value_series"])
    assert set(body["concentration"]) == {"hhi", "effective_n", "largest_ticker",
                                          "largest_weight", "top5", "top10"}
    if "error" not in body["carhart"]:
        assert {"alpha", "alpha_p", "MKTRF", "MKTRF_p", "SMB", "SMB_p", "HML", "HML_p",
                "UMD", "UMD_p", "adj_r2", "n"} <= set(body["carhart"])
    if isinstance(body["brinson"], list):
        assert all({"bucket", "wp", "wb", "rp", "rb", "allocation", "selection",
                    "interaction", "total"} <= set(r) for r in body["brinson"])


def test_profile_nested_keys_with_targets_and_carhart(tmp_path):
    client, _ = make_client(tmp_path)
    client.post("/api/entries", json=deposit(50000.0, d="2020-01-02"))
    for t in ("AAPL", "MSFT"):
        client.post("/api/entries", json=entry(ticker=t, d="2020-01-06"))
    client.put("/api/targets", json={"Large Cap": 0.9, "Cash": 0.1})
    body = client.get("/api/profile").json()
    assert {"alpha", "alpha_p", "MKTRF", "MKTRF_p", "SMB", "SMB_p", "HML", "HML_p",
            "UMD", "UMD_p", "adj_r2", "n"} <= set(body["carhart"])
    assert [r["bucket"] for r in body["brinson"]] == ["Equity", "Bonds", "Cash", "TOTAL"]
    assert all({"bucket", "wp", "wb", "rp", "rb", "allocation", "selection",
                "interaction", "total"} <= set(r) for r in body["brinson"])


def test_solver_payload_has_every_key_the_solver_page_reads(tmp_path):
    market = FakeMarket(meta={"AGG": {"quote_type": "ETF", "category": "Intermediate Core Bond"}})
    client, _ = make_client(tmp_path, market, today=date(2026, 11, 20))
    client.post("/api/entries", json=deposit(50000.0, d="2015-01-02"))
    for t in ("AAPL", "MSFT", "AGG"):
        client.post("/api/entries", json=entry(ticker=t, d="2015-01-05"))
    body = client.get("/api/solver?years=10&window=60").json()
    assert {"weights", "today", "cumulative", "performance", "sector_weights", "turnover",
            "carhart", "assets", "frontier", "points", "cal", "two_fund", "train_period",
            "test_period", "cap", "window", "notes", "disclaimer"} <= set(body)
    names = [c["name"] for c in body["weights"]["columns"]]
    assert names[0] == "YOURS"
    for c in body["weights"]["columns"]:
        assert {"name", "fit", "values"} <= set(c)
        assert len(c["values"]) == len(body["weights"]["tickers"])
    assert {"NOBD", "BD", "GMVP", "window"} <= set(body["today"])
    assert {"start", "end"} <= set(body["today"]["window"])
    for p in ("train_period", "test_period"):
        assert {"start", "end"} <= set(body[p])
    assert "dates" in body["cumulative"] and "YOURS" in body["cumulative"]
    assert {"strategy", "sample", "Total_Return", "Sharpe_Ratio"} <= set(body["performance"][0])
    assert {"ticker", "ann_mean", "ann_vol", "beta_spy"} == set(body["assets"][0])
    assert {"ann_ret", "ann_vol"} == set(body["frontier"][0])
    assert {"label", "ann_ret", "ann_vol"} == set(body["points"][0])
    assert {"ann_ret", "ann_vol"} == set(body["cal"][0])
    fit = body["carhart"]["YOURS"]
    assert {"alpha", "alpha_p", "MKTRF", "MKTRF_p", "SMB", "SMB_p", "HML", "HML_p", "UMD",
            "UMD_p", "adj_r2", "n"} == set(fit)
    assert body["disclaimer"] == SPEC_DISCLAIMER
    tf = body["two_fund"]
    assert {"max_sharpe_bond_w", "max_sharpe_reason", "min_var_bond_w", "stock_weights",
            "bond_weights", "stock_ann_ret", "stock_ann_vol", "bond_ann_ret", "bond_ann_vol", "rf"} == set(tf)
    assert set(body["sector_weights"]) == set(names)
    assert set(body["turnover"]) == set(names)


def test_disclaimer_matches_spec_exactly(client):
    from app.engine.solver import DISCLAIMER
    assert DISCLAIMER == SPEC_DISCLAIMER
    js = client.get("/js/solver.js").text
    first, second = SPEC_DISCLAIMER.split(". ", 1)
    assert f'"{first}. "\n  + "{second}"' in js   # the error-card copy in solver.js


def test_solver_page_script_is_served(client):
    r = client.get("/js/solver.js")
    assert r.status_code == 200 and "export async function render" in r.text
    assert "./solver.js" in client.get("/js/main.js").text


def test_solver_with_only_cash_left(client):
    client.post("/api/entries", json=deposit(5000.0))
    client.post("/api/entries", json=entry(d="2024-01-15"))
    client.post("/api/entries", json=entry(kind="SELL", d="2024-02-15"))
    assert client.get("/api/solver").json() == {
        "error": "No current holdings to optimize — the solver uses the stocks you hold today"}


def test_bad_host_header_rejected(client):
    assert client.get("/api/entries", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/entries", headers={"Host": "127.0.0.1:8000"}).status_code == 200
    assert client.get("/api/entries", headers={"Host": "localhost:8000"}).status_code == 200


def test_ticker_check_network_failure_is_503(tmp_path):
    from app.engine.market import MarketDataError

    class Offline(FakeMarket):
        def ticker_exists(self, ticker):
            raise MarketDataError("Market data unavailable: offline")

    client, _ = make_client(tmp_path, Offline())
    r = client.post("/api/entries", json=entry())
    assert r.status_code == 503
    assert r.json()["detail"].startswith("Market data unavailable")


def test_vendored_chartjs_is_served_with_strict_csp(client):
    r = client.get("/vendor/chart.umd.min.js")
    assert r.status_code == 200 and "Chart.js v4.6.3" in r.text[:200]
    assert "script-src 'self'" in client.get("/").headers["content-security-policy"]


@pytest.mark.parametrize("headers", [{"origin": "https://evil.example"},
                                     {"sec-fetch-site": "cross-site"}])
def test_cross_site_writes_refused(client, headers):
    body = {"date": "2024-01-02", "kind": "DEPOSIT", "amount": 1000}
    assert client.post("/api/entries", json=body, headers=headers).status_code == 403
    assert client.post("/api/refresh", headers=headers).status_code == 403
    assert client.get("/api/entries", headers=headers).status_code == 200
    assert client.get("/api/entries").json() == []


@pytest.mark.parametrize("origin", [None, "http://127.0.0.1:8000", "http://localhost:8765"])
def test_same_origin_writes_allowed(client, origin):
    headers = {"origin": origin, "sec-fetch-site": "same-origin"} if origin else {}
    body = {"date": "2024-01-02", "kind": "DEPOSIT", "amount": 1000}
    assert client.post("/api/entries", json=body, headers=headers).status_code == 200
