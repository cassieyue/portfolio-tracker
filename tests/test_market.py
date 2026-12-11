import os
import time
from datetime import date

import pandas as pd
import pytest
import yfinance as yf

from app.engine import market
from app.engine.market import MarketData, MarketDataError


def bday_series(values_by_month: dict[str, float]) -> pd.Series:
    """Daily series, constant within each month."""
    parts = []
    for m, v in values_by_month.items():
        idx = pd.bdate_range(m + "-01", pd.Period(m).end_time.normalize())
        parts.append(pd.Series(v, index=idx))
    return pd.concat(parts)


class Net:
    """Fake yfinance: symbol -> close Series, with call counting."""

    def __init__(self, closes, info=None):
        self.closes = closes
        self.infos = info or {}
        self.downloads = []

    def download(self, symbol, start=None, auto_adjust=None, progress=None):
        self.downloads.append(symbol)
        if symbol not in self.closes:
            return pd.DataFrame()
        s = self.closes[symbol]
        cols = pd.MultiIndex.from_tuples([("Close", symbol)], names=["Price", "Ticker"])
        return pd.DataFrame(s.to_numpy()[:, None], index=s.index, columns=cols)

    def ticker(self, symbol):
        infos = self.infos

        class T:
            info = infos.get(symbol, {"currency": "USD"})
            splits = pd.Series([2.0], index=pd.to_datetime(["2020-08-31"]))

            class funds_data:
                sector_weightings = {"technology": 0.6, "realestate": 0.1, "healthcare": 0.3}

        return T()


@pytest.fixture
def install(monkeypatch):
    def _install(closes, info=None):
        net = Net(closes, info)
        monkeypatch.setattr(yf, "download", net.download)
        monkeypatch.setattr(yf, "Ticker", net.ticker)
        return net
    return _install


def test_monthly_returns_from_known_daily(tmp_path, install):
    install({"AAA": bday_series({"2024-01": 100.0, "2024-02": 110.0, "2024-03": 121.0})})
    r = MarketData(tmp_path).returns(["AAA"], date(2024, 1, 1), date(2024, 3, 29), "M")
    assert list(r.index) == [pd.Timestamp("2024-02-29"), pd.Timestamp("2024-03-31")]
    assert r["AAA"].tolist() == pytest.approx([0.10, 0.10])


def test_hk_ticker_multiplied_by_fx(tmp_path, install):
    s = bday_series({"2024-01": 100.0})
    install({"AAA.HK": s, "HKDUSD=X": s * 0 + 0.128},
            {"AAA.HK": {"quoteType": "EQUITY", "currency": "HKD"}})
    usd = MarketData(tmp_path).daily_close_usd(["AAA.HK"], date(2024, 1, 2), date(2024, 1, 5))
    assert usd["AAA.HK"].tolist() == pytest.approx([12.8] * 4)


def test_pence_uses_gbpusd_divided_by_100(tmp_path, install):
    s = bday_series({"2024-01": 1000.0})
    install({"BBB.L": s, "GBPUSD=X": s * 0 + 1.25}, {"BBB.L": {"quoteType": "EQUITY", "currency": "GBp"}})
    usd = MarketData(tmp_path).daily_close_usd(["BBB.L"], date(2024, 1, 2), date(2024, 1, 3))
    assert usd["BBB.L"].tolist() == pytest.approx([12.5, 12.5])


def _french(monkeypatch):
    idx = pd.to_datetime(["2024-01-31", "2024-02-29"])
    df = pd.DataFrame({"MKTRF": [0.01, 0.02], "SMB": [0.0, 0.0], "HML": [0.0, 0.0],
                       "UMD": [0.0, 0.0], "RF": [0.004, 0.004]}, index=idx)
    monkeypatch.setattr(market, "_french_monthly", lambda: df)


def test_factors_stand_in_after_french(tmp_path, install, monkeypatch):
    _french(monkeypatch)
    install({"VTI": bday_series({"2024-01": 100.0, "2024-02": 101.0, "2024-03": 102.01,
                                 "2024-04": 103.0301}),
             "^IRX": bday_series({"2024-01": 5.28, "2024-02": 5.28, "2024-03": 5.28,
                                  "2024-04": 5.28})})
    f = MarketData(tmp_path).factors(date(2024, 1, 1), date(2024, 4, 30), "M")
    assert list(f.columns) == ["MKTRF", "SMB", "HML", "UMD", "RF", "stand_in"]
    assert f["stand_in"].tolist() == [False, False, True, True]
    rf = 5.28 / 100 / 12
    assert f.loc["2024-03-31", "RF"] == pytest.approx(rf)
    assert f.loc["2024-03-31", "MKTRF"] == pytest.approx(0.01 - rf)
    assert f.loc["2024-03-31", ["SMB", "HML", "UMD"]].isna().all()
    assert f.loc["2024-02-29", "MKTRF"] == 0.02


def test_factors_weekly(tmp_path, install, monkeypatch):
    _french(monkeypatch)
    install({"VTI": bday_series({"2024-01": 100.0, "2024-02": 101.0, "2024-03": 102.0}),
             "^IRX": bday_series({"2024-01": 5.0, "2024-02": 5.0, "2024-03": 5.0})})
    f = MarketData(tmp_path).factors(date(2024, 2, 1), date(2024, 3, 29), "W")
    assert all(d.day_of_week == 4 for d in f.index)
    assert f.loc["2024-02-09", "RF"] == pytest.approx(1.004 ** (12 / 52) - 1)
    assert not f.loc["2024-02-09", "stand_in"]
    assert f.loc["2024-03-15", "stand_in"]
    assert f.loc["2024-03-15", "RF"] == pytest.approx((1 + 0.05 / 12) ** (12 / 52) - 1)
    assert f["SMB"].isna().all()


def test_gics_mapping(tmp_path, install):
    install({}, {"X": {"quoteType": "EQUITY", "sector": "Consumer Cyclical", "longName": "X Inc",
                       "marketCap": 5e9, "currency": "USD", "country": "United States"},
                 "F": {"quoteType": "ETF", "sector": "Technology", "totalAssets": 1e9,
                       "currency": "USD"}})
    md = MarketData(tmp_path)
    m = md.meta("X")
    assert m["sector"] == "Consumer Discretionary"
    assert m["name"] == "X Inc" and m["market_cap"] == 5e9
    f = md.meta("F")
    assert f["sector"] == "ETF/Fund" and f["name"] == "F" and f["currency"] == "USD"
    assert md.meta("X") == m  # served from meta.json


def test_fund_sectors_and_splits(tmp_path, install):
    install({})
    md = MarketData(tmp_path)
    fs = md.fund_sectors("SPY")
    assert fs == {"Information Technology": 0.6, "Real Estate": 0.1, "Health Care": 0.3}
    assert md.splits("AAPL").tolist() == [2.0]


def test_cache_hit_avoids_second_download(tmp_path, install):
    net = install({"AAA": bday_series({"2024-01": 100.0})})
    md = MarketData(tmp_path)
    md.daily_close_local(["AAA"], date(2024, 1, 2), date(2024, 1, 5))
    md.daily_close_local(["AAA"], date(2024, 1, 3), date(2024, 1, 4))
    assert net.downloads == ["AAA"]


def test_stale_cache_redownloads_and_refresh_clears(tmp_path, install):
    net = install({"AAA": bday_series({"2024-01": 100.0})})
    md = MarketData(tmp_path)
    md.daily_close_local(["AAA"], date(2024, 1, 2), date(2024, 1, 5))
    old = time.time() - 3 * 86400
    for p in tmp_path.glob("*.csv"):
        os.utime(p, (old, old))
    md.daily_close_local(["AAA"], date(2024, 1, 2), date(2024, 1, 5))
    assert net.downloads == ["AAA", "AAA"]
    md.refresh()
    assert not list(tmp_path.iterdir())


def test_download_failure_without_cache_raises(tmp_path, install):
    install({})
    md = MarketData(tmp_path)
    with pytest.raises(MarketDataError, match="No price data for ZZZ"):
        md.daily_close_local(["ZZZ"], date(2024, 1, 2), date(2024, 1, 5))
    assert md.ticker_exists("ZZZ") is False


def test_ticker_exists_true(tmp_path, install):
    install({"AAA": bday_series({"2024-01": 100.0})})
    assert MarketData(tmp_path).ticker_exists("AAA") is True


def test_factors_weekly_many_weeks_per_month(tmp_path, install, monkeypatch):
    # long French history, request window with several weeks per month
    idx = pd.date_range("2021-06-30", "2024-02-29", freq="ME")  # starts before VTI
    fr = pd.DataFrame({"MKTRF": 0.01, "SMB": 0.0, "HML": 0.0, "UMD": 0.0, "RF": 0.004}, index=idx)
    monkeypatch.setattr(market, "_french_monthly", lambda: fr)
    months = {m.strftime("%Y-%m"): 100.0 + i for i, m in enumerate(pd.date_range("2022-01-31", "2024-05-31", freq="ME"))}
    install({"VTI": bday_series(months), "^IRX": bday_series({m: 5.0 for m in months})})
    f = MarketData(tmp_path).factors(date(2024, 2, 1), date(2024, 5, 24), "W")
    assert len(f) >= 15 and f.index.is_unique
    assert f.loc["2024-02-16", "RF"] == pytest.approx(1.004 ** (12 / 52) - 1)
    assert f.loc["2024-05-10", "RF"] == pytest.approx((1 + 0.05 / 12) ** (12 / 52) - 1)
    assert f.loc["2024-05-10", "stand_in"] and not f.loc["2024-02-16", "stand_in"]


@pytest.mark.parametrize("info", [{}, {"currency": "GBp"}, {"quoteType": "EQUITY"}])
def test_degenerate_meta_raises_and_is_not_cached(tmp_path, install, info):
    install({}, {"ZZZ.L": info})
    md = MarketData(tmp_path)
    with pytest.raises(MarketDataError, match="Incomplete metadata for ZZZ.L"):
        md.meta("ZZZ.L")
    meta_file = tmp_path / "meta.json"
    assert not meta_file.exists() or "ZZZ.L" not in meta_file.read_text()


def test_degenerate_meta_never_defaults_suffixed_ticker_to_usd(tmp_path, install):
    s = bday_series({"2024-01": 100.0})
    install({"ZZZ.L": s, "AAA": s}, {"ZZZ.L": {}, "AAA": {}})
    md = MarketData(tmp_path)
    with pytest.raises(MarketDataError):
        md.fx_to_usd(["ZZZ.L"], date(2024, 1, 2), date(2024, 1, 5))
    # a plain US-style symbol still prices in USD
    assert md.fx_to_usd(["AAA"], date(2024, 1, 2), date(2024, 1, 5))["AAA"].tolist() == [1.0] * 4


def test_degenerate_meta_gives_unsaved_fallback_tag(tmp_path, install):
    from app.store import Store
    from app.tags import FALLBACK, ensure_tags
    install({}, {"ZZZ.L": {}})
    store = Store(tmp_path / "t.db")
    assert ensure_tags(store, MarketData(tmp_path / "cache"), ["ZZZ.L"]) == {"ZZZ.L": FALLBACK}
    assert store.tags() == {}


def test_ticker_exists_network_failure_raises(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("offline")
    monkeypatch.setattr(yf, "download", boom)
    with pytest.raises(MarketDataError, match="Market data unavailable"):
        MarketData(tmp_path).ticker_exists("AAA")
