from datetime import date

import pandas as pd
import pytest

from app.engine.market import MarketDataError
from tests.fakes import FakeMarket


def test_fake_market_shapes():
    fm = FakeMarket(meta={"V": {"sector": "Financials"}}, fund_sectors={"SPY": {"Energy": 1.0}})
    s, e = date(2022, 1, 1), date(2024, 12, 31)
    local = fm.daily_close_local(["AAA", "BBB.HK"], s, e)
    assert list(local.columns) == ["AAA", "BBB.HK"]
    assert local.index.equals(pd.bdate_range(s, e)) and not local.isna().any().any()
    fx = fm.fx_to_usd(["AAA", "BBB.HK"], s, e)
    assert fx["AAA"].eq(1.0).all() and fx["BBB.HK"].eq(0.128).all()
    usd = fm.daily_close_usd(["AAA", "BBB.HK"], s, e)
    assert usd["BBB.HK"].iloc[0] == pytest.approx(local["BBB.HK"].iloc[0] * 0.128)
    r = fm.returns(["AAA"], s, e, "M")
    assert len(r) == 35 and r.index[0] == pd.Timestamp("2022-02-28")
    assert len(fm.returns(["AAA"], s, e, "W")) > 150
    assert fm.returns(["AAA"], s, e, "M").equals(FakeMarket().returns(["AAA"], s, e, "M"))
    for freq in ("M", "W"):
        f = fm.factors(s, e, freq)
        assert list(f.columns) == ["MKTRF", "SMB", "HML", "UMD", "RF", "stand_in"]
        assert f["stand_in"].dtype == bool and not f["stand_in"].any()
        assert not f.isna().any().any()
    assert len(fm.factors(s, e, "M")) == 36
    assert fm.splits("AAA").empty
    assert isinstance(fm.splits("AAA").index, pd.DatetimeIndex)
    sp = pd.Series([2.0], index=pd.to_datetime(["2020-08-31"]))
    got = FakeMarket(splits={"AAA": sp}).splits("AAA")
    assert got.tolist() == [2.0] and isinstance(got.index, pd.DatetimeIndex)
    m = fm.meta("V")
    assert set(m) == {"name", "quote_type", "category", "sector", "market_cap", "currency", "country"}
    assert m["sector"] == "Financials" and fm.meta("BBB.HK")["currency"] == "HKD"
    assert fm.fund_sectors("SPY") == {"Energy": 1.0} and fm.fund_sectors("X") == {}
    assert fm.ticker_exists("AAA") is True


def test_fake_prices_override_and_fail():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    fm = FakeMarket(prices=pd.DataFrame({"AAA": 5.0}, index=idx))
    assert fm.daily_close_local(["AAA"], date(2024, 1, 2), date(2024, 1, 5))["AAA"].eq(5.0).all()
    bad = FakeMarket(fail=True)
    with pytest.raises(MarketDataError):
        bad.daily_close_local(["AAA"], date(2024, 1, 2), date(2024, 1, 5))
    with pytest.raises(MarketDataError):
        bad.meta("AAA")
    assert bad.ticker_exists("AAA") is False


def test_fake_series_differ_per_ticker():
    fm = FakeMarket()
    a = fm.daily_close_local(["VTI", "QQQ"], date(2022, 1, 1), date(2023, 1, 1))
    assert not a["VTI"].equals(a["QQQ"]) and a["VTI"].corr(a["QQQ"]) < 0.99
