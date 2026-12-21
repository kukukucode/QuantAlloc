"""Verify the valuation and scenario use the entered holdings."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from src import api, data_provider
from tests.test_api import call_api


def test_holdings_default_to_today_in_japan_and_use_the_previous_quote(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2024, 3, 1, 15, 5, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(api, "datetime", Clock)
    prices = pd.DataFrame(
        {"AAPL": [100.0, 200.0]}, index=pd.to_datetime(["2024-03-01", "2024-03-04"])
    )
    monkeypatch.setattr(api, "fetch_valuation_closes", lambda *args: prices)

    config = call_api("GET", "/api/config")
    assert config.json()["maximum_date"] == "2024-03-02"
    response = call_api(
        "POST", "/api/holdings", json={"market": "us", "positions": {"AAPL": 2}}
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["valuation_date"] == "2024-03-02"
    assert result["positions"][0]["price_date"] == "2024-03-01"
    assert result["total_value"] == 200


def test_valuation_closes_restore_the_share_quantity_basis(monkeypatch):
    index = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08"])
    raw = pd.DataFrame(
        {
            ("Close", "7203.T"): [100.0, 110.0, 120.0],
            ("Close", "AAPL"): [130.0, 131.0, 132.0],
            ("Stock Splits", "7203.T"): [0.0, 2.0, 0.0],
            ("Stock Splits", "AAPL"): [0.0, 0.0, 0.0],
        },
        index=index,
    )

    def download(tickers, **kwargs):
        assert kwargs["auto_adjust"] is False and kwargs["actions"] is True
        return raw

    monkeypatch.setattr(data_provider.yf, "download", download)
    prices = data_provider.fetch_valuation_closes(
        ["AAPL", "7203.T"], "2024-01-04", "2024-01-09"
    )
    assert prices["7203.T"].tolist() == [200.0, 110.0, 120.0]
    assert prices["AAPL"].tolist() == [130.0, 131.0, 132.0]


def test_mixed_holdings_use_as_of_prices_fx_and_fund_units(monkeypatch):
    dates = pd.to_datetime(["2024-03-01", "2024-03-04", "2024-03-05"])
    quotes = pd.DataFrame(
        {"AAPL": [100, np.nan, 500], api.USDJPY_TICKER: [140, 150, 160]},
        index=dates,
    )
    nav = pd.Series([9500, 10000, 20000], index=dates, name="FUND:253425")
    monkeypatch.setattr(api, "fetch_valuation_closes", lambda *args: quotes)
    monkeypatch.setattr(api, "fetch_fund_nav", lambda *args: nav)
    response = call_api(
        "POST",
        "/api/holdings",
        json={
            "valuation_date": "2024-03-04",
            "market": "mixed",
            "positions": {"aapl": 2, "FUND:253425": 15000},
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["currency"] == "JPY"
    assert result["total_value"] == 45000
    assert result["fx"] == {"date": "2024-03-04", "usd_jpy": 150}
    stock, fund = result["positions"]
    assert stock["ticker"] == "AAPL"
    assert stock["price_date"] == "2024-03-01"
    assert stock["value"] == 30000
    assert stock["weight"] == pytest.approx(2 / 3)
    assert fund["price_unit"] == 10000
    assert fund["price_date"] == "2024-03-04"
    assert fund["value"] == 15000


def test_holdings_scenario_uses_weights_from_the_actual_quantities(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=160)
    day = dates[-1].date().isoformat()
    closes = pd.DataFrame({"AAPL": [100.0], "MSFT": [100.0]}, index=dates[-1:])
    history = pd.DataFrame(
        {"AAPL": 100 * 1.01 ** np.arange(len(dates)), "MSFT": 100.0}, index=dates
    )
    monkeypatch.setattr(api, "fetch_valuation_closes", lambda *args: closes)
    monkeypatch.setattr(api, "fetch_prices", lambda *args, **kwargs: history)
    params = {"valuation_date": day, "market": "us", "scenario_months": 3}
    higher = call_api(
        "POST", "/api/holdings", json=params | {"positions": {"AAPL": 9, "MSFT": 1}}
    )
    lower = call_api(
        "POST", "/api/holdings", json=params | {"positions": {"AAPL": 1, "MSFT": 9}}
    )
    assert higher.status_code == 200, higher.text
    assert lower.status_code == 200, lower.text
    high, low = higher.json(), lower.json()
    assert high["total_value"] == low["total_value"] == 1000
    assert high["scenario"]["value_unit"] == "return"
    assert high["scenario"]["baseline"][-1]["typical"] == pytest.approx(
        9 * low["scenario"]["baseline"][-1]["typical"]
    )


def test_missing_quote_does_not_report_partial_total(monkeypatch):
    quotes = pd.DataFrame({"AAPL": [100.0]}, index=pd.to_datetime(["2024-01-08"]))
    monkeypatch.setattr(api, "fetch_valuation_closes", lambda *args: quotes)
    response = call_api(
        "POST",
        "/api/holdings",
        json={
            "valuation_date": "2024-01-08",
            "market": "us",
            "positions": {"AAPL": 1, "MSFT": 1},
        },
    )
    assert response.status_code == 422, response.text
    assert "MSFT" in response.json()["detail"]


def test_cash_only_has_flat_scenarios_without_market_data(monkeypatch):
    monkeypatch.setattr(
        api,
        "fetch_valuation_closes",
        lambda *args: pytest.fail("unexpected quote request"),
    )
    answer = call_api(
        "POST",
        "/api/holdings",
        json={
            "market": "jp",
            "cash_jpy": 200000,
            "scenario_months": 3,
        },
    )
    assert answer.status_code == 200, answer.text
    result = answer.json()
    assert result["currency"] == "JPY"
    assert result["cash_jpy"] == result["total_value"] == 200000
    assert len(result["scenario"]["baseline"]) == 4
    assert all(point["typical"] == 0 for point in result["scenario"]["baseline"])


def test_yen_cash_converts_us_stocks_and_changes_their_weight(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=160)
    prices = pd.DataFrame({"AAPL": 100.0, api.USDJPY_TICKER: 150.0}, index=dates)
    monkeypatch.setattr(api, "fetch_valuation_closes", lambda *args: prices)
    monkeypatch.setattr(api, "fetch_prices", lambda *args, **kwargs: prices)
    answer = call_api(
        "POST",
        "/api/holdings",
        json={
            "valuation_date": str(dates[-1].date()),
            "market": "us",
            "positions": {"AAPL": 2},
            "cash_jpy": 30000,
            "scenario_months": 6,
        },
    )
    assert answer.status_code == 200, answer.text
    result = answer.json()
    assert result["currency"] == "JPY"
    assert result["total_value"] == 60000
    assert result["positions"][0]["weight"] == 0.5
    assert result["scenario"]["baseline"][-1]["typical"] == pytest.approx(0)


def test_fund_fee_change_is_applied_on_top_of_net_nav_only(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=160)
    fund = "FUND:253425"
    nav = pd.Series(10000.0, index=dates, name=fund)
    monkeypatch.setattr(api, "fetch_fund_nav", lambda *args: nav)
    monkeypatch.setattr(api, "fetch_fund_prices", lambda *args: nav)
    answer = call_api(
        "POST",
        "/api/holdings",
        json={
            "valuation_date": str(dates[-1].date()),
            "market": "jp",
            "positions": {fund: 10000},
            "cash_jpy": 10000,
            "scenario_months": 12,
            "fund_fee_changes": {fund: 0.01},
        },
    )
    assert answer.status_code == 200, answer.text
    result = answer.json()
    assert result["total_value"] == 20000
    assert result["scenario"]["baseline"][-1]["typical"] == pytest.approx(-0.005)


def test_fund_value_input_does_not_guess_units_or_reprice(monkeypatch):
    fund = "FUND:8931224C"
    dates = pd.bdate_range("2025-01-01", periods=160)
    nav = pd.Series(10000.0, index=dates, name=fund)
    monkeypatch.setattr(
        api, "fetch_fund_nav", lambda *args: pytest.fail("input value was repriced")
    )
    monkeypatch.setattr(api, "fetch_fund_prices", lambda *args: nav)
    answer = call_api(
        "POST",
        "/api/holdings",
        json={
            "valuation_date": str(dates[-1].date()),
            "market": "jp",
            "fund_values_jpy": {fund: 120000},
            "scenario_months": 3,
        },
    )
    assert answer.status_code == 200, answer.text
    result = answer.json()
    assert result["total_value"] == 120000
    assert result["positions"][0]["quantity"] is None
    assert result["positions"][0]["price"] is None
    assert result["scenario"]["baseline"][-1]["typical"] == pytest.approx(0)


def test_scenario_for_funds_with_different_quote_dates(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=160)
    rakuten = "FUND:9I312179"
    invesco = "FUND:18312991"
    histories = {
        rakuten: pd.Series(10000.0, index=dates[1:], name=rakuten),
        invesco: pd.Series(10000.0, index=dates[:-1], name=invesco),
    }
    monkeypatch.setattr(
        api, "fetch_fund_prices", lambda symbol, *args: histories[symbol]
    )
    answer = call_api(
        "POST",
        "/api/holdings",
        json={
            "valuation_date": str(dates[-1].date()),
            "market": "jp",
            "fund_values_jpy": {rakuten: 10000, invesco: 20000},
            "scenario_months": 3,
        },
    )
    assert answer.status_code == 200, answer.text
    assert answer.json()["scenario"]["baseline"][-1]["typical"] == pytest.approx(0)
