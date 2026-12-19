"""Verify the public analysis API and its coverage rules."""

import asyncio

import httpx
import numpy as np
import pandas as pd
import pytest

from src import api
from src.sample_config import BENCHMARK_TICKER, TICKERS

REQUEST = {
    "strategy": "hierarchical_risk_parity",
    "start_date": "2021-02-01",
    "end_date": "2023-09-01",
}


def call_api(method: str, path: str, **kwargs) -> httpx.Response:
    async def request() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://test"
        ) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(request())


def test_api_uses_prior_training_for_short_evaluation(
    sample_market_prices, monkeypatch
):
    assets, benchmark = sample_market_prices
    calls = []

    def fetch(tickers, start, end, *, fill_missing):
        calls.append((start, end, fill_missing))
        prices = benchmark if tickers == [BENCHMARK_TICKER] else assets
        return prices.loc[(prices.index >= start) & (prices.index < end)]

    monkeypatch.setattr(api, "fetch_prices", fetch)
    response = call_api(
        "POST",
        "/api/analysis",
        json=REQUEST | {"start_date": "2023-04-17", "end_date": "2023-04-21"},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert all(start < "2021-01-01" and end == "2023-04-22" for start, end, _ in calls)
    assert all(not filled for _, _, filled in calls)
    assert result["applied_strategy"] == REQUEST["strategy"]
    assert result["evaluation"] == {
        "start_date": "2023-04-17",
        "end_date": "2023-04-21",
        "observations": 5,
    }
    assert result["requested"]["tickers"] == TICKERS
    assert [row["label"] for row in result["performance"]] == [
        "Hierarchical Risk Parity (HRP)",
        "TOPIX",
    ]
    assert not result["annualized_metrics_available"]
    assert result["score"] is None
    assert all(
        row["cagr"] is None and row["period_return"] is not None
        for row in result["performance"]
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"start_date": "2024-01-01"},
        {"end_date": "invalid"},
        {"end_date": "9999-12-31"},
        {"strategy": "unknown"},
        {"market": "unknown"},
        {"market": "us", "tickers": ["7203.T"]},
        {"market": "us", "tickers": ["BTC-USD"]},
        {"market": "jp", "tickers": ["AAPL"]},
        {"market": "mixed", "tickers": ["AAPL", "MSFT"]},
        {"market": "mixed", "tickers": ["7203", "6758.T"]},
        {"market": "mixed", "tickers": ["AAPL", "7203", "7203.T"]},
        {"market": "us", "tickers": ["FUND:253425"]},
        {"tickers": ["FUND:000000"]},
        {"benchmarks": ["topix", "topix"]},
        {"benchmarks": []},
        {"tickers": ["7203", "7203.t"]},
        {"tickers": []},
        {"scenario": {"cash_flows": {"initial": 0, "monthly": 0}}},
        {"scenario": {"cash_flows": {"initial": 1, "monthly": -0.01}}},
        {"tickers": [str(7200 + index) for index in range(api.MAX_TICKERS + 1)]},
    ],
)
def test_api_rejects_invalid_requests_before_fetching(monkeypatch, overrides) -> None:
    def unexpected_fetch(*args):
        pytest.fail("invalid requests must not fetch prices")

    monkeypatch.setattr(api, "fetch_prices", unexpected_fetch)
    response = call_api("POST", "/api/analysis", json=REQUEST | overrides)
    assert response.status_code == 422


def test_equal_weight_adds_new_listing_after_its_first_close(monkeypatch):
    dates = pd.bdate_range("2024-09-02", periods=5)
    assets = pd.DataFrame(100.0, index=dates, columns=TICKERS)
    new_ticker = TICKERS[-1]
    assets.loc[dates[:2], new_ticker] = float("nan")
    assets.loc[dates[2] :, new_ticker] = [200.0, 220.0, 220.0]
    benchmark = pd.DataFrame(100.0, index=dates, columns=[BENCHMARK_TICKER])

    def fetch(tickers, *args, **kwargs):
        return benchmark if tickers == [BENCHMARK_TICKER] else assets

    monkeypatch.setattr(api, "fetch_prices", fetch)
    params = REQUEST | {
        "strategy": "equal_weight",
        "start_date": "2024-09-03",
        "end_date": "2024-09-06",
    }
    response = call_api("POST", "/api/analysis", json=params)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["evaluation"]["observations"] == 4
    assert result["initial_valuation_date"] == "2024-09-02"
    assert result["ending_weights"] == pytest.approx(
        {ticker: (1.1 if ticker == new_ticker else 1.0) / 10.1 for ticker in TICKERS}
    )
    assert [result["entry_dates"][ticker] for ticker in TICKERS[:-1]] == [
        "2024-09-03"
    ] * 9
    assert result["entry_dates"][new_ticker] == "2024-09-05"
    assert result["unavailable_tickers"] == []
    assert [
        point["strategy"] for point in result["cumulative_returns"][:2]
    ] == pytest.approx([0.0, 0.0])
    # The new stock's first +10% day contributes 1%, less the cost of buying 10%.
    assert result["cumulative_returns"][2]["strategy"] == pytest.approx(
        1.01 * (1 - 0.2 * 0.001) - 1
    )
    assert (
        result["performance"][0]["period_return"]
        == result["cumulative_returns"][-1]["strategy"]
    )
    assert all(
        row["sharpe"] is None and row["volatility"] is None
        for row in result["performance"]
    )

    fallback = call_api(
        "POST", "/api/analysis", json=params | {"strategy": "minimum_variance"}
    )
    assert fallback.status_code == 200
    assert fallback.json()["applied_strategy"] == "equal_weight"


def test_scenario_adjusts_only_the_projection(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=210)
    assets = pd.DataFrame({"7203.T": 0.002, "6758.T": 0.001}, index=dates)
    assets.loc[dates[25:100], "7203.T"] = 0.025
    prices = (1 + assets).cumprod() * 100
    benchmark = pd.DataFrame(
        {BENCHMARK_TICKER: 100 * 1.001 ** np.arange(len(dates))}, index=dates
    )

    def fetch(tickers, *args, **kwargs):
        return benchmark if tickers == [BENCHMARK_TICKER] else prices

    monkeypatch.setattr(api, "fetch_prices", fetch)
    params = {
        "strategy": "equal_weight",
        "tickers": ["7203.T", "6758.T"],
        "start_date": str(dates[1].date()),
        "end_date": str(dates[-1].date()),
    }
    baseline = call_api("POST", "/api/analysis", json=params).json()
    adjustment = {
        "ticker": "7203.T",
        "start_date": str(dates[25].date()),
        "end_date": str(dates[99].date()),
    }
    answer = call_api(
        "POST",
        "/api/analysis",
        json=params | {"scenario": {"months": 3, "adjustment": adjustment}},
    )
    assert answer.status_code == 200, answer.text
    payload = answer.json()
    assert payload["performance"] == baseline["performance"]
    assert payload["cumulative_returns"] == baseline["cumulative_returns"]
    scenario = payload["scenario"]
    assert scenario["baseline"][0] == {
        "month": 0,
        "pessimistic": 0,
        "typical": 0,
        "optimistic": 0,
    }
    assert [point["month"] for point in scenario["adjusted"]] == [0, 1, 2, 3]
    end = scenario["baseline"][-1]
    assert end["pessimistic"] <= end["typical"] <= end["optimistic"]
    assert scenario["adjusted"][-1]["typical"] < end["typical"]
    assert scenario["value_unit"] == "return"
    missing_reference = call_api(
        "POST",
        "/api/analysis",
        json=params
        | {
            "scenario": {
                "adjustment": {
                    "ticker": "7203.T",
                    "start_date": params["start_date"],
                    "end_date": params["end_date"],
                }
            }
        },
    ).json()["scenario"]
    assert missing_reference["baseline"]
    assert missing_reference["adjusted"] is None
    assert missing_reference["adjustment_unavailable_reason"]


def test_scenario_includes_month_end_deposits_with_zero_initial_investment(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=130)
    prices = pd.DataFrame(100.0, index=dates, columns=["7203.T"])
    benchmark = prices.rename(columns={"7203.T": BENCHMARK_TICKER})

    def fetch(tickers, *args, **kwargs):
        return benchmark if tickers == [BENCHMARK_TICKER] else prices

    monkeypatch.setattr(api, "fetch_prices", fetch)
    response = call_api(
        "POST",
        "/api/analysis",
        json={
            "strategy": "equal_weight",
            "tickers": ["7203.T"],
            "start_date": "2024-01-01",
            "end_date": str(dates[-1].date()),
            "scenario": {"months": 3, "cash_flows": {"initial": 0, "monthly": 1}},
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["performance"][0]["period_return"] == 0
    scenario = payload["scenario"]
    assert scenario["value_unit"] == "capital_multiple"
    assert [point["typical"] for point in scenario["baseline"]] == [0, 1, 2, 3]


def test_api_can_show_one_return_before_a_later_listing(monkeypatch):
    dates = pd.bdate_range("2024-09-02", periods=4)
    tickers = ["7203.T", "130A.T"]
    prices = pd.DataFrame(
        {
            tickers[0]: [100.0, 102.0, 103.0, 104.0],
            tickers[1]: [None, None, 100.0, 120.0],
        },
        index=dates,
    )

    def fetch(symbols, *args, **kwargs):
        if symbols == [BENCHMARK_TICKER]:
            return pd.DataFrame(100.0, index=dates, columns=symbols)
        return prices[symbols]

    monkeypatch.setattr(api, "fetch_prices", fetch)
    response = call_api(
        "POST",
        "/api/analysis",
        json=REQUEST
        | {
            "strategy": "equal_weight",
            "tickers": tickers,
            "start_date": "2024-09-03",
            "end_date": "2024-09-03",
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["evaluation"]["observations"] == 1
    assert result["unavailable_tickers"] == [tickers[1]]
    assert result["performance"][0]["period_return"] == pytest.approx(0.02)
    assert result["performance"][0]["cagr"] is None


def test_single_stock_analysis_matches_buy_and_hold_across_rebalances(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=147)
    trend = pd.Series(range(len(dates)), index=dates, dtype=float)
    prices = pd.DataFrame({"AAPL": 100 + trend, "VOO": 100 + trend * 0.6}, index=dates)
    monkeypatch.setattr(
        api, "fetch_prices", lambda tickers, *args, **kwargs: prices[tickers]
    )

    response = call_api(
        "POST",
        "/api/analysis",
        json={
            "market": "us",
            "tickers": ["AAPL"],
            "benchmarks": ["sp500"],
            "strategy": "equal_weight",
            "start_date": dates[1].date().isoformat(),
            "end_date": dates[-1].date().isoformat(),
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["evaluation"]["observations"] == len(dates) - 1
    assert result["performance"][0]["period_return"] == pytest.approx(
        prices["AAPL"].iloc[-1] / prices["AAPL"].iloc[0] - 1
    )
    assert result["benchmark_label"] == "S&P 500"
    assert result["score"] is not None


def test_impact_comparison_uses_the_same_evaluation_and_preserves_baseline(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=155)
    prices = pd.DataFrame(
        {
            "AAPL": [100.0 + i + i % 2 for i in range(len(dates))],
            "MSFT": [100.0 + i / 3 for i in range(len(dates))],
            "VOO": [100.0 + i / 4 for i in range(len(dates))],
        },
        index=dates,
    )
    monkeypatch.setattr(
        api, "fetch_prices", lambda tickers, *args, **kwargs: prices[tickers]
    )
    payload = {
        "market": "us",
        "tickers": ["AAPL", "MSFT"],
        "benchmarks": ["sp500"],
        "strategy": "equal_weight",
        "start_date": dates[1].date().isoformat(),
        "end_date": dates[-1].date().isoformat(),
    }
    baseline = call_api("POST", "/api/analysis", json=payload).json()
    args = payload | {"impact_initial_capital": 100_000}
    volume = pd.DataFrame(10_000_000.0, index=dates, columns=prices.columns)
    monkeypatch.setattr(
        api,
        "fetch_liquidity_history",
        lambda tickers, *a: (prices[tickers], volume[tickers]),
    )
    response = call_api("POST", "/api/analysis", json=args)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["evaluation"] == baseline["evaluation"]
    assert result["performance"] == baseline["performance"]
    assert result["score"] == baseline["score"]
    impact = result["execution"]
    assert impact["fixed_cost_bps"] == 10
    assert impact["impact_cost"] > 0
    assert (
        impact["performance"]["period_return"]
        < baseline["performance"][0]["period_return"]
    )
    assert all(point["impact"] is not None for point in result["cumulative_returns"])

    volume.loc[:, "AAPL"] = float("nan")
    result = call_api("POST", "/api/analysis", json=args).json()
    assert result["performance"] == baseline["performance"]
    assert result["execution"]["performance"] is None
    assert "AAPL" in result["execution"]["unavailable_reason"]


def test_api_does_not_count_returns_from_before_a_price_gap(monkeypatch):
    dates = pd.bdate_range("2024-09-02", periods=5)
    prices = pd.DataFrame({"7203.T": [100.0, None, 200.0, 210.0, None]}, index=dates)

    def fetch(symbols, *args, **kwargs):
        if symbols == [BENCHMARK_TICKER]:
            return pd.DataFrame(100.0, index=dates, columns=symbols)
        return prices

    monkeypatch.setattr(api, "fetch_prices", fetch)
    response = call_api(
        "POST",
        "/api/analysis",
        json=REQUEST
        | {
            "strategy": "equal_weight",
            "tickers": ["7203"],
            "start_date": "2024-09-04",
            "end_date": "2024-09-06",
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["evaluation"] == {
        "start_date": "2024-09-05",
        "end_date": "2024-09-05",
        "observations": 1,
    }
    assert result["performance"][0]["period_return"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("market", "inputs", "tickers", "benchmark", "label", "currency"),
    [
        ("jp", [" 130a ", "6758.t"], ["130A.T", "6758.T"], "1306.T", "TOPIX", "JPY"),
        ("us", ["brk.b", "msft"], ["BRK-B", "MSFT"], "VOO", "S&P 500", "USD"),
    ],
)
def test_api_uses_selected_market_and_tickers(
    monkeypatch,
    sample_market_prices,
    market,
    inputs,
    tickers,
    benchmark,
    label,
    currency,
) -> None:
    asset_prices, benchmark_prices = sample_market_prices
    calls = []

    def fetch(symbols, *args, **kwargs):
        calls.append(symbols)
        if symbols == [benchmark]:
            return benchmark_prices.set_axis(symbols, axis="columns")
        return asset_prices.iloc[:, : len(symbols)].set_axis(symbols, axis="columns")

    monkeypatch.setattr(api, "fetch_prices", fetch)
    response = call_api(
        "POST", "/api/analysis", json=REQUEST | {"market": market, "tickers": inputs}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert calls == [tickers, [benchmark]]
    assert payload["requested"]["tickers"] == tickers
    assert payload["benchmark_ticker"] == benchmark
    assert payload["benchmark_label"] == label
    assert payload["currency"] == currency
    assert payload["performance"][1]["label"] == label
    assert payload["score"] is not None
    assert payload["score"]["total"] == pytest.approx(
        sum(component["points"] for component in payload["score"]["components"])
    )
    assert len(payload["cumulative_returns"]) == payload["evaluation"]["observations"]


def test_mixed_portfolio_values_assets_and_benchmark_in_yen(monkeypatch):
    dates = pd.bdate_range("2024-09-02", periods=6)
    prices = pd.DataFrame(
        {
            "7203.T": [100, None, 105, 110, 110, 110],
            "AAPL": [100, 105, None, 110, 110, 110],
            "1306.T": [100, None, 100, 100, 100, 100],
            "VOO": [100, 100, None, 100, 100, 100],
            api.USDJPY_TICKER: [100, 105, 105, 110, None, 110],
        },
        index=dates,
    )

    def fetch(symbols, *args, **kwargs):
        return prices[symbols]

    monkeypatch.setattr(api, "fetch_prices", fetch)
    response = call_api(
        "POST",
        "/api/analysis",
        json={
            "market": "mixed",
            "tickers": ["7203", "aapl"],
            "strategy": "equal_weight",
            "start_date": "2024-09-03",
            "end_date": "2024-09-09",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["currency"] == "JPY"
    assert payload["requested"]["tickers"] == ["7203.T", "AAPL"]
    assert [point["date"] for point in payload["cumulative_returns"]] == [
        "2024-09-05",
        "2024-09-09",
    ]
    assert payload["skipped_sessions"] == 1
    assert payload["missing_quotes"] == {"2024-09-06": ["USD/JPY", "AAPL", "VOO"]}
    assert payload["score"] is None
    # Across the separate holidays, Toyota gained 10% and Apple 21% in yen.
    assert payload["performance"][0]["period_return"] == pytest.approx(0.155)
    assert payload["performance"][1]["period_return"] == pytest.approx(0.05)


def test_unified_search_keeps_available_sources_when_one_fails(monkeypatch):
    def fail(query):
        raise OSError("search provider unavailable")

    monkeypatch.setattr(api, "search_japanese_symbols", fail)
    monkeypatch.setattr(
        api, "search_us_symbols", lambda query: [api.SymbolMatch("VTI", query)]
    )
    response = call_api("GET", "/api/instruments", params={"q": " オルカン "})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["matches"]["jp"] == []
    assert result["matches"]["us"] == [{"symbol": "VTI", "name": "オルカン"}]
    assert result["matches"]["fund"][0]["symbol"] == "FUND:253425"
    assert result["unavailable_markets"] == ["jp"]


def test_fund_and_us_equity_with_multiple_benchmarks_and_missing_quote(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=140)
    moves = pd.Series([0, 1, 2, 1, 3] * 28, index=dates)
    growth = pd.Series(range(len(dates)), index=dates) + moves
    nav = 100 + growth * 0.7
    stock = 100 + growth
    stock.iloc[80] = float("nan")
    prices = pd.DataFrame(
        {
            "AAPL": stock,
            "1306.T": 100 + growth * 0.20,
            "VOO": 100 + growth * 0.45,
            api.USDJPY_TICKER: 150 + growth * 0.05,
        },
        index=dates,
    )
    monkeypatch.setattr(api, "fetch_prices", lambda tickers, *a, **k: prices[tickers])
    monkeypatch.setattr(api, "fetch_fund_prices", lambda symbol, *a: nav.rename(symbol))
    response = call_api(
        "POST",
        "/api/analysis",
        json={
            "market": "mixed",
            "tickers": ["FUND:253425", "AAPL"],
            "benchmarks": ["all_country", "sp500", "topix"],
            "strategy": "equal_weight",
            "start_date": dates[1].date().isoformat(),
            "end_date": dates[-1].date().isoformat(),
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["currency"] == "JPY"
    assert data["evaluation"]["observations"] == 138
    assert data["missing_quotes"] == {dates[80].date().isoformat(): ["AAPL"]}
    assert data["annualized_metrics_available"]
    assert all(benchmark["score"] is not None for benchmark in data["benchmarks"])
    assert list(data["cumulative_returns"][-1]["benchmarks"]) == [
        "all_country",
        "sp500",
        "topix",
    ]
    values = data["cumulative_returns"][-1]["benchmarks"]
    assert values["all_country"] == pytest.approx(nav.iloc[-1] / nav.iloc[0] - 1)
    usd_benchmark = prices["VOO"] * prices[api.USDJPY_TICKER]
    assert values["sp500"] == pytest.approx(
        usd_benchmark.iloc[-1] / usd_benchmark.iloc[0] - 1
    )


def test_api_serializes_undefined_sharpe_as_null(
    monkeypatch, sample_market_prices
) -> None:
    def fetch(tickers, *args, **kwargs):
        return pd.DataFrame(100.0, index=sample_market_prices[0].index, columns=tickers)

    monkeypatch.setattr(api, "fetch_prices", fetch)
    response = call_api(
        "POST", "/api/analysis", json=REQUEST | {"strategy": "equal_weight"}
    )
    assert response.status_code == 200, response.text
    assert all(row["sharpe"] is None for row in response.json()["performance"])
    assert response.json()["score"] is None
