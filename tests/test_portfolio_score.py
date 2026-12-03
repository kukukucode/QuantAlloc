"""Verify relative scores and the treatment of undefined performance."""

import pytest

from src.portfolio_score import score_portfolio

BENCHMARK = {"cagr": 0.08, "volatility": 0.15, "sharpe": 0.70, "max_drawdown": -0.20}


def test_better_and_worse_performance_score_at_the_expected_ends() -> None:
    stronger = {"cagr": 0.19, "volatility": 0.04, "sharpe": 1.3, "max_drawdown": -0.07}
    weak = score_portfolio(BENCHMARK, stronger)
    strong = score_portfolio(stronger, BENCHMARK)
    assert weak is not None and strong is not None
    assert weak.total == 0 and strong.total == 100


def test_small_differences_and_signed_drawdowns() -> None:
    portfolio = {
        "cagr": 0.081,
        "volatility": 0.18,
        "sharpe": 0.71,
        "max_drawdown": -0.18,
    }
    score = score_portfolio(portfolio, BENCHMARK)
    assert score is not None
    assert {item.metric: item.points for item in score.components} == {
        "cagr": 12.5,
        "volatility": 8.8,
        "sharpe": 12.5,
        "max_drawdown": 14.9,
    }
    assert score.total == 48.7
    assert score.components[-1].difference == pytest.approx(0.02)


@pytest.mark.parametrize("unavailable", [None, float("nan"), float("inf")])
def test_missing_metrics_cannot_produce_a_score(unavailable) -> None:
    assert score_portfolio(BENCHMARK | {"sharpe": unavailable}, BENCHMARK) is None
