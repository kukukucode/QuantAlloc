"""Verify point-in-time liquidity and execution-cost replay."""

import pandas as pd
import pytest

from src.backtest import walk_forward_backtest
from src.execution import IMPACT_COEFFICIENT, order_fractions, replay_with_impact


def test_replay_uses_pretrade_history_and_scenario_capital():
    dates = pd.bdate_range("2024-01-01", periods=36)
    prices = pd.DataFrame(
        {
            "AAPL": [100.0 + i + (i % 2) * 2 for i in range(len(dates))],
            "MSFT": [100.0 + i * 0.2 + (i % 2) for i in range(len(dates))],
        },
        index=dates,
    )
    returns = prices.pct_change().iloc[25:35]
    backtest = walk_forward_backtest(
        returns,
        "equal_weight",
        estimation_window=0,
        holding_period=5,
        include_partial_period=True,
    )
    orders = order_fractions(backtest)
    evaluation_day = orders.index[1]
    execution_day = dates[dates.get_loc(evaluation_day) - 1]
    dates_of_orders = pd.Series([dates[24], execution_day], index=orders.index)
    notional = pd.DataFrame(1_000_000.0, index=dates, columns=prices.columns)
    starting_value = 100_000.0
    result = replay_with_impact(
        backtest, dates_of_orders, orders, prices, notional, starting_value
    )
    assert result.largest_order is not None
    assert result.largest_order.average_daily_notional == 1_000_000
    assert result.largest_order.date == execution_day.date()

    pretrade_value = (
        starting_value * (1 + backtest.net_returns.loc[:execution_day]).prod()
    )
    sizes = orders.loc[evaluation_day] * pretrade_value
    daily_volatility = (
        prices.loc[prices.index < execution_day].tail(21).pct_change().std()
    )
    expected_impact = float(
        (
            sizes * IMPACT_COEFFICIENT * daily_volatility * (sizes / 1_000_000) ** 0.5
        ).sum()
    )
    assert result.impact_cost == pytest.approx(expected_impact)
    expected_net = (1 + backtest.gross_returns.loc[evaluation_day]) * (
        1
        - backtest.transaction_costs.loc[evaluation_day]
        - expected_impact / pretrade_value
    ) - 1
    assert result.returns.loc[evaluation_day] == pytest.approx(expected_net)

    notional.loc[execution_day:] *= 100
    prices.loc[execution_day:] *= 100
    high_capital = replay_with_impact(
        backtest, dates_of_orders, orders, prices, notional, starting_value * 4
    )
    assert high_capital.impact_cost == pytest.approx(8 * expected_impact)

    fx = pd.Series(150.0, index=dates)
    fx.loc[execution_day:] = 200.0
    yen = replay_with_impact(
        backtest, dates_of_orders, orders, prices, notional, starting_value * 150, fx
    )
    assert yen.impact_cost == pytest.approx(150 * expected_impact)
    pd.testing.assert_series_equal(yen.returns, result.returns)
