"""Replay identical allocations with an additional daily-liquidity cost model."""

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.backtest import BacktestResult

LIQUIDITY_WINDOW = 20
IMPACT_COEFFICIENT = 0.5


class MissingLiquidity(ValueError):
    def __init__(self, symbol: str, day: pd.Timestamp) -> None:
        self.symbol = symbol
        self.day = day.date()
        super().__init__(f"Missing liquidity data for {symbol} before {self.day}")


@dataclass(frozen=True)
class LargestOrder:
    symbol: str
    date: date
    notional: float
    average_daily_notional: float
    participation: float


@dataclass(frozen=True)
class ImpactReplay:
    returns: pd.Series
    impact_cost: float
    largest_order: LargestOrder | None


def order_fractions(backtest: BacktestResult) -> pd.DataFrame:
    """Absolute buy and sell fractions from drifted holdings; entry is pre-funded."""
    return (backtest.target_weights - backtest.pre_rebalance_weights).abs()


def _trailing_liquidity(
    close: pd.Series, daily_notional: pd.Series, execution_day: pd.Timestamp
) -> tuple[float, float]:
    valid_close = close.where(np.isfinite(close) & (close > 0)).dropna()
    prior = valid_close.loc[valid_close.index < execution_day].tail(
        LIQUIDITY_WINDOW + 1
    )
    if len(prior) < LIQUIDITY_WINDOW + 1:
        return math.nan, math.nan
    volumes = daily_notional.reindex(prior.index[1:])
    if not (np.isfinite(volumes) & (volumes > 0)).all():
        return math.nan, math.nan
    return float(volumes.mean()), float(prior.pct_change().std(ddof=1))


def replay_with_impact(
    backtest: BacktestResult,
    execution_dates: pd.Series,
    orders: pd.DataFrame,
    adjusted_close: pd.DataFrame,
    daily_notional: pd.DataFrame,
    initial_capital: float,
    usd_to_base: pd.Series | None = None,
) -> ImpactReplay:
    """Deduct fixed cost and square-root impact from each period's gross returns."""
    value = initial_capital
    total_impact = 0.0
    net = backtest.net_returns.copy()
    largest_order: LargestOrder | None = None

    for period in backtest.periods.itertuples(index=False):
        evaluation_day = period.rebalance
        day = execution_dates.loc[evaluation_day]
        impact_rate = 0.0
        fractions = orders.loc[evaluation_day]
        for symbol, fraction in fractions[fractions > 0].items():
            average, volatility = _trailing_liquidity(
                adjusted_close[symbol], daily_notional[symbol], day
            )
            if usd_to_base is not None and not symbol.endswith(".T"):
                rates = usd_to_base.loc[usd_to_base.index < day].dropna()
                average *= float(rates.iloc[-1]) if not rates.empty else math.nan
            if (
                not math.isfinite(average)
                or average <= 0
                or not math.isfinite(volatility)
            ):
                raise MissingLiquidity(symbol, day)
            notional = value * fraction
            participation = notional / average
            impact_rate += (
                fraction * IMPACT_COEFFICIENT * volatility * math.sqrt(participation)
            )
            if largest_order is None or participation > largest_order.participation:
                largest_order = LargestOrder(
                    symbol, day.date(), notional, average, participation
                )

        fixed_rate = float(backtest.transaction_costs.loc[evaluation_day])
        if not math.isfinite(impact_rate) or fixed_rate + impact_rate >= 1:
            raise ValueError("total execution cost reaches portfolio value")
        if impact_rate:
            gross = float(backtest.gross_returns.loc[evaluation_day])
            net.loc[evaluation_day] = (1 + gross) * (1 - fixed_rate - impact_rate) - 1
        total_impact += value * impact_rate
        value *= float((1 + net.loc[period.test_start : period.test_end]).prod())
        if not math.isfinite(value) or not math.isfinite(total_impact):
            raise ValueError("simulation value is outside the finite range")

    return ImpactReplay(net, total_impact, largest_order)
