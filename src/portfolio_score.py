"""Relative scoring for comparable portfolio and benchmark performance."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isclose, isfinite
from typing import Literal

ScoreMetric = Literal["cagr", "volatility", "sharpe", "max_drawdown"]
MAX_POINTS = 25
# Percentages are decimal fractions. Drawdown is negative, so higher is better.
RULES: tuple[tuple[ScoreMetric, int, float], ...] = (
    ("cagr", 1, 0.001),
    ("volatility", -1, 0.001),
    ("sharpe", 1, 0.01),
    ("max_drawdown", 1, 0.001),
)


@dataclass(frozen=True)
class ScoreComponent:
    metric: ScoreMetric
    points: float


@dataclass(frozen=True)
class PortfolioScore:
    total: float
    components: list[ScoreComponent]


def score_portfolio(
    portfolio: Mapping[str, float | None], benchmark: Mapping[str, float | None]
) -> PortfolioScore | None:
    """Award 25, 12.5, or 0 points per metric relative to the benchmark."""
    components = []
    for metric, direction, tolerance in RULES:
        strategy_value, benchmark_value = portfolio.get(metric), benchmark.get(metric)
        if (
            strategy_value is None
            or benchmark_value is None
            or not isfinite(strategy_value)
            or not isfinite(benchmark_value)
        ):
            return None
        difference = strategy_value - benchmark_value
        tied = abs(difference) <= tolerance or isclose(
            abs(difference), tolerance, rel_tol=0, abs_tol=1e-12
        )
        points = float(MAX_POINTS) if direction * difference > 0 else 0.0
        if tied:
            points = MAX_POINTS / 2
        components.append(ScoreComponent(metric, points))
    return PortfolioScore(sum(component.points for component in components), components)
