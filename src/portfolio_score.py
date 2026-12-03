"""Relative scoring for comparable portfolio and benchmark performance."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Literal

ScoreMetric = Literal["cagr", "volatility", "sharpe", "max_drawdown"]
MAX_POINTS = 25
# Percentages are decimal fractions. Drawdown is negative, so higher is better.
# Metric, favorable direction, tie tolerance, and difference for a full swing.
RULES: tuple[tuple[ScoreMetric, int, float, float], ...] = (
    ("cagr", 1, 0.001, 0.10),
    ("volatility", -1, 0.001, 0.10),
    ("sharpe", 1, 0.01, 0.50),
    ("max_drawdown", 1, 0.001, 0.10),
)


@dataclass(frozen=True)
class ScoreComponent:
    metric: ScoreMetric
    points: float
    difference: float


@dataclass(frozen=True)
class PortfolioScore:
    total: float
    components: list[ScoreComponent]


def score_portfolio(
    portfolio: Mapping[str, float | None], benchmark: Mapping[str, float | None]
) -> PortfolioScore | None:
    """Interpolate points from the benchmark gap, starting at 12.5 for a tie."""
    components = []
    for metric, direction, tolerance, full_swing in RULES:
        strategy_value, benchmark_value = portfolio.get(metric), benchmark.get(metric)
        if (
            strategy_value is None
            or benchmark_value is None
            or not isfinite(strategy_value)
            or not isfinite(benchmark_value)
        ):
            return None
        difference = strategy_value - benchmark_value
        magnitude = min(
            1.0, max(0.0, abs(difference) - tolerance) / (full_swing - tolerance)
        )
        direction_of_difference = direction if difference >= 0 else -direction
        points = round(MAX_POINTS / 2 * (1 + direction_of_difference * magnitude), 1)
        components.append(ScoreComponent(metric, points, difference))
    return PortfolioScore(round(sum(item.points for item in components), 1), components)
