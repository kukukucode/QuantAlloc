"""Conditional portfolio scenarios using common blocks of daily log returns."""

import numpy as np
import pandas as pd

BLOCK_LENGTH = 10
SIMULATIONS = 1000
REFERENCE_MINIMUM = 63


def adjust_period(
    log_returns: pd.DataFrame,
    benchmark_log_returns: pd.Series,
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame | None:
    """Match the interval's mean log excess return to the rest of the sample."""
    if symbol not in log_returns:
        return None
    selected = (log_returns.index >= start) & (log_returns.index <= end)
    if not selected.any() or (~selected).sum() < REFERENCE_MINIMUM:
        return None
    excess = log_returns[symbol] - benchmark_log_returns
    adjustment = excess.loc[selected].mean() - excess.loc[~selected].mean()
    adjusted = log_returns.copy()
    adjusted.loc[selected, symbol] -= adjustment
    return adjusted


def block_paths(history_length: int, horizon: int) -> np.ndarray:
    """Draw matching historical row indices for every asset and comparison."""
    blocks = (horizon + BLOCK_LENGTH - 1) // BLOCK_LENGTH
    starts = np.random.default_rng(0).integers(
        0, history_length - BLOCK_LENGTH + 1, size=(SIMULATIONS, blocks, 1)
    )
    return (starts + np.arange(BLOCK_LENGTH)).reshape(SIMULATIONS, -1)[:, :horizon]


def scenario_quantiles(
    log_returns: pd.DataFrame,
    weights: pd.Series,
    paths: np.ndarray,
    months: int,
    *,
    cash_flows: tuple[float, float] | None = None,
    annual_cost_changes: pd.Series | None = None,
) -> np.ndarray:
    """Return monthly return quantiles or wealth quantiles with cash flows.

    Cash flows specify the starting capital and a deposit at each month end.
    Each deposit buys holdings in the original allocation. Annual cost changes
    compound only over the projected months, on top of observed net returns.
    """
    monthly_closes = np.rint(np.linspace(0, paths.shape[1], months + 1)).astype(int)
    growth = log_returns[weights.index].to_numpy()[paths]
    np.cumsum(growth, axis=1, out=growth)
    month_end_growth = growth[:, monthly_closes[1:] - 1]
    if annual_cost_changes is not None:
        costs = annual_cost_changes.reindex(weights.index, fill_value=0.0).to_numpy()
        month_end_growth += np.arange(1, months + 1)[:, None] * np.log1p(-costs) / 12
    initial, monthly = (1.0, 0.0) if cash_flows is None else cash_flows
    allocation = weights.to_numpy()
    with np.errstate(over="ignore", invalid="ignore"):
        if monthly:
            factors = np.exp(np.diff(month_end_growth, axis=1, prepend=0.0))
            deposit = monthly * allocation
            holdings = initial * allocation
            wealth = np.empty(factors.shape[:2])
            for month, month_factors in enumerate(factors.swapaxes(0, 1)):
                holdings = holdings * month_factors + deposit
                wealth[:, month] = holdings.sum(axis=1)
        else:
            wealth = np.exp(month_end_growth) @ (initial * allocation)
    if not np.isfinite(wealth).all():
        raise ValueError("scenario growth must be finite")
    start = initial
    if cash_flows is None:
        wealth -= 1.0
        start = 0.0
    quantiles = np.quantile(wealth, [0.1, 0.5, 0.9], axis=0).T
    return np.vstack((np.full(3, start), quantiles))
