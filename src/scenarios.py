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
) -> np.ndarray:
    """Return monthly 10th, 50th and 90th percentiles of buy-and-hold wealth."""
    monthly_closes = np.rint(np.linspace(0, paths.shape[1], months + 1)).astype(int)
    growth = log_returns[weights.index].to_numpy()[paths]
    np.cumsum(growth, axis=1, out=growth)
    with np.errstate(over="ignore", invalid="ignore"):
        wealth = np.exp(growth[:, monthly_closes[1:] - 1]) @ weights.to_numpy()
    if not np.isfinite(wealth).all():
        raise ValueError("scenario growth must be finite")
    quantiles = np.quantile(wealth - 1.0, [0.1, 0.5, 0.9], axis=0).T
    return np.vstack((np.zeros(3), quantiles))
