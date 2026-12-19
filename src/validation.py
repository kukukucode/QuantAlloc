"""Shared input validation for QuantAlloc modules.

Error messages are part of the public contract: several modules raise
``ValueError`` with identical wording, and tests match on it. Keep the
messages here unchanged when refactoring callers onto these helpers.
"""

import numpy as np
import pandas as pd


def validate_periods_per_year(periods_per_year: int) -> None:
    """Require a positive integer number of periods per year."""
    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year <= 0
    ):
        raise ValueError("periods_per_year must be a positive integer")


def validate_asset_returns(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Require a numeric, finite, duplicate-free returns frame.

    Returns the frame converted to numeric dtypes. At least two
    observations are required, matching the covariance and
    diversification callers that share this contract.
    """
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a non-empty DataFrame")
    if len(asset_returns) < 2:
        raise ValueError("asset_returns must contain at least two observations")
    if asset_returns.columns.has_duplicates:
        raise ValueError("asset_returns columns must be unique")

    try:
        validated = asset_returns.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("asset_returns must be numeric") from exc

    if validated.isna().any().any():
        raise ValueError("asset_returns must not contain missing values")
    if not np.isfinite(validated.to_numpy(dtype=float)).all():
        raise ValueError("asset_returns must contain only finite values")

    return validated
