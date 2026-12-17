"""Covariance estimators for portfolio construction."""

import pandas as pd
from sklearn.covariance import LedoitWolf

from src.validation import validate_asset_returns, validate_periods_per_year

VALID_COVARIANCE_METHODS = frozenset({"sample", "ledoit_wolf"})


def _validate_inputs(
    asset_returns: pd.DataFrame,
    method: str,
    periods_per_year: int,
) -> pd.DataFrame:
    if method not in VALID_COVARIANCE_METHODS:
        raise ValueError(f"unknown covariance method: {method}")
    validate_periods_per_year(periods_per_year)
    return validate_asset_returns(asset_returns)


def estimate_covariance(
    asset_returns: pd.DataFrame,
    method: str = "sample",
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Estimate and annualize an asset covariance matrix."""
    validated = _validate_inputs(
        asset_returns,
        method,
        periods_per_year,
    )
    if method == "sample":
        return validated.cov() * periods_per_year

    model = LedoitWolf().fit(validated.to_numpy(dtype=float))
    return pd.DataFrame(
        model.covariance_ * periods_per_year,
        index=validated.columns,
        columns=validated.columns,
    )
