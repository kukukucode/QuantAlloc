"""Diversification analysis for QuantAlloc portfolios."""

import pandas as pd

from src.portfolio import validate_weights
from src.validation import validate_asset_returns, validate_periods_per_year


def correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate the correlation matrix of daily asset returns."""
    validated = validate_asset_returns(asset_returns)
    return validated.corr()


def covariance_matrix(
    asset_returns: pd.DataFrame,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Calculate the annualized covariance matrix of asset returns."""
    validate_periods_per_year(periods_per_year)

    validated = validate_asset_returns(asset_returns)
    return validated.cov() * periods_per_year


def hhi(weights: pd.Series) -> float:
    """Calculate the Herfindahl-Hirschman concentration index."""
    if not isinstance(weights, pd.Series):
        raise TypeError("weights must be a pandas Series")

    validated = validate_weights(weights, list(weights.index))
    return float(validated.pow(2).sum())


def effective_number_of_assets(weights: pd.Series) -> float:
    """Calculate the effective number of assets as the inverse HHI."""
    return 1.0 / hhi(weights)
