"""Contract tests for the shared validation helpers.

The error messages are matched by existing module tests, so they are
pinned here as the single source of truth.
"""

import numpy as np
import pandas as pd
import pytest

from src.validation import validate_asset_returns, validate_periods_per_year


@pytest.mark.parametrize("value", [0, -1, True, 252.0, "252"])
def test_periods_per_year_rejects_non_positive_integers(value):
    with pytest.raises(ValueError, match="periods_per_year must be a positive integer"):
        validate_periods_per_year(value)


def test_periods_per_year_accepts_positive_integer():
    validate_periods_per_year(252)


def _frame():
    return pd.DataFrame({"A": [0.01, -0.02], "B": [0.03, 0.0]})


def test_asset_returns_returns_numeric_frame():
    validated = validate_asset_returns(_frame())
    assert validated.shape == (2, 2)


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame(), "asset_returns must be a non-empty DataFrame"),
        (
            pd.DataFrame({"A": [0.01]}),
            "asset_returns must contain at least two observations",
        ),
        (
            pd.DataFrame([[0.01, 0.02], [0.03, 0.04]], columns=["A", "A"]),
            "asset_returns columns must be unique",
        ),
        (
            pd.DataFrame({"A": ["x", "y"]}),
            "asset_returns must be numeric",
        ),
        (
            pd.DataFrame({"A": [0.01, np.nan]}),
            "asset_returns must not contain missing values",
        ),
        (
            pd.DataFrame({"A": [0.01, np.inf]}),
            "asset_returns must contain only finite values",
        ),
    ],
)
def test_asset_returns_rejects_invalid_frames(frame, message):
    with pytest.raises(ValueError, match=message):
        validate_asset_returns(frame)
