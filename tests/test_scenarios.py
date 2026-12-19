import numpy as np
import pandas as pd
import pytest

from src.scenarios import adjust_period, block_paths, scenario_quantiles


def test_adjustment_preserves_daily_residuals_and_other_assets():
    dates = pd.bdate_range("2024-01-01", periods=150)
    benchmark = pd.Series(np.linspace(-0.005, 0.005, len(dates)), index=dates)
    original = pd.DataFrame({"A": benchmark + 0.001, "B": benchmark * 2})
    interval = dates[10:60]
    original.loc[interval, "A"] += np.linspace(0.012, 0.028, len(interval))
    adjusted = adjust_period(original, benchmark, "A", interval[0], interval[-1])
    assert adjusted is not None
    pd.testing.assert_series_equal(adjusted["B"], original["B"])
    pd.testing.assert_frame_equal(adjusted.drop(interval), original.drop(interval))
    assert (
        adjusted.loc[interval, "A"] - benchmark.loc[interval]
    ).mean() == pytest.approx(0.001)
    assert adjusted.loc[interval, "A"].std() == pytest.approx(
        original.loc[interval, "A"].std()
    )
    assert adjust_period(original, benchmark, "A", dates[0], dates[-1]) is None


def test_scenarios_use_common_blocks_and_compound_each_holding():
    returns = pd.DataFrame({"A": np.log1p([0.01] * 126), "B": np.zeros(126)})
    weights = pd.Series({"A": 0.6, "B": 0.4})
    paths = block_paths(len(returns), 63)

    assert np.all(np.diff(paths[:, :10], axis=1) == 1)
    assert np.array_equal(paths, block_paths(len(returns), 63))
    result = scenario_quantiles(returns, weights, paths, months=3)
    np.testing.assert_allclose(result[0], 0)
    np.testing.assert_allclose(result[-1], 0.6 * (1.01**63 - 1))


@pytest.mark.parametrize(
    ("initial", "expected"),
    [(0.5, [0.5, 0.85, 1.5, 2.75]), (0.0, [0.0, 0.1, 0.25, 0.5])],
)
def test_month_end_deposits_use_original_allocation(initial, expected):
    returns = pd.DataFrame({"A": np.full(3, np.log(2)), "B": np.zeros(3)})
    weights = pd.Series({"A": 0.5, "B": 0.5})
    paths = np.tile(np.arange(3), (5, 1))

    result = scenario_quantiles(
        returns, weights, paths, months=3, cash_flows=(initial, 0.1)
    )

    np.testing.assert_allclose(
        result, np.repeat(np.array(expected)[:, None], 3, axis=1)
    )
