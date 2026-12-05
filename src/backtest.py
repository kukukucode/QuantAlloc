"""Walk-forward backtesting primitives for QuantAlloc."""

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from src.fast_backend import simulate_holding_period
from src.hrp import hierarchical_risk_parity_weights
from src.liquidity import blended_cost_rate
from src.black_litterman import implied_equilibrium_returns
from src.covariance import VALID_COVARIANCE_METHODS, estimate_covariance
from src.optimization import (
    black_litterman_weights,
    expected_returns,
    maximum_sharpe_weights,
    minimum_variance_weights,
)
from src.risk_parity import equal_risk_contribution_weights


VALID_STRATEGIES = frozenset(
    {
        "equal_weight",
        "minimum_variance",
        "maximum_sharpe",
        "risk_parity",
        "black_litterman",
        "hierarchical_risk_parity",
    }
)


@dataclass(frozen=True)
class BlackLittermanConfig:
    """Explicit BL inputs available when a portfolio is formed.

    market_weights must be supplied by the caller. view_returns contains
    annual views on total asset returns (P @ mu); view_uncertainty contains
    their covariance in squared annual-return units. Relative views use
    the difference of total returns. Static inputs must already be known
    before the first OOS period.
    """

    market_weights: pd.Series
    view_matrix: pd.DataFrame
    view_returns: pd.Series
    view_uncertainty: pd.DataFrame
    risk_aversion: float = 2.5
    tau: float = 0.05


BlackLittermanProvider = Callable[[pd.DataFrame], BlackLittermanConfig]


@dataclass(frozen=True)
class BacktestResult:
    """Gross/net OOS results and rebalance audit data."""

    gross_returns: pd.Series
    net_returns: pd.Series
    target_weights: pd.DataFrame
    pre_rebalance_weights: pd.DataFrame
    turnover: pd.Series
    transaction_costs: pd.Series
    periods: pd.DataFrame

    @property
    def returns(self) -> pd.Series:
        """Backward-compatible alias for gross returns."""
        return self.gross_returns

    @property
    def weights(self) -> pd.DataFrame:
        """Backward-compatible alias for target weights."""
        return self.target_weights


def _validate_backtest_inputs(
    asset_returns: pd.DataFrame,
    strategy: str,
    estimation_window: int = 504,
    holding_period: int = 63,
    risk_free_rate: float = 0.0,
    transaction_cost_rate: float = 0.001,
    covariance_method: str = "sample",
    *,
    include_partial_period: bool = False,
) -> pd.DataFrame:
    """Validate and copy inputs for a walk-forward backtest."""
    if strategy not in VALID_STRATEGIES:
        valid = ", ".join(sorted(VALID_STRATEGIES))
        raise ValueError(f"unknown strategy: {strategy}; expected one of {valid}")
    if covariance_method not in VALID_COVARIANCE_METHODS:
        raise ValueError(f"unknown covariance method: {covariance_method}")

    if isinstance(estimation_window, bool) or not isinstance(
        estimation_window,
        int,
    ):
        raise ValueError("estimation_window must be an integer of at least 2")
    if estimation_window < 2 and not (
        estimation_window == 0 and strategy == "equal_weight" and include_partial_period
    ):
        raise ValueError("estimation_window must be an integer of at least 2")

    if isinstance(holding_period, bool) or not isinstance(holding_period, int):
        raise ValueError("holding_period must be a positive integer")
    if holding_period <= 0:
        raise ValueError("holding_period must be a positive integer")

    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")
    if not math.isfinite(transaction_cost_rate):
        raise ValueError("transaction_cost_rate must be finite")
    if not 0.0 <= transaction_cost_rate < 1.0:
        raise ValueError(
            "transaction_cost_rate must be between 0.0 and 1.0"
        )

    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a non-empty DataFrame")
    if not isinstance(asset_returns.index, pd.DatetimeIndex):
        raise TypeError("asset_returns must use a DatetimeIndex")
    if not asset_returns.index.is_monotonic_increasing:
        raise ValueError("asset_returns index must be sorted in ascending order")
    if asset_returns.index.has_duplicates:
        raise ValueError("asset_returns index must be unique")
    if asset_returns.columns.has_duplicates:
        raise ValueError("asset_returns columns must be unique")

    minimum_observations = estimation_window + (
        1 if include_partial_period else holding_period
    )
    if len(asset_returns) < minimum_observations:
        raise ValueError(
            "asset_returns must contain at least "
            f"{minimum_observations} observations"
        )

    try:
        validated = asset_returns.apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("asset_returns must be numeric") from exc

    if validated.isna().any().any():
        raise ValueError("asset_returns must not contain missing values")
    if not np.isfinite(validated.to_numpy()).all():
        raise ValueError("asset_returns must contain only finite values")
    if (validated < -1.0).any().any():
        raise ValueError("asset_returns must not be less than -100%")

    return validated.copy()


def _validate_cost_rates(
    cost_rates: pd.DataFrame | None,
    validated: pd.DataFrame,
) -> pd.DataFrame | None:
    """Align optional per-asset cost rates to the validated returns.

    The rate in force on each return date is the most recent estimate
    on or before that date (forward-filled across the union of both
    indexes), so pricing a rebalance never reads an estimate produced
    inside its own holding period. Missing estimates stay NaN here
    and fall back to the flat transaction_cost_rate when a rebalance
    is priced.
    """
    if cost_rates is None:
        return None
    if not isinstance(cost_rates, pd.DataFrame) or cost_rates.empty:
        raise ValueError("cost_rates must be a non-empty DataFrame")
    if not isinstance(cost_rates.index, pd.DatetimeIndex):
        raise TypeError("cost_rates must use a DatetimeIndex")
    if cost_rates.columns.has_duplicates:
        raise ValueError("cost_rates columns must be unique")
    if set(cost_rates.columns) != set(validated.columns):
        raise ValueError("cost_rates columns must match asset_returns columns")

    try:
        numeric = cost_rates.apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("cost_rates must be numeric") from exc

    values = numeric.to_numpy()
    if np.isinf(values).any():
        raise ValueError("cost_rates must not contain infinite values")
    present = values[~np.isnan(values)]
    if (present < 0.0).any() or (present >= 1.0).any():
        raise ValueError("cost_rates must be between 0.0 and 1.0")

    numeric = numeric.reindex(columns=validated.columns)
    aligned = numeric.reindex(validated.index.union(numeric.index)).ffill()
    return aligned.reindex(validated.index)


def _calculate_weights(
    training_returns: pd.DataFrame,
    strategy: str,
    risk_free_rate: float,
    covariance_method: str,
    black_litterman: BlackLittermanConfig | BlackLittermanProvider | None = None,
    *,
    covariance: pd.DataFrame | None = None,
) -> pd.Series:
    """Calculate weights using training data only."""
    if strategy == "equal_weight":
        asset_count = len(training_returns.columns)
        return pd.Series(
            1.0 / asset_count,
            index=training_returns.columns,
            name="equal_weight",
        )

    if covariance is None:
        covariance = estimate_covariance(
            training_returns,
            method=covariance_method,
        )
    if strategy == "minimum_variance":
        return minimum_variance_weights(covariance)
    if strategy == "risk_parity":
        return equal_risk_contribution_weights(covariance)
    if strategy == "hierarchical_risk_parity":
        return hierarchical_risk_parity_weights(covariance)
    if strategy == "black_litterman":
        config = (
            black_litterman(training_returns.copy(deep=True))
            if callable(black_litterman)
            else black_litterman
        )
        if not isinstance(config, BlackLittermanConfig):
            raise ValueError("BL inputs must resolve to a BlackLittermanConfig")
        # Reverse optimization gives excess returns; the optimizer and
        # configured views use total returns, so add the annual risk-free rate.
        prior = implied_equilibrium_returns(
            config.market_weights, covariance, config.risk_aversion
        ) + risk_free_rate
        return black_litterman_weights(
            prior,
            covariance,
            config.view_matrix,
            config.view_returns,
            config.view_uncertainty,
            tau=config.tau,
            risk_free_rate=risk_free_rate,
        )

    historical_returns = expected_returns(training_returns)
    return maximum_sharpe_weights(
        historical_returns,
        covariance,
        risk_free_rate,
    )


def _holding_period_returns(
    target_weights: pd.Series,
    holding_returns: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Simulate buy-and-hold returns and ending drifted weights."""
    return simulate_holding_period(target_weights, holding_returns)


def walk_forward_backtest(
    asset_returns: pd.DataFrame,
    strategy: str,
    estimation_window: int = 504,
    holding_period: int = 63,
    risk_free_rate: float = 0.0,
    transaction_cost_rate: float = 0.001,
    covariance_method: str = "sample",
    *,
    black_litterman: BlackLittermanConfig | BlackLittermanProvider | None = None,
    include_partial_period: bool = False,
    asset_entry_dates: dict[str, pd.Timestamp] | None = None,
    cost_rates: pd.DataFrame | None = None,
    _covariance_cache: dict[tuple[int, int, str], pd.DataFrame] | None = None,
) -> BacktestResult:
    """Run a rolling, fixed-holding-period out-of-sample backtest.

    The black_litterman strategy requires explicit BL inputs: either a
    static BlackLittermanConfig known before the first OOS period, or a
    provider called with a copy of each training window only. Providers
    must not use future information from external sources or closures.
    Covariance and the implied prior are re-estimated at every rebalance.
    A rebalance is rejected if its transaction costs consume the full
    portfolio value or more; the net portfolio must remain investable.
    With entry dates, zero-training Equal Weight also rebalances when an
    asset first becomes eligible. Dates refer to the end of its first return.

    When cost_rates is given (see src.liquidity.estimate_cost_rates),
    each rebalance is priced at the turnover-weighted blend of the
    per-asset rates in force at the end of its training window
    instead of the flat transaction_cost_rate. Assets without an
    estimate on that date fall back to transaction_cost_rate, which
    therefore remains the base rate of the liquidity model.
    """
    validated = _validate_backtest_inputs(
        asset_returns,
        strategy,
        estimation_window,
        holding_period,
        risk_free_rate,
        transaction_cost_rate,
        covariance_method,
        include_partial_period=include_partial_period,
    )
    aligned_cost_rates = _validate_cost_rates(cost_rates, validated)
    if asset_entry_dates is not None and (
        strategy != "equal_weight"
        or estimation_window != 0
        or set(asset_entry_dates) != set(validated.columns)
        or any(day not in validated.index for day in asset_entry_dates.values())
        or min(asset_entry_dates.values(), default=pd.NaT) != validated.index[0]
    ):
        raise ValueError(
            "asset entry dates require zero-training Equal Weight and valid return dates"
        )
    if strategy == "black_litterman":
        if not isinstance(black_litterman, BlackLittermanConfig) and not callable(
            black_litterman
        ):
            raise ValueError(
                "black_litterman strategy requires a BlackLittermanConfig "
                "or a training-window provider"
            )
    elif black_litterman is not None:
        raise ValueError("BL inputs require strategy='black_litterman'")

    gross_return_periods: list[pd.Series] = []
    net_return_periods: list[pd.Series] = []
    weight_rows: list[pd.Series] = []
    pre_rebalance_rows: list[pd.Series] = []
    rebalance_dates: list[pd.Timestamp] = []
    period_rows: list[dict[str, pd.Timestamp]] = []
    turnover_values: list[float] = []
    transaction_cost_values: list[float] = []
    previous_ending_weights: pd.Series | None = None

    final_test_start = len(validated) - (1 if include_partial_period else holding_period)
    period_starts = list(range(estimation_window, final_test_start + 1, holding_period))
    if asset_entry_dates is not None:
        entry_positions = validated.index.get_indexer(asset_entry_dates.values())
        period_starts = sorted(set(period_starts).union(entry_positions))
    next_starts = [*period_starts[1:], len(validated)]
    for test_start_position, next_start in zip(period_starts, next_starts):
        train_start_position = test_start_position - estimation_window
        test_end_position = min(test_start_position + holding_period, next_start)

        training = validated.iloc[train_start_position:test_start_position]
        test = validated.iloc[test_start_position:test_end_position]
        if asset_entry_dates is not None:
            eligible = [
                symbol
                for symbol in validated.columns
                if asset_entry_dates[symbol] <= test.index[0]
            ]
            weights = pd.Series(1.0 / len(eligible), index=eligible, name=strategy).reindex(
                validated.columns, fill_value=0.0
            )
        elif _covariance_cache is not None and strategy != "equal_weight":
            # A fresh cache is shared only across runs on the same return data.
            # Position and estimator identify the exact training window.
            key = (train_start_position, test_start_position, covariance_method)
            if key not in _covariance_cache:
                _covariance_cache[key] = estimate_covariance(
                    training,
                    method=covariance_method,
                )
            weights = _calculate_weights(
                training,
                strategy,
                risk_free_rate,
                covariance_method,
                black_litterman,
                covariance=_covariance_cache[key],
            )
        else:
            weights = _calculate_weights(
                training,
                strategy,
                risk_free_rate,
                covariance_method,
                black_litterman,
            )
        weights = weights.reindex(validated.columns)

        if previous_ending_weights is None:
            before_rebalance = weights.copy()
            before_rebalance.name = "pre_rebalance_weight"
            turnover = 0.0
        else:
            before_rebalance = previous_ending_weights
            turnover = float((weights - before_rebalance).abs().sum())
        if aligned_cost_rates is None or turnover == 0.0:
            transaction_cost = turnover * transaction_cost_rate
        else:
            # Price the trade with the latest per-asset estimates
            # known at the end of the training window (the row just
            # before the holding period starts), never a row from
            # inside the holding period. Assets without an estimate
            # fall back to the flat base rate.
            latest_rates = aligned_cost_rates.iloc[
                test_start_position - 1
            ].fillna(transaction_cost_rate)
            transaction_cost = turnover * blended_cost_rate(
                (weights - before_rebalance).abs(), latest_rates
            )
        if transaction_cost >= 1.0:
            raise ValueError(
                "transaction costs must be less than portfolio value "
                f"at rebalance {test.index[0]}"
            )

        gross_returns, ending_weights = _holding_period_returns(weights, test)
        gross_returns.name = strategy
        net_returns = gross_returns.copy()
        net_returns.iloc[0] = (
            (1.0 + gross_returns.iloc[0]) * (1.0 - transaction_cost) - 1.0
        )
        net_returns.name = strategy
        gross_return_periods.append(gross_returns)
        net_return_periods.append(net_returns)

        rebalance_date = test.index[0]
        weight_rows.append(weights)
        pre_rebalance_rows.append(before_rebalance)
        rebalance_dates.append(rebalance_date)
        turnover_values.append(turnover)
        transaction_cost_values.append(transaction_cost)
        period_rows.append(
            {
                "rebalance": rebalance_date,
                "train_start": training.index[0] if not training.empty else pd.NaT,
                "train_end": training.index[-1] if not training.empty else pd.NaT,
                "test_start": test.index[0],
                "test_end": test.index[-1],
            }
        )
        previous_ending_weights = ending_weights

    combined_gross_returns = pd.concat(gross_return_periods)
    combined_gross_returns.name = strategy
    combined_net_returns = pd.concat(net_return_periods)
    combined_net_returns.name = strategy

    weight_history = pd.DataFrame(
        weight_rows,
        index=pd.DatetimeIndex(rebalance_dates, name="rebalance"),
    )
    weight_history = weight_history.reindex(columns=validated.columns)
    pre_rebalance_history = pd.DataFrame(
        pre_rebalance_rows,
        index=pd.DatetimeIndex(rebalance_dates, name="rebalance"),
    )
    pre_rebalance_history = pre_rebalance_history.reindex(
        columns=validated.columns
    )

    periods = pd.DataFrame(
        period_rows,
        columns=[
            "rebalance",
            "train_start",
            "train_end",
            "test_start",
            "test_end",
        ],
    )
    turnover_history = pd.Series(
        turnover_values,
        index=pd.DatetimeIndex(rebalance_dates, name="rebalance"),
        name="turnover",
    )
    transaction_cost_history = pd.Series(
        transaction_cost_values,
        index=pd.DatetimeIndex(rebalance_dates, name="rebalance"),
        name="transaction_cost",
    )

    return BacktestResult(
        gross_returns=combined_gross_returns,
        net_returns=combined_net_returns,
        target_weights=weight_history,
        pre_rebalance_weights=pre_rebalance_history,
        turnover=turnover_history,
        transaction_costs=transaction_cost_history,
        periods=periods,
    )
