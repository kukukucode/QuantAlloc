"""Daily-data liquidity estimators for QuantAlloc.

Two classical estimators that need only daily OHLCV data, so they can
run on the data QuantAlloc fetches from Yahoo Finance once High/Low
and Volume are also loaded (see ``src.data_provider.fetch_ohlcv``):

* Amihud (2002) illiquidity: mean(|daily return| / yen volume).
* Corwin & Schultz (2012) high-low spread: an effective bid-ask spread
  inferred from the ratio of the two-day high-low range to the one-day
  ranges.

Both are *approximations* of execution cost. Neither sees an order
book, so neither measures a true spread; they rank assets by
liquidity and give a per-asset transaction-cost rate that replaces
the flat rate in ``src.backtest.walk_forward_backtest`` through its
``cost_rates`` argument (build the frame with
:func:`estimate_cost_rates`).

References:
    Amihud, Y. (2002). Illiquidity and stock returns: cross-section
    and time-series effects. Journal of Financial Markets, 5(1),
    31-56.
    Corwin, S. A., & Schultz, P. (2012). A simple way to estimate
    bid-ask spreads from daily high and low prices. Journal of
    Finance, 67(2), 719-760.
"""

import math

import numpy as np
import pandas as pd

__all__ = [
    "amihud_illiquidity",
    "blended_cost_rate",
    "corwin_schultz_spread",
    "effective_cost_rate",
    "estimate_cost_rates",
]


def _validate_frame(frame: pd.DataFrame | pd.Series, name: str) -> pd.DataFrame:
    """Validate one price/volume frame and normalise it to a DataFrame."""
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas Series or DataFrame")
    if frame.empty:
        raise ValueError(f"{name} must not be empty")
    if not frame.index.is_unique:
        raise ValueError(f"{name} index must be unique")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} columns must be unique")
    if frame.isna().all().all():
        raise ValueError(f"{name} must contain at least one non-missing value")
    return frame.apply(pd.to_numeric, errors="coerce")


def _validate_aligned(
    first: pd.DataFrame, second: pd.DataFrame, first_name: str, second_name: str
) -> None:
    """Require two frames to share index and columns."""
    if not first.index.equals(second.index):
        raise ValueError(f"{first_name} and {second_name} must share the same index")
    if not first.columns.equals(second.columns):
        raise ValueError(
            f"{first_name} and {second_name} must share the same columns"
        )


def _validate_window(window: int) -> None:
    """Require a usable rolling window."""
    if isinstance(window, bool) or not isinstance(window, int):
        raise ValueError("window must be an integer")
    if window < 2:
        raise ValueError("window must be at least 2")


def _as_input_type(result: pd.DataFrame, was_series: bool) -> pd.DataFrame | pd.Series:
    """Return a Series when the caller passed a Series, else a DataFrame."""
    if was_series:
        return result.iloc[:, 0]
    return result


def amihud_illiquidity(
    prices: pd.DataFrame | pd.Series,
    share_volume: pd.DataFrame | pd.Series,
    window: int = 63,
    min_periods: int | None = None,
) -> pd.DataFrame | pd.Series:
    """Rolling Amihud (2002) illiquidity for each asset.

    For day ``t`` the daily illiquidity is ``|r_t| / (P_t * V_t)``
    where ``r_t`` is the simple daily return, ``P_t`` the close and
    ``V_t`` the share volume, so the denominator is the day's yen
    trading value. The result is the rolling mean of that ratio over
    ``window`` days.

    Args:
        prices: Date-indexed closes, one column per asset.
        share_volume: Date-indexed share volumes with the same index
            and columns as ``prices``.
        window: Rolling window in trading days (default 63, one
            quarter, matching QuantAlloc's default holding period).
        min_periods: Minimum number of valid days inside a window
            (default ``window // 2``).

    Returns:
        Same shape/type as ``prices``. Units are 1/yen: a value of
        ``1e-9`` means a 1% daily move is associated with roughly
        10 billion yen of trading value. Compare assets relatively
        (e.g. cross-sectional rank or median ratio) rather than
        reading the absolute level.

    Caveats:
        Zero or negative volume days are skipped (the ratio is
        undefined there), not treated as zero cost. Days with a
        non-positive close are skipped the same way. The estimator is
        noisy for thin names; prefer the rolling mean over a single
        day.
    """
    _validate_window(window)
    was_series = isinstance(prices, pd.Series)
    prices = _validate_frame(prices, "prices")
    share_volume = _validate_frame(share_volume, "share_volume")
    _validate_aligned(prices, share_volume, "prices", "share_volume")

    returns = prices.pct_change()
    yen_volume = prices * share_volume
    valid = (yen_volume > 0) & prices.gt(0) & returns.notna()
    ratio = returns.abs() / yen_volume.where(valid)
    result = ratio.rolling(
        window=window,
        min_periods=window // 2 if min_periods is None else min_periods,
    ).mean()
    return _as_input_type(result, was_series)


def corwin_schultz_spread(
    high: pd.DataFrame | pd.Series,
    low: pd.DataFrame | pd.Series,
    window: int = 21,
) -> pd.DataFrame | pd.Series:
    """Rolling Corwin & Schultz (2012) high-low spread estimate.

    For each pair of consecutive days the estimator compares the
    two-day high-low range with the two one-day ranges:

    * ``beta`` = mean of ``ln(H/L)^2`` summed over the two days,
    * ``gamma`` = ``ln(max(H) / min(L))^2`` over the two days,
    * ``alpha`` = ``(sqrt(2*beta) - sqrt(beta)) / (3 - 2*sqrt(2))``
      ``- sqrt(gamma / (3 - 2*sqrt(2)))``,
    * spread ``S`` = ``2 * (exp(alpha) - 1) / (1 + exp(alpha))``.

    Negative ``alpha`` (which happens when the two-day range is wide
    relative to the one-day ranges) is set to a zero spread, exactly
    as in the paper. ``beta`` and ``gamma`` are averaged over the
    ``window - 1`` adjacent day-pairs ending on each date.

    Args:
        high: Date-indexed daily highs, one column per asset.
        low: Date-indexed daily lows with the same index and columns.
        window: Rolling window in trading days (default 21, one
            month). At least two days are needed for one day-pair.

    Returns:
        Same shape/type as ``high``. Values are fractions of price
        (e.g. 0.01 = a 1% effective spread), clipped at zero. NaN
        where fewer than ``window - 1`` valid day-pairs are available
        or where High/Low are invalid.

    Caveats:
        The estimator assumes the high is the ask side and the low
        the bid side of the day's trading, which is only approximately
        true. It is biased upward by overnight price jumps and
        downward when the true spread is small relative to volatility.
        Use it as a cross-sectional liquidity ranking, not as a
        quoted spread.
    """
    _validate_window(window)
    was_series = isinstance(high, pd.Series)
    high = _validate_frame(high, "high")
    low = _validate_frame(low, "low")
    _validate_aligned(high, low, "high", "low")

    valid_prices = (high > 0) & (low > 0) & (high >= low)
    log_hl = np.log(high / low.where(valid_prices))
    log_hl = log_hl.where(valid_prices)

    pair_beta = log_hl.pow(2) + log_hl.shift(1).pow(2)
    pair_high = high.where(valid_prices).rolling(2).max()
    pair_low = low.where(valid_prices).rolling(2).min()
    pair_gamma = np.log(pair_high / pair_low).pow(2)

    pair_count = window - 1
    beta = pair_beta.rolling(window=pair_count, min_periods=pair_count).mean()
    gamma = pair_gamma.rolling(window=pair_count, min_periods=pair_count).mean()

    k = 3 - 2 * math.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    spread = spread.clip(lower=0.0)
    return _as_input_type(spread, was_series)


def effective_cost_rate(
    spread: pd.DataFrame | pd.Series | float,
    base_rate: float = 0.001,
    spread_cap: float = 0.02,
) -> pd.DataFrame | pd.Series | float:
    """Map an estimated spread to a one-way transaction-cost rate.

    ``cost = base_rate + 0.5 * min(spread, spread_cap)``

    The half-spread is the standard one-way cost proxy for a market
    order executed at the bid or the ask; ``base_rate`` covers
    commissions and fees that apply regardless of liquidity (the
    repo's current flat rate, 0.1% by default); ``spread_cap`` keeps
    extremely illiquid names from dominating the backtest.

    Args:
        spread: Corwin-Schultz spread fraction(s), as a scalar, Series
            or DataFrame. NaN spreads fall back to ``base_rate``.
        base_rate: Cost rate at zero spread (default 0.001).
        spread_cap: Maximum spread taken into account (default 0.02,
            i.e. a 2% spread contributes at most 1% to the cost rate).

    Returns:
        Same shape/type as ``spread``; a scalar stays a scalar.
    """
    if not math.isfinite(base_rate) or base_rate < 0:
        raise ValueError("base_rate must be a finite non-negative number")
    if not math.isfinite(spread_cap) or spread_cap <= 0:
        raise ValueError("spread_cap must be a finite positive number")

    if isinstance(spread, (pd.Series, pd.DataFrame)):
        capped = spread.clip(upper=spread_cap)
        rates = base_rate + 0.5 * capped
        return rates.fillna(base_rate)
    if not isinstance(spread, (int, float)) or isinstance(spread, bool):
        raise ValueError("spread must be a number, Series or DataFrame")
    if math.isnan(spread):
        return base_rate
    return base_rate + 0.5 * min(spread, spread_cap)


def estimate_cost_rates(
    high: pd.DataFrame | pd.Series,
    low: pd.DataFrame | pd.Series,
    base_rate: float = 0.001,
    spread_cap: float = 0.02,
    window: int = 21,
) -> pd.DataFrame | pd.Series:
    """Per-asset cost rates from daily High/Low, ready for the backtest.

    Combines :func:`corwin_schultz_spread` and
    :func:`effective_cost_rate`: each date's rate is the estimate
    using data up to and including that date, so the frame can be
    passed straight to ``walk_forward_backtest`` as ``cost_rates``
    (the backtest reads the row from the last training date, never a
    future row). Dates without enough history already carry
    ``base_rate`` because NaN spreads fall back to it.

    Args:
        high: Date-indexed daily highs, one column per asset.
        low: Date-indexed daily lows with the same index and columns.
        base_rate: Cost rate at zero spread (default 0.001); pass the
            backtest's ``transaction_cost_rate`` to keep the two in
            sync.
        spread_cap: Maximum spread taken into account (default 0.02).
        window: Corwin-Schultz window in trading days (default 21).

    Returns:
        Same shape/type as ``high``; one cost rate per asset and date.
    """
    spreads = corwin_schultz_spread(high, low, window=window)
    return effective_cost_rate(spreads, base_rate=base_rate, spread_cap=spread_cap)


def blended_cost_rate(
    trade_amounts: pd.Series, cost_rates: pd.Series
) -> float:
    """Turnover-weighted cost rate for one rebalance.

    ``sum(|trade_i| * rate_i) / sum(|trade_i|)`` where ``trade_i`` is
    the absolute weight change of asset ``i``. This is the rate that
    makes ``turnover * blended_rate`` equal the sum of per-asset
    costs, so it plugs straight into ``walk_forward_backtest``.

    Args:
        trade_amounts: Absolute weight changes, one entry per asset.
        cost_rates: Per-asset cost rates with the same index.

    Returns:
        The blended rate. Zero when nothing is traded.
    """
    if not isinstance(trade_amounts, pd.Series) or not isinstance(
        cost_rates, pd.Series
    ):
        raise ValueError("trade_amounts and cost_rates must be Series")
    if not trade_amounts.index.equals(cost_rates.index):
        raise ValueError("trade_amounts and cost_rates must share the same index")
    total = float(trade_amounts.abs().sum())
    if total == 0.0:
        return 0.0
    return float((trade_amounts.abs() * cost_rates).sum() / total)
