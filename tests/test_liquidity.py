"""Tests for daily-data liquidity estimators."""

import math

import pandas as pd
import pytest

from src.liquidity import (
    amihud_illiquidity,
    blended_cost_rate,
    corwin_schultz_spread,
    effective_cost_rate,
    estimate_cost_rates,
)

DATES = pd.date_range("2026-01-05", periods=5, freq="B")


def _reference_corwin_schultz(high: list[float], low: list[float]) -> float:
    """Independent loop implementation of one Corwin-Schultz window.

    Averages beta and gamma over all adjacent day-pairs, then applies
    the paper's alpha/spread formula with the zero floor. Used only
    to cross-check the vectorised implementation.
    """
    k = 3 - 2 * math.sqrt(2)
    betas = []
    gammas = []
    for t in range(1, len(high)):
        beta = math.log(high[t - 1] / low[t - 1]) ** 2 + math.log(
            high[t] / low[t]
        ) ** 2
        gamma = math.log(max(high[t - 1], high[t]) / min(low[t - 1], low[t])) ** 2
        betas.append(beta)
        gammas.append(gamma)
    beta = sum(betas) / len(betas)
    gamma = sum(gammas) / len(gammas)
    alpha = (math.sqrt(2 * beta) - math.sqrt(beta)) / k - math.sqrt(gamma / k)
    if alpha <= 0:
        return 0.0
    return 2 * (math.exp(alpha) - 1) / (1 + math.exp(alpha))


def test_amihud_matches_hand_computed_value() -> None:
    # Prices 100 -> 102 -> 101 -> 103, shares 1000/2000/1500/1200.
    # |r| / yen volume per day, then the mean over the 3-day window.
    prices = pd.Series(
        [100.0, 102.0, 101.0, 103.0], index=DATES[:4], name="A"
    )
    shares = pd.Series(
        [1000.0, 2000.0, 1500.0, 1200.0], index=DATES[:4], name="A"
    )

    result = amihud_illiquidity(prices, shares, window=3)

    expected = (
        abs(102 / 100 - 1) / (102 * 2000)
        + abs(101 / 102 - 1) / (101 * 1500)
        + abs(103 / 101 - 1) / (103 * 1200)
    ) / 3
    assert result.iloc[-1] == pytest.approx(expected, rel=1e-9)
    # min_periods defaults to window // 2 = 1, so only the first row
    # (no return yet) is NaN; the 3rd row averages the 2 valid ratios.
    assert pd.isna(result.iloc[0])
    assert result.iloc[2] == pytest.approx(
        (abs(102 / 100 - 1) / (102 * 2000) + abs(101 / 102 - 1) / (101 * 1500))
        / 2,
        rel=1e-9,
    )


def test_amihud_skips_zero_volume_days() -> None:
    # Day 2 has zero volume: its ratio is undefined and must not
    # enter the rolling mean (the mean is over the other 3 days).
    prices = pd.Series(
        [100.0, 102.0, 101.0, 103.0, 104.0], index=DATES, name="A"
    )
    shares = pd.Series(
        [1000.0, 0.0, 1500.0, 1200.0, 1000.0], index=DATES, name="A"
    )

    result = amihud_illiquidity(prices, shares, window=4)

    expected = (
        abs(101 / 102 - 1) / (101 * 1500)
        + abs(103 / 101 - 1) / (103 * 1200)
        + abs(104 / 103 - 1) / (104 * 1000)
    ) / 3
    assert result.iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_amihud_is_zero_for_constant_prices() -> None:
    prices = pd.Series([100.0] * 5, index=DATES, name="A")
    shares = pd.Series([1000.0] * 5, index=DATES, name="A")

    result = amihud_illiquidity(prices, shares, window=3)

    assert result.iloc[-1] == pytest.approx(0.0)


def test_amihud_handles_each_asset_independently() -> None:
    prices = pd.DataFrame(
        {"A": [100.0, 102.0, 101.0], "B": [50.0, 50.0, 50.0]},
        index=DATES[:3],
    )
    shares = pd.DataFrame(
        {"A": [1000.0, 2000.0, 1500.0], "B": [500.0, 500.0, 500.0]},
        index=DATES[:3],
    )

    result = amihud_illiquidity(prices, shares, window=2)

    assert isinstance(result, pd.DataFrame)
    assert result["B"].iloc[-1] == pytest.approx(0.0)
    assert result["A"].iloc[-1] > 0


def test_corwin_schultz_matches_hand_computed_value() -> None:
    # Two identical wide-range days: H=110, L=90 on both days.
    # beta = 2*ln(110/90)^2, gamma = ln(110/90)^2, so alpha > 0 and
    # the spread is about 0.20 (an extreme synthetic case).
    high = pd.Series([110.0, 110.0], index=DATES[:2], name="A")
    low = pd.Series([90.0, 90.0], index=DATES[:2], name="A")

    result = corwin_schultz_spread(high, low, window=2)

    log_ratio = math.log(110 / 90)
    k = 3 - 2 * math.sqrt(2)
    beta = 2 * log_ratio**2
    gamma = log_ratio**2
    alpha = (math.sqrt(2 * beta) - math.sqrt(beta)) / k - math.sqrt(gamma / k)
    expected = 2 * (math.exp(alpha) - 1) / (1 + math.exp(alpha))
    assert result.iloc[-1] == pytest.approx(expected, rel=1e-9)
    assert result.iloc[-1] == pytest.approx(0.1999, rel=1e-3)


def test_corwin_schultz_clips_negative_spread_to_zero() -> None:
    # Steadily drifting narrow ranges: the two-day range is wide
    # relative to the one-day ranges, so alpha < 0 and S = 0.
    high = pd.Series([102.0, 103.0, 104.0], index=DATES[:3], name="A")
    low = pd.Series([100.0, 101.0, 102.0], index=DATES[:3], name="A")

    result = corwin_schultz_spread(high, low, window=3)

    assert result.iloc[-1] == pytest.approx(0.0)


def test_corwin_schultz_matches_reference_loop() -> None:
    high = pd.Series(
        [105.0, 107.0, 106.0, 108.0, 110.0, 109.0, 111.0, 112.0],
        index=pd.date_range("2026-01-05", periods=8, freq="B"),
        name="A",
    )
    low = pd.Series(
        [99.0, 101.0, 100.0, 102.0, 103.0, 104.0, 105.0, 106.0],
        index=pd.date_range("2026-01-05", periods=8, freq="B"),
        name="A",
    )

    result = corwin_schultz_spread(high, low, window=5)

    # Window of 5 days ends at index 4 and 7; check both against the
    # independent loop over the same 5-day windows.
    assert result.iloc[4] == pytest.approx(
        _reference_corwin_schultz(
            high.iloc[0:5].tolist(), low.iloc[0:5].tolist()
        ),
        rel=1e-9,
    )
    assert result.iloc[7] == pytest.approx(
        _reference_corwin_schultz(
            high.iloc[3:8].tolist(), low.iloc[3:8].tolist()
        ),
        rel=1e-9,
    )
    assert result.iloc[:4].isna().all()


def test_corwin_schultz_is_zero_for_flat_days() -> None:
    high = pd.Series([100.0] * 4, index=DATES[:4], name="A")
    low = pd.Series([100.0] * 4, index=DATES[:4], name="A")

    result = corwin_schultz_spread(high, low, window=3)

    assert result.iloc[-1] == pytest.approx(0.0)


def test_estimators_return_nan_for_short_series() -> None:
    prices = pd.Series([100.0, 101.0], index=DATES[:2], name="A")
    shares = pd.Series([1000.0, 1000.0], index=DATES[:2], name="A")

    assert amihud_illiquidity(prices, shares, window=5).isna().all()
    assert corwin_schultz_spread(prices, prices, window=5).isna().all()


def test_estimators_reject_mismatched_frames() -> None:
    prices = pd.DataFrame({"A": [100.0, 101.0]}, index=DATES[:2])
    shares = pd.DataFrame({"B": [1000.0, 1000.0]}, index=DATES[:2])

    with pytest.raises(ValueError, match="same columns"):
        amihud_illiquidity(prices, shares, window=2)

    high = pd.Series([101.0, 102.0], index=DATES[:2], name="A")
    low = pd.Series([99.0, 100.0], index=DATES[:2], name="A")
    low = low.reindex(pd.date_range("2026-01-05", periods=3, freq="B"))
    with pytest.raises(ValueError, match="same index"):
        corwin_schultz_spread(high, low, window=2)


@pytest.mark.parametrize("window", [0, 1, -3, 2.5, True])
def test_estimators_reject_bad_windows(window) -> None:
    prices = pd.Series([100.0, 101.0, 102.0], index=DATES[:3], name="A")
    with pytest.raises(ValueError, match="window must be"):
        amihud_illiquidity(prices, prices, window=window)
    with pytest.raises(ValueError, match="window must be"):
        corwin_schultz_spread(prices, prices, window=window)


def test_effective_cost_rate_is_base_at_zero_spread() -> None:
    assert effective_cost_rate(0.0) == pytest.approx(0.001)
    assert effective_cost_rate(float("nan")) == pytest.approx(0.001)


def test_effective_cost_rate_is_monotone_and_capped() -> None:
    assert effective_cost_rate(0.01) == pytest.approx(0.001 + 0.005)
    assert effective_cost_rate(0.02) == pytest.approx(0.001 + 0.010)
    # Spreads above the 2% cap contribute no more than the cap.
    assert effective_cost_rate(0.10) == pytest.approx(0.001 + 0.010)
    assert effective_cost_rate(0.10) == effective_cost_rate(0.02)

    rates = effective_cost_rate(pd.Series([0.0, 0.005, 0.02, 0.10]))
    assert list(rates) == pytest.approx([0.001, 0.0035, 0.011, 0.011])


def test_effective_cost_rate_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="base_rate"):
        effective_cost_rate(0.01, base_rate=-0.001)
    with pytest.raises(ValueError, match="spread_cap"):
        effective_cost_rate(0.01, spread_cap=0.0)


def test_estimate_cost_rates_falls_back_to_base_during_warmup() -> None:
    index = pd.bdate_range("2026-01-05", periods=30)
    high = pd.Series([100.0] * 30, index=index, name="A")
    low = pd.Series([100.0] * 30, index=index, name="A")

    rates = estimate_cost_rates(high, low, base_rate=0.002)

    # Flat days give a zero spread, and the warmup rows (NaN spread)
    # fall back to the base rate, so every row carries the base rate.
    assert isinstance(rates, pd.Series)
    assert rates.notna().all()
    assert list(rates) == pytest.approx([0.002] * 30)


def test_estimate_cost_rates_caps_wide_spreads() -> None:
    index = pd.bdate_range("2026-01-05", periods=30)
    high = pd.Series([110.0] * 30, index=index, name="A")
    low = pd.Series([90.0] * 30, index=index, name="A")

    rates = estimate_cost_rates(high, low)

    # The raw spread is about 20%, far above the 2% cap, so the last
    # rate is base + half the cap.
    assert rates.iloc[-1] == pytest.approx(0.001 + 0.5 * 0.02)


def test_blended_cost_rate_weights_by_trade_size() -> None:
    trades = pd.Series({"A": 0.3, "B": 0.1, "C": 0.0})
    rates = pd.Series({"A": 0.002, "B": 0.006, "C": 0.05})

    # (0.3*0.002 + 0.1*0.006) / 0.4 = 0.003
    assert blended_cost_rate(trades, rates) == pytest.approx(0.003)


def test_blended_cost_rate_is_zero_without_trades() -> None:
    trades = pd.Series({"A": 0.0, "B": 0.0})
    rates = pd.Series({"A": 0.002, "B": 0.006})
    assert blended_cost_rate(trades, rates) == pytest.approx(0.0)


def test_blended_cost_rate_rejects_mismatched_assets() -> None:
    trades = pd.Series({"A": 0.3, "B": 0.1})
    rates = pd.Series({"A": 0.002, "C": 0.006})
    with pytest.raises(ValueError, match="same index"):
        blended_cost_rate(trades, rates)
