"""Tests for OHLCV retrieval in src.data_provider (offline, mocked)."""

import numpy as np
import pandas as pd
import pytest

from src.data_provider import fetch_ohlcv

TICKERS = ["A", "B"]
PERIODS = 40


def _raw_download(tickers: list[str], periods: int = PERIODS) -> pd.DataFrame:
    """Build a yfinance-style MultiIndex download for the given tickers."""
    dates = pd.bdate_range("2024-01-02", periods=periods, name="Date")
    generator = np.random.default_rng(7)
    close = pd.DataFrame(
        100.0
        + generator.normal(0.0, 1.0, (periods, len(tickers))).cumsum(axis=0),
        index=dates,
        columns=tickers,
    )
    frames = {
        "Close": close,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Volume": pd.DataFrame(
            generator.integers(1_000, 5_000, (periods, len(tickers))).astype(
                float
            ),
            index=dates,
            columns=tickers,
        ),
    }
    raw = pd.concat(frames, axis=1)
    raw.columns.names = ["Price", "Ticker"]
    return raw


def _install_download(monkeypatch, raw: pd.DataFrame) -> None:
    monkeypatch.setattr(
        "src.data_provider.yf.download", lambda *args, **kwargs: raw
    )


def test_fetch_ohlcv_returns_aligned_frames(monkeypatch) -> None:
    raw = _raw_download(TICKERS)
    _install_download(monkeypatch, raw)

    result = fetch_ohlcv(TICKERS, "2024-01-02")

    assert set(result) == {"close", "high", "low", "volume"}
    close = result["close"]
    assert list(close.columns) == TICKERS
    assert len(close) == PERIODS
    for frame in result.values():
        assert frame.index.equals(close.index)
        assert frame.columns.equals(close.columns)
    pd.testing.assert_frame_equal(
        close, raw["Close"], check_freq=False
    )
    assert (result["high"] >= result["low"]).all().all()
    assert (result["volume"] > 0).all().all()


def test_fetch_ohlcv_trims_to_dates_complete_for_all_fields(
    monkeypatch,
) -> None:
    raw = _raw_download(TICKERS)
    # B starts trading five days late in every field.
    for field in ("Close", "High", "Low", "Volume"):
        raw.loc[raw.index[:5], (field, "B")] = np.nan
    _install_download(monkeypatch, raw)

    result = fetch_ohlcv(TICKERS, "2024-01-02")

    assert len(result["close"]) == PERIODS - 5
    assert result["close"].index[0] == raw.index[5]
    for frame in result.values():
        assert not frame.isna().any().any()


def test_fetch_ohlcv_fill_missing_false_keeps_gaps(monkeypatch) -> None:
    raw = _raw_download(TICKERS)
    raw.loc[raw.index[3], ("Close", "A")] = np.nan
    _install_download(monkeypatch, raw)

    result = fetch_ohlcv(TICKERS, "2024-01-02", fill_missing=False)

    assert len(result["close"]) == PERIODS
    assert pd.isna(result["close"].iloc[3]["A"])


def test_fetch_ohlcv_supports_a_single_ticker(monkeypatch) -> None:
    raw = _raw_download(["A"])
    flat = raw.droplevel("Ticker", axis=1)
    _install_download(monkeypatch, flat)

    result = fetch_ohlcv(["A"], "2024-01-02")

    assert list(result["close"].columns) == ["A"]
    assert len(result["close"]) == PERIODS


def test_fetch_ohlcv_empty_download_raises(monkeypatch) -> None:
    _install_download(monkeypatch, pd.DataFrame())

    with pytest.raises(ValueError, match="no OHLCV data was returned"):
        fetch_ohlcv(TICKERS, "2024-01-02")


def test_fetch_ohlcv_empty_download_without_fill_returns_empty_frames(
    monkeypatch,
) -> None:
    _install_download(monkeypatch, pd.DataFrame())

    result = fetch_ohlcv(TICKERS, "2024-01-02", fill_missing=False)

    assert set(result) == {"close", "high", "low", "volume"}
    for frame in result.values():
        assert frame.empty
        assert list(frame.columns) == TICKERS


def test_fetch_ohlcv_missing_ticker_raises(monkeypatch) -> None:
    raw = _raw_download(["A"])
    _install_download(monkeypatch, raw)

    with pytest.raises(ValueError, match="no closing prices were returned for: B"):
        fetch_ohlcv(TICKERS, "2024-01-02")


@pytest.mark.parametrize("tickers", [[], ["A", "A"], ["A", " "]])
def test_fetch_ohlcv_rejects_invalid_tickers(tickers: list[str]) -> None:
    with pytest.raises(ValueError, match="tickers"):
        fetch_ohlcv(tickers, "2024-01-02")
