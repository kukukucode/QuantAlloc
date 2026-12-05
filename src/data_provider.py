"""Market data retrieval for QuantAlloc."""

import pandas as pd
import yfinance as yf


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    *,
    fill_missing: bool = True,
) -> pd.DataFrame:
    """Fetch adjusted closing prices from Yahoo Finance.

    Args:
        tickers: Yahoo Finance ticker symbols.
        start: Inclusive start date in YYYY-MM-DD format.
        end: Exclusive end date in YYYY-MM-DD format. Defaults to today.
        fill_missing: Carry forward past closes and trim to common coverage.
            When false, retain missing quotes for coverage-aware analysis.

    Returns:
        A date-indexed DataFrame with one adjusted-price column per ticker.

    Raises:
        ValueError: If the input is invalid or no usable prices are returned.
    """
    if not tickers:
        raise ValueError("tickers must not be empty")

    normalized_tickers = [ticker.strip() for ticker in tickers]
    if any(not ticker for ticker in normalized_tickers):
        raise ValueError("tickers must contain non-empty strings")
    if len(set(normalized_tickers)) != len(normalized_tickers):
        raise ValueError("tickers must not contain duplicates")

    raw_data = yf.download(
        normalized_tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw_data.empty:
        if not fill_missing:
            return pd.DataFrame(
                index=pd.DatetimeIndex([], name="Date"),
                columns=normalized_tickers,
                dtype=float,
            )
        raise ValueError("no price data was returned")

    try:
        close = raw_data["Close"]
    except KeyError as exc:
        raise ValueError("downloaded data does not contain closing prices") from exc

    if isinstance(close, pd.Series):
        prices = close.to_frame(name=normalized_tickers[0])
    else:
        prices = close.copy()

    missing_tickers = [
        ticker for ticker in normalized_tickers if ticker not in prices.columns
    ]
    if missing_tickers and fill_missing:
        missing = ", ".join(missing_tickers)
        raise ValueError(f"no closing prices were returned for: {missing}")

    prices = prices.reindex(columns=normalized_tickers)
    prices.index = pd.to_datetime(prices.index)
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices.index.name = "Date"
    if not fill_missing:
        return prices

    prices = prices.ffill().dropna(how="any")

    if prices.empty:
        raise ValueError("no complete price observations were returned")

    return prices


_OHLCV_FIELDS = ("Close", "High", "Low", "Volume")


def _clean_ohlcv_field(
    raw_data: pd.DataFrame,
    field: str,
    tickers: list[str],
) -> pd.DataFrame:
    """Extract one OHLCV field as a cleaned date-indexed frame."""
    try:
        values = raw_data[field]
    except KeyError as exc:
        raise ValueError(f"downloaded data does not contain {field} data") from exc

    if isinstance(values, pd.Series):
        frame = values.to_frame(name=tickers[0])
    else:
        frame = values.copy()

    frame = frame.reindex(columns=tickers)
    frame.index = pd.to_datetime(frame.index)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame.index.name = "Date"
    return frame


def fetch_ohlcv(
    tickers: list[str],
    start: str,
    end: str | None = None,
    *,
    fill_missing: bool = True,
) -> dict[str, pd.DataFrame]:
    """Fetch daily OHLCV frames from Yahoo Finance.

    Companion to :func:`fetch_prices` for the liquidity estimators in
    ``src.liquidity``, which need High/Low (Corwin-Schultz) and Volume
    (Amihud) in addition to the adjusted close. Prices are adjusted
    the same way as :func:`fetch_prices` (``auto_adjust=True``), so
    the returned close matches it; High/Low ratios are unaffected by
    the adjustment factor.

    Args:
        tickers: Yahoo Finance ticker symbols.
        start: Inclusive start date in YYYY-MM-DD format.
        end: Exclusive end date in YYYY-MM-DD format. Defaults to today.
        fill_missing: Carry forward past quotes and trim every frame
            to the dates where all four fields are complete. When
            false, retain missing quotes as NaN.

    Returns:
        A dict with keys "close", "high", "low" and "volume", each a
        date-indexed DataFrame with one column per ticker. All four
        frames share the same index and columns.

    Raises:
        ValueError: If the input is invalid or no usable data is
            returned.
    """
    if not tickers:
        raise ValueError("tickers must not be empty")

    normalized_tickers = [ticker.strip() for ticker in tickers]
    if any(not ticker for ticker in normalized_tickers):
        raise ValueError("tickers must contain non-empty strings")
    if len(set(normalized_tickers)) != len(normalized_tickers):
        raise ValueError("tickers must not contain duplicates")

    raw_data = yf.download(
        normalized_tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw_data.empty:
        if not fill_missing:
            empty = pd.DataFrame(
                index=pd.DatetimeIndex([], name="Date"),
                columns=normalized_tickers,
                dtype=float,
            )
            return {field.lower(): empty.copy() for field in _OHLCV_FIELDS}
        raise ValueError("no OHLCV data was returned")

    frames = {
        field.lower(): _clean_ohlcv_field(raw_data, field, normalized_tickers)
        for field in _OHLCV_FIELDS
    }

    missing_tickers = [
        ticker
        for ticker in normalized_tickers
        if frames["close"][ticker].isna().all()
    ]
    if missing_tickers and fill_missing:
        missing = ", ".join(missing_tickers)
        raise ValueError(f"no closing prices were returned for: {missing}")

    if not fill_missing:
        return frames

    index = frames["close"].index
    frames = {
        key: frame.reindex(index).ffill() for key, frame in frames.items()
    }
    complete = pd.Series(True, index=index)
    for frame in frames.values():
        complete &= frame.notna().all(axis=1)
    frames = {key: frame.loc[complete] for key, frame in frames.items()}

    if frames["close"].empty:
        raise ValueError("no complete OHLCV observations were returned")

    return frames
