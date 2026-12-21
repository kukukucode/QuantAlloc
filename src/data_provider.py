"""Market data retrieval for QuantAlloc."""

import pandas as pd
import yfinance as yf


def _price_field(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    values = raw[field]
    if isinstance(values, pd.Series):
        values = values.to_frame(name=tickers[0])
    values = values.copy()
    values.index = pd.to_datetime(values.index)
    values = values[~values.index.duplicated(keep="last")].sort_index()
    return values.apply(pd.to_numeric, errors="coerce")


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    *,
    fill_missing: bool = True,
    threads: bool | int = False,
) -> pd.DataFrame:
    """Fetch adjusted closing prices from Yahoo Finance.

    Args:
        tickers: Yahoo Finance ticker symbols.
        start: Inclusive start date in YYYY-MM-DD format.
        end: Exclusive end date in YYYY-MM-DD format. Defaults to today.
        fill_missing: Carry forward past closes and trim to common coverage.
            When false, retain missing quotes for coverage-aware analysis.
        threads: Whether to fetch prices concurrently, or a thread count.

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
        threads=threads,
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
        prices = _price_field(raw_data, "Close", normalized_tickers)
    except KeyError as exc:
        raise ValueError("downloaded data does not contain closing prices") from exc

    missing_tickers = [
        ticker for ticker in normalized_tickers if ticker not in prices.columns
    ]
    if missing_tickers and fill_missing:
        missing = ", ".join(missing_tickers)
        raise ValueError(f"no closing prices were returned for: {missing}")

    prices = prices.reindex(columns=normalized_tickers)
    prices.index.name = "Date"
    if not fill_missing:
        return prices

    prices = prices.ffill().dropna(how="any")

    if prices.empty:
        raise ValueError("no complete price observations were returned")

    return prices


def fetch_liquidity_history(
    tickers: list[str], start: str, end: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return adjusted closes and close-times-volume in each local currency."""
    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=False, progress=False, threads=False
    )
    try:
        adjusted = _price_field(raw, "Adj Close", tickers)
        notional = _price_field(raw, "Close", tickers) * _price_field(
            raw, "Volume", tickers
        )
    except KeyError as exc:
        raise ValueError("liquidity history is unavailable") from exc
    return adjusted.reindex(columns=tickers), notional.reindex(columns=tickers)


def fetch_valuation_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Return local-currency closes per share outstanding on each price date."""
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        actions=True,
        progress=False,
        threads=4,
    )
    if raw.empty or "Close" not in raw:
        return pd.DataFrame(columns=tickers, index=pd.DatetimeIndex([]), dtype=float)
    prices = _price_field(raw, "Close", tickers).reindex(columns=tickers)
    if "Stock Splits" not in raw:
        return prices
    splits = _price_field(raw, "Stock Splits", tickers).reindex_like(prices)
    # Yahoo's Close restates old prices for later splits. Undo that restatement
    # so the entered quantity can use the share count on the valuation date.
    ratios = splits.where(splits > 0, 1.0)
    subsequent_splits = ratios.iloc[::-1].cumprod().iloc[::-1].shift(-1, fill_value=1.0)
    return prices * subsequent_splits
