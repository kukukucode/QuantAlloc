"""Search supported Japanese mutual funds and load their yen NAV history."""

from datetime import date
from functools import lru_cache
from io import BytesIO
from urllib.request import urlopen

import pandas as pd

from src.symbol_search import SymbolMatch, normalize_symbol_query

FUND_NAMES = {
    "FUND:253425": "eMAXIS Slim 全世界株式（オール・カントリー）",
    "FUND:253266": "eMAXIS Slim 米国株式（S&P500）",
    "FUND:252653": "eMAXIS Slim 先進国株式インデックス（除く日本）",
    "FUND:252634": "eMAXIS Slim 国内株式（TOPIX）",
    "FUND:252760": "eMAXIS Slim バランス（8資産均等型）",
}
FUND_ALIASES = {
    "FUND:253425": ("オルカン", "all country", "0331418A"),
    "FUND:253266": ("SP500", "S&P 500", "03311187"),
}
NAV_URL = "https://www.am.mufg.jp/fund_file/setteirai/"
NAV_COLUMN = "基準価額(円)"
REINVESTED_NAV_COLUMN = "基準価額(分配金再投資)(円)"


def search_funds(query: str) -> list[SymbolMatch]:
    return [
        SymbolMatch(symbol, name)
        for symbol, name in FUND_NAMES.items()
        if any(
            query in normalize_symbol_query(term)
            for term in (symbol, name, "イーマクシス", *FUND_ALIASES.get(symbol, ()))
        )
    ]


@lru_cache(maxsize=len(FUND_NAMES))
def _nav_history(symbol: str, as_of: date) -> pd.DataFrame:
    code = symbol.removeprefix("FUND:")
    with urlopen(f"{NAV_URL}{code}.csv", timeout=8) as response:
        payload = response.read(2_000_001)
    if len(payload) > 2_000_000:
        raise ValueError("fund NAV file is too large")

    history = pd.read_csv(BytesIO(payload), encoding="cp932", skiprows=1)
    history.columns = [normalize_symbol_query(header) for header in history]
    if not {"基準日", REINVESTED_NAV_COLUMN}.issubset(history):
        raise ValueError("fund NAV file has unexpected columns")
    index = pd.DatetimeIndex(
        pd.to_datetime(history["基準日"], format="%Y/%m/%d", errors="coerce")
    )
    nav = history.reindex(columns=[NAV_COLUMN, REINVESTED_NAV_COLUMN]).apply(
        pd.to_numeric, errors="coerce"
    )
    nav.index = index
    nav = nav.loc[nav.index.notna() & ~nav.index.duplicated(keep="last")].sort_index()
    if nav.empty or not nav[REINVESTED_NAV_COLUMN].gt(0).any():
        raise ValueError("fund NAV history is empty")
    return nav.where(nav.gt(0))


def fetch_fund_prices(symbol: str, start: str, end: str) -> pd.Series:
    """Return reinvested NAV on the same inclusive/exclusive window as stocks."""
    return _fund_prices(symbol, start, end, REINVESTED_NAV_COLUMN)


def fetch_fund_nav(symbol: str, start: str, end: str) -> pd.Series:
    """Return published NAV per 10,000 units for holdings valuation."""
    return _fund_prices(symbol, start, end, NAV_COLUMN)


def _fund_prices(symbol: str, start: str, end: str, column: str) -> pd.Series:
    if symbol not in FUND_NAMES:
        raise ValueError("unsupported fund")
    nav = _nav_history(symbol, date.today())[column].rename(symbol)
    return nav.loc[(nav.index >= pd.Timestamp(start)) & (nav.index < pd.Timestamp(end))]
