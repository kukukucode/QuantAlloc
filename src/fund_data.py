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
def _nav_history(symbol: str, as_of: date) -> pd.Series:
    code = symbol.removeprefix("FUND:")
    with urlopen(f"{NAV_URL}{code}.csv", timeout=8) as response:
        payload = response.read(2_000_001)
    if len(payload) > 2_000_000:
        raise ValueError("fund NAV file is too large")

    history = pd.read_csv(BytesIO(payload), encoding="cp932", skiprows=1)
    history.columns = [normalize_symbol_query(header) for header in history]
    nav_column = "基準価額(分配金再投資)(円)"
    if not {"基準日", nav_column}.issubset(history):
        raise ValueError("fund NAV file has unexpected columns")
    index = pd.DatetimeIndex(
        pd.to_datetime(history["基準日"], format="%Y/%m/%d", errors="coerce")
    )
    nav = pd.Series(
        pd.to_numeric(history[nav_column], errors="coerce").to_numpy(),
        index=index,
        name=symbol,
        dtype=float,
    )
    nav = nav.loc[nav.index.notna() & ~nav.index.duplicated(keep="last")].sort_index()
    if nav.empty or not nav.gt(0).any():
        raise ValueError("fund NAV history is empty")
    return nav.where(nav.gt(0))


def fetch_fund_prices(symbol: str, start: str, end: str) -> pd.Series:
    """Return reinvested NAV on the same inclusive/exclusive window as stocks."""
    if symbol not in FUND_NAMES:
        raise ValueError("unsupported fund")
    nav = _nav_history(symbol, date.today())
    return nav.loc[(nav.index >= pd.Timestamp(start)) & (nav.index < pd.Timestamp(end))]
