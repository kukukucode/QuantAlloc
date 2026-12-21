"""Search supported Japanese mutual funds and load their yen NAV history."""

import re
from datetime import date
from functools import lru_cache
from io import BytesIO
from urllib.request import urlopen
from xml.etree import ElementTree

import pandas as pd

from src.fund_catalog import FUND_ALIASES, FUND_NAMES, FUNDS, Fund
from src.symbol_search import SymbolMatch, normalize_symbol_query

NAV_URL = "https://www.am.mufg.jp/fund_file/setteirai/"
NAV_COLUMN = "基準価額(円)"
REINVESTED_NAV_COLUMN = "基準価額(分配金再投資)(円)"
NISSEI_URL = "https://www.nam.co.jp/fundinfo/data/csv.php?fund_code="
RAKUTEN_URL = "https://www.rakuten-toushin.co.jp/assets/csv/chart_"
WEALTHADVISOR_URL = "https://apl.wealthadvisor.jp/xml/chart/funddata/"
_SEARCH_SEPARATORS = re.compile(r"[\s・&\-:]+")


def _search_key(value: str) -> str:
    value = normalize_symbol_query(value).replace("イーマクシス", "emaxis")
    return _SEARCH_SEPARATORS.sub("", value)


_SEARCH_TERMS = {
    symbol: tuple(_search_key(term) for term in (symbol, name, *FUND_ALIASES[symbol]))
    for symbol, name in FUND_NAMES.items()
}


def search_funds(query: str) -> list[SymbolMatch]:
    key = _search_key(query)
    if not key:
        return []
    return [
        SymbolMatch(symbol, name)
        for symbol, name in FUND_NAMES.items()
        if any(key in term for term in _SEARCH_TERMS[symbol])
    ]


def _read_nav_data(url: str) -> bytes:
    with urlopen(url, timeout=8) as response:
        payload = response.read(2_000_001)
    if len(payload) > 2_000_000:
        raise ValueError("fund NAV file is too large")
    return payload


def _wealthadvisor_nav(nav_id: str) -> pd.DataFrame:
    payload = _read_nav_data(f"{WEALTHADVISOR_URL}{nav_id}.xml")
    try:
        tree = ElementTree.fromstring(payload.decode("cp932"))
    except ElementTree.ParseError as exc:
        raise ValueError("fund NAV document is invalid") from exc
    records = [
        (
            f"{day.get('year')}/{day.get('month')}/{day.get('value')}",
            day.get("price"),
            day.get("return_value"),
        )
        for day in tree.findall(".//day")
        if day.get("price")
    ]
    history = pd.DataFrame(records, columns=["基準日", NAV_COLUMN, "factor"])
    history = history.sort_values("基準日")
    # The provider publishes a reinvested daily growth factor on each quote date.
    daily_factors = pd.to_numeric(history.pop("factor"), errors="coerce")
    if daily_factors.empty or not daily_factors.gt(0).all():
        raise ValueError("fund total return history is incomplete")
    history[REINVESTED_NAV_COLUMN] = 10000 * daily_factors.cumprod()
    return history


def _load_fund_history(fund: Fund) -> pd.DataFrame:
    if fund.source == "nissei":
        history = pd.read_csv(
            BytesIO(_read_nav_data(f"{NISSEI_URL}{fund.nav_id}")), encoding="cp932"
        ).rename(
            columns={
                "日付": "基準日",
                "基準価額": NAV_COLUMN,
                "税引前分配金再投資基準価額": REINVESTED_NAV_COLUMN,
            }
        )
        history["基準日"] = (
            history["基準日"].str.replace(r"[年月]", "/", regex=True).str.rstrip("日")
        )
        return history
    if fund.source == "rakuten":
        return pd.read_csv(
            BytesIO(_read_nav_data(f"{RAKUTEN_URL}{fund.nav_id}.csv")),
            encoding="cp932",
        ).rename(
            columns={"分配金再投資基準価額(円)": REINVESTED_NAV_COLUMN},
        )
    if fund.source == "wealthadvisor":
        return _wealthadvisor_nav(fund.nav_id)
    return pd.read_csv(
        BytesIO(_read_nav_data(f"{NAV_URL}{fund.nav_id}.csv")),
        encoding="cp932",
        skiprows=1,
    )


@lru_cache(maxsize=len(FUND_NAMES))
def _nav_history(symbol: str, as_of: date) -> pd.DataFrame:
    history = _load_fund_history(FUNDS[symbol])
    history.columns = [normalize_symbol_query(header) for header in history]
    if not {"基準日", NAV_COLUMN, REINVESTED_NAV_COLUMN}.issubset(history):
        raise ValueError("fund NAV file has unexpected columns")
    index = pd.DatetimeIndex(
        pd.to_datetime(history["基準日"], format="%Y/%m/%d", errors="coerce")
    )
    nav = history.reindex(columns=[NAV_COLUMN, REINVESTED_NAV_COLUMN]).apply(
        pd.to_numeric, errors="coerce"
    )
    nav.index = index
    nav = nav.loc[nav.index.notna() & ~nav.index.duplicated(keep="last")].sort_index()
    if nav.empty or not nav.gt(0).any().all():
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
