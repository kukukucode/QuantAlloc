"""Verify that official CSVs use reinvested NAV and preserve dates without quotes."""

from datetime import date
from io import BytesIO

import pytest

from src import fund_data


def test_nav_parser_uses_reinvested_history_and_exclusive_end(monkeypatch):
    csv = (
        "ファンド名\n基準日,基準価額(円),基準価額（分配金再投資）(円)\n"
        "2024/01/04,10000,10100\n2024/01/05,9000,10200\n"
        "2024/01/08,9200,10400\n"
    ).encode("cp932")
    monkeypatch.setattr(fund_data, "urlopen", lambda *args, **kwargs: BytesIO(csv))
    fund_data._nav_history.cache_clear()
    try:
        values = fund_data.fetch_fund_prices("FUND:253425", "2024-01-04", "2024-01-08")
        assert list(values.index.date) == [date(2024, 1, 4), date(2024, 1, 5)]
        assert values.tolist() == [10100.0, 10200.0]
        nav = fund_data.fetch_fund_nav("FUND:253425", "2024-01-04", "2024-01-08")
        assert nav.tolist() == [10000.0, 9000.0]
    finally:
        fund_data._nav_history.cache_clear()


def test_nissei_csv_uses_published_and_reinvested_nav(monkeypatch):
    csv = (
        "日付,ファンド名,基準価額,税引前分配金再投資基準価額,純資産総額,前日比\n"
        "2024年01月05日,例,10000,10100,1,0\n2024年01月04日,例,9900,9900,1,0\n"
    ).encode("cp932")
    monkeypatch.setattr(fund_data, "urlopen", lambda *args, **kwargs: BytesIO(csv))
    fund_data._nav_history.cache_clear()
    try:
        symbol = "FUND:29314233"
        assert fund_data.fetch_fund_nav(
            symbol, "2024-01-04", "2024-01-06"
        ).tolist() == [9900, 10000]
        assert fund_data.fetch_fund_prices(
            symbol, "2024-01-04", "2024-01-06"
        ).tolist() == [9900, 10100]
    finally:
        fund_data._nav_history.cache_clear()


def test_sbi_chart_compounds_factors_that_include_distributions(monkeypatch):
    payload = (
        '<?xml version="1.0" encoding="Shift_JIS"?>'
        "<morningstarXML><fund><year><month>"
        '<day value="01" year="2025" month="06" price="10000" return_value="1"/>'
        '<day value="02" year="2025" month="06" price="9800" divident="200" return_value="1"/>'
        "</month></year></fund></morningstarXML>"
    ).encode("cp932")
    monkeypatch.setattr(fund_data, "urlopen", lambda *args, **kwargs: BytesIO(payload))
    fund_data._nav_history.cache_clear()
    try:
        symbol = "FUND:8931224C"
        assert fund_data.fetch_fund_nav(
            symbol, "2025-06-01", "2025-06-03"
        ).tolist() == [10000, 9800]
        assert fund_data.fetch_fund_prices(
            symbol, "2025-06-01", "2025-06-03"
        ).tolist() == [10000, 10000]
    finally:
        fund_data._nav_history.cache_clear()


def test_rakuten_csv_uses_separate_quote_and_reinvested_values(monkeypatch):
    payload = (
        "基準日,基準価額(円),分配金再投資基準価額(円),純資産総額(億円),分配金(円)\n"
        "2025/05/20,10000,10000,1,\n2025/05/21,9900,10100,1,200\n"
    ).encode("cp932")

    def open_csv(url, *, timeout):
        assert url == f"{fund_data.RAKUTEN_URL}100105.csv"
        return BytesIO(payload)

    monkeypatch.setattr(fund_data, "urlopen", open_csv)
    fund_data._nav_history.cache_clear()
    try:
        symbol = "FUND:9I312249"
        assert fund_data.fetch_fund_nav(
            symbol, "2025-05-20", "2025-05-22"
        ).tolist() == [10000, 9900]
        assert fund_data.fetch_fund_prices(
            symbol, "2025-05-20", "2025-05-22"
        ).tolist() == [10000, 10100]
    finally:
        fund_data._nav_history.cache_clear()


@pytest.mark.parametrize(
    ("query", "symbol"),
    [
        ("楽天ＶＴＩ", "FUND:9I312179"),
        ("９Ｉ３１２１７９", "FUND:9I312179"),
        ("0331418a", "FUND:253425"),
        ("ＳＰ ５００", "FUND:9I31223A"),
        ("ＦＡＮＧ＋", "FUND:04311181"),
        ("世界のベスト", "FUND:18312991"),
        ("ニッセイ NASDAQ-100", "FUND:29313233"),
        ("ＳＢＩ ＳＣＨＤ", "FUND:8931224C"),
        ("ＳＢＩ ＳＣＨＤ", "FUND:89312259"),
    ],
)
def test_fund_search_matches_products_by_alias_or_code(query, symbol):
    assert symbol in {match.symbol for match in fund_data.search_funds(query)}


def test_emaxis_search_returns_only_emaxis_funds():
    matches = fund_data.search_funds("イーマクシス")
    assert matches
    assert all(match.name.startswith("eMAXIS") for match in matches)
