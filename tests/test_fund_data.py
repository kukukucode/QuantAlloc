"""Verify that official CSVs use reinvested NAV and preserve dates without quotes."""

from datetime import date
from io import BytesIO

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
