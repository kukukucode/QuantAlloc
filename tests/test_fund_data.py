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
