"""Curated Japanese mutual funds with an identified public daily NAV feed."""

from dataclasses import dataclass
from typing import Literal

NavSource = Literal["mufg", "nissei", "rakuten", "wealthadvisor"]


@dataclass(frozen=True)
class Fund:
    code: str  # Investment Trusts Association code
    name: str
    source: NavSource
    nav_id: str
    aliases: tuple[str, ...] = ()

    @property
    def symbol(self) -> str:
        # Preserve the MUFG symbols already used in saved portfolios.
        return f"FUND:{self.nav_id if self.source == 'mufg' else self.code}"


_FUNDS = (
    # MUFG Asset Management product pages and their inception CSVs.
    Fund(
        "0331418A",
        "eMAXIS Slim 全世界株式（オール・カントリー）",
        "mufg",
        "253425",
        ("オルカン", "All Country"),
    ),
    Fund(
        "03311187",
        "eMAXIS Slim 米国株式（S&P500）",
        "mufg",
        "253266",
        ("eMAXIS Slim S&P500",),
    ),
    Fund(
        "03319172",
        "eMAXIS Slim 先進国株式インデックス（除く日本）",
        "mufg",
        "252653",
        ("eMAXIS Slim 先進国株式インデックス", "eMAXIS Slim 先進国株式"),
    ),
    Fund("03317172", "eMAXIS Slim 国内株式（TOPIX）", "mufg", "252634"),
    Fund(
        "03312175",
        "eMAXIS Slim バランス（8資産均等型）",
        "mufg",
        "252760",
        ("8資産均等",),
    ),
    Fund("03316183", "eMAXIS Slim 全世界株式（除く日本）", "mufg", "253209"),
    Fund("03312184", "eMAXIS Slim 全世界株式（3地域均等型）", "mufg", "253214"),
    Fund(
        "0331124A",
        "eMAXIS Slim 先進国株式（含む日本）",
        "mufg",
        "254643",
        ("オール先進国",),
    ),
    Fund("03311182", "eMAXIS Slim 国内株式（日経平均）", "mufg", "253144"),
    Fund("0331C177", "eMAXIS Slim 新興国株式インデックス", "mufg", "252878"),
    Fund("03318172", "eMAXIS Slim 国内債券インデックス", "mufg", "252648"),
    Fund(
        "0331A172",
        "eMAXIS Slim 先進国債券インデックス（除く日本）",
        "mufg",
        "252667",
        ("eMAXIS Slim 先進国債券インデックス",),
    ),
    Fund(
        "0331219A",
        "eMAXIS Slim 先進国リートインデックス（除く日本）",
        "mufg",
        "253674",
        ("eMAXIS Slim 先進国リートインデックス",),
    ),
    Fund("0331A211", "eMAXIS NASDAQ100インデックス", "mufg", "254062"),
    Fund("0331119A", "eMAXIS Slim 国内リートインデックス", "mufg", "253669"),
    # Nissay Asset Management's public chart CSVs.
    Fund(
        "2931113C",
        "ニッセイ外国株式インデックスファンド",
        "nissei",
        "121332",
        ("ニッセイ外国株式",),
    ),
    Fund("2931213C", "ニッセイ外国債券インデックスファンド", "nissei", "121333"),
    Fund("29314151", "ニッセイ国内債券インデックスファンド", "nissei", "121504"),
    Fund(
        "29312154",
        "ニッセイTOPIXインデックスファンド",
        "nissei",
        "121526",
        ("ニッセイTOPIX",),
    ),
    Fund("2931316B", "ニッセイ日経平均インデックスファンド", "nissei", "121647"),
    Fund(
        "29313233",
        "ニッセイNASDAQ100インデックスファンド",
        "nissei",
        "122308",
        ("ニッセイNASDAQ100",),
    ),
    Fund(
        "29314233",
        "ニッセイSOX指数インデックスファンド（米国半導体株）",
        "nissei",
        "122309",
        ("ニッセイSOX",),
    ),
    # Rakuten Investment Management's public chart CSVs.
    Fund(
        "9I312179",
        "楽天・全米株式インデックス・ファンド",
        "rakuten",
        "100033",
        ("楽天VTI", "楽天・VTI"),
    ),
    Fund(
        "9I311179",
        "楽天・全世界株式インデックス・ファンド",
        "rakuten",
        "100032",
        ("楽天VT", "楽天・VT"),
    ),
    Fund(
        "9I31123A",
        "楽天・プラス・オールカントリー株式インデックス・ファンド",
        "rakuten",
        "100086",
        ("楽天オルカン", "楽天・プラス・オールカントリー"),
    ),
    Fund(
        "9I31223A",
        "楽天・プラス・S&P500インデックス・ファンド",
        "rakuten",
        "100087",
        ("楽天・プラス・S&P500",),
    ),
    Fund(
        "9I314241",
        "楽天・プラス・NASDAQ-100インデックス・ファンド",
        "rakuten",
        "100091",
        ("楽天・プラス・NASDAQ100",),
    ),
    Fund(
        "9I315241",
        "楽天・プラス・SOXインデックス・ファンド",
        "rakuten",
        "100092",
        ("楽天・プラス・SOX",),
    ),
    Fund(
        "9I312249",
        "楽天・シュワブ・高配当株式・米国ファンド（四半期決算型）",
        "rakuten",
        "100105",
        ("楽天SCHD",),
    ),
    Fund(
        "9I316257",
        "楽天・シュワブ・高配当株式・米国ファンド（資産成長型）",
        "rakuten",
        "100119",
        ("楽天SCHD 資産成長型",),
    ),
    # Wealth Advisor chart files linked from public manager and distributor pages.
    Fund(
        "89311199",
        "SBI・V・S&P500インデックス・ファンド",
        "wealthadvisor",
        "2019092601",
        ("SBI・V・S&P500",),
    ),
    Fund(
        "89311216",
        "SBI・V・全米株式インデックス・ファンド",
        "wealthadvisor",
        "2021062901",
        ("SBI・V・全米株式",),
    ),
    Fund(
        "89311221",
        "SBI・V・全世界株式インデックス・ファンド",
        "wealthadvisor",
        "2022013101",
        ("SBI・V・全世界株式",),
    ),
    Fund(
        "89312216",
        "SBI・V・米国高配当株式インデックス・ファンド",
        "wealthadvisor",
        "2021062902",
        ("SBI・V・米国高配当株式", "SBI VYM"),
    ),
    Fund(
        "8931217C",
        "SBI・全世界株式インデックス・ファンド",
        "wealthadvisor",
        "2017120601",
        ("雪だるま（全世界株式）", "雪だるま"),
    ),
    Fund(
        "8931224C",
        "SBI・S・米国高配当株式ファンド（年4回決算型）",
        "wealthadvisor",
        "2024122003",
        ("SBI SCHD 年4回", "S・米国高配当株式100"),
    ),
    Fund(
        "89312259",
        "SBI・S・米国高配当株式ファンド（年1回決算型）",
        "wealthadvisor",
        "2025091201",
        ("SBI SCHD 年1回", "S・米国高配当株式100（成長型）"),
    ),
    Fund(
        "8931A236",
        "SBI・iシェアーズ・ゴールドファンド（為替ヘッジなし）",
        "wealthadvisor",
        "202306080A",
        ("サクっと純金（為替ヘッジなし）",),
    ),
    Fund(
        "04311181",
        "iFreeNEXT FANG+インデックス",
        "wealthadvisor",
        "2018013110",
        ("FANG+", "ファングプラス"),
    ),
    Fund("04317188", "iFreeNEXT NASDAQ100インデックス", "wealthadvisor", "2018083106"),
    Fund(
        "4731B15C",
        "たわらノーロード 先進国株式",
        "wealthadvisor",
        "2015121809",
        ("たわら先進国",),
    ),
    Fund("47312197", "たわらノーロード 全世界株式", "wealthadvisor", "2019072201"),
    Fund("47318233", "たわらノーロード S&P500", "wealthadvisor", "2023033001"),
    Fund("0331118B", "日経平均高配当利回り株ファンド", "wealthadvisor", "2018110902"),
    Fund(
        "02313241",
        "Tracers 日経平均高配当株50インデックス（奇数月分配型）",
        "wealthadvisor",
        "2024013107",
        ("Tracers 日経平均高配当株50（奇数月分配型）",),
    ),
    Fund(
        "18312991",
        "インベスコ 世界厳選株式オープン（為替ヘッジなし・毎月決算型）",
        "wealthadvisor",
        "1999010702",
        (
            "世界のベスト（毎月決算型・為替ヘッジなし）",
            "インベスコ 世界厳選株式オープン（為替ヘッジなし）（毎月決算型）",
            "インベスコ 世界厳選株式＜H無＞（毎月決算型）",
        ),
    ),
    Fund(
        "39312065",
        "アライアンス・バーンスタイン・米国成長株投信 Bコース（為替ヘッジなし）",
        "wealthadvisor",
        "2006052502",
        ("AB米国成長株投信B",),
    ),
    Fund(
        "39312149",
        "アライアンス・バーンスタイン・米国成長株投信 Dコース毎月決算型（為替ヘッジなし）予想分配金提示型",
        "wealthadvisor",
        "2014091602",
        ("AB米国成長株投信D",),
    ),
    Fund(
        "3531299B",
        "netWIN GSテクノロジー株式ファンド Bコース（為替ヘッジなし）",
        "wealthadvisor",
        "1999112902",
        ("netWIN Bコース",),
    ),
    Fund(
        "32314233",
        "フィデリティ・グロース・オポチュニティ・ファンド Dコース（毎月決算・予想分配金提示型・為替ヘッジなし）",
        "wealthadvisor",
        "2023032904",
        ("フィデリティ グロース オポチュニティ D",),
    ),
)

FUNDS = {fund.symbol: fund for fund in _FUNDS}
FUND_NAMES = {symbol: fund.name for symbol, fund in FUNDS.items()}
FUND_ALIASES = {symbol: (fund.code, *fund.aliases) for symbol, fund in FUNDS.items()}
