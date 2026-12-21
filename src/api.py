"""HTTP interface for the single-strategy QuantAlloc dashboard."""

import asyncio
import logging
import math
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from src.dashboard_settings import DashboardSettings
from src.data_provider import (
    fetch_liquidity_history,
    fetch_prices,
    fetch_valuation_closes,
)
from src.execution import (
    IMPACT_COEFFICIENT,
    LIQUIDITY_WINDOW,
    LargestOrder,
    MissingLiquidity,
    order_fractions,
    replay_with_impact,
)
from src.fund_catalog import FUND_ALIASES, FUND_NAMES
from src.fund_data import fetch_fund_nav, fetch_fund_prices, search_funds
from src.metrics import (
    annualized_volatility,
    cagr,
    max_drawdown,
    sharpe_ratio,
    wealth_index,
)
from src.portfolio_score import PortfolioScore, score_portfolio
from src.sample_config import (
    ANALYSIS_STRATEGY_LABELS,
    BENCHMARK_TICKER,
    END_DATE,
    START_DATE,
    TICKERS,
)
from src.scenarios import (
    REFERENCE_MINIMUM,
    adjust_period,
    block_paths,
    scenario_quantiles,
)
from src.symbol_search import (
    JP_TICKER,
    US_TICKER,
    SymbolMatch,
    normalize_symbol_query,
    search_japanese_symbols,
    search_us_symbols,
)
from src.web_analysis import NoEvaluationData, WebAnalysis, run_web_analysis

logger = logging.getLogger(__name__)
app = FastAPI(title="QuantAlloc", version="0.35")
SearchMarket = Literal["jp", "us"]
InstrumentKind = Literal["jp", "us", "fund"]
MarketId = Literal["jp", "us", "mixed"]
BenchmarkId = Literal["topix", "sp500", "nikkei225", "all_country", "mixed"]
MAX_TICKERS = 15
MAX_HOLDINGS_TICKERS = 30
MIN_ANNUALIZED_OBSERVATIONS = 126
USDJPY_TICKER = "JPY=X"
HOLDINGS_QUOTE_LOOKBACK_DAYS = 14
HOLDINGS_SCENARIO_LOOKBACK_DAYS = 3 * 365
CASH_JPY = "JPY:CASH"
JAPAN_TIME = timezone(timedelta(hours=9), "JST")


class MarketConfig(BaseModel):
    label: str
    currency: str
    benchmark_ticker: str
    benchmark_label: str
    default_tickers: list[str]


MARKETS: dict[MarketId, MarketConfig] = {
    "jp": MarketConfig(
        label="日本株",
        currency="JPY",
        benchmark_ticker=BENCHMARK_TICKER,
        benchmark_label="TOPIX",
        default_tickers=TICKERS,
    ),
    "us": MarketConfig(
        label="米国株",
        currency="USD",
        benchmark_ticker="VOO",
        benchmark_label="S&P 500",
        default_tickers=["AAPL", "MSFT", "AMZN", "GOOGL", "JPM"],
    ),
}
MARKETS["mixed"] = MarketConfig(
    label="日米混合",
    currency="JPY",
    benchmark_ticker=f"{MARKETS['jp'].benchmark_ticker} + {MARKETS['us'].benchmark_ticker}",
    benchmark_label="日米50/50",
    default_tickers=MARKETS["jp"].default_tickers[:3]
    + MARKETS["us"].default_tickers[:3],
)


class BenchmarkConfig(BaseModel):
    label: str
    symbols: list[str]


BENCHMARKS: dict[BenchmarkId, BenchmarkConfig] = {
    "topix": BenchmarkConfig(label="TOPIX", symbols=[BENCHMARK_TICKER]),
    "sp500": BenchmarkConfig(label="S&P 500", symbols=["VOO"]),
    "nikkei225": BenchmarkConfig(label="日経平均", symbols=["1321.T"]),
    "all_country": BenchmarkConfig(label="オール・カントリー", symbols=["FUND:253425"]),
    "mixed": BenchmarkConfig(label="日米50/50", symbols=[BENCHMARK_TICKER, "VOO"]),
}
DEFAULT_BENCHMARKS: dict[MarketId, BenchmarkId] = {
    "jp": "topix",
    "us": "sp500",
    "mixed": "mixed",
}


class DateRange(BaseModel):
    start_date: date
    end_date: date


class ScenarioAdjustment(DateRange):
    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(min_length=1, max_length=20)


class ScenarioCashFlows(BaseModel):
    """Cash flows expressed in units of a common capital scale."""

    model_config = ConfigDict(extra="forbid")

    initial: FiniteFloat = Field(ge=0, le=1)
    monthly: FiniteFloat = Field(ge=0, le=1)

    @model_validator(mode="after")
    def require_investment(self) -> "ScenarioCashFlows":
        if self.initial == 0 and self.monthly == 0:
            raise ValueError("initial or monthly investment must be positive")
        return self


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    months: Literal[3, 6, 12] = 12
    adjustment: ScenarioAdjustment | None = None
    cash_flows: ScenarioCashFlows | None = None


class HoldingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valuation_date: date | None = None
    market: MarketId
    positions: dict[str, Annotated[FiniteFloat, Field(gt=0)]] = Field(
        default_factory=dict, max_length=MAX_HOLDINGS_TICKERS
    )
    fund_values_jpy: dict[str, Annotated[FiniteFloat, Field(gt=0)]] = Field(
        default_factory=dict, max_length=MAX_HOLDINGS_TICKERS
    )
    cash_jpy: FiniteFloat = Field(default=0, ge=0)
    fund_fee_changes: dict[str, Annotated[FiniteFloat, Field(gt=-1, lt=1)]] = Field(
        default_factory=dict, max_length=MAX_HOLDINGS_TICKERS
    )
    scenario_months: Literal[3, 6, 12] | None = None


class AnalysisRequest(DateRange):
    model_config = ConfigDict(extra="forbid")

    strategy: str
    market: MarketId = "jp"
    tickers: list[str] | None = Field(
        default=None, min_length=1, max_length=MAX_TICKERS
    )
    benchmarks: list[BenchmarkId] | None = Field(
        default=None, min_length=1, max_length=len(BENCHMARKS)
    )
    impact_initial_capital: FiniteFloat | None = Field(default=None, gt=0)
    scenario: ScenarioRequest | None = None


class AnalysisConfig(BaseModel):
    defaults: AnalysisRequest
    strategies: dict[str, str]
    benchmark_ticker: str
    asset_count: int
    markets: dict[MarketId, MarketConfig]
    benchmarks: dict[BenchmarkId, BenchmarkConfig]
    default_benchmarks: dict[MarketId, BenchmarkId]
    max_tickers: int
    max_holdings_tickers: int
    fund_names: dict[str, str]
    fund_aliases: dict[str, tuple[str, ...]]
    estimation_window: int
    holding_period: int
    transaction_cost_bps: int
    maximum_date: date


class EvaluationWindow(DateRange):
    observations: int


class PerformanceRow(BaseModel):
    label: str
    period_return: FiniteFloat
    cagr: FiniteFloat | None
    volatility: FiniteFloat | None
    sharpe: FiniteFloat | None
    max_drawdown: FiniteFloat | None


class ReturnPoint(BaseModel):
    date: date
    strategy: FiniteFloat
    benchmark: FiniteFloat
    benchmarks: dict[BenchmarkId, FiniteFloat]
    impact: FiniteFloat | None = None


class BenchmarkComparison(BaseModel):
    id: BenchmarkId
    label: str
    score: PortfolioScore | None


class ExecutionComparison(BaseModel):
    fixed_cost_bps: int
    coefficient: float = IMPACT_COEFFICIENT
    window: int = LIQUIDITY_WINDOW
    performance: PerformanceRow | None = None
    impact_cost: FiniteFloat | None = None
    largest_order: LargestOrder | None = None
    unavailable_reason: str | None = None


class ScenarioPoint(BaseModel):
    month: int
    pessimistic: FiniteFloat
    typical: FiniteFloat
    optimistic: FiniteFloat


class ScenarioComparison(BaseModel):
    sample: EvaluationWindow | None = None
    baseline: list[ScenarioPoint] = Field(default_factory=list)
    adjusted: list[ScenarioPoint] | None = None
    unavailable_reason: str | None = None
    adjustment_unavailable_reason: str | None = None
    value_unit: Literal["return", "capital_multiple"] = "return"


class HoldingValue(BaseModel):
    ticker: str
    quantity: FiniteFloat | None
    price: FiniteFloat | None
    price_date: date | None
    price_currency: Literal["JPY", "USD"]
    price_unit: int
    value: FiniteFloat
    weight: FiniteFloat


class FxQuote(BaseModel):
    date: date
    usd_jpy: FiniteFloat


class HoldingsResponse(BaseModel):
    valuation_date: date
    currency: str
    total_value: FiniteFloat
    positions: list[HoldingValue]
    cash_jpy: FiniteFloat = 0
    fx: FxQuote | None = None
    scenario: ScenarioComparison | None = None


class AnalysisResponse(BaseModel):
    requested: AnalysisRequest
    applied_strategy: str
    benchmark_label: str
    benchmark_ticker: str
    currency: str
    evaluation: EvaluationWindow
    initial_valuation_date: date
    ending_weights: dict[str, FiniteFloat]
    annualized_metrics_available: bool
    minimum_annualized_observations: int
    entry_dates: dict[str, date]
    unavailable_tickers: list[str]
    skipped_sessions: int
    missing_quotes: dict[date, list[str]]
    performance: list[PerformanceRow]
    score: PortfolioScore | None
    benchmarks: list[BenchmarkComparison]
    cumulative_returns: list[ReturnPoint]
    execution: ExecutionComparison | None = None
    scenario: ScenarioComparison | None = None


class InstrumentSearchResult(BaseModel):
    matches: dict[InstrumentKind, list[SymbolMatch]]
    unavailable_markets: list[SearchMarket]


def _scenario_comparison(
    asset_returns: pd.DataFrame,
    weights: pd.Series | None,
    request: ScenarioRequest,
    periods_per_year: int,
    benchmark_returns: pd.Series | None = None,
    annual_cost_changes: pd.Series | None = None,
) -> ScenarioComparison:
    if weights is None:
        return ScenarioComparison(
            unavailable_reason="試算に必要な期末配分がありません。"
        )
    weights = weights[weights > 0]
    complete = asset_returns.loc[:, weights.index].dropna()
    if len(complete) < MIN_ANNUALIZED_OBSERVATIONS:
        return ScenarioComparison(
            unavailable_reason=f"将来シナリオには全保有銘柄の共通履歴が{MIN_ANNUALIZED_OBSERVATIONS}評価日以上必要です。"
        )
    if (complete <= -1).any().any():
        return ScenarioComparison(
            unavailable_reason="将来シナリオを計算できる価格履歴がありません。"
        )

    log_returns = np.log1p(complete)
    horizon = max(request.months, round(periods_per_year * request.months / 12))
    paths = block_paths(len(log_returns), horizon)
    cash_flows = (
        (request.cash_flows.initial, request.cash_flows.monthly)
        if request.cash_flows is not None
        else None
    )

    def summarize(history: pd.DataFrame) -> list[ScenarioPoint]:
        return [
            ScenarioPoint(month=month, pessimistic=low, typical=median, optimistic=high)
            for month, (low, median, high) in enumerate(
                scenario_quantiles(
                    history,
                    weights,
                    paths,
                    request.months,
                    cash_flows=cash_flows,
                    annual_cost_changes=annual_cost_changes,
                )
            )
        ]

    try:
        baseline = summarize(log_returns)
    except ValueError:
        return ScenarioComparison(
            unavailable_reason="この価格履歴から有限の資産額を試算できません。"
        )
    comparison = ScenarioComparison(
        sample=EvaluationWindow(
            start_date=complete.index[0].date(),
            end_date=complete.index[-1].date(),
            observations=len(complete),
        ),
        baseline=baseline,
        value_unit="capital_multiple" if cash_flows is not None else "return",
    )
    if request.adjustment is not None and benchmark_returns is not None:
        step = request.adjustment
        benchmark = benchmark_returns.loc[complete.index]
        adjusted = (
            adjust_period(
                log_returns,
                np.log1p(benchmark),
                step.ticker,
                pd.Timestamp(step.start_date),
                pd.Timestamp(step.end_date),
            )
            if (benchmark > -1).all()
            else None
        )
        if adjusted is not None:
            try:
                comparison.adjusted = summarize(adjusted)
            except ValueError:
                comparison.adjustment_unavailable_reason = (
                    "調整後の資産額を試算できません。"
                )
        else:
            comparison.adjustment_unavailable_reason = f"調整には対象銘柄の期末保有、期間内の評価日、期間外の{REFERENCE_MINIMUM}評価日以上が必要です。"
    return comparison


def _is_yen_asset(symbol: str) -> bool:
    return symbol.endswith(".T") or symbol in FUND_NAMES


def _today_in_japan() -> date:
    return datetime.now(JAPAN_TIME).date()


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _normalize_tickers(tickers: list[str] | None, market: MarketId) -> list[str]:
    if tickers is None:
        return list(MARKETS[market].default_tickers)

    normalized = []
    for value in tickers:
        ticker = value.strip().upper()
        if ticker.startswith("FUND:"):
            if market == "us" or ticker not in FUND_NAMES:
                raise HTTPException(422, "対応している国内投資信託を指定してください。")
            normalized.append(ticker)
            continue
        jp_code = ticker.removesuffix(".T")
        if market == "jp" or (
            market == "mixed"
            and (ticker.endswith(".T") or JP_TICKER.fullmatch(jp_code))
        ):
            if not JP_TICKER.fullmatch(jp_code):
                raise HTTPException(
                    422, "日本株は4文字の証券コードで入力してください。"
                )
            ticker = f"{jp_code}.T"
        else:
            ticker = ticker.replace(".", "-")
            if not US_TICKER.fullmatch(ticker):
                raise HTTPException(
                    422, "米国株はAAPLやBRK-Bの形式で入力してください。"
                )
        normalized.append(ticker)

    if len(set(normalized)) != len(normalized):
        raise HTTPException(422, "重複している銘柄を削除してください。")
    if market == "mixed" and len({_is_yen_asset(ticker) for ticker in normalized}) != 2:
        raise HTTPException(
            422, "日米混合では日本株と米国株をそれぞれ1銘柄以上選択してください。"
        )
    return normalized


def _combine_prices(
    prices: pd.DataFrame,
    tickers: list[str],
    start: str,
    end: str,
    *,
    valuation: bool = False,
) -> pd.DataFrame:
    load_fund = fetch_fund_nav if valuation else fetch_fund_prices
    funds = []
    for symbol in tickers:
        if symbol in FUND_NAMES:
            try:
                funds.append(load_fund(symbol, start, end))
            except (ValueError, RuntimeError, OSError) as exc:
                logger.warning("NAV retrieval failed for %s: %s", symbol, exc)
    if funds:
        # A default empty frame can coerce different NAV dates to an object index.
        histories = [prices, *funds] if len(prices.index) else funds
        prices = pd.concat(histories, axis=1).sort_index()
    return prices.reindex(columns=tickers)


def _load_analysis_prices(
    request: AnalysisRequest,
    tickers: list[str],
    benchmark_assets: dict[BenchmarkId, list[str]],
    start: str,
    end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, set[date], bool, pd.Series | None]:
    benchmark_symbols = list(
        dict.fromkeys(
            symbol for symbols in benchmark_assets.values() for symbol in symbols
        )
    )
    symbols = list(dict.fromkeys([*tickers, *benchmark_symbols]))
    currencies = {_is_yen_asset(symbol) for symbol in symbols}
    calendar_tickers = [
        MARKETS["jp" if yen else "us"].benchmark_ticker
        for yen in (True, False)
        if yen in currencies
    ]
    listed_tickers = [symbol for symbol in tickers if symbol not in FUND_NAMES]
    cross_market = len(currencies) == 2

    if request.benchmarks is None and not cross_market:
        assets = (
            fetch_prices(listed_tickers, start, end, fill_missing=False)
            if listed_tickers
            else pd.DataFrame()
        )
        benchmark = fetch_prices(calendar_tickers, start, end, fill_missing=False)
        prices = pd.concat(
            [
                assets.reindex(
                    columns=[
                        ticker for ticker in listed_tickers if ticker not in benchmark
                    ]
                ),
                benchmark,
            ],
            axis=1,
        )
    else:
        listed = [symbol for symbol in symbols if symbol not in FUND_NAMES]
        query = list(dict.fromkeys([*listed, *calendar_tickers]))
        if cross_market:
            query.append(USDJPY_TICKER)
        prices = fetch_prices(query, start, end, fill_missing=False)

    prices = prices.where(np.isfinite(prices) & (prices > 0))
    fx_history = prices.get(USDJPY_TICKER)
    prices = prices.loc[prices[calendar_tickers].notna().all(axis=1)]
    prices = _combine_prices(
        prices, list(dict.fromkeys([*symbols, *prices.columns])), start, end
    )
    # Fund NAV is dated on the Japanese calendar. Use matching closes only.
    prices = prices.loc[prices[calendar_tickers].notna().all(axis=1)]
    missing_fx: set[date] = set()
    if cross_market:
        fx = prices[USDJPY_TICKER]
        if len(fx) and not fx.loc[str(request.start_date) :].notna().any():
            raise ValueError("no USD/JPY quotes on shared evaluation sessions")
        missing_fx = {day.date() for day in fx.index[fx.isna()]}
        base_is_yen = request.market != "us"
        to_convert = [
            symbol for symbol in symbols if _is_yen_asset(symbol) != base_is_yen
        ]
        prices[to_convert] = prices[to_convert].mul(
            fx if base_is_yen else 1.0 / fx, axis=0
        )
    return (
        prices[tickers],
        prices[benchmark_symbols],
        missing_fx,
        cross_market,
        fx_history,
    )


def _performance_row(
    label: str,
    series: pd.Series,
    period_return: float,
    annualized: bool,
    periods_per_year: int,
) -> PerformanceRow:
    return PerformanceRow(
        label=label,
        period_return=period_return,
        cagr=_finite_or_none(cagr(series)) if annualized else None,
        volatility=_finite_or_none(annualized_volatility(series, periods_per_year))
        if annualized
        else None,
        sharpe=_finite_or_none(sharpe_ratio(series, periods_per_year=periods_per_year))
        if annualized
        else None,
        max_drawdown=_finite_or_none(max_drawdown(series)),
    )


def _execution_comparison(
    result: WebAnalysis,
    initial_capital: float,
    end: str,
    fixed_cost_bps: int,
    annualized: bool,
    periods_per_year: int,
    usd_to_base: pd.Series | None,
) -> tuple[ExecutionComparison, pd.Series | None]:
    comparison = ExecutionComparison(fixed_cost_bps=fixed_cost_bps)
    orders = order_fractions(result.backtest)
    # Fund subscriptions and redemptions retain the same fixed costs in both runs.
    traded = [
        symbol
        for symbol in orders
        if symbol not in FUND_NAMES and (orders[symbol] > 1e-12).any()
    ]
    try:
        if traded:
            start = (
                (
                    result.execution_dates.loc[
                        orders[traded].gt(1e-12).any(axis=1)
                    ].min()
                    - pd.Timedelta(days=60)
                )
                .date()
                .isoformat()
            )
            prices, notional = fetch_liquidity_history(traded, start, end)
            replay = replay_with_impact(
                result.backtest,
                result.execution_dates,
                orders[traded].where(orders[traded] > 1e-12, 0),
                prices,
                notional,
                initial_capital,
                usd_to_base,
            )
            net = replay.returns
            comparison.impact_cost = replay.impact_cost
            comparison.largest_order = replay.largest_order
        else:
            net = result.returns["strategy"]
            comparison.impact_cost = 0.0
        cumulative_impact = wealth_index(net) - 1.0
        comparison.performance = _performance_row(
            f"一律{fixed_cost_bps} bps＋推定インパクト",
            net,
            float(cumulative_impact.iloc[-1]),
            annualized,
            periods_per_year,
        )
        return comparison, cumulative_impact
    except MissingLiquidity as exc:
        comparison.unavailable_reason = f"{exc.symbol}の{exc.day}より前の価格・売買代金・為替データが不足しています。"
    except (ValueError, OSError, RuntimeError) as exc:
        logger.warning("Execution comparison unavailable: %s", exc)
        comparison.unavailable_reason = "流動性データまたは指定した運用額では、期間全体のコストを推定できませんでした。"
    return comparison, None


@app.get("/api/config")
def configuration() -> AnalysisConfig:
    settings = DashboardSettings()
    return AnalysisConfig(
        defaults=AnalysisRequest(
            strategy="equal_weight",
            start_date=date.fromisoformat(START_DATE),
            end_date=date.fromisoformat(END_DATE) - timedelta(days=1),
            tickers=TICKERS,
        ),
        strategies=ANALYSIS_STRATEGY_LABELS,
        benchmark_ticker=BENCHMARK_TICKER,
        asset_count=len(TICKERS),
        markets=MARKETS,
        benchmarks=BENCHMARKS,
        default_benchmarks=DEFAULT_BENCHMARKS,
        max_tickers=MAX_TICKERS,
        max_holdings_tickers=MAX_HOLDINGS_TICKERS,
        fund_names=FUND_NAMES,
        fund_aliases=FUND_ALIASES,
        estimation_window=settings.estimation_window,
        holding_period=settings.holding_period,
        transaction_cost_bps=round(settings.transaction_cost_rate * 10_000),
        maximum_date=_today_in_japan(),
    )


@app.get("/api/symbols")
def search_symbols(
    market: SearchMarket, q: Annotated[str, Query(min_length=2, max_length=80)]
) -> list[SymbolMatch]:
    query = normalize_symbol_query(q)
    if len(query) < 2:
        raise HTTPException(422, "検索語は2文字以上入力してください。")
    try:
        if market == "jp":
            return search_japanese_symbols(query)
        return search_us_symbols(query)
    except Exception as exc:
        logger.warning("Symbol search failed for market %s: %s", market, exc)
        raise HTTPException(
            502, "銘柄検索に接続できませんでした。時間をおいて再度お試しください。"
        ) from exc


@app.get("/api/instruments")
async def search_instruments(
    q: Annotated[str, Query(min_length=2, max_length=80)],
) -> InstrumentSearchResult:
    query = normalize_symbol_query(q)
    if len(query) < 2:
        raise HTTPException(422, "検索語は2文字以上入力してください。")
    results = await asyncio.gather(
        run_in_threadpool(search_japanese_symbols, query),
        run_in_threadpool(search_us_symbols, query),
        return_exceptions=True,
    )
    matches: dict[InstrumentKind, list[SymbolMatch]] = {"fund": search_funds(query)}
    unavailable: list[SearchMarket] = []
    for market, result in zip(("jp", "us"), results):
        if isinstance(result, BaseException):
            logger.warning("Symbol search failed for market %s: %s", market, result)
            unavailable.append(market)
            matches[market] = []
        else:
            matches[market] = result
    return InstrumentSearchResult(matches=matches, unavailable_markets=unavailable)


def _holdings_scenario(
    valuation_date: date,
    symbols: list[str],
    convert_usd: bool,
    weights: pd.Series,
    months: Literal[3, 6, 12],
    fund_fee_changes: dict[str, float],
) -> ScenarioComparison:
    if not symbols:
        return ScenarioComparison(
            baseline=[
                ScenarioPoint(month=month, pessimistic=0, typical=0, optimistic=0)
                for month in range(months + 1)
            ]
        )
    start = date.fromordinal(
        max(1, valuation_date.toordinal() - HOLDINGS_SCENARIO_LOOKBACK_DAYS)
    ).isoformat()
    end = (valuation_date + timedelta(days=1)).isoformat()
    listed = [symbol for symbol in symbols if symbol not in FUND_NAMES]
    if convert_usd:
        listed.append(USDJPY_TICKER)
    try:
        prices = (
            fetch_prices(listed, start, end, fill_missing=False, threads=4)
            if listed
            else pd.DataFrame()
        )
        prices = _combine_prices(
            prices, list(dict.fromkeys([*listed, *symbols])), start, end
        )
    except (ValueError, RuntimeError, OSError):
        return ScenarioComparison(
            unavailable_reason="将来シナリオに必要な価格履歴を取得できませんでした。"
        )

    # Keep a single calendar across the holdings and convert the sampled USD
    # returns with the same historical exchange rates for all US positions.
    prices = prices.loc[start : str(valuation_date)]
    prices = prices.where(np.isfinite(prices) & (prices > 0))
    if convert_usd:
        usd = [symbol for symbol in symbols if not _is_yen_asset(symbol)]
        prices[usd] = prices[usd].mul(prices[USDJPY_TICKER], axis=0)
    values = prices[symbols].dropna()
    returns = values.pct_change(fill_method=None).dropna()
    if CASH_JPY in weights:
        returns[CASH_JPY] = 0.0
    periods_per_year = 252
    if len(returns) >= MIN_ANNUALIZED_OBSERVATIONS:
        span = (returns.index[-1] - returns.index[0]).days
        periods_per_year = max(1, round((len(returns) - 1) * 365.25 / span))
    return _scenario_comparison(
        returns,
        weights,
        ScenarioRequest(months=months),
        periods_per_year,
        annual_cost_changes=pd.Series(fund_fee_changes) if fund_fee_changes else None,
    )


@app.post("/api/holdings")
def analyze_holdings(request: HoldingsRequest) -> HoldingsResponse:
    """Value the entered positions as of the requested date."""
    today = _today_in_japan()
    as_of = request.valuation_date or today
    if as_of > today:
        raise HTTPException(422, "評価日は今日以前にしてください。")
    raw_symbols = [*request.positions, *request.fund_values_jpy]
    if not raw_symbols and request.cash_jpy == 0:
        raise HTTPException(422, "保有銘柄か現金・銀行預金の金額を入力してください。")
    if len(raw_symbols) > MAX_HOLDINGS_TICKERS:
        raise HTTPException(
            422, f"保有銘柄は{MAX_HOLDINGS_TICKERS}件まで入力できます。"
        )
    symbols = _normalize_tickers(raw_symbols, request.market) if raw_symbols else []
    quantity_symbols = symbols[: len(request.positions)]
    value_symbols = symbols[len(request.positions) :]
    if any(symbol not in FUND_NAMES for symbol in value_symbols):
        raise HTTPException(422, "入力評価額は対応している投資信託に指定してください。")
    if any(
        symbol not in symbols or symbol not in FUND_NAMES
        for symbol in request.fund_fee_changes
    ):
        raise HTTPException(422, "費用差は保有している投資信託に指定してください。")
    convert_usd = any(not _is_yen_asset(symbol) for symbol in symbols) and (
        request.market == "mixed" or request.cash_jpy > 0
    )
    start = date.fromordinal(
        max(1, as_of.toordinal() - HOLDINGS_QUOTE_LOOKBACK_DAYS)
    ).isoformat()
    end = (as_of + timedelta(days=1)).isoformat()
    listed = [symbol for symbol in quantity_symbols if symbol not in FUND_NAMES]
    if convert_usd:
        listed.append(USDJPY_TICKER)
    try:
        prices = (
            fetch_valuation_closes(
                listed, start, (today + timedelta(days=1)).isoformat()
            )
            if listed
            else pd.DataFrame(index=pd.DatetimeIndex([]))
        )
        quote_symbols = list(dict.fromkeys([*quantity_symbols, *listed]))
        prices = _combine_prices(prices, quote_symbols, start, end, valuation=True)
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(502, "評価額に必要な価格を取得できませんでした。") from exc

    prices = prices.loc[start : str(as_of)]
    prices = prices.where(np.isfinite(prices) & (prices > 0))
    missing = [symbol for symbol in quote_symbols if prices[symbol].dropna().empty]
    if missing:
        names = "、".join(
            "USD/JPY" if symbol == USDJPY_TICKER else symbol for symbol in missing
        )
        raise HTTPException(
            422,
            f"指定日までの直近{HOLDINGS_QUOTE_LOOKBACK_DAYS}日間に有効な価格がありません。対象: {names}",
        )

    fx = None
    if convert_usd:
        rates = prices[USDJPY_TICKER].dropna()
        fx = FxQuote(date=rates.index[-1].date(), usd_jpy=rates.iloc[-1])
    holdings = []
    for symbol, quantity in zip(quantity_symbols, request.positions.values()):
        series = prices[symbol].dropna()
        price = float(series.iloc[-1])
        unit = 10000 if symbol in FUND_NAMES else 1
        currency = "JPY" if _is_yen_asset(symbol) else "USD"
        rate = fx.usd_jpy if fx is not None and currency == "USD" else 1.0
        value = quantity * (price / unit) * rate
        if not math.isfinite(value) or value <= 0:
            raise HTTPException(422, f"{symbol} の保有数量で評価額を計算できません。")
        holdings.append(
            HoldingValue(
                ticker=symbol,
                quantity=quantity,
                price=price,
                price_date=series.index[-1].date(),
                price_currency=currency,
                price_unit=unit,
                value=value,
                weight=0.0,
            )
        )
    holdings.extend(
        HoldingValue(
            ticker=symbol,
            quantity=None,
            price=None,
            price_date=None,
            price_currency="JPY",
            price_unit=10000,
            value=value,
            weight=0.0,
        )
        for symbol, value in zip(value_symbols, request.fund_values_jpy.values())
    )
    total = sum(position.value for position in holdings) + request.cash_jpy
    if not math.isfinite(total):
        raise HTTPException(
            422, "評価額の合計を計算できません。保有数量を確認してください。"
        )
    weights = pd.Series(
        {position.ticker: position.value / total for position in holdings}
    )
    for position in holdings:
        position.weight = weights.loc[position.ticker]
    if request.cash_jpy:
        weights.loc[CASH_JPY] = request.cash_jpy / total

    return HoldingsResponse(
        valuation_date=as_of,
        currency="JPY" if request.cash_jpy else MARKETS[request.market].currency,
        total_value=total,
        positions=holdings,
        cash_jpy=request.cash_jpy,
        fx=fx,
        scenario=(
            _holdings_scenario(
                as_of,
                symbols,
                convert_usd,
                weights,
                request.scenario_months,
                request.fund_fee_changes,
            )
            if request.scenario_months is not None
            else None
        ),
    )


@app.post("/api/analysis")
def analyze(request: AnalysisRequest) -> AnalysisResponse:
    """Analyze the selected market and portfolio over inclusive dates."""
    if request.strategy not in ANALYSIS_STRATEGY_LABELS:
        raise HTTPException(422, "選択できる戦略を指定してください。")
    if not request.start_date <= request.end_date <= _today_in_japan():
        raise HTTPException(422, "終了日は開始日以降かつ今日以前にしてください。")

    market = MARKETS[request.market]
    tickers = _normalize_tickers(request.tickers, request.market)
    scenario_request = request.scenario
    if scenario_request is not None and scenario_request.adjustment is not None:
        adjustment = scenario_request.adjustment
        if adjustment.ticker not in tickers or not (
            request.start_date
            <= adjustment.start_date
            <= adjustment.end_date
            <= request.end_date
        ):
            raise HTTPException(
                422, "例外期間は分析対象の銘柄と評価期間内の日付を指定してください。"
            )
    benchmark_ids = request.benchmarks or [DEFAULT_BENCHMARKS[request.market]]
    if len(set(benchmark_ids)) != len(benchmark_ids):
        raise HTTPException(422, "同じベンチマークを重複して選択できません。")
    benchmark_assets = {key: BENCHMARKS[key].symbols for key in benchmark_ids}
    lookback_days = 31 if request.strategy == "equal_weight" else 1095
    start = date.fromordinal(
        max(1, request.start_date.toordinal() - lookback_days)
    ).isoformat()
    end_exclusive = (request.end_date + timedelta(days=1)).isoformat()
    try:
        asset_prices, benchmark_prices, missing_fx, cross_market, fx_history = (
            _load_analysis_prices(
                request, tickers, benchmark_assets, start, end_exclusive
            )
        )
    except (ValueError, RuntimeError, OSError) as exc:
        logger.warning("Price retrieval failed: %s", exc)
        raise HTTPException(
            502,
            "評価に必要な価格を取得できませんでした。銘柄、ベンチマーク、期間を確認してください。",
        ) from exc

    try:
        result = run_web_analysis(
            asset_prices,
            benchmark_prices,
            benchmark_assets,
            request.strategy,
            request.start_date,
            request.end_date,
            DashboardSettings(),
        )
    except NoEvaluationData as exc:
        raise HTTPException(
            422,
            "指定期間に共通の日次リターンがありません。銘柄やベンチマークの価格履歴を確認してください。",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        logger.warning("Analysis failed: %s", exc)
        raise HTTPException(
            422, "指定した条件で分析できませんでした。期間や戦略を変更してください。"
        ) from exc

    returns = result.returns
    show_annualized = len(returns) >= MIN_ANNUALIZED_OBSERVATIONS
    periods_per_year = 252
    if show_annualized and (cross_market or result.missing_quotes):
        intervals = len(returns) - 1
        span = (returns.index[-1] - returns.index[0]).days
        periods_per_year = max(1, round(intervals * 365.25 / span))
    cumulative = returns.apply(wealth_index) - 1.0
    labels = [ANALYSIS_STRATEGY_LABELS[result.strategy]] + [
        BENCHMARKS[key].label for key in benchmark_ids
    ]
    performance = [
        _performance_row(
            label,
            series,
            float(cumulative[column].iloc[-1]),
            show_annualized,
            periods_per_year,
        )
        for label, (column, series) in zip(labels, returns.items())
    ]
    score_available = (
        show_annualized
        and result.strategy == request.strategy
        and not result.unavailable
    )
    portfolio_metrics = performance[0].model_dump()
    comparisons = [
        BenchmarkComparison(
            id=key,
            label=BENCHMARKS[key].label,
            score=score_portfolio(portfolio_metrics, row.model_dump())
            if score_available
            else None,
        )
        for key, row in zip(benchmark_ids, performance[1:])
    ]
    primary = comparisons[0]
    execution = None
    impact_cumulative = None
    if request.impact_initial_capital is not None:
        settings = DashboardSettings()
        execution, impact_cumulative = _execution_comparison(
            result,
            request.impact_initial_capital,
            end_exclusive,
            round(settings.transaction_cost_rate * 10_000),
            show_annualized,
            periods_per_year,
            fx_history if request.market == "mixed" else None,
        )
    ending_weights = result.backtest.ending_weights
    return AnalysisResponse(
        requested=request.model_copy(
            update={"tickers": tickers, "benchmarks": benchmark_ids}
        ),
        applied_strategy=result.strategy,
        benchmark_label=primary.label,
        benchmark_ticker=" + ".join(BENCHMARKS[primary.id].symbols),
        currency=market.currency,
        evaluation=EvaluationWindow(
            start_date=returns.index[0].date(),
            end_date=returns.index[-1].date(),
            observations=len(returns),
        ),
        initial_valuation_date=result.execution_dates.iloc[0].date(),
        ending_weights=(
            {symbol: float(weight) for symbol, weight in ending_weights.items()}
            if ending_weights is not None
            else {}
        ),
        annualized_metrics_available=show_annualized,
        minimum_annualized_observations=MIN_ANNUALIZED_OBSERVATIONS,
        entry_dates={ticker: day.date() for ticker, day in result.entry_dates.items()},
        unavailable_tickers=result.unavailable,
        skipped_sessions=len(result.missing_quotes),
        missing_quotes={
            day: (["USD/JPY", *symbols] if day in missing_fx else symbols)
            for day, symbols in result.missing_quotes.items()
        },
        performance=performance,
        score=primary.score,
        benchmarks=comparisons,
        execution=execution,
        scenario=(
            _scenario_comparison(
                result.asset_returns,
                ending_weights,
                scenario_request,
                periods_per_year,
                result.returns[primary.id],
            )
            if scenario_request is not None
            else None
        ),
        cumulative_returns=[
            ReturnPoint(
                date=point[0].date(),
                strategy=point[1],
                benchmark=point[2],
                benchmarks=dict(zip(benchmark_ids, point[2:])),
                impact=float(impact_cumulative.loc[point[0]])
                if impact_cumulative is not None
                else None,
            )
            for point in cumulative.itertuples(name=None)
        ],
    )
