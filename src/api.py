"""HTTP interface for the single-strategy QuantAlloc dashboard."""

import logging
import math
from datetime import date, timedelta
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from src.dashboard_settings import DashboardSettings
from src.data_provider import fetch_prices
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
from src.symbol_search import (
    JP_TICKER,
    US_TICKER,
    SymbolMatch,
    normalize_symbol_query,
    search_japanese_symbols,
    search_us_symbols,
)
from src.web_analysis import NoEvaluationData, run_web_analysis

logger = logging.getLogger(__name__)
app = FastAPI(title="QuantAlloc", version="0.32")
SearchMarket = Literal["jp", "us"]
MarketId = Literal["jp", "us", "mixed"]
MAX_TICKERS = 15
MIN_ANNUALIZED_OBSERVATIONS = 126
USDJPY_TICKER = "JPY=X"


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


class DateRange(BaseModel):
    start_date: date
    end_date: date


class AnalysisRequest(DateRange):
    model_config = ConfigDict(extra="forbid")

    strategy: str
    market: MarketId = "jp"
    tickers: list[str] | None = Field(
        default=None, min_length=1, max_length=MAX_TICKERS
    )


class AnalysisConfig(BaseModel):
    defaults: AnalysisRequest
    strategies: dict[str, str]
    benchmark_ticker: str
    asset_count: int
    markets: dict[MarketId, MarketConfig]
    max_tickers: int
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


class AnalysisResponse(BaseModel):
    requested: AnalysisRequest
    applied_strategy: str
    benchmark_label: str
    benchmark_ticker: str
    currency: str
    evaluation: EvaluationWindow
    annualized_metrics_available: bool
    minimum_annualized_observations: int
    entry_dates: dict[str, date]
    unavailable_tickers: list[str]
    skipped_sessions: int
    performance: list[PerformanceRow]
    score: PortfolioScore | None
    cumulative_returns: list[ReturnPoint]


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _normalize_tickers(request: AnalysisRequest, market: MarketConfig) -> list[str]:
    if request.tickers is None:
        return list(market.default_tickers)

    tickers = []
    for value in request.tickers:
        ticker = value.strip().upper()
        jp_code = ticker.removesuffix(".T")
        if request.market == "jp" or (
            request.market == "mixed"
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
        tickers.append(ticker)

    if len(set(tickers)) != len(tickers):
        raise HTTPException(422, "重複している銘柄を削除してください。")
    if (
        request.market == "mixed"
        and len({ticker.endswith(".T") for ticker in tickers}) != 2
    ):
        raise HTTPException(
            422, "日米混合では日本株と米国株をそれぞれ1銘柄以上選択してください。"
        )
    return tickers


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
        max_tickers=MAX_TICKERS,
        estimation_window=settings.estimation_window,
        holding_period=settings.holding_period,
        transaction_cost_bps=round(settings.transaction_cost_rate * 10_000),
        maximum_date=date.today(),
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


@app.post("/api/analysis")
def analyze(request: AnalysisRequest) -> AnalysisResponse:
    """Analyze the selected market and portfolio over inclusive dates."""
    if request.strategy not in ANALYSIS_STRATEGY_LABELS:
        raise HTTPException(422, "選択できる戦略を指定してください。")
    if not request.start_date <= request.end_date <= date.today():
        raise HTTPException(422, "終了日は開始日以降かつ今日以前にしてください。")

    market = MARKETS[request.market]
    tickers = _normalize_tickers(request, market)
    lookback_days = 31 if request.strategy == "equal_weight" else 1095
    start = date.fromordinal(
        max(1, request.start_date.toordinal() - lookback_days)
    ).isoformat()
    end_exclusive = (request.end_date + timedelta(days=1)).isoformat()
    try:
        if request.market == "mixed":
            jp_index = MARKETS["jp"].benchmark_ticker
            us_index = MARKETS["us"].benchmark_ticker
            symbols = list(dict.fromkeys([*tickers, jp_index, us_index, USDJPY_TICKER]))
            prices = fetch_prices(symbols, start, end_exclusive, fill_missing=False)
            prices = prices.where(np.isfinite(prices) & (prices > 0))
            traded_in_both = prices[[jp_index, us_index]].notna().all(axis=1)
            prices = prices.loc[traded_in_both]
            fx = prices[USDJPY_TICKER]
            if not fx.loc[str(request.start_date) :].notna().any():
                raise ValueError("no USD/JPY quotes on shared evaluation sessions")
            usd_tickers = [ticker for ticker in tickers if not ticker.endswith(".T")]
            usd_columns = list(dict.fromkeys([*usd_tickers, us_index]))
            prices[usd_columns] = prices[usd_columns].mul(fx, axis=0)
            asset_prices = prices[tickers]
            benchmark_prices = prices[[jp_index, us_index]]
        else:
            asset_prices = fetch_prices(
                tickers, start, end_exclusive, fill_missing=False
            )
            benchmark_prices = fetch_prices(
                [market.benchmark_ticker], start, end_exclusive, fill_missing=False
            )[market.benchmark_ticker]
    except (ValueError, RuntimeError, OSError) as exc:
        logger.warning("Price retrieval failed: %s", exc)
        raise HTTPException(
            502, "株価を取得できませんでした。銘柄コードと取得期間を確認してください。"
        ) from exc

    try:
        result = run_web_analysis(
            asset_prices,
            benchmark_prices,
            request.strategy,
            request.start_date,
            request.end_date,
            DashboardSettings(),
        )
    except NoEvaluationData as exc:
        raise HTTPException(
            422,
            "指定期間に比較できる日次リターンがありません。銘柄の取引開始日や株価の取得状況を確認してください。",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        logger.warning("Analysis failed: %s", exc)
        raise HTTPException(
            422, "指定した条件で分析できませんでした。期間や戦略を変更してください。"
        ) from exc

    returns = result.returns
    show_annualized = (
        len(returns) >= MIN_ANNUALIZED_OBSERVATIONS and result.skipped_sessions == 0
    )
    periods_per_year = 252
    if show_annualized and request.market == "mixed":
        intervals = len(returns) - 1
        span = (returns.index[-1] - returns.index[0]).days
        periods_per_year = max(1, round(intervals * 365.25 / span))
    cumulative = returns.apply(wealth_index) - 1.0
    labels = (ANALYSIS_STRATEGY_LABELS[result.strategy], market.benchmark_label)
    performance = [
        PerformanceRow(
            label=label,
            period_return=float(cumulative[column].iloc[-1]),
            cagr=_finite_or_none(cagr(series)) if show_annualized else None,
            volatility=_finite_or_none(annualized_volatility(series, periods_per_year))
            if show_annualized
            else None,
            sharpe=_finite_or_none(
                sharpe_ratio(series, periods_per_year=periods_per_year)
            )
            if show_annualized
            else None,
            max_drawdown=_finite_or_none(max_drawdown(series)),
        )
        for label, (column, series) in zip(labels, returns.items())
    ]
    score = (
        score_portfolio(performance[0].model_dump(), performance[1].model_dump())
        if show_annualized
        and result.strategy == request.strategy
        and not result.unavailable
        else None
    )
    return AnalysisResponse(
        requested=request.model_copy(update={"tickers": tickers}),
        applied_strategy=result.strategy,
        benchmark_label=market.benchmark_label,
        benchmark_ticker=market.benchmark_ticker,
        currency=market.currency,
        evaluation=EvaluationWindow(
            start_date=returns.index[0].date(),
            end_date=returns.index[-1].date(),
            observations=len(returns),
        ),
        annualized_metrics_available=show_annualized,
        minimum_annualized_observations=MIN_ANNUALIZED_OBSERVATIONS,
        entry_dates={ticker: day.date() for ticker, day in result.entry_dates.items()},
        unavailable_tickers=result.unavailable,
        skipped_sessions=result.skipped_sessions,
        performance=performance,
        score=score,
        cumulative_returns=[
            ReturnPoint(date=day.date(), strategy=strategy, benchmark=benchmark)
            for day, strategy, benchmark in cumulative.itertuples()
        ],
    )
