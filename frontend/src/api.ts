export type MarketId = 'jp' | 'us' | 'mixed'
export type InstrumentKind = 'jp' | 'us' | 'fund'
export type BenchmarkId = 'topix' | 'sp500' | 'nikkei225' | 'all_country' | 'mixed'

export type SymbolMatch = { symbol: string; name: string }
export type ScenarioAdjustment = { ticker: string; start_date: string; end_date: string }
export type ScenarioPoint = { month: number; pessimistic: number; typical: number; optimistic: number }
type Evaluation = { start_date: string; end_date: string; observations: number }
export type ScenarioComparison = {
  sample: Evaluation | null
  baseline: ScenarioPoint[]
  adjusted: ScenarioPoint[] | null
  unavailable_reason: string | null
  adjustment_unavailable_reason: string | null
  value_unit: 'return' | 'capital_multiple'
}

export type HoldingsRequest = {
  valuation_date?: string
  market: MarketId
  positions: Record<string, number>
  cash_jpy?: number
  fund_values_jpy?: Record<string, number>
  fund_fee_changes?: Record<string, number>
  scenario_months: 3 | 6 | 12 | null
}

export type HoldingsResponse = {
  valuation_date: string
  currency: string
  total_value: number
  cash_jpy: number
  positions: {
    ticker: string
    quantity: number | null
    price: number | null
    price_date: string | null
    price_currency: 'JPY' | 'USD'
    price_unit: number
    value: number
    weight: number
  }[]
  fx: { date: string; usd_jpy: number } | null
  scenario: ScenarioComparison | null
}

export function marketForSelection(selected: SymbolMatch[]): MarketId {
  const isYen = ({ symbol }: SymbolMatch) => symbol.endsWith('.T') || symbol.startsWith('FUND:')
  const hasYen = selected.some(isYen)
  const hasUsd = selected.some((asset) => !isYen(asset))
  return hasUsd ? (hasYen ? 'mixed' : 'us') : 'jp'
}
export type InstrumentSearchResult = {
  matches: Record<InstrumentKind, SymbolMatch[]>
  unavailable_markets: ('jp' | 'us')[]
}

export type AnalysisRequest = {
  start_date: string
  end_date: string
  strategy: string
  market: MarketId
  tickers: string[]
  benchmarks: BenchmarkId[] | null
  impact_initial_capital?: number | null
  scenario?: {
    months: 3 | 6 | 12
    adjustment: ScenarioAdjustment | null
    cash_flows?: { initial: number; monthly: number }
  }
}

export type AnalysisConfig = {
  defaults: AnalysisRequest
  strategies: Record<string, string>
  markets: Record<MarketId, {
    label: string
    currency: string
    benchmark_ticker: string
    benchmark_label: string
    default_tickers: string[]
  }>
  benchmarks: Record<BenchmarkId, { label: string; symbols: string[] }>
  default_benchmarks: Record<MarketId, BenchmarkId>
  max_tickers: number
  max_holdings_tickers: number
  fund_names: Record<string, string>
  fund_aliases: Record<string, string[]>
  estimation_window: number
  holding_period: number
  transaction_cost_bps: number
  maximum_date: string
}

export type PerformanceRow = {
  label: string
  period_return: number
  cagr: number | null
  volatility: number | null
  sharpe: number | null
  max_drawdown: number | null
}

export type ExecutionComparison = {
  fixed_cost_bps: number
  coefficient: number
  window: number
  performance: PerformanceRow | null
  impact_cost: number | null
  largest_order: {
    symbol: string
    date: string
    notional: number
    average_daily_notional: number
    participation: number
  } | null
  unavailable_reason: string | null
}

export type ScoreMetric = 'cagr' | 'volatility' | 'sharpe' | 'max_drawdown'

export type PortfolioScore = {
  total: number
  components: { metric: ScoreMetric; points: number; difference: number }[]
}

export type AnalysisResponse = {
  requested: AnalysisRequest
  applied_strategy: string
  benchmark_label: string
  benchmark_ticker: string
  currency: string
  evaluation: Evaluation
  initial_valuation_date: string
  ending_weights: Record<string, number>
  annualized_metrics_available: boolean
  minimum_annualized_observations: number
  entry_dates: Record<string, string>
  unavailable_tickers: string[]
  skipped_sessions: number
  missing_quotes: Record<string, string[]>
  performance: PerformanceRow[]
  score: PortfolioScore | null
  benchmarks: { id: BenchmarkId; label: string; score: PortfolioScore | null }[]
  cumulative_returns: { date: string; strategy: number; benchmarks: Partial<Record<BenchmarkId, number>>; impact?: number | null }[]
  execution?: ExecutionComparison | null
  scenario?: ScenarioComparison | null
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch (error) {
    if (init?.signal?.aborted) throw error
    throw new Error('分析APIに接続できません。サーバーの起動を確認してください。')
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    if (typeof detail === 'string') throw new Error(detail)
    if (response.status === 422) throw new Error('銘柄、期間、戦略の入力を確認してください。')
    throw new Error('分析APIから応答を取得できませんでした。再度お試しください。')
  }

  return response.json() as Promise<T>
}

export function fetchConfig(signal: AbortSignal) {
  return requestJson<AnalysisConfig>('/api/config', { signal })
}

export function searchInstruments(query: string, signal: AbortSignal) {
  const params = new URLSearchParams({ q: query })
  return requestJson<InstrumentSearchResult>(`/api/instruments?${params}`, { signal })
}

export function analyze(request: AnalysisRequest) {
  return requestJson<AnalysisResponse>('/api/analysis', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  })
}

export function analyzeHoldings(request: HoldingsRequest) {
  return requestJson<HoldingsResponse>('/api/holdings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  })
}
