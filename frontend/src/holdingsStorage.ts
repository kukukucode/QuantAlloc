import type { AnalysisConfig, HoldingsRequest, SymbolMatch } from './api'

export type HoldingInput = SymbolMatch & {
  quantity: string
  yen: boolean
  fee: string
}

export type SavedHoldings = {
  positions: HoldingInput[]
  cash: string
  months: HoldingsRequest['scenario_months']
}

export type Valuation = { date: string; currency: 'JPY' | 'USD'; total: number }

export const holdingsKey = 'quantalloc.holdings.v1'
export const historyPrefix = 'quantalloc.valuation.v1.'
export const storageError = 'このブラウザの保存領域を利用できません。サイトデータの設定や空き容量を確認してください。'
const invalidHoldings = '保存した明細を読み込めません。銘柄や入力内容を確認して再保存してください。'

export function inputError({ positions, cash, months }: SavedHoldings) {
  if (!Number.isFinite(Number(cash)) || Number(cash) < 0) {
    return '現金・銀行預金には0以上の金額を入力してください。'
  }
  if (!positions.length && Number(cash) === 0) {
    return '保有銘柄か現金・銀行預金の金額を入力してください。'
  }
  if (positions.some(({ quantity }) => !Number.isFinite(Number(quantity)) || Number(quantity) <= 0)) {
    return '銘柄ごとに正の保有数量か評価額を入力してください。'
  }
  if (months && positions.some(({ fee }) => !Number.isFinite(Number(fee)) || Math.abs(Number(fee)) >= 100)) {
    return '投信の費用差は、−100より大きく100未満の数値で入力してください。'
  }
  return ''
}

function numericInput(value: unknown): value is string {
  return typeof value === 'string' && (value === '' || (/^-?(?:\d+|\d*\.\d+)(?:e[+-]?\d+)?$/i.test(value)
    && Number.isFinite(Number(value))))
}

function parseHoldings(raw: string, config: AnalysisConfig): SavedHoldings {
  const data = JSON.parse(raw)
  const invalid = new Error(invalidHoldings)
  if (!Array.isArray(data?.positions) || data.positions.length > config.max_holdings_tickers
    || !numericInput(data.cash) || Number(data.cash) < 0 || ![null, 3, 6, 12].includes(data.months)) {
    throw invalid
  }
  const symbols = new Set<string>()
  const positions: HoldingInput[] = []
  for (const row of data.positions) {
    if (typeof row?.symbol !== 'string' || typeof row.name !== 'string' || symbols.has(row.symbol)
      || !numericInput(row.quantity) || typeof row.yen !== 'boolean' || !numericInput(row.fee)) throw invalid
    const { symbol, name, quantity, yen, fee } = row
    const fund = Object.hasOwn(config.fund_names, symbol) ? config.fund_names[symbol] : undefined
    if (!fund && (yen || fee || !/^(?:\d[0-9A-Z]\d[0-9A-Z]\.T|[A-Z][A-Z0-9]{0,5}(?:-[A-Z])?)$/.test(symbol))) throw invalid
    symbols.add(symbol)
    positions.push({ symbol, name: fund ?? name, quantity, yen, fee })
  }
  const saved = { positions, cash: data.cash, months: data.months }
  if (inputError(saved)) throw invalid
  return saved
}

export function readHoldings(config: AnalysisConfig) {
  let raw: string | null
  try {
    raw = localStorage.getItem(holdingsKey)
  } catch {
    return { saved: null, error: storageError }
  }
  if (raw === null) return { saved: null, error: '' }
  try {
    return { saved: parseHoldings(raw, config), error: '' }
  } catch {
    return { saved: null, error: invalidHoldings }
  }
}

// Each valuation has its own key so writes to different dates in other tabs coexist.
export function valuationKey({ currency, date }: Valuation) {
  return historyPrefix + currency + '.' + date
}

export function readHistory() {
  const points: Valuation[] = []
  let skipped = false
  try {
    for (let index = 0; index < localStorage.length; index++) {
      const key = localStorage.key(index)
      if (!key?.startsWith(historyPrefix)) continue
      const match = /^(JPY|USD)\.(\d{4}-\d{2}-\d{2})$/.exec(key.slice(historyPrefix.length))
      const currency = match?.[1]
      const date = match?.[2]
      const total = Number(localStorage.getItem(key))
      if (!date || (currency !== 'JPY' && currency !== 'USD') || !Number.isFinite(total) || total <= 0
        || !Number.isFinite(Date.parse(date)) || new Date(date).toISOString().slice(0, 10) !== date) {
        skipped = true
        continue
      }
      points.push({ currency, date, total })
    }
  } catch {
    return { points: [], error: storageError }
  }
  points.sort((a, b) => a.date.localeCompare(b.date))
  return { points, error: skipped ? '読み込めない評価記録を除いて表示しています。' : '' }
}
