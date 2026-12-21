import { useState, type FormEvent } from 'react'
import { analyzeHoldings, marketForSelection, type AnalysisConfig, type HoldingsRequest, type HoldingsResponse, type SymbolMatch } from './api'
import AllocationChart from './AllocationChart'
import LoadingSkeleton from './LoadingSkeleton'
import PortfolioScenarios from './PortfolioScenarios'
import SymbolPicker from './SymbolPicker'

const number = new Intl.NumberFormat('ja-JP', { maximumFractionDigits: 8 })
const percent = new Intl.NumberFormat('ja-JP', { style: 'percent', maximumFractionDigits: 2 })
const units = (symbol: string) => symbol.startsWith('FUND:') ? '口' : '株'

function HoldingsResults({ result, selected }: {
  result: HoldingsResponse
  selected: SymbolMatch[]
}) {
  const { valuation_date, currency, total_value, positions, fx, scenario } = result
  const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency })
  const names = new Map(selected.map(({ symbol, name }) => [symbol, name]))
  const weights = Object.fromEntries(positions.map(({ ticker, weight }) => [ticker, weight]))
  const earlierQuote = positions.some(({ price_date }) => price_date < valuation_date)

  return (
    <>
      <dl className="asset-summary holdings-total">
        <div><dt>{valuation_date} の評価額合計</dt><dd>{money.format(total_value)}</dd></div>
      </dl>
      <p className="muted holdings-note">
        {earlierQuote
          ? '土日・休場などで評価日の価格がない銘柄は、表に示した直近の日足・基準価額を使っています。'
          : '評価日の日足・基準価額で評価しています。'}
        {fx && ` 米ドル建て資産は ${fx.date} の 1 USD = ${number.format(fx.usd_jpy)} JPY で円換算しています。`}
      </p>
      <AllocationChart weights={weights} date={valuation_date} selected={selected} />
      <div className="table-scroll" tabIndex={0} aria-label="銘柄別の保有資産">
        <table>
          <thead>
            <tr>
              <th scope="col">銘柄</th>
              <th scope="col">保有数量</th>
              <th scope="col">価格と日付</th>
              <th scope="col">評価額</th>
              <th scope="col">配分</th>
            </tr>
          </thead>
          <tbody>
            {positions.map(({ ticker, quantity, price, price_currency, price_unit, price_date, value, weight }) => {
              const quote = new Intl.NumberFormat('ja-JP', {
                style: 'currency', currency: price_currency, maximumFractionDigits: 4,
              })
              return (
                <tr key={ticker}>
                  <th scope="row">{names.get(ticker) ?? ticker}</th>
                  <td>{number.format(quantity)} {units(ticker)}</td>
                  <td>{quote.format(price)}{price_unit > 1 && ' / 1万口'}<br /><time className="muted" dateTime={price_date}>{price_date}</time></td>
                  <td>{money.format(value)}</td>
                  <td>{percent.format(weight)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      {scenario && (
        <PortfolioScenarios scenario={scenario} currency={currency} holdings
          investment={{ initial: total_value, monthly: 0 }} />
      )}
    </>
  )
}

export default function HoldingsWorkspace({ config }: { config: AnalysisConfig }) {
  const [selected, setSelected] = useState<SymbolMatch[]>([])
  const [quantities, setQuantities] = useState<Record<string, string>>({})
  const [day, setDay] = useState(config.maximum_date)
  const [dateMode, setDateMode] = useState<'today' | 'selected'>('today')
  const [months, setMonths] = useState<HoldingsRequest['scenario_months']>(12)
  const [result, setResult] = useState<HoldingsResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  function clearResult() {
    setResult(null)
    setError('')
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    clearResult()
    const entries = selected.map(({ symbol }) => [symbol, Number(quantities[symbol])] as const)
    if (!entries.length || entries.some(([, quantity]) => !Number.isFinite(quantity) || quantity <= 0)) {
      setError('銘柄を選択し、それぞれに正の保有数量を入力してください。')
      return
    }
    setBusy(true)
    try {
      setResult(await analyzeHoldings({
        valuation_date: dateMode === 'selected' ? day : undefined,
        market: marketForSelection(selected),
        positions: Object.fromEntries(entries), scenario_months: months,
      }))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '保有資産を評価できませんでした。')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="workspace">
      <section className="panel settings" aria-labelledby="holdings-settings">
        <h2 id="holdings-settings">保有資産の入力</h2>
        <form onSubmit={submit}>
          <fieldset disabled={busy}>
            <SymbolPicker selected={selected} limit={config.max_tickers} onChange={(symbols) => {
              setSelected(symbols)
              setQuantities(Object.fromEntries(symbols.map(({ symbol }) => [symbol, quantities[symbol] ?? ''])))
              clearResult()
            }} />
            {selected.map(({ symbol, name }, index) => (
              <div className="holding-quantity" key={symbol}>
                <label htmlFor={`holding-quantity-${index}`}>{name} の保有数量（{units(symbol)}）</label>
                <input id={`holding-quantity-${index}`} type="number" min="0" step="any" required
                  value={quantities[symbol] ?? ''} onInput={(event) => {
                    setQuantities({ ...quantities, [symbol]: event.currentTarget.value })
                    clearResult()
                  }} />
              </div>
            ))}
            <label htmlFor="holdings-date-mode">評価日</label>
            <select id="holdings-date-mode" value={dateMode} onChange={(event) => {
              setDateMode(event.currentTarget.value === 'selected' ? 'selected' : 'today')
              clearResult()
            }}>
              <option value="today">今日（日本時間）</option>
              <option value="selected">日付を指定</option>
            </select>
            {dateMode === 'selected' && (
              <>
                <label htmlFor="holdings-date">指定日</label>
                <input id="holdings-date" type="date" required value={day} max={config.maximum_date}
                  onInput={(event) => { setDay(event.currentTarget.value); clearResult() }} />
              </>
            )}
            <label htmlFor="holdings-scenario">将来シナリオ</label>
            <select id="holdings-scenario" value={months ?? ''} onChange={(event) => {
              setMonths((Number(event.currentTarget.value) || null) as HoldingsRequest['scenario_months'])
              clearResult()
            }}>
              <option value="">表示しない</option>
              <option value={3}>3か月</option>
              <option value={6}>6か月</option>
              <option value={12}>12か月</option>
            </select>
            <button className="primary" type="submit">保有資産を評価</button>
          </fieldset>
        </form>
      </section>
      <section className="panel results" aria-labelledby="holdings-results">
        <h2 id="holdings-results">保有資産の評価</h2>
        {busy && <LoadingSkeleton area="results" />}
        {error && <p className="error" role="alert">{error}</p>}
        {!result && !busy && !error && <p className="empty">銘柄と保有数量を入力してください。</p>}
        {result && <HoldingsResults result={result} selected={selected} />}
      </section>
    </div>
  )
}
