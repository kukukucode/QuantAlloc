import { useState, type FormEvent } from 'react'
import { analyzeHoldings, marketForSelection, type AnalysisConfig, type HoldingsRequest, type HoldingsResponse, type SymbolMatch } from './api'
import AllocationChart from './AllocationChart'
import LoadingSkeleton from './LoadingSkeleton'
import PortfolioScenarios from './PortfolioScenarios'
import SymbolPicker from './SymbolPicker'
import { defaultQuantity, parseHoldingsPaste } from './holdingsInput'

const number = new Intl.NumberFormat('ja-JP', { maximumFractionDigits: 8 })
const percent = new Intl.NumberFormat('ja-JP', { style: 'percent', maximumFractionDigits: 2 })
const units = (symbol: string) => symbol.startsWith('FUND:') ? '口' : '株'

const cashLabel = '現金・銀行預金'

function HoldingsResults({ result, selected, feeAdjustments }: {
  result: HoldingsResponse
  selected: SymbolMatch[]
  feeAdjustments: Record<string, number>
}) {
  const { valuation_date, currency, total_value, positions, fx, scenario, cash_jpy } = result
  const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency })
  const names = new Map(selected.map(({ symbol, name }) => [symbol, name]))
  const weights = Object.fromEntries(positions.map(({ ticker, weight }) => [ticker, weight]))
  const cashWeight = cash_jpy / total_value
  if (cash_jpy > 0) weights[cashLabel] = cashWeight
  const earlierQuote = positions.some(({ price_date }) => price_date !== null && price_date < valuation_date)

  return (
    <>
      <dl className="asset-summary holdings-total">
        <div><dt>{valuation_date} の評価額合計</dt><dd>{money.format(total_value)}</dd></div>
      </dl>
      <p className="muted holdings-note">
        {positions.some(({ price }) => price !== null) && (earlierQuote
          ? '土日・休場などで評価日の価格がない銘柄は、表に示した直近の日足・基準価額を使っています。'
          : '評価日の日足・基準価額で評価しています。')}
        {cash_jpy > 0 && '現金・銀行預金は入力額で評価しています。'}
        {positions.some(({ price }) => price === null) && '評価額を貼り付けた投資信託は入力額で表示しています。'}
        {fx && ` 米ドル建て資産は ${fx.date} の 1 USD = ${number.format(fx.usd_jpy)} JPY で円換算しています。`}
      </p>
      <AllocationChart weights={weights} date={valuation_date} selected={selected} unit={cash_jpy > 0 ? '項目' : '銘柄'} />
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
                  <td>{quantity === null ? '—' : `${number.format(quantity)} ${units(ticker)}`}</td>
                  <td>{price === null || price_date === null ? '入力評価額' : (
                    <>{quote.format(price)}{price_unit > 1 && ' / 1万口'}<br /><time className="muted" dateTime={price_date}>{price_date}</time></>
                  )}</td>
                  <td>{money.format(value)}</td>
                  <td>{percent.format(weight)}</td>
                </tr>
              )
            })}
            {cash_jpy > 0 && (
              <tr>
                <th scope="row">{cashLabel}</th>
                <td>—</td>
                <td>—</td>
                <td>{money.format(cash_jpy)}</td>
                <td>{percent.format(cashWeight)}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {scenario && (
        <PortfolioScenarios scenario={scenario} currency={currency} holdings cash={cash_jpy > 0}
          funds={positions.some(({ ticker }) => ticker.startsWith('FUND:'))}
          fundFeeAdjustments={Object.entries(feeAdjustments).map(([symbol, change]) => ({ name: names.get(symbol) ?? symbol, change }))}
          investment={{ initial: total_value, monthly: 0 }} />
      )}
    </>
  )
}

export default function HoldingsWorkspace({ config }: { config: AnalysisConfig }) {
  const [selected, setSelected] = useState<SymbolMatch[]>([])
  const [quantities, setQuantities] = useState<Record<string, string>>({})
  const [valueInputs, setValueInputs] = useState<Record<string, boolean>>({})
  const [cash, setCash] = useState('')
  const [pasteText, setPasteText] = useState('')
  const [pasteError, setPasteError] = useState('')
  const [fundFees, setFundFees] = useState<Record<string, string>>({})
  const [day, setDay] = useState(config.maximum_date)
  const [dateMode, setDateMode] = useState<'today' | 'selected'>('today')
  const [months, setMonths] = useState<HoldingsRequest['scenario_months']>(12)
  const [result, setResult] = useState<HoldingsResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const funds = selected.filter(({ symbol }) => symbol.startsWith('FUND:'))
  const feeAdjustments = Object.fromEntries(funds
    .map(({ symbol }) => [symbol, Number(fundFees[symbol] ?? '') / 100] as const)
    .filter(([, change]) => change !== 0))

  function clearResult() {
    setResult(null)
    setError('')
  }

  function applyPaste() {
    try {
      const { positions: pasted, unread } = parseHoldingsPaste(pasteText, config.fund_names, config.fund_aliases)
      if (!pasted.size) throw new Error('銘柄コードと保有数量を読み取れませんでした。')
      const existing = new Set(selected.map(({ symbol }) => symbol))
      const added = [...pasted.keys()].filter((symbol) => !existing.has(symbol))
      if (selected.length + added.length > config.max_holdings_tickers) {
        throw new Error(`保有銘柄は${config.max_holdings_tickers}件まで入力できます。`)
      }
      setSelected([...selected, ...added.map((symbol) => ({ symbol, name: pasted.get(symbol)?.name || symbol }))])
      setQuantities((current) => {
        const next = { ...current }
        for (const { symbol, quantity } of pasted.values()) {
          next[symbol] = quantity || (current[symbol] ?? defaultQuantity(symbol))
        }
        return next
      })
      setValueInputs((current) => {
        const next = { ...current }
        for (const { symbol, quantity, yen } of pasted.values()) {
          if (quantity) next[symbol] = Boolean(yen)
        }
        return next
      })
      setPasteText(unread.join('\n'))
      setPasteError(unread.length ? `${pasted.size}銘柄を反映しました。残った行の銘柄コード・数量を確認してください。` : '')
      clearResult()
    } catch (reason) {
      setPasteError(reason instanceof Error ? reason.message : '貼り付けた内容を確認してください。')
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    clearResult()
    const entries = selected.map(({ symbol }) => [symbol, Number(quantities[symbol])] as const)
    const cashAmount = Number(cash)
    if (!Number.isFinite(cashAmount) || cashAmount < 0) {
      setError('現金・銀行預金には0以上の金額を入力してください。')
      return
    }
    if (!entries.length && cashAmount === 0) {
      setError('保有銘柄か現金・銀行預金の金額を入力してください。')
      return
    }
    if (entries.some(([, quantity]) => !Number.isFinite(quantity) || quantity <= 0)) {
      setError('銘柄ごとに正の保有数量か評価額を入力してください。')
      return
    }
    if (months && Object.values(feeAdjustments).some((change) => !Number.isFinite(change) || Math.abs(change) >= 1)) {
      setError('投信の費用差は、−100より大きく100未満の数値で入力してください。')
      return
    }
    setBusy(true)
    try {
      setResult(await analyzeHoldings({
        valuation_date: dateMode === 'selected' ? day : undefined,
        market: marketForSelection(selected),
        positions: Object.fromEntries(entries.filter(([symbol]) => !valueInputs[symbol])),
        fund_values_jpy: Object.fromEntries(entries.filter(([symbol]) => valueInputs[symbol])),
        cash_jpy: cashAmount, scenario_months: months,
        fund_fee_changes: months ? feeAdjustments : undefined,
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
            <SymbolPicker selected={selected} limit={config.max_holdings_tickers} onChange={(symbols) => {
              setSelected(symbols)
              setQuantities((current) => Object.fromEntries(
                symbols.map(({ symbol }) => [symbol, current[symbol] ?? defaultQuantity(symbol)]),
              ))
              setFundFees((current) => Object.fromEntries(symbols.map(({ symbol }) => [symbol, current[symbol] ?? ''])))
              setValueInputs((current) => Object.fromEntries(symbols.map(({ symbol }) => [symbol, current[symbol] ?? false])))
              clearResult()
            }} />
            <details className="holdings-input-details">
              <summary>銘柄と数量をまとめて貼り付け</summary>
              <label className="visually-hidden" htmlFor="holdings-paste">銘柄コードと保有数量</label>
              <textarea id="holdings-paste" rows={4} value={pasteText} spellCheck={false}
                placeholder={'7203 100\nAAPL 3\n253425 10000'}
                aria-describedby="holdings-paste-note"
                onInput={(event) => { setPasteText(event.currentTarget.value); setPasteError('') }} />
              <p className="muted" id="holdings-paste-note">証券口座の保有一覧や、Excelの「銘柄コード／数量」の2列を貼り付けられます。</p>
              <button className="text-button" type="button" disabled={!pasteText.trim()} onClick={applyPaste}>入力に反映</button>
              {pasteError && <p className="error" role="alert">{pasteError}</p>}
            </details>
            {selected.map(({ symbol, name }, index) => (
              <div className="holding-quantity" key={symbol}>
                <label htmlFor={`holding-quantity-${index}`}>{name} の{valueInputs[symbol] ? '評価額（円）' : `保有数量（${units(symbol)}）`}</label>
                <input id={`holding-quantity-${index}`} type="number" min="0" step="any" required
                  value={quantities[symbol] ?? ''} onInput={(event) => {
                    const quantity = event.currentTarget.value
                    setQuantities((current) => ({ ...current, [symbol]: quantity }))
                    clearResult()
                  }} />
              </div>
            ))}
            <label htmlFor="holdings-cash">現金・銀行預金（円）</label>
            <input id="holdings-cash" type="number" min="0" step="any" value={cash} placeholder="0"
              onInput={(event) => { setCash(event.currentTarget.value); clearResult() }} />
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
            {months && funds.length > 0 && (
              <details className="holdings-input-details">
                <summary>投資信託の費用を調整</summary>
                <p className="muted">運用費用は基準価額に反映済みです。年率費用が0.1ポイント上がる想定なら「0.1」を入力します。</p>
                {funds.map(({ symbol, name }, index) => (
                  <div className="holding-quantity" key={symbol}>
                    <label htmlFor={`holding-fee-${index}`}>{name} の費用差（年率・ポイント）</label>
                    <input id={`holding-fee-${index}`} type="number" step="any" placeholder="0"
                      value={fundFees[symbol] ?? ''} onInput={(event) => {
                        const change = event.currentTarget.value
                        setFundFees((current) => ({ ...current, [symbol]: change }))
                        clearResult()
                      }} />
                  </div>
                ))}
              </details>
            )}
            <button className="primary" type="submit">保有資産を評価</button>
          </fieldset>
        </form>
      </section>
      <section className="panel results" aria-labelledby="holdings-results">
        <h2 id="holdings-results">保有資産の評価</h2>
        {busy && <LoadingSkeleton area="results" />}
        {error && <p className="error" role="alert">{error}</p>}
        {!result && !busy && !error && <p className="empty">保有銘柄と数量、または現金・銀行預金を入力してください。</p>}
        {result && <HoldingsResults result={result} selected={selected} feeAdjustments={feeAdjustments} />}
      </section>
    </div>
  )
}
