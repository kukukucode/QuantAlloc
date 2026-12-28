import { useEffect, useState, type FormEvent } from 'react'
import { analyzeHoldings, marketForSelection, type AnalysisConfig, type HoldingsRequest, type HoldingsResponse, type SymbolMatch } from './api'
import AllocationChart from './AllocationChart'
import LoadingSkeleton from './LoadingSkeleton'
import PortfolioScenarios from './PortfolioScenarios'
import SymbolPicker from './SymbolPicker'
import { defaultQuantity, parseHoldingsPaste } from './holdingsInput'
import { holdingsKey, inputError, readHoldings, storageError, type HoldingInput } from './holdingsStorage'
import HoldingsHistory from './HoldingsHistory'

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
  const [stored, setStored] = useState(() => readHoldings(config))
  const [selected, setSelected] = useState<HoldingInput[]>(stored.saved?.positions ?? [])
  const [cash, setCash] = useState(stored.saved?.cash ?? '')
  const [saveMessage, setSaveMessage] = useState(stored.saved ? '保存した明細を復元しました。' : '')
  const [saveError, setSaveError] = useState('')
  const [pasteText, setPasteText] = useState('')
  const [pasteError, setPasteError] = useState('')
  const [day, setDay] = useState(config.maximum_date)
  const [dateMode, setDateMode] = useState<'today' | 'selected'>('today')
  const [months, setMonths] = useState<HoldingsRequest['scenario_months']>(stored.saved ? stored.saved.months : 12)
  const [result, setResult] = useState<HoldingsResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const draft = { positions: selected, cash, months }
  const funds = selected.filter(({ symbol }) => symbol.startsWith('FUND:'))
  const feeAdjustments = Object.fromEntries(funds
    .map(({ symbol, fee }) => [symbol, Number(fee) / 100] as const)
    .filter(([, change]) => change !== 0))

  useEffect(() => {
    function refresh(event: StorageEvent) {
      if (event.key !== null && event.key !== holdingsKey) return
      const latest = readHoldings(config)
      setStored(latest)
      setSaveMessage(latest.saved ? '別のタブで保存されました。「明細を復元」で反映できます。' : '')
    }
    window.addEventListener('storage', refresh)
    return () => window.removeEventListener('storage', refresh)
  }, [config])

  function clearResult() {
    setResult(null)
    setError('')
    setSaveMessage('')
    setSaveError('')
  }

  function updateHolding(symbol: string, changes: Partial<Pick<HoldingInput, 'quantity' | 'fee'>>) {
    setSelected((rows) => rows.map((row) => row.symbol === symbol ? { ...row, ...changes } : row))
    clearResult()
  }

  function saveHoldings() {
    const issue = inputError(draft)
    setSaveError(issue)
    setSaveMessage('')
    if (issue) return
    try {
      localStorage.setItem(holdingsKey, JSON.stringify(draft))
      setStored({ saved: draft, error: '' })
      setSaveMessage('明細をこのブラウザに保存しました。')
    } catch {
      setSaveError(storageError)
    }
  }

  function restoreHoldings() {
    const latest = readHoldings(config)
    setStored(latest)
    if (!latest.saved) {
      setSaveMessage(latest.error ? '' : '保存した明細がありません。')
      return
    }
    setSelected(latest.saved.positions)
    setCash(latest.saved.cash)
    setMonths(latest.saved.months)
    clearResult()
    setSaveMessage('保存した明細を復元しました。')
  }

  function forgetHoldings() {
    if (!window.confirm('このブラウザに保存した明細を削除しますか？ 入力欄と評価記録は残ります。')) return
    try {
      localStorage.removeItem(holdingsKey)
      setStored({ saved: null, error: '' })
      setSaveError('')
      setSaveMessage('保存した明細を削除しました。')
    } catch {
      setStored({ ...stored, error: storageError })
      setSaveMessage('')
    }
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
      const rows = new Map(selected.map((row) => [row.symbol, row]))
      for (const { symbol, name, quantity, yen } of pasted.values()) {
        const current = rows.get(symbol)
        rows.set(symbol, {
          symbol,
          name: current?.name ?? (name || symbol),
          quantity: quantity || (current?.quantity ?? defaultQuantity(symbol)),
          yen: quantity ? Boolean(yen) : current?.yen ?? false,
          fee: current?.fee ?? '',
        })
      }
      setSelected([...rows.values()])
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
    const issue = inputError(draft)
    if (issue) {
      setError(issue)
      return
    }
    const positions: Record<string, number> = {}
    const fundValues: Record<string, number> = {}
    for (const { symbol, quantity, yen } of selected) {
      const amounts = yen ? fundValues : positions
      amounts[symbol] = Number(quantity)
    }
    setBusy(true)
    try {
      setResult(await analyzeHoldings({
        valuation_date: dateMode === 'selected' ? day : undefined,
        market: marketForSelection(selected),
        positions,
        fund_values_jpy: fundValues,
        cash_jpy: Number(cash), scenario_months: months,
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
              setSelected(symbols.map((match) => selected.find((row) => row.symbol === match.symbol) ?? {
                ...match, quantity: defaultQuantity(match.symbol), yen: false, fee: '',
              }))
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
            {selected.map(({ symbol, name, yen, quantity }, index) => (
              <div className="holding-quantity" key={symbol}>
                <label htmlFor={`holding-quantity-${index}`}>{name} の{yen ? '評価額（円）' : `保有数量（${units(symbol)}）`}</label>
                <input id={`holding-quantity-${index}`} type="number" min="0" step="any" required
                  value={quantity} onInput={(event) => updateHolding(symbol, { quantity: event.currentTarget.value })} />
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
                {funds.map(({ symbol, name, fee }, index) => (
                  <div className="holding-quantity" key={symbol}>
                    <label htmlFor={`holding-fee-${index}`}>{name} の費用差（年率・ポイント）</label>
                    <input id={`holding-fee-${index}`} type="number" step="any" placeholder="0"
                      value={fee} onInput={(event) => updateHolding(symbol, { fee: event.currentTarget.value })} />
                  </div>
                ))}
              </details>
            )}
            <button className="primary" type="submit">保有資産を評価</button>
            <div className="holdings-save">
              <button type="button" className="secondary" onClick={saveHoldings}
                disabled={!selected.length && !(Number(cash) > 0)}>
                {stored.saved ? '明細を上書き保存' : '明細を端末に保存'}
              </button>
              {stored.saved && (
                <div className="saved-actions">
                  <button type="button" className="text-button" onClick={restoreHoldings}>明細を復元</button>
                  <button type="button" className="text-button danger" onClick={forgetHoldings}>保存した明細を削除</button>
                </div>
              )}
              <p className="muted">このブラウザに保存し、次回自動で復元します。共有端末での保存はお控えください。</p>
              {saveMessage && <p className="save-status" role="status">{saveMessage}</p>}
              {(saveError || stored.error) && <p className="error" role="alert">{saveError || stored.error}</p>}
            </div>
          </fieldset>
        </form>
      </section>
      <section className="panel results" aria-labelledby="holdings-results">
        <h2 id="holdings-results">保有資産の評価</h2>
        {busy && <LoadingSkeleton area="results" />}
        {error && <p className="error" role="alert">{error}</p>}
        <HoldingsHistory result={result} showEmpty={!busy && !error} />
        {result && <HoldingsResults result={result} selected={selected} feeAdjustments={feeAdjustments} />}
      </section>
    </div>
  )
}
