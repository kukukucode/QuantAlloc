import { Activity, lazy, StrictMode, Suspense, useEffect, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import {
  analyze,
  fetchConfig,
  marketForSelection,
  type AnalysisConfig,
  type AnalysisRequest,
  type AnalysisResponse,
  type BenchmarkId,
  type PerformanceRow,
  type ScenarioAdjustment,
  type SymbolMatch,
} from './api'
import PortfolioScore from './PortfolioScore'
import SymbolPicker from './SymbolPicker'
import LoadingSkeleton from './LoadingSkeleton'
import ExecutionSummary from './ExecutionSummary'
import AllocationChart from './AllocationChart'
import PortfolioScenarios from './PortfolioScenarios'
import HoldingsWorkspace from './HoldingsWorkspace'
import '@fontsource-variable/inter'
import '@fontsource-variable/noto-sans-jp'
import './styles.css'

const ReturnChart = lazy(() => import('./ReturnChart'))
const percent = new Intl.NumberFormat('ja-JP', { style: 'percent', minimumFractionDigits: 2 })
const decimal = new Intl.NumberFormat('ja-JP', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
})
const metricColumns = [
  { key: 'period_return', label: '期間リターン' },
  { key: 'cagr', label: '年率リターン' },
  { key: 'volatility', label: '年率ボラティリティ' },
  { key: 'sharpe', label: 'シャープレシオ' },
  { key: 'max_drawdown', label: '最大ドローダウン' },
] as const

type AnalysisForm = Omit<AnalysisRequest, 'market' | 'tickers' | 'impact_initial_capital' | 'scenario'> & {
  selected: SymbolMatch[]
  compareExecution: boolean
  capitals: Record<string, string>
  scenarioMonths: 0 | 3 | 6 | 12
  scenarioAdjustment: ScenarioAdjustment | null
  scenarioAmounts: Record<string, { initial: string; monthly: string }>
}
type AnalysisPage = 'portfolio' | 'stock'
type Page = AnalysisPage | 'holdings'
const pages = {
  portfolio: { title: 'ポートフォリオ分析', description: '日本株・米国株・国内投資信託の配分戦略を検証し、ベンチマークと比較します。' },
  stock: { title: '個別銘柄分析', description: '日本株・米国株から1銘柄を選び、保有した場合の過去成績をベンチマークと比較します。' },
  holdings: { title: '保有資産', description: '保有銘柄と現金を評価し、記録した資産推移と将来のシナリオを確認できます。' },
} satisfies Record<Page, { title: string; description: string }>

function currentPage(): Page {
  const tab = window.location.hash.slice(1)
  return tab === 'stock' || tab === 'holdings' ? tab : 'portfolio'
}

function formatMetric(row: PerformanceRow, key: (typeof metricColumns)[number]['key']) {
  const value = row[key]
  if (value === null) return '—'
  return (key === 'sharpe' ? decimal : percent).format(value)
}

function Result({ result, selected, page, capital, investment }: {
  result: AnalysisResponse
  selected: SymbolMatch[]
  page: AnalysisPage
  capital?: number
  investment?: { initial: number; monthly: number }
}) {
  const [chartMode, setChartMode] = useState<'amount' | 'return'>('amount')
  const { evaluation, performance, cumulative_returns: points, requested, execution } = result
  const chartCapital = chartMode === 'amount' ? capital : undefined
  const stock = page === 'stock' ? selected[0] : undefined
  const strategyLabel = stock
    ? (stock.name === stock.symbol ? stock.symbol : `${stock.name} (${stock.symbol})`)
    : performance[0]?.label ?? requested.strategy
  const baselineLabel = execution ? `${strategyLabel}（一律${execution.fixed_cost_bps} bps）` : strategyLabel
  const periodReturn = points.at(-1)?.strategy ?? 0
  const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency: result.currency })
  const signedMoney = new Intl.NumberFormat('ja-JP', {
    style: 'currency', currency: result.currency, signDisplay: 'exceptZero',
  })
  const scoreTitle = stock ? '個別銘柄の採点' : 'ポートフォリオ採点'
  const rows = [...performance]
  if (execution?.performance) rows.splice(1, 0, execution.performance)
  const entries = Object.entries(result.entry_dates).sort((left, right) => left[1].localeCompare(right[1]))
  const portfolioDates = new Map<string, string[]>()
  const names = new Map(selected.filter(({ symbol }) => symbol.startsWith('FUND:')).map(
    ({ symbol, name }) => [symbol, name],
  ))
  const displaySymbol = (symbol: string) => names.get(symbol) ?? symbol.replace(/^FUND:/, '')
  for (const [symbol, day] of entries) {
    const group = portfolioDates.get(day) ?? []
    group.push(symbol)
    portfolioDates.set(day, group)
  }
  let assetCount = 0

  return (
    <>
      <p className="muted">指定期間 {requested.start_date} 〜 {requested.end_date}</p>
      <p className="evaluation">
        共通評価期間{' '}
        <strong>
          {evaluation.start_date} 〜 {evaluation.end_date}
        </strong>
        <span>{evaluation.observations}営業日</span>
      </p>
      {(!result.annualized_metrics_available || result.applied_strategy !== requested.strategy || result.unavailable_tickers.length > 0 || result.skipped_sessions > 0) && (
        <div className="analysis-notice">
          {result.applied_strategy !== requested.strategy && (
            <p>選んだ戦略の学習履歴が足りないため、Equal Weightの結果を参考表示しています。</p>
          )}
          {evaluation.observations < result.minimum_annualized_observations && (
            <p>共通評価が{result.minimum_annualized_observations}営業日未満のため、年率指標とシャープレシオは表示しません。期間リターンと最大ドローダウンはこの期間内の参考値です。</p>
          )}
          {result.skipped_sessions > 0 && (
            <details className="missing-quotes">
              <summary>価格データが欠けていた{result.skipped_sessions}営業日を除外しました</summary>
              <p>すべての比較系列から除外し、前後の値動きは次の評価日に反映しています。</p>
              <ul>
                {Object.entries(result.missing_quotes).map(([day, symbols]) => (
                  <li key={day}><time dateTime={day}>{day}</time> {symbols.map(displaySymbol).join('、') || '比較に必要な価格データ'}</li>
                ))}
              </ul>
            </details>
          )}
          {result.unavailable_tickers.length > 0 && (
            <p>指定期間に組み入れに必要な価格がそろわなかった銘柄：{result.unavailable_tickers.map(displaySymbol).join('、')}</p>
          )}
        </div>
      )}
      {portfolioDates.size > 1 && (
        <div className="allocation-history">
          <h3>銘柄の組み入れ</h3>
          <ul>
            {[...portfolioDates].map(([day, symbols], index) => {
              assetCount += symbols.length
              return <li key={day}>{day} {index > 0 && `${symbols.map(displaySymbol).join('、')}を追加し、`}{assetCount}銘柄・各{percent.format(1 / assetCount)}</li>
            })}
          </ul>
          <p className="muted">新しい銘柄は最初の価格を確認した後、次の評価日に組み入れます。</p>
        </div>
      )}
      {page === 'portfolio' && (
        <AllocationChart weights={result.ending_weights} date={evaluation.end_date} selected={selected} />
      )}
      <PortfolioScore result={result} title={execution ? `${scoreTitle}（一律${execution.fixed_cost_bps} bps）` : scoreTitle} />
      {execution && requested.impact_initial_capital != null && (
        <ExecutionSummary comparison={execution} currency={result.currency} capital={requested.impact_initial_capital} />
      )}
      <div className="table-scroll" tabIndex={0} aria-label="成績の比較表">
        <table>
          <thead>
            <tr>
              <th scope="col">比較対象</th>
              {metricColumns.map(({ key, label }) => (
                <th scope="col" key={key}>
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={row.label}>
                <th scope="row">{i === 0 ? baselineLabel : row.label}</th>
                {metricColumns.map(({ key }) => (
                  <td key={key}>{formatMetric(row, key)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="chart-heading">
        <h3>{chartCapital === undefined ? '累積リターン' : '資産額の推移'}</h3>
        {capital !== undefined && (
          <div className="chart-toggle" role="group" aria-label="グラフの表示単位">
            <button type="button" aria-pressed={chartMode === 'amount'} onClick={() => setChartMode('amount')}>資産額</button>
            <button type="button" aria-pressed={chartMode === 'return'} onClick={() => setChartMode('return')}>累積リターン</button>
          </div>
        )}
      </div>
      {chartCapital !== undefined && (
        <div className="asset-summary">
          <p className="muted">バックテストの試算 · {baselineLabel}</p>
          <dl>
            <div><dt>初期運用額</dt><dd>{money.format(chartCapital)}</dd></div>
            <div><dt>期末資産額</dt><dd>{money.format(chartCapital * (1 + periodReturn))}</dd></div>
            <div><dt>期間中の増減</dt><dd>{signedMoney.format(chartCapital * periodReturn)}</dd></div>
          </dl>
        </div>
      )}
      <Suspense fallback={<LoadingSkeleton area="chart" />}>
        <ReturnChart
          points={points}
          strategyLabel={baselineLabel}
          benchmarks={result.benchmarks}
          impactLabel={execution?.performance?.label}
          opening={chartCapital === undefined ? undefined : {
            date: result.initial_valuation_date,
            capital: chartCapital,
            currency: result.currency,
          }}
        />
      </Suspense>
      <p className="muted">
        {stock ? '個別銘柄は購入・売却時の費用を含めずに評価します。' : '戦略は売買コスト控除後です。'}
        全系列を{result.currency}ベースで比較しています。
        {requested.benchmarks?.includes('mixed') && '日米50/50はTOPIXとS&P 500の連動ETFを63評価日ごとに均等配分します。'}
        {(requested.benchmarks?.includes('all_country') || requested.tickers.some((symbol) => symbol.startsWith('FUND:'))) && '投資信託は分配金再投資ベースの基準価額で評価します。'}
      </p>
      {result.scenario && investment && (
        <PortfolioScenarios scenario={result.scenario} currency={result.currency}
          adjustment={requested.scenario?.adjustment} benchmarkLabel={result.benchmark_label} investment={investment}
          funds={requested.tickers.some((ticker) => ticker.startsWith('FUND:'))} />
      )}
    </>
  )
}

function AnalysisWorkspace({ page, config }: { page: AnalysisPage; config: AnalysisConfig }) {
  const singleStock = page === 'stock'
  const [form, setForm] = useState<AnalysisForm>(() => {
    const { start_date, end_date, strategy, tickers } = config.defaults
    return {
      start_date,
      end_date,
      strategy: singleStock ? 'equal_weight' : strategy,
      selected: singleStock ? [] : tickers.map((symbol) => ({ symbol, name: symbol })),
      benchmarks: null,
      compareExecution: false,
      capitals: {},
      scenarioMonths: 0,
      scenarioAdjustment: null,
      scenarioAmounts: {},
    }
  })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<AnalysisResponse | null>(null)
  const marketId = marketForSelection(form.selected)
  const market = config.markets[marketId]
  const capital = form.capitals[market.currency] ?? (market.currency === 'JPY' ? '10000000' : '100000')
  const scenarioAmounts = form.scenarioAmounts[market.currency] ?? { initial: capital, monthly: '0' }
  const investment = { initial: Number(scenarioAmounts.initial), monthly: Number(scenarioAmounts.monthly) }
  const benchmarks = form.benchmarks ?? [config.default_benchmarks[marketId]]
  const adjustment = form.scenarioAdjustment &&
    form.selected.some(({ symbol }) => symbol === form.scenarioAdjustment?.ticker)
    ? form.scenarioAdjustment : null

  function updateForm(changes: Partial<AnalysisForm>) {
    setForm((current) => ({ ...current, ...changes }))
    setResult(null)
    setError('')
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    setResult(null)
    setError('')
    if (form.start_date > form.end_date) {
      setError('終了日は開始日以降にしてください。')
      return
    }

    const { selected, start_date, end_date, strategy } = form
    const tickers = selected.map(({ symbol }) => symbol)
    if (singleStock ? tickers.length !== 1 : tickers.length === 0 || tickers.length > config.max_tickers) {
      setError(singleStock ? '分析する銘柄を1件選択してください。' : `銘柄を1〜${config.max_tickers}件選択してください。`)
      return
    }
    if (!benchmarks.length) {
      setError('比較するベンチマークを1つ以上選択してください。')
      return
    }
    if (!singleStock && (!Number.isFinite(Number(capital)) || Number(capital) <= 0)) {
      setError('初期運用額には正の金額を入力してください。')
      return
    }
    const scale = Math.max(investment.initial, investment.monthly)
    if (form.scenarioMonths && (
      !Number.isFinite(scale) || scale <= 0 || investment.initial < 0 || investment.monthly < 0
    )) {
      setError('初期投資額か月間積立額の少なくとも一方に、正の金額を入力してください。')
      return
    }

    setBusy(true)
    try {
      const request: AnalysisRequest = { start_date, end_date, strategy, market: marketId, tickers, benchmarks }
      if (form.compareExecution) request.impact_initial_capital = Number(capital)
      if (form.scenarioMonths) request.scenario = {
        months: form.scenarioMonths,
        adjustment,
        cash_flows: { initial: investment.initial / scale, monthly: investment.monthly / scale },
      }
      setResult(await analyze(request))
    } catch (reason) {
      setError(errorMessage(reason))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="workspace">
      <section className="panel settings" aria-labelledby={`${page}-settings-title`}>
        <h2 id={`${page}-settings-title`}>分析条件</h2>
      <form onSubmit={submit}>
        <fieldset disabled={busy}>
          <SymbolPicker
            selected={form.selected}
            limit={singleStock ? 1 : config.max_tickers}
            singleStock={singleStock}
            onChange={(selected) => updateForm({ selected })}
          />
          <fieldset className="benchmark-options">
            <legend>ベンチマーク</legend>
            {(Object.keys(config.benchmarks) as BenchmarkId[]).map((id) => (
              <label key={id}>
                <input
                  type="checkbox"
                  checked={benchmarks.includes(id)}
                  onChange={(event) => updateForm({
                    benchmarks: event.currentTarget.checked
                      ? [...benchmarks, id]
                      : benchmarks.filter((item) => item !== id),
                  })}
                />
                {config.benchmarks[id].label}
              </label>
            ))}
          </fieldset>
          {!singleStock && (
            <>
              <label htmlFor={`${page}-strategy`}>戦略</label>
              <select
                id={`${page}-strategy`}
                value={form.strategy}
                onChange={(event) => updateForm({ strategy: event.target.value })}
              >
                {Object.entries(config.strategies).map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
            </>
          )}
          <label htmlFor={`${page}-start`}>評価開始日</label>
          <input
            id={`${page}-start`}
            type="date"
            required
            max={config.maximum_date}
            value={form.start_date}
            onInput={(event) => updateForm({ start_date: event.currentTarget.value })}
          />
          <label htmlFor={`${page}-end`}>評価終了日</label>
          <input
            id={`${page}-end`}
            type="date"
            required
            max={config.maximum_date}
            value={form.end_date}
            onInput={(event) => updateForm({ end_date: event.currentTarget.value })}
          />
          <p className="field-note">日次リターンの評価は両端を含みます。{!singleStock && '学習が必要な戦略は開始日より前の株価も取得します。'}</p>
          {!singleStock && (
            <>
              <label htmlFor={`${page}-capital`}>初期運用額（{market.currency}）</label>
              <input
                id={`${page}-capital`}
                type="number"
                min="0.01"
                step="any"
                required
                value={capital}
                onInput={(event) => updateForm({
                  capitals: { ...form.capitals, [market.currency]: event.currentTarget.value },
                })}
              />
              <div className="execution-settings">
                <label className="execution-toggle">
                  <input
                    type="checkbox"
                    checked={form.compareExecution}
                    onChange={(event) => updateForm({ compareExecution: event.currentTarget.checked })}
                  />
                  推定インパクトと比較
                </label>
              </div>
              <label htmlFor="scenario-months">将来シナリオ</label>
              <select
                id="scenario-months"
                value={form.scenarioMonths}
                onChange={(event) => updateForm({ scenarioMonths: Number(event.currentTarget.value) as AnalysisForm['scenarioMonths'] })}
              >
                <option value={0}>表示しない</option>
                <option value={3}>3か月</option>
                <option value={6}>6か月</option>
                <option value={12}>12か月</option>
              </select>
              {form.scenarioMonths > 0 && (
                <>
                  <label htmlFor="scenario-initial">初期投資額（{market.currency}）</label>
                  <input id="scenario-initial" type="number" min="0" step="any" required value={scenarioAmounts.initial}
                    onInput={(event) => updateForm({
                      scenarioAmounts: { ...form.scenarioAmounts, [market.currency]: { ...scenarioAmounts, initial: event.currentTarget.value } },
                    })} />
                  <label htmlFor="scenario-monthly">月間積立額（{market.currency}）</label>
                  <input id="scenario-monthly" type="number" min="0" step="any" required value={scenarioAmounts.monthly}
                    onInput={(event) => updateForm({
                      scenarioAmounts: { ...form.scenarioAmounts, [market.currency]: { ...scenarioAmounts, monthly: event.currentTarget.value } },
                    })} />
                  <label htmlFor="scenario-ticker">例外期間を調整する銘柄</label>
                  <select
                    id="scenario-ticker"
                    value={adjustment?.ticker ?? ''}
                    onChange={(event) => {
                      const ticker = event.currentTarget.value
                      updateForm({ scenarioAdjustment: ticker
                        ? { ticker, start_date: adjustment?.start_date ?? '', end_date: adjustment?.end_date ?? '' }
                        : null })
                    }}
                  >
                    <option value="">調整しない</option>
                    {form.selected.map(({ symbol, name }) => (
                      <option key={symbol} value={symbol}>{name === symbol ? symbol : `${name} (${symbol})`}</option>
                    ))}
                  </select>
                  {adjustment && (
                    <>
                      <label htmlFor="scenario-start">例外期間の開始日</label>
                      <input id="scenario-start" type="date" required value={adjustment.start_date}
                        min={form.start_date} max={adjustment.end_date || form.end_date}
                        onInput={(event) => updateForm({ scenarioAdjustment: { ...adjustment, start_date: event.currentTarget.value } })} />
                      <label htmlFor="scenario-end">例外期間の終了日</label>
                      <input id="scenario-end" type="date" required value={adjustment.end_date}
                        min={adjustment.start_date || form.start_date} max={form.end_date}
                        onInput={(event) => updateForm({ scenarioAdjustment: { ...adjustment, end_date: event.currentTarget.value } })} />
                    </>
                  )}
                </>
              )}
            </>
          )}
          <button className="primary" type="submit">
            分析を実行
          </button>
        </fieldset>
      </form>
      <dl className="assumptions">
        <div>
          <dt>評価通貨</dt>
          <dd>{form.selected.length ? market.currency : '—'}</dd>
        </div>
        {!singleStock && (
          <>
            <div>
              <dt>学習期間</dt>
              <dd>{form.strategy === 'equal_weight' ? '不要' : `${config.estimation_window}営業日`}</dd>
            </div>
            <div>
              <dt>リバランス間隔</dt>
              <dd>{config.holding_period}営業日</dd>
            </div>
            <div>
              <dt>売買コスト</dt>
              <dd>{config.transaction_cost_bps} bps</dd>
            </div>
          </>
        )}
      </dl>
      </section>
      <section className="panel results" aria-labelledby={`${page}-results-title`}>
        <h2 id={`${page}-results-title`}>分析結果</h2>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {busy && <LoadingSkeleton area="results" />}
        {!result && !busy && !error && (
          <p className="empty">{singleStock ? '銘柄を1つ選び、分析を実行してください。' : '分析を実行すると、銘柄配分・資産額の推移・成績比較を表示します。'}</p>
        )}
        {result && (
          <Result result={result} selected={form.selected} page={page}
            capital={singleStock ? undefined : Number(capital)}
            investment={form.scenarioMonths ? investment : undefined} />
        )}
      </section>
    </div>
  )
}

function App() {
  const [page, setPage] = useState(currentPage)
  const [config, setConfig] = useState<AnalysisConfig | null>(null)
  const [configError, setConfigError] = useState('')

  useEffect(() => {
    const syncPage = () => setPage(currentPage())
    window.addEventListener('hashchange', syncPage)
    return () => window.removeEventListener('hashchange', syncPage)
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    fetchConfig(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setConfig(data)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setConfigError(errorMessage(reason))
      })
    return () => controller.abort()
  }, [])

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
          QuantAlloc
        </div>
        <nav className="analysis-nav" aria-label="分析メニュー">
          {(Object.keys(pages) as Page[]).map((id) => (
            <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined}>{pages[id].title}</a>
          ))}
        </nav>
        <span className="version">v0.35</span>
      </header>
      <main>
        <div className="intro">
          <h1>{pages[page].title}</h1>
          <p>{pages[page].description}</p>
        </div>
        {configError && (
          <section className="panel config-error">
            <p className="error" role="alert">{configError}</p>
            <button className="primary" onClick={() => window.location.reload()}>再読み込み</button>
          </section>
        )}
        {!config && !configError && (
          <div className="workspace">
            <section className="panel settings"><h2>分析条件</h2><LoadingSkeleton area="settings" /></section>
            <section className="panel results"><h2>分析結果</h2><LoadingSkeleton area="results" /></section>
          </div>
        )}
        {config && (Object.keys(pages) as Page[]).map((id) => (
          <Activity key={id} mode={page === id ? 'visible' : 'hidden'}>
            {id === 'holdings' ? <HoldingsWorkspace config={config} /> : <AnalysisWorkspace page={id} config={config} />}
          </Activity>
        ))}
      </main>
    </>
  )
}

function errorMessage(reason: unknown) {
  return reason instanceof Error ? reason.message : '分析を完了できませんでした。'
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
