import { lazy, StrictMode, Suspense, useEffect, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import {
  analyze,
  fetchConfig,
  type AnalysisConfig,
  type AnalysisRequest,
  type AnalysisResponse,
  type BenchmarkId,
  type MarketId,
  type PerformanceRow,
  type SymbolMatch,
} from './api'
import PortfolioScore from './PortfolioScore'
import SymbolPicker from './SymbolPicker'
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

type AnalysisForm = Omit<AnalysisRequest, 'market' | 'tickers'> & { selected: SymbolMatch[] }

function marketForSelection(selected: SymbolMatch[]): MarketId {
  const hasYen = selected.some(({ symbol }) => symbol.endsWith('.T') || symbol.startsWith('FUND:'))
  const hasUsd = selected.some(({ symbol }) => !symbol.endsWith('.T') && !symbol.startsWith('FUND:'))
  return hasUsd ? (hasYen ? 'mixed' : 'us') : 'jp'
}

function formatMetric(row: PerformanceRow, key: (typeof metricColumns)[number]['key']) {
  const value = row[key]
  if (value === null) return '—'
  return (key === 'sharpe' ? decimal : percent).format(value)
}

function Result({ result, selected }: { result: AnalysisResponse; selected: SymbolMatch[] }) {
  const { evaluation, performance, cumulative_returns: points, requested } = result
  const strategyLabel = performance[0]?.label ?? result.requested.strategy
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
              <p>戦略とベンチマークの両方から除外し、前後の値動きは次の評価日に反映しています。</p>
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
      <PortfolioScore result={result} />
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
            {performance.map((row) => (
              <tr key={row.label}>
                <th scope="row">{row.label}</th>
                {metricColumns.map(({ key }) => (
                  <td key={key}>{formatMetric(row, key)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>累積リターン</h3>
      <Suspense
        fallback={
          <p className="chart" role="status">
            グラフを読み込んでいます…
          </p>
        }
      >
        <ReturnChart
          points={points}
          strategyLabel={strategyLabel}
          benchmarks={result.benchmarks}
        />
      </Suspense>
      <p className="muted">
        戦略は売買コスト控除後で、全系列を{result.currency}ベースで比較しています。
        {requested.benchmarks?.includes('mixed') && '日米50/50はTOPIXとS&P 500の連動ETFを63評価日ごとに均等配分します。'}
        {(requested.benchmarks?.includes('all_country') || requested.tickers.some((symbol) => symbol.startsWith('FUND:'))) && '投資信託は分配金再投資ベースの基準価額で評価します。'}
      </p>
    </>
  )
}

function App() {
  const [config, setConfig] = useState<AnalysisConfig | null>(null)
  const [form, setForm] = useState<AnalysisForm | null>(null)
  const [configError, setConfigError] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<AnalysisResponse | null>(null)
  const marketId = form ? marketForSelection(form.selected) : 'jp'
  const market = config?.markets[marketId]
  const benchmarks = form?.benchmarks ?? (config ? [config.default_benchmarks[marketId]] : [])

  useEffect(() => {
    const controller = new AbortController()
    fetchConfig(controller.signal)
      .then((data) => {
        const { start_date, end_date, strategy, tickers } = data.defaults
        setConfig(data)
        setForm({
          start_date,
          end_date,
          strategy,
          selected: tickers.map((symbol) => ({ symbol, name: symbol })),
          benchmarks: null,
        })
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setConfigError(errorMessage(reason))
      })
    return () => controller.abort()
  }, [])

  function updateForm(changes: Partial<AnalysisForm>) {
    setForm((current) => current && { ...current, ...changes })
    setResult(null)
    setError('')
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!config || !form || busy) return
    setResult(null)
    setError('')
    if (form.start_date > form.end_date) {
      setError('終了日は開始日以降にしてください。')
      return
    }

    const { selected, start_date, end_date, strategy } = form
    const tickers = selected.map(({ symbol }) => symbol)
    if (tickers.length === 0 || tickers.length > config.max_tickers) {
      setError(`銘柄を1〜${config.max_tickers}件選択してください。`)
      return
    }
    if (!benchmarks.length) {
      setError('比較するベンチマークを1つ以上選択してください。')
      return
    }

    setBusy(true)
    try {
      setResult(await analyze({ start_date, end_date, strategy, market: marketId, tickers, benchmarks }))
    } catch (reason) {
      setError(errorMessage(reason))
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
          QuantAlloc
        </div>
        <span className="version">v0.34</span>
      </header>
      <main>
        <div className="intro">
          <h1>ポートフォリオ分析</h1>
          <p>日本株・米国株・国内投資信託の配分戦略を検証し、ベンチマークと比較します。</p>
        </div>
        <div className="workspace">
          <section className="panel settings" aria-labelledby="settings-title">
            <h2 id="settings-title">分析条件</h2>
            {configError && (
              <div className="config-error">
                <p className="error" role="alert">
                  {configError}
                </p>
                <button className="primary" onClick={() => window.location.reload()}>
                  再読み込み
                </button>
              </div>
            )}
            {!config && !configError && <p role="status">設定を読み込んでいます…</p>}
            {config && form && market && (
              <>
                <form onSubmit={submit}>
                  <fieldset disabled={busy}>
                    <SymbolPicker
                      selected={form.selected}
                      limit={config.max_tickers}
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
                    <label htmlFor="strategy">戦略</label>
                    <select
                      id="strategy"
                      value={form.strategy}
                      onChange={(event) => updateForm({ strategy: event.target.value })}
                    >
                      {Object.entries(config.strategies).map(([id, label]) => (
                        <option key={id} value={id}>
                          {label}
                        </option>
                      ))}
                    </select>
                    <label htmlFor="start">評価開始日</label>
                    <input
                      id="start"
                      type="date"
                      required
                      max={config.maximum_date}
                      value={form.start_date}
                      onInput={(event) => updateForm({ start_date: event.currentTarget.value })}
                    />
                    <label htmlFor="end">評価終了日</label>
                    <input
                      id="end"
                      type="date"
                      required
                      max={config.maximum_date}
                      value={form.end_date}
                      onInput={(event) => updateForm({ end_date: event.currentTarget.value })}
                    />
                    <p className="field-note">日次リターンの評価は両端を含みます。学習が必要な戦略は開始日より前の株価も取得します。</p>
                    <button className="primary" type="submit">
                      {busy ? '分析中…' : '分析を実行'}
                    </button>
                  </fieldset>
                </form>
                <dl className="assumptions">
                  <div>
                    <dt>評価通貨</dt>
                    <dd>{market.currency}</dd>
                  </div>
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
                </dl>
              </>
            )}
          </section>
          <section className="panel results" aria-labelledby="results-title" aria-busy={busy}>
            <h2 id="results-title">分析結果</h2>
            {error && (
              <p className="error" role="alert">
                {error}
              </p>
            )}
            {busy && (
              <p className="empty" role="status">
                株価を取得してバックテストを実行しています…
              </p>
            )}
            {!result && !busy && !error && (
              <p className="empty">分析を実行すると、採点・成績比較・累積リターンを表示します。</p>
            )}
            {result && form && <Result result={result} selected={form.selected} />}
          </section>
        </div>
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
