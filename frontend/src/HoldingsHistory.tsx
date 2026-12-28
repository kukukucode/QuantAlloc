import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import type { HoldingsResponse } from './api'
import { historyPrefix, readHistory, storageError, valuationKey, type Valuation } from './holdingsStorage'
import LoadingSkeleton from './LoadingSkeleton'

const HistoryChart = lazy(() => import('./HistoryChart'))

function money(currency: string, signed = false) {
  return new Intl.NumberFormat('ja-JP', { style: 'currency', currency, signDisplay: signed ? 'exceptZero' : 'auto' })
}

export default function HoldingsHistory({ result, showEmpty }: {
  result: HoldingsResponse | null
  showEmpty: boolean
}) {
  const [history, setHistory] = useState(readHistory)
  const [currency, setCurrency] = useState<Valuation['currency'] | null>(null)
  const [actionError, setActionError] = useState('')
  const { points } = history
  const current = result && (result.currency === 'JPY' || result.currency === 'USD')
    ? { date: result.valuation_date, currency: result.currency, total: result.total_value } as const
    : null
  const recorded = current && points.find((p) => p.date === current.date && p.currency === current.currency)
  const unchanged = recorded?.total === current?.total
  const available = [...new Set(points.map((point) => point.currency))]
  const active = currency && available.includes(currency) ? currency : points.at(-1)?.currency ?? 'JPY'
  const series = useMemo(() => points.filter((point) => point.currency === active), [points, active])
  const first = series[0]
  const last = series.at(-1)
  const format = money(active)
  const change = money(active, true)

  useEffect(() => {
    setHistory(readHistory())
    function refresh(event: StorageEvent) {
      if (event.key === null || event.key.startsWith(historyPrefix)) setHistory(readHistory())
    }
    window.addEventListener('storage', refresh)
    return () => window.removeEventListener('storage', refresh)
  }, [])

  function record(point: Valuation) {
    const key = valuationKey(point)
    try {
      const previous = localStorage.getItem(key)
      if (previous !== null && Number(previous) !== point.total) {
        const amount = money(point.currency)
        if (!window.confirm(`${point.date} の記録を ${amount.format(Number(previous))} から ${amount.format(point.total)} に更新しますか？`)) return
      }
      localStorage.setItem(key, String(point.total))
      setCurrency(point.currency)
      setHistory(readHistory())
      setActionError('')
    } catch {
      setActionError(storageError)
    }
  }

  function remove(point: Valuation) {
    if (!window.confirm(`${point.date} の評価記録（${format.format(point.total)}）を削除しますか？`)) return
    try {
      localStorage.removeItem(valuationKey(point))
      setHistory(readHistory())
      setActionError('')
    } catch {
      setActionError(storageError)
    }
  }

  return (
    <>
      {current && (
        <div className="valuation-header">
          <dl className="asset-summary holdings-total">
            <div><dt>{current.date} の評価額合計</dt><dd>{money(current.currency).format(current.total)}</dd></div>
          </dl>
          <div>
            <button type="button" className="secondary" disabled={unchanged} onClick={() => record(current)}>
              {unchanged ? '記録済み' : recorded ? '同日の記録を更新' : '評価額を記録'}
            </button>
            <p className="muted">評価日と合計額をこのブラウザに保存</p>
          </div>
        </div>
      )}
      {(actionError || history.error) && <p className="error" role="alert">{actionError || history.error}</p>}
      {first && last ? (
        <section className="holdings-history" aria-labelledby="history-heading">
          <div className="chart-heading">
            <h3 id="history-heading">資産推移</h3>
            {available.length > 1 && (
              <div className="chart-toggle" role="group" aria-label="記録の通貨">
                {(['JPY', 'USD'] as const).map((code) => (
                  <button key={code} type="button" aria-pressed={active === code}
                    onClick={() => setCurrency(code)}>{code === 'JPY' ? '円' : '米ドル'}</button>
                ))}
              </div>
            )}
          </div>
          <div className="asset-summary">
            <dl>
              <div><dt>最新の記録（{last.date}）</dt><dd>{format.format(last.total)}</dd></div>
              {series.length > 1 && (
                <div><dt>初回からの増減（{first.date}〜）</dt><dd>{change.format(last.total - first.total)}</dd></div>
              )}
            </dl>
          </div>
          {series.length > 1 ? (
            <>
              <Suspense fallback={<LoadingSkeleton area="chart" />}>
                <HistoryChart points={series} currency={active} />
              </Suspense>
              <p className="muted">点は記録日の評価額です。増減には入出金や保有数量の変更も含みます。</p>
            </>
          ) : (
            <p className="muted">同じ通貨で別の日の評価額を記録すると、推移をグラフで確認できます。</p>
          )}
          <details>
            <summary>記録一覧（{series.length}件）</summary>
            <div className="table-scroll" tabIndex={0} aria-label="評価記録">
              <table>
                <thead><tr><th scope="col">評価日</th><th scope="col">評価額</th><th scope="col">前回比</th><th scope="col">操作</th></tr></thead>
                <tbody>
                  {series.slice().reverse().map((point, index) => {
                    const previous = series[series.length - index - 2]
                    return (
                      <tr key={point.date}>
                        <th scope="row">{point.date}</th>
                        <td>{format.format(point.total)}</td>
                        <td>{previous ? change.format(point.total - previous.total) : '—'}</td>
                        <td><button className="text-button danger" type="button" aria-label={`${point.date} の記録を削除`}
                          onClick={() => remove(point)}>削除</button></td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </details>
        </section>
      ) : !result && showEmpty && (
        <p className="empty">保有資産を評価すると、合計額を記録して資産推移を確認できます。</p>
      )}
    </>
  )
}
