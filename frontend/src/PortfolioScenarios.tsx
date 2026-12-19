import { lazy, Suspense, useState } from 'react'
import type { AnalysisResponse } from './api'
import LoadingSkeleton from './LoadingSkeleton'

const ScenarioChart = lazy(() => import('./ScenarioChart'))

export const scenarioLevels = [
  { key: 'pessimistic', label: '悲観', percentile: 10, color: '--chart-rose', dash: [5, 4] },
  { key: 'typical', label: '通常', percentile: 50, color: '--chart-strategy', dash: [] },
  { key: 'optimistic', label: '楽観', percentile: 90, color: '--chart-benchmark', dash: [10, 4] },
] as const

export default function PortfolioScenarios({ result, investment }: {
  result: AnalysisResponse
  investment: { initial: number; monthly: number }
}) {
  const [showAdjusted, setShowAdjusted] = useState(true)
  const { scenario, currency, requested, benchmark_label: benchmarkLabel } = result
  if (!scenario) return null

  const { baseline, adjusted, sample, unavailable_reason, adjustment_unavailable_reason, value_unit } = scenario
  const baselineEnd = baseline.at(-1)
  const adjustedEnd = adjusted?.at(-1)
  const assumption = requested.scenario?.adjustment
  const points = showAdjusted && adjusted ? adjusted : baseline
  const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency })
  const { initial, monthly } = investment
  const scale = value_unit === 'capital_multiple' ? Math.max(initial, monthly) : initial
  const offset = value_unit === 'return' ? 1 : 0
  const amount = (value: number) => scale * (value + offset)

  return (
    <section className="scenario-results" aria-labelledby="scenario-title">
      <h3 id="scenario-title">将来シナリオ</h3>
      {unavailable_reason && <p className="analysis-notice">{unavailable_reason}</p>}
      {baselineEnd && (
        <>
          <p className="muted">初期投資額 {money.format(initial)}、月間積立額 {money.format(monthly)} で{baselineEnd.month}か月先を試算します。</p>
          {monthly > 0 && <p className="muted">{baselineEnd.month}か月後の投資元本 <strong>{money.format(initial + baselineEnd.month * monthly)}</strong></p>}
          {sample && <p className="muted">参照履歴 {sample.start_date} 〜 {sample.end_date}（{sample.observations}評価日）</p>}
          {adjustedEnd && assumption && (
            <p className="muted">{assumption.ticker} の {assumption.start_date} 〜 {assumption.end_date} を、{benchmarkLabel}との差を基準に調整しています。</p>
          )}
          {adjustment_unavailable_reason && <p className="analysis-notice">{adjustment_unavailable_reason}</p>}
          <div className="table-scroll" tabIndex={0} aria-label={`${baselineEnd.month}か月後の資産額`}>
            <table>
              <thead>
                <tr>
                  <th scope="col">シナリオ</th>
                  <th scope="col">調整なし</th>
                  {adjustedEnd && <th scope="col">例外期間を調整</th>}
                </tr>
              </thead>
              <tbody>
                {scenarioLevels.map(({ key, label, percentile }) => (
                  <tr key={key}>
                    <th scope="row">{label}（P{percentile}）</th>
                    <td>{money.format(amount(baselineEnd[key]))}</td>
                    {adjustedEnd && <td>{money.format(amount(adjustedEnd[key]))}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {adjustedEnd && (
            <div className="chart-heading">
              <div className="chart-toggle" role="group" aria-label="将来シナリオの調整表示">
                <button type="button" aria-pressed={!showAdjusted} onClick={() => setShowAdjusted(false)}>調整なし</button>
                <button type="button" aria-pressed={showAdjusted} onClick={() => setShowAdjusted(true)}>例外期間を調整</button>
              </div>
            </div>
          )}
          <Suspense fallback={<LoadingSkeleton area="chart" />}>
            <ScenarioChart points={points} levels={scenarioLevels} scale={scale} offset={offset} investment={investment} currency={currency} />
          </Suspense>
          <details className="score-method">
            <summary>試算方法と前提</summary>
            <p>過去の共通リターンを10評価日ずつ抽出し、1,000通りの保有経路の各月の10・50・90パーセンタイルを表示します。初期投資と毎月末の積立はバックテスト終了時の銘柄配分で購入します。既存の保有分はリバランスせず、手数料や税金を含めずに試算します。</p>
            <p>例外期間を指定した場合は、対象銘柄のベンチマークに対する平均対数リターンを期間外の水準に合わせます。試算は参照した履歴と仮定に依存します。</p>
          </details>
        </>
      )}
    </section>
  )
}
