import { lazy, Suspense, useId, useState } from 'react'
import type { ScenarioAdjustment, ScenarioComparison } from './api'
import LoadingSkeleton from './LoadingSkeleton'

const ScenarioChart = lazy(() => import('./ScenarioChart'))

export const scenarioLevels = [
  { key: 'pessimistic', label: '悲観', percentile: 10, color: '--chart-rose', dash: [5, 4] },
  { key: 'typical', label: '通常', percentile: 50, color: '--chart-strategy', dash: [] },
  { key: 'optimistic', label: '楽観', percentile: 90, color: '--chart-benchmark', dash: [10, 4] },
] as const

export default function PortfolioScenarios({ scenario, currency, investment, adjustment, benchmarkLabel, holdings = false, cash = false, funds = false, fundFeeAdjustments = [] }: {
  scenario: ScenarioComparison
  currency: string
  investment: { initial: number; monthly: number }
  adjustment?: ScenarioAdjustment | null
  benchmarkLabel?: string
  holdings?: boolean
  cash?: boolean
  funds?: boolean
  fundFeeAdjustments?: { name: string; change: number }[]
}) {
  const [showAdjusted, setShowAdjusted] = useState(true)
  const title = useId()

  const { baseline, adjusted, sample, unavailable_reason, adjustment_unavailable_reason, value_unit } = scenario
  const baselineEnd = baseline.at(-1)
  const adjustedEnd = adjusted?.at(-1)
  const points = showAdjusted && adjusted ? adjusted : baseline
  const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency })
  const percent = new Intl.NumberFormat('ja-JP', { style: 'percent', maximumFractionDigits: 2, signDisplay: 'exceptZero' })
  const pointsFormat = new Intl.NumberFormat('ja-JP', { maximumFractionDigits: 4, signDisplay: 'exceptZero' })
  const { initial, monthly } = investment
  const scale = value_unit === 'capital_multiple' ? Math.max(initial, monthly) : initial
  const offset = value_unit === 'return' ? 1 : 0
  const amount = (value: number) => scale * (value + offset)

  return (
    <section className="scenario-results" aria-labelledby={title}>
      <h3 id={title}>将来シナリオ</h3>
      {unavailable_reason && <p className="analysis-notice">{unavailable_reason}</p>}
      {baselineEnd && (
        <>
          <p className="muted">{holdings
            ? `保有資産 ${money.format(initial)} を起点に、今の配分で${baselineEnd.month}か月先を試算します。`
            : `初期投資額 ${money.format(initial)}、月間積立額 ${money.format(monthly)} で${baselineEnd.month}か月先を試算します。`}</p>
          {monthly > 0 && <p className="muted">{baselineEnd.month}か月後の投資元本 <strong>{money.format(initial + baselineEnd.month * monthly)}</strong></p>}
          {sample && <p className="muted">参照履歴 {sample.start_date} 〜 {sample.end_date}（{sample.observations}評価日）</p>}
          {fundFeeAdjustments.length > 0 && (
            <p className="muted">適用した年率費用差 {fundFeeAdjustments.map(({ name, change }) =>
              `${name} ${pointsFormat.format(change * 100)}ポイント`
            ).join('、')}</p>
          )}
          {adjustedEnd && adjustment && (
            <p className="muted">{adjustment.ticker} の {adjustment.start_date} 〜 {adjustment.end_date} を、{benchmarkLabel}との差を基準に調整しています。</p>
          )}
          {adjustment_unavailable_reason && <p className="analysis-notice">{adjustment_unavailable_reason}</p>}
          <div className="table-scroll" tabIndex={0} aria-label={`${baselineEnd.month}か月後の資産額`}>
            <table>
              <thead>
                <tr>
                  <th scope="col">シナリオ</th>
                  <th scope="col">{holdings ? '資産額' : '調整なし'}</th>
                  {holdings && <th scope="col">試算リターン</th>}
                  {adjustedEnd && <th scope="col">例外期間を調整</th>}
                </tr>
              </thead>
              <tbody>
                {scenarioLevels.map(({ key, label, percentile }) => (
                  <tr key={key}>
                    <th scope="row">{label}（P{percentile}）</th>
                    <td>{money.format(amount(baselineEnd[key]))}</td>
                    {holdings && <td>{percent.format(baselineEnd[key])}</td>}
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
            {sample && <p>過去の共通リターンを10評価日ずつ抽出し、1,000通りの保有経路の各月の10・50・90パーセンタイルを表示します。</p>}
            {cash && <p>円建ての現金・銀行預金は利息0%として試算します。</p>}
            {funds && <p>投資信託の過去リターンには基準価額に反映済みの運用費用を含みます。費用差を指定した場合は、その差だけを将来の試算に反映します。</p>}
            {holdings ? (
              <p>入力した保有数量を持ち続ける場合を試算します。追加投資・売買・取引手数料・税金は含みません。試算は参照した履歴と仮定に依存します。</p>
            ) : (
              <>
                <p>初期投資と毎月末の積立はバックテスト終了時の銘柄配分で購入し、既存の保有分はリバランスせず、取引手数料や税金を含めずに試算します。</p>
                <p>例外期間を指定した場合は、対象銘柄のベンチマークに対する平均対数リターンを期間外の水準に合わせます。試算は参照した履歴と仮定に依存します。</p>
              </>
            )}
          </details>
        </>
      )}
    </section>
  )
}
