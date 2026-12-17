import type { ExecutionComparison } from './api'

const percent = new Intl.NumberFormat('ja-JP', { style: 'percent', maximumFractionDigits: 2 })

export default function ExecutionSummary({ comparison, currency, capital }: {
  comparison: ExecutionComparison
  currency: string
  capital: number
}) {
  const { impact_cost, largest_order, unavailable_reason, coefficient, window } = comparison
  const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency, maximumFractionDigits: 0 })

  return (
    <section className="execution-summary" aria-label="執行コスト比較">
      <h3>執行コスト比較</h3>
      <p>初期運用額 {money.format(capital)}。同じ配分と評価日で比較しています。</p>
      {!unavailable_reason && !largest_order && <p>この期間は推定対象となる株式・ETFの売買がありませんでした。</p>}
      {unavailable_reason ? <p className="analysis-notice">{unavailable_reason}</p> : (
        <dl className="assumptions">
          {impact_cost !== null && (
            <div><dt>累計追加コスト</dt><dd>{money.format(impact_cost)}</dd></div>
          )}
          {largest_order && (
            <>
              <div><dt>平均売買代金に対する最大注文割合</dt><dd>{percent.format(largest_order.participation)}</dd></div>
              <div><dt>{largest_order.symbol} · {largest_order.date}</dt><dd>{money.format(largest_order.notional)} / {money.format(largest_order.average_daily_notional)}</dd></div>
            </>
          )}
        </dl>
      )}
      <details className="score-method">
        <summary>推定方法</summary>
        <p>直前{window}取引日の平均売買代金と日次ボラティリティを使います。注文額に対する追加コスト率は、係数{coefficient} × 日次ボラティリティ × √(注文額 ÷ 平均売買代金) です。</p>
        <p>初期配分は保有済みと仮定します。追加コストは株式とETFの売買に適用し、非上場投信の売買には一律コストを適用します。</p>
      </details>
    </section>
  )
}
