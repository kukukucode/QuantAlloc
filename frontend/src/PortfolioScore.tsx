import type { AnalysisResponse, ScoreMetric } from './api'

const labels: Record<ScoreMetric, string> = {
  cagr: '年率リターン',
  volatility: '値動きの小ささ',
  sharpe: 'シャープレシオ',
  max_drawdown: '下落の小ささ',
}

const pointsFormat = new Intl.NumberFormat('ja-JP', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
const gapFormat = new Intl.NumberFormat('ja-JP', { maximumFractionDigits: 2, signDisplay: 'exceptZero' })

function scoreUnavailable(result: AnalysisResponse) {
  if (result.evaluation.observations < result.minimum_annualized_observations) {
    return `採点には共通評価が${result.minimum_annualized_observations}営業日以上必要です。`
  }
  if (result.applied_strategy !== result.requested.strategy) {
    return '学習履歴が足りないため、選んだ戦略は採点できません。'
  }
  if (result.skipped_sessions || result.unavailable_tickers.length) {
    return '株価データが不足しているため、採点できません。'
  }
  return 'シャープレシオなど、採点に必要な指標を算出できませんでした。'
}

export default function PortfolioScore({ result }: { result: AnalysisResponse }) {
  const { score, benchmark_label: benchmark } = result

  return (
    <section className="score-card" aria-labelledby="portfolio-score-title">
      <div className="score-heading">
        <div>
          <h3 id="portfolio-score-title">ポートフォリオ採点</h3>
          <p className="muted">{benchmark}との比較</p>
        </div>
        {score && (
          <p className="score-total">
            <strong>{pointsFormat.format(score.total)}</strong><span> / 100点</span>
          </p>
        )}
      </div>
      {score ? (
        <>
          <meter className="score-meter" min={0} max={100} value={score.total} aria-labelledby="portfolio-score-title" />
          <dl className="score-breakdown">
            {score.components.map(({ metric, points, difference }) => (
              <div key={metric}>
                <dt>{labels[metric]}</dt>
                <dd><strong>{pointsFormat.format(points)}</strong> / 25点</dd>
                <dd className="score-gap">
                  ベンチマーク比 {metric === 'sharpe' ? gapFormat.format(difference) : `${gapFormat.format(difference * 100)} pp`}
                </dd>
              </div>
            ))}
          </dl>
          <details className="score-method">
            <summary>採点基準</summary>
            <p>各項目は同等なら12.5点です。差に応じて0〜25点で評価します。値動きが小さく、最大ドローダウンが浅いほど高得点です。</p>
            <p>同等の範囲は0.1パーセントポイント（pp）以内、シャープレシオは0.01以内です。差が10 pp、シャープレシオでは0.50に達すると、良い方向なら25点、悪い方向なら0点になります。</p>
          </details>
        </>
      ) : (
        <p className="muted">{scoreUnavailable(result)}</p>
      )}
    </section>
  )
}
