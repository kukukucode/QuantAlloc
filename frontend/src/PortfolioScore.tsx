import type { AnalysisResponse, ScoreMetric } from './api'

const labels: Record<ScoreMetric, string> = {
  cagr: '年率リターン',
  volatility: '値動きの小ささ',
  sharpe: 'シャープレシオ',
  max_drawdown: '下落の小ささ',
}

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
            <strong>{score.total}</strong><span> / 100点</span>
          </p>
        )}
      </div>
      {score ? (
        <>
          <meter className="score-meter" min={0} max={100} value={score.total} aria-labelledby="portfolio-score-title" />
          <dl className="score-breakdown">
            {score.components.map(({ metric, points }) => (
              <div key={metric}>
                <dt>{labels[metric]}</dt>
                <dd>{points} / 25点</dd>
              </div>
            ))}
          </dl>
          <details className="score-method">
            <summary>採点基準</summary>
            <p>各項目でベンチマークより良ければ25点、同等なら12.5点、下回れば0点です。値動きと最大ドローダウンは小さい方を高く評価します。</p>
            <p>数値の差が0.1パーセントポイント以内、シャープレシオは0.01以内なら同等です。点数は共通評価期間のバックテストに基づく参考値です。</p>
          </details>
        </>
      ) : (
        <p className="muted">{scoreUnavailable(result)}</p>
      )}
    </section>
  )
}
