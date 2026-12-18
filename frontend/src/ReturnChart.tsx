import {
  CategoryScale,
  Chart,
  Legend,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  Tooltip,
} from 'chart.js'
import { useEffect, useRef } from 'react'
import type { AnalysisResponse, BenchmarkId } from './api'

Chart.register(
  CategoryScale,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  Tooltip,
  Legend,
)

type ReturnChartProps = {
  points: AnalysisResponse['cumulative_returns']
  strategyLabel: string
  benchmarks: AnalysisResponse['benchmarks']
  impactLabel?: string
  opening?: { date: string; capital: number; currency: string }
}

const benchmarkStyles: Record<BenchmarkId, { color: string; dash: number[] }> = {
  topix: { color: '--chart-benchmark', dash: [6, 4] },
  sp500: { color: '--chart-amber', dash: [2, 4] },
  nikkei225: { color: '--chart-rose', dash: [10, 4] },
  all_country: { color: '--chart-blue', dash: [8, 3, 2, 3] },
  mixed: { color: '--chart-slate', dash: [12, 3, 3, 3] },
}

export default function ReturnChart({ points, strategyLabel, benchmarks, impactLabel, opening }: ReturnChartProps) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { date, capital, currency } = opening ?? {}

  useEffect(() => {
    if (!canvas.current) return

    const theme = getComputedStyle(canvas.current)
    const strategyColor = theme.getPropertyValue('--chart-strategy').trim()
    const impactColor = theme.getPropertyValue('--chart-impact').trim()
    const muted = theme.getPropertyValue('--muted').trim()
    const grid = theme.getPropertyValue('--line').trim()
    const money = currency && new Intl.NumberFormat('ja-JP', { style: 'currency', currency })
    const compactMoney = currency && new Intl.NumberFormat('ja-JP', {
      style: 'currency', currency, notation: 'compact', maximumFractionDigits: 1,
    })
    const labels = points.map((point) => point.date)
    if (date) labels.unshift(date)
    const values = (getReturn: (point: ReturnChartProps['points'][number]) => number | null | undefined) => {
      const data = points.map((point) => {
        const value = getReturn(point)
        if (value == null) return null
        return capital === undefined ? value * 100 : capital * (1 + value)
      })
      if (capital !== undefined) data.unshift(capital)
      return data
    }
    const chart = new Chart(canvas.current, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: strategyLabel,
            data: values((point) => point.strategy),
            borderColor: strategyColor,
            backgroundColor: strategyColor,
          },
          ...(impactLabel ? [{
            label: impactLabel,
            data: values((point) => point.impact),
            borderColor: impactColor,
            backgroundColor: impactColor,
            borderDash: [8, 4],
          }] : []),
          ...benchmarks.map(({ id, label }) => {
            const style = benchmarkStyles[id]
            const color = theme.getPropertyValue(style.color).trim()
            return {
              label,
              data: values((point) => point.benchmarks[id]),
              borderColor: color,
              backgroundColor: color,
              borderDash: style.dash,
            }
          }),
        ],
      },
      options: {
        animation: false,
        font: { family: theme.fontFamily },
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        elements: { line: { borderWidth: 2 }, point: { radius: labels.length === 1 ? 4 : 0, hoverRadius: 4 } },
        plugins: {
          legend: { labels: { color: muted, boxWidth: 22 }, align: 'start' },
          tooltip: {
            callbacks: {
              label: (item) => `${item.dataset.label}: ${money ? money.format(item.parsed.y ?? 0) : `${item.formattedValue}%`}`,
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { color: muted, maxTicksLimit: 6, maxRotation: 0 },
          },
          y: {
            grid: { color: grid },
            ticks: { color: muted, callback: (value) => compactMoney ? compactMoney.format(Number(value)) : `${value}%` },
          },
        },
      },
    })

    return () => chart.destroy()
  }, [points, strategyLabel, benchmarks, impactLabel, date, capital, currency])

  return (
    <div className="chart">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`${[strategyLabel, ...(impactLabel ? [impactLabel] : []), ...benchmarks.map(({ label }) => label)].join('、')} の${opening ? '資産額の推移' : '累積リターン'}`}
      />
    </div>
  )
}
