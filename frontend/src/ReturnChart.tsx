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
}

const benchmarkStyles: Record<BenchmarkId, { color: string; dash: number[] }> = {
  topix: { color: '--chart-benchmark', dash: [6, 4] },
  sp500: { color: '--chart-amber', dash: [2, 4] },
  nikkei225: { color: '--chart-rose', dash: [10, 4] },
  all_country: { color: '--chart-blue', dash: [8, 3, 2, 3] },
  mixed: { color: '--chart-slate', dash: [12, 3, 3, 3] },
}

export default function ReturnChart({ points, strategyLabel, benchmarks, impactLabel }: ReturnChartProps) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (!canvas.current) return

    const theme = getComputedStyle(canvas.current)
    const strategyColor = theme.getPropertyValue('--chart-strategy').trim()
    const impactColor = theme.getPropertyValue('--chart-impact').trim()
    const muted = theme.getPropertyValue('--muted').trim()
    const grid = theme.getPropertyValue('--line').trim()
    const chart = new Chart(canvas.current, {
      type: 'line',
      data: {
        labels: points.map((point) => point.date),
        datasets: [
          {
            label: strategyLabel,
            data: points.map((point) => point.strategy * 100),
            borderColor: strategyColor,
            backgroundColor: strategyColor,
          },
          ...(impactLabel ? [{
            label: impactLabel,
            data: points.map(({ impact }) => impact == null ? null : impact * 100),
            borderColor: impactColor,
            backgroundColor: impactColor,
            borderDash: [8, 4],
          }] : []),
          ...benchmarks.map(({ id, label }) => {
            const style = benchmarkStyles[id]
            const color = theme.getPropertyValue(style.color).trim()
            return {
              label,
              data: points.map((point) => {
                const value = point.benchmarks[id]
                return value === undefined ? null : value * 100
              }),
              borderColor: color,
              backgroundColor: color,
              borderDash: style.dash,
            }
          }),
        ],
      },
      options: {
        animation: false,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        elements: { line: { borderWidth: 2 }, point: { radius: points.length === 1 ? 4 : 0, hoverRadius: 4 } },
        plugins: {
          legend: { labels: { color: muted, boxWidth: 22 }, align: 'start' },
          tooltip: {
            callbacks: {
              label: (item) => `${item.dataset.label}: ${item.formattedValue}%`,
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
            ticks: { color: muted, callback: (value) => `${value}%` },
          },
        },
      },
    })

    return () => chart.destroy()
  }, [points, strategyLabel, benchmarks, impactLabel])

  return (
    <div className="chart">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`${[strategyLabel, ...(impactLabel ? [impactLabel] : []), ...benchmarks.map(({ label }) => label)].join('、')} の累積リターン`}
      />
    </div>
  )
}
