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
import type { AnalysisResponse } from './api'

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
  benchmarkLabel: string
}

export default function ReturnChart({ points, strategyLabel, benchmarkLabel }: ReturnChartProps) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (!canvas.current) return

    const theme = getComputedStyle(canvas.current)
    const strategyColor = theme.getPropertyValue('--chart-strategy').trim()
    const benchmarkColor = theme.getPropertyValue('--chart-benchmark').trim()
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
          {
            label: benchmarkLabel,
            data: points.map((point) => point.benchmark * 100),
            borderColor: benchmarkColor,
            backgroundColor: benchmarkColor,
            borderDash: [6, 4],
          },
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
  }, [points, strategyLabel, benchmarkLabel])

  return (
    <div className="chart">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`${strategyLabel} と ${benchmarkLabel} の累積リターン`}
      />
    </div>
  )
}
