import { Chart, Filler, LinearScale, LineController, LineElement, PointElement, Tooltip } from 'chart.js'
import { useEffect, useRef } from 'react'
import type { Valuation } from './holdingsStorage'

Chart.register(LinearScale, LineController, LineElement, PointElement, Tooltip, Filler)

const day = 86_400_000
const dateLabel = new Intl.DateTimeFormat('ja-JP', { timeZone: 'UTC', month: 'numeric', day: 'numeric', year: '2-digit' })

export default function HistoryChart({ points, currency }: { points: Valuation[]; currency: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (!canvas.current) return
    const theme = getComputedStyle(canvas.current)
    const muted = theme.getPropertyValue('--muted').trim()
    const color = theme.getPropertyValue('--chart-strategy').trim()
    const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency })
    const chart = new Chart(canvas.current, {
      type: 'line',
      data: {
        datasets: [{
          // Days since epoch keep weekends and gaps between manual entries proportional.
          data: points.map(({ date, total }) => ({ x: Date.parse(date) / day, y: total })),
          borderColor: color,
          pointBackgroundColor: color,
          pointBorderColor: '#fff',
          pointRadius: 4,
          borderWidth: 2,
          fill: 'start',
          backgroundColor: theme.getPropertyValue('--accent-soft').trim(),
        }],
      },
      options: {
        animation: false,
        maintainAspectRatio: false,
        font: { family: theme.fontFamily },
        interaction: { mode: 'nearest', axis: 'x', intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: (items) => points[items[0]?.dataIndex ?? 0]?.date ?? '',
              label: (item) => money.format(item.parsed.y ?? 0),
            },
          },
        },
        scales: {
          x: {
            type: 'linear', bounds: 'data', grid: { display: false },
            ticks: {
              color: muted, precision: 0, maxRotation: 0, maxTicksLimit: 5,
              callback: (value) => dateLabel.format(Number(value) * day),
            },
          },
          y: {
            grid: { color: theme.getPropertyValue('--line').trim() },
            ticks: { color: muted, maxTicksLimit: 5, callback: (value) => money.format(Number(value)) },
          },
        },
      },
    })
    return () => chart.destroy()
  }, [points, currency])

  return (
    <div className="chart">
      <canvas ref={canvas} role="img" aria-label={`手動で記録した資産推移（${currency}）`} />
    </div>
  )
}
