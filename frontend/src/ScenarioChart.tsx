import { CategoryScale, Chart, Legend, LinearScale, LineController, LineElement, PointElement, Tooltip } from 'chart.js'
import { useEffect, useRef } from 'react'
import type { ScenarioPoint } from './api'
import type { scenarioLevels } from './PortfolioScenarios'

Chart.register(CategoryScale, LinearScale, LineController, LineElement, PointElement, Legend, Tooltip)

export default function ScenarioChart({ points, levels, startingValue, currency }: {
  points: ScenarioPoint[]
  levels: typeof scenarioLevels
  startingValue: number
  currency: string
}) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (!canvas.current) return
    const theme = getComputedStyle(canvas.current)
    const muted = theme.getPropertyValue('--muted').trim()
    const money = new Intl.NumberFormat('ja-JP', { style: 'currency', currency })
    const compactMoney = new Intl.NumberFormat('ja-JP', {
      style: 'currency', currency, notation: 'compact', maximumFractionDigits: 1,
    })
    const chart = new Chart(canvas.current, {
      type: 'line',
      data: {
        labels: points.map(({ month }) => month === 0 ? '開始' : `${month}か月後`),
        datasets: levels.map(({ key, label, color, dash }) => ({
          label,
          data: points.map((point) => startingValue * (1 + point[key])),
          borderColor: theme.getPropertyValue(color).trim(),
          backgroundColor: theme.getPropertyValue(color).trim(),
          borderDash: [...dash],
        })),
      },
      options: {
        animation: false,
        font: { family: theme.fontFamily },
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        elements: { line: { borderWidth: 2 }, point: { radius: 0, hoverRadius: 4 } },
        plugins: {
          legend: { labels: { color: muted, boxWidth: 22 }, align: 'start' },
          tooltip: { callbacks: { label: (item) => `${item.dataset.label} ${money.format(item.parsed.y ?? 0)}` } },
        },
        scales: {
          x: { grid: { display: false }, ticks: { color: muted, maxTicksLimit: 5, maxRotation: 0 } },
          y: { grid: { color: theme.getPropertyValue('--line').trim() }, ticks: { color: muted, callback: (value) => compactMoney.format(Number(value)) } },
        },
      },
    })
    return () => chart.destroy()
  }, [points, levels, startingValue, currency])

  return (
    <div className="chart">
      <canvas ref={canvas} role="img" aria-label="悲観・通常・楽観シナリオの資産額推移" />
    </div>
  )
}
