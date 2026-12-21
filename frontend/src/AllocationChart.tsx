import { useId } from 'react'
import type { SymbolMatch } from './api'

const colors = [
  '#4f46d5', '#078182', '#c05b35', '#a8366b', '#2979b9',
  '#6e8a28', '#9e5bbc', '#2a9c70', '#b27816', '#596f9b',
  '#db709d', '#407650', '#886739', '#489bb1', '#8570a8',
] as const
const percent = new Intl.NumberFormat('ja-JP', {
  style: 'percent',
  maximumFractionDigits: 2,
})

export default function AllocationChart({ weights, date, selected, unit = '銘柄' }: {
  weights: Record<string, number>
  date: string
  selected: SymbolMatch[]
  unit?: string
}) {
  const title = useId()
  const entries = Object.entries(weights)
    .filter(([, weight]) => weight > 0)
    .sort((left, right) => right[1] - left[1])
  if (!entries.length) return null

  const total = entries.reduce((sum, [, weight]) => sum + weight, 0)
  const names = new Map(selected.map(({ symbol, name }) => [symbol, name]))
  let start = 0
  const holdings = entries.map(([symbol, weight], index) => {
    const color = colors[index % colors.length] ?? colors[0]
    const end = index === entries.length - 1 ? 100 : start + weight / total * 100
    const stop = `${color} ${start}% ${end}%`
    start = end
    const ticker = symbol.replace(/^FUND:/, '')
    const name = names.get(symbol)
    return { symbol, label: name && name !== symbol ? `${name} (${ticker})` : ticker, weight, color, stop }
  })

  return (
    <section className="allocation-card" aria-labelledby={title}>
      <h3 id={title}>ポートフォリオ配分</h3>
      <p className="muted"><time dateTime={date}>{date}</time> 時点の配分</p>
      <div className="allocation-content">
        <div
          className="allocation-donut"
          style={holdings.length === 1
            ? { backgroundColor: colors[0] }
            : { backgroundImage: `conic-gradient(${holdings.map(({ stop }) => stop).join(', ')})` }}
          aria-hidden="true"
        >
          <span><strong>{holdings.length}</strong>{unit}</span>
        </div>
        <dl className="allocation-legend">
          {holdings.map(({ symbol, label, weight, color }) => (
            <div key={symbol}>
              <dt><span className="allocation-swatch" style={{ backgroundColor: color }} />{label}</dt>
              <dd>{weight < 0.0001 ? '0.01%未満' : percent.format(weight)}</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  )
}
