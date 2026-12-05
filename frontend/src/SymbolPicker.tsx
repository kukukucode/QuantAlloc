import { useEffect, useId, useRef, useState } from 'react'
import { searchInstruments, type InstrumentKind, type InstrumentSearchResult, type SymbolMatch } from './api'
import LoadingSkeleton from './LoadingSkeleton'

const kinds = ['jp', 'us', 'fund'] as const
const labels: Record<InstrumentKind, string> = { jp: '日本株', us: '米国株', fund: '国内投資信託' }

type SymbolPickerProps = {
  selected: SymbolMatch[]
  limit: number
  singleStock?: boolean
  onChange: (symbols: SymbolMatch[]) => void
}

type SearchResult =
  | { data: InstrumentSearchResult; error?: never }
  | { error: string; data?: never }

export default function SymbolPicker({ selected, limit, singleStock = false, onChange }: SymbolPickerProps) {
  const inputId = useId()
  const [input, setInput] = useState('')
  const [result, setResult] = useState<SearchResult | null>(null)
  const searchInput = useRef<HTMLInputElement>(null)
  const query = input.trim()
  const canSearch = query.length >= 2
  const atLimit = !singleStock && selected.length >= limit
  const selectedSymbols = new Set(selected.map(({ symbol }) => symbol))
  const resultGroups = result?.data
    ? kinds.flatMap((kind) => {
      if (singleStock && kind === 'fund') return []
      const matches = result.data.matches[kind]
      return matches.length ? [{ kind, matches }] : []
    })
    : []

  useEffect(() => {
    if (!canSearch || atLimit) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      searchInstruments(query, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) setResult({ data })
        })
        .catch((reason: unknown) => {
          if (controller.signal.aborted) return
          setResult({ error: reason instanceof Error ? reason.message : '銘柄検索に失敗しました。' })
        })
    }, 300)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [query, canSearch, atLimit])

  function add(match: SymbolMatch) {
    if (atLimit || selectedSymbols.has(match.symbol)) return
    onChange(singleStock ? [match] : [...selected, match])
    setInput('')
    setResult(null)
    searchInput.current?.focus()
  }

  return (
    <div className="symbol-picker">
      <label htmlFor={inputId}>銘柄を検索</label>
      <input
        ref={searchInput}
        type="search"
        id={inputId}
        value={input}
        maxLength={80}
        autoComplete="off"
        disabled={atLimit}
        aria-describedby={`${inputId}-note`}
        aria-controls={`${inputId}-matches`}
        placeholder={singleStock ? '例 トヨタ、アップル' : '例 トヨタ、アップル、オルカン'}
        onChange={(event) => {
          if (event.target.value.trim() !== query) setResult(null)
          setInput(event.target.value)
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.nativeEvent.isComposing) event.preventDefault()
        }}
      />
      <p className="field-note" id={`${inputId}-note`}>
        {atLimit ? `上限の${limit}銘柄を選択中です。` : '社名または銘柄コードを2文字以上入力してください。'}
      </p>
      <div id={`${inputId}-matches`} aria-busy={canSearch && !atLimit && !result}>
        {canSearch && !atLimit && (
          <>
            {result?.data?.unavailable_markets.length ? (
              <p className="field-note symbol-status" role="status">
                {result.data.unavailable_markets.map((kind) => labels[kind]).join('・')}の候補を取得できませんでした。
              </p>
            ) : null}
            {resultGroups.length ? (
              <div className="symbol-matches" aria-label="検索結果">
                {resultGroups.map(({ kind, matches }) => (
                  <section key={kind} aria-label={labels[kind]}>
                    <h3 className="symbol-group-title">{labels[kind]}</h3>
                    <ul>
                      {matches.map((match) => (
                        <li key={match.symbol}>
                          <button
                            type="button"
                            className="symbol-option"
                            disabled={selectedSymbols.has(match.symbol)}
                            onClick={() => add(match)}
                          >
                            <strong>{match.symbol.replace(/^FUND:/, '')}</strong>
                            <span>{match.name}</span>
                            {selectedSymbols.has(match.symbol) && <small>追加済み</small>}
                          </button>
                        </li>
                      ))}
                    </ul>
                  </section>
                ))}
              </div>
            ) : result ? (
              <p className="field-note symbol-status" role={result?.error ? 'alert' : 'status'}>
                {result.error ?? '一致する銘柄がありません。'}
              </p>
            ) : <LoadingSkeleton area="search" />}
          </>
        )}
      </div>
      <div className="symbol-selection">
        {!singleStock && <div className="symbol-selection-header">
          <span>選択中 <strong>{selected.length}/{limit}</strong></span>
          {selected.length > 0 && (
            <button type="button" className="text-button" onClick={() => onChange([])}>
              すべて解除
            </button>
          )}
        </div>}
        {selected.length > 0 && (
          <ul className="symbol-chips" aria-label="選択中の銘柄">
            {selected.map(({ symbol, name }) => (
              <li key={symbol}>
                <button
                  type="button"
                  aria-label={`${symbol.startsWith('FUND:') ? name : symbol} を削除`}
                  onClick={() => onChange(selected.filter((item) => item.symbol !== symbol))}
                >
                  {singleStock ? (name === symbol ? symbol : `${name} (${symbol})`) : symbol.startsWith('FUND:') ? name : symbol} <span aria-hidden="true">×</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
