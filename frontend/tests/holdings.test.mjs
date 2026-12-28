import assert from 'node:assert/strict'
import test from 'node:test'
import { parseHoldingsPaste } from '../src/holdingsInput.ts'
import {
  holdingsKey, inputError, readHistory, readHoldings, storageError, valuationKey,
} from '../src/holdingsStorage.ts'

const fund = 'FUND:18312991'
const config = {
  max_holdings_tickers: 30,
  fund_names: { [fund]: 'インベスコ 世界厳選株式オープン（為替ヘッジなし・毎月決算型）' },
}
const saved = {
  positions: [
    { symbol: '7203.T', name: 'トヨタ', quantity: '100', yen: false, fee: '' },
    { symbol: 'AAPL', name: 'Apple', quantity: '1.5', yen: false, fee: '' },
    { symbol: fund, name: config.fund_names[fund], quantity: '45000', yen: true, fee: '-0.1' },
  ],
  cash: '12000',
  months: null,
}

function mockStorage(t) {
  const data = new Map()
  const original = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: {
      getItem: (key) => data.get(key) ?? null,
      key: (i) => [...data.keys()][i],
      get length() { return data.size },
    },
  })
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'localStorage', original)
    else delete globalThis.localStorage
  })
  return data
}

test('restores quantities, fund valuation mode, fees, cash and disabled scenarios', (t) => {
  const data = mockStorage(t)
  data.set(holdingsKey, JSON.stringify(saved))
  assert.deepEqual(readHoldings(config), { saved, error: '' })
})

test('rejects invalid amounts and avoids partial restores', (t) => {
  const data = mockStorage(t)
  assert.ok(inputError({ ...saved, cash: '-1' }))
  assert.ok(inputError({ ...saved, positions: [{ ...saved.positions[0], quantity: '' }] }))
  assert.equal(inputError({ ...saved, positions: [] }), '')
  const duplicate = { ...saved, positions: [...saved.positions, saved.positions[0]] }
  const unknown = { ...saved, positions: [{ ...saved.positions[2], symbol: 'FUND:000000' }] }
  for (const raw of ['{', JSON.stringify(duplicate), JSON.stringify(unknown)]) {
    data.set(holdingsKey, raw)
    const result = readHoldings(config)
    assert.equal(result.saved, null)
    assert.ok(result.error)
  }
})

test('keeps currencies separate, replaces corrections and sorts by valuation date', (t) => {
  const data = mockStorage(t)
  const first = { date: '2026-01-10', currency: 'JPY', total: 12000 }
  const second = { date: '2026-01-30', currency: 'JPY', total: 15000 }
  const usd = { date: '2026-01-30', currency: 'USD', total: 200 }
  data.set(valuationKey(second), '999')
  data.set('other', '123')
  for (const point of [second, first, usd]) data.set(valuationKey(point), String(point.total))
  const points = readHistory().points
  assert.equal(points.length, 3)
  assert.deepEqual(points.filter((point) => point.currency === 'JPY'), [first, second])
  assert.deepEqual(points.find((point) => point.currency === 'USD'), usd)
  data.delete(valuationKey(second))
  data.set(valuationKey({ ...second, date: '2026-02-30' }), '15000')
  data.set(valuationKey({ ...second, date: '2026-02-01' }), 'NaN')
  assert.deepEqual(readHistory().points, [first, usd])
  assert.ok(readHistory().error)
})

test('storage denial leaves the form and empty history usable', (t) => {
  mockStorage(t)
  Object.defineProperty(globalThis, 'localStorage', { get() { throw new Error('denied') } })
  assert.deepEqual(readHoldings(config), { saved: null, error: storageError })
  assert.deepEqual(readHistory(), { points: [], error: storageError })
})

test('brokerage paste preserves hedge labels and ignores purchase fee annotations', () => {
  const names = { ...config.fund_names, 'FUND:29313233': 'ニッセイNASDAQ100インデックスファンド' }
  const aliases = { [fund]: ['インベスコ 世界厳選株式オープン（為替ヘッジなし）（毎月決算型）'] }
  const text = [
    'インベスコ　世界厳選株式オープン＜為替ヘッジなし＞（毎月決算型）', '45,000円',
    'ニッセイＮＡＳＤＡＱ１００インデックスファンド＜購入・換金手数料なし＞積立設定中', '20,000円',
  ].join('\n')
  const result = parseHoldingsPaste(text, names, aliases)
  assert.deepEqual(result.unread, [])
  assert.equal(result.positions.get(fund).quantity, '45000')
  assert.equal(result.positions.get(fund).yen, true)
  assert.equal(result.positions.get('FUND:29313233').quantity, '20000')
})
