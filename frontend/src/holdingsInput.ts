export function defaultQuantity(symbol: string) {
  if (symbol.startsWith('FUND:')) return ''
  return symbol.endsWith('.T') ? '100' : '1'
}

type PastedHolding = { symbol: string; quantity: string; name?: string; row: string; yen?: true }
const quantityRow = /^[+-]?[\d,.]+\s*(?:株|口|shares?|units?)$/i
const codeHeader = /^(?:銘柄(?:コード|\s*\(コード\))?|証券コード|ticker|symbol)(?:$|[,\s])/i
const tableMetadata = /^(?:保有株数|保有数量|売却注文中|取得単価|現在値|取得金額|評価額|評価損益|取引|買付|売却|メール|取引注意情報)$/
const yenRow = /^([\d,]+)\s*円$/

function readSymbol(value: string) {
  const code = value.toUpperCase()
  const jp = code.replace(/\.T$/, '')
  if (/^[0-9][0-9A-Z][0-9][0-9A-Z]$/.test(jp)) return `${jp}.T`
  if (/^(?:FUND:)?(?:\d{6}|\d[A-Z0-9]{7})$/.test(code)) return `FUND:${code.replace(/^FUND:/, '')}`
  const us = code.replace('.', '-')
  if (/^[A-Z][A-Z0-9]{0,5}(?:-[A-Z])?$/.test(us)) return us
}

function exchangeSymbol(line: string) {
  const [, code = ''] = /^([A-Z][A-Z0-9.\-]{0,7}?)\s*(?:NASDAQ|NYSEAMERICAN|NYSEARCA|NYSE|AMEX)$/i.exec(line) ?? []
  return readSymbol(code)
}

function fundNameKey(name: string) {
  return name.normalize('NFKC').toUpperCase()
    .replace(/[\s・-]/g, '')
    .replace(/[<〈【](?:購入換金手数料なし|愛称:[^>〉】]+)[>〉】]/g, '')
    .replace(/[<〈]([^>〉]+)[>〉]/g, '($1)')
    .replace(/積立設定中$/, '')
}

function readQuantity(value: string): string | undefined {
  if (!value.trim()) return ''
  const quantity = value.trim().replace(/\s*(?:株|口|shares?|units?)$/i, '')
  if (!/^(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?|\.\d+)$/.test(quantity)) return
  const amount = Number(quantity.replaceAll(',', ''))
  if (Number.isFinite(amount) && amount > 0) return String(amount)
}

function readHoldingRow(row: string): PastedHolding | undefined {
  const line = row.replace(/^[•・]\s*/, '').trim()
  const [, code = '', rawQuantity = ''] = /^([^,\s:]+(?::\d[A-Za-z0-9]{5,7})?)(?:(?:\s*[:,]\s*|\s+)(.*))?$/.exec(line) ?? []
  const symbol = readSymbol(code)
  const quantity = readQuantity(rawQuantity)
  if (symbol && quantity !== undefined) return { symbol, quantity, row }

  const [, name, bracket, tail] = /^(.*?)\s*\(([A-Za-z0-9.:-]+)\)\s*[:、]?\s*(.*)$/.exec(line) ?? []
  const bracketSymbol = readSymbol(bracket ?? '')
  const bracketQuantity = readQuantity(tail ?? '')
  if (bracketSymbol && bracketQuantity !== undefined) {
    return { symbol: bracketSymbol, quantity: bracketQuantity, name: name?.trim(), row }
  }

  const cells = line.split('\t').map((cell) => cell.trim())
  if (cells.length >= 3 && cells[0]) {
    const tabSymbol = readSymbol(cells[1] ?? '')
    const tabQuantity = readQuantity(cells[2] ?? '')
    if (tabSymbol && tabQuantity) return { symbol: tabSymbol, quantity: tabQuantity, name: cells[0], row }
    const firstSymbol = readSymbol(cells[0])
    const firstQuantity = readQuantity(cells[1] ?? '')
    if (firstSymbol && firstQuantity) return { symbol: firstSymbol, quantity: firstQuantity, row }
  }
}

function codeAboveQuantity(lines: string[], index: number) {
  let codeIndex = index - 1
  while (lines[codeIndex] === '取引注意情報') codeIndex -= 1
  return codeIndex
}

function readBrokerageTable(lines: string[], funds: Map<string, { symbol: string; name: string }>) {
  const holdings: PastedHolding[] = []
  const unread: string[] = []
  const consumedCodes = new Set<number>()
  lines.forEach((line, index) => {
    const fund = funds.get(fundNameKey(line))
    const yen = yenRow.exec(lines[index + 1] ?? '')?.[1]
    if (yen && (fund || /(?:ファンド|インデックス|eMAXIS)/i.test(line))) {
      const row = `${line}\n${lines[index + 1]}`
      const quantity = readQuantity(yen)
      if (fund && quantity) holdings.push({ ...fund, quantity, row, yen: true })
      else unread.push(row)
      return
    }
    const us = exchangeSymbol(line)
    if (us) {
      let quantity: string | undefined
      for (let next = index + 1; next < lines.length; next += 1) {
        const candidate = lines[next] ?? ''
        if (exchangeSymbol(candidate) || /^(?:現買|現売|積立)$/.test(candidate)) break
        if (/^\([\d,.]+\)$/.test(lines[next + 1] ?? '')) {
          quantity = readQuantity(candidate)
          break
        }
      }
      if (quantity) holdings.push({ symbol: us, quantity, name: lines[index - 1], row: line })
      else unread.push(line)
      return
    }
    if (!quantityRow.test(line)) {
      const inline = readHoldingRow(line)
      if (inline?.quantity) holdings.push(inline)
      return
    }
    const codeIndex = codeAboveQuantity(lines, index)
    const code = lines[codeIndex] ?? ''
    const symbol = readSymbol(code)
    const quantity = readQuantity(line)
    if (!symbol || !quantity) {
      unread.push([code, line].filter(Boolean).join('\n'))
      return
    }
    consumedCodes.add(codeIndex)
    const label = lines[codeIndex - 1] ?? ''
    const name = label && !tableMetadata.test(label) && !codeHeader.test(label)
      && !quantityRow.test(label) && !/^[-+]?\d/.test(label) ? label : undefined
    holdings.push({ symbol, quantity, name, row: `${code}\n${line}` })
  })
  lines.forEach((line, index) => {
    if (/^\d[0-9A-Z]{3}(?:\.T)?$|^(?:FUND:)?\d{6}$/i.test(line) && !consumedCodes.has(index)) {
      if (!unread.some((row) => row.split('\n').includes(line))) unread.push(line)
    }
  })
  return { holdings, unread }
}

export function parseHoldingsPaste(
  text: string,
  fundNames: Record<string, string>,
  fundAliases: Record<string, string[]> = {},
) {
  const lines = text.normalize('NFKC').split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
  const funds = new Map<string, { symbol: string; name: string }>()
  const fundCodes = new Map<string, string>()
  for (const [symbol, name] of Object.entries(fundNames)) {
    const fund = { symbol, name }
    fundCodes.set(symbol, symbol)
    for (const alias of [name, ...(fundAliases[symbol] ?? [])]) {
      funds.set(fundNameKey(alias), fund)
      if (/^\d[A-Z0-9]{7}$/.test(alias)) fundCodes.set(`FUND:${alias}`, symbol)
    }
  }
  const isBrokerage = lines.some((line, index) =>
    Boolean(exchangeSymbol(line)) ||
    (Boolean(yenRow.exec(lines[index + 1] ?? '')) && (funds.has(fundNameKey(line)) || /(?:ファンド|インデックス|eMAXIS)/i.test(line))) ||
    (quantityRow.test(line) && Boolean(readSymbol(lines[codeAboveQuantity(lines, index)] ?? ''))))
  const parsed: ReturnType<typeof readBrokerageTable> = isBrokerage
    ? readBrokerageTable(lines, funds)
    : { holdings: [], unread: [] }
  if (!isBrokerage) {
    for (const line of lines) {
      if (codeHeader.test(line)) continue
      const holding = readHoldingRow(line)
      if (holding) parsed.holdings.push(holding)
      else parsed.unread.push(line)
    }
  }
  const positions = new Map<string, PastedHolding>()
  for (const holding of parsed.holdings) {
    if (holding.symbol.startsWith('FUND:')) {
      const symbol = fundCodes.get(holding.symbol)
      if (!symbol) {
        parsed.unread.push(holding.row)
        continue
      }
      holding.symbol = symbol
      holding.name = fundNames[symbol]
    }
    const previous = positions.get(holding.symbol)
    if (previous?.yen && holding.yen) {
      previous.quantity = String(Number(previous.quantity) + Number(holding.quantity))
    } else if (previous) parsed.unread.push(holding.row)
    else positions.set(holding.symbol, holding)
  }
  return { positions, unread: parsed.unread }
}
