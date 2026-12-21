import { vi } from 'vitest'
import type { HateSpeechRow, NerEntityRow, NerSourceRow } from '@/api/types'

type Row = NerSourceRow & HateSpeechRow

const json = (body: unknown) => ({ ok: true, status: 200, json: async () => body })

/** The part of a page request that moves through a list. */
function page<T>(rows: T[], params: URLSearchParams) {
  const start = Number(params.get('cursor') ?? 0)
  const end = start + Number(params.get('limit') ?? 50)
  return { slice: rows.slice(start, end), next_cursor: end < rows.length ? String(end) : null, total: rows.length }
}

const documentKeyOf = (row: Row) => row.file_hash ?? row.filename ?? '?'

/**
 * A `fetch` that answers the findings and entity routes from rows in memory.
 *
 * It filters as the backend does (search, document, category, report) so a
 * test can tell a table that follows its filter from one that ignores it.
 *
 * @param data - `hate` and `findings` rows, the `entities` listed, and the keys
 *   the report holds (`inReport`, a Set the test may add to).
 * @param other - Answers every other request; an empty object by default.
 * @returns The stub, and `asked(path)`: the parameters of each request to a path.
 */
export function findingsServer(
  data: { hate?: HateSpeechRow[]; findings?: NerSourceRow[]; entities?: NerEntityRow[]; inReport?: Set<string> },
  other: (url: string, init?: RequestInit) => unknown = () => json({})
) {
  const fetchMock = vi.fn(async (input: unknown, init?: RequestInit) => {
    const url = new URL(String(input), 'http://localhost')
    const { pathname, searchParams: params } = url
    const q = (params.get('q') ?? '').toLowerCase()

    const isHate = pathname.startsWith('/collections/hate-speech')
    if (isHate || pathname.startsWith('/collections/ner/sources')) {
      const prefix = isHate ? 'hate:' : 'entity:'
      const all = ((isHate ? data.hate : data.findings) ?? []) as Row[]
      const held = (row: Row) => data.inReport?.has(`${prefix}${row.chunk_id}`) ?? false
      const keep = (row: Row, except?: 'document' | 'category' | 'report') =>
        (!q || `${row.chunk_text} ${row.reason} ${row.filename}`.toLowerCase().includes(q)) &&
        (except === 'document' || !params.get('document') || documentKeyOf(row) === params.get('document')) &&
        (except === 'category' || !params.get('category') || row.category === params.get('category')) &&
        (except === 'report' || params.get('hide_in_report') !== 'true' || !held(row))
      const matched = all.filter((row) => keep(row))
      if (!pathname.endsWith('/facets')) {
        const { slice, ...rest } = page(matched, params)
        return json({ items: slice, ...rest })
      }
      const categories = new Map<string, number>()
      for (const row of all.filter((r) => keep(r, 'category'))) {
        categories.set(row.category ?? '', (categories.get(row.category ?? '') ?? 0) + 1)
      }
      const documents = new Map<string, Record<string, unknown> & { count: number; in_report: number }>()
      for (const row of all.filter((r) => keep(r, 'document'))) {
        const key = documentKeyOf(row)
        const doc = documents.get(key) ?? {
          key,
          file_hash: row.file_hash ?? null,
          filename: row.filename ?? '',
          count: 0,
          in_report: 0
        }
        doc.count += 1
        if (params.get('report_id') && held(row)) doc.in_report += 1
        documents.set(key, doc)
      }
      return json({
        total: all.length,
        matched: matched.length,
        in_report: params.get('report_id') ? all.filter((row) => keep(row, 'report') && held(row)).length : 0,
        categories: isHate ? [...categories].map(([category, count]) => ({ category, count })) : [],
        documents: [...documents.values()],
        documents_total: documents.size
      })
    }

    if (pathname === '/collections/ner/search') {
      const entities = data.entities ?? []
      const key = params.get('entity_key')?.toLowerCase()
      if (key) return json({ results: entities.filter((e) => `${e.text}::${e.type}`.toLowerCase() === key) })
      const named = entities.filter((e) => e.text.toLowerCase().includes(q))
      const types = new Map<string, number>()
      for (const { type } of named) types.set(type, (types.get(type) ?? 0) + 1)
      const matched = named.filter((e) => !params.get('entity_type') || e.type === params.get('entity_type'))
      const { slice, ...rest } = page(matched, params)
      return json({ results: slice, ...rest, types: [...types].map(([type, count]) => ({ type, count })) })
    }

    return other(String(input), init)
  })
  return {
    fetchMock,
    asked: (path: string) =>
      fetchMock.mock.calls
        .map(([input]) => new URL(String(input), 'http://localhost'))
        .filter((url) => url.pathname === path)
        .map((url) => Object.fromEntries(url.searchParams))
  }
}
