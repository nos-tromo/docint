import { describe, expect, it, beforeEach, afterEach, vi } from 'vitest'
import { useState } from 'react'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { EntityFindingsTable } from './EntityFindingsTable'
import { useUiStore } from '@/stores/ui'
import { useReportStore } from '@/stores/report'
import { useTranslationsStore } from '@/stores/translations'
import type { NerEntityRow, NerSourceRow } from '@/api/types'
import { captureDownloads, fileResponse } from '@/test/downloads'
import { findingsServer } from '@/test/findings'
import { NO_FINDINGS_FILTER } from '@/lib/findings'
import { useAnalysisUiStore } from '@/stores/analysisUi'

function Harness({ selected, reportDedupeKeys }: { selected: NerEntityRow | null; reportDedupeKeys?: Set<string> }) {
  const [filter, setFilter] = useState(NO_FINDINGS_FILTER)
  return (
    <EntityFindingsTable
      selected={selected}
      collection="alpha"
      reportDedupeKeys={reportDedupeKeys}
      filter={filter}
      onFilterChange={(patch) => setFilter((f) => ({ ...f, ...patch }))}
    />
  )
}

/**
 * Render the table over `findings`, held by a stubbed server, and wait for its
 * first answers. Other requests go to whatever `fetch` the test stubbed.
 */
async function renderTable(findings: NerSourceRow[], props: { reportDedupeKeys?: Set<string> } = {}) {
  const server = findingsServer({ findings, inReport: props.reportDedupeKeys }, globalThis.fetch as never)
  vi.stubGlobal('fetch', server.fetchMock)
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={qc}>
      <Harness selected={selected} {...props} />
    </QueryClientProvider>
  )
  if (findings.length) await screen.findAllByTestId('entity-finding-row')
  return { ...view, ...server }
}

const selected: NerEntityRow = {
  text: 'Berlin',
  type: 'LOC',
  mentions: 4,
  variants: [{ text: 'Berlin-Mitte' }]
}

const findings: NerSourceRow[] = [
  {
    chunk_id: 'c1',
    filename: 'doc.pdf',
    page: 3,
    chunk_text: 'Berlin is the capital.',
    entities: [{ text: 'Berlin', type: 'LOC' }]
  },
  {
    chunk_id: 'c2',
    filename: 'doc.pdf',
    page: 7,
    chunk_text: 'Alice traveled to Berlin-Mitte.',
    entities: [{ text: 'Berlin-Mitte', type: 'LOC' }]
  }
]

beforeEach(() => {
  localStorage.clear()
  useUiStore.setState({ selectedCollection: 'alpha', currentSessionId: null, previewModal: null })
  useTranslationsStore.setState({ byText: {} })
  useReportStore.setState({ activeReportId: null })
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, status: 200, json: async () => ({}) })))
  // One list of rows; the grouped arrangement is tested with the hate-speech table.
  useAnalysisUiStore.setState({ grouped: false, findingsSort: 'source' })
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('EntityFindingsTable', () => {
  it('exports the matching findings as CSV through the purpose wrapper', async () => {
    const downloads = captureDownloads()
    const fetchFile = vi.fn(async (..._args: unknown[]) =>
      fileResponse('chunk_id\n', { type: 'text/csv', filename: 'alpha-ner-sources.csv' })
    )
    vi.stubGlobal('fetch', fetchFile)
    await renderTable(findings)

    await userEvent.click(screen.getByRole('button', { name: 'Export CSV' }))

    await waitFor(() => expect(downloads.saved()).toHaveLength(1))
    // The control is the download icon; "Export CSV" survives as its name.
    const target = String(fetchFile.mock.calls.find(([u]) => String(u).includes('/export/'))?.[0])
    expect(target).toContain('/collections/alpha/export/ner-sources.csv?')
    expect(target).toContain('entity_text=Berlin')
    expect(target).toContain('entity_type=LOC')
    expect(downloads.saved()[0].download).toBe('alpha-ner-sources.csv')
  })

  it('puts its caption and actions on one shared header row', async () => {
    await renderTable(findings)
    const exportCsv = screen.getByRole('button', { name: 'Export CSV' })
    expect(exportCsv.closest('.ml-auto')).not.toBeNull()
    expect(exportCsv.closest('.flex-wrap')).toHaveTextContent(/findings for/i)
  })

  it('offers the next page below the list, not inside its scroll area', async () => {
    await renderTable(Array.from({ length: 60 }, (_, i) => ({ ...findings[0], chunk_id: `c${i}` })))
    const more = screen.getByRole('button', { name: 'Load more' })
    expect(screen.getByTestId('ner-findings-scroll')).not.toContainElement(more)
    expect(more.parentElement).toHaveClass('border-t')
  })

  it('keeps a status line under its header for the section-wide controls', async () => {
    await renderTable(findings)
    const line = screen.getByTestId('section-status')
    const header = screen.getByRole('button', { name: 'Export CSV' }).closest('.flex-wrap')!
    expect(header.compareDocumentPosition(line) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(header).not.toContainElement(line)
  })

  it('shows the findings count and a table header for the selected entity', async () => {
    await renderTable(findings)
    const heading = screen.getByText(/findings for/i).parentElement!
    expect(heading).toHaveTextContent('Berlin')
    expect(heading).toHaveTextContent(/2 chunks/i)
    // Column headers present (table layout, not an accordion).
    expect(screen.getByText('Metadata')).toBeInTheDocument()
    expect(screen.getByText('Source')).toBeInTheDocument()
  })

  it('renders one row per finding with its chunk text inline', async () => {
    await renderTable(findings)
    expect(screen.getAllByTestId('entity-finding-row')).toHaveLength(2)
    // "Berlin" is highlighted (a <mark>), so assert on the trailing segment.
    expect(screen.getByText(/is the capital/)).toBeInTheDocument()
  })

  it('Add all sends the stored translation for a translated finding and none for the rest', async () => {
    // The batch snapshots rows walked from the server, never rendered, so the
    // translation comes from the store under the row's own trimmed key (hence
    // the padded chunk_text).
    useTranslationsStore.setState({
      byText: { 'Berlin ist die Hauptstadt.': { text: 'Berlin is the capital.', target_lang: 'en', model: 'm' } }
    })
    const batchRows: NerSourceRow[] = [
      { chunk_id: 'c9', filename: 'doc.pdf', chunk_text: '  Berlin ist die Hauptstadt.  ', entities: [{ text: 'Berlin', type: 'LOC' }] },
      { chunk_id: 'c10', filename: 'doc.pdf', chunk_text: 'Ohne Übersetzung.', entities: [{ text: 'Berlin', type: 'LOC' }] }
    ]
    const captured: Record<string, unknown>[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string, init?: RequestInit) => {
        const url = String(u)
        if (url.endsWith('/reports') && init?.method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ id: 1, title: 'Untitled report', items: [] }) }
        }
        if (url.includes('/items/batch')) {
          captured.push(JSON.parse(String(init?.body)))
          return { ok: true, status: 200, json: async () => ({ added: 2, skipped: 0, updated: 0, item_count: 2 }) }
        }
        return { ok: true, status: 200, json: async () => ({}) }
      })
    )

    await renderTable(batchRows, { reportDedupeKeys: new Set() })
    await userEvent.click(screen.getByRole('button', { name: /add all findings to report/i }))

    await waitFor(() => expect(captured).toHaveLength(1))
    const items = captured[0].items as { snapshot: Record<string, unknown> }[]
    expect(items[0].snapshot.translation).toEqual({
      text: 'Berlin is the capital.',
      target_lang: 'en',
      model: 'm'
    })
    expect(items[1].snapshot).not.toHaveProperty('translation')
  })

  it('Translate all walks the section and fills the store for rows never rendered', async () => {
    // Wired to the section's page walk, not the rows on screen, so a finding
    // below the fold is translated too.
    const walked: NerSourceRow[] = [
      { chunk_id: 'c11', filename: 'doc.pdf', chunk_text: '  Berlin ist die Hauptstadt.  ', entities: [] },
      { chunk_id: 'c12', filename: 'doc.pdf', chunk_text: 'Zweiter Fund.', entities: [] }
    ]
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string, init?: RequestInit) => {
        const url = String(u)
        if (url.includes('/translate')) {
          const text = String(JSON.parse(String(init?.body)).text)
          return {
            ok: true,
            status: 200,
            json: async () => ({ ok: true, translation: `en:${text}`, model: 'm', target_lang: 'en' })
          }
        }
        return { ok: true, status: 200, json: async () => ({}) }
      })
    )

    await renderTable(walked)
    await userEvent.click(screen.getByRole('button', { name: /translate all findings/i }))

    await waitFor(() =>
      expect(Object.keys(useTranslationsStore.getState().byText).sort()).toEqual([
        'Berlin ist die Hauptstadt.',
        'Zweiter Fund.'
      ])
    )
  })

  it('prompts to pick an entity when none is selected', async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <Harness selected={null} />
      </QueryClientProvider>
    )
    expect(screen.getByText(/pick an entity/i)).toBeInTheDocument()
  })

  it('shows an empty state when the selected entity has no matched chunks', async () => {
    await renderTable([])
    expect(await screen.findByText(/no chunks were matched/i)).toBeInTheDocument()
  })

  it("asks for the entity's own findings and marks the search beside the entity", async () => {
    const { asked } = await renderTable(findings)
    expect(asked('/collections/ner/sources')[0]).toMatchObject({ entity_text: 'Berlin', entity_type: 'LOC' })

    await userEvent.type(screen.getByRole('searchbox', { name: 'Search findings' }), 'traveled')

    await waitFor(() => expect(screen.getAllByTestId('entity-finding-row')).toHaveLength(1))
    expect(screen.getByText('1 of 2 chunks', { exact: false })).toBeInTheDocument()
    const marks = [...document.querySelectorAll('mark')].map((mark) => mark.textContent)
    expect(marks).toEqual(expect.arrayContaining(['traveled', 'Berlin-Mitte']))
  })

  it('opens a long passage whose match the clamp would hide', async () => {
    await renderTable([{ chunk_id: 'long', filename: 'doc.pdf', chunk_text: `${'word '.repeat(80)}needle`, entities: [] }])
    expect(screen.getByRole('button', { name: 'Show more' })).toBeInTheDocument()

    await userEvent.type(screen.getByRole('searchbox', { name: 'Search findings' }), 'needle')

    expect(await screen.findByRole('button', { name: 'Show less' })).toBeInTheDocument()
  })

  it('offers no category order, which entity findings do not have', async () => {
    useAnalysisUiStore.setState({ findingsSort: 'category' })
    const { asked } = await renderTable(findings)
    expect(asked('/collections/ner/sources')[0].sort).toBe('source')
  })
})
