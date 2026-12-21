import { describe, it, expect, afterEach, beforeEach, vi } from 'vitest'
import { useState } from 'react'
import { act, render, screen, within, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { HateSpeechTable } from './HateSpeechTable'
import { hateSpeechSnapshot } from '@/lib/reportSnapshots'
import type { HateSpeechRow } from '@/api/types'
import { captureDownloads, fileResponse } from '@/test/downloads'
import { findingsServer } from '@/test/findings'
import { NO_FINDINGS_FILTER } from '@/lib/findings'
import { useAnalysisUiStore } from '@/stores/analysisUi'
import { useUiStore } from '@/stores/ui'
import { useReportStore } from '@/stores/report'
import { useTranslationsStore } from '@/stores/translations'

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

function Harness({ collection, reportDedupeKeys }: { collection: string; reportDedupeKeys?: Set<string> }) {
  const [filter, setFilter] = useState(NO_FINDINGS_FILTER)
  return (
    <HateSpeechTable
      collection={collection}
      reportDedupeKeys={reportDedupeKeys}
      filter={filter}
      onFilterChange={(patch) => setFilter((f) => ({ ...f, ...patch }))}
    />
  )
}

/**
 * Render the table over `rows`, held by a stubbed server, and wait for its
 * first answers. Other requests go to whatever `fetch` the test stubbed.
 */
async function renderTable(
  rows: HateSpeechRow[],
  { collection = 'alpha', ...props }: { collection?: string; reportDedupeKeys?: Set<string> } = {}
) {
  const server = findingsServer({ hate: rows, inReport: props.reportDedupeKeys }, globalThis.fetch as never)
  vi.stubGlobal('fetch', server.fetchMock)
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const view = render(
    <QueryClientProvider client={qc}>
      <Harness collection={collection} {...props} />
    </QueryClientProvider>
  )
  if (rows.length) await screen.findAllByTestId('hate-speech-row')
  return { ...view, ...server }
}

beforeEach(() => {
  localStorage.clear()
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, status: 200, json: async () => ({}) })))
  // One list of rows; the arrangement by document has tests of its own.
  useAnalysisUiStore.setState({ findingsSort: 'time_desc' })
  useTranslationsStore.setState({ byText: {}, sameLanguage: {} })
  useReportStore.setState({ activeReportId: null })
})

const rows: HateSpeechRow[] = [
  {
    chunk_id: 'h1',
    filename: 'rant.txt',
    page: 2,
    category: 'harassment',
    confidence: 'high',
    reason: 'Targets a protected group.',
    chunk_text: 'Body of the flagged passage.',
    reference_metadata: {
      author: 'Carol',
      network: 'docs',
      timestamp: '2026-02-14',
      posting_timestamp: '2025-09-17 15:15:30.000000'
    }
  }
]

describe('HateSpeechTable', () => {
  it('exports the flagged chunks as CSV through the purpose wrapper', async () => {
    const downloads = captureDownloads()
    const fetchFile = vi.fn(async (..._args: unknown[]) =>
      fileResponse('chunk_id\n', { type: 'text/csv', filename: 'alpha-hate-speech.csv' })
    )
    vi.stubGlobal('fetch', fetchFile)
    await renderTable(rows)

    await userEvent.click(screen.getByRole('button', { name: 'Export CSV' }))

    await waitFor(() => expect(downloads.saved()).toHaveLength(1))
    const exportCall = fetchFile.mock.calls.find(([u]) => String(u).includes('/export/'))
    expect(String(exportCall?.[0])).toBe('/collections/alpha/export/hate-speech.csv?sort=time_desc')
    expect(downloads.saved()[0].download).toBe('alpha-hate-speech.csv')
  })

  it('puts its caption and actions on one shared header row', async () => {
    await renderTable(rows)
    const exportCsv = screen.getByRole('button', { name: 'Export CSV' })
    expect(exportCsv.closest('.ml-auto')).not.toBeNull()
    const row = exportCsv.closest('.flex-wrap')!
    expect(row).toHaveTextContent(/1 finding/)
    // The count ends like the other tables' captions, without a stray full stop.
    expect(row.textContent).not.toMatch(/findings?\./)
  })

  it('offers the next page below the list, not inside its scroll area', async () => {
    await renderTable(Array.from({ length: 60 }, (_, i) => ({ ...rows[0], chunk_id: `h${i}` })))
    const more = screen.getByRole('button', { name: 'Load more' })
    expect(screen.getByTestId('hate-speech-scroll')).not.toContainElement(more)
    expect(more.parentElement).toHaveClass('border-t')
  })

  it('keeps a status line under its header for the section-wide controls', async () => {
    await renderTable(rows)
    const line = screen.getByTestId('section-status')
    const header = screen.getByRole('button', { name: 'Export CSV' }).closest('.flex-wrap')!
    expect(header.compareDocumentPosition(line) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(header).not.toContainElement(line)
  })

  it('renders one row per finding with category, source and chunk text inline', async () => {
    await renderTable([rows[0], { ...rows[0], chunk_id: 'other', filename: 'other.txt' }])
    const [row] = screen.getAllByTestId('hate-speech-row')
    expect(within(row).getByText(/harassment/i)).toBeInTheDocument()
    expect(within(row).getByText('rant.txt')).toBeInTheDocument()
    // Chunk text is shown inline — no expansion required.
    expect(within(row).getByText(/Body of the flagged passage/)).toBeInTheDocument()
  })

  it("names a finding's source by its file, not by the path it was read from", async () => {
    await renderTable([{ ...rows[0], source_ref: '/srv/example/sources/alpha/rant.txt' }, { ...rows[0], chunk_id: 'other', filename: 'other.txt' }])
    const [row] = screen.getAllByTestId('hate-speech-row')
    expect(within(row).getByText('rant.txt')).toBeInTheDocument()
    expect(row).not.toHaveTextContent('/srv/example')
  })

  it('falls back to the source reference of a finding without a file name', async () => {
    await renderTable([{ ...rows[0], filename: undefined, source_ref: 'post-17' }, { ...rows[0], chunk_id: 'other', filename: 'other.txt' }])
    expect(within(screen.getAllByTestId('hate-speech-row')[0]).getByText('post-17')).toBeInTheDocument()
  })

  it('sets the reason apart and lists the metadata; drops confidence and chunk id', async () => {
    await renderTable(rows)
    expect(screen.getByText('Reason').parentElement).toHaveTextContent('ReasonTargets a protected group.')
    // Its slant tells it from the passage; the name is left to a screen reader.
    expect(screen.getByText('Reason')).toHaveClass('sr-only')
    expect(screen.getByText('Targets a protected group.').closest('.italic')).not.toBeNull()
    // The reason is not metadata.
    expect(screen.getByTestId('metadata-line')).not.toHaveTextContent('Targets a protected group.')
    // Timestamps read as dates, at the clock time that was stored.
    expect(screen.getByText('Feb 14, 2026')).toBeInTheDocument()
    expect(screen.getByText(/^Sep 17, 2025, 3:15:30\sPM$/)).toBeInTheDocument()
    // Confidence and chunk id are display-dropped (still in CSV/report).
    expect(screen.queryByText('high')).not.toBeInTheDocument()
    expect(screen.queryByText('h1')).not.toBeInTheDocument()
  })

  it('shows the empty state when nothing was flagged', async () => {
    await renderTable([])
    expect(await screen.findByText(/no hate speech was found/i)).toBeInTheDocument()
  })

  it('reveals a Translate toggle in the actions cell that swaps the chunk text in place', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({ ok: true, translation: 'übersetzt', model: 'm', target_lang: 'de' })
      }))
    )
    await renderTable(rows)
    const row = screen.getByTestId('hate-speech-row')
    await userEvent.click(within(row).getByRole('button', { name: /^translate$/i }))
    await waitFor(() => expect(within(row).getByText('übersetzt')).toBeInTheDocument())
    expect(within(row).queryByText(/Body of the flagged passage/)).not.toBeInTheDocument()
    expect(within(row).getByRole('button', { name: /show original/i })).toBeInTheDocument()
  })

  it('says a finding already in the target language needs no translation, keeping it in view', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          translation: null,
          model: 'm',
          target_lang: 'en',
          error: null,
          same_language: true
        })
      }))
    )
    await renderTable(rows)
    const row = screen.getByTestId('hate-speech-row')
    await userEvent.click(within(row).getByRole('button', { name: /^translate$/i }))
    await waitFor(() => expect(within(row).getByText(/already in english/i)).toBeInTheDocument())
    expect(within(row).getByText(/Body of the flagged passage/)).toBeInTheDocument()
    expect(within(row).queryByText(/^translation$/i)).not.toBeInTheDocument()
  })

  it('includes the translation in the hate-speech snapshot', async () => {
    const snap = hateSpeechSnapshot(
      { chunk_id: 'c1', chunk_text: 'orig' } as never,
      { text: 'übersetzt', target_lang: 'de', model: 'm' }
    )
    expect(snap.snapshot.translation).toEqual({ text: 'übersetzt', target_lang: 'de', model: 'm' })
  })

  it('Add all sends the stored translation for a translated row and none for the rest', async () => {
    // The batch snapshots rows walked from the server, never rendered, so the
    // translation comes from the store under the row's own trimmed key — the
    // padded chunk_text would miss under an untrimmed one.
    useUiStore.setState({ selectedCollection: 'alpha' })
    useTranslationsStore.setState({
      byText: { 'Erste markierte Zeile.': { text: 'First flagged line.', target_lang: 'en', model: 'm' } }
    })
    const batchRows: HateSpeechRow[] = [
      {
        chunk_id: 'h20',
        filename: 'a.txt',
        category: 'harassment',
        confidence: 'high',
        chunk_text: '  Erste markierte Zeile.  '
      },
      {
        chunk_id: 'h21',
        filename: 'b.txt',
        category: 'harassment',
        confidence: 'low',
        chunk_text: 'Zweite Zeile ohne Übersetzung.'
      }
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
      text: 'First flagged line.',
      target_lang: 'en',
      model: 'm'
    })
    expect(items[1].snapshot).not.toHaveProperty('translation')
  })

  it('Translate all walks the section and fills the store for rows never rendered', async () => {
    // Wired to the section's page walk, not the rows on screen, so a flagged
    // chunk below the fold is translated too.
    const walked: HateSpeechRow[] = [
      { chunk_id: 'h30', filename: 'a.txt', category: 'harassment', confidence: 'high', chunk_text: '  Erste Zeile.  ' },
      { chunk_id: 'h31', filename: 'b.txt', category: 'harassment', confidence: 'low', chunk_text: 'Zweite Zeile.' }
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
      expect(Object.keys(useTranslationsStore.getState().byText).sort()).toEqual(['Erste Zeile.', 'Zweite Zeile.'])
    )
  })
})

it('breaks unbreakable metadata values instead of overflowing the column', async () => {
  // Regression (former `dl` layout): grid items default to min-content
  // minimums, and overflow-wrap:break-word does NOT reduce min-content — a
  // long unbroken value in a plain `1fr` value track widened the metadata
  // cell across the text. The value may therefore break anywhere.
  const longValue = 'x'.repeat(160)
  await renderTable([
    {
      chunk_id: 'c1',
      category: 'other',
      reason: 'why',
      confidence: 'high',
      chunk_text: 'text',
      reference_metadata: { type: longValue }
    }
  ])
  const pillValue = screen.getByText(longValue)
  expect(pillValue.className).toContain('wrap-anywhere')
})

const renderRow = (row: HateSpeechRow) => renderTable([row], { collection: 'test-collection' })

describe('HateSpeechTable document preview', () => {
  it('opens the shared preview dialog for the flagged chunk source', async () => {
    useUiStore.setState({ selectedCollection: 'test-collection', previewModal: null })
    await renderRow({
      chunk_id: 'c1',
      filename: 'a.pdf',
      file_hash: 'hash',
      chunk_text: 'flagged text',
      category: 'insult'
    })

    await userEvent.click(screen.getByRole('button', { name: /preview/i }))

    expect(useUiStore.getState().previewModal).toEqual({
      collection: 'test-collection',
      file_hash: 'hash',
      filename: 'a.pdf'
    })
  })

  it('omits the preview action for a finding with no stored file', async () => {
    useUiStore.setState({ selectedCollection: 'test-collection', previewModal: null })
    await renderRow({ chunk_id: 'c1', filename: 'a.pdf', chunk_text: 'flagged text', category: 'insult' })

    expect(screen.queryByRole('button', { name: /preview/i })).not.toBeInTheDocument()
  })
})

describe('HateSpeechTable — evidence thumbnail', () => {
  let fetchMock: ReturnType<typeof vi.fn<(input: unknown) => Promise<Response>>>
  beforeEach(() => {
    // Every row here shows a picture, fetched through the purpose wrapper.
    captureDownloads()
    fetchMock = vi.fn(async () => fileResponse('jpeg-bytes', { type: 'image/jpeg' }))
    vi.stubGlobal('fetch', fetchMock)
  })

  it('shows the source image when the flagged chunk came from a picture, fetched rather than linked', async () => {
    useUiStore.setState({ selectedCollection: 'alpha', previewModal: null })
    await renderTable([
      {
        chunk_id: 'h9',
        filename: 'poster.png',
        file_hash: 'ph',
        image_id: 'ph',
        category: 'harassment',
        confidence: 'high',
        chunk_text: 'Printed slur.'
      }
    ])

    expect(screen.getByRole('button', { name: /poster\.png/ })).toBeInTheDocument()
    await waitFor(() =>
      expect(document.querySelector('[data-testid="hate-speech-row"] img')?.getAttribute('src')).toMatch(/^blob:/)
    )
    const thumbnail = fetchMock.mock.calls.find(([u]) => String(u).includes('/sources/thumbnail'))
    expect(String(thumbnail?.[0])).toContain('image_id=ph')
  })

  it('enlarges the picture when the pixels are clicked', async () => {
    useUiStore.setState({ selectedCollection: 'alpha', previewModal: null })
    await renderTable([
      {
        chunk_id: 'h11',
        filename: 'poster.png',
        file_hash: 'ph',
        image_id: 'ph',
        category: 'harassment',
        confidence: 'high',
        chunk_text: 'Printed slur.'
      }
    ])

    await userEvent.click(document.querySelector('[data-testid="hate-speech-row"] img')!)

    expect(useUiStore.getState().previewModal).toMatchObject({ file_hash: 'ph', filename: 'poster.png' })
  })

  it('shows nothing for a text row', async () => {
    useUiStore.setState({ selectedCollection: 'alpha', previewModal: null })
    await renderTable([
      {
        chunk_id: 'h10',
        filename: 'rant.txt',
        file_hash: 'th',
        category: 'harassment',
        confidence: 'high',
        chunk_text: 'Body.'
      }
    ])

    expect(document.querySelector('[data-testid="hate-speech-row"] img')).toBeNull()
  })
})

describe('HateSpeechTable basis', () => {
  it('marks a finding judged from an image, and not one judged from text', async () => {
    const { unmount } = await renderRow({ ...rows[0], basis: 'image' })
    expect(screen.getByText('From an image')).toBeInTheDocument()
    unmount()

    await renderRow({ ...rows[0], basis: 'text' })
    expect(screen.queryByText('From an image')).not.toBeInTheDocument()
  })
})

describe('HateSpeechTable — image parts', () => {
  const imageRows: HateSpeechRow[] = [
    {
      chunk_id: 'h40',
      filename: 'poster.png',
      category: 'religion',
      confidence: 'high',
      basis: 'image',
      chunk_text: 'Image description: A poster in a town square.\n\nTags: poster\n\nText in the image: PRINTED SLOGAN',
      ocr_text: 'PRINTED SLOGAN',
      image_description: 'A poster in a town square.',
      image_tags: ['poster']
    },
    {
      chunk_id: 'h41',
      filename: 'flag.png',
      category: 'extremism',
      confidence: 'high',
      basis: 'image',
      chunk_text: 'Image description: A flag on a wall.',
      image_description: 'A flag on a wall.'
    }
  ]

  it('labels the printed words, description and tags apart', async () => {
    await renderTable([imageRows[0]])
    const row = screen.getByTestId('hate-speech-row')
    expect(within(row).getByText('Text in the image').nextElementSibling).toHaveTextContent('PRINTED SLOGAN')
    expect(within(row).getByText('Image description').nextElementSibling).toHaveTextContent(
      'A poster in a town square.'
    )
    expect(within(row).getByText('Tags').nextElementSibling).toHaveTextContent('poster')
    expect(within(row).queryByText(/Image description: A poster/)).not.toBeInTheDocument()
  })

  it('Translate all sends an image only its printed words, and skips one with none', async () => {
    const sent: string[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string, init?: RequestInit) => {
        const url = String(u)
        if (url.includes('/translate')) {
          const text = String(JSON.parse(String(init?.body)).text)
          sent.push(text)
          return {
            ok: true,
            status: 200,
            json: async () => ({ ok: true, translation: `en:${text}`, model: 'm', target_lang: 'en' })
          }
        }
        return { ok: true, status: 200, json: async () => ({}) }
      })
    )

    await renderTable(imageRows)
    await userEvent.click(screen.getByRole('button', { name: /translate all findings/i }))

    await waitFor(() => expect(Object.keys(useTranslationsStore.getState().byText)).toEqual(['PRINTED SLOGAN']))
    expect(sent).toEqual(['PRINTED SLOGAN'])
  })

  it('Add all freezes the parts and the translation of the printed words', async () => {
    useUiStore.setState({ selectedCollection: 'alpha' })
    useTranslationsStore.setState({
      byText: { 'PRINTED SLOGAN': { text: 'TRANSLATED SLOGAN', target_lang: 'en', model: 'm' } }
    })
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

    await renderTable(imageRows, { reportDedupeKeys: new Set() })
    await userEvent.click(screen.getByRole('button', { name: /add all findings to report/i }))

    await waitFor(() => expect(captured).toHaveLength(1))
    const [poster, flag] = (captured[0].items as { snapshot: Record<string, unknown> }[]).map((i) => i.snapshot)
    expect(poster).toMatchObject({
      ocr_text: 'PRINTED SLOGAN',
      image_description: 'A poster in a town square.',
      image_tags: ['poster'],
      translation: { text: 'TRANSLATED SLOGAN', target_lang: 'en', model: 'm' }
    })
    expect(flag).toMatchObject({ image_description: 'A flag on a wall.' })
    expect(flag).not.toHaveProperty('translation')
  })
})

describe('HateSpeechTable — triage', () => {
  const many: HateSpeechRow[] = [
    { chunk_id: 't1', filename: 'a.txt', file_hash: 'ha', category: 'religion', chunk_text: 'The harbour speech.' },
    { chunk_id: 't2', filename: 'a.txt', file_hash: 'ha', category: 'religion', chunk_text: 'A second passage.' },
    { chunk_id: 't3', filename: 'b.txt', file_hash: 'hb', category: 'gender', chunk_text: 'At the harbour again.' }
  ]
  const shownTexts = () => screen.queryAllByTestId('hate-speech-row').map((row) => row.textContent)

  it('counts the findings per category and narrows to the chosen one', async () => {
    await renderTable(many)
    const chips = screen.getByRole('group', { name: 'Category' })
    expect(within(chips).getAllByRole('button').map((b) => b.textContent)).toEqual([
      'All 3',
      'Religion 2',
      'Gender 1'
    ])

    await userEvent.click(within(chips).getByRole('button', { name: /gender/i }))

    await waitFor(() => expect(shownTexts()).toHaveLength(1))
    expect(shownTexts()[0]).toContain('At the harbour again.')
    expect(screen.getByText('1 of 3 findings')).toBeInTheDocument()
    // The other categories keep their counts, so there is somewhere to go next.
    expect(within(chips).getByRole('button', { name: /religion/i })).toHaveTextContent('2')

    // Choosing the lit chip again goes back to all.
    await userEvent.click(within(chips).getByRole('button', { name: /gender/i }))
    await waitFor(() => expect(shownTexts()).toHaveLength(3))
  })

  it('searches as you type and marks what it found', async () => {
    const { asked } = await renderTable(many)

    await userEvent.type(screen.getByRole('searchbox', { name: 'Search findings' }), 'harbour')

    await waitFor(() => expect(shownTexts()).toHaveLength(2))
    const [row] = screen.getAllByTestId('hate-speech-row')
    expect(within(row).getByText('harbour').tagName).toBe('MARK')
    // One search for the pause, not one per keystroke.
    expect(asked('/collections/hate-speech').map(({ q }) => q)).toEqual([undefined, 'harbour'])
  })

  it('offers the way back when nothing matches', async () => {
    await renderTable(many)
    await userEvent.type(screen.getByRole('searchbox', { name: 'Search findings' }), 'nowhere')
    const note = await screen.findByText('No findings match these filters.')

    await userEvent.click(within(note).getByRole('button', { name: 'Reset filters' }))

    await waitFor(() => expect(shownTexts()).toHaveLength(3))
    expect(screen.getByRole('searchbox', { name: 'Search findings' })).toHaveValue('')
  })

  it('translates, adds and exports exactly what the filter shows, and says so', async () => {
    const added: string[][] = []
    const fetchOther = vi.fn(async (u: string, init?: RequestInit) => {
      const url = String(u)
      if (url.includes('/export/')) return fileResponse('chunk_id\n', { type: 'text/csv' })
      if (url.endsWith('/reports') && init?.method === 'POST') {
        return { ok: true, status: 200, json: async () => ({ id: 1, title: 'Untitled report', items: [] }) }
      }
      if (url.includes('/items/batch')) {
        const { items } = JSON.parse(String(init?.body)) as { items: { dedupe_key: string }[] }
        added.push(items.map((item) => item.dedupe_key))
        return { ok: true, status: 200, json: async () => ({ added: 2, skipped: 0, updated: 0, item_count: 2 }) }
      }
      return { ok: true, status: 200, json: async () => ({}) }
    })
    vi.stubGlobal('fetch', fetchOther)
    useUiStore.setState({ selectedCollection: 'alpha' })
    captureDownloads()
    await renderTable(many)
    expect(screen.getByRole('button', { name: 'Add all findings to report' })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /^religion/i }))

    expect(await screen.findByRole('button', { name: 'Translate 2 filtered findings' })).toBeEnabled()
    await userEvent.click(screen.getByRole('button', { name: 'Add 2 filtered findings to report' }))
    await waitFor(() => expect(added).toEqual([['hate:t1', 'hate:t2']]))
    await userEvent.click(screen.getByRole('button', { name: 'Export 2 filtered findings as CSV' }))
    await waitFor(() => {
      const url = fetchOther.mock.calls.map(([u]) => String(u)).find((u) => u.includes('/export/'))
      expect(url).toContain('category=religion')
    })
  })

  it('takes a finding off the list as it joins the report, while added ones are hidden', async () => {
    useUiStore.setState({ selectedCollection: 'alpha' })
    useReportStore.setState({ activeReportId: 5 })
    const held = new Set<string>(['hate:t2'])
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string) => ({
        ok: true,
        status: 200,
        json: async () => (String(u).includes('/reports/5') ? { id: 5, items: [] } : {})
      }))
    )
    await renderTable(many, { reportDedupeKeys: held })

    await userEvent.click(await screen.findByRole('button', { name: 'Hide already added' }))

    await waitFor(() => expect(shownTexts()).toHaveLength(2))
    expect(shownTexts().join()).not.toContain('A second passage.')
    expect(screen.getByText('2 of 3 findings · 1 in report')).toBeInTheDocument()
  })

  it('names the report switch for what the next click does, with no pressed look', async () => {
    useUiStore.setState({ selectedCollection: 'alpha' })
    useReportStore.setState({ activeReportId: 5 })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string) => ({
        ok: true,
        status: 200,
        json: async () => (String(u).includes('/reports/5') ? { id: 5, items: [] } : {})
      }))
    )
    await renderTable(many, { reportDedupeKeys: new Set(['hate:t2']) })

    const hide = await screen.findByRole('button', { name: 'Hide already added' })
    expect(hide).not.toHaveAttribute('aria-pressed')
    await userEvent.click(hide)
    await waitFor(() => expect(shownTexts()).toHaveLength(2))
    expect(screen.queryByRole('button', { name: 'Hide already added' })).not.toBeInTheDocument()

    const show = screen.getByRole('button', { name: 'Show already added' })
    expect(show).not.toHaveAttribute('aria-pressed')
    await userEvent.click(show)
    await waitFor(() => expect(shownTexts()).toHaveLength(3))
  })

  it('offers no hiding without a report to hide by', async () => {
    await renderTable(many)
    expect(screen.queryByRole('button', { name: 'Hide already added' })).not.toBeInTheDocument()
  })

  it('says so when the findings cannot be read, and reads them again on request', async () => {
    let broken = true
    const server = findingsServer({ hate: many })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: unknown, init?: RequestInit) =>
        broken ? { ok: false, status: 500, json: async () => ({}), text: async () => '' } : server.fetchMock(u, init)
      )
    )
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <Harness collection="alpha" />
      </QueryClientProvider>
    )
    const alert = await screen.findByRole('alert')

    broken = false
    await userEvent.click(within(alert).getByRole('button', { name: 'Try again' }))

    expect(await screen.findAllByTestId('hate-speech-row')).toHaveLength(3)
  })
})

describe('HateSpeechTable — one document', () => {
  const single: HateSpeechRow[] = ['o1', 'o2'].map((id) => ({
    chunk_id: id,
    filename: 'only.txt',
    file_hash: 'ho',
    category: 'religion',
    chunk_text: `Passage ${id}.`
  }))

  it('names the only document in the header instead of heading the list with it', async () => {
    useAnalysisUiStore.setState({ findingsSort: 'source' })
    useUiStore.setState({ selectedCollection: 'alpha', previewModal: null })
    await renderTable(single)

    expect(screen.queryByTestId('finding-group')).not.toBeInTheDocument()
    expect(screen.getAllByText(/only\.txt/)).toHaveLength(1)
    expect(screen.getAllByTestId('hate-speech-row')[0]).not.toHaveTextContent('only.txt')
    expect(screen.getByRole('combobox', { name: 'Arrangement' })).toHaveTextContent('As in the document')

    await userEvent.click(screen.getByRole('button', { name: /preview/i }))
    expect(useUiStore.getState().previewModal).toMatchObject({ file_hash: 'ho' })
  })
})

describe('HateSpeechTable — what the report holds', () => {
  it('marks the whole finding, not only its button', async () => {
    await renderTable(
      ['r1', 'r2'].map((id) => ({ chunk_id: id, filename: 'a.txt', category: 'religion', chunk_text: id })),
      { reportDedupeKeys: new Set(['hate:r1']) }
    )
    const [held, open] = screen.getAllByTestId('hate-speech-row')
    expect(held).toHaveAttribute('data-in-report')
    expect(held).toHaveAccessibleName(/in report/i)
    expect(open).not.toHaveAttribute('data-in-report')
    expect(open).not.toHaveAccessibleName(/in report/i)
  })
})

describe('HateSpeechTable — by keyboard', () => {
  const docs: HateSpeechRow[] = [
    ...Array.from({ length: 51 }, (_, i) => ({
      chunk_id: `k${i}`,
      filename: 'first.txt',
      file_hash: 'h1',
      category: 'religion',
      chunk_text: i === 0 ? 'word '.repeat(80) : `Passage ${i}.`
    })),
    { chunk_id: 'z', filename: 'second.txt', file_hash: 'h2', category: 'gender', chunk_text: 'Last passage.' }
  ]
  const focused = () => document.activeElement as HTMLElement
  const list = () => screen.getByRole('region', { name: 'Findings' })

  beforeEach(() => useAnalysisUiStore.setState({ findingsSort: 'source' }))

  it('walks headings and findings, and unfolds long text', async () => {
    await renderTable(docs)
    act(() => list().focus())

    await userEvent.keyboard('{ArrowDown}')
    expect(focused()).toHaveTextContent('first.txt')
    await userEvent.keyboard('j')
    const [first, second] = screen.getAllByTestId('hate-speech-row')
    expect(focused()).toBe(first)

    await userEvent.keyboard('{ArrowRight}')
    expect(within(first).getByRole('button', { name: 'Show less' })).toBeInTheDocument()
    // Already open: the key that unfolds never folds.
    await userEvent.keyboard('{ArrowRight}')
    expect(within(first).getByRole('button', { name: 'Show less' })).toBeInTheDocument()
    await userEvent.keyboard('{ArrowLeft}')
    expect(within(first).getByRole('button', { name: 'Show more' })).toBeInTheDocument()

    await userEvent.keyboard('{ArrowDown}')
    expect(focused()).toBe(second)
    await userEvent.keyboard('k')
    expect(focused()).toBe(first)
  })

  it('reads on past the loaded findings before it leaves the document', async () => {
    await renderTable(docs)
    const loaded = screen.getAllByTestId('hate-speech-row')
    act(() => loaded[49].focus())

    await userEvent.keyboard('{ArrowDown}')
    await waitFor(() => expect(focused()).toHaveTextContent('Passage 50.'))

    await userEvent.keyboard('{ArrowDown}')
    expect(focused()).toHaveTextContent('second.txt')
    await userEvent.keyboard('{Enter}')
    expect(await screen.findByText('Last passage.')).toBeInTheDocument()
    await userEvent.keyboard('{ArrowDown}')
    expect(focused()).toHaveTextContent('Last passage.')
  })

  it('decides a finding with Enter through the button the row has', async () => {
    await renderTable(docs, { reportDedupeKeys: new Set() })
    const [first] = screen.getAllByTestId('hate-speech-row')
    const pressed = vi.fn((event: Event) => event.stopPropagation())
    within(first).getByRole('button', { name: /add to report/i }).addEventListener('click', pressed)
    act(() => first.focus())

    await userEvent.keyboard('{Enter}')
    await userEvent.keyboard(' ')
    expect(pressed).toHaveBeenCalledTimes(2)
  })

  it('leaves the search field its own keys', async () => {
    await renderTable(docs)
    const search = screen.getByRole('searchbox', { name: 'Search findings' })
    await userEvent.type(search, 'jk')
    expect(search).toHaveValue('jk')
    expect(focused()).toBe(search)
  })
})

describe('HateSpeechTable — grouped by document', () => {
  const spread: HateSpeechRow[] = [
    ...Array.from({ length: 60 }, (_, i) => ({
      chunk_id: `g${i}`,
      filename: 'long.txt',
      file_hash: 'hl',
      category: 'religion',
      chunk_text: `Long passage ${i}.`
    })),
    { chunk_id: 'x1', filename: 'short.txt', file_hash: 'hs', category: 'gender', chunk_text: 'Short passage.' }
  ]

  beforeEach(() => useAnalysisUiStore.setState({ findingsSort: 'source' }))

  it('lists every document with its count, the first one open', async () => {
    const { asked } = await renderTable(spread)
    const [long, short] = screen.getAllByTestId('finding-group')
    expect(long).toHaveTextContent('60 findings')
    expect(short).toHaveTextContent('1 finding')
    expect(within(long).getAllByTestId('hate-speech-row')).toHaveLength(50)
    expect(within(short).queryByTestId('hate-speech-row')).not.toBeInTheDocument()
    // A closed document costs nothing until it is opened.
    expect(asked('/collections/hate-speech').map(({ document }) => document)).toEqual(['hl'])
  })

  it('opens a document on request and pages within it', async () => {
    await renderTable(spread)
    const [long, short] = screen.getAllByTestId('finding-group')

    await userEvent.click(within(long).getByRole('button', { name: 'Load more' }))
    await waitFor(() => expect(within(long).getAllByTestId('hate-speech-row')).toHaveLength(60))

    const toggle = within(short).getByRole('button', { name: 'Show findings in short.txt' })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    await userEvent.click(toggle)
    expect(await within(short).findByText('Short passage.')).toBeInTheDocument()

    await userEvent.click(within(short).getByRole('button', { name: 'Hide findings in short.txt' }))
    expect(within(short).queryByText('Short passage.')).not.toBeInTheDocument()
  })

  it('shows how much of each document the report has', async () => {
    useUiStore.setState({ selectedCollection: 'alpha' })
    useReportStore.setState({ activeReportId: 5 })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string) => ({
        ok: true,
        status: 200,
        json: async () => (String(u).includes('/reports/5') ? { id: 5, items: [] } : {})
      }))
    )
    await renderTable(spread, { reportDedupeKeys: new Set(['hate:g0', 'hate:g1']) })

    await waitFor(() =>
      expect(screen.getAllByTestId('finding-group')[0]).toHaveTextContent('60 findings · 2 in report')
    )
  })

  it('is one of the orders, not a switch beside them', async () => {
    await renderTable(spread)
    expect(screen.queryByRole('button', { name: /group/i })).not.toBeInTheDocument()
    const arrangement = screen.getByRole('combobox', { name: 'Arrangement' })
    expect(arrangement).toHaveTextContent('By document')

    await userEvent.click(arrangement)
    await userEvent.click(screen.getByRole('option', { name: 'Newest first' }))

    await waitFor(() => expect(screen.queryByTestId('finding-group')).not.toBeInTheDocument())
    expect(useAnalysisUiStore.getState().findingsSort).toBe('time_desc')

    await userEvent.click(arrangement)
    await userEvent.click(screen.getByRole('option', { name: 'By document' }))

    expect(await screen.findAllByTestId('finding-group')).toHaveLength(2)
  })

  it('names the document once, in its heading', async () => {
    await renderTable(spread)
    const [long] = screen.getAllByTestId('finding-group')
    const [row] = within(long).getAllByTestId('hate-speech-row')

    expect(within(long).getAllByText('long.txt')).toHaveLength(1)
    expect(row).not.toHaveTextContent('long.txt')

    await userEvent.click(screen.getByRole('combobox', { name: 'Arrangement' }))
    await userEvent.click(screen.getByRole('option', { name: 'Newest first' }))

    await waitFor(() => expect(screen.getAllByTestId('hate-speech-row')[0]).toHaveTextContent('long.txt'))
  })

  it('offers the document filter only where there is more than one document', async () => {
    const { unmount } = await renderTable(spread)
    expect(screen.getByRole('combobox', { name: 'Document' })).toBeInTheDocument()
    unmount()

    await renderTable(spread.filter((row) => row.file_hash === 'hl'))
    expect(screen.queryByRole('combobox', { name: 'Document' })).not.toBeInTheDocument()
  })

  it('keeps the document filter while a search narrows the table to one document', async () => {
    await renderTable(spread)

    await userEvent.type(screen.getByRole('searchbox', { name: 'Search findings' }), 'Short')

    await waitFor(() => expect(screen.getAllByTestId('finding-group')).toHaveLength(1))
    expect(screen.getByRole('combobox', { name: 'Document' })).toBeInTheDocument()
  })
})
