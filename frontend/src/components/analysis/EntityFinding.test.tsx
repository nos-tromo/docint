import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { render, screen, within, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { EntityFinding } from './EntityFinding'
import { useUiStore } from '@/stores/ui'
import { useTranslationsStore } from '@/stores/translations'
import { entityFindingSnapshot } from '@/lib/reportSnapshots'
import type { NerSourceRow } from '@/api/types'
import { clearAllPurposes, setPurpose } from '@infra/ui'
import { PURPOSE_SCOPE } from '@/api/client'
import { captureDownloads, fileResponse } from '@/test/downloads'

beforeEach(() => {
  useUiStore.setState({
    selectedCollection: 'test-collection',
    currentSessionId: null,
    previewModal: null
  })
})

afterEach(() => vi.restoreAllMocks())

describe('EntityFinding', () => {
  it('renders filetype and reader as one metadata line; drops score, chunk id and file hash', () => {
    const source: NerSourceRow = {
      chunk_id: 'chunk-42',
      filename: 'paper.pdf',
      page: 7,
      file_hash: 'abc1234567890def1234567890',
      filetype: 'application/pdf',
      source: 'core_pdf',
      score: 0.84,
      chunk_text: 'The quick brown fox.',
      reference_metadata: { author: 'Bob' },
      entities: [{ text: 'fox', type: 'ANIMAL', score: 0.91 }]
    }
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={source}
          highlightTerms={['fox']}
          selectedTypeLower="animal"
        />
      </QueryClientProvider>
    )
    // Source column.
    expect(screen.getByText('paper.pdf')).toBeInTheDocument()
    expect(screen.getByText('page 7')).toBeInTheDocument()
    // Metadata is a curated line.
    const pills = screen.getByTestId('metadata-line')
    // Retrieval scores are export-only — they carry no meaning for a reader
    // scanning findings, so the UI drops them.
    expect(within(pills).queryByText('Score')).not.toBeInTheDocument()
    expect(within(pills).queryByText('0.840')).not.toBeInTheDocument()
    expect(within(pills).getByText('application/pdf')).toBeInTheDocument()
    expect(within(pills).getByText('core_pdf')).toBeInTheDocument()
    expect(within(pills).getByText(/^Author$/)).toBeInTheDocument()
    expect(screen.queryByText(/^Chunk ID$/)).not.toBeInTheDocument()
    expect(screen.queryByText('chunk-42')).not.toBeInTheDocument()
    expect(screen.queryByText(/^File hash$/)).not.toBeInTheDocument()
    // Chunk text is rendered inline.
    expect(screen.getByText('The quick brown')).toBeInTheDocument()
  })

  it('collapses repeated mentions into one counted pill and excludes mismatched types', () => {
    const source: NerSourceRow = {
      chunk_id: 'c1',
      filename: 'a.pdf',
      page: 1,
      chunk_text: 'Berlin Berlin Berlin.',
      entities: [
        { text: 'Berlin', type: 'LOC', score: 0.77 },
        { text: 'berlin', type: 'loc', score: 0.81 },
        { text: 'Paris', type: 'LOC', score: 0.5 }
      ]
    }
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={source}
          highlightTerms={['Berlin']}
          selectedTypeLower="loc"
        />
      </QueryClientProvider>
    )
    const mentions = screen.getByLabelText(/matched mentions/i)
    // One pill per distinct surface+type, with the occurrence count instead of
    // a repeated row; the text highlights still mark every occurrence.
    expect(within(mentions).getAllByText('Berlin')).toHaveLength(1)
    expect(within(mentions).getByText(/×2/)).toBeInTheDocument()
    expect(within(mentions).queryByText('Paris')).not.toBeInTheDocument()
    // Per-mention confidence scores are gone from the UI.
    expect(within(mentions).queryByText(/0\.770/)).not.toBeInTheDocument()
    expect(within(mentions).queryByText(/0\.810/)).not.toBeInTheDocument()
  })

  it('omits the count for a mention that occurs once', () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{
            chunk_id: 'c1',
            filename: 'a.pdf',
            chunk_text: 'Berlin.',
            entities: [{ text: 'Berlin', type: 'LOC', score: 0.77 }]
          }}
          highlightTerms={['Berlin']}
          selectedTypeLower="loc"
        />
      </QueryClientProvider>
    )
    const mentions = screen.getByLabelText(/matched mentions/i)
    expect(within(mentions).getByText('Berlin')).toBeInTheDocument()
    expect(within(mentions).queryByText(/×\d/)).not.toBeInTheDocument()
  })

  it('drops a mention pill that only repeats the entity the table is headed with', () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const finding = (entities: NerSourceRow['entities']) => (
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{ chunk_id: 'c1', filename: 'a.pdf', chunk_text: 'Berlin.', entities }}
          highlightTerms={['Berlin', 'Berlin City']}
          selectedTypeLower="loc"
          selectedText="Berlin"
        />
      </QueryClientProvider>
    )
    const { rerender } = render(finding([{ text: 'berlin', type: 'LOC' }]))
    expect(screen.queryByLabelText(/matched mentions/i)).not.toBeInTheDocument()

    // Another spelling of it says something the heading does not.
    rerender(
      finding([
        { text: 'Berlin', type: 'LOC' },
        { text: 'Berlin City', type: 'LOC' }
      ])
    )
    const pills = within(screen.getByLabelText(/matched mentions/i)).getAllByRole('listitem')
    expect(pills.map((pill) => pill.textContent)).toEqual(['Berlin City· Place'])

    // So does how often it occurs.
    rerender(
      finding([
        { text: 'Berlin', type: 'LOC' },
        { text: 'Berlin', type: 'LOC' }
      ])
    )
    expect(within(screen.getByLabelText(/matched mentions/i)).getByText(/×2/)).toBeInTheDocument()
  })

  it("leaves the file's name and preview to the document heading it stands under", () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          grouped
          source={{ chunk_id: 'c1', filename: 'a.pdf', file_hash: 'abc123', page: 4, chunk_text: 'Berlin.', entities: [] }}
          highlightTerms={['Berlin']}
        />
      </QueryClientProvider>
    )
    const row = screen.getByTestId('entity-finding-row')
    expect(row).not.toHaveTextContent('a.pdf')
    expect(row).toHaveTextContent('page 4')
    expect(within(row).queryByRole('button', { name: /a\.pdf/ })).not.toBeInTheDocument()
  })

  it('opens the shared preview dialog only when collection and file_hash are present', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const { rerender } = render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{ chunk_id: 'c', filename: 'a.pdf', file_hash: 'hash', chunk_text: 't', entities: [] }}
          highlightTerms={[]}
        />
      </QueryClientProvider>
    )
    // The finding no longer navigates away to the raw file; it opens the same
    // in-page dialog the chat citations use.
    expect(screen.queryByText(/open original/i)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /preview/i }))
    expect(useUiStore.getState().previewModal).toEqual({
      collection: 'test-collection',
      file_hash: 'hash',
      filename: 'a.pdf'
    })

    rerender(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{ chunk_id: 'c', filename: 'a.pdf', chunk_text: 't', entities: [] }}
          highlightTerms={[]}
        />
      </QueryClientProvider>
    )
    expect(screen.queryByRole('button', { name: /preview/i })).not.toBeInTheDocument()
  })

  it('clamps long chunk text behind a Show more / Show less toggle', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{ chunk_id: 'c', filename: 'a.pdf', chunk_text: 'x'.repeat(300), entities: [] }}
          highlightTerms={[]}
        />
      </QueryClientProvider>
    )
    await userEvent.click(screen.getByRole('button', { name: /show more/i }))
    expect(screen.getByRole('button', { name: /show less/i })).toBeInTheDocument()
  })

  it('exposes the Add to report control when report context is provided', () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{ chunk_id: 'c', filename: 'a.pdf', chunk_text: 't', entities: [] }}
          highlightTerms={[]}
          entityLabel="fox [ANIMAL]"
          reportDedupeKeys={new Set()}
        />
      </QueryClientProvider>
    )
    expect(screen.getByRole('button', { name: /add to report/i })).toBeInTheDocument()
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
    const qc = new QueryClient({
      defaultOptions: { queries: { retry: false }, mutations: { retry: false } }
    })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{ chunk_id: 'c', filename: 'a.pdf', chunk_text: 'Original chunk text.', entities: [] }}
          highlightTerms={[]}
        />
      </QueryClientProvider>
    )
    // The icon lives in the actions cell, separate from the chunk-text cell,
    // yet both share the same useTranslatable state.
    await userEvent.click(screen.getByRole('button', { name: /^translate$/i }))
    await waitFor(() => expect(screen.getByText('übersetzt')).toBeInTheDocument())
    expect(screen.queryByText('Original chunk text.')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /show original/i })).toBeInTheDocument()
  })

  it('says a chunk already in the target language needs no translation, keeping it in view', async () => {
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
    const qc = new QueryClient({
      defaultOptions: { queries: { retry: false }, mutations: { retry: false } }
    })
    render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={{ chunk_id: 'c', filename: 'a.pdf', chunk_text: 'Already English text.', entities: [] }}
          highlightTerms={[]}
        />
      </QueryClientProvider>
    )
    await userEvent.click(screen.getByRole('button', { name: /^translate$/i }))
    await waitFor(() => expect(screen.getByText(/already in english/i)).toBeInTheDocument())
    expect(screen.getByText('Already English text.')).toBeInTheDocument()
    expect(screen.queryByText(/^translation$/i)).not.toBeInTheDocument()
  })

  it('includes the translation in the report snapshot after translating', () => {
    const snap = entityFindingSnapshot(
      { chunk_id: 'c1', chunk_text: 'orig' } as never,
      'ACME',
      { text: 'übersetzt', target_lang: 'de', model: 'm' }
    )
    expect(snap.snapshot.translation).toEqual({ text: 'übersetzt', target_lang: 'de', model: 'm' })
  })
})

it('breaks unbreakable metadata values instead of overflowing the column', () => {
  // Same regression class as HateSpeechTable: the value itself may break
  // anywhere, so it never holds its column open at its min-content width.
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const longValue = 'x'.repeat(160)
  render(
    <QueryClientProvider client={qc}>
      <EntityFinding
        source={
          {
            filename: 'f.csv',
            chunk_id: 'c1',
            chunk_text: 'text',
            reference_metadata: { type: longValue },
            entities: [],
          } as never
        }
        highlightTerms={[]}
        selectedTypeLower=""
      />
    </QueryClientProvider>
  )
  const pillValue = screen.getByText(longValue)
  expect(pillValue.className).toContain('wrap-anywhere')
})

describe('EntityFinding — evidence thumbnail', () => {
  let downloads: ReturnType<typeof captureDownloads>
  let fetchMock: ReturnType<typeof vi.fn<(input: unknown, init?: { headers?: Record<string, string> }) => Promise<Response>>>

  beforeEach(() => {
    downloads = captureDownloads()
    fetchMock = vi.fn(async () => fileResponse('jpeg-bytes', { type: 'image/jpeg' }))
    vi.stubGlobal('fetch', fetchMock)
  })
  afterEach(() => {
    clearAllPurposes()
    sessionStorage.clear()
    vi.unstubAllGlobals()
  })

  function renderFinding(source: NerSourceRow) {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    return render(
      <QueryClientProvider client={qc}>
        <EntityFinding
          source={source}
          highlightTerms={[]}
          selectedTypeLower=""
        />
      </QueryClientProvider>
    )
  }

  /** The thumbnail's `<img>`, once the fetched picture is showing. */
  async function shownImage(container: HTMLElement): Promise<HTMLImageElement> {
    await waitFor(() => expect(container.querySelector('img')?.getAttribute('src')).toMatch(/^blob:/))
    return container.querySelector('img')!
  }

  it('shows the source image when the finding came from a picture, fetched with the purpose', async () => {
    setPurpose(PURPOSE_SCOPE, { caseRef: 'case-0001' })
    const { container } = renderFinding({
      chunk_id: 'c1',
      filename: 'slide.png',
      file_hash: 'h1',
      image_id: 'h1',
      chunk_text: 'Printed words.'
    })

    // The picture is the control: it carries the accessible name, and the img
    // inside it is presentational so the two are not announced twice.
    expect(screen.getByRole('button', { name: /slide\.png/ })).toBeInTheDocument()
    // An <img src> could not state the purpose, so the picture is fetched.
    expect((await shownImage(container)).getAttribute('src')).toBe('blob:docint/1')
    const [target, init] = fetchMock.mock.calls[0]
    expect(String(target)).toBe('/sources/thumbnail?collection=test-collection&image_id=h1')
    expect(init?.headers?.['X-Audit-Purpose']).toBe('case_ref=case-0001')
    expect(await downloads.blobs[0].text()).toBe('jpeg-bytes')
  })

  it('shows a keyframe from its stored frame, not from the clip it was cut from', async () => {
    const { container } = renderFinding({
      chunk_id: 'c5',
      filename: 'talk.mp4',
      file_hash: 'clip-hash',
      image_id: 'frame-hash'
    })

    await shownImage(container)
    const target = String(fetchMock.mock.calls[0][0])
    expect(target).toContain('image_id=frame-hash')
    expect(target).not.toContain('clip-hash')
  })

  it('enlarges a keyframe from its stored frame, since its file is a clip', async () => {
    const { container } = renderFinding({
      chunk_id: 'c6',
      filename: 'talk.mp4',
      file_hash: 'clip-hash',
      image_id: 'frame-hash'
    })

    await userEvent.click(await shownImage(container))

    const modal = useUiStore.getState().previewModal
    expect(modal).toEqual({ filename: 'talk.mp4', collection: 'test-collection', image_id: 'frame-hash' })
  })

  it('shows nothing for a text finding, and fetches nothing', () => {
    const { container } = renderFinding({
      chunk_id: 'c2',
      filename: 'paper.pdf',
      file_hash: 'h2',
      chunk_text: 'Prose.'
    })

    expect(container.querySelector('img')).toBeNull()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('hides itself when the image cannot be loaded', async () => {
    const { container } = renderFinding({
      chunk_id: 'c3',
      filename: 'gone.png',
      file_hash: 'h3',
      image_id: 'h3'
    })

    ;(await shownImage(container)).dispatchEvent(new Event('error'))

    await waitFor(() => expect(container.querySelector('img')).toBeNull())
  })

  it('hides itself when the picture is refused', async () => {
    fetchMock.mockImplementation(async () => new Response('{}', { status: 404 }))
    const { container } = renderFinding({
      chunk_id: 'c7',
      filename: 'gone.png',
      file_hash: 'h7',
      image_id: 'h7'
    })

    await waitFor(() => expect(container.querySelector('img')).toBeNull())
    expect(screen.queryByRole('button', { name: /gone\.png/ })).not.toBeInTheDocument()
  })

  it('opens the full-size preview when the image is clicked', async () => {
    const { container } = renderFinding({
      chunk_id: 'c4',
      filename: 'slide.png',
      file_hash: 'h4',
      image_id: 'h4'
    })

    // Click the pixels, not the surrounding control: that is the target an
    // investigator aims at.
    await userEvent.click(await shownImage(container))

    expect(useUiStore.getState().previewModal).toMatchObject({ file_hash: 'h4', filename: 'slide.png' })
  })
})

describe('EntityFinding — image parts', () => {
  const imageRow: NerSourceRow = {
    chunk_id: 'img-1',
    filename: 'poster.png',
    chunk_text: 'ACME PRINTED SLOGAN\n\nA poster naming Acme in a town square.\n\nTags: poster, crowd',
    ocr_text: 'ACME PRINTED SLOGAN',
    image_description: 'A poster naming Acme in a town square.',
    image_tags: ['poster', 'crowd'],
    entities: [{ text: 'Acme', type: 'ORG' }]
  }

  function renderImageRow(source: NerSourceRow) {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
    return render(
      <QueryClientProvider client={qc}>
        <EntityFinding source={source} highlightTerms={['acme']} />
      </QueryClientProvider>
    )
  }

  beforeEach(() => useTranslationsStore.setState({ byText: {} }))
  afterEach(() => vi.unstubAllGlobals())

  it('labels the printed words, description and tags apart, marking mentions in each', () => {
    renderImageRow(imageRow)
    const row = screen.getByTestId('entity-finding-row')
    const printed = within(row).getByText('Text in the image').nextElementSibling as HTMLElement
    const described = within(row).getByText('Image description').nextElementSibling as HTMLElement
    const tagged = within(row).getByText('Tags').nextElementSibling as HTMLElement
    expect(printed).toHaveTextContent('ACME PRINTED SLOGAN')
    expect(described).toHaveTextContent('A poster naming Acme in a town square.')
    expect(tagged).toHaveTextContent('poster, crowd')
    expect(within(printed).getByText('ACME').tagName).toBe('MARK')
    expect(within(described).getByText('Acme').tagName).toBe('MARK')
    expect(within(row).queryByText(/Tags: poster/)).not.toBeInTheDocument()
  })

  it('translates only the printed words and keeps the description in view', async () => {
    const sent: string[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_u: string, init?: RequestInit) => {
        sent.push(String(JSON.parse(String(init?.body)).text))
        return {
          ok: true,
          status: 200,
          json: async () => ({ ok: true, translation: 'TRANSLATED SLOGAN', model: 'm', target_lang: 'en' })
        }
      })
    )
    renderImageRow(imageRow)

    await userEvent.click(screen.getByRole('button', { name: /^translate$/i }))

    await waitFor(() => expect(screen.getByText('TRANSLATED SLOGAN')).toBeInTheDocument())
    expect(sent).toEqual(['ACME PRINTED SLOGAN'])
    expect(screen.getByText('Text in the image · Translation')).toBeInTheDocument()
    expect(screen.queryByText('PRINTED SLOGAN', { exact: false })).not.toBeInTheDocument()
    expect(screen.getByText('Image description')).toBeInTheDocument()
  })

  it('offers no Translate control for an image with nothing printed in it', () => {
    renderImageRow({ ...imageRow, ocr_text: undefined })
    expect(screen.getByText('Image description')).toBeInTheDocument()
    expect(screen.queryByText('Text in the image')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^translate$/i })).not.toBeInTheDocument()
  })
})
