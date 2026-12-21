import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { AddToReportButton } from './AddToReportButton'
import { reportKey } from '@/hooks/useReports'
import { useReportStore } from '@/stores/report'
import { useUiStore } from '@/stores/ui'
import type { Report, ReportItemInput } from '@/api/types'

const item: ReportItemInput = {
  artifact_type: 'entity_finding',
  dedupe_key: 'entity:c1',
  snapshot: { chunk_id: 'c1' }
}

function renderButton(inReport: boolean, qc: QueryClient) {
  return render(
    <QueryClientProvider client={qc}>
      <AddToReportButton item={item} inReport={inReport} />
    </QueryClientProvider>
  )
}

beforeEach(() => {
  localStorage.clear()
  useReportStore.setState({ activeReportId: null })
  useUiStore.setState({ selectedCollection: 'docs' })
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('AddToReportButton', () => {
  it('waits out of sight in a row, unframed in or out of the report, until a request fails', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
    const quiet = (inReport: boolean) => (
      <QueryClientProvider client={qc}>
        <AddToReportButton item={item} inReport={inReport} quiet />
      </QueryClientProvider>
    )
    const { rerender } = render(quiet(true))
    expect(screen.getByRole('button', { name: 'In report' })).toHaveClass('opacity-0', 'group-hover:opacity-100')
    expect(screen.getByRole('button', { name: 'In report' })).not.toHaveClass('border')

    rerender(quiet(false))
    const add = screen.getByRole('button', { name: 'Add to report' })
    expect(add).toHaveClass('opacity-0', 'group-focus-within:opacity-100')

    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ ok: false, status: 500, json: async () => ({}), text: async () => '' }))
    )
    await userEvent.click(add)
    expect(await screen.findByRole('button', { name: 'Retry' })).not.toHaveClass('opacity-0')
  })

  it('adds through the active collection, the only one its report answers in', async () => {
    const adds: Array<{ url: string; body: Record<string, unknown> }> = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string, init?: RequestInit) => {
        const url = String(u)
        if (url.endsWith('/reports') && init?.method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ id: 1, title: 'Untitled report', items: [] }) }
        }
        if (init?.method === 'POST') adds.push({ url, body: JSON.parse(String(init.body)) })
        return { ok: true, status: 200, json: async () => ({ id: 9, dedupe_key: 'entity:c1' }) }
      })
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    renderButton(false, qc)
    await userEvent.click(screen.getByRole('button', { name: /add to report/i }))

    await waitFor(() => expect(adds).toHaveLength(1))
    expect(adds[0].url).toContain('/reports/1/items?collection=docs')
    expect(adds[0].body).toEqual(item)
  })

  it('auto-creates a report then adds the item when none is active', async () => {
    const calls: Array<{ url: string; method: string }> = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string, init?: RequestInit) => {
        const url = String(u)
        calls.push({ url, method: init?.method ?? 'GET' })
        if (url.endsWith('/reports') && init?.method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ id: 1, title: 'Untitled report', items: [] }) }
        }
        return { ok: true, status: 200, json: async () => ({ id: 9, dedupe_key: 'entity:c1' }) }
      })
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    renderButton(false, qc)
    await userEvent.click(screen.getByRole('button', { name: /add to report/i }))

    await waitFor(() => {
      expect(calls.some((c) => c.url.endsWith('/reports') && c.method === 'POST')).toBe(true)
      expect(calls.some((c) => c.url.includes('/reports/1/items') && c.method === 'POST')).toBe(true)
    })
    expect(useReportStore.getState().activeReportId).toBe(1)
  })

  it('removes the item when it is already in the report', async () => {
    useReportStore.setState({ activeReportId: 1 })
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const report: Report = {
      id: 1,
      title: 'R',
      collection_name: 'docs',
      operator: null,
      reference_number: null,
      show_toc: true,
      show_collection_overview: false,
      session_id: null,
      created_at: null,
      updated_at: null,
      item_count: 1,
      items: [
        {
          id: 9,
          artifact_type: 'entity_finding',
          dedupe_key: 'entity:c1',
          position: 0,
          note: null,
          snapshot: {},
          created_at: null
        }
      ],
      collection_overview: null
    }
    qc.setQueryData(reportKey(1), report)

    const calls: Array<{ url: string; method: string }> = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string, init?: RequestInit) => {
        calls.push({ url: String(u), method: init?.method ?? 'GET' })
        return { ok: true, status: 200, json: async () => ({ ok: true }) }
      })
    )

    renderButton(true, qc)
    expect(screen.getByRole('button', { name: /in report/i })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /in report/i }))

    await waitFor(() => {
      expect(calls.some((c) => c.url.includes('/reports/1/items/9') && c.method === 'DELETE')).toBe(true)
    })
  })

  it('stops quietly when the owner changes while its report is being created', async () => {
    // The add would be sent for the newly selected owner, into a report it
    // does not own; the item belongs to neither that owner nor its report.
    useUiStore.setState({ selectedCollection: 'docs', selectedOwner: 'alice' })
    const posts: string[] = []
    let finishCreate!: () => void
    const created = new Promise<void>((resolve) => {
      finishCreate = resolve
    })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string, init?: RequestInit) => {
        const url = String(u)
        if (init?.method === 'POST') posts.push(url)
        if (init?.method === 'POST' && url.split('?')[0].endsWith('/reports')) {
          await created
          return { ok: true, status: 200, json: async () => ({ id: 1, title: 'Untitled report', items: [] }) }
        }
        return { ok: true, status: 200, json: async () => ({ id: 9, dedupe_key: 'entity:c1' }) }
      })
    )

    renderButton(false, new QueryClient({ defaultOptions: { queries: { retry: false } } }))
    await userEvent.click(screen.getByRole('button', { name: /add to report/i }))
    await waitFor(() => expect(posts).toHaveLength(1))
    act(() => useUiStore.getState().setSelectedCollection('docs', 'bob'))
    await act(async () => finishCreate())

    await waitFor(() => expect(screen.getByRole('button', { name: /add to report/i })).toBeEnabled())
    expect(posts).toHaveLength(1)
    expect(useReportStore.getState().activeReportId).toBeNull()
    useUiStore.setState({ selectedOwner: null })
  })
})
