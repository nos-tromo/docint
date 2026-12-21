import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { act, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { useEntity, useEntityList, useNerStats, useRememberEntity } from './useNer'
import { useUiStore } from '@/stores/ui'
import { ENTITY_MERGE_MODE } from '@/api/types'

afterEach(() => vi.restoreAllMocks())

beforeEach(() => {
  useUiStore.setState({ selectedCollection: null, selectedOwner: null })
})

function mockFetch(body: unknown) {
  const fn = vi.fn().mockResolvedValue({
    ok: true,
    status: 200,
    json: async () => body,
    text: async () => JSON.stringify(body)
  })
  vi.stubGlobal('fetch', fn)
  return fn
}

function stableWrapper() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } })
  return ({ children }: { children: ReactNode }) => <QueryClientProvider client={qc}>{children}</QueryClientProvider>
}

describe('analysis hooks thread the selected collection into requests', () => {
  it('useNerStats sends the store collection as a query param', async () => {
    const fetchMock = mockFetch({})
    useUiStore.setState({ selectedCollection: 'docs' })

    renderHook(() => useNerStats({ top_k: 10, include_relations: false }), { wrapper: stableWrapper() })

    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([u]) =>
        String(u).includes('/collections/ner/stats')
      )
      expect(call).toBeDefined()
      expect(String(call![0])).toContain('collection=docs')
    })
  })

  it('does not fire NER requests until a collection is selected', async () => {
    const fetchMock = mockFetch({})

    renderHook(() => useNerStats({ top_k: 10 }), { wrapper: stableWrapper() })

    // The hook is gated on `enabled: !!collection`; with none selected it
    // must not hit the network at all.
    await new Promise((r) => setTimeout(r, 20))
    expect(
      fetchMock.mock.calls.some(([u]) => String(u).includes('/collections/ner/stats'))
    ).toBe(false)
  })

  it('useNerStats sends the pinned entity_merge_mode on the real request', async () => {
    const fetchMock = mockFetch({})
    useUiStore.setState({ selectedCollection: 'docs' })

    renderHook(
      () =>
        useNerStats({ top_k: 10, include_relations: false, entity_merge_mode: ENTITY_MERGE_MODE }),
      { wrapper: stableWrapper() }
    )

    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([u]) =>
        String(u).includes('/collections/ner/stats')
      )
      expect(call).toBeDefined()
      expect(String(call![0])).toContain(`entity_merge_mode=${ENTITY_MERGE_MODE}`)
    })
  })

  it('useEntityList asks for the narrowed, ordered list of the active collection', async () => {
    const fetchMock = mockFetch({ results: [], next_cursor: null, total: 0, types: [] })
    useUiStore.setState({ selectedCollection: 'docs' })

    renderHook(() => useEntityList({ q: 'acme', type: 'ORG', sort: 'name' }), { wrapper: stableWrapper() })

    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    const url = new URL(String(fetchMock.mock.calls[0][0]), 'http://localhost')
    expect(url.pathname).toBe('/collections/ner/search')
    expect(Object.fromEntries(url.searchParams)).toEqual({
      q: 'acme',
      entity_type: 'ORG',
      sort: 'name',
      limit: '100',
      entity_merge_mode: ENTITY_MERGE_MODE,
      collection: 'docs'
    })
  })

  it("drops one owner's entities when only the owner changes", async () => {
    // An admin moving between two owners' collections that share a name: the
    // first owner's rows must not stay on screen, not even while the second's load.
    let release = () => {}
    const held = new Promise<void>((resolve) => (release = resolve))
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string) => {
        const owner = new URL(String(u), 'http://localhost').searchParams.get('owner')
        if (owner === 'bob') await held
        const body = { results: [{ text: `${owner}-entity`, type: 'ORG', mentions: 1 }], next_cursor: null, total: 1, types: [] }
        return { ok: true, status: 200, json: async () => body }
      })
    )
    useUiStore.setState({ selectedCollection: 'docs', selectedOwner: 'alice' })
    const { result } = renderHook(() => useEntityList({ q: '', type: '', sort: 'mentions' }), { wrapper: stableWrapper() })
    const names = () => result.current.data?.pages.flatMap((p) => p.results.map((r) => r.text))
    await waitFor(() => expect(names()).toEqual(['alice-entity']))

    act(() => useUiStore.getState().setSelectedCollection('docs', 'bob'))
    expect(names()).toBeUndefined()

    release()
    await waitFor(() => expect(names()).toEqual(['bob-entity']))
  })

  it('useEntity resolves a key, and asks nothing for one chosen from the list', async () => {
    const acme = { text: 'Acme', type: 'ORG', mentions: 9 }
    const fetchMock = mockFetch({ results: [acme] })
    useUiStore.setState({ selectedCollection: 'docs' })

    const { result, rerender } = renderHook(
      ({ key }) => ({ entity: useEntity(key), remember: useRememberEntity() }),
      { wrapper: stableWrapper(), initialProps: { key: 'acme::ORG' } }
    )
    await waitFor(() => expect(result.current.entity.data).toEqual(acme))
    expect(String(fetchMock.mock.calls[0][0])).toContain('entity_key=acme%3A%3AORG')

    act(() => result.current.remember('Beta::ORG', { text: 'Beta', type: 'ORG', mentions: 2 }))
    rerender({ key: 'Beta::ORG' })

    expect(result.current.entity.data?.text).toBe('Beta')
  })
})
