import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { EntitySort, NerEntityRow } from '@/api/types'
import { findingsServer } from '@/test/findings'
import { useUiStore } from '@/stores/ui'
import { EntityList } from './EntityList'

const entities: NerEntityRow[] = [
  { text: 'Acme', type: 'ORG', mentions: 9, source_count: 3 },
  { text: 'Rivertown', type: 'LOC', mentions: 4, source_count: 1 },
  { text: 'Beta Works', type: 'ORG', mentions: 2, source_count: 2 }
]

function Harness({
  initialKey = null,
  onSelect,
  reportCounts = new Map()
}: {
  initialKey?: string | null
  onSelect: (key: string) => void
  reportCounts?: Map<string, number>
}) {
  const [key, setKey] = useState<string | null>(initialKey)
  const [filter, setFilter] = useState({ q: '', type: '' })
  const [sort, setSort] = useState<EntitySort>('mentions')
  return (
    <EntityList
      selectedKey={key}
      onSelect={(chosen) => {
        setKey(chosen)
        onSelect(chosen)
      }}
      filter={filter}
      onFilterChange={(patch) => setFilter((f) => ({ ...f, ...patch }))}
      sort={sort}
      onSortChange={setSort}
      reportCounts={reportCounts}
    />
  )
}

async function renderList(
  listed: NerEntityRow[] = entities,
  props: { initialKey?: string; reportCounts?: Map<string, number> } = {}
) {
  const server = findingsServer({ entities: listed })
  vi.stubGlobal('fetch', server.fetchMock)
  const onSelect = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <Harness onSelect={onSelect} {...props} />
    </QueryClientProvider>
  )
  if (listed.length) await screen.findByRole('listbox', { name: 'Entities' })
  return { onSelect, asked: () => server.asked('/collections/ner/search') }
}

const names = () => screen.queryAllByRole('option').map((option) => option.querySelector('[title]')?.textContent)

/** More entities than one page of 100 holds. */
const many: NerEntityRow[] = Array.from({ length: 130 }, (_, i) => ({ text: `Entity ${i}`, type: 'ORG', mentions: 200 - i }))

/** Scroll the list, which measures as 100 rows of 50px in a window of 500px. */
function scrollTo(top: number) {
  const list = screen.getByTestId('entity-list-scroll')
  Object.defineProperties(list, {
    scrollHeight: { configurable: true, value: 5000 },
    clientHeight: { configurable: true, value: 500 },
    scrollTop: { configurable: true, value: top }
  })
  fireEvent.scroll(list)
}

beforeEach(() => useUiStore.setState({ selectedCollection: 'alpha', selectedOwner: null }))

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('EntityList', () => {
  it('lists each entity with its type, mentions, documents and what the report has of it', async () => {
    await renderList(entities, { reportCounts: new Map([['Acme [ORG]', 2]]) })
    const [acme, rivertown] = screen.getAllByRole('option')
    expect(acme).toHaveTextContent('Acme9Organization · 3 documents · 2 in report')
    expect(rivertown).toHaveTextContent('Rivertown4Place · 1 document')
    expect(rivertown).not.toHaveTextContent('in report')
    expect(screen.getByText('3 entities')).toBeInTheDocument()
  })

  it('chooses the first entity on arrival, and leaves an existing choice alone', async () => {
    const { onSelect } = await renderList()
    await waitFor(() => expect(onSelect).toHaveBeenCalledWith('Acme::ORG'))
    expect(screen.getByRole('option', { selected: true })).toHaveTextContent('Acme')
  })

  it('keeps a choice made elsewhere', async () => {
    const { onSelect } = await renderList(entities, { initialKey: 'Rivertown::LOC' })
    expect(screen.getByRole('option', { selected: true })).toHaveTextContent('Rivertown')
    expect(onSelect).not.toHaveBeenCalled()
  })

  it('searches on the server without moving the selection', async () => {
    const { onSelect, asked } = await renderList(entities, { initialKey: 'Acme::ORG' })

    await userEvent.type(screen.getByRole('searchbox', { name: 'Search entities' }), 'river')

    await waitFor(() => expect(names()).toEqual(['Rivertown']))
    expect(asked().at(-1)).toMatchObject({ q: 'river', sort: 'mentions' })
    expect(onSelect).not.toHaveBeenCalled()
  })

  it('filters by type, with how many entities each has', async () => {
    await renderList(entities, { initialKey: 'Acme::ORG' })
    const category = screen.getByRole('combobox', { name: 'Entity category' })
    // Its own line says how long the list is.
    expect(category).toHaveTextContent('All categories (3)')

    await userEvent.click(category)
    const choices = within(screen.getByRole('listbox', { name: 'Entity category' })).getAllByRole('option')
    expect(choices.map((o) => o.textContent)).toEqual(['All categories (3)', 'Organization (2)', 'Place (1)'])
    await userEvent.click(choices[1])

    await waitFor(() => expect(names()).toEqual(['Acme', 'Beta Works']))
    expect(category).toHaveTextContent('Organization (2)')
  })

  it('keeps the chosen type in its menu when a search leaves it nothing', async () => {
    await renderList(entities, { initialKey: 'Acme::ORG' })
    const category = screen.getByRole('combobox', { name: 'Entity category' })
    await userEvent.click(category)
    await userEvent.click(screen.getByRole('option', { name: 'Place (1)' }))

    await userEvent.type(screen.getByRole('searchbox', { name: 'Search entities' }), 'acme')

    await waitFor(() => expect(category).toHaveTextContent('Place (0)'))
    expect(screen.getByText('No entity matches.')).toBeInTheDocument()
  })

  it('asks for another order', async () => {
    const { asked } = await renderList(entities, { initialKey: 'Acme::ORG' })
    await userEvent.click(screen.getByRole('combobox', { name: 'Sort by' }))
    await userEvent.click(screen.getByRole('option', { name: 'By name' }))
    await waitFor(() => expect(asked().at(-1)?.sort).toBe('name'))
  })

  it('reads the next page as its end is scrolled near, with no control to press', async () => {
    const { asked } = await renderList(many, { initialKey: 'Entity 0::ORG' })
    expect(names()).toHaveLength(100)
    expect(screen.getAllByRole('option')[0]).toHaveAttribute('aria-setsize', '130')
    expect(screen.queryByRole('button', { name: 'Load more' })).not.toBeInTheDocument()

    scrollTo(1000)
    expect(asked()).toHaveLength(1)

    scrollTo(4200)
    await waitFor(() => expect(names()).toHaveLength(130))
    expect(asked()).toHaveLength(2)
  })

  it('waits to be asked again when the next page cannot be read', async () => {
    const server = findingsServer({ entities: many })
    let broken = false
    const fetchMock = vi.fn(async (u: unknown, init?: RequestInit) =>
      broken ? { ok: false, status: 500, json: async () => ({}), text: async () => '' } : server.fetchMock(u, init)
    )
    vi.stubGlobal('fetch', fetchMock)
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Harness initialKey="Entity 0::ORG" onSelect={vi.fn()} />
      </QueryClientProvider>
    )
    await screen.findByRole('listbox', { name: 'Entities' })

    broken = true
    scrollTo(4200)
    const alert = await screen.findByRole('alert')
    const failed = fetchMock.mock.calls.length
    scrollTo(4200)
    expect(fetchMock.mock.calls).toHaveLength(failed)
    expect(names()).toHaveLength(100)

    broken = false
    await userEvent.click(within(alert).getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(names()).toHaveLength(130))
  })

  it('moves with the arrow keys and chooses once they rest', async () => {
    const { onSelect } = await renderList(entities, { initialKey: 'Acme::ORG' })
    const list = screen.getByRole('listbox', { name: 'Entities' })
    act(() => list.focus())

    await userEvent.keyboard('{ArrowDown}{ArrowDown}')

    const reached = screen.getByRole('option', { selected: true })
    expect(reached).toHaveTextContent('Beta Works')
    expect(list).toHaveAttribute('aria-activedescendant', reached.id)
    // Rivertown was only stepped past, so its findings are never asked for.
    await waitFor(() => expect(onSelect).toHaveBeenCalled())
    expect(onSelect.mock.calls).toEqual([['Beta Works::ORG']])

    await userEvent.keyboard('{Home}{Enter}')
    expect(onSelect).toHaveBeenLastCalledWith('Acme::ORG')
  })

  it('tells a search without a match from a collection without entities', async () => {
    await renderList()
    await userEvent.type(screen.getByRole('searchbox', { name: 'Search entities' }), 'zzz')
    const note = await screen.findByText('No entity matches.')
    await userEvent.click(within(note).getByRole('button', { name: 'Reset filters' }))
    await waitFor(() => expect(names()).toHaveLength(3))
  })

  it('says when the collection has no entities', async () => {
    await renderList([])
    expect(await screen.findByText('No entities found in this collection.')).toBeInTheDocument()
    expect(screen.queryByRole('searchbox')).not.toBeInTheDocument()
  })
})
