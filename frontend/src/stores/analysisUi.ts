import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { EntitySort, FindingsSort } from '@/api/types'
import { NO_FINDINGS_FILTER, type FindingsFilter } from '@/lib/findings'

export type AnalysisTab = 'ner' | 'hate' | 'summary' | 'topics'
export type NerView = 'table' | 'graph'

/** What the entity list is narrowed to. */
export interface EntityListFilter {
  q: string
  type: string
}

/** The filters of both tabs, and the collection they were set in. */
export interface AnalysisFilters {
  scope: string
  hate: FindingsFilter
  entity: FindingsFilter
  entities: EntityListFilter
}

const NO_FILTERS: AnalysisFilters = {
  scope: '',
  hate: NO_FINDINGS_FILTER,
  entity: NO_FINDINGS_FILTER,
  entities: { q: '', type: '' }
}

/**
 * Analysis screen position.
 *
 * `tab`, `nerView`, `grouped` and the two orders are global preferences: "I
 * work in the graph view" should follow the user across collections. The
 * entity selection is not — an entity key from another collection does not
 * resolve against the new aggregate — so it is stored with the collection it
 * belongs to and restored only on a match.
 *
 * The filters belong to a collection too, and last only until the page is
 * reloaded: what somebody searched for is not written to the browser's
 * storage, and a table never opens on a filter set days ago.
 */
export interface AnalysisUiState {
  tab: AnalysisTab
  nerView: NerView
  entity: { key: string; collection: string } | null
  grouped: boolean
  findingsSort: FindingsSort
  entitySort: EntitySort
  filters: AnalysisFilters
  setTab: (tab: AnalysisTab) => void
  setNerView: (nerView: NerView) => void
  setEntity: (key: string | null, collection: string | null) => void
  setGrouped: (grouped: boolean) => void
  setFindingsSort: (sort: FindingsSort) => void
  setEntitySort: (sort: EntitySort) => void
  setFilter: <Table extends 'hate' | 'entity' | 'entities'>(
    scope: string,
    table: Table,
    patch: Partial<AnalysisFilters[Table]>
  ) => void
}

export const useAnalysisUiStore = create<AnalysisUiState>()(
  persist(
    (set) => ({
      tab: 'ner',
      nerView: 'table',
      entity: null,
      grouped: true,
      findingsSort: 'source',
      entitySort: 'mentions',
      filters: NO_FILTERS,
      setTab: (tab) => set({ tab }),
      setNerView: (nerView) => set({ nerView }),
      setEntity: (key, collection) =>
        set({ entity: key && collection ? { key, collection } : null }),
      setGrouped: (grouped) => set({ grouped }),
      setFindingsSort: (findingsSort) => set({ findingsSort }),
      setEntitySort: (entitySort) => set({ entitySort }),
      setFilter: (scope, table, patch) =>
        set((s) => {
          const current = s.filters.scope === scope ? s.filters : { ...NO_FILTERS, scope }
          return { filters: { ...current, [table]: { ...current[table], ...patch } } }
        })
    }),
    {
      name: 'docint-analysis-ui',
      version: 1,
      partialize: ({ tab, nerView, entity, grouped, findingsSort, entitySort }) => ({
        tab,
        nerView,
        entity,
        grouped,
        findingsSort,
        entitySort
      })
    }
  )
)

/**
 * Selector returning the stored entity key only when it belongs to the active
 * collection; null otherwise. This is what preserves the reset-on-switch
 * invariant the route enforced with an effect.
 *
 * @param collection - The active collection, or null when none is selected.
 * @returns A selector yielding the matching key, or null.
 */
export const selectEntityKeyFor =
  (collection: string | null) =>
  (s: AnalysisUiState): string | null =>
    collection && s.entity?.collection === collection ? s.entity.key : null

/**
 * Selector returning the filters set in one collection, or none at all.
 *
 * @param scope - The active collection and its owner, as one string.
 * @returns A selector yielding that collection's filters.
 */
export const selectFiltersFor =
  (scope: string) =>
  (s: AnalysisUiState): AnalysisFilters =>
    s.filters.scope === scope ? s.filters : NO_FILTERS
