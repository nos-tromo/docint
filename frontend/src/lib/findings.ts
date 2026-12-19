import type { FindingsParams, Page } from '@/api/collections'
import type { FindingsFacets, FindingsSort } from '@/api/types'

/** First part of every findings-count query key, so a report change can refresh them all. */
export const FINDINGS_FACETS_KEY = 'findings-facets'

/** What a reader has narrowed a findings table to. An empty string is "no filter". */
export interface FindingsFilter {
  q: string
  /** A document facet's `key`. */
  document: string
  category: string
  hideInReport: boolean
}

export const NO_FINDINGS_FILTER: FindingsFilter = { q: '', document: '', category: '', hideInReport: false }

/** One set of findings — a collection's hate speech, an entity's passages — and how to read it. */
export interface FindingsSource<Row> {
  /** Identifies the set: its kind, the collection, and the entity where there is one. */
  key: readonly unknown[]
  fetchPage: (params: FindingsParams & { cursor: string | null; limit: number }) => Promise<Page<Row>>
  fetchFacets: (params: FindingsParams) => Promise<FindingsFacets>
}

/**
 * The request parameters of a filter.
 *
 * @param filter - What the reader narrowed the table to.
 * @param sort - The chosen order; left out of counts, which have none.
 * @param reportId - The active report, or null when none is open.
 * @returns Parameters for the list, its counts and its CSV export.
 */
export function findingsParams(
  filter: FindingsFilter,
  sort: FindingsSort | undefined,
  reportId: number | null
): FindingsParams {
  const hide = filter.hideInReport && reportId != null
  return {
    q: filter.q.trim() || undefined,
    document: filter.document || undefined,
    category: filter.category || undefined,
    sort,
    report_id: hide ? reportId : undefined,
    hide_in_report: hide || undefined
  }
}
