import { apiDelete, apiGet, apiPost } from './client'
import type {
  RetentionNotice,
  DocumentRecord,
  DocumentsSummary,
  EntityListPage,
  EntityMergeMode,
  EntitySort,
  FindingsFacets,
  FindingsSort,
  HateSpeechRow,
  NerEntityRow,
  NerGraph,
  NerSourceRow,
  NerStats
} from './types'

export interface Page<T> {
  items: T[]
  next_cursor: string | null
  /** Rows across every page, where the route counts them. */
  total?: number
}

export interface OwnerCollections {
  owner: string
  collections: string[]
}

/** Normalized /collections/list view. The backend returns a bare string[]
 *  for non-admins (even with all=true) and {mine, others} for admins — the
 *  array/object branch doubles as admin detection (one round trip). */
export interface CollectionsView {
  mine: string[]
  others: OwnerCollections[]
  isAdmin: boolean
}

export const listCollections = async (): Promise<CollectionsView> => {
  const resp = await apiGet<string[] | { mine: string[]; others: OwnerCollections[] }>(
    '/collections/list',
    { all: true }
  )
  return Array.isArray(resp) ? { mine: resp, others: [], isAdmin: false } : { ...resp, isAdmin: true }
}

/** What falls due within the notice period. `all` is honoured for admins only, as on /collections/list. */
export const getRetentionNotice = () => apiGet<RetentionNotice>('/collections/retention', { all: true })

export const selectCollection = (name: string, owner?: string | null) =>
  apiPost<{ ok: boolean; name: string }>('/collections/select', { name }, owner)

export const deleteCollection = (name: string) =>
  apiDelete<{ ok: boolean }>(`/collections/${encodeURIComponent(name)}`)

// All analysis reads below are collection-scoped. WS2's stateless backend
// owner-gates and scopes each request on the `collection` query param (the
// caller's logical name); there is no server-side active collection. Callers
// pass `useUiStore.selectedCollection` so concurrent users stay isolated.

export const listDocuments = (collection?: string) =>
  apiGet<{ documents: DocumentRecord[] }>(
    '/collections/documents',
    collection ? { collection } : undefined
  )

export const getDocumentsPage = (params: {
  cursor?: string | null
  limit?: number
  collection?: string
}) =>
  apiGet<Page<DocumentRecord>>('/collections/documents', {
    cursor: params.cursor ?? undefined,
    limit: params.limit ?? 50,
    collection: params.collection
  })

export const getDocumentsCount = (collection?: string) =>
  apiGet<{ count: number }>(
    '/collections/documents/count',
    collection ? { collection } : undefined
  )

// Collection-wide aggregates (document/node totals + file-type / entity-type
// breakdown) for the Inspector KPI strip. Computed server-side over the whole
// collection so the counts don't undercount with the paginated document table.
export const getDocumentsSummary = (collection?: string) =>
  apiGet<DocumentsSummary>(
    '/collections/documents/summary',
    collection ? { collection } : undefined
  )

export const getNerStats = (params: {
  top_k?: number
  min_mentions?: number
  entity_type?: string
  include_relations?: boolean
  entity_merge_mode?: EntityMergeMode
  collection?: string
}) => apiGet<NerStats>('/collections/ner/stats', params)

/** What narrows and orders a findings list, its counts and its CSV export alike. */
export interface FindingsParams {
  q?: string
  /** One document, by its facet's `key`. */
  document?: string
  /** Hate speech only. */
  category?: string
  sort?: FindingsSort
  report_id?: number
  hide_in_report?: boolean
}

/** Which entity's findings are asked for. */
export interface EntityFindingsParams {
  entity_text?: string
  entity_type?: string
  entity_merge_mode?: EntityMergeMode
}

/** One page of the entities `q` and `entity_type` narrow the collection to. */
export const getEntityListPage = (params: {
  q?: string
  entity_type?: string
  sort: EntitySort
  cursor?: string | null
  limit?: number
  entity_merge_mode?: EntityMergeMode
  collection?: string
}) => apiGet<EntityListPage>('/collections/ner/search', { ...params, cursor: params.cursor ?? undefined })

/** The entity a `text::type` key names under any of its spellings, or null. */
export const findEntity = async (params: {
  entity_key: string
  entity_merge_mode?: EntityMergeMode
  collection?: string
}): Promise<NerEntityRow | null> =>
  (await apiGet<{ results: NerEntityRow[] }>('/collections/ner/search', params)).results[0] ?? null

export const getNerSourceFacets = (params: EntityFindingsParams & FindingsParams & { collection?: string }) =>
  apiGet<FindingsFacets>('/collections/ner/sources/facets', { ...params })

export const getNerSourcesPage = (params: FindingsParams & {
  cursor?: string | null
  limit?: number
  entity_key?: string
  entity_text?: string
  entity_type?: string
  entity_merge_mode?: EntityMergeMode
  collection?: string
}) =>
  apiGet<Page<NerSourceRow>>('/collections/ner/sources', {
    ...params,
    cursor: params.cursor ?? undefined,
    limit: params.limit ?? 50
  })

export const getNerGraph = (params: {
  top_k_nodes?: number
  min_edge_weight?: number
  entity_merge_mode?: EntityMergeMode
  collection?: string
}) =>
  apiGet<NerGraph>('/collections/ner/graph', {
    top_k_nodes: params.top_k_nodes,
    min_edge_weight: params.min_edge_weight,
    entity_merge_mode: params.entity_merge_mode,
    collection: params.collection
  })

export const warmCollectionNer = (collection?: string) =>
  apiPost<{ ok: boolean }>(
    '/collections/ner/warm' +
      (collection ? `?collection=${encodeURIComponent(collection)}` : '')
  )

export const getHateSpeech = (collection?: string) =>
  apiGet<{ results: HateSpeechRow[] }>(
    '/collections/hate-speech',
    collection ? { collection } : undefined
  )

export const getHateSpeechFacets = (params: FindingsParams & { collection?: string }) =>
  apiGet<FindingsFacets>('/collections/hate-speech/facets', { ...params })

export const getHateSpeechPage = (params: FindingsParams & {
  cursor?: string | null
  limit?: number
  min_confidence?: string
  collection?: string
}) =>
  apiGet<Page<HateSpeechRow>>('/collections/hate-speech', {
    ...params,
    cursor: params.cursor ?? undefined,
    limit: params.limit ?? 50
  })

export const getIeStats = (collection: string) =>
  apiGet<unknown>(`/collections/${encodeURIComponent(collection)}/ie-stats`)

export type CsvExportKind = 'documents' | 'entities' | 'ner-sources' | 'hate-speech'

export interface CsvExportParams extends FindingsParams {
  entity_key?: string
  entity_text?: string
  entity_type?: string
  entity_merge_mode?: EntityMergeMode
  min_confidence?: string
  top_k?: number
  min_mentions?: number
}

/**
 * The API path of one of the streaming CSV export endpoints, for
 * `downloadFile` — which adds the sub-path base, the admin owner context and
 * the stated purpose, none of which a plain link could send all of.
 */
export function csvExportPath(
  collection: string,
  kind: CsvExportKind,
  params: CsvExportParams = {}
): string {
  const qs = Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
    .join('&')
  const suffix = qs ? `?${qs}` : ''
  return `/collections/${encodeURIComponent(collection)}/export/${kind}.csv${suffix}`
}
