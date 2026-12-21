import { useCallback } from 'react'
import { useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { findEntity, getEntityListPage, getIeStats, getNerGraph, getNerStats } from '@/api/collections'
import { useActiveCollection, type CollectionScope } from '@/hooks/useActiveCollection'
import { sameKeyPart } from '@/hooks/useFindings'
import { ENTITY_MERGE_MODE, type EntitySort, type NerEntityRow } from '@/api/types'

export function useNerStats(params: Parameters<typeof getNerStats>[0]) {
  const scope = useActiveCollection()
  const { collection } = scope
  return useQuery({
    queryKey: ['ner-stats', scope, params],
    queryFn: () => getNerStats({ ...params, collection: collection ?? undefined }),
    enabled: !!collection
  })
}

/**
 * Derived entity graph (nodes + edges) for the active collection. Gated on
 * `enabled` so it only fetches while the graph view is mounted — the force
 * layout and Qdrant scroll are wasted work in the table view.
 */
export function useNerGraph(params: { topKNodes: number; enabled?: boolean }) {
  const scope = useActiveCollection()
  const { collection } = scope
  const topKNodes = params.topKNodes
  return useQuery({
    queryKey: ['ner-graph', scope, ENTITY_MERGE_MODE, topKNodes],
    queryFn: () =>
      getNerGraph({
        top_k_nodes: topKNodes,
        entity_merge_mode: ENTITY_MERGE_MODE,
        collection: collection ?? undefined
      }),
    enabled: !!collection && (params.enabled ?? true)
  })
}

/** Entities one page of the entity list holds. */
const ENTITY_PAGE_SIZE = 100

/** The collection's entities, narrowed and ordered by the server, page by page. */
export function useEntityList(params: { q: string; type: string; sort: EntitySort }) {
  const scope = useActiveCollection()
  const { collection } = scope
  const { q, type, sort } = params
  return useInfiniteQuery({
    queryKey: ['ner-entities', scope, ENTITY_MERGE_MODE, { q, type, sort }],
    queryFn: ({ pageParam }) =>
      getEntityListPage({
        q: q || undefined,
        entity_type: type || undefined,
        sort,
        cursor: pageParam,
        limit: ENTITY_PAGE_SIZE,
        entity_merge_mode: ENTITY_MERGE_MODE,
        collection: collection ?? undefined
      }),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
    enabled: !!collection,
    placeholderData: (previous, previousQuery) =>
      sameKeyPart(previousQuery?.queryKey[1], scope) ? previous : undefined
  })
}

const entityKeyOf = (scope: CollectionScope, key: string | null) =>
  ['ner-entity', scope, ENTITY_MERGE_MODE, key] as const

/**
 * The entity a selection key names, under whatever spelling it was built from.
 *
 * A key from a chat pill or the graph carries a mention's own surface, and may
 * name an entity no loaded list page holds, so the server resolves it.
 */
export function useEntity(key: string | null) {
  const scope = useActiveCollection()
  const { collection } = scope
  return useQuery({
    queryKey: entityKeyOf(scope, key),
    queryFn: () =>
      findEntity({
        entity_key: key as string,
        entity_merge_mode: ENTITY_MERGE_MODE,
        collection: collection ?? undefined
      }),
    enabled: !!collection && !!key
  })
}

/** Hand {@link useEntity} a row already in hand, so choosing it from the list asks nothing. */
export function useRememberEntity(): (key: string, row: NerEntityRow) => void {
  const qc = useQueryClient()
  const scope = useActiveCollection()
  return useCallback((key, row) => void qc.setQueryData(entityKeyOf(scope, key), row), [qc, scope])
}

export function useIeStats() {
  const scope = useActiveCollection()
  const { collection } = scope
  return useQuery({
    queryKey: ['ie-stats', scope],
    queryFn: () => getIeStats(collection!),
    enabled: !!collection
  })
}
