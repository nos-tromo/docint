import { hashKey, useInfiniteQuery, useQuery } from '@tanstack/react-query'
import type { FindingsParams } from '@/api/collections'
import { FINDINGS_FACETS_KEY, type FindingsSource } from '@/lib/findings'

/** Findings one page of a table, or of one document's section, holds. */
const FINDINGS_PAGE_SIZE = 50

/**
 * Whether two query-key parts are the same, as React Query compares them.
 *
 * Lets a query keep its last answer on screen while a filter changes, without
 * ever showing one collection's or entity's answer under another's name.
 */
export function sameKeyPart(a: unknown, b: unknown): boolean {
  return a !== undefined && hashKey([a]) === hashKey([b])
}

/** The findings a filter shows, page by page. */
export function useFindingPages<Row>(source: FindingsSource<Row>, params: FindingsParams, enabled = true) {
  return useInfiniteQuery({
    queryKey: ['findings', source.key, params],
    queryFn: ({ pageParam }) => source.fetchPage({ ...params, cursor: pageParam, limit: FINDINGS_PAGE_SIZE }),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
    enabled,
    placeholderData: (previous, previousQuery) =>
      sameKeyPart(previousQuery?.queryKey[1], source.key) ? previous : undefined
  })
}

/** How many findings a filter shows, by category and by document. */
export function useFindingFacets<Row>(source: FindingsSource<Row>, params: FindingsParams) {
  return useQuery({
    queryKey: [FINDINGS_FACETS_KEY, source.key, params],
    queryFn: () => source.fetchFacets(params),
    placeholderData: (previous, previousQuery) =>
      sameKeyPart(previousQuery?.queryKey[1], source.key) ? previous : undefined
  })
}
