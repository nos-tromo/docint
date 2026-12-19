import { useEffect, type ReactNode, type RefObject } from 'react'
import { hashKey } from '@tanstack/react-query'
import type { FindingsParams } from '@/api/collections'
import { useFindingPages } from '@/hooks/useFindings'
import type { FindingsSource } from '@/lib/findings'

/** Draws one finding; `index` counts from 1 within its list. */
export type RenderFinding<Row> = (row: Row, index: number) => ReactNode

/** What every finding row has in common. */
export interface FindingRow {
  chunk_id?: string
}

/** What a row's key in a report starts with: the same passage can be there under both kinds. */
export type DedupePrefix = 'entity:' | 'hate:'

export interface FindingListProps<Row extends FindingRow> {
  source: FindingsSource<Row>
  params: FindingsParams
  dedupePrefix: DedupePrefix
  /** What the active report holds; rows in it disappear while `params` hides them. */
  reportKeys?: Set<string>
  renderRow: RenderFinding<Row>
}

/**
 * The loaded rows of one list, minus those added to the report since.
 *
 * Adding a finding while added ones are hidden takes it off the list at once,
 * without fetching the loaded pages again and losing the reader's place. A
 * list emptied that way goes on to its next page by itself.
 */
export function useVisibleFindings<Row extends FindingRow>({
  source,
  params,
  dedupePrefix,
  reportKeys
}: Omit<FindingListProps<Row>, 'renderRow'>) {
  const pages = useFindingPages(source, params)
  const loaded = (pages.data?.pages ?? []).flatMap((page) => page.items)
  const rows =
    params.hide_in_report && reportKeys ? loaded.filter((row) => !reportKeys.has(`${dedupePrefix}${row.chunk_id ?? ''}`)) : loaded
  const { hasNextPage, isFetching, isError, fetchNextPage } = pages
  const ranDry = rows.length === 0 && hasNextPage && !isFetching && !isError
  useEffect(() => {
    if (ranDry) void fetchNextPage()
  }, [ranDry, fetchNextPage])
  return { pages, rows }
}

/** Return a list to its top when what it shows changes, rather than leave it somewhere in the new one. */
export function useTopOnChange(scrollRef: RefObject<HTMLElement | null>, params: FindingsParams): void {
  const shown = hashKey([params])
  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = 0
  }, [scrollRef, shown])
}
