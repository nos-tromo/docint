import { useRef } from 'react'
import { useVirtualizer } from '@tanstack/react-virtual'
import { LoadMore } from '@/components/common/LoadMore'
import { ReadError } from '@/components/common/ReadError'
import { useT } from '@/i18n/LanguageContext'
import { useTopOnChange, useVisibleFindings, type FindingListProps, type FindingRow } from './FindingRows'

/** Every finding in one virtualized list, in the chosen order. */
export function FlatFindings<Row extends FindingRow>({
  renderRow,
  testId,
  ...list
}: FindingListProps<Row> & { testId: string }) {
  const t = useT()
  const { pages, rows } = useVisibleFindings(list)
  const scrollRef = useRef<HTMLDivElement>(null)
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    getItemKey: (index) => rows[index].chunk_id ?? index,
    estimateSize: () => 104,
    overscan: 8
  })
  useTopOnChange(scrollRef, list.params)

  return (
    <>
      {/* `relative`: an sr-only label in a row must scroll with it, not escape the list. */}
      <div ref={scrollRef} className="relative min-h-0 overflow-y-auto" data-testid={testId}>
        {rows.length === 0 && pages.isFetching && (
          <p className="p-3 text-sm text-muted-foreground">{t('common.loading_ellipsis')}</p>
        )}
        <div className="relative" style={{ height: `${virtualizer.getTotalSize()}px` }}>
          {virtualizer.getVirtualItems().map((item) => (
            <div
              key={item.key}
              data-index={item.index}
              ref={virtualizer.measureElement}
              className="absolute left-0 right-0"
              style={{ transform: `translateY(${item.start}px)` }}
            >
              {renderRow(rows[item.index], item.index + 1)}
            </div>
          ))}
        </div>
      </div>
      {pages.isError && (
        <div className="p-3">
          <ReadError error={pages.error} onRetry={() => void (rows.length ? pages.fetchNextPage() : pages.refetch())} />
        </div>
      )}
      {pages.hasNextPage && !pages.isError && (
        <LoadMore busy={pages.isFetching} onClick={() => void pages.fetchNextPage()} />
      )}
    </>
  )
}
