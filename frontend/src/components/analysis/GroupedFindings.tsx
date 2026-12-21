import { useId, useRef, useState } from 'react'
import { useVirtualizer } from '@tanstack/react-virtual'
import { DisclosureButton } from '@infra/ui'
import type { DocumentFacet } from '@/api/types'
import { LoadMore } from '@/components/common/LoadMore'
import { ReadError } from '@/components/common/ReadError'
import { SourcePreviewAction } from '@/components/common/SourcePreviewAction'
import { useT } from '@/i18n/LanguageContext'
import { cn } from '@/lib/cn'
import { LIST_CLASS, useTopOnChange, useVisibleFindings, type FindingListProps, type FindingRow } from './FindingRows'

/** One open document's findings, read only while it is open. */
function DocumentFindings<Row extends FindingRow>({ renderRow, ...list }: FindingListProps<Row>) {
  const t = useT()
  const { pages, rows } = useVisibleFindings(list)
  return (
    <>
      {rows.map((row, i) => (
        // eslint-disable-next-line @eslint-react/no-array-index-key
        <div key={row.chunk_id ?? i}>{renderRow(row, true)}</div>
      ))}
      {rows.length === 0 && pages.isFetching && (
        <p className="p-3 text-sm text-muted-foreground">{t('common.loading_ellipsis')}</p>
      )}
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

interface SectionProps<Row extends FindingRow> extends FindingListProps<Row> {
  document: DocumentFacet
  open: boolean
  onToggle: () => void
}

/** One document: its name, how much it holds, and, opened, its findings. */
function DocumentSection<Row extends FindingRow>({ document, open, onToggle, params, ...list }: SectionProps<Row>) {
  const t = useT()
  const panelId = useId()
  const name = document.filename || t('common.unknown_source')
  return (
    <section aria-label={name} data-testid="finding-group" className="border-b border-border">
      {/* The whole row opens it for a pointer; the button carries it for the keyboard. */}
      <div
        className={cn(
          'group sticky top-0 z-10 flex cursor-pointer items-center gap-2 bg-background px-3 py-1.5 hover:bg-muted',
          'focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-primary',
          open && 'border-b border-border'
        )}
        tabIndex={-1}
        data-finding-stop="heading"
        onClick={(e) => {
          if (!(e.target as HTMLElement).closest('button')) onToggle()
        }}
      >
        <span className="min-w-24 truncate text-sm font-medium" title={name}>
          {name}
        </span>
        <SourcePreviewAction fileHash={document.file_hash} filename={name} />
        {/* The counts give way before the name does. */}
        <span className="ml-auto min-w-0 shrink-[4] truncate text-xs tabular-nums text-muted-foreground">
          {t(document.count === 1 ? 'findings.count_one' : 'findings.count_other', { count: document.count })}
          {document.in_report > 0 && ` · ${t('findings.in_report', { count: document.in_report })}`}
        </span>
        <DisclosureButton
          expanded={open}
          controls={panelId}
          label={t(open ? 'findings.hide_document' : 'findings.show_document', { name })}
          onClick={onToggle}
        />
      </div>
      <div id={panelId} hidden={!open} data-finding-list>
        {open && <DocumentFindings {...list} params={{ ...params, document: document.key }} />}
      </div>
    </section>
  )
}

/**
 * The findings under the document they come from, one collapsible section each.
 *
 * The closed sections are the overview: which documents hold findings, how
 * many, and how many of those the report already has. The first one starts
 * open, so there is something to read without a click.
 */
export function GroupedFindings<Row extends FindingRow>({
  documents,
  documentsTotal,
  testId,
  ...list
}: FindingListProps<Row> & { documents: DocumentFacet[]; documentsTotal: number; testId: string }) {
  const t = useT()
  const [toggled, setToggled] = useState<Record<string, boolean>>({})
  const scrollRef = useRef<HTMLDivElement>(null)
  const virtualizer = useVirtualizer({
    count: documents.length,
    getScrollElement: () => scrollRef.current,
    getItemKey: (index) => documents[index].key,
    estimateSize: () => 45,
    overscan: 6
  })
  useTopOnChange(scrollRef, list.params)
  const isOpen = (index: number) => toggled[documents[index].key] ?? index === 0

  return (
    <>
      <div
        ref={scrollRef}
        role="region"
        aria-label={t('findings.list_aria')}
        tabIndex={0}
        className={LIST_CLASS}
        data-testid={testId}
      >
        <div className="relative" style={{ height: `${virtualizer.getTotalSize()}px` }}>
          {virtualizer.getVirtualItems().map((item) => (
            // Placed by `top`, not a transform: a sticky header ignores transforms.
            <div
              key={item.key}
              data-index={item.index}
              ref={virtualizer.measureElement}
              className="absolute left-0 right-0"
              style={{ top: `${item.start}px` }}
            >
              <DocumentSection
                {...list}
                document={documents[item.index]}
                open={isOpen(item.index)}
                onToggle={() => {
                  const open = isOpen(item.index)
                  // Closing a section scrolled into would land the reader far past it.
                  if (open && item.start < (virtualizer.scrollOffset ?? 0)) virtualizer.scrollToOffset(item.start)
                  setToggled((s) => ({ ...s, [documents[item.index].key]: !open }))
                }}
              />
            </div>
          ))}
        </div>
      </div>
      {documentsTotal > documents.length && (
        <p className="border-t border-border p-3 text-xs text-muted-foreground">
          {t('findings.documents_cut', { shown: documents.length, total: documentsTotal })}
        </p>
      )}
    </>
  )
}
