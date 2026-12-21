import { useState, type ReactNode } from 'react'
import { hashKey } from '@tanstack/react-query'
import { Button, SectionHeader } from '@infra/ui'
import type { FindingsParams } from '@/api/collections'
import { downloadFile } from '@/api/files'
import type { FindingsFacets, FindingsSort, ReportItemInput } from '@/api/types'
import { FileDownloadButton } from '@/components/common/FileDownloadButton'
import { ReadError } from '@/components/common/ReadError'
import { SourcePreviewAction } from '@/components/common/SourcePreviewAction'
import { TranslateAllButton } from '@/components/common/TranslateAllButton'
import { AddAllToReportButton } from '@/components/report/AddAllToReportButton'
import { useFindingFacets } from '@/hooks/useFindings'
import { useReport } from '@/hooks/useReports'
import { useT } from '@/i18n/LanguageContext'
import { cn } from '@/lib/cn'
import { fetchAllPages } from '@/lib/fetchAllPages'
import { NO_FINDINGS_FILTER, findingsParams, type FindingsFilter, type FindingsSource } from '@/lib/findings'
import { useAnalysisUiStore } from '@/stores/analysisUi'
import { useReportStore } from '@/stores/report'
import { FindingsToolbar } from './FindingsToolbar'
import { FlatFindings } from './FlatFindings'
import { GroupedFindings } from './GroupedFindings'
import { useFindingKeys } from './useFindingKeys'
import type { DedupePrefix, FindingRow, RenderFinding } from './FindingRows'

/** The server's page maximum, for walking every match. */
const WALK_PAGE_SIZE = 500

interface Props<Row extends FindingRow> {
  source: FindingsSource<Row>
  filter: FindingsFilter
  onFilterChange: (patch: Partial<FindingsFilter>) => void
  sorts: FindingsSort[]
  /** What the findings are of, ahead of their count. */
  title?: string
  /** Shown between the header and the toolbar, such as the category chips. */
  overview?: (facets: FindingsFacets) => ReactNode
  renderRow: RenderFinding<Row>
  dedupePrefix: DedupePrefix
  reportKeys?: Set<string>
  textOf: (row: Row) => string
  toItem: (row: Row) => ReportItemInput
  csv: { path: (params: FindingsParams) => string; filename: string }
  emptyLabel: string
  testId: string
  className?: string
}

/**
 * A findings table: what there is, what narrows it, and the findings.
 *
 * Everything in it answers for the same filter. The counts, the rows, and the
 * three section-wide actions (translate, add to report, export) all cover
 * exactly what the filter matches — every match, not only the rows loaded —
 * and the actions' names say so while one is set.
 */
export function FindingsSection<Row extends FindingRow>({
  source,
  filter,
  onFilterChange,
  sorts,
  title,
  overview,
  renderRow,
  dedupePrefix,
  reportKeys,
  textOf,
  toItem,
  csv,
  emptyLabel,
  testId,
  className
}: Props<Row>) {
  const t = useT()
  // The section-wide controls report here, under the header, rather than widen it.
  const [statusLine, setStatusLine] = useState<HTMLDivElement | null>(null)
  const preferredSort = useAnalysisUiStore((s) => s.findingsSort)
  const setSort = useAnalysisUiStore((s) => s.setFindingsSort)
  const sort = sorts.includes(preferredSort) ? preferredSort : 'source'
  // One choice, not two: by document is the grouped table, any other order one list.
  const byDocument = sort === 'source'

  // Only a report the server has confirmed: a stale id would 404 the findings.
  const reportId = useReport(useReportStore((s) => s.activeReportId)).data?.id ?? null
  const params = findingsParams(filter, sort, reportId)
  const facets = useFindingFacets(source, {
    ...findingsParams(filter, undefined, reportId),
    report_id: reportId ?? undefined
  })

  const filtered = Boolean(params.q || params.document || params.category || params.hide_in_report)

  // Whether there is more than one document is a fact about the findings, not
  // about the filter: learned from an unfiltered count and kept, so headings
  // and the document menu do not come and go while a search narrows the table.
  const sourceId = hashKey(source.key)
  const [spread, setSpread] = useState<{ id: string; many: boolean } | null>(null)
  const known = spread?.id === sourceId ? spread.many : undefined
  const documentsTotal = facets.data?.documents_total ?? 0
  const learned = documentsTotal > 1 || (facets.data && !facets.isPlaceholderData && !filtered ? false : undefined)
  if (learned !== undefined && known !== true && known !== learned) setSpread({ id: sourceId, many: learned })
  const manyDocuments = known ?? learned ?? true

  const [table, setTable] = useState<HTMLDivElement | null>(null)
  const onKeyDown = useFindingKeys(table, Boolean(params.hide_in_report))

  if (facets.isError && !facets.data) return <ReadError error={facets.error} onRetry={() => void facets.refetch()} />
  if (!facets.data) return <p className="text-sm text-muted-foreground">{t('findings.loading')}</p>
  const counts = facets.data
  if (counts.total === 0) return <p className="text-sm text-muted-foreground">{emptyLabel}</p>

  const onlyDocument = manyDocuments ? undefined : counts.documents[0]
  const filteredCount = filtered ? counts.matched : undefined
  // Off while the counts still describe the previous filter.
  const actionable = counts.matched > 0 && !facets.isPlaceholderData
  const fetchAll = (maxItems: number) =>
    fetchAllPages<Row>((cursor) => source.fetchPage({ ...params, cursor, limit: WALK_PAGE_SIZE }), { maxItems })
  const reset = () => onFilterChange(NO_FINDINGS_FILTER)
  const list = { source, params, dedupePrefix, reportKeys, renderRow }

  return (
    <div className={cn('flex min-h-0 flex-col gap-3', className)}>
      <SectionHeader
        caption={
          <span className="flex flex-wrap items-center gap-x-2">
            {title && <span className="font-medium text-foreground">{title}</span>}
            <span className="tabular-nums">
              {filtered
                ? t('findings.count_filtered', { count: counts.matched, total: counts.total })
                : t(counts.total === 1 ? 'findings.count_one' : 'findings.count_other', { count: counts.total })}
              {counts.in_report > 0 && ` · ${t('findings.in_report', { count: counts.in_report })}`}
            </span>
            {/* The only document stands here instead of heading the list. */}
            {onlyDocument && (
              <span className="group flex min-w-0 items-center gap-1">
                <span className="min-w-0 break-words">{onlyDocument.filename || t('common.unknown_source')}</span>
                <SourcePreviewAction
                  fileHash={onlyDocument.file_hash}
                  filename={onlyDocument.filename}
                  className="-my-1"
                />
              </span>
            )}
            {/* Here rather than in the toolbar, which it would wrap onto another line. */}
            {filtered && (
              <Button variant="ghost" size="sm" className="-my-1" onClick={reset}>
                {t('findings.reset')}
              </Button>
            )}
          </span>
        }
        actions={
          <>
            <TranslateAllButton
              messageTarget={statusLine}
              fetchAll={fetchAll}
              textOf={textOf}
              hasRows={actionable}
              filteredCount={filteredCount}
            />
            <AddAllToReportButton
              messageTarget={statusLine}
              fetchAll={fetchAll}
              toItem={toItem}
              hasRows={actionable}
              filteredCount={filteredCount}
            />
            <FileDownloadButton
              label={
                filteredCount === undefined
                  ? t('table.export_csv')
                  : t('findings.export_filtered', { count: filteredCount })
              }
              download={() => downloadFile(csv.path(params), csv.filename)}
            />
          </>
        }
      />
      <div
        ref={setStatusLine}
        data-testid="section-status"
        className="flex flex-wrap justify-end gap-x-3 gap-y-1 empty:hidden"
      />
      {overview?.(counts)}
      <FindingsToolbar
        filter={filter}
        onFilterChange={onFilterChange}
        documents={counts.documents}
        manyDocuments={manyDocuments}
        sorts={sorts}
        sort={sort}
        onSortChange={setSort}
        hasReport={reportId !== null}
      />
      {counts.matched === 0 ? (
        <div className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
          {t('findings.none_match')}
          <Button variant="secondary" size="sm" onClick={reset}>
            {t('findings.reset')}
          </Button>
        </div>
      ) : (
        <div className="group/findings relative flex min-h-0 flex-col">
          <div
            ref={setTable}
            data-finding-list
            onKeyDown={onKeyDown}
            className="@container flex min-h-0 flex-col overflow-hidden rounded-md border border-border"
          >
            {byDocument && manyDocuments ? (
              <GroupedFindings
                key={JSON.stringify(source.key)}
                {...list}
                documents={
                  params.document ? counts.documents.filter((doc) => doc.key === params.document) : counts.documents
                }
                documentsTotal={params.document ? 0 : counts.documents_total}
                testId={testId}
              />
            ) : (
              <FlatFindings
                key={JSON.stringify(source.key)}
                {...list}
                grouped={!manyDocuments}
                testId={testId}
              />
            )}
          </div>
          {/* Out of the flow, in the page's margin: the table ends where its column does. One line, or it would add to the page's height. */}
          <p className="invisible absolute inset-x-0 top-full mt-1.5 truncate text-xs text-muted-foreground group-has-[:focus-visible]/findings:visible [@media(hover:none)]:hidden">
            {t('findings.keys_hint')}
          </p>
        </div>
      )}
    </div>
  )
}
