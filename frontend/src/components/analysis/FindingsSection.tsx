import { useState, type ReactNode } from 'react'
import { Button, SectionHeader } from '@infra/ui'
import type { FindingsParams } from '@/api/collections'
import { downloadFile } from '@/api/files'
import type { FindingsFacets, FindingsSort, ReportItemInput } from '@/api/types'
import { FileDownloadButton } from '@/components/common/FileDownloadButton'
import { ReadError } from '@/components/common/ReadError'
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
import type { DedupePrefix, FindingRow, RenderFinding } from './FindingRows'

/** The server's page maximum, for walking every match. */
const WALK_PAGE_SIZE = 500

interface Props<Row extends FindingRow> {
  source: FindingsSource<Row>
  filter: FindingsFilter
  onFilterChange: (patch: Partial<FindingsFilter>) => void
  sorts: FindingsSort[]
  /** The header's wording, given the counts. */
  caption: (facets: FindingsFacets, filtered: boolean) => ReactNode
  /** Shown between the header and the toolbar, such as the category chips. */
  overview?: (facets: FindingsFacets) => ReactNode
  /** The column captions over the rows. */
  columns: ReactNode
  renderRow: RenderFinding<Row>
  dedupePrefix: DedupePrefix
  reportKeys?: Set<string>
  textOf: (row: Row) => string
  toItem: (row: Row) => ReportItemInput
  csv: { path: (params: FindingsParams) => string; filename: string }
  loadingLabel: string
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
  caption,
  overview,
  columns,
  renderRow,
  dedupePrefix,
  reportKeys,
  textOf,
  toItem,
  csv,
  loadingLabel,
  emptyLabel,
  testId,
  className
}: Props<Row>) {
  const t = useT()
  // The section-wide controls report here, under the header, rather than widen it.
  const [statusLine, setStatusLine] = useState<HTMLDivElement | null>(null)
  const grouped = useAnalysisUiStore((s) => s.grouped)
  const setGrouped = useAnalysisUiStore((s) => s.setGrouped)
  const preferredSort = useAnalysisUiStore((s) => s.findingsSort)
  const setSort = useAnalysisUiStore((s) => s.setFindingsSort)
  const sort = sorts.includes(preferredSort) ? preferredSort : 'source'

  // Only a report the server has confirmed: a stale id would 404 the findings.
  const reportId = useReport(useReportStore((s) => s.activeReportId)).data?.id ?? null
  const params = findingsParams(filter, sort, reportId)
  const facets = useFindingFacets(source, {
    ...findingsParams(filter, undefined, reportId),
    report_id: reportId ?? undefined
  })

  if (facets.isError && !facets.data) return <ReadError error={facets.error} onRetry={() => void facets.refetch()} />
  if (!facets.data) return <p className="text-sm text-muted-foreground">{loadingLabel}</p>
  const counts = facets.data
  if (counts.total === 0) return <p className="text-sm text-muted-foreground">{emptyLabel}</p>

  const filtered = Boolean(params.q || params.document || params.category || params.hide_in_report)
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
          <>
            {caption(counts, filtered)}
            {/* Here rather than in the toolbar, which it would wrap onto another line. */}
            {filtered && (
              <Button variant="ghost" size="sm" className="ml-2" onClick={reset}>
                {t('findings.reset')}
              </Button>
            )}
          </>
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
        sorts={sorts}
        sort={sort}
        onSortChange={setSort}
        grouped={grouped}
        onGroupedChange={setGrouped}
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
        <div className="@container flex min-h-0 flex-col overflow-hidden rounded-md border border-border">
          {columns}
          {grouped ? (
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
            <FlatFindings key={JSON.stringify(source.key)} {...list} testId={testId} />
          )}
        </div>
      )}
    </div>
  )
}
