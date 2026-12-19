import { createPortal } from 'react-dom'
import { IconButton, WarningIcon } from '@infra/ui'
import type { ReportItemInput } from '@/api/types'
import { CheckAllIcon } from '@/components/common/icons'
import { useAddAllToReport } from '@/hooks/useReports'
import type { Strings } from '@/i18n'
import { useT } from '@/i18n/LanguageContext'

/** The copy that names what is being added; the outcome counts are worded the same for every caller. */
export interface AddAllLabels {
  action: keyof Strings
  busy: keyof Strings
  confirm: keyof Strings
  none: keyof Strings
  failed: keyof Strings
  tooMany: keyof Strings
  tooLarge: keyof Strings
}

const FINDINGS_LABELS: AddAllLabels = {
  action: 'report.add_all',
  busy: 'report.add_all_busy',
  confirm: 'report.add_all_confirm',
  none: 'report.add_all_none',
  failed: 'report.add_all_failed',
  tooMany: 'report.add_all_too_many',
  tooLarge: 'report.add_all_too_large'
}

interface Props<Row> {
  /** Walk the section's cursor pages, stopping after `maxItems` rows. */
  fetchAll: (maxItems: number) => Promise<Row[]>
  /** The same pure snapshot builder the section's rows use. */
  toItem: (row: Row) => ReportItemInput
  /** Whether the section currently has anything to add. */
  hasRows: boolean
  className?: string
  /**
   * Where the progress or outcome line goes. A section header passes the status
   * line under it, since a long message beside the icon would widen the row.
   */
  messageTarget?: HTMLElement | null
  /** Copy naming what is added; defaults to an Analysis section's findings. */
  labels?: Partial<AddAllLabels>
  /** Holds the button off while what it would add is still changing. */
  disabled?: boolean
  /** How many findings a filter narrows "all" to; leave it out while nothing does. */
  filteredCount?: number
}

/**
 * Add every finding of an Analysis section, or every answer of a chat, to the active report at once.
 *
 * The section-wide counterpart of the per-row `AddToReportButton`, sitting in
 * the section header beside its CSV download. "All" means every finding the
 * section's filter matches — not only the rows paged in — because the tables
 * load 50 at a time and a report built from what happened to be scrolled into
 * view would be a silent sample.
 *
 * The button knows nothing about what it adds: the caller hands it the rows
 * (a page walk, or a list already in memory), the snapshot builder its own rows
 * use, and the copy that names them.
 */
export function AddAllToReportButton<Row>({
  fetchAll,
  toItem,
  hasRows,
  className,
  messageTarget,
  labels,
  disabled,
  filteredCount
}: Props<Row>) {
  const t = useT()
  const copy = { ...FINDINGS_LABELS, ...labels }
  const { run, status, added, skipped, updated, cap } = useAddAllToReport<Row>({
    fetchAll,
    toItem,
    confirmKey: copy.confirm
  })
  const busy = status === 'fetching' || status === 'adding'
  const failed = status === 'failed'
  // Both refusals are the caller's to act on, not the server's to retry.
  const refused = status === 'too_many' || status === 'too_large'

  // No toast layer, and the outcome is worth stating: "0 added, 40 already in
  // report" and "40 added" look identical in the rows.
  let message: string | null = null
  if (status === 'too_many') message = t(copy.tooMany, { max: cap })
  else if (status === 'too_large') message = t(copy.tooLarge)
  else if (failed) message = t(copy.failed)
  else if (status === 'cancelled') message = t('report.add_all_cancelled')
  else if (status === 'done') {
    if (added === 0 && updated === 0 && skipped > 0) {
      message = t(filteredCount === undefined ? copy.none : 'report.add_filtered_none')
    } else if (updated > 0) message = t('report.add_all_done_updated', { added, updated, skipped })
    else message = t('report.add_all_done', { added, skipped })
  }

  const statusLine = message && (
    <span
      className={`text-xs ${failed || refused ? 'text-danger' : 'text-muted-foreground'}`}
      role="status"
      data-testid="add-all-message"
    >
      {message}
    </span>
  )

  return (
    <div className={`flex items-center gap-2 ${className ?? ''}`}>
      {messageTarget === undefined ? statusLine : messageTarget && statusLine && createPortal(statusLine, messageTarget)}
      <IconButton
        icon={failed ? <WarningIcon /> : <CheckAllIcon />}
        label={
          failed
            ? t('report.retry')
            : filteredCount === undefined
              ? t(copy.action)
              : t('report.add_filtered', { count: filteredCount })
        }
        hint={busy ? t(copy.busy) : undefined}
        variant={failed ? 'danger' : 'ghost'}
        busy={busy}
        disabled={!hasRows || busy || disabled}
        onClick={run}
      />
    </div>
  )
}
