import { useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { IconButton, ReportCheckIcon, ReportIcon, WarningIcon } from '@infra/ui'
import type { Report, ReportItemInput } from '@/api/types'
import {
  CollectionChangedError,
  reportKey,
  useAddReportItem,
  useEnsureActiveReport,
  useRemoveReportItem
} from '@/hooks/useReports'
import { useReportStore } from '@/stores/report'
import { watchCollectionChange } from '@/stores/ui'
import { useT } from '@/i18n/LanguageContext'
import { cn } from '@/lib/cn'

interface Props {
  item: ReportItemInput
  inReport: boolean
  /**
   * Kept out of sight until its row (a `.group`) is hovered or holds the
   * focus, like the translate action beside it, and never framed: the row
   * shows what the report holds.
   */
  quiet?: boolean
  className?: string
}

/**
 * Toggle one artifact into/out of the active report. With no active report,
 * the first add auto-creates an "Untitled report" scoped to the current
 * collection (one click, no modal). Removal looks the item up by dedupe key
 * from the cached report so the surrounding row never needs its own query.
 */
export function AddToReportButton({ item, inReport, quiet = false, className }: Props) {
  const t = useT()
  const qc = useQueryClient()
  const activeReportId = useReportStore((s) => s.activeReportId)
  const ensureReport = useEnsureActiveReport()
  const addItem = useAddReportItem()
  const removeItem = useRemoveReportItem()
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const pending = busy || addItem.isPending || removeItem.isPending

  async function handleClick() {
    if (pending) return
    setBusy(true)
    setFailed(false)
    const watch = watchCollectionChange()
    try {
      if (inReport && activeReportId != null) {
        const report = qc.getQueryData<Report>(reportKey(activeReportId))
        const existing = report?.items.find((i) => i.dedupe_key === item.dedupe_key)
        if (existing) {
          await removeItem.mutateAsync({ reportId: activeReportId, itemId: existing.id })
        }
        return
      }
      // Shared with the section-wide "Add all" so the auto-create rules
      // cannot drift between the two paths.
      const reportId = await ensureReport(watch)
      await addItem.mutateAsync({ reportId, item })
    } catch (e) {
      // The collection changed under the add, so there was nothing to retry.
      if (e instanceof CollectionChangedError) return
      console.error('Report action failed', e)
      setFailed(true)
    } finally {
      watch.stop()
      setBusy(false)
    }
  }

  // Icon-only, like the translate and preview actions it sits beside: the
  // accessible name carries the verb ("Add to report"), the drawing carries the
  // state — a page for "not yet", the same page with a check for "in report",
  // so the toggle reads without hovering for the tooltip. A failed round-trip
  // swaps in the warning marker and tints danger; the label then says "Retry".
  const label = failed ? t('report.retry') : inReport ? t('report.in_report') : t('report.add_title')
  const hint = failed ? t('report.retry_title') : inReport ? t('report.remove_title') : undefined
  // A failure or a running request stays in sight, whatever the pointer does.
  const hidden = quiet && !failed && !pending
  const Icon = failed ? WarningIcon : inReport ? ReportCheckIcon : ReportIcon
  return (
    <IconButton
      icon={<Icon />}
      label={label}
      hint={hint}
      variant={failed ? 'danger' : inReport && !quiet ? 'secondary' : 'ghost'}
      busy={pending}
      aria-pressed={inReport}
      data-report-toggle
      onClick={handleClick}
      className={cn(
        hidden &&
          'opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 focus-visible:opacity-100',
        className
      )}
    />
  )
}
