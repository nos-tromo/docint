import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'
import { useT } from '@/i18n/LanguageContext'

interface Props {
  /** Names the finding for a screen reader, such as its file and page. */
  label: string
  testId: string
  inReport: boolean
  /** The document is named above the rows, so `where` only says where in it. */
  grouped: boolean
  where: ReactNode
  text: ReactNode
  /** What helps to judge the text: a reason, who wrote it, when. */
  aside: ReactNode
  actions: ReactNode
}

/**
 * One finding, laid out for reading: where it stands, its text, what helps to
 * judge it, and the decision.
 *
 * The text gets the room and a line length that can be read. What helps to
 * judge it stands beside the text where the table is wide, and under it
 * otherwise; on a phone everything is one column. A finding the report holds
 * is marked along its whole row, so progress shows without looking for icons,
 * and the row's actions can wait out of sight for the pointer or the focus.
 */
export function FindingLayout({ label, testId, inReport, grouped, where, text, aside, actions }: Props) {
  const t = useT()
  return (
    <div
      role="article"
      aria-label={inReport ? `${label}, ${t('report.in_report')}` : label}
      // Focused by the arrow keys (useFindingKeys) and by a click, not by Tab.
      tabIndex={-1}
      data-finding-stop="row"
      data-testid={testId}
      data-in-report={inReport || undefined}
      className={cn(
        'group grid scroll-mt-12 grid-cols-[minmax(0,1fr)_auto] gap-x-5 gap-y-2 border-b border-l-2 border-b-border px-3 py-3 text-sm',
        'focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-primary',
        '@xl:grid-rows-[auto_1fr] @5xl:grid-rows-none',
        grouped
          ? '@xl:grid-cols-[7rem_minmax(0,1fr)_4.5rem] @5xl:grid-cols-[7rem_minmax(0,32rem)_minmax(0,1fr)_4.5rem]'
          : '@xl:grid-cols-[10rem_minmax(0,1fr)_4.5rem] @5xl:grid-cols-[12rem_minmax(0,32rem)_minmax(0,1fr)_4.5rem]',
        inReport ? 'border-l-primary bg-primary/10' : 'border-l-transparent hover:bg-muted/40'
      )}
    >
      <div className="min-w-0 space-y-1 @xl:col-start-1 @xl:row-start-1 @xl:row-span-2 @5xl:row-span-1">{where}</div>
      <div className="order-2 col-span-2 min-w-0 max-w-lg @xl:order-none @xl:col-span-1 @xl:col-start-2 @xl:row-start-1">{text}</div>
      <div className="order-3 col-span-2 min-w-0 max-w-lg space-y-1.5 @xl:order-none @xl:col-span-1 @xl:col-start-2 @xl:row-start-2 @5xl:col-start-3 @5xl:row-start-1">
        {aside}
      </div>
      <div className="flex items-start justify-end gap-1 @xl:col-start-3 @xl:row-start-1 @xl:row-span-2 @5xl:col-start-4 @5xl:row-span-1">
        {actions}
      </div>
    </div>
  )
}
