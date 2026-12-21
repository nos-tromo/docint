import { useState, type ReactNode } from 'react'
import { cn } from '@/lib/cn'
import { highlightSegments } from '@/lib/highlight'
import { useT } from '@/i18n/LanguageContext'

/** Chars past which the body clamps to 4 lines behind a "Show more" toggle. */
const CLAMP_CHARS = 240

/**
 * Whether `term` first occurs where a clamped text would hide it.
 *
 * @param text - The plain text being shown.
 * @param term - What was searched for; blank never does.
 * @returns True when the first match lies past the clamp.
 */
export function matchIsClamped(text: string, term: string): boolean {
  const [before, match] = highlightSegments(text, [term])
  return !!match?.highlight && before.text.length + match.text.length > CLAMP_CHARS
}

/**
 * Body text clamped to 4 lines with a "Show more/less" toggle when it exceeds
 * `length` characters. `length` is the plain-text length of `children` (passed
 * explicitly because children may be highlighted nodes, not a plain string).
 * `startExpanded` opens it until the reader says otherwise, for a search match
 * the clamp would hide.
 */
export function ClampedText({
  children,
  length,
  className,
  startExpanded = false
}: {
  children: ReactNode
  length: number
  className?: string
  startExpanded?: boolean
}) {
  const t = useT()
  const [chosen, setChosen] = useState<boolean | null>(null)
  const expanded = chosen ?? startExpanded
  const canClamp = length > CLAMP_CHARS
  return (
    <div className="min-w-0">
      <p
        className={cn(
          'whitespace-pre-wrap leading-6 break-words',
          canClamp && !expanded && 'line-clamp-4',
          className
        )}
      >
        {children}
      </p>
      {canClamp && (
        <button
          type="button"
          aria-expanded={expanded}
          data-clamp
          onClick={() => setChosen(!expanded)}
          className="mt-1 text-xs text-primary hover:underline"
        >
          {expanded ? t('common.show_less') : t('common.show_more')}
        </button>
      )}
    </div>
  )
}
