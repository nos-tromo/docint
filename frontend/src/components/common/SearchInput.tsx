import { useEffect, useState } from 'react'
import { IconButton, Input, XIcon } from '@infra/ui'
import { cn } from '@/lib/cn'
import { useT } from '@/i18n/LanguageContext'

/** How long typing has to pause before the search runs. */
const TYPING_PAUSE_MS = 300

interface Props {
  value: string
  onChange: (value: string) => void
  /** Names the field; also its placeholder. */
  label: string
  className?: string
}

/**
 * A search field that filters as you type.
 *
 * The text belongs to the field until typing pauses, then goes to the caller.
 * A value the caller sets itself — a reset — replaces what was typed.
 */
export function SearchInput({ value, onChange, label, className }: Props) {
  const t = useT()
  const [text, setText] = useState(value)
  const [known, setKnown] = useState(value)
  if (value !== known) {
    setKnown(value)
    setText(value)
  }

  useEffect(() => {
    if (text === value) return
    const timer = setTimeout(() => {
      setKnown(text)
      onChange(text)
    }, TYPING_PAUSE_MS)
    return () => clearTimeout(timer)
  }, [text, value, onChange])

  const clear = () => {
    setText('')
    setKnown('')
    onChange('')
  }

  return (
    <div className={cn('relative', className)}>
      <Input
        type="text"
        role="searchbox"
        aria-label={label}
        placeholder={label}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Escape' && text) clear()
        }}
        className="w-full pr-10"
      />
      {text && (
        <div className="absolute inset-y-0 right-1 flex items-center">
          <IconButton icon={<XIcon />} label={t('findings.clear_search')} variant="ghost" onClick={clear} />
        </div>
      )}
    </div>
  )
}
