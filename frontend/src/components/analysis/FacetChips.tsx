import { ToggleButton } from '@infra/ui'
import { cn } from '@/lib/cn'

export interface FacetOption {
  value: string
  label: string
  count: number
}

interface Props {
  /** Names the group, e.g. "Category". */
  label: string
  allLabel: string
  allCount: number
  options: FacetOption[]
  /** The chosen value, or '' for all. */
  value: string
  onChange: (value: string) => void
  className?: string
}

/**
 * One chip per value with how many findings it holds: the overview and the
 * filter in one. Choosing the lit chip again goes back to all.
 */
export function FacetChips({ label, allLabel, allCount, options, value, onChange, className }: Props) {
  const chips = [{ value: '', label: allLabel, count: allCount }, ...options]
  return (
    <div role="group" aria-label={label} className={cn('flex flex-wrap gap-1.5', className)}>
      {chips.map((chip) => (
        <ToggleButton
          key={chip.value}
          size="sm"
          pressed={value === chip.value}
          onClick={() => onChange(value === chip.value ? '' : chip.value)}
        >
          {chip.label} <span className="ml-1 tabular-nums opacity-70">{chip.count}</span>
        </ToggleButton>
      ))}
    </div>
  )
}
