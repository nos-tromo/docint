import { SelectMenu, ToggleButton } from '@infra/ui'
import type { DocumentFacet, FindingsSort } from '@/api/types'
import { SearchInput } from '@/components/common/SearchInput'
import type { Strings } from '@/i18n'
import { useT } from '@/i18n/LanguageContext'
import type { FindingsFilter } from '@/lib/findings'

const SORT_LABEL: Record<FindingsSort, keyof Strings> = {
  source: 'findings.sort_source',
  time_desc: 'findings.sort_time_desc',
  time_asc: 'findings.sort_time_asc',
  category: 'findings.sort_category'
}

interface Props {
  filter: FindingsFilter
  onFilterChange: (patch: Partial<FindingsFilter>) => void
  documents: DocumentFacet[]
  sorts: FindingsSort[]
  sort: FindingsSort
  onSortChange: (sort: FindingsSort) => void
  grouped: boolean
  onGroupedChange: (grouped: boolean) => void
  /** Whether a report is open, without which there is nothing to hide. */
  hasReport: boolean
}

/** Search, filter, order and arrange a findings table. */
export function FindingsToolbar({
  filter,
  onFilterChange,
  documents,
  sorts,
  sort,
  onSortChange,
  grouped,
  onGroupedChange,
  hasReport
}: Props) {
  const t = useT()
  return (
    <div role="group" aria-label={t('findings.toolbar_aria')} className="flex flex-wrap items-center gap-2">
      <SearchInput
        label={t('findings.search')}
        value={filter.q}
        onChange={(q) => onFilterChange({ q })}
        className="min-w-48 flex-1 basis-56"
      />
      <SelectMenu
        variant="field"
        label={t('findings.document')}
        className="w-52"
        options={[
          { value: '', label: t('findings.document_all') },
          ...documents.map((doc) => ({
            value: doc.key,
            label: `${doc.filename || t('common.unknown_source')} (${doc.count})`
          }))
        ]}
        value={filter.document}
        onChange={(document) => onFilterChange({ document })}
        placeholder={t('findings.document')}
      />
      <SelectMenu
        variant="field"
        label={t('findings.sort')}
        className="w-44"
        options={sorts.map((value) => ({ value, label: t(SORT_LABEL[value]) }))}
        value={sort}
        onChange={(value) => onSortChange(value as FindingsSort)}
      />
      <ToggleButton size="sm" pressed={grouped} onClick={() => onGroupedChange(!grouped)}>
        {t('findings.group_by_document')}
      </ToggleButton>
      {hasReport && (
        <ToggleButton
          size="sm"
          pressed={filter.hideInReport}
          onClick={() => onFilterChange({ hideInReport: !filter.hideInReport })}
        >
          {t('findings.hide_in_report')}
        </ToggleButton>
      )}
    </div>
  )
}
