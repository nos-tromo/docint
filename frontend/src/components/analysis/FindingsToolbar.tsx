import { Button, SelectMenu } from '@infra/ui'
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

/** The quiet look of a menu beside a search field: words, no box. */
const MENU_TRIGGER = 'text-sm text-muted-foreground hover:text-foreground'

interface Props {
  filter: FindingsFilter
  onFilterChange: (patch: Partial<FindingsFilter>) => void
  documents: DocumentFacet[]
  /** Whether the findings come from more than one document. */
  manyDocuments: boolean
  sorts: FindingsSort[]
  sort: FindingsSort
  onSortChange: (sort: FindingsSort) => void
  /** Whether a report is open, without which there is nothing to hide. */
  hasReport: boolean
}

/**
 * Search, filter and arrange a findings table.
 *
 * Only the search is a box. A control with nothing to choose stays away: no
 * document menu over one document, no report switch without a report.
 */
export function FindingsToolbar({
  filter,
  onFilterChange,
  documents,
  manyDocuments,
  sorts,
  sort,
  onSortChange,
  hasReport
}: Props) {
  const t = useT()
  return (
    <div role="group" aria-label={t('findings.toolbar_aria')} className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <SearchInput
        label={t('findings.search')}
        value={filter.q}
        onChange={(q) => onFilterChange({ q })}
        className="min-w-48 flex-1 basis-56"
      />
      {/* One unit: where it does not fit beside the search, it moves below as a whole. */}
      <div className="ml-auto flex flex-wrap items-center justify-end gap-x-4 gap-y-2">
        {(manyDocuments || filter.document) && (
          <SelectMenu
            label={t('findings.document')}
            align="end"
            className="max-w-56"
            triggerClassName={MENU_TRIGGER}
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
        )}
        <SelectMenu
          label={t('findings.arrange')}
          align="end"
          triggerClassName={MENU_TRIGGER}
          options={sorts.map((value) => ({
            value,
            label: t(value === 'source' && !manyDocuments ? 'findings.sort_position' : SORT_LABEL[value])
          }))}
          value={sort}
          onChange={(value) => onSortChange(value as FindingsSort)}
        />
        {hasReport && (
          // Named for what the next click does, so it needs no pressed look.
          <Button
            variant="secondary"
            size="sm"
            onClick={() => onFilterChange({ hideInReport: !filter.hideInReport })}
          >
            {t(filter.hideInReport ? 'findings.show_in_report' : 'findings.hide_in_report')}
          </Button>
        )}
      </div>
    </div>
  )
}
