import { useMemo } from 'react'
import { csvExportPath, getNerSourceFacets, getNerSourcesPage } from '@/api/collections'
import type { EntityMergeMode, FindingsSort, NerEntityRow, NerSourceRow } from '@/api/types'
import { useActiveCollection } from '@/hooks/useActiveCollection'
import { useT } from '@/i18n/LanguageContext'
import { cn } from '@/lib/cn'
import { entityLabelOf } from '@/lib/entityKey'
import type { FindingsFilter, FindingsSource } from '@/lib/findings'
import { entityFindingSnapshot, translatableTextOf } from '@/lib/reportSnapshots'
import { storedTranslation } from '@/stores/translations'
import { ENTITY_FINDING_GRID, EntityFinding } from './EntityFinding'
import { FindingsSection } from './FindingsSection'

const ENTITY_SORTS: FindingsSort[] = ['source', 'time_desc', 'time_asc']

interface Props {
  selected: NerEntityRow | null
  collection: string
  entityMergeMode?: EntityMergeMode
  filter: FindingsFilter
  onFilterChange: (patch: Partial<FindingsFilter>) => void
  reportDedupeKeys?: Set<string>
  className?: string
}

function highlightTermsForEntity(entity: NerEntityRow): string[] {
  const terms = new Set<string>()
  if (entity.text) terms.add(entity.text)
  for (const v of entity.variants ?? []) {
    const t = (v.text ?? '').trim()
    if (t) terms.add(t)
  }
  return Array.from(terms)
}

/**
 * Findings (chunks) for the selected entity — one row per chunk, with all
 * locator/reference metadata flattened into a single Metadata column.
 */
export function EntityFindingsTable({
  selected,
  collection,
  entityMergeMode,
  filter,
  onFilterChange,
  reportDedupeKeys,
  className
}: Props) {
  const t = useT()
  const scope = useActiveCollection()
  const text = selected?.text
  const type = selected?.type
  const entity = useMemo(
    () => ({ entity_text: text, entity_type: type, entity_merge_mode: entityMergeMode }),
    [text, type, entityMergeMode]
  )
  const source = useMemo<FindingsSource<NerSourceRow>>(
    () => ({
      key: ['entity', scope, collection, entity],
      fetchPage: (params) => getNerSourcesPage({ ...params, ...entity, collection }),
      fetchFacets: (params) => getNerSourceFacets({ ...params, ...entity, collection })
    }),
    [scope, collection, entity]
  )
  const highlightTerms = useMemo(() => (selected ? highlightTermsForEntity(selected) : []), [selected])

  if (!selected) {
    return <p className="text-sm text-muted-foreground">{t('entities.pick_entity_hint')}</p>
  }

  const entityLabel = entityLabelOf(selected)
  const selectedTypeLower = (selected.type || '').toLowerCase()

  return (
    <FindingsSection
      source={source}
      filter={filter}
      onFilterChange={onFilterChange}
      sorts={ENTITY_SORTS}
      caption={({ matched, total }, filtered) => (
        <>
          <span className="text-muted-foreground">{t('entities.findings_for')} </span>
          <span className="font-medium text-foreground">{selected.text}</span>
          <span className="text-muted-foreground">
            {' '}—{' '}
            {filtered
              ? t('entities.findings_chunk_filtered', { count: matched, total })
              : t(total === 1 ? 'entities.findings_chunk_one' : 'entities.findings_chunk_other', { count: total })}
          </span>
        </>
      )}
      columns={
        <div
          className={cn(
            ENTITY_FINDING_GRID,
            'px-3 py-2 bg-muted border-b border-border text-[11px] uppercase tracking-wide text-muted-foreground'
          )}
        >
          <span>#</span>
          <span>{t('common.col_source')}</span>
          <span className="hidden @3xl:block">{t('common.col_metadata')}</span>
          <span>{t('common.col_text')}</span>
          <span className="text-right">{t('common.col_report')}</span>
        </div>
      }
      renderRow={(row, index) => (
        <EntityFinding
          index={index}
          source={row}
          highlightTerms={highlightTerms}
          selectedTypeLower={selectedTypeLower}
          entityLabel={entityLabel}
          reportDedupeKeys={reportDedupeKeys}
          searchTerm={filter.q}
        />
      )}
      dedupePrefix="entity:"
      reportKeys={reportDedupeKeys}
      textOf={translatableTextOf}
      toItem={(row) => entityFindingSnapshot(row, entityLabel, storedTranslation(translatableTextOf(row)))}
      csv={{
        path: (params) => csvExportPath(collection, 'ner-sources', { ...entity, ...params }),
        filename: `${collection}-ner-sources.csv`
      }}
      loadingLabel={t('entities.loading_findings')}
      emptyLabel={t('entities.no_chunks_matched')}
      testId="ner-findings-scroll"
      className={className}
    />
  )
}
