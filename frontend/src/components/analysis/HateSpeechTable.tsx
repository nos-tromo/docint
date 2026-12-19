import { useMemo } from 'react'
import { csvExportPath, getHateSpeechFacets, getHateSpeechPage } from '@/api/collections'
import type { FindingsSort, HateSpeechRow } from '@/api/types'
import { referenceMetadataPills } from '@/lib/referenceMetadata'
import { AddToReportButton } from '@/components/report/AddToReportButton'
import { useActiveCollection } from '@/hooks/useActiveCollection'
import { useTranslatable } from '@/hooks/useTranslatable'
import { storedTranslation, useTranslationsStore } from '@/stores/translations'
import { TranslateToggle } from '@/components/common/TranslateToggle'
import { ClampedText, matchIsClamped } from '@/components/common/ClampedText'
import { Highlighted } from '@/components/common/Highlighted'
import { MetadataPills } from '@/components/common/MetadataPills'
import { EvidenceThumbnail } from '@/components/common/EvidenceThumbnail'
import { ImageTextParts } from '@/components/common/ImageTextParts'
import { SourcePreviewAction } from '@/components/common/SourcePreviewAction'
import { chunkTextOf, hasImageParts, hateSpeechSnapshot, translatableTextOf } from '@/lib/reportSnapshots'
import { useT } from '@/i18n/LanguageContext'
import type { Strings } from '@/i18n'
import type { FindingsFilter, FindingsSource } from '@/lib/findings'
import { hateCategoryLabel } from '@/lib/hateCategoryLabel'
import { FacetChips } from './FacetChips'
import { FindingsSection } from './FindingsSection'

export type { HateSpeechRow }

// Shared column template for the header row and every body row. Metadata is a
// single column: a clamped reason block above curated reference-metadata
// pills (confidence and chunk id stay display-dropped).
const HATE_GRID = '2.5rem 6.5rem minmax(8rem,0.8fr) minmax(9rem,1.1fr) minmax(12rem,1.8fr) 6rem'

const HATE_SORTS: FindingsSort[] = ['source', 'category', 'time_desc', 'time_asc']

interface Props {
  collection: string
  filter: FindingsFilter
  onFilterChange: (patch: Partial<FindingsFilter>) => void
  reportDedupeKeys?: Set<string>
  className?: string
}

function locationParts(r: HateSpeechRow, t: (key: keyof Strings, vars?: Record<string, string | number>) => string): string {
  const parts: string[] = []
  if (r.page_label) parts.push(t('common.loc_page', { page: r.page_label }))
  else if (r.page !== null && r.page !== undefined) parts.push(t('common.loc_page', { page: r.page }))
  if (r.row !== null && r.row !== undefined) parts.push(t('common.loc_row', { row: r.row }))
  return parts.join(', ')
}

/**
 * One flagged chunk rendered as a table row. The former accordion's hidden
 * reason and reference metadata are shown inline in a single Metadata
 * column — a clamped reason block above curated metadata pills. Confidence
 * and chunk id remain protocol data (CSV export, report snapshots) but are
 * not surfaced in this display cell.
 */
function HateSpeechTableRow({
  row,
  index,
  reportDedupeKeys,
  searchTerm
}: {
  row: HateSpeechRow
  index: number
  reportDedupeKeys?: Set<string>
  searchTerm: string
}) {
  const i18n = useT()
  const marked = [searchTerm]
  const chunkText = chunkTextOf(row)
  const translatableText = translatableTextOf(row)
  // The shared store, not row state: the same translation must reach a
  // hand-added snapshot and "Add all" alike, and survive an unmount.
  const translation = useTranslationsStore((s) => s.byText[translatableText])
  const reportItem = hateSpeechSnapshot(row, translation)
  const inReport = reportDedupeKeys?.has(reportItem.dedupe_key) ?? false
  // The thumbnail shows the picture; the pill says the verdict was judged from
  // its description, tags and printed words.
  const pills = [
    ...(row.basis === 'image' ? [{ key: 'basis', value: i18n('hate.basis_image') }] : []),
    ...referenceMetadataPills(row.reference_metadata, i18n)
  ]
  const translationState = useTranslatable(translatableText)
  const source = row.source_ref ?? row.filename ?? i18n('common.unknown_source')
  const location = locationParts(row, i18n)
  const category = hateCategoryLabel((row.category ?? 'unknown').trim(), i18n)
  const reason = (row.reason ?? '').trim()

  return (
    <div
      className="group grid items-start gap-3 border-b border-border px-3 py-2.5 text-sm hover:bg-muted/40"
      style={{ gridTemplateColumns: HATE_GRID }}
      data-testid="hate-speech-row"
    >
      <div className="text-xs text-muted-foreground tabular-nums pt-0.5">{index}</div>
      <div className="text-xs font-medium uppercase break-words pt-0.5">{category}</div>
      <div className="min-w-0 space-y-0.5">
        <div className="flex items-start gap-1">
          <span className="min-w-0 flex-1 break-words">
            <Highlighted text={source} terms={marked} />
          </span>
          <SourcePreviewAction fileHash={row.file_hash} filename={row.filename} />
        </div>
        {location && <div className="text-xs text-muted-foreground">{location}</div>}
        <EvidenceThumbnail imageId={row.image_id} fileHash={row.file_hash} filename={row.filename} />
      </div>
      <div className="min-w-0 space-y-1.5">
        {reason && (
          <ClampedText length={reason.length} startExpanded={matchIsClamped(reason, searchTerm)}>
            <Highlighted text={reason} terms={marked} />
          </ClampedText>
        )}
        {reason && pills.length > 0 && <div className="border-t border-border" />}
        <MetadataPills items={pills} />
        {!reason && pills.length === 0 && (
          <span className="text-xs text-muted-foreground">—</span>
        )}
      </div>
      <div className="min-w-0">
        {hasImageParts(row) ? (
          <ImageTextParts
            parts={row}
            ocrTranslation={translationState.translation}
            renderText={(text) => <Highlighted text={text} terms={marked} />}
            searchTerm={searchTerm}
          />
        ) : chunkText ? (
          <>
            {translationState.shown && (
              <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                {i18n('common.translation')}
              </div>
            )}
            <ClampedText
              length={(translationState.translation ?? chunkText).length}
              startExpanded={translationState.translation == null && matchIsClamped(chunkText, searchTerm)}
            >
              {translationState.translation ?? <Highlighted text={chunkText} terms={marked} />}
            </ClampedText>
          </>
        ) : (
          <span className="text-xs text-muted-foreground">{i18n('common.chunk_text_unavailable')}</span>
        )}
        {translationState.failed && (
          <div className="mt-1 text-[11px] text-muted-foreground">{i18n('common.translation_unavailable')}</div>
        )}
        {translationState.sameLanguage && (
          <div className="mt-1 text-[11px] text-muted-foreground">{i18n('common.translation_same_language')}</div>
        )}
      </div>
      <div className="flex items-center justify-end gap-1">
        {translatableText && (
          <TranslateToggle
            shown={translationState.shown}
            busy={translationState.busy}
            onClick={translationState.toggle}
          />
        )}
        {reportDedupeKeys && <AddToReportButton item={reportItem} inReport={inReport} />}
      </div>
    </div>
  )
}

/**
 * The collection's hate-speech findings: how they spread over the categories,
 * and each flagged chunk as a row with its secondary fields in one Metadata
 * column.
 */
export function HateSpeechTable({ collection, filter, onFilterChange, reportDedupeKeys, className }: Props) {
  const t = useT()
  const scope = useActiveCollection()
  const source = useMemo<FindingsSource<HateSpeechRow>>(
    () => ({
      key: ['hate', scope, collection],
      fetchPage: (params) => getHateSpeechPage({ ...params, collection }),
      fetchFacets: (params) => getHateSpeechFacets({ ...params, collection })
    }),
    [scope, collection]
  )

  return (
    <FindingsSection
      source={source}
      filter={filter}
      onFilterChange={onFilterChange}
      sorts={HATE_SORTS}
      caption={({ matched, total }, filtered) =>
        filtered
          ? t('hate.count_filtered', { count: matched, total })
          : t(total === 1 ? 'hate.count_one' : 'hate.count_other', { count: total })
      }
      overview={({ categories }) => (
        <FacetChips
          label={t('hate.col_category')}
          allLabel={t('entities.category_all')}
          allCount={categories.reduce((sum, { count }) => sum + count, 0)}
          options={categories.map(({ category, count }) => ({
            value: category,
            label: hateCategoryLabel(category, t),
            count
          }))}
          value={filter.category}
          onChange={(category) => onFilterChange({ category })}
        />
      )}
      columns={
        <div
          className="grid gap-3 px-3 py-2 bg-muted border-b border-border text-[11px] uppercase tracking-wide text-muted-foreground"
          style={{ gridTemplateColumns: HATE_GRID }}
        >
          <span>#</span>
          <span>{t('hate.col_category')}</span>
          <span>{t('common.col_source')}</span>
          <span>{t('common.col_metadata')}</span>
          <span>{t('common.col_text')}</span>
          <span className="text-right">{t('common.col_report')}</span>
        </div>
      }
      renderRow={(row, index) => (
        <HateSpeechTableRow row={row} index={index} reportDedupeKeys={reportDedupeKeys} searchTerm={filter.q} />
      )}
      dedupePrefix="hate:"
      reportKeys={reportDedupeKeys}
      textOf={translatableTextOf}
      toItem={(row) => hateSpeechSnapshot(row, storedTranslation(translatableTextOf(row)))}
      csv={{
        path: (params) => csvExportPath(collection, 'hate-speech', params),
        filename: `${collection}-hate-speech.csv`
      }}
      loadingLabel={t('hate.loading')}
      emptyLabel={t('hate.empty')}
      testId="hate-speech-scroll"
      className={className}
    />
  )
}
