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
import { MetadataLine } from '@/components/common/MetadataLine'
import { EvidenceThumbnail } from '@/components/common/EvidenceThumbnail'
import { SourcePreviewAction } from '@/components/common/SourcePreviewAction'
import { hateSpeechSnapshot, translatableTextOf } from '@/lib/reportSnapshots'
import { useLang, useT } from '@/i18n/LanguageContext'
import type { Strings } from '@/i18n'
import type { FindingsFilter, FindingsSource } from '@/lib/findings'
import { hateCategoryLabel } from '@/lib/hateCategoryLabel'
import { FacetChips } from './FacetChips'
import { FindingLayout } from './FindingLayout'
import { FindingsSection } from './FindingsSection'
import { FindingText } from './FindingText'

export type { HateSpeechRow }

const HATE_SORTS: FindingsSort[] = ['source', 'time_desc', 'time_asc', 'category']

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
 * One flagged passage: its category and place, the text, and the reason it was
 * flagged for, which a reader needs to judge it. Confidence and chunk id remain
 * protocol data (CSV export, report snapshots) and are not shown.
 */
function HateSpeechTableRow({
  row,
  grouped,
  reportDedupeKeys,
  searchTerm
}: {
  row: HateSpeechRow
  /** Its document is named above it, so the row leaves the file's name out. */
  grouped: boolean
  reportDedupeKeys?: Set<string>
  searchTerm: string
}) {
  const i18n = useT()
  const lang = useLang()
  const marked = [searchTerm]
  const translatableText = translatableTextOf(row)
  // The shared store, not row state: the same translation must reach a
  // hand-added snapshot and "Add all" alike, and survive an unmount.
  const translation = useTranslationsStore((s) => s.byText[translatableText])
  const reportItem = hateSpeechSnapshot(row, translation)
  const inReport = reportDedupeKeys?.has(reportItem.dedupe_key) ?? false
  // The thumbnail shows the picture; this says the verdict was judged from
  // its description, tags and printed words.
  const metadata = [
    ...(row.basis === 'image' ? [{ key: 'basis', value: i18n('hate.basis_image') }] : []),
    ...referenceMetadataPills(row.reference_metadata, i18n, lang)
  ]
  const translationState = useTranslatable(translatableText)
  // The name the document's heading and filter show, not the path it was read from.
  const source = row.filename || row.source_ref || i18n('common.unknown_source')
  const location = locationParts(row, i18n)
  const category = hateCategoryLabel((row.category ?? 'unknown').trim(), i18n)
  const reason = (row.reason ?? '').trim()

  return (
    <FindingLayout
      testId="hate-speech-row"
      label={[category, source, location].filter(Boolean).join(', ')}
      inReport={inReport}
      grouped={grouped}
      where={
        <>
          <div className="break-words font-medium">{category}</div>
          {!grouped && (
            <div className="flex items-start gap-1">
              <span className="min-w-0 break-words">
                <Highlighted text={source} terms={marked} />
              </span>
              <SourcePreviewAction fileHash={row.file_hash} filename={row.filename} className="-my-1" />
            </div>
          )}
          {location && <div className="text-xs text-muted-foreground">{location}</div>}
          <EvidenceThumbnail imageId={row.image_id} fileHash={row.file_hash} filename={row.filename} />
        </>
      }
      text={<FindingText row={row} terms={marked} searchTerm={searchTerm} translation={translationState} />}
      aside={
        <>
          {reason && (
            // Told from the passage by its slant; its name is for a screen reader only.
            <div>
              <div className="sr-only">{i18n('hate.reason')}</div>
              <ClampedText length={reason.length} startExpanded={matchIsClamped(reason, searchTerm)}>
                <span className="italic">
                  <Highlighted text={reason} terms={marked} />
                </span>
              </ClampedText>
            </div>
          )}
          <MetadataLine items={metadata} />
        </>
      }
      actions={
        <>
          {translatableText && (
            <TranslateToggle
              shown={translationState.shown}
              busy={translationState.busy}
              onClick={translationState.toggle}
            />
          )}
          {reportDedupeKeys && <AddToReportButton item={reportItem} inReport={inReport} quiet />}
        </>
      }
    />
  )
}

/**
 * The collection's hate-speech findings: how they spread over the categories,
 * and each flagged passage with the reason given for it.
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
      renderRow={(row, grouped) => (
        <HateSpeechTableRow row={row} grouped={grouped} reportDedupeKeys={reportDedupeKeys} searchTerm={filter.q} />
      )}
      dedupePrefix="hate:"
      reportKeys={reportDedupeKeys}
      textOf={translatableTextOf}
      toItem={(row) => hateSpeechSnapshot(row, storedTranslation(translatableTextOf(row)))}
      csv={{
        path: (params) => csvExportPath(collection, 'hate-speech', params),
        filename: `${collection}-hate-speech.csv`
      }}
      emptyLabel={t('hate.empty')}
      testId="hate-speech-scroll"
      className={className}
    />
  )
}
