import type { NerSourceRow } from '@/api/types'
import { referenceMetadataPills, type MetadataPillItem } from '@/lib/referenceMetadata'
import { AddToReportButton } from '@/components/report/AddToReportButton'
import { useTranslatable } from '@/hooks/useTranslatable'
import { useTranslationsStore } from '@/stores/translations'
import { TranslateToggle } from '@/components/common/TranslateToggle'
import { ClampedText, matchIsClamped } from '@/components/common/ClampedText'
import { Highlighted } from '@/components/common/Highlighted'
import { MetadataPills } from '@/components/common/MetadataPills'
import { EvidenceThumbnail } from '@/components/common/EvidenceThumbnail'
import { ImageTextParts } from '@/components/common/ImageTextParts'
import { SourcePreviewAction } from '@/components/common/SourcePreviewAction'
import { chunkTextOf, entityFindingSnapshot, hasImageParts, translatableTextOf } from '@/lib/reportSnapshots'
import { cn } from '@/lib/cn'
import { useT } from '@/i18n/LanguageContext'

/**
 * The table's columns, shared by the header row and every finding.
 *
 * Beside the entity list the table is narrow, so the metadata moves under the
 * source there and the text keeps a readable width.
 */
export const ENTITY_FINDING_GRID =
  'grid gap-x-3 grid-cols-[2rem_minmax(0,1fr)_minmax(0,1.7fr)_4.5rem] ' +
  '@3xl:grid-cols-[2.5rem_minmax(9rem,0.9fr)_minmax(10rem,1.1fr)_minmax(12rem,2fr)_6rem]'

interface Props {
  index: number
  source: NerSourceRow
  // Lowercase text candidates that identify the picked entity (and its
  // variants); used both for chunk filtering and to highlight matched
  // mentions inside the chunk body.
  highlightTerms: string[]
  selectedTypeLower?: string
  // Report-builder context. When `reportDedupeKeys` is provided (the row is
  // rendered inside a report-aware view), an "Add to report" control shows and
  // `entityLabel` becomes the report's entity column for this chunk.
  entityLabel?: string
  reportDedupeKeys?: Set<string>
  /** What was searched for in the findings, marked alongside the entity. */
  searchTerm?: string
}

interface Mention {
  text: string
  type: string
  count: number
}

/**
 * Collect the entity mentions of this chunk that match the picked entity,
 * collapsed to one entry per distinct surface+type with an occurrence count.
 *
 * A chunk naming the same entity four times used to render four identical
 * pills; the count carries that information in one pill, and the chunk text
 * still highlights every individual occurrence.
 */
function matchedMentions(source: NerSourceRow, terms: string[], typeLower?: string): Mention[] {
  if (!source.entities) return []
  const lowerTerms = new Set(terms.map((t) => t.toLowerCase()))
  const byKey = new Map<string, Mention>()
  for (const ent of source.entities) {
    const raw = (ent.text ?? '').trim()
    const txt = raw.toLowerCase()
    if (!txt) continue
    // Exclude only when both the requested type and the candidate type are
    // non-empty AND they disagree. Mirrors sourceContainsEntity's intent.
    const candType = (ent.type ?? '').toLowerCase()
    if (typeLower && candType && candType !== typeLower) continue
    if (!lowerTerms.has(txt)) continue
    const key = `${txt}\u0000${candType}`
    const seen = byKey.get(key)
    if (seen) {
      seen.count += 1
    } else {
      // First occurrence wins the display casing, as it does in the chunk text.
      byKey.set(key, { text: raw, type: ent.type ?? '', count: 1 })
    }
  }
  return [...byKey.values()]
}

/**
 * One finding (chunk) rendered as a table row. Locator and reference-metadata
 * fields render as a curated pill list in a single "Metadata" cell (opaque IDs
 * like chunk id and file hash are display-dropped but remain in CSV export
 * and report snapshots), so a long entity's findings are scannable without
 * expanding each one. Only the (optionally long) chunk text stays behind a
 * per-row "Show more" toggle.
 */
export function EntityFinding({
  index,
  source,
  highlightTerms,
  selectedTypeLower,
  entityLabel,
  reportDedupeKeys,
  searchTerm = ''
}: Props) {
  const t = useT()
  const marked = [...highlightTerms, searchTerm]
  const chunkText = chunkTextOf(source)
  const translatableText = translatableTextOf(source)
  // The shared store, not row state: the same translation must reach a
  // hand-added snapshot and "Add all" alike, and survive an unmount.
  const translation = useTranslationsStore((s) => s.byText[translatableText])
  const reportItem = entityLabel != null ? entityFindingSnapshot(source, entityLabel, translation) : null
  const inReport = reportItem != null && (reportDedupeKeys?.has(reportItem.dedupe_key) ?? false)
  const translationState = useTranslatable(translatableText)
  const mentions = matchedMentions(source, highlightTerms, selectedTypeLower)
  const locParts: string[] = []
  if (source.page !== null && source.page !== undefined) {
    locParts.push(t('common.loc_page', { page: source.page }))
  }
  if (source.row !== null && source.row !== undefined) {
    locParts.push(t('common.loc_row', { row: source.row }))
  }

  // The retrieval score stays in exports and report snapshots, not in the UI.
  const pills: MetadataPillItem[] = []
  if (source.filetype) pills.push({ key: 'filetype', value: String(source.filetype) })
  if (source.source) pills.push({ key: 'reader', value: String(source.source) })
  pills.push(...referenceMetadataPills(source.reference_metadata, t))

  return (
    <div
      className={cn(
        ENTITY_FINDING_GRID,
        'group grid-rows-[auto_1fr] items-start gap-y-2 @3xl:grid-rows-none border-b border-border px-3 py-2.5 text-sm hover:bg-muted/40'
      )}
      data-testid="entity-finding-row"
    >
      <div className="text-xs text-muted-foreground tabular-nums pt-0.5">{index}</div>

      <div className="min-w-0 space-y-1">
        <div className="font-medium break-words">
          <Highlighted text={source.filename || t('common.unknown_source')} terms={[searchTerm]} />
        </div>
        <div className="flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
          {locParts.join(', ')}
          <SourcePreviewAction fileHash={source.file_hash} filename={source.filename} />
        </div>
        <EvidenceThumbnail
          imageId={source.image_id}
          fileHash={source.file_hash}
          filename={source.filename}
        />
      </div>

      <div className="min-w-0 space-y-1.5 [grid-area:2/2/3/3] @3xl:[grid-area:auto]">
        {pills.length > 0 ? (
          <MetadataPills items={pills} />
        ) : (
          <span className="text-xs text-muted-foreground">—</span>
        )}
        {mentions.length > 0 && (
          <ul className="flex flex-wrap gap-1" aria-label={t('entities.matched_mentions_aria')}>
            {mentions.map((m) => (
              <li
                key={`${m.text}\u0000${m.type ?? ''}`}
                className="inline-flex items-center gap-1 rounded border border-border bg-muted px-1.5 py-0.5 text-[11px]"
              >
                <span>{m.text}</span>
                {m.type && <span className="text-muted-foreground">· {m.type}</span>}
                {m.count > 1 && (
                  <span className="text-muted-foreground tabular-nums">· ×{m.count}</span>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="min-w-0 [grid-area:1/3/3/4] @3xl:[grid-area:auto]">
        {hasImageParts(source) ? (
          <ImageTextParts
            parts={source}
            ocrTranslation={translationState.translation}
            renderText={(text) => <Highlighted text={text} terms={marked} />}
            searchTerm={searchTerm}
          />
        ) : chunkText ? (
          <>
            {translationState.shown && (
              <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                {t('common.translation')}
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
          <span className="text-xs text-muted-foreground">{t('common.chunk_text_unavailable')}</span>
        )}
        {translationState.failed && (
          <div className="mt-1 text-[11px] text-muted-foreground">{t('common.translation_unavailable')}</div>
        )}
        {translationState.sameLanguage && (
          <div className="mt-1 text-[11px] text-muted-foreground">{t('common.translation_same_language')}</div>
        )}
      </div>

      <div className="flex items-center justify-end gap-1 [grid-area:1/4/2/5] @3xl:[grid-area:auto]">
        {translatableText && (
          <TranslateToggle
            shown={translationState.shown}
            busy={translationState.busy}
            onClick={translationState.toggle}
          />
        )}
        {reportItem && reportDedupeKeys && <AddToReportButton item={reportItem} inReport={inReport} />}
      </div>
    </div>
  )
}
