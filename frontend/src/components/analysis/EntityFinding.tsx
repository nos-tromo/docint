import type { NerSourceRow } from '@/api/types'
import { referenceMetadataPills, type MetadataPillItem } from '@/lib/referenceMetadata'
import { AddToReportButton } from '@/components/report/AddToReportButton'
import { useTranslatable } from '@/hooks/useTranslatable'
import { useTranslationsStore } from '@/stores/translations'
import { TranslateToggle } from '@/components/common/TranslateToggle'
import { Highlighted } from '@/components/common/Highlighted'
import { MetadataLine } from '@/components/common/MetadataLine'
import { EvidenceThumbnail } from '@/components/common/EvidenceThumbnail'
import { SourcePreviewAction } from '@/components/common/SourcePreviewAction'
import { entityTypeLabel } from '@/lib/entityTypeLabel'
import { entityFindingSnapshot, translatableTextOf } from '@/lib/reportSnapshots'
import { useLang, useT } from '@/i18n/LanguageContext'
import { FindingLayout } from './FindingLayout'
import { FindingText } from './FindingText'

interface Props {
  source: NerSourceRow
  /** Its document is named above it, so the row leaves the file's name out. */
  grouped?: boolean
  // Lowercase text candidates that identify the picked entity (and its
  // variants); used both for chunk filtering and to highlight matched
  // mentions inside the chunk body.
  highlightTerms: string[]
  selectedTypeLower?: string
  /** The picked entity's name as the table's heading gives it. */
  selectedText?: string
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
 * One passage an entity appears in: its place, the text with the entity
 * marked, and what is known about where it came from. Opaque ids and the
 * retrieval score stay in the CSV export and report snapshots.
 */
export function EntityFinding({
  source,
  grouped = false,
  highlightTerms,
  selectedTypeLower,
  selectedText,
  entityLabel,
  reportDedupeKeys,
  searchTerm = ''
}: Props) {
  const t = useT()
  const lang = useLang()
  const translatableText = translatableTextOf(source)
  // The shared store, not row state: the same translation must reach a
  // hand-added snapshot and "Add all" alike, and survive an unmount.
  const translation = useTranslationsStore((s) => s.byText[translatableText])
  const reportItem = entityLabel != null ? entityFindingSnapshot(source, entityLabel, translation) : null
  const inReport = reportItem != null && (reportDedupeKeys?.has(reportItem.dedupe_key) ?? false)
  const translationState = useTranslatable(translatableText)
  // A pill has to add to the heading: another spelling, or how often it occurs.
  const heading = selectedText?.trim().toLowerCase()
  const mentions = matchedMentions(source, highlightTerms, selectedTypeLower).filter(
    (mention) => mention.count > 1 || mention.text.toLowerCase() !== heading
  )
  const locParts: string[] = []
  if (source.page !== null && source.page !== undefined) {
    locParts.push(t('common.loc_page', { page: source.page }))
  }
  if (source.row !== null && source.row !== undefined) {
    locParts.push(t('common.loc_row', { row: source.row }))
  }
  const location = locParts.join(', ')
  const filename = source.filename || t('common.unknown_source')

  const metadata: MetadataPillItem[] = []
  if (source.filetype) metadata.push({ key: 'filetype', value: String(source.filetype) })
  if (source.source) metadata.push({ key: 'reader', value: String(source.source) })
  metadata.push(...referenceMetadataPills(source.reference_metadata, t, lang))

  return (
    <FindingLayout
      testId="entity-finding-row"
      label={[filename, location].filter(Boolean).join(', ')}
      inReport={inReport}
      grouped={grouped}
      where={
        <>
          {!grouped && (
            <div className="flex items-start gap-1 font-medium">
              <span className="min-w-0 break-words">
                <Highlighted text={filename} terms={[searchTerm]} />
              </span>
              <SourcePreviewAction fileHash={source.file_hash} filename={source.filename} className="-my-1" />
            </div>
          )}
          {location && <div className="text-xs leading-6 text-muted-foreground">{location}</div>}
          <EvidenceThumbnail imageId={source.image_id} fileHash={source.file_hash} filename={source.filename} />
        </>
      }
      text={
        <FindingText
          row={source}
          terms={[...highlightTerms, searchTerm]}
          searchTerm={searchTerm}
          translation={translationState}
        />
      }
      aside={
        <>
          <MetadataLine items={metadata} />
          {mentions.length > 0 && (
            <ul className="flex flex-wrap gap-1" aria-label={t('entities.matched_mentions_aria')}>
              {mentions.map((m) => (
                <li
                  key={`${m.text}\u0000${m.type ?? ''}`}
                  className="inline-flex items-center gap-1 rounded border border-border bg-muted px-1.5 py-0.5 text-[11px]"
                >
                  <span>{m.text}</span>
                  {m.type && <span className="text-muted-foreground">· {entityTypeLabel(m.type, t)}</span>}
                  {m.count > 1 && <span className="text-muted-foreground tabular-nums">· ×{m.count}</span>}
                </li>
              ))}
            </ul>
          )}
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
          {reportItem && reportDedupeKeys && <AddToReportButton item={reportItem} inReport={inReport} emphasis />}
        </>
      }
    />
  )
}
