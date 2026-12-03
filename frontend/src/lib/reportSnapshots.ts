import type {
  Analysis,
  AnalysisSummary,
  ChatFinalEvent,
  HateSpeechRow,
  NerSourceRow,
  ReportItemInput,
  Source
} from '@/api/types'
import type { TopicsOverview } from '@/api/topics'
import type { TranslationPayload } from '@/hooks/useTranslatable'

/**
 * Pure builders that turn a view's already-loaded artifact data into a
 * `ReportItemInput` (artifact type + type-prefixed dedupe key + frozen
 * snapshot). Snapshots carry everything the server renderers need, so adding
 * an item needs no extra round-trip and the report is immune to re-ingestion.
 */

/**
 * The canonical text of a finding row: what a text finding displays, and what
 * its Translate control sends (see `translatableTextOf`).
 */
export function chunkTextOf(row: { chunk_text?: string | null; text?: string | null }): string {
  return (row.chunk_text ?? row.text ?? '').trim()
}

/** An image finding's printed words, description and tags, as the API keeps them apart. */
export interface ImageParts {
  ocr_text?: string | null
  image_description?: string | null
  image_tags?: string[] | null
}

/** True when a finding row or frozen snapshot carries an image's parts apart. */
export function hasImageParts(row: ImageParts): boolean {
  return Boolean(row.ocr_text?.trim() || row.image_description?.trim() || row.image_tags?.some((tag) => tag.trim()))
}

/**
 * The text a finding's Translate control sends. One derivation shared by the
 * translate POST, the store key and the "Add all" lookup, so a translation is
 * always found under the key the row filed it under. An image's description
 * and tags are docint's own words, written in `RESPONSE_LANGUAGE`, so only its
 * printed words are sent — and an image with none has nothing to translate.
 */
export function translatableTextOf(
  row: { chunk_text?: string | null; text?: string | null } & ImageParts
): string {
  return hasImageParts(row) ? (row.ocr_text ?? '').trim() : chunkTextOf(row)
}

/** The image parts a snapshot freezes; absent keys keep a text finding's snapshot byte-identical. */
function imagePartsOf(row: ImageParts): ImageParts {
  return {
    ...(row.ocr_text ? { ocr_text: row.ocr_text } : {}),
    ...(row.image_description ? { image_description: row.image_description } : {}),
    ...(row.image_tags?.length ? { image_tags: row.image_tags } : {})
  }
}

export function chatAnswerSnapshot(params: {
  sessionId: string
  turnIdx: number
  userText: string
  modelResponse: string
  reasoning?: string | null
  sources?: Source[]
}): ReportItemInput {
  return {
    artifact_type: 'chat_answer',
    dedupe_key: `chat:${params.sessionId}:${params.turnIdx}`,
    snapshot: {
      session_id: params.sessionId,
      turn_idx: params.turnIdx,
      user_text: params.userText,
      model_response: params.modelResponse,
      reasoning: params.reasoning ?? null,
      sources: (params.sources ?? []).map((s) => ({
        filename: s.filename,
        page: s.page ?? null,
        row: s.row ?? null,
        score: s.score ?? null,
        text: s.text ?? s.preview_text ?? '',
        reference_metadata: s.reference_metadata ?? null,
        // Image identity rides along so the server can freeze the source's
        // thumbnail into the snapshot at add-time (and file_hash as cheap
        // provenance). Conditional like `translation`: absent keys keep old
        // snapshots byte-identical.
        ...(s.image_id ? { image_id: s.image_id, image_collection: s.image_collection ?? null } : {}),
        ...(s.file_hash ? { file_hash: s.file_hash } : {}),
        // The number the generator cited this snippet by. Exports print it
        // beside the source and under its figure, so a reader can tell which
        // of several images the answer's [2] meant. Absent for sources that
        // never reached the prompt — a positional number invented here would
        // contradict the answer's own markers.
        ...(typeof s.citation_index === 'number' ? { citation_index: s.citation_index } : {})
      }))
    }
  }
}

/**
 * The part of a chat turn its report items are built from. Structural, so this
 * module needs no component: the transcript's `ChatTurnData` satisfies it.
 */
export interface ReportableTurn {
  user: string
  assistant: string
  done: boolean
  error?: string | null
  /** Set on a stateless turn, which names itself for the report (see `ChatTurnData`). */
  unsavedId?: string
  meta: Pick<ChatFinalEvent, 'sources' | 'analyses'> | null
}

/**
 * The sources an answer shows, and so the ones its report item freezes.
 *
 * Image-only ingests emit a text source plus an image source for the same file;
 * the image source often lacks `file_hash`, so its preview link 404s. Only those
 * broken-preview duplicates are dropped: every other distinct chunk stays, so a
 * multi-reference answer keeps all its citations (transcript segments and
 * multi-page PDFs share a filename but point at different chunks).
 *
 * @param sources - The turn's sources as the answer arrived with them.
 * @returns The sources without broken-preview duplicates, in their order.
 */
export function dedupeSources(sources: Source[]): Source[] {
  const filenameHasResolvableSibling = new Set<string>()
  for (const s of sources) {
    if (s.file_hash && s.filename) filenameHasResolvableSibling.add(s.filename)
  }
  const seen = new Set<string>()
  const out: Source[] = []
  for (const s of sources) {
    if (!s.file_hash && s.filename && filenameHasResolvableSibling.has(s.filename)) {
      continue
    }
    // Filename + page/row + a text-prefix fingerprint: plain-text files have no page/row at all.
    const key = [s.filename ?? '', s.page ?? '', s.row ?? '', (s.text ?? s.preview_text ?? '').slice(0, 120)].join('|')
    if (seen.has(key)) continue
    seen.add(key)
    out.push(s)
  }
  return out
}

/**
 * The analyses a turn kept: in full from its final frame, as summaries from its history.
 *
 * @param turn - The turn.
 * @returns Its analyses, a malformed entry left out; none when the turn carries no list.
 */
export function turnAnalyses(turn: Pick<ReportableTurn, 'meta'>): Array<Analysis | AnalysisSummary> {
  const analyses = turn.meta?.analyses
  if (!Array.isArray(analyses)) return []
  return analyses.filter((entry) => typeof entry === 'object' && entry !== null && typeof entry.id === 'string')
}

/**
 * One chat answer as a report item, or `null` when it cannot be one.
 *
 * The single rule behind both the per-answer toggle and "add the whole chat",
 * so the two can never disagree on a dedupe key or a snapshot.
 *
 * @param turn - The turn.
 * @param sessionId - The session the turn was saved in; ignored for a stateless turn.
 * @param turnIdx - The turn's position in the transcript.
 * @returns The item, or `null` for an unfinished, failed or empty turn, or one with no session.
 */
export function chatAnswerItem(
  turn: ReportableTurn,
  sessionId: string | undefined,
  turnIdx: number | undefined
): ReportItemInput | null {
  const reportSessionId = turn.unsavedId ? `stateless-${turn.unsavedId}` : sessionId
  // A failed turn is never saved: after a reload the next saved answer takes its index, and so its report key.
  if (!turn.done || turn.error || !turn.assistant || !reportSessionId || turnIdx == null) return null
  return chatAnswerSnapshot({
    sessionId: reportSessionId,
    turnIdx,
    userText: turn.user,
    modelResponse: turn.assistant,
    sources: dedupeSources(turn.meta?.sources ?? [])
  })
}

/**
 * A whole chat as report items: each answer followed by the analyses it kept, in transcript order.
 *
 * @param turns - The transcript.
 * @param sessionIdOf - The session a turn was saved in, by the rule the transcript passes to each turn.
 * @returns The items, skipping answers that cannot be one (see `chatAnswerItem`).
 */
export function chatReportItems<Turn extends ReportableTurn>(
  turns: Turn[],
  sessionIdOf: (turn: Turn) => string | undefined
): ReportItemInput[] {
  const items: ReportItemInput[] = []
  turns.forEach((turn, turnIdx) => {
    const answer = chatAnswerItem(turn, sessionIdOf(turn), turnIdx)
    if (answer) items.push(answer)
    for (const entry of turnAnalyses(turn)) items.push(analysisReportItem(entry.id))
  })
  return items
}

export function entityFindingSnapshot(
  row: NerSourceRow,
  entityLabel: string,
  translation?: { text: string; target_lang: string; model: string }
): ReportItemInput {
  const chunkId = row.chunk_id ?? ''
  return {
    artifact_type: 'entity_finding',
    dedupe_key: `entity:${chunkId}`,
    snapshot: {
      chunk_id: chunkId,
      entity_label: entityLabel,
      chunk_text: row.chunk_text ?? row.text ?? '',
      filename: row.filename ?? '',
      page: row.page ?? null,
      row: row.row ?? null,
      score: row.score ?? null,
      entities: (row.entities ?? []).map((e) => ({ text: e.text, type: e.type, score: e.score ?? null })),
      reference_metadata: row.reference_metadata ?? null,
      ...(row.image_id ? { image_id: row.image_id } : {}),
      ...imagePartsOf(row),
      ...(translation ? { translation } : {})
    }
  }
}

/**
 * An analysis as a report item: its id alone. The server builds the snapshot from the stored row,
 * so nothing else the browser holds of it is sent.
 *
 * @param id - The analysis's id.
 * @returns The report item.
 */
export function analysisReportItem(id: string): ReportItemInput {
  return { artifact_type: 'analysis', dedupe_key: `analysis:${id}`, snapshot: { analysis_id: id } }
}

export function summarySnapshot(params: { collection: string; text: string }): ReportItemInput {
  return {
    artifact_type: 'summary',
    dedupe_key: `summary:${params.collection}`,
    snapshot: { collection: params.collection, text: params.text }
  }
}

/** Keywords a topic carries into a report: the ones its row shows. */
const REPORT_TOPIC_KEYWORDS = 5

/**
 * The active run's topics as one report item: every topic's label, counts,
 * leading keywords and summary, largest first, as the Topics tab lists them.
 * One per report like the summary, so a rebuilt run is added again by
 * removing the old item first.
 *
 * @param params.collection - The logical collection the run belongs to.
 * @param params.overview - The run as `GET /collections/{name}/topics` returned it.
 * @returns The report item.
 */
export function topicsSnapshot(params: { collection: string; overview: TopicsOverview }): ReportItemInput {
  const { collection, overview } = params
  return {
    artifact_type: 'topics',
    dedupe_key: `topics:${collection}`,
    snapshot: {
      collection,
      run_id: overview.run_id,
      run_updated_at: overview.updated_at,
      coverage: { total: overview.coverage.total, assigned: overview.coverage.assigned },
      topics: overview.topics.map((topic) => ({
        id: topic.id,
        label: topic.label,
        keywords: topic.keywords.slice(0, REPORT_TOPIC_KEYWORDS).map(([word]) => word),
        size: topic.size,
        share: topic.share,
        description: topic.description
      }))
    }
  }
}

export function hateSpeechSnapshot(row: HateSpeechRow, translation?: TranslationPayload): ReportItemInput {
  const chunkId = row.chunk_id ?? ''
  return {
    artifact_type: 'hate_speech_finding',
    dedupe_key: `hate:${chunkId}`,
    snapshot: {
      chunk_id: chunkId,
      category: row.category ?? '',
      confidence: row.confidence ?? '',
      reason: row.reason ?? '',
      chunk_text: row.chunk_text ?? row.text ?? '',
      filename: row.filename ?? row.source_ref ?? '',
      page: row.page ?? null,
      row: row.row ?? null,
      reference_metadata: row.reference_metadata ?? null,
      ...(row.image_id ? { image_id: row.image_id } : {}),
      ...(row.basis ? { basis: row.basis } : {}),
      ...imagePartsOf(row),
      ...(translation ? { translation } : {})
    }
  }
}
