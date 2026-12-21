export interface Source {
  // Node id of the chunk the source came from (docint/core/rag.py::
  // _source_from_payload). Optional because payloads that carry no node id
  // and no chunk id — image matches, synthesized rows — have no identity.
  id?: string
  // Reader-assigned chunk id, present for readers that mint one (page-level
  // PDF chunks). Preferred over `id` when displaying a citation identity.
  chunk_id?: string
  // The number the generator saw this snippet under, stamped server-side
  // (docint/core/rag.py::CitationNumberingPostprocessor) so the answer's
  // "source 3" and this card are the same chunk. Never derive it from the
  // card's position: the list is deduped and image matches are appended
  // after generation. Absent for sources that never reached the prompt.
  citation_index?: number
  file_hash?: string
  filename: string
  filetype?: string | null
  source?: string | null
  page?: number | null
  row?: number | null
  score?: number | null
  text?: string
  preview_text?: string
  reference_metadata?: ReferenceMetadata
  entities?: Entity[]
  relations?: Relation[]
  ner?: { entities?: Entity[]; relations?: Relation[] }
  // Image identity, present when the source is an `_images` companion point
  // (or a main-collection image document): the content hash, the companion
  // collection it lives in, and where on the page a PDF figure sat. Carried
  // into report snapshots so the server can freeze the thumbnail at add-time.
  image_id?: string
  image_collection?: string
  bbox?: Record<string, number>
  preview_url?: string
  document_url?: string
}

export interface Entity {
  text: string
  type: string
  count?: number
  variants?: string[]
}

export interface Relation {
  subject: string
  predicate: string
  object: string
  count?: number
}

export interface ValidationFields {
  validation_checked?: boolean
  validation_mismatch?: boolean
  validation_reason?: string | null
}

/** How a chat turn was answered. */
export type AnswerMode = 'lookup' | 'assessment'

/**
 * What one step of an agent turn did: a tool the model called, or `note`, the
 * text it wrote before calling tools. `seed` is a scoped turn's pinned passages;
 * `carried` is the passages a follow-up's earlier answers cite; `answer` exists
 * only in trails of the assessment turns that came before.
 */
export type AgentAction =
  | 'seed'
  | 'carried'
  | 'search'
  | 'answer'
  | 'note'
  | 'search_images'
  | 'keyframes'
  | 'read'
  | 'keyword'
  | 'topics'
  | 'run_python'

/** One step of an agent turn, streamed as an `{agent}` frame. */
export interface AgentStep {
  step: number
  action: AgentAction
  /**
   * The search's words, the image search's cues or the keyword check's words; the
   * clip, with ` #n` when one frame was asked for; the passage number read; the topic
   * read (`T12`); the title a `run_python` run was given, empty for none; or the note's
   * text. Empty for `seed`, `carried`, `answer` and a listing of the topics.
   */
  detail: string
  found: number
  /** The field a keyword check matched (`text`, `author`, `network` or `uuid`). */
  field?: string
  /** The chunks a keyword check counted: absent from a live frame when the count failed, `null` in a stored trail. */
  matches?: number | null
  /** The chunks a keyword check could not reach, outside the keyword index; absent when it reached them all. */
  unchecked?: number
}

/**
 * Why an agent turn's research stopped short or fell back, or `answer_cut` when the endpoint cut
 * the answer at its length limit. Protocol tokens, never prose.
 */
export type AgentReason =
  | 'tools_unavailable'
  | 'round_budget'
  | 'time_budget'
  | 'context_budget'
  | 'idle'
  | 'research_failed'
  | 'no_evidence'
  | 'answer_cut'

/** What an agent turn did, as the final envelope and session history report it. */
export interface AgentTrail {
  steps: number
  actions: Pick<AgentStep, 'action' | 'detail' | 'found' | 'field' | 'matches' | 'unchecked'>[]
  reason: AgentReason | null
  /**
   * `plain`: a lookup. An assessment: `split`, separated cleanly; `unsplit`, the
   * whole answer is labelled; `empty`, no answer text.
   */
  answer: 'plain' | 'split' | 'unsplit' | 'empty'
  /** Passages shortened to fit; only the trails of earlier assessment turns carry it. */
  shortened?: number
  /** Where an assessment's source-backed part ends; absent on a lookup. */
  evidence_chars?: number | null
}

/** One table an analysis kept: its header, at most 500 rows of cells cut to 500 characters, and how many rows and columns there were. */
export interface AnalysisTable {
  name: string
  columns: string[]
  /** How many columns the run's table had; absent on an analysis stored before it was kept. */
  column_count?: number
  rows: string[][]
  row_count: number
  truncated: boolean
}

/** One chart an analysis kept: a PNG as a data URI. */
export interface AnalysisChart {
  name: string
  data_uri: string
  bytes: number
}

/** A passage an analysis was computed from; the number is the one the answer cites it by. */
export interface AnalysisSource {
  citation_index: number
  chunk_id: string
  file_hash: string | null
  filename: string | null
  page: number | null
}

/**
 * What a `run_python` run kept: tables, charts, the code behind them and where they came from.
 * Its text fields come from sandbox output steered by retrieved passages, so they are shown as text only.
 */
export interface Analysis {
  id: string
  schema: 1
  title: string
  question: string
  code: string
  stdout: string
  tables: AnalysisTable[]
  charts: AnalysisChart[]
  provenance: {
    session_id: string
    turn_idx: number
    /** The caller's own name for the collection, set when the analysis is served. */
    collection: string | null
    sources: AnalysisSource[]
    inputs: { passages: number; keyword_checks: number; topic_listings: number }
    workbench: { job_id: string; version: string; tool: string }
    created_at: string
  }
}

/** An analysis as a session's history describes it: shapes only, its data read through `GET /sessions/{id}/analyses/{id}`. */
export interface AnalysisSummary {
  id: string
  /** From 1: the number the user sees it by, as Analysis 1. */
  index: number
  title: string | null
  tables: { name: string; columns: number; rows: number }[]
  charts: { name: string; bytes: number }[]
}

export interface ChatFinalEvent extends ValidationFields {
  status?: 'answer' | 'clarification'
  answer?: string
  /** `/stream_query`'s name for the complete answer text. */
  response?: string
  message?: string
  sources: Source[]
  /** `null` for a stateless turn: it is saved in no session. */
  session_id: string | null
  intent?: string
  confidence?: number
  tool_used?: string
  reason?: string
  retrieval_query?: string
  coverage_unit?: string
  /** `'scoped'` when the turn answered from a hand-picked chunk set. */
  retrieval_mode?: string
  /** How many chunks that scope held. */
  scoped_chunk_count?: number
  /**
   * Whether the sources went through the reranker. `applied: false` means the
   * reranker was unreachable and the sources are in raw retrieval order — a
   * degraded turn the transcript must not present as a normal one. Absent
   * when no reranker was in the loop (scoped turn, no sources).
   */
  rerank?: { applied: boolean; error?: string | null } | null
  /** `true` when this answer came from a corrective retry, not the first attempt. */
  retried?: boolean
  /** The reformulated retrieval query that retry used. */
  retry_query?: string
  /** Which evidence answered the turn. */
  retrieval_target?: RetrievalTarget
  /**
   * What a visual turn put in front of the model. `images_attached: 0` means
   * the answer came from stored captions alone because the thumbnails could
   * not be fetched — a degraded visual turn. Absent on any other target.
   */
  visual?: { images_attached: number } | null
  /** `lookup` or `assessment` on an agent turn; absent on a turn the agent loop did not answer. */
  answer_mode?: AnswerMode
  /** What an agent turn did, or why it handed a plain answer over (`tools_unavailable`). Absent otherwise. */
  agent?: AgentTrail | null
  /** The analyses a turn's `run_python` runs kept, in full; a reloaded turn carries `AnalysisSummary`s. */
  analyses?: Array<Analysis | AnalysisSummary>
}

/** A rule targets either one `field` or several `fields`; with several, it
 *  matches when any of them matches. The API rejects a rule naming neither. */
export interface MetadataFilter {
  field?: string
  fields?: string[]
  operator: string
  value?: unknown
  values?: unknown[]
}

export type RetrievalMode = 'stateless' | 'session'

/**
 * Which evidence may answer a turn. Orthogonal to `RetrievalMode`, which is
 * session routing: `all` fuses documents and imagery, `documents` drops the
 * image lane, and `visual` answers from stored imagery alone — the only
 * target that puts the pictures themselves in front of the model.
 */
export type RetrievalTarget = 'all' | 'documents' | 'visual'

export const RETRIEVAL_TARGETS: readonly RetrievalTarget[] = ['all', 'documents', 'visual'] as const

/** One chunk matching every keyword of a full-text search (`POST /search`). */
export interface SearchHit {
  /** Qdrant point id — the value a scope is written with. */
  id: string
  chunk_id?: string | null
  /** `image` hits come from the `_images` companion: their body is a caption
 *  and tags, not document prose. */
  kind?: 'text' | 'image'
  /** Document hash — lets a hit deep-link into the Inspector's source preview. */
  file_hash?: string | null
  filename?: string | null
  page?: number | null
  row?: number | null
  preview: string
  entity_types: string[]
  est_tokens: number
  /** Whether `preview` was cut short — only then is there more to expand. */
  truncated?: boolean
}

/** How much of the collection carries the `search_text` field. */
export interface SearchIndexStatus {
  indexed: boolean
  total: number
  with_search_text: number
  missing: number
  complete: boolean
}

/**
 * A search response.
 *
 * `status` is load-bearing and must never be flattened into "no results":
 * `not_indexed` means the collection was never backfilled (`make search-index`),
 * `partial` means a backfill is incomplete so the hit list is short by an
 * unknown amount, and only `ok` with an empty `hits` means "no matches".
 */
export interface SearchResult {
  status: 'ok' | 'partial' | 'not_indexed'
  hits: SearchHit[]
  total: number | null
  next_cursor: string | null
  index_status: SearchIndexStatus
}

/** Search fields the backend whitelists (mirrors SEARCH_FIELDS in
 *  docint/core/search/fields.py, same order — `text` first is the default).
 *
 *  `author` covers a name, a vanity handle and a numeric id, plus the
 *  `posting_*` copies an image or transcript carries from its parent post —
 *  one option per question the investigator actually asks, rather than one
 *  per payload key. `uuid` is exact-match only: it is the sole identifier of
 *  a single posting artifact, and every image or transcript derived from that
 *  posting carries it as `posting_uuid`, so one paste returns all of them. */
export const SEARCH_FIELDS = ['text', 'author', 'network', 'uuid'] as const
export type SearchField = (typeof SEARCH_FIELDS)[number]

export interface SearchRequest {
  question: string
  collection?: string
  metadata_filters?: MetadataFilter[]
  limit?: number
  cursor?: string
  field?: SearchField
}

/**
 * One chunk's full text (`GET /search/chunk`).
 *
 * A search hit only carries a capped preview; this is what expanding it
 * reveals. The backend answers 404 — never an empty `text` — when the chunk is
 * gone, so "missing" and "empty" can never be confused at the UI.
 */
export interface ChunkText {
  id: string
  text: string
}

/** A session's pinned scope plus what it costs against the chat budget. */
export interface ScopeResult {
  chunk_ids: string[]
  est_tokens: number
  usable_tokens: number
  /** Scoped chunks Qdrant no longer has (a re-ingest mints new point ids). */
  missing: number
}

/** A chat session's topic as the API stores it: the run it was picked from, its id and its label. */
export interface SessionTopicFocus {
  run_id: string
  topic_id: number
  label: string
}

export interface ChatRequest {
  question: string
  session_id?: string
  // Caller's logical collection (`useUiStore.selectedCollection`). The WS2
  // backend is stateless per request: `/query` and `/stream_query` owner-gate
  // and scope on this field, so concurrent users on different collections no
  // longer clobber a shared server-side "active collection". Omitted only when
  // nothing is selected yet.
  collection?: string
  metadata_filters?: MetadataFilter[]
  retrieval_mode?: RetrievalMode
  // Which evidence may answer this turn. A pinned scope outranks it.
  retrieval_target?: RetrievalTarget
  // Hand-picked chunk ids this turn must answer from. Sent with the question
  // rather than installed beforehand: the session id is minted by the first
  // turn, so a selection made before it exists has nowhere to be written —
  // pinning it afterwards left that first answer unscoped.
  scope_chunk_ids?: string[]
  // The topic "Ask in chat" opened this chat with. Sent only by the turn that
  // creates the session, which stores it on the session row; later turns leave
  // it out, so none of them can bring back a topic the user removed.
  topic_focus?: SessionTopicFocus
  // The chat's reasoning toggle. Sent as an explicit boolean: the server
  // reads an absent field as "use the env default", which a toggle the user
  // can see must never silently mean. Applies to answer synthesis only.
  reasoning?: boolean
}

export interface SessionSummary {
  id: string
  title?: string | null
  created_at: string
  collection?: string | null
}

export interface SessionMessage extends Partial<ValidationFields> {
  role: 'user' | 'assistant'
  content: string
  sources?: Source[]
  reasoning?: string
  /** `true` when a corrective retry produced this answer. */
  retried?: boolean
  /** The reformulated retrieval query that retry used. */
  retry_query?: string
  /** How a turn that kept a trail answered. */
  answer_mode?: AnswerMode
  /** The agent turn's trail. */
  agent?: AgentTrail | null
  /** The turn's analyses, described by their shape; absent for a turn that kept none. */
  analyses?: AnalysisSummary[]
  /**
   * The evidence the turn answered under. Absent — not `all` — for a scoped
   * turn and for one recorded before the target was stored.
   */
  retrieval_target?: RetrievalTarget
}

export interface DocumentRecord {
  filename: string
  file_hash: string
  mimetype?: string
  page_count?: number
  row_count?: number
  node_count?: number
  entity_types?: string[]
  /** The topics the file's chunks sit in, each as `<run id>:<topic id>` with its chunk count. */
  topics?: { topic: string; count: number }[]
}

export interface FileTypeCount {
  label: string
  count: number
}

/**
 * Collection-wide document aggregates for the Inspector KPI strip, served by
 * `GET /collections/documents/summary`. Computed over the whole collection, so
 * the file-type / entity-type breakdown is accurate regardless of how many
 * document pages the paginated table has loaded.
 */
export interface DocumentsSummary {
  document_count: number
  node_count: number
  file_types: FileTypeCount[]
  entity_types: string[]
}

export interface NerVariant {
  text: string
  type?: string
  mentions?: number
  score?: number | null
}

export interface NerEntityRow {
  text: string
  type: string
  mentions: number
  best_score?: number | null
  source_count?: number
  variant_count?: number
  variants?: NerVariant[]
}

export type ReferenceMetadata = Record<string, unknown> & {
  network?: string | null
  type?: string | null
  uuid?: string | null
  posting_uuid?: string | null
  posting_id?: string | null
  media_id?: string | null
  url?: string | null
  posting_network?: string | null
  posting_author?: string | null
  posting_author_id?: string | null
  posting_vanity?: string | null
  posting_timestamp?: string | null
  posting_url?: string | null
  posting_text?: string | null
  timestamp?: string | null
  author?: string | null
  author_id?: string | null
  vanity?: string | null
  text?: string | null
  text_id?: string | null
  parent_text?: string | null
  anchor_text?: string | null
  speaker?: string | null
  language?: string | null
  detected_language?: string | null
  source_file?: string | null
}

export interface NerEntityMention {
  text: string
  type: string
  score?: number | null
  key?: string
}

export type FindingsSort = 'source' | 'time_asc' | 'time_desc' | 'category'

export type EntitySort = 'mentions' | 'name' | 'documents'

/** How many findings one document holds, and how many of them the report has. */
export interface DocumentFacet {
  /** What `document` filters by: the file hash, or the name of a file without one. */
  key: string
  file_hash: string | null
  filename: string
  count: number
  in_report: number
}

/** Counts of a findings table; each breakdown ignores its own filter and keeps the others. */
export interface FindingsFacets {
  /** Findings before any filter. */
  total: number
  /** Findings the filter shows. */
  matched: number
  /** Findings the filter matches that the report holds, hidden or not. */
  in_report: number
  categories: { category: string; count: number }[]
  documents: DocumentFacet[]
  /** More than `documents` holds when the server cut the list. */
  documents_total: number
}

/** One page of the collection's entities. */
export interface EntityListPage {
  results: NerEntityRow[]
  next_cursor: string | null
  total: number
  /** Entities per type under the search, whatever type is filtered on. */
  types: { type: string; count: number }[]
}

export interface NerSourceRow {
  chunk_id?: string
  chunk_text?: string
  text?: string
  filename?: string
  filetype?: string | null
  source?: string | null
  file_hash?: string
  page?: number | null
  row?: number | null
  score?: number | null
  preview_url?: string | null
  document_url?: string | null
  reference_metadata?: ReferenceMetadata
  entities?: NerEntityMention[]
  relations?: Array<{ head?: string; label?: string; tail?: string }>
  image_id?: string
  /** An image's printed words, kept apart from its description and tags. */
  ocr_text?: string
  image_description?: string
  image_tags?: string[]
}

export interface NerTypeRow {
  type: string
  mentions: number
  unique_entities: number
}

export interface NerRelationRow {
  head: string
  label: string
  tail: string
  mentions: number
}

export interface NerDocumentRow {
  filename: string
  entity_mentions: number
  unique_entities: number
  ie_source_count: number
  entity_density: number
}

export type EntityMergeMode = 'orthographic' | 'exact' | 'resolved'

/**
 * The entity-merge mode the UI requests. The backend's `entity_merge_mode`
 * parameter also accepts 'exact'/'orthographic' (see `docint/core/ner.py`),
 * but the frontend has no control for switching modes — it always pins to
 * the durable, canonical-entity grouping.
 */
export const ENTITY_MERGE_MODE: EntityMergeMode = 'resolved'

export interface NerStats {
  totals: {
    unique_entities: number
    entity_mentions: number
    unique_relations: number
  }
  top_entities: NerEntityRow[]
  entity_types: NerTypeRow[]
  top_relations: NerRelationRow[]
  documents: NerDocumentRow[]
}

export interface NerGraphNode {
  // Cluster key (e.g. `compact::type` or `ent::<id>`); not the `text::type`
  // selection key. Map a node to an entity for drill-down via `text`/`type`.
  id: string
  text: string
  type: string
  mentions: number
}

export interface NerGraphEdge {
  source: string
  target: string
  label: string
  // "relation" (extracted head→tail) or "cooccurrence" (entities in one chunk).
  kind: string
  weight: number
}

export interface NerGraph {
  nodes: NerGraphNode[]
  edges: NerGraphEdge[]
  meta: { node_count: number; edge_count: number }
}

export interface HateSpeechRow {
  chunk_id?: string
  filename?: string
  page?: number | null
  page_label?: string | null
  row?: number | null
  file_hash?: string
  chunk_text?: string
  text?: string
  category?: string
  confidence?: string
  reason?: string
  source_ref?: string
  reference_metadata?: ReferenceMetadata
  image_id?: string
  /** What the verdict was judged from: a text, or an image's words, description and tags. */
  basis?: 'image' | 'text'
  /** An image's printed words, kept apart from its description and tags. */
  ocr_text?: string
  image_description?: string
  image_tags?: string[]
}

// --- Report builder ---
export type ArtifactType =
  | 'chat_answer'
  | 'entity_finding'
  | 'hate_speech_finding'
  | 'summary'
  | 'topics'
  | 'analysis'

export type ReportExportFormat = 'md' | 'html' | 'pdf' | 'json' | 'zip'

/** A frozen artifact snapshot; its shape varies by `artifact_type`. */
export type ReportSnapshot = Record<string, unknown>

/**
 * Visual evidence frozen into a snapshot at add-time by the server
 * (`_enrich_snapshot_thumbnails`): a self-contained data URI, so rendering
 * it needs no live collection. Sits on a chat source or a finding snapshot.
 */
export interface SnapshotThumbnail {
  data_uri: string
  width?: number | null
  height?: number | null
  kind?: 'image' | 'video_keyframe'
}

export interface ReportItemInput {
  artifact_type: ArtifactType
  dedupe_key: string
  snapshot: ReportSnapshot
  note?: string | null
}

/**
 * What one batch add did. Counts only — a batch of hundreds is read back by
 * one report refetch, not by echoing every snapshot over the wire. `skipped`
 * counts artifacts the report already held (the add is idempotent by dedupe
 * key), so it is a normal outcome, never an error.
 */
export interface ReportBatchResult {
  added: number
  skipped: number
  /** Items the report already held that gained a translation from this batch. */
  updated: number
  item_count: number
}

export interface ReportItem {
  id: number
  artifact_type: ArtifactType
  dedupe_key: string
  position: number
  note: string | null
  snapshot: ReportSnapshot
  created_at: string | null
}

export interface ReportSummary {
  id: number
  title: string
  collection_name: string | null
  operator: string | null
  reference_number: string | null
  show_toc: boolean
  show_collection_overview: boolean
  session_id: string | null
  created_at: string | null
  updated_at: string | null
  item_count: number
}

export interface Report extends ReportSummary {
  items: ReportItem[]
  collection_overview: CollectionOverviewSnapshot | null
}

export interface CollectionOverviewDocument {
  filename: string
  mimetype?: string | null
  type_label: string
  page_count: number
  row_count: number | null
  node_count: number
  file_hash: string
}

export interface CollectionOverviewSnapshot {
  collection: string
  captured_at: string
  document_count: number
  node_count: number
  file_types: { label: string; count: number }[]
  entity_types: string[]
  documents: CollectionOverviewDocument[]
}

/**
 * One stored extract bundle, as listed by `GET /collections/{name}/extracts`.
 *
 * Read from the server's on-disk store rather than its job registry: jobs are
 * in-memory and finished ones are evicted, while the archives outlive them.
 */
export interface ExtractRecord {
  extract_id: string
  collection: string
  filename: string
  created_at: string
  size: number
  target: string | null
  counts: Record<string, number>
  /** True when the bundle is complete but its combined PDF was capped out. */
  pdf_skipped: boolean
  /** Case file the appendix was filed under, when one was active. */
  reference_number?: string | null
  /** Who built it, when known. */
  operator?: string | null
}

/**
 * The stored PDF render of one report, as `GET /reports/{id}/pdf/status`
 * describes it. Rendered by a background job, so the record outlives the job
 * that made it.
 */
export interface ReportPdfRecord {
  report_id: number
  filename: string
  size: number
  /** When the PDF was rendered. */
  created_at: string
  /** The report's `updated_at` as it stood when this PDF was rendered. */
  report_updated_at: string
  pages: number | null
}

/** What `GET /reports/{id}/pdf/status` answers. */
export interface ReportPdfStatus {
  /** The newest report-PDF job for this report, in any status; null when the registry holds none. */
  job: IngestJobSnapshot | null
  /**
   * The stored render, if any. `current` is false once the report has been
   * edited since the render, so downloading it would hand over an old version.
   */
  pdf: (ReportPdfRecord & { current: boolean }) | null
}

export interface IngestEvent {
  event:
    | 'start'
    | 'upload_progress'
    | 'file_saved'
    | 'ingestion_started'
    | 'ingestion_progress'
    | 'ingestion_complete'
    | 'ingestion_cancelled'
    | 'warning'
    // Upload leg only: retracts the retry notices of a batch that has ended.
    | 'warning_resolved'
    | 'error'
    // The owner-multiplexed `/ingest/jobs/events` stream is multiplexed
    // across job kinds, not just ingest runs (`jobs.py::KIND_EVENTS`) — a
    // summary-rebuild job's frames land in the same store as an ingest job's
    // (see `useIngestJobStream.ts`, which applies no kind filter), so this
    // union must cover both lifecycles.
    | 'summary_started'
    | 'summary_progress'
    | 'summary_completed'
    | 'summary_cancelled'
    | 'extract_started'
    | 'extract_progress'
    | 'extract_completed'
    | 'extract_cancelled'
    | 'report_pdf_started'
    | 'report_pdf_progress'
    | 'report_pdf_completed'
    | 'report_pdf_cancelled'
    | 'topics_started'
    | 'topics_progress'
    | 'topics_completed'
    | 'topics_cancelled'
    | 'questions_started'
    | 'questions_progress'
    | 'questions_completed'
    | 'questions_cancelled'
  data: Record<string, unknown>
  /**
   * Client-side wall-clock time (ms since epoch) at which this event was
   * received from the SSE stream, stamped once by `streamIngestUploadBatched`.
   *
   * The ingest elapsed timer is derived from this rather than read from the
   * wall clock inside `deriveIngestStatus`, so that derivation stays a pure
   * function of its inputs. Re-deriving status on every incoming event must
   * not move `startedAt` (otherwise the timer resets on each batch).
   */
  receivedAt?: number
}

export interface SummaryDiagnostics {
  total_documents: number
  covered_documents: number
  coverage_ratio: number
  uncovered_documents: string[]
  coverage_target: number
  candidate_count: number
  deduped_count: number
  sampled_count: number
  /** True when the build hit `SUMMARY_MAX_LLM_CALLS` and covers only part of
   *  the collection. Absent on payloads cached before the flag shipped. */
  partial?: boolean
}

export interface SummaryResponse extends ValidationFields {
  summary: string
  sources: Source[]
  summary_diagnostics?: SummaryDiagnostics
}

/**
 * A queued-build acknowledgement from `POST /summarize` (202, or a 409's
 * adopted in-flight job). Carries only the job id — progress arrives
 * separately on the owner-multiplexed `GET /ingest/jobs/events` stream,
 * tagged with this same `job_id`.
 */
export interface SummaryJobQueued {
  job_id: string
}

/**
 * `POST /summarize`'s full result shape: a cache hit answers the summary
 * directly (200), a miss queues a background build and answers just the
 * `job_id` (202). Callers must discriminate on `'summary' in result` rather
 * than casting — see `SummaryPanel.tsx`.
 */
export type SummarizeResult = SummaryResponse | SummaryJobQueued

/**
 * Server-owned ingest job snapshot, served by the `/ingest/jobs*` endpoints.
 * `collection` is the caller's logical name — the physical owner-namespaced
 * name is never echoed to the client.
 */
export interface IngestJobSnapshot {
  job_id: string
  collection: string
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  /**
   * Whether this job has been asked to stop. It stays `running` until it
   * reaches a checkpoint, so this is what tells "stopping" from "running".
   */
  cancel_requested?: boolean
  message: string | null
  error: string | null
  empty: boolean
  resolution: Record<string, number> | null
  /** Which job kind this is; drives the event names its frames carry. */
  kind?: 'ingest' | 'summary' | 'extract' | 'report_pdf' | 'topics' | 'questions'
  /**
   * The one source an extract job covers, or null for a whole collection. A
   * report-PDF job carries its report's id here, as a string.
   */
  target?: string | null
  /** What a finished extract or report-PDF job stored for the client to download. */
  artifact?: ExtractRecord | ReportPdfRecord | null
  created_at: string
  /**
   * When the run began, upload leg included — earlier than `created_at` by
   * the client-reported upload time and than `started_at` by the queue wait.
   * This is the anchor a reattached elapsed timer ticks from; `started_at`
   * keeps its own meaning (the worker slot was acquired).
   */
  run_started_at: string
  started_at: string | null
  finished_at: string | null
  /**
   * The run's total duration, computed once server-side. The card renders
   * this rather than its own start/finish delta: two nearly equal durations
   * floored on either side of the wire disagree by a whole second whenever
   * their difference straddles a boundary. `null` until the run ends.
   */
  duration_ms: number | null
}

export interface AppConfig {
  graph_top_k: number
  graph_max_top_k: number
  collection_timeout: number
  /**
   * Per-request upload ceiling in bytes, mirroring the nginx
   * `client_max_body_size` the frontend enforces. The Ingest view splits a
   * large file selection into batches that each stay under this (times a
   * safety margin) so no single POST is rejected with 413.
   */
  max_upload_bytes: number
  /**
   * The most artifacts one report batch add may carry (`REPORT_BATCH_MAX_ITEMS`).
   * Optional: a backend predating this field leaves "Add all" on its shipped
   * fallback rather than breaking.
   */
  report_batch_max_items?: number
  /**
   * The most questions one question-list run may hold (`QUESTION_LIST_MAX_QUESTIONS`).
   * Optional: a backend predating question lists leaves the client on its shipped fallback.
   */
  question_list_max_questions?: number
  /** The most characters one question of a list may hold (`QUESTION_LIST_MAX_CHARS`). */
  question_list_max_chars?: number
  /** Active UI/response locale, driven by `RESPONSE_LANGUAGE` on the backend. */
  language: 'en' | 'de'
  /**
   * `DOCUMENT_RETENTION_DAYS`: days after its ingest a document is deleted;
   * `null` while retention is off. Optional: a backend predating document
   * retention leaves every deadline surface hidden.
   */
  document_retention_days?: number | null
  /** `RETENTION_NOTICE_DAYS`: how long before its deletion an item is listed. */
  retention_notice_days?: number
  /**
   * `TOPICS_ENABLED`. Optional: a backend predating topics leaves every topics
   * surface hidden.
   */
  topics_enabled?: boolean
  /**
   * The audit actions the backend refuses without a stated purpose
   * (`AUDIT_REQUIRE_PURPOSE`), sorted. Any at all make the header's purpose
   * bar insist on one. Optional: a backend predating it requires none.
   */
  require_purpose?: string[]
}

/** A document, chat or report due for deletion within the notice period (`GET /collections/retention`). */
export interface RetentionItem {
  kind: 'document' | 'session' | 'report'
  /** The collection's user-visible name; empty for a chat recorded without one. */
  collection: string
  /** `null` for the caller's own items; another owner's name otherwise. */
  owner: string | null
  id: string
  /**
   * The file name, the chat's first question, or the report title; `null` for
   * another owner's item (an admin's listing names those by `id` only).
   */
  name: string | null
  expires_at: string
  warning: boolean
}

export interface RetentionNotice {
  /** `null` while retention is off. */
  period_days: number | null
  notice_days: number
  /** Soonest deletion first. */
  items: RetentionItem[]
}
