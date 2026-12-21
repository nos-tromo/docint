# API reference

The FastAPI app exposes a REST + SSE surface defined in
`docint/core/api.py`. This document lists every route, groups them by the
tag used in the app, and documents the request and response models.

All request and response bodies are JSON. Pydantic models referenced in
this doc are declared at the top of `docint/core/api.py:1428` and onward.

## Base URL & CORS

- The backend binds to port `8000` by default.
- `CORS_ALLOWED_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`)
  controls allowed origins. The CORS middleware accepts `*` for
  methods and headers.
- See [configuration.md](configuration.md#host-endpoints--hostconfig) for
  the full list of host env vars.

## Identity, stated purpose and the audit log

Every route below that does not say otherwise needs a principal
(`docint/core/auth/principal.py`). In production the edge gateway sets
`X-Auth-User` (and `X-Auth-Groups`, the decorative `X-Auth-Name`) together
with this app's secret in `X-Edge-Secret`; with `DOCINT_EDGE_SECRET` set, the
identity headers count only beside that secret. The dev fallback
`DOCINT_DEFAULT_IDENTITY` answers for a request without an identity only while
no edge secret is set. A request without an identity gets `401` and is not
recorded ([configuration.md](configuration.md#identity-and-authentication--principalconfig)).

Most routes record a data-protection audit event (§76 BDSG) for what they
return, change or disclose; [audit.md](audit.md#routes) lists, route by route,
what is recorded and what is not. Three request headers take part:

| Header | Meaning |
|---|---|
| `X-Audit-Purpose` | The caller's stated purpose: the `application/x-www-form-urlencoded` serialization of `case_ref` and/or `reason` — e.g. `case_ref=case-0001&reason=Review+of+the+flagged+postings` (what `new URLSearchParams({case_ref, reason}).toString()` produces). ASCII, at most 4096 characters, each field at most 256 characters once decoded, no control characters, no field repeated. Recorded on the operation's events, never in the operational log. |
| `X-Request-ID` | The gateway's correlation id, recorded on every event of the request and of the jobs it queues (kept when it is 1–128 characters of letters, digits and `._:-`). |
| `owner` (query parameter) | An admin (`DOCINT_ADMIN_GROUP`) works in that owner's namespace; the events name the admin as actor `on_behalf_of` the owner. |

The audit gate adds these responses to every audited route:

| Status | When | Recorded |
|---|---|---|
| `400` | `X-Audit-Purpose` is malformed, oversized or ambiguous. Body `{"detail": "Invalid request."}`. | Nothing: no operation was started. |
| `403` | A non-admin's `owner` parameter names someone else. Body `{"detail": "Forbidden."}`. On routes that are not audited the parameter is ignored, as before. | One `denied` event naming the owner asked for. |
| `428` | `AUDIT_REQUIRE_PURPOSE` lists an action the route's operation records and no purpose is stated. Body `{"detail": "A stated purpose is required for this request."}`. Empty in the code; the compose default `query,disclose` makes every query and disclosure answer it without a purpose. `GET /config` lists the actions in force (`require_purpose`). | One `denied` event. |

**Fail closed.** When an event cannot be written, the request fails with the
generic `500` (`{"detail": "Request failed."}` or `"Internal server error."`)
and does not return its data; a stream ends with its generic error frame
instead of the frame carrying the result; a queued job is marked failed
([audit.md](audit.md#fail-closed)).

## Route map

| Method | Path | Tag | Purpose |
|---|---|---|---|
| `GET`  | `/config` | `Meta` | Deploy-time frontend config (graph node default + ceiling, collection timeout, upload ceiling, locale, retention period and notice, topics flag, required-purpose actions). |
| `GET`  | `/config/ingest-defaults` | `Meta` | Deployment defaults for the ingest UI's enrichment toggles. |
| `GET`  | `/version` | `Meta` | Running app version. Unauthenticated; the Docker healthcheck's liveness probe. |
| `GET`  | `/health` | `Meta` | Dependency status (Qdrant reachability). Unauthenticated, always `200`. |
| `GET`  | `/whoami` | `Meta` | The resolved calling identity, for the SPA header. Principal-gated. |
| `GET`  | `/metrics` | — | Prometheus counters/histograms for the obs-plane scrape. Added by `Instrumentator` (`api.py:427`), not an `@app` route, and excluded from the OpenAPI schema. |
| `GET`  | `/collections/list` | `Collections` | List all Qdrant collections. |
| `GET`  | `/collections/retention` | `Collections` | The caller's documents, chats and reports due for deletion within the notice period. Read-only. |
| `POST` | `/collections/select` | `Collections` | Activate a collection, pre-warms the NER cache. |
| `DELETE` | `/collections/{name}` | `Collections` | Delete a collection. |
| `POST` | `/query` | `Query` | Stateless or session-aware query, non-streaming. |
| `POST` | `/stream_query` | `Query` | Streaming variant of `/query` (SSE tokens). |
| `POST` | `/search` | `Query` | Full-text keyword search over chunk text (no embeddings, no inference). |
| `GET`  | `/search/chunk` | `Query` | One chunk's full text, for expanding a search hit past its capped preview. |
| `GET`  | `/search/export.csv` | `Query` | Stream the search result set as CSV (blank question exports the filtered collection). |
| `POST` | `/summarize` | `Query` | Collection-level (tree/map-reduce) summary: `200` from cache, `202` queues a job. |
| `GET`  | `/summarize` | `Query` | Read-only: the cached summary (`200`) or `204` when there is none. Never queues. |
| `GET`  | `/collections/ner` | `Query` | Full NER dump for the active collection. |
| `GET`  | `/collections/ner/stats` | `Query` | Aggregated NER statistics. |
| `GET`  | `/collections/ner/search` | `Query` | Search, list or look up entities. |
| `GET`  | `/collections/ner/graph` | `Query` | Derived entity graph (nodes + edges) for the active collection. |
| `GET`  | `/collections/ner/sources` | `Query` | One page of NER-bearing source rows; always paginated, optionally entity-filtered. |
| `GET`  | `/collections/ner/sources/facets` | `Query` | The same rows, counted by document. |
| `POST` | `/collections/ner/warm` | `Query` | Pre-warm the NER aggregate cache after a collection switch. |
| `GET`  | `/collections/hate-speech` | `Query` | Hate-speech findings for the active collection. |
| `GET`  | `/collections/hate-speech/facets` | `Query` | The same findings, counted by category and by document. |
| `POST` | `/collections/entities/resolve` | `Query` | Merge duplicate / semantically-similar entities into durable canonicals. |
| `GET`  | `/collections/documents` | `Query` | List documents in a collection. |
| `GET`  | `/collections/documents/count` | `Query` | Number of unique documents in the collection (dashboard KPI). |
| `GET`  | `/collections/documents/summary` | `Query` | Collection-wide document aggregates (document/node totals + file-type / entity-type breakdown) for the Inspector KPI strip. |
| `GET`  | `/collections/{name}/export/documents.csv` | `Query` | Stream the documents table as CSV. |
| `GET`  | `/collections/{name}/export/entities.csv` | `Query` | Stream the top entities by mention frequency as CSV. |
| `GET`  | `/collections/{name}/export/ner-sources.csv` | `Query` | Stream the NER source rows as CSV, with the same entity filters as the paged route. |
| `GET`  | `/collections/{name}/export/hate-speech.csv` | `Query` | Stream the hate-speech findings table as CSV. |
| `POST` | `/collections/{name}/topics` | `Query` | Queue a topics job (`build`, `discover` or `align`); `202 {job_id}`. |
| `GET`  | `/collections/{name}/topics` | `Query` | The active topic run's overview: coverage and topics by size; `204` without a run. |
| `GET`  | `/collections/{name}/topics/{topic_id}/evidence` | `Query` | A topic's chunks nearest its centre. |
| `GET`  | `/collections/{name}/topics/{topic_id}/documents` | `Query` | A topic's chunks counted per source file. |
| `GET`  | `/collections/{name}/topics/{topic_id}/chunks` | `Query` | One page of a topic's chunks. |
| `GET`  | `/sessions/list` | `Sessions` | List stored sessions. |
| `GET`  | `/sessions/{session_id}/history` | `Sessions` | Return conversation history for a session. |
| `GET`  | `/sessions/{session_id}/analyses/{analysis_id}` | `Sessions` | One stored analysis of a session, in full. |
| `GET`  | `/sessions/{session_id}/sources.zip` | `Sessions` | Stream a ZIP of every source file cited in the session. |
| `DELETE` | `/sessions/{session_id}` | `Sessions` | Delete a session. |
| `PUT` | `/sessions/{session_id}/scope` | `Sessions` | Restrict the session's answers to hand-picked chunks. |
| `DELETE` | `/sessions/{session_id}/scope` | `Sessions` | Return the session to normal retrieval. |
| `GET`  | `/sessions/{session_id}/topic` | `Sessions` | Return the topic the session was opened with, or `null`. |
| `DELETE` | `/sessions/{session_id}/topic` | `Sessions` | Remove the session's topic; the session stays. |
| `POST` | `/sessions/question-runs` | `Sessions` | Queue a question list: every line of a text file asked as a turn of one new chat. |
| `POST` | `/reports` | `Reports` | Create an empty report owned by the caller. |
| `GET`  | `/reports` | `Reports` | List the caller's reports in one collection. |
| `GET`  | `/reports/unassigned` | `Reports` | List the caller's reports that belong to no collection. |
| `POST` | `/reports/unassigned/{report_id}/assign` | `Reports` | Place a report without a collection into one of the caller's collections, once. |
| `GET`  | `/reports/{report_id}` | `Reports` | Return one owned report with its ordered items. |
| `PATCH` | `/reports/{report_id}` | `Reports` | Update title, case metadata, or the contents toggle. |
| `DELETE` | `/reports/{report_id}` | `Reports` | Delete a report and its items. |
| `POST` | `/reports/{report_id}/collection-overview/refresh` | `Reports` | Recapture the frozen document-overview snapshot. |
| `POST` | `/reports/{report_id}/items` | `Reports` | Add a snapshotted artifact (idempotent by dedupe key). |
| `POST` | `/reports/{report_id}/items/batch` | `Reports` | Add many snapshotted artifacts in one request ("Add all"). |
| `PATCH` | `/reports/{report_id}/items/{item_id}` | `Reports` | Set or clear an item's note. |
| `DELETE` | `/reports/{report_id}/items/{item_id}` | `Reports` | Remove one item from a report. |
| `POST` | `/reports/{report_id}/items/reorder` | `Reports` | Reorder a report's items. |
| `GET`  | `/reports/{report_id}/export.md` | `Reports` | Combined Markdown export. |
| `GET`  | `/reports/{report_id}/export.html` | `Reports` | Self-contained HTML export (also the PDF source). |
| `GET`  | `/reports/{report_id}/export.pdf` | `Reports` | Paginated case-file PDF (WeasyPrint), rendered on the request; `503` when unavailable. |
| `GET`  | `/reports/{report_id}/export.json` | `Reports` | Structured selection with snapshots. |
| `GET`  | `/reports/{report_id}/export.zip` | `Reports` | Per-type CSV bundle. |
| `POST` | `/reports/{report_id}/pdf` | `Reports` | Queue the PDF as a background render (`kind="report_pdf"` job). |
| `GET`  | `/reports/{report_id}/pdf` | `Reports` | Download the report's newest rendered PDF. |
| `GET`  | `/reports/{report_id}/pdf/status` | `Reports` | The newest render job and the stored PDF, and whether it is current. |
| `POST` | `/agent/chat` | `Agent` | Run the agent orchestrator for one turn (non-streaming). |
| `POST` | `/agent/chat/stream` | `Agent` | Streaming orchestrator variant (SSE tokens). |
| `POST` | `/ingest/upload` | `Ingestion` | Stage files into a collection's batch directory (upload only, no ingestion). |
| `POST` | `/ingest/finalize` | `Ingestion` | Queue one ingest job over the staged batches; `202 {job_id}`. |
| `GET` | `/ingest/staged` | `Ingestion` | What is staged on disk for a collection, and the preprocessing still running for it. |
| `GET`  | `/ingest/jobs/events` | `Ingestion` | Owner-multiplexed SSE stream of job events, with collapsed replay on connect. |
| `GET`  | `/ingest/jobs` | `Ingestion` | List the caller's jobs, newest first. |
| `GET`  | `/ingest/jobs/{job_id}` | `Ingestion` | Snapshot of one owned job. |
| `POST` | `/ingest/jobs/{job_id}/cancel` | `Ingestion` | Ask a running job to stop; `202` (409 once finished). |
| `DELETE` | `/ingest/jobs/{job_id}` | `Ingestion` | Dismiss a finished job (409 while running). |
| `POST` | `/ingest` | `Ingestion` | Ingest the configured `DATA_PATH` directly (CLI/batch path). |
| `GET`  | `/sources/preview` | `Sources` | Return a preview of a source file staged under `QDRANT_SRC_DIR`. |
| `GET`  | `/sources/thumbnail` | `Sources` | Return the picture behind an image finding, addressed by its `image_id`. |
| `POST` | `/translate` | `Translate` | Translate a caller-supplied snippet into the operator's locale. Fail-soft. |

## Meta

### `GET /config`

Deploy-time frontend configuration for the SPA, read once on load and served
without a principal. Returns twelve fields (`FrontendConfigOut`):
`graph_top_k`, `graph_max_top_k`, `collection_timeout`, `max_upload_bytes`,
`report_batch_max_items`, `question_list_max_questions`,
`question_list_max_chars`, `language`, `document_retention_days`,
`retention_notice_days`, `topics_enabled` and `require_purpose`. They come from
`NER_GRAPH_TOP_K`, `NER_GRAPH_MAX_TOP_K`, `FRONTEND_COLLECTION_TIMEOUT`,
`DOCINT_CLIENT_MAX_BODY_SIZE`, `REPORT_BATCH_MAX_ITEMS`,
`QUESTION_LIST_MAX_QUESTIONS`, `QUESTION_LIST_MAX_CHARS`, `RESPONSE_LANGUAGE`,
`DOCUMENT_RETENTION_DAYS`, `RETENTION_NOTICE_DAYS`, `TOPICS_ENABLED` and
`AUDIT_REQUIRE_PURPOSE` respectively (see
[configuration.md](configuration.md#frontend--frontendconfig)).
`document_retention_days` is the period in days, `null` while retention is
off; a client asks `GET /collections/retention` only when it is a number. While
`topics_enabled` is false the SPA shows none of its topics screens, and every
[topics route](#topics) answers `404`. `require_purpose` lists, sorted, the
audit actions the running backend refuses without a stated purpose (e.g.
`["disclose", "query"]`; `[]` while the knob is empty), so a client can ask
for a purpose before it sends a request that would be refused
([audit.md](audit.md#stated-purpose)). Reading it records nothing.

### `GET /config/ingest-defaults`

The deployment's default enrichment toggles, so the ingest screen can seed
its toggle buttons. Unauthenticated like `/config`. Returns
`IngestDefaultsOut` — `{"ner": bool, "hate_speech": bool, "summary": bool,
"topics": bool}`, mirroring `NER_ENABLED`, `ENABLE_HATE_SPEECH_DETECTION`,
`SUMMARY_ON_INGEST` and `TOPICS_ON_INGEST` (`topics` is `false` whenever
`TOPICS_ENABLED` is).

### `GET /version`

Returns `VersionOut` — `{"version": "<release>"}`. Unauthenticated (no
principal), and what the container healthcheck polls for backend liveness.

### `GET /health`

Re-runs the Qdrant readiness probe on demand and returns `HealthOut` —
`{"status": "ok"|"degraded", "qdrant": bool}`. Unauthenticated, and
**always HTTP 200**: the status lives in the body, so a degraded vector
store does not read as a dead backend. `/version` is liveness; this is
readiness right now, not at the startup probe.

### `GET /whoami`

Returns `WhoamiOut` — `{"username": str, "display_name": str | None}`.
Unlike `/config` and `/version` this **is** principal-gated (401 without a
trusted header or a configured dev default identity). `display_name` is
the `X-Auth-Name` header the gateway injects, read under the same trust
rule as the identity headers, and is decorative only — it plays no part in
identity resolution, and is `None` when the gateway is not in front or, with
`DOCINT_EDGE_SECRET` set, when the request does not carry the secret.

## Collections

### `GET /collections/list`

Returns the list of Qdrant collections as `list[str]`.

### `GET /collections/retention`

The caller's documents, chat sessions and reports due for deletion within the
notice period (`RETENTION_NOTICE_DAYS`; [retention.md](retention.md)).
Principal-gated. Reading it changes no deadline. `all=true` works as on
`/collections/list`: an admin also gets every other owner's items, recorded as
`admin` `collections.retention_all`; a non-admin's flag is ignored. Items of
collections without an owner are never listed.

Response (`RetentionOut`), soonest deletion first:

```json
{
  "period_days": 365,
  "notice_days": 30,
  "items": [
    {
      "kind": "document",
      "collection": "projekt-alpha",
      "owner": null,
      "id": "3f9a…",
      "name": "memo.pdf",
      "expires_at": "2026-11-21T06:45:00Z",
      "warning": true
    }
  ]
}
```

`kind` is `document`, `session` or `report`; `id` is the document's file hash,
the session id or the report id; `name` is the file name, the chat's first
question (cut to 50 characters) or the report title — `null` for another
owner's item, which an admin's listing names by `id` only. `owner` is `null` for the
caller's own items and names the owner otherwise. `collection` is empty for a
chat recorded without a collection. `period_days` is `null` and
`items` empty while retention is off. `warning` is true for every listed item
(each is due within the notice period).

### `POST /collections/select`

Request (`SelectCollectionIn`):

```json
{ "name": "demo" }
```

Response (`SelectCollectionOut`):

```json
{ "ok": true, "name": "demo" }
```

Side effects: calls `RAG.select_collection()`, builds the index and query
engine if needed, and pre-warms the NER cache when `enable_ner` is on.

### `DELETE /collections/{name}`

Deletes the collection and everything connected to it, in this order: the
Qdrant collection and its hidden companions, the source files (with the
docstore, summary cache and ingest manifest inside them), stored extracts and
topic runs, the PDF pipeline artifacts no other collection uses, the collection's chat
sessions, the reports built from it, and last the ownership row. A failure stops the cascade with the collection still listed, and a retry
finishes it. Retention runs the same cascade when a collection's last document
is deleted ([retention.md](retention.md)).

Returns `{ "ok": true }`; 404 for a collection the caller does not own; 409
while the collection is already being deleted — requests that would work on it
get the same 409 until the cascade ends.

## Query

### `POST /query`

Runs a single question against the active collection. Source:
`docint/core/api.py:3011`.

Request (`QueryIn`):

```json
{
  "question": "What is in this document?",
  "session_id": null,
  "metadata_filters": [],
  "retrieval_mode": "session",
  "retrieval_target": "all",
  "reasoning": null
}
```

- `reasoning` — `true`/`false` forces the model's reasoning ("thinking") mode
  on or off for this answer; `null`/absent (the default) defers to
  `OPENAI_ENABLE_THINKING`. On a plain turn it applies to post-retrieval answer
  synthesis only — query rewriting stays on the plain model. On an agent turn it
  picks the model every round runs on. The SPA's brain toggle sends an explicit
  boolean every turn.
- `retrieval_mode` — `session` (default) or `stateless`. `session` walks
  through `SessionManager.chat()` and persists a `Turn`; `stateless` calls
  `RAG.run_query()` directly, or `RAG.stream_stateless_agent_turn()` on an
  agent turn, and persists nothing, so its `session_id` is `null` unless
  the request carried one.
- `retrieval_target` — which evidence may answer the turn: `all` (default,
  documents and imagery fused), `documents` (no image lane), or `visual` (the
  `{collection}_images` companion alone, the one path that sends the stored
  thumbnails to the model). Orthogonal to `retrieval_mode` above, which is
  session routing. A pinned scope outranks it. A value outside the three is
  rejected with 422. See
  [retrieval-and-agents.md](retrieval-and-agents.md#retrieval-targets).
- `topic_focus` — optional `{run_id, topic_id, label}`: the topic **Ask in
  chat** opened the chat with. It is stored on the session the turn runs in,
  which is how a chat keeps its topic across reloads; only the turn that creates
  the session sends it, so no later turn can bring back a removed topic. Absent
  leaves the stored topic as it is, and a stateless turn stores nothing. It
  narrows nothing by itself: the client sends the topic's `docint_topic` rule
  in `metadata_filters`. A `run_id` that is not a topic run id, a negative
  `topic_id` or a `label` over 500 characters is rejected with 422.
- `metadata_filters` — list of `MetadataFilterIn` objects with
  `{field, fields, operator, value, values}`. Supported operators: `eq`, `neq`,
  `gt`, `gte`, `lt`, `lte`, `in`, `contains`, `mime_match`, `date_after`,
  `date_on_or_after`, `date_before`, `date_on_or_before`.

  A filter targets either a single `field` or several `fields`; when several
  are given the rule matches if any of them matches. The SPA uses this to apply
  one date bound to both `reference_metadata.timestamp` and
  `reference_metadata.posting_timestamp`. A rule naming neither is rejected
  with 422.

Response (`QueryOut`). `retrieval_target` echoes what answered the turn, and
`visual` reports what a visual turn put in front of the model
(`{"images_attached": n}`; `0` means the thumbnails could not be fetched and
the answer came from stored captions alone). `visual` is `null` on any other
target.

```json
{
  "answer": "...",
  "sources": [{"text": "...", "metadata": {...}, "score": 0.81}],
  "session_id": "...",
  "retrieval_query": "...",
  "coverage_unit": null,
  "retrieval_mode": "session",
  "retrieval_target": "all",
  "visual": null,
  "answer_mode": null,
  "agent": null,
  "analyses": [],
  "validation_checked": true,
  "validation_mismatch": false,
  "validation_reason": null
}
```

On an agent turn (see [Agent turns](retrieval-and-agents.md#agent-turns)),
`answer_mode` is `"lookup"`, or `"assessment"` when the answer added a
labelled model judgement to the cited evidence. `agent` carries the trail:

- `steps`: the tool rounds whose calls were answered;
- `actions`: one `{action, detail, found}` per step, as the `agent` frames
  below carry them. A `keyword` step adds `field`, `matches` and, when the
  keyword index leaves chunks out, `unchecked`. It also adds `writing: true`
  when this backend was writing the collection during the check, so chunks the
  write had not stored yet are in neither number, and a batch it stored during
  the check may be in neither. A count that failed is stored as
  `matches: null`, never as 0; the frames leave that key out. A `run_python`
  step adds `analysis` (its number in the turn, `null` when the run made none),
  `passages`, `tables` and `charts`;
- `reason`: an `agent.reason` token, or `null` (see
  [Limits and reasons](retrieval-and-agents.md#limits-and-reasons)).
  `answer_cut` means the endpoint cut the answer at its length limit, so the
  answer may be incomplete; it replaces any earlier reason;
- `answer`: `plain` on a lookup; `split` or `empty` on an assessment, which
  also carries `evidence_chars`, where its source-backed part ends.

Such a turn reports `retrieval_mode: "agent"` (`"scoped"` on a scoped turn)
and `retrieval_query: null`.
`answer_mode` and `agent` are `null` on a plain turn, with one exception: a
plain answer an agent turn handed over because the endpoint refused tools
carries
`agent: {"steps": 0, "actions": [], "reason": "tools_unavailable", "answer": "plain"}`.

`analyses` holds what the turn's `run_python` runs kept (see
[Python on the evidence](retrieval-and-agents.md#python-on-the-evidence)), in
full, each with its stored `id`: `title`, `question`, `code`, `stdout`,
`tables`, `charts` (PNG data URIs) and `provenance`. It is empty when the turn
kept none, as every stateless turn does.

A session turn is refused with `409` when its session is pinned to another
collection, and while a question list is filling it
(`detail: {"message", "code": "question_run_active"}`, see
[`POST /sessions/question-runs`](#post-sessionsquestion-runs)): both would
append turns at once. `/stream_query` refuses the same way, before its stream
opens.

### `POST /stream_query`

Same inputs as `/query`, streamed as SSE `data:` frames with no `event:` line:

- `{"token": "..."}` — answer text as it is generated.
- `{"agent": {"step": 1, "action": "search", "detail": "...", "found": 3}}` —
  one step of an agent turn, sent as it happens. `found` counts the passages the
  step added to the evidence or extended. `action` is one of:
  - the tool that ran, with its main argument in `detail`: `search` (the
    model's query), `search_images` (the visual cues it looked for),
    `keyframes` (the clip's name, ending in ` #n` when one frame was asked for),
    `keyword` (the words it matched), `topics` (empty for a listing of the
    topics, `T<n>` for one topic's passages), `run_python` (the title it was
    given, or empty) or `read` (the passage number);
  - `note`: the text the round wrote before its calls, cut to 500 characters,
    with `found` 0. It arrives after the `token` frames it withdraws: discard
    the answer text so far, and treat later tokens as a fresh answer. The first
    round's first try never streams, so its note withdraws nothing;
  - `seed`: a scoped turn's pinned passages, with `step` 0 and `found` their
    count;
  - `carried`: the passages a follow-up's earlier answers cite, which the turn
    starts out holding as its first sources, `[1]` onward, with `step` 0 and
    `found` their count. It comes with the turn's first model call that gets an
    event (see
    [Carried evidence](retrieval-and-agents.md#carried-evidence)).

  A `keyword` step adds three keys. A frame leaves out a key that is unset, and
  keeps a `matches` of `0`:

  - `field`: the field it matched, `text`, `author`, `network` or `uuid`;
  - `matches`: the exact number of indexed chunks that contain every word;
    absent when the count failed;
  - `unchecked`: the chunks the keyword index does not cover, so `matches` may
    be that much too low; absent when it covers all.

  A frame never carries `writing`: only the stored step says that the
  collection was being written during the check, in the `agent.actions` of
  `/query`, of the final envelope below, and of an agent turn's message in
  `GET /sessions/{session_id}/history`.

  ```json
  {"agent": {"step": 2, "action": "keyword", "detail": "Kontrollgruppe", "found": 1, "field": "text", "matches": 3, "unchecked": 2}}
  ```

  No other step carries these keys.

  `answer` is found only in trails stored by the earlier assessment pipeline,
  and never streams.
- `{"retry": {"query": "..."}}` — a corrective retry is replacing the answer
  streamed so far. It follows only a plain lookup, a `tools_unavailable`
  fallback included, never a turn that streamed `agent` frames.
- `{"error": "Internal server error", "code": "..."}` — the turn failed;
  `code` is `embedding_unavailable`, `context_overflow` or `generation_failed`.
  It is the last frame: no envelope follows, and an agent turn that fails stores
  nothing.
- The final envelope — `/query`'s fields with the text under `response` instead
  of `answer`, plus `reasoning` (and `retried` / `retry_query` after a
  corrective retry). An agent turn adds `answer_mode` and `agent`; a plain turn
  carries neither key, except the `tools_unavailable` fallback's `agent`. Every
  final frame carries `analyses`, as `/query` does.

### `POST /search`

Full-text keyword search over the chunk text of the caller's collection. Pure
local lookup — one native Qdrant scroll, **no embedding call and no
inference** — which is what makes it fast enough to drive a search box.

Request:

```json
{
  "question": "berlin konferenz",
  "collection": "<logical name>",
  "metadata_filters": [],
  "limit": 50,
  "cursor": null
}
```

- `question` — whitespace-separated keywords. **All** must match the same
  chunk, in any order.
- `metadata_filters` — the same `MetadataFilterIn` shape as `/query`, ANDed
  with the keyword conditions so filters constrain the search.
- `field` — which payload field the keywords match: `text` (default, the
  chunk body), `author`, `network` or `uuid`. `422` on any other value.
  There is no `file_name` field: filter by filename with `metadata_filters`.

  One option can cover several payload keys, and the query must be satisfied
  by **one** of them: `author` searches `reference_metadata.author`,
  `vanity`, `posting_author` and `posting_vanity` (the last two are what an
  image or transcript inherits from its parent posting), plus the numeric
  `author_id` / `posting_author_id`.

  Names match case-insensitively on word prefixes, with a multi-word query
  required to occur as a contiguous phrase in a single key. **Ids match
  exactly**, tried in both numeric and string form, because they are stored
  as numbers and a full-text matcher cannot touch a number; a query
  containing whitespace is never treated as an id.

  `uuid` is exact-match only. It searches the posting's own
  `reference_metadata.uuid` and the `posting_uuid` every derived image,
  keyframe and transcript segment carries, so one paste returns the post and
  all of its artifacts. The pasted form and its dash-normalised twin are both
  tried (exports store it undashed). A multi-word query matches nothing.

  A field whose keys are not all indexed correctly answers
  `status: "not_indexed"` — run `make search-index` once. The `_images`
  companion is searched only for `text`, `author` and `uuid`.
- `limit` — hits per page, `1..500` (default `50`).
- `cursor` — opaque page cursor from a previous response.

Response:

```json
{
  "status": "ok",
  "hits": [
    {
      "id": "<qdrant point id>",
      "chunk_id": "...",
      "filename": "...",
      "page": 3,
      "row": null,
      "preview": "...",
      "kind": "text",
      "entity_types": ["LOC"],
      "est_tokens": 412,
      "truncated": true
    }
  ],
  "total": 14,
  "next_cursor": null,
  "index_status": {
    "indexed": true,
    "total": 724,
    "with_search_text": 724,
    "missing": 0,
    "complete": true
  }
}
```

`preview` is capped at 600 characters; `truncated` says whether there is more.
Fetch the whole chunk on demand with `GET /search/chunk?id=<point id>` — it
returns `{id, text}`, or `404` when the point is gone (re-ingestion mints new
ids, and an empty body would read as an empty chunk rather than a missing one).

Search covers two lanes: the collection's document chunks and its
`{collection}_images` companion, whose points carry an image's caption and tags.
`kind` is `"text"` or `"image"` — an image hit's body is a caption, not document
prose. The lanes run in sequence and a page fills across the boundary, so a
short final page of text hits never strands the image hits behind it. `total`
covers both.

Matching semantics:

- **Case-insensitive**, including non-ASCII text. This depends on the
  `search_text` payload index (`PREFIX` tokenizer, `lowercase=true`) — an
  un-indexed `MatchText` only case-folds ASCII, so German title-case tokens
  would not match their lowercase form.
- **Prefix**, not substring: `Partei` finds `Parteitag`, but `tag` does not.
  German compounds are head-final, so the discriminating fragment is normally
  the start of the word.
- Coarse parent chunks are excluded, so a hierarchical collection does not
  return both a parent and its child for one logical hit.

Status and errors:

- `status: "ok"` — every point in the collection is indexed, so an empty `hits`
  list means "no matches" and nothing else.
- `status: "partial"` — some points are not indexed, so **the hit list is
  incomplete**: a backfill is running or was interrupted.
  `index_status.missing` says how many chunks are still unsearchable. This is a
  distinct status rather than a nested field precisely so a client cannot miss
  it by ignoring `index_status` — a search that silently under-returns is the
  worst failure mode for an investigative tool.
- `status: "not_indexed"` — no point carries the field; the collection has
  never been backfilled. `hits` is empty. Run
  `make search-index COLLECTION=<name>` once.
- `422` — the query is blank, or a keyword is shorter than 2 characters. Such a
  keyword cannot be indexed and would contribute a condition that never
  matches, silently reducing the whole search to zero hits.
- `404` — the collection is not owned by the caller.

### `GET /search/chunk`

Returns one chunk's full text as `ChunkOut` — `{"id": str, "text": str}`.
Query params: `id` (the Qdrant point id carried on a search hit) and the
usual owner-gated `collection`. Search hits carry a capped preview; this
backs expanding a single hit without inflating every search response with
text most hits never need.

### `GET /search/export.csv`

Streams **every** matching chunk as CSV — the exhaustive, chunk-level
counterpart to `/search` above, and what an investigator downloads to work
with a result set outside the app. One lane, mirroring `/search` and
exported exactly as it returns: this export must never show more, or fewer,
rows than the panel does for the same query.

Query parameters:

- `collection` — caller's logical collection; falls back to the process
  default when omitted.
- `question` — whitespace-separated keywords. **Optional**: a blank
  `question` exports the whole filtered collection rather than being
  refused — the panel itself never issues a blank query, but a full dump is
  a legitimate export.
- `field` — as above (default `text`).
- `metadata_filters` — JSON-encoded array, same shape as `/query`.
- `session_id` — a session whose stored chat scope counts as "marked",
  unioned with `marked_ids`.
- `marked_ids` — comma-separated Qdrant point ids to mark, for a selection
  made before a session exists.

Mirrors `/search`: the same AND-of-keywords prefilter, the same phrase
post-filter on a multi-word query (a chunk containing both words far apart
does not count), and the same `{collection}_images` companion scroll for a
field an image point can carry — an image hit the panel shows is a row here
too, with `kind=image`.

Columns (`SEARCH_EXPORT_COLUMNS`): `marked`, `kind`, `source`, `page`, `row`,
`chunk_id`, `chunk_text`, `network`, `author`, `author_id`, `vanity`, `url`,
`timestamp`, `posting_network`, `posting_author`, `posting_author_id`,
`posting_vanity`, `posting_timestamp`, `posting_url`, `posting_text`,
`type`, `uuid`, `posting_uuid`, `posting_id`, `media_id`, `speaker`,
`language`, `detected_language`, `source_file`. Unlike a citation card's
truncated preview, `chunk_text` is always the chunk's **full** text. `kind`
is `text` or `image`, mirroring `/search`. `marked` is `true` when the row's
point id is in `session_id`'s stored scope or in `marked_ids`, so a prior
hand-picked selection can be recovered from a re-export.

Rows are sorted by `source`, then `page`, then `row`.

Status and errors:

- `200` — a `text/csv; charset=utf-8` streamed attachment (a UTF-8 BOM, then
  the header row, then one row per matching chunk). An empty collection
  streams a header-only CSV rather than erroring — there is nothing to
  index, so it is not a missing backfill.
- `409` — a keyword search (`question` non-blank) runs over a collection
  that is unindexed or only **partially** indexed for `search_text`
  (`make search-index` still running or interrupted), or, when `field` is
  not `text`, whose field index is missing outright. Unlike `/search`,
  which can carry `status: "partial"` beside a banner, a downloaded CSV has
  no channel of its own to report incompleteness, so this is refused
  outright rather than risk a truncated file being filed as the complete
  evidence. Also `409` when the matching set exceeds the row cap
  (`MAX_EXPORT_ROWS`, 50,000 chunks) — the same reasoning: a silently
  truncated file is indistinguishable from a complete one once downloaded,
  so an oversize export is refused rather than cut short. Narrow the query
  or add metadata filters and try again.
- `422` — `field` is not one of the whitelisted values, a non-blank
  `question` parses to no usable keyword (every word shorter than the index
  minimum), or `metadata_filters` is not valid JSON.
- `404` — the collection is not owned by the caller.

### `POST /summarize`

Serves the collection's cached tree summary, or queues a rebuild. Query
parameters: `refresh` (bool, default `false`) forces a rebuild even when a
cached summary exists; `collection` is the caller's logical collection name
— optional on a cache read (falls back to the process-default active
collection) but **required** (`400` otherwise) whenever a build must be
queued, since a job snapshot must never leak the owner-namespaced physical
Qdrant name back to a client.

| Status | Meaning |
|---|---|
| `200` | Cache hit — `SummarizeOut` body below. |
| `202` | Cache miss, or `refresh=true` — a `kind="summary"` job was queued; `{"job_id": "…"}`. Progress arrives on `GET /ingest/jobs/events` (`summary_started` / `summary_progress` / `summary_completed`), the same owner-multiplexed stream ingest jobs use. |
| `400` | `collection` omitted while queuing a build. |
| `404` | Caller does not own the collection. |
| `409` | A summary build is already in flight for this collection — `detail` carries `{"message", "job_id"}` of the running job. |

A collection that has never been summarized, or whose last automatic build
failed, has no degraded fallback: this endpoint answers `202` and builds one in
the background. The SPA therefore does not open the Summary tab against it —
it probes with `GET /summarize` first and reaches this route only when an
operator presses Create or Refresh.

### `GET /summarize`

The read-only half. Returns the cached summary — the identical body the POST's
cache hit returns, built by the same `_cached_summary_payload` — or reports that
there is none. **It never queues a build.** Query parameter: `collection`, the
caller's logical name, optional here (this path creates no job, so the
process-default fallback is safe) unlike on the POST.

| Status | Meaning |
|---|---|
| `200` | Cache hit — the `SummarizeOut` body below. |
| `204` | Nothing cached for this collection. No body, no job queued. |
| `404` | Caller does not own the collection. |

The split is by HTTP method rather than a flag on the POST because the SPA
fires this whenever the Summary tab opens. A build is a minutes-long job of up
to `SUMMARY_MAX_LLM_CALLS` model calls, so a caller who forgot to pass some
`queue=false` would start one by merely looking; a handler with no queue branch
cannot. `204` rather than `404` on a miss keeps "there is nothing here yet"
distinguishable from "you may not read this", which `404` already means.

`200` response (`SummarizeOut`):

```json
{
  "summary": "...",
  "sources": [{...}],
  "summary_diagnostics": {
    "total_documents": 100,
    "covered_documents": 72,
    "coverage_ratio": 0.72,
    "uncovered_documents": ["..."],
    "coverage_target": 0.7,
    "coverage_unit": "documents",
    "candidate_count": 100,
    "deduped_count": 72,
    "sampled_count": 24,
    "partial": false,
    "llm_calls": 143
  },
  "validation_checked": true,
  "validation_mismatch": false,
  "validation_reason": null
}
```

`total_documents`/`covered_documents`/`candidate_count`/`deduped_count` are
now unit counts, not document-sample counts — `coverage_unit` is
`"documents"`, `"posts"`, or `"units"` depending on what the collection's map
units turned out to be. `partial` is `true` when `SUMMARY_MAX_LLM_CALLS` cut
the build short — skipping units, truncating one unit's windows, or stopping
a reduce-fold tier early — so the summary does not reflect the whole
collection. A `200` may therefore carry `partial: true`: every build that
*completes* is cached, including a capped one and one over an empty
collection, and the SPA's coverage banner renders an explicit "incomplete
summary" notice for it. Only a build that fails mid-way caches nothing (it
fails its job instead). Caching a partial build is deliberate: `/summarize`
answers `200` solely from the cache, so a build that is never cached is never
served — the client's post-completion refetch would miss, silently queue
another full build, and report a failure, forever for an empty collection.
`SummaryConfig` (see
[configuration.md](configuration.md#summarisation--summaryconfig)) controls
these knobs. `partial` is declared on the `SummaryDiagnosticsOut` Pydantic
model; `llm_calls` is present on the wire but not declared (the route is
`response_model=None`, so nothing strips it).

### `GET /collections/ner`

Returns the full cached NER result for the active collection.

### `GET /collections/ner/stats`

Response (`NERStatsOut`):

```json
{
  "totals": {"entities": 1234, "relations": 56, "documents": 78},
  "top_entities": [{...}],
  "entity_types": [{...}],
  "top_relations": [{...}],
  "documents": [{...}]
}
```

### `GET /collections/ner/search`

Entities of the collection, as `NERSearchOut`. The parameters choose one of
three modes (`entity_type` applies to the first two):

- **Search** (default) — the best matches of `q`, up to `limit` (default
  `100`): `{"results": [...]}`.
- **List** — with `sort` (`mentions`, `name` or `documents`) or `cursor`: one
  page of every entity whose name or one of whose variants `q` matches, plus
  `next_cursor`, `total`, and `types`, which counts the entities per type under
  `q` whatever `entity_type` says.
- **Lookup** — with `entity_key` (`"<text>::<type>"`): the entity that key names
  under any of its spellings, or an empty `results`.

```json
{
  "results": [{"text": "Acme", "type": "ORG", "mentions": 9, "source_count": 3}],
  "next_cursor": null,
  "total": 1,
  "types": [{"type": "ORG", "count": 1}]
}
```

### `GET /collections/ner/graph`

Returns a derived entity graph (`NERGraphOut`) for the active collection,
powering the Analysis NER **Graph** view. Nodes are the top `top_k_nodes`
(default 80, max 500) entities by mention count; edges combine extracted
relations with co-occurrence links above `min_edge_weight`. `entity_merge_mode`
matches the other NER views. Node `id` is a cluster key — clients map a node
back to an entity for drill-down via its `text`/`type` fields.

```json
{
  "nodes": [{"id": "acme::org", "text": "Acme", "type": "ORG", "mentions": 9}],
  "edges": [{"source": "acme::org", "target": "rivertown::loc", "label": "located_in", "kind": "relation", "weight": 3}],
  "meta": {"node_count": 80, "edge_count": 142}
}
```

### `GET /collections/ner/sources`

One page of NER-bearing source rows. **Always paginated** — there is no
full-list mode. Query params: `cursor`, `limit` (1–500, default `50`),
`entity_key` / `entity_text` / `entity_type` filters, `entity_merge_mode`
(`orthographic` | `exact` | `resolved`, default `orthographic`) and
`collection`. With `entity_merge_mode="resolved"` the filter expands to the
canonical entity's sibling aliases, so the drill-down matches the merged
mention count. A row judged from an image also carries the image's parts
apart: `ocr_text` (the words printed in it, one line per line, blank lines
dropped), `image_description` and `image_tags`, each only when present.
`chunk_text` stays the text NER read. The rows can be searched and ordered, see
[Narrowing the findings](#narrowing-the-findings); `total` counts them across
every page.

### `GET /collections/ner/sources/facets`

Counts the rows `GET /collections/ner/sources` returns for the same parameters;
see [Narrowing the findings](#narrowing-the-findings).

### Narrowing the findings

`GET /collections/ner/sources`, `GET /collections/hate-speech`, their `/facets`
and their CSV exports take the same parameters, so the rows, the counts and the
file answer the same question:

| Parameter | Meaning |
|---|---|
| `q` | Text a row must contain, up to 500 characters, ignoring case and line breaks: in its text, file name or author, an image's words, description and tags, or a hate-speech finding's reason. |
| `document` | One document, by its `key` from the facets: the file hash, or the file name of a row without one. |
| `sort` | `source` (document, then position in it), `time_desc`, `time_asc` (the posting's timestamp; rows without one last) or `category`. Without it the rows keep the stored order. Facets ignore it. |
| `report_id` | A report of the caller's in this collection, else `404`. Alone it only adds `in_report` to the facets. |
| `hide_in_report` | With `report_id`: leaves out the findings that report holds. |

A cursor counts positions before that hiding, so findings added to the report
between two pages do not make the next page skip any.

The facets answer:

```json
{
  "total": 412,
  "matched": 37,
  "in_report": 5,
  "categories": [{"category": "religion", "count": 30}, {"category": "gender", "count": 21}],
  "documents": [{"key": "<file_hash>", "file_hash": "<file_hash>", "filename": "letter.pdf", "count": 12, "in_report": 3}],
  "documents_total": 9
}
```

`total` counts the findings before any of these parameters, `matched` those they
leave. `in_report` counts the findings these parameters match that the report of
`report_id` holds, whether `hide_in_report` leaves them out or not, and is `0`
without a report. Each breakdown ignores its own parameter and keeps the others, so the
categories above still list what choosing another one would show. `categories`
stays empty for entity findings. `documents` is cut at 1000, most findings
first; `documents_total` counts them all.

### `POST /collections/ner/warm`

Pre-warms the NER aggregate cache for the caller's collection on a worker
thread, so the first `/collections/ner/stats` after a collection switch does
not pay the full Qdrant scroll on a user interaction. Safe to call
concurrently — the cache is keyed per collection and tolerates repeat loads.

### `GET /collections/hate-speech`

Returns the list of chunks flagged by hate-speech detection as
`HateSpeechOut`. Each row's `basis` is `image` when the verdict was judged
from an image's printed words, description and tags, and `text` otherwise.
An image's row carries those parts apart as `ocr_text`, `image_description`
and `image_tags`, like the NER source rows. `category` and `min_confidence`
filter the findings; the parameters under
[Narrowing the findings](#narrowing-the-findings) search and order them, and
`total` counts them across every page.

### `GET /collections/hate-speech/facets`

Counts those findings by category and by document; see
[Narrowing the findings](#narrowing-the-findings). Takes `category` as well.

### `GET /collections/documents`

Lists the documents currently stored in the active collection.

A document whose chunks carry topic values also has `topics`: one
`{"topic": "<run_id>:<topic_id>", "count": n}` per value, the largest count
first and ties by value. The values are the stored `docint_topic` payloads, so
they can include the unassigned `"<run_id>:-1"` and, after an interrupted job,
another run's values; the Inspector shows only the active run's topics. The
paginated form reads a per-collection cache, which a topics job run through the
API drops when it writes and a CLI run cannot (see
[topics.md](topics.md#limitations)).

### `GET /collections/documents/count`

Returns `{"count": int}` — the number of unique documents in the caller's
collection. Backed by the same per-collection cache as
`/collections/documents` pagination, so the first call after a collection
switch pays the scroll once and the dashboard KPI then reads from cache.

### Collection CSV exports

The React UI streams collection-wide CSVs from the backend so the browser never
accumulates the whole result set in memory. Export endpoints are **owner-gated
by the collection name in the path** — there is no "select" step, so they are
stateless and usable from any client with HTTP access to the backend. Behind a
trusted proxy, pass the user header (e.g. `-H 'X-Auth-User: alice'`), plus the
shared secret (`-H 'X-Edge-Secret: …'`) when `DOCINT_EDGE_SECRET` is set —
without it the user header is ignored. With `DOCINT_DEFAULT_IDENTITY` set and
no `DOCINT_EDGE_SECRET`, the user header is optional. `404` when the collection
is not owned by the caller.

| Route | Contents | Schema |
|---|---|---|
| `GET /collections/{name}/export/documents.csv` | One row per document, read from `RAG.list_documents()`. | `DOCUMENT_COLUMNS` |
| `GET /collections/{name}/export/entities.csv` | Top entities by mention frequency (`rank,entity,type,mentions`), mirroring the CLI's `query --entities`. Query params: `top_k` (default `50`), `min_mentions` (default `1`), `entity_type`, `entity_merge_mode`. | `ENTITY_STATS_COLUMNS` |
| `GET /collections/{name}/export/hate-speech.csv` | The hate-speech findings table, filtered by the same logic as `GET /collections/hate-speech`. Query params: `category`, `min_confidence`, and those under [Narrowing the findings](#narrowing-the-findings). | `HATE_SPEECH_COLUMNS` |
| `GET /collections/{name}/export/ner-sources.csv` | Per-source entity findings — the rows the SPA's entity inspector shows. Query params: the same `entity_key`, `entity_text`, `entity_type` and `entity_merge_mode` as `GET /collections/ner/sources`, and those under [Narrowing the findings](#narrowing-the-findings). | `NER_SOURCE_COLUMNS` |

Both findings exports end with `ocr_text`, `image_description` and
`image_tags` (tags comma-separated), filled for a finding judged from an image
and blank otherwise.

The examples below assume the API is reachable on port 8000; under Docker the
backend publishes no host port, so run them from inside the network or through
the gateway.

```bash
curl -O "http://localhost:8000/collections/my_collection/export/entities.csv"
curl -O "http://localhost:8000/collections/my_collection/export/hate-speech.csv"
curl -O "http://localhost:8000/collections/my_collection/export/documents.csv"

# The entities export honours the same merge modes as the Analysis view --
# pass entity_merge_mode=resolved to stream the durable canonical entities
# (run `make resolve` first; falls back to orthographic if not resolved).
curl -O "http://localhost:8000/collections/my_collection/export/entities.csv?entity_merge_mode=resolved"
```

### Data extracts

A written extract of everything ingested — full transcripts, keyframe
descriptions, image captions and OCR text, document text, and the posting each
artifact belongs to. See [extracts.md](extracts.md) for the bundle layout and
the caps.

Owner-gated by the collection name in the path, like the CSV exports above:
`404` when the collection is not owned by the caller.

| Route | Contents |
|---|---|
| `POST /collections/{name}/extracts` | Queue a build. `202 {"job_id"}`; `409 {"message","job_id"}` while one is in flight. Optional body `{"target": "<source id>", "reference_number": "<case file>", "operator": "<name>"}`. |
| `GET /collections/{name}/extracts` | `{"extracts": [...]}`, newest first, read from the on-disk store rather than the job registry (jobs are in-memory and evicted; the archives outlive them). |
| `GET /collections/{name}/extracts/{extract_id}/download` | The ZIP bundle. `404` on an unknown or malformed id. |
| `DELETE /collections/{name}/extracts/{extract_id}` | `{"ok": true}`; `404` when unknown. |
| `GET /collections/{name}/sources/{source_id}/extract.{md,pdf,zip}` | One source, rendered on the request. Optional `reference_number` / `operator` query parameters. `404` unknown; `413 {"message","units"}` above `EXTRACT_SYNC_MAX_UNITS`; `503` when the PDF engine is unavailable. |

A collection build runs as a `kind="extract"` job on the shared
owner-multiplexed stream (`GET /ingest/jobs/events`), framed as
`extract_started` / `extract_progress` / `extract_completed`. The terminal
frame and the job snapshot both carry the stored `artifact`.

`source_id` is whichever identity the caller holds — a document's file hash, a
media file's content hash, a standalone image's id, or a posting uuid. A social
export dossier's file hash expands to every post recorded in it, which is what
the `413` exists for: the caller queues a targeted job instead of receiving a
truncated bundle.

`reference_number` and `operator` are the case file and case worker printed on
the rendered PDF, which is written as the curated report's appendix. Both are
client-supplied, as the report's own are: the trusted-header principal carries
a username, not a display name. The SPA sends the active report's values, and
they are stored on the bundle's sidecar so the listing carries them back.

```bash
curl -X POST "http://localhost:8000/collections/my_collection/extracts"
curl -O "http://localhost:8000/collections/my_collection/sources/<file_hash>/extract.zip"
```

All CSV schemas are defined in `docint/utils/csv_stream.py`, which the
streaming endpoints and the `query` CLI share — so both produce byte-identical
CSVs for the same collection. For batch jobs that take many minutes (or should
not hold an HTTP connection open), run the CLI inside the backend container
instead; see [cli-reference.md](cli-reference.md#query--batch-chat-summaries-exports).

### Topics

A collection's active topic run, its coverage and the chunks in each topic.
Runs, the assignment rule and the store are in [topics.md](topics.md).

Owner-gated by the collection name in the path, like the CSV exports above:
`404` when the collection is not owned by the caller. While `TOPICS_ENABLED` is
off, every route here answers `404`.

| Route | Contents |
|---|---|
| `POST /collections/{name}/topics` | Queue a job. Optional body `{"action": "build" \| "discover" \| "align" \| "reduce" \| "relax"}` with the action's settings (below), `build` when omitted. `202 {"job_id"}`; `409 {"detail": {"message", "job_id"}}` while a topics job is in flight for the collection; `400` for any action but `build` when none is and the collection has no usable run; `422` for a setting the action does not take or out of range. |
| `GET /collections/{name}/topics` | The active run's overview (below); `204` when the collection has no usable run. |
| `GET /collections/{name}/topics/tuning` | What fine-tuning starts from (below); `204` when the collection has no usable run. |
| `GET /collections/{name}/topics/{topic_id}/evidence` | `{"topic", "sources"}`: the topic's chunks nearest its centre, closest first. `limit` 1–20, default 5. |
| `GET /collections/{name}/topics/{topic_id}/documents` | `{"documents": [{"file_hash", "filename", "count"}], "more"}`: the topic's chunks counted per source file, largest first. `limit` 1–500, default 50; `more` says the list was cut. |
| `GET /collections/{name}/topics/{topic_id}/chunks` | `{"items", "next_cursor"}`: one page of the topic's chunks. `limit` 1–200, default 50; pass `next_cursor` back as `cursor`. `400` for a malformed cursor. |

The settings of a job, each taken by its action only:

| Setting | Action | Value |
|---|---|---|
| `min_topic_size` | `build` | 2 to 10,000: the smallest topic the fit may form, in place of `TOPICS_MIN_TOPIC_SIZE` and the automatic size. |
| `run_id` | `reduce`, `relax` (required) | The run the request was drawn up against. Another active run ends the job refused with `run_changed`. |
| `groups` | `reduce` (required) | Lists of two or more topic ids, no id in two lists, at most 10,000 lists: the topics read as one. `[]` undoes the reduction. |
| `threshold` | `relax` | 0.01 to 0.99, used to two decimals: the lowered bar. `null` or omitted undoes the last relax and only measures. |

A topic the active run lacks answers `404`, and so does `-1`: unassigned chunks
are counted, never listed. A topic a reduction merged into another is no
longer one of the run's topics, and answers `404` too; the group it joined
answers for all its members. Each detail route accepts an optional `run_id`;
it returns `404` if that run is no longer active. The SPA sends the overview's
run id so a rebuild cannot put a new topic's passages under an older label.
A run built before the collection was deleted and
created again is no usable run. Each entry of `sources` and `items` is shaped
like a chat source, without `preview_url`, `document_url` and
`image_collection`, which would name the physical collection.

The overview:

```json
{
  "run_id": "20261025-101500-a1b2c3",
  "created_at": "2026-10-25T10:15:00+00:00",
  "updated_at": "2026-10-25T10:21:42+00:00",
  "embed_model": "BAAI/bge-m3",
  "embed_model_changed": false,
  "params": {"seed": 42, "min_topic_size": 10, "nr_topics": 0, "top_n_words": 10, "min_df": 2,
             "max_df": 0.8, "fit_max_points": 100000, "min_text_chars": 40, "admit_percentile": 5.0,
             "merge_min_similarity": 0.7},
  "leaf_count": 14,
  "coverage": {"total": 4000, "assigned": 3510, "unassigned": 420, "pending": 70},
  "topics": [
    {"id": 2, "members": [2, 9], "label": "Alpha and beta",
     "description": "The passages compare alpha and beta. They name the delta survey and the gamma station. Some treat beta as a variant of alpha. Others hold the two apart. Both readings cite the same field notes.",
     "keywords": [["alpha", 0.0412], ["beta", 0.0377], ["gamma", 0.0201]],
     "size": 640, "share": 0.16, "origin": "build", "added_at": "2026-10-25T10:14:21+00:00",
     "first_seen": "2026-03-02T09:14:00+00:00", "last_seen": "2026-09-30T17:05:00+00:00"}
  ]
}
```

- `coverage.total` counts the eligible chunks (every chunk but coarse
  parents); `assigned` those in one of the run's topics, `unassigned` those the
  run placed in none (`-1`), and `pending` those it has not placed yet.
- `topics` is ordered by `size`, largest first, then by `id`. `share` is
  `size / total`, a fraction from 0 to 1 rounded to four places. A topic's
  `members` are the run's own topics it is read as: its own id alone, or every
  topic a reduction merged into it, the lowest of which is its `id`.
  `leaf_count` counts the run's own topics before any reduction.
- `description` is the topic's summary of four to five sentences, written by
  the chat model when the topic was added (empty when no label was written; a
  run built before summaries grew may still carry one sentence).
- `origin` is `build`, or `discover` for a topic a later discover added.
  `first_seen` and `last_seen` are ISO-8601 UTC, or `null` when no chunk of the
  topic carries a timestamp.
- `embed_model_changed` is true when the configured embedding model is not the
  one the run was built with; the SPA then suggests a rebuild.
- `params` are the settings the build ran with.

The tuning view:

```json
{
  "run_id": "20261025-101500-a1b2c3",
  "min_topic_size": 10,
  "leaves": [{"id": 2, "label": "Alpha and beta", "fit_size": 512, "size": 640}],
  "merges": [[2, 9, 0.871203], [4, 7, 0.812004]],
  "groups": [[2, 9]],
  "group_labels": {"2,9": "Alpha and beta"},
  "relax": {"threshold": 0.42, "histogram": [0, 0, 3, 12, 41], "applied": 380, "stale": false}
}
```

- `leaves` are every topic of the run before any reduction, in id order.
- `merges` is the tree a reduction follows: per step the two clusters it
  joins, each named by its lowest topic id, and their similarity, closest
  first. The first `k - n` steps leave `n` of the `k` topics; the SPA cuts it
  itself and sends the groups.
- `groups` are the stored reduction; `group_labels` the labels written for
  groups, keyed by their members joined with commas.
- `relax` describes the last relax: the bar applied now (`null` when none
  is), the `histogram` of the best cosine of every chunk the rule leaves out,
  100 counts for bins of 0.01 from 0 (shortened above; `null` before the
  first relax), how many chunks are placed
  under the bar now, and `stale` when there is no histogram or the pool it
  counted has changed since.

A job runs as `kind="topics"` on the shared stream (`GET /ingest/jobs/events`),
framed as `topics_started` (`collection`, `action`), `topics_progress`
(`message`, `stage`, `done`, `total`) and `topics_completed`, which carries
`empty` and, once the job did something, the `artifact`
`{"action", "run_id", "topics", "added", "assigned", "deferred"}`. A refusal
completes the job as `empty` with a coded `warning`, which for a sample too small
to fit also carries `found` and `needed`; a failure is the `error`
frame with `code: "topics_failed"`, after a coded `warning` when the fit
service was at fault. The job snapshot (`GET /ingest/jobs/{job_id}`) carries
`action` and the same `artifact`. The stages, the warning codes and the endpoint
faults are in [topics.md](topics.md#jobs-and-events).

```bash
curl -X POST "http://localhost:8000/collections/my_collection/topics" \
  -H 'Content-Type: application/json' -d '{"action": "build"}'
curl "http://localhost:8000/collections/my_collection/topics"
```

A topic narrows `/query`, `/stream_query` and `/search` as a metadata filter:
`{"field": "docint_topic", "operator": "eq", "value": "<run_id>:<topic_id>"}`,
or for a merged topic one rule over all its members,
`{"field": "docint_topic", "operator": "in", "values": ["<run_id>:2", "<run_id>:9"]}`.
Image points carry no topic keys, so the rule selects text chunks only. An
answer under a rule naming a topic key is built from the matching chunks alone,
without their parent sections or a posting's linked siblings.

## Reports

Reports are the Report Builder's persistence layer: an owner-scoped, curated
selection of chat answers and findings, each **snapshotted at add-time** so a
later re-ingestion never changes a finished report. See
[reports.md](reports.md) for the workflow and the export formats.

A report belongs to one collection and is reachable only from it. Every
`/reports/{report_id}*` route takes the caller's active logical collection as
the required `collection` query parameter, and answers `404` when the report
(or item) is missing, owned by another principal, **or** belongs to another
collection — existence never leaks. The collection check runs before the
request body is read, so a refused add writes nothing.

### `POST /reports`

Creates an empty report in a collection (`ReportCreateIn`: `title` and
`collection_name`, both required, plus optional `operator`,
`reference_number`, `session_id`); `422` without a collection. The document
overview is captured once at create time; that capture is fail-soft — a Qdrant
hiccup leaves the snapshot null rather than failing creation.

### `GET /reports`

Lists the caller's reports in one collection (`ReportListOut` —
`{"reports": [...]}`). The `collection` query parameter is required; there is
no listing across collections.

### `GET /reports/unassigned`

Lists the caller's reports that belong to no collection (`ReportListOut`).
These are reports created before every report had to name its collection, and
no collection reaches them. Takes no `collection`.

### `POST /reports/unassigned/{report_id}/assign`

Places such a report in the collection named by the required `collection`
query parameter, which must be one of the caller's own (`404` otherwise). Only
a report without a collection is assigned, so this never moves a report between
collections: one that already has a collection, another owner's, or a missing
one answers `404`. The document overview is captured as at create, and just as
fail-soft. Returns the report.

### `GET /reports/{report_id}`

Returns one owned report together with its ordered items.

### `PATCH /reports/{report_id}`

Updates a report (`ReportUpdateIn`) — title, case metadata, or the contents
toggle. Only non-null fields apply.

### `DELETE /reports/{report_id}`

Deletes the report and its items. Returns `{"ok": true}`.

### `POST /reports/{report_id}/collection-overview/refresh`

Recaptures the frozen document-overview snapshot from the collection's
*current* documents. `502` when the manifest build fails.

### `POST /reports/{report_id}/items`

Adds a snapshotted artifact (`ReportItemIn`: `artifact_type`, `dedupe_key`,
`snapshot`, optional `note`). The renderers know `chat_answer`,
`entity_finding`, `hate_speech_finding`, `analysis` (sent as
`snapshot: {"analysis_id": …}` alone, the server building the rest from the
stored row), `summary` and `topics` (one item for
a whole topic run: `collection`, `run_id`, `run_updated_at`, `coverage`
`{total, assigned}` and `topics`, each `{id, label, keywords, size, share,
description}`, keyed `topics:<collection>`). Idempotent by `dedupe_key`, so
re-adding the same chunk returns the existing item. Image-bearing snapshots are enriched with a
frozen thumbnail on the way in, from the report's own collection, which the
collection check makes the one the artifact was retrieved from.

### `POST /reports/{report_id}/items/batch`

Adds many artifacts in one request (`ReportItemBatchIn`: `items`, a list of
`ReportItemIn`). Backs the Analysis screens' "Add all", where an investigator
takes every finding of an entity or the whole hate-speech set into the report
at once.

Idempotent like the single add: an artifact the report already holds is
counted in `skipped`, never stored twice, so the call is safe to retry. All
image-bearing snapshots in the batch are enriched from **one** companion
scroll. Answers with counts — `{"added", "skipped", "updated", "item_count"}`
— rather than the items, so a batch of hundreds is read back by one report
refetch.

`updated` counts the one amendment a duplicate can make. An entry whose
snapshot carries a `translation` the stored snapshot lacks merges it in and
counts as `updated` rather than `skipped`; a finding is usually added before
anyone translates it, and a frozen snapshot is otherwise never revisited. The
merge writes only that key, only onto a snapshot without one, and never
replaces a translation already stored. `added`, `updated` and `skipped`
together always account for every entry sent.

`422` on an empty list or above `REPORT_BATCH_MAX_ITEMS` items (default 2000,
env-tunable and advertised via `GET /config`, so a client can refuse an
oversize set before posting it); `404` when the report is missing or not owned.
A batch this size is several MB of snapshots, which is why the frontend nginx
gives the JSON API locations their own `DOCINT_API_MAX_BODY_SIZE` ceiling.

### `PATCH /reports/{report_id}/items/{item_id}`

Sets or clears an item's note (`ReportItemNoteIn`; `null` clears).

### `DELETE /reports/{report_id}/items/{item_id}`

Removes one item. Returns `{"ok": true}`.

### `POST /reports/{report_id}/items/reorder`

Reorders the report's items to the supplied id order (`ReportReorderIn`:
`item_ids`). Returns the reordered report.

### `GET /reports/{report_id}/export.{md,html,json,zip,pdf}`

Renders a finished report. All five share one owner check and one filename
stem derived from the report:

| Route | Media type | Disposition |
|---|---|---|
| `export.md` | `text/markdown; charset=utf-8` | attachment |
| `export.html` | `text/html; charset=utf-8` | inline (also the PDF source) |
| `export.json` | `application/json` | attachment |
| `export.zip` | `application/zip` | attachment — per-type CSVs, reusing the `csv_stream.py` schemas (`topics.csv`: one row per topic) |
| `export.pdf` | `application/pdf` | attachment — paginated, rendered by WeasyPrint |

`export.pdf` answers `503` when the PDF engine (WeasyPrint plus its native
libraries) is unavailable; the other four formats are unaffected. It renders
on the request, outside the render slot below, so behind the gateway a very
large report can outlast the proxy's read timeout — the SPA renders PDFs
through the job routes instead.

### PDF render jobs — `/reports/{report_id}/pdf`

| Route | Notes |
|---|---|
| `POST /reports/{report_id}/pdf` | Queue a render. `202 {"job_id"}`; `409 {"detail": {"message", "job_id"}}` while this report is already rendering; `404` for a report the caller does not own; `503` when the PDF engine is unavailable (no job is queued). |
| `GET /reports/{report_id}/pdf` | The newest rendered PDF as an attachment, named as the report was when it rendered. `404` when nothing is stored. |
| `GET /reports/{report_id}/pdf/status` | `{"job": <snapshot> \| null, "pdf": <record> \| null}` — the newest render job for this report (any status), and the stored PDF with `current: true` while the report is unchanged since it rendered (compared by `updated_at`). |

A render runs as a `kind="report_pdf"` job on the shared owner-multiplexed
stream (`GET /ingest/jobs/events`), framed as `report_pdf_started` (carrying
the report id as `target`) / `report_pdf_progress` (`stage`: `preparing`,
`layout` with the `page` reached, or `finishing`) / `report_pdf_completed`;
the terminal frame and the snapshot carry the stored record as `artifact`. It
waits for the WeasyPrint render slot collection extracts use
(`DOCINT_EXTRACT_CONCURRENCY`), and a waiting job emits no frames — the status
route is where a client sees it queued.

The report is read when the render starts. One PDF is kept per report
(`REPORT_PDF_DIR`), replaced by the next render and deleted with the report,
by hand or by its collection's deletion; a render that finishes after its
report was deleted discards what it wrote.

## Sessions

### `GET /sessions/list`

Returns `SessionListOut` — `{"sessions": [...]}`. Each entry is a row
from `conversations` via `SessionManager.list_sessions()`.

### `GET /sessions/{session_id}/history`

Returns `SessionHistoryOut` — `{"messages": [...]}` where each message
comes from `Turn` / `Citation`. An agent turn's assistant message also
carries its `answer_mode` and its `agent` trail, as does a plain turn that kept
a `tools_unavailable` trail; any other plain turn carries neither. A trail
stored by the earlier assessment pipeline may also carry `shortened`.

An assistant message whose turn kept analyses also carries `analyses`: one
summary each, `{id, index, title, tables, charts}`, with the tables' names and
shapes and the charts' names and sizes. The analysis itself is read from the
route below.

The `collection` query parameter (the caller's active logical collection) is
required. `404` unless the session is the caller's and is pinned to that
collection, so after a collection switch the browser's Back button cannot show
another collection's answers (from which they could be added to a report). An
unpinned legacy session belongs to no collection and is never served.

An assistant message carries `retrieval_target` (`all`, `documents` or
`visual`) — the evidence the turn answered under, as `POST /query` reports it —
whenever one was stored. The key is absent for a scoped turn, where the pinned
scope outranks the target and no retrieval ran, and for turns stored before the
field existed; absent never means `all`.

### `GET /sessions/{session_id}/analyses/{analysis_id}`

Returns one stored analysis in full, as `analyses` carries it, with
`provenance.collection` set to the caller's collection. `collection` is
required, and it is gated as the history is: `404` unless the session is the
caller's, pinned to that collection, and holds the analysis.

### `GET /sessions/{session_id}/sources.zip`

Streams an `application/zip` bundle of every source file cited in the
session, with an `attachment; filename="session-<id>-sources.zip"` header.
Citations are resolved to files by `file_hash` through the same lookup chain
as `/sources/preview` and deduplicated by hash. A source whose file cannot
be found is skipped rather than failing the download. A session owned by
another principal collapses to 404 — indistinguishable from "no sources".
Each entry is named after the citation's file name, keeping a folder upload's
relative path but never a leading `/` or a `..` segment.

### `DELETE /sessions/{session_id}`

Deletes the session and its turns/citations. A question list filling it stops
at its next question and never writes the session back.

### `POST /sessions/question-runs`

Queues a question list: every non-blank line of a text file is asked as a turn
of one new chat, one after another, as the `query` CLI asks a file's questions.
Request (`QuestionRunIn`):

```json
{
  "collection": "mydocs",
  "text": "Who signed the minutes?\nWhen was the pier closed?\n",
  "metadata_filters": [],
  "retrieval_target": "all",
  "reasoning": false
}
```

- `text` — the file's contents. The server splits it
  (`docint/utils/question_list.py`, the rule the CLI uses too): a byte-order
  mark is dropped, every line is stripped, blank lines are skipped, and nothing
  else is interpreted, so a line opening with `#` is a question.
- `metadata_filters`, `retrieval_target`, `reasoning` — as on `POST /query`,
  applied to every question and frozen when the run is queued.

Returns `202 {"job_id", "session_id", "questions"}`. The chat is created at
once, pinned to the collection, so a client can open it before the first answer;
until then it holds no turns and its history answers `404`. The run is a
`kind="questions"` job on the shared stream
([`GET /ingest/jobs/events`](#get-ingestjobsevents)), its `target` the chat:

- `questions_started` — `collection`, `target`.
- `questions_progress` — before each question and once at the end: `done`,
  `total`, `answered` and `failed`, the 1-based numbers of the questions not
  answered. Counts and numbers only: no question reaches a frame, a snapshot or
  a log line.
- `warning` — `code: "session_gone"` when the chat was deleted mid-run;
  `code: "questions_aborted"`, with `failed`, when three questions in a row
  failed.
- `questions_completed` — `artifact` is
  `{"session_id", "questions", "answered", "failed"}`.
- `questions_cancelled` — after `POST /ingest/jobs/{job_id}/cancel`, which
  lands after the question in flight (its answer stays), or once the chat is
  gone. After `questions_aborted` the run ends with `error`
  (`questions_failed`).

Each question is answered as a session turn that reads nothing of the turns
before it (see
[Questions of a list](retrieval-and-agents.md#questions-of-a-list)) and is
stored like a typed one, its validation included, so the chat reads as an
ordinary one and a turn typed afterwards follows it as usual. A question that
fails is skipped and leaves no turn; only its number in `failed` says so. A run
that answered nothing removes its chat. Questions run one after another; up to
`DOCINT_QUESTIONS_CONCURRENCY` runs (default 2) run at once across all users,
and one per collection and user.

Errors: `404` for a collection the caller does not own; `422` with
`detail: {"code", "limit", "index"}` — `empty`, `too_many` (more than
`QUESTION_LIST_MAX_QUESTIONS`, default 100) or `too_long` (a question longer
than `QUESTION_LIST_MAX_CHARS`, default 2000; `index` names the first) — a list
over a limit is refused whole, never cut; `409` with
`detail: {"message", "job_id", "session_id"}` while a list already runs in the
collection; `428` without a stated purpose where `AUDIT_REQUIRE_PURPOSE` covers
`query`. Jobs do not survive a backend restart: a run ended that way leaves the
questions answered so far in its chat.

### `PUT /sessions/{session_id}/scope`

Restrict a session's answers to a hand-picked set of chunks, selected from the
search panel. Request `{"chunk_ids": ["<point id>", ...]}`; response carries the
stored ids plus `est_tokens`, `usable_tokens` and `missing`.

Scoped answering splices the chosen chunks straight into the prompt, so the
selection is bounded by the chat context window rather than by a top-k. A
selection that does not fit is **refused with 422**, never truncated: silently
dropping part of an investigator's evidence would produce an answer that looks
complete and is not.

The scope is stored on the conversation, so it survives a reload and reopening
the session — like the pinned collection. Owner-gated: a session that is missing
or belongs to another principal returns `404` either way.

While a scope is active, `/query` and `/stream_query` report
`retrieval_mode: "scoped"` and `scoped_chunk_count`, and answer **only** from
those chunks — no vector query, no rerank. Re-ingestion mints new point ids, so
a scope can outlive its chunks; the count of ids Qdrant no longer has comes back
as `missing`.

### `DELETE /sessions/{session_id}/scope`

Return the session to normal retrieval. Returns an empty scope. `404` when the
session is missing or not owned.

### `GET /sessions/{session_id}/topic`

Return the topic the session was opened with through **Ask in chat**:
`{"topic_focus": {"run_id": "...", "topic_id": 3, "label": "..."}}`, or
`{"topic_focus": null}` for a session without one. The topic is stored on the
conversation by the turn that created it (`topic_focus` on
[`POST /query`](#post-query)), so it survives a reload and reopening the session.

`collection` (the caller's active logical collection) is required, and the gate
is the history's: a session that is missing, belongs to another principal, or is
pinned to another collection returns `404`.

### `DELETE /sessions/{session_id}/topic`

Remove the session's topic, so its answers are no longer narrowed to it; the
session and its turns stay. Returns `{"ok": true}`; `404` when the session is
missing or not owned. Deleting the session, or its collection, removes the topic
with it.

## Agent

### `POST /agent/chat`

Runs the orchestrator for one turn. Source: `docint/core/api.py:5667`.

Request (`AgentChatIn`):

```json
{ "message": "Find every mention of Acme Corp.", "session_id": null, "reasoning": null }
```

`reasoning` has the same semantics as on `POST /query`.

Response (`AgentChatOut`):

```json
{
  "status": "answer",
  "message": null,
  "answer": "...",
  "sources": [{...}],
  "session_id": "...",
  "reason": null,
  "intent": "qa",
  "confidence": 0.82,
  "tool_used": "RAG.chat",
  "latency_ms": 412.5,
  "validation_checked": true,
  "validation_mismatch": false,
  "validation_reason": null
}
```

`status` is either `"answer"` (retrieval completed) or `"clarification"`
(the clarification policy decided more information is needed — in which
case `message` holds the question and `reason` the trigger).

### `POST /agent/chat/stream`

Streaming variant that replays the orchestrator's final answer as SSE
tokens.

## Ingestion

The SPA's ingest flow is two-phase: stage bytes with `POST /ingest/upload`
(once per batch), then queue **one** server-owned job over the whole staged
directory with `POST /ingest/finalize`. Progress is consumed from the
owner-multiplexed SSE stream, not from the request that started the run — so
navigating away or reloading no longer severs the only view of a run that
keeps going regardless.

Jobs live in memory. They survive a browser reload (the client re-discovers
them by owner) but **not** a backend restart; the staged files remain on disk
and hash dedup makes a re-run cheap. All job endpoints are owner-scoped: a
job belonging to another principal 404s rather than 403s, so its existence
never leaks.

### `POST /ingest/upload`

Streaming multipart upload. Accepts one or more files plus a `collection`
form field, saves them into that collection's batch directory, and streams
save progress as SSE. It does **not** ingest — the caller runs one ingestion
pass afterwards via `/ingest/finalize`.

A `collection` containing `#`, `?`, `/`, `\`, `%` or a control character is
refused with `400` before anything is staged (`detail` names the characters);
the same rule applies to `/ingest/finalize` and `POST /ingest`.

### `GET /ingest/staged`

`?collection=<logical>`. Answers with the batch directory's file count and
total size plus the preprocessing pool's own counts for that collection:

```json
{"collection": "field-notes", "files": 1000, "bytes": 105906176,
 "preprocess": {"running": 4, "queued": 812,
                "stages": [{"stage": "pdf", "done": 3, "total": 10, "failed": 0},
                           {"stage": "ocr_pages", "done": 12, "total": 40, "failed": 0}]}}
```

`running`/`queued` count tasks; `stages` says how far each kind of work has
got, which is what a progress bar needs — a clip or a scanned PDF is a single
queued task for minutes at a time. Stage ids are protocol, English in every
locale: `pdf`, `image` and `media` count files, `ocr_pages` the scanned pages
inside PDFs and `keyframes` the frames inside clips; a stage nothing was asked
of is omitted, and `failed` counts files whose task raised and are waiting for
whichever lane next needs them. See
[Preprocessing progress](ingestion.md#preprocessing-progress).

`?include_entries=false` answers with `entries: []` and
`entries_truncated: true`, for a client polling the tally rather than
re-picking a folder: a folder-sized batch lists tens of thousands of names,
and the poll runs for the length of the ingest.

Owner-scoped like every collection endpoint: another principal's collection
`404`s. This is how a run whose browser died between upload and finalize
becomes visible again — see
[Per-file preprocessing](ingestion.md#a-staged-batch-nobody-finalized).

Splitting a large selection across several upload batches means ingestion
happens once over the whole staged directory, instead of once per batch
(which would re-initialise the pipeline's models per batch and hard-fail on
any batch that happened to hold only reader-unsupported files).

A failed batch is reported without blocking the rest: `/ingest/finalize` still
runs over whatever was staged, and already-saved files are skipped on retry
since ingestion is idempotent by file hash. The SPA packs each batch to at
most 64 MiB, or 90% of `max_upload_bytes` on `GET /config` when that is lower
— the value mirrors `DOCINT_CLIENT_MAX_BODY_SIZE`, the nginx per-request cap.
The total upload is therefore not bounded by that cap; only a *single* file
larger than it is (such a file goes up alone). Each batch also holds at most
100 files. The hard ceiling is 1000: the backend reads the multipart body with
Starlette's default `max_files=1000`, and a request carrying more file parts
is rejected as HTTP 400 whatever its byte size.

Batches are kept this small because a request sends no frame until its whole
body has arrived, and nothing on the server side logs or times out a body the
browser never finishes sending. The SPA therefore aborts a batch that neither
sends a byte nor receives a frame for two minutes, and sends its files not yet
saved (those without a `file_saved` frame) again, up to twice, 5 s and then
15 s later. A batch counts as staged only once `upload_complete` arrives; a
stall, a network error, a 502/503/504 and a stream that ends without
`upload_complete` are retried, while any other HTTP status and an `error`
frame are reported at once.

### `POST /ingest/finalize`

Queues an ingest job over a collection's already-staged batches. Returns
`202` immediately:

```json
{ "job_id": "…" }
```

Request (`IngestFinalizeIn`) carries the logical collection name and the
run's enrichment options (`hybrid`, `ner`, `hate_speech`, `summary`,
`topics`). Each is a tri-state override: omitted (or `null`) keeps the
deployment default, so a client that says nothing is never read as having
asked for a stage off. `summary` gates the collection-summary rebuild that
tails the job — the per-run override of `SUMMARY_ON_INGEST`, and the one
stage worth skipping on a long batch, since the rebuild maps the whole
collection rather than just this run's files. `topics` is the per-run
override of `TOPICS_ON_INGEST`: the job builds the collection's topics, or
extends them with its chunks, on a thread of its own beside resolution and
the summary ([topics.md](topics.md#the-ingest-stage)); its frames are
`ingestion_progress` frames carrying a topics `stage`, `done` and `total`.
Entity resolution runs as a stage *inside* the job, so it no longer depends
on a client staying attached.

| Status | Meaning |
|---|---|
| `202` | Job queued; `job_id` returned. |
| `400` | Blank collection name. |
| `404` | Caller does not own the collection. |
| `409` | That collection already has a job in flight — `detail` carries the in-flight `job_id`. |

The `409` is load-bearing, not a convenience: overlapping runs over one
collection can double-write, because file hashes are only recorded after a
run's final node batch.

### `GET /ingest/jobs/events`

One SSE connection carrying every job the caller owns, of any `kind`,
each frame tagged with its `job_id`. On connect the stream replays a
**collapsed** history per job — the kind's `*_started` event, then the
retained warnings, then the latest `*_progress`, then the terminal frame —
so a browser that reloads mid-run re-attaches and resumes the live view.
Event names are kind-specific: `ingestion_started` / `ingestion_progress` /
`ingestion_complete` for `kind="ingest"`, `summary_started` /
`summary_progress` (carrying `mapped`/`total_units`) / `summary_completed`
for `kind="summary"`, and `topics_started` / `topics_progress` (carrying
`stage`, `done` and `total`) / `topics_completed` for `kind="topics"` (see
[Topics](#topics)). A client must filter frames by `job_id` (and, if it
cares, `kind`) since the kinds share the one connection.

Progress is collapsed to the newest frame because a long run emits thousands
of them and only the newest describes the current state. Warnings are
retained individually, since each carries unique information.

Terminal frames are `ingestion_complete`/`summary_completed`/`topics_completed`
or `error`. The `error` frame carries a machine-readable `code`
(`ingestion_failed`, `summary_failed` or `topics_failed`) alongside static
display copy — exception text never reaches a client, as it can carry
connection strings or file paths.

### `GET /ingest/jobs`

Lists the caller's jobs of any `kind`, newest first. Not used by the SPA
(reload re-discovery goes through the persisted job id plus the SSE replay);
available for other clients that want to enumerate a caller's runs.

### `GET /ingest/jobs/{job_id}`

Point-in-time snapshot of one owned job: `kind` (`"ingest"`, `"summary"`,
`"extract"`, `"report_pdf"` or `"topics"`), status, latest message, error, and
timestamps, plus `action` (a topics job's `build`, `discover` or `align`;
`null` for every other kind) and `artifact` (what a finished extract,
report-PDF or topics job produced; `null` otherwise). The owner-namespaced physical
collection name is deliberately excluded — callers only ever see their own
logical name.

A `404` here is how a client detects an **interrupted** run: the backend
restarted while the job was in flight. `cancel_requested` tells a job that
has been asked to stop from one merely running — it stays `running` until it
reaches a checkpoint.

### `POST /ingest/jobs/{job_id}/cancel`

Asks a queued or running job to stop. `202` (the request was accepted, not
the job stopped), `404` unknown or cross-owner, `409` already finished.

Cancellation is cooperative: the run ends at its next progress checkpoint and
one in-flight model call finishes first, so watch for the terminal
`ingestion_cancelled` frame rather than assuming the `202` ended anything.
The collection's not-yet-started preprocessing is cancelled outright. See
[ingestion.md](ingestion.md) § Stopping a run.

### `DELETE /ingest/jobs/{job_id}`

Dismisses a finished job from the registry. Refuses with `409` while the job
is still queued or running: the worker thread cannot be killed, so a
dismissed running job would keep writing unobserved.

### `POST /ingest`

Ingests the configured `DATA_PATH` directly, without the upload/finalize
staging dance. This is the CLI and batch path — the SPA does not use it.

Request (`IngestIn`):

```json
{ "collection": "demo", "hybrid": true }
```

Response (`IngestOut`):

```json
{ "ok": true, "collection": "demo", "data_dir": "…", "hybrid": true }
```

Returns when the run completes; follow progress via logs.

## Sources

### `GET /sources/preview`

Returns a preview (or download) of a source file staged under
`QDRANT_SRC_DIR`. Takes query parameters for the source identifier /
path. Used by the UI Inspector page to render citations.

The path is read from the stored point, but a file is served only from the
collection's own folder, `QDRANT_SRC_DIR/<collection>/`, compared as real
paths (no `..`, no symlink out), or as a figure the PDF pipeline extracted
(`PIPELINE_ARTIFACTS_DIR/<document SHA-256>/images/image-…`, not its `.json`
record). A file name without a stored path is looked up in the collection's
folder only. Any other path
answers `404`; a stored path that names an existing file elsewhere is also
logged as a warning. The shared `DATA_PATH` is
not searched: ingestion copies a batch into the collection's folder first.

### `GET /sources/thumbnail`

Returns the picture behind an image finding, addressed by the image itself.
Query parameters: `collection` (the logical name, owner-gated like the
preview) and `image_id` (the image's content hash, as an entity or
hate-speech row carries it). Answers with the stored thumbnail on the
`_images` companion, which every kind of image point carries and which is the
only copy of a video keyframe's pixels. A point stored before thumbnails
existed falls back to its own image file. A clip or a document is never
served: a keyframe's or figure's `file_hash` names the file it was cut from,
and `/sources/preview` is the route for that. `404` when the image has no
picture to show. Used by the Entities and Hate speech tables.

## Translate

### `POST /translate`

Translates a caller-supplied snippet into the operator's locale
(`RESPONSE_LANGUAGE`). Request `TranslateIn` — `{"text": str}`; response
`{ok, translation, model, target_lang, error, same_language}`.

Text that needs no translation returns `ok: true, translation: null,
same_language: true`. That covers text already in the operator's locale, and
text that is only names, numbers or URLs. It is an answer, not a failure. The
model replies with a marker instead of repeating the text, and a reply that
repeats the source word for word counts the same. The route never returns a
copy of the source as a translation.

Principal-authenticated but deliberately **not** collection-scoped: it
translates text the caller already holds, so there is no store re-fetch. Fail-soft — a transport or model failure returns `ok: false`
with the same shape rather than an error status, so the client keeps showing
the original. Nothing ingested or stored is ever translated.

There is no batch variant by design. The SPA's section-wide "Translate all"
drives this route directly, three calls in flight at a time: translation is
one model round-trip per snippet either way, and a single request running for
the length of a whole section would be a background job without any of the
machinery one needs. Successful translations are cached server-side by
`(text, target_lang, model)` and the caller's cache scope, so a repeated run
is cheap. Because each user hits only their own entries, a fast cached answer
never tells a caller that another user sent the same text.

## Request-model reference

All Pydantic models used by the routes live at the top of
`docint/core/api.py`:

- `SelectCollectionIn` / `SelectCollectionOut` (`api.py:1428`, `1434`)
- `MetadataFilterIn` (`api.py:1478`)
- `QueryIn` / `QueryOut` (`api.py:1588`, `1677`)
- `SummaryDiagnosticsOut` / `SummarizeOut` (`api.py:1721`, `1740`)
- `IngestIn` / `IngestOut` (`api.py:1800`, `1896`)
- `SessionListOut` / `SessionHistoryOut` (`api.py:1906`, `1912`)
- `NERStatsOut` / `NERSearchOut` (`api.py:1918`, `1928`)
- `AgentChatIn` / `AgentChatOut` (`api.py:1995`, `2011`)

## Streaming semantics

Both streaming endpoints end the same way — a final SSE event carrying the
complete `QueryOut` / `AgentChatOut` payload, so the client updates
citations and metadata in one atomic step after the tokens stop. How the
tokens are produced differs by path:

- **Replayed** — `_stream_simulated_text()` (`docint/core/api.py:1342`)
  runs the non-streaming handler, splits the finished answer into tokens
  and yields each with a fixed delay
  (`SIMULATED_STREAM_TOKEN_DELAY_SECONDS`, `0.03` s). This is used on one
  path only: a lookup turn on `POST /stream_query` with
  `retrieval_mode="stateless"`.
- **Live** — every session path (`POST /stream_query` in the default mode
  and `POST /agent/chat/stream`) yields from `RAG.stream_chat()` through
  `_aiter_sync_gen()` (`docint/core/api.py:1356`), so tokens arrive as the
  model produces them and no artificial delay applies. A stateless
  agent turn streams the same way, through `RAG.stream_stateless_agent_turn()`.

The ingestion endpoints use a different pattern: they carry **progress
events** rather than generated tokens. `POST /ingest/upload` streams the
save progress of the bytes it is staging, while `GET /ingest/jobs/events`
streams the run itself — one connection per caller covering every job they
own, replayed on connect rather than tied to the request that started the
run.
