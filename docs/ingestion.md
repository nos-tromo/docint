# Ingestion pipeline

Ingestion is the write path of Docint: source files on disk become
embedded, chunked, metadata-rich nodes inside Qdrant. This doc walks
through every stage, from file triage to Qdrant persistence.

## Entry points

| Caller | Target | Notes |
|---|---|---|
| `uv run ingest` | `docint/cli/ingest.py` | Prompts for a collection name, reads files from `DATA_PATH`. |
| `POST /ingest` | `docint/core/api.py` (`ingest`) | Ingests the configured `DATA_PATH` directly. CLI/batch path. |
| `POST /ingest/upload` | `docint/core/api.py` (`ingest_upload`) | Stages files into the collection's batch directory. Upload only — no ingestion. |
| `POST /ingest/finalize` | `docint/core/api.py` (`ingest_finalize`) | Queues one server-owned job over the staged batches. The SPA's path. |
| SPA Ingest page | `frontend/src/routes/Ingest.tsx` | Uploads in batches, then finalizes once; lists every owned job (`frontend/src/components/ingest/IngestJobList.tsx`) and consumes `GET /ingest/jobs/events`. |

A collection name may not contain `#`, `?`, `/`, `\`, `%` or a control
character; every entry point answers `400` naming the offending characters.
qdrant-client formats the name into the request path unencoded, so such a
name would silently address a different collection (`Test #549` created and
queried `Test `). Nor may a name be exactly `.` or `..`: browsers and nginx
resolve that path segment away, so no `/collections/{name}/…` route could
reach the collection. Spaces, brackets and non-ASCII letters are fine, and a
collection carrying them extracts like any other.

All of them end up calling `RAG.ingest_docs()` in `docint/core/rag.py`,
which owns the whole pipeline.

### Server-owned jobs

`/ingest/finalize` does not ingest on the request that called it. It
registers a job in `docint/core/jobs.py` and returns `202 {job_id}`; a
worker thread runs the pipeline while clients consume progress from the
owner-multiplexed SSE stream at `GET /ingest/jobs/events`.

This exists because ingestion used to stream progress on the request that
started it, so any client disconnect — navigation, reload, a closed tab —
severed the only view of a run that kept going regardless. Jobs are held in
memory: they survive a browser reload but not a backend restart. The staged
files remain on disk either way, and hash dedup makes a re-run cheap.

The client re-discovers a caller's runs from two sources, because neither is
complete alone. `GET /ingest/jobs` lists them — the only way to see a job
still waiting on a worker slot, which emits no frames at all, or one queued
from another tab. The per-job snapshot (`GET /ingest/jobs/{job_id}`) answers
the one question the list cannot: a `404` means the backend restarted while
that run was in flight, and the screen offers to re-queue it. Progress comes
from the stream. The Ingest screen shows one card per job, so starting a
second run no longer hides the first.

Concurrency is bounded by `DOCINT_INGEST_CONCURRENCY` (default `1`, so runs
serialise). A second job for a collection that is already ingesting is
refused with `409` carrying the in-flight `job_id` — overlapping runs can
double-write, because file hashes are only recorded after a run's final node
batch. Entity resolution runs as a stage inside the job, so it no longer
depends on a client staying attached.

### Stopping a run

`POST /ingest/jobs/{job_id}/cancel` asks a queued or running job to stop
(`202`; `404` unknown, `409` already finished). The Ingest screen's **Abort**
button calls it behind a confirmation.

**It is cooperative, and therefore not instant.** A worker thread cannot be
killed, and `anyio.to_thread.run_sync` defers an asyncio cancel until the
thread returns on its own, so the endpoint only sets a flag. The pushed
progress callback checks it and raises `JobCancelled` — which makes *every
stage that reports progress* a checkpoint: per chunk while enriching, per
docstore batch while persisting, per file on the PDF lane, per clip on the
media lane. One in-flight model call finishes first: an OCR page can be
minutes, a Nextext clip up to `NEXTEXT_POLL_MAX_SECONDS`.

What the abort reclaims immediately is the queue: `PreprocessPool.
cancel_collection` cancels that collection's not-yet-started tasks, which on
a large batch is the bulk of the remaining work. A task already running keeps
its worker until its call returns.

The run lands in a `cancelled` terminal state with an `ingestion_cancelled`
frame — **not** an error. Nothing failed, and reporting a fault sends an
operator looking for one that is not there. Two rules make that hold:

- `_handle_batch_failure` re-raises `JobCancelled` regardless of
  `INGEST_FAIL_FAST`. Swallowed there (the default configuration) an abort
  would become a run that "completed" with every remaining file marked
  failed in the manifest.
- `preprocess.join_future` converts a cancelled task's
  `concurrent.futures.CancelledError` — a `BaseException` every
  `except Exception` on the way out would miss — into `JobCancelled`, and the
  pre-passes' fail-soft guards let it through rather than logging it as a
  skipped stage.

Files indexed before the abort stay indexed; a re-run skips them by hash.

### Per-file preprocessing

Three stages of an ingest cost minutes per file, and each is idempotent by
the file's content hash: a PDF's layout/OCR pass (artifacts under
`PIPELINE_ARTIFACTS_DIR`, skipped when a completed manifest exists), an
image's caption/OCR/CLIP point (looked up in `{collection}_images` before any
model call), and a clip's Nextext transcript (cached in the ingest manifest).
Because each checks its own cache first, the work can start the moment a file
lands on disk, and the job later finds it done.

The PDF artifacts are shared across collections and users, because two
collections holding the same PDF share its hash. A user who uploads a PDF that
another user already ingested therefore sees its OCR finish at once: this
reveals that someone holds the same file, never who or anything from it. The
image points and transcripts are kept per collection, and so per owner.

`docint/core/ingest/preprocess.py` holds the one pool that runs them, keyed by
`kind#collection#hash` so a file is never processed twice at once. The `#` is
what makes a key parseable back into its collection: a collection name may
contain a colon, and the social linker's key carries one inside its last
component, but no name may contain `#` (see [Entry points](#entry-points)). It has two
executors, because the stages wait on two different services: images, PDF
pages and keyframes share `INGEST_PREPROCESS_WORKERS` (default `4`) against
the vision/OCR endpoint, while clips run on their own `NEXTEXT_MAX_CONCURRENCY`
workers — a clip holds its slot for the whole Nextext round trip, and a single
queue let a few hundred images uploaded first starve Nextext entirely. Two
callers feed it:

- `POST /ingest/upload` submits each file as soon as it is saved
  (`INGEST_PREPROCESS_ON_UPLOAD`, default `true`), so PDFs are read, images
  captioned and clips transcribed while the rest of the batch is still
  uploading — before finalize is ever clicked.
- The job submits every file in the batch up front, then the PDF lane, the
  social and standalone media passes and the image sweep join those tasks in
  their existing order. A file the upload already submitted is waited on;
  one it never saw runs now. The CLI and `POST /ingest` get the same
  parallelism, since the job-side prefetch needs no upload.

The pool holds no results — the caches are the memory, and a failed task is
tried again by whichever lane next needs the file — and a backend restart
loses only what was in flight. Chunking, NER, hate-speech detection, embedding
and entity resolution are unchanged and still run inside the job.

Upload-time preprocessing belongs to no job, so it needs its own narration.
Per-task lines are DEBUG; at INFO the pool reports one throttled line per
collection (`LOG_PROGRESS_INTERVAL_S`) and one more when that collection's
queue drains:

```
Preprocess | collection='u507…__field-notes' done=1000 running=0 queued=0 stages=pdf:4/4,ocr_pages:112/112,image:996/996
```

The drain line is the one that matters: without it a finished batch and a
stalled one look identical from the log, because in both cases the model
calls simply stop appearing. `stages=` carries the same per-stage tally the
ingest screen draws (see [Preprocessing progress](#preprocessing-progress)),
and ` failed=N` is appended only when something failed.

### An upload interrupted before finalize

Uploading stages bytes; `POST /ingest/finalize` queues the job. A browser that
dies in between leaves a staged batch that no job describes, so nothing on
screen accounted for it — while the server went on preprocessing the files.

**Leaving the page during an upload is destructive and cannot be made
otherwise.** The transfer runs in the tab, and a reloaded page cannot re-read
the user's files — the File System Access API is not available to it. So the
Ingest screen registers a `beforeunload` guard while uploading (the browser's
own confirm prompt, whose wording no page may set) and carries a warning of
its own saying what the prompt cannot.

What the server does provide is a way to *finish* an interrupted upload
instead of repeating it:

- **A file is staged whole or not at all.** Each upload attempt writes to its
  own `<name>.<token>.part`, hashes it, and renames it onto the final name, so
  a retry that overlaps a stalled attempt never truncates the other's bytes,
  and the hash `file_saved` reports is of exactly the bytes committed. An
  attempt that fails, is cancelled or loses its client deletes its temp; one
  left by a server process that died mid-write is removed by the next upload
  into that directory. `describe_inputs` counts any `.part` still present as
  `partial` and excludes it from everything else — written straight to its
  final path, a truncated file is indistinguishable from a whole one, and the
  run banner, the staged report and the readers all counted it as an input.
- **`GET /ingest/staged?collection=<logical>`** reports what is on disk, what
  the pool still holds and how far each of its stages has got, how many
  transfers were cut off, and the staged relative paths with their sizes (up
  to `STAGED_NAME_LIMIT`). `include_entries=false` leaves the names out, which
  is what the progress poll asks for — a folder-sized batch lists tens of
  thousands of them, and only a re-picked folder has any use for the list.
- **Re-picking the same folder resumes.** `stores/ingestRun.ts::start` asks
  that endpoint first and uploads only the files the server does not already
  hold, matching on name *and* size so a file the user has since replaced is
  still sent. When it holds all of them — an upload that finished but never
  finalized — the job is queued with no transfer at all. The lookup is
  fail-soft: an unanswerable question uploads everything, as before.

The Ingest screen's staged card reports that state; it does **not** offer to
ingest it. The only way to reach a staged-but-unfinalized batch is an upload
that stopped early, so what is on disk is an arbitrary fraction of what the
user picked and the client no longer knows what the whole was. A button there
silently indexed that fraction.

An image or keyframe stored before its social export's dossier was read carries
no posting link, so the linker's cache hit **re-upserts** such a point with
the posting's identity (top-level `posting_uuid`, `source_type`, the
`posting_*` reference fields) reusing the stored vector, caption and OCR
text; a cached clip claimed by a posting has its keyframes relinked the same
way (`relink_keyframes`). Two postings sharing one image keep today's
first-wins rule with the second recorded under `occurrences`.

## Supported file types

The default list lives in `load_ingestion_env()` in
`docint/utils/env_cfg.py:880`. Summary by category:

- **Documents** — `.pdf`, `.docx`, `.md`, `.txt`
- **Tables** — `.csv`, `.tsv`, `.xls`, `.xlsx`, `.parquet`
- **Structured** — `.json`, `.jsonl`, `.ndjson` (generic payloads and
  Nextext transcripts)
- **Images** — `.png`, `.jpg`, `.jpeg`, `.gif`
- **Media** — `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`, `.mpg`,
  `.mpeg`, `.mp3`, `.m4a`, `.wav`, `.flac`, `.aac`, `.ogg`, `.opus`, `.wma`
  (`DEFAULT_MEDIA_FILETYPES`, overridable via `MEDIA_FILETYPES`) — not part
  of `supported_filetypes` and never handed to the generic reader dispatch
  below; a dedicated pre-pass discovers them by extension and routes them
  straight to Nextext (see below).

Only the file types listed above are ingested when uploaded standalone; all
other extensions are silently skipped.

Audio and video need no social export at all: drop loose
media files anywhere in the ingest batch (SPA folder upload or `DATA_PATH`)
and docint forwards each one to a remote
[Nextext](https://github.com/nos-tromo/nextext) service that transcribes it
and, for video, extracts keyframes — the transcript is ingested as text
(one segment per node) and the keyframes as CLIP image points. Every
artifact anchors to the media file's own content hash and filename; there
is no posting to link it to, so transcript segments and keyframes retrieve
and cite as independent, normally-ranked sources naming the source clip.

A social export's `dossier.json` changes *linking*, not *whether*
transcription happens: media a dossier links to a posting is
**additionally** stamped with that posting's `posting_uuid` so it
groups with the posting at citation time (see
[Social media exports](#social-media-exports) below), while any other loose
audio/video elsewhere in the batch still goes through the standalone path
above. Both require `NEXTEXT_API_BASE`;
when it is unset, audio/video files are skipped with a one-line warning and
the rest of the batch still ingests normally. A pre-made Nextext `.jsonl`
transcript still ingests directly as a structured file if you prefer to
transcribe out of band.

Every other extension is dispatched to the reader that knows how to parse it
(see the next section).

## Social media exports

Docint ingests a crawler's **dossier export** (`me-dossier/1`). Per account, it
holds the postings the account published, the comments each one received, the
other profiles' posts the account reacted to, and the media attached to them.
Postings, comments and reacted-to posts become text nodes. Images go
through CLIP, and video/audio are transcribed by Nextext and keyframe-extracted;
every artifact is stamped with the posting it belongs to. Table exports
(`postings.csv` + `media.csv`) are no longer linked: such a CSV now ingests as an
ordinary table.

**Drop in the whole export folder.** Upload it with the SPA's folder picker, or
point `DATA_PATH` at it. The layout is one folder per profile:

```
<export root>/
  _<run files>            underscore-prefixed bookkeeping of the export run
  <profile folder>/
    dossier.json          "schema": "me-dossier/1"
    progress.json         the crawl's own progress record
    media/…/<media id>.<ext>
```

The export root may be the batch folder itself or any folder inside it. A
profile folder uploaded on its own works too.

**What becomes a node.**

- **A posting becomes one text node.** It carries the same
  `reference_metadata` a social table row carried, so citations, Analysis
  pills, reports, search and filters read it unchanged:
  - `network` (the record's own, else the dossier's top-level `network`,
    which is where a real export names it) and `type: posting`;
  - `uuid`, the export's posting id;
  - `url`;
  - `timestamp`, which is `publishedAt` as exported (ISO-8601);
  - `author`, `author_id` and `vanity`;
  - `text_id`, the network's own id;
  - `text`.
- **A received comment (`postings[].comments[]`) becomes one node** with
  `type: comment`, the comment's own author and ids, `anchor_text` (the post it
  was left on) and `parent_text` (the comment it answers, if any).
- **A post the account reacted to becomes one node** with `type: reaction`.
  Such a post (another profile's, which the account liked) is no entry of
  `postings[]`: the export carries it only inline, as the
  `ownReactions[].context` of a reaction with `rootKind: posting`. Its `uuid`
  is the post's id (the reaction's `rootId`), and author, time, URL and text
  are the post's own, so nothing reads as the account's. A reaction to the
  account's own post adds no node.
- **Rows are table-shaped**: `source: "table"` and `table.style` set to
  `postings` or `comments`. That shape is what one-node-per-row parsing,
  social detection and extracts key on.
- **Rows name their file by its path within the batch**
  (`<profile folder>/dossier.json`), so every profile is its own document.
- **An empty text makes no node.** A posting's media still links to it.

**How a media item finds its posting.** The dossier names the link from both
sides: a posting's `mediaIds` and a media item's `attachedTo.postings`. Either
one is enough. Only postings the same dossier carries count: its own, and the
posts it reacted to, whose media name them with `inFile: false`.

The one link the format still leaves out is a **Telegram photo's**. Telegram
names a photo only by its own message id (`<channel id><message number>`), and
a multi-photo post (an album) is N consecutive messages whose text sits on the
**last** one. So a media item no posting names is attached to the first posting
in its dossier whose message number is at or above its own. A single-photo post
is the same rule at distance zero.

The rule has three guards:

- **The timestamps must agree** within `SOCIAL_ALBUM_TOLERANCE_S` (default
  5 s). This is what keeps the inference honest: when the owning posting is
  missing from the export, the next one along is hours away, so the photo is
  left unlinked rather than attributed to the wrong post.
- **The posting id must have the form `<author id><digits>`.** Instagram's
  `<post id>_<account id>` and Facebook's opaque ids never do, so the rule is
  inert there.
- **An explicit link always wins over it**, even one naming a posting the
  export did not include: such a media item stays unlinked rather than being
  re-homed to a neighbouring post.

Set `SOCIAL_ALBUM_LINK_ENABLED=false` to switch the rule off.

**Resolving the file.** Only the **basename** of a media item's `file` is
used, and it is looked up only inside the dossier's own profile folder, so a
path in the export cannot reach outside it. The same basename twice in that
folder is ambiguous and skipped rather than guessed at.

**What is skipped.**

- **Media that cannot be ingested** are counted, not linked. That covers:
  - media the export marks `missing` (the crawler never fetched them);
  - media whose file is not in the upload;
  - ambiguous filenames.
- **Media no posting links** are not claimed, so the standalone paths ingest
  them as loose images or clips without posting identity.
- **The export's bookkeeping** (each dossier's `progress.json` and the
  underscore-prefixed run files in the export root) is claimed and never
  ingested.
- **A `dossier.json` that is not valid JSON, or declares another schema,** is
  claimed and skipped with a warning. The rest of the export still ingests.
- **`messages[]`, `ownComments[]` and reactions to anything but a posting**
  have no sample in the format yet; a warning says how many were not ingested.
- **Account profile data, `locations` and `contacts`** are not ingested.

The counts land in one ingest log line:

```
Social linker: 3 dossiers (0 unreadable), 120 postings, 35 reacted-to postings and 14 comments; 115 media linked (109 explicitly, 6 by album inference), 9 skipped (7 missing from the export, 0 with no local file, 0 with an ambiguous filename, 2 with no posting).
```

**Linker.** During ingestion, `posting_uuid` is written into every artifact
node (image embedding, keyframe, Nextext transcript segment). At retrieval
time, `_attach_posting_group` reads that UUID from `reference_metadata.uuid`
or the top-level `posting_uuid` field and tags each source dict with a
`posting_group` key so the UI can render a post alongside all its media as a
single entity.

**Posting reference metadata.** Every linked artifact also carries the parent
posting's reference fields — `posting_network`, `posting_author`,
`posting_author_id`, `posting_vanity`, `posting_timestamp`, `posting_url`, and
the full `posting_text` — merged *additively* into its `reference_metadata`
(a transcript segment keeps its `network: nextext` / `type: transcript_segment`
identity). These fields are stored in the Qdrant payload at ingest time and
surface everywhere reference metadata renders: chat citations, entity and
hate-speech findings, report exports (MD/HTML/PDF), and the findings CSVs.
Collections ingested before this feature must be **re-ingested** to pick the
fields up — there is no payload migration (cached Nextext transcripts make
this cheap: only embedding is redone, not transcription). See
[migrations.md](migrations.md#payload-fields-added-after-a-collection-was-ingested).

**Nextext transcription.** Video/audio transcription is delegated to an
external Nextext service. `NEXTEXT_API_BASE` is required to enable
social-media ingestion, and **must include Nextext's `/api/v1` prefix**:
docint's client calls `{NEXTEXT_API_BASE}/jobs`, and Nextext mounts its jobs
router under `/api/v1`, so a base URL without that suffix 404s on every
request.

docint calls Nextext's backend directly, not through the edge gateway, so it
authenticates as a service: set `NEXTEXT_API_KEY` to the token Nextext's
`NEXTEXT_SERVICE_TOKENS` lists for docint. It is sent as
`Authorization: Bearer …`, and Nextext identifies docint as the service
principal `service:<entry name>` (`service:docint` for `docint=<token>`), a
namespace no user identity can take. docint's principal there therefore
changes from `docint` to `service:docint` once the token matches, and jobs
started under one are invisible to the other, so switch while docint has no
Nextext job in flight. Without a valid token Nextext reads its trusted header
(`NEXTEXT_AUTH_HEADER`, default `X-Auth-User`) only while its own
`NEXTEXT_EDGE_SECRET` is unset, then falls back to its default identity, else
answers 401, so the token must be in place before Nextext sets its edge
secret. For the header path docint sends `NEXTEXT_IDENTITY` (default
`docint`) under `NEXTEXT_AUTH_HEADER` (default `X-Auth-User`) on every
request; set `NEXTEXT_IDENTITY` to empty to suppress the header, but never to
a `service:` value, which Nextext reserves and ignores in the header. See
[configuration.md](configuration.md#nextext-media-processing--nextextconfig).
Every request also states a purpose and forwards the request id, since Nextext
refuses a job poll or an artifact download without a purpose when its own
audit log requires one: the purpose stated for the ingest, else
`reason=docint ingest` ([audit.md](audit.md#calls-to-nextext)).

When `NEXTEXT_API_BASE` is unset, the Nextext client is disabled and
video/audio files are skipped gracefully — collections with no audio/video are
unaffected (loose audio/video in any batch is transcribed when
`NEXTEXT_API_BASE` is set — see the standalone path under
[Supported file types](#supported-file-types) above).

**Keyframe sampling.** Keyframes are extracted at a configurable rate
(`KEYFRAMES_PER_MINUTE`), capped (`KEYFRAMES_MAX`), pruned by cosine
similarity (`KEYFRAME_DEDUP_COSINE`) before captioning, and ingested alongside
the transcript. Transcripts are cached in the per-collection `IngestManifest`
by media-file hash so re-ingestion of unchanged files skips the Nextext
round-trip entirely.

Sampling is **requested explicitly**, and describing is **declined** — docint
sends `keyframes: true` and `visual_context: false` in each job's options.
Nextext makes both opt-in switches, pointing opposite ways: extraction defaults
to off, while captioning defaults to on. Declining the captions saves a vision
request per sampled frame for prose docint never downloads (it fetches only
`docint.jsonl` and `keyframes.zip`), and it keeps a frames-only job off
Nextext's chat provider entirely, so an unhealthy router cannot fail the job and
take the transcript with it. docint captions the frames itself, into the
structured description + tags its index needs.

**This requires Nextext ≥ v1.9.0.** Nextext's `JobOptions` forbids unknown
fields, so an older build rejects the options with a 422 and the clip is skipped
fail-soft — with no transcript either, not merely without frames. The client
recognises that specific status and names the required version in the warning.
The reverse skew is the quiet one: against a current Nextext, a client that does
not ask for keyframes gets none, plus a 404 on the artifact — which looks
exactly like an audio-only clip. `KEYFRAMES_PER_MINUTE=0` (or `KEYFRAMES_MAX=0`)
remains the way to turn sampling off; Nextext returns no frames for a
non-positive rate.

`keyframes.zip` also carries a `manifest.json` naming each frame's sampling
time (Nextext ≥ v1.11.0). The client pairs it with the frames and stamps
`keyframe_index` and `keyframe_time_sec` on each point, so an extract can say
*when* in the clip a described frame appeared. Without the manifest the frames
are stored untimed rather than guessed. The index is Nextext's own sampling
position, recorded before the near-duplicate prune, so a dropped frame never
renumbers its neighbours.

Every `NEXTEXT_*` and `KEYFRAME*` variable, with its default, is documented in
[configuration.md](configuration.md#nextext-media-processing--nextextconfig).

## Readers

All readers live under `docint/core/readers/`.

### PDFs — `documents/`

The PDF pipeline is page-level and has its own sub-modules:

| File | Responsibility |
|---|---|
| `documents/parse.py` | The docling-parse backbone: opens the PDF once per document and exposes each page's line cells (text, bbox, font name/size) and embedded-image placements; computes reading order with a recursive XY-cut so multi-column pages read column by column. No models, no network. |
| `documents/triage.py` | Classifies pages as text / scanned / mixed from the text-layer coverage against `PIPELINE_TEXT_COVERAGE_THRESHOLD`. |
| `documents/layout.py` | Builds layout blocks from the parsed geometry: `FIGURE` per embedded image, `TITLE`/`HEADER` for short lines set larger or bolder than the body text (they become the chunker's `section_path`), `PAGE_HEADER`/`FOOTER`/`PAGE_NUMBER` for page furniture, `TABLE` for a *"Table N:"* caption or an uncaptioned grid, and per-column/section `TEXT` blocks. |
| `documents/furniture.py` | Finds running heads, footers, page numbers and rotated margin stamps by band position and repetition across pages. Those blocks are kept out of chunk text and page text. |

| `documents/tables.py` | Rebuilds a table's cell grid from cell positions (baselines → rows, whitespace → columns), renders it row-major for the chunk text, and finds tables that carry no caption. |
| `documents/ocr.py` | Text extraction for pages that need OCR: the page's own text layer first (per-line spans), plus the translation of what the OCR engine read back into layout blocks. |
| `documents/extraction.py` | Collects tables (row-major text + cell grid, written as CSV) and images (the embedded image drawn at each `FIGURE` block, via pypdfium2) into the intermediate pipeline model. |
| `documents/chunking.py` | Splits the extracted text into coarse parent chunks and fine child chunks. |
| `documents/artifacts.py` | Persists intermediate artifacts under `PIPELINE_ARTIFACTS_DIR` so reruns are incremental. |
| `documents/orchestrator.py` | Glues the stages above into a single per-document run. |
| `documents/reader.py` | The LlamaIndex-compatible reader class (`CorePDFPipelineReader`) used by the ingestion pipeline. It builds the PDF's nodes itself, then hands the fine chunks to the pipeline's shared NER + hate-speech pass (`DocumentIngestionPipeline.enrich_nodes`), so a PDF is enriched exactly like every other file; coarse parents only receive their children's entities. |
| `documents/config.py` | Thin re-export of `load_pipeline_config()` from `env_cfg`. |
| `documents/models.py` | Dataclasses shared by the pipeline stages. |

Two of those stages need pixels read rather than parsed — a page with no text
layer, and a table whose structure the cell positions could not express. Both
call the one OCR engine (`docint/core/ocr/`, see below), so they share its
endpoint and its per-document failure budget.

Tuning lives in [`PipelineConfig`](configuration.md#pipeline--pipelineconfig).
Key knobs: `PIPELINE_TEXT_COVERAGE_THRESHOLD`, `PIPELINE_OCR_ENABLED`,
`PIPELINE_FORCE_REPROCESS`, `PIPELINE_OCR_*`,
`PIPELINE_TABLE_OCR`.

### Reading pixels — `core/ocr/`

Reading text out of an image is one task, so it has one implementation. A
scanned page, a table's region and an image file all go through
`DocumentOcrEngine`, which owns the client, the rendering, the reachable /
answered-with-an-error distinction and the budget that stops calling a dead
endpoint. What a given model expects and returns is a *family* behind one
interface:

| Family | Models | What comes back |
|---|---|---|
| `dots` | `dots-studio/dots.mocr`, `rednote-hilab/dots.ocr` | Layout JSON: one element per block with a bounding box, a category (title, section header, text, list item, caption, footnote, formula, table, picture, page header/footer) and its text; tables as HTML, expanded into a cell grid. Pages are rendered on the model's own 28-px grid so its internal resize is a no-op and the boxes map straight home. |
| `generic` | anything else, incl. plain recognition models and general vision models | Plain text, as one block spanning the image. Half-resolution retry on failure, higher-resolution retry on an empty answer. |

`OCR_MODEL` picks the family and the endpoint (see
[`OcrClientConfig`](configuration.md#document-ocr--ocrclientconfig)). Unset,
the general vision model reads pages exactly as it did before, and image OCR
stays off.

### Images — `images.py`

`images.py` and `docint/core/ingest/images_service.py` own the image
ingestion path:

- Images are hashed and, if `IMAGE_CACHE_BY_HASH=true`, embeddings are
  looked up before recomputation.
- **Video keyframes reuse a known frame's description.** The same flag covers
  keyframes: a survivor of the near-duplicate prune reaches the vision tagger
  and the OCR engine only when the `_images` companion holds no point for its
  content hash yet. The cosine prune spans a single clip, so without this a
  frame recurring across clips — or across a re-ingest — was described again
  each time. The point is still written on a cache hit, because it carries
  *this* posting's `posting_uuid`; only the model calls are skipped.
- CLIP produces the dense vector, via the remote CLIP service
  (`CLIP_API_BASE`); the model identity is set as `CLIP_MODEL` on the
  vllm-service container, not by docint.
- When `IMAGE_OCR_ENABLED` is on, the OCR engine reads the text printed
  inside the image and stores it as `ocr_text` — ahead of the caption in
  the node text and in the search index, since it is what a reader typed.
  A caption says what a picture *shows*; OCR says what it *says*, which is
  what someone searching for a screenshot's wording actually typed.
- When `IMAGE_TAGGING_ENABLED=true`, the vision LLM is called to produce
  tags / captions. Images exceeding `IMAGE_TAGGING_MAX_IMAGE_DIM` are
  down-scaled first.
- Embeddings and metadata land in a sibling collection named per
  `IMAGE_QDRANT_COLLECTION` (template `{collection}_images`).
- **An image goes through the job's NER + hate-speech pass, on its
  `_images` point** (`docint/core/ingest/image_enrichment.py`). NER reads the
  printed text, then the caption. Hate-speech detection reads the caption,
  the tags and the printed text, each labelled (`Image description:`,
  `Tags:`, `Text in the image:`, in the `RESPONSE_LANGUAGE`), and judges the
  message the picture conveys. A picture whose hate is purely visual has no
  printed words, so its caption is the only text that shows it; it goes first,
  so a long printed text cannot push it past `HATE_SPEECH_MAX_CHARS`. With the
  stage on, every captioned image costs one hate-speech request. The results
  (`entities`, `relations`, `hate_speech`) are written payload-only and are
  listed beside the chunks' in the Entities and Hate speech views, the entity
  graph, entity resolution and the findings CSVs. This covers PDF figures,
  images attached to social postings and video keyframes. An image whose words
  and caption are also a main-collection document — a standalone image file,
  which the generic lane enriches — is listed through that document only, so
  no finding is counted twice. That is read off the main collection (a
  document carrying the image's `image_id`), not off how the image was
  stored: the preprocessing pool stores every image as a standalone file's
  before the export that claims it is read.
- Every hate-speech row carries a `basis`: `image` for a verdict judged from
  an image (on the `_images` companion, or a standalone file's document),
  `text` otherwise. The Hate speech view shows it as a **From an image** pill,
  and the findings CSV appends it after `translation`.
- Entity and hate-speech rows judged from an image also carry its parts apart
  (`ocr_text`, `image_description`, `image_tags`), read from the same payload
  fields the stages read, so the views and report exports can label the
  printed words and the description separately.
- The caption prompt (`prompts/<code>/image_caption.txt`) asks the vision
  model to name recognisable symbols, emblems, flags, gestures and codes, so
  what a picture shows reaches the hate-speech pass in words. Image points
  are cached by content hash, so images already in a collection keep the
  caption they were stored with; ingest into a fresh collection to caption
  them again.
- Every point written fresh carries `enrichment: "pending"`, except a
  standalone file's, whose analysis belongs to its document. Once its lanes
  are done, the ingest job enriches the pending points with its own stages and
  per-request overrides and marks them `done`, including points written at
  upload time, before the job existed. A keyframe rewritten for another
  posting keeps the results it already has. If the pass fails, the points stay
  pending for the next run; `INGEST_FAIL_FAST=true` aborts the run instead.
- An image a posting claims waits for the pass unless it already has an
  enrichment state. That covers an image the preprocessing pool stored before
  the export was read (as a standalone file's, which is never queued, since a
  standalone file's analysis belongs to its document), and one stored before
  the marker existed. Every job re-reads the collection's whole source folder,
  so the next job repairs both. That job must run with NER and hate speech on:
  a stage switched off settles an image with nothing found, as it does a text
  chunk. PDF figures and keyframes ingested before the marker existed are not
  enriched retroactively; re-ingest into a fresh collection to analyse them.
- In the Analysis tables, every finding read off an image shows the picture:
  `/sources/thumbnail` serves the stored thumbnail by `image_id`, so a PDF
  figure or a keyframe shows its own pixels rather than the document or the
  clip it came from. The SPA fetches it with the stated purpose rather than
  pointing an `<img>` at the route ([audit.md](audit.md#how-the-spa-sends-the-purpose)).
  Report exports carry the same stored image.
- Failures are soft unless `IMAGE_FAIL_ON_EMBED_ERROR` /
  `IMAGE_FAIL_ON_TAG_ERROR` are set.

### Tables — `tables.py`

`tables.py` reads `.csv`, `.tsv`, `.xls`, `.xlsx`, and `.parquet` files
via Pandas. Each row becomes a document whose metadata carries the
configured id/text/metadata columns. A column named like a key the reader
sets itself (`RESERVED_METADATA_KEYS`: the row structure `origin`, `source`,
`table`, `ft`, and the file keys `file_path`, `file_name`, `filename`,
`file_hash`, `path`, `source_path`, `source_file`) is not copied into the
metadata; it stays in `table.columns` and in the row's text when it is a text
column, and the reader logs that it was kept out.

### JSON — `json.py`

`json.py` handles generic `.json` / `.jsonl` / `.ndjson` files. It also
detects the Nextext transcript schema (a JSONL stream whose segments have
`text` plus either `start_ts`/`end_ts` or `start_seconds`/`end_seconds`)
and emits one segment document per line with timing, speaker, and source
metadata preserved. A social export's `dossier.json` and its bookkeeping never
reach this reader: the social linker claims them (see
[Social media exports](#social-media-exports)).

#### Ingestion granularity

Each Nextext JSONL line becomes exactly one retrievable Qdrant node. The
node's text field contains the segment's prose only (not raw JSON), and
timing/speaker metadata are exposed through the `reference_metadata` dict
so they surface automatically in citation UI.

#### Transcript reference metadata fields

The following fields from a Nextext segment are extracted into
`reference_metadata` and rendered in citations:

| Field | Description |
|---|---|
| `start_ts` | Segment start time in `hh:mm:ss` format (if available) |
| `end_ts` | Segment end time in `hh:mm:ss` format (if available) |
| `speaker` | Speaker name or identifier (if present in segment) |
| `language` | Transcript-text language code (the target for `translate`, the source for `transcribe`) |
| `detected_language` | Auto-detected source-audio language code (equals `language` for `transcribe`; the original source for `translate`) |
| `source_file` | Name of the media file the segment was transcribed from (social and standalone alike; `media_file_hash` carries that file's own hash, while `file_hash` stays the parsed transcript's) |
| `type` | Always `"transcript_segment"` |
| `network` | Always `"nextext"` |

## Ingestion orchestration

The top-level orchestrator is
`docint/core/ingest/ingestion_pipeline.py` (`DocumentIngestionPipeline`).
It is built by `RAG._build_ingestion_pipeline()` and takes:

- the active Qdrant collection,
- the data directory,
- an NER extractor (`docint/utils/ner_client.py`, a thin HTTP client to
  the remote GLiNER service hosted by `vllm-service`) when
  `NER_ENABLED=true`,
- a hate-speech detector when `ENABLE_HATE_SPEECH_DETECTION=true`,
- a progress callback (used by `/ingest/upload` to stream events).

The pipeline iterates files in `INGESTION_BATCH_SIZE` batches, reading each
file's heavy stage from the preprocessing pool (see
[Per-file preprocessing](#per-file-preprocessing)) rather than running it
inline. For each batch:

1. The file extension selects a reader (see above).
2. The reader produces one or more LlamaIndex `Document` objects with
   source metadata attached.
3. The chunker (see [Hierarchical chunking](#hierarchical-chunking))
   produces fine child nodes and optional coarse parent nodes.
4. NER runs in parallel on each fine chunk (when enabled) and annotates
   the chunk metadata with entities and relations.
5. Hate-speech detection runs per fine chunk (when enabled; coarse
   parents are skipped) — Nextext transcript segments in context windows
   instead, see [NER and hate-speech](#ner-and-hate-speech) — and stores
   the parsed verdict of an endorsing finding under a `hate_speech` key in
   metadata.
6. Chunks are embedded with the dense model (`EMBED_MODEL`) and, for
   hybrid collections, the sparse model (`SPARSE_MODEL`).
7. Embeddings and nodes are upserted to Qdrant and to the SQLite-backed
   KV docstore (`docint/core/storage/sqlite_kvstore.py`) in batches of
   `DOCSTORE_BATCH_SIZE` with retry/backoff governed by
   `DOCSTORE_MAX_RETRIES`, `DOCSTORE_RETRY_BACKOFF_SECONDS`, and
   `DOCSTORE_RETRY_BACKOFF_MAX_SECONDS`.
8. A file-hash ledger is updated so identical files are not
   re-ingested on the next run.

## Hierarchical chunking

`docint/core/storage/hierarchical.py` implements `HierarchicalNodeParser`,
a two-level chunker:

- **Coarse parent chunks** — size `COARSE_CHUNK_SIZE` (default 8192
  tokens).
- **Fine child chunks** — size `FINE_CHUNK_SIZE` (default 1024 tokens)
  with `FINE_CHUNK_OVERLAP` (default 0) overlap. A sentence splitter with
  `SENTENCE_SPLITTER_CHUNK_SIZE` / `_OVERLAP` is used to break text at
  natural boundaries.

Parents and children are linked via `node_id` metadata. When
`PARENT_CONTEXT_RETRIEVAL_ENABLED=true`, retrieval can expand a fine hit
to include its parent context — see
[retrieval-and-agents.md](retrieval-and-agents.md#parent-context-expansion).

Set `HIERARCHICAL_CHUNKING_ENABLED=false` to fall back to flat
sentence-level chunking only.

### Pre-embed re-splitting

Even after hierarchical chunking, individual fine chunks can still
exceed the embedding model's context window — most commonly when an
operator raises `FINE_CHUNK_SIZE` above the embedding service's true
limit, or when a source document has a single very long paragraph.
`docint/utils/embed_chunking.py` runs a pre-embed re-chunking pass
(`resplit_nodes_for_embedding`) right before the embedding API is
called:

Token counting uses the embedding model's authoritative tokenizer when
available. The tokenizer snapshot is fetched from the HF cache by
`docint/utils/embedding_tokenizer.py::build_embedding_token_counter()`
during RAG initialization. When the snapshot is missing or the
tokenizer repo is empty (e.g. OpenAI provider), a WARNING is logged and
the code falls back to the `EMBED_CHAR_TOKEN_RATIO` heuristic.

- Within-budget chunks pass through unchanged.
- Oversize chunks are split into sub-nodes via llama_index's
  `SentenceSplitter` at `chunk_size = EMBED_CTX_TOKENS *
  EMBED_CTX_SAFETY_MARGIN`. Each sub-node gets a fresh UUID,
  `embedding_split=True`, `split_part_index`, `split_total_parts`,
  and `hier.parent_id=<original node id>` so that the existing
  parent-context postprocessor can reconstruct the full parent
  content from the docstore at query time.
- The original oversize parent is kept in the docstore (not in the
  vector store) for citation reconstruction; the vector store holds
  one embedding per sub-node.
- Irreducible single-token streams (e.g. a 60k-character word with
  no whitespace) raise `EmbeddingInputTooLongError` loudly so the
  operator can diagnose the source rather than store a lossy
  prefix-only vector.

Tune the pass via `EMBED_TOKENIZER_REPO`, `EMBED_CTX_TOKENS`,
`EMBED_CHAR_TOKEN_RATIO`, and `EMBED_CTX_SAFETY_MARGIN` — see
[configuration.md](configuration.md#embedding--embeddingconfig).

### Stale embeddings

Qdrant collections ingested before the pre-embed re-splitter landed
may carry prefix-only vectors for their oversize chunks. A dedicated
`docint reingest-stale` CLI to identify and re-ingest affected files
is TODO and will follow in a separate PR. For now, re-ingesting the
source files manually via the UI or the existing `ingest` CLI is the
supported workaround.

## NER and hate-speech

Entity extraction runs during ingestion through
`docint/utils/ner_client.py`, a thin HTTP client to the remote GLiNER
service hosted by `vllm-service`. The model and device live on the
service side; the docint side just configures the endpoint
(`NER_API_BASE`, default `http://vllm-router:4000`; bearer auth via
`NER_API_KEY` when the full vllm-service stack is in use). Each chunk
shorter than `NER_MAX_CHARS` is POSTed with up to `NER_MAX_WORKERS`
concurrent worker threads. Detected entities, relations, and aggregate
statistics end up in node metadata and, post-ingestion, in the NER
cache that powers the `/collections/ner*` endpoints.

Two operator-side deployment shapes for the upstream NER service:

- Full `vllm-service` stack (CUDA): docint reaches the router at
  `http://vllm-router:4000/gliner`; set
  `NER_API_KEY=$OPENAI_API_KEY` to satisfy the router's Bearer auth.
- `vllm-service` NER-only stack (Mac or CPU-only Linux, with chat and
  embeddings served elsewhere): docint reaches the GLiNER container directly at
  `http://gliner-ner:8000/gliner`; no Bearer auth needed.

Hate-speech detection is an optional parallel stage governed by
`HateSpeechConfig`. The verdict is the **author's or speaker's stance**
toward group-focused enmity (GMF), never a model boolean: `endorses`,
`quotes_or_reports`, `condemns_or_counters`, `analyzes_or_discusses`,
`unclear` (or `none` for a chunk without such content). Only `endorses`
is a finding. Quoting, reporting, condemning, analysing or asking about
hate is not hate, and a word such as "antisemitic" used to describe
something is not an attack. Image descriptions are judged by the message
the image itself conveys. The uploader's stance is unknown, so a hate
symbol shown with no distancing in the description is a finding.

Flagged chunks carry a `hate_speech` metadata object (`hate_speech`,
`category`, `confidence`, `reason`, `chunk_id`, `chunk_text`,
`source_ref`) that the `/collections/hate-speech` endpoint surfaces in
the UI.

- **Document chunks** are classified one fine chunk at a time with
  `prompts/<code>/hate_speech.txt`. The first `HATE_SPEECH_MAX_CHARS` of
  the chunk are sent; the default of 8192 covers a whole
  `FINE_CHUNK_SIZE` chunk. Coarse hierarchical parents are never
  classified: they are not stored as vectors, so their verdicts would
  never surface.
- **Nextext transcript segments** are one sentence per node, too little
  to tell a speaker who condemns hate from one who spreads it. So they
  are grouped per source file, ordered by `sentence_index`, and
  classified in **context windows** with
  `prompts/<code>/hate_speech_transcript.txt`:
  - a core of about `HATE_SPEECH_WINDOW_TOKENS` of segments is labelled
    per request;
  - it is framed by about `HATE_SPEECH_CONTEXT_TOKENS` of read-only
    neighbouring segments on each side;
  - the model reports segment indices, never text.

  The pass runs on the full node list of a source batch, before
  enrichment splits it into `INGESTION_BATCH_SIZE` node batches, so no
  window loses its neighbours. Findings keep the per-chunk metadata
  shape. The transcript prompt is byte-identical to Nextext's (a test
  pins its hash); without it, segments fall back to per-chunk
  detection.

`hate_speech.txt` is pinned the same way: Nextext judges its keyframe
captions with a byte-identical copy (`hate_speech_image.txt`), so a
change to either side must land in both repos.

Requests carry a strict JSON-schema `response_format`. A provider that
rejects it (HTTP 400/422 other than a context overflow), or whose
constrained reply cannot be parsed, is served unconstrained for the rest
of the run. An unparseable reply, or a failed request, is no finding,
and its log line carries the reply length, never its text. An
unconstrained reply that lists one verdict per statement is read as the
whole chunk: it is a finding when any listed verdict endorses.

Window requests carry an output cap that grows with the core (80 tokens
per segment, at least 1024). A reply stopped at that cap is not trusted:
the window's segments are asked again one per request, each with its
context.

At most `HATE_SPEECH_MAX_WORKERS` windows are in flight at a time.
Stopping the job cancels the queued ones, and three consecutive failed
window requests end the pass instead of calling a dead endpoint once per
window.

The prompts run to 3–5k tokens, so the chat endpoint must serve a context
of at least 8k tokens. One that serves less rejects the request or silently
drops the start of the prompt; raise the context length the endpoint serves.

Gaps and caveats:
- Existing collections keep the verdicts they were ingested with.
  Re-uploading the same files does not re-classify them, because the
  file-hash ledger skips them. Ingest into a fresh collection, or delete
  and re-ingest, to apply the current classifier.

## Source staging

Before ingestion begins, `docint/core/storage/sources.py` copies raw
source files into `QDRANT_SRC_DIR / <collection>/` so that the UI
Inspector and `/sources/preview` endpoint can render previews after the
fact. This directory is separate from Qdrant's own storage and must be
mounted (or writable) for the whole ingest run.

## Observability

### Reading a run in the log

`docker logs -f docint-backend-1` narrates a whole run. Every line a job
produces carries the full `job_id`, so one run can be isolated even when
`DOCINT_INGEST_CONCURRENCY` lets two interleave:

```console
$ docker logs docint-backend-1 | grep 3d9f1c72e84b41a6b0d5c7f29ae61b30
```

Four shapes, in order (invented filenames):

```
Ingest job started | job_id=3d9f1c… collection='field-notes' files=3 bytes=18.0 MB by_type=pdf:1,docx:1,csv:1 hybrid=true ner=true hate_speech=false summary=default resolve=true
Ingest input 1/3 | job_id=3d9f1c… file='annual-report-2024.pdf' type=pdf bytes=8.0 MB
Job 3d9f1c… (ingest) progress: Core pipeline processing PDF (1/3): annual-report-2024.pdf
Job 3d9f1c… (ingest) progress: Extracting entities: 840/2000 chunks processed
Ingest job completed | job_id=3d9f1c… collection='field-notes' duration=14:22 duration_ms=862431 files_processed=3 files_skipped=1 files_failed=0 docs=3 nodes=1284 entities_minted=214 entities_attached=57 empty=false
```

`hybrid`, `ner`, `hate_speech` and `summary` are per-request **overrides**, so
each has three values rather than two: `true`, `false`, and `default` — the last meaning
the request specified nothing and the configured default applies. `resolve` is
a plain flag and is only ever `true` or `false`.

A batch of more than 50 files lists the first 50 and then prints
`Ingest inputs truncated | … listed=50 omitted=452`; the header's
`files=` and `bytes=` always cover the whole batch.

The summary reports `duration` and `duration_ms` both — the second is the
exact integer the SPA's ingest card renders, so the two provably agree
rather than nearly agreeing.

### A run has exactly one duration

The server measures it once — from the moment the user started, upload leg
included, through the queue wait and every stage of the job — and both the
backend log's run summary (`Ingest job completed | … duration=00:19
duration_ms=19004 …`) and the ingest card's timer show that same value. The
card gets it from `duration_ms` on the terminal SSE frame, and a reattached
client from the job snapshot's `duration_ms` / `run_started_at`
(`started_at` still means "a worker slot was acquired"). The log prints
both forms for the same reason — a readable one and the exact integer the
card renders, so the two can be compared rather than trusted. Because the
upload happens before the job exists, the SPA reports how long it took as
`upload_elapsed_ms` on `POST /ingest/finalize` — an elapsed duration, never
a timestamp, so no client clock is trusted, and it is clamped server-side.
Deriving a second duration on the client is what previously let one run
report two numbers a second apart.

### What a run reports while it runs

Every long stage reports a counter in one shape — `Label: n/total unit
processed` — and the SPA renders each as its own bar:

| Message | Stage |
| --- | --- |
| `Reading files: n/total files read` | The generic sweep: every document, image and table the readers open. An image batch spends its hours here. |
| `Transcribing media: n/total clips processed` | Nextext round trips a media lane makes itself, for the clips the preprocessing pool left without a transcript (`MediaTranscriber`). A clip the pool transcribed counts only on its `media` bar (below). |
| `Linking images: n/total images linked` | A social export's images, stored and stamped with their posting. |
| `Extracting entities: n/total chunks processed` | NER. |
| `Detecting hate speech: n/total chunks processed` | Hate-speech detection. |
| `Embedding and storing: n/total batches processed` | The persist lane. |
| `Summarizing collection: n/total units processed` | The post-ingest tree summary: one unit per document (or social author-hour bucket), cache hits included. Its reduce-fold tiers and final synthesis run after `N/N` and are not counted. |
| `Reading the sample: n/total chunks read` · `Fitting topics: n s` · `Labelling topics: n/total topics labelled` · `Assigning topics: n/total chunks processed` · `Aligning topics: n/total chunks processed` | The topics stage ([topics.md](topics.md#the-ingest-stage)), on a thread of its own beside resolution and the summary. Every step is one **Topics** bar that names it; a step without a total (`Scanning chunks: n chunks scanned`, the fit's elapsed seconds, the opening `Starting topics run` and the closing `Topics finished`) pulses instead of filling. |

The shape is what the SPA parses (`lib/ingestStatus.ts`, `TASK_PATTERNS`),
so adding a stage is adding a counter on the server and a line there.
**These messages deliberately carry no filename**: the log throttle keys on
the digit-masked message, so a varying name defeats it and logs one line per
file — tolerable at PDF counts, not at 12k images. The per-PDF and per-file
messages that do name a file predate this and stay as they are.

The denominator every bar needs after a browser reload rides on the
`ingestion_started` frame as `total_files`, counted from the staged batch:
the upload leg's own total lives only in the browser that did the uploading.

### Preprocessing progress

The counters above belong to a job. The heavy per-file stages do not: they
start as each file is saved, which on a large batch is the whole upload, and
run under no job at all until one is finalized. So they are **pulled, not
pushed** — the pool keeps a tally per collection, `GET /ingest/staged` reports
it, and the ingest screen polls it every five seconds while a run is live.
There is no job id to hang an event on, and a browser that reloads mid-upload
has nothing to re-attach to; a snapshot every few seconds is enough against
work measured in minutes per file.

| Stage | Counts | Reported by |
| --- | --- | --- |
| `pdf` | Files | The pool, as it submits and finishes each PDF. |
| `ocr_pages` | Scanned pages | The document orchestrator, per page read, failed or skipped. A digital PDF needs none, so the stage stays hidden. |
| `image` | Files | The pool. One image is one call, so the file is the whole story. |
| `media` | Clips | The pool. The one transcription bar: each clip once, by content hash, as it finishes. |
| `keyframes` | Frames | The image service, per frame — a clip's frames are the only thing that moves once Nextext has answered. |

Two of these hide inside a single task, which is why they report their own
units: a 30-page scan and a long clip are each one queued task for the better
part of an hour, and a file bar alone would sit at 0/1 throughout.

Every stage is the same primitive — a per-file `(done, total)` that only moves
forward. That is what makes the job's `prefetch_batch` harmless: it re-submits
every staged file, and one the upload already finished re-reports `(0, 1)`
without reopening a finished bar. A task that raised is counted `failed` and
stays outstanding until whichever lane next needs the file retries it, because
a stage stuck at 3/10 and one failing read identically otherwise.

**The denominator is work asked of the pool, never a count of what is on
disk.** Staged files outlive the run that ingested them (hash dedup makes a
re-run cheap), so the batch directory accumulates. The job's end is the one
boundary the batch has, so that is where the tally is dropped — keeping
whatever is still in flight, which belongs to whatever asked for it next.

### Progress and the throttle

The pipeline reports progress per chunk, which is written for a client
that renders the latest message and discards the rest. `core/jobs.py`
tees those messages to the log through a throttle
(`docint/utils/logfmt.py`): a stage announces itself, then heartbeats
once per `LOG_PROGRESS_INTERVAL_S` (default 30) until its counter reaches
its total, and its last observed value is always logged even if the stage
stops short. Warnings pushed by the runner are never throttled.

Set `LOG_PROGRESS_INTERVAL_S=0` to log every progress message. On a large
ingest that is thousands of lines.

Note the two callers differ only in what they pass, not in what they see:
the CLI passes `logger.info` as `RAG.ingest_docs()`'s `progress_callback`
and the job runner passes an SSE publisher — but since the job layer tees,
both now produce a readable log. (Before that tee, the API path was nearly
silent while the SPA saw everything, which is the defect this section used
to describe from the wrong side.)

### Extra telemetry

`INGEST_BENCHMARK_ENABLED=true` adds a per-run throughput line
(`nodes_per_s`, `enrich_batches`, `persist_batches`, batch sizes) for
tuning. It is telemetry, not operator information — the run summary above
is emitted regardless.

Retention is the compose logging driver's job (`docker/compose.yaml`,
`local` driver, 50 MB × 5, compressed). There is no file sink.

## Adding a new reader

1. Create a reader under `docint/core/readers/` that returns LlamaIndex
   `Document` objects.
2. Register it in `DocumentIngestionPipeline._reader_for_extension()`
   (or the equivalent dispatcher) so the new extension is routed to
   your reader.
3. Add the extension to the `default_supported_filetypes` list in
   `load_ingestion_env()` so it passes triage.
4. Write a unit test under `tests/` patterned after
   `tests/test_documents_reader.py` or `tests/test_table_reader.py`.
5. Update [configuration.md](configuration.md) if you introduce new env
   vars, and [api-reference.md](api-reference.md) if you change the
   ingestion response shape.
