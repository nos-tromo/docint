# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Data confidentiality — hard rule

**NEVER expose actual production or testing data in any file committed or
pushed to git.** This covers not only file contents but also metadata that
references real data: filenames, file descriptions, social-media account
names or handles, user identifications, sample records, log excerpts, and
screenshots. It applies everywhere git sees — source code, tests, fixtures,
docs, examples, configs, commit messages, and CI files. Use fully synthetic,
invented placeholders instead.

**Likewise, NEVER expose local filepaths from development machines** —
absolute paths or home directories such as `/Users/<name>/...`,
`/home/<name>/...`, or `C:\Users\...` — anywhere git sees. The only
permitted paths are relative project paths starting from the project's
root (e.g. `docker/compose.yaml`).

## Planning

For any non-trivial change (>1 file or any root-cause fix), present a plan and wait for approval BEFORE editing code. Do not start with Edit/Write on a fresh investigation.

## Commands

```bash
# Install dependencies (single env, no extras — docint is CPU-only Python;
# all ML inference is delegated to vllm-service over HTTP).
uv sync

# Start backend (needs Qdrant + an inference endpoint reachable).
# Qdrant comes from the sibling data-plane project: `cd ../data-plane && make up-dev`
uv run uvicorn docint.core.api:app --reload

# CLI tools
uv run ingest --help
uv run query --help
uv run load-models          # cache the embedding tokenizer (host dev only)

# Docker — single CPU image, no profile toggle.
make network   # create the external inference-net + data-net + edge-net + workbench-net (one-time)
make volumes   # create the external Docker volumes (one-time)
make up        # run docint detached, no build (production shape, no host ports)
make up-dev    # like 'up', but publishes the React SPA on the host (no build)
make dev       # build, then up-dev
make bundle     # airgap image tarball built from the latest annotated release tag (production)
make bundle-dev # airgap tarball of the current working tree (dev/soak)
# The CLI targets below that process collection content (resolve, extract,
# topics, search-index[-all]) run inside the running backend via
# `docker compose exec` — `make up` first — so they reach the qdrant/vllm-router
# aliases and their data-protection audit chain lands in the backend's log
# (docs/audit.md); CASE_REF=<ref> REASON=<text> state the purpose, which the
# compose default AUDIT_REQUIRE_PURPOSE=query,disclose makes mandatory for
# extract and topics status (exit code 2 without one).
# Merge duplicate/similar entities for a collection.
make resolve                    # prompts for the collection name
make resolve COLLECTION=mydocs  # non-interactive
make resolve COLLECTION=mydocs CASE_REF=case-0001  # with a stated purpose
# Write a collection's data extract (full transcripts, keyframe descriptions,
# image captions, document text) as a ZIP under RESULTS_PATH. Reads Qdrant
# only — no inference — so it is airgap-safe.
make extract CASE_REF=case-0001                    # prompts for the collection name
make extract COLLECTION=mydocs CASE_REF=case-0001  # non-interactive
# Build the full-text search index for a collection — search_text plus the
# Search in field-picker indexes (payload-only, airgap-safe, idempotent).
# Needed once per collection ingested before search shipped.
make search-index                    # prompts for the collection name
make search-index COLLECTION=mydocs  # non-interactive
make search-index-all                # every collection (one-time backport)
# Read-only: every document, chat and report with the date document
# retention deletes it (docs/retention.md), by reference only. Records no
# period. Not audited, so it keeps a one-off container and needs no running
# backend.
make retention-report             # the configured DOCUMENT_RETENTION_DAYS
make retention-report DAYS=180    # as if 180 days were switched on now
```

## Architecture

Document Intelligence is a RAG stack: FastAPI backend + React SPA + Qdrant vector DB + pluggable inference over any OpenAI-compatible endpoint.

**All ML inference is remote.** docint ships no GPU code and no local model runtime: chat goes through the OpenAI-compatible API, dense embedding through `{EMBED_API_BASE}/embeddings`, reranking through `{RERANK_API_BASE}/rerank`, NER through `{NER_API_BASE}/gliner`, CLIP image+text embedding through `{CLIP_API_BASE}/clip/*`, topic-model fitting through `{TOPICS_API_BASE}/topics/fit`, and sparse embedding through `{SPARSE_API_BASE}/pooling` + `/tokenize`. NER, CLIP and topic fitting default to the LiteLLM router alias of the full vllm-service stack (embedding, rerank and sparse inherit `OPENAI_API_BASE`); standalone CPU profiles (`gliner-only`, `rerank-only`, `clip-only`, `embed-only`, `topics-only`) live in `vllm-service/docker/compose.*-only.yaml` and let non-CUDA dev hosts override the relevant `*_API_BASE` independently — `embed-only` backs both `EMBED_API_BASE` and `SPARSE_API_BASE` from one bge-m3 instance. The runtime container is a single Debian-slim image (no CUDA, no `[cuda]` extra).

**Key modules:**
- `docint/core/rag.py` — Core RAG engine: ingestion, retrieval, postprocessing (reranking, parent context, source diversity), collection management. The active collection is **per-request**, not a shared singleton: `qdrant_collection` is a property over a `ContextVar` bound by `RAG.collection_scope(physical)`, and `index`/`query_engine` are per-collection thread-safe LRU caches (so concurrent users on different collections don't interfere — see the multi-tenant convention below).
- `docint/core/api.py` — FastAPI app with endpoints for chat, ingestion, collections, citations; streams responses. **Summaries are read and built through two different methods**: `GET /summarize` only ever reads (200 with the cached payload, 204 when there is none) and queues nothing, while `POST /summarize` queues a build on a miss or an explicit `refresh=true`. Both build their 200 body with `_cached_summary_payload`, so the two can never describe the same cached summary differently. The split is by method rather than a `queue=false` flag because the SPA fires the read whenever the Summary tab opens — a build is minutes of map-reduce, and a handler with no queue branch cannot start one by accident. Note the payload assembly is *not* free (the `_validation_payload` merge may call the text model), which is why the GET handler is a plain `def` and the POST hops through `to_thread.run_sync`. `GET /metrics` exposes Prometheus request counters/histograms (via `prometheus-fastapi-instrumentator`) for the obs-plane scrape target — aggregate only, no document or user data; unauthenticated like `/version`/`/config`; toggle with `METRICS_ENABLED` (default `true`, see `env_cfg.load_metrics_env`).
- `docint/core/jobs.py` — **Ingest job registry**: `IngestJobManager` holds
  runs in memory keyed by `job_id`, owner-scoped, bounded by
  `DOCINT_INGEST_CONCURRENCY` (default 1). `POST /ingest/finalize` queues a job
  and returns `202 {job_id}`; clients consume progress from the
  owner-multiplexed `GET /ingest/jobs/events`, which replays a **collapsed**
  history on connect (started + up to 100 warnings + latest progress + terminal), so
  a browser reload re-attaches mid-run. A second job for a collection already
  ingesting is refused with 409 carrying the in-flight `job_id` — overlapping
  runs can double-write, since file hashes are only recorded after a run's
  final node batch. Entity resolution runs as a stage *inside* the job, so it
  no longer depends on a client being attached. Jobs survive a browser reload
  but **not** a backend restart (in-memory by design, mirroring Nextext's
  `nextext/api/jobs.py`); the staged files remain on disk and hash dedup makes
  a re-run cheap. The module holds no docint domain imports — the pipeline call
  is injected as a `runner`. **A run's duration is computed once, here, and
  rendered identically in the backend log and the SPA's ingest card**: the
  clock starts at job *creation* (so a queue wait counts) offset by the
  client-reported `upload_elapsed_ms` (so the upload leg counts), and the same
  value is logged, put on the terminal frame as `duration_ms`, and exposed on
  the snapshot alongside `run_started_at`. Do not reintroduce a client-derived
  elapsed for a finished run: two nearly equal durations floored on either
  side of the wire disagree by a whole second whenever their difference
  straddles a boundary, which is how one run came to report `00:18` in the log
  and `00:19` on the card. `started_at` keeps its own meaning (worker slot
  acquired) for queue-depth analysis.
- `docint/agents/turn/` — **Agent turns**: the tool-calling loop (`loop.py`) that answers `/query` and `/stream_query` chat turns, with its tools, budget and conversation window. Some failures before it shows anything (tools refused, no room or model slot) fall back to the plain path; the package imports nothing from `core.rag` or `core.state`. See `docs/retrieval-and-agents.md` § Agent turns.
- `docint/core/state/collection_ownership.py` + `collection_owner_manager.py` — **Per-user collection ownership** (multi-tenant). `CollectionOwnership` ORM (table `collection_owners` in the shared session DB) is the source of truth for the `(owner, logical_name) ↔ physical_name` mapping; `CollectionOwnerManager` (mirrors `ReportManager`) does `register`/`resolve`/`list_for`/`delete` + legacy backfill to `DOCINT_DEFAULT_IDENTITY`. Physical name = `u{sha256(owner)[:12]}__{logical}` (legacy rows keep the bare name — no Qdrant rename). Exposed via `RAG.ensure_collection_owner_manager()`; the API gate is `_require_owned_collection(logical, principal) -> physical` (404 on cross-owner, like `_get_owned_report`).
- `docint/core/ner.py` — Entity aggregation / clustering / graph building over already-extracted NER metadata (pure post-processing; no model inference). Merge modes: `exact` (case-insensitive), `orthographic` (alphanumeric-compacted, the default — already collapses `Africa`/`africa`/`Acme Corp`), and `resolved` (groups by durable canonical entity id from the resolution store, falling back to orthographic for unresolved surfaces).
- `docint/core/entities/` — **Entity resolution**, the only way to merge *semantically* similar entities (`USA`/`United States`, `EU`/`European Union`). `resolution.py` is the pure, dependency-injected pipeline (normalize → exact alias → type-blocked vector match ≥ `RES_EMBED_THRESHOLD` → conservative LLM tie-break → mint). `store.py` (`EntityStore`) persists one point per canonical entity in the hidden `{collection}_entities` Qdrant companion (vector = name embedding; payload = `canonical_name`, `type`, `aliases`). Triggered by `RAG.resolve_entities()` (re-runnable, idempotent) via the `resolve` CLI or `POST /collections/entities/resolve`; reuses the existing remote embedding + chat clients (no new model runtime). Tuned by `RES_EMBED_THRESHOLD` (0.86), `RES_LLM_TIEBREAK` (true), `RES_CASE_NORMALIZE` (true), `RES_VECTOR_K` (5), `RES_BATCH_SIZE` (defaults to `INGESTION_BATCH_SIZE`; embed/resolve batch cadence, bounded memory on large collections) in `env_cfg.py`. Tie-break prompt: `prompts/{en,de}/entity_tiebreak.txt`.
- **Images are ordinary retrieval sources, not a side lane** (`core/rag.py::MultimodalRetriever` + `_retrieve_image_nodes`). The image lane is half of the retriever: CLIP candidates become caption nodes that join the text hits *before* ranking, so one reranker pass scores both modalities on one scale, the generator sees images in `context_str` and can cite them, and `CitationNumberingPostprocessor` numbers them like any other source. Everything downstream (parent context, diversity, link-following, synthesis, the citation panel) is modality-blind by construction. A lane outage degrades the answer to text-only; it never fails the query. **Do not reintroduce a post-generation append** — an appended source cannot be cited by the answer that was written without it. A standalone image file exists in *both* collections (`ImageReader` writes its caption as the document's text, `ImageIngestionService` writes the CLIP point), so `MultimodalRetriever` drops the lane's copy when the main-collection node for the same `image_id` was already retrieved. The collection summary draws a document's figures/keyframes from the `_images` companion by document hash (`_summary_image_nodes_for_document`), at most four per document.
- **Image relevance is gated after the rerank** (`core/rag.py::_image_query_for_clip` + `ImageRelevanceFloorPostprocessor`). CLIP generates candidates; the shared reranker scores their captions and `IMAGE_RERANK_MIN_SCORE` (default `0.05`) drops the rest, after one re-score of any sub-floor image inside the top-n against a one-line list of the visible cues the query needs, with their alternatives rather than a guessed answer (kept when that reaches `IMAGE_RESCORE_MIN_SCORE`, default `0.02`). The floor runs directly after the reranker and applies to image nodes only — the top-n cut alone cannot protect a sparse collection, where a merely-nearest image takes a slot for lack of competition. The floor deliberately sits on the **reranker** score, never on raw CLIP cosine: measured on a live collection, an unrelated query and a genuinely matching one both land in a ~0.20–0.30 CLIP band (gibberish scored 0.233 against a real hit's 0.280), so no absolute CLIP threshold separates them — reranker scores do for a query the caption answers outright (0.12–0.90 when a relevant image exists vs ≤0.0037 when none does), but a question *about* the imagery scores the relevant image 0.0044–0.0065, under the floor, which the re-score recovers only in part. This also puts image scores on the same scale as text sources instead of making junk images look 100× more relevant. Because the deployed checkpoint (`openai/clip-vit-base-patch32`) has an **English-only text tower**, the query is translated to English before embedding whenever `RESPONSE_LANGUAGE` is not English — an untranslated German query ranks near-randomly. The reranker gets the *original* query (bge-reranker-v2-m3 is cross-lingual). Both stages fail soft: a translation outage embeds the untranslated query, and a rerank outage surfaces ungated images rather than blanking the lane — `VLLMRerankPostprocessor` stamps its swallowed transport error on the nodes (`docint_rerank_applied=False`; a *wholly* unscored set reads the same), so the floor stands down and only cuts, in the fused text/image order, instead of reading it as "everything scored below the floor". Image sources carry citation identity like text sources do, and through the same normalizer: `_source_from_payload` knows the `_images` payload shape (`image_id` → `chunk_id`, `source_doc_id` → `file_hash`, `source_path` → filename, caption+tags → body), so `id` is the retrieved point id and `chunk_id` the image content hash. Never hand-build an image source dict beside it. **The companion is also where a cited image is read back from**: a citation persists only a node id, and an image's id names an `_images` point, so `get_source_by_node_id` falls through to `{collection}_images` after the main collection misses — without that every picture in a revisited session rehydrated as an empty source. The hash a source is previewed and zipped by is one rule, `core/summary/units.py::source_file_hash` (`file_hash` → a keyframe's `media_file_hash` → `source_doc_id` unless it merely repeats `posting_uuid` → `image_id`), shared by `_source_from_payload` and the citation row, and `_resolve_source_file_path` scrolls the companion by `image_id`/`media_file_hash` for the path — a social artifact's `source_doc_id` is the posting's uuid, which no store can resolve.
- **Reranking is always remote.** `core/rag.py::RAG.reranker` builds a `VLLMRerankPostprocessor` that POSTs to `{RERANK_API_BASE}/rerank` in the Jina shape (`{model, query, documents, top_n}` → `{results: [{index, relevance_score}]}`) regardless of `INFERENCE_PROVIDER`. Defaults inherit from `OPENAI_API_BASE` / `OPENAI_API_KEY` / `OPENAI_TIMEOUT`; override per-knob with `RERANK_API_BASE` / `RERANK_API_KEY` / `RERANK_TIMEOUT`. The full vllm-service stack exposes `/v1/rerank` via the LiteLLM router; the `rerank-only` deployment shape (CPU container, pairs with `gliner-only` for non-CUDA dev) expects `RERANK_API_BASE=http://rerank-only:8000`. Transport failure (endpoint unreachable, malformed payload) degrades to original retrieval order (top_n unranked) — no crash, no local fallback model.
- **Sparse embedding is always remote, and its wire format is frozen.** `core/rag.py::RemoteSparseEncoder` POSTs to `{SPARSE_API_BASE}/pooling` (`task: token_classify`) and `{SPARSE_API_BASE}/tokenize` regardless of `INFERENCE_PROVIDER` — there is no local fastembed/onnxruntime encoder any more. `SPARSE_API_BASE` / `SPARSE_API_KEY` / `SPARSE_TIMEOUT` inherit from `OPENAI_API_BASE` / `OPENAI_API_KEY` / `OPENAI_TIMEOUT` like the `RERANK_*` knobs; `SPARSE_MODEL` is `BAAI/bge-m3` on every provider. The `embed-only` deployment shape (CPU container, pairs with `gliner-only` / `rerank-only` / `clip-only`, serves dense embedding + sparse weights + tokenization from one bge-m3 instance) expects `SPARSE_API_BASE=http://embed-only:8000`. Its method bodies are intentionally frozen: production collections' sparse vectors depend on encoding this exact way, so changing the request/response shape would silently desync retrieval against already-ingested data. `ENABLE_HYBRID` defaults to **true** when `INFERENCE_PROVIDER=vllm` or `SPARSE_API_BASE` is explicitly set, **false** otherwise (see `resolve_enable_hybrid()` in `env_cfg.py`). Unlike the reranker, sparse encoding is deliberately **not** fail-soft: `RAG.probe_sparse_endpoint()` checks the endpoint before an ingest job's first batch and fails the job cleanly rather than risk writing dense-only points into a hybrid collection.
- **Dense embedding fails loudly and names its own endpoint.** `BudgetedOpenAIEmbedding` (`utils/openai_cfg.py`) classifies the embed endpoint's own faults — unreachable, 401/403, 404, any other HTTP status — into `EmbeddingEndpointError`, whose message carries the resolved base URL, the model, and the knob to change; a context overflow is checked *first* and keeps its existing `EmbeddingInputTooLongError`, and anything else propagates untouched so a docint-side bug is never relabelled an outage. Every embedding path is wrapped, the **query** path included — leaving that one unguarded is what let a one-line config mistake surface as an unexplained chat-stream crash whose traceback was entirely llama_index frames. The commonest fault is `EMBED_API_BASE` missing its `/v1`: the OpenAI SDK appends `/embeddings`, so `http://embed-only:8000` 404s while `SPARSE_API_BASE` on the *same container* is correct bare — one host, two forms. `RAG.probe_embed_endpoint()` runs one embed call beside `probe_sparse_endpoint()` before an ingest stages any file, so the failure costs a second instead of a whole parse pass (vision OCR alone is minutes per page). In the chat stream the same error is reported as SSE code `embedding_unavailable`, never `generation_failed` — the latter reads as a chat-model fault and sends the operator to the wrong service.
- `docint/utils/env_cfg.py` — **All** environment-backed configuration dataclasses live here (see below)
- **Per-directory design notes** load when Claude works in that directory; read the matching one before changing the area: `docint/core/ingest/` (preprocess pool, social linker, media transcription, image OCR), `docint/core/readers/`, `docint/core/ocr/`, `docint/core/state/` (report builder), `docint/core/search/`, `docint/core/extract/`, `docint/core/retrieval/` (visual answer target), `docint/utils/` (NER, CLIP and translate clients), `frontend/` (icon actions, drawn icons, the purpose header) — each holds a `CLAUDE.md`.

## Key Conventions

- **Container hardening (deploy ADR 0001)**: both containers run non-root with
  read-only root filesystems — the backend as uid `10001` (`app`,
  `HOME=/home/app`), the frontend on `nginxinc/nginx-unprivileged` as uid `101`
  listening on **:8080** (the edge gateway's `docint-frontend` upstream must
  match). Every runtime write must land on a volume (`/var/lib/docint/*`,
  `/home/app/.cache/*`) or `/tmp` (the disk-backed `media-tmp` volume on the
  backend, a tmpfs on the frontend); compose pins
  `DATA_PATH`/`PIPELINE_ARTIFACTS_DIR`/`RESULTS_PATH` to the external
  `pipeline-storage` volume because their `$HOME`-derived defaults are
  unwritable in-container. Volume ownership is normalized automatically: the
  one-shot `volume-permissions` compose service (root, backend image, runs
  before the backend via `depends_on: service_completed_successfully`) chowns
  wrong-owner entries on four docint volumes to `10001:10001`, and empties the
  fifth (`media-tmp`) — an
  image-build chown can't do this, since runtime volume mounts shadow image
  paths. If the sessions DB is still unwritable anyway, the backend **fails at
  startup** with `SessionStoreMigrationError` (`docint/core/state/base.py`):
  session-store column migrations are eager (API lifespan) and fatal, because
  serving with a stale schema 500s every conversations query.
- **Python ≥3.11, <3.12**. Use `uv` for dependency management (`uv add`/`uv remove` to keep `pyproject.toml` and `uv.lock` in sync).
- **Centralized config**: All `os.getenv` calls and config dataclasses must live in `docint/utils/env_cfg.py`. Other modules import from there. If a subpackage needs a short import path, use a thin re-export module.
- **Test synchronization**: Every functional change must include corresponding test updates. Tests are in `tests/` and use pytest. `conftest.py` provides mock stubs for external dependencies like `magic`.
- **Google-style docstrings** for new/modified functions and classes.
- **Logging conventions** (`docint/utils/logger_cfg.py` — one stderr sink at `LOG_LEVEL`; there is no file sink, and retention belongs to the compose `local` driver; stdout belongs to the data-protection audit log alone, so nothing may print there — `init_logger` takes over uvicorn's stdout access handler). Prose with loguru's `{}` placeholders and args passed separately, **never f-strings** — loguru skips formatting for a filtered record, and pre-formatting defeats that. Reserve `Event name | key=value key=value` for lines an operator or a script greps for numbers (run boundaries: `Ingest job started`/`completed`, `Pipeline complete`, `Turn complete`); everything else is a sentence. Identifiers in `'{}'`, counts bare. Use `logger.exception`, not `logger.opt(exception=…)` — both appear historically; new code picks the first. `logger.bind()`/`extra=` are unused by design. **Log messages are always English regardless of `RESPONSE_LANGUAGE`** — they are operator-facing, not user-facing, like the JSON schemas and enum values. **Never log document text, a user's query, or an answer** — log shapes and counts instead; `_log_turn_summary` takes the response dict rather than any text precisely so no such path exists, `diagnose=False` keeps locals out of tracebacks, and `core/errors.py` redacts the value pydantic attaches to a validation error (the one place a question could otherwise leak). Access lines carry the path without its query string — uvicorn's via `_QueryStringAccessFilter`, the frontend nginx's via its `scrubbed` `log_format` — since query parameters carry search terms and entity names. **A log line must never be able to fail the work it describes**: the job tee, the run banner and the turn line all swallow their own exceptions, because `ingestion_pipeline` re-raises whatever a progress callback threw. A long-running stage reports through the job's progress callback rather than logging directly, so `core/jobs.py` can throttle it (`LOG_PROGRESS_INTERVAL_S`) — see `docs/ingestion.md` § Observability.
- **Data-protection audit trail (§76 BDSG; `docs/audit.md` is the reference).** `docint/utils/audit_event.py` and `audit_runtime.py` are vendored byte-identically from `nos-tromo/.github` `configs/audit/` — never edit them here (ruff format must leave them alone; the hub's `validate_audit_lib.py` checks both). `docint/core/audit.py` is the glue: one `Auditor` per process, opened in the lifespan (`_start_audit`) and installed for `audit.current()`; a route opens an `Operation` with `Depends(audited("<action>", "<operation>", also=(...)))` (or `audit.begin(...)` once the operation is known), which parses `X-Audit-Purpose` (400), refuses a non-admin's foreign `owner` (403) and a missing required purpose (428), both recorded as `denied`. `AUDIT_REQUIRE_PURPOSE` is empty in the code and `query,disclose` under `docker/compose.yaml` — colon-less (`${AUDIT_REQUIRE_PURPOSE-query,disclose}`) so an empty value in `.env` switches it off; keep it that way, since `:-` would leave no way to require nothing. Record **once**, after the data is gathered and before it is returned: `op.record(target=…, criteria=…, recipient=…)` with references only (`docint/core/audit_targets.py` builds them — point ids, file hashes, entity keys, dedupe keys), never text; a question goes in as `question_sha256`. Model calls go beneath it (`op.child("ai_call", …)`), batch work counts its calls with the meter (`docint/utils/audit_meter.py`: clients call `count_transfer`, the operation wraps its work in `audit.metered(op)` and writes `op.transfers(meter)` — one `ai_call` per stage per run, never per call). **Fail closed**: a failed write raises (`audit.AUDIT_FAILURES`) and fails the request (generic 500, no data), the stream (error frame instead of the result) or the job; code that swallows its own exceptions re-raises those first. A server error settles an open operation as `error` through the global handlers (`docint/core/errors.py`). The meter rides a `ContextVar`, so **a new thread pool or thread whose work calls a model must run it through `in_context(fn)`** (once per submission), or its calls go uncounted (and lose their user's `X-Cache-Scope`). Jobs carry their request's `AuditContext` (`IngestJobState.audit`). **Calls to another audited service state the work's purpose**: the Nextext client sends `audit_forward.forward_headers()` on every request — the purpose and request id that `audit.metered` (and the upload route, for the work it submits) bound via `audit.forwarding_of`, else `reason=docint ingest` — because Nextext refuses a job poll (`query`) or an artifact download (`disclose`) without one; a new client for an audited service sends the same. stdout carries audit lines only — ops logs stay on loguru's stderr sink. CLI commands open their own chain with `audit.cli_audit(...)`. **A new route is not done until `docs/audit.md`'s route table says what it records, or why it records nothing**; tests get a chain on a `StringIO` from the autouse `audit_stream` fixture, which runs `verify_chain` at teardown.
- **Pre-commit is mandatory**: always run `uv run pre-commit run --all-files` before finishing work (ruff check, ruff format, pyrefly).
- Prefer incremental, focused commits. When changes affect both API and UI, update `README.md` or the relevant `docs/` page — reference material (routes, env vars, flags, screen behaviour) belongs in `docs/`; the README stays a short orientation page.
- Frontend lives in `frontend/`. Keep business logic in the API/agents layer. Frontend dev: pnpm; tests: Vitest. The SPA defaults to a light theme (OS-preference driven, toggled via the shared `AppShell` chrome's sidebar slot, tri-state theme toggle and user menu incl. sign-out — `@infra/ui#v0.31.0`); dark remains available via the toggle or an explicit OS dark preference. There is exactly one header row (`AppShell`'s) — no duplicate sidebar headline. It carries the signed-in identity (`user`, from the authenticated `GET /whoami`, undefined while loading/on error) and the release version (`version`, from `GET /version`); neither is echoed anywhere else. Its `headerActions` slot holds the purpose bar (`@infra/ui`'s `PurposeBar`, scope `PURPOSE_SCOPE` = `docint`, `required` while `GET /config`'s `require_purpose` is non-empty), where the purpose every request carries is stated.
- **The user guide ships with the app, and changes with it.** The header's question mark (`frontend/src/help/AppHelp.tsx`, in `AppShell`'s `help` slot) opens `frontend/src/help/de.md` or `en.md` in the UI language. It is written for users, not operators. A change to what a user sees or does updates both files in the same PR. Bold marks the UI's own words and quotation marks its messages; `help.test.tsx` checks both against the catalogs, and the two files for the same outline. State no limit or period that a host can set. In text a user reads the app is called Document Intelligence; `docint` is its technical name. `/docint/#help` opens the guide directly, and the portal (edge-plane) links there.
- **Multi-tenant / per-user isolation (load-bearing)**: Collections, chat sessions, and reports are owner-scoped by the resolved principal (`docint/core/auth/principal.py` reads `DOCINT_AUTH_HEADER`, default `X-Auth-User`, then — only while no `DOCINT_EDGE_SECRET` is set — falls back to `DOCINT_DEFAULT_IDENTITY`, else 401). **Whether identity headers are believed is decided there too, and only there**: with `DOCINT_EDGE_SECRET` set, the user, groups and `X-Auth-Name` headers count only on a request whose `X-Edge-Secret` matches (`hmac.compare_digest`); any other request resolves as if it sent none, and with the secret set that is a 401 — the dev fallbacks `DOCINT_DEFAULT_IDENTITY` and `DOCINT_DEFAULT_GROUPS` are ignored then (one startup warning when either is set beside it), so neither a container on the shared `inference-net`/`data-net` nor a fallback left in `.env` can supply a user or the admin group. Unset keeps the legacy trust-any-caller behaviour, warned about once at startup when no default identity is set either; a secret under 32 characters stops startup (`check_principal_config`, run first in the lifespan). `Principal.via` records whether the name came from a header (`edge`) or the fallback (`system`), for the audit trail. Never read an identity header anywhere else — `/whoami`'s display name is `Principal.display_name` for that reason. Collection names are *logical*; the physical Qdrant name is namespaced per owner (`CollectionOwnerManager`), so two users can own the same name. Every collection-scoped endpoint resolves + gates the caller's logical name via `_require_owned_collection` / `_scoped_collection` (404 cross-owner) and binds the active collection **per-request** through `RAG.collection_scope` (a `ContextVar`). `/collections/select` is a non-mutating validation only — clients must send `collection` on every collection-scoped request (the SPA reads `useUiStore.selectedCollection`). The `SessionManager` chat runtime is threaded per request too (`start_session`/`chat`/`stream_chat` take `(session_id, owner)`; no shared `session_id`/`_owner`/`chat_engine`/`chat_memory`). **Never reintroduce process-global active-collection or session state** — it silently breaks (or cross-contaminates) concurrent users. **The shared chat backend's prompt-prefix cache is partitioned per user too**: every chat/completion call carries `X-Cache-Scope`, a per-process keyed pseudonym of the principal's name (`docint/utils/cache_scope.py`), bound per request by `CacheScopeMiddleware` (pure ASGI, `docint/core/auth/cache_scope.py`) and per job from its audit actor in `_run_job`; a new chat client sends `cache_scope.headers()` on each call (`docs/audit.md` § Calls to the inference router). **A process-wide cache over user content puts `cache_scope.current()` in its key** (the translation and image-description caches do), so no user's entry is another's faster hit; the PDF artifacts, shared by content hash, are the one documented exception. Members of the admin group (from the gateway's `X-Auth-Groups`) operate in another owner's namespace via the `owner` query param (`Principal.effective_owner`), recorded in the audit trail as acting `on_behalf_of` that owner; a non-admin's `owner` naming someone else is refused (403) on every audited route and recorded as denied, is ignored elsewhere, and cross-owner names remain 404. Multi-tenant invariants are guarded by `tests/test_{principal,collection_owner_manager,api_collections_ownership,rag_stateless_concurrency,session_concurrency,multiuser_isolation,cache_scope}.py`.
- **Hidden collection suffixes**: `docint/core/rag.py` defines `HIDDEN_COLLECTION_SUFFIXES` (currently `("_images", "_dockv", "_entities")`). `RAG.list_collections()` filters these out, which transitively hides them from `/collections/list` and makes `select_collection()` reject them. Extend the tuple rather than adding filters at the UI layer. The companions share the base collection's lifecycle — `delete_collection` and the empty-ingestion cleanup remove `{name}_images`/`{name}_entities` alongside it.
- **Locale-aware prompts and UI**: The env var `RESPONSE_LANGUAGE` (values `en` | `de`, default `en`) drives the entire app — backend and frontend.
  - **Backend**: LLM prompt templates live under `docint/utils/prompts/{en,de}/<name>.txt`; non-prompt ui_strings (reports, exports) under `docint/utils/ui_strings.py`. Both read `load_language_env().code`. Unknown `RESPONSE_LANGUAGE` values silently fall back to `en`. Adding a new prompt = add in both `en/` and `de/`. Adding a new locale = create the subdir, translate all prompt files (currently 38) and ui_strings entries.
  - **Frontend**: The SPA locale catalog lives in `frontend/src/i18n/` (TypeScript, typed, ~760 keys across all screens). Keys are dot-namespaced by screen (`common.*`, `chat.*`, `ingest.*`, etc.) and interpolate via `{name}` placeholders and the `format()` helper. The `useT()` hook and `LanguageProvider` read `RESPONSE_LANGUAGE` from `/config`. Frontend and backend share key parity — when adding a UI string to the backend, ensure the frontend has its counterpart in both `en/` and `de/` catalogs before the PR.
  - **Protocol invariants**: JSON output schemas, intent labels, hate-speech `category` enum, API field names, and enum values stay English in every locale — they are protocol, not prose. Collections, models, and product names (`docint`, Nextext, etc.) are never translated.

### Deployment: edge-plane gateway sub-path

The docint SPA is served in production under the canonical `/docint/`
sub-path behind the `edge-plane` gateway, not at its own vhost root. The
`frontend` service joins the external `edge-net` network (alongside its
existing `docint-net` membership) as alias `docint-frontend`, which is how
the gateway reaches it. Vite is built with `base: '/docint/'`, the API base
derives from `BASE_URL` (`VITE_API_BASE_URL` still overrides it verbatim
when set — e.g. for standalone/dev use outside the gateway), the SPA router
uses a matching `basename`, and the frontend's nginx template strips the
`/docint` prefix internally before falling through to the existing
root-anchored locations (SSE endpoints included), redirecting bare `/` to
`/docint/`. NB: every NEW backend route must be registered in BOTH
`frontend/nginx/default.conf`'s proxied-prefix regex and the `API_PREFIXES` list
in `frontend/src/lib/devProxy.ts` (which `vite.config.ts` imports), or the SPA
fallback silently serves index.html for it (bit us with `/whoami`). The reverse
collision exists too and is worse, because it only shows on a page *reload*: a
backend prefix that is also an SPA route sends the page to the API. `/ingest` is
exactly that — the ingest screen and the CLI/batch `POST /ingest` — so both
layers split that one path by method (nginx's `$ingest_spa_page` map plus its
`@spa_shell` named location; `spaShellBypass` on the dev side), and
`devProxy.test.ts` asserts the two stay in step. Everything under `/ingest/`
is API-only. The gateway is the sole production entry point and is what
injects `X-Auth-User` for the backend's trusted-header principal seam
(`docint/core/auth/principal.py`), together with this app's shared secret in
`X-Edge-Secret`. With `DOCINT_EDGE_SECRET` set to the same value (edge-plane's
`make secret` mints it), the backend believes identity headers only from
requests carrying it. The frontend nginx forwards request headers untouched on
every proxied location, SSE included, so it never needs the secret — a new
location must not override `X-Edge-Secret`/`X-Auth-*` or stop forwarding
request headers (`tests/test_frontend_proxy_config.py` checks this). Rollout
order: the gateway sends the secret before docint enforces it; the reverse
makes every request anonymous in between. Production leaves
`DOCINT_DEFAULT_IDENTITY` unset so requests without a trusted identity are
rejected as unauthenticated — and with `DOCINT_EDGE_SECRET` set the fallback
is ignored anyway. The `DOCINT_DEFAULT_IDENTITY` fallback stays
dev-only.

## Environment example

`.env.example` follows deploy's shared format (deploy `docs/runbooks/env-sync.md`, For member authors); check with `python3 -B ../deploy/scripts/check_env_examples.py .`.

## Git & PR Workflow

- Never commit directly to `main`; always branch (`feat/`, `fix/`) and open a PR.
- Never create a NEW PR when an existing PR for the work is open — push additional commits to that branch.
- Releasing is bumping `[project].version` in `pyproject.toml` (and `uv.lock`) in the release PR; the `release-tag` workflow mints the tag on merge to `main`. Never tag by hand.
- Use single, non-compound shell commands for `gh` operations (no `&&` chains); if `gh pr merge` is blocked, fall back to the GitHub MCP merge tool.

## Verification

Before claiming a check is green, run the actual command and paste the output. `git ls-files` does not cover untracked files — use `pre-commit run --all-files`. After opening a PR, confirm CI actually triggered on the latest push before declaring done.

## Communication Style

Keep changes minimal and scoped. Do not add explanatory code comments for trivial or self-evident changes. Do not overwrite existing test files with Write — use Edit to append or modify tests.
