# CLI reference

Docint ships twelve console scripts, all registered in
`pyproject.toml` `[project.scripts]` and installed automatically when
you run `uv sync`.

| Script | Module | Purpose |
|---|---|---|
| `docint` | `docint.cli.serve:main` | Run the FastAPI backend (uvicorn). |
| `ingest` | `docint.cli.ingest:main` | Batch ingest documents into a collection. |
| `resolve` | `docint.cli.resolve:main` | Merge duplicate / semantically-similar entities into durable canonicals. |
| `extract` | `docint.cli.extract:main` | Write a collection's data extract (transcripts, keyframe descriptions, captions, document text) as a ZIP. |
| `topics` | `docint.cli.topics:main` | Build, extend, align or inspect a collection's topics. |
| `search-index` | `docint.cli.search_index:main` | Build the full-text `search_text` payload index for one collection. |
| `search-index-all` | `docint.cli.search_index:main_all` | Backport that index across every collection on the host. |
| `retention-report` | `docint.cli.retention_report:main` | Show what document retention deletes, and when. Read-only. |
| `query` | `docint.cli.query:main` | Run batch chat queries and collection-level exports. |
| `query-eval` | `docint.cli.eval:main` | Corpus retrieval evaluation across retrieval modes. |
| `verify` | `docint.cli.verify:main` | Check Qdrant ↔ docstore consistency (optionally repair). |
| `load-models` | `docint.utils.model_cfg:main` | Cache the embedding tokenizer for offline token counting. |

All commands respect the environment settings from `.env` /
`docint/utils/env_cfg.py`. See [configuration.md](configuration.md) for
variables referenced below.

## `docint` — run the backend server

```bash
uv run docint
```

Source: `docint/cli/serve.py`. Loads the bind address via
`load_serve_config()` and runs `uvicorn docint.core.api:app` on the
configured host/port (no auto-reload). For local development with
hot-reload, call uvicorn directly:

```bash
uv run uvicorn docint.core.api:app --reload
```

This command runs the **backend only**. The React frontend is served
separately — the Vite dev server (`cd frontend && pnpm dev`) in
development, or the nginx sidecar in Docker. See [ui-guide.md](ui-guide.md).

## `ingest` — batch ingestion

```bash
uv run ingest
```

Source: `docint/cli/ingest.py`. The command:

1. Calls `set_offline_env()` to honour `DOCINT_OFFLINE`.
2. Resolves the data directory from `DATA_PATH` (default `~/docint/data`).
3. **Prompts** interactively for a Qdrant collection name.
4. Runs `RAG.ingest_docs(...)` with `build_query_engine=False` so that
   large reranker and generation models are not loaded on the ingestion
   host.
5. Calls `rag.unload_models()` when done.

Useful env vars:

- `DATA_PATH` — directory that holds the input corpus.
- `INFERENCE_PROVIDER`, `OPENAI_API_BASE`, `EMBED_MODEL` — point the
  embedder at the right backend.
- `NER_ENABLED`, `ENABLE_HATE_SPEECH_DETECTION` — toggle ingestion-time
  extraction.

## `resolve` — entity resolution

```bash
uv run resolve                      # prompts for the collection
uv run resolve --collection demo    # non-interactive
```

Source: `docint/cli/resolve.py`. Merges duplicate and semantically-similar
named entities (e.g. `USA` / `United States`) for a collection into durable
canonical records, so the NER views can group by canonical entity under
`entity_merge_mode=resolved`. Re-runnable and idempotent. Tuned by the
`RES_*` settings in `docint/utils/env_cfg.py` (`RES_EMBED_THRESHOLD`,
`RES_LLM_TIEBREAK`, `RES_CASE_NORMALIZE`, `RES_VECTOR_K`). In Docker the
`make resolve` target runs this inside the running `backend` container
(`docker compose exec`) so it reaches the `qdrant` / `vllm-router` network
aliases and its audit chain lands on the backend's log
([Audit log](#audit-log)).

## `extract` — written data extracts

```bash
uv run extract                                  # prompts for the collection
uv run extract mydocs                           # the whole collection
uv run extract mydocs --target <file_hash>      # one source
uv run extract mydocs --no-pdf --out ./out      # skip the PDF, choose a directory
```

Source: `docint/cli/extract.py`. Renders a collection's full transcripts,
keyframe descriptions, image captions and document text as a ZIP under
`RESULTS_PATH` — the offline twin of `POST /collections/{name}/extracts`,
sharing its gather, partition and bundle code. Reads Qdrant only: no
inference, so it is safe on an airgapped host. In Docker the `make extract`
target runs it inside the running `backend` container so it reaches the
`qdrant` alias; the archive lands on the same `pipeline-storage` volume. The bundle layout and the caps are documented in
[extracts.md](extracts.md).

## `topics` — topic runs

```bash
uv run topics status                     # prompts for the collection
uv run topics build mydocs
uv run topics discover mydocs
uv run topics align mydocs
make topics OP=build COLLECTION=mydocs   # in Docker; OP defaults to status
```

Source: `docint/cli/topics.py`. The offline twin of
`POST /collections/{name}/topics`: the same service, run in this process (see
[topics.md](topics.md)). The first argument is `build`, `discover`, `align` or
`status`; the second is the collection, prompted for when omitted. Like
`search-index`, it takes the logical name the app shows or the physical one,
and refuses a logical name several users own, listing each physical name.

- `status` prints the active run's id, topic count and coverage
  (`run=… topics=… assigned=…/… unassigned=… pending=…`), then one line per
  topic, largest first: `T<id>`, its size, its label and its first three
  keywords. It prints `No topics yet.` when the collection has no usable run.
- `build`, `discover` and `align` log their progress at INFO, throttled by
  `LOG_PROGRESS_INTERVAL_S`, log each warning as `<message> (<code>)`, and end
  by printing `<action>: run=… topics=… added=… assigned=…`. A run waits for
  the collection's lock like an API job, so the two never write one collection
  at once.

| Exit code | When |
|---|---|
| `0` | Success, a `status` with no run included. |
| `1` | An endpoint fault. The logged error names the fit URL (without credentials) and, for a configuration fault, the setting to change. |
| `2` | A refusal, an unknown or ambiguous collection, no collection name, or `TOPICS_ENABLED` off. |

In Docker the `make topics` target runs it inside the running `backend`
container so it reaches the `qdrant` and `vllm-router` aliases. A run here sends no frames
to the SPA, and it cannot drop the API's cached document rows (see
[topics.md](topics.md#limitations)).

## `search-index` — full-text search backfill

```bash
uv run search-index                       # prompts for the collection
make search-index COLLECTION=demo         # non-interactive, in Docker
```

Takes the **logical** collection name — the one the app shows. Collections are
owner-namespaced in Qdrant (`u<owner-hash>__<logical>`), so the physical name is
resolved from the ownership store; a physical name is also accepted as typed. A
name that matches nothing stops the run with a non-zero exit rather than a
guess.

Two users may own the same logical name — the physical names are namespaced per
owner, so those are *different collections*. That case is refused and lists each
physical name, because **each needs its own run**: migrating one would leave the
other user's collection unsearchable with nothing to indicate it.

The command exits non-zero on any failure and prints no "ready" line — the
backfill's scroll is fail-soft, so a missing collection would otherwise yield
`0 scanned, 0 written`, which reads exactly like an already-migrated one.

Source: `docint/cli/search_index.py`. Creates the `search_text` payload index
on a collection and backfills the field across its existing points, which is
what makes `POST /search` work there. It also creates, or replaces where one of the
wrong kind exists, the payload indexes the **Search in** field picker needs
on the collection and its `_images` companion: prefix/lowercase TEXT on the
name-ish keys (`reference_metadata.author`, `vanity`, `posting_author`,
`posting_vanity` and `network`) and KEYWORD on the identifier keys
(`author_id`, `posting_author_id`, the posting's own `uuid` and the
`posting_uuid` link every derived artifact carries), which are matched
exactly rather than by prefix. Run it **once
per collection ingested before full-text search shipped**. It is purely a backport: ingestion writes
`search_text` *and* creates the payload index, so collections ingested since need
no operator step at all.

Payload-only — no re-embedding, no inference, no model downloads — so it is
safe on an airgapped host and costs a scroll plus batched payload writes.
Re-running is cheap: points that already carry the field are skipped, and it
heals a collection left half-indexed by an interrupted earlier run. In Docker
the `make search-index` target runs this inside the running `backend`
container so it reaches the `qdrant` network alias.

Until it has run, `POST /search` returns `status: "not_indexed"` for that
collection rather than an empty hit list — an empty list must never be able to
mean "the migration never ran". While it is *running*, `/search` returns
`status: "partial"` with an `index_status.missing` count, because results drawn
from a half-migrated collection are incomplete. Transient Qdrant failures
during the run are retried, so one connection blip does not leave the
collection stuck in that state.

## `search-index-all` — backport every collection

```bash
make search-index-all        # every collection on this host
```

Source: `docint/cli/search_index.py`. Runs `search-index` across every
collection, for the one-time backport onto a host that predates full-text
search. Works on **physical** collection names, so two users owning the same
logical name are simply two entries — the ambiguity that stops the single-
collection command does not arise. Companion collections (`_images`,
`_entities`, `_dockv`) are excluded; nothing searches them.

One failing collection does not strand the rest: the run continues, names every
failure at the end, and exits non-zero so a partial migration cannot be mistaken
for a clean one. Idempotent — already-populated collections are scanned and
skipped cheaply, so re-running after a partial failure is safe.

## `retention-report` — what retention deletes, and when

```bash
make retention-report              # under the configured DOCUMENT_RETENTION_DAYS
make retention-report DAYS=180     # as if 180 days were switched on now
```

Source: `docint/cli/retention_report.py`. Prints every document, chat and
report with its deletion date, soonest first, with a summary of what is due
now and what falls due within the notice period (`RETENTION_NOTICE_DAYS`).
Run it before changing `DOCUMENT_RETENTION_DAYS` ([retention.md](retention.md)).

| Flag | Description |
|---|---|
| `--days N` | Evaluate this period (`1` to `3650`) instead of the configured one. A period other than the one the backend last started with is evaluated as if switched on now, grace period included — exactly what the next restart would do. It lists documents only: chats, reports and extracts follow the earliest of their sources. |

Without `--days` it shows what the running backend acts on: the configured
period, anchored on the moment the backend's startup recorded it. It also names
the collections whose documents have no owner — ingested with the `ingest`
CLI — which expire like any other while no one is notified. Documents Qdrant
holds that the index does not list yet — right after an upgrade or a restore,
before the backend's first sweep repairs the index — are dated as that repair
would date them, in memory.

It is not audited, so it names every item by reference only: the file hash,
the chat id or the report id, never a file name, a question or a title.
Read-only by design: it records no period and changes no date, so running it
can neither postpone a deletion nor start a grace period. Opening the sessions
store does apply any pending schema migration, as every docint process does.

## `query` — batch chat, summaries, exports

Source: `docint/cli/query.py`. The parser (`build_parser()` at
`query.py:57`) accepts:

| Flag | Description |
|---|---|
| `-c NAME`, `--collection NAME` | Use NAME as the collection instead of prompting. |
| `-q [PATH]`, `--query [PATH]` | Run queries from PATH, a text file with one question per line. When passed without PATH, the default `QUERIES_PATH` file is used. If no file exists, chat queries are skipped. |
| `-s`, `--summary` | Generate a collection summary via the same flow used by the `/summarize` endpoint. |
| `-e`, `--entities` | Export the top 50 entities and their mention counts as a text file. |
| `-h8`, `--hate-speech` | Export flagged hate-speech findings in the same format the frontend uses. |
| `-a`, `--all` | Run chat, summary, entities, and hate-speech exports in one command. |

### Query file format

`load_queries()` reads plain UTF-8 text, one question per line, split by
`docint/utils/question_list.py` — the rule the SPA's question lists use too
([api-reference.md](api-reference.md#post-sessionsquestion-runs)), so a file
asks the same questions either way: a byte-order mark is dropped, lines are
stripped, blank lines are skipped, and nothing else is interpreted (a line
opening with `#` is a question). JSON and JSONL files are read by
`query-eval` only.

Each question is answered on its own, without the ones before it, and written
to a file of its own; nothing is stored as a chat. A question list run from
the SPA answers the same way but stores its answers as a chat.

### Output

Results are written to `RESULTS_PATH` (default `~/docint/results`) via
the internal `_store_output()` / `_store_text_output()` /
`_store_csv_output()` helpers (`query.py:186`, `212`, `226`). Each chat
answer is a text file (`<timestamp>_<n>_result.txt`: the question, the
answer, its validation and its sources); summary/export results are text or
CSV as appropriate.

### Collection exports without an HTTP connection

`--entities` and `--hate-speech` write the same CSVs the backend's
[collection export endpoints](api-reference.md#collection-csv-exports) stream —
both sides share the schemas in `docint/utils/csv_stream.py`, so the streaming
endpoint and the CLI produce byte-identical CSVs for the same collection.

For batch jobs that take many minutes (or should not hold an HTTP connection
open), run the CLI inside the backend container. There is no `--output` flag:
results land in `RESULTS_PATH`, which compose pins to
`/var/lib/docint/pipeline/results` on the `pipeline-storage` volume, under a
per-run `{unix_timestamp}_{collection}` subdirectory. Copy them out with
`docker compose cp`:

```bash
docker compose --env-file .env -f docker/compose.yaml \
  exec backend query --collection my_collection --all
docker compose --env-file .env -f docker/compose.yaml cp \
  backend:/var/lib/docint/pipeline/results ./exports
```

### Example

```bash
uv run query \
  --collection demo \
  --query ~/docint/queries.jsonl \
  --all
```

## `query-eval` — retrieval evaluation

Source: `docint/cli/eval.py`. Runs each query spec through
`RAG.run_query()` across configured retrieval modes and compares the
retrieved sources to declared expectations.

Query specs can include:

- `expected_filenames: list[str]` — any returned source with a matching
  `filename` counts as a hit.
- `expected_file_hashes: list[str]` — matching `file_hash`.
- `expected_text_ids: list[str]` — matching `reference_metadata.text_id`.

Results are written to `RESULTS_PATH` via `_store_output()`.

### Example

```bash
uv run query-eval
# prompts for the collection, reads queries from QUERIES_PATH,
# compares retrieval results to expectations, writes JSON per run
```

The default query (if no file exists) falls back to the summarisation
prompt. The prompt files live per locale, at
`docint/utils/prompts/{en,de}/summarize.txt`.

## `verify` — docstore consistency

```bash
uv run verify --collection my_collection
uv run verify --collection my_collection --repair
```

Source: `docint/cli/verify.py`. Checks that a collection's Qdrant vector
store and SQLite KV docstore are in sync, reporting drift — KV-only
orphans, Qdrant-only orphans, and broken hierarchical parents. With
`--repair` it removes the KV-only orphans.

## `load-models` — embedding-tokenizer cache

```bash
uv run load-models
```

Source: `docint/utils/model_cfg.py:main`. Caches the tokenizer files of
`EMBED_TOKENIZER_REPO` (default `BAAI/bge-m3`, ~21 MB) so the pre-embed
re-chunker can count tokens exactly, offline. The download is restricted
to `TOKENIZER_PATTERNS` — the repo's model weights are never fetched,
because every model call docint makes (chat, embedding, rerank, NER,
CLIP, sparse) is an HTTP request to vllm-service, which holds its own
weights. A snapshot already in the cache is left alone, and an empty
`EMBED_TOKENIZER_REPO` (the `openai` provider, which tokenizes
server-side) makes the command a no-op.

**This is for `uv run` development hosts only.** The Docker image runs it
in the builder stage and ships the result at `/app/hf-hub`, so a
container downloads nothing at startup.

## Audit log

Every command that processes collection content records a data-protection
audit chain of its own ([audit.md](audit.md#command-line-tools)): `resolve`,
`extract`, `topics` (all four operations), `search-index`,
`search-index-all`, `ingest`, `query`, `query-eval` and `verify --repair`.
`verify` without `--repair`, `retention-report`, `load-models` and `docint`
record nothing of their own: they read counts, node ids and retention dates by
reference, or serve the API, which records its own.

| Variable | Meaning |
|---|---|
| `AUDIT_CLI_USER` | The operator, recorded as the actor (`via: "cli"`). The make targets pass `$SUDO_USER`, else `id -un`. |
| `AUDIT_CASE_REF`, `AUDIT_REASON` | The run's stated purpose. Set them per run (`make … CASE_REF=… REASON=…`), never in `.env`. |
| `AUDIT_OUTPUT` | `container` in the backend container (compose sets it): the chain goes to the container's own log under one lock. Unset on a `uv run` host: the process's stdout. |
| `AUDIT_REQUIRE_PURPOSE` | Actions that need a stated purpose; a run that needs one and has none exits with code `2`. Inside the backend container it is the compose default `query,disclose`, so `extract`, `topics status`, `query` and `query-eval` need `CASE_REF=`/`REASON=` (`AUDIT_CASE_REF`/`AUDIT_REASON`) there; `resolve`, `search-index[-all]`, `topics build`/`discover`/`align`, `ingest` and `verify --repair` do not. Empty on a `uv run` host unless set. |

The make targets for the audited commands run them inside the **running**
backend (`docker compose exec`), so `make up` first: a one-off container can
exit before the log collector has found it, and its audit lines would be
lost. `retention-report` keeps its one-off container.

```bash
make extract COLLECTION=mydocs CASE_REF=case-0001                  # disclose: needs a purpose
make topics COLLECTION=mydocs REASON="Review of the topic labels"   # status (query): needs one
make resolve COLLECTION=mydocs CASE_REF=case-0001 REASON="Merge duplicate entities"  # combine: optional
docker compose --env-file .env -f docker/compose.yaml \
  exec -e AUDIT_CLI_USER="$(id -un)" -e AUDIT_CASE_REF=case-0001 backend query --collection mydocs --all
```

Without one, a command that needs it stops before it opens the collection:
`Refused: 'extract' needs a stated purpose. Set AUDIT_CASE_REF or AUDIT_REASON.`
on stderr, exit code `2` — `CASE_REF=` and `REASON=` are what the make targets
pass as those two.

An audit write that fails ends the command with a non-zero exit code; the
work does not finish unrecorded.

## Exit codes and logging

- All commands initialise loguru through `init_logger()`
  (`docint/utils/logger_cfg.py`). There is **one sink, stderr**, at
  `LOG_LEVEL` (default `INFO`); the file sink was removed and `LOG_PATH`
  no longer exists. Under Docker, retention is the compose logging
  driver's job (`docker/compose.yaml`, `local` driver, 50 MB × 5).
- `ingest`, `resolve`, `query`, `query-eval`, `verify`, and `load-models`
  return non-zero exit codes on unhandled exceptions. Redirect stderr if
  you want a file to read afterwards.
- An audited command exits with code `2` when it needs a stated purpose and
  has none, or when `AUDIT_CASE_REF`/`AUDIT_REASON` holds control characters
  or more than 256 characters; one line on stderr says why
  ([Audit log](#audit-log)). A failed audit write exits non-zero.
- Audit lines never reach the stderr log. Inside the backend container
  (`AUDIT_OUTPUT=container`) they go to the container's log, apart from the
  command's own stdout (`verify --json`, `topics status`). On a `uv run` host
  they go to the process's stdout, beside that output.
