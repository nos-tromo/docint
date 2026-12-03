# Configuration reference

Every environment-backed setting in Docint lives in
`docint/utils/env_cfg.py` as a frozen `@dataclass` with a paired
`load_*_env()` factory. This page enumerates those dataclasses, the
environment variables they read, and the defaults baked into each factory.

## Conventions

- **Reading config** — application code imports the `load_*_env()` helper
  from `docint.utils.env_cfg` and uses the returned dataclass. Calls
  to `os.getenv()` outside of `env_cfg.py` are discouraged; see
  [development.md](development.md) for the policy.
- **Overrides** — any variable can be set in `.env` at the repository
  root (loaded by `load_dotenv()` at import time) or in the environment.
- **Booleans** — the factories accept `true`, `1`, `yes` (case-insensitive)
  as true; anything else is false.
- **Offline mode** — if `DOCINT_OFFLINE=1` (the default), Docint enables
  HF / Transformers offline mode so models are loaded from the local
  cache only. See `set_offline_env()` in `env_cfg.py:37`.

## Inference endpoint — `OpenAIConfig`

Loaded by `load_openai_env()` (`env_cfg.py:1977`). Controls the
OpenAI-compatible client used for chat, embeddings, and vision.

| Variable | Default | Description |
|---|---|---|
| `INFERENCE_PROVIDER` | `ollama` (compose: `vllm`) | One of `ollama`, `openai`, `vllm`. Invalid values raise `ValueError`. `docker/compose.yaml` sets `${INFERENCE_PROVIDER:-vllm}` on the backend, so under Docker the default is the federation's router; a run outside Docker keeps `ollama`. Under compose a value exported in the shell that runs `make up` / `make up-dev` beats `.env`, because the shell wins compose interpolation, so do not export it in a dev shell. |
| `OPENAI_API_BASE` | `http://localhost:11434/v1` (compose: `http://vllm-router:4000/v1`) | Base URL of the OpenAI-compatible endpoint. `docker/compose.yaml` sets `${OPENAI_API_BASE:-http://vllm-router:4000/v1}` on the backend, the router on `inference-net`; a run outside Docker keeps the localhost default. Under compose a value exported in the shell that runs `make up` / `make up-dev` beats `.env`, because the shell wins compose interpolation, so do not export it in a dev shell. |
| `OPENAI_API_KEY` | `sk-no-key-required` | Bearer token. Required for the `openai` provider. |
| `OPENAI_CTX_WINDOW` | `4096` (8192 min when provider is `vllm`) | Context window for the text model. Falls back to `CHAT_MAX_MODEL_LEN` when `vllm`. |
| `OPENAI_DIMENSIONS` | *unset* | Optional override for embedding dimension. |
| `OPENAI_MAX_RETRIES` | `2` | Retry count for OpenAI HTTP calls. Agent turns ignore it: each of their model calls, and the probe that confirms a refusal of tools, makes one attempt. |
| `OPENAI_NUM_OUTPUT` | `256` | Max tokens reserved for the model response by the LlamaIndex prompt helper. |
| `OPENAI_REUSE_CLIENT` | `false` | Reuse the OpenAI client across calls. |
| `OPENAI_SEED` | `42` | Sampling seed. |
| `OPENAI_TEMPERATURE` | `0.0` | Sampling temperature. |
| `OPENAI_TOP_P` | `0.1` | Nucleus sampling. |
| `OPENAI_TIMEOUT` | `300.0` | Request timeout in seconds. |
| `OPENAI_ENABLE_THINKING` | `false` | Default for reasoning/"thinking" mode on post-retrieval answer synthesis, and on every round of an agent turn. The chat UI's reasoning toggle overrides it per turn (`reasoning` on `/query`, `/stream_query`, `/agent/chat*`); the default only governs API clients that omit the field. On `INFERENCE_PROVIDER=vllm` the switch is sent as `chat_template_kwargs.enable_thinking`, explicitly in both states. |
| `OPENAI_THINKING_EFFORT` | `medium` | One of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`. |

## Embedding — `EmbeddingConfig`

Loaded by `load_embedding_env()` in `env_cfg.py`. Bounds the text
payload sent to the embedding endpoint so oversize chunks are
re-chunked by `docint/utils/embed_chunking.py` before the API call
instead of being silently truncated.

### Token counting strategy

When `EMBED_TOKENIZER_REPO` is non-empty and the tokenizer snapshot exists in the HF cache (baked into the image at build time; `uv run load-models` on a development host), the pre-embed re-chunker uses the embedding model's authoritative tokenizer to count tokens. This is accurate across languages and domains (e.g. CJK, German compounds, transcripts with timestamps).

When the snapshot is missing or `EMBED_TOKENIZER_REPO` is empty (e.g. OpenAI provider), the re-chunker falls back to the `EMBED_CHAR_TOKEN_RATIO` heuristic and emits a WARNING at RAG init. The char-ratio approach is inherently biased toward English and significantly under-counts token budgets for multilingual or token-dense content.

| Variable | Default | Description |
|---|---|---|
| `EMBED_CTX_TOKENS` | `2048` (ollama) / `8191` (openai + `text-embedding-3-*`) / `CHAT_MAX_MODEL_LEN` (vllm) / `8192` (fallback) | Embedding context window in tokens. Must match the window the embedding endpoint actually serves, which can be smaller than the model's own; to use more of it, raise both together — see `docs/deployment.md` § Context window. Must be between `256` and `32768`. |
| `EMBED_CHAR_TOKEN_RATIO` | `3.5` | Characters-per-token estimator for mixed-language content (fallback when tokenizer is unavailable). Under-counts tokens intentionally to stay under budget. |
| `EMBED_CTX_SAFETY_MARGIN` | `0.95` | Fraction of `EMBED_CTX_TOKENS` left for the payload after reserving BOS/EOS and estimator slack. Must lie in `(0, 1]`. |
| `EMBED_TIMEOUT_SECONDS` | `1800` (ollama) / `600` (vllm) / `60` (openai) | HTTP request timeout in seconds for the embedding endpoint. Must be positive. Init-time warning logged if `timeout × (1 + max_retries) > 3600` (potential multi-hour stall). |
| `EMBED_BATCH_SIZE` | `16` (ollama) / `64` (vllm) / `100` (openai) | Maximum number of texts sent per embedding API batch. Must be between `1` and `1024`. |
| `EMBED_MAX_RETRIES` | `1` (ollama / vllm) / `2` (openai) | Maximum retries for transient HTTP failures on embedding requests. Must be between `0` and `10`. |

> **Not the same as `OPENAI_CTX_WINDOW`.** `OPENAI_CTX_WINDOW` controls
> the chat LLM only. It does **not** affect the embedding pipeline.
> Use `EMBED_CTX_TOKENS` for that. The two limits are disjoint because
> embedding models and chat models almost never share a context
> window, even when served from the same provider.

## Models — `ModelConfig`

Loaded by `load_model_env()` (`env_cfg.py:1290`). Resolves model
identifiers, with provider-specific fallbacks.

| Variable | Default (by provider) | Description |
|---|---|---|
| `EMBED_MODEL` | `bge-m3` (ollama) / `BAAI/bge-m3` (vllm) / `text-embedding-3-small` (openai) | Dense text embedding model. |
| `EMBED_TOKENIZER_REPO` | `BAAI/bge-m3` (ollama / vllm) / `""` (openai) | Hugging Face repository ID of the tokenizer used for offline token counting at ingestion time. Empty string for providers (e.g. `openai`) where the embedding endpoint handles tokenization. The image bakes the snapshot at build time (same-named build arg); on a `uv run` host, populate it with `uv run load-models`. |
| `SPARSE_MODEL` | `BAAI/bge-m3` | Sparse retrieval model. Same value on every provider — sparse encoding is always a remote call (`RemoteSparseEncoder`), so there is no per-provider default to pick. |
| `TEXT_MODEL` | `gpt-oss:20b` (ollama) / `Qwen/Qwen3.8-27B-FP8` (vllm) / `gpt-4o` (openai) | Chat / generation model. |
| `VISION_MODEL` | `qwen3.5:9b` (ollama) / `Qwen/Qwen3.8-27B-FP8` (vllm) / `gpt-4o` (openai) | General vision model — captions and tags images, and reads them when no `OCR_MODEL` is set. |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder reranker. |
| `TRANSLATE_MODEL` | inherits `TEXT_MODEL` | Model used for on-demand, display-time snippet translation (`POST /translate`). Reuses the shared chat endpoint — there is no separate translation runtime and no `TRANSLATE_API_BASE`. |

## Document OCR — `OcrClientConfig`

Loaded by `load_ocr_client_env()`. One endpoint answers every "read this
image" in docint: scanned PDF pages, table regions, and image files alike
(`docint/core/ocr/`). Unset, the general vision endpoint is used and image
OCR stays off, which is exactly the behaviour docint had before this
existed.

| Variable | Default | Description |
|---|---|---|
| `OCR_MODEL` | `""` (unset) | Model id of the document OCR model. Setting it also turns image OCR on by default. A **layout** model (`dots-studio/dots.mocr`, `rednote-hilab/dots.ocr`) returns bounding boxes, categories and tables as HTML; anything else is asked for plain text. |
| `OCR_API_BASE` | `OPENAI_API_BASE` | Endpoint serving that model — e.g. the vllm-service `ocr` backend via the router. |
| `OCR_API_KEY` | `OPENAI_API_KEY` | API key for that endpoint. |
| `OCR_TIMEOUT` | `60` | Seconds one read of an image may take: an image file, a figure lifted out of a PDF, a keyframe. Scanned PDF pages and table regions take `PIPELINE_OCR_TIMEOUT` instead (see [Pipeline](#pipeline--pipelineconfig)), which inherits `OPENAI_TIMEOUT`, since a page takes a minute or two, not seconds. |

`OCR_MODEL` is the seam a dedicated document-parsing model plugs into
without a code change. It replaces the `TABLE_VLM_*` knobs, which were a
stand-in for exactly this: table structure is now recovered by the same
engine, against the same endpoint, under the same budget.

## Host endpoints — `HostConfig`

Loaded by `load_host_env()` (`env_cfg.py:515`).

| Variable | Default | Description |
|---|---|---|
| `BACKEND_HOST` | `http://localhost:8000` | Internal backend URL used by the frontend container. |
| `BACKEND_PUBLIC_HOST` | `http://localhost:8000` | External URL used for document preview links. It does **not** inherit `BACKEND_HOST`: `env_cfg.py:516` falls back to the same literal default as `BACKEND_HOST` does, not to whatever `BACKEND_HOST` was set to. Setting only `BACKEND_HOST` in production therefore leaves preview links pointing at localhost. Set both. |
| `QDRANT_HOST` | `http://localhost:6333` | Qdrant REST URL. |
| `QDRANT_API_KEY` | *(unset)* | Sent as the `api-key` header on every Qdrant request. Required with data-plane, which runs Qdrant with authentication: set it to the same value as data-plane's `QDRANT_API_KEY`. Unset sends no header, which only a Qdrant without authentication accepts. `qdrant-client` warns on first use that the key travels over plain HTTP — expected on `data-net`, which never leaves the Docker bridge. |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS origins (the Vite dev server). |

## Vector quantization — `QdrantQuantizationConfig`

Loaded by `load_quantization_env()` (`env_cfg.py`). Controls Qdrant [TurboQuant](https://qdrant.tech/articles/turboquant-quantization/) quantization for every dense vector docint stores (the main collection, the `_images` CLIP companion, and the `_entities` companion; sparse vectors are unaffected). New collections are created quantized by default, and at backend startup a best-effort, **add-only** reconcile upgrades pre-existing collections via `update_collection` (Qdrant re-indexes in the background). Setting `QDRANT_QUANTIZATION=none` stops quantizing new collections and disables the reconcile, but never strips quantization from existing collections — Qdrant retains the original vectors either way, so this is an overlay, not a migration.

Requires Qdrant server ≥ 1.18 (the data-plane stack ships v1.18.3).

| Variable | Default | Description |
|---|---|---|
| `QDRANT_QUANTIZATION` | `turbo` | `turbo` enables TurboQuant; `none` disables quantization for new collections and the startup reconcile. Unknown values fall back to `turbo` with a warning. |
| `QDRANT_TURBOQUANT_BITS` | `bits4` | TurboQuant bit width: `bits4` (8× compression, ~scalar-quantization recall), `bits2` (16×), `bits1_5` (~21×), or `bits1` (32×). Unknown values fall back to `bits4` with a warning. |
| `QDRANT_QUANTIZATION_ALWAYS_RAM` | *unset* | Force quantized vectors to stay in RAM (`true`/`false`). Unset leaves the decision to Qdrant. |

## Identity and authentication — `PrincipalConfig`

Loaded by `load_principal_env()` (`env_cfg.py:681`). Configures request-principal resolution via trusted headers from the gateway or dev fallbacks.

| Variable | Default | Description |
|---|---|---|
| `DOCINT_AUTH_HEADER` | `X-Auth-User` | Trusted header carrying the authenticated principal's username. Set by the gateway (`edge-plane`); in dev, falls back to `DOCINT_DEFAULT_IDENTITY`. |
| `DOCINT_DEFAULT_IDENTITY` | *unset* | Dev-only fallback identity when the trusted header is absent — honoured **only while `DOCINT_EDGE_SECRET` is unset**. With the secret set it is ignored (one startup warning), so a request without the gateway's identity gets 401 either way. Production must leave this unset so requests without `X-Auth-User` are rejected (401). Also backfills the owner for pre-existing collection and session rows (legacy migration), whether or not the secret is set. A request answered by it is recorded in the audit log with `via: "system"` ([audit.md](audit.md#how-an-event-is-shaped)). |
| `DOCINT_EDGE_SECRET` | *unset* | Shared secret the gateway sends in `X-Edge-Secret` on every request it proxies — the same value as edge-plane's own `DOCINT_EDGE_SECRET`, generated with `make secret` there. Set, the identity headers (`DOCINT_AUTH_HEADER`, `DOCINT_GROUPS_HEADER` and the decorative `X-Auth-Name`) are believed only from a request carrying it; any other request resolves as if it sent none of them, so it can claim neither a user nor the admin group. Unset or blank: believed from any caller that can reach the backend, as before, with one startup warning when `DOCINT_DEFAULT_IDENTITY` is unset too. Must be at least 32 characters, or the backend refuses to start. |
| `DOCINT_GROUPS_HEADER` | `X-Auth-Groups` | Trusted header carrying the principal's group memberships (comma-separated). Set by the gateway; in dev, falls back to `DOCINT_DEFAULT_GROUPS` (only while `DOCINT_EDGE_SECRET` is unset). |
| `DOCINT_ADMIN_GROUP` | `admins` | Group name that grants admin-level access. Members of this group (from `X-Auth-Groups`) can access collections, chat sessions, and reports owned by other principals via the `owner` query parameter, recorded in the audit log as acting on that owner's behalf. A non-admin's `owner` naming someone else is refused (403) on every audited route and recorded as `denied` ([audit.md](audit.md#how-an-event-is-shaped)); elsewhere it is ignored, and cross-owner names remain 404. |
| `DOCINT_DEFAULT_GROUPS` | *unset* | Dev-only fallback group memberships (comma-separated) when the trusted header is absent. E.g. `DOCINT_DEFAULT_GROUPS=admins,devs` makes the dev principal an admin and member of devs. Like `DOCINT_DEFAULT_IDENTITY`, ignored while `DOCINT_EDGE_SECRET` is set — a gateway request without `X-Auth-Groups` then has no groups, so a dev admin default left in `.env` can never make a gateway user an admin. |

**The edge secret.** The backend sits on the shared `inference-net` and
`data-net`, so without `DOCINT_EDGE_SECRET` any container there can send
`X-Auth-User`/`X-Auth-Groups` itself and act as any user, an admin included.
With it set, a request whose `X-Edge-Secret` is missing or wrong (compared in
constant time) gets exactly what a request without identity headers gets, and
with the secret set that is a 401: the dev fallbacks `DOCINT_DEFAULT_IDENTITY`
and `DOCINT_DEFAULT_GROUPS` are ignored, and startup warns once when either is
set beside the secret. When such a request did carry identity headers, a
warning names its method and path (no query string) and whether the secret was
missing or did not match — never a header value. The frontend's nginx forwards
request headers unchanged, the SSE locations included, so only the gateway and
the backend hold the secret. A caller that reaches the backend directly, such
as a script, must send `X-Edge-Secret` as well or it is anonymous.

Roll it out gateway first: set the secret in edge-plane's `.env` and restart
the gateway, then set the same value here and restart the backend. docint
enforces it the moment it is set, so the reverse order makes every request
anonymous (401 in production) until the gateway catches up.

## Data-protection audit log — `AuditConfig`, `AuditCliConfig`

Loaded by `load_audit_env()` (`env_cfg.py:774`) and, for the command-line
tools, `load_audit_cli_env()` (`env_cfg.py:807`). What the audit log records,
and how, is [audit.md](audit.md).

| Variable | Dataclass | Default | Description |
|---|---|---|---|
| `AUDIT_OUTPUT` | `AuditConfig` | *unset* | Where audit lines go: `stdout` (or unset) for the process's own stdout, `container` for the container's main stdout under one container-wide lock, so a command run with `docker compose exec` writes into the backend's own log. `docker/compose.yaml` sets `container` on the backend. Any other value stops startup. |
| `AUDIT_REQUIRE_PURPOSE` | `AuditConfig` | *empty* | Comma-separated audit actions that need a stated purpose (`X-Audit-Purpose` on a request, `AUDIT_CASE_REF`/`AUDIT_REASON` on a command): any of `collect`, `modify`, `query`, `disclose`, `combine`, `delete`, `admin`, `ai_call`, `auth`. A request without one is answered 428, a command exits with code 2; both are recorded as `denied`. Parsed once at startup; an unknown name stops startup. Empty in the code; `docker/compose.yaml` sets `${AUDIT_REQUIRE_PURPOSE-query,disclose}` on the backend, so a deployment requires a purpose for every query and disclosure unless `.env` sets the variable — `AUDIT_REQUIRE_PURPOSE=` (empty) requires none. The SPA states the purpose in its header bar and reads the actions in force from `GET /config` (`require_purpose`). |
| `AUDIT_CLI_USER` | `AuditCliConfig` | *unset* | The operator's host account, recorded as a command's actor (`via: "cli"`). The make targets pass `$SUDO_USER`, else `id -un`. |
| `AUDIT_CASE_REF` | `AuditCliConfig` | *unset* | A command run's case reference. Per run (`make … CASE_REF=…`) — never in `.env`, where it would be stated for every run. A blank value states nothing; a value with control characters or over 256 characters ends the run with exit code 2. |
| `AUDIT_REASON` | `AuditCliConfig` | *unset* | A command run's reason. Per run (`make … REASON=…`), under the same rules as `AUDIT_CASE_REF`. |

## Retrieval — `RetrievalConfig`

Loaded by `load_retrieval_env()` (`env_cfg.py:2538`).

| Variable | Default | Description |
|---|---|---|
| `RETRIEVE_TOP_K` | `20` | Top-K documents for dense retrieval. |
| `RETRIEVAL_SPARSE_TOP_K` | `20` | Top-K for sparse retrieval. |
| `RETRIEVAL_HYBRID_TOP_K` | `20` | Final top-K after dense/sparse fusion. |
| `RETRIEVAL_HYBRID_ALPHA` | `0.5` | Dense-vs-sparse fusion weight `[0.0, 1.0]`. |
| `RETRIEVAL_VECTOR_QUERY_MODE` | `auto` | One of `auto`, `default`, `sparse`, `hybrid`, `mmr`. |
| `CHAT_RESPONSE_MODE` | `auto` | Response-synthesiser mode: `auto`, `compact`, `refine`. |
| `PARENT_CONTEXT_RETRIEVAL_ENABLED` | `true` | Expand fine chunks to their hierarchical parent context when available. |
| `PARENT_CONTEXT_SAFETY_MARGIN` | `0.95` | Fraction of `OPENAI_CTX_WINDOW` the parent-context packer may consume before windowing. Clamped to `(0, 1]`; values outside that range fall back to `0.95` with a warning. |
| `SOCIAL_SOURCE_DIVERSITY_LIMIT` | `2` | Cap on retrieved chunks per author/hour bucket on social/table collections, enforced by `SocialSourceDiversityPostprocessor` on the chat/query path. Clamped to a minimum of `1`. |

### Parent-context windowing

`PARENT_CONTEXT_RETRIEVAL_ENABLED=true` expands every reranked fine
sub-node hit to its coarse parent (kept intact in the docstore by the
pre-embed re-splitter in `docint/utils/embed_chunking.py`). To keep
arbitrarily large parents from overflowing the chat context, the
postprocessor packs hits greedily against a budget derived from
`OPENAI_CTX_WINDOW × PARENT_CONTEXT_SAFETY_MARGIN` minus the rendered
prompt template and `OPENAI_NUM_OUTPUT`. Parents that fit are emitted
verbatim; parents that do not fit are emitted as a **windowed slice**
centred on the matched sub-node, tagged with
`parent_context_windowed=True`, `parent_full_chars=<N>`, and
`window_chars=<M>` in metadata. The parent's `node_id` is preserved so
citations still resolve to the original source. `grep
parent_context_windowed` in the logs surfaces when windowing fires and
at what ratio.

If windowing fires frequently and you want the full parent back,
raise the context window the chat endpoint serves, in the endpoint's
own configuration, and set `OPENAI_CTX_WINDOW` to the same value; the
packer scales up automatically.

#### What metadata reaches the chat LLM

The postprocessor adds every non-whitelisted metadata key to each
emitted node's `excluded_llm_metadata_keys`, so the chat prompt only
carries a tight set of locator fields: `filename`, `origin`, `page` /
`page_number`, `start_ts` / `end_ts` / `speaker` / `sentence_index`,
`table` (containing `row_index`), `reference_metadata`,
`docint_doc_kind`, and for a video frame `keyframe` (its number in
the clip and when it appears, such as `#3 @ 01:12`). Everything else (`entities`, `relations`,
`llm_description`, `file_hash`, per-column row dumps, internal
hierarchical / ingest markers) stays in `node.metadata` on the
docstore-side parent but is hidden from the LLM prompt.

Whitelisted values are additionally clamped to
1024 characters and stripped of `\n` / `\r` / `\t` runs before
emission. This bounds a single bulky field (e.g. a social-table
`reference_mapping` column that happens to carry long prose) and
neutralises ingested-content prompt-injection attempts that use
newline-heavy formatting to forge chat-role markers inside
`{metadata_str}\n\n{content}`. The clamped copy is visible in
`response.source_nodes`; the full original value remains on the
docstore parent for graph-building and entity analysis consumers that
read it directly.

The `origin` sub-dict is additionally filtered to `filename`,
`mimetype`, `filetype`, and `page_number` only — deployment-internal
keys (absolute `file_path`, tenant IDs) that a future reader might
add cannot silently leak into the LLM prompt or upstream
provider-retained logs.

**Trust boundary**: ingested document content (the `node.text` itself,
plus whitelisted metadata values that copy through from source rows)
is treated as untrusted input to the chat LLM. Prompt-injection
payloads embedded in ingested CSVs / transcripts will reach the
model. The clamp + control-char scrub closes a narrow set of forged-
formatting vectors but is not a substitute for reviewing ingest
sources you do not control.

## Dense embedding client — `EmbedClientConfig`

Loaded by `load_embed_client_env()` (`env_cfg.py:1911`). Dense embeddings
go through an OpenAI-compatible endpoint on every provider; these knobs
only need to change on a CPU dev host that wants dense embeddings routed
to a dedicated container instead of the default OpenAI-style base.

| Variable | Default | Description |
|---|---|---|
| `EMBED_API_BASE` | inherits `OPENAI_API_BASE` | Base URL of the dense-embedding endpoint. Consumed by the OpenAI SDK, which appends `/embeddings` to it, so the value **must include `/v1`** (e.g. `http://embed-only:8000/v1`) — unlike `SPARSE_API_BASE`, which takes the bare host even when both point at the same container. Omitting it 404s every embedding call: an ingest fails on its pre-flight probe before staging any file, and a chat turn ends with the `embedding_unavailable` SSE code, both logging an `EmbeddingEndpointError` that names the resolved URL and this knob. For the `embed-only` deployment shape (CPU container, pairs with `gliner-only` / `rerank-only` / `clip-only` for non-CUDA dev; serves dense embedding, sparse weights, and tokenization from one bge-m3 instance), set `EMBED_API_BASE=http://embed-only:8000/v1`. |
| `EMBED_API_KEY` | inherits `OPENAI_API_KEY` | Bearer token for the dense-embedding endpoint. `embed-only` requires no auth (trust `inference-net`); the full router requires the master key. |

`EmbedClientConfig` has no timeout field of its own — the dense-embedding
request timeout is `EMBED_TIMEOUT_SECONDS`, documented under
[Embedding — `EmbeddingConfig`](#embedding--embeddingconfig) above.

## Sparse encoder & hybrid retrieval — `SparseClientConfig`

Loaded by `load_sparse_client_env()` (`env_cfg.py:1856`) and
`resolve_enable_hybrid()` (`env_cfg.py:1354`). Sparse embedding is a
remote HTTP call on every provider — `RemoteSparseEncoder` POSTs to
`{SPARSE_API_BASE}/pooling` (`task: token_classify`) and
`{SPARSE_API_BASE}/tokenize`. Its wire format is frozen: production
collections depend on the exact vectors it produces, so its request/
response shape must not change.

| Variable | Default | Description |
|---|---|---|
| `SPARSE_API_BASE` | inherits `OPENAI_API_BASE` | Base URL of the sparse-encoding endpoint. The full vllm-service router exposes `/pooling` and `/tokenize` as LiteLLM pass-throughs against the same base. For the `embed-only` deployment shape (CPU container, pairs with `gliner-only` / `rerank-only` / `clip-only` for non-CUDA dev), set `SPARSE_API_BASE=http://embed-only:8000`. |
| `SPARSE_API_KEY` | inherits `OPENAI_API_KEY` | Bearer token for the sparse endpoint. `embed-only` requires no auth (trust `inference-net`); the full router requires the master key. |
| `SPARSE_TIMEOUT` | inherits `OPENAI_TIMEOUT` | Per-request HTTP timeout in seconds for the sparse endpoint. |
| `ENABLE_HYBRID` | *unset* (see below) | Explicit override for hybrid (dense + sparse) retrieval; `true`/`1`/`yes`/`on` (case-insensitive) enables it, anything else set disables it. When unset, defaults to **true** if `INFERENCE_PROVIDER=vllm` (the router's `/pooling` and `/tokenize` pass-throughs are always present) **or** `SPARSE_API_BASE` is explicitly set (the `embed-only` shape); **false** otherwise — `SPARSE_API_BASE` alone can't signal availability since it silently inherits `OPENAI_API_BASE` and is therefore never actually empty. |

An ingest job calls `RAG.probe_sparse_endpoint()` before its first batch
when hybrid is enabled, and fails the job cleanly if the sparse endpoint
is unreachable — deliberately **not** fail-soft like the reranker,
because a transport failure partway through an ingest would otherwise
write dense-only points into a hybrid collection and corrupt it.

## Rerank client — `RerankClientConfig`

Loaded by `load_rerank_client_env()`. Reranking is always a remote call:
`VLLMRerankPostprocessor` POSTs to `{RERANK_API_BASE}/rerank` in the Jina shape
on every provider. Transport failure degrades to the retrieval order (with the
image lane running, text and image hits fused by rank) rather than failing the
query — there is no local fallback model.

| Variable | Default | Description |
|---|---|---|
| `RERANK_API_BASE` | inherits `OPENAI_API_BASE` | Base URL of the rerank endpoint. The full vllm-service router exposes `/v1/rerank`; for the `rerank-only` deployment shape set `http://rerank-only:8000`. |
| `RERANK_API_KEY` | inherits `OPENAI_API_KEY` | Bearer token. `rerank-only` has no auth; the full router requires the master key. |
| `RERANK_TIMEOUT` | inherits `OPENAI_TIMEOUT` | Per-request HTTP timeout in seconds. |

## CLIP client — `CLIPClientConfig`

Loaded by `load_clip_client_env()`. CLIP image+text embedding is a remote
service hosted by vllm-service; docint POSTs to `{CLIP_API_BASE}/clip/embed_*`
and probes `{CLIP_API_BASE}/clip/dimension` at construction to size the
`_images` collection without spending an embed call. Like the NER client and
unlike the others, these do **not** inherit the OpenAI settings.

The CLIP model identity is set on the vllm-service container (`CLIP_MODEL`
there); docint does not read `IMAGE_EMBED_MODEL` any more.

| Variable | Default | Description |
|---|---|---|
| `CLIP_API_BASE` | `http://vllm-router:4000` | Base URL of the CLIP service. For the `clip-only` deployment shape set `http://clip-only:8000`. |
| `CLIP_API_KEY` | *unset* | Sent as `Authorization: Bearer …` when set. Required by the router, absent on `clip-only`. |
| `CLIP_TIMEOUT` | `30.0` | Per-request HTTP timeout in seconds. |

## Entity resolution — `ResolutionConfig`

Loaded by `load_resolution_env()`. Entity resolution is the only mechanism that
merges *semantically* similar entities (`USA` / `United States`); the
`orthographic` merge mode in `core/ner.py` only collapses spelling variants.
The pipeline is normalize → exact alias → type-blocked vector match → LLM
tie-break → mint, persisted one point per canonical entity in the hidden
`{collection}_entities` companion.

Out-of-range values here **raise** at startup rather than warning.

| Variable | Default | Description |
|---|---|---|
| `RES_AUTO_RESOLVE` | `true` | Run resolution as a stage inside the ingest job. When off, resolve on demand via the `resolve` CLI or `POST /collections/entities/resolve`. |
| `RES_BATCH_SIZE` | inherits `INGESTION_BATCH_SIZE` (`50`) | Embed/resolve batch cadence; bounds memory on large collections. Must be ≥ 1. |
| `RES_CASE_NORMALIZE` | `true` | Case-fold surface forms before matching. |
| `RES_EMBED_THRESHOLD` | `0.86` | Cosine floor, in `[0, 1]`, above which a vector match is accepted as the same entity. |
| `RES_LLM_TIEBREAK` | `true` | Ask the chat model to adjudicate near-threshold pairs. Conservative by design: it merges only on an explicit yes. |
| `RES_VECTOR_K` | `5` | Candidates fetched from the entity index per surface form, in `[1, 100]`. |

## Nextext media processing — `NextextConfig`

Loaded by `load_nextext_env()`. docint ships no media runtime: audio and video
are forwarded to a remote [Nextext](https://github.com/nos-tromo/nextext)
service, which returns a transcript plus keyframes. Outside Docker, leaving
`NEXTEXT_API_BASE` unset disables the path — video/audio is skipped fail-soft
and images are unaffected; under Docker the compose default always sets it.

| Variable | Default | Description |
|---|---|---|
| `NEXTEXT_API_BASE` | *empty* (disabled) (compose: `http://nextext-backend:8000/api/v1`) | Base URL of the Nextext API. **Must include Nextext's `/api/v1` prefix** (e.g. `http://nextext-backend:8000/api/v1`): docint calls `{base}/jobs`, so omitting it 404s every request. `docker/compose.yaml` sets `${NEXTEXT_API_BASE:-http://nextext-backend:8000/api/v1}`, where an empty value counts as unset too, so under Docker the path cannot be switched off; outside Docker the empty default disables it. |
| `NEXTEXT_API_KEY` | *unset* | docint's service token for Nextext, sent as `Authorization: Bearer …`. Set it to the token Nextext's `NEXTEXT_SERVICE_TOKENS` lists for docint; Nextext then identifies docint as the service principal `service:<entry name>` (`service:docint` for `docint=<token>`), a namespace no user identity can take, and ignores the identity header below. docint's principal there therefore changes from `docint` to `service:docint` once the token matches, and Nextext jobs started under one are invisible to the other, so make the switch while docint has no Nextext job in flight. Generate the token with `make secret` in edge-plane: Nextext refuses to start on a token under 32 characters, a duplicate, or one equal to its `NEXTEXT_EDGE_SECRET`. docint calls Nextext's backend directly, not through the gateway, so once Nextext sets its edge secret this token is the only identity it accepts from docint: set it first, or every call is anonymous there (401 unless Nextext has a default identity). |
| `NEXTEXT_AUTH_HEADER` | `X-Auth-User` | Trusted identity header docint sends. Must match Nextext's own `NEXTEXT_AUTH_HEADER`. Nextext reads it only from a caller without a valid service token, and only while its `NEXTEXT_EDGE_SECRET` is unset. |
| `NEXTEXT_IDENTITY` | `docint` | Identity sent under that header. Set it empty to send no header and fall back to Nextext's server-side default identity. Never a `service:` value: Nextext reserves that prefix for token callers and ignores such a header, so it cannot stand in for the token. |
| `NEXTEXT_MAX_CONCURRENCY` | `4` | Clips submitted to Nextext in parallel per ingest (cache misses only). |
| `NEXTEXT_POLL_INTERVAL` | `2.0` | Seconds between job-status polls. |
| `NEXTEXT_POLL_MAX_SECONDS` | `1800.0` | Wall-clock budget per job before the status becomes `timeout`. |
| `NEXTEXT_TIMEOUT` | `30.0` | Per-request HTTP timeout in seconds. |

Keyframe sampling is configured **here**, on the docint side, and forwarded as
per-job options — Nextext has no server-side keyframe knob, and its schema
defaults apply only to callers that omit these fields.

| Variable | Default | Description |
|---|---|---|
| `KEYFRAMES_MAX` | `20` | Hard ceiling on frames per clip. Nextext rejects more than 200. |
| `KEYFRAMES_PER_MINUTE` | `4` | Target frames sampled per minute of video. Sampling itself is requested per job (docint sends `keyframes: true` and `visual_context: false`, declining Nextext's own captions — which needs Nextext ≥ v1.9.0); `0` here — or in `KEYFRAMES_MAX` — turns it off. |
| `KEYFRAME_DEDUP_COSINE` | `0.95` | Client-side near-duplicate pruning before storage, in `[0, 1]`. A frame whose cosine similarity to an already-kept frame reaches this is dropped. |

## workbench — `WorkbenchClientConfig`

Loaded by `load_workbench_env()`. The chat agent's `run_python` tool runs Python
on a turn's passages in [workbench](https://github.com/nos-tromo/workbench)'s
sandbox ([Python on the evidence](retrieval-and-agents.md#python-on-the-evidence)).
Without the key the tool is never offered and docint works as before.

| Variable | Default | Description |
|---|---|---|
| `WORKBENCH_API_KEY` | *unset* (tool off) | The key shared with workbench, the same value as `DOCINT_WORKBENCH_KEY` in its `.env`: sent as `Authorization: Bearer …` and the HMAC key of the pseudonyms docint sends. At least 32 characters, or docint does not start. Read at startup. |
| `WORKBENCH_API_BASE` | *empty* (compose: `http://workbench-api:8000`) | workbench's api on `workbench-net`. Empty switches the tool off. |
| `WORKBENCH_TIMEOUT` | `75` | Seconds one call may take, at most; positive and finite. A turn's own time left shortens it. |
| `WORKBENCH_NET` | `workbench-net` | Compose only: the name of the external network the backend joins to reach workbench. |

## Metrics — `MetricsConfig`

Loaded by `load_metrics_env()`.

| Variable | Default | Description |
|---|---|---|
| `METRICS_ENABLED` | `true` | Expose `GET /metrics` (Prometheus request counters and histograms) for the obs-plane scrape target. Aggregate only — no document or user data. Unauthenticated, like `/version` and `/config`. |

## Serve bind — `ServeConfig`

Loaded by `load_serve_config()`. Used by the `serve` entry point; the Docker
image sets its own bind in the container CMD.

| Variable | Default | Description |
|---|---|---|
| `DOCINT_HOST` | `0.0.0.0` | Interface uvicorn binds. |
| `DOCINT_PORT` | `8000` | Port uvicorn binds. |

## Pipeline — `PipelineConfig`

Loaded by `load_pipeline_config()` (`env_cfg.py:2231`). Controls the
page-level PDF pipeline in `docint/core/readers/documents/`.

| Variable | Default | Description |
|---|---|---|
| `PIPELINE_VERSION` | `3.4.0` | Semver marker written into pipeline artifacts. |
| `PIPELINE_TEXT_COVERAGE_THRESHOLD` | `0.01` | Chars-per-area threshold used to classify a page as scanned. |
| `PIPELINE_MAX_RETRIES` | `2` | Retry budget per page stage. |
| `PIPELINE_FORCE_REPROCESS` | `false` | Ignore cached artifacts. |
| `PIPELINE_OCR_ENABLED` | `true` | Read pages that have no text layer of their own through the OCR engine. |
| `PIPELINE_OCR_TIMEOUT` | inherits `OPENAI_TIMEOUT` | Per-request timeout for an OCR call. Set it only to give OCR a *tighter* budget than the rest of the app — an OCR model takes a minute or two per page where a chat model takes seconds, so a fixed low value cuts every page off mid-flight and surfaces as `Request timed out`. |
| `PIPELINE_OCR_MAX_RETRIES` | `1` | SDK retries per call. |
| `PIPELINE_OCR_MAX_IMAGE_DIM` | `1024` | Longest side of an image sent to a model that reads text only. |
| `PIPELINE_OCR_MAX_PIXELS` | `2007040` | Pixel budget of a page rendered for a *layout* model. Must not **exceed** the server's own cap (vllm-service `OCR_MM_PROCESSOR_KWARGS`, same default) — a model that resizes the render itself reports boxes against an image the caller never saw. Below the cap is safe: it is just a smaller page. |
| `PIPELINE_OCR_MAX_TOKENS` | `4096` | Max tokens the model may generate per call. Raise it for a layout model: a full page of JSON is far longer than a page of text. |
| `PIPELINE_TABLE_OCR` | `true` | Re-read tables whose structure the geometric pass could not recover. |
| `PIPELINE_TABLE_OCR_MAX_IMAGE_DIM` | `1536` | Longest side of a rendered table region — larger than a page's, since a table's digits must stay legible. |
| `PIPELINE_ARTIFACTS_DIR` | `~/docint/artifacts` (via `PathConfig`) | Root dir for pipeline artifacts. |

Both lanes — scanned pages and weak tables — read through the one engine in
`docint/core/ocr/`, against the endpoint configured by `OCR_*` above, and share
its per-document failure budget. Which model is configured decides how much
comes back: a **layout** model (dots.ocr / dots.mocr) returns headings, text,
tables with cells, figures and page furniture, so a scanned page chunks exactly
like a digital one; any other model is asked for plain text and yields one block
per page, which is what this pipeline did before.

The engine distinguishes two failure modes, because they deserve opposite
responses. An endpoint that **never answers** (timeout, connection refused)
would cost a full `PIPELINE_OCR_TIMEOUT` on every remaining page, so after three
consecutive such calls the engine stops calling for the rest of the document. An
endpoint that **answers with an error status** costs about a second and typically
recovers within a few, so it costs its own call and nothing more — a transient
upstream burst must not discard a document.

Outcomes are reported in the pipeline summary as `pages_ocr_read`,
`pages_ocr_failed` (attempted, produced nothing) and `pages_ocr_skipped` (not
attempted after the engine gave up). Note that `pages_ocr` counts pages that
*needed* OCR, not pages that got it — check the other three before concluding a
document was fully read.

## Ingestion — `IngestionConfig`

Loaded by `load_ingestion_env()` (`env_cfg.py:1075`). Controls chunking
sizes, batch sizes, and retry behaviour for the ingestion pipeline.

| Variable | Default | Description |
|---|---|---|
| `COARSE_CHUNK_SIZE` | `8192` | Parent chunk token budget. |
| `FINE_CHUNK_SIZE` | `1024` | Child chunk token budget. |
| `FINE_CHUNK_OVERLAP` | `0` | Overlap between child chunks. |
| `SENTENCE_SPLITTER_CHUNK_SIZE` | `1024` | Sentence splitter chunk size (bytes). |
| `SENTENCE_SPLITTER_CHUNK_OVERLAP` | `64` | Sentence splitter overlap. |
| `HIERARCHICAL_CHUNKING_ENABLED` | `true` | Enable two-level parent/child chunking. |
| `INGESTION_BATCH_SIZE` | `50` | Files per ingestion batch. |
| `DOCSTORE_BATCH_SIZE` | `100` | Nodes per docstore upsert. |
| `DOCLING_ACCELERATOR_NUM_THREADS` | `4` | Docling backend thread count. |
| `INGEST_BENCHMARK_ENABLED` | `false` | Emit ingestion throughput logs. |
| `DOCSTORE_MAX_RETRIES` | `3` | Retry budget for docstore upserts. |
| `DOCSTORE_RETRY_BACKOFF_SECONDS` | `0.25` | Initial retry backoff. |
| `DOCSTORE_RETRY_BACKOFF_MAX_SECONDS` | `2.0` | Max retry backoff. |
| `INGEST_FAIL_FAST` | `false` | Abort the run on the first file that fails instead of skipping it. |
| `INGEST_MANIFEST_ENABLED` | `true` | SQLite ingest manifest. Also caches Nextext transcripts by media-file hash, so re-ingesting an unchanged clip skips the round-trip entirely. |
| `INGEST_PIPELINE_OVERLAP_ENABLED` | `true` | Overlap reading and embedding stages instead of running them in sequence. |
| `INGEST_QUEUE_MAX_SIZE` | `4` | Documents buffered between the reader and the embedder when overlap is on. |
| `INGEST_PREPROCESS_WORKERS` | `4` | Worker threads in the per-file preprocessing pool for the vision/OCR stages (PDF layout/OCR, image caption/OCR/CLIP, keyframe captioning) — see [Per-file preprocessing](ingestion.md#per-file-preprocessing). Clips run on a separate executor sized by `NEXTEXT_MAX_CONCURRENCY`. Bound each by what its endpoint can serve concurrently. |
| `INGEST_PREPROCESS_ON_UPLOAD` | `true` | Submit each uploaded file to that pool as soon as it is saved, so its heavy stage runs during the upload rather than after finalize. `false` stages bytes only. |
| `STREAMING_READERS_ENABLED` | `true` | Readers yield documents as they parse rather than materialising a whole file first, which bounds peak memory on large CSV/JSONL files. |
| `MEDIA_FILETYPES` | see below | Audio/video extensions the standalone media pre-pass claims, comma-separated; a leading dot is added if omitted and entries are lowercased. These route through Nextext, **not** the generic reader whitelist. Default: `.mp4,.mov,.mkv,.webm,.avi,.m4v,.mpg,.mpeg,.mp3,.m4a,.wav,.flac,.aac,.ogg,.opus,.wma`. |
| `SOCIAL_ALBUM_LINK_ENABLED` | `true` | Attach a dossier's media item that no posting links explicitly (a Telegram photo or album member, which the export names only by its own message id) to the first posting at or above its message number — see [Social media exports](ingestion.md#social-media-exports). Media the export links explicitly never reach this path. |
| `SOCIAL_ALBUM_TOLERANCE_S` | `5.0` | Maximum timestamp disagreement, in seconds, allowed when accepting such an inferred link. Clamped to a minimum of `0`. The tight default is deliberate: it is the only guard against silent mis-attribution when the owning posting is missing from a partial export. |

Ingest *jobs* (the server-owned runs behind `POST /ingest/finalize`) take one
knob of their own, read by `load_ingest_concurrency()`:

| Variable | Default | Description |
|---|---|---|
| `DOCINT_INGEST_CONCURRENCY` | `1` | Ingest jobs allowed to run at once, process-wide. The default serialises runs; raising it is opt-in, and overlapping runs over the *same* collection are refused regardless (409). Unparseable values fall back to `1`. |

The default supported file extensions (hard-coded in
`load_ingestion_env`) include `.pdf`, `.docx`, `.txt`, `.md`, `.csv`,
`.tsv`, `.xlsx`, `.xls`, `.parquet`, `.jsonl`, `.jpg`, `.jpeg`, `.png`,
`.gif`, `.mp3`, `.mp4`, `.m4a`, `.m4v`, `.wav`, `.ogg`, `.avi`, `.flv`,
`.mkv`, `.mov`, `.mpeg`, `.mpg`, `.webm`, `.wmv`.

## Image ingestion — `ImageIngestionConfig`

Loaded by `load_image_ingestion_config()` (`env_cfg.py:882`).

| Variable | Default | Description |
|---|---|---|
| `IMAGE_INGESTION_ENABLED` | `true` | Route image files through the image pipeline. |
| `IMAGE_EMBEDDING_ENABLED` | `true` | Compute CLIP embeddings for images. |
| `IMAGE_TAGGING_ENABLED` | `true` | Call the vision LLM for tags/captions. |
| `IMAGE_QDRANT_COLLECTION` | `{collection}_images` | Image-vector collection template. |
| `IMAGE_QDRANT_VECTOR_NAME` | `image-dense` | Vector field name. |
| `IMAGE_CACHE_BY_HASH` | `true` | Cache by image hash: a known image (or video keyframe) reuses the stored description, tags and OCR text instead of calling the vision model again. |
| `IMAGE_FAIL_ON_EMBED_ERROR` | `false` | Treat embedding failures as fatal. |
| `IMAGE_FAIL_ON_TAG_ERROR` | `false` | Treat tagging failures as fatal. |
| `IMAGE_RETRIEVE_TOP_K` | `5` | CLIP candidates the image lane contributes to each query's ranking. |
| `IMAGE_RERANK_MIN_SCORE` | `0.05` | Minimum reranker relevance score for a retrieved image to surface as a source. A sub-floor image that would land inside the top-n still gets the re-score below before it is dropped. |
| `IMAGE_RESCORE_ENABLED` | `true` | Give such a sub-floor image one second look: its caption is reranked against a one-line list of the visible cues the query needs, with their alternatives rather than a guessed answer, which costs one chat call and one rerank call on a turn that has such an image. `false` drops sub-floor images unasked. An agent turn's own searches never re-score. |
| `IMAGE_RESCORE_MIN_SCORE` | `0.02` | Description score that keeps a re-scored image, at the position and with the score it already had. |
| `IMAGE_RESCORE_TIMEOUT` | `10` | Seconds the description call may take, in one attempt with no retries: it runs before the answer's first token. A value that is not a positive number keeps the default and logs a warning. |
| `IMAGE_TAGGING_MAX_IMAGE_DIM` | `1024` | Max dimension for images sent to the vision tagging endpoint. |
| `IMAGE_OCR_ENABLED` | on when `OCR_MODEL` is set | Read the text *inside* an image (a screenshot, a photographed letter, a slide) and store it as `ocr_text`. |
| `KEYFRAME_OCR_ENABLED` | `false` | Read video keyframes too. Off by default: a clip contributes many frames and only slides tend to carry text. |
| `IMAGE_OCR_MAX_IMAGE_DIM` | `1536` | Longest side of an image sent to be read. |
| `VISUAL_RETRIEVE_TOP_K` | `24` | Candidate depth for the `visual` retrieval target, where imagery is the whole evidence set rather than a lane beside the text. |
| `VISUAL_ANSWER_MAX_IMAGES` | `6` | How many stored thumbnails a visual answer attaches to the generation call. Each costs roughly 600 prompt tokens, which is taken off the caption context. Must not exceed the inference endpoint's own images-per-prompt limit (vLLM's `--limit-mm-per-prompt`); above it the model refuses and the turn degrades to a caption-only answer. On an agent turn it caps the pictures one prompt carries: a picture retired to make room leaves that count, so a turn can show more in all (see [Visual target](retrieval-and-agents.md#visual-target)). |

Images retrieve as ordinary sources: `IMAGE_RETRIEVE_TOP_K` CLIP candidates join
the text hits *before* ranking, so the shared reranker scores both modalities in
one pass and images compete with text chunks for the answer's source slots. The
model therefore sees images in its context and can cite them by number.
`IMAGE_RERANK_MIN_SCORE` then drops the ones that are merely nearest rather than
relevant — the top-n cut alone cannot protect a sparse collection, where an
irrelevant image would take a slot for lack of competition.

The `visual` retrieval target draws deeper (`VISUAL_RETRIEVE_TOP_K`) because
nothing else is answering the turn, and it is the one path that puts pixels in
front of the model: after ranking, up to `VISUAL_ANSWER_MAX_IMAGES` stored
768px thumbnails ride along with the synthesis call. Raising either costs
prompt budget the captions would otherwise use. Its filters (kind of imagery,
clip, time range) are applied by the companion collection itself, which needs
KEYWORD indexes on `source_type`/`source_doc_id`/`source_file` and a FLOAT
index on `keyframe_time_sec`; ingestion creates them, and a collection
ingested earlier gains them on its first visual query or on re-ingest. See
[retrieval-and-agents.md](retrieval-and-agents.md#retrieval-targets).

Captioning and reading are different questions about the same picture, and both
are asked. The caption says what an image *shows*; `IMAGE_OCR_ENABLED` adds what
it *says*, stored as `ocr_text` on the image point, put ahead of the caption in
the node text and in the full-text search index, so a screenshot is findable by
the words printed in it rather than only through a paraphrase of them. The
same applies to a figure lifted out of a PDF and to a standalone image file —
one code path reads them all.

The caption and its tags are written in the operator's language: the vision
prompt is `docint/utils/prompts/{en,de}/image_caption.txt`, like every other
model prompt, so a German deployment gets German captions. Only the JSON *keys*
the model returns stay English in every locale — they are protocol, not prose —
and so does `ocr_text`, which is transcribed rather than written. Because
captions are stored, switching `RESPONSE_LANGUAGE` does not rewrite the ones a
collection already holds: see [migrations.md](migrations.md).

Turning it on affects **newly ingested** images only: there is no payload
migration, so an existing collection gains `ocr_text` by being re-ingested (file
hashes make an unchanged document cheap to re-run, but the images themselves are
cached by hash — clear the `_images` companion, or ingest into a fresh
collection, to have them read).

The floor is applied to the **reranker** score, not to CLIP similarity, because raw
CLIP cosine is not comparable across queries — measured on a live collection, an
unrelated query and a genuinely matching one both land in a ~0.20–0.30 band, so no
absolute CLIP threshold separates them. Reranker scores separate them for a query the
caption answers outright: "a relevant image exists" measured 0.12–0.90 while "nothing
relevant exists" measured 0.0037 and below. They do not for a question *about* the
imagery, because a reranker asks whether a caption answers the question: there a
relevant image measured 0.0044–0.0065, under the 0.05 floor, which on its own drops it.
Raise the floor to make the image lane stricter; set it to `0` to surface every CLIP
candidate (the pre-gate behavior). If the rerank endpoint is unreachable the floor
stands down: images are neither gated nor re-scored, and they keep their place beside
the text hits (retrieval order, cut to the top-n) rather than the lane going silent.

The re-score targets those question-phrased misses. A sub-floor image that
would land inside the top-n is reranked once more, this time against a description
of the query that the chat model (`TEXT_MODEL`) writes in `RESPONSE_LANGUAGE`: one
line listing the visible cues the question needs, with their alternatives rather than
a guessed answer. An image reaching `IMAGE_RESCORE_MIN_SCORE` is kept at its position
with its score. Any failure — no description, a failed rerank, a timeout — drops the
images as the floor alone would, and the `visual` target, which applies no floor, never
re-scores. The default `0.02` comes from a local measurement in which kept matches scored
0.039–0.86 and the strongest non-match 0.0072; some true matches score lower and are
not rescued. The measurements and the mechanics are in
[retrieval-and-agents.md](retrieval-and-agents.md#image-retrieval-lane).

Because the deployed CLIP checkpoint (`openai/clip-vit-base-patch32`) has an
English-only text tower, queries are translated to English before embedding whenever
`RESPONSE_LANGUAGE` is not English. The translation reuses the chat model via
`TRANSLATE_MODEL` and is cached per user; an outage degrades to embedding the untranslated
query. Note this keys off the configured locale, not the language actually typed — a
German query in an English-locale deployment is not translated.

## NER — `NERConfig`

Loaded by `load_ner_env()` (`env_cfg.py:1404`).

| Variable | Default | Description |
|---|---|---|
| `NER_ENABLED` | `true` | Run entity/relation extraction during ingestion. |
| `NER_MAX_CHARS` | `1024` | Max chars per node passed to GLiNER. |
| `NER_MAX_WORKERS` | `4` | Parallel NER workers. |

### NER endpoint — `NERClientConfig`

Loaded by `load_ner_client_env()`. NER is a remote service (Ray Serve GLiNER
hosted by vllm-service), reached at `{NER_API_BASE}/gliner`. Unlike the embed,
sparse, rerank and OCR clients, these do **not** inherit `OPENAI_API_BASE` /
`OPENAI_API_KEY`.

| Variable | Default | Description |
|---|---|---|
| `NER_API_BASE` | `http://vllm-router:4000` | Base URL of the GLiNER service. For the `gliner-only` deployment shape (no router), set `http://gliner-only:8000`. |
| `NER_API_KEY` | *unset* | Sent as `Authorization: Bearer …` when set. The router enforces auth (use the master key); the `gliner-only` shape has none, so leave it unset there. |
| `NER_LABELS` | *unset* | Comma-separated entity labels, `no_proxy` style (`person,loc,date,group`). Replaces the built-in set rather than extending it. |
| `NER_THRESHOLD` | `0.3` | GLiNER confidence floor below which a span is discarded. |
| `NER_TIMEOUT` | `30.0` | Per-request HTTP timeout in seconds. |

The built-in set is `bank_account`, `date`, `event`, `fac`, `group`, `lang`,
`loc`, `mail`, `money`, `org`, `person`, `phone`, `time`, `weapon`
(`DEFAULT_NER_LABELS` in `docint/utils/ner_client.py`). GLiNER is zero-shot, so
a label needs no training — any short noun phrase works, including a multi-word
one (`person,bank account,vessel name`). Labels are sent verbatim apart from
surrounding whitespace and become the entity `type` stored in the payload and
shown in the Analysis screens and the entity graph, so their spelling is what
investigators see.

`NER_LABELS=` (empty or whitespace-only) falls back to the built-in set: an
empty label list is a valid GLiNER request that extracts nothing, so it would
disable extraction silently. Use `NER_ENABLED=false` to turn extraction off.

Like every other ingestion-time enrichment, this applies to **newly ingested**
chunks only — there is no payload migration, so a collection gains (or loses) a
label by being re-ingested. Changing the set mid-collection leaves the earlier
chunks carrying the earlier types.

## Hate-speech detection — `HateSpeechConfig`

Loaded by `load_hate_speech_env()` (`env_cfg.py:423`).

| Variable | Default | Description |
|---|---|---|
| `ENABLE_HATE_SPEECH_DETECTION` | `false` | Run hate-speech classification during ingestion (per fine chunk; Nextext transcript segments in context windows). |
| `HATE_SPEECH_MAX_CHARS` | `8192` | Max chars of one document chunk sent to the detector. The default covers a whole `FINE_CHUNK_SIZE` chunk. |
| `HATE_SPEECH_MAX_WORKERS` | `1` | Parallel hate-speech requests (chunks or transcript windows). |
| `HATE_SPEECH_WINDOW_TOKENS` | `1000` | Estimated tokens of Nextext transcript segments labelled per request (the window's core). |
| `HATE_SPEECH_CONTEXT_TOKENS` | `300` | Estimated tokens of read-only neighbouring segments shown on each side of the core; `0` disables the context. |

The hate-speech prompts need a chat context of at least 8k tokens; an endpoint
that serves less rejects them or silently truncates them. See
`docs/ingestion.md` § NER and hate-speech.

## Summarisation — `SummaryConfig`

Loaded by `load_summary_env()` (`env_cfg.py:2738`).

| Variable | Default | Description |
|---|---|---|
| `SUMMARY_COVERAGE_TARGET` | `0.70` | Target document coverage ratio for summaries (clamped to `[0.0, 1.0]`). |
| `SUMMARY_FINAL_SOURCE_CAP` | `24` | Max merged sources in the final answer. |
| `SUMMARY_ON_INGEST` | `true` | Whether a collection summary rebuild runs automatically at the end of an ingest job. The deployment default only: the ingest screen's **Summary** toggle (and `IngestIn.summary`) overrides it for one run, which is what a long batch nobody will summarize is expected to use, since the rebuild maps the whole collection and not just that run's files. Fail-soft: an exception from the rebuild (e.g. an LLM outage) is caught, logged, and reported to the client as a `warning` SSE event (`"Collection summary generation failed."`) — the ingest job still completes normally and its documents are ingested and retrievable regardless. |
| `SUMMARY_MAP_WINDOW_TOKENS` | `3000` | Target token budget per map-stage window (clamped to a minimum of `100`). |
| `SUMMARY_REDUCE_FANIN` | `10` | Max map-stage summaries merged per reduce-stage call (clamped to a minimum of `2`). |
| `SUMMARY_MAX_LLM_CALLS` | `500` | Hard upper bound on the LLM calls a single tree-summary rebuild may issue, as a runaway-cost guard (clamped to a minimum of `1`). Enforced between units, *inside* one unit's window loop (so a single huge transcript cannot issue thousands of map calls on its own), on the intra-unit fold, and across the reduce-fold tiers. Only the one final synthesis call is exempt, so a capped rebuild still produces an answer. Cache hits cost no calls and are resolved before the cap applies. A rebuild that hits the cap is marked `partial: true` in `summary_diagnostics`, which travels through the cache to the API and the SPA's coverage banner; a cap-truncated unit summary is deliberately *not* written to the per-unit map cache, since it would otherwise be stored against the unit's full content fingerprint and served as complete forever. |

`RAG.build_tree_summary()` (called by `POST /summarize`, an ingest job's
post-ingest summary stage, and `uv run query --summary`) replaced the
sampling-based summarizer with a map-reduce ("tree") pipeline:
`docint/core/summary/units.py` partitions every point in the collection into
map units — one per document (grouped by `file_hash`, falling back to
filename), or one per coarse author/hour bucket for row-level social
content — and `docint/core/summary/tree.py` summarizes each unit
independently (windowed across multiple LLM calls at `SUMMARY_MAP_WINDOW_TOKENS`
when a unit is large, with an intra-unit fold to merge those windows), then
folds the per-unit summaries hierarchically, `SUMMARY_REDUCE_FANIN` at a
time, down to one final synthesis call.

Per-unit map results are cached in the collection's own SQLite KV store
(the same `SQLiteKVStore` file that backs the LlamaIndex docstore of
serialized hierarchical nodes, at
`{QDRANT_SRC_DIR}/{collection}/{collection}_kv.db`, under a separate
namespace), keyed by a fingerprint
over the unit's member point ids and their text content. An incremental
re-ingest therefore only re-summarizes units whose content actually
changed; unchanged units are served from cache at no LLM cost, and a
completed rebuild prunes cache entries for units that no longer exist. The
cache validator additionally folds in a fingerprint of the summarize/map/fold
prompts, the `SUMMARY_COVERAGE_TARGET` / `SUMMARY_FINAL_SOURCE_CAP` /
`SUMMARY_MAP_WINDOW_TOKENS` / `SUMMARY_REDUCE_FANIN` knobs above, and the
chat model id — changing any of them invalidates every cached map entry (and
the final cached summary) once, the next time a summary is built. Ingest
already bumps a separate revision counter that invalidates the final cached
summary on every re-ingest, unrelated to this fingerprint.

Summary-rebuild jobs (`kind="summary"`, queued by `POST /summarize` — see
[api-reference.md](api-reference.md#post-summarize)) run under their own
concurrency semaphore, read by `load_summary_concurrency()`:

| Variable | Default | Description |
|---|---|---|
| `DOCINT_SUMMARY_CONCURRENCY` | `1` | Summary-rebuild jobs allowed to run at once, process-wide — bounded separately from `DOCINT_INGEST_CONCURRENCY` so a rebuild's burst of map/reduce LLM calls can never starve (or be starved by) an ingest worker slot. Unparseable values fall back to `1`; values below `1` clamp to `1`. |

## Sessions — `SessionConfig`

Loaded by `load_session_env()` (`env_cfg.py:2699`).

| Variable | Default | Description |
|---|---|---|
| `SESSION_STORE` | *unset* | Full SQLAlchemy URL. If set, wins over `SESSIONS_DB_PATH`. |
| `SESSIONS_DB_PATH` | `~/docint/sessions.sqlite3` | SQLite path used to build a `sqlite:///` URL if `SESSION_STORE` is not set. |

## Frontend — `FrontendConfig`

Loaded by `load_frontend_env()` (`env_cfg.py:352`).

| Variable | Default | Description |
|---|---|---|
| `FRONTEND_COLLECTION_TIMEOUT` | `120` | Seconds the UI will wait for `/collections/list` before falling back. |
| `NER_GRAPH_TOP_K` | `80` | Default node count for the Analysis entity-graph view; the SPA seeds its control from this. |
| `NER_GRAPH_MAX_TOP_K` | `500` | Ceiling for the graph node count (API clamp + UI control max). Raise for large corpora. |
| `DOCINT_CLIENT_MAX_BODY_SIZE` | `1g` | Maximum upload size, in nginx size syntax. Read **twice**: the backend advertises it via `GET /config` so the SPA can size upload batches, and the frontend nginx image reads the same variable to enforce `client_max_body_size`. The two must stay in sync — a backend-only change lets the SPA send batches nginx then rejects. |
| `REPORT_BATCH_MAX_ITEMS` | `2000` | Most artifacts one `POST /reports/{id}/items/batch` may carry (clamped to ≥ 1). Read **once at import**: it becomes the request model's `max_length`, so a change needs a backend restart, and `GET /config` always advertises the value actually enforced. The Analysis screens' "Add all" refuses a larger section against this number rather than adding part of it. Raising it far past the default also means checking `DOCINT_API_MAX_BODY_SIZE` (see [deployment.md](deployment.md)) — the count is what the SPA refuses against, the bytes are what nginx stops. |

All five values above are served to the SPA by `GET /config`, alongside
the two question-list limits below, `RESPONSE_LANGUAGE`,
`DOCUMENT_RETENTION_DAYS`, `RETENTION_NOTICE_DAYS`, `TOPICS_ENABLED` and the
actions `AUDIT_REQUIRE_PURPOSE` requires (`require_purpose`, as the running
audit chain enforces them) — twelve fields in all (`FrontendConfigOut`).

## Question lists — `QuestionListConfig`

Loaded by `load_question_list_env()` and `load_questions_concurrency()`
(`env_cfg.py`). A question list (`POST /sessions/question-runs`, see
[api-reference.md](api-reference.md#post-sessionsquestion-runs)) answers every
line of a text file as a turn of one new chat.

| Variable | Default | Description |
|---|---|---|
| `QUESTION_LIST_MAX_QUESTIONS` | `100` | Most questions one run may hold. A longer list is refused whole (`422`, `too_many`), never cut. Read **once at import** and advertised via `GET /config`, so the SPA refuses a file against the number the API enforces; a change needs a backend restart. |
| `QUESTION_LIST_MAX_CHARS` | `2000` | Most characters one question may hold (`422`, `too_long`, naming the first). Read once at import and advertised like the count. |
| `DOCINT_QUESTIONS_CONCURRENCY` | `2` | Question-list runs answered at once, across all users, bounded apart from the other job kinds. A run asks its questions one after another, so this is also how many model slots batch questions can take from typed chat at a time; a longer queue waits. One run per collection and user. Unparseable values fall back to `2`; values below `1` clamp to `1`. |

## Logging — `LoggingConfig`

Loaded by `load_logging_env()` (`docint/utils/env_cfg.py`), applied by
`init_logger()` (`docint/utils/logger_cfg.py`).

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Minimum level for the single stderr sink. There is no file sink; under Docker the compose `local` driver owns retention (50 MB × 5, compressed). stdout carries the data-protection audit log alone ([audit.md](audit.md)), so nothing else may write there. |
| `LOG_PROGRESS_INTERVAL_S` | `30` | Seconds between heartbeat lines while one long job stage repeats the same progress message. Stage changes and a stage's final count always log regardless. `0` disables throttling and logs every progress message — the debug setting; on a large ingest it is thousands of lines. |

**Queries, answers and document text are never logged** — only their shapes
(retrieval mode, source and image counts, rerank state, duration). One
`Turn complete | …` line is emitted per chat turn on that basis, and the
ingest run summary counts files and nodes rather than naming content. This is
not a switch; there is no level at which document text reaches the log.

Three behaviours are wired here rather than being configurable, because
none has a defensible "off":

- **Uvicorn's loggers are re-dispatched into loguru**, so `docker logs`
  carries one format on one stream. Only `uvicorn`, `uvicorn.error` and
  `uvicorn.access` are bridged — never the root logger, which would pull
  in httpx, qdrant-client, llama-index and transformers at a volume
  nobody can predict for an airgapped deployment.
- **The container healthcheck's own access lines are dropped.** It probes
  `GET /version` from loopback every 30 s (every 3 s during
  `start_period`), which on a measured run was roughly half of stdout.
  The filter is narrow and fails open: a `/version` that returns 5xx, or
  one from any non-loopback caller, is kept.
- **Access lines show the path, never the query string.** Query
  parameters carry what a user searched for or opened
  (`/collections/ner/search?q=…`, `/collections/ner/sources?entity_text=…`),
  so uvicorn's access record is cut at the `?` before it reaches the sink.
  The frontend's nginx access log does the same with its own `scrubbed`
  format — time, method, path, protocol, status, bytes sent, request time
  and the `X-Request-ID` header — in place of the image's default, which
  logs the whole request line, the referer and the client address.

See also `INGEST_BENCHMARK_ENABLED` under
[Ingestion](#ingestion--ingestionconfig), which adds per-run throughput
telemetry (`nodes_per_s`, batch counts) on top of the run summary.

## Paths — `PathConfig`

Loaded by `load_path_env()` (`docint/utils/env_cfg.py`). Every path expands `~`.

| Variable | Default | Description |
|---|---|---|
| `DATA_PATH` | `~/docint/data` | Root directory for ingestion inputs. Compose pins it to `/var/lib/docint/pipeline/data` (the `pipeline-storage` volume) — the container's `$HOME` is read-only. |
| `QUERIES_PATH` | `~/docint/queries.txt` | Default query input file for the CLI. |
| `RESULTS_PATH` | `~/docint/results` | Directory for CLI export artifacts. Compose: `/var/lib/docint/pipeline/results`. |
| `PIPELINE_ARTIFACTS_DIR` | `~/docint/artifacts` | Pipeline artifact root (also read by `PipelineConfig`). Compose: `/var/lib/docint/pipeline/artifacts`. Deleting a collection removes the artifacts no other collection uses ([retention.md](retention.md#what-is-deleted)). |
| `QDRANT_SRC_DIR` | `~/docint/qdrant_sources` | Where raw source files are staged for preview. |
| `EXTRACT_DIR` | `~/docint/extracts` | Where rendered data extracts are stored. Compose: `/var/lib/docint/pipeline/extracts`. |
| `TOPICS_DIR` | `~/docint/topics` | Where each collection's topic runs are stored ([topics.md](topics.md#the-store-and-its-lock)). Compose: `/var/lib/docint/pipeline/topics`. `load_path_env()` raises `ValueError` when it lies inside `QDRANT_SRC_DIR` or `PIPELINE_ARTIFACTS_DIR`, both of which docint walks. Deleting a collection removes its runs. |
| `REPORT_PDF_DIR` | `<temp dir>/docint-report-pdfs` | Where each report's newest rendered PDF is kept — one per report, replaced by the next render and deleted with the report. Scratch space by default, since a PDF can always be rendered again; in the container that is the `media-tmp` volume. |
| `HF_HUB_CACHE` | `~/.cache/huggingface/hub` | HF Hub cache path. |

`PathConfig` also exposes a derived `prompts` path pointing at
`docint/utils/prompts/` — it is not overridable by env var.

## Data extracts — `ExtractConfig`

Loaded by `load_extract_env()` (`docint/utils/env_cfg.py`). Governs the written
extracts described in [extracts.md](extracts.md); the store's location is
`EXTRACT_DIR` in the Paths table above.

| Variable | Default | Description |
|---|---|---|
| `EXTRACT_RETENTION_DAYS` | `7` | Age at which a stored bundle is pruned. Minimum 1. |
| `EXTRACT_MAX_PER_COLLECTION` | `5` | Bundles kept per collection; the oldest beyond this are dropped after each build. Minimum 1. |
| `EXTRACT_PDF_MAX_UNITS` | `200` | Above this the combined PDF is skipped and the bundle's README says so. `0` disables the PDF entirely. |
| `EXTRACT_PDF_MAX_FIGURES` | `400` | The same cap counted in figures — what actually fills WeasyPrint's memory. |
| `EXTRACT_SYNC_MAX_UNITS` | `50` | Units a per-source download may render on the request. Above it the route answers 413 and the caller queues a job. Minimum 1. |
| `DOCINT_EXTRACT_CONCURRENCY` | `1` | Concurrent WeasyPrint renders: collection extracts and report PDF jobs share these slots, never an ingest or summary worker slot. |

## Topics — `TopicsConfig`

Loaded by `load_topics_env()` (`docint/utils/env_cfg.py`). Governs scalable
collection clustering, described in [topics.md](topics.md); the store's
location is `TOPICS_DIR` in the Paths table above. A number that cannot be
parsed, or one outside its range, keeps its default and logs one warning; the
exceptions are noted in the table.

| Variable | Default | Description |
|---|---|---|
| `TOPICS_ENABLED` | `true` | Switch topics on. Off, every topics route answers 404, `GET /config` reports `topics_enabled: false` and the SPA hides its topics screens (the ingest screen's **Topics** toggle among them), agent turns offer no `topics` tool, ingest jobs skip the topics stage, and the `topics` CLI exits with code 2. On without a reachable fit service, a build fails with a coded warning ([topics.md](topics.md#the-fit-service)). |
| `TOPICS_ON_INGEST` | `true` | Default of the ingest screen's **Topics** toggle (`topics` on `POST /ingest/finalize` overrides it per run, and `GET /config/ingest-defaults` reports it, off whenever `TOPICS_ENABLED` is). On, an ingest builds the collection's topics, or, when it has some, places the new chunks and looks for new topics among them ([topics.md](topics.md#the-ingest-stage)). The stage runs on a thread of its own beside entity resolution and the summary, with its own bar on the ingest card. |
| `TOPICS_ALIGN_ON_INGEST` | `true` | With a run's Topics option off, still place the collection's pending chunks, the job's new ones among them, in the active run as a stage of the ingest — no model call ([topics.md](topics.md#the-ingest-stage)). Off too, they stay pending until a topics job places them. |
| `TOPICS_LABELS` | `true` | Have the chat model (`TEXT_MODEL`) write each new topic's label and a summary of four to five sentences. Off, a topic is named by its first four keywords and has no summary. |
| `TOPICS_FIT_MAX_POINTS` | `100000` | Most chunks one fit samples; at least `1`. A fit never exceeds what the service accepts at its default limit either: 150,000 points of up to 1,024 dimensions, proportionally fewer for wider vectors. |
| `TOPICS_MIN_TEXT_CHARS` | `40` | Shortest prepared chunk text, in characters, that may join a fit. Shorter chunks are still assigned. A negative value clamps to `0`. |
| `TOPICS_SEED` | `42` | Sampling seed and the fit's random seed, `0` to `2³² − 1`. |
| `TOPICS_MIN_TOPIC_SIZE` | `0` | Smallest topic the fit may form. `0` sizes it from the sample of `n` chunks: `round(√n / 3)` between 2 and 10, and from 813 chunks on `n // 1000` between 10 and 100; a discover never goes below the build's size, counted up to 10. `1` is raised to the service's minimum, `2`. A build needs a sample of at least twice the size, and at least 8 chunks. |
| `TOPICS_MAX_TOPICS` | `0` | Topic-reduction target; `0` keeps every topic the fit finds. Sent to the service as `nr_topics = N + 1`, because the service counts its outlier class as a topic. The fit then loses the topics it merges; to merge topics after a build instead, and undo it, see [topics.md](topics.md#fine-tuning). |
| `TOPICS_ADMIT_PERCENTILE` | `5` | Percentile, `0` to `100`, of a topic's fit members' cosines to its centre that sets the topic's admission floor; a discovered topic counts only the members that stayed in it ([topics.md](topics.md#discover)). A higher value admits fewer aligned chunks. |
| `TOPICS_MERGE_MIN_SIMILARITY` | `0.7` | Centre cosine, above `0` and at most `1`, at or above which a topic found by discover repeats an existing one and is not added. |

A topic keeps the floor it was given when it was added, and `run.json` records
the build's settings as `params`.

Topics jobs (`kind="topics"`, queued by `POST /collections/{name}/topics`) take
one knob of their own, read by `load_topics_concurrency()`:

| Variable | Default | Description |
|---|---|---|
| `DOCINT_TOPICS_CONCURRENCY` | `1` | Topics jobs allowed to run at once, process-wide, bounded apart from ingest, summary and extract jobs. A build holds its sample's vectors in memory while the service fits them. An ingest's topics stage runs inside its ingest job's slot, not one of these, so it can overlap a topics job on another collection; the fit service runs one fit at a time and answers the other as busy, which is retried. Unparseable values fall back to `1`; values below `1` clamp to `1`. |

### Topics endpoint — `TopicsClientConfig`

Loaded by `load_topics_client_env()`. The topic-model fit is a remote service
(vllm-service's `topics`), reached at `{TOPICS_API_BASE}/topics/fit`. Like the
NER and CLIP clients, and unlike the embed, sparse, rerank and OCR clients,
these do **not** inherit `OPENAI_API_BASE`, `OPENAI_API_KEY` or
`OPENAI_TIMEOUT`.

| Variable | Default | Description |
|---|---|---|
| `TOPICS_API_BASE` | `http://vllm-router:4000` | Base URL of the fit service, with no path: docint appends `/topics/fit` and drops a trailing slash. For the `topics-only` deployment shape (no router), set `http://topics-only:8000`. |
| `TOPICS_API_KEY` | *unset* | Sent as `Authorization: Bearer …` when set. The router enforces auth (use the master key); the `topics-only` shape has none, so leave it unset there. |
| `TOPICS_TIMEOUT` | `3600` | Per-request HTTP timeout in seconds. One request holds for the whole fit, which takes seconds to minutes. Connecting gives up after 30 s (or this timeout, if shorter), so an unreachable address fails fast. A value that is not a positive, finite number keeps the default and logs a warning. |

What docint sends, the limits it obeys and how an endpoint fault is reported
are in [topics.md](topics.md#the-fit-service).

## Document retention — `DocumentRetentionConfig`

Loaded by `load_document_retention_env()` (`docint/utils/env_cfg.py`). Every
document is deleted a fixed period after its ingest, and what is built from it
no later; the rule, the sweep and what is deleted are in
[retention.md](retention.md).

| Variable | Default | Description |
|---|---|---|
| `DOCUMENT_RETENTION_DAYS` | `365` | Days after its ingest completed a document is deleted: whole days from `1` to `3650`, or `off` (development only — nothing is deleted, and startup logs a warning). Any other value stops the backend at startup. Read at startup, which logs `Document retention \| period=…` and records the period in the audit chain; a changed period restarts the grace. |
| `RETENTION_NOTICE_DAYS` | `30` | Days before its deletion an item is listed for its owner (Dashboard, sidebar, `GET /collections/retention`): `1` to `365`. Also the grace a new or shorter period gives; a changed period never deletes sooner than announced, and changing this value alone moves no date ([retention.md](retention.md#the-rule)). Any other value stops the backend at startup. |
| `COLLECTION_RETENTION` | — | No longer read (the idle-window rule it set was replaced). If set, startup logs one warning naming `DOCUMENT_RETENTION_DAYS`. |

## Response language — `LanguageConfig`

Loaded by `load_language_env()` in `env_cfg.py`.

| Variable | Default | Description |
|---|---|---|
| `RESPONSE_LANGUAGE` | `en` | Locale for LLM instructions, the hate-speech framing, and user-facing clarification messages. Supported values: `en`, `de`. Switches the active prompt directory from `docint/utils/prompts/en/` to `docint/utils/prompts/de/` and selects the matching entries from `docint/utils/ui_strings.py`. Unknown values fall back silently to `en`. |

The German pack frames the hate-speech detector around
"Gruppenbezogene Menschenfeindlichkeit" with explicit categories, an
exclusion list (mild individual insults such as "Du Depp" are not
flagged), and the same stance rules as the English pack. The JSON output
schema and its enum values (`stance`, `category`, `confidence`) are
unchanged across languages.

## Response validation — `ResponseValidationConfig`

Loaded by `load_response_validation_env()` (`env_cfg.py:2335`).

| Variable | Default | Description |
|---|---|---|
| `RESPONSE_VALIDATION_ENABLED` | `true` | Run the `ResultValidationResponseAgent` to cross-check answers against sources. |
| `RESPONSE_VALIDATION_SOURCE_BUDGET_CHARS` | `48000` | Total characters of source text shown to the validator, shared across that answer's sources (shortest-first fair share, unused share redistributed). Sources still trimmed are marked inline and the prompt tells the validator not to read hidden text as an unsupported claim. Too small a budget makes the validator flag grounded answers as hallucinated. |

## Corrective retry — `CorrectiveRetryConfig`

Loaded by `load_corrective_retry_env()`.

| Variable | Default | Description |
|---|---|---|
| `CORRECTIVE_RETRY_ENABLED` | `true` | Re-answer once with a reformulated query when validation flags a mismatch *and* the answer is weak. Depends on response validation being on — without a mismatch verdict there is nothing to retry. A triggered retry costs up to three extra LLM round-trips (reformulate, regenerate, re-validate) inside the same request, so a turn that fires it is noticeably slower; untriggered turns are unaffected. |

## Agent turns — `AgentConfig`

Loaded by `load_agent_env()`. Every chat turn on `/query` and `/stream_query`
runs as an agent turn when these settings and the endpoint allow it: the chat
model searches the collection through tools, reads the replies, and answers.
See [retrieval-and-agents.md](retrieval-and-agents.md#agent-turns). A blank
value counts as unset. A number that cannot be used falls back to its default,
with one warning per value, rather than failing a turn.

| Variable | Default | Description |
|---|---|---|
| `AGENT_TURNS_ENABLED` | `true` | Answer chat turns with the agent loop. Off means every turn is a plain retrieve-then-answer lookup. Needs a chat context window of at least 8192 tokens: `OPENAI_CTX_WINDOW` must say so, and the chat endpoint must actually serve it. Below 8192, agent turns stay off, with one warning per window size. |
| `AGENT_MAX_ROUNDS` | `6` | Tool-calling rounds a turn may run before the model must answer. At least `1`, so a turn may always search once: a lower value is raised to `1`, with a warning. Unset or blank, it follows `ASSESSMENT_MAX_STEPS`. |
| `AGENT_TIME_BUDGET_S` | `120` | Seconds a turn may spend before the model must answer. Positive and finite. Checked between rounds: an answer already streaming is never cut. |
| `AGENT_MAX_CALLS_PER_ROUND` | `4` | Tool calls one round may run at once; further calls are answered without running. At least `1`. |
| `ASSESSMENT_MAX_STEPS` | *unset* | The older name for `AGENT_MAX_ROUNDS`, read only while that is unset or blank, so a deployment that tuned it keeps its budget. |

**What the chat endpoint must do.** Agent turns need an OpenAI-compatible chat
endpoint that:

- accepts `tools` with `tool_choice: "auto"`, and streams the tool calls a
  model makes, several in one reply when it calls tools in parallel;
- accepts `tool_choice: "none"` with the tools still declared, for the round
  in which the model must answer;
- accepts a request with no tools at all, for a pinned scope;
- accepts a request that carries earlier tool calls and their replies but
  declares no tools, neither `tools` nor `tool_choice`. An answer round that
  only called tools is sent once more this way;
- renders the model's own earlier tool calls, and the `tool` replies matched
  to them by `tool_call_id`, in its chat template.

When the endpoint refuses a turn's first request offering tools, the turn is
answered as a plain lookup and reports `tools_unavailable`. A fixed probe, which
carries nothing of any turn, then asks the endpoint again. Only a refused probe
switches agent turns off, for 10 minutes and for that reasoning setting alone,
with one warning that names the requirement. On a visual turn, the endpoint's
own limit on images per prompt applies as for plain visual answers; a refusal
there costs the pictures, never the answer.

How well the model chooses its searches and judges what it read follows the
chat model.

## Assessments — `AssessmentConfig`

Loaded by `load_assessment_env()`.

| Variable | Default | Description |
|---|---|---|
| `ASSESSMENT_ENABLED` | `true` | Let an agent turn answer a judgement in two labelled parts: what the sources say, then the model's own assessment. The rule is part of the agent turn's system prompt; off means every agent turn answers as a lookup. |

## Offline mode

- `DOCINT_OFFLINE` — default `1`. When truthy, Docint sets
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_HUB_DISABLE_TELEMETRY=1`, `HF_HUB_DISABLE_SYMLINKS_WARNING=1`, and
  `KMP_DUPLICATE_LIB_OK=TRUE`. See `set_offline_env()` in `env_cfg.py:37`.
