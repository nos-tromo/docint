# Retrieval and agents

This document describes the read path of Docint: from a user question to
a grounded answer, including the agent orchestration layer, the RAG
engine, and the postprocessing stages that shape the final result.

## Agent orchestration

All agent code lives under `docint/agents/`. The entry point is
`AgentOrchestrator` (`docint/agents/orchestrator.py:70`), which wires up
four optional agents behind a single `handle_turn()` method. It serves the
`/agent/chat*` endpoints. Chat turns on `/query` and `/stream_query` run as
[agent turns](#agent-turns) (`docint/agents/turn/`) when agent turns are on and
available, and as plain lookups otherwise.

### Stages

1. **Understanding** — `docint/agents/understanding.py`
   - `SimpleUnderstandingAgent` — heuristic keyword-based intent
     detection with confidence between `0.6` and `0.8`. Covers intents
     `qa`, `ner`, `table`, and `summary`.
   - `ContextualUnderstandingAgent` — LLM-backed; prompts the configured
     text model to produce an `IntentAnalysis` with a rewritten query
     and extracted entities. Falls back to `qa` if the LLM errors.
   - The FastAPI app automatically upgrades to the contextual agent
     when a text model is available (`docint/core/api.py:442`).

2. **Clarification policy** — `docint/agents/policies.py`
   - `ClarificationPolicy.evaluate()` reads the intent analysis and
     decides whether to ask the user for clarification. Defaults:
     clarify if confidence is below the policy threshold or required
     entities are missing, and cap the number of clarifications per
     session to `2`.

3. **Clarification agent** — `docint/agents/clarify.py`
   - Builds the user-facing clarification message from the analysis and
     any missing required fields.

4. **Retrieval agent** — `docint/agents/retrieval.py`
   - `RAGRetrievalAgent.retrieve()` dispatches by intent:
     - `ner` / `extract` → `RAG.get_collection_ner()` with entity and
       page filters.
     - `table` → placeholder (defaults to RAG pass-through).
     - Default → `RAG.chat()` (session mode) or `RAG.run_query()`
       (stateless). If an LLM-rewritten query is available, it is used
       in place of the raw user message.

5. **Response agent (optional)** — `docint/agents/generation.py`
   - `PassthroughResponseAgent` is the default no-op.
   - `ResultValidationResponseAgent`
     (`docint/agents/generation.py:75`) re-checks the generated answer
     against the returned sources using the configured LLM. When the
     LLM disagrees, it sets `validation_mismatch=true` and attaches a
     `validation_reason`. Gated by
     [`RESPONSE_VALIDATION_ENABLED`](configuration.md#response-validation--responsevalidationconfig).

### Data shapes

`docint/agents/types.py` defines the dataclasses shared across stages:

- `Turn` — the user's message, session id, and any attached metadata.
- `IntentAnalysis` — `intent`, `confidence`, `entities`,
  `rewritten_query`, `needs_clarification`.
- `ClarificationRequest` — `needed`, `message`, `reason`.
- `RetrievalRequest` / `RetrievalResult` — the retrieval payload plus
  its response, sources, and diagnostics.
- `OrchestratorResult` — the final envelope returned by
  `handle_turn()`, containing either a clarification or a retrieval.
- `TurnContext` (`docint/agents/context.py`) — per-turn context with
  session id, metadata, and a clarification counter.

### Tools

`docint/agents/tools.py` wraps the tool surface the orchestrator can
expose to LLM-backed understanding agents (e.g. for structured
intent analysis). New tools should be added here and registered with
the contextual understanding agent.

## RAG engine

`docint/core/rag.py` is the workhorse. The `RAG` class encapsulates:

- **Qdrant client management** — `list_collections()`,
  `select_collection()`, `delete_collection()`.
- **Index construction** — `create_index()` builds a
  `VectorStoreIndex` backed by the `SQLiteKVStore` docstore
  (`docint/core/storage/sqlite_kvstore.py`).
- **Query engine construction** — `create_query_engine()` attaches the
  reranker, postprocessors, and response synthesiser.
- **Stateless query** — `run_query(prompt, expanded_query=...,
  metadata_filters=..., vector_store_kwargs=...)` retrieves with
  `expanded_query` (the prompt itself when omitted), answers `prompt`, and
  returns a `dict` with `response`, `sources`, `retrieval_query`,
  `coverage_unit`, and `retrieval_mode`.
- **Session chat** — `chat(...)` proxies to
  `SessionManager.chat()` (`docint/core/state/session_manager.py`).
- **Streaming chat** — `stream_chat(...)` yields token-level events
  for SSE streaming.
- **NER queries** — `get_collection_ner()`.
- **Summarisation** — `build_tree_summary()` drives
  `/summarize` with the knobs from
  [`SummaryConfig`](configuration.md#summarisation--summaryconfig).

## Retrieval modes

`RetrievalConfig` (see [configuration.md](configuration.md#retrieval--retrievalconfig))
controls the vector store query mode used by the query engine:

| Mode | Description |
|---|---|
| `auto`    | Default — the engine picks dense or hybrid based on collection capability. |
| `default` | Pure dense retrieval. |
| `sparse`  | Sparse-only retrieval using the learned sparse model. |
| `hybrid`  | Dense + sparse fusion with `RETRIEVAL_HYBRID_ALPHA` as the weight. |
| `mmr`     | Maximal marginal relevance — dense with redundancy penalty. |

Top-K values are split across retrieval types:

- `RETRIEVE_TOP_K` — dense top-K.
- `RETRIEVAL_SPARSE_TOP_K` — sparse top-K.
- `RETRIEVAL_HYBRID_TOP_K` — final depth after fusion.

## Metadata filters

Metadata filters come in on the `/query` payload as
`MetadataFilterIn` objects and are translated by
`docint/core/retrieval_filters.py`:

- `build_metadata_filters()` produces LlamaIndex-native filter objects
  applied at the query engine level.
- `build_qdrant_filter()` produces a Qdrant-native filter that is
  passed through `vector_store_kwargs` so Qdrant short-circuits the
  candidate list server-side.

Supported operators (`MetadataFilterIn.operator`): `eq`, `neq`, `gt`,
`gte`, `lt`, `lte`, `in`, `contains`, `mime_match`, `date_after`,
`date_on_or_after`, `date_before`, `date_on_or_before`.

A filter targets either a single `field` or several `fields`; when several are
given the rule matches if any of them matches. The SPA uses this to apply one
date bound to both `reference_metadata.timestamp` and
`reference_metadata.posting_timestamp`.

Date, `contains`, and non-numeric range bounds are carried **only** by
`build_qdrant_filter()`. `build_metadata_filters()` deliberately compiles them
to nothing: `QdrantVectorStore` turns a date bound into `Range(gte=<ISO
string>)` whose bounds are floats, and raises `NotImplementedError` for
`FilterOperator.CONTAINS`. Since `vector_store_kwargs["qdrant_filters"]`
overrides the LlamaIndex filters inside `QdrantVectorStore.query`, the native
filter is the one that executes.

**Topic rules select text only.** A rule asking for a topic (`docint_topic`
`eq` `<run_id>:<topic_id>`, see [topics.md](topics.md#payload-keys-and-indexes))
matches chunks of the main collection only: the points of the
`{collection}_images` companion carry no topic keys. Under one, the image lane
of an `all` answer finds nothing, a `visual` turn finds no evidence, and a
search returns no image hits. The SPA's topic focus is therefore left off
visual turns.

A rule naming a topic key, whatever its operator, also keeps the answer to the
chunks it matched: the chain leaves out parent-context expansion and
link-following, as a scoped turn does (see [Scoped answering](#scoped-answering)).
A topic belongs to each fine chunk alone, while a coarse parent spans chunks of
several topics and a posting's siblings carry their own, so either step would
hand the model passages the rule never matched. Coarse parents still stay out
of retrieval.

## Scoped answering

When a session carries a search scope (`PUT /sessions/{id}/scope`), the read
path changes shape: `build_query_engine(scoped_node_ids=...)` swaps in
`_ScopedRetriever`, which fetches exactly those points by id and returns them in
the scope's own order. There is no vector query, no rerank and no inference
beyond generation.

Swapping the *retriever* rather than hand-building a prompt is deliberate:
citation numbering, source normalization, the report-builder controls and the
Inspector links are all driven by the node set, so they keep working unchanged.

The scoped engine **drops every ranking postprocessor**. Parent-context
expansion and link-following would silently widen a hand-picked set; the social
diversity cap and the image relevance floor would silently narrow it; reranking
would spend an inference call reordering a set the user already chose. Only
`CitationNumberingPostprocessor`, which merely numbers, survives.

`RAG.measure_scope()` sizes a candidate selection against the same
`usable_tokens` figure the parent-context packer works from, so the budget the
API enforces and the budget retrieval assumes cannot drift apart.

An agent turn fetches the pinned chunks through the same scoped engine and
answers from them in one round that offers no tools (see
[Pinned scope](#pinned-scope)).

## Reranking

Candidates retrieved from Qdrant are reranked by
`VLLMRerankPostprocessor` (`rag.py`). Reranking is **always a remote
call** on every provider — there is no local fallback model. The
postprocessor POSTs to `{RERANK_API_BASE}/rerank` in the Jina shape
(`{model, query, documents, top_n}`) and maps the returned order back
onto the nodes. Gates:

- `RERANK_MODEL` — model identifier (default
  `BAAI/bge-reranker-v2-m3`, `env_cfg.py:1069`).
- `RERANK_API_BASE` / `RERANK_API_KEY` / `RERANK_TIMEOUT` — endpoint,
  Bearer token and per-request timeout; each inherits the matching
  `OPENAI_*` setting when unset. See
  [configuration.md](configuration.md) for the full table.

Reranking is **fail-soft**: a transport failure degrades to the order
the retriever returned rather than failing the query. With the image lane
running that is the text and image hits fused by rank (see
[Image retrieval lane](#image-retrieval-lane)), so the cut to the top-n
keeps each lane's best hits. The outcome is stamped on each returned node
(`docint_rerank_applied`, `docint_rerank_error`) so `/query` responses
report whether the rerank actually ran; a query with no text to rank
against is stamped the same way, with the error `empty_query`. Each failed
call (unreachable endpoint, HTTP error, malformed payload) is also counted
in `docint_rerank_failures_total`, exported on `GET /metrics`, and logged
as a warning. The image re-score makes its own rerank call, which counts and
logs the same way when it fails but leaves a turn's `rerank` field alone.
The reranker is wrapped in `LazyRerankerPostprocessor`, which defers client
construction and its healthcheck to the first query — building a query
engine for warmup or introspection does not pay that cost.

## Parent-context expansion

`ParentContextPostprocessor` (implemented in `rag.py`) takes a
fine-grained chunk hit and pulls in its coarse parent node for more
context in the final prompt. It is enabled by
`PARENT_CONTEXT_RETRIEVAL_ENABLED=true` and requires
`HIERARCHICAL_CHUNKING_ENABLED=true` at ingest time. It is left out of a
turn whose filters name a topic key (see
[Topic rules select text only](#metadata-filters)).

## Source diversity

`SocialSourceDiversityPostprocessor` caps the number of consecutive
chunks returned from the same social/table row source, defaulting to
`2` per bucket (`SOCIAL_SOURCE_DIVERSITY_LIMIT`, clamped to a minimum
of `1`). It keeps row-heavy collections balanced across documents in
the chat/retrieval path.

`CustomImageSourcePostprocessor` filters and reranks image-vector
matches when the active collection carries an image sibling
(`{collection}_images`).

## Image retrieval lane

Images are ordinary sources. A stored image — a standalone file, a figure
embedded in a PDF, a video keyframe — is retrieved by CLIP, ranked against the
text chunks by the same reranker on the same scale, shown to the model as part
of the evidence, numbered like any other citation, and quotable in the
collection summary alongside its document's text.

What the model sees of an image is what was stored for it at ingest time: its
caption and tags, and — where a document OCR model is configured — the text
printed *inside* it (see
[ingestion.md](ingestion.md#images--imagespy)). Under the `all` and
`documents` targets no pixels are sent at query time and no vision call
happens on the chat path; the `visual` target is the exception and attaches
the stored thumbnails itself (see [Retrieval targets](#retrieval-targets)).

Settings that shape the lane:

- `IMAGE_RETRIEVE_TOP_K` (default `5`) — how many CLIP candidates enter the
  ranking. They then compete with text chunks for the answer's source slots;
  a query with no relevant imagery spends none of them.
- `IMAGE_OCR_ENABLED` (on when `OCR_MODEL` is set) — read the text inside
  images. `KEYFRAME_OCR_ENABLED` (default off) extends that to video
  keyframes, where usually only slides carry text.
- `IMAGE_RERANK_MIN_SCORE` (default `0.05`) — the reranker score an image
  caption must reach. The floor sits on the reranker, never on raw CLIP
  similarity, which is not comparable across queries: an unrelated query and a
  matching one both land in the same narrow CLIP band. A reranker asks whether
  a caption *answers* the query, so a question about the imagery scores even a
  relevant image far below a caption-shaped query: 0.0044–0.0065 measured,
  against the floor's 0.05. That is why the floor alone drops such images, and
  why they get the second look below. Raise the floor if unrelated images still
  appear. It applies to the `all` target only — see the visual target below.
- `IMAGE_RESCORE_ENABLED` (default `true`), `IMAGE_RESCORE_MIN_SCORE` (default
  `0.02`) and `IMAGE_RESCORE_TIMEOUT` (default `10`, seconds) — the second look
  for a sub-floor image, described below.

**The lanes reach the rerank fused.** Text and image hits are handed to the
rerank as one list, fused by reciprocal rank over each lane's own order: each
lane's best hit leads, and a tie goes to the text hit. Rank decides because the
raw scores — text similarity and CLIP cosine — are not on one scale. A healthy
reranker re-scores the whole list and ignores that order. It matters when the
rerank fails: stacking one lane behind the other would let the cut to the top-n
remove a whole modality.

**If the rerank endpoint is down, the floor stands down.** A failed rerank hands
the nodes back with their retrieval scores, and an image's CLIP cosine is not on
the reranker's scale, so measuring it against `IMAGE_RERANK_MIN_SCORE` says
nothing about relevance: CLIP cosines sit in a ~0.20–0.30 band whatever the
query, so every one would clear the default floor, and a floor raised above the
band would drop them all. The stamp on the nodes (`docint_rerank_applied=false`)
tells the floor so, and so does a set with no scores at all. No image is gated
or re-scored then; the set is only cut to the top-n, in its fused order. The cut
is what matters here: with the text hits stacked ahead of the images it removes
the images, and in the fused order it leaves each lane its best hits instead of
the answer shipping text alone. The response reports the turn as
`rerank.applied: false`.

**A sub-floor image inside the cut gets one second look.** While the rerank is
healthy, an image under the floor that would still land inside the top-n —
counting every node kept, or already waiting for this look, ahead of it — is
re-scored against a description of the query instead of the query itself. The
chat model (`TEXT_MODEL`) writes the description in `RESPONSE_LANGUAGE`: one
line listing the visible cues the question needs (and the kind of shot, indoors
or outdoors, when it matters), each with its usual alternatives rather than a
guessed answer, and with people described by what is visible, never by name
(`prompts/{en,de}/image_rescore_description.txt`). The candidates' captions are
then reranked once against it, and an image reaching `IMAGE_RESCORE_MIN_SCORE`
is kept at the position and with the score it already had. An image the cut
would remove anyway is never a candidate, so a turn with none makes no extra
call, and the `visual` target, which applies no floor, never re-scores.

The description is a chat call that runs before the answer's first token, so it
has its own deadline, `IMAGE_RESCORE_TIMEOUT`, and a single attempt rather than
the chat client's timeout and retries. It also asks for no reasoning whatever
`OPENAI_ENABLE_THINKING` says (no `reasoning_effort`, and on
`INFERENCE_PROVIDER=vllm` `chat_template_kwargs.enable_thinking` sent as
`false`), because a model that thought first could spend the whole deadline.
Like the rest of the lane it fails soft: no description, a failed rerank
(counted as described under [Reranking](#reranking)) or any other error drops
the sub-floor images exactly as the floor alone would, and never fails the
turn. Successful descriptions are cached per query, language, model and user,
so an identical query from the same user costs only the second rerank; no
user's question is another's cache hit. At `LOG_LEVEL=DEBUG` each
re-score that completes logs one counts-only line, `Image re-score |
candidates=… rescued=… elapsed_ms=…`, never the query or the description.

Measured with a local reranker (eight descriptions against nine captions), the
true matches that cleared `0.02` scored 0.039–0.86 against their description,
the true matches that did not 0.0003–0.0119, and the strongest non-match 0.0072.
The re-score rescues some question-phrased misses and admitted no measured
non-match; a true match under the re-score floor still drops, as it would
without the re-score. In a live replay the model-written description rescued
the right keyframe for person and weather questions (0.03–0.18) while
unrelated captions stayed below 0.02. The figures come from small runs on a
local reranker; raise `IMAGE_RESCORE_MIN_SCORE` if unrelated images are
rescued.

Full defaults and rationale:
[configuration.md](configuration.md#image-ingestion--imageingestionconfig).

## Retrieval targets

A turn carries a **retrieval target** saying which evidence may answer it,
sent as `retrieval_target` on `/query` and `/stream_query` and echoed back on
the response and the final SSE frame. It is a separate field from
`retrieval_mode`, which is session routing on the request (`session` /
`stateless`) and a different vocabulary on the response (`scoped`,
`agent`, `rewrite_*`).

| Target | Retrieves | Chain |
|---|---|---|
| `all` (default) | Text chunks and image captions, fused | The full postprocessor chain |
| `documents` | Text chunks only | The full chain, image lane never built |
| `visual` | The `_images` companion only | Rerank, numbering |

A pinned scope outranks the target: hand-picked chunks are hand-picked
whatever the target says.

Each stored turn records the target it answered under, and the assistant entry
in `GET /sessions/{id}/history` returns it, so a reloaded chat can still say what
drew each answer. A scoped turn records none, for the reason above, and turns
stored before the field existed have none either; the SPA shows nothing for
either.

**The visual target applies no relevance floor.** `IMAGE_RERANK_MIN_SCORE`
protects a *text* answer from a merely-nearest image, and its threshold sits on
a cross-encoder score answering "does this passage answer this question". A
question about the imagery — "what is shown in the documents?", the shape this
target invites — scores the correct image in the same band as an unrelated one,
so the floor emptied the evidence set and the turn answered from nothing. Here
the rerank's top-n already bounds the set, and the model is shown the pixels, so
it can say that none of the images shows the thing asked about.

**The visual target retrieves in two lanes.** CLIP similarity finds imagery
whose caption never names the thing asked about, and a keyword pass over the
companion's indexed caption/tag/OCR text finds the literal terms CLIP's
English-only text tower is weak at. The keyword pass runs on the *original*
query (the stored text is in the corpus's own language) and requires half its
keywords rather than all of them — a question carries more words than a
one-line caption can hold. The two rankings are fused by reciprocal rank, and
either lane failing degrades the turn rather than ending it: a dead CLIP
endpoint leaves keyword-only, a rejected scroll leaves CLIP-only.

**It answers from the pictures, not only their captions.** After ranking, the
stored 768px thumbnails of the top sources (`VISUAL_ANSWER_MAX_IMAGES`,
default 6) are attached to the same synthesis call as image parts, with a
legend tying each to its citation number. The context window is shortened by
what they cost, so the captions still fit beside them. The visual target is the
only one on which a chat turn sends pixels; an agent turn attaches them round by
round instead (see [Visual target](#visual-target)). When the thumbnails cannot be
fetched the answer is written from the captions alone and reports
`visual: {"images_attached": 0}` — a degraded turn the SPA flags rather than
presenting as an ordinary one.

**A model that refuses the pictures degrades the same way.** The inference
endpoint caps how many images one prompt may carry (vLLM's
`--limit-mm-per-prompt`, `CHAT_LIMIT_MM_PER_PROMPT` on the vllm-service chat
container) and knows nothing of `VISUAL_ANSWER_MAX_IMAGES`, so the two can
disagree on any deployment. When the call is refused, the turn is answered
from the captions and reports `images_attached: 0` rather than failing. Set
the two knobs to agree — raise the endpoint's limit to answer from several
pictures at once, or lower `VISUAL_ANSWER_MAX_IMAGES` to what it accepts, so
the model actually sees the evidence it is citing.

**Its postprocessor chain is shorter, and deliberately.** Parent-context
expansion reads a docstore that holds no companion nodes; the social
diversity cap would collapse a clip's consecutive keyframes, which is the
opposite of what a "when does X appear" question needs; and link-following
would pull posting prose into a set that is meant to be imagery.

**Filters reach the companion collection itself.** Request filters used to
apply in memory, after the top-k cut, so a clip or time-range rule usually
left no imagery at all; the compiled Qdrant filter is now handed to the
companion, which applies it before ranking. This fixes the `all` target too.
The SPA's visual presets (kind of imagery, clip name, time range) compile to
`source_type`, `source_file` and `keyframe_time_sec` rules, and the
companion's indexes for those keys are created at ingest and backported on
the first visual query.

## What a plain lookup retrieves with

A session lookup retrieves with the history-resolved rewrite but is asked the
user's own words, with the rewrite on a labelled line beneath them when it adds
any (`question_block` in `docint/agents/turn/history.py`). A follow-up such as
"Are those all?" is therefore answered as asked. A stateless query has no
rewrite: it retrieves with the question and is asked the question alone.

Nothing is appended to a query before retrieval. The entity graph built from
the NER metadata (`docint/core/ner.py`) feeds the Analysis NER **Graph** view
only.

## Response validation

When `RESPONSE_VALIDATION_ENABLED=true`, the orchestrator attaches a
`ResultValidationResponseAgent`. If no sources were retrieved, and the turn
made no keyword check with a known count, validation short-circuits with
`validation_mismatch=true` and a reason of "Answer produced without retrieved
sources." Otherwise, it asks the text LLM two questions:

1. Does the answer match the retrieved sources?
2. Do the sources actually contain the answer?

When building the validation prompt, the agent includes retrieval context
such as the retrieval query (if rewritten), the detected intent, and the
tool used.

The source bodies in that prompt share one character budget
(`RESPONSE_VALIDATION_SOURCE_BUDGET_CHARS`, default 48000) allocated
shortest-first, with each source's unused share passed on to the longer
ones. This matters for correctness, not just cost: the generator answers
from whole chunks, so a validator shown only the head of each chunk reports
everything drawn from further in as a hallucination. Sources that still do
not fit are cut with an inline `[... N of M characters not shown ...]`
marker, and a localized note (`prompts/{en,de}/response_validator_truncation.txt`)
tells the validator to judge only visible contradictions.

If the LLM answers "no" to either question, `validation_mismatch=true`
is set on the `QueryOut` / `AgentChatOut` payload and `validation_reason`
carries the LLM's explanation. The frontend surfaces this as a warning banner.

An agent turn is validated by its answer mode (see
[Answer, validation and storage](#answer-validation-and-storage)).

## Corrective retry

A rejected answer that is *also* weak — empty, under 40 characters, or a
refusal (`is_weak_answer` in `agents/orchestrator.py`) — gets one automatic
second attempt when `CORRECTIVE_RETRY_ENABLED=true`. A statement about the
evidence itself ("evidence is insufficient", "keine Belege") makes an answer a
refusal wherever it appears. A missing-detail statement ("does not mention",
"geht nicht hervor", "keine Angaben") does so only when the answer is nothing
but such statements: it cites no source, and setting those sentences aside
leaves under 40 characters. `QueryReformulationAgent`
(`agents/reformulation.py`, prompt `prompts/{en,de}/reformulate_retrieval.txt`)
turns the original question, the failed retrieval query, and the validator's
reason into a fresh retrieval query; the turn is re-retrieved, re-generated,
and re-validated against the **original** question. The cap is one attempt and
it is structural — there is no loop.

Both chat paths run it:

- **`/agent/chat`** — inside `AgentOrchestrator.handle_turn`, between
  validation and the existing weak-answer clarification fallback. A retry that
  is still weak and mismatched falls through to that same fallback. The
  response carries `retried` / `retry_query`.
- **`/stream_query`** — after the first answer has streamed and been
  validated. The retry is announced with its own SSE frame
  (`{"retry": {"query": ...}}`) *before* the replacement streams, so the SPA
  discards the rejected answer on arrival rather than swapping it silently at
  the end; the final envelope carries `retried` / `retry_query`, and both are
  persisted on the turn so a reloaded session still names the retry. The
  second pass retrieves with the reformulation, which it never rewrites again,
  and is asked the user's own words, the reformulation on a labelled line
  beneath them.

The gate is deliberately narrow. A mismatched but substantive answer is kept —
discarding it to chase a better one trades a real answer for a coin flip. That
includes an answer that flags the one detail it lacks ("the log does not
mention the captain's name"). A
scoped turn is skipped entirely, since it runs no retrieval for a new query to
change, and so is an agent turn: it wrote its own searches, and a plain second
pass would overwrite its stored row. A turn an agent turn handed to the plain
path because tools were refused retries as any plain lookup does, and keeps the
trail that says why.
And the second attempt overwrites the first attempt's turn
(`replace_turn_idx`) instead of appending, so one user message stays one turn.

Failures degrade rather than escalate: no reformulation available, or a second
pass that dies mid-stream, leaves the first answer as the delivered result —
a retry never turns a delivered answer into an error.

The cost is up to three extra LLM round-trips (reformulate, regenerate,
re-validate) inside the one request, so a turn that triggers a retry is
noticeably slower than one that does not.

## Agent turns

Every chat turn on `/query` and `/stream_query`, session or stateless, is
answered by an agent loop when the deployment can run one
(`docint/agents/turn/`). The model reads the conversation and the message,
calls tools to search the collection, reads every reply, and goes again until
it answers. Its last reply, the one that calls no tool, is the answer. A later
round's answer streams as it is written. The first round's goes out once it is
complete, and is asked again first if it looked nothing up (see
[The loop](#the-loop)). The plain path described above answers instead when agent
turns are off or cannot run, and a turn falls back to it as long as nothing has
been shown (see [Fallback to the plain path](#fallback-to-the-plain-path)). The
legacy `/agent/chat*` endpoints keep the orchestrator's plain path.

### When a turn is an agent turn

The API asks for an agent turn (`_agent_turn_allowed` in `core/api.py`) when
all of these hold:

- a text model is configured;
- `AGENT_TURNS_ENABLED` is on, which is the default;
- the resolved context window is at least 8192 tokens
  (`agents/assessment/gate.py`). Below that, agent turns stay off, with one
  warning per window size naming `OPENAI_CTX_WINDOW`;
- no rejection of tools is cached for the request's reasoning flag (see
  [When the endpoint refuses tools](#when-the-endpoint-refuses-tools)).

Every retrieval target may run one. If the check itself fails, the turn is
answered on the plain path. The corrective retry's second pass is always a
plain lookup.

`RAG.agent_turn` then builds the turn. It measures four parts:

- the system prompt: `agent_system.txt`, filled with
  - the target's tools guide (`agent_tools_{all,documents,visual}.txt`);
  - where `keyword` is offered, its line (`agent_tools_keyword.txt`), and the
    fields line (`agent_tools_keyword_fields.txt`) when it offers more than
    the text;
  - where `topics` is offered, its line (`agent_tools_topics.txt`), after the
    keyword lines;
  - where `run_python` is offered, its line (`agent_tools_python.txt`), the
    last of the tool lines;
  - the assessment rule while `ASSESSMENT_ENABLED` is on;
  - the conversation's summary block;
- the offered tool schemas;
- the recent exchanges;
- the message.

The room for tool replies is what these leave of the window, less a 5% margin
and the answer's reserve: 1024 tokens, or 3072 when reasoning is on. With less
than 1500 tokens of room no turn is built, and the plain path answers. One
warning gives the numbers. If `run_python` is offered and the room is under
1500, the turn is first built again without it, then likewise without `topics`
(see [Topics](#topics)). If `keyword`
is offered and the room is still under 1500, the turn is built again with
`keyword` on the text alone, then without it (see
[Keyword checks](#keyword-checks)).

### The loop

Each round is one streamed model call, offered the turn's tools with
`tool_choice: "auto"`.

- **A round that calls tools** has every call answered, as a `tool` message
  under the call's id, and the model goes again. Arguments that are not a
  JSON object are echoed back as `{}`, so a chat template that parses earlier
  calls never meets them.
- **A round that calls none** is the answer.
- **A round's text is provisional.** It is held until 120 visible characters
  have arrived with no tool call begun, then streamed. If the round still ends
  in calls, or breaks off, a `note` step tells the client to withdraw what was
  streamed. The note carries that text, cut to 500 characters, and the next
  tokens begin a fresh answer.
- **The first round is held whole.** None of its text streams before it ends.
  Text it wrote before its calls becomes its note without ever showing as
  answer text, and an answer goes out once it is complete. Held so, the first
  round can be asked again, once per turn, for one of two causes below.
- **A first round that looks nothing up is asked again.** If the first round
  calls no tool, its reply is dropped unseen, its reasoning with it. The search
  note (`agent_search_first.txt`) is joined to the user's message, and the
  round runs once more. The note asks the model to look up what its answer
  relies on, including any phrase or name the user just gave, and to cite the
  passages. Its cost counts against the room for tool replies. One INFO line,
  with no text, says the round was asked again.
- **A first round that breaks off is asked again.** If the first round breaks
  off after its first chunk, it has shown nothing, so it is sent once more as
  it was, with no search note: the break-off is not about searching. One
  warning gives the error's type.
- **The second try runs under the first round's rules.** A turn gets one, for
  either cause. It is no tool round, but it is a model call. The limits are
  checked before it, the search note's cost included, so a turn whose first
  round used up the time, or whose room cannot hold the search note as well,
  answers at once. The second try waits for a model slot as the first round
  does. It fails as the first round does, except that a refusal of it never
  reads as the endpoint taking no tools; a second break-off before it shows
  anything fails the turn. It streams as later rounds do, so text it shows
  before breaking off is withdrawn by its note like any later round's. If it
  calls no tool either, its reply is the answer. A pinned scope offers no tools
  and is never asked again.
- **An answer no call has led to carries the final note alone.** Until a
  round's calls are in the transcript, nothing has answered the search note,
  and it asks for a search the answer round cannot make. An answer forced
  before the second try, or after the second try broke off or had its calls
  withdrawn, is therefore sent the user's message without the search note.
- **Reasoning is never streamed as the answer.** Think blocks, and a reasoning
  field the endpoint sends apart from the content, are kept for the response's
  `reasoning` field, every round's in order.
- **Every round runs on the request's model.** The reasoning toggle picks it,
  and it makes one attempt per call, whatever `OPENAI_MAX_RETRIES` says,
  because the loop's time budget and slots assume one.
- **Model calls share a bound.** A process runs at most eight agent-turn model
  calls at once. A tool round waits up to five seconds for a slot, never longer
  than the time left. The answer of a turn that has shown something waits up
  to the time left, and at least five seconds.
- **Calls run at once.** A round's calls run together, up to
  `AGENT_MAX_CALLS_PER_ROUND`. They share the process-wide eight search slots,
  run in a copy of the request's context, and are numbered in call order.
  Calls past the limit are answered "not run".

When a limit is reached, the model answers in one more round. That round
sends the same conversation, with the final note (`agent_final.txt`) joined to
the last user message, so a strict chat template never sees two user messages
in a row. The tools stay declared, with `tool_choice: "none"`. The final note
asks the model to say what is missing when the passages do not answer. An
evaluation or opinion question still gets its source-backed part, then the
model's own assessment in the form the rules give, where they ask for one.

An endpoint that ignores `tool_choice` may still answer that round with tool
calls and no text. The round is then sent once more with no tools declared,
neither `tools` nor `tool_choice`, and its reply is the answer. Only if that
reply is empty too is the answer left empty. One warning, with the number of
calls, says the round was sent again.

### Tools offered

| Target | Tools |
|---|---|
| `documents` | `search`, `keyword`, `topics`, `run_python`, `read` |
| `visual` | `search_images`, `keyframes`, `read` |
| `all` | `search`, `search_images`, `keyframes`, `keyword`, `topics`, `run_python`, `read` |

`keyword` is offered only where the collection's indexes allow it (see
[Keyword checks](#keyword-checks)), and `topics` only where the collection has
an active topic run with topics (see [Topics](#topics)).

- **`search(query)`** retrieves through the turn's own engine, so the request's
  filters, rerank and parent-context expansion apply as on a lookup, and under
  a topic rule parent context and link-following are left out as there. Every
  retrieved child of a section is kept (`AgentSearchQuery`). The engine gets
  the model's query verbatim. A sub-floor image gets no description re-score
  here: the agent searches pictures with its own image tools.
- **`search_images(description)`** runs the visual target's chain over the
  `{collection}_images` companion, under the request's filters: CLIP and the
  keyword lane fused, then reranked against the description, with no relevance
  floor. The description names visible cues, never a guessed answer.
- **`keyframes(file, index)`** shows one clip's frames in time order, labelled
  `#n @ mm:ss`. A clip of up to eight frames shows them all; a longer one shows
  eight evenly spaced, its first and last among them, with the total. `file` is
  the clip's file name or the number of a passage from the clip, and `index`
  opens one frame. A file name that two clips share is answered with a way to
  name each, never with a merged list.
- **`keyword(words[, field])`** counts the indexed chunks that contain every
  word, exactly over what was checked, and shows the best new ones (see
  [Keyword checks](#keyword-checks)).
- **`topics([topic])`** lists the active topic run's topics with their sizes
  and shares, or shows one topic's chunks nearest its centre (see
  [Topics](#topics)).
- **`run_python(code[, passages, title])`** runs the model's Python on the
  passages shown so far, in workbench's sandbox (see
  [Python on the evidence](#python-on-the-evidence)). Offered on a turn stored
  in a session while workbench answers discovery, never on a scoped or visual
  turn; the first tool given up when the room for tool replies is short.
- **`read(n)`** shows passage `[n]` again, as much of it as one reply holds.

A reply numbers only what it shows:

- a passage new to the turn is shown under the number the answer cites it by
  (its `citation_index:` line);
- a passage shown before is named by its number ("Also matched, shown
  before: [1]");
- a passage that grew is named with a note that `read(n)` shows its new text;
- matching passages that did not fit are counted, with a hint to search again
  with narrower words.

A call made before is answered from memory and never run again; a `read` only
while its passage is unchanged and its reply not cleared to make room (see
[Making room](#making-room)). A call is the same call when it names the same
tool and its arguments are equal, compared on one line and case-folded. A tool
may key its own repeats instead (`recall_key`): `keyword` keys a call by its
field and the index tokens or exact values of its words, and `keyframes` by its
clip as the listing matches it, the file name exactly (case and inner spaces
kept) or the passage number, together with the frame asked for. A reply answered from
memory names the passages the first call showed and admits none. It is never
informative (see [Limits and reasons](#limits-and-reasons)). A call to a tool
the turn does not offer, or with arguments that will not do, gets an error reply
saying what to send instead.

A reply holds at most 3000 characters, and each passage's text at most 900;
with reasoning on, 2000 and 700. A header shows whole up to 500 characters;
past that it keeps its citation line and 240 characters of the rest. The model
reads passages through an agent view. That view cuts metadata strings to 200
characters, and leads a social row's header with its file and who wrote it.

### Keyword checks

`keyword(words[, field])` counts the indexed chunks that contain every word, in
any order, and shows the best new ones (`agents/turn/keyword.py`). It is for
exact names, numbers and ids, and for whether something is mentioned at all.
A ranked search cannot promise that: a count of 0 here is exact over what was
checked. The tool asks the model for one to three words.

**Where it is offered.** `keyword` is offered on the `all` and `documents`
targets, never on a `visual` turn or a scoped one, which offers no tools.
`RAG.agent_turn` decides it from the collection's indexes. Deciding only reads:
the keyword index's coverage, whether the `_images` companion exists, and the
payload schemas. It creates no index and does not profile the collection. A
`documents` turn reads only the main collection, never the companion.
Readiness is kept for 30 s per collection and target (`all` or `documents`),
and each check asks for it again before it counts. While this backend process
writes the collection, during an ingest or while uploaded files are still
preprocessing, no kept read is used: each turn and each check reads it afresh.
The end of such a write and a deletion drop the kept read at once. A read that
failed or found a lane uncounted is not kept, so the next turn reads again. A
change that only makes more of the collection keyword-ready, such as a new
index or a `make search-index` backfill, which runs in a process of its own, can
take up to 30 s to show; until then a stale read only withholds what has become
ready. An `ingest` CLI run on a host is another process too, and its additions
also show within 30 s. The tool is withheld, and the turn keeps its other
tools, when:

- the request's filters cannot be compiled for Qdrant, since a count would then
  cover other material than the turn searches;
- the keyword index's coverage cannot be read, for the collection or for the
  `_images` companion in scope on `all`;
- the text is not ready: it has no keyword index, or no chunk carries its
  indexed copy yet;
- anything else fails while deciding, such as the lookup of the companion;
- the context window leaves no room for it, even on the text alone. If the room
  for tool replies is under 1500 tokens with `keyword` offered on more than the
  text, the turn is first built again with `keyword` on the text alone: its
  schema takes no `field` and the system prompt names no fields. Only if that
  is still under 1500 is the turn built without the tool, its lines and its
  schema. A thinking model at the 8192-token minimum therefore keeps `keyword`
  on the text alone where a collection has every field's index ready.

A log line says why, carrying no document text or query: at DEBUG, once, the
reason (`filters`, `coverage`, `text_not_ready`, or `fault` with the exception's
type); at INFO, the room the turn had with every field when `keyword` fell back
to the text alone, and the room it had with the tool when it was withheld.

**Fields.** `field` is one of the Search panel's **Search in** options, which
search the same payload keys (see [`POST /search`](api-reference.md#post-search)):
`text`, the default, `author`, `network` and `uuid`. The text must be ready for
the tool to be offered. Another field is offered when every payload key it
searches carries the index its match needs, whatever kind of collection it is.
The schema has a `field` argument, and the system prompt names the fields, only
when more than the text is offered.

- On a collection of documents alone, `author`, `network` and `uuid` match
  nothing and count 0, as its chunks carry none of them. A transcript segment
  carries the network `nextext` and the speaker as its author.
- On `all`, the `_images` companion joins a field only when its points carry it
  (`text`, `author` and `uuid`, not `network`) and it has the same indexes.

**The match and the count.**

- Every word must occur in the same chunk, in any order. A word is matched as in
  the Search panel: case-insensitive and at the start of a word, so `measure`
  matches `measurement`. Unlike the panel, a check does not require several
  words to stand together as a phrase.
- The count is exact: a Qdrant `count`, not an estimate, within the turn's
  metadata filters, with coarse parent chunks left out. Where the companion
  joins, it also counts the companion's points, whose indexed text is an
  image's caption, tags and OCR text.
- One known excess: on `all`, a standalone image is counted twice, once in the
  main collection, which holds its caption and printed words as a document, and
  once in its companion.
- A count that fails is reported unavailable, never as 0. A check whose own
  read of the readiness finds a lane in scope uncounted, or its field no longer
  offered, reports its count unavailable too. That call is not remembered, so
  asking again runs it again.
- Chunks the keyword index does not cover are reported as not checked: text not
  yet backfilled (`make search-index`) and, on `all`, a companion without the
  field's index. The number counts the whole collection, whatever the filters,
  so it can overstate what the filtered count missed.
- A check that runs while this backend writes the collection, during an ingest
  or while uploaded files are still preprocessing, says so. Chunks the write
  has not stored yet are neither counted nor reported unchecked. A batch it
  stores while the check runs may be counted, or may be neither counted nor
  reported unchecked. A check is marked when a write was under way at any
  moment from its read of the readiness to the end of its retrieval. An index
  ensure or a deletion is not a write and never marks a check. A write by
  another process, such as an `ingest` CLI run on a host, is not seen.

**Passages.** The passages are retrieved as a search retrieves them, narrowed to
the matches by the filter that counts them: the same rerank, image floor and
parent context (none under a topic rule), every retrieved child kept. The
social diversity cap and
link-following are left out, so every passage a check adds is a match. They are
numbered, and named when shown before, as a search's are.

- On a check of the text, a hit's matches are moved to just before the word,
  with up to 80 characters of left context, so the answer shows the word and not
  the chunk's opening. A match whose opening already shows the word stays where
  it is. The word is found as the count reads it: its pieces in order, each at
  the start of a word, whatever separates them. `placebo-controlled` finds
  `placebo controlled`, and the `19` of `COVID-19` never anchors alone. The
  hits of the other fields are shown as retrieved.
- A passage the turn already holds from an earlier search, with no match of its
  own, merges with its anchored copy. Its opening then counts as matches, so the
  entry keeps what either showed.

**Refused calls.** A call the index cannot answer exactly gets an error reply
saying why, and no trail step. It is refused when:

- the words are empty or run over 100 characters (never cut: a cut last word
  would widen the match);
- no word has two or more characters, or a word is a single letter or digit,
  such as the `D` of `vitamin D`, which the index drops, so the count would
  answer for every `vitamin`;
- a word holds no letter or digit at all, such as `...`, which the index does
  not read, so it is refused as unindexable;
- the index splits a word on dots or signs into pieces and one is a single
  letter or digit: `2.5`, `U.S.`, `p<0.05`. A word whose pieces all have two or
  more characters, such as `placebo-controlled` or `COVID-19`, is not refused;
- a word holds more than 30 letters or digits in a row, the most the index
  reads;
- `field` is not an offered field, or `uuid` is given more than one word.

`uuid` matches one exact value and is never split, so a dashed id is one word.
Any other match that cannot be compiled is refused as if it gave `uuid`
several words, and one DEBUG line names the exception's type, never the words.

**Repeats and idle rounds.** A check is a repeat when it names the same field
and the same index tokens, the words as the index reads them:
`placebo-controlled`, `Placebo controlled` and `controlled placebo` are one
check. Exact values are compared as written: always on `uuid`, and on
`author` for any single word, which may be an id. One id in two cases is
therefore two checks, and so are `Alice` and `alice` on `author`, while a uuid
pasted with or without its dashes is one. A repeat is answered from memory:
the reply names the passages the first check showed, and its trail step shows
the first check's `field`, `matches`, `unchecked` and `writing` again. A check
made while the collection was being written is remembered like any other, so
asking it again in the same turn does not run it again after the write ends.

A check with a known count is informative, a 0 included, so a round holding one
is not idle although it admits no passage. A repeat is never informative, and
neither is a count that failed: either can make an idle round.

**The count in the answer.** A count is a fact about the collection, not a
source. The keyword line of the system prompt tells the model to state it
without `[n]`, and to report a 0 only as "no passage contains these words",
never as the idea being absent. The reply opens with the count
(`3 indexed chunks in the searched material contain all of these words.`).
A check made while the collection was being written adds a line next
(`The collection was being written during this check: report this count only as a count so far, since chunks still arriving were not checked and may still contain these words.`),
so that a 0 from it reads as none so far. Over a partial index, a line for the
chunks not checked follows
(`2 chunks are not in the keyword index yet, so they were not checked and may still contain these words.`),
then the passages. The count line leads, so it survives the overflow retry,
which keeps the head of each tool reply. The writing line comes second for the
same reason, and the coverage line comes after it, so a cut loses the coverage
line before the writing line. When the retry cuts a reply holding the writing
line, it leaves at least the words `The collection was being written`; in a
short reply, such as a 0 that shows no passages, the cut can fall inside the
line, so the rest of it may go. The validator is given the same counts (see
[Answer, validation and storage](#answer-validation-and-storage)).

### Topics

`topics([topic])` reads the collection's active topic run
(`agents/turn/topics.py`; the runs themselves are in [topics.md](topics.md)).
The run, its counts and its passages are read in `RAG`, which binds them to the
request's collection and filters.

**Where it is offered.** On the `all` and `documents` targets, while
`TOPICS_ENABLED` is on and the collection's active run has topics. It is
withheld from a `visual` turn, from a scoped one, which offers no tools, and
from a turn whose filters cannot be compiled for Qdrant, since its counts and
passages would then cover other material than the turn searches. It is given
up for room after `run_python`: when the room for tool replies is under 1500
tokens with `topics` offered, the turn is built again without it, before
`keyword` falls back to the text alone. Where `topics` is offered, the system
prompt ends its tools guide with the topics line (`agent_tools_topics.txt`). A
DEBUG line names why the tool was withheld (`visual`, `scoped`, `disabled`,
`filters`, `no_run`, `no_topics`, or `fault` with the exception's type), and an
INFO line gives the room when it was withheld for that.

**The listing.** `topics()` replies with a count line
(`12 topics over 4000 chunks:`), then one line per topic, largest first:
`T3 · <label> · <three keywords> · 640 chunks (16.0%)`, the label cut to 48
characters. Whole lines are shown while they fit the reply's room, and a last
line counts the rest (`+5 more topics (7.5% of chunks)`). A listing admits no
passage but is informative, so a round holding one is not idle.

- **Once per turn.** The listing is read once. A second call in the same turn
  gets `The topics are already listed above; pass topic=T<n> to read one.`,
  which tells the model nothing new and is not informative. The first listing
  stays in the transcript: making room never clears it, since it shows no
  passage.
- **Under the turn's filters**, the listing counts only the chunks they select:
  each topic's size and the total are counted within the filters, a topic with
  none of their chunks is left out, and the count line ends in
  `within the turn's filters`.

**One topic.** `topics(topic=T3)` (also `t3` or `3`) shows the topic's five
chunks nearest its centre, within the turn's filters, after a note naming it
(`T3 · <label>`). They are numbered, and named when shown before, as a search's
passages are; a reply cleared to make room keeps the note ahead of its stub. A
topic the run lacks, `-1` included, gets an error reply, and so does an
argument that is no topic id. A read is a repeat when it names the same topic,
whatever the spelling.

**The share in the answer.** A topic's size or share is a fact about the
collection, not a source. The topics line of the system prompt tells the model
to state it without `[n]` and to cite only the passages `topic=T<n>` returns.

**The trail.** The step's `action` is `topics`, with an empty `detail` for a
listing and `T<n>` for a read, whose `found` counts the passages it added. A
stored listing step adds `total`, `filtered` and `topics`: one
`[id, label, size]` per topic the listing showed. These are what the validator
is given as topic checks (see
[Answer, validation and storage](#answer-validation-and-storage)).

### Python on the evidence

`run_python` runs the model's Python on the passages shown so far, in a sandbox
with no network. It gets `passages.json` (384 KiB, texts cut to 4000 characters)
and, when the turn made such checks, `keyword_checks.json` (32 KiB) and
`topics.json` (64 KiB). It runs once per round and twice per turn, within the
shorter of `WORKBENCH_TIMEOUT` and the time left less 15 s (under 20 s nothing
is sent); the run's own limit is that less 12 s, or workbench's cap if lower.
The reply gives a head line, `stdout`, each table's shape and first five rows,
the chart names, the tail of `stderr` and the analysis's number. A run that
wrote a CSV table or a PNG chart is an analysis: two at most are stored per
turn, `stdout` cut to 16,384 characters. The validator reads each as a computed
fact, never a source: its title, the passages used, its tables' shapes and 600
characters of `stdout`, within 1600 in all.

Residual risks: those 600 characters are text the code printed, so their
structure is defused but not their prose. Stored analyses grow the session
database, by up to about 1.4 MB each, since charts are data URIs.

### Evidence and sources

The turn's evidence is the passages it carried from earlier answers, numbered
first (see [Carried evidence](#carried-evidence)), then everything its tool
replies showed, numbered in the order it was found. The windows of one section
are one passage, which keeps its number as it grows. The evidence holds at most
64 passages, or as many as a larger pinned scope holds. The answer's sources
are this evidence in number order, so the model's `[n]` is the number on the
source card.

The trail (`agent.actions`) opens with a `carried` step when the turn carried
passages, then holds one `{action, detail, found}` per note, and one per call
its tool answered. A keyword step adds `field`, `matches`, `unchecked` where
the keyword index leaves chunks out, and `writing: true` where the collection
was being written during the check. The `agent` frames in
[api-reference.md](api-reference.md#post-stream_query) say when each is absent,
and [ui-guide.md](ui-guide.md#chat-srcrouteschattsx) shows how the SPA reads
them. A call that was not answered gets its reply but no step: one skipped,
refused for room or time, failed, or carrying an argument error. Each round that
got such replies logs one INFO line naming them by tool and kind (`An agent
round's 2 of 3 tool calls got error replies: 'read' no_such_passage,
unknown_tool`), never their arguments, and never the name of a tool the turn
does not offer.

### Limits and reasons

`agent.reason` names the first cause that cut a turn short or left evidence out.
The one exception is `answer_cut`: a cut answer matters more than a limit or a
failure before it, so it replaces whatever reason stood.

| `agent.reason` | When |
|---|---|
| `round_budget` | The turn ran `AGENT_MAX_ROUNDS` tool rounds (default 6). |
| `time_budget` | `AGENT_TIME_BUDGET_S` ran out (default 120 s). Limits are checked between rounds, so an answer already streaming is never cut, and a search that outlives the time left gets a "no reply in time" reply. |
| `context_budget` | No room is left for one more full reply, even after clearing seen replies and retiring seen pictures (see [Making room](#making-room)). A round whose own calls still do not fit the room left is withdrawn, its shown text withdrawn by its note. The reason is also set when an overflow is retried once as the answer with every tool reply halved. |
| `idle` | Two rounds in a row added no passage and told the model nothing new (see below). |
| `research_failed` | Evidence may be missing; the answer is still written. A call could not be prepared, a search failed or found no search slot, or a later round failed or found no model slot. |
| `answer_cut` | The endpoint cut the answer at its length limit (`finish_reason: "length"`), so it may be incomplete. The answer is kept as written. This covers every round whose text is the answer: one answering by choice, the forced answer and its resend without tools, and a pinned round. |
| `tools_unavailable` | The endpoint refused tools, and the plain path answered (see below). |
| `no_evidence` | Found only on turns stored by the earlier assessment pipeline. |

These are protocol tokens; the SPA maps each to its own copy.

A round is idle when none of its replies admitted a passage or was informative.
A reply is informative when it told the model something about the collection
without admitting a passage, as a keyword count does, a 0 included, and as a
`read` does, which shows a passage's text. A reply answered from memory is never
informative, so reading an unchanged passage again still counts toward `idle`.

### Making room

At a small context window the room for tool replies holds only a few full
replies. Rather than stop there, the loop cuts replies the model has already
read down to stubs, then retires pictures it has already seen, and research
goes on.

- **Two triggers.** Between rounds, when the room left cannot hold one more
  full reply (with its envelope, and a search note still due), replies are
  cleared until it can; the limits are then checked again. Inside a round,
  when the room left cannot hold the round's replies at their longest (a full
  reply for each call that runs), replies are cleared for that, or else for
  the least the replies need. Only a round that cannot reach even the least is
  withdrawn.
- **What counts as seen.** A reply has been seen once a model call that began
  carried it, and so has a picture. Between rounds, that is every round before
  the one just answered, so its replies and the pictures shown after it are
  never touched there. Inside a round, the round's own model call has carried
  every round before it.
- **What is cleared.** Seen replies that showed or named passages, oldest
  first, while the room is still short. An error reply is never cleared: it
  says why a call was not answered. Neither is a reply its stub would not
  shorten.
- **Then pictures.** On the [visual target](#visual-target), only once every
  seen reply that may be cleared is cleared, the picture messages the model has
  seen are retired, oldest first, while the room is still short. Replies go
  first, since a visual answer rests on the pictures. A retired message reads
  `The pictures of [2], [5] were shown above and are no longer attached, to make room; read(n) shows one again.`
  where the pictures stood, and a `read(n)` of one of those passages shows its
  picture again (see [Visual target](#visual-target)).
- **The stub.** A cleared reply reads `Cleared to make room: this reply showed [1], [3]; read(n) shows a passage again.`,
  or `Cleared to make room: this reply showed no passages.` when it showed
  none. A keyword reply keeps its count ahead of that line, since no `read`
  shows a count again. The stub keeps the reply's role and call id.
- **A cleared read is forgotten.** A call made before is answered from memory
  (`Already called …`). Once a `read`'s reply is cleared, the same read is
  answered anew with the passage's text.
- **Priced first.** When clearing every reply that may be cleared, and
  retiring every picture that may be retired, would still leave the room
  short, nothing changes and the limit stands.
- **Restored before a forced answer.** When a limit makes the model answer,
  what making room took out is put back before it answers. The retired
  pictures come first, each where it stood, newest first, while each fits the
  room left and the prompt's cap. Then the cleared replies, newest first,
  while each fits the room still left. For either, the first that does not fit
  stops it. Pictures go first because making room took them out last: a visual
  answer rests on them. A picture message holding a picture that a `read(n)`
  already showed again stays retired, so no picture is shown twice. An answer
  the model writes by choice while some replies are stubs stands as written,
  and validation still checks the passages it cites.
- **Nothing after an overflow cut.** Once the overflow retry has cut every
  tool reply, nothing is cleared, retired or put back.

Each clearing logs one INFO line with counts only (`An agent turn cleared 2
earlier tool replies and 1 picture messages to go on, freeing 605 tokens`), and
so does each kind of restore (`An agent turn restored 1 of its 1 retired
picture messages for its answer`, `An agent turn restored 1 of its 2 cleared
tool replies for its answer`). The SPA shows neither.

### Fallback to the plain path

Until the turn has shown a step or text, these failures hand the message to the
plain path, which answers as it would without agent turns:

- the budget leaves under 1500 tokens for tool replies;
- the first call, tools declared, is refused with HTTP 400 or 422 that is not
  an overflow. The plain answer then reports
  `agent: {"steps": 0, "actions": [], "reason": "tools_unavailable", "answer": "plain"}`,
  and the stored turn keeps it;
- no model slot comes free in time;
- a pinned scope cannot be shown legibly in the room;
- the prompt overflows the context window.

Any other failure before anything was shown, such as a server error, a timeout
or the first round's second try breaking off before it showed anything, is the
turn's error, as it would be on a plain lookup. A refusal of a later call, the
second try included, is such a failure too: only the turn's first call can
show that the endpoint takes no tools.

Once a step or text is out, a failed tool call or tool round no longer ends the
turn: the model answers from what it found, with `research_failed`. What does
end it is a failure of the answer itself: the answer round failing, finding no
model slot, or overflowing once its tool replies were already cut. Its resend
without tools ends the turn in the same ways, and on any overflow. The turn
then sends one `error` frame and stores nothing. The code is `context_overflow`
for an overflow, and `generation_failed` otherwise.

### When the endpoint refuses tools

A turn's refusal can come from its own content: a message, a picture, or a
schema its chat template trips. Switching agent turns off on that would let
one request turn them off for every user. So the turn's refusal starts a probe
on the same model client, before anything is cached. The probe carries nothing
of any user or collection:

- a fixed system line and the message `ping`;
- one tool, `noop`, with no parameters, and `tool_choice: "auto"`;
- streamed, one attempt, with a 10-second timeout.

| Probe | What follows |
|---|---|
| Refused (HTTP 400 or 422, not an overflow) | The rejection is cached: for 10 minutes, turns with that reasoning flag are plain lookups. One warning names the flag and the requirement. |
| Accepted | Nothing is cached. One warning, naming the flag, says that something in that turn's own request was refused. |
| Inconclusive (a timeout, a 5xx, a 429, an unreachable endpoint) | Nothing is cached. One warning, naming the flag, says the probe could not tell. |

The cache and the probe are kept per reasoning flag, since the toggle picks
the client and an endpoint may refuse tools in one mode only. At most one probe
runs at a time per flag. A refusal that arrives during a probe, or while a
rejection is cached, probes nothing. Either way, the turn that hit the refusal
has already fallen back. The session layer also logs each refusal at INFO, with
its HTTP status.

### Pinned scope

A turn with a pinned scope answers from the pinned passages alone, in one
round that offers no tools. That round sends neither `tools` nor
`tool_choice`, and its refusal is the turn's own error, never a rejection of
tools. The passages are rendered into the user message between fence lines,
after the scope note (`agent_scope.txt`) and before the user's words, within the
turn's room. Pinned evidence is never dropped: a scope the room cannot show
legibly is answered on the plain path's scoped engine instead. The trail opens
with a `seed` step (step 0) that counts the pinned passages. The response
reports `retrieval_mode: "scoped"` and `scoped_chunk_count`. A scope outranks
the target, so no picture is shown.

### Visual target

On the `visual` target the loop shows the model the pictures themselves. After
each tool round, the passages the round admitted, showed or named that are
pictures the turn has not shown have their stored thumbnails fetched, in one
call. They are shown in one user message after the round's tool replies: a
legend (`agent_image_legend.txt`) tying each picture to its citation number,
then the images.

- A prompt carries at most `VISUAL_ANSWER_MAX_IMAGES` pictures, and no more
  than the turn's room holds. A picture costs about 600 tokens, plus its
  legend line.
- A passage counts when a reply shows it or names it by number, whether the
  round admitted it or the turn already held it: a `read(n)`, a search or
  keyframe listing that finds a held frame again and names it as shown before,
  and a repeated call answered from memory (`Already called …`) all count. Its
  picture is attached within the prompt's cap and the room left, as a
  search's new pictures are, unless the prompt carries it or it was retired
  (see below). So a picture the room or the cap kept back when a search found
  it is shown once a later round names its passage and the room and the cap
  allow, and a carried frame (see
  [Carried evidence](#carried-evidence)) that a search or keyframe listing
  finds again is shown, though the reply admitted nothing.
- Short of room, the pictures the model has seen are retired after every
  seen reply that may be cleared is cleared (see [Making room](#making-room)).
  A retired picture message becomes one line naming its passages, where it
  stood. Its pictures no longer count toward the prompt's cap, so later rounds
  may attach others.
- A picture the prompt carries is never attached twice. While the turn
  researches, a retired picture comes back only when a `read(n)` shows its
  passage, fresh or answered from memory, and the prompt's cap and the room
  left allow: it is shown in a message of
  its own after that round's replies. A search or keyframe listing that finds
  it again only names it, so the room just freed is not spent again on every
  mention. Before a forced answer, retired pictures are put back where they
  stood, as far as the room and the cap allow (see [Making room](#making-room)).
- A round that carries pictures and fails before its first event is taken as
  refusing them. The pictures still attached are taken back, and the round is
  sent once more without them. A retired picture was seen by calls that began,
  so its line stays and it still counts as shown. So does a picture a forced
  answer put back: its line returns where it stood.

The response reports `visual: {"images_attached": n}`: the pictures retired to
make room plus those still attached when the turn ended, each counted once, so
a picture retired and shown again by a read counts once. Pictures a refusal
took back are not counted, even when an earlier call carried them; retired
pictures stay counted. So `0` means that no picture was retired and none was
attached at the end. Only the visual target shows pictures; turns on `all` and
`documents` see captions.

### Answer, validation and storage

While `ASSESSMENT_ENABLED` is on (the default), the system prompt carries the
assessment rule. A question that asks for a judgement is then answered in two
parts: what the sources say, a line holding only `[[ASSESSMENT]]`, then the
model's own assessment, which may draw on general knowledge and must say so.
The rule forbids answering such a question with "the passages do not say"
alone: the answer gives what the passages show, however little, and then the
model's own assessment.

- **An assessment** is a reply carrying the sentinel: `answer_mode:
  "assessment"`, `agent.answer` `split` (or `empty` for a reply of nothing but
  the sentinel), and `evidence_chars`, the length of the source-backed part. The
  backend swaps the sentinel for a localized label (`ui_strings`
  `assessment_heading` / `assessment_disclaimer`) in the stream and in the
  stored text. History, transcripts and report exports then show the boundary
  without knowing the protocol.
- **A lookup** is any other reply: `answer_mode: "lookup"`, `agent.answer:
  "plain"`.

With the switch off, every agent turn answers as a lookup.

Validation follows the mode. An assessment is validated on its source-backed
part only, against the sources that part cites, with a note
(`response_validator_assessment.txt`) that puts the judgement out of scope. An
answer without a separate source-backed part is labelled but not validated. An
agent lookup is validated against the sources it cites, with the user's
previous message shown ahead of the question. Either way the validator sees at
most six sources: the first six when the answer cites none, or none when the
turn holds keyword checks with a known count, topic checks or analysis checks,
since such an answer rests on the checks. Agent turns never take the corrective
retry.

In both modes the validator is also given the turn's keyword checks with a
known count, as facts about the collection rather than sources: one line per
check, with its words, its field, its count and any chunks not checked, under
their own heading after any summary diagnostics. A check made while the
collection was being written ends its line in `; collection being written`,
after any chunks not checked. A failed count is left out, marked or not. Both
validator prompts accept a statement of how many indexed chunks hold some
words, a 0 included, when a listed check gives that count. A marked check
covered only the chunks stored by then, so the prompts take its count only as a
count so far: its 0 grounds a statement that none does only as none so far,
never as the words being absent. An answer that rests on checks alone, citing
no passage, is therefore validated by the model against the checks, its
relevance judged by them, rather than mismatched for having no sources or
judged against passages the search happened to find.

A turn's topic listings reach the validator the same way, as topic checks
under their own heading after the keyword checks: one line per topic a listing
showed (`- T3 "<label>": 640 of 4000 chunks (16.0%)`), ending in
`; within the turn's filters` when the listing counted under them, whole lines
within 3000 characters, matching the listing's maximum reply budget. An empty
listing supplies a check that no topic covers the counted chunks. Both
validator prompts accept a statement of how many chunks a topic holds, or of
its share, when a listed check gives that count or share. A check
marked `within the turn's filters` counted only the chunks the filters select,
so it grounds a share of those chunks, never of the whole collection. An answer
that cites no passage beside topic checks is validated against the checks, as
above.

An agent turn is stored with its `answer_mode` and its trail. It reports
`retrieval_mode: "agent"` (or `"scoped"`) and `retrieval_query: null`. Its
`Turn complete | …` log line
adds `answer=`, `steps=`, `outcome=` and `reason=`: counts and protocol tokens,
never a query, an argument or document text.

### Conversation history

An agent turn reads the conversation before its message, built before the turn
is stored (`agents/turn/history.py`). It holds:

- the last two exchanges, as real messages, or one when reasoning is on;
- the user's earlier questions, newest first;
- the newest part of the rolling summary;
- the carried list: the passages those exchanges' answers cite, one numbered
  line each (see [Carried evidence](#carried-evidence)).

All of it fits within 1300 tokens, or 750 with reasoning. Citation numbers are
dropped from earlier answers, since they number earlier sources, except the
numbers of carried passages, which are renumbered to their place in the carried
list. That list holds up to 8 passages, oldest cited first, and takes at most
200 tokens of the allowance. It claims that share before the earlier questions
and the summary do, but is listed after them. When its lines do not all fit, the
oldest give way and their markers are dropped. An earlier assessment shows its
two parts, each labelled. A stateless turn reads none.
The model writes its own searches, so an agent turn runs no history rewrite.

A plain lookup that follows an assessment (a fallback, or any turn while agent
turns are off) receives only the source-backed part of that answer as its prior
turn. The model's judgement is never restated as sourced fact.

### Carried evidence

A follow-up starts out holding the passages its earlier answers cite, so a
question such as "Are those all?" can cite the frame the last answer cited
without finding it again (`SessionManager._agent_window`,
`RAG.agent_carried_evidence`).

- **Which answers.** The exchanges the window sends as messages (see
  [Conversation history](#conversation-history)): the last two, or one with
  reasoning on. An answer's markers (`[3]`, `[3, 4]`, `[3–5]`) name its stored
  citations by position, as replay numbers them. One query reads the citations
  of the last two answered turns, even when reasoning cuts the window to one;
  only the exchanges the window sends carry passages.
- **How many.** At most 8 passages: the ones cited last, a passage cited twice
  counted once, at its latest citation. Their list takes at most 200 tokens of
  the history allowance, and when its lines do not all fit, the oldest give
  way. The newest win both cuts.
- **Where they come from.** The request's collection only, by the turn's
  target. A `documents` or `all` turn reads the main collection's docstore
  first, the only place an oversize parent section is kept, then its points.
  An `all` or `visual` turn reads the ids still missing from the
  `{collection}_images` companion, each picture built as the image tools build
  it. So a `documents` turn carries no picture, and a `visual` turn no text.
- **Filters.** The request's filter rules judge each passage by its own
  metadata. A filter on a field only a section's chunks carry, such as hate
  speech, leaves that section out: it fails closed. Filters active without
  rules carry nothing. A topic rule is judged by the topic keys stored on the
  passage's point in the main collection, since a docstore node holds none. A
  passage without topic keys, such as a picture, is judged as one without a
  topic: a rule asking for a topic drops it, a `neq` rule keeps it.
- **Loading never fails a turn.** A store or index failure carries nothing,
  with one warning naming the exception's type, and the turn goes on. One INFO
  line counts the outcome (`An agent turn carries 2 of the 3 passages its
  earlier answers cite (1 not found, 0 outside its target or filters)`), never
  an id, a label or a text.
- **The list.** The conversation block of the system prompt ends with
  `Passages the earlier answers cite, carried into this turn (read(n) shows one)`
  and one line `[n] label` per passage. The label is the passage's header as
  the model reads it, on one line, defused, at most 120 characters. An earlier
  answer keeps a marker only for a carried passage, renumbered to its line in
  the list; every other marker is dropped. The summary and the earlier
  questions carry none.
- **The turn.** The loop seeds the passages into the evidence as `[1..k]`
  before its first round, so they are the answer's first sources. The first
  model call that gets an event opens the trail with a `carried` step (step 0,
  `found` the count). A call refused before any event has shown nothing, so
  the turn still falls back to the plain path.
- **Reading one.** `read(n)` shows a carried passage, and on the
  [visual target](#visual-target) attaches its picture, as does a search or
  keyframe listing that finds a carried frame again and names it as shown
  before. A carried section counts its opening as its match, so `read(n)`
  shows its start, not the window the earlier answer cited. A search that
  finds that window again extends the passage, which keeps its number and
  shows the window.
- **What carries nothing.** A scoped turn, whose scope is the whole evidence;
  a stateless turn, which has no earlier answer; and a passage the store no
  longer holds. A turn written over an earlier one carries from the turns
  before it.

## Citation numbering

Answers refer to their evidence by number ("source 3"), and the chat window's
source cards carry the matching number. The number is assigned server-side
before generation: the last node postprocessor stamps `citation_index` onto
the snippet set the synthesizer renders, so the model reads its number instead
of counting, and the same value rides the source payload out to the SPA.

The list can have gaps: the SPA drops broken-preview duplicates from the card
list, and the surviving cards keep their original numbers rather than closing
the gap, because renumbering would break the link to the answer.

Conversations replayed from the session DB take their numbers from citation
row order, which is the order the generator saw. Answers written before this
feature still contain hand-counted ordinals that may not line up.

## Questions of a list

A question of a list (`POST /sessions/question-runs`) is answered by
`SessionManager.chat(..., independent=True, require_session=True)`: stored in
the list's chat like any turn, yet asked as if the chat held nothing before it,
so the same file asks the same questions whatever order they come in. An agent
turn reads the empty window a stateless turn reads (no exchanges, no earlier
questions, no summary, no carried passages); a plain lookup runs no history
rewrite, retrieves with the question as written and binds no prior turn; and
the validator is handed no previous message. The rolling summary still
advances, so a turn typed afterwards reads the list's questions and answers as
its history. `require_session` stores the turn only in a session that still
exists: one deleted while the question was answered raises `SessionGoneError`
rather than being written back.

## Sessions and citations

For session-aware retrieval, `SessionManager.chat()`
(`docint/core/state/session_manager.py`) handles:

- Loading or creating a `Conversation` row from SQLite
  (`docint/core/state/conversation.py`).
- Condensing the user message using a rolling summary plus the last
  few turns.
- Calling `RAG.run_query()` with the condensed question.
- Persisting a `Turn` row (`docint/core/state/turn.py`) and any
  `Citation` rows (`docint/core/state/citation.py`).

The session store URL is resolved by
[`SessionConfig`](configuration.md#sessions--sessionconfig).

## End-to-end trace

A typical `/agent/chat` request touches, in order:

1. `docint/core/api.py:5667` — validates the `AgentChatIn` payload.
2. `AgentOrchestrator.handle_turn()`
   (`docint/agents/orchestrator.py:106`).
3. `ContextualUnderstandingAgent.analyze()`
   (`docint/agents/understanding.py`) — produces an
   `IntentAnalysis`.
4. `ClarificationPolicy.evaluate()` (`docint/agents/policies.py`) —
   decides on clarification.
5. `RAGRetrievalAgent.retrieve()` → `RAG.chat()`
   (`docint/core/rag.py`).
6. `SessionManager.chat()` → `RAG.run_query()` → Qdrant + reranker +
   postprocessors.
7. `ResultValidationResponseAgent.finalize()` —
   groundedness check.
8. `AgentChatOut` marshalled and returned to the caller.

For the ingestion side of the story, see
[ingestion.md](ingestion.md).
