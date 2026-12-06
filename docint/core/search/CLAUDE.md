# CLAUDE.md

Design notes for `docint/core/search/`; the repo-wide rules are in the root `CLAUDE.md`.

- `docint/core/search/` — **Full-text keyword search** over chunk text (`POST /search`).
  `index.py` owns the `search_text` payload field and its prefix + lowercase
  text index, plus `write_search_text()` — the batched `batch_update_points`
  writer shared by the ingest hook and the `search-index` backfill, so the
  migration path is exercised by every ingest. `fulltext.py` parses keywords and
  compiles them into native Qdrant filters: one `MatchText` per keyword in
  `must`, so **all** keywords must match, in any order. The field is written
  **payload-only** — never through node metadata, which is rendered into the
  embedding input and serialized into `_node_content`, so stamping it there
  would embed each chunk's text twice and store a third copy. The lowercase
  index is **mandatory, not an optimisation**: un-indexed `MatchText` only
  case-folds ASCII, so German title-case tokens would not match their lowercase
  form. Matching is prefix-based (`Partei` finds `Parteitag`; `tag` does not),
  and coarse parent chunks are excluded — as *not-coarse* rather than *is-fine*,
  because a collection ingested without hierarchical chunking tags nothing and
  requiring `fine` would return zero hits there. No embeddings and no inference
  in the path. The package imports nothing from `core/rag.py` (the text
  extractor is injected), mirroring `core/jobs.py`. Collections ingested before
  this shipped need `make search-index` once — **only as a backport**: ingestion both writes `search_text` and ensures the payload index, so new collections are searchable with no operator step. Both are required; the field without its index is silently case-sensitive on non-ASCII text, which `/search` reports as `not_indexed` rather than pretending to work. Search covers **two lanes** — the collection's chunks and its `_images` companion, whose points carry an image's caption and tags, so a figure or video keyframe is findable by tag; hits are marked `kind` `text`/`image`, and coverage counts both, since an unindexed companion would otherwise read as complete while every image stayed unfindable. Scoping and expanding resolve across both collections. Coverage is **counted, not
  sampled**: `/search` reports `not_indexed` when no point carries the field
  and `partial` (with a `missing` count) while a backfill is incomplete, so a
  half-migrated collection can never masquerade as a complete result set.
  The SPA surfaces this as a **collapsible panel beside the chat** holding the
  query field and the hits — and *only* those. A hit is a **tile**: clicking
  anywhere on it (or Enter/Space) pins it; there is no per-hit checkbox and no
  per-hit Inspector link. Collapsed, the panel's rail is a bare open/shut
  toggle — no counts; it only tints when a scope is live, since that is the one
  state with consequences while hidden. The metadata filters and the
  retrieval-mode toggle are **not** search controls and do not live here — they
  narrow what any answer retrieves against whether or not the panel is open, so
  they hold the right edge of the Chat header row
  (`components/chat/ChatControls.tsx`). Do not move them back into the panel:
  there they read as controls over the keyword index, and stacked at its foot
  the filter panel opened straight over the retrieval control, making the pair
  behave like one control with two faces. Selected hits write the
  session's **scope**: `PUT /sessions/{id}/scope` stores the chunk ids on the
  conversation row, and while a scope is active `/query` and `/stream_query`
  answer **only** from those chunks — `build_query_engine(scoped_node_ids=)`
  swaps in `_ScopedRetriever` and drops every ranking postprocessor, because
  parent-context expansion and link-following would silently widen a
  hand-picked set while the diversity cap and relevance floor would silently
  narrow it. **The scope travels on the query request** (`scope_chunk_ids` on
  `/query` + `/stream_query`), not only on that PUT: the conversation row is
  minted by the first turn, so a selection made before it exists has nowhere to
  be written — pinning it after the answer left the first turn unscoped while
  the banner already claimed otherwise. Present ⇒ it is this turn's scope and
  is pinned to the session; absent ⇒ the stored scope still applies. Both paths
  report back what they did (`retrieval_mode: "scoped"` + `scoped_chunk_count`,
  in `/query`'s body and the final SSE frame), and the SPA flags any turn that
  asked for a scope and did not get one, so a dropped scope can never again
  pass as hand-picked evidence. An
  oversize selection is refused (422) before the stream opens, never truncated. This
  **replaced the two entity-occurrence chat query modes**, which searched the
  NER aggregate and silently returned whichever entity was most frequent rather
  than the one asked about.
  **The query matches one chosen field** (`fields.py` → `POST /search`
  `field`, default `text`). The panel's **Search in** picker
  (`SearchPanel.tsx`, `SelectMenu`) swaps the payload keys the keywords are
  compiled against: the chunk text, `author`, `network` or `uuid`
  (`SEARCH_FIELDS`) — so "everything this author wrote" is an ordinary
  search whose hits are chunks, pinnable into scope like any other. There is
  deliberately no `file_name` option: filtering by filename is what the chat
  metadata filters are for, and they accept a free-text `file_name` rule.
  **One option covers several keys, because one option is one question.**
  `author` searches the posting's own `author` and `vanity` *and* the
  `posting_author`/`posting_vanity` an image or transcript inherits from its
  parent post, so a picker entry per key is not needed — and was not wanted:
  making an investigator choose the right synonym before searching is the
  confusion the picker exists to remove. The query must be satisfied by
  **one** key (`should` over per-key `must` clauses), never assembled across
  two — otherwise a first name in `author` and a surname in an unrelated
  `vanity` would report as one hit.
  **A field can need two different matchers.** `MatchText` is full-text and
  works on strings only, but author *ids* are numeric in Qdrant, so a TEXT
  index over `author_id` indexes zero points and every id search silently
  returned nothing. Ids therefore match by exact `MatchValue`
  (`FieldSpec.value_keys`, tried in both numeric and string form via
  `value_match_forms()` since collections differ), and names by prefix. An
  id query is a single token by definition, so a multi-word query drops the
  id keys from the filter entirely. **`uuid` is value-only**: a posting's
  uuid is the sole identifier of a single posting artifact, stored on the
  posting's own node at `reference_metadata.uuid` and on every derived
  image, keyframe and transcript segment as `posting_uuid` — the same key
  pair `_fetch_posting_entity_nodes` ORs — so one exact match returns the
  post and everything hanging off it. `uuid_match_forms()` tries the pasted
  form and its dash-normalised twin, since exports write it undashed and a
  user may paste either; a value-only field given a multi-word query
  compiles to no filter, which both `search_fulltext` and
  `iter_search_matches` answer as "no hits" rather than as a scan.
  Each key needs the index its own matcher requires — TEXT for a name,
  KEYWORD for an id: `ensure_field_indexes()` creates them at ingest
  (`RAG.create_index`), `make search-index` backports them, and a lazy
  per-process `_ensure_field_indexes_once()` covers the gap. Qdrant holds
  one index per field, so a wrong-kind index is **replaced** — which covers
  both the KEYWORD indexes the former facet lane left on name keys and the
  TEXT indexes an earlier cut of this feature put on the id keys. The chat
  metadata filters' `MatchValue` conditions on these keys stay correct but
  are no longer index-accelerated (decided, not an oversight). A field
  search whose keys are not all indexed correctly reports `not_indexed`
  (`field_indexes_ready()`), never a silently case-sensitive or silently
  empty result. The `_images` companion is searched only for fields an image
  point carries (`IMAGE_LANE_FIELDS`: `text`, `author`, `uuid` — via the
  parent posting's `posting_*` keys and `posting_uuid` link). The CSV export (`GET /search/export.csv`) takes
  the same `field`; a blank `question` there exports the whole filtered
  collection (capped by `MAX_EXPORT_ROWS`), which the panel itself never
  does. This **replaced the faceted "Social" lane** (`POST
  /search/aggregate`, `SearchGroups.tsx`): investigators reached for its
  picker to filter, not to count, and a picker that only grouped left a
  typed author id matching nothing.
