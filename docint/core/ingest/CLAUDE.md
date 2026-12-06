# CLAUDE.md

Design notes for `docint/core/ingest/`; the repo-wide rules are in the root `CLAUDE.md`.

- `docint/core/ingest/preprocess.py` — **Per-file preprocessing pool**: the
  one registry over two bounded executors (`INGEST_PREPROCESS_WORKERS` for
  the vision/OCR stages, `NEXTEXT_MAX_CONCURRENCY` for `media` keys — a clip
  holds its slot for a whole Nextext round trip, and one FIFO queue let a few
  hundred images uploaded first starve Nextext) that runs the
  three heavy, hash-idempotent per-file stages across files at once, keyed
  `kind#collection#hash` (**`#`, not `:`** — a collection name may contain a
  colon and the linker's key carries one inside its last component, so `#`,
  which `validate_collection_name` refuses, is the only separator a key can
  be parsed back on; `collection_of_key` is that parse and `inflight` needs
  it) — a PDF's
  page pipeline plus its figures, an image's caption/OCR/CLIP point, a clip's
  Nextext transcript plus keyframes — keyed `kind#collection#hash` so a file
  is never in flight twice. `submit` is get-or-submit, `run` is join-or-run,
  `join` waits for whoever is filling a cache, and a finished key is evicted:
  **the pool holds no results, the caches are the memory** (PDF artifacts,
  the manifest's transcript column, the `_images` companion), so a failed
  task is simply retried by the next lane that needs the file and a restart
  loses only what was in flight. Two callers feed it, and that is the whole
  design: `POST /ingest/upload` submits each file the moment it is saved
  (`INGEST_PREPROCESS_ON_UPLOAD`), and `RAG.ingest_docs` submits the whole
  batch up front (`prefetch_batch`) before the PDF lane, the social/standalone
  media passes and the image sweep join those tasks in their own order —
  which is how lanes that still read files sequentially overlap. **Never
  wait on the pool from a pool worker** (nested `run`/`run_all` deadlocks
  once every worker is waiting): `preprocess_media` runs its keyframes inline
  (`pool=None`), and the task builders import their modules lazily because
  the readers and pre-passes import this module. **A posting link is the one
  identity a hash cannot derive**, and a point the pool wrote loose has none,
  so `ImageIngestionService.ingest_image`'s cache hit re-upserts such a point
  with the linked asset's identity (`_relink_point`: stored vector, caption,
  OCR text and thumbnail reused, no model call) rather than only appending an
  `occurrences` entry — a payload-only write would leave `_node_content`,
  which retrieval rebuilds nodes from, stale. **A posting's claim also queues
  a point no NER + hate-speech pass has reached** (`enrichment: pending`): the
  pool stored it as a standalone file's, and a standalone file's analysis
  belongs to its `ImageReader` document, which a linked file never gets — so
  without the claim its words reach neither Analysis view. For the same
  reason the views decide that an image has such a document from the main
  collection itself (a point carrying its flat `image_id`), never from the
  `standalone` occurrence every pooled image keeps. The linker keys each image by
  `image-link:…:hash:posting` and `join`s the file's loose `image:` key first,
  so an upload-time task is waited on and then relinked, never replaced; a
  cached clip claimed by a posting gets `relink_keyframes` by
  `media_file_hash`. NER, hate speech, chunking, embedding and resolution are
  untouched: they still run inside the job, after the reads. **Upload-time
  work belongs to no job, so it narrates itself**: per-task lines are DEBUG,
  but the pool logs one throttled `Preprocess | collection=… done=… running=…
  queued=…` line per collection and one more when that collection drains —
  without the drain line a finished batch and a stalled one read identically,
  since either way the model calls just stop. `GET /ingest/staged` exposes the
  same counts plus what is on disk, which is what lets the SPA's staged card
  offer to finalize a batch whose browser died between upload and finalize.
  The OCR engine's failure budget is a **cooldown, never a switch**
  (`_UNRESPONSIVE_COOLDOWN_SECONDS`): one engine now serves every image of
  every run, so the old permanent `disabled` flag meant a brief upstream
  outage silently ended OCR until a restart.
- `docint/core/ingest/social_linker.py` — Reads a crawler's **`me-dossier/1` social export, and only that**: one `dossier.json` per profile folder (`account`, `postings[]` with the `comments[]` each received, `ownReactions[]`, `media[]`), found by name and checked by `schema`. **Table exports are gone** — no `postings.csv`/`media.csv` join and no `TableReader` social profiles; such a CSV now reads as a plain table. Each dossier is parsed once into three things. **(1) Row-shaped Documents**, riding `social_link_documents` like transcripts: one per posting (`type: posting`) and per received comment (`type: comment`, `anchor_text` = its post, `parent_text` = the comment `parentCommentId` names), carrying exactly the registry's `reference_metadata` keys — `uuid` is the export's own `id`, `text_id`/`author_id`/`posting_id`/`media_id` the network's `platformId` (never `uniqueId`, a crawler UUID on Facebook), `timestamp` is `publishedAt` as exported, `network` the record's own else the dossier's top-level one (where a real export names it). **A post the account reacted to is a row too** (`type: reaction`, `table.style: postings`): another profile's post is no entry of `postings[]` — the export carries it only inline as the `context` of an `ownReactions[]` entry with `rootKind: posting` — so its `uuid` is the reaction's `rootId`, the post's own id, which is what its media carry as `posting_uuid`; a reaction to an own post adds no row. **`source: "table"` + `table.{style,row_index,n_rows}` is load-bearing**: one-node-per-row parsing, `is_social_payload`/`_is_social_payload`, the collection profile and extract posting units all key on it. A row names its file by its **path within the batch** (`<profile folder>/dossier.json`), because every profile's file shares one basename and `RAG.list_documents` keys Inspector rows by filename. **(2) Media routing** — a link is explicit when either side names it (`posting.mediaIds` or `media.attachedTo.postings`; postings the same dossier carries only — its own and the posts it reacted to, which media name with `inFile: false`. Missing that second set left a liked post's media unclaimed, so they ingested as loose files with no posting metadata); still images go through `images_service.py` (CLIP), audio/video through the shared `media_transcribe.py` engine. Every artifact — image embedding, keyframe, transcript segment — carries `posting_uuid`/`posting_id`/`media_id` and the posting's `posting_*` reference fields (built from the posting row's own block, so the two cannot disagree), merged *additively* into its `reference_metadata` (a transcript segment keeps `network: nextext`/`type: transcript_segment`), **and the clip's own `source_file`/`source_path`/`media_file_hash`**: without them a keyframe names no file at all and a segment names the transient `<clip>.nextext.jsonl` it was parsed from. `file_hash` deliberately stays the *transcript's* hash — the pipeline skips a file hash it already holds, so stamping the media hash there would duplicate a whole transcript on the next re-ingest. Reading a name back out is one shared rule (`core/summary/units.py::source_file_name`). **Only the basename of `media.file` is used, looked up inside the dossier's own profile folder** — that is what keeps an absolute or `../` path from reaching outside it; a basename occurring twice there is skipped as ambiguous. Routing is guarded: if it raises, the rows and dossier claims are kept and the media go to the standalone passes. **(3) Claims** — every `dossier.json`, claimed *before* it is read so an unreadable or foreign-schema one warns and never reaches the generic JSON reader; its sibling `progress.json`; the underscore-prefixed run files in the export root (only when that root is inside the batch); linked media. **Unlinked media stay unclaimed**, so the standalone paths still ingest them. **The one inference left is the Telegram album rule** (`build_posting_album_index`/`_infer_album_posting_id`): Telegram names a photo only by its own message id and an album is N consecutive messages with the text on the *last*, so a media item no posting names attaches to the first posting in its dossier at or above its own message number (a single-photo post is distance zero). The **timestamp guard is load-bearing, not a refinement** (`SOCIAL_ALBUM_TOLERANCE_S`, default 5s): with the owning posting absent the next one along would be picked purely by message order; measured on a real export every true album member sits 0–1s from its posting while the neighbouring post is hours away. It needs a posting id of the form `<author.platformId><digits>`, which Instagram's `<post>_<account>` and Facebook's opaque ids never have, and an explicit link always wins. `SOCIAL_ALBUM_LINK_ENABLED=false` disables it. `messages[]`/`ownComments[]` and reactions to anything but a posting have no sample yet and are skipped with a warning.
- `docint/core/ingest/media_transcribe.py` — Shared per-file `MediaTranscriber` engine: hash → transcript-cache lookup (the ingest manifest) → bounded-concurrency Nextext round-trip (`NEXTEXT_MAX_CONCURRENCY`, cache misses only) → keyframes to CLIP, transcript to segment `Document`s. Used identically by `social_linker.py` (posting identity, `posting_uuid` link field) and `standalone_media.py` (file-hash identity, no link field) via the path-specific `MediaClip` dataclass; no media decoding or model inference lives here. Nextext's `keyframes.zip` carries a `manifest.json` (v1.11.0+) timing each frame; the client pairs it up and the image service stamps `keyframe_index`/`keyframe_time_sec`, which is how an extract can say when in a clip a described frame appeared. The index is Nextext's sampling position, taken **before** the near-duplicate prune, so a dropped frame never renumbers its neighbours; a missing manifest leaves frames untimed rather than guessed.
- `docint/core/ingest/standalone_media.py` — `StandaloneMediaIngestor`: the standalone audio/video pre-pass, run right after the social linker. Walks the batch tree for audio/video extensions (`MEDIA_FILETYPES`, default `DEFAULT_MEDIA_FILETYPES` in `env_cfg.py`) the linker did not already claim and routes each through `media_transcribe.py`, anchored to the media file's own content hash — no social export required. Automatic whenever `NEXTEXT_API_BASE` is set; a no-op (one-line warning) otherwise. With no posting to link to, transcripts/keyframes retrieve as independent, normally-ranked sources naming the source clip — no `posting_group` cross-modal clustering.
- **An image's own words are read, not only described** (`images_service.ingest_image` → `core/ocr`). The caption and tags say what a picture *shows*; `ocr_text` is what it *says* — the text printed inside a screenshot, a photographed letter, a slide. It is stored on the `_images` payload, put **ahead of** the caption in the node text and in `search_text`, and (for a standalone file) in the Document text that `ImageReader` contributes to the main collection, because the printed words are what a reader typed and what the reranker can match exactly rather than approximately. Gated by `IMAGE_OCR_ENABLED`, which **defaults to whether `OCR_MODEL` is set** so an unchanged stack does not start paying a call per image; keyframes need `KEYFRAME_OCR_ENABLED` on top (a clip contributes many frames, and only slides tend to carry text). Reading never raises — an image with no words is the normal case, not a failure. Applies to standalone files, social images and PDF-extracted figures alike (one code path, `ingest_image`). Pre-existing collections need a re-ingest to gain the field (no payload migration), and image points are cached by hash, so a re-run only reads images the `_images` companion has not seen.
