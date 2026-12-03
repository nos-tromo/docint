# Document retention

Docint is an analysis platform, not a permanent store. Every document is
deleted a fixed period after it was added, and everything built from it goes
no later than it does. The rule is on by default.

| Variable | Default | Meaning |
|---|---|---|
| `DOCUMENT_RETENTION_DAYS` | `365` | Days after its ingest completed a document is deleted, `1` to `3650`. `off` deletes nothing (development only; logged as a warning). |
| `RETENTION_NOTICE_DAYS` | `30` | Days before its deletion an item is listed for its owner, `1` to `365`; also the grace a new or shorter period gives. Changing it alone moves no date. |

Any other value stops the backend at startup: a typo never deletes on a
schedule nobody chose, and never silently switches retention off.
`COLLECTION_RETENTION`, the idle-window rule this replaces, is no longer read;
a startup that still finds it set logs one warning. Every startup logs one line
saying which period is in force:

```text
Document retention | period=365d notice=30d since=2026-11-05T06:45:00+00:00
```

and records the same in the audit chain (`admin` `retention.config`, with
`period_days`, `notice_days`, `since`, `grace_until` and, after a shortening,
`in_force_days`; see [audit.md](audit.md)).

## The rule

```text
due = max(ingested + period, grace end)
```

The grace end only matters for a document the period would delete before it;
what it is depends on how the period came about (below).

- **The clock starts when the document is stored**, at the end of its ingest,
  and nothing moves it: reading, chatting with or exporting a document does
  not. There is no extension — no button, flag or admin override keeps an item
  past its date.
- **Per document, per collection.** Re-ingesting the same file into the same
  collection keeps its clock; the same file in another collection has its own.
  Once a document is deleted, a new ingest is a new document with a new clock.
- **Grace.** When retention starts — the first start of this release, or
  switching it on again after `off` — nothing is deleted for the notice period,
  so every owner sees a full notice, also for data that is already older than
  the period.
- **A changed period never deletes sooner than announced.** A longer period
  applies at once, also to what was due under the shorter one but not yet
  deleted. A shorter one gives the notice only to what it makes due sooner:
  until the notice ends, a document goes when the period in force before the
  change would have deleted it, and with the shorter period afterwards. A
  change made while an earlier notice still runs never ends that notice
  sooner, and changing the period back and forth postpones nothing.
- **The notice alone moves nothing.** A changed `RETENTION_NOTICE_DAYS` applies
  to the next change of the period and to what is listed, never to a date
  already set: the end of a running notice is stored with the period.

The rule lives in one place, `docint/core/retention.py`, so the API listing,
the operator report and the sweep can never disagree about a date.

## What counts as one document

One uploaded file, keyed by its content hash: every chunk of a PDF, a video
with its transcript segments and keyframes, a social-media export with all its
postings and their images. Images that two documents contain are kept for the
other one, and so is anything named by a hash another indexed document also
carries — a clip that is both a file of its own and a dossier's attachment is
two documents, each with its own clock.

## Where the clock lives

- **In Qdrant.** Every point of a document carries its ingest time in its
  payload (`docint_ingested_at`, seconds since the epoch; hidden from the
  embedding and the prompts), so a restored collection still knows its
  deadlines.
- **In the sessions store.** The `document_retention` table indexes each
  document (collection, owner, file hash, file name, ingested, due) for the
  notices and the sweep. The sweep repairs it from Qdrant: a document Qdrant
  holds and the index lacks gets a row, timed by its payload stamp, else the
  ingest manifest's completion time, else the moment the period took effect —
  never the time of the repair. A restore from a backup therefore never earns
  a fresh clock. A row the index has gains any hash or file name it lacks,
  never a new clock; a point that carries no file hash cannot be indexed, and
  the repair logs how many there are.
- **Documents from before this release** have no payload stamp; they take the
  manifest's completion time where the manifest has one, else the moment the
  period took effect.

## What is built from documents

Anything derived from documents is deleted no later than the earliest document
it draws on. Where docint cannot tell which documents an item draws on, the
collection's oldest document counts.

| Item | Inherits from |
|---|---|
| Chat session | the documents its answers cite; an answer without citations, an agent-answered turn (its tools may list the whole collection's topics or keywords), a scoped session or one with a topic focus counts as collection-wide |
| Report | each item's sources (a chat answer's citations, a finding's chunk); summaries, topics and the collection overview count as collection-wide |
| Stored analysis | its session: it goes with it. Its report item draws on the sources it names, and is collection-wide unless every source is named and no keyword checks or topic listings went in |
| Stored extract | collection-wide, and its own `EXTRACT_RETENTION_DAYS` if that comes first |
| Topic run | collection-wide |
| Summary and overview caches, full-text and entity data, docstore nodes, source file, pipeline artifacts | part of the document; deleted with it |

A derived item's date is set when it is made and only ever moves earlier as it
gains sources. An item with nothing to inherit from — built in a collection
without indexed documents, or a chat or report from an older release tied to
no collection — goes one period after it was dated.

**When the period changes**, document dates are recomputed under the new one.
A shorter period moves every chat's and report's date forward by the
difference to the period recorded before (never inside the notice it gives); extracts
and topic runs go with the collection's earliest document at the latest. A longer period keeps the
earlier dates — nothing outlives its sources. Switching to `off` clears the
chat and report dates; switching on again stamps them afresh.

## The sweep

The backend sweeps once a day, starting five minutes after startup. Each sweep:

1. repairs the document index from Qdrant (above): the first sweep after a
   start reads every collection, later sweeps only the collections an ingest
   could not index completely; a collection being deleted is left for the
   next sweep;
2. stamps a date on chats and reports from before this release;
3. for each collection with documents due, **skips it if any job is still
   working on it** — an ingest, a summary, an extract, a topics job, a
   question list, or upload-time preprocessing — and otherwise deletes those
   documents (below).
   A collection left without documents is deleted with the collection cascade
   ([api-reference.md](api-reference.md#delete-collectionsname));
4. deletes due chat sessions, reports (with their stored PDFs), extracts and
   topic runs, and rendered PDFs whose report is gone. A question list filling
   a session deleted here stops at its next question and never writes the
   session back.

Every deletion is recorded in the audit trail first, as `delete` by the system,
with references and never content ([audit.md](audit.md#retention-sweep)). A
deletion whose record cannot be written does not happen. A document deletion
adds what it removed once it is done, and an `error` event if it fails; whatever fails is retried by the
next sweep, while the others still go. At most 5,000 due documents of one
collection are deleted per sweep, soonest first; the rest follow the next day,
and every collection with due documents is visited each sweep. Each sweep ends
with one line to grep for:

```text
Retention sweep complete | period=365d documents=12 sessions=3 reports=1 extracts=0 topic_runs=1 report_pdfs=0 collections=1 repaired=0 skipped_busy=0 failed=0
```

The sweep runs inside the backend, not as a separate command, so the process
that deletes is the one whose caches hold the data. While retention is off, or
when the startup could not record the period, the sweep does not start.

## What deleting a document removes

Its points are found by its own `file_hash`, and by any `media_file_hash` or
`source_doc_id` it carries that no other indexed document carries too. In
order, each step a no-op on what is already gone:

1. its points in the `_dockv` companion;
2. its `_images` points — an image another document also contains loses only
   this document's occurrence — and the image files they name (a social
   export's posting images live only there);
3. its docstore nodes;
4. what the summary caches hold of it: its map units, every social map unit
   when it carries postings, and the cached collection summary itself;
5. its source files, only inside the collection's source directory;
6. its ingest manifest rows, the transcript cached under its media hash
   included;
7. its PDF pipeline artifacts, unless another collection still uses them (below);
8. its points in the collection — last, so a retry after a failed step still
   finds which files to remove;
9. the collection's `_entities` companion — canonical entities record no
   per-document provenance, so the store is rebuilt from what is left: while
   `RES_AUTO_RESOLVE` is on, resolution runs again right after (`combine`
   `entities.resolve`, by the system); until it completes, or with it off until
   the next resolve, entity views show the collection as unresolved;
10. its row in the document index — unless the collection is left empty: then
    the row stays until the collection cascade drops it, so a failed cascade is
    retried by the next sweep.

While the sweep deletes documents of a collection, requests that would work on
it get `409` ("Documents of this collection are being deleted."). The busy
check above runs under the same lock, so no job can start between the check
and the delete.

**PDF artifacts are shared.** They are named by the file's content hash, so two
collections holding the same PDF share one folder. A folder is removed only when
no other collection's ingest manifest records the hash, no other collection's
source files produced it, and no preprocessing worker is reading that PDF right
now. Removing too much costs only a re-read of that PDF. With
`INGEST_MANIFEST_ENABLED=false` nothing says what other collections use, so no
artifact is removed.

## Seeing what is deleted, and when

- **Dashboard** — the *Automatic deletion* card lists the owner's documents,
  chats and reports due within the notice period, grouped by collection, each
  with its date (a chat recorded without a collection under *No collection*;
  an item past its date says it goes at the next run); the sidebar says how many items are due and links to it. See
  [ui-guide.md](ui-guide.md#dashboard-srcroutesdashboardtsx).
- `GET /collections/retention` — the same for the caller; admins pass
  `all=true` for everyone's (recorded as `admin`), other owners' items by
  reference only, without their file names, questions or titles. See
  [api-reference.md](api-reference.md#get-collectionsretention).
- `GET /config` — `document_retention_days` and `retention_notice_days`.
- `make retention-report` — the operator's view of everything with a date,
  by reference only; `DAYS=N` shows what another period would do. Documents
  Qdrant holds that the index does not list yet (right after an upgrade or a
  restore, before the first sweep) are dated as the sweep's repair would date
  them, without writing anything. See
  [cli-reference.md](cli-reference.md#retention-report--what-retention-deletes-and-when).

**Collections without an owner** — ingested with the `ingest` CLI, or from
before ownership on a host without `DOCINT_DEFAULT_IDENTITY` — expire like any
other, but no one is notified; the operator report names them.

## Upgrading

The first start with retention records the period and starts the grace
period: nothing is deleted for the notice period, however old a document is.
A period recorded by an earlier release is read with its notice end taken as
when it took effect plus `RETENTION_NOTICE_DAYS`, and stored that way once.
Retention is on from then on unless `DOCUMENT_RETENTION_DAYS=off` is set. During
the grace, `make retention-report` shows the operator every date and the
Dashboard shows each owner what falls due.

## Not covered

- **Backups.** A restored collection keeps its deadlines (above); the Qdrant
  snapshots themselves are pruned by `data-plane`.
- **PDF pipeline artifacts** of collections deleted before artifacts joined the
  cascade stay under `PIPELINE_ARTIFACTS_DIR`, as do all artifacts while the
  ingest manifest is off.
