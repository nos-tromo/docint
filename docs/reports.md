# Curated reports (Report Builder)

The collection-wide exports in
[api-reference.md](api-reference.md#collection-csv-exports) are all-or-nothing.
For an investigative case you usually want a *curated* document — only the chat
answers, entity findings, and hate-speech findings that matter, with the
duplicate chunks a single entity drags in collapsed. The **Report Builder**
(the **Report** tab in the SPA) is that workflow.

## Building a report

- An **"+ Report"** control sits on every chat answer, entity finding, and
  hate-speech finding. Clicking it snapshots that one artifact into the active
  report (auto-creating an "Untitled report" the first time). Re-adding the same
  chunk is a no-op — findings are deduped by `chunk_id`.
- **The summary and the topics go in whole.** The Analysis screen's Summary and
  Topics tabs each carry one report toggle. The Topics one adds the active topic
  run as a single item — every topic's label, chunk count, share, leading
  keywords and summary, largest topic first — not one item per topic. Like the
  summary there is one per report (keyed `topics:<collection>`): after the
  topics are rebuilt or extended, take the item out and add it again to freeze
  the new run.
- **An analysis goes in by its id.** The **+ Report** control on an analysis
  card (see [Python on the evidence](retrieval-and-agents.md#python-on-the-evidence))
  sends the id alone: the server builds the snapshot from the stored row, and
  refuses one that is not the caller's, is from another collection or holds a
  chart that is not a PNG. Markdown prints its title, question, code, output,
  tables and inline charts; HTML and PDF the same as tables and figures; JSON
  the snapshot. Its retention date is collection-wide unless every source is
  named and no keyword checks or topic listings went in.
- **"Add all" takes a whole section at once.** The Entities and Hate speech
  headers carry a second control beside their CSV download that adds *every*
  finding in the open section to the active report in one action — the whole
  hate-speech set, or every chunk mentioning the selected entity. It is meant
  for the case the per-artifact control makes tedious: a corpus with hundreds
  of relevant findings.
  - **"All" means every match, not the rows on screen.** The findings tables
    page in 50 rows at a time behind a "Load more", so the control walks the
    remaining pages itself before adding — a report built from whatever had
    been scrolled into view would be a silent sample. A filter set on the
    findings narrows the match, and the control then names how many it adds.
  - Above 100 findings it asks first, and it refuses a set larger than the
    deployment's cap (`REPORT_BATCH_MAX_ITEMS`, default 2000, advertised by
    `GET /config`) rather than adding a partial one; narrow the selection —
    pick a more specific entity — and repeat. It walks one finding past the cap
    on purpose, so an oversize section is refused outright instead of being
    quietly trimmed to a capful.
  - Findings the report already holds are skipped, not duplicated, so the
    control is safe to press again after adding a few by hand. The outcome is
    stated beside it ("12 added, 3 already in report").
  - **A batch carries the translations you already made.** Translations are
    held app-wide for the session, keyed by the chunk's own text, so "Add all"
    freezes one into every snapshot whose text you translated — including rows
    scrolled out of view. It never translates anything itself: a finding you
    never translated is added untranslated. Use **Translate all** first (see
    below) — and if you added findings before translating them, run it and then
    press "Add all" again: the second pass backfills the translations into the
    snapshots already in the report.
- **A whole chat goes in at once, too.** Once a chat has an answer, the Chat
  header carries the same control beside the transcript download. It adds every
  answer of the open chat to the active report, each followed by the analyses
  it kept, in the order the questions were asked. Each item is exactly what the
  answer's own **+ Report** adds (the same snapshot under the same key), so
  answers added by hand are skipped rather than duplicated, and the control is
  safe to press again as the chat grows. Unfinished and failed answers are left
  out, a stateless answer goes in under its own key, and the control is held
  off while an answer is still streaming. In the report the answers land as
  separate items in the Chat section (analyses in their own), in the order
  added, with no heading per chat. The same limits apply: it asks above 100
  items and refuses more than `REPORT_BATCH_MAX_ITEMS`.
- **Translate all** sits beside it in the same header and translates every
  finding the section's filter matches — again the whole set, not the rows
  paged in. It is a foreground run of one call per distinct chunk text: the
  button shows how far it has got, stays clickable to stop, and can be pressed
  again to pick up the remainder (anything already translated this session is
  never re-sent). Above 100 findings it asks first, since a large section takes
  minutes. If the translation model is unreachable the run stops after three
  consecutive failures rather than working through the whole section to report
  the same outage. Nothing is stored by translating: the translations live in
  the browser for the session, and only reach the server when a finding they
  belong to is added to a report. A finding already in the active locale gets
  no translation, so its snapshot carries none.
- The **Report** view lists the active collection's reports and, for the active
  one, shows the picked artifacts grouped by type with per-item notes,
  reordering, and removal. With no collection selected it lists none.
- Reports are **owner-scoped** and persisted server-side in the same SQLite
  store as chat sessions; each item is **snapshotted at add-time**, so later
  re-ingestion of the collection never changes a finished report.
- **Visual evidence travels with the reference.** When an added artifact points
  at an image — a chat answer citing a figure or photo, a finding on an image
  document, a video keyframe — the server freezes a small **thumbnail** into
  the snapshot (as a self-contained data URI, no live collection needed). The
  Report tab shows it under the item, and the Markdown/HTML/PDF exports render
  it inline beside the text ("Image evidence" / "Video keyframe"). Thumbnails
  are generated at ingestion; collections ingested before this shipped gain
  them on re-ingest of the same files (video keyframes need a fresh transcript
  run — see `docint/core/ingest/media_transcribe.py`).
  A chat answer's images render as a strip of **captioned figures** beneath
  its source list, each captioned with the number the answer cites (`[2]`), so
  a reader can tell which figure the text means; a finding opens with its one
  figure, its printed words beside it (see [Exporting](#exporting)).
- **A report belongs to one collection and is reachable only while that
  collection is active.** Every report request names the active collection,
  and the server answers 404 for a report of another one, on every route alike:
  opening, editing, adding, exporting. Evidence from one investigation therefore
  never lands in another's report, and a report's document overview and its
  evidence always describe the same collection. Switching the collection
  releases the open report, so the next "+ Report" click starts one in the
  collection you are working in. A chat's history is served the same way, only
  in the collection the chat ran in, so the browser's Back button cannot bring
  another collection's answers into view.
- **Findings from pictures show the picture in the Analysis tab too.** An
  entity or hate-speech finding whose chunk was read out of an image (a
  screenshot, a photographed page, a video keyframe) renders the source image
  beside it; clicking it opens the full-size preview. That view is live rather
  than frozen — nothing is being exported there.
- **The frozen evidence is zoomable, and it is all inside the file.** Thumbnails
  are generated at 768px (at least ~215 dpi at the up to 62 × 90 mm the exports
  print a finding's picture, ~355 dpi in a chat answer's 55 mm strip), so a
  reader can zoom into a PDF page and still read what a poster or a slide says.
  Every export embeds them as data URIs — an exported HTML or PDF references
  nothing outside itself and keeps working after the collection is deleted — and
  clicking a figure in the Report tab enlarges it from those same bytes. Roughly
  26 KB per image inside a report snapshot; a 20-image report gains about half a
  megabyte.
  Collections ingested before this gain the larger thumbnails on the next
  re-ingest of the same files, which also removes a duplicate copy earlier
  versions stored alongside each point.

## Translated findings carry into the snapshot

Translating a finding before adding it to a report carries that translation
into the report's snapshot, so exports (Markdown, HTML, PDF, CSV, JSON) show
it as an additive labeled block or column next to the original — e.g.
"Machine translation (→ Deutsch)" when the active locale is German. The
translation overlay itself is described in
[ui-guide.md](ui-guide.md#on-demand-translation-of-source-content).

A finding added before it was translated is not stuck that way. Re-running
"Add all" over the section backfills the translation into the stored snapshot:
findings the report already holds are still skipped, except where the report's
copy has no translation and the new one does. The merge is strictly additive —
only the translation is written, and a translation already in the report is
never replaced, since it is the one you saw when you added the finding. The
outcome line counts those separately ("1 added, 12 translations added, 40
already in report").

## Exporting

Export a finished report in five formats (also available directly over HTTP —
see [api-reference.md](api-reference.md#reports)). The examples below assume
the API is reachable on port 8000; under Docker the backend publishes no host
port, so run them from inside the network or through the gateway. Every report
route names the report's collection (`collection`); from any other it answers
404:

```bash
curl -OJ "http://localhost:8000/reports/1/export.pdf?collection=mydocs"   # paginated case-file PDF (WeasyPrint), rendered on the request
curl -OJ "http://localhost:8000/reports/1/export.md?collection=mydocs"    # combined Markdown
curl     "http://localhost:8000/reports/1/export.html?collection=mydocs"  # self-contained HTML (also the PDF source)
curl -OJ "http://localhost:8000/reports/1/export.json?collection=mydocs"  # structured selection
curl -OJ "http://localhost:8000/reports/1/export.zip?collection=mydocs"   # per-type CSV bundle (reuses csv_stream.py schemas)
```

Every export leads with the **summaries**, then the **topics**, then chat
answers, analyses, entity findings, and hate-speech findings; entity and hate-speech findings carry their source
**reference metadata** (network, author, timestamp, …) alongside the chunk. The
report name is the single headline. In the PDF and HTML a table under it names
the collection, the creation date, the date of the last change ("As of"), the
operator and the software version; in Markdown one line names the collection,
creation date and operator.

In the Markdown, HTML and PDF exports:

- **Findings are numbered** within their section (`#1`, `#2`, …), and the
  contents list counts them ("Hate-speech findings (12)").
- **Hate-speech findings read newest first**, by the posting time each one
  shows — as the extract appendix lists postings — with undated findings last
  in their stored order. "Add all" lands them
  in whatever order the findings table paged them in, so the stored order says
  little there. The Report tab says so above that section; its arrows still
  order every other section, and the JSON and CSV exports keep the stored order.
- **Category and confidence print as labels in the report's language**
  ("Religion", "Confidence: high" / "Konfidenz: hoch") — the labels the Report
  tab shows too (the Analysis tab shows the category); the stored values stay
  the English protocol enum. High confidence is tinted.
- **Posting times print in the report's locale with the offset they were
  exported with** (`23.09.2026 20:31:52 (UTC+02:00)` in German), never converted
  to another zone. A value that is not an ISO timestamp prints verbatim.
- A summary is not titled with its collection's name when the key data already
  names it.
- **Topics** open with a line counting them and the chunks they hold
  ("Topics: 12 · Chunks in a topic: 3400 / 4000 · As of: …"), then give each
  topic its own heading (`T3 · <label>`), a muted line with its chunk count,
  share and keywords, and its summary as plain prose. The CSV bundle writes
  them to `topics.csv`, one row per topic (`collection, run_id, topic, label,
  keywords, chunks, share, summary`, `share` as a fraction), with a text cell
  that starts like a formula written with a leading apostrophe.
- **Chat answers and summaries keep their Markdown.** HTML and PDF render it as
  the chat does (CommonMark plus GFM tables and strikethrough; raw HTML is
  escaped), and the Markdown export starts the answer on its own line below its
  label. The Report tab previews both as plain text. A report renders at most
  10,000 table cells in all and no table wider than 32 columns: a table past
  either limit prints as its text, and so does every table after it — GFM fills
  each short row out to the header's width, so a few KB of pipes would
  otherwise lay out as tens of thousands of cells. In the PDF a table's header
  repeats on every page the table reaches, unless it is too tall to: then it
  prints once, as an ordinary row.

The ZIP adds `analyses.csv` and `analysis-<n>/<name>.csv` and `.png` members,
the extension fixed whatever name was stored.

A finding judged from an image **opens with the picture**, printed at up to
62 × 90 mm and captioned with its kind (image or video frame). Beside it sit the
text printed in the image (with its machine translation directly under it), the
image description and the tags; the reason and the posting's own text follow.
When that text could outgrow a page beside the picture, the picture keeps a row
of its own and the text follows as rows that may split. The CSV bundle gives
each part its own column (`ocr_text`, `image_description`, `image_tags`).
Findings added before rows carried those parts show their text beside the
picture as one block.

The PDF is rendered server-side by WeasyPrint into a real paginated document: a
running header carrying the case file (*Aktenzeichen*) in the upper-right
corner, page numbers (labelled in the report's language) and an "AI-generated
content" notice in the footer of every page, and Noto fonts for multi-script
text and color emoji. Sections are numbered, in the contents too, so a finding
can be cited as section and `#n`; the hate-speech section opens with a sentence
on what the model flags. The layout is black and grey and shared with Nextext's
report (`docint/core/state/report_style.py`, the same file in both
repositories). Arabic and Hebrew text is set from the right. Running text is justified:
summaries, chat answers, topic summaries, notes, and a finding's evidence,
translation, posting text and details. Headings, labels, captions, source lists
and the document overview stay left-aligned. WeasyPrint justifies only text
whose spaces collapse, so a finding's text keeps every line break (a line ending
at one is never stretched) but prints a run of spaces as one; the other exports
keep the text exactly, and the HTML export stays ragged-right on screen.
Machine-written text and notes (summaries, answers, topic summaries, reasons,
image descriptions, tags, translations) hyphenate in the report's language,
which keeps justified lines from opening wide gaps. Evidence, the posting's own
text, names and links never hyphenate: a hyphen added to quoted text is one the
source never had.
Findings flow across page
breaks, but a short row never splits — a label stays with its value, a picture
with the words beside it — a finding's header band (number, category,
confidence) never ends a page on its own, and a finding that continues overleaf
repeats its band at the top of the next page. Long rows split like ordinary
text: the evidence text, the entity badges, and any value too long to move as a
block (a posting or note of many lines). The document overview starts on a page
of its own after the items and is set densely (about 50 documents a page). It needs WeasyPrint's native libraries, which the backend image installs;
if they are absent the `.pdf` route returns 503 while every other format keeps
working.

A long report takes minutes to paginate — longer than the gateway waits on a
single request — so the Report tab renders the PDF as a background job and
downloads it when it is ready, showing the page WeasyPrint has reached while it
works. A PDF that is still current (the report unchanged since it rendered)
downloads at once; an edited report renders again. Scripts can use the same
flow (see [api-reference.md](api-reference.md#pdf-render-jobs--reportsreport_idpdf)):

```bash
curl -X POST "http://localhost:8000/reports/1/pdf?collection=mydocs"   # 202 {"job_id": …}
curl "http://localhost:8000/reports/1/pdf/status?collection=mydocs"    # job progress, and the stored PDF once done
curl -OJ "http://localhost:8000/reports/1/pdf?collection=mydocs"       # the rendered PDF
```

## When the collection is deleted

A report is deleted together with the collection it was built from — by
`DELETE /collections/{name}`, and by document retention when the collection's
last document goes — so nothing derived from a deleted collection stays behind
in docint. Retention also deletes a report on its own date: with the earliest
document its items draw on ([retention.md](retention.md)). Export the report first if it has to
survive: an exported file carries its evidence inline and keeps working after
the collection is gone. Every report is created in a collection. A report
started without one before this rule is listed in the Report tab under
**Reports without a collection**. **Move to …** places it in the active
collection, once; from then on it is reached and deleted with that collection
like any other.

## Further reading

- [api-reference.md](api-reference.md#reports) — every `/reports*` route.
- [ui-guide.md](ui-guide.md#report-srcroutesreporttsx) — the Report screen.
- [api-reference.md](api-reference.md#collection-csv-exports) — the
  all-or-nothing collection exports this workflow complements.
