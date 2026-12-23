"""The look docint's and Nextext's PDF reports share.

The same file lives in both repositories, byte for byte: in docint as
``docint/core/state/report_style.py``, in Nextext as
``nextext/api/report_style.py``. A test in each pins its hash, so change both
together. What only one app prints is styled in that app, after this sheet.

Black and grey throughout, so a report reads the same printed without colour.
"""

from __future__ import annotations

import unicodedata

__all__ = ["direction_attribute", "report_style", "text_direction"]

_STYLE = """
@page {
  size: A4;
  margin: 2.4cm 1.8cm 2cm;
  @top-right { content: element(refnum); }
  @bottom-left { content: element(disclaimer); }
  @bottom-right {
    content: "__PAGE_LABEL__ " counter(page) " / " counter(pages);
    font-family: 'Noto Sans', 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif;
    font-size: 8pt; color: #666;
  }
}
* { box-sizing: border-box; }
/* Emoji are left to fontconfig's fallback (the image installs Noto Color
   Emoji). Naming the emoji font here would make Pango draw digits, `#` and `*`
   from it too: they carry the Unicode emoji property, so every number would
   print as spaced-out keycap glyphs. */
body {
  font-family: 'Noto Sans', 'Noto Sans CJK SC', 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif;
  font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; margin: 0;
}
/* WeasyPrint ignores dir="auto"; the direction is decided per text. */
[dir="rtl"] { direction: rtl; text-align: right; }
/* Case file (top right) and AI notice (bottom left) are lifted into the page
   margins, so they repeat on every page. Both sit near the top of the body, or
   they would only be current from a later page on. On screen `position:
   running()` is ignored and they are inline notes. Neither may be named "note":
   WeasyPrint 70 prints a running element of that name in the text as well. */
.running-refnum, .running-disclaimer {
  font-family: 'Noto Sans', 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif;
  font-size: 8pt; color: #666;
}
.running-refnum { position: running(refnum); }
.running-disclaimer { position: running(disclaimer); font-style: italic; }
/* Title block: the title, an optional line under it, the key data. */
h1.report-title { font-size: 20pt; font-weight: 600; line-height: 1.25; margin: 0 0 4pt; overflow-wrap: break-word; }
.report-subject { font-size: 11pt; color: #444; margin: 0 0 4pt; overflow-wrap: break-word; }
.front-head { font-weight: 600; font-size: 12pt; margin: 16pt 0 5pt; break-after: avoid; }
/* Fixed layout here and in every table below: auto layout sizes columns by
   measuring every cell, per character where text breaks `anywhere`. */
table.facts { width: 100%; border-collapse: collapse; table-layout: fixed; margin: 8pt 0 0; font-size: 9.5pt; }
table.facts th, table.facts td {
  padding: 2.5pt 6pt 2.5pt 0; border-bottom: 1px solid #e6e6e6;
  text-align: left; vertical-align: top; overflow-wrap: break-word;
}
table.facts th { width: 46mm; font-weight: 400; color: #555; }
table.facts tr { break-inside: avoid; }
.front-head + table.facts { margin-top: 0; }
/* Contents. Page numbers are emitted only in paged media, via target-counter;
   on screen the entries are plain in-document anchors. */
.toc { margin: 16pt 0 18pt; break-inside: avoid; }
.toc-head { font-weight: 600; font-size: 12pt; margin: 0 0 5pt; }
.toc ul { list-style: none; margin: 0; padding: 0; }
.toc li { margin: 1.5pt 0; }
/* Floated, not flex: WeasyPrint never fills a target-counter inside a flex item (it prints 0). */
.toc a { display: block; text-decoration: none; color: #1a1a1a; }
@media print {
  .toc a::after { content: target-counter(attr(href), page); float: right; color: #666; padding-left: 10pt; }
}
/* Sections */
h2.section {
  font-size: 13pt; font-weight: 600; border-bottom: 1px solid #333; padding-bottom: 3pt;
  margin: 22pt 0 8pt; break-after: avoid;
}
/* A forced break keeps the margin after it, so the chapter would start lower than a page's content. */
h2.section.page-start { break-before: page; margin-top: 0; }
.sec-num { display: inline-block; min-width: 14pt; margin-right: 4pt; }
h3.part { font-size: 11pt; font-weight: 600; margin: 12pt 0 4pt; break-after: avoid; }
.lead-in { color: #555; font-size: 9pt; margin: 0 0 8pt; break-after: avoid; }
/* Running text (summaries, chat answers), rendered from Markdown. */
.prose { margin: 2pt 0 4pt; }
.prose > :first-child { margin-top: 0; }
.prose > :last-child { margin-bottom: 0; }
.prose p { margin: 0 0 5pt; }
.prose ul, .prose ol { margin: 3pt 0 5pt; padding-left: 16pt; }
.prose[dir="rtl"] ul, .prose[dir="rtl"] ol { padding-left: 0; padding-right: 16pt; }
.prose li { margin: 1pt 0; }
.prose strong { font-weight: 600; }
.prose h1, .prose h2, .prose h3, .prose h4, .prose h5, .prose h6 {
  font-size: 11pt; font-weight: 600; margin: 7pt 0 3pt; bookmark-level: none;
}
/* Every item flows across page breaks, findings included. A finding table is
   routinely taller than a page, and `break-inside: avoid` on the whole item
   would push it onto a fresh page and strand its heading. Rows decide instead. */
.item { margin: 0; padding: 0; }
.item + .item { margin-top: 12pt; }
/* One table per finding: a full-width shaded header band with the number and
   tags, the evidence at full width under it, then a label/value row per field. */
table.finding { width: 100%; border-collapse: collapse; margin: 4pt 0; table-layout: fixed; }
table.finding col.f-key { width: 30mm; }
table.finding td { border: 1px solid #e6e6e6; padding: 3pt 6pt; vertical-align: top; }
/* The band is the table's <thead>: it never ends a page without a row under it,
   and repeats over the rest of a finding that continues overleaf. */
table.finding tr.f-head td { background: #f7f7f7; font-weight: 600; font-size: 9.5pt; }
.f-num { color: #666; margin-right: 6pt; }
.f-where { float: right; font-weight: 400; color: #444; }
/* Short rows move whole, so a label never ends a page while its value starts
   the next. Evidence and any long value carry no class and split like ordinary
   text: kept whole, they would leave the page before them half empty. */
table.finding tr.f-keep, table.finding tr.f-media { break-inside: avoid; }
/* Verbatim text keeps its line breaks: `pre-wrap` on screen, `pre-line` in the
   PDF so that it can be justified (see the end). */
table.finding td.f-text { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 9.5pt; color: #222; }
/* Only a word too long for the label column (`Bildbeschreibung`) may hyphenate. */
table.finding td.f-key { font-weight: 600; color: #555; font-size: 8pt; hyphens: auto; hyphenate-limit-chars: 13 4 4; }
table.finding td.f-val { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 9pt; color: #333; }
.badge {
  display: inline-block; padding: 1pt 5pt; border-radius: 3px;
  background: #ececec; font-size: 8.5pt; margin: 0 3pt 2pt 0;
}
.badge.conf-high { background: #444; color: #fff; }
.badge.conf-low { color: #555; }
/* A finding judged from a picture leads with it, its words in a column beside
   it. A nested table, not a float: WeasyPrint sets a float's neighbouring block
   below it. The text breaks `break-word`, so nothing is measured per character. */
table.finding table.media-grid { width: 100%; border-collapse: collapse; table-layout: fixed; margin: 0; }
table.finding table.media-grid td { border: 0; padding: 0; vertical-align: top; }
table.finding table.media-grid col.m-fig { width: 66mm; }
table.finding table.media-grid td.m-fig { padding-right: 4mm; }
.m-label { font-weight: 600; color: #555; font-size: 8pt; margin: 5pt 0 1pt; }
.m-label:first-child { margin-top: 0; }
.m-text, .m-val { white-space: pre-wrap; overflow-wrap: break-word; }
.m-text { font-size: 9.5pt; color: #222; }
.m-val { font-size: 9pt; color: #333; }
figure.evidence { display: inline-block; vertical-align: top; width: 55mm; margin: 0 6pt 4pt 0; }
figure.evidence img { display: block; max-width: 55mm; max-height: 70mm; border: 1px solid #ddd; }
figure.evidence figcaption {
  font-size: 7.5pt; color: #555; margin-top: 1.5pt; line-height: 1.25;
  /* break-word, not anywhere: a filename longer than the figure is wide has to
     break mid-word or it would overflow into its neighbour. */
  overflow-wrap: break-word;
}
table.finding figure.evidence { margin: 0; }
/* A finding's own picture, up to 62 by 90 mm: a portrait screenshot stays
   legible, and a landscape frame keeps the full column. */
figure.evidence.lead { display: block; width: auto; }
figure.evidence.lead img { max-width: 62mm; max-height: 90mm; }
/* Transcript: a table, so that a reader can scan down one speaker and a time
   stamp is never reordered into right-to-left words. <thead> repeats. */
table.transcript { width: 100%; border-collapse: collapse; margin: 0 0 8pt; font-size: 9.5pt; table-layout: fixed; }
table.transcript th, table.transcript td {
  border: 1px solid #e6e6e6; padding: 2pt 6pt; vertical-align: top; text-align: left;
}
table.transcript th { background: #f7f7f7; font-weight: 600; font-size: 8.5pt; color: #444; }
table.transcript td.t-time { font-size: 8.5pt; color: #555; }
table.transcript td.t-speaker { color: #555; overflow-wrap: anywhere; }
table.transcript td.t-text { white-space: pre-wrap; overflow-wrap: anywhere; }
table.transcript td.t-text[dir="rtl"] { text-align: right; }
.note { font-style: italic; color: #444; margin-top: 5pt; }
.empty { color: #666; font-style: italic; }
/* The PDF sets running text justified: summaries, answers, notes, and a
   finding's evidence, translation and details. Headings, labels, captions, lists
   and transcripts stay ragged, since justification would only stretch short
   lines and narrow columns. WeasyPrint justifies only text whose spaces
   collapse, so the finding cells trade `pre-wrap` for `pre-line`: every line
   break stays, and a run of spaces prints as one.
   Machine-written text and notes hyphenate in the report's language, which
   narrows the gaps justification opens. Evidence never does: a hyphen added to
   quoted text is one the source never had.
   Right-to-left text stays ragged: WeasyPrint 70 leaves a justified line's
   trailing space at its right edge, which indents the line. */
@media print {
  .prose p, .prose li, .item .note,
  table.finding td.f-text, table.finding td.f-val, .m-text, .m-val { text-align: justify; }
  table.finding td.f-text, table.finding td.f-val, .m-text, .m-val { white-space: pre-line; }
  .prose p, .prose li, .item .note, table.finding td.f-prose, .m-val { hyphens: auto; }
  .prose[dir="rtl"] p, .prose[dir="rtl"] li, table.finding td.f-text[dir="rtl"], table.finding td.f-val[dir="rtl"],
  .m-text[dir="rtl"], .m-val[dir="rtl"] { text-align: right; }
}
"""


def report_style(page_label: str) -> str:
    """Return the shared stylesheet with its page-number label filled in.

    Args:
        page_label (str): The word before the page number, in the report's language.

    Returns:
        str: The CSS.
    """
    return _STYLE.replace("__PAGE_LABEL__", page_label.replace("\\", "\\\\").replace('"', '\\"'))


def text_direction(text: str) -> str:
    """Return ``"rtl"`` when ``text`` reads right-to-left, else ``"ltr"``.

    Decided here rather than in CSS because WeasyPrint ignores ``dir="auto"``
    and ``unicode-bidi``: only an explicit ``dir="ltr"``/``dir="rtl"`` reaches
    its line breaker. The rule is the first *strong* character's bidi class,
    which is what the Unicode algorithm itself uses for a paragraph.

    Args:
        text (str): The text about to be rendered.

    Returns:
        str: ``"rtl"`` or ``"ltr"``.
    """
    for char in text:
        if unicodedata.bidirectional(char) in {"R", "AL"}:
            return "rtl"
        if unicodedata.bidirectional(char) == "L":
            return "ltr"
    return "ltr"


def direction_attribute(text: str) -> str:
    """Return the ``dir`` attribute an element holding ``text`` needs.

    Args:
        text (str): The element's text.

    Returns:
        str: ``' dir="rtl"'`` for right-to-left text, else ``""``.
    """
    return ' dir="rtl"' if text_direction(text) == "rtl" else ""
