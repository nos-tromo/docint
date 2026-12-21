"""Search, sort, page and count the finding rows behind the Analysis tables.

Both tables — an entity's findings and the hate-speech findings — read rows the
RAG engine already holds in memory, so everything here is a pure function over
those rows: no Qdrant, no session database.

A row whose finding is already in the caller's report can be hidden. Pages
therefore count their position in the list *before* hiding: adding a finding to
the report between two pages would otherwise move every later row up by one,
and the next page would skip a finding nobody has seen.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, NamedTuple

FindingsSort = Literal["source", "time_asc", "time_desc", "category"]

#: Report dedupe-key prefixes, as ``frontend/src/lib/reportSnapshots.ts`` writes them.
ENTITY_FINDING_PREFIX = "entity:"
HATE_FINDING_PREFIX = "hate:"

#: Most documents one facet answer lists; ``documents_total`` counts them all.
MAX_FACET_DOCUMENTS = 1000

_TEXT_KEYS = ("chunk_text", "text", "ocr_text", "image_description", "filename", "source_ref", "reason")
_AUTHOR_KEYS = (
    "author",
    "author_id",
    "vanity",
    "speaker",
    "posting_author",
    "posting_author_id",
    "posting_vanity",
)
_TIMESTAMP_KEYS = ("timestamp", "posting_timestamp")


@dataclass(frozen=True, slots=True)
class FindingsFilter:
    """What a findings table shows.

    Attributes:
        q: Text a row must contain, ignoring case; blank matches every row.
        document: The one document to show, by :func:`document_key`.
        category: Hate-speech category, ignoring case.
        sort: Row order; ``None`` keeps the order the rows arrive in.
        report_keys: Dedupe keys the caller's report holds.
        key_prefix: What a row's dedupe key starts with.
        hide_in_report: Leave out rows whose dedupe key is in ``report_keys``.
    """

    q: str | None = None
    document: str | None = None
    category: str | None = None
    sort: FindingsSort | None = None
    report_keys: frozenset[str] = frozenset()
    key_prefix: str = ""
    hide_in_report: bool = False

    def in_report(self, row: Mapping[str, Any]) -> bool:
        """Return whether the caller's report already holds *row*'s finding.

        Args:
            row (Mapping[str, Any]): A finding row.

        Returns:
            bool: ``True`` when its dedupe key is in the report.
        """
        return f"{self.key_prefix}{row.get('chunk_id') or ''}" in self.report_keys

    def hides(self, row: Mapping[str, Any]) -> bool:
        """Return whether *row* is left out because the report holds it.

        Args:
            row (Mapping[str, Any]): A finding row.

        Returns:
            bool: ``True`` when the row is hidden.
        """
        return self.hide_in_report and self.in_report(row)


class FindingsPage(NamedTuple):
    """One page of finding rows.

    Attributes:
        items: The page's rows.
        next_cursor: Where the next page starts, ``None`` at the end.
        total: Rows the filter matches across every page.
    """

    items: list[dict[str, Any]]
    next_cursor: str | None
    total: int


def document_key(row: Mapping[str, Any]) -> str:
    """Return what identifies a row's document: its file hash, else its name, else ``?``.

    Args:
        row (Mapping[str, Any]): A finding row.

    Returns:
        str: The key, never empty, so it can always be asked for again.
    """
    return str(row.get("file_hash") or row.get("filename") or row.get("source_ref") or "?")


def _document_name(row: Mapping[str, Any]) -> str:
    """Return the name a row's document is shown under.

    Args:
        row (Mapping[str, Any]): A finding row.

    Returns:
        str: The name, empty when the row carries none.
    """
    return str(row.get("filename") or row.get("source_ref") or "")


def _normalized(value: object) -> str:
    """Fold case and collapse whitespace, so a query matches across line breaks.

    Args:
        value (object): Any value.

    Returns:
        str: The comparable text.
    """
    return " ".join(str(value or "").split()).casefold()


def _reference(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a row's reference metadata, empty when it has none.

    Args:
        row (Mapping[str, Any]): A finding row.

    Returns:
        Mapping[str, Any]: The metadata.
    """
    reference = row.get("reference_metadata")
    return reference if isinstance(reference, Mapping) else {}


def _contains(row: Mapping[str, Any], needle: str) -> bool:
    """Return whether any searched field of *row* contains *needle*.

    Args:
        row (Mapping[str, Any]): A finding row.
        needle (str): The normalized query.

    Returns:
        bool: ``True`` on the first field that contains it.
    """
    reference = _reference(row)
    if any(needle in _normalized(row.get(key)) for key in _TEXT_KEYS):
        return True
    if any(needle in _normalized(reference.get(key)) for key in _AUTHOR_KEYS):
        return True
    tags = row.get("image_tags")
    return isinstance(tags, list) and any(needle in _normalized(tag) for tag in tags)


def _when(row: Mapping[str, Any]) -> datetime | None:
    """Return when a row's posting was made, in UTC.

    Args:
        row (Mapping[str, Any]): A finding row.

    Returns:
        datetime | None: The first timestamp that parses, a naive one read as UTC.
    """
    reference = _reference(row)
    for key in _TIMESTAMP_KEYS:
        raw = str(reference.get(key) or "").strip()
        if not raw:
            continue
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            continue
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return None


def _source_order(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Order rows by document, then by position within it.

    Args:
        row (Mapping[str, Any]): A finding row.

    Returns:
        tuple[Any, ...]: The sort key; a row without a page or row comes last.
    """

    def position(key: str) -> float:
        value = row.get(key)
        return float(value) if isinstance(value, int | float) else float("inf")

    return (_document_name(row).casefold(), document_key(row), position("page"), position("row"))


def _sorted(rows: list[dict[str, Any]], sort: FindingsSort | None) -> list[dict[str, Any]]:
    """Return *rows* in the asked-for order; ties keep reading order.

    Args:
        rows (list[dict[str, Any]]): Finding rows.
        sort (FindingsSort | None): The order, ``None`` for the rows' own.

    Returns:
        list[dict[str, Any]]: The ordered rows.
    """
    if sort is None:
        return rows
    ordered = sorted(rows, key=_source_order)
    if sort == "category":
        return sorted(ordered, key=lambda row: str(row.get("category") or "").casefold())
    if sort in ("time_asc", "time_desc"):
        dated = [(when, row) for row in ordered if (when := _when(row)) is not None]
        undated = [row for row in ordered if _when(row) is None]
        dated.sort(key=lambda pair: pair[0], reverse=sort == "time_desc")
        return [row for _, row in dated] + undated
    return ordered


def _predicates(view: FindingsFilter) -> dict[str, Callable[[Mapping[str, Any]], bool]]:
    """Return the active conditions of *view* by name, report hiding aside.

    Args:
        view (FindingsFilter): The filter.

    Returns:
        dict[str, Callable[[Mapping[str, Any]], bool]]: One predicate per condition.
    """
    active: dict[str, Callable[[Mapping[str, Any]], bool]] = {}
    needle = _normalized(view.q)
    if needle:
        active["q"] = lambda row: _contains(row, needle)
    if view.document:
        active["document"] = lambda row: document_key(row) == view.document
    category = _normalized(view.category)
    if category:
        active["category"] = lambda row: _normalized(row.get("category")) == category
    return active


def select_findings(rows: Sequence[dict[str, Any]], view: FindingsFilter) -> list[dict[str, Any]]:
    """Return every row *view* shows, in its order.

    Args:
        rows (Sequence[dict[str, Any]]): All finding rows.
        view (FindingsFilter): The filter.

    Returns:
        list[dict[str, Any]]: The matching rows, without those the report hides.
    """
    return [row for row in _matching(rows, view) if not view.hides(row)]


def _matching(rows: Sequence[dict[str, Any]], view: FindingsFilter) -> list[dict[str, Any]]:
    """Return the rows *view* matches, in order, before report hiding.

    Args:
        rows (Sequence[dict[str, Any]]): All finding rows.
        view (FindingsFilter): The filter.

    Returns:
        list[dict[str, Any]]: The matching rows.
    """
    predicates = list(_predicates(view).values())
    return _sorted([row for row in rows if all(accepts(row) for accepts in predicates)], view.sort)


def page_findings(
    rows: Sequence[dict[str, Any]], view: FindingsFilter, *, offset: int, limit: int
) -> tuple[list[dict[str, Any]], int | None, int]:
    """Return one page of the rows *view* shows.

    Args:
        rows (Sequence[dict[str, Any]]): All finding rows.
        view (FindingsFilter): The filter.
        offset (int): Where to start, counted before report hiding.
        limit (int): Most rows to return.

    Returns:
        tuple[list[dict[str, Any]], int | None, int]: The rows, the next page's
        offset (``None`` at the end), and how many rows the filter shows in all.
    """
    matching = _matching(rows, view)
    page: list[dict[str, Any]] = []
    next_offset: int | None = None
    for position in range(max(0, offset), len(matching)):
        row = matching[position]
        if view.hides(row):
            continue
        if len(page) == limit:
            next_offset = position
            break
        page.append(row)
    return page, next_offset, sum(1 for row in matching if not view.hides(row))


def facet_findings(rows: Sequence[dict[str, Any]], view: FindingsFilter) -> dict[str, Any]:
    """Count the rows *view* shows, by category and by document.

    Each breakdown ignores its own condition and keeps the others, so the
    counts beside the choices not taken say what choosing them would show.

    Args:
        rows (Sequence[dict[str, Any]]): All finding rows.
        view (FindingsFilter): The filter.

    Returns:
        dict[str, Any]: ``total`` (rows before any filter), ``matched`` (rows
        shown), ``in_report`` (rows the filter matches that the report holds,
        hidden or not), ``categories`` and ``documents`` (most findings first) and
        ``documents_total``, which exceeds ``documents`` when the list was cut
        at :data:`MAX_FACET_DOCUMENTS`. Documents are ranked with the rows the
        report hides counted in, so the list keeps its order while findings
        are being added to the report.
    """
    predicates = _predicates(view)
    categories: Counter[str] = Counter()
    documents: dict[str, dict[str, Any]] = {}
    ranks: Counter[str] = Counter()
    matched = 0
    in_report = 0
    for row in rows:
        failed = [name for name, accepts in predicates.items() if not accepts(row)]
        if len(failed) > 1:
            continue
        hidden = view.hides(row)
        if not failed:
            matched += int(not hidden)
            in_report += int(view.in_report(row))
        if failed in ([], ["category"]) and not hidden:
            categories[str(row.get("category") or "")] += 1
        if failed not in ([], ["document"]):
            continue
        ranks[document_key(row)] += 1
        if not hidden:
            entry = documents.setdefault(
                document_key(row),
                {
                    "key": document_key(row),
                    "file_hash": row.get("file_hash"),
                    "filename": _document_name(row),
                    "count": 0,
                    "in_report": 0,
                },
            )
            entry["count"] += 1
            entry["in_report"] += int(view.in_report(row))

    ranked = sorted(documents.values(), key=lambda doc: (-ranks[doc["key"]], doc["filename"].casefold(), doc["key"]))
    return {
        "total": len(rows),
        "matched": matched,
        "in_report": in_report,
        "categories": [
            {"category": name, "count": count}
            for name, count in sorted(categories.items(), key=lambda pair: (-pair[1], pair[0]))
            if name
        ],
        "documents": ranked[:MAX_FACET_DOCUMENTS],
        "documents_total": len(ranked),
    }
