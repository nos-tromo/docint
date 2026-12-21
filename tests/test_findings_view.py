"""Tests for the search, order, paging and counts behind the Analysis findings tables."""

from __future__ import annotations

from typing import Any

import pytest

from docint.core import findings_view
from docint.core.findings_view import (
    HATE_FINDING_PREFIX,
    FindingsFilter,
    FindingsSort,
    facet_findings,
    page_findings,
    select_findings,
)


def _row(chunk_id: str, document: str = "a", **fields: Any) -> dict[str, Any]:
    """Build a finding row of one synthetic document."""
    return {"chunk_id": chunk_id, "file_hash": f"hash-{document}", "filename": f"{document}.pdf", **fields}


def _ids(rows: list[dict[str, Any]]) -> list[str]:
    """Return the rows' chunk ids, in order."""
    return [row["chunk_id"] for row in rows]


@pytest.mark.parametrize(
    "fields",
    [
        {"chunk_text": "Before the\nNEEDLE  stack"},
        {"ocr_text": "needle stack"},
        {"image_description": "A needle stack."},
        {"image_tags": ["tree", "needle stack"]},
        {"filename": "needle stack.pdf"},
        {"reason": "Mentions a needle stack."},
        {"reference_metadata": {"author": "Needle Stack"}},
        {"reference_metadata": {"posting_vanity": "needle stack"}},
    ],
)
def test_search_reads_every_shown_field(fields: dict[str, Any]) -> None:
    """A query matches whatever a reader can see of a finding, across line breaks."""
    rows = [_row("hit", **fields), _row("miss", chunk_text="needle in a stack")]
    assert _ids(select_findings(rows, FindingsFilter(q=" needle  STACK "))) == ["hit"]


def test_a_blank_search_matches_everything() -> None:
    """Whitespace is no query."""
    rows = [_row("1"), _row("2")]
    assert select_findings(rows, FindingsFilter(q="  ")) == rows


def test_document_filter_falls_back_to_the_name() -> None:
    """A row without a file hash is still reachable through its document's key."""
    rows = [_row("1"), {"chunk_id": "2", "filename": "loose.txt"}]
    assert _ids(select_findings(rows, FindingsFilter(document="hash-a"))) == ["1"]
    assert _ids(select_findings(rows, FindingsFilter(document="loose.txt"))) == ["2"]


@pytest.mark.parametrize(
    ("sort", "expected"),
    [
        (None, ["late", "undated", "early", "page2", "other"]),
        ("source", ["page2", "early", "late", "undated", "other"]),
        ("time_asc", ["early", "late", "page2", "undated", "other"]),
        ("time_desc", ["late", "early", "page2", "undated", "other"]),
        ("category", ["late", "page2", "undated", "early", "other"]),
    ],
)
def test_sort_orders(sort: FindingsSort | None, expected: list[str]) -> None:
    """Every order is total, with undated rows last in both time orders."""
    rows = [
        # 10:00+02:00 is 08:00 UTC, so the early row is the earlier one only once zones are read.
        _row("late", row=9, category="gender", reference_metadata={"timestamp": "2024-05-02T09:00:00Z"}),
        _row("undated", category="other", reference_metadata={"timestamp": "00:01:23.500"}),
        _row("early", page=3, category="race", reference_metadata={"posting_timestamp": "2024-05-02T10:00:00+02:00"}),
        _row("page2", page=2, category="Other"),
        _row("other", "b", category="religion"),
    ]
    assert _ids(select_findings(rows, FindingsFilter(sort=sort))) == expected


def test_paging_does_not_skip_rows_added_to_the_report_meanwhile() -> None:
    """A finding added to the report between two pages must not shift the next page."""
    rows = [_row(str(i)) for i in range(6)]
    first, offset, total = page_findings(
        rows, FindingsFilter(key_prefix=HATE_FINDING_PREFIX, hide_in_report=True), offset=0, limit=2
    )
    assert (_ids(first), total) == (["0", "1"], 6)

    added = FindingsFilter(
        key_prefix=HATE_FINDING_PREFIX, hide_in_report=True, report_keys=frozenset({"hate:0", "hate:1", "hate:3"})
    )
    assert offset is not None
    second, offset, total = page_findings(rows, added, offset=offset, limit=2)
    assert (_ids(second), total) == (["2", "4"], 3)
    assert offset is not None
    assert page_findings(rows, added, offset=offset, limit=2)[:2] == ([rows[5]], None)


def test_no_empty_last_page_when_the_rest_is_hidden() -> None:
    """A page followed only by hidden rows is the last one."""
    rows = [_row("0"), _row("1")]
    view = FindingsFilter(key_prefix=HATE_FINDING_PREFIX, hide_in_report=True, report_keys=frozenset({"hate:1"}))
    assert page_findings(rows, view, offset=0, limit=1) == ([rows[0]], None, 1)


def test_facets_ignore_their_own_condition_only() -> None:
    """The counts beside the choices not taken say what choosing them would show."""
    rows = [
        _row("1", "a", category="religion", chunk_text="x"),
        _row("2", "a", category="gender", chunk_text="x"),
        _row("3", "b", category="religion", chunk_text="x"),
        _row("4", "b", category="religion", chunk_text="y"),
        _row("5", "b", category="gender", chunk_text="x"),
    ]
    view = FindingsFilter(
        q="x",
        document="hash-a",
        category="Religion",
        key_prefix=HATE_FINDING_PREFIX,
        report_keys=frozenset({"hate:3"}),
    )
    facets = facet_findings(rows, view)
    assert (facets["total"], facets["matched"]) == (5, 1)
    assert facets["categories"] == [{"category": "gender", "count": 1}, {"category": "religion", "count": 1}]
    assert [(doc["key"], doc["count"], doc["in_report"]) for doc in facets["documents"]] == [
        ("hash-a", 1, 0),
        ("hash-b", 1, 1),
    ]


def test_facets_leave_out_hidden_rows() -> None:
    """Hiding what the report holds lowers every count except the grand total."""
    rows = [_row("1", "a", category="other"), _row("2", "b", category="other")]
    facets = facet_findings(
        rows, FindingsFilter(key_prefix=HATE_FINDING_PREFIX, hide_in_report=True, report_keys=frozenset({"hate:1"}))
    )
    assert (facets["total"], facets["matched"], facets["documents_total"]) == (2, 1, 1)
    assert facets["categories"] == [{"category": "other", "count": 1}]


def test_facets_count_what_the_report_holds_whether_hidden_or_not() -> None:
    """The progress count covers the filter's matches and does not move when they are hidden."""
    rows = [_row("1", "a", chunk_text="x"), _row("2", "a", chunk_text="x"), _row("3", "b", chunk_text="y")]
    held = frozenset({"hate:1", "hate:3"})
    shown = FindingsFilter(q="x", key_prefix=HATE_FINDING_PREFIX, report_keys=held)
    hidden = FindingsFilter(q="x", key_prefix=HATE_FINDING_PREFIX, report_keys=held, hide_in_report=True)

    assert (facet_findings(rows, shown)["matched"], facet_findings(rows, shown)["in_report"]) == (2, 1)
    assert (facet_findings(rows, hidden)["matched"], facet_findings(rows, hidden)["in_report"]) == (1, 1)
    assert facet_findings(rows, FindingsFilter())["in_report"] == 0


def test_documents_keep_their_order_while_findings_are_hidden() -> None:
    """Adding findings to the report must not reorder the documents under the reader."""
    rows = [*(_row(f"a{i}", "a") for i in range(3)), *(_row(f"b{i}", "b") for i in range(2))]
    view = FindingsFilter(
        key_prefix=HATE_FINDING_PREFIX, hide_in_report=True, report_keys=frozenset({"hate:a0", "hate:a1"})
    )
    documents = facet_findings(rows, view)["documents"]
    assert [(doc["key"], doc["count"]) for doc in documents] == [("hash-a", 1), ("hash-b", 2)]


def test_facets_say_when_the_document_list_was_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """A capped document list still reports how many documents there are."""
    monkeypatch.setattr(findings_view, "MAX_FACET_DOCUMENTS", 2)
    facets = facet_findings([_row(str(i), str(i)) for i in range(5)], FindingsFilter())
    assert (len(facets["documents"]), facets["documents_total"]) == (2, 5)


def test_a_row_naming_no_document_can_still_be_asked_for() -> None:
    """The facet key of a nameless row finds that row again."""
    rows = [{"chunk_id": "c1"}, _row("c2")]
    nameless = next(doc for doc in facet_findings(rows, FindingsFilter())["documents"] if not doc["filename"])

    selected = select_findings(rows, FindingsFilter(document=nameless["key"]))

    assert _ids(selected) == ["c1"]
