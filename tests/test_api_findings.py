"""Tests for the findings lists, their counts, the entity list and the filtered exports.

Runs the routes against a real RAG and real session-store managers; only the
two row loaders that would read Qdrant are replaced with synthetic rows.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import docint.core.api as api_module
from docint.core.rag import RAG

HATE_ROWS: list[dict[str, Any]] = [
    {
        "chunk_id": f"h{i}",
        "file_hash": f"hash-{i % 2}",
        "filename": f"doc-{i % 2}.pdf",
        "source_ref": f"doc-{i % 2}.pdf",
        "category": "religion" if i < 4 else "gender",
        "confidence": "low",
        "chunk_text": f"example passage {i}",
    }
    for i in range(6)
]

NER_ROWS: list[dict[str, Any]] = [
    {
        "chunk_id": f"n{i}",
        "file_hash": f"hash-{i % 2}",
        "filename": f"doc-{i % 2}.pdf",
        "chunk_text": f"{name} in passage {i}",
        "entities": [{"text": name, "type": kind}],
    }
    for i, (name, kind) in enumerate(
        [
            ("Example Corp", "org"),
            ("example corp", "org"),
            ("Example Corp", "org"),
            ("Sample Town", "loc"),
            ("Corpora", "org"),
            ("Corpora", "org"),
        ]
    )
]


@pytest.fixture
def rag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RAG:
    """Install a real RAG whose collection ``docs`` belongs to alice and bob each."""
    monkeypatch.setattr(RAG, "list_collections", lambda self: [])
    monkeypatch.setattr(RAG, "get_collection_hate_speech", lambda self: list(HATE_ROWS))
    monkeypatch.setattr(RAG, "_load_collection_ner_sources", lambda self, **_: list(NER_ROWS))
    monkeypatch.setattr(RAG, "_load_resolved_index", lambda self: None)
    instance = RAG(qdrant_collection="")
    instance.init_session_store(f"sqlite:///{tmp_path / 'state.db'}")
    # Migrated up front, as at startup: its first use would otherwise wait on a report's write lock.
    instance.ensure_document_retention_manager().init_session_store_if_needed()
    owners = instance.ensure_collection_owner_manager()
    for owner in ("alice", "bob"):
        owners.register(owner, "docs")
    owners.register("alice", "other")
    monkeypatch.setattr(api_module, "rag", instance)
    monkeypatch.setenv("DOCINT_DEFAULT_IDENTITY", "alice")
    return instance


@pytest.fixture
def client(rag: RAG) -> Iterator[TestClient]:
    """A client working in collection ``docs`` as alice."""
    test_client = TestClient(api_module.app)
    test_client.params = {"collection": "docs"}
    yield test_client


def _report(rag: RAG, keys: list[str], *, owner: str = "alice", collection: str = "docs") -> int:
    """Create a report holding the given dedupe keys and return its id."""
    manager = rag.ensure_report_manager()
    report = manager.create_report(owner=owner, title="Example", collection_name=collection)
    for key in keys:
        kind = "entity_finding" if key.startswith("entity:") else "hate_speech_finding"
        manager.add_item(report["id"], owner, collection=collection, artifact_type=kind, dedupe_key=key, snapshot={})
    return int(report["id"])


def _recorded(stream: io.StringIO, operation: str) -> dict[str, Any]:
    """Return the last audit event of one operation."""
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    return next(event for event in reversed(events) if event.get("operation") == operation)


def test_hate_speech_list_filters_and_counts(client: TestClient) -> None:
    """Search, category and document narrow the list, and ``total`` counts every match."""
    page = client.get("/collections/hate-speech", params={"category": "religion", "limit": 3}).json()
    assert (len(page["items"]), page["total"]) == (3, 4)
    assert page["next_cursor"]

    narrowed = client.get("/collections/hate-speech", params={"q": "PASSAGE 4"}).json()
    assert [row["chunk_id"] for row in narrowed["items"]] == ["h4"]
    in_document = client.get("/collections/hate-speech", params={"document": "hash-1", "sort": "source"}).json()
    assert {row["chunk_id"] for row in in_document["items"]} == {"h1", "h3", "h5"}


def test_hiding_what_the_report_holds(client: TestClient, rag: RAG) -> None:
    """``hide_in_report`` drops the report's findings; another type's key on the same chunk does not count."""
    report_id = _report(rag, ["hate:h0", "entity:h1"])
    params = {"report_id": report_id, "hide_in_report": True}
    page = client.get("/collections/hate-speech", params=params).json()
    assert page["total"] == 5
    assert "h0" not in {row["chunk_id"] for row in page["items"]}

    facets = client.get("/collections/hate-speech/facets", params={"report_id": report_id}).json()
    assert {doc["key"]: doc["in_report"] for doc in facets["documents"]} == {"hash-0": 1, "hash-1": 0}
    assert facets["in_report"] == 1


@pytest.mark.parametrize(
    "path",
    [
        "/collections/hate-speech",
        "/collections/hate-speech/facets",
        "/collections/ner/sources",
        "/collections/ner/sources/facets",
        "/collections/docs/export/hate-speech.csv",
        "/collections/docs/export/ner-sources.csv",
    ],
)
def test_a_report_out_of_reach_is_not_found(client: TestClient, rag: RAG, path: str) -> None:
    """Another owner's report, or one of another collection, answers 404 on every route that takes it."""
    for report_id in (
        _report(rag, ["hate:h0"], owner="bob"),
        _report(rag, ["hate:h0"], collection="other"),
        9999,
    ):
        assert client.get(path, params={"report_id": report_id}).status_code == 404


def test_facet_routes_are_owner_gated(client: TestClient) -> None:
    """A principal who does not own the collection learns nothing from its counts."""
    for path in ("/collections/hate-speech/facets", "/collections/ner/sources/facets"):
        assert client.get(path, headers={"X-Auth-User": "carol"}).status_code == 404


def test_entity_source_facets_count_one_entity(client: TestClient) -> None:
    """The document counts cover the chosen entity's rows only."""
    facets = client.get("/collections/ner/sources/facets", params={"entity_key": "Example Corp::org"}).json()
    assert (facets["total"], facets["matched"]) == (3, 3)
    assert {doc["key"]: doc["count"] for doc in facets["documents"]} == {"hash-0": 2, "hash-1": 1}


def test_entity_list_pages_sorts_and_counts_types(client: TestClient) -> None:
    """List mode reaches every entity and says how many each type holds."""
    first = client.get("/collections/ner/search", params={"sort": "name", "limit": 2}).json()
    assert [row["text"] for row in first["results"]] == ["Corpora", "Example Corp"]
    assert (first["total"], first["types"]) == (3, [{"type": "org", "count": 2}, {"type": "loc", "count": 1}])
    rest = client.get("/collections/ner/search", params={"sort": "name", "limit": 2, "cursor": first["next_cursor"]})
    assert [row["text"] for row in rest.json()["results"]] == ["Sample Town"]
    assert rest.json()["next_cursor"] is None

    typed = client.get("/collections/ner/search", params={"sort": "mentions", "entity_type": "loc"}).json()
    assert (typed["total"], len(typed["types"])) == (1, 2)
    assert client.get("/collections/ner/search", params={"cursor": "not-a-token"}).status_code == 400


def test_entity_lookup_finds_a_variant(client: TestClient) -> None:
    """A key built from a mention finds the merged entity; an unknown one finds nothing."""
    found = client.get("/collections/ner/search", params={"entity_key": "EXAMPLE-corp::org"}).json()
    assert [row["text"] for row in found["results"]] == ["Example Corp"]
    assert found["results"][0]["mentions"] == 3
    for key in ("Example Corp::loc", "Nobody::org", "malformed"):
        assert client.get("/collections/ner/search", params={"entity_key": key}).json() == {"results": []}


def test_exports_carry_the_filter(client: TestClient, rag: RAG) -> None:
    """The exported file holds what the filtered table shows."""

    def column(path: str, name: str, **params: Any) -> list[str]:
        response = client.get(path, params=params)
        assert response.status_code == 200, response.text
        return [row[name] for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig")))]

    report_id = _report(rag, ["hate:h4", "entity:n4"])
    hate = column(
        "/collections/docs/export/hate-speech.csv",
        "chunk_id",
        category="gender",
        report_id=report_id,
        hide_in_report=True,
    )
    assert hate == ["h5"]
    entity = column(
        "/collections/docs/export/ner-sources.csv",
        "chunk_id",
        entity_text="Corpora",
        entity_type="org",
        report_id=report_id,
        hide_in_report=True,
    )
    assert entity == ["n5"]


def test_the_filter_is_recorded(client: TestClient, audit_stream: io.StringIO) -> None:
    """Lists, counts and exports record the filter as their criteria, and counts name documents."""
    client.get("/collections/hate-speech", params={"q": "passage", "document": "hash-1", "sort": "time_desc"})
    listed = _recorded(audit_stream, "hate_speech.list")["criteria"]
    assert (listed["q"], listed["document"], listed["sort"]) == ("passage", "hash-1", "time_desc")

    client.get("/collections/ner/sources/facets", params={"entity_key": "Corpora::org", "q": "passage"})
    counted = _recorded(audit_stream, "ner.source_facets")
    assert counted["target"]["kind"] == "document"
    assert (counted["criteria"]["entity_key"], counted["criteria"]["q"]) == ("Corpora::org", "passage")

    client.get("/collections/docs/export/hate-speech.csv", params={"q": "passage"})
    assert _recorded(audit_stream, "export.hate_speech_csv")["criteria"]["q"] == "passage"
