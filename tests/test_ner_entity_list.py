"""Tests for narrowing, ordering and looking up the entities of an NER aggregate."""

from __future__ import annotations

from typing import Any

import pytest

from docint.core.ner import EntitySort, aggregate_ner_sources, find_entity, list_entities


def _aggregate(*mentions: tuple[str, str, str]) -> dict[str, Any]:
    """Aggregate ``(text, type, filename)`` mentions, one source each."""
    return aggregate_ner_sources(
        [{"filename": name, "entities": [{"text": text, "type": kind}]} for text, kind, name in mentions]
    )


def _names(aggregate: dict[str, Any], **options: Any) -> list[str]:
    """Return the listed entities' names."""
    return [row["text"] for row in list_entities(aggregate, **options)[0]]


def test_typing_does_not_surface_names_contained_in_the_query() -> None:
    """Typing a long name must not list every short name that occurs in it."""
    aggregate = _aggregate(("Ana", "person", "a"), ("Anaconda Example", "org", "a"))
    assert _names(aggregate, q="anaconda") == ["Anaconda Example"]


def test_the_name_itself_and_its_acronym_come_first() -> None:
    """An exact name or acronym outranks a more frequent partial match."""
    aggregate = _aggregate(
        ("Seudonym", "org", "a"), ("Seudonym", "org", "a"), ("EU", "org", "a"), ("Example Union", "org", "a")
    )
    assert _names(aggregate, q="eu") == ["EU", "Example Union", "Seudonym"]


def test_a_variant_matches_and_non_latin_names_stay_apart() -> None:
    """The query reads variants, and letters outside ASCII count as letters."""
    aggregate = _aggregate(("Beispiel-Stadt", "loc", "a"), ("Beispiel Stadt", "loc", "a"))
    assert list_entities(aggregate, q="beispiel stadt")[2] == 1
    other = _aggregate(("Группа Пример 1", "org", "a"))
    assert _names(other, q="отряд 1") == []
    assert _names(other, q="пример") == ["Группа Пример 1"]


@pytest.mark.parametrize(
    ("sort", "expected"),
    [("mentions", ["Beta", "Alpha"]), ("name", ["Alpha", "Beta"]), ("documents", ["Alpha", "Beta"])],
)
def test_orders(sort: EntitySort, expected: list[str]) -> None:
    """Each order ranks by its own count, or by name."""
    aggregate = _aggregate(
        ("Beta", "org", "a"), ("Beta", "org", "a"), ("Beta", "org", "a"), ("Alpha", "org", "a"), ("Alpha", "org", "b")
    )
    assert _names(aggregate, sort=sort) == expected


def test_lookup_prefers_the_exact_spelling() -> None:
    """Under ``exact`` merging two spellings are two entities, and each key finds its own."""
    sources = [{"filename": "a", "entities": [{"text": text, "type": "org"}]} for text in ("A-Corp", "ACorp", "ACorp")]
    aggregate = aggregate_ner_sources(sources, entity_merge_mode="exact")
    found = [find_entity(aggregate, key) for key in ("A-Corp::org", "acorp::ORG")]
    assert [row and (row["text"], row["mentions"]) for row in found] == [("A-Corp", 1), ("ACorp", 2)]
