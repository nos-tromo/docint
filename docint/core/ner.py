"""Named entity extraction aggregation and graph helpers.

This module provides pure helper functions for:
- canonicalizing entity/relation payloads
- collection-wide NER aggregation
- stats/search views
- lightweight derived graph construction for the entity graph view
"""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations
from typing import Any, Literal

from docint.core.entities.resolution import normalize_surface

EntityMergeMode = Literal["orthographic", "exact", "resolved"]
EntitySort = Literal["mentions", "name", "documents"]

#: Longest typed query checked against the entities' acronyms.
_MAX_ACRONYM_LENGTH = 10

_LOOKUP_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_ACRONYM_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
}
_SHORT_ALIAS_STOPWORDS = {
    "am",
    "an",
    "as",
    "at",
    "be",
    "by",
    "do",
    "go",
    "he",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "no",
    "of",
    "on",
    "or",
    "so",
    "to",
    "up",
    "us",
    "we",
}


def _safe_float(value: Any) -> float | None:
    """Return a float when possible, otherwise ``None``.

    Args:
        value (Any): Candidate numeric value.

    Returns:
        float | None: Parsed float or ``None``.
    """
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_type(value: Any) -> str:
    """Normalize entity type labels.

    Args:
        value (Any): Raw type/label value.

    Returns:
        str: Sanitized type label.
    """
    txt = str(value or "").strip()
    return txt if txt else "Unlabeled"


def normalize_entity_merge_mode(value: Any) -> EntityMergeMode:
    """Normalize entity-merge mode inputs.

    Args:
        value (Any): Requested merge mode.

    Returns:
        EntityMergeMode: Supported merge mode, defaulting to ``"orthographic"``.
    """
    mode = str(value or "").strip().lower()
    if mode == "exact":
        return "exact"
    if mode == "resolved":
        return "resolved"
    return "orthographic"


def _entity_key(text: str, entity_type: str) -> str:
    """Build an exact canonical entity key.

    Args:
        text (str): Entity text.
        entity_type (str): Entity type/label.

    Returns:
        str: Stable cluster key for entity aggregation.
    """
    return f"{text.lower()}::{entity_type.lower()}"


def _tokenize_lookup(text: str) -> list[str]:
    """Split text into alphanumeric lookup tokens.

    Args:
        text (str): Raw text to tokenize.

    Returns:
        list[str]: Lower-noise lookup tokens.
    """
    return _LOOKUP_TOKEN_RE.findall(str(text or ""))


def _compact_lookup(text: str) -> str:
    """Return an alphanumeric-only lowercase lookup string.

    Args:
        text (str): Raw text to compact.

    Returns:
        str: Lowercase compact lookup form.
    """
    return "".join(token.lower() for token in _tokenize_lookup(text))


def entity_cluster_key(
    text: str,
    entity_type: str,
    *,
    entity_merge_mode: EntityMergeMode = "orthographic",
) -> str:
    """Build an entity cluster key for the configured merge mode.

    Args:
        text (str): Entity text.
        entity_type (str): Entity type/label.
        entity_merge_mode (EntityMergeMode): Merge mode used for canonicalization.

    Returns:
        str: Stable cluster key for entity aggregation.
    """
    merge_mode = normalize_entity_merge_mode(entity_merge_mode)
    if merge_mode == "exact":
        return _entity_key(text, entity_type)

    compact = _compact_lookup(text) or str(text or "").strip().lower()
    return f"{compact}::{entity_type.lower()}"


def _resolved_cluster_key(
    text: str,
    entity_type: str,
    resolved_index: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Map an occurrence to a durable entity key via a resolved index.

    Args:
        text (str): Entity surface text.
        entity_type (str): Entity type/label.
        resolved_index (dict[str, Any]): Index produced by
            ``EntityStore.load_alias_index`` — ``alias_to_id`` keyed by
            ``(normalized_surface, type_lower)``, plus ``canonical`` and the
            ``case_normalize`` flag used at resolve time.

    Returns:
        tuple[str | None, str | None]: ``(cluster_key, canonical_override)`` —
        both ``None`` when the surface is not in the index (caller falls back
        to orthographic clustering).
    """
    alias_to_id: dict[tuple[str, str], str] = resolved_index.get("alias_to_id") or {}
    case_normalize = bool(resolved_index.get("case_normalize", True))
    norm = normalize_surface(text, case_normalize=case_normalize)
    entity_id = alias_to_id.get((norm, entity_type.lower()))
    if entity_id is None:
        return None, None
    canonical = (resolved_index.get("canonical") or {}).get(entity_id)
    return f"ent::{entity_id}", (str(canonical) if canonical else None)


def _entity_aliases(text: str) -> set[str]:
    """Build query-time aliases for an entity label.

    Args:
        text (str): Canonical entity text.

    Returns:
        set[str]: Alias set including compact and acronym forms.
    """
    entity_text = str(text or "").strip()
    if not entity_text:
        return set()

    aliases = {entity_text.lower()}
    compact = _compact_lookup(entity_text)
    if compact:
        aliases.add(compact)

    tokens = _tokenize_lookup(entity_text)
    significant = [tok for tok in tokens if tok.lower() not in _ACRONYM_STOPWORDS]
    if len(significant) >= 2:
        acronym = "".join(tok[0] for tok in significant if tok).lower()
        if len(acronym) >= 2:
            aliases.add(acronym)

    return aliases


def match_entity_text(entity_text: str, query: str) -> tuple[int, str] | None:
    """Return match rank and alias when a query refers to an entity.

    Lower ranks are stronger matches. The matcher keeps exact/full-name behavior,
    while also recognizing compact forms and short acronyms such as ``EU`` for
    ``European Union``.

    Args:
        entity_text (str): Canonical entity text.
        query (str): Raw user query or search input.

    Returns:
        tuple[int, str] | None: Tuple of ``(rank, matched_alias)`` or ``None`` when unmatched.
    """
    text = str(entity_text or "").strip()
    query_text = str(query or "").strip()
    if not text or not query_text:
        return None

    text_lower = text.lower()
    query_lower = query_text.lower()
    if query_lower == text_lower:
        return (0, text)
    if text_lower in query_lower:
        return (1, text)
    if query_lower in text_lower:
        return (2, text)

    text_compact = _compact_lookup(text)
    query_compact = _compact_lookup(query_text)
    if text_compact and query_compact:
        if query_compact == text_compact:
            return (0, text_compact)
        if len(query_compact) >= 3 and query_compact in text_compact:
            return (2, text_compact)

    query_tokens_raw = _tokenize_lookup(query_text)
    query_tokens = {token.lower() for token in query_tokens_raw}
    query_tokens_raw_set = set(query_tokens_raw)
    for alias in sorted(_entity_aliases(text)):
        if alias in {text_lower, text_compact}:
            continue
        if alias == query_lower:
            return (1, alias)
        if alias not in query_tokens:
            continue
        if alias in query_tokens_raw_set:
            return (1, alias)
        if len(alias) >= 3 or alias not in _SHORT_ALIAS_STOPWORDS:
            return (1, alias)

    return None


def normalize_entities(entities: list[Any] | None) -> list[dict[str, Any]]:
    """Normalize entity payloads.

    Args:
        entities (list[Any] | None): Raw entity list from source metadata.

    Returns:
        list[dict[str, Any]]: Sanitized entity dictionaries.
    """
    normalized: list[dict[str, Any]] = []
    for ent in entities or []:
        if not isinstance(ent, dict):
            continue
        text = str(ent.get("text") or ent.get("name") or "").strip()
        if not text:
            continue
        entity_type = _normalize_type(ent.get("type") or ent.get("label"))
        normalized.append(
            {
                "text": text,
                "type": entity_type,
                "score": _safe_float(ent.get("score")),
            }
        )
    return normalized


def normalize_relations(relations: list[Any] | None) -> list[dict[str, Any]]:
    """Normalize relation payloads.

    Args:
        relations (list[Any] | None): Raw relation list from source metadata.

    Returns:
        list[dict[str, Any]]: Sanitized relation dictionaries.
    """
    normalized: list[dict[str, Any]] = []
    for rel in relations or []:
        if not isinstance(rel, dict):
            continue
        head = str(rel.get("head") or rel.get("subject") or "").strip()
        tail = str(rel.get("tail") or rel.get("object") or "").strip()
        if not head or not tail:
            continue
        label = str(rel.get("label") or rel.get("type") or "rel").strip() or "rel"
        normalized.append(
            {
                "head": head,
                "tail": tail,
                "label": label,
                "score": _safe_float(rel.get("score")),
            }
        )
    return normalized


def _variant_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return sorted variant payloads for an entity row.

    Args:
        row (dict[str, Any]): Entity cluster row containing a ``variant_map``.

    Returns:
        list[dict[str, Any]]: List of variant dictionaries sorted by mention count and score.
    """
    variants: list[dict[str, Any]] = []
    for variant in row["variant_map"].values():
        variants.append(
            {
                "text": variant["text"],
                "mentions": int(variant["mentions"]),
                "best_score": variant.get("best_score"),
                "source_count": len(variant["sources"]),
            }
        )
    variants.sort(
        key=lambda item: (
            -int(item["mentions"]),
            -(float(item["best_score"]) if item.get("best_score") is not None else -1.0),
            str(item["text"]).lower(),
        )
    )
    return variants


def _canonical_variant_text(row: dict[str, Any]) -> str:
    """Choose the canonical display text for a merged entity row.

    Args:
        row (dict[str, Any]): Entity cluster row containing a ``variant_map``.

    Returns:
        str: Canonical display text for the entity row.
    """
    winner = min(
        row["variant_map"].values(),
        key=lambda item: (
            -int(item["mentions"]),
            -(float(item["best_score"]) if item.get("best_score") is not None else -1.0),
            int(item["first_seen"]),
        ),
    )
    return str(winner["text"])


def _add_lookup_key(index: dict[str, list[str]], lookup: str, key: str) -> None:
    """Append a cluster key to a lookup map without duplicates.

    Args:
        index (dict[str, list[str]]): Lookup map to update.
        lookup (str): Lookup key.
        key (str): Cluster key to append.
    """
    if not lookup:
        return
    keys = index.setdefault(lookup, [])
    if key not in keys:
        keys.append(key)


def _resolve_entity_reference(
    text: str,
    *,
    local_text_to_keys: dict[str, list[str]],
    local_compact_to_keys: dict[str, list[str]],
    global_text_to_keys: dict[str, list[str]],
    global_compact_to_keys: dict[str, list[str]],
    canonical_text_by_key: dict[str, str],
) -> tuple[str | None, str]:
    """Resolve a relation endpoint to a canonical entity when unambiguous.

    Args:
        text (str): Raw relation endpoint text.
        local_text_to_keys (dict[str, list[str]]): Local lookup map for exact text matches.
        local_compact_to_keys (dict[str, list[str]]): Local lookup map for compacted text matches.
        global_text_to_keys (dict[str, list[str]]): Global lookup map for exact text matches.
        global_compact_to_keys (dict[str, list[str]]): Global lookup map for compacted text matches.
        canonical_text_by_key (dict[str, str]): Mapping of cluster keys to canonical text.

    Returns:
        tuple[str | None, str]: Tuple containing the resolved cluster key (or None) and the canonical text.
    """
    raw = str(text or "").strip()
    if not raw:
        return None, ""

    text_lookup = raw.lower()
    compact_lookup = _compact_lookup(raw)
    for mapping in (
        local_text_to_keys.get(text_lookup, []),
        local_compact_to_keys.get(compact_lookup, []),
        global_text_to_keys.get(text_lookup, []),
        global_compact_to_keys.get(compact_lookup, []),
    ):
        if len(mapping) == 1:
            key = mapping[0]
            return key, str(canonical_text_by_key.get(key) or raw)

    return None, raw


def aggregate_ner_sources(
    sources: list[dict[str, Any]] | None,
    *,
    entity_merge_mode: EntityMergeMode = "orthographic",
    resolved_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate NER payloads across source rows.

    Args:
        sources (list[dict[str, Any]] | None): Source metadata rows containing optional ``entities`` and ``relations``.
        entity_merge_mode (EntityMergeMode): Entity clustering mode used for aggregation.
        resolved_index (dict[str, Any] | None): Durable entity index from
            ``EntityStore.load_alias_index``; required for ``"resolved"`` mode,
            which groups occurrences by canonical entity id and falls back to
            orthographic clustering for surfaces not yet resolved.

    Returns:
        dict[str, Any]: Aggregation dictionary used by stats/search/graph helpers.
    """
    merge_mode = normalize_entity_merge_mode(entity_merge_mode)
    use_resolved = merge_mode == "resolved" and resolved_index is not None
    canonical_overrides: dict[str, str] = {}
    entity_index: dict[str, dict[str, Any]] = {}
    relation_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    doc_index: dict[str, dict[str, Any]] = {}
    source_entity_sets: list[set[str]] = []
    pending_relations: list[dict[str, Any]] = []
    seen_counter = 0

    for src in sources or []:
        if not isinstance(src, dict):
            continue
        filename = str(src.get("filename") or src.get("file_path") or "Unknown")
        doc_entry = doc_index.setdefault(
            filename,
            {
                "filename": filename,
                "ie_source_count": 0,
                "entity_mentions": 0,
                "entity_counter": defaultdict(int),
            },
        )

        normalized_entities = normalize_entities(src.get("entities"))
        normalized_relations = normalize_relations(src.get("relations"))
        if normalized_entities or normalized_relations:
            doc_entry["ie_source_count"] += 1

        source_keys: set[str] = set()
        local_text_to_keys: dict[str, list[str]] = {}
        local_compact_to_keys: dict[str, list[str]] = {}

        for ent in normalized_entities:
            text = str(ent["text"])
            entity_type = str(ent["type"])
            if use_resolved and resolved_index is not None:
                resolved_key, canonical_override = _resolved_cluster_key(text, entity_type, resolved_index)
                if resolved_key is not None:
                    key = resolved_key
                    if canonical_override:
                        canonical_overrides[key] = canonical_override
                else:
                    key = entity_cluster_key(text, entity_type, entity_merge_mode="orthographic")
            else:
                key = entity_cluster_key(text, entity_type, entity_merge_mode=merge_mode)
            source_keys.add(key)
            _add_lookup_key(local_text_to_keys, text.lower(), key)
            _add_lookup_key(local_compact_to_keys, _compact_lookup(text), key)

            if key not in entity_index:
                entity_index[key] = {
                    "key": key,
                    "type": entity_type,
                    "mentions": 0,
                    "best_score": ent.get("score"),
                    "sources": set(),
                    "variant_map": {},
                }
            row = entity_index[key]
            row["mentions"] += 1
            row["sources"].add(filename)
            if ent.get("score") is not None:
                current = row.get("best_score")
                row["best_score"] = max(float(current), float(ent["score"])) if current is not None else ent["score"]

            variant_map = row["variant_map"]
            if text not in variant_map:
                variant_map[text] = {
                    "text": text,
                    "mentions": 0,
                    "best_score": ent.get("score"),
                    "sources": set(),
                    "first_seen": seen_counter,
                }
                seen_counter += 1
            variant_row = variant_map[text]
            variant_row["mentions"] += 1
            variant_row["sources"].add(filename)
            if ent.get("score") is not None:
                current = variant_row.get("best_score")
                variant_row["best_score"] = (
                    max(float(current), float(ent["score"])) if current is not None else ent["score"]
                )

            doc_entry["entity_mentions"] += 1
            doc_entry["entity_counter"][key] += 1

        if source_keys:
            source_entity_sets.append(source_keys)

        pending_relations.append(
            {
                "filename": filename,
                "relations": normalized_relations,
                "local_text_to_keys": local_text_to_keys,
                "local_compact_to_keys": local_compact_to_keys,
            }
        )

    entity_rows: list[dict[str, Any]] = []
    canonical_text_by_key: dict[str, str] = {}
    text_to_keys: dict[str, list[str]] = {}
    compact_to_keys: dict[str, list[str]] = {}
    for row in entity_index.values():
        canonical_text = canonical_overrides.get(row["key"]) or _canonical_variant_text(row)
        canonical_text_by_key[row["key"]] = canonical_text
        variants = _variant_rows(row)
        entity_row = {
            "key": row["key"],
            "text": canonical_text,
            "type": row["type"],
            "mentions": int(row["mentions"]),
            "best_score": row.get("best_score"),
            "sources": sorted(row["sources"]),
            "source_count": len(row["sources"]),
            "variant_count": len(variants),
            "variants": variants,
        }
        entity_rows.append(entity_row)

        _add_lookup_key(text_to_keys, canonical_text.lower(), row["key"])
        _add_lookup_key(text_to_keys, _compact_lookup(canonical_text), row["key"])
        _add_lookup_key(compact_to_keys, _compact_lookup(canonical_text), row["key"])
        for variant in variants:
            variant_text = str(variant["text"])
            _add_lookup_key(text_to_keys, variant_text.lower(), row["key"])
            _add_lookup_key(text_to_keys, _compact_lookup(variant_text), row["key"])
            _add_lookup_key(compact_to_keys, _compact_lookup(variant_text), row["key"])

    entity_rows.sort(key=lambda x: (-int(x["mentions"]), str(x["text"]).lower()))

    for pending in pending_relations:
        filename = str(pending["filename"])
        local_text_to_keys = dict(pending["local_text_to_keys"])
        local_compact_to_keys = dict(pending["local_compact_to_keys"])
        for rel in pending["relations"]:
            head_key, head_text = _resolve_entity_reference(
                str(rel["head"]),
                local_text_to_keys=local_text_to_keys,
                local_compact_to_keys=local_compact_to_keys,
                global_text_to_keys=text_to_keys,
                global_compact_to_keys=compact_to_keys,
                canonical_text_by_key=canonical_text_by_key,
            )
            tail_key, tail_text = _resolve_entity_reference(
                str(rel["tail"]),
                local_text_to_keys=local_text_to_keys,
                local_compact_to_keys=local_compact_to_keys,
                global_text_to_keys=text_to_keys,
                global_compact_to_keys=compact_to_keys,
                canonical_text_by_key=canonical_text_by_key,
            )
            label = str(rel["label"] or "rel")
            rel_key = (
                head_key or head_text.lower(),
                label.lower(),
                tail_key or tail_text.lower(),
            )
            if rel_key not in relation_index:
                relation_index[rel_key] = {
                    "head": head_text,
                    "head_key": head_key,
                    "tail": tail_text,
                    "tail_key": tail_key,
                    "label": label,
                    "mentions": 0,
                    "best_score": rel.get("score"),
                    "sources": set(),
                }
            row = relation_index[rel_key]
            row["mentions"] += 1
            row["sources"].add(filename)
            if rel.get("score") is not None:
                current = row.get("best_score")
                row["best_score"] = max(float(current), float(rel["score"])) if current is not None else rel["score"]

    relation_rows: list[dict[str, Any]] = []
    for row in relation_index.values():
        relation_rows.append(
            {
                "head": row["head"],
                "head_key": row.get("head_key"),
                "tail": row["tail"],
                "tail_key": row.get("tail_key"),
                "label": row["label"],
                "mentions": int(row["mentions"]),
                "best_score": row.get("best_score"),
                "sources": sorted(row["sources"]),
                "source_count": len(row["sources"]),
            }
        )
    relation_rows.sort(
        key=lambda x: (
            -int(x["mentions"]),
            str(x["head"]).lower(),
            str(x["label"]).lower(),
            str(x["tail"]).lower(),
        )
    )

    documents: list[dict[str, Any]] = []
    for doc in doc_index.values():
        ie_source_count = int(doc["ie_source_count"])
        entity_mentions = int(doc["entity_mentions"])
        entity_counter: dict[str, int] = dict(doc["entity_counter"])
        unique_entities = len(entity_counter)
        documents.append(
            {
                "filename": doc["filename"],
                "ie_source_count": ie_source_count,
                "entity_mentions": entity_mentions,
                "unique_entities": unique_entities,
                "entity_density": (float(entity_mentions) / float(ie_source_count) if ie_source_count > 0 else 0.0),
                "entity_counter": entity_counter,
            }
        )
    documents.sort(key=lambda x: (-int(x["entity_mentions"]), str(x["filename"])))

    return {
        "entities": entity_rows,
        "relations": relation_rows,
        "documents": documents,
        "source_entity_sets": source_entity_sets,
        "text_to_keys": text_to_keys,
        "compact_to_keys": compact_to_keys,
        "entity_merge_mode": merge_mode,
    }


def build_ner_stats(
    aggregate: dict[str, Any],
    *,
    top_k: int = 15,
    min_mentions: int = 2,
    entity_type: str | None = None,
    include_relations: bool = True,
) -> dict[str, Any]:
    """Build dashboard-friendly NER statistics from an aggregate payload.

    Args:
        aggregate (dict[str, Any]): Aggregated NER payload from ``aggregate_ner_sources``.
        top_k (int): Maximum number of entities and relations to include in the output.
        min_mentions (int): Minimum number of mentions for entities and relations to be included.
        entity_type (str | None): Optional filter to include only entities of a specific type/label.
        include_relations (bool): Whether to include relation statistics in the output.

    Returns:
        dict[str, Any]: Totals, top entities, entity-type rollups, top relations, doc stats.
    """
    entities_all = list(aggregate.get("entities") or [])
    relations_all = list(aggregate.get("relations") or [])
    documents_all = list(aggregate.get("documents") or [])

    type_filter = str(entity_type or "").strip().lower()
    entities = (
        [e for e in entities_all if str(e.get("type") or "").lower() == type_filter] if type_filter else entities_all
    )

    allowed_keys = {str(e.get("key") or "") for e in entities}
    if type_filter:
        relations = [
            r
            for r in relations_all
            if str(r.get("head_key") or "") in allowed_keys or str(r.get("tail_key") or "") in allowed_keys
        ]
    else:
        relations = relations_all

    totals = {
        "unique_entities": len(entities),
        "entity_mentions": int(sum(int(e.get("mentions", 0) or 0) for e in entities)),
        "unique_relations": len(relations) if include_relations else 0,
    }

    ranked_entities = [e for e in entities if int(e.get("mentions", 0) or 0) >= min_mentions]
    ranked_entities.sort(
        key=lambda x: (
            -int(x.get("mentions", 0) or 0),
            str(x.get("text") or "").lower(),
        )
    )
    top_entities = [
        {
            "text": row["text"],
            "type": row["type"],
            "mentions": int(row["mentions"]),
            "best_score": row.get("best_score"),
            "source_count": int(row.get("source_count", 0) or 0),
            "variant_count": int(row.get("variant_count", 0) or 0),
            "variants": list(row.get("variants") or []),
        }
        for row in ranked_entities[:top_k]
    ]

    type_rollup: dict[str, dict[str, Any]] = {}
    for ent in entities:
        label = str(ent.get("type") or "Unlabeled")
        entry = type_rollup.setdefault(label, {"type": label, "mentions": 0, "unique_entities": 0})
        entry["mentions"] += int(ent.get("mentions", 0) or 0)
        entry["unique_entities"] += 1
    entity_types = sorted(
        type_rollup.values(),
        key=lambda x: (-int(x["mentions"]), str(x["type"]).lower()),
    )

    top_relations: list[dict[str, Any]] = []
    if include_relations:
        ranked_relations = [r for r in relations if int(r.get("mentions", 0) or 0) >= min_mentions]
        ranked_relations.sort(
            key=lambda x: (
                -int(x.get("mentions", 0) or 0),
                str(x.get("head") or "").lower(),
                str(x.get("label") or "").lower(),
                str(x.get("tail") or "").lower(),
            )
        )
        top_relations = [
            {
                "head": row["head"],
                "label": row["label"],
                "tail": row["tail"],
                "mentions": int(row["mentions"]),
            }
            for row in ranked_relations[:top_k]
        ]

    documents: list[dict[str, Any]] = []
    for doc in documents_all:
        entity_counter = dict(doc.get("entity_counter") or {})
        if type_filter:
            filtered_keys = [k for k in entity_counter if k.rsplit("::", maxsplit=1)[-1] == type_filter]
            mentions = int(sum(entity_counter[k] for k in filtered_keys))
            unique_entities = len(filtered_keys)
        else:
            mentions = int(doc.get("entity_mentions", 0) or 0)
            unique_entities = int(doc.get("unique_entities", 0) or 0)
        if mentions < min_mentions:
            continue
        ie_source_count = int(doc.get("ie_source_count", 0) or 0)
        documents.append(
            {
                "filename": doc.get("filename"),
                "entity_mentions": mentions,
                "unique_entities": unique_entities,
                "ie_source_count": ie_source_count,
                "entity_density": (float(mentions) / float(ie_source_count) if ie_source_count else 0.0),
            }
        )
    documents.sort(key=lambda x: (-int(x["entity_mentions"]), str(x.get("filename") or "").lower()))

    return {
        "totals": totals,
        "top_entities": top_entities,
        "entity_types": entity_types,
        "top_relations": top_relations,
        "documents": documents,
    }


def search_entities(
    aggregate: dict[str, Any],
    *,
    q: str = "",
    entity_type: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Search canonicalized entities in aggregated NER payloads.

    Args:
        aggregate (dict[str, Any]): Aggregated NER payload from ``aggregate_ner_sources``.
        q (str): Search query string to match against entity texts.
        entity_type (str | None): Optional filter to include only entities of a specific type/label.
        limit (int): Maximum number of search results to return.

    Returns:
        list[dict[str, Any]]: List of matching entities sorted by relevance and mention count.
    """
    entities = list(aggregate.get("entities") or [])
    query = str(q or "").strip().lower()
    type_filter = str(entity_type or "").strip().lower()

    rows = []
    for ent in entities:
        if type_filter and str(ent.get("type") or "").lower() != type_filter:
            continue
        match = match_entity_text(str(ent.get("text") or ""), query) if query else None
        if query and match is None:
            continue
        rows.append(
            {
                "key": ent.get("key"),
                "text": ent.get("text"),
                "type": ent.get("type"),
                "mentions": int(ent.get("mentions", 0) or 0),
                "best_score": ent.get("best_score"),
                "source_count": int(ent.get("source_count", 0) or 0),
                "variant_count": int(ent.get("variant_count", 0) or 0),
                "variants": list(ent.get("variants") or []),
                "_match_rank": match[0] if match else 99,
                "_match_alias": match[1] if match else "",
            }
        )

    rows.sort(
        key=lambda x: (
            int(x.get("_match_rank", 99)),
            -int(x["mentions"]),
            str(x.get("text") or "").lower(),
        )
    )
    return [
        {key: value for key, value in row.items() if key not in {"_match_rank", "_match_alias"}}
        | {
            "match_rank": int(row.get("_match_rank", 99)),  # pyrefly: ignore[bad-argument-type]  # ner row dict values are Any
            "match_alias": str(row.get("_match_alias") or ""),
        }
        for row in rows[: max(1, int(limit))]
    ]


def _entity_listing_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return an aggregate entity as a list shows it.

    Args:
        row (dict[str, Any]): An ``entities`` row of :func:`aggregate_ner_sources`.

    Returns:
        dict[str, Any]: Name, type, counts and variants.
    """
    return {
        "text": row.get("text"),
        "type": row.get("type"),
        "mentions": int(row.get("mentions", 0) or 0),
        "best_score": row.get("best_score"),
        "source_count": int(row.get("source_count", 0) or 0),
        "variant_count": int(row.get("variant_count", 0) or 0),
        "variants": list(row.get("variants") or []),
    }


def _surfaces(row: dict[str, Any]) -> list[str]:
    """Return every form an aggregate entity is written in, its name first.

    Args:
        row (dict[str, Any]): An aggregate entity row.

    Returns:
        list[str]: The name, then the variants.
    """
    return [str(row.get("text") or ""), *(str(v.get("text") or "") for v in row.get("variants") or [])]


def _letters_and_digits(text: str) -> str:
    """Fold case and drop everything but letters and digits, in any script.

    Args:
        text (str): A surface form or query.

    Returns:
        str: The compact form.
    """
    return "".join(char for char in text.casefold() if char.isalnum())


def _listing_match(row: dict[str, Any], query: str) -> int | None:
    """Rank how a typed query matches an entity, for narrowing a list.

    Unlike :func:`match_entity_text`, an entity whose name merely occurs *in*
    the query does not match: while a reader is typing, that would put every
    short name above the ones they mean.

    Args:
        row (dict[str, Any]): An aggregate entity row.
        query (str): The query, not blank.

    Returns:
        int | None: ``0`` for the name itself or its acronym, ``1`` for a part
        of it, ``None`` without a match.
    """
    needle = query.casefold()
    compact = _letters_and_digits(query)
    may_be_acronym = needle.isalnum() and 2 <= len(needle) <= _MAX_ACRONYM_LENGTH
    partial = False
    for surface in _surfaces(row):
        folded = surface.casefold()
        compact_surface = _letters_and_digits(surface)
        if needle == folded or (compact and compact == compact_surface):
            return 0
        if may_be_acronym and " " in surface and needle in _entity_aliases(surface):
            return 0
        if needle in folded or (len(compact) >= 3 and compact in compact_surface):
            partial = True
    return 1 if partial else None


def list_entities(
    aggregate: dict[str, Any],
    *,
    q: str = "",
    entity_type: str | None = None,
    sort: EntitySort = "mentions",
    offset: int = 0,
    limit: int = 100,
) -> tuple[list[dict[str, Any]], int | None, int, list[dict[str, Any]]]:
    """Return one page of the aggregate's entities, with counts.

    Args:
        aggregate (dict[str, Any]): Aggregated NER payload from ``aggregate_ner_sources``.
        q (str): Text an entity's name or one of its variants must match;
            entities named exactly that come first.
        entity_type (str | None): Optional case-insensitive type filter.
        sort (EntitySort): Row order; ties are ordered by name.
        offset (int): Where the page starts.
        limit (int): Most rows to return.

    Returns:
        tuple[list[dict[str, Any]], int | None, int, list[dict[str, Any]]]: The
        rows, the next page's offset (``None`` at the end), the number of
        matches, and the matches of *q* per type regardless of *entity_type*.
    """
    query = " ".join(str(q or "").split())
    matches: list[tuple[int, dict[str, Any]]] = []
    for row in aggregate.get("entities") or []:
        if not str(row.get("text") or "").strip():
            continue
        rank = _listing_match(row, query) if query else 0
        if rank is not None:
            matches.append((rank, row))

    per_type: dict[str, int] = {}
    for _, row in matches:
        label = str(row.get("type") or "Unlabeled")
        per_type[label] = per_type.get(label, 0) + 1
    types = [
        {"type": label, "count": count}
        for label, count in sorted(per_type.items(), key=lambda item: (-item[1], item[0].lower()))
    ]

    wanted = str(entity_type or "").strip().lower()
    if wanted:
        matches = [match for match in matches if str(match[1].get("type") or "Unlabeled").lower() == wanted]

    count_key = {"mentions": "mentions", "documents": "source_count"}.get(sort)

    def order(match: tuple[int, dict[str, Any]]) -> tuple[int, int, str, str]:
        rank, row = match
        count = int(row.get(count_key, 0) or 0) if count_key else 0
        return (rank, -count, str(row.get("text") or "").casefold(), str(row.get("type") or ""))

    matches.sort(key=order)
    end = offset + limit
    page = [_entity_listing_row(row) for _, row in matches[offset:end]]
    return page, end if end < len(matches) else None, len(matches), types


def find_entity(aggregate: dict[str, Any], entity_key: str) -> dict[str, Any] | None:
    """Return the entity a ``"<text>::<type>"`` key names under any of its surfaces.

    Tries the name as written, then ignoring case, then ignoring everything but
    letters and digits; at each step an entity's own name wins over a variant.

    Args:
        aggregate (dict[str, Any]): Aggregated NER payload from ``aggregate_ner_sources``.
        entity_key (str): The key, as the SPA builds it from a mention.

    Returns:
        dict[str, Any] | None: The entity, ``None`` when there is none.
    """
    text, separator, entity_type = str(entity_key or "").rpartition("::")
    if not separator or not text.strip():
        return None
    wanted_type = (entity_type.strip() or "Unlabeled").lower()
    rows = [
        row for row in aggregate.get("entities") or [] if str(row.get("type") or "Unlabeled").lower() == wanted_type
    ]
    for form in (str.strip, str.casefold, _letters_and_digits):
        wanted = form(text)
        if not wanted:
            continue
        for row in rows:
            if form(str(row.get("text") or "")) == wanted:
                return _entity_listing_row(row)
        for row in rows:
            if any(form(surface) == wanted for surface in _surfaces(row)):
                return _entity_listing_row(row)
    return None


def build_entity_graph(
    aggregate: dict[str, Any],
    *,
    top_k_nodes: int = 100,
    min_edge_weight: int = 1,
) -> dict[str, Any]:
    """Build a lightweight graph from aggregated entities and relations.

    Args:
        aggregate (dict[str, Any]): Aggregated NER payload from ``aggregate_ner_sources``.
        top_k_nodes (int): Maximum number of nodes to include in the graph.
        min_edge_weight (int): Minimum weight for edges to be included in the graph.

    Returns:
        dict[str, Any]: Dictionary containing nodes, edges, and metadata about the graph.
    """
    entities = list(aggregate.get("entities") or [])
    relations = list(aggregate.get("relations") or [])
    source_entity_sets = list(aggregate.get("source_entity_sets") or [])
    text_to_keys = dict(aggregate.get("text_to_keys") or {})
    compact_to_keys = dict(aggregate.get("compact_to_keys") or {})

    selected_entities = entities[: max(1, int(top_k_nodes))]
    node_map: dict[str, dict[str, Any]] = {}
    for ent in selected_entities:
        key = str(ent["key"])
        node_map[key] = {
            "id": key,
            "text": ent.get("text"),
            "type": ent.get("type"),
            "mentions": int(ent.get("mentions", 0) or 0),
        }

    edge_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def _add_edge(source: str, target: str, label: str, kind: str, weight: int) -> None:
        """Add an edge to the edge index.

        Args:
            source (str): The source node ID.
            target (str): The target node ID.
            label (str): The label for the edge.
            kind (str): The kind of the edge (e.g., "relation" or "cooccurrence").
            weight (int): The weight of the edge.
        """
        if source == target:
            return
        if kind == "cooccurrence":
            source, target = sorted([source, target])
        edge_key = (source, target, label.lower(), kind)
        if edge_key not in edge_index:
            edge_index[edge_key] = {
                "source": source,
                "target": target,
                "label": label,
                "kind": kind,
                "weight": 0,
            }
        edge_index[edge_key]["weight"] += int(weight)

    def _resolve_graph_key(text: str, key: Any) -> str | None:
        """Resolve a relation endpoint to a node key when possible, using text and optional key hints.

        Args:
            text (str): Raw relation endpoint text.
            key (Any): Optional key hint that may directly match a node key.

        Returns:
            str | None: Resolved node key if found, otherwise None.
        """
        key_text = str(key or "")
        if key_text in node_map:
            return key_text
        text_lower = str(text or "").lower()
        compact = _compact_lookup(text)
        for candidates in (
            text_to_keys.get(text_lower, []),
            compact_to_keys.get(compact, []),
        ):
            for candidate in candidates:
                if candidate in node_map:
                    return str(candidate)
        return None

    for rel in relations:
        label = str(rel.get("label") or "rel")
        head_key = _resolve_graph_key(str(rel.get("head") or ""), rel.get("head_key"))
        tail_key = _resolve_graph_key(str(rel.get("tail") or ""), rel.get("tail_key"))
        if not head_key or not tail_key:
            continue
        _add_edge(
            head_key,
            tail_key,
            label=label,
            kind="relation",
            weight=int(rel.get("mentions", 1) or 1),
        )

    for keys in source_entity_sets:
        scoped = sorted([k for k in keys if k in node_map])
        if len(scoped) < 2:
            continue
        for left, right in combinations(scoped, 2):
            _add_edge(left, right, label="co_occurs", kind="cooccurrence", weight=1)

    edges = [edge for edge in edge_index.values() if int(edge.get("weight", 0) or 0) >= int(min_edge_weight)]
    edges.sort(
        key=lambda x: (
            -int(x.get("weight", 0) or 0),
            str(x.get("source") or ""),
            str(x.get("target") or ""),
        )
    )

    return {
        "nodes": list(node_map.values()),
        "edges": edges,
        "meta": {"node_count": len(node_map), "edge_count": len(edges)},
    }
