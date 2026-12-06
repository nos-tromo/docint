"""Tests that a source resolves only to a file inside its own collection's source folder.

The path a preview or the session ZIP serves is read back from a point's
payload, and the payload is written from what a reader parsed out of an
uploaded file. Whatever it says, the file served must lie in the collection's
folder under ``QDRANT_SRC_DIR`` (or be a PDF figure the pipeline extracted),
and a name written into the ZIP must stay inside the archive.
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from loguru import logger

import docint.core.api as api_module

COLLECTION = "uabc__docs"
#: A synthetic document SHA-256, the name of a document's artifacts folder.
DOC_HASH = "0123456789abcdef" * 4


@pytest.fixture
def roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Point the sources, data and artifacts directories at fresh temp folders.

    Args:
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
        tmp_path (Path): Pytest temp directory.

    Returns:
        SimpleNamespace: ``sources`` (the root), ``own`` (this collection's
        folder), ``data`` and ``artifacts``.
    """
    sources = tmp_path / "sources"
    own = sources / COLLECTION
    own.mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    monkeypatch.setattr(api_module, "_resolve_qdrant_src_dir", lambda: sources)
    monkeypatch.setattr(api_module, "_resolve_data_dir", lambda: data)
    monkeypatch.setattr(api_module, "_resolve_artifacts_dir", lambda: artifacts)
    return SimpleNamespace(sources=sources, own=own, data=data, artifacts=artifacts)


def _stored(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any] | None) -> None:
    """Make the main collection answer every scroll with one point carrying *payload*.

    Args:
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
        payload (dict[str, Any] | None): The point's payload; ``None`` stores no point.
    """

    def scroll(collection_name: str, **_kw: Any) -> tuple[list[Any], None]:
        if payload is None or collection_name.endswith("_images"):
            return [], None
        return [SimpleNamespace(payload=payload)], None

    monkeypatch.setattr(api_module, "rag", SimpleNamespace(qdrant_client=SimpleNamespace(scroll=scroll)))


def _file(path: Path, body: bytes = b"synthetic") -> Path:
    """Write *body* to *path*, creating its folder.

    Args:
        path (Path): The file to create.
        body (bytes): Its content.

    Returns:
        Path: The real path of the written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return Path(os.path.realpath(path))


def test_a_stored_path_inside_the_collection_folder_resolves(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace
) -> None:
    """The ordinary case: the payload names an uploaded file of this collection."""
    doc = _file(roots.own / "report.pdf")
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(doc)})

    assert api_module._resolve_source_file_path(COLLECTION, "h") == doc


def test_a_stored_path_in_a_subfolder_of_the_collection_resolves(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace
) -> None:
    """A folder upload keeps its subfolders, and their files stay reachable."""
    dossier = _file(roots.own / "profile-a" / "dossier.json")
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(dossier)})

    assert api_module._resolve_source_file_path(COLLECTION, "h") == dossier


@pytest.mark.parametrize(
    "where",
    [
        lambda r: r.sources.parent / "elsewhere.sqlite3",
        lambda r: r.sources / "u999__other" / "report.pdf",
        lambda r: r.own / ".." / "u999__other" / "report.pdf",
        lambda r: r.data / "staged.pdf",
        lambda r: r.artifacts / DOC_HASH / "chunks.jsonl",
        lambda r: r.artifacts / DOC_HASH / "images" / "image-1-ab12.json",
        lambda r: r.artifacts / "not-a-hash" / "images" / "image-1-ab12.png",
        lambda r: r.artifacts / DOC_HASH / "images" / "notes.txt",
    ],
    ids=[
        "outside-every-root",
        "another-collection",
        "dot-dot",
        "data-dir",
        "artifact-not-a-figure",
        "figure-record",
        "figure-outside-a-document-folder",
        "not-a-figure-name",
    ],
)
def test_a_stored_path_outside_the_collection_folder_is_refused(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace, where: Any
) -> None:
    """A payload naming any file outside the collection's folder resolves to nothing."""
    target = where(roots)
    _file(Path(os.path.normpath(target)))
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(target)})

    assert api_module._resolve_source_file_path(COLLECTION, "h") is None


@pytest.mark.parametrize("key", ["path", "source_path"])
def test_the_fallback_path_keys_are_held_to_the_same_folder(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace, key: str
) -> None:
    """``path`` and ``source_path`` are read when ``file_path`` is missing, and checked alike."""
    outside = _file(roots.sources.parent / "elsewhere.txt")
    _stored(monkeypatch, {"file_hash": "h", key: str(outside)})

    assert api_module._resolve_source_file_path(COLLECTION, "h") is None


def test_a_link_inside_the_folder_pointing_out_of_it_is_refused(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace
) -> None:
    """The check is made on the real location, so a symlink cannot carry a read outside."""
    outside = _file(roots.sources.parent / "elsewhere.txt")
    link = roots.own / "innocent.pdf"
    link.symlink_to(outside)
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(link)})

    assert api_module._resolve_source_file_path(COLLECTION, "h") is None


def test_a_figure_the_pipeline_extracted_resolves(monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace) -> None:
    """An image point stored before thumbnails existed names its figure in the artifacts tree."""
    figure = _file(roots.artifacts / DOC_HASH / "images" / "image-1-ab12.png")
    _stored(monkeypatch, {"image_id": "h", "file_path": str(figure)})

    assert api_module._resolve_source_file_path(COLLECTION, "h") == figure


def test_a_file_name_hint_resolves_inside_the_folder(monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace) -> None:
    """With no point to read, the citation's file name is looked up in the collection's folder."""
    doc = _file(roots.own / "report.pdf")
    _stored(monkeypatch, None)

    assert api_module._resolve_source_file_path(COLLECTION, "h", filename_hint="report.pdf") == doc


@pytest.mark.parametrize(
    "hint",
    [
        "../u999__other/report.pdf",
        "{other}/report.pdf",
        "../../artifacts/{doc}/images/image-1-ab12.png",
        "{artifacts}/{doc}/images/image-1-ab12.png",
    ],
    ids=["relative", "absolute", "relative-to-a-figure", "absolute-to-a-figure"],
)
def test_a_file_name_hint_cannot_leave_the_folder(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace, hint: str
) -> None:
    """A relative or absolute name in the hint reaches neither another collection's file nor a figure."""
    other = roots.sources / "u999__other"
    _file(other / "report.pdf")
    _file(roots.artifacts / DOC_HASH / "images" / "image-1-ab12.png")
    _stored(monkeypatch, None)

    resolved = api_module._resolve_source_file_path(
        COLLECTION, "h", filename_hint=hint.format(other=other, artifacts=roots.artifacts, doc=DOC_HASH)
    )

    assert resolved is None


def test_a_file_name_hint_keeps_its_subfolder(monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace) -> None:
    """A folder upload's citation names a relative path, which resolves inside the folder."""
    dossier = _file(roots.own / "profile-a" / "dossier.json")
    _stored(monkeypatch, None)

    assert api_module._resolve_source_file_path(COLLECTION, "h", filename_hint="profile-a/dossier.json") == dossier


@pytest.mark.parametrize("collection", ["", ".", "..", "uabc__docs/../u999__other"])
def test_a_collection_that_is_not_one_folder_name_resolves_nothing(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace, collection: str
) -> None:
    """The collection names one folder under the sources root, never a path."""
    doc = _file(roots.sources / "u999__other" / "report.pdf")
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(doc)})

    assert api_module._resolve_source_file_path(collection, "h", filename_hint="report.pdf") is None


def test_a_name_with_a_nul_byte_resolves_nothing(monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace) -> None:
    """A path the OS cannot name is not served, and does not raise."""
    _file(roots.own / "report.pdf")
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(roots.own / "report.pdf\x00.txt")})

    assert api_module._resolve_source_file_path(COLLECTION, "h") is None

    _stored(monkeypatch, None)

    assert api_module._resolve_source_file_path(COLLECTION, "h", filename_hint="report\x00.pdf") is None


def test_a_stored_path_that_is_no_string_is_passed_over(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace
) -> None:
    """A non-string ``file_path`` is skipped for the next path key instead of failing the lookup."""
    doc = _file(roots.own / "report.pdf")
    _stored(monkeypatch, {"file_hash": "h", "file_path": 1234, "source_path": str(doc)})

    assert api_module._resolve_source_file_path(COLLECTION, "h") == doc


def test_a_refused_stored_path_is_logged_without_it(monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace) -> None:
    """The refusal is logged with the collection and hash, never the path the payload named."""
    outside = _file(roots.sources.parent / "elsewhere.sqlite3")
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(outside)})
    messages: list[str] = []
    handler = logger.add(messages.append, format="{message}", level="WARNING")
    try:
        assert api_module._resolve_source_file_path(COLLECTION, "h") is None
    finally:
        logger.remove(handler)

    assert any("Refused a stored source path" in m and COLLECTION in m for m in messages)
    assert not any("elsewhere.sqlite3" in m for m in messages)


def test_the_data_directory_is_no_longer_searched_by_name(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace
) -> None:
    """``DATA_PATH`` is shared by every user; a name found only there is not this collection's file."""
    _file(roots.data / "report.pdf")
    _stored(monkeypatch, {"file_hash": "h", "file_path": "/gone/report.pdf"})

    assert api_module._resolve_source_file_path(COLLECTION, "h") is None


def test_the_preview_answers_404_for_a_path_outside_the_folder(
    monkeypatch: pytest.MonkeyPatch, roots: SimpleNamespace
) -> None:
    """End to end: the route serves nothing for a payload pointing out of the collection."""
    outside = _file(roots.sources.parent / "elsewhere.sqlite3", b"not this collection's")
    _stored(monkeypatch, {"file_hash": "h", "file_path": str(outside)})
    monkeypatch.setattr(api_module, "_require_owned_collection", lambda collection, principal: COLLECTION)

    # No lifespan: the stand-in RAG carries none of the startup probes.
    resp = TestClient(api_module.app).get(
        "/sources/preview",
        params={"collection": "docs", "file_hash": "h"},
        headers={"X-Auth-User": "alice"},
    )

    assert resp.status_code == 404
    assert b"not this collection's" not in resp.content


@pytest.mark.parametrize(
    ("filename", "entry"),
    [
        ("report.pdf", "report.pdf"),
        ("profile-a/dossier.json", "profile-a/dossier.json"),
        ("../../escape.pdf", "escape.pdf"),
        ("/abs/escape.pdf", "abs/escape.pdf"),
        ("..\\..\\escape.pdf", "escape.pdf"),
        ("..", "stored.pdf"),
    ],
)
def test_a_zip_entry_name_stays_inside_the_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filename: str, entry: str
) -> None:
    """The name a citation carries is written into the ZIP without ``..`` or a leading slash."""
    stored = _file(tmp_path / "stored.pdf")
    history = [{"role": "assistant", "content": "a", "sources": [{"file_hash": "h", "filename": filename}]}]
    manager = SimpleNamespace(
        get_session_history=lambda session_id, owner: history,
        get_session_collection=lambda session_id, owner: COLLECTION,
    )
    monkeypatch.setattr(api_module, "rag", SimpleNamespace(ensure_session_manager=lambda: manager))
    monkeypatch.setattr(api_module, "_resolve_source_file_path", lambda collection, file_hash, **_kw: stored)

    files = api_module._collect_session_source_files("s1", "alice")

    assert files == [("h", (entry, stored))]
