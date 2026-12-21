"""SQLite-backed report manager: owner-scoped CRUD over curated reports.

Mirrors :class:`~docint.core.state.session_manager.SessionManager`'s store
plumbing (its ``_make_session_maker`` / ``_session_scope`` / owner-scoping
pattern) without any of its chat logic. Reports live in the same SQLite DB as
conversations, so both managers point at the same engine and tables.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

from loguru import logger
from sqlalchemy import ColumnElement, or_
from sqlalchemy.orm import Session

from docint.core.retention import ExpiringItem, inherit
from docint.core.retention_sources import report_item_expiry
from docint.core.state.base import _make_session_maker
from docint.core.state.report import Report
from docint.core.state.report_item import ReportItem

if TYPE_CHECKING:
    from docint.core.rag import RAG

# Keys per backfill lookup: SQLite caps host parameters at 999, and a batch
# may carry REPORT_BATCH_MAX_ITEMS of them.
_BACKFILL_KEY_CHUNK = 500


def _without_collection() -> ColumnElement[bool]:
    """Match a report that names no collection: ``NULL``, or the blank name an old client could send."""
    return or_(Report.collection_name.is_(None), Report.collection_name == "")


def _belongs(report: Report, owner: str | None, collection: str | None) -> bool:
    """Whether ``report`` is ``owner``'s and, when a ``collection`` is named, in that collection."""
    return report.owner == owner and (collection is None or report.collection_name == collection)


def _aware_utc(value: datetime | None) -> datetime | None:
    """Read a stored timestamp as aware UTC (SQLite keeps them naive).

    Args:
        value (datetime | None): As stored.

    Returns:
        datetime | None: Aware UTC, or ``None``.
    """
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


@dataclass(slots=True)
class ReportManager:
    """Owns curated-report persistence, scoped to the calling principal.

    Every method is owner-scoped: a report owned by a different principal is
    treated as not found (``None``/``[]``/``False``), so the API layer can
    return 404 without leaking whether the id exists — the same posture as
    :class:`SessionManager`.
    """

    rag: RAG
    _SessionMaker: Any | None = field(default=None, init=False, repr=False)
    session_store: str = field(default="", init=False)

    def __post_init__(self) -> None:
        """Adopt the RAG's configured session-store URL."""
        self.session_store = self.rag.session_store

    def init_session_store(self, db_url: str | None = None) -> None:
        """Initialize the report store (shares the conversations DB).

        Args:
            db_url (str | None): Optional database URL to override the default.
        """
        if db_url:
            self.session_store = db_url
        self._SessionMaker = _make_session_maker(self.session_store)

    def init_session_store_if_needed(self) -> None:
        """Initialize the store lazily on first use."""
        if self._SessionMaker is None:
            self.init_session_store()

    @contextmanager
    def _session_scope(self) -> Iterator[Session]:
        """Provide a transactional scope around a series of operations.

        Yields:
            Iterator[Session]: A new database session.

        Raises:
            RuntimeError: If the SessionMaker is not initialized.
        """
        self.init_session_store_if_needed()
        if self._SessionMaker is None:
            raise RuntimeError("SessionMaker is not initialized.")
        session = self._SessionMaker()
        try:
            yield session
        finally:
            session.close()

    @contextmanager
    def _write_scope(self) -> Iterator[Session]:
        """A session whose transaction holds the database's write lock from its first statement.

        Every write reads the report first to check whose it is. Under SQLite's
        default deferred transaction that read takes no lock, so before the
        write the report could be deleted and its id, which SQLite reuses,
        taken by another owner's; the write would then land on that report.
        ``BEGIN IMMEDIATE`` takes the lock first, so the check, the write and
        the read-back see one state, and other writers wait for the commit.

        Yields:
            Iterator[Session]: A session already inside its write transaction.
        """
        with self._session_scope() as session:
            if session.get_bind().dialect.name == "sqlite":
                session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            yield session

    # --- serialization helpers ---
    @staticmethod
    def _item_to_dict(item: ReportItem) -> dict[str, Any]:
        """Serialize a :class:`ReportItem`, decoding its JSON snapshot."""
        raw = cast(str | None, item.snapshot)
        try:
            snapshot: dict[str, Any] = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            snapshot = cast(dict[str, Any], {})
        created = cast(datetime | None, item.created_at)
        return {
            "id": item.id,
            "artifact_type": item.artifact_type,
            "dedupe_key": item.dedupe_key,
            "position": item.position,
            "note": item.note,
            "snapshot": snapshot,
            "created_at": created.isoformat() if created else None,
        }

    def _serialize_report(self, s: Session, report: Report, *, include_items: bool = True) -> dict[str, Any]:
        """Serialize a :class:`Report`, querying items fresh and ordered.

        Items are re-queried (rather than read off ``report.items``) so the
        returned order always reflects the latest ``position`` even after an
        in-session reorder, regardless of relationship-cache staleness.
        """
        created = cast(datetime | None, report.created_at)
        updated = cast(datetime | None, report.updated_at)
        overview_raw = cast(str | None, report.collection_overview_snapshot)
        data: dict[str, Any] = {
            "id": report.id,
            "title": report.title,
            "collection_name": report.collection_name,
            "operator": report.operator,
            "reference_number": report.reference_number,
            "show_toc": True if report.show_toc is None else bool(report.show_toc),
            "show_collection_overview": (
                True if report.show_collection_overview is None else bool(report.show_collection_overview)
            ),
            "collection_overview": json.loads(overview_raw) if overview_raw else None,
            "session_id": report.session_id,
            "created_at": created.isoformat() if created else None,
            "updated_at": updated.isoformat() if updated else None,
        }
        if include_items:
            items = (
                s.query(ReportItem).filter_by(report_id=report.id).order_by(ReportItem.position, ReportItem.id).all()
            )
            data["items"] = [self._item_to_dict(i) for i in items]
            data["item_count"] = len(items)
        else:
            data["item_count"] = s.query(ReportItem).filter_by(report_id=report.id).count()
        return data

    def _commit_returning(self, s: Session, record: Report | ReportItem) -> dict[str, Any]:
        """Flush a write, read ``record`` back, then commit, and return what was read.

        The read comes before the commit, while the write still locks out other
        writers. Read after it, the record could be deleted and its id, which
        SQLite reuses, taken by another owner's, which would then be returned.

        Args:
            s (Session): The session holding the write.
            record (Report | ReportItem): The written report or item.

        Returns:
            dict[str, Any]: The record as it was written.
        """
        s.flush()
        s.refresh(record)
        data = self._serialize_report(s, record) if isinstance(record, Report) else self._item_to_dict(record)
        s.commit()
        return data

    # --- report CRUD ---
    def create_report(
        self,
        *,
        title: str,
        owner: str | None,
        collection_name: str | None = None,
        operator: str | None = None,
        reference_number: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new, empty report owned by ``owner``.

        Args:
            title (str): Human-readable report title.
            owner (str | None): The principal that owns this report.
            collection_name (str | None): Collection the report is scoped to.
            operator (str | None): Case worker ("Bearbeiter/-in").
            reference_number (str | None): File reference ("Aktenzeichen").
            session_id (str | None): Optional originating chat session.

        Returns:
            dict[str, Any]: The created report (with an empty item list).
        """
        with self._write_scope() as s:
            report = Report(
                title=title or "Untitled report",
                owner=cast(Any, owner),
                collection_name=cast(Any, collection_name),
                operator=cast(Any, operator),
                reference_number=cast(Any, reference_number),
                session_id=cast(Any, session_id),
            )
            s.add(report)
            return self._commit_returning(s, report)

    def list_reports(self, owner: str | None, collection: str | None = None) -> list[dict[str, Any]]:
        """List the caller's reports, most-recently-updated first.

        Args:
            owner (str | None): The principal whose reports to list.
            collection (str | None): Optional collection filter.

        Returns:
            list[dict[str, Any]]: Report summaries (no item bodies).
        """
        with self._session_scope() as s:
            query = s.query(Report).filter(Report.owner == owner)
            if collection is not None:
                query = query.filter(Report.collection_name == collection)
            reports = query.order_by(Report.updated_at.desc(), Report.id.desc()).all()
            return [self._serialize_report(s, r, include_items=False) for r in reports]

    def list_unassigned_reports(self, owner: str | None) -> list[dict[str, Any]]:
        """List the caller's reports that belong to no collection, most-recently-updated first.

        A report created before every report had to name its collection has
        none, and no collection-scoped route reaches it. This is how such a
        report is found again, so :meth:`assign_collection` can place it.

        Args:
            owner (str | None): The principal whose reports to list.

        Returns:
            list[dict[str, Any]]: Report summaries (no item bodies).
        """
        with self._session_scope() as s:
            reports = (
                s.query(Report)
                .filter(Report.owner == owner, _without_collection())
                .order_by(Report.updated_at.desc(), Report.id.desc())
                .all()
            )
            return [self._serialize_report(s, r, include_items=False) for r in reports]

    def assign_collection(self, report_id: int, owner: str | None, collection: str) -> dict[str, Any] | None:
        """Place a report that belongs to no collection into ``collection``.

        Only a report without a collection is assigned, so this can never move
        a report from one collection to another. The check and the write are
        one conditional ``UPDATE``: two concurrent calls cannot both see the
        report unassigned and each write a different collection. The report is
        read back before the commit, while the write still locks out other
        writers: read after it, the report could be deleted and its id, which
        SQLite reuses, taken by another owner's report, which would then be
        returned.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the assignment.
            collection (str): The logical collection to place the report in.

        Returns:
            dict[str, Any] | None: The updated report, or ``None`` when it is
                missing, not owned by ``owner``, or already in a collection.
        """
        with self._write_scope() as s:
            matched = (
                s.query(Report)
                .filter(Report.id == report_id, Report.owner == owner, _without_collection())
                .update(
                    {Report.collection_name: collection, Report.updated_at: datetime.now(UTC)},
                    synchronize_session=False,
                )
            )
            if not matched:
                s.rollback()
                return None
            report = s.get(Report, report_id)
            assigned = self._serialize_report(s, report) if report is not None else None
            s.commit()
            return assigned

    def get_report(self, report_id: int, owner: str | None, *, collection: str | None = None) -> dict[str, Any] | None:
        """Return a report the caller owns, including its ordered items.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the report.
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            dict[str, Any] | None: The report, or ``None`` when missing, not
                owned by ``owner``, or in another collection.
        """
        with self._session_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            return self._serialize_report(s, report)

    def get_dedupe_keys(self, report_id: int, owner: str | None, *, collection: str) -> frozenset[str] | None:
        """Return the dedupe keys a report holds, without decoding its snapshots.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the report.
            collection (str): The request's collection, which the report must belong to.

        Returns:
            frozenset[str] | None: The keys, or ``None`` when the report is
                missing, not owned by ``owner``, or in another collection.
        """
        with self._session_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            return frozenset(key for (key,) in s.query(ReportItem.dedupe_key).filter_by(report_id=report_id))

    def get_report_meta(self, report_id: int, owner: str | None) -> dict[str, Any] | None:
        """Return an owned report's identity without loading its items.

        :meth:`get_report` decodes every item's snapshot — megabytes for a
        report with a few hundred findings and their frozen thumbnails — which
        a route that only gates on ownership or names a file must not pay.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the report.

        Returns:
            dict[str, Any] | None: ``id``, ``title``, ``collection_name``,
                ``created_at`` and ``updated_at`` (ISO, formatted as
                :meth:`get_report` formats them), or ``None`` when missing or
                not owned by ``owner``.
        """
        with self._session_scope() as s:
            row = (
                s.query(
                    Report.id,
                    Report.owner,
                    Report.title,
                    Report.collection_name,
                    Report.created_at,
                    Report.updated_at,
                )
                .filter(Report.id == report_id)
                .one_or_none()
            )
            if row is None:
                return None
            row_id, row_owner, title, collection_name, created, updated = row
            if row_owner != owner:
                return None
            return {
                "id": row_id,
                "title": title,
                "collection_name": collection_name,
                "created_at": created.isoformat() if created else None,
                "updated_at": updated.isoformat() if updated else None,
            }

    def update_report(
        self,
        report_id: int,
        owner: str | None,
        *,
        title: str | None = None,
        operator: str | None = None,
        reference_number: str | None = None,
        show_toc: bool | None = None,
        show_collection_overview: bool | None = None,
        collection: str | None = None,
    ) -> dict[str, Any] | None:
        """Update a report the caller owns.

        Only fields passed as non-``None`` are written, so a caller can patch
        one field at a time; pass an empty string to clear a field.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the update.
            title (str | None): New title, when provided.
            operator (str | None): New case worker, when provided.
            reference_number (str | None): New file reference, when provided.
            show_toc (bool | None): Whether the exports render a contents
                section, when provided.
            show_collection_overview (bool | None): Whether the exports render
                the collection's document overview section, when provided.
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            dict[str, Any] | None: The updated report, or ``None`` when missing,
                not owned by ``owner``, or in another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            if title is not None:
                report.title = cast(Any, title)
            if operator is not None:
                report.operator = cast(Any, operator)
            if reference_number is not None:
                report.reference_number = cast(Any, reference_number)
            if show_toc is not None:
                report.show_toc = cast(Any, show_toc)
            if show_collection_overview is not None:
                report.show_collection_overview = cast(Any, show_collection_overview)
            return self._commit_returning(s, report)

    def set_collection_overview_snapshot(
        self,
        report_id: int,
        owner: str | None,
        snapshot: dict[str, Any] | None,
        *,
        collection: str | None = None,
    ) -> dict[str, Any] | None:
        """Store (or clear) a report's frozen collection-overview snapshot.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the write.
            snapshot (dict | None): The overview snapshot to freeze, or ``None``
                to clear it.
            collection (str | None): The collection the snapshot describes,
                which the report must belong to; ``None`` checks only the owner.

        Returns:
            dict | None: The updated report, or ``None`` when missing, not
                owned, or in another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            report.collection_overview_snapshot = cast(
                Any, json.dumps(snapshot, ensure_ascii=False) if snapshot is not None else None
            )
            if snapshot is not None:
                self._lower_report_expiry(report, "collection_overview", snapshot)
            return self._commit_returning(s, report)

    def due_reports(self, now: datetime) -> list[tuple[int, str | None, str | None]]:
        """List reports whose inherited deadline has been reached.

        Args:
            now (datetime): The current time.

        Returns:
            list[tuple[int, str | None, str | None]]: ``(id, owner, logical collection)``.
        """
        with self._session_scope() as s:
            rows = (
                s.query(Report.id, Report.owner, Report.collection_name)
                .filter(Report.expires_at.is_not(None), Report.expires_at <= now.replace(tzinfo=None))
                .all()
            )
            return [(int(row[0]), row[1], row[2]) for row in rows]

    def report_ids(self) -> set[int]:
        """Return the id of every report.

        Returns:
            set[int]: All report ids, any owner.
        """
        with self._session_scope() as s:
            return {int(row[0]) for row in s.query(Report.id).all()}

    def reports_without_deadline(self) -> list[tuple[int, str | None, str | None]]:
        """List reports no deadline was stamped on yet (they predate retention).

        Returns:
            list[tuple[int, str | None, str | None]]: ``(id, owner, logical collection)``.
        """
        with self._session_scope() as s:
            rows = s.query(Report.id, Report.owner, Report.collection_name).filter(Report.expires_at.is_(None)).all()
            return [(int(row[0]), row[1], row[2]) for row in rows]

    def set_report_expiry(self, report_id: int, expires_at: datetime) -> None:
        """Stamp a report's deadline (lowering only).

        Args:
            report_id (int): The report.
            expires_at (datetime): The deadline.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None:
                return
            current = report.expires_at
            if current is not None and current.tzinfo is None:
                current = current.replace(tzinfo=UTC)
            lowered = inherit(current, expires_at)
            if lowered != current:
                report.expires_at = lowered
                s.commit()

    def expiring_reports(self, until: datetime | None) -> list[ExpiringItem]:
        """Return every owner's reports with a deadline by ``until``.

        Args:
            until (datetime | None): The horizon; ``None`` for every deadline.

        Returns:
            list[ExpiringItem]: With the logical collection the report was built from.
        """
        with self._session_scope() as s:
            query = s.query(Report).filter(Report.expires_at.is_not(None))
            if until is not None:
                query = query.filter(Report.expires_at <= until.astimezone(UTC).replace(tzinfo=None))
            return [
                ExpiringItem(
                    "report",
                    None,
                    report.collection_name,
                    report.owner,
                    str(report.id),
                    report.title,
                    _aware_utc(report.created_at),
                    _aware_utc(report.expires_at),
                )
                for report in query.all()
            ]

    def shift_report_expiries(self, sooner: timedelta, *, floor: datetime) -> int:
        """Move every report's deadline ``sooner`` forward, never before ``floor`` and never later.

        Args:
            sooner (timedelta): How much shorter the period became.
            floor (datetime): The end of the new notice period.

        Returns:
            int: Reports whose deadline moved.
        """
        moved = 0
        with self._write_scope() as s:
            for report in s.query(Report).filter(Report.expires_at.is_not(None)).all():
                current = _aware_utc(report.expires_at)
                if current is None:
                    continue
                lowered = min(current, max(current - sooner, floor))
                if lowered != current:
                    report.expires_at = lowered
                    moved += 1
            s.commit()
        return moved

    def clear_report_expiries(self) -> int:
        """Forget every report's deadline, for the sweep to stamp again under a new period.

        Returns:
            int: Reports cleared.
        """
        with self._write_scope() as s:
            cleared = (
                s.query(Report)
                .filter(Report.expires_at.is_not(None))
                .update({Report.expires_at: None}, synchronize_session=False)
            )
            s.commit()
        return int(cleared)

    def delete_report(self, report_id: int, owner: str | None, *, collection: str | None = None) -> bool:
        """Delete a report (and its items) the caller owns.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the deletion.
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            bool: ``True`` if deleted, ``False`` when missing, not owned, or in
                another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return False
            s.delete(report)
            s.commit()
            return True

    def delete_reports_for_collection(self, owner: str | None, logical: str) -> list[int]:
        """Delete every report ``owner`` built from logical collection ``logical``.

        Part of a collection's delete cascade. Keyed on the owner as well as
        the name because a report stores the *logical* collection name, which
        another owner may share. Deletes ORM objects rather than issuing a bulk
        DELETE so each report's items cascade with it.

        Args:
            owner (str | None): The collection's owner.
            logical (str): The user-visible collection name.

        Returns:
            list[int]: The ids of the deleted reports, so what was derived from
                them (a rendered PDF) can follow.
        """
        with self._write_scope() as s:
            reports = s.query(Report).filter(Report.owner == owner, Report.collection_name == logical).all()
            ids = [report.id for report in reports]
            for report in reports:
                s.delete(report)
            s.commit()
            return ids

    # --- item operations ---
    def add_item(
        self,
        report_id: int,
        owner: str | None,
        *,
        artifact_type: str,
        dedupe_key: str,
        snapshot: dict[str, Any],
        note: str | None = None,
        collection: str | None = None,
    ) -> dict[str, Any] | None:
        """Append an artifact snapshot to a report, idempotently.

        If ``(report_id, dedupe_key)`` already exists the existing item is
        returned unchanged (re-adding the same view is a no-op). Two adds of
        one finding cannot both insert: the write lock makes the check and the
        insert one step, so the second add finds the first one's item.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the add.
            artifact_type (str): ``chat_answer`` | ``entity_finding`` |
                ``hate_speech_finding`` | ``summary``.
            dedupe_key (str): Type-prefixed stable key (see :class:`ReportItem`).
            snapshot (dict[str, Any]): Frozen artifact content (JSON-serializable).
            note (str | None): Optional investigator note.
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            dict[str, Any] | None: The added (or pre-existing) item, or
                ``None`` when the report is missing, not owned by ``owner``, or
                in another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            existing = s.query(ReportItem).filter_by(report_id=report_id, dedupe_key=dedupe_key).one_or_none()
            if existing is not None:
                return self._item_to_dict(existing)
            position = s.query(ReportItem).filter_by(report_id=report_id).count()
            item = self._stage_item(
                s,
                report,
                artifact_type=artifact_type,
                dedupe_key=dedupe_key,
                snapshot=snapshot,
                note=note,
                position=position,
            )
            self._lower_report_expiry(report, artifact_type, snapshot)
            report.updated_at = cast(Any, datetime.now(UTC))
            return self._commit_returning(s, item)

    def add_items(
        self,
        report_id: int,
        owner: str | None,
        *,
        items: list[dict[str, Any]],
        collection: str | None = None,
    ) -> dict[str, Any] | None:
        """Append many artifact snapshots to a report in one transaction.

        The batch counterpart of :meth:`add_item`, backing the Analysis
        screens' "Add all" control. Each entry carries the same fields
        ``add_item`` takes as keywords (``artifact_type``, ``dedupe_key``,
        ``snapshot``, optional ``note``) and is staged through the same
        helper, so the two paths cannot drift apart.

        Dedupe is by ``dedupe_key`` against both what the report already holds
        and what earlier entries of this same batch staged — a key the report
        has, or one repeated inside the batch, counts as skipped rather than
        stored twice. Counts are returned instead of the items themselves: a
        batch of hundreds is answered by one report refetch on the client, not
        by echoing every snapshot back over the wire.

        One amendment is accepted on an already-stored snapshot: a
        ``translation`` it lacks, counted as ``updated``. Findings are usually
        added before anyone translates them, and a frozen snapshot is
        otherwise never revisited. A stored translation is never replaced — it
        is the one the investigator saw when they added the finding.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the adds.
            items (list[dict[str, Any]]): Per-item ``add_item`` kwargs.
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            dict[str, Any] | None: ``{"added", "skipped", "updated",
                "item_count"}``, or ``None`` when the report is missing, not
                owned by ``owner``, or in another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            rows = s.query(ReportItem.dedupe_key).filter_by(report_id=report_id).all()
            stored_keys = {str(r[0]) for r in rows}
            seen = set(stored_keys)
            position = len(stored_keys)
            added = 0
            # Translations offered for findings already stored, first one
            # winning. Keyed off the pre-batch set, so an item this batch adds
            # is never re-read.
            backfill: dict[str, dict[str, Any]] = {}
            for entry in items:
                dedupe_key = str(entry["dedupe_key"])
                if dedupe_key in seen:
                    if dedupe_key in stored_keys and dedupe_key not in backfill:
                        translation = (entry.get("snapshot") or {}).get("translation")
                        if isinstance(translation, dict):
                            backfill[dedupe_key] = translation
                    continue
                seen.add(dedupe_key)
                self._stage_item(
                    s,
                    report,
                    artifact_type=str(entry["artifact_type"]),
                    dedupe_key=dedupe_key,
                    snapshot=entry.get("snapshot") or {},
                    note=entry.get("note"),
                    position=position,
                )
                self._lower_report_expiry(report, str(entry["artifact_type"]), entry.get("snapshot") or {})
                position += 1
                added += 1
            updated = self._backfill_translations(s, report_id, backfill) if backfill else 0
            if added or updated:
                report.updated_at = cast(Any, datetime.now(UTC))
                s.commit()
            return {
                "added": added,
                "skipped": len(items) - added - updated,
                "updated": updated,
                "item_count": position,
            }

    @staticmethod
    def _backfill_translations(
        session: Any,
        report_id: int,
        translations: dict[str, dict[str, Any]],
    ) -> int:
        """Merge translations into stored snapshots lacking one (uncommitted).

        Keyed by dedupe key; returns how many snapshots gained one. Reads back
        only the items named, in chunks: snapshots carry frozen text and
        thumbnails, so loading the whole report to amend a handful would cost
        megabytes.
        """
        keys = list(translations)
        updated = 0
        for start in range(0, len(keys), _BACKFILL_KEY_CHUNK):
            chunk = keys[start : start + _BACKFILL_KEY_CHUNK]
            stored = (
                session.query(ReportItem)
                .filter(ReportItem.report_id == report_id, ReportItem.dedupe_key.in_(chunk))
                .all()
            )
            for item in stored:
                raw = cast(str | None, item.snapshot)
                try:
                    # Any, not dict: the isinstance guard below decides that.
                    snapshot: Any = json.loads(raw) if raw else {}
                except (TypeError, ValueError):
                    # As in _item_to_dict: leave an unreadable snapshot alone.
                    continue
                if not isinstance(snapshot, dict) or snapshot.get("translation"):
                    continue
                snapshot["translation"] = translations[str(item.dedupe_key)]
                item.snapshot = cast(Any, json.dumps(snapshot, ensure_ascii=False))
                updated += 1
        return updated

    def _lower_report_expiry(self, report: Report, artifact_type: str, snapshot: dict[str, Any]) -> None:
        """Lower a report's deadline to the earliest of the documents an item draws on.

        Best-effort: a failure leaves the deadline as it was and is logged.

        Args:
            report (Report): The report, inside the open transaction.
            artifact_type (str): The item's kind (``collection_overview`` for
                the overview snapshot, which is collection-wide).
            snapshot (dict[str, Any]): The item's frozen content.
        """
        try:
            logical = report.collection_name
            if not logical:
                return
            physical = self.rag.ensure_collection_owner_manager().resolve(report.owner, logical) or logical
            inherited = report_item_expiry(self.rag, str(physical), artifact_type, snapshot, now=datetime.now(UTC))
            if not isinstance(inherited, datetime):
                return
            current = report.expires_at
            if current is not None and current.tzinfo is None:
                current = current.replace(tzinfo=UTC)
            lowered = inherit(current, inherited)
            if lowered != current:
                report.expires_at = lowered
        except Exception as exc:
            # A date that may be later than this item's sources is worse than
            # none: the next sweep derives it again.
            report.expires_at = None
            logger.warning("Report deadline not updated; the next sweep derives it again: {}", exc)

    @staticmethod
    def _stage_item(
        session: Any,
        report: Report,
        *,
        artifact_type: str,
        dedupe_key: str,
        snapshot: dict[str, Any],
        note: str | None,
        position: int,
    ) -> ReportItem:
        """Add one item row to the session (uncommitted).

        The single place a :class:`ReportItem` is built, shared by
        :meth:`add_item` and :meth:`add_items` so the snapshot freeze (JSON
        dumped at add-time, never a live reference) stays identical on both
        paths.

        Args:
            session (Any): The open SQLAlchemy session.
            report (Report): The owned report being appended to.
            artifact_type (str): The item's artifact type.
            dedupe_key (str): Type-prefixed stable key.
            snapshot (dict[str, Any]): Frozen artifact content.
            note (str | None): Optional investigator note.
            position (int): The item's ordinal within the report.

        Returns:
            ReportItem: The staged (not yet committed) row.
        """
        item = ReportItem(
            report_id=report.id,
            artifact_type=artifact_type,
            dedupe_key=dedupe_key,
            position=position,
            note=note,
            snapshot=json.dumps(snapshot, ensure_ascii=False),
        )
        session.add(item)
        return item

    def remove_item(self, report_id: int, owner: str | None, item_id: int, *, collection: str | None = None) -> bool:
        """Remove a single item from a report the caller owns.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the removal.
            item_id (int): The item id.
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            bool: ``True`` if removed, ``False`` when the report/item is
                missing, not owned by ``owner``, or in another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return False
            item = s.get(ReportItem, item_id)
            if item is None or item.report_id != report_id:
                return False
            s.delete(item)
            report.updated_at = cast(Any, datetime.now(UTC))
            s.commit()
            return True

    def annotate_item(
        self,
        report_id: int,
        owner: str | None,
        item_id: int,
        *,
        note: str | None,
        collection: str | None = None,
    ) -> dict[str, Any] | None:
        """Set/clear the investigator note on an item.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the change.
            item_id (int): The item id.
            note (str | None): The new note (``None`` clears it).
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            dict[str, Any] | None: The updated item, or ``None`` when missing,
                not owned by ``owner``, or in another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            item = s.get(ReportItem, item_id)
            if item is None or item.report_id != report_id:
                return None
            item.note = cast(Any, note)
            report.updated_at = cast(Any, datetime.now(UTC))
            return self._commit_returning(s, item)

    def reorder_items(
        self,
        report_id: int,
        owner: str | None,
        item_ids: Sequence[int],
        *,
        collection: str | None = None,
    ) -> dict[str, Any] | None:
        """Reassign item positions to match ``item_ids`` order.

        Ids not belonging to the report are ignored; items omitted from
        ``item_ids`` keep their relative order after the listed ones.

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the reorder.
            item_ids (Sequence[int]): Desired item id order.
            collection (str | None): The request's collection, which the report
                must belong to; ``None`` checks only the owner.

        Returns:
            dict[str, Any] | None: The reordered report, or ``None`` when
                missing, not owned by ``owner``, or in another collection.
        """
        with self._write_scope() as s:
            report = s.get(Report, report_id)
            if report is None or not _belongs(report, owner, collection):
                return None
            items = (
                s.query(ReportItem).filter_by(report_id=report_id).order_by(ReportItem.position, ReportItem.id).all()
            )
            by_id = {cast(int, i.id): i for i in items}
            pos = 0
            seen: set[int] = set()
            for raw_id in item_ids:
                item = by_id.get(raw_id)
                if item is None:
                    continue
                item.position = cast(Any, pos)
                seen.add(raw_id)
                pos += 1
            for item in items:
                if cast(int, item.id) not in seen:
                    item.position = cast(Any, pos)
                    pos += 1
            report.updated_at = cast(Any, datetime.now(UTC))
            return self._commit_returning(s, report)

    def list_dedupe_keys(self, report_id: int, owner: str | None) -> list[str]:
        """Return the dedupe keys present in a report (for "already added" UI).

        Args:
            report_id (int): The report id.
            owner (str | None): The principal requesting the keys.

        Returns:
            list[str]: Dedupe keys, or ``[]`` when missing or not owned.
        """
        with self._session_scope() as s:
            report = s.get(Report, report_id)
            if report is None or report.owner != owner:
                return []
            rows = s.query(ReportItem.dedupe_key).filter_by(report_id=report_id).all()
            return [str(r[0]) for r in rows]
