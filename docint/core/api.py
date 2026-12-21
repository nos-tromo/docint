"""FastAPI app exposing chat, ingestion, collection, and citation endpoints."""

import asyncio
import base64
import io
import json
import mimetypes
import os
import re
import secrets
import threading
import time
import uuid
import zipfile
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import asdict, dataclass, field
from dataclasses import replace as dataclass_replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

from anyio import to_thread
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from loguru import logger
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, field_validator, model_validator
from qdrant_client import models
from starlette.middleware.cors import CORSMiddleware

from docint import __version__
from docint.agents import (
    AgentOrchestrator,
    ClarificationConfig,
    ClarificationPolicy,
    ContextualUnderstandingAgent,
    QueryReformulationAgent,
    RAGRetrievalAgent,
    ResultValidationResponseAgent,
    RetrievalResult,
    SimpleClarificationAgent,
    SimpleUnderstandingAgent,
    Turn,
    is_weak_answer,
)
from docint.agents.assessment.bounded import NoSlot
from docint.agents.assessment.gate import agent_available, confirm_tools_rejection, tools_rejection_cached
from docint.agents.assessment.split import cited_sources
from docint.agents.history import build_prior_turn
from docint.agents.turn.keyword import KEYWORD_CHECKS_CHARS, render_keyword_checks
from docint.agents.turn.probe import probe_tools
from docint.agents.turn.topics import TOPIC_CHECKS_CHARS, render_topic_checks
from docint.agents.turn.workbench_tool import ANALYSIS_CHECKS_CHARS, CHART_BYTES, CHARTS_BYTES, render_analysis_checks
from docint.agents.types import AgentProgress
from docint.cli import ingest as ingest_module
from docint.core import audit, audit_ingest
from docint.core.audit import Operation, audited
from docint.core.audit_targets import (
    chunk_target,
    document_target,
    entity_target,
    filter_criteria,
    graph_target,
    report_items_target,
    report_target,
    session_target,
    topic_target,
    unit_target,
)
from docint.core.auth.cache_scope import CacheScopeMiddleware
from docint.core.auth.principal import Principal, check_principal_config, resolve_principal
from docint.core.errors import install_error_handlers
from docint.core.extract.bundle import build_bundle, build_single
from docint.core.extract.gather import scroll_collection
from docint.core.extract.store import ExtractStore
from docint.core.extract.units import Unit, partition, resolve_target
from docint.core.findings_view import (
    ENTITY_FINDING_PREFIX,
    HATE_FINDING_PREFIX,
    FindingsFilter,
    FindingsSort,
    select_findings,
)
from docint.core.ingest.ingestion_pipeline import NoSupportedFilesError
from docint.core.ingest.preprocess import get_preprocess_pool, shutdown_preprocess_pool, submit_file
from docint.core.jobs import IngestJobManager, IngestJobState, JobCancelled, JobStatus, PushEvent
from docint.core.ner import EntitySort
from docint.core.rag import RAG, EmptyIngestionError, IngestStats
from docint.core.retention import (
    ExpiringItem,
    RetentionPeriodState,
    SweepReport,
    inherit,
    is_due,
    is_warning_within,
    next_period_state,
    run_retention_loop,
)
from docint.core.retention_sources import extract_expiry, source_expiry
from docint.core.retrieval.visual import DEFAULT_RETRIEVAL_TARGET, RetrievalTarget
from docint.core.retrieval_filters import (
    build_metadata_filters,
    build_qdrant_filter,
    normalize_numeric_bound,
)
from docint.core.search.fields import SEARCH_FIELDS, UnknownSearchFieldError, field_indexes_ready
from docint.core.search.fulltext import KeywordTooShortError, parse_keywords
from docint.core.search.index import search_index_status
from docint.core.state.collection_owner_manager import validate_collection_name
from docint.core.state.pdf_progress import ProgressCallback
from docint.core.state.report_pdf_store import ReportPdfStore
from docint.core.state.report_render import (
    PNG_DATA_URI,
    PdfEngineUnavailableError,
    html_to_pdf,
    pdf_engine_available,
    render_pdf,
)
from docint.core.state.session_manager import SessionCollectionMismatchError, SessionGoneError
from docint.core.state.turn_analysis import served_analysis
from docint.core.topics.service import Action, TopicsRefused, progress_payload
from docint.core.topics.store import RUN_ID_PATTERN, TopicStore
from docint.utils import cache_scope
from docint.utils.audit_disclose import current_ledger
from docint.utils.audit_event import AiCall, Target, sha256_text
from docint.utils.audit_meter import TransferMeter, in_context, metering, staged_meter, take_staged
from docint.utils.cursor import InvalidCursorError
from docint.utils.duration import format_elapsed
from docint.utils.env_cfg import (
    DocumentRetentionConfig,
    PrincipalConfig,
    load_audit_env,
    load_corrective_retry_env,
    load_document_retention_env,
    load_extract_env,
    load_frontend_env,
    load_hate_speech_env,
    load_host_env,
    load_ingestion_env,
    load_language_env,
    load_metrics_env,
    load_ner_env,
    load_path_env,
    load_question_list_env,
    load_resolution_env,
    load_response_validation_env,
    load_summary_env,
    load_topics_env,
    load_workbench_env,
    resolve_enable_hybrid,
    set_offline_env,
)
from docint.utils.hashing import compute_file_hash
from docint.utils.logfmt import PARTIAL_UPLOAD_SUFFIX, describe_inputs, format_bytes
from docint.utils.logger_cfg import init_logger
from docint.utils.openai_cfg import EmbeddingEndpointError
from docint.utils.question_list import check_question_list, parse_question_lines
from docint.utils.topics_client import TopicsEndpointError
from docint.utils.translate_client import translate

# Names re-exported for test monkey-patching. pyrefly treats these as
# private re-exports without an explicit ``__all__``.
__all__ = [
    "RAG",
    "ClarificationConfig",
    "ClarificationPolicy",
    "EmptyIngestionError",
    "asyncio",
    "ingest_module",
]

init_logger()
# Announce the offline mode *after* the sink exists. Importing ``env_cfg``
# already applied the vars silently; logging it there would print on
# loguru's default handler, in a different format from every line after it.
set_offline_env()

# CORS allowlist for the Vite dev server during local development.
allowed_origins = load_host_env().cors_allowed_origins.split(",")


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Probe Qdrant on startup; close ingest-job subscriber streams on shutdown.

    The principal configuration is checked first, so a ``DOCINT_EDGE_SECRET``
    too short to accept stops startup rather than failing every request
    (``check_principal_config``, which also warns once when identity headers
    would be trusted from any caller). The data-protection audit chain starts
    next, before anything that could record an event, and closes last
    (``docs/audit.md``).

    The session store initializes (and migrates) eagerly here, and a failed
    migration is fatal: unlike Qdrant, an unwritable or stale sessions DB
    never self-heals, and serving anyway means every conversations query
    500s on the columns the skipped migration didn't add (this is exactly
    what a root-owned sessions volume did on a hardened host — ADR 0001).

    Qdrant is contacted lazily, so without the startup probe a mis-wired
    deployment (backend not on data-net, data-plane stack down) surfaces
    only at the first ingest or query. The probe logs a loud, actionable
    error but never blocks startup — Qdrant may come up after the backend,
    and the SQLite-backed endpoints work without it.

    ``GET /ingest/jobs/events`` never terminates on its own — each connection
    idles on a ping loop until the client disconnects. Without this, uvicorn's
    graceful shutdown (which waits on in-flight responses) would stall on
    every still-attached tab until the forced-exit timeout. ``job_manager`` is
    resolved as a module global at call time (defined further down this
    file), not at import time — the lifespan only ever runs long after the
    module has finished loading.

    With document retention on, the retention sweeper runs for the app's
    lifetime (``application.state.retention_task``, ``None`` while off) and
    is cancelled before the job registry stops, so shutdown waits for a
    delete in progress instead of abandoning it halfway.

    Args:
        application (FastAPI): The FastAPI application.

    Yields:
        None: Control while the application serves requests.
    """

    def _init_session_store() -> None:
        rag.ensure_session_manager().init_session_store_if_needed()

    principal_cfg = check_principal_config()
    auditor = _start_audit(principal_cfg)
    audit.install(auditor)
    try:
        retention = load_document_retention_env()
        await to_thread.run_sync(_init_session_store)
        await to_thread.run_sync(rag.probe_qdrant)
        await to_thread.run_sync(rag.probe_rerank_endpoint)
        await to_thread.run_sync(rag.reconcile_quantization)
        state = await to_thread.run_sync(partial(_record_retention_period, retention))
        application.state.retention_task = _start_retention_sweeper(retention, state)
        yield
        await _stop_retention_sweeper(application.state.retention_task)
        await job_manager.stop()
        shutdown_preprocess_pool()
    finally:
        audit.uninstall(auditor)
        auditor.close()


def _start_audit(principal_cfg: PrincipalConfig) -> audit.Auditor:
    """Start the process's audit chain and record the mode it runs in.

    Runs in the lifespan, after uvicorn forked, never at import: a forked
    worker would otherwise share the chain. An unknown action in
    ``AUDIT_REQUIRE_PURPOSE`` or an unusable ``AUDIT_OUTPUT`` stops startup.

    Args:
        principal_cfg (PrincipalConfig): How far the backend trusts identity headers.

    Returns:
        audit.Auditor: The started chain.
    """
    retention = load_document_retention_env()
    mode = {
        **audit.identity_mode(principal_cfg),
        "document_retention_days": retention.days,
        "retention_notice_days": retention.notice_days,
    }
    return audit.open_auditor(load_audit_env(), mode=mode)


#: Seconds from startup to the first retention sweep, and between sweeps.
_RETENTION_FIRST_SWEEP_S = 300.0
_RETENTION_SWEEP_INTERVAL_S = 86_400.0
#: Due documents deleted per collection per sweep, at most; the rest wait for the next one.
_RETENTION_SWEEP_LIMIT = 5_000


def _record_retention_period(retention: DocumentRetentionConfig) -> RetentionPeriodState | None:
    """Record the document retention period in force, set every deadline under it, and say so once.

    A period that is new on this host, or changed, takes effect now and
    deletes nothing for the notice period (``docs/retention.md``). The chain
    states the period, the notice and when it took effect
    (``admin`` / ``retention.config``).

    Args:
        retention (DocumentRetentionConfig): The period resolved from the environment.

    Returns:
        RetentionPeriodState | None: The recorded period, or ``None`` when it
            could not be recorded, which keeps the sweeper from starting.
    """
    if os.getenv("COLLECTION_RETENTION", "").strip():
        logger.warning("COLLECTION_RETENTION is no longer read; documents follow DOCUMENT_RETENTION_DAYS.")
    now = datetime.now(UTC)
    try:
        owners = rag.ensure_collection_owner_manager()
        previous = owners.retention_period()
        planned = next_period_state(previous, retention.days, retention.notice_days, now)
        _carry_derived_deadlines(previous, planned)
        state = owners.record_retention_period(retention.days, notice_days=retention.notice_days, now=now)
        rag.ensure_document_retention_manager().recompute(state, notice_days=retention.notice_days)
    except Exception as exc:
        logger.error("Could not record the document retention period: {}", exc)
        return None
    audit.current().emit(
        "admin",
        "retention.config",
        audit.SYSTEM_ACTOR,
        criteria={
            "period_days": retention.days,
            "notice_days": retention.notice_days,
            "since": state.set_at.isoformat(),
            "grace_until": None if state.days is None else state.grace_end(retention.notice_days).isoformat(),
            "in_force_days": state.in_force_days,
        },
    )
    logger.info(
        "Document retention | period={} notice={}d since={}",
        "off" if retention.days is None else f"{retention.days}d",
        retention.notice_days,
        state.set_at.isoformat(),
    )
    return state


def _carry_derived_deadlines(previous: RetentionPeriodState | None, state: RetentionPeriodState) -> None:
    """Carry chat and report deadlines over to a changed period, before it is recorded.

    A document's deadline under a shortened period is its ingest plus the new
    period, never before the new notice ends, and never later than the rule
    in force before the change allowed; a chat's or report's is its earliest
    source's. Stored deadlines already follow the recorded period, so a
    period shortened by ``n`` days against it moves every stored deadline
    ``n`` days forward, never inside the new notice and never later. A longer period keeps the earlier dates: nothing
    outlives its sources. Switching off clears them, as nothing is deleted
    then, and the first sweep after switching on stamps them afresh. Running
    before the period is recorded means a failure is retried at the next
    startup, where at worst it moves dates forward twice.

    Args:
        previous (RetentionPeriodState | None): The period recorded so far.
        state (RetentionPeriodState): The period about to be recorded (:func:`next_period_state`).
    """
    if previous is None or previous.days is None or previous.days == state.days:
        return
    sessions, reports = rag.ensure_session_manager(), rag.ensure_report_manager()
    if state.days is None:
        sessions.clear_session_expiries()
        reports.clear_report_expiries()
        return
    # The stored deadlines already follow the recorded period, so they move
    # by this change's own step; a lengthening keeps them.
    if state.days >= previous.days or state.grace_until is None:
        return
    sooner = timedelta(days=previous.days - state.days)
    floor = state.grace_until
    moved = sessions.shift_session_expiries(sooner, floor=floor) + reports.shift_report_expiries(sooner, floor=floor)
    logger.info(
        "Document retention shortened by {} days; {} chat and report deadlines moved forward.", sooner.days, moved
    )


def _start_retention_sweeper(
    retention: DocumentRetentionConfig, state: RetentionPeriodState | None
) -> asyncio.Task[None] | None:
    """Schedule the daily retention sweep, or nothing while retention is off.

    Without a recorded period there is no grace anchor, and deleting without
    one could skip the notice period, so the sweeper stays off until a
    startup manages to record it.

    Args:
        retention (DocumentRetentionConfig): The period resolved from the environment.
        state (RetentionPeriodState | None): The recorded period.

    Returns:
        asyncio.Task[None] | None: The running sweeper.
    """
    if not retention.enabled:
        return None
    if state is None:
        logger.error("Document retention is on but its period could not be recorded; nothing is deleted.")
        return None
    sweep = partial(_retention_sweep, retention, state, job_manager)
    return asyncio.create_task(
        run_retention_loop(sweep, first_delay=_RETENTION_FIRST_SWEEP_S, interval=_RETENTION_SWEEP_INTERVAL_S)
    )


async def _stop_retention_sweeper(task: asyncio.Task[None] | None) -> None:
    """Cancel the sweeper and wait for it; a delete in progress finishes first.

    Args:
        task (asyncio.Task[None] | None): From :func:`_start_retention_sweeper`.
    """
    if task is None:
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


async def _retention_sweep(
    retention: DocumentRetentionConfig, state: RetentionPeriodState, jobs: IngestJobManager
) -> SweepReport:
    """Run one retention sweep and log its summary line.

    In order: repair the document index from Qdrant (restored or unindexed
    documents get rows, never a fresh clock); stamp deadlines on sessions and
    reports that predate retention; delete due documents per collection (a
    collection left empty goes with the existing cascade); then due sessions,
    reports, extracts and topic runs. Every deletion is recorded first. A
    failure leaves that item for the next sweep; the others continue.
    Blocking work runs in worker threads, which ``anyio`` lets finish when the
    sweep is cancelled.

    Args:
        retention (DocumentRetentionConfig): The period in force.
        state (RetentionPeriodState): When it took effect; anchors the grace period.
        jobs (IngestJobManager): The job registry, for the busy check.

    Returns:
        SweepReport: What the sweep did.
    """
    now = datetime.now(UTC)
    report = SweepReport()
    try:
        report.repaired = await to_thread.run_sync(
            partial(rag.repair_retention_index, state, notice_days=retention.notice_days, skip=_is_purging)
        )
    except Exception as exc:
        logger.warning("Retention index repair failed ({}); the next sweep retries.", exc)
    await to_thread.run_sync(partial(_stamp_derived_deadlines, now, retention.days))
    # Collection-wide items follow the collection's earliest document, read
    # before any document goes: one stamped under a longer period still goes
    # with it.
    floors: dict[str, datetime] = {}
    try:
        floors = await to_thread.run_sync(partial(_collection_floors, now))
    except Exception as exc:
        logger.warning("Collection floors not read ({}); extracts and topic runs keep their own deadlines.", exc)
    due = await to_thread.run_sync(partial(rag.ensure_document_retention_manager().due_collections, now))
    for physical in due:
        resolve_logical: str | None = None
        try:
            # The guard comes first, so no job can start between the busy
            # check and the delete; it is held through the collection cascade.
            with _purge_guard(physical, detail="Documents of this collection are being deleted."):
                running, queued = get_preprocess_pool().inflight(physical)
                if running + queued > 0 or await jobs.any_active_for(physical):
                    logger.info("Retention postponed collection '{}': a job is still working on it.", physical)
                    report.skipped_busy.append(physical)
                    continue
                deleted, gone, resolve_logical = await to_thread.run_sync(
                    partial(_purge_due_documents, physical, now, retention)
                )
        except HTTPException:
            logger.info("Retention postponed collection '{}': it is being deleted already.", physical)
            report.skipped_busy.append(physical)
            continue
        except Exception:
            logger.exception("Retention could not delete documents of '{}'; the next sweep retries.", physical)
            report.failed.append(physical)
            continue
        report.documents += deleted
        report.collections += int(gone)
        if resolve_logical is not None:
            await to_thread.run_sync(partial(_resolve_after_retention, physical, resolve_logical))
    for kind, sweep in (
        ("sessions", _purge_due_sessions),
        ("reports", _purge_due_reports),
        ("extracts", partial(_purge_due_extracts, floors=floors)),
        ("topic_runs", partial(_purge_due_topic_runs, floors=floors)),
        ("report_pdfs", _purge_orphan_report_pdfs),
    ):
        try:
            setattr(report, kind, await to_thread.run_sync(partial(sweep, now, retention)))
        except Exception:
            logger.exception("Retention could not delete due {}; the next sweep retries.", kind)
            report.failed.append(kind)
    logger.info(
        "Retention sweep complete | period={}d documents={} sessions={} reports={} extracts={} topic_runs={} "
        "report_pdfs={} collections={} repaired={} skipped_busy={} failed={}",
        retention.days,
        report.documents,
        report.sessions,
        report.reports,
        report.extracts,
        report.topic_runs,
        report.report_pdfs,
        report.collections,
        report.repaired,
        len(report.skipped_busy),
        len(report.failed),
    )
    return report


def _stamp_derived_deadlines(now: datetime, period_days: int | None) -> None:
    """Stamp deadlines on sessions and reports that predate retention (best-effort).

    Each inherits from its sources; one with nothing to inherit from — tied to
    no collection, or to one without indexed documents — goes a period after
    it is stamped, never "never".

    Args:
        now (datetime): The sweep time.
        period_days (int | None): The period in force.
    """
    own = None if period_days is None else now + timedelta(days=period_days)
    try:
        sessions = rag.ensure_session_manager()
        reports = rag.ensure_report_manager()
        owners = rag.ensure_collection_owner_manager()
        unstamped_sessions = sessions.sessions_without_deadline()
        unstamped_reports = reports.reports_without_deadline()
    except Exception as exc:
        logger.warning("Older sessions and reports not read ({}); the next sweep retries.", exc)
        return
    failed = 0
    # Item by item: one that fails is retried by the next sweep and never
    # keeps the others from getting their date.
    for session_id, physical, cited, wide in unstamped_sessions:
        try:
            deadline = (
                source_expiry(rag, physical, set() if wide else cited, now=now, period_days=period_days)
                if physical
                else own
            )
            if deadline is not None:
                sessions.set_session_expiry(session_id, deadline)
        except Exception:
            failed += 1
    for report_id, owner, logical in unstamped_reports:
        try:
            deadline = own
            if logical:
                physical = owners.resolve(owner, logical) or logical
                deadline = source_expiry(rag, str(physical), [], now=now, period_days=period_days)
            if deadline is not None:
                reports.set_report_expiry(report_id, deadline)
        except Exception:
            failed += 1
    if failed:
        logger.warning("{} older sessions or reports not stamped; the next sweep retries.", failed)


def _collection_floors(now: datetime) -> dict[str, datetime]:
    """Each collection's earliest document deadline, the bound for its collection-wide items.

    Args:
        now (datetime): The sweep time.

    Returns:
        dict[str, datetime]: Per physical collection; absent when it holds no indexed document.
    """
    floors: dict[str, datetime] = {}
    manager = rag.ensure_document_retention_manager()
    for physical in rag.list_collections():
        oldest = manager.oldest_live(physical)
        if oldest is not None and oldest.expires_at is not None:
            floors[physical] = oldest.expires_at
    return floors


def _purge_due_documents(
    physical: str, now: datetime, retention: DocumentRetentionConfig
) -> tuple[int, bool, str | None]:
    """Delete a collection's due documents, recorded first; delete the collection if nothing is left.

    Runs in a worker thread, under the purge guard the sweep holds for the
    collection, so the collection cascade takes no guard of its own.

    Args:
        physical (str): The Qdrant collection.
        now (datetime): The sweep time.
        retention (DocumentRetentionConfig): The period in force.

    Returns:
        tuple[int, bool, str | None]: Documents deleted, whether the collection went too, and the
            logical name to resolve again when the deletion dropped its entity store.
    """
    owners = rag.ensure_collection_owner_manager()
    activity = owners.get_activity(physical)
    rows = [row for row in rag.ensure_document_retention_manager().rows_for(physical) if is_due(row.expires_at, now)]
    rows = sorted(rows, key=lambda row: (row.expires_at or now, row.file_hash))[:_RETENTION_SWEEP_LIMIT]
    if not rows:
        return 0, False, None
    owner = activity.owner if activity is not None else rows[0].owner
    logical = activity.logical if activity is not None else rows[0].logical
    # The sweep is the system acting on its own; the owner whose data goes
    # is named in the criteria, since no request carries them.
    op = Operation(
        audit.current(),
        audit.SYSTEM_CONTEXT,
        "delete",
        "retention.document",
        container=logical,
        criteria={"owner": owner, "period_days": retention.days},
    )
    target = document_target([{"file_hash": row.file_hash} for row in rows], container=logical)
    op.record(target=target)
    try:
        result = rag.delete_documents(physical, rows)
    except Exception:
        op.child("delete", "retention.document.failed", target=target, outcome="error")
        raise
    # The deletion was recorded before it ran; a count that cannot be written
    # afterwards must not keep an emptied collection from its cascade.
    try:
        op.child(
            "delete",
            "retention.document.removed",
            target=target,
            criteria={
                "points": result.points,
                "image_points": result.image_points,
                "image_occurrences": result.image_occurrences,
                "nodes": result.nodes,
                "source_files": result.source_files,
                "artifacts": result.artifacts,
            },
        )
    except Exception as exc:
        logger.warning("Retention could not record what it removed from '{}': {}", physical, exc)
    if not result.collection_empty:
        return len(rows), False, logical if result.entities_dropped else None
    collection_op = Operation(
        audit.current(),
        audit.SYSTEM_CONTEXT,
        "delete",
        "retention.collection",
        container=logical,
        criteria={"owner": owner},
    )
    collection_op.record(target=Target(kind="collection", ids=[logical], count=1))
    if activity is not None:
        _purge_collection_held(activity.owner, activity.logical, physical)
    else:
        rag.delete_collection(physical)
    take_staged(physical)
    return len(rows), True, None


def _resolve_after_retention(physical: str, logical: str) -> None:
    """Resolve a collection's entities again after deleted documents took the ``_entities`` store with them.

    Canonical entities carry no per-document provenance, so the store is
    rebuilt from what is left. Runs like the resolution after an ingest (and
    only where that one would), as the system's ``combine``. A failure leaves
    the collection unresolved until the next resolve; the deletion stands.

    Args:
        physical (str): The Qdrant collection.
        logical (str): Its logical name, the event's container.
    """
    if not load_resolution_env().auto_resolve:
        return
    op = Operation(audit.current(), audit.SYSTEM_CONTEXT, "combine", "entities.resolve", container=logical)
    try:
        with rag.collection_scope(physical):
            _run_resolution(op)
    except audit.AUDIT_FAILURES:
        raise
    except Exception:
        logger.exception("Entity resolution after retention failed for '{}'; entity views stay unresolved.", physical)


def _purge_due_sessions(now: datetime, retention: DocumentRetentionConfig) -> int:
    """Delete chat sessions past their inherited deadline, each recorded first.

    Args:
        now (datetime): The sweep time.
        retention (DocumentRetentionConfig): The period in force.

    Returns:
        int: Sessions deleted.
    """
    sessions = rag.ensure_session_manager()
    deleted = 0
    for session_id, owner, _physical in sessions.due_sessions(now):
        op = Operation(
            audit.current(),
            audit.SYSTEM_CONTEXT,
            "delete",
            "retention.session",
            criteria={"owner": owner, "period_days": retention.days},
        )
        op.record(target=session_target([{"id": session_id}]))
        if sessions.delete_session(session_id, owner):
            deleted += 1
    return deleted


def _purge_due_reports(now: datetime, retention: DocumentRetentionConfig) -> int:
    """Delete reports past their inherited deadline, with their stored PDFs, each recorded first.

    Args:
        now (datetime): The sweep time.
        retention (DocumentRetentionConfig): The period in force.

    Returns:
        int: Reports deleted.
    """
    reports = rag.ensure_report_manager()
    deleted = 0
    for report_id, owner, logical in reports.due_reports(now):
        op = Operation(
            audit.current(),
            audit.SYSTEM_CONTEXT,
            "delete",
            "retention.report",
            container=logical,
            criteria={"owner": owner, "period_days": retention.days},
        )
        op.record(target=report_target([{"id": report_id}], container=logical))
        if reports.delete_report(report_id, owner):
            _discard_report_pdfs([report_id])
            deleted += 1
    return deleted


def _purge_orphan_report_pdfs(now: datetime, retention: DocumentRetentionConfig) -> int:
    """Remove rendered PDFs whose report no longer exists.

    A report delete removes its PDF best-effort; one it left behind, or one a
    render job finished after the report went, is removed here. The store is
    read before the reports, so a report created meanwhile keeps its render.

    Args:
        now (datetime): The sweep time (unused; the PDF follows its report).
        retention (DocumentRetentionConfig): The period in force (unused).

    Returns:
        int: Reports whose renders were removed.
    """
    _ = (now, retention)
    store = _report_pdf_store()
    stored = store.ids()
    if not stored:
        return 0
    orphans = stored - rag.ensure_report_manager().report_ids()
    removed = 0
    for report_id in sorted(orphans):
        if store.delete(report_id):
            removed += 1
    return removed


def _parse_deadline(value: object) -> datetime | None:
    """Read an ISO deadline stored in a sidecar or ``run.json``.

    Args:
        value (object): The stored value.

    Returns:
        datetime | None: The aware deadline, ``None`` when absent or unreadable.
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _purge_due_extracts(
    now: datetime, retention: DocumentRetentionConfig, *, floors: Mapping[str, datetime] | None = None
) -> int:
    """Delete stored extracts past their deadline, each recorded first.

    Args:
        now (datetime): The sweep time.
        retention (DocumentRetentionConfig): The period in force.
        floors (Mapping[str, datetime] | None): From :func:`_collection_floors`.

    Returns:
        int: Extracts deleted.
    """
    store = _extract_store()
    deleted = 0
    for physical in rag.list_collections():
        for record in store.list(physical):
            deadline = inherit(_parse_deadline(record.get("expires_at")), (floors or {}).get(physical))
            if not is_due(deadline, now):
                continue
            extract_id = str(record.get("extract_id") or "")
            op = Operation(
                audit.current(),
                audit.SYSTEM_CONTEXT,
                "delete",
                "retention.extract",
                container=str(record.get("collection") or "") or None,
                criteria={"period_days": retention.days},
            )
            op.record(target=Target(kind="extract", ids=[extract_id], count=1))
            if store.delete(physical, extract_id):
                deleted += 1
    return deleted


def _purge_due_topic_runs(
    now: datetime, retention: DocumentRetentionConfig, *, floors: Mapping[str, datetime] | None = None
) -> int:
    """Delete topic runs past their deadline (``run.json``'s, else its creation plus the period), recorded first.

    Args:
        now (datetime): The sweep time.
        retention (DocumentRetentionConfig): The period in force.
        floors (Mapping[str, datetime] | None): From :func:`_collection_floors`.

    Returns:
        int: Runs deleted.
    """
    store = TopicStore(rag.path_config.topics)
    deleted = 0
    for physical in rag.list_collections():
        for run_id in store.run_ids(physical):
            run = store.load(physical, run_id)
            if run is None:
                continue
            deadline = _parse_deadline(run.record.get("expires_at"))
            created = _parse_deadline(run.record.get("created_at"))
            if deadline is None and created is not None and retention.days is not None:
                deadline = created + timedelta(days=retention.days)
            deadline = inherit(deadline, (floors or {}).get(physical))
            if not is_due(deadline, now):
                continue
            op = Operation(
                audit.current(),
                audit.SYSTEM_CONTEXT,
                "delete",
                "retention.topic_run",
                criteria={"period_days": retention.days},
            )
            op.record(target=Target(kind="topic_run", ids=[run_id], count=1))
            store.delete_run(physical, run_id)
            deleted += 1
    return deleted


app = FastAPI(title="Document Intelligence", lifespan=_lifespan)
app.add_middleware(
    middleware_class=cast(Any, CORSMiddleware),
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # The SPA fetches its downloads (so they carry the stated purpose) and
    # names each file from this header, which a cross-origin dev server can
    # read only when it is exposed.
    expose_headers=["Content-Disposition"],
)
# Each request's model calls carry its user's X-Cache-Scope, so the shared
# chat backend never serves one user's cached prompt prefixes to another.
app.add_middleware(CacheScopeMiddleware)
install_error_handlers(app)

# Prometheus metrics for the obs-plane scrape target. Aggregate request
# counters/histograms only (method, path template, status code, latency) —
# no document content, collection names, or user identifiers are recorded.
# Served without a principal dependency, like /version and /config, so
# obs-plane can scrape it unauthenticated.
if load_metrics_env().enabled:
    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

rag = RAG(qdrant_collection="")
SIMULATED_STREAM_TOKEN_DELAY_SECONDS = 0.03
# Interval (seconds) between client-disconnect checks while a blocking sync
# generator (chat/summary streaming) is being drained on a worker thread.
# Tests may monkeypatch this to a smaller value.
STREAM_DISCONNECT_POLL_INTERVAL_S = 1.0

# Agent components (kept lightweight; swap with richer agents as needed)
_understanding_agent = SimpleUnderstandingAgent()
_clarification_agent = SimpleClarificationAgent()
_clarification_policy = ClarificationPolicy(ClarificationConfig())


def _select_understanding_agent() -> SimpleUnderstandingAgent | ContextualUnderstandingAgent:
    """Return the history-aware contextual understanding agent when an LLM is configured.

    Shared by ``_build_orchestrator`` (non-streaming ``/agent/chat``) and
    ``agent_chat_stream`` so both paths run identical, history-aware intent
    analysis and query rewriting. Falls back to the keyword-based simple agent
    when no LLM is configured.

    Returns:
        ContextualUnderstandingAgent bound to ``rag.text_model`` when available,
        otherwise the module-level simple agent.
    """
    if getattr(rag, "text_model_id", None):
        try:
            return ContextualUnderstandingAgent(llm=rag.text_model)
        except Exception as e:
            logger.warning("Failed to init ContextualUnderstandingAgent: {}", e)
    return _understanding_agent


def _build_orchestrator() -> AgentOrchestrator:
    """Construct an orchestrator bound to the current RAG instance.

    Returns:
        AgentOrchestrator: The constructed agent orchestrator.
    """
    retrieval_agent = RAGRetrievalAgent(rag)
    understanding = _select_understanding_agent()
    validation_cfg = load_response_validation_env()
    validation_llm = rag.text_model if isinstance(understanding, ContextualUnderstandingAgent) else None
    # The retry rides on the same LLM as validation: without a mismatch verdict
    # there is nothing to retry on, so gating them together keeps the two from
    # drifting into a state where one is armed and the other cannot fire.
    reformulator = (
        QueryReformulationAgent(llm=validation_llm)
        if load_corrective_retry_env().enabled and validation_llm is not None
        else None
    )

    return AgentOrchestrator(
        understanding=understanding,
        clarifier=_clarification_agent,
        retriever=retrieval_agent,
        responder=ResultValidationResponseAgent(
            enabled=validation_cfg.enabled,
            llm=validation_llm,
        ),
        policy=_clarification_policy,
        reformulator=reformulator,
    )


# --- Helper Functions ---


def _resolve_data_dir() -> Path:
    """Return the configured data directory for ingestion.

    Returns:
        Path: The path to the data directory.
    """
    return load_path_env().data


def _require_active_collection() -> str:
    """Return the active collection name, asserting it still exists in Qdrant.

    Guards against two desync modes between the API singleton and Qdrant:

    * The singleton has no active collection (typical first-request state) —
      returns HTTP 400 so the UI can prompt the user to select one.
    * The singleton's active collection has been deleted out-of-band (e.g.,
      Qdrant volume reset, or a stale ``rag.qdrant_collection`` from before
      ``delete_collection`` started clearing the singleton) — returns HTTP
      404 with a clear message instead of letting the next query leak
      Qdrant's raw "Collection X doesn't exist" 404 to the user.

    Returns:
        str: The active collection name (already validated).

    Raises:
        HTTPException: 400 if no collection is selected, 404 if the active
            collection no longer exists in Qdrant.
    """
    name = rag.qdrant_collection
    if not name:
        raise HTTPException(status_code=400, detail="No collection selected")
    if name not in rag.list_collections():
        logger.warning(
            "Active collection '{}' is missing from Qdrant; resetting singleton.",
            name,
        )
        rag.qdrant_collection = ""
        rag.index = None
        rag.query_engine = None
        raise HTTPException(
            status_code=404,
            detail=(f"Collection '{name}' no longer exists. Please select another collection."),
        )
    return name


def _require_owned_collection(logical_name: str, principal: Principal) -> str:
    """Resolve a caller-owned logical collection to its physical Qdrant name.

    The single ownership gate for collection-scoped endpoints. It mirrors
    :func:`_get_owned_report`: a collection the caller does not own (or that
    does not exist) is indistinguishable from "not found" (HTTP 404), so one
    user's collection names never leak to another. Admins may resolve
    another owner's collection via the request's ``owner`` query param
    (carried on ``Principal.requested_owner``); for everyone else
    ``effective_owner == name`` and behavior is exactly as before.

    Args:
        logical_name (str): The user-visible collection name from the request.
        principal (Principal): The resolved calling principal.

    Returns:
        str: The physical (owner-namespaced) Qdrant collection name to use.

    Raises:
        HTTPException: 400 if the name is blank; 404 if the caller does not own it.
    """
    name = (logical_name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Collection name required")
    physical = rag.ensure_collection_owner_manager().resolve(principal.effective_owner, name)
    if physical is None:
        raise HTTPException(status_code=404, detail=f"Collection '{name}' not found")
    _refuse_while_purging(physical)
    return physical


# Physical collections whose delete cascade is running in this process. The
# backend runs a single uvicorn worker, so this is every delete there is.
_purging: dict[str, str] = {}
_purging_lock = threading.Lock()


def _is_purging(physical: str) -> bool:
    """Tell whether a collection is being deleted right now.

    Args:
        physical (str): The Qdrant collection name.

    Returns:
        bool: True while its purge guard is held.
    """
    with _purging_lock:
        return physical in _purging


@contextmanager
def _purge_guard(physical: str, *, detail: str = "Collection is being deleted.") -> Iterator[None]:
    """Mark a collection as being deleted for the duration of its cascade.

    Work arriving mid-delete — an ingest, a query — would re-create what the
    cascade is removing, so the gate refuses it with 409 until the cascade
    ends. A second delete of the same collection is refused the same way.

    Args:
        physical (str): The Qdrant collection name.
        detail (str): What the 409 tells the work it refuses.

    Yields:
        None: While the cascade runs.

    Raises:
        HTTPException: 409 when the collection is already being deleted.
    """
    with _purging_lock:
        if physical in _purging:
            raise HTTPException(status_code=409, detail=_purging[physical])
        _purging[physical] = detail
    try:
        yield
    finally:
        with _purging_lock:
            _purging.pop(physical, None)


def _refuse_while_purging(physical: str) -> None:
    """Answer 409 for a collection whose delete cascade is running.

    Args:
        physical (str): The Qdrant collection name.

    Raises:
        HTTPException: 409 while the collection is being deleted.
    """
    with _purging_lock:
        detail = _purging.get(physical)
    if detail is not None:
        raise HTTPException(status_code=409, detail=detail)


def _register_collection(principal: Principal, name: str) -> str:
    """Register the caller's collection (idempotently).

    Args:
        principal (Principal): The resolved calling principal.
        name (str): The user-visible collection name.

    Returns:
        str: The physical (owner-namespaced) Qdrant collection name.
    """
    physical = rag.ensure_collection_owner_manager().register(principal.effective_owner, name)
    _refuse_while_purging(physical)
    return physical


def _resolve_request_collection(collection: str | None, principal: Principal) -> str:
    """Resolve a collection-scoped request to its physical Qdrant name.

    The single resolver for the read/query and analysis/export endpoints. When
    the caller supplies an explicit logical ``collection`` it is owner-gated via
    :func:`_require_owned_collection` (404 when not owned or missing) and its
    physical name returned. When omitted, it falls back to the process-default
    active collection (validated by :func:`_require_active_collection`).

    Clients should pass ``collection`` explicitly — it is the only owner-gated,
    concurrency-safe path. The fallback exists for single-collection CLI-style
    use and pre-multi-tenant clients; it reads the process default and is not
    owner-scoped, so it returns nothing useful once ``/collections/select`` no
    longer mutates global state (real multi-user deployments always pass it).

    Args:
        collection (str | None): The caller's logical collection name, if any.
        principal (Principal): The resolved calling principal.

    Returns:
        str: The physical (owner-namespaced) Qdrant collection name.

    Raises:
        HTTPException: 400 when neither a collection nor a default is available;
            404 when the caller does not own the named collection.
    """
    if collection:
        return _require_owned_collection(collection, principal)
    return _require_active_collection()


@contextmanager
def _scoped_collection(collection: str | None, principal: Principal) -> Iterator[str]:
    """Resolve + owner-gate a request collection and bind it for the engine.

    Combines :func:`_resolve_request_collection` with
    :meth:`docint.core.rag.RAG.collection_scope` so every ``rag`` call inside
    the block (and any anyio worker thread it spawns) reads the request's own
    physical collection rather than a shared global. Use this for synchronous,
    non-streaming endpoints; streaming endpoints must open the scope *inside*
    their event generator so it stays active while the body is consumed.

    Args:
        collection (str | None): The caller's logical collection name, if any.
        principal (Principal): The resolved calling principal.

    Yields:
        str: The resolved physical collection name.
    """
    physical = _resolve_request_collection(collection, principal)
    with rag.collection_scope(physical):
        yield physical


def _validate_requested_scope(
    requested: Sequence[str], physical: str, session_id: str | None, owner: str | None
) -> None:
    """Refuse a request-carried scope that cannot fit the chat context budget.

    Mirrors ``PUT /sessions/{id}/scope``: scoped answering splices the chosen
    chunks straight into the prompt, so an oversize selection is refused rather
    than truncated — a silently shortened evidence set produces an answer that
    looks complete and is not. Callers run this *before* opening a stream, so
    the refusal is a plain 422 instead of an in-stream error indistinguishable
    from a generation failure.

    A selection identical to the one already pinned was measured when it was
    pinned, so it is not measured again — that keeps the ordinary turn free of
    an extra Qdrant round trip.

    Args:
        requested (Sequence[str]): Chunk ids carried on the request.
        physical (str): Resolved physical collection to measure against.
        session_id (str | None): The session whose stored scope to compare to.
        owner (str | None): The principal that must own that session.

    Raises:
        HTTPException: 422 when the selection cannot fit the context budget.
    """
    if not requested:
        return
    stored: list[str] = rag.ensure_session_manager().get_scope(session_id, owner) if session_id else []
    if list(requested) == list(stored):
        return
    with rag.collection_scope(physical):
        measured = rag.measure_scope(list(requested))
    if not measured["fits"]:
        raise HTTPException(status_code=422, detail="Invalid request.")


def _apply_turn_scope(session_id: str, owner: str | None, requested: Sequence[str] | None) -> list[str]:
    """Return the chunk ids this turn answers from, pinning a new selection.

    Called once the session id exists (``start_session`` is what mints it), so
    a scope that arrived with the very first turn is both used for that turn
    and stored for the next one.

    Args:
        session_id (str): The resolved session for this turn.
        owner (str | None): The principal that owns it.
        requested (Sequence[str] | None): Chunk ids carried on the request, if
            any. ``None`` falls back to the session's stored scope.

    Returns:
        list[str]: The effective scope; empty means ordinary retrieval.
    """
    sessions = rag.ensure_session_manager()
    if requested is None:
        return list(sessions.get_scope(session_id, owner))
    ids = [str(entry) for entry in requested]
    if ids != list(sessions.get_scope(session_id, owner)):
        sessions.set_scope(session_id, owner, ids)
    return ids


def _apply_turn_topic(session_id: str, owner: str | None, requested: "TopicFocusIn | None") -> None:
    """Pin the topic a turn carries to its session.

    Only the turn that creates a session carries one, since the session row
    does not exist before it, so the topic is stored by the same request that
    first answers under it. A turn without one leaves the stored topic alone
    and does not read the store.

    Args:
        session_id (str): The resolved session for this turn.
        owner (str | None): The principal that owns it.
        requested (TopicFocusIn | None): The topic carried on the request, if any.
    """
    if requested is None:
        return
    rag.ensure_session_manager().set_topic_focus(session_id, owner, requested.model_dump())


def _require_collection_name(raw: str, *, context: str) -> str:
    """Return the trimmed logical collection name a request may ingest into.

    Args:
        raw (str): The name as submitted.
        context (str): Which entry point is asking, for the log line.

    Returns:
        str: The trimmed name.

    Raises:
        HTTPException: 400 when the name is blank.
        InvalidCollectionNameError: When the name cannot be addressed as a
            Qdrant collection (answered as 400 by the global handler).
    """
    name = raw.strip()
    if not name:
        logger.error("HTTPException: Collection name required for {}", context)
        raise HTTPException(status_code=400, detail="Collection name required")
    validate_collection_name(name)
    return name


def _resolve_qdrant_src_dir() -> Path:
    """Return the configured Qdrant sources directory (separate from collections).

    Returns:
        Path: The path to the Qdrant sources directory.

    Raises:
        RuntimeError: If the Qdrant sources directory is not configured.
    """
    path_config = load_path_env()
    if path_config.qdrant_sources is None:
        raise RuntimeError("Qdrant sources directory is not configured")
    return path_config.qdrant_sources


def _resolve_artifacts_dir() -> Path:
    """Return the configured pipeline artifacts directory.

    Returns:
        Path: ``PIPELINE_ARTIFACTS_DIR``.
    """
    return load_path_env().artifacts


def _real_path(path: Path) -> Path | None:
    """Return *path*'s real location, or ``None`` when it cannot name a file.

    Args:
        path (Path): Any path, possibly holding a NUL byte.

    Returns:
        Path | None: The real path, or ``None`` when the OS refuses the name.
    """
    try:
        return Path(os.path.realpath(path))
    except (OSError, ValueError):
        return None


def _source_inside(path: Path, folder: Path) -> Path | None:
    """Return where *path* really is, when that is a regular file inside *folder*.

    Both sides are compared as real paths, so neither ``..`` nor a symlink can
    carry a lookup out of the folder; the real path is the one served.

    Args:
        path (Path): A candidate source file.
        folder (Path): The folder it must lie in.

    Returns:
        Path | None: The file's real path, or ``None`` when it is elsewhere or no file.
    """
    real, root = _real_path(path), _real_path(folder)
    if real is None or root is None or not real.is_relative_to(root) or not real.is_file():
        return None
    return real


#: A document's folder in the artifacts tree is named by its SHA-256.
_DOCUMENT_HASH = re.compile(r"[0-9a-f]{64}")


def _extracted_figure(path: Path) -> Path | None:
    """Return where *path* really is, when it is a figure the PDF pipeline extracted.

    An image point stored before thumbnails existed names its figure as
    ``PIPELINE_ARTIFACTS_DIR/<document SHA-256>/images/image-<page>-<id>.<ext>``;
    nothing else in that tree is a source, the figure's ``.json`` record included.

    Args:
        path (Path): A candidate source file.

    Returns:
        Path | None: The figure's real path, or ``None`` for anything else.
    """
    real, artifacts = _real_path(path), _real_path(_resolve_artifacts_dir())
    if real is None or artifacts is None:
        return None
    document = real.parent.parent
    if (
        real.parent.name != "images"
        or document.parent != artifacts
        or not _DOCUMENT_HASH.fullmatch(document.name)
        or not real.name.startswith("image-")
        or real.suffix == ".json"
        or not real.is_file()
    ):
        return None
    return real


def _relative_parts(raw: str) -> list[str]:
    """Split a client- or payload-supplied name into path segments that cannot climb.

    Backslashes count as separators; empty, ``.`` and ``..`` segments are dropped.

    Args:
        raw (str): The name, possibly a relative or absolute path.

    Returns:
        list[str]: The remaining segments, possibly none.
    """
    return [segment for segment in raw.replace("\\", "/").split("/") if segment not in ("", ".", "..")]


def _safe_relative_dest(batch_dir: Path, raw_name: str) -> Path:
    """Resolve an uploaded file's relative path safely under ``batch_dir``.

    Preserves subdirectories from a browser folder upload (the
    ``webkitRelativePath`` sent as the multipart filename) while neutralizing
    path traversal: backslashes are normalized to ``/`` and empty, ``.`` and
    ``..`` segments are dropped, so the result can never escape ``batch_dir``.

    Args:
        batch_dir (Path): The collection's upload directory (containment root).
        raw_name (str): Client-supplied name, possibly a relative path.

    Returns:
        Path: A path strictly inside ``batch_dir``.
    """
    parts = _relative_parts(raw_name or "upload") or ["upload"]
    return batch_dir.joinpath(*parts)


#: When this process started. The backend runs as a single process, so a
#: partial upload last written before this belongs to no attempt still running.
_PROCESS_STARTED_AT = time.time()


def _partial_path(dest: Path) -> Path:
    """Name this upload attempt's own temp file beside ``dest``.

    The random token keeps two attempts at one file from writing the same
    bytes on disk. The rest of the name is cut so the whole fits the 255-byte
    limit most filesystems put on a name, which the token would otherwise push
    a long but valid file name past.

    Args:
        dest (Path): The file's final path.

    Returns:
        Path: A ``.part`` path in the same directory, unique to this attempt.
    """
    suffix = f".{secrets.token_hex(6)}{PARTIAL_UPLOAD_SUFFIX}"
    stem = dest.name.encode()[: 255 - len(suffix)].decode(errors="ignore")
    return dest.with_name(stem + suffix)


def _clear_stale_partials(directory: Path) -> None:
    """Remove partial uploads an earlier server process left in ``directory``.

    Every upload attempt writes its own temp file, so one left by a process
    that died mid-write is never reused, and nothing else would ever remove
    it. A temp written since this process started may belong to an attempt
    still running, and is left alone.

    Args:
        directory (Path): A directory uploads are about to be written into.
    """
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.endswith(PARTIAL_UPLOAD_SUFFIX):
                    continue
                with suppress(OSError):
                    stale = entry.stat(follow_symlinks=False).st_mtime < _PROCESS_STARTED_AT
                    if stale and entry.is_file(follow_symlinks=False):
                        os.unlink(entry.path)
    except OSError as exc:
        logger.warning("Could not clear partial uploads in '{}': {}", directory, exc)


def _resolve_source_file_path(
    collection: str,
    file_hash: str,
    *,
    filename_hint: str | None = None,
) -> Path | None:
    """Resolve a ``(collection, file_hash)`` pair to an on-disk source file.

    Mirrors the lookup chain used by :func:`preview_source`: scroll Qdrant
    for a matching payload to recover the original ``file_path``, then fall
    back to ``<collection>/<filename>`` under the ``qdrant-sources`` mount.
    ``filename_hint`` names the file when no payload does (e.g. the session
    ZIP endpoint, whose citation row carries the filename).

    A payload is written from what a reader parsed out of an uploaded file, so
    the path it names is not trusted: a file is served only from the
    collection's own folder under ``QDRANT_SRC_DIR``, or as a figure the PDF
    pipeline extracted (:func:`_extracted_figure`). The shared ``DATA_PATH``
    is not searched: ingestion copies a batch into the collection's folder.

    Args:
        collection (str): The physical collection, already owner-gated.
        file_hash (str): The file's hash, or an image's ``image_id`` / clip's ``media_file_hash``.
        filename_hint (str | None): The file's name, used when no payload names a path.

    Returns:
        Path | None: The file's real path, or ``None`` when nothing servable is found.
    """
    if collection in ("", ".", "..") or Path(collection).name != collection:
        return None
    file_path_str: str | None = None
    try:
        points, _ = rag.qdrant_client.scroll(
            collection_name=collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="file_hash",
                        match=models.MatchValue(value=file_hash),
                    )
                ]
            ),
            limit=1,
            with_payload=True,
        )
        if not points:
            points, _ = rag.qdrant_client.scroll(
                collection_name=collection,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.file_hash",
                            match=models.MatchValue(value=file_hash),
                        )
                    ]
                ),
                limit=1,
                with_payload=True,
            )
        if not points:
            # An image or keyframe has no point in the main collection: the
            # hash names its own content or the clip it was cut from, and only
            # the ``_images`` companion knows the path either one was read from.
            points, _ = rag.qdrant_client.scroll(
                collection_name=f"{collection}_images",
                scroll_filter=models.Filter(
                    should=[
                        models.FieldCondition(key=key, match=models.MatchValue(value=file_hash))
                        for key in ("image_id", "media_file_hash")
                    ]
                ),
                limit=1,
                with_payload=True,
            )
        if points:
            payload = points[0].payload or {}
            nested = [payload.get(key) for key in ("metadata", "origin")]
            stored = [
                payload.get("file_path"),
                payload.get("path"),
                *(part.get("file_path") for part in nested if isinstance(part, dict)),
                payload.get("source_path"),
            ]
            file_path_str = next((value for value in stored if isinstance(value, str) and value), None)
    except Exception as exc:
        logger.warning("Failed to resolve source file for {}/{}: {}", collection, file_hash, exc)

    try:
        own_folder = _resolve_qdrant_src_dir() / collection
    except Exception:
        return None
    if file_path_str:
        served = _source_inside(Path(file_path_str), own_folder) or _extracted_figure(Path(file_path_str))
        if served is not None:
            return served
    # A moved stored path is looked up by its name, a hint by its relative
    # path; either stays in the collection's folder.
    name_parts = _relative_parts(Path(file_path_str).name if file_path_str else filename_hint or "")
    if name_parts:
        served = _source_inside(own_folder.joinpath(*name_parts), own_folder)
        if served is not None:
            return served
    if file_path_str and Path(file_path_str).is_file():
        logger.warning("Refused a stored source path outside collection {!r} (file {!r}).", collection, file_hash)
    return None


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Return a serialized Server-Sent Event payload.

    Args:
        event (str): The event type.
        data (dict[str, Any]): The event data.

    Returns:
        str: The formatted SSE string.
    """
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _validation_payload(
    *,
    question: str,
    answer: str | None,
    sources: list[dict[str, Any]],
    summary_diagnostics: dict[str, Any] | None = None,
    retrieval_query: str | None = None,
    rewritten_query: str | None = None,
    intent: str | None = None,
    tool_used: str | None = None,
    previous_user_input: str | None = None,
    keyword_checks: str | None = None,
    topic_checks: str | None = None,
    analysis_checks: str | None = None,
) -> dict[str, bool | str | None]:
    """Validate a response against retrieved sources and return metadata.

    Args:
        question (str): The user query or summarize prompt.
        answer (str | None): The generated answer text.
        sources (list[dict[str, Any]]): Retrieved source payloads.
        summary_diagnostics (dict[str, Any] | None): Optional summary coverage diagnostics.
        retrieval_query (str | None): Query actually used for retrieval (after any rewrite/expansion).
        rewritten_query (str | None): Rewritten query from the understanding agent, if any.
        intent (str | None): Detected intent label, if any.
        tool_used (str | None): Retrieval tool that produced the sources, if any.
        previous_user_input (str | None): The user's message before this one, shown to the
            validator ahead of the question; ``None`` shows none.
        keyword_checks (str | None): An agent turn's keyword checks with a known count, one line
            each (see :func:`_trail_keyword_checks`), which the validator reads as facts; ``None``
            or empty for none.
        topic_checks (str | None): An agent turn's topic checks, one line per topic its listing
            showed (see :func:`_trail_topic_checks`), which the validator reads as facts; ``None``
            or empty for none.
        analysis_checks (str | None): An agent turn's analyses, one line each (see
            :func:`_analysis_checks`), which the validator reads as facts computed from the passages
            they name; ``None`` or empty for none.

    Returns:
        dict[str, bool | str | None]: Validation metadata dictionary suitable for API responses.
    """
    validation_cfg = load_response_validation_env()
    validation_llm = None
    if getattr(rag, "text_model_id", None):
        try:
            validation_llm = rag.text_model
        except Exception as exc:
            logger.warning("Failed to initialize validation LLM: {}", exc)

    validator = ResultValidationResponseAgent(
        enabled=validation_cfg.enabled,
        llm=validation_llm,
    )
    retrieval = RetrievalResult(
        answer=answer,
        sources=sources,
        summary_diagnostics=summary_diagnostics,
        retrieval_query=retrieval_query,
        rewritten_query=rewritten_query,
        intent=intent,
        tool_used=tool_used,
        keyword_checks=keyword_checks,
        topic_checks=topic_checks,
        analysis_checks=analysis_checks,
    )
    validated = validator.finalize(retrieval, Turn(user_input=question, previous_user_input=previous_user_input))
    return {
        "validation_checked": validated.validation_checked,
        "validation_mismatch": validated.validation_mismatch,
        "validation_reason": validated.validation_reason,
    }


def _reformulated_query(question: str, failed_query: str | None, reason: str | None) -> str | None:
    """Rewrite a retrieval query whose answer response validation rejected.

    Built fresh per call like the validator in :func:`_validation_payload`: the
    agent holds no state, so there is nothing to cache and nothing to leak
    between requests. Blocking — call it off the event loop.

    Args:
        question (str): The user's original question.
        failed_query (str | None): The retrieval query that produced the
            rejected answer.
        reason (str | None): The validator's reason for rejecting the answer.

    Returns:
        str | None: A fresh retrieval query, or ``None`` when none could be
            produced — no chat model configured, or the model declined. The
            caller treats ``None`` as "skip the retry".
    """
    if not getattr(rag, "text_model_id", None):
        return None
    try:
        llm = rag.text_model
    except Exception as exc:
        logger.warning("Failed to initialize reformulation LLM: {}", exc)
        return None

    return QueryReformulationAgent(llm=llm).reformulate(
        user_query=question,
        failed_query=failed_query,
        validation_reason=reason,
    )


#: Recorded when an assessment turn has no separate source-backed part to check.
ASSESSMENT_NOT_VALIDATED_REASON = "Assessment without a separate source-backed part."


def _agent_turn_allowed(retrieval_target: str) -> bool:
    """Decide whether this turn is answered as an agent turn, before any model call.

    It is when a text model is configured, agent turns are enabled at a context window that
    holds them (:func:`agent_available`), and no tools rejection is cached for the request's
    reasoning flag (:func:`tools_rejection_cached`), which picks the agent client. Every target
    may run the agent: the visual one with its image tools. Fail-soft: any error answers the turn
    on the plain path, so chat never breaks on this feature. Call it within the request's
    reasoning scope.

    Args:
        retrieval_target (str): The turn's retrieval target; named in the warning a failed check
            logs, since no target is refused.

    Returns:
        bool: Whether to ask for an agent turn.
    """
    try:
        if not getattr(rag, "text_model_id", None):
            return False
        if not agent_available(int(getattr(rag, "openai_ctx_window", 0) or 0)):
            return False
        return not tools_rejection_cached(reasoning=bool(rag.reasoning_requested))
    except Exception as exc:
        logger.warning(
            "Agent turns are unavailable ({}) for the {} target; answering as a lookup",
            type(exc).__name__,
            retrieval_target,
        )
        return False


def _refused_tools(data: Any) -> bool:
    """Return whether a turn fell back because the chat endpoint refused tools.

    Read off the turn's payload, which is how the session layer's tools-unavailable fallback
    reports it. Only a refused first call with tools offered reports that reason: a pinned round
    offers none, so its refusal is the turn's error. A dict read, so it may run on the event loop.

    Args:
        data (Any): The turn's payload, as the first pass returned it.

    Returns:
        bool: ``True`` when the turn's trail says ``tools_unavailable``.
    """
    trail = data.get("agent") if isinstance(data, dict) else None
    return isinstance(trail, dict) and trail.get("reason") == "tools_unavailable"


def _confirm_tools_rejection() -> None:
    """Cache a refusal of tools a turn fell back on, once a probe carrying none of its content confirms it.

    A request can be refused for its own content, and the cache keeps agent turns off for every
    user, so a fixed probe on the agent model (:func:`probe_tools`) decides
    (:func:`confirm_tools_rejection`). The request's reasoning flag picks the probe's client, as it
    picked the turn's, and the rejection is cached under that flag alone. The turn has fallen back
    either way. Blocking for up to the probe's timeout: call it off the event loop, within the
    request's reasoning scope, and only for a turn :func:`_refused_tools` names.
    """
    reasoning = bool(rag.reasoning_requested)
    confirm_tools_rejection(lambda: probe_tools(rag.agent_text_model), reasoning=reasoning)


def _trail_steps(agent: Any) -> list[Mapping[str, Any]]:
    """Read the steps an agent turn's trail holds, whatever shape it was stored in.

    Args:
        agent (Any): The turn's ``agent`` trail.

    Returns:
        list[Mapping[str, Any]]: Its ``actions`` that are mappings, in order; none without them.
    """
    actions = agent.get("actions") if isinstance(agent, dict) else None
    if not isinstance(actions, list):
        return []
    return [step for step in actions if isinstance(step, Mapping)]


def _trail_keyword_checks(agent: Any) -> str:
    """Render the keyword checks an agent turn's trail holds, for its validator.

    Args:
        agent (Any): The turn's ``agent`` trail.

    Returns:
        str: One line per keyword step with a known count, within ``KEYWORD_CHECKS_CHARS``
        (see :func:`~docint.agents.turn.keyword.render_keyword_checks`); empty when there is none.
    """
    return render_keyword_checks(_trail_steps(agent), max_chars=KEYWORD_CHECKS_CHARS)


def _trail_topic_checks(agent: Any) -> str:
    """Render the topic checks an agent turn's trail holds, for its validator.

    Args:
        agent (Any): The turn's ``agent`` trail.

    Returns:
        str: One line per topic a listing step showed, within ``TOPIC_CHECKS_CHARS``
        (see :func:`~docint.agents.turn.topics.render_topic_checks`); empty when there is none.
    """
    return render_topic_checks(_trail_steps(agent), max_chars=TOPIC_CHECKS_CHARS)


def _analysis_checks(analyses: Any) -> str:
    """Render the analyses an agent turn's payload holds, for its validator.

    Args:
        analyses (Any): The payload's ``analyses``, as it was stored or served.

    Returns:
        str: One line per analysis that can be read, within ``ANALYSIS_CHECKS_CHARS``
        (see :func:`~docint.agents.turn.workbench_tool.render_analysis_checks`); empty when there is none.
    """
    if not isinstance(analyses, list):
        return ""
    return render_analysis_checks(analyses, max_chars=ANALYSIS_CHECKS_CHARS)


def _assessment_validation(
    *, question: str, answer: str, sources: list[dict[str, Any]], agent: Any, analyses: Any = None
) -> dict[str, bool | str | None]:
    """Validate only the source-backed part of an assessment turn, beside the turn's keyword, topic and analysis checks.

    Args:
        question (str): The user's question.
        answer (str): The labelled answer text.
        sources (list[dict[str, Any]]): The turn's numbered sources.
        agent (Any): The turn's ``agent`` trail.
        analyses (Any): The turn's analyses, as its payload carries them; none by default.

    Returns:
        dict[str, bool | str | None]: Validation metadata; unchecked when the
        answer has no separate source-backed part.
    """
    trail = agent if isinstance(agent, dict) else {}
    evidence_chars = trail.get("evidence_chars")
    evidence = (answer[:evidence_chars] if isinstance(evidence_chars, int) else answer).strip()
    if trail.get("answer") != "split" or not evidence:
        return {
            "validation_checked": False,
            "validation_mismatch": None,
            "validation_reason": ASSESSMENT_NOT_VALIDATED_REASON,
        }
    checks = _trail_keyword_checks(trail)
    topic_checks = _trail_topic_checks(trail)
    analysis_checks = _analysis_checks(analyses)
    return _validation_payload(
        question=question,
        answer=evidence,
        sources=cited_sources(evidence, sources, fallback=not (checks or topic_checks or analysis_checks)),
        intent="assessment",
        keyword_checks=checks,
        topic_checks=topic_checks,
        analysis_checks=analysis_checks,
    )


def _turn_validation(
    data: dict[str, Any],
    *,
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    previous_user_input: str | None,
    summary_diagnostics: dict[str, Any] | None,
    retrieval_query: str | None,
) -> dict[str, bool | str | None]:
    """Validate a chat turn's answer as its answer mode asks.

    An assessment is checked on its source-backed part alone (:func:`_assessment_validation`).
    An agent lookup is checked against the sources it cites, since its evidence holds every
    passage its tools showed, with the previous user message ahead of the question: the agent
    read the conversation, so a follow-up is only judged right against what it follows. Either
    agent mode also hands the validator the turn's keyword checks with a known count, its
    topic checks and its analyses, as facts an answer may state without citing a passage; an
    answer that cites none beside such checks is judged against the checks alone, never against
    passages it does not rely on. A plain lookup is checked as it always was.

    Args:
        data (dict[str, Any]): The turn's payload; ``answer_mode`` names an agent turn's mode.
        question (str): The user's question, verbatim.
        answer (str): The answer text.
        sources (list[dict[str, Any]]): The turn's numbered sources.
        previous_user_input (str | None): The user's message before this one, if any.
        summary_diagnostics (dict[str, Any] | None): A plain lookup's coverage diagnostics.
        retrieval_query (str | None): The query a plain lookup retrieved with.

    Returns:
        dict[str, bool | str | None]: Validation metadata.
    """
    mode = data.get("answer_mode")
    if mode == "assessment":
        return _assessment_validation(
            question=question, answer=answer, sources=sources, agent=data.get("agent"), analyses=data.get("analyses")
        )
    if mode == "lookup":
        checks = _trail_keyword_checks(data.get("agent"))
        topic_checks = _trail_topic_checks(data.get("agent"))
        analysis_checks = _analysis_checks(data.get("analyses"))
        return _validation_payload(
            question=question,
            answer=answer,
            sources=cited_sources(answer, sources, fallback=not (checks or topic_checks or analysis_checks)),
            previous_user_input=previous_user_input,
            keyword_checks=checks,
            topic_checks=topic_checks,
            analysis_checks=analysis_checks,
        )
    return _validation_payload(
        question=question,
        answer=answer,
        sources=sources,
        summary_diagnostics=summary_diagnostics,
        retrieval_query=retrieval_query,
    )


def _sse_agent_frame(progress: AgentProgress) -> str:
    """Render one step of an agent turn, a note included, as an SSE frame.

    Fields a step leaves unset are left out, so a step with none of the keyword fields keeps
    exactly the keys it always had. A count of 0 is set and stays.

    Args:
        progress (AgentProgress): The step.

    Returns:
        str: The ``data: {"agent": ...}`` frame.
    """
    step = {key: value for key, value in asdict(progress).items() if value is not None}
    return f"data: {json.dumps({'agent': step})}\n\n"


def _iter_text_tokens(text: str) -> list[str]:
    """Split text into whitespace-preserving token chunks for SSE streaming.

    Args:
        text (str): The text to chunk.

    Returns:
        list[str]: Token chunks suitable for incremental UI rendering.
    """
    if not text:
        return []
    return [chunk for chunk in text.split(" ") if chunk] if " " in text else [text]


async def _stream_simulated_text(answer_text: str) -> AsyncIterator[str]:
    """Yield SSE token events for already-generated answers with visible pacing.

    Args:
        answer_text (str): Full answer text that must be replayed as a token stream.

    Yields:
        SSE ``data:`` lines for each token-sized chunk.
    """
    for token in _iter_text_tokens(answer_text):
        yield f"data: {json.dumps({'token': token + ' '})}\n\n"
        await asyncio.sleep(SIMULATED_STREAM_TOKEN_DELAY_SECONDS)


async def _aiter_sync_gen(
    gen_factory: Callable[[], Iterator[Any]],
    request: Request | None = None,
) -> AsyncIterator[Any]:
    """Drive a blocking sync generator on a worker thread, yielding its items.

    The generator is built and fully iterated inside ``to_thread.run_sync`` so
    neither construction nor any ``next()`` (query rewrite, embedding, Qdrant
    search, rerank, LLM streaming) runs on the asyncio event loop — that keeps
    the loop free to serve concurrent requests. Items cross back to the loop
    via a thread-safe queue: ``None`` signals normal completion and an
    ``Exception`` instance is re-raised on the loop. Mirrors the thread-bridge
    used by ``/ingest/upload``.

    Args:
        gen_factory (Callable[[], Iterator[Any]]): Zero-arg callable returning
            the blocking generator. A factory (not the generator itself) is
            used so construction also happens off the loop.
        request (Request | None): Optional request polled for client
            disconnect; when disconnected the worker-awaiter is cancelled and
            iteration stops. The worker thread cannot be force-killed, so it
            runs to completion and its remaining output is discarded.

    Yields:
        Any: Each item produced by the generator, in order.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _safe_put(item: Any) -> None:
        """Enqueue an item from the worker thread, tolerating a closed loop."""
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except Exception as exc:
            # The loop may be gone after a client disconnect/teardown; log
            # rather than letting the worker-thread exception vanish.
            logger.warning("Could not enqueue stream item (loop unavailable): {}", exc)

    def _pump() -> None:
        """Iterate the blocking generator, forwarding items then a sentinel."""
        try:
            for item in gen_factory():
                _safe_put(item)
            _safe_put(None)
        except Exception as exc:  # surface to the loop, then stop
            _safe_put(exc)

    task = asyncio.create_task(to_thread.run_sync(_pump))
    try:
        while True:
            try:
                item = await asyncio.wait_for(
                    queue.get(),
                    timeout=STREAM_DISCONNECT_POLL_INTERVAL_S,
                )
            except TimeoutError:
                if request is not None and await request.is_disconnected():
                    return
                continue
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        if not task.done():
            task.cancel()


# --- Pydantic models for request and response payloads ---


class SelectCollectionIn(BaseModel):
    """Request payload selecting the active Qdrant collection for a session."""

    name: str


class SelectCollectionOut(BaseModel):
    """Response confirming the active collection selection."""

    ok: bool
    name: str


class AdminOwnerCollections(BaseModel):
    """One foreign owner's logical collection names (admin listing)."""

    owner: str
    collections: list[str]


class AdminCollectionsOut(BaseModel):
    """Admin-shaped /collections/list response: own plus per-owner groups."""

    mine: list[str]
    others: list[AdminOwnerCollections]


class RetentionItemOut(BaseModel):
    """One document, chat or report due for deletion within the notice period.

    ``owner`` is ``None`` for the caller's own items and names the owner
    otherwise (admins with ``all=true`` only). ``collection`` is empty for a
    chat recorded without one. ``name`` is the file name, the
    chat's first question, or the report title — for the caller's own items
    only: another owner's are content, so an admin gets them by ``id``.
    """

    kind: Literal["document", "session", "report"]
    collection: str
    owner: str | None = None
    id: str
    name: str | None
    expires_at: datetime
    warning: bool


class RetentionOut(BaseModel):
    """The retention period in force and what falls due within the notice period."""

    period_days: int | None
    notice_days: int
    items: list[RetentionItemOut]


class MetadataFilterIn(BaseModel):
    """Single metadata filter applied to retrieval queries.

    A filter targets either one ``field`` or several ``fields``. When several
    are given the rule matches if **any** of them matches, which is how a date
    bound covers both ``reference_metadata.timestamp`` (chunks and transcript
    segments) and ``reference_metadata.posting_timestamp`` (media artifacts
    linked to a posting) in one rule.
    """

    field: str = ""
    fields: list[str] = Field(default_factory=list)
    operator: Literal[
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
        "contains",
        "mime_match",
        "date_after",
        "date_on_or_after",
        "date_before",
        "date_on_or_before",
    ]
    value: str | int | float | bool | None = None
    values: list[str | int | float | bool] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_a_target_field(self) -> "MetadataFilterIn":
        """Reject a rule that names no metadata key at all.

        Returns:
            MetadataFilterIn: The validated model.

        Raises:
            ValueError: When neither ``field`` nor ``fields`` is populated.
        """
        if not self.field.strip() and not [entry for entry in self.fields if entry.strip()]:
            raise ValueError("a metadata filter must name 'field' or 'fields'")
        return self

    @model_validator(mode="after")
    def _require_a_numeric_range_bound(self) -> "MetadataFilterIn":
        """Reject a range comparison whose bound is not a number.

        Qdrant's ``models.Range`` bounds are floats and there is no string
        equivalent, so such a rule compiles to nothing on every path and the
        query would run unfiltered — returning strictly more than the caller
        asked for. Refusing it is the only honest option. Numeric strings are
        accepted: an HTML text input cannot send a JSON number.

        Returns:
            MetadataFilterIn: The validated model.

        Raises:
            ValueError: When a range operator carries a non-numeric bound.
        """
        if self.operator in {"gt", "gte", "lt", "lte"} and normalize_numeric_bound(self.value) is None:
            raise ValueError(f"operator '{self.operator}' needs a numeric value")
        return self


class TopicFocusIn(BaseModel):
    """The topic "Ask in chat" opened a session with, as the client sends it."""

    run_id: str
    topic_id: int = Field(ge=0)
    # Generated labels are capped at 80 characters. The bound only stops an
    # oversize value: a 422 here refuses the question that carries it.
    label: str = Field(default="", max_length=500)

    @field_validator("run_id")
    @classmethod
    def _require_a_run_id(cls, value: str) -> str:
        """Accept a well-formed topic run id and nothing else.

        ``Field(pattern=...)`` searches rather than matches, so it would let
        through any value that merely contains a run id.

        Args:
            value (str): The submitted run id.

        Returns:
            str: The run id.

        Raises:
            ValueError: When the value is not a run id.
        """
        if not RUN_ID_PATTERN.fullmatch(value):
            raise ValueError("not a topic run id")
        return value


class TopicFocusOut(BaseModel):
    """A session's stored topic."""

    run_id: str
    topic_id: int
    label: str = ""


class SessionTopicOut(BaseModel):
    """The topic a session belongs to; ``None`` when it has none."""

    topic_focus: TopicFocusOut | None = None


class QueryIn(BaseModel):
    """Request payload for a single RAG query."""

    question: str
    session_id: str | None = None
    # Caller's *logical* collection name. When provided it is owner-gated and
    # resolved to the per-request physical collection, so concurrent queries on
    # different collections never interfere. When omitted, the server falls back
    # to its process-default active collection (legacy single-collection use).
    collection: str | None = None
    metadata_filters: list[MetadataFilterIn] = Field(default_factory=list)
    retrieval_mode: Literal["session", "stateless"] = "session"
    # Hand-picked chunk ids this turn must answer from. Present ⇒ it *is* the
    # scope for this turn and is pinned to the session; absent ⇒ the session's
    # stored scope still applies (``DELETE /sessions/{id}/scope`` clears it).
    # The scope travels with the request because the session row is minted by
    # the first turn, so a client with a selection has nowhere to write it
    # beforehand — installing it afterwards left that first answer unscoped
    # while the UI already claimed it was scoped.
    scope_chunk_ids: list[str] | None = None
    # The topic "Ask in chat" opened this chat with, pinned to the session the
    # way the scope is. Only the turn that creates the session carries it — the
    # row does not exist before that turn — so no later turn can bring back a
    # topic the user removed (``DELETE /sessions/{id}/topic``). Absent ⇒ the
    # stored topic is left as it is. It is never applied to retrieval here:
    # the client sends the topic's ``docint_topic`` rule in ``metadata_filters``.
    topic_focus: TopicFocusIn | None = None
    # Per-turn reasoning override from the chat UI's toggle. ``true``/``false``
    # force the model's thinking mode on or off for this answer; absent (the
    # default) defers to ``OPENAI_ENABLE_THINKING``. Applies to answer
    # synthesis only — query rewriting stays on the plain model.
    reasoning: bool | None = None
    # Which evidence may answer this turn. Orthogonal to ``retrieval_mode``
    # above, which is session routing: a stateless turn and a session turn can
    # each target documents, imagery, or both. ``visual`` answers from the
    # image companion alone and is the only target that puts pixels in front
    # of the model. A pinned scope outranks it — hand-picked chunks are
    # hand-picked whatever the target says.
    retrieval_target: RetrievalTarget = DEFAULT_RETRIEVAL_TARGET


#: The limits a question-list run is held to, read once at import: the request model binds them.
QUESTION_LIST = load_question_list_env()
#: Longest file text a run accepts: every question at its limit, with room for blank lines between.
_QUESTION_TEXT_MAX_CHARS = QUESTION_LIST.max_questions * (QUESTION_LIST.max_chars + 2) * 2


class QuestionRunIn(BaseModel):
    """Request payload for a question-list run: the file's text and the settings every question shares."""

    collection: str
    # The file as the user picked it; the server splits it, so its count is the one the run keeps.
    text: str = Field(max_length=_QUESTION_TEXT_MAX_CHARS)
    metadata_filters: list[MetadataFilterIn] = Field(default_factory=list)
    retrieval_target: RetrievalTarget = DEFAULT_RETRIEVAL_TARGET
    reasoning: bool | None = None


@dataclass(frozen=True)
class QuestionRun:
    """A question-list run as its route froze it: the questions and the settings each is asked under.

    Attributes:
        questions (tuple[str, ...]): The questions, in the file's order. Kept out of the repr.
        metadata_filters (tuple[MetadataFilterIn, ...]): The filters every question retrieves under.
        retrieval_target (RetrievalTarget): Which evidence may answer them.
        reasoning (bool | None): The reasoning switch at start.
    """

    questions: tuple[str, ...] = field(repr=False)
    metadata_filters: tuple[MetadataFilterIn, ...]
    retrieval_target: RetrievalTarget
    reasoning: bool | None

    def query(self, question: str, *, session_id: str, collection: str) -> QueryIn:
        """Build the chat request one question of the run is answered as.

        Args:
            question (str): The question.
            session_id (str): The session the run fills.
            collection (str): The caller's logical collection.

        Returns:
            QueryIn: The request, as a typed turn in that session would send it.
        """
        return QueryIn(
            question=question,
            session_id=session_id,
            collection=collection,
            metadata_filters=list(self.metadata_filters),
            retrieval_target=self.retrieval_target,
            reasoning=self.reasoning,
        )

    def criteria(self) -> dict[str, object]:
        """Return the run's audit criteria: its settings and size, never its questions.

        Returns:
            dict[str, object]: The question count and the settings.
        """
        return {
            "questions": len(self.questions),
            "retrieval_target": self.retrieval_target,
            "metadata_filters": filter_criteria(list(self.metadata_filters)),
            "reasoning": self.reasoning,
        }


class ScopeIn(BaseModel):
    """Request payload for pinning a search scope to a session."""

    chunk_ids: list[str] = Field(default_factory=list)


class ScopeOut(BaseModel):
    """A session's scope plus what it costs against the chat budget."""

    chunk_ids: list[str] = []
    est_tokens: int = 0
    usable_tokens: int = 0
    missing: int = 0


#: Restates ``SEARCH_FIELDS`` as a closed enum so the OpenAPI schema is
#: self-documenting; the endpoints' whitelist check against ``SEARCH_FIELDS``
#: itself stays in place as defense in depth.
SearchFieldName = Literal["text", "author", "network", "uuid"]


class SearchIn(BaseModel):
    """Request payload for a full-text keyword search."""

    question: str
    collection: str | None = None
    metadata_filters: list[MetadataFilterIn] = Field(default_factory=list)
    #: Which payload field the keywords match: the chunk text, or a
    #: whitelisted metadata key (author, author id, …).
    field: SearchFieldName = "text"
    limit: int = Field(default=50, ge=1, le=500)
    cursor: str | None = None


class SearchOut(BaseModel):
    """Keyword-search hits plus the collection's search-index state."""

    #: ``ok`` — every point in the collection is indexed. ``partial`` — some
    #: are not, so the hit list is incomplete (a backfill is running or was
    #: interrupted); ``index_status.missing`` says how many. ``not_indexed`` —
    #: none are, so ``make search-index`` has never run here.
    status: Literal["ok", "partial", "not_indexed"]
    hits: list[dict[str, Any]] = []
    total: int | None = 0
    next_cursor: str | None = None
    index_status: dict[str, Any] = {}


class QueryOut(BaseModel):
    """Grounded answer plus retrieval provenance for a RAG query."""

    answer: str
    sources: list[dict[str, Any]] = []
    #: ``None`` for a stateless turn sent without one: no session exists to
    #: name. A placeholder id here was adopted by clients as a conversation,
    #: and the next session-mode turn then created a row under it.
    session_id: str | None = None
    retrieval_query: str | None = None
    coverage_unit: str | None = None
    retrieval_mode: str | None = None
    #: How many hand-picked chunks a ``retrieval_mode="scoped"`` turn answered
    #: from; absent on an ordinary retrieval.
    scoped_chunk_count: int | None = None
    #: Whether the sources went through the reranker: ``{"applied": bool,
    #: "error": str | None}``. ``applied=False`` means the reranker was
    #: unreachable and the sources are in raw retrieval order — a degraded
    #: turn that must not pass as a normal one. ``None`` when no reranker
    #: was in the loop (scoped turn, no sources).
    rerank: dict[str, Any] | None = None
    #: Which evidence answered the turn: ``all``, ``documents`` or ``visual``.
    retrieval_target: str | None = None
    #: What the visual target put in front of the model:
    #: ``{"images_attached": int}``. ``0`` means the answer came from stored
    #: captions alone because the thumbnails could not be fetched — a degraded
    #: visual turn that must not pass as a normal one. ``None`` on any other
    #: target.
    visual: dict[str, Any] | None = None
    #: How an agent turn answered: ``"lookup"``, or ``"assessment"`` when it
    #: added a labelled model judgement to the cited evidence. ``None`` on a
    #: plain turn.
    answer_mode: str | None = None
    #: An agent turn's trail: ``steps``, ``actions``, ``reason`` and ``answer``,
    #: plus an assessment's ``evidence_chars``. ``None`` on a plain turn, unless
    #: an agent turn handed it the message because the endpoint refused tools:
    #: its trail then says ``reason: "tools_unavailable"``.
    agent: dict[str, Any] | None = None
    #: The analyses an agent turn's ``run_python`` runs kept, in full, each with its stored
    #: ``id`` and the caller's collection name; empty when it kept none.
    analyses: list[dict[str, Any]] = []
    validation_checked: bool | None = None
    validation_mismatch: bool | None = None
    validation_reason: str | None = None


class SummaryDiagnosticsOut(BaseModel):
    """Diagnostics describing coverage and sampling for a summary response."""

    total_documents: int
    covered_documents: int
    coverage_ratio: float
    uncovered_documents: list[str] = []
    coverage_target: float
    coverage_unit: str | None = None
    candidate_count: int | None = None
    deduped_count: int | None = None
    sampled_count: int | None = None
    # True when the tree summarizer's SUMMARY_MAX_LLM_CALLS budget cut the
    # build short, so the summary reflects only part of the collection. The
    # SPA surfaces it as an explicit notice; `None` on payloads cached before
    # the flag existed.
    partial: bool | None = None


class SummarizeOut(BaseModel):
    """Response payload for a collection-level summary request.

    Documents the ``200`` (cache-hit) shape of ``POST /summarize`` and the
    identical ``200`` shape of ``GET /summarize`` -- both build their body with
    ``_cached_summary_payload``. ``job_id`` is unused in either; it exists only
    so this model also documents the POST's ``202`` (queued-build) shape. The endpoint declares
    ``response_model=None`` and returns explicit ``JSONResponse``s (its status
    code varies by outcome), so this class is documentation/typing only.
    """

    summary: str
    sources: list[dict[str, Any]] = []
    summary_diagnostics: SummaryDiagnosticsOut | None = None
    validation_checked: bool | None = None
    validation_mismatch: bool | None = None
    validation_reason: str | None = None
    job_id: str | None = None


class ExtractIn(BaseModel):
    """Request payload for queuing a collection extract.

    Attributes:
        target (str | None): One source to render — a file hash, a media
            hash, an image id or a posting uuid. Omit for the whole
            collection.
        reference_number (str | None): Case file the extract is filed under,
            printed on every page of its PDF like the report's.
        operator (str | None): Who asked for it, printed under the title.
            Client-supplied, as the report's is — the trusted-header principal
            carries a username, not a display name.
    """

    target: str | None = None
    reference_number: str | None = None
    operator: str | None = None


class TopicsIn(BaseModel):
    """Request payload for queuing a topics run.

    Attributes:
        action (Literal["build", "discover", "align", "reduce", "relax"]):
            ``build`` fits a new run, ``discover`` looks for new topics among
            the unassigned chunks, ``align`` places chunks the run has not
            placed yet, ``reduce`` stores which of the run's topics are read as
            one, and ``relax`` places unassigned chunks under a lowered bar.
        min_topic_size (int | None): For ``build`` only: the smallest topic the
            fit may form, in place of ``TOPICS_MIN_TOPIC_SIZE``; ``None`` keeps
            the configured or automatic size.
        run_id (str | None): For ``reduce`` and ``relax``, required: the run the
            request was drawn up against. The job is refused when another run
            is active.
        groups (list[list[int]] | None): For ``reduce``, required: the topic
            ids read as one, two or more per group, no id in two groups; an
            empty list undoes the reduction.
        threshold (float | None): For ``relax``: the lowered bar, the cosine to
            the nearest topic's centre a chunk must reach, 0.01 to 0.99 in
            steps of 0.01; ``None`` undoes the last relax and only measures.
    """

    action: Literal["build", "discover", "align", "reduce", "relax"] = "build"
    min_topic_size: int | None = Field(default=None, ge=2, le=10_000)
    run_id: str | None = None
    groups: list[list[int]] | None = Field(default=None, max_length=10_000)
    threshold: float | None = Field(default=None, ge=0.01, le=0.99)

    @field_validator("run_id")
    @classmethod
    def _run_id_is_a_run_id(cls, value: str | None) -> str | None:
        """Accept a well-formed topic run id and nothing else.

        Args:
            value (str | None): The submitted run id.

        Returns:
            str | None: The run id.

        Raises:
            ValueError: When the value is not a run id.
        """
        if value is not None and not RUN_ID_PATTERN.fullmatch(value):
            raise ValueError("not a topic run id")
        return value

    @model_validator(mode="after")
    def _options_fit_the_action(self) -> "TopicsIn":
        """Refuse a setting the action does not take, and a reduce that is not well formed.

        Returns:
            TopicsIn: The validated model.

        Raises:
            ValueError: When a setting comes with an action that does not take
                it, a reduce lacks its run or groups, or its groups are malformed.
        """
        if self.min_topic_size is not None and self.action != "build":
            raise ValueError("min_topic_size applies to build only")
        if self.threshold is not None and self.action != "relax":
            raise ValueError("threshold applies to relax only")
        if self.groups is not None and self.action != "reduce":
            raise ValueError("groups apply to reduce only")
        if self.action not in ("reduce", "relax"):
            if self.run_id is not None:
                raise ValueError("run_id applies to reduce and relax only")
            return self
        if self.run_id is None:
            raise ValueError(f"a {self.action} needs run_id")
        if self.groups is None:
            if self.action == "reduce":
                raise ValueError("a reduce needs groups")
            return self
        seen: set[int] = set()
        for group in self.groups:
            members = set(group)
            if len(members) < 2 or len(group) > 10_000 or min(members) < 0:
                raise ValueError("a group holds two or more topic ids, none negative")
            if seen & members:
                raise ValueError("a topic id is in two groups")
            seen |= members
        return self

    def options(self) -> dict[str, Any] | None:
        """Return the settings the topics service's run takes as keywords.

        Returns:
            dict[str, Any] | None: The settings given, ``None`` when there are none.
        """
        given = {
            "min_topic_size": self.min_topic_size,
            "run_id": self.run_id,
            "groups": self.groups,
            "threshold": self.threshold,
        }
        return {key: value for key, value in given.items() if value is not None} or None


class IngestDefaultsOut(BaseModel):
    """Deployment-default enrichment toggles for the ingest UI."""

    ner: bool
    hate_speech: bool
    summary: bool
    topics: bool


class IngestIn(BaseModel):
    """Request payload triggering ingestion into a named collection."""

    collection: str
    hybrid: bool | None = None
    ner: bool | None = None
    hate_speech: bool | None = None
    summary: bool | None = None
    topics: bool | None = None


class IngestFinalizeIn(IngestIn):
    """Finalize payload: an ingest request plus how long its upload took.

    A run starts when the client begins uploading, not when the job is
    created, so the client reports the leg the server never saw. It sends an
    *elapsed duration*, never a timestamp: no client clock is trusted, and the
    value is clamped server-side (:func:`docint.core.jobs._clamp_lead`) because
    it bounds a log line. The field is on this subclass rather than
    :class:`IngestIn` so the legacy synchronous ``POST /ingest``, which has no
    upload leg, does not advertise it.
    """

    upload_elapsed_ms: float | None = Field(default=None, ge=0)


#: Most staged files ``GET /ingest/staged`` names individually. They exist so
#: a client can skip what already arrived, so the cost of the cap is only
#: re-sending some of them — an overwrite, never a wrong result. Sized above
#: the largest batches seen in practice (~12k files ≈ 500 KB of JSON).
STAGED_NAME_LIMIT = 50_000


class StagedFileOut(BaseModel):
    """One staged file, as a re-picking client needs to recognise it.

    The size is what makes the recognition safe: a client skips a file it
    already sent, and name alone would also skip one the user has since
    replaced.
    """

    name: str
    bytes: int


class StagedStageOut(BaseModel):
    """One preprocessing stage's tally for a collection.

    ``stage`` is protocol, English in every locale: ``pdf``, ``image`` and
    ``media`` count files, ``ocr_pages`` the scanned pages inside PDFs and
    ``keyframes`` the frames inside clips. ``failed`` counts files whose task
    raised and are waiting for whichever lane next needs them — without it a
    stage stuck at 3/10 reads as merely slow.
    """

    stage: str
    done: int
    total: int
    failed: int


class StagedPreprocessOut(BaseModel):
    """How much of a staged batch the preprocessing pool still has in hand.

    ``running``/``queued`` count tasks; ``stages`` says how far each kind of
    work has got, which is what a progress bar needs — a clip or a scanned PDF
    is a single queued task for minutes at a time.
    """

    running: int
    queued: int
    stages: list[StagedStageOut] = Field(default_factory=list)


class StagedBatchOut(BaseModel):
    """What is staged on the server for a collection, ingested or not.

    An upload that never reached ``POST /ingest/finalize`` — a closed tab, a
    hung browser — leaves its files staged with no job to describe them, and
    the ingest screen had no way to know they were there.

    ``entries`` carries the staged relative paths and sizes so a client
    re-picking the same folder can skip what already arrived; ``partial``
    counts transfers cut off mid-file, which are staged under a ``.part``
    name and are not part of ``files``, ``bytes`` or ``entries``.
    """

    collection: str
    files: int
    bytes: int
    partial: int
    entries: list[StagedFileOut]
    entries_truncated: bool
    preprocess: StagedPreprocessOut


class IngestOut(BaseModel):
    """Response confirming ingestion and reporting its configuration."""

    ok: bool
    collection: str
    data_dir: str
    hybrid: bool
    empty: bool = False


class SessionListOut(BaseModel):
    """List of sessions visible to the caller."""

    sessions: list[dict[str, Any]]


class SessionHistoryOut(BaseModel):
    """Ordered history of messages for a single session."""

    messages: list[dict[str, Any]]


class NERStatsOut(BaseModel):
    """Aggregate statistics over extracted entities and relations."""

    totals: dict[str, int]
    top_entities: list[dict[str, Any]] = []
    entity_types: list[dict[str, Any]] = []
    top_relations: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []


class NERSearchOut(BaseModel):
    """Matching entities returned from a NER search query.

    ``next_cursor``, ``total`` and ``types`` (entities per type, whatever type
    is filtered on) are filled in list mode only.
    """

    results: list[dict[str, Any]] = []
    next_cursor: str | None = None
    total: int | None = None
    types: list[dict[str, Any]] = []


class HateSpeechCategoryFacetOut(BaseModel):
    """How many findings one hate-speech category holds."""

    category: str
    count: int


class DocumentFacetOut(BaseModel):
    """How many findings one document holds, and how many the report has."""

    key: str
    file_hash: str | None = None
    filename: str
    count: int
    in_report: int


class FindingsFacetsOut(BaseModel):
    """Counts of a findings table by category and document."""

    total: int
    matched: int
    in_report: int = 0
    categories: list[HateSpeechCategoryFacetOut] = []
    documents: list[DocumentFacetOut] = []
    documents_total: int


class NERGraphOut(BaseModel):
    """Derived entity graph (nodes + edges) for interactive exploration."""

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    meta: dict[str, int] = {}


class FrontendConfigOut(BaseModel):
    """Deploy-time frontend configuration served to the SPA."""

    graph_top_k: int
    graph_max_top_k: int
    collection_timeout: int
    max_upload_bytes: int
    report_batch_max_items: int
    question_list_max_questions: int
    question_list_max_chars: int
    language: str
    document_retention_days: int | None
    retention_notice_days: int
    topics_enabled: bool
    require_purpose: list[str]


class FileTypeCount(BaseModel):
    """One file-type tally in a collection's document summary."""

    label: str
    count: int


class DocumentsSummaryOut(BaseModel):
    """Collection-wide document aggregates for the Inspector KPI strip."""

    document_count: int
    node_count: int
    file_types: list[FileTypeCount]
    entity_types: list[str]


class VersionOut(BaseModel):
    """App release version."""

    version: str


class HealthOut(BaseModel):
    """Dependency status report (currently: Qdrant reachability)."""

    status: str
    qdrant: bool


class WhoamiOut(BaseModel):
    """The resolved calling identity, for the SPA header."""

    username: str
    # Decorative only — the edge gateway's Authelia displayname, injected
    # alongside (not instead of) X-Auth-User and read under the same trust
    # rule (Principal.display_name). Never part of the identity; None when
    # the gateway isn't in front (dev) or the headers were not trusted.
    display_name: str | None = None


class AgentChatIn(BaseModel):
    """Request payload for a single agent chat turn."""

    message: str
    session_id: str | None = None
    # Caller's *logical* collection name; owner-gated and resolved to the
    # per-request physical collection. Falls back to the process default when
    # omitted (legacy single-collection use).
    collection: str | None = None
    # Per-turn reasoning override from the chat UI's toggle. ``true``/``false``
    # force the model's thinking mode on or off for this answer; absent (the
    # default) defers to ``OPENAI_ENABLE_THINKING``. Applies to answer
    # synthesis only — query rewriting stays on the plain model.
    reasoning: bool | None = None


class AgentChatOut(BaseModel):
    """Response payload for an agent chat turn; either a clarification or answer."""

    status: Literal["clarification", "answer"]
    message: str | None = None
    answer: str | None = None
    sources: list[dict[str, Any]] = []
    session_id: str | None = None
    reason: str | None = None
    intent: str | None = None
    confidence: float | None = None
    tool_used: str | None = None
    latency_ms: float | None = None
    validation_checked: bool | None = None
    validation_mismatch: bool | None = None
    validation_reason: str | None = None
    retried: bool | None = None
    retry_query: str | None = None


class ReportCreateIn(BaseModel):
    """Request payload creating a new (empty) report in a collection."""

    title: str
    # Required: a report is reachable only while its collection is active, so
    # one created without a collection could never be opened again.
    collection_name: str = Field(min_length=1)
    operator: str | None = None
    reference_number: str | None = None
    session_id: str | None = None


class ReportUpdateIn(BaseModel):
    """Request payload updating a report's title or case metadata."""

    title: str | None = None
    operator: str | None = None
    reference_number: str | None = None
    show_toc: bool | None = None
    show_collection_overview: bool | None = None


class ReportItemIn(BaseModel):
    """Request payload adding one snapshotted artifact to a report."""

    artifact_type: str
    dedupe_key: str
    snapshot: dict[str, Any]
    note: str | None = None


# The most items one batch add may carry; reports themselves stay uncapped.
# Read once at import because pydantic bakes it into ReportItemBatchIn below,
# so a per-request read could advertise a ceiling the validator does not
# enforce. The byte ceiling is separate: nginx's DOCINT_API_MAX_BODY_SIZE.
REPORT_BATCH_MAX_ITEMS = load_frontend_env().report_batch_max_items


class ReportItemBatchIn(BaseModel):
    """Request payload adding many snapshotted artifacts to a report at once."""

    items: list[ReportItemIn] = Field(min_length=1, max_length=REPORT_BATCH_MAX_ITEMS)


class TranslateIn(BaseModel):
    """Request payload for on-demand snippet translation."""

    text: str


class ReportItemNoteIn(BaseModel):
    """Request payload setting or clearing an item note."""

    note: str | None = None


class ReportReorderIn(BaseModel):
    """Request payload reordering a report's items."""

    item_ids: list[int]


class ReportListOut(BaseModel):
    """List of reports visible to the caller."""

    reports: list[dict[str, Any]]


# --- API Endpoints ---


@app.get("/config", response_model=FrontendConfigOut, tags=["Meta"])
def get_frontend_config() -> dict[str, int | str | bool | list[str] | None]:
    """Return deploy-time frontend configuration for the SPA.

    Served without a principal dependency so the SPA can read it on first load,
    before any collection or session exists. Values are read from environment
    variables on each call (see :func:`docint.utils.env_cfg.load_frontend_env`
    and :func:`docint.utils.env_cfg.load_language_env`) -- except
    ``report_batch_max_items``, which is the constant the request model was
    built with, so the advertised cap is the enforced one, and
    ``require_purpose``, which is the running audit chain's rule for the same
    reason. Not recorded in the audit trail: it is configuration.

    Returns:
        dict[str, int | str | bool | list[str]]: ``graph_top_k``,
        ``graph_max_top_k``, ``collection_timeout``, ``max_upload_bytes`` (the
        per-request upload ceiling nginx enforces, which the SPA uses to size
        its upload batches), ``report_batch_max_items`` (the most artifacts
        one report batch add may carry, which the SPA refuses an oversize
        section against), ``language`` (the active ``RESPONSE_LANGUAGE``
        locale, ``"en"`` or ``"de"``), ``document_retention_days``
        (``DOCUMENT_RETENTION_DAYS``, ``None`` when off, which the SPA checks
        before asking what falls due) and ``retention_notice_days``
        (``RETENTION_NOTICE_DAYS``), ``topics_enabled``
        (``TOPICS_ENABLED``), and ``require_purpose`` (the audit actions
        ``AUDIT_REQUIRE_PURPOSE`` makes a stated purpose mandatory for,
        sorted; the SPA's purpose bar insists on a purpose while it is not
        empty).
    """
    cfg = load_frontend_env()
    retention = load_document_retention_env()
    return {
        "graph_top_k": cfg.graph_top_k,
        "graph_max_top_k": cfg.graph_max_top_k,
        "collection_timeout": cfg.collection_timeout,
        "max_upload_bytes": cfg.max_upload_bytes,
        "report_batch_max_items": REPORT_BATCH_MAX_ITEMS,
        "question_list_max_questions": QUESTION_LIST.max_questions,
        "question_list_max_chars": QUESTION_LIST.max_chars,
        "language": load_language_env().code,
        "document_retention_days": retention.days,
        "retention_notice_days": retention.notice_days,
        "topics_enabled": load_topics_env().enabled,
        "require_purpose": sorted(audit.current().require_purpose),
    }


@app.get("/config/ingest-defaults", response_model=IngestDefaultsOut, tags=["Meta"])
def get_ingest_defaults() -> dict[str, bool]:
    """Return the deployment's default enrichment toggles for the ingest UI.

    Served without a principal dependency (like ``/config``) so the SPA can
    seed its toggles; the values mirror ``NER_ENABLED``,
    ``ENABLE_HATE_SPEECH_DETECTION``, ``SUMMARY_ON_INGEST`` and
    ``TOPICS_ON_INGEST`` (off whenever ``TOPICS_ENABLED`` is).

    Returns:
        dict[str, bool]: ``ner``, ``hate_speech``, ``summary`` and ``topics``
        deployment defaults.
    """
    topics = load_topics_env()
    return {
        "ner": load_ner_env().enabled,
        "hate_speech": load_hate_speech_env().enabled,
        "summary": load_summary_env().on_ingest,
        "topics": topics.enabled and topics.on_ingest,
    }


@app.get("/version", response_model=VersionOut, tags=["Meta"])
def get_version() -> VersionOut:
    """Return the running app version (unauthenticated, no principal)."""
    return VersionOut(version=__version__)


@app.get("/health", response_model=HealthOut, tags=["Meta"])
async def get_health() -> HealthOut:
    """Report dependency status, re-running the Qdrant probe on demand.

    Unauthenticated like ``/version`` so `make health` and the container
    tooling can call it without a principal. Always HTTP 200 — the Docker
    healthcheck watches ``/version`` (backend liveness), while this endpoint
    reports whether the vector store is usable *right now*, not just at the
    startup probe.

    Returns:
        HealthOut: ``status="ok"`` when Qdrant answered its readiness
            endpoint, ``status="degraded"`` otherwise.
    """
    qdrant_ok = await to_thread.run_sync(rag.probe_qdrant)
    return HealthOut(status="ok" if qdrant_ok else "degraded", qdrant=qdrant_ok)


@app.get("/whoami", response_model=WhoamiOut, tags=["Meta"])
def get_whoami(
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> WhoamiOut:
    """Return the resolved calling identity, for the SPA's AppHeader.

    Principal-gated like every collection-scoped endpoint (401 without a
    trusted header or a configured dev default identity) — unlike ``/config``
    and ``/version``, which are deliberately unauthenticated.

    ``display_name`` is the ``X-Auth-Name`` request header (Authelia's
    displayname, injected by the edge gateway) as the principal resolver
    read it, under the same trust rule as the identity headers. It is purely
    decorative — it plays no part in identity/principal resolution, unlike
    ``username``. ``None`` when the header is absent (dev without the
    gateway in front) or the request's identity headers were not trusted.

    Args:
        principal (Principal): The resolved request principal.

    Returns:
        WhoamiOut: The caller's resolved principal name plus, if present,
            the gateway's decorative display name.
    """
    return WhoamiOut(username=principal.name, display_name=principal.display_name)


@app.get("/collections/list", response_model=list[str] | AdminCollectionsOut, tags=["Collections"])
def collections_list(
    request: Request,
    all: bool = False,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> list[str] | AdminCollectionsOut:
    """List collections: the caller's own, or (admins, with ``?all=true``) everyone's.

    Collections are owner-scoped: a caller only sees the collections they
    ingested themselves. Names are the user-visible logical names, not the
    owner-namespaced physical Qdrant names. Without ``all`` the response is
    the caller's logical names exactly as before. With ``all=true`` an admin
    additionally receives every other owner's collections grouped per owner;
    for non-admins the flag is silently ignored (plain list) so collection
    existence never leaks.

    The caller's own names are not audited; an admin's listing of every other
    owner's collections is, as an ``admin`` event.

    Args:
        request (Request): The incoming request, for the audit trail.
        all (bool): When true and the caller is an admin, also return every
            other owner's collections grouped by owner. Ignored otherwise.
        principal (Principal): The resolved request principal.

    Returns:
        list[str] | AdminCollectionsOut: The caller's collection names,
            sorted; or, for an admin with ``all=true``, ``mine`` (the
            caller's own names) plus ``others`` (every other owner's names,
            grouped and sorted by owner).

    Raises:
        HTTPException: If an error occurs while listing collections.
    """
    everyone = all and principal.is_admin
    op = audit.begin(request, principal, "admin", "collections.list_all") if everyone else None
    others: dict[str, list[str]] = {}
    try:
        mgr = rag.ensure_collection_owner_manager()
        mine = mgr.list_for(principal.name)
        if op is not None:
            for owner, logical in mgr.list_all():
                if owner is None or owner == principal.name:
                    # None-owner legacy rows are unreachable in production
                    # (no default identity => 401 before any resolve).
                    continue
                others.setdefault(owner, []).append(logical)
    except Exception as e:
        logger.opt(exception=e).error("Error listing collections")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if op is None:
        return mine
    op.record(
        target=Target(kind="collection", count=sum(len(names) for names in others.values())),
        criteria={"owners": len(others)},
    )
    return AdminCollectionsOut(
        mine=mine,
        others=[AdminOwnerCollections(owner=o, collections=c) for o, c in others.items()],
    )


@app.get("/collections/retention", response_model=RetentionOut, tags=["Collections"])
def collections_retention(
    request: Request,
    all: bool = False,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> RetentionOut:
    """List the caller's documents, chats and reports due for deletion within the notice period.

    Reads deadlines without touching them, so it bypasses the ownership gate
    and scopes its rows itself. ``all`` behaves as on ``/collections/list``:
    an admin also gets every other owner's items, a non-admin's flag is
    ignored, and only the admin's listing across owners is audited, as an
    ``admin`` event. Items of collections without an owner are never listed
    (the operator report shows them); a chat recorded without a collection
    is listed with an empty one. Sorted soonest first.

    Args:
        request (Request): The incoming request, for the audit trail.
        all (bool): When true and the caller is an admin, include every
            other owner's items. Ignored otherwise.
        principal (Principal): The resolved request principal.

    Returns:
        RetentionOut: The period in force, the notice in days, and the items.

    Raises:
        HTTPException: 500 if a store cannot be read.
    """
    retention = load_document_retention_env()
    everyone = all and principal.is_admin
    op = audit.begin(request, principal, "admin", "collections.retention_all") if everyone else None
    now = datetime.now(UTC)
    items: list[RetentionItemOut] = []
    if retention.enabled:
        try:
            found = _expiring_items(now + timedelta(days=retention.notice_days))
        except Exception:
            logger.exception("Error listing what falls due")
            raise HTTPException(status_code=500, detail="Request failed.") from None
        for item in found:
            if item.owner is None or item.expires_at is None:
                continue
            if not everyone and item.owner != principal.name:
                continue
            items.append(
                RetentionItemOut(
                    kind=item.kind,
                    collection=item.logical or "",
                    owner=None if item.owner == principal.name else item.owner,
                    id=item.id,
                    name=item.name if item.owner == principal.name else None,
                    expires_at=item.expires_at,
                    warning=is_warning_within(item.expires_at, now, retention.notice_days),
                )
            )
    items.sort(key=lambda i: (i.expires_at, i.collection, i.kind, i.name, i.owner or ""))
    if op is not None:
        op.record(
            target=Target(kind="retention_item", count=len(items)),
            criteria={"owners": len({item.owner for item in items if item.owner is not None})},
        )
    return RetentionOut(period_days=retention.days, notice_days=retention.notice_days, items=items)


def _expiring_items(until: datetime | None) -> list[ExpiringItem]:
    """Every owner's documents, chats and reports with a deadline by ``until``, collection names resolved.

    Args:
        until (datetime | None): The horizon; ``None`` for every deadline.

    Returns:
        list[ExpiringItem]: Each with its logical collection name where one is known.
    """
    owners = rag.ensure_collection_owner_manager()
    logical_of = {row.physical: row.logical for row in owners.list_all_activity()}
    items: list[ExpiringItem] = list(rag.ensure_document_retention_manager().expiring_items(until))
    for session in rag.ensure_session_manager().expiring_sessions(until):
        items.append(dataclass_replace(session, logical=logical_of.get(session.physical or "", session.physical)))
    items.extend(rag.ensure_report_manager().expiring_reports(until))
    return items


@app.post("/collections/select", response_model=SelectCollectionOut, tags=["Collections"])
def collections_select(
    payload: SelectCollectionIn,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool | str]:
    """Validate that the caller owns a collection (non-mutating).

    This endpoint no longer changes any server-side state: selection is purely a
    client concern (the SPA keeps the chosen collection locally and sends it on
    each request via the ``collection`` field). It exists only as an ownership
    check — 200 with the name when the caller owns it, 404 otherwise — so a UI
    can confirm a selection without leaking another user's collections. Making
    it stateless is what allows concurrent users on different collections to
    stop clobbering each other (the WS2 fix).

    Args:
        payload (SelectCollectionIn): The payload containing the collection name.
        principal (Principal): The resolved request principal.

    Returns:
        dict[str, bool | str]: ``{"ok": True, "name": <logical>}`` when owned.

    Raises:
        HTTPException: 400 if the collection name is missing, 404 if the caller
            does not own it.
    """
    name = payload.name.strip()
    _require_owned_collection(name, principal)
    return {"ok": True, "name": name}


@app.delete("/collections/{name}", tags=["Collections"])
def collections_delete(
    name: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("delete", "collection.delete")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool]:
    """Delete a collection resolved under the caller's effective owner.

    Deleting a collection the caller's effective owner does not own (or one
    that does not exist) is a 404, so a user can never delete another user's
    data outside their effective-owner scope — including an admin's own
    namespace when a foreign ``owner`` is not explicitly requested. Everything
    connected goes with it — chat sessions and reports included — through the
    cascade retention uses too (:func:`_purge_collection`).

    Args:
        name (str): The user-visible collection name to delete.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``delete`` operation.

    Returns:
        dict[str, bool]: A dictionary indicating success.

    Raises:
        HTTPException: 404 if the caller does not own it; 409 while it is
            already being deleted; 500 on backend failure.
    """
    physical = _require_owned_collection(name, principal)
    try:
        counts = _purge_collection(principal.effective_owner, name.strip(), physical)
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error deleting collection")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(target=Target(kind="collection", ids=[name.strip()], count=1), criteria=counts)
    return {"ok": True}


def _purge_collection(owner: str | None, logical: str, physical: str) -> dict[str, int]:
    """Delete a collection and everything connected to it.

    The one cascade a manual delete and the retention sweep share, so the two
    cannot drift. Qdrant data, source files and extracts go first — the step
    that can fail — then chat sessions, then reports, and the ownership row
    last: a failure anywhere leaves the collection listed, and a retry
    finishes the job, since every step is a no-op on what is already gone.

    Args:
        owner (str | None): The collection's owner.
        logical (str): The user-visible collection name (reports key on it).
        physical (str): The Qdrant collection name (sessions key on it).

    Returns:
        dict[str, int]: How many chat sessions and reports went with it, for
            the audit event.

    Raises:
        HTTPException: 409 when the collection is already being deleted.
    """
    with _purge_guard(physical):
        sessions, report_ids = _purge_collection_held(owner, logical, physical)
    # The staged meter counted upload-time model calls for a run that will
    # never happen now.
    take_staged(physical)
    logger.info("Deleted collection '{}' with {} chat session(s) and {} report(s).", logical, sessions, len(report_ids))
    return {"sessions_deleted": int(sessions or 0), "reports_deleted": len(report_ids)}


def _purge_collection_held(owner: str | None, logical: str, physical: str) -> tuple[int, list[int]]:
    """Run the collection cascade; the caller holds the collection's purge guard.

    Args:
        owner (str | None): The collection's owner.
        logical (str): The user-visible collection name.
        physical (str): The Qdrant collection name.

    Returns:
        tuple[int, list[int]]: Chat sessions deleted, and the ids of the reports deleted.
    """
    rag.delete_collection(physical)
    sessions = rag.ensure_session_manager().delete_sessions_for_collection(physical)
    report_ids = rag.ensure_report_manager().delete_reports_for_collection(owner, logical)
    _discard_report_pdfs(report_ids)
    rag.ensure_collection_owner_manager().delete(owner, logical)
    return int(sessions or 0), list(report_ids)


@app.put("/sessions/{session_id}/scope", response_model=ScopeOut, tags=["Sessions"])
def set_session_scope(
    session_id: str,
    payload: ScopeIn,
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "session.scope.set")),  # noqa: B008 — FastAPI dependency marker
) -> ScopeOut:
    """Restrict a session's answers to a hand-picked set of chunks.

    Refuses a selection larger than the chat context window rather than
    truncating it: scoped answering splices the chunks straight into the
    prompt, and silently dropping part of an investigator's evidence would
    produce an answer that looks complete and is not.

    Args:
        session_id (str): The session to scope.
        payload (ScopeIn): The chunk ids to answer from.
        collection (str | None): Caller's logical collection, owner-gated.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation.

    Returns:
        ScopeOut: The stored scope and its measured cost.

    Raises:
        HTTPException: 404 when the session is missing or not owned, 422 when
            the selection cannot fit the context budget, 500 on failure.
    """
    try:
        with _scoped_collection(collection, principal):
            measured = rag.measure_scope(payload.chunk_ids)
            if payload.chunk_ids and not measured["fits"]:
                raise HTTPException(status_code=422, detail="Invalid request.")
            stored = rag.ensure_session_manager().set_scope(
                session_id,
                principal.effective_owner,
                payload.chunk_ids,
            )
        if not stored:
            raise HTTPException(status_code=404, detail="Not found.")
        op.record(
            target=Target(kind="chunk", ids=list(payload.chunk_ids), count=len(payload.chunk_ids)),
            criteria={"session_id": session_id},
        )
        return ScopeOut(
            chunk_ids=list(payload.chunk_ids),
            est_tokens=int(measured["est_tokens"]),
            usable_tokens=int(measured["usable_tokens"]),
            missing=int(measured["missing"]),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error setting session scope")
        raise HTTPException(status_code=500, detail="Request failed.") from e


@app.delete("/sessions/{session_id}/scope", response_model=ScopeOut, tags=["Sessions"])
def clear_session_scope(
    session_id: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "session.scope.clear")),  # noqa: B008 — FastAPI dependency marker
) -> ScopeOut:
    """Return a session to normal retrieval.

    Args:
        session_id (str): The session to unscope.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation.

    Returns:
        ScopeOut: An empty scope.

    Raises:
        HTTPException: 404 when the session is missing or not owned.
    """
    if not rag.ensure_session_manager().clear_scope(session_id, principal.effective_owner):
        raise HTTPException(status_code=404, detail="Not found.")
    op.record(target=Target(kind="session", ids=[session_id], count=1))
    return ScopeOut()


@app.get("/sessions/{session_id}/topic", response_model=SessionTopicOut, tags=["Sessions"])
def get_session_topic(
    session_id: str,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> SessionTopicOut:
    """Return the topic a session was opened with, read through its own collection.

    Gated exactly like ``GET /sessions/{id}/history``: a session that does not
    exist, belongs to another principal, or is pinned to a collection other
    than the caller's active one is a 404, so the browser's Back button cannot
    carry one collection's topic into another.

    Args:
        session_id (str): The session to read.
        collection (str): The caller's active logical collection.
        principal (Principal): The resolved request principal.

    Returns:
        SessionTopicOut: The stored topic, or ``None`` when the session has none.

    Raises:
        HTTPException: 404 when the session is not found for this principal in
            this collection; 500 on unexpected errors.
    """
    try:
        sm = rag.ensure_session_manager()
        owner = principal.effective_owner
        physical = rag.ensure_collection_owner_manager().resolve(owner, collection)
        if physical is None or sm.get_session_collection(session_id, owner) != physical:
            raise HTTPException(status_code=404, detail="Session not found.")
        stored = sm.get_topic_focus(session_id, owner)
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error reading session topic")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    return SessionTopicOut(topic_focus=TopicFocusOut(**stored) if stored else None)


@app.delete("/sessions/{session_id}/topic", tags=["Sessions"])
def clear_session_topic(
    session_id: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "session.topic.clear")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool]:
    """Remove the topic a session was opened with.

    Answers are then no longer narrowed to it; the session and its turns stay.

    Args:
        session_id (str): The session to update.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation.

    Returns:
        dict[str, bool]: ``{"ok": True}``.

    Raises:
        HTTPException: 404 when the session is missing or not owned.
    """
    if not rag.ensure_session_manager().clear_topic_focus(session_id, principal.effective_owner):
        raise HTTPException(status_code=404, detail="Not found.")
    op.record(target=Target(kind="session", ids=[session_id], count=1))
    return {"ok": True}


class ChunkOut(BaseModel):
    """One chunk's full text, for expanding a search hit."""

    id: str
    text: str


@app.get("/search/chunk", response_model=ChunkOut, tags=["Query"])
def get_search_chunk(
    id: str,
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "search.chunk")),  # noqa: B008 — FastAPI dependency marker
) -> ChunkOut:
    """Return one chunk's full text.

    Search hits carry a capped preview; this backs expanding a single hit
    without inflating every search response with text most hits never need.

    Args:
        id (str): Qdrant point id from a search hit.
        collection (str | None): Caller's logical collection, owner-gated.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        ChunkOut: The chunk id and its full text.

    Raises:
        HTTPException: 404 when the chunk is gone or carries no text — a
            re-ingested collection mints new ids, and an empty string would
            read as an empty chunk rather than a missing one. 500 on failure.
    """
    try:
        with _scoped_collection(collection, principal):
            text = rag.get_chunk_text(id)
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error fetching chunk text")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if text is None:
        raise HTTPException(status_code=404, detail="Not found.")
    op.record(target=Target(kind="chunk", ids=[id], count=1))
    return ChunkOut(id=id, text=text)


@app.post("/search", response_model=SearchOut, tags=["Query"])
def search_collection(
    payload: SearchIn,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "search.fulltext")),  # noqa: B008 — FastAPI dependency marker
) -> SearchOut:
    """Return chunks containing every keyword in the query.

    Pure local lookup — one native Qdrant scroll, no embedding call and no
    inference. Keywords are ANDed and order-independent; matching is
    case-insensitive and prefix-based, so the head of a compound finds the
    compound. ``field`` chooses which payload field the keywords match
    (``text`` by default).

    A collection that has never been backfilled returns ``status:
    "not_indexed"`` with no hits, so an empty ``hits`` list under ``status:
    "ok"`` means "no matches" and nothing else.

    Args:
        payload (SearchIn): Query, optional collection, field, filters and paging.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the parsed keywords
            are its search criteria.

    Returns:
        SearchOut: Hits, exact total, next cursor and index state.

    Raises:
        HTTPException: 422 for an unusable query or an unknown field, 400/404
            from collection resolution, 500 on unexpected failure.
    """
    # Validate at the boundary rather than deep in the RAG layer: an unusable
    # query should be refused before a collection is even resolved. An empty
    # keyword list would otherwise reach the search as "match everything".
    keywords = parse_keywords(payload.question)
    if not keywords:
        raise HTTPException(status_code=422, detail="Invalid request.")
    if payload.field not in SEARCH_FIELDS:
        raise HTTPException(status_code=422, detail="Invalid request.")
    op.container = (payload.collection or "").strip() or None
    op.criteria.update(
        {
            "keywords": keywords,
            "field": payload.field,
            "metadata_filters": filter_criteria(payload.metadata_filters),
            "limit": payload.limit,
            "page": bool(payload.cursor),
        }
    )

    try:
        with _scoped_collection(payload.collection, principal):
            data = rag.search_fulltext(
                payload.question,
                field=payload.field,
                base_filter=build_qdrant_filter(payload.metadata_filters),
                limit=payload.limit,
                cursor=payload.cursor,
            )
        result = SearchOut(**data)
    except HTTPException:
        raise
    except UnknownSearchFieldError as e:
        raise HTTPException(status_code=422, detail="Invalid request.") from e
    except Exception as e:
        logger.opt(exception=e).error("Error running collection search")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(target=chunk_target(result.hits))
    return result


#: Hard cap on chunk-level search-export rows. `export_search_csv` sorts the
#: whole matching set before it can stream a single row (see below), so an
#: unbounded query — most easily a blank question, which legitimately
#: matches the whole (filtered) collection — would hold every matching
#: chunk's full text and reference metadata in memory at once. 50,000 rows
#: comfortably covers any real investigative export while keeping worst-case
#: memory bounded; crossing it refuses the request (409) rather than
#: silently shipping a truncated file that has no field of its own to mark
#: itself incomplete.
MAX_EXPORT_ROWS = 50_000


@app.get("/search/export.csv", tags=["Query"])
def export_search_csv(
    collection: str | None = None,
    question: str = "",
    field: SearchFieldName = "text",
    metadata_filters: str = "",
    session_id: str | None = None,
    marked_ids: str = "",
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.search_csv")),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Stream every matching chunk as CSV.

    The exhaustive, chunk-level counterpart to ``POST /search`` — and the
    replacement for the old ``GET /search/aggregate/export.csv``, whose
    ``value``/``count`` rows could not identify a post or its author, let
    alone show its text. One lane, selected the same way as the JSON
    endpoint and faithful to what it returns (see
    :meth:`RAG.iter_search_matches`): ``field`` chooses which payload field
    the keywords match — the chunk text by default, or a whitelisted
    metadata key — with the same phrase post-filter on a multi-word query
    and the same second scroll over the ``{collection}_images`` companion
    for fields an image can carry, so a marked image hit is never dropped
    from the file. Every row carries a ``kind`` column (``text`` or
    ``image``) so an image row stays distinguishable once downloaded. A
    blank ``question`` exports the whole (filtered) collection rather than
    being refused — the panel never issues a blank query, but a full dump is
    a legitimate export. A keyword search over a collection that is
    unindexed *or only partially indexed* for the chosen field (a backfill
    still running or interrupted) is refused outright (409) rather than
    degrading to an incomplete result set — a CSV has no ``status:
    "partial"`` field to carry its own incompleteness once downloaded, so a
    truncated export would otherwise read as the complete one. An empty
    collection is not a partial index: it streams a header-only CSV rather
    than 409ing with a remedy that names nothing to fix. The same reasoning
    caps the row count at ``MAX_EXPORT_ROWS``: the whole matching set is
    sorted in memory before a single row is streamed, so an oversize match
    (most easily a blank-question export) is refused rather than silently
    cut short.

    Args:
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        question (str): Whitespace-separated keywords; may be blank.
        field (str): A key of ``SEARCH_FIELDS``; ``"text"`` by default.
        metadata_filters (str): JSON-encoded list of filter rules, or blank.
        session_id (str | None): Session whose stored chat scope counts as
            "marked", unioned with ``marked_ids``.
        marked_ids (str): Comma-separated Qdrant point ids to mark, covering a
            selection made before a session exists.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``disclose`` operation, recorded once the
            rows are gathered and before the file streams.

    Returns:
        StreamingResponse: A ``text/csv`` attachment, one row per matching
            chunk, with full chunk text and every reference-metadata field.

    Raises:
        HTTPException: 422 for an unknown field, a non-blank question that
            parses to no usable keyword, or malformed ``metadata_filters``;
            409 when a keyword search runs over a non-empty collection that
            is unindexed or only partially indexed for the chosen field, or
            when the matching set exceeds ``MAX_EXPORT_ROWS``; 400/404 from
            collection resolution; 500 on unexpected failure.
    """
    if field not in SEARCH_FIELDS:
        raise HTTPException(status_code=422, detail="Invalid request.")

    keywords: list[str] = parse_keywords(question) if question.strip() else []

    # Boundary validation, mirroring `POST /search`: an unusable query must
    # be refused before a collection is even resolved. A blank question is
    # always allowed — it exports the whole filtered collection — but a
    # non-blank one that lost every word to the index minimum would
    # otherwise silently widen into that same full dump.
    if question.strip() and not keywords:
        raise HTTPException(status_code=422, detail="Invalid request.")

    try:
        raw_filters = json.loads(metadata_filters) if metadata_filters.strip() else []
    except ValueError as e:
        raise HTTPException(status_code=422, detail="Invalid request.") from e

    from docint.utils.csv_stream import SEARCH_EXPORT_COLUMNS, search_export_row, stream_csv

    marked_from_param = {entry.strip() for entry in marked_ids.split(",") if entry.strip()}

    try:
        with _scoped_collection(collection, principal) as physical:
            if keywords:
                index_status = search_index_status(rag.qdrant_client, physical)
                total = int(index_status.get("total") or 0)
                # An empty collection has nothing to index, so
                # with_search_text=0 there is the honest state, not a missing
                # backfill: it streams a header-only CSV below rather than
                # 409ing with a "run make search-index" remedy that names
                # nothing to fix. A non-empty collection must be both indexed
                # AND complete — `complete` catches a backfill still midway
                # (with_search_text > 0 but missing > 0), which the old
                # `with_search_text`-only check let straight through. A CSV
                # outlives the UI that produced it: unlike `/search`, which
                # can carry `status: "partial"` beside a banner, an export has
                # no channel of its own to report incompleteness once
                # downloaded, so a partial index is refused outright rather
                # than risk an investigator filing a truncated set as the
                # complete evidence.
                if total > 0 and (not index_status.get("indexed") or not index_status.get("complete")):
                    missing = index_status.get("missing")
                    logger.warning(
                        "Search export refused | collection={!r} indexed={} total={} with_search_text={} missing={}",
                        physical,
                        index_status.get("indexed"),
                        total,
                        index_status.get("with_search_text"),
                        missing,
                    )
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Collection is not fully search-indexed ({missing} of {total} chunks "
                            "missing). Run `make search-index` first."
                        ),
                    )
                # A metadata field carries its own index, separate from
                # `search_text`. Lazily ensured here too, mirroring
                # `search_fulltext`, so a first-ever field export on a
                # pre-existing collection builds the index rather than
                # 409ing where the panel would have quietly succeeded. The
                # 409 itself stays gated on `total > 0`, like the check
                # above — an empty collection has nothing to be indexed for
                # this field either, so there is still no remedy worth
                # naming.
                if field != "text":
                    rag._ensure_field_indexes_once(physical)
                    if total > 0 and not field_indexes_ready(rag.qdrant_client, physical, field):
                        logger.warning(
                            "Field index missing | collection={!r} field={} — run `make search-index`",
                            physical,
                            field,
                        )
                        raise HTTPException(
                            status_code=409,
                            detail="Collection is not indexed for this field. Run `make search-index` first.",
                        )

            marked_from_scope: list[str] = (
                rag.ensure_session_manager().get_scope(session_id, principal.effective_owner) if session_id else []
            )
            marked = set(marked_from_scope) | marked_from_param

            # Bounded, not streamed straight through: everything below sorts
            # the whole set before the first row goes out, so it has to be
            # materialized either way. A blank question legitimately matches
            # the whole (filtered) collection, so nothing upstream already
            # bounds this. Refusing outright once the cap is crossed matches
            # the index-completeness gate above: a CSV has no field of its
            # own to mark itself incomplete, so a silently truncated file
            # would be indistinguishable from a complete one once downloaded.
            chunks: list[dict[str, Any]] = []
            for chunk in rag.iter_search_matches(
                question,
                field=field,
                base_filter=build_qdrant_filter(raw_filters),
            ):
                if len(chunks) >= MAX_EXPORT_ROWS:
                    logger.warning(
                        "Search export refused | collection={!r} reason=over_row_cap cap={}",
                        physical,
                        MAX_EXPORT_ROWS,
                    )
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Search matched more than {MAX_EXPORT_ROWS} chunks, too many to export at "
                            "once. Narrow the query or add metadata filters and try again."
                        ),
                    )
                chunks.append(chunk)
    except HTTPException:
        raise
    except UnknownSearchFieldError as e:
        raise HTTPException(status_code=422, detail="Invalid request.") from e
    except KeywordTooShortError as e:
        raise HTTPException(status_code=422, detail="Invalid request.") from e
    except Exception as e:
        logger.exception("Error exporting search results")
        raise HTTPException(status_code=500, detail="Request failed.") from e

    chunks.sort(key=lambda c: (str(c.get("filename") or ""), c.get("page") or 0, c.get("row") or 0))
    op.record(
        target=chunk_target(chunks),
        criteria={
            "keywords": keywords,
            "field": field,
            "metadata_filters": raw_filters,
            "session_id": session_id,
            "marked": len(marked),
        },
        recipient="download:csv",
    )

    def row_iter() -> Iterator[dict[str, Any]]:
        for chunk in chunks:
            yield search_export_row(chunk, marked=str(chunk.get("id") or "") in marked)

    # A blank question exports the whole collection regardless of `field` —
    # naming the file after the field would misrepresent an unscoped dump as
    # an author-only (or similarly scoped) result set.
    stem = f"{physical}-{field}" if field != "text" and question.strip() else f"{physical}-search"
    return StreamingResponse(
        stream_csv(row_iter(), SEARCH_EXPORT_COLUMNS),
        media_type="text/csv; charset=utf-8",
        headers=_csv_attachment_headers(stem),
    )


def _chat_criteria(payload: QueryIn) -> dict[str, object]:
    """Return a chat turn's audit criteria: its parameters, never its text.

    Args:
        payload (QueryIn): The turn's request.

    Returns:
        dict[str, object]: The question by hash, plus the turn's settings.
    """
    return {
        "question_sha256": sha256_text(payload.question),
        "session_id": payload.session_id,
        "retrieval_mode": payload.retrieval_mode,
        "retrieval_target": payload.retrieval_target,
        "metadata_filters": filter_criteria(payload.metadata_filters),
        "scope_chunks": len(payload.scope_chunk_ids) if payload.scope_chunk_ids is not None else None,
        "topic_id": payload.topic_focus.topic_id if payload.topic_focus is not None else None,
        "reasoning": payload.reasoning,
    }


def _chat_model_alias() -> str:
    """Return the chat model a turn asks for, for its ``ai_call`` event.

    Returns:
        str: The configured text model, ``unknown`` when none is.
    """
    return str(getattr(rag, "text_model_id", None) or "unknown")


#: What a chat turn may record besides its ``query``, read once at import: a key set later needs a restart.
_CHAT_ALSO = audit.chat_also(load_workbench_env().enabled)


def _served_analyses(data: Any, collection: str | None) -> list[dict[str, Any]]:
    """Serve a chat turn's analyses under the caller's collection name.

    Args:
        data (Any): The turn's payload; its ``analyses`` are as they were stored.
        collection (str | None): The request's logical collection.

    Returns:
        list[dict[str, Any]]: Each analysis with ``provenance.collection`` set; empty when the turn kept none.
    """
    analyses = data.get("analyses") if isinstance(data, dict) else None
    if not isinstance(analyses, list):
        return []
    return [served_analysis(analysis, collection) for analysis in analyses if isinstance(analysis, dict)]


def _record_chat_turn(
    op: Operation,
    *,
    answer: str,
    sources: Sequence[Any],
    session_id: str | None,
    answer_operation: str = "chat.answer",
) -> None:
    """Record a finished chat turn: what it showed, what it handed to workbench, then the model call that answered it.

    The ``query`` event names the sources the answer came with. Its
    ``disclose`` children, one per ``run_python`` call in the bound ledger,
    come next; its ``ai_call`` child is the answer's transfer record, with the
    hash of the answer and the same sources as the model's evidence. The
    turn's other model calls (query embedding, rerank, validation) went to the
    same inference service with the same question and passages.

    Args:
        op (Operation): The turn's open ``query`` operation.
        answer (str): The answer text, hashed and never stored.
        sources (Sequence[Any]): The sources returned with it.
        session_id (str | None): The session the turn belongs to.
        answer_operation (str): The ``ai_call`` event's operation name.
    """
    target = chunk_target(sources)
    op.record(target=target, criteria={"session_id": session_id})
    ledger = current_ledger()
    if ledger is not None:
        audit.write_disclosures(op, ledger.take())
    if answer:
        op.child(
            "ai_call",
            answer_operation,
            target=target,
            recipient="inference:chat",
            ai=AiCall(
                model_alias=_chat_model_alias(),
                output_sha256=sha256_text(answer),
                sources=list(target.ids),
            ),
        )


def get_job_manager() -> IngestJobManager:
    """Return the ingest job manager the request handlers should use.

    The application's own manager is a module-level instance built once at
    import. Routing every handler through this dependency lets a test override
    it with ``app.dependency_overrides`` and supply a manager of its own,
    instead of mutating the shared instance's private state between tests.

    Defined ahead of the chat routes, which depend on it; ``job_manager``
    itself is built further down, once its runner exists.

    Returns:
        IngestJobManager: The manager backing the ``/ingest/jobs*`` endpoints.
    """
    return job_manager


def _refuse_while_question_run(jobs: IngestJobManager, payload: QueryIn, owner: str) -> None:
    """Refuse a typed turn into a session a question-list run is still filling.

    Both would append turns at once, and a turn's index is the session's turn count, read
    without a lock: two turns could take one index, and a report would key one answer for both.

    Args:
        jobs (IngestJobManager): The job registry.
        payload (QueryIn): The turn's request.
        owner (str): The session's owner.

    Raises:
        HTTPException: 409 with code ``question_run_active``.
    """
    if payload.retrieval_mode == "stateless" or not payload.session_id:
        return
    if jobs.find_active(owner, "questions", payload.session_id) is not None:
        raise HTTPException(
            status_code=409,
            detail={"message": "A question list is still filling this chat.", "code": "question_run_active"},
        )


def _ensure_query_engine() -> None:
    """Build the active collection's index and query engine if this process has none yet."""
    if getattr(rag, "query_engine", None) is None:
        if getattr(rag, "index", None) is None:
            rag.create_index()
        rag.create_query_engine()


def _session_turn(
    payload: QueryIn,
    *,
    session_id: str,
    owner: str,
    metadata_filters: Any,
    vector_store_kwargs: dict[str, Any],
    scoped_node_ids: Sequence[str] | None,
    independent: bool = False,
) -> tuple[dict[str, Any], str | None]:
    """Answer one turn in a session and store it, as ``/query`` and a question-list run do.

    Runs inside the caller's collection and reasoning scopes. An agent turn reads its own
    history; its validator is handed the message the question follows, read before the turn
    is stored. An independent turn (a question of a list) reads no history at all, so its
    validator gets none either, and it is stored only in a session that still exists.

    Args:
        payload (QueryIn): The turn's request.
        session_id (str): The session it is stored in.
        owner (str): The session's owner.
        metadata_filters (Any): The compiled request filters, ``None`` without any.
        vector_store_kwargs (dict[str, Any]): Native query kwargs, the compiled filter in them.
        scoped_node_ids (Sequence[str] | None): The session's pinned scope, if any.
        independent (bool): Answer as if the session held no earlier turns, in a session that
            must still exist (see :meth:`SessionManager.chat`).

    Returns:
        tuple[dict[str, Any], str | None]: The turn's payload (``turn_idx`` included), and the
            user message it followed, for the validator.
    """
    agent = _agent_turn_allowed(payload.retrieval_target)
    previous_user_input: str | None = None
    if agent and not independent and rag.sessions is not None:
        # Read before the turn is stored: an agent lookup is validated beside the message it follows.
        prior_turn = rag.sessions.get_prior_turn(session_id, owner=owner)
        previous_user_input = prior_turn.user_text if prior_turn is not None else None
    data = rag.chat(
        payload.question,
        session_id=session_id,
        owner=owner,
        metadata_filters=metadata_filters,
        metadata_filters_active=(metadata_filters is not None or bool(vector_store_kwargs)),
        metadata_filter_rules=payload.metadata_filters,
        vector_store_kwargs=vector_store_kwargs or None,
        scoped_node_ids=scoped_node_ids or None,
        retrieval_target=payload.retrieval_target,
        agent=agent,
        independent=independent,
        require_session=independent,
    )
    return data, previous_user_input


@dataclass(frozen=True)
class _TurnOutcome:
    """What a finished turn answered, and the validator's verdict on it.

    Attributes:
        answer (str): The answer text.
        sources (list[dict[str, Any]]): Its sources.
        retrieval_query (str | None): The query a plain lookup retrieved with.
        validation (dict[str, bool | str | None]): The ``validation_*`` fields.
    """

    answer: str
    sources: list[dict[str, Any]]
    retrieval_query: str | None
    validation: dict[str, bool | str | None]


def _finish_turn(data: Any, *, question: str, previous_user_input: str | None) -> _TurnOutcome:
    """Read a turn's answer and sources out of its payload and validate it.

    Args:
        data (Any): The turn's payload.
        question (str): The user's question, verbatim.
        previous_user_input (str | None): The message the question followed, if the validator reads one.

    Returns:
        _TurnOutcome: The answer, its sources and the validation.
    """
    payload: dict[str, Any] = data if isinstance(data, dict) else {}
    answer = str(payload.get("response") or payload.get("answer") or "")
    sources: list[dict[str, Any]] = payload.get("sources", [])
    retrieval_query = str(payload.get("retrieval_query") or "") if payload.get("retrieval_query") is not None else None
    diagnostics = payload.get("summary_diagnostics")
    # `retrieval_mode` here is the session-routing mode ("session"/"stateless"), not the
    # retrieval tool, so it is not forwarded as `tool_used`; the orchestrator path
    # populates `tool_used` on the RetrievalResult instead.
    validation = _turn_validation(
        payload,
        question=question,
        answer=answer,
        sources=sources,
        previous_user_input=previous_user_input,
        summary_diagnostics=diagnostics if isinstance(diagnostics, dict) else None,
        retrieval_query=retrieval_query,
    )
    return _TurnOutcome(answer=answer, sources=sources, retrieval_query=retrieval_query, validation=validation)


@app.post("/query", response_model=QueryOut, tags=["Query"])
def query(
    payload: QueryIn,
    request: Request,
    op: Operation = Depends(audited("query", "chat.query", also=_CHAT_ALSO)),  # noqa: B008 — FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Handle a query request.

    Args:
        payload (QueryIn): The query payload containing the question and session ID.
        request (Request): The incoming request used to resolve the calling principal
            for session-backed chats.
        op (Operation): The audited ``query`` operation; each ``run_python``
            call is its ``disclose`` child and the answer's model call its
            ``ai_call`` child.
        jobs (IngestJobManager): The job registry, asked whether a question
            list is filling the session.

    Returns:
        QueryOut: The query response containing the answer, sources, and session ID.

    Raises:
        HTTPException: If an error occurs while processing the query; 409 while
            a question list is filling the session.
    """
    op.container = (payload.collection or "").strip() or None
    op.criteria.update(_chat_criteria(payload))
    try:
        principal = resolve_principal(request)
        physical = _resolve_request_collection(payload.collection, principal)
        _refuse_while_question_run(jobs, payload, principal.effective_owner)

        metadata_filters = build_metadata_filters(payload.metadata_filters)
        vector_store_kwargs = {}
        qdrant_filter = build_qdrant_filter(payload.metadata_filters)
        if qdrant_filter is not None:
            vector_store_kwargs["qdrant_filters"] = qdrant_filter

        _validate_requested_scope(
            payload.scope_chunk_ids or [],
            physical,
            payload.session_id,
            principal.effective_owner,
        )

        with audit.forwarding_of(op.context), audit.disclosing(op):
            with rag.collection_scope(physical), rag.reasoning_scope(payload.reasoning):
                _ensure_query_engine()

                data: dict[str, Any]
                previous_user_input: str | None = None
                if payload.retrieval_mode == "stateless":
                    # Stateless mode has no session to pin a scope to, so the
                    # request is the only place one can come from.
                    stateless_scope = [str(entry) for entry in payload.scope_chunk_ids or []]
                    data = {}
                    if _agent_turn_allowed(payload.retrieval_target):
                        # Drained to its final payload.
                        for item in rag.stream_stateless_agent_turn(
                            payload.question,
                            metadata_filters=metadata_filters,
                            metadata_filter_rules=payload.metadata_filters,
                            vector_store_kwargs=vector_store_kwargs or None,
                            scoped_node_ids=stateless_scope or None,
                            retrieval_target=payload.retrieval_target,
                        ):
                            if isinstance(item, dict):
                                data = item
                    else:
                        data = rag.run_query(
                            payload.question,
                            metadata_filters=metadata_filters,
                            metadata_filter_rules=payload.metadata_filters,
                            vector_store_kwargs=vector_store_kwargs or None,
                            scoped_node_ids=stateless_scope or None,
                            retrieval_target=payload.retrieval_target,
                        )
                    session_id = payload.session_id
                else:
                    session_id = rag.start_session(
                        payload.session_id,
                        owner=principal.effective_owner,
                    )
                    # A session pinned to hand-picked chunks answers only from
                    # them — no vector retrieval at all. Resolved here, once the
                    # id exists, so a scope carried by the very first turn is used
                    # for that turn and pinned for the next.
                    scoped_node_ids = _apply_turn_scope(
                        session_id,
                        principal.effective_owner,
                        payload.scope_chunk_ids,
                    )
                    _apply_turn_topic(session_id, principal.effective_owner, payload.topic_focus)
                    # An agent turn reads its own history, and its fallback binds none on this endpoint.
                    data, previous_user_input = _session_turn(
                        payload,
                        session_id=session_id,
                        owner=principal.effective_owner,
                        metadata_filters=metadata_filters,
                        vector_store_kwargs=vector_store_kwargs,
                        scoped_node_ids=scoped_node_ids,
                    )
                # Within the request's reasoning scope, so a probe asks the agent client the turn used.
                if _refused_tools(data):
                    _confirm_tools_rejection()

            outcome = _finish_turn(data, question=payload.question, previous_user_input=previous_user_input)
            answer, sources = outcome.answer, outcome.sources
            coverage_unit = (
                str(data.get("coverage_unit") or "")
                if isinstance(data, dict) and data.get("coverage_unit") is not None
                else None
            )
            retrieval_mode = (
                str(data.get("retrieval_mode") or "")
                if isinstance(data, dict) and data.get("retrieval_mode") is not None
                else None
            )
            _record_chat_turn(op, answer=answer, sources=sources, session_id=session_id)
        return {
            "answer": answer,
            "sources": sources,
            "session_id": session_id,
            "retrieval_query": outcome.retrieval_query,
            "coverage_unit": coverage_unit,
            "retrieval_mode": retrieval_mode,
            "scoped_chunk_count": (
                data.get("scoped_chunk_count") if isinstance(data, dict) and retrieval_mode == "scoped" else None
            ),
            "rerank": data.get("rerank") if isinstance(data, dict) else None,
            "retrieval_target": (
                str(data.get("retrieval_target") or payload.retrieval_target)
                if isinstance(data, dict)
                else payload.retrieval_target
            ),
            "visual": data.get("visual") if isinstance(data, dict) else None,
            "answer_mode": data.get("answer_mode") if isinstance(data, dict) else None,
            "agent": data.get("agent") if isinstance(data, dict) else None,
            "analyses": _served_analyses(data, payload.collection),
            **outcome.validation,
        }
    except HTTPException:
        raise
    except SessionCollectionMismatchError as exc:
        raise HTTPException(status_code=409, detail="Session is pinned to a different collection.") from exc
    except Exception as exc:
        logger.opt(exception=exc).error("Unexpected error processing query")
        raise HTTPException(status_code=500, detail="Request failed.") from exc


@app.post("/stream_query", tags=["Query"])
async def stream_query(
    payload: QueryIn,
    request: Request,
    op: Operation = Depends(audited("query", "chat.query", also=_CHAT_ALSO)),  # noqa: B008 — FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Handle a streaming query request.

    The turn's audit events are written when the answer is complete, before
    the final frame that carries its sources; a failed write ends the stream
    with the generic error frame instead. A stream that breaks off — an
    error, a client gone — is recorded as failed.

    Args:
        payload (QueryIn): The query payload containing the question and session ID.
        request (Request): The incoming request used to resolve the calling principal
            for session-backed chats.
        op (Operation): The audited ``query`` operation.
        jobs (IngestJobManager): The job registry, asked whether a question
            list is filling the session.

    Returns:
        StreamingResponse: A streaming response that yields SSE events during the query.

    Raises:
        HTTPException: If an error occurs while processing the streaming query;
            409 while a question list is filling the session.
    """
    op.container = (payload.collection or "").strip() or None
    op.criteria.update(_chat_criteria(payload))
    principal = resolve_principal(request)
    physical = _resolve_request_collection(payload.collection, principal)

    metadata_filters = build_metadata_filters(payload.metadata_filters)
    vector_store_kwargs = {}
    qdrant_filter = build_qdrant_filter(payload.metadata_filters)
    if qdrant_filter is not None:
        vector_store_kwargs["qdrant_filters"] = qdrant_filter

    session_owner: str | None = None
    if payload.retrieval_mode != "stateless":
        session_owner = principal.effective_owner
        # Up-front collection-pin check so a mismatch is a clean 409 rather than
        # an in-stream SSE error: resuming an owned session against a different
        # collection must be refused before any retrieval runs.
        if payload.session_id:
            pinned = rag.ensure_session_manager().get_session_collection(payload.session_id, session_owner)
            if pinned is not None and pinned != physical:
                raise HTTPException(
                    status_code=409,
                    detail="Session is pinned to a different collection.",
                )
        _refuse_while_question_run(jobs, payload, session_owner)

    # Same reasoning as the pin check above: an unaffordable scope must be a
    # clean 422 before the SSE body opens, not an in-stream error.
    _validate_requested_scope(
        payload.scope_chunk_ids or [],
        physical,
        payload.session_id,
        session_owner,
    )

    async def _stream_body() -> AsyncIterator[str]:
        """Generate SSE events for the streaming query.

        Runs inside the request's :meth:`RAG.collection_scope` (opened by the
        ``event_generator`` wrapper) so every retrieval/generation call resolves
        the caller's own physical collection.

        Returns:
            AsyncIterator[str]: An asynchronous iterator yielding SSE events.

        Yields:
            Iterator[AsyncIterator[str]]: An asynchronous iterator yielding SSE events.
        """
        try:
            full_answer = ""
            final_payload: dict[str, Any] | None = None
            previous_user_input: str | None = None
            if payload.retrieval_mode == "stateless":
                # Stateless mode has no session to pin a scope to, so the
                # request is the only place one can come from.
                stateless_scope = [str(entry) for entry in payload.scope_chunk_ids or []]
                if _agent_turn_allowed(payload.retrieval_target):

                    def _make_stateless_agent_turn() -> Iterator[Any]:
                        """Build the stateless agent turn's stream off the event loop.

                        Returns:
                            Iterator[Any]: Steps, answer text, then the final payload.
                        """
                        return cast(
                            "Iterator[Any]",
                            rag.stream_stateless_agent_turn(
                                payload.question,
                                metadata_filters=metadata_filters,
                                metadata_filter_rules=payload.metadata_filters,
                                vector_store_kwargs=vector_store_kwargs or None,
                                scoped_node_ids=stateless_scope or None,
                                retrieval_target=payload.retrieval_target,
                            ),
                        )

                    async for chunk in _aiter_sync_gen(_make_stateless_agent_turn, request):
                        if isinstance(chunk, str):
                            full_answer += chunk
                            yield f"data: {json.dumps({'token': chunk})}\n\n"
                        elif isinstance(chunk, AgentProgress):
                            yield _sse_agent_frame(chunk)
                        elif isinstance(chunk, dict):
                            final_payload = {**chunk, "session_id": payload.session_id}
                else:
                    stateless_data = await rag.run_query_async(
                        payload.question,
                        metadata_filters=metadata_filters,
                        metadata_filter_rules=payload.metadata_filters,
                        vector_store_kwargs=vector_store_kwargs or None,
                        scoped_node_ids=stateless_scope or None,
                        retrieval_target=payload.retrieval_target,
                    )

                    answer_text = str(stateless_data.get("response") or stateless_data.get("answer") or "")
                    async for event in _stream_simulated_text(answer_text):
                        event_payload = json.loads(event[6:].strip())
                        token = str(event_payload.get("token") or "")
                        full_answer += token
                        yield event

                    final_payload = {
                        "response": answer_text,
                        "sources": stateless_data.get("sources") or [],
                        "session_id": payload.session_id,
                        "reasoning": stateless_data.get("reasoning"),
                        "retrieval_target": stateless_data.get("retrieval_target") or payload.retrieval_target,
                        "visual": stateless_data.get("visual"),
                    }
            else:
                # Resolved once, on the first pass, and reused by the corrective
                # retry. The prior turn especially: recomputing it after the
                # first pass has persisted would bind the answer this turn is
                # replacing as that same turn's own context.
                stream_state: dict[str, Any] = {}

                def _make_chat_stream(
                    retrieval_query: str | None = None,
                    *,
                    replace_turn_idx: int | None = None,
                    fallback_trail: dict[str, Any] | None = None,
                ) -> Iterator[Any]:
                    """Build the blocking chat stream off the event loop.

                    Session start, history load, and the retrieval/LLM stream
                    are all synchronous and so run on the worker thread driven
                    by ``_aiter_sync_gen``. Either pass answers the user's
                    question.

                    Args:
                        retrieval_query (str | None): What to retrieve with.
                            ``None`` (the first pass) keeps this endpoint's
                            internal retrieval rewrite; a value (the corrective
                            retry) is already a retrieval query, so rewriting it
                            again would undo the correction.
                        replace_turn_idx (int | None): Overwrite this persisted
                            turn instead of appending one.
                        fallback_trail (dict[str, Any] | None): The trail of the
                            agent turn that handed the first pass to the plain
                            path, for the retry's row to keep.

                    Returns:
                        Iterator[Any]: The sync chat-chunk generator.
                    """
                    # The React chat UI calls /stream_query, so this is where
                    # generation-time history is wired: bind the prior
                    # user/assistant exchange (owner-scoped) onto the synthesis
                    # templates while keeping this endpoint's own internal
                    # retrieval rewrite (``skip_query_rewrite=False``).
                    if "session_id" not in stream_state:
                        resolved_id = rag.start_session(payload.session_id, owner=session_owner)
                        stream_state["session_id"] = resolved_id
                        stream_state["prior_turn"] = (
                            rag.sessions.get_prior_turn(resolved_id, owner=session_owner)
                            if rag.sessions is not None
                            else None
                        )
                        # A session pinned to hand-picked chunks answers only
                        # from them — no vector retrieval at all. Resolved here,
                        # once the id exists, so a scope carried by the very
                        # first turn is used for that turn and pinned for the
                        # next.
                        stream_state["scoped_node_ids"] = (
                            _apply_turn_scope(
                                resolved_id,
                                session_owner,
                                payload.scope_chunk_ids,
                            )
                            or None
                        )
                        _apply_turn_topic(resolved_id, session_owner, payload.topic_focus)
                        stream_state["agent"] = _agent_turn_allowed(payload.retrieval_target)
                    # The retry re-answers a rejected lookup, so any second pass is a plain lookup.
                    agent: bool = stream_state["agent"] if retrieval_query is None else False
                    prior_turn = stream_state["prior_turn"]
                    if not agent and prior_turn is not None:
                        prior_turn = prior_turn.evidence_only()
                    return cast(
                        "Iterator[Any]",
                        rag.stream_chat(
                            payload.question,
                            session_id=stream_state["session_id"],
                            owner=session_owner,
                            metadata_filters=metadata_filters,
                            metadata_filters_active=(metadata_filters is not None or bool(vector_store_kwargs)),
                            metadata_filter_rules=payload.metadata_filters,
                            vector_store_kwargs=vector_store_kwargs or None,
                            prior_turn=prior_turn,
                            skip_query_rewrite=False,
                            scoped_node_ids=stream_state["scoped_node_ids"],
                            replace_turn_idx=replace_turn_idx,
                            retrieval_target=payload.retrieval_target,
                            agent=agent,
                            retrieval_query=retrieval_query,
                            fallback_trail=fallback_trail,
                        ),
                    )

                async for chunk in _aiter_sync_gen(_make_chat_stream, request):
                    if isinstance(chunk, str):
                        full_answer += chunk
                        yield f"data: {json.dumps({'token': chunk})}\n\n"
                    elif isinstance(chunk, AgentProgress):
                        yield _sse_agent_frame(chunk)
                    elif isinstance(chunk, dict):
                        final_payload = chunk
                previous_user_input = getattr(stream_state.get("prior_turn"), "user_text", None)

            if final_payload is None:
                # No final payload: the client went away, or the turn produced nothing.
                audit.settle_quietly(op, criteria={"incomplete": True})
                return

            payload_out = dict(final_payload)
            # Read off the first pass, on the loop: only a probe takes a thread, and the retry replaces the payload.
            if _refused_tools(payload_out):
                await to_thread.run_sync(_confirm_tools_rejection)
            answer = str(payload_out.get("response") or payload_out.get("answer") or "")
            if not answer:
                answer = full_answer
            sources = payload_out.get("sources")
            if not isinstance(sources, list):
                sources = cast(list[dict[str, Any]], [])
            stream_summary_diagnostics = (
                payload_out.get("summary_diagnostics")
                if isinstance(payload_out.get("summary_diagnostics"), dict)
                else None
            )
            stream_retrieval_query = (
                str(payload_out.get("retrieval_query")) if payload_out.get("retrieval_query") else None
            )
            # `retrieval_mode` here is the session-routing mode, not the
            # retrieval tool, so it is not forwarded as `tool_used`.
            validation = _turn_validation(
                payload_out,
                question=payload.question,
                answer=answer,
                sources=sources,
                previous_user_input=previous_user_input,
                summary_diagnostics=stream_summary_diagnostics,
                retrieval_query=stream_retrieval_query,
            )
            payload_out.update(validation)
            # Persist validation onto the row stream_chat already wrote so
            # restored sessions see the same banner state as fresh turns.
            # turn_idx is set only by the session-mode branch in
            # session_manager.stream_chat; the stateless branch doesn't
            # persist a turn at all and so won't carry it.
            turn_idx = payload_out.pop("turn_idx", None)

            # Corrective retry: an answer the validator rejected *and* that is
            # itself weak gets one more attempt with a reformulated query. The
            # gate is deliberately narrow — a mismatched but substantive answer
            # is still worth showing, a scoped turn runs no retrieval for a new
            # query to change, and without a persisted turn there is nothing to
            # overwrite, which would leave the user asking twice. An agent turn
            # never retries: it wrote its own searches, and a plain pass would
            # overwrite its row. A turn it handed to the plain path does, and
            # keeps the trail saying why.
            # Session mode only, and named as such rather than inferred from the
            # absent turn_idx: the retry re-enters ``_make_chat_stream``, which
            # only exists on that branch.
            retry_query: str | None = None
            final_answer, final_sources = answer, sources
            first_trail = payload_out.get("agent") if isinstance(payload_out.get("agent"), dict) else None
            if (
                payload.retrieval_mode != "stateless"
                and isinstance(turn_idx, int)
                and validation.get("validation_mismatch") is True
                and is_weak_answer(answer)
                and payload_out.get("retrieval_mode") not in ("scoped", "agent")
                and load_corrective_retry_env().enabled
            ):
                try:
                    retry_query = await to_thread.run_sync(
                        _reformulated_query,
                        payload.question,
                        stream_retrieval_query,
                        cast("str | None", validation.get("validation_reason")),
                    )
                except Exception as exc:
                    logger.opt(exception=exc).warning("Corrective retry reformulation failed")

            if retry_query:
                # Announced before the second stream opens: the SPA discards
                # the rejected answer on this frame, so a silent swap is
                # impossible even if everything after it fails.
                yield f"data: {json.dumps({'retry': {'query': retry_query}})}\n\n"

                def _make_retry_stream() -> Iterator[Any]:
                    """Build the retry's chat stream, overwriting the first turn.

                    Returns:
                        Iterator[Any]: The sync chat-chunk generator.
                    """
                    return _make_chat_stream(
                        retry_query, replace_turn_idx=cast(int, turn_idx), fallback_trail=first_trail
                    )

                retry_payload: dict[str, Any] | None = None
                retry_answer = ""
                retry_ok = True
                try:
                    async for chunk in _aiter_sync_gen(_make_retry_stream, request):
                        if isinstance(chunk, str):
                            retry_answer += chunk
                            yield f"data: {json.dumps({'token': chunk})}\n\n"
                        elif isinstance(chunk, dict):
                            retry_payload = chunk
                except Exception as exc:
                    # Never turn a delivered answer into an error frame: the
                    # first attempt's envelope still describes what was
                    # persisted, so fall back to reporting that.
                    logger.opt(exception=exc).warning("Corrective retry failed; keeping the first answer")
                    retry_ok = False

                if retry_ok and retry_payload is None:
                    if await request.is_disconnected():
                        # No final payload and no client: it went away during the retry, as above.
                        audit.settle_quietly(op, criteria={"incomplete": True})
                        return
                    logger.warning("Corrective retry ended without an answer; keeping the first answer")
                    retry_ok = False

                if retry_ok and retry_payload is not None:
                    payload_out = dict(retry_payload)
                    payload_out.pop("turn_idx", None)
                    retry_final = str(payload_out.get("response") or payload_out.get("answer") or "") or retry_answer
                    retry_sources = payload_out.get("sources")
                    if not isinstance(retry_sources, list):
                        retry_sources = cast(list[dict[str, Any]], [])
                    # Validated against the user's original question, never the
                    # reformulation: the reformulation is a retrieval tactic,
                    # and grading the answer against it would let a drifting
                    # rewrite mark its own homework.
                    validation = _validation_payload(
                        question=payload.question,
                        answer=retry_final,
                        sources=retry_sources,
                        summary_diagnostics=(
                            payload_out.get("summary_diagnostics")
                            if isinstance(payload_out.get("summary_diagnostics"), dict)
                            else None
                        ),
                        retrieval_query=str(payload_out.get("retrieval_query") or retry_query),
                    )
                    payload_out.update(validation)
                    payload_out["retried"] = True
                    payload_out["retry_query"] = retry_query
                    final_answer, final_sources = retry_final, retry_sources

            stream_session_id = payload_out.get("session_id")
            if (
                isinstance(turn_idx, int)
                and isinstance(stream_session_id, str)
                and stream_session_id
                and rag.sessions is not None
            ):
                try:
                    rag.sessions.update_turn_validation(
                        session_id=stream_session_id,
                        turn_idx=turn_idx,
                        validation_checked=cast("bool | None", validation.get("validation_checked")),
                        validation_mismatch=cast("bool | None", validation.get("validation_mismatch")),
                        validation_reason=cast("str | None", validation.get("validation_reason")),
                        retried=cast("bool | None", payload_out.get("retried")),
                        retry_query=cast("str | None", payload_out.get("retry_query")),
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to persist validation for session={} idx={}: {}",
                        stream_session_id,
                        turn_idx,
                        exc,
                    )
            # The SPA reads the target off this frame; a turn that never
            # reached the retrieval layer (an empty collection, say) still
            # answered under the requested target.
            payload_out.setdefault("retrieval_target", payload.retrieval_target)
            payload_out["analyses"] = _served_analyses(payload_out, payload.collection)
            # Before the frame that carries the sources: a write that
            # fails lands in the generic handler below instead.
            _record_chat_turn(
                op,
                answer=final_answer,
                sources=final_sources,
                session_id=cast("str | None", payload_out.get("session_id") or payload.session_id),
            )
            yield f"data: {json.dumps(payload_out)}\n\n"
        except EmbeddingEndpointError:
            # Retrieval could not embed the query, so no generation was ever
            # attempted. Reported apart from `generation_failed`, which reads
            # as "the chat model failed" and points at the wrong service; the
            # exception's own message names the endpoint and the env var, and
            # stays in the logs where an internal address belongs.
            logger.exception("Dense embedding endpoint unusable during SSE generation")
            audit.settle_quietly(op)
            yield f"data: {json.dumps({'error': 'Internal server error', 'code': 'embedding_unavailable'})}\n\n"
        except NoSlot as exc:
            # A started agent turn found no slot for its answer; as for any failure, the action is "try again".
            logger.warning(
                "A chat turn found no model slot after it began ({}); reported as generation_failed", type(exc).__name__
            )
            audit.settle_quietly(op)
            yield f"data: {json.dumps({'error': 'Internal server error', 'code': 'generation_failed'})}\n\n"
        except ValueError as exc:
            msg = str(exc)
            audit.settle_quietly(op)
            if "context window" in msg.lower() or "context size" in msg.lower():
                logger.warning("Context window overflow during SSE generation ({}): {}", type(exc).__name__, msg)
                yield f"data: {json.dumps({'error': 'Internal server error', 'code': 'context_overflow'})}\n\n"
            else:
                logger.exception("Stream error during SSE generation ({})", type(exc).__name__)
                yield f"data: {json.dumps({'error': 'Internal server error', 'code': 'generation_failed'})}\n\n"
        except Exception as exc:
            logger.exception("Stream error during SSE generation ({})", type(exc).__name__)
            audit.settle_quietly(op)
            yield f"data: {json.dumps({'error': 'Internal server error', 'code': 'generation_failed'})}\n\n"

    async def event_generator() -> AsyncIterator[str]:
        """Bind the request's physical collection, purpose and disclosure ledger, then stream the body.

        The scopes are opened here rather than in the handler so they stay
        active while Starlette consumes the generator and copies into the anyio
        worker threads spawned for retrieval/generation, and so they also close
        when the stream is cancelled. Warming the index also happens inside the
        scope so the correct collection is materialized.

        Yields:
            str: SSE event lines from the scoped stream body.
        """
        try:
            with rag.collection_scope(physical), rag.reasoning_scope(payload.reasoning):
                with audit.forwarding_of(op.context), audit.disclosing(op):
                    if getattr(rag, "index", None) is None:
                        await to_thread.run_sync(rag.create_index)
                    async for chunk in _stream_body():
                        yield chunk
        finally:
            # A stream cancelled mid-answer (the client went away) never
            # reaches either outcome above.
            audit.settle_quietly(op, criteria={"incomplete": True})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/collections/ner", tags=["Query"], deprecated=True)
def get_collection_ner(
    refresh: bool = False,
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "ner.sources_all")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, list[dict[str, Any]]]:
    """Get all NER data (entities and relations) for the caller's collection.

    Deprecated: scrolls the entire collection in one response and is the
    pre-pagination path. Prefer ``GET /collections/ner/sources`` (paginated,
    optionally server-filtered by entity) and ``GET /collections/ner/stats``
    for the entity dropdown. Retained to keep external consumers working
    until they migrate.

    Args:
        refresh (bool): If ``True``, bypass in-memory cache and re-fetch from storage.
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, list[dict]]: A dictionary containing the list of NER sources.

    Raises:
        HTTPException: 400/404 from collection resolution; 500 on error.
    """
    try:
        with _scoped_collection(collection, principal):
            sources = rag.get_collection_ner(refresh=refresh)
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error fetching collection NER")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(target=chunk_target(sources), criteria={"refresh": refresh})
    return {"sources": sources}


class FindingsView(BaseModel):
    """The search, order and report hiding a findings table asks for.

    Shared by the two findings lists, their facets and their CSV exports, so
    the rows on screen, the counts beside them and the exported file answer
    the same question.
    """

    q: str | None = None
    document: str | None = None
    sort: FindingsSort | None = None
    report_id: int | None = None
    hide_in_report: bool = False

    def narrows(self) -> bool:
        """Return whether anything was asked for.

        Returns:
            bool: ``False`` for a request that carries none of the parameters.
        """
        return bool(self.q or self.document or self.sort or self.report_id is not None or self.hide_in_report)

    def criteria(self) -> dict[str, Any]:
        """Return the view as audit criteria.

        Returns:
            dict[str, Any]: Every parameter by name.
        """
        return self.model_dump()

    def resolve(
        self, *, key_prefix: str, collection: str | None, principal: Principal, category: str | None = None
    ) -> FindingsFilter:
        """Turn the view into a filter over finding rows.

        Args:
            key_prefix (str): What these findings' report dedupe keys start with.
            collection (str | None): Caller's logical collection, which the report must belong to.
            principal (Principal): The resolved request principal.
            category (str | None): Hate-speech category.

        Returns:
            FindingsFilter: The filter.

        Raises:
            HTTPException: 404 when ``report_id`` names no report of the caller's in this collection.
        """
        keys: frozenset[str] | None = frozenset()
        if self.report_id is not None:
            keys = (
                rag.ensure_report_manager().get_dedupe_keys(
                    self.report_id, principal.effective_owner, collection=collection
                )
                if collection
                else None
            )
        if keys is None:
            raise HTTPException(status_code=404, detail="Report not found.")
        return FindingsFilter(
            q=self.q,
            document=self.document,
            category=category,
            sort=self.sort,
            report_keys=keys,
            key_prefix=key_prefix,
            hide_in_report=self.hide_in_report,
        )


def findings_view(
    q: str | None = Query(default=None, max_length=500),
    document: str | None = None,
    sort: FindingsSort | None = None,
    report_id: int | None = None,
    hide_in_report: bool = False,
) -> FindingsView:
    """Read a :class:`FindingsView` from the query string.

    Args:
        q (str | None): Text a finding must contain: its passage, an image's
            words, description or tags, the file name, the author, the reason.
        document (str | None): Show one document, by a facet's ``key``.
        sort (FindingsSort | None): ``source`` (document, then position),
            ``time_asc``, ``time_desc`` (undated rows last) or ``category``.
        report_id (int | None): The report ``in_report`` and ``hide_in_report`` refer to.
        hide_in_report (bool): Leave out findings that report already holds.

    Returns:
        FindingsView: The parameters.
    """
    return FindingsView(q=q, document=document, sort=sort, report_id=report_id, hide_in_report=hide_in_report)


@app.get("/collections/hate-speech", tags=["Query"])
def get_collection_hate_speech(
    cursor: str | None = None,
    limit: int = Query(default=0, ge=0, le=500),
    category: str | None = None,
    min_confidence: str | None = None,
    view: FindingsView = Depends(findings_view),  # noqa: B008 — FastAPI dependency marker
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "hate_speech.list")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Return flagged hate-speech chunks for the caller's collection.

    The endpoint operates in two modes:

    * **Legacy (default)**: ``cursor`` omitted and ``limit=0`` — returns the
      full list under ``{"results": [...]}``, matching the original shape.
    * **Paginated**: any other parameter supplied — returns ``{"items": [...],
      "next_cursor": ..., "total": ...}`` and uses the in-memory hate-speech
      cache for slicing. ``total`` counts every finding the filter matches.

    Args:
        cursor (str | None): Opaque cursor token from a previous paginated call.
        limit (int): Page size (1-500). ``0`` selects legacy mode.
        category (str | None): Optional case-insensitive category filter.
        min_confidence (str | None): Optional confidence floor (``low`` <
            ``medium`` < ``high``).
        view (FindingsView): Search, document, order and report hiding.
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, Any]: Either the legacy ``{"results": ...}`` payload or a
        paginated ``{"items": ..., "next_cursor": ..., "total": ...}`` envelope.
    """
    paginated = cursor is not None or limit > 0 or category is not None or min_confidence is not None or view.narrows()
    op.criteria.update(
        {
            "category": category,
            "min_confidence": min_confidence,
            **view.criteria(),
            "limit": limit,
            "page": cursor is not None,
        }
    )
    try:
        with _scoped_collection(collection, principal):
            if not paginated:
                results = rag.get_collection_hate_speech()
                op.record(target=chunk_target(results))
                return {"results": results}
            items, next_cursor, total = rag.iter_hate_speech(
                cursor=cursor,
                limit=limit or 50,
                category=category,
                min_confidence=min_confidence,
                view=view.resolve(key_prefix=HATE_FINDING_PREFIX, collection=collection, principal=principal),
            )
            op.record(target=chunk_target(items))
            return {"items": items, "next_cursor": next_cursor, "total": total}
    except HTTPException:
        raise
    except InvalidCursorError as e:
        raise HTTPException(status_code=400, detail="Invalid request.") from e
    except Exception as e:
        logger.opt(exception=e).error("Error fetching collection hate-speech results")
        raise HTTPException(status_code=500, detail="Request failed.") from e


@app.get("/collections/hate-speech/facets", response_model=FindingsFacetsOut, tags=["Query"])
def get_collection_hate_speech_facets(
    category: str | None = None,
    view: FindingsView = Depends(findings_view),  # noqa: B008 — FastAPI dependency marker
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "hate_speech.facets")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Count the caller's hate-speech findings by category and by document.

    Args:
        category (str | None): Optional case-insensitive category filter.
        view (FindingsView): Search, document and report hiding; the order is ignored.
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, Any]: The counts. Each breakdown ignores its own condition
        and keeps the others.

    Raises:
        HTTPException: 400/404 from collection or report resolution; 500 on error.
    """
    try:
        with _scoped_collection(collection, principal):
            facets = rag.facet_hate_speech(
                view=view.resolve(
                    key_prefix=HATE_FINDING_PREFIX, collection=collection, principal=principal, category=category
                )
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error counting collection hate-speech results")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(target=document_target(facets["documents"]), criteria={"category": category, **view.criteria()})
    return facets


@app.get("/collections/ner/sources", tags=["Query"])
def get_collection_ner_sources(
    cursor: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    entity_key: str | None = None,
    entity_text: str | None = None,
    entity_type: str | None = None,
    entity_merge_mode: Literal["orthographic", "exact", "resolved"] = Query(default="orthographic"),
    view: FindingsView = Depends(findings_view),  # noqa: B008 — FastAPI dependency marker
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "ner.sources")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Return one page of NER-bearing source rows for the caller's collection.

    Always paginated — there is no full-list mode. When an entity filter is
    supplied the matcher mirrors the SPA's ``sourceContainsEntity`` (same
    exact-text and compact-lookup rules) so results align with the UI's
    client-side filter prior to pagination. ``entity_merge_mode="resolved"``
    expands the filter to the canonical entity's sibling aliases so the
    drill-down reflects the merged mention count.

    Args:
        cursor (str | None): Opaque cursor token from a previous call.
        limit (int): Records per page (1-500).
        entity_key (str | None): ``"<text>::<type>"`` shorthand (matches the
            SPA's ``Analysis.tsx`` ``keyOf``).
        entity_text (str | None): Explicit entity surface form.
        entity_type (str | None): Explicit entity type/label.
        entity_merge_mode (Literal): Clustering mode; ``"resolved"`` includes
            sibling aliases of the canonical entity.
        view (FindingsView): Search, document, order and report hiding.
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the entity filter is
            its search criteria.

    Returns:
        dict[str, Any]: ``{"items": [...], "next_cursor": ..., "total": ...}``;
        ``total`` counts every row the filter matches.
    """
    try:
        with _scoped_collection(collection, principal):
            items, next_cursor, total = rag.iter_collection_ner_sources(
                cursor=cursor,
                limit=limit,
                entity_key=entity_key,
                entity_text=entity_text,
                entity_type=entity_type,
                entity_merge_mode=entity_merge_mode,
                view=view.resolve(key_prefix=ENTITY_FINDING_PREFIX, collection=collection, principal=principal),
            )
            op.record(
                target=chunk_target(items),
                criteria={
                    "entity_key": entity_key,
                    "entity_text": entity_text,
                    "entity_type": entity_type,
                    "entity_merge_mode": entity_merge_mode,
                    **view.criteria(),
                    "limit": limit,
                    "page": cursor is not None,
                },
            )
            return {"items": items, "next_cursor": next_cursor, "total": total}
    except HTTPException:
        raise
    except InvalidCursorError as e:
        raise HTTPException(status_code=400, detail="Invalid request.") from e
    except Exception as e:
        logger.opt(exception=e).error("Error fetching collection NER sources")
        raise HTTPException(status_code=500, detail="Request failed.") from e


@app.get("/collections/ner/sources/facets", response_model=FindingsFacetsOut, tags=["Query"])
def get_collection_ner_source_facets(
    entity_key: str | None = None,
    entity_text: str | None = None,
    entity_type: str | None = None,
    entity_merge_mode: Literal["orthographic", "exact", "resolved"] = Query(default="orthographic"),
    view: FindingsView = Depends(findings_view),  # noqa: B008 — FastAPI dependency marker
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "ner.source_facets")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Count an entity's findings in the caller's collection by document.

    Args:
        entity_key (str | None): ``"<text>::<type>"`` shorthand.
        entity_text (str | None): Explicit entity surface form.
        entity_type (str | None): Explicit entity type/label.
        entity_merge_mode (Literal): Clustering mode, as for ``/collections/ner/sources``.
        view (FindingsView): Search, document and report hiding; the order is ignored.
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, Any]: The counts; ``categories`` is empty.

    Raises:
        HTTPException: 400/404 from collection or report resolution; 500 on error.
    """
    try:
        with _scoped_collection(collection, principal):
            facets = rag.facet_collection_ner_sources(
                entity_key=entity_key,
                entity_text=entity_text,
                entity_type=entity_type,
                entity_merge_mode=entity_merge_mode,
                view=view.resolve(key_prefix=ENTITY_FINDING_PREFIX, collection=collection, principal=principal),
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error counting collection NER sources")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(
        target=document_target(facets["documents"]),
        criteria={
            "entity_key": entity_key,
            "entity_text": entity_text,
            "entity_type": entity_type,
            "entity_merge_mode": entity_merge_mode,
            **view.criteria(),
        },
    )
    return facets


@app.post("/collections/ner/warm", tags=["Query"])
async def warm_collection_ner(
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Pre-warm the NER aggregate cache for the caller's collection.

    Runs :meth:`docint.core.rag.RAG._get_collection_ner_aggregate` on a
    worker thread so the first ``/collections/ner/stats`` call after a
    collection switch doesn't pay the full Qdrant scroll cost on a user
    interaction. Safe to call concurrently — the underlying cache uses
    a per-collection key and tolerates repeat-loads. The collection scope is
    open across the ``to_thread`` hop, so the worker warms the correct cache.

    Args:
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.

    Returns:
        dict[str, Any]: ``{"ok": True}`` once warming completes.
    """
    try:
        with _scoped_collection(collection, principal):
            await to_thread.run_sync(rag._get_collection_ner_aggregate)  # pyrefly: ignore[bad-argument-type]  # anyio run_sync over-strict on bound method with keyword-only args
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error warming collection NER aggregate")
        raise HTTPException(status_code=500, detail="Request failed.") from e


@app.get("/collections/ner/stats", response_model=NERStatsOut, tags=["Query"])
def get_collection_ner_stats(
    top_k: int = 15,
    min_mentions: int = 2,
    entity_type: str | None = None,
    include_relations: bool = True,
    entity_merge_mode: Literal["orthographic", "exact", "resolved"] = Query(default="orthographic"),
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "ner.stats")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Get collection-wide NER statistics for the caller's collection.

    Args:
        top_k (int): Maximum number of top entities/relations to include.
        min_mentions (int): Minimum mention count for ranked outputs.
        entity_type (str | None): Optional case-insensitive entity type filter.
        include_relations (bool): Whether relation aggregates are included.
        entity_merge_mode (Literal["orthographic", "exact", "resolved"]): Entity clustering mode used for
            derived views ("resolved" groups by durable canonical entity id).
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the ranked entities
            are its target.

    Returns:
        dict[str, Any]: A dashboard-friendly NER stats payload.

    Raises:
        HTTPException: 400/404 from collection resolution; 500 on error.
    """
    try:
        with _scoped_collection(collection, principal):
            stats = rag.get_collection_ner_stats(
                top_k=top_k,
                min_mentions=min_mentions,
                entity_type=entity_type,
                include_relations=include_relations,
                entity_merge_mode=entity_merge_mode,
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error fetching collection NER stats")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(
        target=entity_target(list(stats.get("top_entities") or [])),
        criteria={
            "top_k": top_k,
            "min_mentions": min_mentions,
            "entity_type": entity_type,
            "include_relations": include_relations,
            "entity_merge_mode": entity_merge_mode,
        },
    )
    return stats


@app.get("/collections/ner/search", response_model=NERSearchOut, response_model_exclude_unset=True, tags=["Query"])
def search_collection_ner_entities(
    q: str = "",
    entity_type: str | None = None,
    limit: int = 100,
    sort: EntitySort | None = None,
    cursor: str | None = None,
    entity_key: str | None = None,
    entity_merge_mode: Literal["orthographic", "exact", "resolved"] = Query(default="orthographic"),
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "ner.search")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Search entities across the caller's collection.

    Three modes:

    * **Search (default)**: the best matches of ``q``, up to ``limit``.
    * **List** (``sort`` or ``cursor`` supplied): one page of every entity
      ``q`` narrows to, with ``next_cursor``, ``total`` and ``types``.
    * **Lookup** (``entity_key`` supplied): the one entity that key names under
      any of its surfaces, or an empty ``results``.

    Args:
        q (str): Substring query applied to entity text.
        entity_type (str | None): Optional case-insensitive type filter.
        limit (int): Maximum number of rows to return, or the page size in list mode.
        sort (EntitySort | None): List order: ``mentions``, ``name`` or ``documents``.
        cursor (str | None): Opaque cursor token from a previous list call.
        entity_key (str | None): ``"<text>::<type>"`` of the entity to look up.
        entity_merge_mode (Literal["orthographic", "exact", "resolved"]): Entity clustering mode used for
            derived views ("resolved" groups by durable canonical entity id).
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; ``q`` is its search criterion.

    Returns:
        dict[str, Any]: The matched entities under ``results``, and the list fields.

    Raises:
        HTTPException: 400/404 from collection resolution; 500 on error.
    """
    try:
        with _scoped_collection(collection, principal):
            if entity_key is not None:
                entity = rag.find_collection_ner_entity(entity_key, entity_merge_mode=entity_merge_mode)
                payload: dict[str, Any] = {"results": [entity] if entity else []}
            elif sort is not None or cursor is not None:
                payload = rag.list_collection_ner_entities(
                    q=q,
                    entity_type=entity_type,
                    sort=sort or "mentions",
                    cursor=cursor,
                    limit=limit,
                    entity_merge_mode=entity_merge_mode,
                )
            else:
                payload = {
                    "results": rag.search_collection_ner_entities(
                        q=q,
                        entity_type=entity_type,
                        limit=limit,
                        entity_merge_mode=entity_merge_mode,
                    )
                }
    except HTTPException:
        raise
    except InvalidCursorError as e:
        raise HTTPException(status_code=400, detail="Invalid request.") from e
    except Exception as e:
        logger.opt(exception=e).error("Error searching collection entities")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(
        target=entity_target(payload["results"]),
        criteria={
            "q": q,
            "entity_type": entity_type,
            "entity_key": entity_key,
            "limit": limit,
            "sort": sort,
            "page": cursor is not None,
            "entity_merge_mode": entity_merge_mode,
        },
    )
    return payload


@app.get("/collections/ner/graph", response_model=NERGraphOut, tags=["Query"])
def get_collection_ner_graph(
    top_k_nodes: int | None = Query(default=None, ge=1),
    min_edge_weight: int = Query(default=1, ge=1),
    entity_merge_mode: Literal["orthographic", "exact", "resolved"] = Query(default="orthographic"),
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "ner.graph")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Return a derived entity graph for the caller's collection.

    Wraps :meth:`docint.core.rag.RAG.get_collection_ner_graph` so the SPA can
    render an interactive, zoomable entity graph. Nodes are the top ``top_k_nodes``
    entities by mention count; edges combine extracted relations with
    co-occurrence links. Node ids are cluster keys — clients map a node back to
    an entity for drill-down via its ``text``/``type`` fields.

    Args:
        top_k_nodes (int | None): Maximum number of highest-mention entity
            nodes. Defaults to ``NER_GRAPH_TOP_K`` (80) when omitted and is
            clamped to ``[1, NER_GRAPH_MAX_TOP_K]`` (default ceiling 500).
        min_edge_weight (int): Minimum edge weight to include.
        entity_merge_mode (Literal["orthographic", "exact", "resolved"]): Entity
            clustering mode used for derived views ("resolved" groups by durable
            canonical entity id).
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the graph's nodes are its target.

    Returns:
        dict[str, Any]: Graph payload containing ``nodes``, ``edges`` and ``meta``.

    Raises:
        HTTPException: 400/404 from collection resolution; 500 on error.
    """
    cfg = load_frontend_env()
    requested = cfg.graph_top_k if top_k_nodes is None else top_k_nodes
    effective_top_k = min(max(1, requested), cfg.graph_max_top_k)
    try:
        with _scoped_collection(collection, principal):
            graph = rag.get_collection_ner_graph(
                top_k_nodes=effective_top_k,
                min_edge_weight=min_edge_weight,
                entity_merge_mode=entity_merge_mode,
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error building collection NER graph")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(
        target=graph_target(list(graph.get("nodes") or [])),
        criteria={
            "top_k_nodes": effective_top_k,
            "min_edge_weight": min_edge_weight,
            "entity_merge_mode": entity_merge_mode,
        },
    )
    return graph


def _run_resolution(op: Operation) -> Any:
    """Resolve the bound collection's entities as one audited ``combine``.

    The surfaces' embeddings and the tie-break prompts are the operation's
    transfers, written beneath it.

    Args:
        op (Operation): The open ``combine`` operation.

    Returns:
        Any: The resolution summary.
    """
    with audit.metered(op) as meter:
        summary = rag.resolve_entities()
    op.record(
        target=Target(kind="entity", count=summary.entities_touched),
        criteria={
            "processed": summary.processed,
            "minted": summary.minted,
            "attached": summary.attached,
            "skipped": summary.skipped,
        },
    )
    op.transfers(meter)
    return summary


@app.post("/collections/entities/resolve", tags=["Query"])
def resolve_collection_entities(
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("combine", "entities.resolve", also=("ai_call",))),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, int]:
    """Resolve the caller's collection's entities into durable canonicals.

    Runs the batch resolution pipeline (name embeddings + conservative LLM
    tie-break) that merges semantically-equivalent named entities into the
    hidden ``{collection}_entities`` store, so the ``entity_merge_mode=
    "resolved"`` views group them. Idempotent — already-resolved surfaces are
    skipped.

    Args:
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``combine`` operation.

    Returns:
        dict[str, int]: Resolution summary counts (``processed``, ``minted``,
        ``attached``, ``skipped``, ``entities_touched``).

    Raises:
        HTTPException: 400/404 from collection resolution; 500 on error.
    """
    try:
        with _scoped_collection(collection, principal):
            summary = _run_resolution(op)
            return {
                "processed": summary.processed,
                "minted": summary.minted,
                "attached": summary.attached,
                "skipped": summary.skipped,
                "entities_touched": summary.entities_touched,
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error resolving collection entities")
        raise HTTPException(status_code=500, detail="Request failed.") from e


@app.get("/collections/documents", tags=["Query"])
def get_collection_documents(
    cursor: str | None = None,
    limit: int = Query(default=0, ge=0, le=500),
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "documents.list")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Return documents in the caller's collection.

    The endpoint operates in two modes for backward compatibility:

    * **Legacy (default)**: ``cursor`` omitted and ``limit=0`` — returns the
      full list under ``{"documents": [...]}``, matching the original shape.
    * **Paginated**: any of ``cursor`` / ``limit`` supplied — returns
      ``{"items": [...], "next_cursor": ...}`` and uses the in-memory
      document cache for slicing.

    Args:
        cursor (str | None): Opaque cursor token from a previous paginated call.
        limit (int): Page size (1-500). ``0`` selects legacy mode.
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, Any]: Either the legacy ``{"documents": ...}`` payload or a
        paginated ``{"items": ..., "next_cursor": ...}`` envelope.
    """
    paginated = cursor is not None or limit > 0
    op.criteria.update({"limit": limit, "page": cursor is not None})
    try:
        with _scoped_collection(collection, principal):
            if not paginated:
                documents = rag.list_documents()
                op.record(target=document_target(documents))
                return {"documents": documents}
            items, next_cursor = rag.iter_documents(cursor=cursor, limit=limit or 50)
            op.record(target=document_target(items))
            return {"items": items, "next_cursor": next_cursor}
    except HTTPException:
        raise
    except InvalidCursorError as e:
        raise HTTPException(status_code=400, detail="Invalid request.") from e
    except Exception as e:
        logger.opt(exception=e).error("Error fetching collection documents")
        raise HTTPException(status_code=500, detail="Request failed.") from e


@app.get("/collections/documents/count", tags=["Query"])
def get_collection_documents_count(
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, int]:
    """Return the number of unique documents in the caller's collection.

    Backed by the same per-collection cache as ``/collections/documents``
    pagination, so the first call after a collection switch pays the
    Qdrant scroll once and the dashboard KPI then reads from cache.

    Args:
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
    """
    try:
        with _scoped_collection(collection, principal):
            return {"count": rag.get_document_count()}
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error fetching collection document count")
        raise HTTPException(status_code=500, detail="Request failed.") from e


@app.get("/collections/documents/summary", response_model=DocumentsSummaryOut, tags=["Query"])
def get_collection_documents_summary(
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Return collection-wide document aggregates for the Inspector's KPI strip.

    Unlike the paginated ``/collections/documents`` list, this reports the
    document/node totals and the file-type / entity-type breakdown over the
    *entire* collection, so the Inspector's summary cards stay accurate no matter
    how many pages the user has scrolled in (the paginated rows previously
    undercounted file types on large collections). Backed by the same
    per-collection cache as the count/list endpoints.

    Args:
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request, falling back to the process default when omitted.
        principal (Principal): The resolved request principal.
    """
    try:
        with _scoped_collection(collection, principal):
            return rag.get_document_summary()
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error fetching collection document summary")
        raise HTTPException(status_code=500, detail="Request failed.") from e


def _csv_attachment_headers(stem: str) -> dict[str, str]:
    """Build streaming CSV response headers, including RFC 6266 filename."""
    from urllib.parse import quote

    safe_stem = stem.replace('"', "_")
    ascii_only = "".join(ch if ord(ch) < 128 else "_" for ch in safe_stem)
    filename = f"{ascii_only}.csv"
    star = quote(f"{safe_stem}.csv", safe="")
    return {
        "Content-Disposition": f"attachment; filename=\"{filename}\"; filename*=UTF-8''{star}",
        "X-Accel-Buffering": "no",
        "Cache-Control": "no-store",
    }


def _download_headers(stem: str, ext: str, *, inline: bool = False) -> dict[str, str]:
    """Build Content-Disposition headers (RFC 6266) for a report download.

    Args:
        stem (str): Filename stem (without extension). Non-ASCII is preserved in
            the ``filename*`` form and transliterated to ``_`` in the ASCII
            ``filename`` fallback.
        ext (str): File extension without the leading dot.
        inline (bool): Serve inline (e.g. the HTML view) instead of as an
            attachment download.

    Returns:
        dict[str, str]: Response headers.
    """
    from urllib.parse import quote

    safe_stem = (stem or "report").replace('"', "_")
    ascii_only = "".join(ch if ord(ch) < 128 else "_" for ch in safe_stem)
    disposition = "inline" if inline else "attachment"
    star = quote(f"{safe_stem}.{ext}", safe="")
    return {
        "Content-Disposition": f"{disposition}; filename=\"{ascii_only}.{ext}\"; filename*=UTF-8''{star}",
        "Cache-Control": "no-store",
    }


def _report_stem(report: dict[str, Any]) -> str:
    """Build a download filename stem from a report dict."""
    return f"report-{report.get('id')}-{report.get('title') or 'report'}"


def _get_owned_report(report_id: int, principal: str, collection: str) -> dict[str, Any]:
    """Fetch a report owned by ``principal`` in the request's collection, or raise 404.

    The route gate checked the collection in its own transaction; checking it
    again on the row read here keeps a report whose id passed to another of the
    caller's collections in between from being served.

    Args:
        report_id (int): The report id.
        principal (str): The resolved request principal name.
        collection (str): The caller's active collection.

    Returns:
        dict[str, Any]: The report, including its ordered items.

    Raises:
        HTTPException: 404 when the report is missing, owned by another
            principal, or in another collection.
    """
    report = rag.ensure_report_manager().get_report(report_id, principal, collection=collection)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return report


def _require_report_in_collection(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
) -> None:
    """Refuse a report that does not belong to the caller's active collection.

    A report holds one collection's evidence, so it is reachable only while that
    collection is the active one. From any other, every report route answers 404,
    exactly as for another owner's report, so nothing can be read from it,
    edited in it, or added to it. Attached as a route dependency: it runs before
    the request body is validated, and it records no activity.

    Args:
        report_id (int): The report id from the path.
        collection (str): The caller's active logical collection.
        principal (Principal): The resolved request principal.

    Raises:
        HTTPException: 404 when the report is missing, owned by another
            principal, or belongs to another collection.
    """
    meta = rag.ensure_report_manager().get_report_meta(report_id, principal.effective_owner)
    if meta is None or meta["collection_name"] != collection:
        raise HTTPException(status_code=404, detail="Report not found.")


# Every /reports/{report_id}* route carries this; tests/test_api_reports.py
# enumerates the app's routes, so one added without it fails there.
_REPORT_IN_COLLECTION = [Depends(_require_report_in_collection)]


def _thumbnail_from_point(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Shape a companion point's stored thumbnail into the snapshot's frozen form.

    ``width``/``height`` describe the **source** image, not the thumbnail — they
    are the point's own dimensions, kept as provenance. Nothing sizes a figure
    from them (the renderers and the SPA cap by CSS, and the enlarged view uses
    the image's natural size), and doing so would render a 768px thumbnail at
    the original's dimensions.

    Args:
        payload (dict[str, Any]): The ``_images`` point payload.

    Returns:
        dict[str, Any] | None: The ``thumbnail`` object to freeze, or ``None``
        when the point predates thumbnails.
    """
    b64 = payload.get("thumbnail_b64")
    if not b64 or not isinstance(b64, str):
        return None
    mime = str(payload.get("thumbnail_mime") or "image/jpeg")
    source_type = str(payload.get("source_type") or "")
    return {
        "data_uri": f"data:{mime};base64,{b64}",
        "width": payload.get("width"),
        "height": payload.get("height"),
        "kind": "video_keyframe" if "keyframe" in source_type else "image",
    }


def _enrich_snapshot_thumbnails(
    snapshot: dict[str, Any],
    artifact_type: str,
    report: dict[str, Any],
    principal: Principal,
) -> dict[str, Any]:
    """Freeze visual evidence into a report snapshot at add-time.

    Sources and findings that carry image identity (``image_id`` from the
    ``_images`` companion) gain a ``thumbnail`` object holding a data URI, so
    the stored snapshot stays self-contained: the SPA and every export render
    it with no Qdrant access, and the report survives re-ingestion or
    collection deletion like the rest of the frozen snapshot.

    The companion is the report's own collection's, resolved through the
    caller's ownership mapping. That is also where the artifact was retrieved:
    a report takes evidence only while its collection is the active one
    (:func:`_require_report_in_collection`), so the two cannot differ. A
    snapshot's ``image_collection`` is treated as a cross-check, never as an
    address, so a crafted snapshot cannot make the server read an arbitrary
    collection.

    Fail-soft by contract: any failure (companion missing, Qdrant down, point
    without a thumbnail) returns the snapshot untouched — a text-only item,
    never a refused add.

    Args:
        snapshot (dict[str, Any]): The caller-supplied snapshot (mutated copy semantics: edited in place).
        artifact_type (str): The report item's artifact type.
        report (dict[str, Any]): The owned report the item is being added to.
        principal (Principal): The resolved request principal.

    Returns:
        dict[str, Any]: The snapshot, enriched where possible.
    """
    _enrich_snapshots_thumbnails([(snapshot, artifact_type)], report, principal)
    return snapshot


def _image_containers(snapshot: dict[str, Any], artifact_type: str) -> list[dict[str, Any]]:
    """Return the dicts within one snapshot that carry image identity.

    A chat answer holds its images on its sources; a finding holds one on the
    snapshot itself; a summary carries none by design.

    Args:
        snapshot (dict[str, Any]): The caller-supplied snapshot.
        artifact_type (str): The report item's artifact type.

    Returns:
        list[dict[str, Any]]: Dicts to stamp a ``thumbnail`` onto.
    """
    if artifact_type == "chat_answer":
        return [s for s in (snapshot.get("sources") or []) if isinstance(s, dict) and s.get("image_id")]
    if artifact_type in ("entity_finding", "hate_speech_finding") and snapshot.get("image_id"):
        return [snapshot]
    return []


def _enrich_snapshots_thumbnails(
    pairs: list[tuple[dict[str, Any], str]],
    report: dict[str, Any],
    principal: Principal,
) -> None:
    """Freeze visual evidence into many snapshots with one companion scroll.

    The batch form of :func:`_enrich_snapshot_thumbnails` and the only place
    the companion is actually read: every image-bearing container across all
    ``pairs`` is collected first, so a batch add of hundreds of findings costs
    one Qdrant scroll rather than one per item. Snapshots are edited in place.

    Fail-soft by contract, batch-wide: any failure leaves every snapshot
    untouched — text-only items, never a refused add.

    Args:
        pairs (list[tuple[dict[str, Any], str]]): ``(snapshot, artifact_type)``
            for each item being added.
        report (dict[str, Any]): The owned report the items are being added to.
        principal (Principal): The resolved request principal.
    """
    try:
        containers: list[dict[str, Any]] = []
        for snapshot, artifact_type in pairs:
            containers.extend(_image_containers(snapshot, artifact_type))
        if not containers:
            return

        try:
            physical = _require_owned_collection(str(report.get("collection_name") or ""), principal)
        except HTTPException:
            return
        companion = rag._image_collection_name(physical)

        containers = [c for c in containers if not c.get("image_collection") or c.get("image_collection") == companion]
        image_ids = sorted({str(c["image_id"]) for c in containers})
        client = getattr(rag, "qdrant_client", None)
        if not image_ids or client is None:
            return

        points, _ = client.scroll(
            collection_name=companion,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="image_id", match=models.MatchAny(any=image_ids))]
            ),
            limit=len(image_ids),
            with_payload=["image_id", "thumbnail_b64", "thumbnail_mime", "width", "height", "source_type"],
            with_vectors=False,
        )
        thumbnails: dict[str, dict[str, Any]] = {}
        for point in points:
            payload = getattr(point, "payload", None) or {}
            thumb = _thumbnail_from_point(payload)
            if thumb is not None:
                thumbnails[str(payload.get("image_id"))] = thumb
        for container in containers:
            thumb = thumbnails.get(str(container.get("image_id")))
            if thumb is not None:
                container["thumbnail"] = thumb
    except Exception as exc:
        logger.warning("Snapshot thumbnail enrichment skipped: {}", exc)


def _capture_collection_overview(report_id: int, collection: str, principal: Principal) -> dict[str, Any] | None:
    """Build and persist a report's frozen document-overview snapshot.

    Reads the full document list under the caller's scoped collection and stores
    the aggregated manifest on the report. Raises on failure — callers decide
    whether to swallow it (create: fail-soft) or surface it (refresh: 502).

    Args:
        report_id (int): The report id.
        collection (str): The report's logical collection.
        principal (Principal): The resolved request principal (owner).

    Returns:
        dict | None: The updated report, or ``None`` when the report is not owned.
    """
    from datetime import UTC, datetime

    from docint.core.collection_overview import build_collection_overview

    with _scoped_collection(collection, principal):
        documents = rag.list_documents()
    overview = build_collection_overview(documents, collection, datetime.now(UTC))
    return rag.ensure_report_manager().set_collection_overview_snapshot(
        report_id, principal.effective_owner, overview, collection=collection
    )


@app.get("/collections/{name}/export/documents.csv", tags=["Query"])
def export_documents_csv(
    name: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.documents_csv")),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Stream the documents table as CSV.

    The endpoint reads from :meth:`docint.core.rag.RAG.list_documents` (cached
    after the first call) and emits one row per document. Output matches the
    CLI's ``query --documents`` schema column-for-column. The path ``name`` is
    the caller's logical collection: it is resolved to its physical collection
    under the caller's effective owner (404 if not owned there), so exports
    are stateless and isolated per effective owner — including an admin
    exporting a foreign owner's collection via the ``owner`` query param.
    Rows are materialized within the scope; the response then streams the
    in-memory list.
    """
    from docint.utils.csv_stream import DOCUMENT_COLUMNS, document_row, stream_csv

    with _scoped_collection(name, principal):
        docs = rag.list_documents()
    op.record(target=document_target(docs), recipient="download:csv")

    def row_iter() -> Iterator[dict[str, Any]]:
        for doc in docs:
            yield document_row(doc)

    return StreamingResponse(
        stream_csv(row_iter(), DOCUMENT_COLUMNS),
        media_type="text/csv; charset=utf-8",
        headers=_csv_attachment_headers(f"{name}-documents"),
    )


@app.get("/collections/{name}/export/entities.csv", tags=["Query"])
def export_entities_csv(
    name: str,
    top_k: int = Query(default=50, ge=1, le=100_000),
    min_mentions: int = Query(default=1, ge=1),
    entity_type: str | None = None,
    entity_merge_mode: Literal["orthographic", "exact", "resolved"] = Query(default="orthographic"),
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.entities_csv")),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Stream the top entities by mention frequency as CSV.

    Mirrors the CLI's ``query --entities`` export (``rank,entity,type,mentions``).
    Defaults match the CLI's ``DEFAULT_ENTITY_LIMIT`` so the two paths produce
    identical output for the same collection. ``entity_merge_mode="resolved"``
    streams the durable canonical entities (same as the Analysis/Dashboard
    resolved view); it falls back to orthographic on collections that have not
    been resolved. The path ``name`` is resolved to its physical collection
    under the caller's effective owner for the read.
    """
    from docint.utils.csv_stream import ENTITY_STATS_COLUMNS, entity_stats_row, stream_csv

    with _scoped_collection(name, principal):
        stats = rag.get_collection_ner_stats(
            top_k=top_k,
            min_mentions=min_mentions,
            entity_type=entity_type,
            include_relations=False,
            entity_merge_mode=entity_merge_mode,
        )
    entities = list(stats.get("top_entities") or [])
    op.record(
        target=entity_target(entities),
        criteria={
            "top_k": top_k,
            "min_mentions": min_mentions,
            "entity_type": entity_type,
            "entity_merge_mode": entity_merge_mode,
        },
        recipient="download:csv",
    )

    def row_iter() -> Iterator[dict[str, Any]]:
        for idx, entity in enumerate(entities, start=1):
            yield entity_stats_row(entity, rank=idx)

    return StreamingResponse(
        stream_csv(row_iter(), ENTITY_STATS_COLUMNS),
        media_type="text/csv; charset=utf-8",
        headers=_csv_attachment_headers(f"{name}-entities"),
    )


@app.get("/collections/{name}/export/ner-sources.csv", tags=["Query"])
def export_ner_sources_csv(
    name: str,
    entity_key: str | None = None,
    entity_text: str | None = None,
    entity_type: str | None = None,
    entity_merge_mode: Literal["orthographic", "exact", "resolved"] = Query(default="orthographic"),
    view: FindingsView = Depends(findings_view),  # noqa: B008 — FastAPI dependency marker
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.ner_sources_csv")),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Stream entity findings (per-source rows) as CSV.

    Output schema matches ``entityFindingsToCsv`` in
    ``frontend/src/lib/exports.ts``. Filtering uses the same matcher as the
    paginated ``/collections/ner/sources`` endpoint, so the export reflects
    exactly what the SPA's entity inspector shows. ``entity_merge_mode=
    "resolved"`` includes the canonical entity's sibling aliases. The path
    ``name`` is resolved to its physical collection under the caller's
    effective owner; all pages are materialized within that scope before the
    response streams them (the request scope cannot remain bound across the
    post-return streaming hops).
    """
    from docint.utils.csv_stream import NER_SOURCE_COLUMNS, ner_source_row, stream_csv

    if entity_key and not (entity_text or entity_type):
        if "::" in entity_key:
            entity_text, entity_type = entity_key.split("::", 1)
        else:
            entity_text = entity_key

    label_type = entity_type or "Unlabeled"
    entity_label = f"{entity_text} [{label_type}]" if entity_text else ""

    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    with _scoped_collection(name, principal):
        findings_filter = view.resolve(key_prefix=ENTITY_FINDING_PREFIX, collection=name, principal=principal)
        cursor: str | None = None
        while True:
            page, cursor, _ = rag.iter_collection_ner_sources(
                cursor=cursor,
                limit=500,
                entity_text=entity_text,
                entity_type=entity_type,
                entity_merge_mode=entity_merge_mode,
                view=findings_filter,
            )
            for source in page:
                sources.append(source)
                rows.append(ner_source_row(source, entity_label=entity_label))
            if cursor is None:
                break
    op.record(
        target=chunk_target(sources),
        criteria={
            "entity_text": entity_text,
            "entity_type": entity_type,
            "entity_merge_mode": entity_merge_mode,
            **view.criteria(),
        },
        recipient="download:csv",
    )

    return StreamingResponse(
        stream_csv(iter(rows), NER_SOURCE_COLUMNS),
        media_type="text/csv; charset=utf-8",
        headers=_csv_attachment_headers(f"{name}-ner-sources"),
    )


@app.get("/collections/{name}/export/hate-speech.csv", tags=["Query"])
def export_hate_speech_csv(
    name: str,
    category: str | None = None,
    min_confidence: str | None = None,
    view: FindingsView = Depends(findings_view),  # noqa: B008 — FastAPI dependency marker
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.hate_speech_csv")),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Stream the hate-speech findings table as CSV.

    Output schema matches ``hateSpeechToCsv`` in
    ``frontend/src/lib/exports.ts``. Filtering uses the same logic as the
    paginated ``/collections/hate-speech`` endpoint. The path ``name`` is
    resolved to its physical collection under the caller's effective owner
    for the read.
    """
    from docint.core.rag import _filter_hate_speech
    from docint.utils.csv_stream import HATE_SPEECH_COLUMNS, hate_speech_row, stream_csv

    with _scoped_collection(name, principal):
        findings = select_findings(
            _filter_hate_speech(
                rag.get_collection_hate_speech(),
                category=category,
                min_confidence=min_confidence,
            ),
            view.resolve(key_prefix=HATE_FINDING_PREFIX, collection=name, principal=principal),
        )
    op.record(
        target=chunk_target(findings),
        criteria={"category": category, "min_confidence": min_confidence, **view.criteria()},
        recipient="download:csv",
    )

    def row_iter() -> Iterator[dict[str, Any]]:
        for finding in findings:
            yield hate_speech_row(finding)

    return StreamingResponse(
        stream_csv(row_iter(), HATE_SPEECH_COLUMNS),
        media_type="text/csv; charset=utf-8",
        headers=_csv_attachment_headers(f"{name}-hate-speech"),
    )


@app.get("/sessions/list", response_model=SessionListOut, tags=["Sessions"])
def list_sessions(
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "sessions.list")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, list[dict[str, Any]]]:
    """List the calling principal's chat sessions, optionally scoped to a collection.

    When ``collection`` (a *logical* name) is supplied it is resolved to its
    physical Qdrant name under the caller's effective owner (an admin's
    ``owner`` query param, or the caller themself) and the listing is
    restricted to sessions pinned to it and owned by that same effective
    owner — an admin browsing a foreign collection sees the owner's
    sessions there, exactly as the owner would. A collection that does not resolve
    (not owned by the effective owner, or no longer exists) yields an empty
    list rather than a 404 — a stale client selection must not break the
    sidebar. When ``collection`` is omitted, every session the caller owns
    is returned (backward compatible).

    Audited because a session's title is drawn from its first question.

    Args:
        collection (str | None): Optional logical collection name to scope to.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, list[dict[str, Any]]]: A dictionary containing the list of sessions.

    Raises:
        HTTPException: 500 if an error occurs while listing sessions.
    """
    try:
        sm = rag.ensure_session_manager()
        sessions: list[dict[str, Any]] = []
        if collection is not None:
            physical = rag.ensure_collection_owner_manager().resolve(principal.effective_owner, collection)
            if physical is not None:
                sessions = sm.list_sessions(principal.effective_owner, collection=physical)
        else:
            sessions = sm.list_sessions(principal.effective_owner)
    except Exception as e:
        logger.opt(exception=e).error("Error listing sessions")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(target=session_target(sessions))
    return {"sessions": sessions}


@app.get(
    "/sessions/{session_id}/history",
    response_model=SessionHistoryOut,
    tags=["Sessions"],
)
def get_session_history(
    session_id: str,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "session.history")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, list[dict[str, Any]]]:
    """Get history for a session owned by the calling principal, from its own collection.

    A session that does not exist, is owned by another principal, or is pinned
    to a collection other than the caller's active one is reported as 404 (no
    existence leak). Without the collection check, the browser's Back button
    could reopen an old session's URL after a collection switch, and its
    answers could then be added to the other collection's report. An unpinned
    legacy session belongs to no collection, so it is never served.

    Args:
        session_id (str): The ID of the session.
        collection (str): The caller's active logical collection.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the turns' cited
            sources are its target.

    Returns:
        dict[str, list[dict[str, Any]]]: A dictionary containing the session messages.

    Raises:
        HTTPException: 404 when the session is not found for this
            principal in this collection; 500 on unexpected errors.
    """
    try:
        sm = rag.ensure_session_manager()
        owner = principal.effective_owner
        physical = rag.ensure_collection_owner_manager().resolve(owner, collection)
        if physical is None or sm.get_session_collection(session_id, owner) != physical:
            raise HTTPException(status_code=404, detail="Session not found.")
        messages = sm.get_session_history(session_id, owner)
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error fetching history")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    # NOTE: empty also covers "owned but zero turns" (brand-new session),
    # which collapses to 404 here; acceptable for Plan 1 (see Plan 2).
    if not messages:
        raise HTTPException(status_code=404, detail="Session not found.")
    cited = [source for message in messages for source in (message.get("sources") or [])]
    op.record(target=chunk_target(cited), criteria={"session_id": session_id, "messages": len(messages)})
    return {"messages": messages}


@app.get("/sessions/{session_id}/analyses/{analysis_id}", tags=["Sessions"])
def get_session_analysis(
    session_id: str,
    analysis_id: str,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "session.analysis")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Get one analysis of a session owned by the calling principal, from its own collection.

    Gated exactly like ``GET /sessions/{id}/history``: an analysis that does not exist, belongs to
    another session or principal, or whose session is pinned to a collection other than the
    caller's active one is the same 404. Recorded by reference: the analysis id and its session.

    Args:
        session_id (str): The session the analysis belongs to.
        analysis_id (str): The analysis's id.
        collection (str): The caller's active logical collection.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the analysis is its target.

    Returns:
        dict[str, Any]: The stored analysis, its ``provenance.collection`` set to ``collection``.

    Raises:
        HTTPException: 404 when the analysis is not found for this principal in this session and
            collection; 500 on unexpected errors.
    """
    try:
        sm = rag.ensure_session_manager()
        owner = principal.effective_owner
        physical = rag.ensure_collection_owner_manager().resolve(owner, collection)
        if physical is None or sm.get_session_collection(session_id, owner) != physical:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        analysis = sm.get_analysis(session_id, analysis_id, owner)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error reading an analysis")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    op.record(
        target=Target(kind="analysis", ids=[analysis_id], count=1),
        criteria={"session_id": session_id},
    )
    return served_analysis(analysis, collection)


def _collect_session_source_files(session_id: str, principal: str) -> list[tuple[str, tuple[str, Path]]]:
    """Return the unique source files referenced by a session's citations.

    Each entry is ``(file_hash, (filename_in_zip, path_on_disk))``. Files that can't be
    resolved on disk are skipped — the ZIP is best-effort and surfaces only
    files the backend can still serve. Collection is resolved from each
    source's ``collection`` field when present and falls back to the session's
    own *pinned* collection (owner-scoped), not any process-global active
    collection, so the bundle stays correct under concurrent multi-tenant use.

    Args:
        session_id (str): The session whose citations should be packaged.
        principal (str): The resolved request principal; sessions owned by
            another principal yield an empty result (404 at the endpoint).

    Returns:
        list[tuple[str, tuple[str, Path]]]: Each file's hash with the pair
            :meth:`zipfile.ZipFile.write` takes.
    """
    sm = rag.ensure_session_manager()
    messages = sm.get_session_history(session_id, principal)
    session_collection = sm.get_session_collection(session_id, principal)
    selected: dict[str, tuple[str, Path]] = {}
    used_arcnames: set[str] = set()
    for message in messages:
        for source in message.get("sources") or []:
            if not isinstance(source, dict):
                continue
            file_hash = source.get("file_hash")
            if not file_hash or file_hash in selected:
                continue
            collection = str(source.get("collection") or session_collection or "")
            if not collection:
                continue
            filename = str(source.get("filename") or "")
            path = _resolve_source_file_path(
                collection,
                str(file_hash),
                filename_hint=filename or None,
            )
            if path is None:
                continue

            # A citation's name comes from the payload; it may keep a folder
            # upload's relative path but never climb out of the archive.
            arcname = "/".join(_relative_parts(filename)) or path.name
            base = arcname
            counter = 1
            while arcname in used_arcnames:
                stem, dot, ext = base.partition(".")
                arcname = f"{stem}_{counter}{dot}{ext}" if dot else f"{base}_{counter}"
                counter += 1
            used_arcnames.add(arcname)
            selected[str(file_hash)] = (arcname, path)
    return list(selected.items())


@app.get("/sessions/{session_id}/sources.zip", tags=["Sessions"])
def export_session_sources_zip(
    session_id: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.session_sources")),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Stream a ZIP bundle of every source file cited in a session.

    Resolves each citation's ``file_hash`` to an on-disk file using the same
    lookup chain as ``/sources/preview``, deduplicates by hash, and writes the
    files into an in-memory ZIP (typical sessions cite tens of files, not
    thousands). Sources whose underlying file can't be found are skipped
    rather than failing the whole download. Sessions owned by another
    principal collapse to 404 — they look identical to "no sources".

    Args:
        session_id (str): The session ID to package.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``disclose`` operation; the files written
            into the archive, by hash, are its target.

    Returns:
        StreamingResponse: ``application/zip`` payload with an
        ``attachment; filename="session-<id>-sources.zip"`` header.

    Raises:
        HTTPException: 404 if the session has no resolvable sources or is
            owned by another principal.
    """
    try:
        files = _collect_session_source_files(session_id, principal.effective_owner)
    except Exception as e:
        logger.opt(exception=e).error(f"Error assembling session sources for {session_id}")
        raise HTTPException(status_code=500, detail="Request failed.") from e

    if not files:
        raise HTTPException(status_code=404, detail="No source files found for this session")

    buffer = io.BytesIO()
    written: list[str] = []
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_hash, (arcname, path) in files:
            try:
                zf.write(path, arcname=arcname)
                written.append(file_hash)
            except OSError as exc:
                logger.warning("Skipping unreadable source {}: {}", path, exc)
    buffer.seek(0)
    op.record(
        target=Target(kind="document", ids=written, count=len(written)),
        criteria={"session_id": session_id},
        recipient="download:zip",
    )

    def iter_chunks(chunk_size: int = 64 * 1024) -> Iterator[bytes]:
        while True:
            chunk = buffer.read(chunk_size)
            if not chunk:
                break
            yield chunk

    headers = {
        "Content-Disposition": f'attachment; filename="session-{session_id}-sources.zip"',
        "X-Accel-Buffering": "no",
        "Cache-Control": "no-store",
    }
    return StreamingResponse(iter_chunks(), media_type="application/zip", headers=headers)


@app.delete("/sessions/{session_id}", tags=["Sessions"])
def delete_session(
    session_id: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("delete", "session.delete")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool]:
    """Delete a session owned by the calling principal.

    A session that does not exist or is owned by another principal is
    reported as 404 (no existence leak).

    Args:
        session_id (str): The ID of the session to delete.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``delete`` operation.

    Returns:
        dict[str, bool]: A dictionary indicating whether the deletion
            was successful.

    Raises:
        HTTPException: 404 when the session is not found for this
            principal; 500 on unexpected errors.
    """
    try:
        success = rag.ensure_session_manager().delete_session(session_id, principal.effective_owner)
    except HTTPException:
        raise
    except Exception as e:
        logger.opt(exception=e).error("Error deleting session")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if not success:
        raise HTTPException(status_code=404, detail="Session not found.")
    op.record(target=Target(kind="session", ids=[session_id], count=1))
    return {"ok": success}


@app.post("/reports", tags=["Reports"])
def create_report(
    payload: ReportCreateIn,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.create")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Create a new, empty report owned by the calling principal.

    Args:
        payload (ReportCreateIn): Title, collection, and optional session.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation.

    Returns:
        dict[str, Any]: The created report.
    """
    op.container = payload.collection_name.strip() or None
    try:
        report = rag.ensure_report_manager().create_report(
            title=payload.title,
            owner=principal.effective_owner,
            collection_name=payload.collection_name,
            operator=payload.operator,
            reference_number=payload.reference_number,
            session_id=payload.session_id,
        )
    except Exception as e:
        logger.opt(exception=e).error("Error creating report")
        raise HTTPException(status_code=500, detail="Request failed.") from e

    # Default-on document overview: capture once at create. Fail-soft — a Qdrant
    # hiccup must not fail report creation; the snapshot stays null until a
    # successful refresh.
    overview = False
    try:
        enriched = _capture_collection_overview(report["id"], payload.collection_name, principal)
        if enriched is not None:
            report = enriched
            overview = True
    except Exception as e:
        logger.warning("Collection-overview capture failed for report {}: {}", report["id"], e)
    op.record(target=report_target([report]), criteria={"collection_overview": overview})
    return report


@app.get("/reports", response_model=ReportListOut, tags=["Reports"])
def list_reports(
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "reports.list")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, list[dict[str, Any]]]:
    """List the caller's reports in their active collection.

    A report is reachable only from its own collection, so there is no listing
    across collections. Audited because a report's title and case metadata are
    the investigator's own text.

    Args:
        collection (str): The caller's active logical collection.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, list[dict[str, Any]]]: The caller's report summaries.
    """
    try:
        reports = rag.ensure_report_manager().list_reports(principal.effective_owner, collection)
    except Exception as e:
        logger.opt(exception=e).error("Error listing reports")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(target=report_target(reports))
    return {"reports": reports}


# Declared before /reports/{report_id}, which would otherwise take the path
# and refuse "unassigned" as a report id.
@app.get("/reports/unassigned", response_model=ReportListOut, tags=["Reports"])
def list_unassigned_reports(
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "reports.list_unassigned")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, list[dict[str, Any]]]:
    """List the caller's reports that belong to no collection.

    Reports created before every report had to name its collection have none,
    so no collection reaches them. They are listed here so each can be placed
    in a collection with :func:`assign_report_collection`.

    Args:
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        dict[str, list[dict[str, Any]]]: The caller's unassigned report summaries.
    """
    try:
        reports = rag.ensure_report_manager().list_unassigned_reports(principal.effective_owner)
    except Exception as e:
        logger.opt(exception=e).error("Error listing unassigned reports")
        raise HTTPException(status_code=500, detail="Request failed.") from e
    op.record(target=report_target(reports))
    return {"reports": reports}


@app.post("/reports/unassigned/{report_id}/assign", tags=["Reports"])
def assign_report_collection(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.assign")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Place a report that belongs to no collection into one of the caller's collections.

    The one way such a report becomes reachable again. Only a report without a
    collection is assigned, so this never moves a report between collections
    — the contamination the collection gate exists to refuse. The document
    overview is captured as it is at create, and just as fail-soft.

    Args:
        report_id (int): The report id.
        collection (str): The caller's active logical collection, to place it in.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation.

    Returns:
        dict[str, Any]: The report, now in ``collection``.

    Raises:
        HTTPException: 404 when the collection is not the caller's, or the
            report is missing, another owner's, or already in a collection.
    """
    _require_owned_collection(collection, principal)
    name = collection.strip()
    report = rag.ensure_report_manager().assign_collection(report_id, principal.effective_owner, name)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    overview = False
    try:
        captured = _capture_collection_overview(report_id, name, principal)
        if captured is not None:
            report = captured
            overview = True
    except Exception as e:
        logger.warning("Collection-overview capture failed for report {}: {}", report_id, e)
    op.record(target=Target(kind="report", ids=[str(report_id)], count=1), criteria={"collection_overview": overview})
    return report


@app.get("/reports/{report_id}", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def get_report(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "report.get")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Return a report (with items) owned by the calling principal.

    Args:
        report_id (int): The report id.
        collection (str): The caller's active collection, re-checked on the read.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the report's items
            are its target.

    Returns:
        dict[str, Any]: The report and its ordered items.

    Raises:
        HTTPException: 404 when the report is missing or not owned.
    """
    report = _get_owned_report(report_id, principal.effective_owner, collection)
    op.record(target=report_items_target(report), criteria={"report_id": report_id})
    return report


@app.patch("/reports/{report_id}", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def update_report(
    report_id: int,
    payload: ReportUpdateIn,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.update")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Update a report (title, case metadata, or contents toggle) owned by the caller.

    Args:
        report_id (int): The report id.
        payload (ReportUpdateIn): Fields to update; only non-null fields apply.
        collection (str): The caller's active collection, re-checked with the write.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation; it names the fields
            changed, never their values.

    Returns:
        dict[str, Any]: The updated report.

    Raises:
        HTTPException: 404 when the report is missing or not owned.
    """
    report = rag.ensure_report_manager().update_report(
        report_id,
        principal.effective_owner,
        title=payload.title,
        operator=payload.operator,
        reference_number=payload.reference_number,
        show_toc=payload.show_toc,
        show_collection_overview=payload.show_collection_overview,
        collection=collection,
    )
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    op.record(
        target=Target(kind="report", ids=[str(report_id)], count=1),
        criteria={"fields": sorted(payload.model_dump(exclude_none=True))},
    )
    return report


@app.post("/reports/{report_id}/collection-overview/refresh", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def refresh_report_collection_overview(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.overview_refresh")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Recapture a report's document-overview snapshot from its collection.

    Point-in-time refresh: rebuilds the frozen manifest from the collection's
    *current* documents. The request's collection is used throughout, never the
    one a fresh read of the report names: between the gate and this handler the
    report's id may have passed to the caller's report in another collection,
    and the locked write then finds no match.

    Args:
        report_id (int): The report id.
        collection (str): The caller's active collection.
        principal (Principal): The resolved request principal (owner).
        op (Operation): The audited ``modify`` operation.

    Returns:
        dict[str, Any]: The report with its refreshed ``collection_overview`` snapshot.

    Raises:
        HTTPException: 404 when the report is missing, owned by another
            principal, or no longer in ``collection`` (or the collection is no
            longer owned); 502 when the manifest build fails.
    """
    try:
        updated = _capture_collection_overview(report_id, collection, principal)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Collection-overview refresh failed for report {}: {}", report_id, e)
        raise HTTPException(status_code=502, detail="Failed to build the document overview.") from e
    if updated is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    op.record(target=Target(kind="report", ids=[str(report_id)], count=1))
    return updated


@app.delete("/reports/{report_id}", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def delete_report(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("delete", "report.delete")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool]:
    """Delete a report (and its items) owned by the calling principal.

    Args:
        report_id (int): The report id.
        collection (str): The caller's active collection, re-checked with the write.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``delete`` operation.

    Returns:
        dict[str, bool]: ``{"ok": True}`` on success.

    Raises:
        HTTPException: 404 when the report is missing or not owned.
    """
    if not rag.ensure_report_manager().delete_report(report_id, principal.effective_owner, collection=collection):
        raise HTTPException(status_code=404, detail="Report not found.")
    _discard_report_pdfs([report_id])
    op.record(target=Target(kind="report", ids=[str(report_id)], count=1))
    return {"ok": True}


def _chart_bytes(chart: Any) -> int | None:
    """Measure a stored chart, or refuse it.

    Args:
        chart (Any): One entry of a stored analysis's ``charts``.

    Returns:
        int | None: The decoded size of its PNG data URI; ``None`` for anything else, or base64 that is not padded.
    """
    uri = chart.get("data_uri") if isinstance(chart, Mapping) else None
    if not isinstance(uri, str) or not PNG_DATA_URI.fullmatch(uri):
        return None
    encoded = uri.partition(",")[2]
    return None if len(encoded) % 4 else len(encoded) // 4 * 3 - encoded.count("=")


def _analysis_item(
    raw: Mapping[str, Any], report: Mapping[str, Any], principal: Principal
) -> tuple[str, dict[str, Any]]:
    """Build a report item for a stored analysis, from its stored row alone.

    The request names the analysis by id and nothing else is read from it: the caller must own the
    analysis, its session must be pinned to the report's collection, and its charts must be PNG data
    URIs within the caps. Every refusal is the same 404.

    Args:
        raw (Mapping[str, Any]): The request's snapshot; only ``analysis_id`` is read.
        report (Mapping[str, Any]): The owned report the item is added to.
        principal (Principal): The resolved request principal.

    Returns:
        tuple[str, dict[str, Any]]: The item's dedupe key and its snapshot.

    Raises:
        HTTPException: 404 when the analysis is not found for the caller in the report's collection, or
            a chart is not a PNG data URI within the caps.
    """
    missing = HTTPException(status_code=404, detail="Analysis not found.")
    analysis_id = raw.get("analysis_id")
    if not isinstance(analysis_id, str) or not analysis_id:
        raise missing
    owner = principal.effective_owner
    logical = str(report.get("collection_name") or "")
    physical = rag.ensure_collection_owner_manager().resolve(owner, logical)
    found = rag.ensure_session_manager().find_analysis(analysis_id, owner)
    if physical is None or found is None or found[1] != physical:
        raise missing
    stored = found[0]
    charts = stored.get("charts", [])
    if not isinstance(charts, list):
        raise missing
    sizes = [_chart_bytes(chart) for chart in charts]
    if any(size is None or size > CHART_BYTES for size in sizes) or sum(size or 0 for size in sizes) > CHARTS_BYTES:
        raise missing
    return f"analysis:{analysis_id}", served_analysis(stored, logical)


@app.post("/reports/{report_id}/items", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def add_report_item(
    report_id: int,
    payload: ReportItemIn,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.item_add")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Add a snapshotted artifact to a report (idempotent by dedupe key).

    Args:
        report_id (int): The report id.
        payload (ReportItemIn): Artifact type, dedupe key, snapshot, and
            optional note.
        collection (str): The caller's active collection, re-checked with the write.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation; the item's dedupe
            key is its target.

    Returns:
        dict[str, Any]: The added (or pre-existing) item.

    Raises:
        HTTPException: 404 when the report is missing or not owned, or an ``analysis`` is not
            found for the caller in the report's collection (see :func:`_analysis_item`).
    """
    report = _get_owned_report(report_id, principal.effective_owner, collection)
    if payload.artifact_type == "analysis":
        dedupe_key, snapshot = _analysis_item(payload.snapshot, report, principal)
    else:
        dedupe_key = payload.dedupe_key
        snapshot = _enrich_snapshot_thumbnails(payload.snapshot, payload.artifact_type, report, principal)
    item = rag.ensure_report_manager().add_item(
        report_id,
        principal.effective_owner,
        artifact_type=payload.artifact_type,
        dedupe_key=dedupe_key,
        snapshot=snapshot,
        note=payload.note,
        collection=collection,
    )
    if item is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    op.record(
        target=Target(kind="report_item", ids=[dedupe_key], count=1),
        criteria={"report_id": report_id, "artifact_type": payload.artifact_type},
    )
    return item


@app.post("/reports/{report_id}/items/batch", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def add_report_items(
    report_id: int,
    payload: ReportItemBatchIn,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.items_add")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Add many snapshotted artifacts to a report in one request.

    Backs the Analysis screens' "Add all", where an investigator takes every
    finding of an entity or the whole hate-speech set into the report at once.
    Idempotent like the single add: an artifact the report already holds is
    counted as skipped, never stored twice, so the call is safe to retry and
    safe to fire over a section that is already partly collected. One
    exception is additive: a duplicate carrying a ``translation`` the stored
    snapshot lacks backfills it and counts as ``updated``.

    Answers with counts rather than the items: a batch of hundreds is read
    back by one report refetch, not by echoing every snapshot over the wire.

    Args:
        report_id (int): The report id.
        payload (ReportItemBatchIn): The items to add.
        collection (str): The caller's active collection, re-checked with the write.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation; every requested
            item's dedupe key is its target.

    Returns:
        dict[str, Any]: ``{"added", "skipped", "updated", "item_count"}``.

    Raises:
        HTTPException: 404 when the report is missing or not owned, or any ``analysis`` item is not
            found for the caller in the report's collection; nothing is added then.
    """
    report = _get_owned_report(report_id, principal.effective_owner, collection)
    # An analysis is built from its stored row, and one that cannot be fails the batch before anything is added.
    entries: list[dict[str, Any]] = []
    built: dict[str, tuple[str, dict[str, Any]]] = {}
    for item in payload.items:
        dedupe_key, snapshot = item.dedupe_key, item.snapshot
        if item.artifact_type == "analysis":
            wanted = snapshot.get("analysis_id")
            if not isinstance(wanted, str) or wanted not in built:
                dedupe_key, snapshot = _analysis_item(snapshot, report, principal)
                if isinstance(wanted, str):
                    built[wanted] = (dedupe_key, snapshot)
            else:
                dedupe_key, snapshot = built[wanted]
        entries.append(
            {"artifact_type": item.artifact_type, "dedupe_key": dedupe_key, "snapshot": snapshot, "note": item.note}
        )
    # Enrichment edits the snapshots in place, so the manager stores what the
    # one companion scroll stamped.
    _enrich_snapshots_thumbnails(
        [(entry["snapshot"], entry["artifact_type"]) for entry in entries if entry["artifact_type"] != "analysis"],
        report,
        principal,
    )
    result = rag.ensure_report_manager().add_items(
        report_id,
        principal.effective_owner,
        items=entries,
        collection=collection,
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    logger.info(
        "Report batch add | report_id={} requested={} added={} updated={} skipped={}",
        report_id,
        len(payload.items),
        result["added"],
        result["updated"],
        result["skipped"],
    )
    op.record(
        target=Target(kind="report_item", ids=[entry["dedupe_key"] for entry in entries], count=len(entries)),
        criteria={
            "report_id": report_id,
            "added": result["added"],
            "updated": result["updated"],
            "skipped": result["skipped"],
        },
    )
    return result


@app.patch("/reports/{report_id}/items/{item_id}", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def annotate_report_item(
    report_id: int,
    item_id: int,
    payload: ReportItemNoteIn,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.item_note")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Set or clear the note on a report item.

    Args:
        report_id (int): The report id.
        item_id (int): The item id.
        payload (ReportItemNoteIn): The new note (``None`` clears it).
        collection (str): The caller's active collection, re-checked with the write.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation; the note itself is
            never recorded.

    Returns:
        dict[str, Any]: The updated item.

    Raises:
        HTTPException: 404 when the report/item is missing or not owned.
    """
    item = rag.ensure_report_manager().annotate_item(
        report_id, principal.effective_owner, item_id, note=payload.note, collection=collection
    )
    if item is None:
        raise HTTPException(status_code=404, detail="Report or item not found.")
    op.record(
        target=Target(kind="report_item", ids=[str(item.get("dedupe_key") or item_id)], count=1),
        criteria={"report_id": report_id, "item_id": item_id, "cleared": payload.note is None},
    )
    return item


@app.delete("/reports/{report_id}/items/{item_id}", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def remove_report_item(
    report_id: int,
    item_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("delete", "report.item_remove")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool]:
    """Remove a single item from a report owned by the calling principal.

    Args:
        report_id (int): The report id.
        item_id (int): The item id.
        collection (str): The caller's active collection, re-checked with the write.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``delete`` operation: the item's frozen
            snapshot is erased with it.

    Returns:
        dict[str, bool]: ``{"ok": True}`` on success.

    Raises:
        HTTPException: 404 when the report/item is missing or not owned.
    """
    if not rag.ensure_report_manager().remove_item(
        report_id, principal.effective_owner, item_id, collection=collection
    ):
        raise HTTPException(status_code=404, detail="Report or item not found.")
    op.record(target=Target(kind="report_item", ids=[str(item_id)], count=1), criteria={"report_id": report_id})
    return {"ok": True}


@app.post("/reports/{report_id}/items/reorder", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def reorder_report_items(
    report_id: int,
    payload: ReportReorderIn,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("modify", "report.items_reorder")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Reorder a report's items to match the supplied id order.

    Args:
        report_id (int): The report id.
        payload (ReportReorderIn): Desired item id order.
        collection (str): The caller's active collection, re-checked with the write.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``modify`` operation.

    Returns:
        dict[str, Any]: The reordered report.

    Raises:
        HTTPException: 404 when the report is missing or not owned.
    """
    report = rag.ensure_report_manager().reorder_items(
        report_id, principal.effective_owner, payload.item_ids, collection=collection
    )
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    op.record(target=Target(kind="report", ids=[str(report_id)], count=1), criteria={"items": len(payload.item_ids)})
    return report


def _record_report_export(op: Operation, report: dict[str, Any], fmt: str) -> None:
    """Record a rendered report export before it is sent.

    Args:
        op (Operation): The export's open ``disclose`` operation.
        report (dict[str, Any]): The report as rendered; its items are the target.
        fmt (str): The download format.
    """
    op.record(
        target=report_items_target(report),
        criteria={"report_id": report.get("id")},
        recipient=f"download:{fmt}",
    )


@app.get("/reports/{report_id}/export.md", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def export_report_markdown(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.report_md")),  # noqa: B008 — FastAPI dependency marker
) -> Response:
    """Export a report as a single Markdown document (attachment download)."""
    from docint.core.state.report_render import render_markdown

    report = _get_owned_report(report_id, principal.effective_owner, collection)
    content = render_markdown(report)
    _record_report_export(op, report, "md")
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers=_download_headers(_report_stem(report), "md"),
    )


@app.get("/reports/{report_id}/export.html", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def export_report_html(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.report_html")),  # noqa: B008 — FastAPI dependency marker
) -> Response:
    """Export a report as a self-contained HTML document (served inline)."""
    from docint.core.state.report_render import render_html

    report = _get_owned_report(report_id, principal.effective_owner, collection)
    content = render_html(report)
    _record_report_export(op, report, "html")
    return Response(
        content=content,
        media_type="text/html; charset=utf-8",
        headers=_download_headers(_report_stem(report), "html", inline=True),
    )


@app.get("/reports/{report_id}/export.json", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def export_report_json(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.report_json")),  # noqa: B008 — FastAPI dependency marker
) -> Response:
    """Export the full report (with snapshots) as JSON (attachment download)."""
    from docint.core.state.report_render import render_json

    report = _get_owned_report(report_id, principal.effective_owner, collection)
    content = render_json(report)
    _record_report_export(op, report, "json")
    return Response(
        content=content,
        media_type="application/json",
        headers=_download_headers(_report_stem(report), "json"),
    )


@app.get("/reports/{report_id}/export.zip", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def export_report_zip(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.report_zip")),  # noqa: B008 — FastAPI dependency marker
) -> Response:
    """Export a report as a ZIP bundle of per-type CSVs (attachment download)."""
    from docint.core.state.report_render import report_csv_bundle

    report = _get_owned_report(report_id, principal.effective_owner, collection)
    content = report_csv_bundle(report)
    _record_report_export(op, report, "zip")
    return Response(
        content=content,
        media_type="application/zip",
        headers=_download_headers(_report_stem(report), "zip"),
    )


@app.get("/reports/{report_id}/export.pdf", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def export_report_pdf(
    report_id: int,
    collection: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "export.report_pdf")),  # noqa: B008 — FastAPI dependency marker
) -> Response:
    """Export a report as a real paginated PDF rendered by WeasyPrint.

    Returns 503 if the PDF engine (WeasyPrint + native libs) is unavailable,
    leaving the other export formats unaffected.
    """
    from docint.core.state.report_render import PdfEngineUnavailableError, render_pdf

    report = _get_owned_report(report_id, principal.effective_owner, collection)
    try:
        pdf_bytes = render_pdf(report)
    except PdfEngineUnavailableError as e:
        logger.opt(exception=e).error("PDF export engine unavailable")
        raise HTTPException(status_code=503, detail="PDF export is not available.") from e
    _record_report_export(op, report, "pdf")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers=_download_headers(_report_stem(report), "pdf"),
    )


def _agent_criteria(payload: AgentChatIn) -> dict[str, object]:
    """Return an agent turn's audit criteria: its parameters, never its text.

    Args:
        payload (AgentChatIn): The turn's request.

    Returns:
        dict[str, object]: The message by hash, plus the turn's settings.
    """
    return {
        "question_sha256": sha256_text(payload.message),
        "session_id": payload.session_id,
        "reasoning": payload.reasoning,
    }


def _record_clarification(op: Operation, session_id: str | None) -> None:
    """Record an agent turn that asked back instead of answering.

    Nothing was retrieved; the message went to the chat model for intent
    analysis when one is configured.

    Args:
        op (Operation): The turn's open ``query`` operation.
        session_id (str | None): The session the turn belongs to.
    """
    op.record(target=Target(kind="chunk", count=0), criteria={"session_id": session_id, "clarification": True})
    if getattr(rag, "text_model_id", None):
        op.child(
            "ai_call",
            "agent.understand",
            recipient="inference:chat",
            ai=AiCall(model_alias=_chat_model_alias()),
        )


@app.post("/agent/chat", response_model=AgentChatOut, tags=["Agent"])
def agent_chat(
    payload: AgentChatIn,
    request: Request,
    op: Operation = Depends(audited("query", "agent.query", also=("ai_call",))),  # noqa: B008 — FastAPI dependency marker
) -> AgentChatOut:
    """Agentic chat endpoint: understand → maybe clarify → retrieve/respond.

    Args:
        payload (AgentChatIn): Message, optional session id, and optional
            logical collection (owner-gated; falls back to the process default).
        request (Request): The incoming request used to resolve the calling principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        AgentChatOut: Clarification prompt or answer with sources.

    Raises:
        HTTPException: 400/404 from collection resolution; 409 when the session
            is pinned to a different collection.
    """
    op.container = (payload.collection or "").strip() or None
    op.criteria.update(_agent_criteria(payload))
    owner = resolve_principal(request)
    physical = _resolve_request_collection(payload.collection, owner)

    # Scope every retrieval/generation call inside the turn to the resolved
    # physical collection (per-request ContextVar), and thread the session id
    # explicitly so the turn persists under the right conversation.
    try:
        with rag.collection_scope(physical), rag.reasoning_scope(payload.reasoning):
            session_id = rag.start_session(payload.session_id, owner=owner.name)
            ctx = rag.sessions.get_agent_context(session_id) if rag.sessions else None
            if ctx and rag.sessions:
                ctx.history = rag.sessions.get_session_history(session_id, owner=owner.name)

            turn = Turn(user_input=payload.message, session_id=session_id)
            orchestrator = _build_orchestrator()
            result = orchestrator.handle_turn(turn, context=ctx)
    except SessionCollectionMismatchError as exc:
        raise HTTPException(status_code=409, detail="Session is pinned to a different collection.") from exc

    if result.clarification is not None and result.clarification.needed:
        if ctx:
            ctx.clarifications += 1
        _record_clarification(op, session_id)
        return AgentChatOut(
            status="clarification",
            message=result.clarification.message,
            reason=result.clarification.reason,
            session_id=session_id,
            intent=result.analysis.intent if result.analysis else None,
            confidence=result.analysis.confidence if result.analysis else None,
        )

    retrieval = result.retrieval
    if retrieval is None:
        raise HTTPException(status_code=500, detail="No retrieval result available")

    _record_chat_turn(
        op,
        answer=str(retrieval.answer or ""),
        sources=list(retrieval.sources or []),
        session_id=retrieval.session_id or session_id,
        answer_operation="agent.answer",
    )
    return AgentChatOut(
        status="answer",
        answer=retrieval.answer,
        sources=retrieval.sources,
        session_id=retrieval.session_id or session_id,
        intent=retrieval.intent,
        confidence=retrieval.confidence,
        tool_used=retrieval.tool_used,
        latency_ms=retrieval.latency_ms,
        validation_checked=retrieval.validation_checked,
        validation_mismatch=retrieval.validation_mismatch,
        validation_reason=retrieval.validation_reason,
        retried=retrieval.retried,
        retry_query=retrieval.retry_query,
    )


#: The synchronous ingest route's audit gate: the run collects, and may also
#: call models and join a social export's postings with their comments and media.
_INGEST_AUDIT = audited("collect", "ingest.run", also=("ai_call", "combine"))


@app.post("/ingest", response_model=IngestOut, tags=["Ingestion"])
def ingest(
    payload: IngestIn,
    request: Request,
    op: Operation = Depends(_INGEST_AUDIT),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool | str]:
    """Trigger ingestion for the caller's collection using the configured data directory.

    The ``collection`` in the payload is the caller's *logical* name. Ingestion
    registers ownership (the first ingester owns it) and resolves it to an
    owner-namespaced physical Qdrant collection, so two users can ingest the
    same logical name without colliding.

    Args:
        payload (IngestIn): The ingestion payload containing the collection name and hybrid flag.
        request (Request): The incoming request used to resolve the calling principal.
        op (Operation): The audited ``collect`` operation; the social
            linker's joins and the run's model calls are its children.

    Returns:
        dict[str, bool | str]: A dictionary with keys ``ok``, ``collection``, ``data_dir``,
            ``hybrid``, and ``empty``. The ``empty`` field is ``True`` if ingestion produced
            no documents; ``False`` otherwise. Soft-empty outcomes (where the file set contained
            no parseable content) return HTTP 200 with ``empty=true`` instead of an error.

    Raises:
        HTTPException: 400 if the collection name is missing or the data
            directory does not exist; 500 for any unexpected backend error.
    """
    name = _require_collection_name(payload.collection, context="ingest")

    principal = resolve_principal(request)
    physical = _register_collection(principal, name)

    data_dir = _resolve_data_dir()
    if not data_dir.is_dir():
        logger.error("HTTPException: Data directory does not exist: {}", data_dir)
        raise HTTPException(
            status_code=400,
            detail="Server storage is not available.",
        )

    # ``payload.hybrid`` is None unless the caller explicitly opted in or out;
    # None must reach ``ingest_docs`` unchanged so the RAG engine's own
    # ``resolve_enable_hybrid()`` default decides, rather than always forcing
    # hybrid on. Calling the same resolver here reports what that resolution
    # actually produced, for callers that read the response's ``hybrid`` field.
    resolved_hybrid = payload.hybrid if payload.hybrid is not None else resolve_enable_hybrid()
    # Timed here rather than inside ``ingest_docs`` so the duration covers the
    # whole request, model loading included — this endpoint is synchronous, so
    # the request *is* the run (unlike the job API, which times its own).
    started_ticks = time.monotonic()
    op.container = name
    op.criteria.update({"source": "data_dir", "hybrid": payload.hybrid})
    stats: IngestStats | None = None
    empty = False
    try:
        with audit.metered(op, prefix="ingest") as meter:
            try:
                stats = ingest_module.ingest_docs(
                    physical,
                    data_dir,
                    hybrid=payload.hybrid,
                )
            except EmptyIngestionError as exc:
                logger.warning(
                    "Ingestion produced no content for '{}'; returning empty response.",
                    exc.collection_name,
                )
                empty = True
            except NoSupportedFilesError:
                logger.warning("No ingestable files for collection '{}'; returning empty response.", name)
                empty = True
    except audit.AUDIT_FAILURES:
        raise
    except Exception as exc:
        logger.opt(exception=exc).error(f"Unexpected error during ingestion of '{name}'")
        raise HTTPException(status_code=500, detail="Request failed.") from exc

    audit_ingest.record_run(op, stats, _with_staged(meter, physical), empty=empty)
    if empty:
        return {
            "ok": True,
            "collection": name,
            "data_dir": str(data_dir),
            "hybrid": resolved_hybrid,
            "empty": True,
        }
    logger.info("Ingestion complete in {}.", format_elapsed(time.monotonic() - started_ticks))
    return {
        "ok": True,
        "collection": name,
        "data_dir": str(data_dir),
        "hybrid": resolved_hybrid,
    }


@app.post("/agent/chat/stream", tags=["Agent"])
async def agent_chat_stream(
    payload: AgentChatIn,
    request: Request,
    op: Operation = Depends(audited("query", "agent.query", also=("ai_call",))),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Streaming variant of agent chat with token events and final metadata.

    The turn is recorded before the ``done`` frame that carries its sources,
    and as failed when the stream breaks off before it.

    Args:
        payload (AgentChatIn): Message, optional session id, and optional logical
            collection (owner-gated; falls back to the process default).
        request (Request): The incoming request used to resolve the calling principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        StreamingResponse: SSE stream with clarification or answer tokens and metadata.

    Raises:
        HTTPException: 400/404 from collection resolution; 409 when the session
            is pinned to a different collection.
    """
    op.container = (payload.collection or "").strip() or None
    op.criteria.update(_agent_criteria(payload))
    owner = resolve_principal(request)
    physical = _resolve_request_collection(payload.collection, owner)
    # Up-front collection-pin check so a mismatch is a clean 409 rather than an
    # in-stream error event.
    if payload.session_id:
        pinned = rag.ensure_session_manager().get_session_collection(payload.session_id, owner.name)
        if pinned is not None and pinned != physical:
            raise HTTPException(
                status_code=409,
                detail="Session is pinned to a different collection.",
            )

    async def _agent_frames() -> AsyncGenerator[str, None]:
        """Produce the agent chat stream's frames inside the request's collection scope.

        Yields:
            str: SSE frames.
        """
        with rag.collection_scope(physical), rag.reasoning_scope(payload.reasoning):

            def _prepare() -> tuple[str, Any, Any, Any]:
                """Run the blocking session/understanding pre-amble off the loop.

                Session start, history load, and intent analysis are synchronous
                (and may issue LLM calls), so they run on a worker thread.

                Returns:
                    tuple[str, Any, Any, Any]: ``(session_id, ctx, analysis,
                    clarification_decision)``.
                """
                session_id = rag.start_session(payload.session_id, owner=owner.name)
                ctx = rag.sessions.get_agent_context(session_id) if rag.sessions else None
                if ctx and rag.sessions:
                    ctx.history = rag.sessions.get_session_history(session_id, owner=owner.name)
                turn = Turn(user_input=payload.message, session_id=session_id)
                analysis = _select_understanding_agent().analyze(turn, context=ctx)
                clarification_decision = _clarification_policy.evaluate(
                    analysis, clarifications_so_far=ctx.clarifications if ctx else 0
                )
                return session_id, ctx, analysis, clarification_decision

            session_id, ctx, analysis, clarification_decision = await to_thread.run_sync(_prepare)

            if clarification_decision.needed:
                if ctx:
                    ctx.clarifications += 1
                payload_out = {
                    "status": "clarification",
                    "message": clarification_decision.message,
                    "reason": clarification_decision.reason,
                    "intent": analysis.intent,
                    "confidence": analysis.confidence,
                    "session_id": session_id,
                }
                _record_clarification(op, session_id)
                yield _format_sse("clarification", payload_out)
                return

            # Stream via RAG chat (history-aware: rewritten query + prior turn)
            query_text = analysis.rewritten_query or payload.message

            def _make_agent_stream() -> Iterator[Any]:
                """Build the blocking agent chat stream off the event loop.

                Returns:
                    Iterator[Any]: The sync chat-chunk generator.
                """
                prior_turn = build_prior_turn(ctx.history) if ctx else None
                return cast(
                    "Iterator[Any]",
                    rag.stream_chat(query_text, session_id=session_id, owner=owner.name, prior_turn=prior_turn),
                )

            # Tokens
            streamed = ""
            async for chunk in _aiter_sync_gen(_make_agent_stream, request):
                if isinstance(chunk, str):
                    streamed += chunk
                    yield _format_sse("token", {"token": chunk})
                elif isinstance(chunk, dict):
                    meta = {
                        "status": "answer",
                        "sources": chunk.get("sources", []),
                        "session_id": chunk.get("session_id", session_id),
                        "intent": analysis.intent,
                        "confidence": analysis.confidence,
                        "tool_used": "rag_chat",
                    }
                    _record_chat_turn(
                        op,
                        answer=str(chunk.get("response") or chunk.get("answer") or "") or streamed,
                        sources=list(meta["sources"] or []),
                        session_id=cast("str | None", meta["session_id"]),
                        answer_operation="agent.answer",
                    )
                    yield _format_sse("done", meta)

    async def event_generator() -> AsyncIterator[str]:
        """Generate SSE events for the agent chat stream.

        The request's physical collection is bound for the whole generator (so
        it propagates into the anyio worker threads spawned for analysis and
        generation), and the resolved session id is threaded explicitly into
        ``stream_chat`` so the turn persists under the right conversation.

        Yields:
            AsyncIterator[str]: An asynchronous iterator yielding SSE events.
        """
        frames = _agent_frames()
        try:
            async for frame in frames:
                yield frame
        finally:
            # Closed at once, so the collection scope ends with the stream.
            await frames.aclose()
            # A stream that broke off (an error, a client gone) never recorded its turn.
            audit.settle_quietly(op, criteria={"incomplete": True})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _auto_resolve_requested(ner: bool | None) -> bool:
    """Whether resolution should follow this ingest run automatically.

    Resolution is part of entity extraction: it runs whenever the run's
    effective NER is on (per-request override, else ``NER_ENABLED``), unless
    the operator disabled it via ``RES_AUTO_RESOLVE``.

    Args:
        ner (bool | None): The per-request NER override, if any.

    Returns:
        bool: ``True`` when resolution should run after the ingest.
    """
    ner_effective = load_ner_env().enabled if ner is None else ner
    return ner_effective and load_resolution_env().auto_resolve


def _summary_progress_payload(mapped: int, total: int) -> dict[str, Any]:
    """Build the progress frame for one resolved tree-summary unit.

    The message is in the counter shape every other long ingest stage
    reports (``Label: n/total unit processed``), which is what
    ``lib/ingestStatus.ts`` parses into a bar — without it the summary,
    the longest tail of a run, left the ingest card on "Working...". The
    structured keys ride along for the Summary panel, which reads them
    instead of the message. Shared by both callers so the two can never
    describe the same build differently.

    Args:
        mapped (int): Units resolved so far (cache hits included).
        total (int): Units the build will resolve.

    Returns:
        dict[str, Any]: The event payload to push.
    """
    return {
        "message": f"Summarizing collection: {mapped}/{total} units processed",
        "mapped": mapped,
        "total_units": total,
    }


def _run_ingest_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Execute one ingest job: pipeline, then resolution, topics and the summary.

    Injected into :class:`IngestJobManager` so ``core/jobs.py`` stays free of
    docint domain imports. Runs on a worker thread; ``push`` is thread-safe.

    Resolution runs *here*, inside the job, rather than in a request handler —
    which is the fix for it being silently skipped whenever the client had
    disconnected. The topics stage runs on a second thread beside resolution
    and the summary, and the job waits for it before it ends.

    Args:
        state (IngestJobState): The job being executed.
        push (PushEvent): Thread-safe event publisher.

    Returns:
        dict[str, Any]: ``{"empty": bool, "resolution": dict | None}``.

    Raises:
        RuntimeError: If ``state.batch_dir`` is ``None``. ``batch_dir`` is
            optional on ``IngestJobState`` only because ``kind="summary"``
            jobs omit it; this runner is only ever registered for
            ``kind="ingest"`` jobs, which always populate it, so this should
            never actually trigger.
    """
    if state.batch_dir is None:
        raise RuntimeError("Ingest jobs always carry a batch_dir.")
    op = _job_operation(
        state,
        "collect",
        "ingest.run",
        criteria={
            "source": "upload",
            "hybrid": state.hybrid,
            "ner": state.ner,
            "hate_speech": state.hate_speech,
            "summary": state.summary,
            "topics": state.topics,
        },
    )
    if not state.batch_dir.is_dir():
        # Nothing was staged (e.g. every upload batch failed, or finalize was
        # called with nothing ever uploaded). Report a soft empty completion
        # instead of letting the reader fail on a missing directory.
        push("warning", {"message": f"No staged files found for '{state.logical_name}'."})
        audit_ingest.record_run(op, None, _with_staged(TransferMeter(), state.physical), empty=True)
        return {"empty": True, "resolution": None}

    empty = False
    stats: IngestStats | None = None
    with audit.metered(op, prefix="ingest", on_error=_job_error_criteria) as meter:
        try:
            stats = ingest_module.ingest_docs(
                state.physical,
                state.batch_dir,
                state.hybrid,
                lambda msg: push(
                    "warning" if msg.strip().lower().startswith("warning:") else "ingestion_progress",
                    {"message": msg},
                ),
                ner=state.ner,
                hate_speech=state.hate_speech,
            )
        except EmptyIngestionError:
            # Never forward str(exc)/exc.collection_name here: both carry the
            # physical, owner-namespaced collection name (see EmptyIngestionError's
            # construction sites in rag.py), and this message is caller-facing —
            # snapshot() promises only the logical name is ever echoed.
            push(
                "warning",
                {
                    "message": f"No content was ingested into '{state.logical_name}'.",
                    "collection": state.logical_name,
                },
            )
            empty = True
        except NoSupportedFilesError:
            # The staged directory held nothing ingestable (e.g. only audio/video
            # with Nextext unconfigured, which the pre-passes cannot claim). A
            # soft empty ingest, not a hard failure.
            logger.warning("No ingestable files for collection '{}'; completing as empty.", state.logical_name)
            push("warning", {"message": f"No ingestable files found for '{state.logical_name}'."})
            empty = True
    audit_ingest.record_run(op, stats, _with_staged(meter, state.physical), empty=empty)
    if empty:
        return {"empty": True, "resolution": None}

    # The topics stage reads the chunks this run wrote and writes only their
    # topic keys, which nothing below reads, so it runs on a thread of its own
    # beside resolution and the summary, each with its own bar on the card.
    # Those two stay in order here: resolution bumps the summary revision when
    # it ends, and a summary built across that bump is not cached.
    mode = _topics_stage_mode(state)
    stopping = threading.Event()

    def topics_push(event: str, payload: dict[str, Any]) -> None:
        """Publish for the topics stage, which stops once the job is ending.

        Args:
            event (str): The event name.
            payload (dict[str, Any]): The event payload.

        Raises:
            JobCancelled: Once the job's own thread ended in a raise, or the job is cancelled.
        """
        if stopping.is_set():
            raise JobCancelled(state.job_id)
        push(event, payload)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest-topics") as pool:
        topics_stage = (
            pool.submit(in_context(_ingest_topics_stage), state, topics_push, mode) if mode is not None else None
        )
        try:
            resolution = _resolve_after_ingest(state, push)
            _summarize_after_ingest(state, push)
        except BaseException:
            # The job ends with this raise. The topics stage stops at its next
            # frame, and leaving the block waits for it, so nothing it does can
            # land after the job's terminal frame.
            stopping.set()
            raise
        if topics_stage is not None:
            # A cancel that reached the topics stage first cancels the job.
            topics_stage.result()

    # ``stats`` rides the result dict as a plain mapping of ints so
    # ``core/jobs.py`` can render it on the run-summary line without
    # importing a docint domain type — the property that keeps the job
    # registry testable without Qdrant or models. The file hashes are the
    # audit event's, not the log line's.
    return {
        "empty": empty,
        "resolution": resolution,
        "stats": audit_ingest.stats_counts(stats),
    }


def _job_operation(
    state: IngestJobState, action: str, operation: str, *, criteria: Mapping[str, object] | None = None
) -> Operation:
    """Open an audited operation for a job, with the context its request carried.

    Args:
        state (IngestJobState): The job.
        action (str): The operation's primary action.
        operation (str): The operation name.
        criteria (Mapping[str, object] | None): The job's parameters.

    Returns:
        Operation: The open operation.
    """
    return Operation(
        audit.current(),
        audit.job_context(state.audit),
        action,
        operation,
        container=state.logical_name or None,
        criteria={"job_id": state.job_id, **(criteria or {})},
    )


def _job_error_criteria(exc: BaseException) -> dict[str, object] | None:
    """Name how a job's operation ended, for its failure event.

    Only static codes, never an exception's text.

    Args:
        exc (BaseException): What ended it.

    Returns:
        dict[str, object] | None: ``cancelled`` for a cancel, the refusal or
            endpoint code of a topics run, else nothing.
    """
    if isinstance(exc, JobCancelled):
        return {"cancelled": True}
    if isinstance(exc, TopicsRefused):
        return {"refused": exc.code}
    if isinstance(exc, TopicsEndpointError):
        return {"endpoint_error": exc.code}
    return None


def _record_topics(op: Operation, outcome: Any, meter: TransferMeter) -> None:
    """Record a finished topics run: the topics it wrote, then what went to inference.

    Args:
        op (Operation): The run's open ``modify`` operation.
        outcome (Any): The topics service's outcome.
        meter (TransferMeter): The run's model calls.
    """
    op.record(
        target=Target(kind="topic", count=int(getattr(outcome, "topics", 0) or 0)),
        criteria={
            "run_id": getattr(outcome, "run_id", None),
            "added": getattr(outcome, "added", None),
            "assigned": getattr(outcome, "assigned", None),
            "deferred": bool(getattr(outcome, "deferred", False)),
        },
    )
    op.transfers(meter)


def _with_staged(meter: TransferMeter, physical: str) -> TransferMeter:
    """Fold the model calls made on a collection's uploads into a run's meter.

    The run is what consumes them: work started at upload belongs to no run
    until one is finalized.

    Args:
        meter (TransferMeter): The run's meter.
        physical (str): The collection.

    Returns:
        TransferMeter: The same meter, with the staged counts added.
    """
    staged = take_staged(physical)
    if staged is not None:
        meter.merge(staged)
    return meter


def _resolve_after_ingest(state: IngestJobState, push: PushEvent) -> dict[str, Any] | None:
    """Resolve the collection's entities once an ingest has written its chunks.

    Args:
        state (IngestJobState): The ingest job.
        push (PushEvent): Thread-safe event publisher.

    Returns:
        dict[str, Any] | None: The resolution counts, ``None`` when the run asked for
            none or it failed (which is a warning, not a failure).
    """
    if not state.resolve:
        return None
    push("ingestion_progress", {"message": "Resolving entities..."})
    op = _job_operation(state, "combine", "entities.resolve")
    try:
        with rag.collection_scope(state.physical):
            summary = _run_resolution(op)
    except audit.AUDIT_FAILURES:
        raise
    except Exception:
        logger.exception("Auto-resolution after ingest failed for '{}'", state.logical_name)
        push("warning", {"message": "Entity resolution failed."})
        return None
    return {
        "processed": summary.processed,
        "minted": summary.minted,
        "attached": summary.attached,
        "skipped": summary.skipped,
        "entities_touched": summary.entities_touched,
    }


def _summarize_after_ingest(state: IngestJobState, push: PushEvent) -> None:
    """Rebuild the collection summary as the last stage of an ingest, or say it was skipped.

    Args:
        state (IngestJobState): The ingest job.
        push (PushEvent): Thread-safe event publisher.
    """
    # A per-request override of ``SUMMARY_ON_INGEST``: the rebuild maps the
    # whole collection, not just this run's files, so it is the longest tail
    # of a run and the one stage worth skipping for a batch nobody will
    # summarize. ``None`` keeps the deployment default.
    summary_requested = load_summary_env().on_ingest if state.summary is None else state.summary
    if not summary_requested:
        # Said out loud: a skipped summary and one that silently vanished
        # leave an identical run otherwise, and the collection's cached
        # summary is stale either way (ingest_docs bumped its revision).
        push("ingestion_progress", {"message": "Collection summary skipped."})
        return
    push("ingestion_progress", {"message": "Building collection summary..."})
    try:
        with rag.collection_scope(state.physical):
            _build_summary(
                _job_operation(state, "modify", "summary.build"),
                progress=lambda mapped, total: push("ingestion_progress", _summary_progress_payload(mapped, total)),
            )
    except audit.AUDIT_FAILURES:
        raise
    except Exception:
        logger.exception("Summary stage after ingest failed for '{}'", state.logical_name)
        push("warning", {"message": "Collection summary generation failed."})


def _build_summary(op: Operation, *, progress: Callable[[int, int], None]) -> dict[str, Any]:
    """Build the bound collection's summary as one audited ``modify``.

    The map-reduce model calls are the operation's transfers; the summary's
    sources are its target.

    Args:
        op (Operation): The open ``modify`` operation.
        progress (Callable[[int, int], None]): Per-unit progress callback.

    Returns:
        dict[str, Any]: The summary payload.
    """
    with audit.metered(op, on_error=_job_error_criteria) as meter:
        payload = rag.build_tree_summary(progress=progress)
    raw_sources = (payload or {}).get("sources")
    sources: list[Any] = raw_sources if isinstance(raw_sources, list) else []
    diagnostics = (payload or {}).get("summary_diagnostics")
    op.record(
        target=chunk_target(sources),
        criteria={"llm_calls": diagnostics.get("llm_calls")} if isinstance(diagnostics, dict) else None,
    )
    op.transfers(meter)
    return payload or {}


#: The frame that closes an ingest's topics run, whatever its outcome, so the
#: card's Topics bar never stays on a stage that ended without a frame of its
#: own (a fit that found nothing, a refusal, a deferral).
_TOPICS_FINISHED_FRAME: dict[str, Any] = {"message": "Topics finished", "stage": "finished", "done": 0, "total": 0}


def _topics_stage_mode(state: IngestJobState) -> Literal["run", "align"] | None:
    """Decide what an ingest's topics stage does.

    Args:
        state (IngestJobState): The ingest job.

    Returns:
        Literal["run", "align"] | None: ``run`` builds the collection's topics or
            extends them (the run's Topics option, else ``TOPICS_ON_INGEST``);
            ``align`` only places the new chunks in the active run
            (``TOPICS_ALIGN_ON_INGEST``); ``None`` skips the stage, as does
            ``TOPICS_ENABLED=false``.
    """
    cfg = load_topics_env()
    if not cfg.enabled:
        return None
    if cfg.on_ingest if state.topics is None else state.topics:
        return "run"
    return "align" if cfg.align_on_ingest else None


def _ingest_topics_stage(state: IngestJobState, push: PushEvent, mode: Literal["run", "align"]) -> None:
    """Run an ingest's topics stage; on the stage's own thread.

    Args:
        state (IngestJobState): The ingest job.
        push (PushEvent): Thread-safe event publisher for the stage.
        mode (Literal["run", "align"]): What the stage does (:func:`_topics_stage_mode`).

    Raises:
        JobCancelled: When the job is cancelled or ends during the stage.
    """
    if mode == "run":
        _run_topics_after_ingest(state, push)
    else:
        _align_topics_after_ingest(state, push)


def _run_topics_after_ingest(state: IngestJobState, push: PushEvent) -> None:
    """Build the collection's topics, or extend them with this run's chunks.

    Opens with a ``starting`` frame and closes with :data:`_TOPICS_FINISHED_FRAME`.
    Anything short of a cancel is a warning at most, so the ingest completes.

    Args:
        state (IngestJobState): The ingest job.
        push (PushEvent): Thread-safe event publisher for the stage.

    Raises:
        JobCancelled: When the job is cancelled or ends during the stage.
    """

    def _progress(stage: str, done: int, total: int) -> None:
        """Publish one progress frame.

        Args:
            stage (str): The stage.
            done (int): Units done.
            total (int): Units in all, 0 when unknown.
        """
        push("ingestion_progress", progress_payload(stage, done, total))

    def _warn(code: str, message: str) -> None:
        """Publish one coded warning.

        Args:
            code (str): The warning code.
            message (str): Its static message.
        """
        push("warning", {"message": message, "code": code})

    _progress("starting", 0, 0)
    op = _job_operation(state, "modify", "topics.build", criteria={"trigger": "ingest"})
    try:
        with audit.metered(op, on_error=_job_error_criteria) as meter:
            outcome = rag.topics_service().run_on_ingest(
                state.physical,
                logical=state.logical_name,
                owner_created_at=lambda: rag.collection_created_at(state.physical),
                progress=_progress,
                warn=_warn,
            )
        _record_topics(op, outcome, meter)
    except (JobCancelled, *audit.AUDIT_FAILURES):
        raise
    except TopicsRefused as exc:
        # A collection replaced mid-run has nothing left to report on.
        if exc.code != "collection_changed":
            push("warning", {"message": exc.describe(), "code": exc.code, **exc.counts()})
    except TopicsEndpointError as exc:
        # The error's own text names the fit URL and the setting to check; the
        # warning a client sees stays static.
        logger.warning("Topic modeling after ingest failed for '{}': {}", state.logical_name, exc)
        _warn(exc.code, _TOPICS_ENDPOINT_MESSAGES.get(exc.code, "Topic modeling failed."))
    except Exception:
        logger.exception("Topic modeling after ingest failed for '{}'", state.logical_name)
        _warn("topics_failed", "Topic modeling failed.")
    else:
        if outcome.deferred:
            _warn("topics_deferred", "Topic modeling was deferred: another topics run holds this collection.")
    push("ingestion_progress", dict(_TOPICS_FINISHED_FRAME))


def _align_topics_after_ingest(state: IngestJobState, push: PushEvent) -> None:
    """Place this run's chunks in the collection's active topic run, if it has one.

    Args:
        state (IngestJobState): The ingest job.
        push (PushEvent): Thread-safe event publisher for the stage.

    Raises:
        JobCancelled: When the job is cancelled or ends during the stage.
    """
    op = _job_operation(state, "modify", "topics.align", criteria={"trigger": "ingest"})
    try:
        with audit.metered(op, on_error=_job_error_criteria) as meter:
            outcome = rag.topics_service().align_on_ingest(
                state.physical,
                owner_created_at=lambda: rag.collection_created_at(state.physical),
                progress=lambda done, total: push("ingestion_progress", progress_payload("aligning", done, total)),
            )
        # No active run to align with: nothing was read or written.
        if outcome is not None:
            _record_topics(op, outcome, meter)
    except (JobCancelled, *audit.AUDIT_FAILURES):
        raise
    except Exception:
        logger.exception("Topic alignment after ingest failed for '{}'", state.logical_name)
        push("warning", {"message": "Topic alignment failed.", "code": "topics_align_failed"})
    else:
        if outcome is not None and outcome.deferred:
            push(
                "warning",
                {
                    "message": "Topic alignment was deferred: another topics run holds this collection.",
                    "code": "topics_deferred",
                },
            )


def _run_summary_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Execute one summary-rebuild job: tree summary under the job's collection scope.

    Injected via :func:`_run_job` so ``core/jobs.py`` stays free of docint
    domain imports. Runs on a worker thread; ``push`` is thread-safe.

    Args:
        state (IngestJobState): The job being executed.
        push (PushEvent): Thread-safe event publisher.

    Returns:
        dict[str, Any]: ``{"empty": bool, "resolution": None}``.
    """

    def _progress(mapped: int, total: int) -> None:
        push("summary_progress", _summary_progress_payload(mapped, total))

    with rag.collection_scope(state.physical):
        payload = _build_summary(_job_operation(state, "modify", "summary.build"), progress=_progress)
    empty = not str(payload.get("response") or "").strip()
    return {"empty": empty, "resolution": None}


def _extract_store() -> ExtractStore:
    """Return the store rendered extracts are written to and served from."""
    return ExtractStore(load_path_env().extracts)


def _report_pdf_store() -> ReportPdfStore:
    """Return the store rendered report PDFs are written to and served from."""
    return ReportPdfStore(load_path_env().report_pdfs)


def _report_pdf_key(report: dict[str, Any]) -> str:
    """Name a report's PDF renders in the job registry.

    The registry scopes its in-flight check by a job's ``physical`` name. A
    collection name cannot contain ``#``, so this key never matches a real
    collection's, and the report's creation time keeps a reused id from
    inheriting a deleted report's renders.

    Args:
        report (dict[str, Any]): The report or its identity (``id``, ``created_at``).

    Returns:
        str: ``report#<id>#<created_at>``.
    """
    return f"report#{report['id']}#{report['created_at']}"


def _discard_report_pdfs(report_ids: Sequence[int]) -> None:
    """Delete the rendered PDFs of deleted reports, never failing the delete that caused it.

    Args:
        report_ids (Sequence[int]): The deleted reports.
    """
    store = _report_pdf_store()
    for report_id in report_ids:
        try:
            store.delete(report_id)
        except Exception as exc:
            logger.warning("Could not delete the rendered PDF of report {}: {}", report_id, exc)


_PDF_PROGRESS_INTERVAL_S = 1.0
_PDF_STAGE_MESSAGES = {"preparing": "Preparing the PDF", "finishing": "Finishing the PDF"}


def _report_pdf_progress(push: PushEvent) -> ProgressCallback:
    """Turn WeasyPrint's render steps into ``report_pdf_progress`` frames.

    WeasyPrint reports every page, and a frame per page would flood the owner's
    stream on a long report, so one stage repeats at most once a second. A
    cancel raised by ``push`` propagates and stops the render where it is.

    Args:
        push (PushEvent): The job's thread-safe event publisher.

    Returns:
        ProgressCallback: The callback to render with.
    """
    last: dict[str, Any] = {"stage": None, "at": 0.0}

    def report(stage: str, page: int | None) -> None:
        now = time.monotonic()
        if stage == last["stage"] and now - last["at"] < _PDF_PROGRESS_INTERVAL_S:
            return
        last["stage"], last["at"] = stage, now
        message = f"Laying out page {page}" if stage == "layout" and page else _PDF_STAGE_MESSAGES.get(stage, stage)
        push("report_pdf_progress", {"message": message, "stage": stage, "page": page})

    return report


def _pdf_page_count(pdf: bytes) -> int | None:
    """Count a rendered PDF's pages, or ``None`` when it cannot be read.

    Args:
        pdf (bytes): The rendered document.

    Returns:
        int | None: The page count.
    """
    try:
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(pdf)
        try:
            return len(document)
        finally:
            document.close()
    except Exception:
        return None


def _run_report_pdf_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Execute one report PDF job: render the report, then store the PDF.

    The report is read when the render starts, not when it was queued, so a
    wait behind another export renders what the report holds by then; the
    stored record says which version that was. A report deleted before the
    render ends the job empty, and one deleted during it takes the fresh PDF
    with it: the write is checked against the report afterwards, which closes
    the gap a check before the write would leave open.

    Args:
        state (IngestJobState): The job; ``target`` is the report id and
            ``physical`` the key from :func:`_report_pdf_key`.
        push (PushEvent): Thread-safe event publisher, and the cancel checkpoint.

    Returns:
        dict[str, Any]: ``empty`` when the report is gone, else the stored
            record as ``artifact`` and the render's counters as ``stats``.
    """
    # The first push is the cancel checkpoint for a job stopped while it queued.
    push("report_pdf_progress", {"message": _PDF_STAGE_MESSAGES["preparing"], "stage": "preparing", "page": None})
    report_id = int(state.target or 0)
    op = _job_operation(state, "disclose", "report.pdf_render", criteria={"report_id": report_id})
    with audit.metered(op, on_error=_job_error_criteria):
        manager = rag.ensure_report_manager()
        report = manager.get_report(report_id, state.owner)
        if report is None or _report_pdf_key(report) != state.physical:
            return {"empty": True, "resolution": None}
        pdf = render_pdf(report, progress=_report_pdf_progress(push))
        push("report_pdf_progress", {"message": "Saving the PDF", "stage": "finishing", "page": None})
        pages = _pdf_page_count(pdf)
        store = _report_pdf_store()
        record = store.write(
            report_id,
            pdf,
            report_created_at=str(report["created_at"]),
            report_updated_at=str(report["updated_at"]),
            filename=f"{_report_stem(report)}.pdf",
            pages=pages,
            now=datetime.now(tz=UTC),
        )
        live = manager.get_report_meta(report_id, state.owner)
        if live is None or live["created_at"] != report["created_at"]:
            store.delete(report_id, report_created_at=str(report["created_at"]))
            return {"empty": True, "resolution": None}
    op.record(target=report_items_target(report), criteria={"pages": pages}, recipient="file:report_pdf")
    stats = {"items": len(report.get("items") or []), "pages": pages, "bytes": len(pdf)}
    return {"empty": False, "resolution": None, "artifact": dict(record), "stats": stats}


def _gather_units(physical: str, source_id: str | None = None) -> list[Unit]:
    """Read a collection (or one source of it) and partition it into units.

    Args:
        physical (str): The physical Qdrant collection, already owner-gated.
        source_id (str | None): Restrict to one source when given.

    Returns:
        list[Unit]: The units, in bundle order.
    """
    main_points, image_points = scroll_collection(
        rag.qdrant_client,
        physical,
        rag._image_collection_name(physical),
        source_id=source_id,
    )
    units = partition(main_points, image_points)
    return resolve_target(units, source_id) if source_id else units


def _run_extract_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Execute one extract job: gather, render, store, prune.

    Injected via :func:`_run_job` so ``core/jobs.py`` stays free of docint
    domain imports. Runs on a worker thread; ``push`` is thread-safe.

    Args:
        state (IngestJobState): The job being executed.
        push (PushEvent): Thread-safe event publisher.

    Returns:
        dict[str, Any]: ``{"empty", "resolution", "artifact", "stats"}``. An
            empty collection stores nothing — there would be no extract to
            download.
    """

    def _progress(rendered: int, total: int) -> None:
        push(
            "extract_progress",
            {"message": f"Rendering {rendered}/{total}", "rendered": rendered, "total_units": total},
        )

    op = _job_operation(
        state,
        "disclose",
        "extract.build",
        criteria={"target": state.target, "reference_number": state.reference_number, "operator": state.operator},
    )
    with audit.metered(op, on_error=_job_error_criteria):
        with rag.collection_scope(state.physical):
            units = _gather_units(state.physical, state.target)
        if not units:
            return {"empty": True, "resolution": None}

        cfg = load_extract_env()
        now = datetime.now(tz=UTC)
        bundle = build_bundle(
            units,
            collection=state.logical_name,
            cfg=cfg,
            pdf=html_to_pdf,
            now=now,
            progress=_progress,
            reference_number=state.reference_number,
            operator=state.operator,
        )
        store = _extract_store()
        record = store.write(
            state.physical,
            zip_bytes=bundle.zip_bytes,
            meta={
                "collection": state.logical_name,
                "target": state.target,
                "counts": bundle.counts,
                "pdf_skipped": bundle.pdf_skipped,
                "reference_number": state.reference_number,
                "operator": state.operator,
                "expires_at": extract_expiry(
                    rag, state.physical, now=now, retention_days=cfg.retention_days
                ).isoformat(),
            },
            now=now,
        )
    # Written for the caller to download: the archive is what leaves.
    op.record(
        target=unit_target(units),
        criteria={"extract_id": record.get("extract_id"), "counts": bundle.counts},
        recipient="file:extract",
    )
    store.prune(
        state.physical,
        retention_days=cfg.retention_days,
        max_per_collection=cfg.max_per_collection,
        now=now,
    )
    return {"empty": False, "resolution": None, "artifact": record, "stats": bundle.counts}


#: Static copy for each topics endpoint fault; the exception text names the endpoint.
_TOPICS_ENDPOINT_MESSAGES: dict[str, str] = {
    "topics_unreachable": "The topics service could not be reached.",
    "topics_busy": "The topics service stayed busy; try again later.",
    "topics_too_large": "The topics service refused a sample this large.",
    "topics_rejected": "The topics service refused the request.",
    "topics_bad_response": "The topics service sent an unusable answer.",
}


def _topics_job_criteria(options: Mapping[str, Any]) -> dict[str, object]:
    """Name a topics job's settings for its audit record: numbers and ids only.

    Args:
        options (Mapping[str, Any]): The job's settings.

    Returns:
        dict[str, object]: The settings given, a reduction's groups as their count.
    """
    criteria: dict[str, object] = {}
    for key in ("run_id", "min_topic_size", "threshold"):
        if key in options:
            criteria[key] = options[key]
    if "groups" in options:
        criteria["groups"] = len(options["groups"])
    return criteria


def _run_topics_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Execute one topics job: build, discover or align.

    Injected via :func:`_run_job` so ``core/jobs.py`` stays free of docint
    domain imports. Runs on a worker thread; ``push`` is thread-safe.

    Args:
        state (IngestJobState): The job being executed.
        push (PushEvent): Thread-safe event publisher.

    Returns:
        dict[str, Any]: ``{"empty", "resolution"}``, plus ``artifact`` and
            ``stats`` once the run did something. A refusal is an empty
            completion carrying a coded warning.

    Raises:
        TopicsEndpointError: When the topics service fails, after a coded warning.
    """
    # The first push is the cancel checkpoint for a job stopped while queued.
    push("topics_progress", progress_payload("starting", 0, 0))

    def _progress(stage: str, done: int, total: int) -> None:
        """Publish one progress frame.

        Args:
            stage (str): The stage.
            done (int): Units done.
            total (int): Units in all, 0 when unknown.
        """
        push("topics_progress", progress_payload(stage, done, total))

    def _warn(code: str, message: str) -> None:
        """Publish one coded warning.

        Args:
            code (str): The warning code.
            message (str): Its static message.
        """
        push("warning", {"message": message, "code": code})

    action = state.action or "build"
    options = state.topics_options or {}
    op = _job_operation(state, "modify", f"topics.{action}", criteria=_topics_job_criteria(options))
    try:
        with audit.metered(op, on_error=_job_error_criteria) as meter:
            outcome = rag.topics_service().run(
                cast(Action, action),
                state.physical,
                logical=state.logical_name,
                owner_created_at=lambda: rag.collection_created_at(state.physical),
                progress=_progress,
                warn=_warn,
                **options,
            )
    except TopicsRefused as exc:
        # A sample too small to fit says how many chunks it held and needs.
        push("warning", {"message": exc.message, "code": exc.code, **exc.counts()})
        return {"empty": True, "resolution": None}
    except TopicsEndpointError as exc:
        _warn(exc.code, _TOPICS_ENDPOINT_MESSAGES.get(exc.code, "Topics run failed."))
        raise
    _record_topics(op, outcome, meter)
    return {
        "empty": outcome.empty,
        "resolution": None,
        "artifact": outcome.artifact(),
        "stats": {"topics": outcome.topics, "added": outcome.added, "assigned": outcome.assigned},
    }


#: Consecutive failed questions after which a run stops: a dead model would fail every one.
QUESTION_RUN_FAILURE_LIMIT = 3


class QuestionRunStopped(JobCancelled):
    """A question-list run's chat is gone (deleted, by retention or with its collection), so it stops."""


class QuestionRunAborted(RuntimeError):
    """A question-list run stopped after :data:`QUESTION_RUN_FAILURE_LIMIT` failed questions in a row."""


def _questions_progress(done: int, total: int, answered: int, failed: Sequence[int]) -> dict[str, Any]:
    """Build one progress frame of a question-list run: counts and question numbers, never text.

    Args:
        done (int): Questions finished, answered or failed.
        total (int): Questions in the run.
        answered (int): Questions answered.
        failed (Sequence[int]): The 1-based numbers of the questions that failed.

    Returns:
        dict[str, Any]: The frame's payload.
    """
    return {
        "message": f"Question {done} of {total}",
        "done": done,
        "total": total,
        "answered": answered,
        "failed": list(failed),
    }


def _open_run_session(session_id: str, owner: str, physical: str) -> None:
    """Create the session a question-list run fills, pinned to its collection.

    Args:
        session_id (str): The new session's id.
        owner (str): Its owner.
        physical (str): The collection it is pinned to.
    """
    with rag.collection_scope(physical):
        rag.ensure_session_manager().start_session(session_id, owner=owner)


def _drop_empty_run_session(session_id: str, owner: str) -> None:
    """Delete a run's session if no question reached it, so a run that answered none leaves no empty chat.

    Args:
        session_id (str): The run's session.
        owner (str): Its owner.
    """
    try:
        rag.ensure_session_manager().delete_if_empty(session_id, owner)
    except Exception:
        logger.exception("Could not remove the empty session of a question run | session_id={}", session_id)


def _run_session_alive(state: IngestJobState) -> bool:
    """Whether a run's session still exists, pinned to the run's collection, outside a purge.

    Args:
        state (IngestJobState): The run.

    Returns:
        bool: ``False`` once the session or its collection is gone or going.
    """
    if _is_purging(state.physical):
        return False
    pinned = rag.ensure_session_manager().get_session_collection(str(state.target), state.owner)
    return pinned == state.physical


def _store_turn_validation(session_id: str, data: Any, validation: Mapping[str, bool | str | None]) -> None:
    """Store a turn's validation on its row, as ``/stream_query`` does, since its answer is only read back.

    Args:
        session_id (str): The session.
        data (Any): The turn's payload, ``turn_idx`` in it.
        validation (Mapping[str, bool | str | None]): The ``validation_*`` fields.
    """
    turn_idx = data.get("turn_idx") if isinstance(data, dict) else None
    if not isinstance(turn_idx, int):
        return
    try:
        rag.ensure_session_manager().update_turn_validation(
            session_id=session_id,
            turn_idx=turn_idx,
            validation_checked=cast("bool | None", validation.get("validation_checked")),
            validation_mismatch=cast("bool | None", validation.get("validation_mismatch")),
            validation_reason=cast("str | None", validation.get("validation_reason")),
        )
    except Exception:
        logger.exception("Failed to persist validation | session_id={} turn_idx={}", session_id, turn_idx)


def _answer_listed_question(state: IngestJobState, run: QuestionRun, number: int, question: str) -> None:
    """Answer one question of a run and store it in the run's session, as a typed turn is stored.

    Audited like a typed turn: one ``query`` event naming the sources, its ``disclose`` and
    ``ai_call`` children, with the job id and the question's number beside the question's
    hash. The question is answered independently of the ones before it.

    Args:
        state (IngestJobState): The run.
        run (QuestionRun): Its frozen settings.
        number (int): The question's 1-based number.
        question (str): The question.

    Raises:
        SessionGoneError: When the session was deleted while the question was answered.
    """
    session_id = str(state.target)
    query = run.query(question, session_id=session_id, collection=state.logical_name)
    op = _job_operation(
        state,
        "query",
        "chat.query",
        criteria={**_chat_criteria(query), "question_index": number, "independent": True},
    )
    metadata_filters = build_metadata_filters(query.metadata_filters)
    vector_store_kwargs: dict[str, Any] = {}
    qdrant_filter = build_qdrant_filter(query.metadata_filters)
    if qdrant_filter is not None:
        vector_store_kwargs["qdrant_filters"] = qdrant_filter
    try:
        with audit.forwarding_of(op.context), audit.disclosing(op):
            with rag.collection_scope(state.physical), rag.reasoning_scope(query.reasoning):
                _ensure_query_engine()
                data, _ = _session_turn(
                    query,
                    session_id=session_id,
                    owner=state.owner,
                    metadata_filters=metadata_filters,
                    vector_store_kwargs=vector_store_kwargs,
                    scoped_node_ids=None,
                    independent=True,
                )
                if _refused_tools(data):
                    _confirm_tools_rejection()
            outcome = _finish_turn(data, question=question, previous_user_input=None)
            _store_turn_validation(session_id, data, outcome.validation)
            _record_chat_turn(op, answer=outcome.answer, sources=outcome.sources, session_id=session_id)
    except BaseException as exc:
        audit.settle_quietly(op, criteria={"session_gone": True} if isinstance(exc, SessionGoneError) else None)
        raise


def _run_questions_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Answer a question list one question after another, into the session its route created.

    Each question is answered as an independent turn (see :func:`_answer_listed_question`).
    A failed question is skipped and its number reported; after
    :data:`QUESTION_RUN_FAILURE_LIMIT` in a row the run stops, since a dead model would fail
    every one. Before each question the run checks its session is still there: one deleted
    meanwhile ends the run as cancelled, with a coded warning, and is never created again.
    Progress frames carry counts and question numbers alone. The questions are dropped from
    the job when it ends, and a session no answer reached is removed.

    Args:
        state (IngestJobState): The run; ``target`` is its session, ``payload`` its :class:`QuestionRun`.
        push (PushEvent): Thread-safe event publisher; every push is a cancel checkpoint.

    Returns:
        dict[str, Any]: ``{"empty", "resolution", "artifact"}``; the artifact names the session
            and counts what was answered and which question numbers failed.

    Raises:
        QuestionRunStopped: When the session is gone.
        QuestionRunAborted: After too many failed questions in a row.
    """
    run = cast(QuestionRun, state.payload)
    session_id = str(state.target)
    total = len(run.questions)
    answered = 0
    failed: list[int] = []
    consecutive = 0
    run_op = _job_operation(state, "query", "chat.questions", criteria={"session_id": session_id, **run.criteria()})
    try:
        for number, question in enumerate(run.questions, start=1):
            # Where a stop lands, and the count a reattaching tab replays.
            push("questions_progress", _questions_progress(number - 1, total, answered, failed))
            if not _run_session_alive(state):
                raise QuestionRunStopped(state.job_id)
            try:
                _answer_listed_question(state, run, number, question)
            except (JobCancelled, *audit.AUDIT_FAILURES):
                raise
            except SessionGoneError as exc:
                raise QuestionRunStopped(state.job_id) from exc
            except Exception:
                # The number alone: the question and the endpoint's words stay out of the log.
                logger.exception("Question {}/{} of a question run failed | job_id={}", number, total, state.job_id)
                failed.append(number)
                consecutive += 1
                if consecutive >= QUESTION_RUN_FAILURE_LIMIT:
                    push(
                        "warning",
                        {
                            "code": "questions_aborted",
                            "message": "Several questions in a row failed, so the run stopped.",
                            "failed": list(failed),
                        },
                    )
                    raise QuestionRunAborted(state.job_id) from None
                continue
            answered += 1
            consecutive = 0
        push("questions_progress", _questions_progress(total, total, answered, failed))
    except QuestionRunStopped:
        audit.settle_quietly(run_op, criteria={"session_gone": True, "answered": answered, "failed": len(failed)})
        push("warning", {"code": "session_gone", "message": "The chat was deleted, so the run stopped."})
        raise
    except QuestionRunAborted:
        audit.settle_quietly(run_op, criteria={"aborted": True, "answered": answered, "failed": len(failed)})
        raise
    except BaseException as exc:
        audit.settle_quietly(
            run_op, criteria={**(_job_error_criteria(exc) or {}), "answered": answered, "failed": len(failed)}
        )
        raise
    finally:
        state.payload = None
        _drop_empty_run_session(session_id, state.owner)
    run_op.record(
        target=session_target([{"id": session_id}]),
        criteria={"answered": answered, "failed": len(failed)},
    )
    return {
        "empty": answered == 0,
        "resolution": None,
        "artifact": {"session_id": session_id, "questions": total, "answered": answered, "failed": failed},
    }


def _run_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Run a job with the cache scope of the user who started it.

    The job's model calls carry the scope of its audit actor (the request's
    principal name, as the request middleware binds it), and none for work
    the system started, whatever context the worker inherited.

    Args:
        state (IngestJobState): The job being executed.
        push (PushEvent): Thread-safe event publisher.

    Returns:
        dict[str, Any]: The kind-specific runner's result.
    """
    actor = getattr(state.audit, "actor", None)
    with cache_scope.bind(getattr(actor, "user", None)):
        return _dispatch_job(state, push)


def _dispatch_job(state: IngestJobState, push: PushEvent) -> dict[str, Any]:
    """Dispatch a job to its kind-specific runner.

    Args:
        state (IngestJobState): The job being executed.
        push (PushEvent): Thread-safe event publisher.

    Returns:
        dict[str, Any]: The kind-specific runner's result.
    """
    if state.kind == "summary":
        return _run_summary_job(state, push)
    if state.kind == "extract":
        return _run_extract_job(state, push)
    if state.kind == "report_pdf":
        return _run_report_pdf_job(state, push)
    if state.kind == "topics":
        return _run_topics_job(state, push)
    if state.kind == "questions":
        return _run_questions_job(state, push)
    try:
        return _run_ingest_job(state, push)
    finally:
        # The job's end is the one per-collection boundary the batch has: a
        # staged batch is kept after a run (hash dedup makes a re-run cheap),
        # so without this the next upload's bars would start at the last
        # run's totals. Files still in flight are kept — they belong to
        # whatever asked for them next.
        get_preprocess_pool().forget_collection(state.physical)


job_manager = IngestJobManager(runner=_run_job)


def _cached_summary_payload(physical: str) -> dict[str, Any] | None:
    """Build the API payload for a collection's cached tree summary, or ``None``.

    The single source of the ``200`` body that both ``GET /summarize`` and the
    cache-hit branch of ``POST /summarize`` return, so the two can never drift
    into describing the same cached summary differently.

    ``rag.cached_collection_summary()`` is a pure read -- a KV lookup plus a
    revision/fingerprint compare. The ``_validation_payload`` merge below is
    not: with ``RESPONSE_VALIDATION_ENABLED`` on (the default) it runs the
    validation agent, which may call the text model. Callers must therefore
    treat this whole function as blocking IO -- it is why the GET handler is a
    plain ``def`` (FastAPI runs it in a worker thread) and why the POST hops
    through ``to_thread.run_sync``.

    A cached-but-blank summary is deliberately returned as a payload rather
    than folded into ``None``: reporting it as a miss would make the POST queue
    a rebuild for every collection that legitimately summarizes to nothing, and
    the SPA's bounded re-attach would then surface that benign case as a
    failure. Callers decide what an empty summary means.

    Args:
        physical (str): The resolved, owner-namespaced Qdrant collection.

    Returns:
        dict[str, Any] | None: The ``SummarizeOut`` body, or ``None`` when
        nothing is cached for this collection.
    """
    with rag.collection_scope(physical):
        data = rag.cached_collection_summary()
    if not isinstance(data, dict):
        return None
    summary = str(data.get("response") or "")
    sources = data.get("sources") if isinstance(data.get("sources"), list) else []
    summary_diagnostics = data.get("summary_diagnostics") if isinstance(data.get("summary_diagnostics"), dict) else None
    validation = _validation_payload(
        question=rag.summarize_prompt,
        answer=summary,
        sources=sources,
        summary_diagnostics=summary_diagnostics,
    )
    return {
        "summary": summary,
        "sources": sources,
        "summary_diagnostics": summary_diagnostics,
        **validation,
    }


def _record_summary_read(op: Operation, payload: dict[str, Any]) -> None:
    """Record a read of a collection's cached summary.

    The summary's sources are the ``query`` event's target. Reading runs the
    response validator, a model call over the summary and its sources, so
    that call is the event's ``ai_call`` child when it ran.

    Args:
        op (Operation): The read's open ``query`` operation.
        payload (dict[str, Any]): The summary payload being returned.
    """
    target = chunk_target(list(payload.get("sources") or []))
    op.record(target=target)
    if payload.get("validation_checked"):
        op.child(
            "ai_call",
            "summary.validate",
            target=target,
            recipient="inference:chat",
            ai=AiCall(model_alias=_chat_model_alias(), sources=list(target.ids)),
        )


@app.post("/summarize", response_model=None, tags=["Query"])
async def summarize(
    refresh: bool = Query(False),
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "summary.read", also=("modify", "ai_call"))),  # noqa: B008 — FastAPI dependency marker
) -> Response:
    """Serve the cached collection summary, or queue a rebuild job.

    A cache hit answers 200 with the stored payload. A miss -- or an explicit
    ``refresh=true`` -- queues a ``kind="summary"`` background job and answers
    202 with its ``job_id``; progress arrives on ``GET /ingest/jobs/events``
    (``summary_started`` / ``summary_progress`` / ``summary_completed``). A
    second call while a build is in flight answers 409 carrying the in-flight
    ``job_id``.

    Queuing requires an explicit ``collection``: ``_resolve_request_collection``
    falls back to the process-default active collection
    (``rag.qdrant_collection``) when ``collection`` is omitted, and that value
    may be a physical, owner-namespaced Qdrant name rather than the caller's
    logical one. A physical name must never be echoed into a job's
    ``logical_name`` snapshot or back to a client, and there is no reverse
    (physical -> logical) lookup available here to recover a clean logical
    name from the fallback -- so the queue path requires the caller to pass
    ``collection`` explicitly and 400s otherwise. The cache-read path has no
    such requirement: it only ever reads, never creates a job, so the
    process-default fallback is safe to use there.

    Args:
        refresh (bool): Force a rebuild even when a cached summary exists.
        collection (str | None): Caller's logical collection; owner-gated and
            scoped per request. Required (400 if omitted) whenever a build is
            queued; optional for a cache read, which falls back to the
            process-default active collection.
        principal (Principal): The resolved request principal.
        jobs (IngestJobManager): The shared job registry.
        op (Operation): The audited read; a queued build carries its context
            and records its own ``modify`` event when it ends.

    Returns:
        Response: 200 ``SummarizeOut`` JSON on a cache hit, 202 ``{"job_id"}``
        when a build was queued.

    Raises:
        HTTPException: 400/404 from collection resolution (also 400 when
            ``collection`` is omitted but a build must be queued); 409 when a
            summary job is already in flight for this collection.
    """
    physical = _resolve_request_collection(collection, principal)
    if not refresh:
        payload = await to_thread.run_sync(_cached_summary_payload, physical)
        if payload is not None:
            _record_summary_read(op, payload)
            return JSONResponse(payload)

    logical_name = (collection or "").strip()
    if not logical_name:
        raise HTTPException(
            status_code=400,
            detail="Collection name required to queue a summary build.",
        )
    state, created = await jobs.create_if_idle(
        owner=principal.effective_owner,
        logical_name=logical_name,
        physical=physical,
        kind="summary",
        audit=op.context,
    )
    if not created:
        raise HTTPException(
            status_code=409,
            detail={"message": "Summary generation already in progress.", "job_id": state.job_id},
        )
    return JSONResponse({"job_id": state.job_id}, status_code=202)


@app.get("/summarize", response_model=None, tags=["Query"])
def summarize_cached(
    collection: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 -- FastAPI dependency marker
    op: Operation = Depends(audited("query", "summary.read", also=("ai_call",))),  # noqa: B008 -- FastAPI dependency marker
) -> Response:
    """Serve the cached collection summary, or report that there is none.

    The read-only half of ``POST /summarize``: a hit answers 200 with the
    identical body (:func:`_cached_summary_payload` builds both), a miss
    answers 204, and nothing is ever queued.

    The distinction is carried by the HTTP method rather than by a flag on the
    POST because the SPA fires this automatically whenever the Summary tab is
    opened. A build is a minutes-long job of up to ``SUMMARY_MAX_LLM_CALLS``
    model calls, so a caller who forgot to pass some ``queue=false`` would
    start one by merely looking at a collection; a handler with no queue branch
    in it cannot.

    204 rather than 404 on a miss: ``_resolve_request_collection`` already
    spends 404 on "collection not owned / not found", and a client must be able
    to tell "you may not read this" from "there is nothing here yet".

    Declared ``def`` rather than ``async def`` on purpose -- building the
    payload is blocking IO (see :func:`_cached_summary_payload`), so FastAPI
    must run it in a worker thread instead of on the event loop.

    Args:
        collection (str | None): The caller's logical collection name.
            Optional: this path never creates a job, so the process-default
            fallback in ``_resolve_request_collection`` is safe here, unlike
            the POST's queue path which 400s without it.
        principal (Principal): The resolved request principal.
        op (Operation): The audited read; a miss returns nothing and records nothing.

    Returns:
        Response: 200 ``SummarizeOut`` JSON on a hit; 204 with no body on a miss.

    Raises:
        HTTPException: 400/404 from collection resolution.
    """
    payload = _cached_summary_payload(_resolve_request_collection(collection, principal))
    if payload is None:
        return Response(status_code=204)
    _record_summary_read(op, payload)
    return JSONResponse(payload)


@app.post("/ingest/upload", tags=["Ingestion"])
async def ingest_upload(
    request: Request,
    collection: str = Form(...),
    files: list[UploadFile] = File(...),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("collect", "ingest.upload", also=("ai_call",))),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Upload and stage files for a collection, streaming save progress as SSE events.

    Saves the file(s) to the collection's batch directory but does NOT ingest
    them — the caller runs one ingestion pass afterwards via
    ``/ingest/finalize``, which queues a server-owned job and takes the run's
    ``hybrid``/``ner``/``hate_speech`` options (this endpoint has none — it
    only writes bytes to disk). The SPA uploads a large selection as several
    batches so ingestion happens once over the whole staged directory instead
    of once per batch (re-initializing the pipeline's models per batch and
    hard-failing on any batch that happened to hold only reader-unsupported
    files, e.g. audio/video → ``NoSupportedFilesError``).

    Args:
        request (Request): The incoming request, used to resolve the principal.
        collection (str): The name of the collection to ingest into.
        files (list[UploadFile]): The list of files to upload.
        op (Operation): The audited ``collect`` operation, recorded once the
            batch is on disk and before ``upload_complete``; model calls the
            files start now are counted for the run that finalizes them.

    Returns:
        StreamingResponse: A streaming response that yields SSE events while
        the file(s) are saved to disk.

    Raises:
        HTTPException: If the collection name is missing or no files are provided.
        HTTPException: If an error occurs during file upload.
    """
    name = _require_collection_name(collection, context="upload")
    if not files:
        logger.error("HTTPException: At least one file is required for upload")
        raise HTTPException(status_code=400, detail="At least one file is required")

    # Ownership: the first uploader owns the logical name; resolve it to an
    # owner-namespaced physical collection so two users uploading the same
    # logical name keep separate Qdrant collections and source-file stores.
    principal = resolve_principal(request)
    physical = _register_collection(principal, name)
    op.container = name
    preprocess = load_ingestion_env().ingest_preprocess_on_upload
    op.criteria.update({"preprocess": preprocess})
    # Hashes of the files this request staged, for the batch's audit event.
    saved: list[str] = []

    # We use a persistent directory for uploads to support previewing files later.
    # The files are ingested into Qdrant and kept in the collection directory.

    async def event_stream() -> AsyncGenerator[str, None]:
        """Stream SSE events during the ingestion process.

        Returns:
            AsyncIterator[str]: A stream of Server-Sent Events (SSE) as strings.

        Yields:
            Iterator[AsyncIterator[str]]: A stream of SSE events during the ingestion process.
        """
        # Use the dedicated sources directory (sibling to Qdrant collections) to store uploaded files
        qdrant_src_dir = _resolve_qdrant_src_dir()
        batch_dir = qdrant_src_dir / physical
        batch_dir.mkdir(parents=True, exist_ok=True)

        yield _format_sse(
            "start",
            {
                "collection": name,
                "target_dir": str(batch_dir),
                "files": [f.filename for f in files],
            },
        )

        staged_bytes = 0
        swept: set[Path] = set()
        for upload in files:
            dest = _safe_relative_dest(batch_dir, upload.filename or "upload")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.parent not in swept:
                swept.add(dest.parent)
                await to_thread.run_sync(_clear_stale_partials, dest.parent)
            filename = str(dest.relative_to(batch_dir))
            # This attempt's own temp file, renamed onto the final name once
            # whole: a retry overlapping a stalled attempt cannot truncate it.
            partial_dest = _partial_path(dest)
            bytes_written = 0
            try:
                with partial_dest.open("xb") as buffer:
                    while True:
                        chunk = await upload.read(1024 * 1024)
                        if not chunk:
                            break
                        buffer.write(chunk)
                        bytes_written += len(chunk)
                        yield _format_sse(
                            "upload_progress",
                            {"filename": filename, "bytes_written": bytes_written},
                        )

                # Hashed before the rename, so the hash is of exactly the bytes
                # this attempt commits. Off the loop: hashing reads the whole
                # file back, so a large one stalls every other request — the
                # jobs SSE ping loop included — for as long as it takes.
                file_hash = await to_thread.run_sync(partial(compute_file_hash, partial_dest))
                os.replace(partial_dest, dest)
                staged_bytes += bytes_written
                saved.append(file_hash)
                if preprocess:
                    # The file's heavy stage (PDF layout/OCR, image caption,
                    # transcription) starts now, while the rest of the batch is
                    # still uploading; the finalize job joins it or finds it done.
                    # Its model calls count for that run (the staged meter), and
                    # its calls to Nextext state this upload's purpose.
                    try:
                        with metering(staged_meter(physical)), audit.forwarding_of(op.context):
                            submit_file(dest, physical, file_hash=file_hash)
                    except Exception as exc:
                        logger.warning("Preprocess submit skipped for '{}': {}", filename, exc)
                yield _format_sse(
                    "file_saved",
                    {
                        "filename": filename,
                        "file_hash": file_hash,
                        "path": str(dest),
                    },
                )
            except Exception as exc:
                logger.opt(exception=exc).error("Error saving uploaded file {}", filename)
                # What did land is staged: recorded, with the batch as failed.
                audit.settle_quietly(op, target=Target(kind="document", ids=saved, count=len(saved)))
                # `filename` travels as a structured field (client-supplied
                # name, echoed) so the SPA can validate it against its own
                # upload list before display; the message itself stays static.
                yield _format_sse(
                    "error",
                    {"message": "Failed to save file.", "code": "save_failed", "filename": filename},
                )
                return
            finally:
                # An error, a cancelled request or a closed stream: a temp file
                # not yet renamed is incomplete.
                with suppress(OSError):
                    partial_dest.unlink(missing_ok=True)

        # An upload that is never finalized creates no job, so without this
        # line it leaves no trace in the log at all. Per-file detail belongs
        # to the run-start banner, which knows the job id; this is only the
        # batch landing on disk.
        logger.info(
            "Upload batch staged | collection={!r} files={} bytes={}",
            name,
            len(files),
            format_bytes(staged_bytes),
        )
        try:
            op.record(
                target=Target(kind="document", ids=saved, count=len(saved)),
                criteria={"bytes": staged_bytes},
            )
        except audit.AUDIT_FAILURES:
            # The batch is not complete without its audit record.
            logger.exception("Audit event for an upload batch to '{}' could not be written", name)
            yield _format_sse("error", {"message": "Failed to save file.", "code": "save_failed"})
            return
        yield _format_sse(
            "upload_complete",
            {"collection": name, "files_saved": len(files)},
        )

    async def guarded_stream() -> AsyncIterator[str]:
        """Stream the upload, recording a batch the client abandoned mid-way.

        The inner stream is closed here, at once: left to the garbage collector,
        its cleanup of a cut-off attempt's temp file would run late.

        Yields:
            str: The upload's SSE frames.
        """
        frames = event_stream()
        try:
            async for frame in frames:
                yield frame
        finally:
            await frames.aclose()
            audit.settle_quietly(
                op, target=Target(kind="document", ids=saved, count=len(saved)), criteria={"incomplete": True}
            )

    return StreamingResponse(guarded_stream(), media_type="text/event-stream")


#: The finalize route's audit gate: the run it queues collects, and may also
#: call models, resolve entities and rebuild the summary and topics.
_FINALIZE_AUDIT = audited("collect", "ingest.run", also=("ai_call", "combine", "modify"))


@app.post("/ingest/finalize", status_code=202, tags=["Ingestion"])
async def ingest_finalize(
    payload: IngestFinalizeIn,
    request: Request,
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(_FINALIZE_AUDIT),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, str]:
    """Queue an ingest job over a collection's already-staged upload batches.

    The SPA uploads a large selection as several batches to ``/ingest/upload``
    (each saved but not ingested), then calls this once. Ingestion runs as a
    server-owned job: progress is consumed from ``GET /ingest/jobs/events``, so
    a browser reload no longer severs the run's only view.

    Args:
        payload (IngestFinalizeIn): Collection (logical name), run options,
            and the client's upload elapsed time, which anchors the run's
            duration at the moment the user started rather than here.
        request (Request): The incoming request, for principal resolution.
        jobs (IngestJobManager): The ingest job registry.
        op (Operation): The audit gate; the job carries its context and
            records the run's events when it ends.

    Returns:
        dict[str, str]: ``{"job_id": ...}``.

    Raises:
        HTTPException: 400 when the collection name is blank; 404 when the
            caller does not own it; 409 (detail carries the existing
            ``job_id``) when that collection already has a job in flight.
    """
    principal = resolve_principal(request)
    name = _require_collection_name(payload.collection, context="finalize")
    physical = _register_collection(principal, name)

    # create_if_idle() checks for an in-flight job and creates one only if
    # idle, atomically under one lock. A separate active_for() check followed
    # by a separate create() call would be a TOCTOU: two interleaved finalize
    # requests could both observe no in-flight job and both create one.
    state, created = await jobs.create_if_idle(
        owner=principal.effective_owner,
        logical_name=name,
        physical=physical,
        batch_dir=_resolve_qdrant_src_dir() / physical,
        hybrid=payload.hybrid,
        ner=payload.ner,
        hate_speech=payload.hate_speech,
        summary=payload.summary,
        topics=payload.topics,
        resolve=_auto_resolve_requested(payload.ner),
        upload_lead_s=(payload.upload_elapsed_ms or 0.0) / 1000.0,
        audit=op.context,
    )
    if not created:
        raise HTTPException(
            status_code=409,
            detail={"message": "Ingestion already in progress.", "job_id": state.job_id},
        )
    return {"job_id": state.job_id}


@app.post("/collections/{name}/extracts", response_model=None, tags=["Query"])
async def create_extract(
    name: str,
    payload: ExtractIn | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "extract.build")),  # noqa: B008 - FastAPI dependency marker
) -> Response:
    """Queue a written extract of a collection, or of one source in it.

    Rendering a whole collection reads every point and every stored thumbnail,
    so it runs as a background job like a summary rebuild. Progress arrives on
    ``GET /ingest/jobs/events`` as ``extract_started``/``extract_progress``/
    ``extract_completed``; the terminal frame carries the stored artifact.

    Args:
        name (str): The caller's logical collection name.
        payload (ExtractIn | None): Optional ``target`` naming one source,
            plus the appendix's case file and operator.
        principal (Principal): The resolved request principal.
        jobs (IngestJobManager): The shared job registry.
        op (Operation): The audit gate; the job records the ``disclose``
            event with this request's context once the archive is stored.

    Returns:
        Response: 202 ``{"job_id"}``.

    Raises:
        HTTPException: 404 when the collection is not owned; 409 when a build
            for this collection is already in flight.
    """
    physical = _require_owned_collection(name, principal)
    state, created = await jobs.create_if_idle(
        owner=principal.effective_owner,
        logical_name=name,
        physical=physical,
        kind="extract",
        target=(payload.target if payload else None),
        reference_number=(payload.reference_number if payload else None),
        operator=(payload.operator if payload else None),
        audit=op.context,
    )
    if not created:
        raise HTTPException(
            status_code=409,
            detail={"message": "An extract is already being built.", "job_id": state.job_id},
        )
    return JSONResponse({"job_id": state.job_id}, status_code=202)


@app.get("/collections/{name}/extracts", tags=["Query"])
def list_extracts(name: str, principal: Principal = Depends(resolve_principal)) -> dict[str, Any]:  # noqa: B008 - FastAPI dependency marker
    """List a collection's stored extracts, newest first.

    Read from the store rather than the job registry: jobs live in memory and
    finished ones are evicted, while the archives on disk outlive them.

    Args:
        name (str): The caller's logical collection name.
        principal (Principal): The resolved request principal.

    Returns:
        dict[str, Any]: ``{"extracts": [...]}``.
    """
    physical = _require_owned_collection(name, principal)
    return {"extracts": _extract_store().list(physical)}


@app.get("/collections/{name}/extracts/{extract_id}/download", tags=["Query"])
def download_extract(
    name: str,
    extract_id: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "extract.download")),  # noqa: B008 - FastAPI dependency marker
) -> FileResponse:
    """Download one stored extract bundle.

    Args:
        name (str): The caller's logical collection name.
        extract_id (str): The build's id.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``disclose`` operation.

    Returns:
        FileResponse: The ZIP archive.

    Raises:
        HTTPException: 404 when the collection is not owned, or the id is
            unknown or malformed.
    """
    physical = _require_owned_collection(name, principal)
    store = _extract_store()
    record = store.get(physical, extract_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Extract not found.")
    op.record(
        target=Target(kind="extract", ids=[extract_id], count=1),
        criteria={"source": record.get("target"), "counts": record.get("counts")},
        recipient="download:zip",
    )
    stem = str(record.get("filename") or f"{name}-extract.zip").removesuffix(".zip")
    return FileResponse(
        store.path(physical, extract_id),
        media_type="application/zip",
        headers=_download_headers(stem, "zip"),
    )


@app.delete("/collections/{name}/extracts/{extract_id}", tags=["Query"])
def delete_extract(
    name: str,
    extract_id: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("delete", "extract.delete")),  # noqa: B008 - FastAPI dependency marker
) -> dict[str, bool]:
    """Delete one stored extract.

    Args:
        name (str): The caller's logical collection name.
        extract_id (str): The build's id.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``delete`` operation.

    Returns:
        dict[str, bool]: ``{"ok": True}``.

    Raises:
        HTTPException: 404 when the collection is not owned or the id is unknown.
    """
    physical = _require_owned_collection(name, principal)
    if not _extract_store().delete(physical, extract_id):
        raise HTTPException(status_code=404, detail="Extract not found.")
    op.record(target=Target(kind="extract", ids=[extract_id], count=1))
    return {"ok": True}


def _require_topics_enabled() -> None:
    """Refuse every topics route while topics are switched off.

    Raises:
        HTTPException: 404 when ``TOPICS_ENABLED`` is false.
    """
    if not load_topics_env().enabled:
        raise HTTPException(status_code=404, detail="Topics are disabled.")


@app.post("/collections/{name}/topics", response_model=None, tags=["Query"])
async def create_topics(
    request: Request,
    name: str,
    payload: TopicsIn | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 - FastAPI dependency marker
) -> Response:
    """Queue a topics run over a collection.

    Progress arrives on ``GET /ingest/jobs/events`` as ``topics_started``/
    ``topics_progress``/``topics_completed``; a refusal completes the job as
    empty with a coded warning.

    Args:
        name (str): The caller's logical collection name.
        request (Request): The incoming request, for the audit gate. The job
            records the run's ``modify`` event with this request's context.
        payload (TopicsIn | None): The action, ``build`` when omitted.
        principal (Principal): The resolved request principal.
        jobs (IngestJobManager): The shared job registry.

    Returns:
        Response: 202 ``{"job_id"}``.

    Raises:
        HTTPException: 404 when topics are disabled or the collection is not
            owned; 400 for ``discover``/``align`` without a usable run; 409
            when a topics run for this collection is already in flight.
    """
    _require_topics_enabled()
    action = payload.action if payload is not None else "build"
    # Before the ownership gate, as on every audited route.
    op = audit.begin(request, principal, "modify", f"topics.{action}", also=("ai_call",))
    physical = _require_owned_collection(name, principal)
    if action != "build" and await jobs.active_for(principal.effective_owner, physical, "topics") is None:
        if await to_thread.run_sync(rag._active_topic_run, physical) is None:
            raise HTTPException(status_code=400, detail="Build topics first.")
    state, created = await jobs.create_if_idle(
        owner=principal.effective_owner,
        logical_name=name,
        physical=physical,
        kind="topics",
        action=action,
        topics_options=payload.options() if payload is not None else None,
        audit=op.context,
    )
    if not created:
        raise HTTPException(
            status_code=409,
            detail={"message": "A topics run is already in progress.", "job_id": state.job_id},
        )
    return JSONResponse({"job_id": state.job_id}, status_code=202)


@app.post("/sessions/question-runs", response_model=None, tags=["Sessions"])
async def create_question_run(
    request: Request,
    payload: QuestionRunIn,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 - FastAPI dependency marker
) -> Response:
    """Queue a question-list run: every line of a text file answered as a turn of one new chat.

    The server splits the text (:func:`~docint.utils.question_list.parse_question_lines`) and
    holds it to ``QUESTION_LIST_MAX_QUESTIONS`` and ``QUESTION_LIST_MAX_CHARS``, refusing a
    list over either rather than cutting it. The chat is created here, so the client can open
    it at once; the run fills it as each answer is stored. Progress arrives on
    ``GET /ingest/jobs/events`` as ``questions_started``/``questions_progress``/
    ``questions_completed``, the job's ``target`` naming the chat.

    Args:
        request (Request): The incoming request, for the audit gate. Each question records
            its ``query`` event with this request's context.
        payload (QuestionRunIn): The file's text and the run's settings.
        principal (Principal): The resolved request principal.
        jobs (IngestJobManager): The shared job registry.

    Returns:
        Response: 202 ``{"job_id", "session_id", "questions"}``.

    Raises:
        HTTPException: 404 when the collection is not owned; 422 with ``code`` ``empty``,
            ``too_many`` or ``too_long`` (and the ``limit``, and the first long question's
            ``index``); 409 with the in-flight ``job_id`` and ``session_id`` when a list is
            already running in this collection.
    """
    # Before the ownership gate, as on every audited route.
    op = audit.begin(request, principal, "query", "chat.questions", also=_CHAT_ALSO)
    physical = _require_owned_collection(payload.collection, principal)
    questions = parse_question_lines(payload.text)
    refusal = check_question_list(
        questions, max_questions=QUESTION_LIST.max_questions, max_chars=QUESTION_LIST.max_chars
    )
    if refusal is not None:
        raise HTTPException(
            status_code=422,
            detail={"code": refusal.code, "limit": refusal.limit, "index": refusal.index},
        )
    owner = principal.effective_owner
    session_id = str(uuid.uuid4())
    await to_thread.run_sync(_open_run_session, session_id, owner, physical)
    state, created = await jobs.create_if_idle(
        owner=owner,
        logical_name=payload.collection,
        physical=physical,
        kind="questions",
        target=session_id,
        payload=QuestionRun(
            questions=tuple(questions),
            metadata_filters=tuple(payload.metadata_filters),
            retrieval_target=payload.retrieval_target,
            reasoning=payload.reasoning,
        ),
        audit=op.context,
    )
    if not created:
        await to_thread.run_sync(_drop_empty_run_session, session_id, owner)
        raise HTTPException(
            status_code=409,
            detail={
                "message": "A question list is already running in this collection.",
                "job_id": state.job_id,
                "session_id": state.target,
            },
        )
    return JSONResponse(
        {"job_id": state.job_id, "session_id": session_id, "questions": len(questions)}, status_code=202
    )


@app.get("/collections/{name}/topics", response_model=None, tags=["Query"])
def get_topics(
    name: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("query", "topics.overview")),  # noqa: B008 - FastAPI dependency marker
) -> Response | dict[str, Any]:
    """Describe a collection's topics: the run, its coverage and its topics by size.

    Audited because a topic's label, keywords and summary are drawn from its passages.

    Args:
        name (str): The caller's logical collection name.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        Response | dict[str, Any]: 200 with the overview, or 204 when the
            collection has no usable run.

    Raises:
        HTTPException: 404 when topics are disabled or the collection is not
            owned; 500 when the read fails.
    """
    _require_topics_enabled()
    physical = _require_owned_collection(name, principal)
    try:
        overview = rag.topics_overview(physical)
    except Exception as e:
        logger.exception("Reading the topics of '{}' failed", name)
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if overview is None:
        return Response(status_code=204)
    op.record(target=topic_target(list(overview.get("topics") or [])), criteria={"run_id": overview.get("run_id")})
    return overview


@app.get("/collections/{name}/topics/tuning", response_model=None, tags=["Query"])
def get_topics_tuning(
    name: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("query", "topics.tuning")),  # noqa: B008 - FastAPI dependency marker
) -> Response | dict[str, Any]:
    """Describe what fine-tuning a collection's topics starts from.

    The run's own topics before any reduction, the tree a reduction follows and
    the labels already written for groups, so a client can preview a reduction
    without asking again. Audited because the labels are drawn from passages.

    Args:
        name (str): The caller's logical collection name.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        Response | dict[str, Any]: 200 with the tuning view, or 204 when the
            collection has no usable run.

    Raises:
        HTTPException: 404 when topics are disabled or the collection is not
            owned; 500 when the read fails.
    """
    _require_topics_enabled()
    physical = _require_owned_collection(name, principal)
    try:
        tuning = rag.topics_tuning(physical)
    except Exception as e:
        logger.exception("Reading the topics tuning of '{}' failed", name)
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if tuning is None:
        return Response(status_code=204)
    op.record(target=topic_target(list(tuning.get("leaves") or [])), criteria={"run_id": tuning.get("run_id")})
    return tuning


@app.get("/collections/{name}/topics/{topic_id}/evidence", tags=["Query"])
def get_topic_evidence(
    name: str,
    topic_id: int,
    limit: int = Query(default=5, ge=1, le=20),
    run_id: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("query", "topics.evidence")),  # noqa: B008 - FastAPI dependency marker
) -> dict[str, Any]:
    """Return a topic's passages nearest its centre.

    Args:
        name (str): The caller's logical collection name.
        topic_id (int): Topic id.
        limit (int): Most passages (1-20).
        run_id (str | None): Expected active run; a mismatch returns 404.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the passages are its target.

    Returns:
        dict[str, Any]: ``{"topic", "sources"}``.

    Raises:
        HTTPException: 404 when topics are disabled, the collection is not
            owned, or the topic is unknown; 500 when the read fails.
    """
    _require_topics_enabled()
    physical = _require_owned_collection(name, principal)
    try:
        sources = rag.topic_evidence(physical, topic_id, limit=limit, run_id=run_id)
    except Exception as e:
        logger.exception("Reading the evidence of topic {} of '{}' failed", topic_id, name)
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if sources is None:
        raise HTTPException(status_code=404, detail="Topic not found.")
    op.record(target=chunk_target(sources), criteria={"topic_id": topic_id, "run_id": run_id, "limit": limit})
    return {"topic": topic_id, "sources": sources}


@app.get("/collections/{name}/topics/{topic_id}/documents", tags=["Query"])
def get_topic_documents(
    name: str,
    topic_id: int,
    limit: int = Query(default=50, ge=1, le=500),
    run_id: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("query", "topics.documents")),  # noqa: B008 - FastAPI dependency marker
) -> dict[str, Any]:
    """Count a topic's passages per source file.

    Args:
        name (str): The caller's logical collection name.
        topic_id (int): Topic id.
        limit (int): Most files (1-500).
        run_id (str | None): Expected active run; a mismatch returns 404.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the files are its target.

    Returns:
        dict[str, Any]: ``{"documents", "more"}``.

    Raises:
        HTTPException: 404 when topics are disabled, the collection is not
            owned, or the topic is unknown; 500 when the read fails.
    """
    _require_topics_enabled()
    physical = _require_owned_collection(name, principal)
    try:
        result = rag.topic_documents(physical, topic_id, limit=limit, run_id=run_id)
    except Exception as e:
        logger.exception("Reading the documents of topic {} of '{}' failed", topic_id, name)
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if result is None:
        raise HTTPException(status_code=404, detail="Topic not found.")
    op.record(
        target=document_target(list(result.get("documents") or [])),
        criteria={"topic_id": topic_id, "run_id": run_id, "limit": limit},
    )
    return result


@app.get("/collections/{name}/topics/{topic_id}/chunks", tags=["Query"])
def get_topic_chunks(
    name: str,
    topic_id: int,
    cursor: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    run_id: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("query", "topics.chunks")),  # noqa: B008 - FastAPI dependency marker
) -> dict[str, Any]:
    """Read one page of a topic's passages.

    Args:
        name (str): The caller's logical collection name.
        topic_id (int): Topic id.
        cursor (str | None): The previous page's ``next_cursor``.
        limit (int): Page size (1-200).
        run_id (str | None): Expected active run; a mismatch returns 404.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation; the passages are its target.

    Returns:
        dict[str, Any]: ``{"items", "next_cursor"}``.

    Raises:
        HTTPException: 404 when topics are disabled, the collection is not
            owned, or the topic is unknown; 400 for a malformed cursor; 500
            when the read fails.
    """
    _require_topics_enabled()
    physical = _require_owned_collection(name, principal)
    try:
        page = rag.topic_chunks(physical, topic_id, cursor=cursor, limit=limit, run_id=run_id)
    except InvalidCursorError as e:
        raise HTTPException(status_code=400, detail="Invalid request.") from e
    except Exception as e:
        logger.exception("Reading the passages of topic {} of '{}' failed", topic_id, name)
        raise HTTPException(status_code=500, detail="Request failed.") from e
    if page is None:
        raise HTTPException(status_code=404, detail="Topic not found.")
    op.record(
        target=chunk_target(list(page.get("items") or [])),
        criteria={"topic_id": topic_id, "run_id": run_id, "limit": limit, "page": cursor is not None},
    )
    return page


def _owned_report_meta(report_id: int, owner: str) -> dict[str, Any]:
    """Return an owned report's identity, or raise 404.

    Args:
        report_id (int): The report id.
        owner (str): The effective owner.

    Returns:
        dict[str, Any]: The report's ``id``, ``title``, ``collection_name``,
            ``created_at`` and ``updated_at``.

    Raises:
        HTTPException: 404 when the report is missing or owned by another principal.
    """
    meta = rag.ensure_report_manager().get_report_meta(report_id, owner)
    if meta is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return meta


def _report_pdf_preflight(report_id: int, owner: str) -> dict[str, Any]:
    """Gate a render request, count it as collection activity, and check the engine.

    Runs off the event loop: the first engine load initialises Pango and its fonts.

    Args:
        report_id (int): The report id.
        owner (str): The effective owner.

    Returns:
        dict[str, Any]: The report's identity.

    Raises:
        HTTPException: 404 for a report the caller does not own; 503 when the
            PDF engine is not installed, before a job that cannot run is queued.
    """
    meta = _owned_report_meta(report_id, owner)
    if not pdf_engine_available():
        raise HTTPException(status_code=503, detail="PDF export is not available.")
    return meta


@app.post("/reports/{report_id}/pdf", response_model=None, tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
async def queue_report_pdf(
    report_id: int,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "report.pdf_render")),  # noqa: B008 - FastAPI dependency marker
) -> Response:
    """Queue a render of a report's PDF as a background job.

    A long report takes minutes to paginate, longer than the gateway waits on
    one request. The render runs in the render slot collection extracts use;
    progress arrives on ``GET /ingest/jobs/events`` as ``report_pdf_started``/
    ``report_pdf_progress``/``report_pdf_completed``, and the PDF is fetched
    from ``GET /reports/{report_id}/pdf`` once stored.

    Args:
        report_id (int): The report id.
        principal (Principal): The resolved request principal.
        jobs (IngestJobManager): The shared job registry.
        op (Operation): The audit gate; the render job records the
            ``disclose`` event with this request's context.

    Returns:
        Response: 202 ``{"job_id"}``.

    Raises:
        HTTPException: 404 when the report is not owned; 409 carrying the
            in-flight ``job_id`` when this report is already rendering; 503
            when the PDF engine is not installed.
    """
    owner = principal.effective_owner
    meta = await to_thread.run_sync(_report_pdf_preflight, report_id, owner)
    state, created = await jobs.create_if_idle(
        owner=owner,
        logical_name=str(meta.get("collection_name") or ""),
        physical=_report_pdf_key(meta),
        kind="report_pdf",
        target=str(report_id),
        audit=op.context,
    )
    if not created:
        raise HTTPException(
            status_code=409,
            detail={"message": "A PDF of this report is already being rendered.", "job_id": state.job_id},
        )
    return JSONResponse({"job_id": state.job_id}, status_code=202)


@app.get("/reports/{report_id}/pdf", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
def download_report_pdf(
    report_id: int,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "report.pdf_download")),  # noqa: B008 - FastAPI dependency marker
) -> FileResponse:
    """Download a report's newest rendered PDF.

    Args:
        report_id (int): The report id.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``disclose`` operation.

    Returns:
        FileResponse: The PDF, named as it was when it rendered.

    Raises:
        HTTPException: 404 when the report is not owned or has no rendered PDF.
    """
    owner = principal.effective_owner
    meta = _owned_report_meta(report_id, owner)
    store = _report_pdf_store()
    record = store.get(report_id, str(meta["created_at"]))
    if record is None:
        raise HTTPException(status_code=404, detail="No rendered PDF.")
    op.record(
        target=Target(kind="report", ids=[str(report_id)], count=1),
        criteria={"pages": record.get("pages"), "rendered_at": record.get("created_at")},
        recipient="download:pdf",
    )
    return FileResponse(
        store.path(report_id, str(meta["created_at"])),
        media_type="application/pdf",
        headers=_download_headers(record["filename"].removesuffix(".pdf"), "pdf"),
    )


@app.get("/reports/{report_id}/pdf/status", tags=["Reports"], dependencies=_REPORT_IN_COLLECTION)
async def report_pdf_status(
    report_id: int,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 - FastAPI dependency marker
) -> dict[str, Any]:
    """Report a PDF's render job and stored file, as the Report tab shows them.

    Read from the store as well as the registry: jobs live in memory and
    finished ones are evicted, while a stored PDF outlives them. A queued job
    emits no frames until the render slot frees, so this is the only place a
    client learns that a render is waiting.

    Args:
        report_id (int): The report id.
        principal (Principal): The resolved request principal.
        jobs (IngestJobManager): The shared job registry.

    Returns:
        dict[str, Any]: ``{"job": <newest render job snapshot> | None,
            "pdf": <stored record plus "current"> | None}`` — ``current`` is
            whether the report is unchanged since the PDF rendered.

    Raises:
        HTTPException: 404 when the report is not owned.
    """
    owner = principal.effective_owner
    meta = await to_thread.run_sync(_owned_report_meta, report_id, owner)
    key = _report_pdf_key(meta)
    job = next((state for state in await jobs.list_for_owner(owner) if state.physical == key), None)
    # Keep completion older than the file read, even if the render finishes during that read.
    snapshot = job.snapshot() if job is not None else None
    record = await to_thread.run_sync(_report_pdf_store().get, report_id, str(meta["created_at"]))
    pdf = None if record is None else {**record, "current": record["report_updated_at"] == meta["updated_at"]}
    return {"job": snapshot, "pdf": pdf}


@app.get("/collections/{name}/sources/{source_id}/extract.{fmt}", response_model=None, tags=["Query"])
async def export_source_extract(
    name: str,
    source_id: str,
    fmt: Literal["md", "pdf", "zip"],
    reference_number: str | None = None,
    operator: str | None = None,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 - FastAPI dependency marker
    op: Operation = Depends(audited("disclose", "extract.source")),  # noqa: B008 - FastAPI dependency marker
) -> Response:
    """Render one source's extract and return it immediately.

    ``source_id`` is whichever identity the caller had: a document's file hash,
    a media file's content hash, an image id or a posting uuid. A postings
    table is the one shape that is not small - its file hash expands to every
    posting recorded in it - so an oversize target is refused with 413 and the
    caller is expected to queue a job rather than receive a truncated bundle.

    Args:
        name (str): The caller's logical collection name.
        source_id (str): The source to render.
        fmt (Literal["md", "pdf", "zip"]): Output format.
        reference_number (str | None): Case file the appendix is filed under.
        operator (str | None): Who asked for it.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``disclose`` operation.

    Returns:
        Response: The rendered document.

    Raises:
        HTTPException: 404 when the collection is not owned or the source is
            unknown; 413 above ``EXTRACT_SYNC_MAX_UNITS``; 503 when the PDF
            engine is unavailable.
    """
    physical = _require_owned_collection(name, principal)
    units = await to_thread.run_sync(_gather_units, physical, source_id)
    if not units:
        raise HTTPException(status_code=404, detail="Source not found.")

    cfg = load_extract_env()
    if len(units) > cfg.sync_max_units:
        raise HTTPException(
            status_code=413,
            detail={
                "message": "This source is too large to render on the request; queue an extract instead.",
                "units": len(units),
            },
        )

    try:
        body, media_type = await to_thread.run_sync(
            partial(
                build_single,
                units,
                fmt,
                collection=name,
                now=datetime.now(tz=UTC),
                pdf=html_to_pdf,
                reference_number=reference_number,
                operator=operator,
            )
        )
    except PdfEngineUnavailableError as exc:
        logger.exception("PDF export engine unavailable")
        raise HTTPException(status_code=503, detail="PDF export is not available.") from exc
    op.record(
        target=unit_target(units),
        criteria={"source": source_id, "reference_number": reference_number, "operator": operator},
        recipient=f"download:{fmt}",
    )
    return Response(content=body, media_type=media_type, headers=_download_headers(f"{name}-{source_id[:12]}", fmt))


@app.get("/ingest/staged", tags=["Ingestion"], response_model=StagedBatchOut)
async def staged_batch(request: Request, collection: str, include_entries: bool = True) -> StagedBatchOut:
    """Report the files staged for a collection and the preprocessing still running.

    This is how a run that lost its client becomes visible again. The upload
    stages files and ``POST /ingest/finalize`` queues the job, so a browser
    that dies in between leaves bytes on disk that no job, and therefore no
    screen, accounts for. The staged names come back with the counts so the
    client can finish the interrupted upload instead of re-sending it whole:
    a page cannot re-read the user's files after a reload, but it can skip
    every file that already arrived once the folder is picked again.

    Args:
        request (Request): The incoming request, for principal resolution.
        collection (str): The caller's logical collection name.
        include_entries (bool): Whether to list the staged names. A client
            polling the preprocessing tally wants the counts alone — the names
            are several hundred kilobytes for a folder-sized batch, and only a
            re-picked folder has any use for them.

    Returns:
        StagedBatchOut: File count, total bytes, cut-off transfers, the
        staged relative paths, and the pool's own counts.

    Raises:
        HTTPException: 400 for a blank or unusable name; 404 when the caller
            does not own the collection.
    """
    principal = resolve_principal(request)
    name = _require_collection_name(collection, context="staged")
    physical = _require_owned_collection(name, principal)
    batch_dir = _resolve_qdrant_src_dir() / physical
    inventory = await to_thread.run_sync(describe_inputs, batch_dir, STAGED_NAME_LIMIT if include_entries else 0)
    pool = get_preprocess_pool()
    running, queued = pool.inflight(physical)
    return StagedBatchOut(
        collection=name,
        files=inventory.total_files,
        bytes=inventory.total_bytes,
        partial=inventory.partial,
        entries=[StagedFileOut(name=f.name, bytes=f.size_bytes) for f in inventory.files],
        entries_truncated=inventory.omitted > 0,
        preprocess=StagedPreprocessOut(
            running=running,
            queued=queued,
            stages=[
                StagedStageOut(stage=s.stage, done=s.done, total=s.total, failed=s.failed)
                for s in pool.progress.snapshot(physical)
            ],
        ),
    )


@app.get("/ingest/jobs", tags=["Ingestion"])
async def list_ingest_jobs(
    request: Request,
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, list[dict[str, Any]]]:
    """List the caller's ingest jobs, newest first.

    Not called by the SPA — reload re-discovery goes through the persisted
    ``activeJobId`` plus the SSE replay instead (see ``GET /ingest/jobs/events``).
    Available for other/future clients that want to enumerate a caller's jobs.

    Args:
        request (Request): The incoming request, for principal resolution.
        jobs (IngestJobManager): The ingest job registry.

    Returns:
        dict[str, list[dict[str, Any]]]: ``{"jobs": [snapshot, ...]}``.
    """
    principal = resolve_principal(request)
    states = await jobs.list_for_owner(principal.effective_owner)
    return {"jobs": [s.snapshot() for s in states]}


# NB: declared BEFORE /ingest/jobs/{job_id}. FastAPI matches routes in
# declaration order, so the reverse order parses "events" as a job id.
@app.get("/ingest/jobs/events", tags=["Ingestion"])
async def ingest_job_events(
    request: Request,
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
) -> StreamingResponse:
    """Stream SSE events for every job the caller owns, over one connection.

    Replays each job's collapsed history on connect, so a client that
    reconnects mid-run resumes the live view instead of waiting for the next
    frame.

    Args:
        request (Request): The incoming request, for principal resolution.
        jobs (IngestJobManager): The ingest job registry.

    Returns:
        StreamingResponse: ``text/event-stream`` of tagged job frames.
    """
    principal = resolve_principal(request)
    return StreamingResponse(
        jobs.subscribe_owner(principal.effective_owner),
        media_type="text/event-stream",
    )


@app.get("/ingest/jobs/{job_id}", tags=["Ingestion"])
async def get_ingest_job(
    job_id: str,
    request: Request,
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Return a point-in-time snapshot of one owned job.

    Args:
        job_id (str): Job identifier.
        request (Request): The incoming request, for principal resolution.
        jobs (IngestJobManager): The ingest job registry.

    Returns:
        dict[str, Any]: The job snapshot.

    Raises:
        HTTPException: 404 when unknown or owned by someone else — the two are
            deliberately indistinguishable so existence never leaks.
    """
    principal = resolve_principal(request)
    state = await jobs.get(job_id, principal.effective_owner)
    if state is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return state.snapshot()


@app.post("/ingest/jobs/{job_id}/cancel", status_code=202, tags=["Ingestion"])
async def cancel_ingest_job(
    job_id: str,
    request: Request,
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool]:
    """Ask a running job to stop, and drop the preprocessing queued behind it.

    Cooperative and therefore not instant. A worker thread cannot be killed,
    so the run stops at its next progress checkpoint — per chunk while
    enriching, per docstore batch while persisting, per file on the PDF lane,
    per clip on the media lane. One in-flight model call finishes first, which
    for a Nextext clip can be minutes. The job's own preprocessing tasks that
    have not started yet are cancelled outright, which on a large batch is the
    bulk of the remaining work.

    202 rather than 200: what comes back is an accepted request, not a stopped
    job. Clients watch for the terminal ``ingestion_cancelled`` frame.

    Args:
        job_id (str): Job identifier.
        request (Request): The incoming request, for principal resolution.
        jobs (IngestJobManager): The ingest job registry.

    Returns:
        dict[str, bool]: ``{"ok": True}``.

    Raises:
        HTTPException: 404 when unknown or cross-owner; 409 when the job has
            already finished, so there is nothing to stop.
    """
    principal = resolve_principal(request)
    state = await jobs.get(job_id, principal.effective_owner)
    if state is None:
        raise HTTPException(status_code=404, detail="Job not found")
    cancelled = await jobs.request_cancel(job_id, principal.effective_owner)
    if cancelled is None:
        raise HTTPException(status_code=409, detail="Job has already finished")
    # Upload-time preprocessing belongs to an ingest; another kind's stop must not take it.
    dropped = get_preprocess_pool().cancel_collection(cancelled.physical) if cancelled.kind == "ingest" else 0
    logger.info(
        "{} job cancel requested | job_id={} collection={!r} preprocess_dropped={}",
        cancelled.kind.capitalize(),
        job_id,
        cancelled.logical_name,
        dropped,
    )
    return {"ok": True}


@app.delete("/ingest/jobs/{job_id}", tags=["Ingestion"])
async def delete_ingest_job(
    job_id: str,
    request: Request,
    jobs: IngestJobManager = Depends(get_job_manager),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, bool]:
    """Dismiss a finished job from the registry.

    Args:
        job_id (str): Job identifier.
        request (Request): The incoming request, for principal resolution.
        jobs (IngestJobManager): The ingest job registry.

    Returns:
        dict[str, bool]: ``{"ok": True}``.

    Raises:
        HTTPException: 404 when unknown or cross-owner; 409 while the job is
            still running — the worker thread cannot be killed, so a dismissed
            running job would keep writing unobserved.
    """
    principal = resolve_principal(request)
    state = await jobs.get(job_id, principal.effective_owner)
    if state is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if state.status in (JobStatus.QUEUED, JobStatus.RUNNING):
        raise HTTPException(status_code=409, detail="Job is still running")
    await jobs.remove(job_id, principal.effective_owner)
    return {"ok": True}


@app.get("/sources/preview", tags=["Sources"])
def preview_source(
    collection: str,
    file_hash: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "source.preview")),  # noqa: B008 — FastAPI dependency marker
) -> FileResponse:
    """Serve a previously ingested source file resolved under the caller's effective owner.

    ``collection`` is the caller's *logical* name; it is resolved to its
    owner-namespaced physical collection under ``principal.effective_owner``
    before the source store is touched (404 when that owner does not own it).
    This both prevents previewing a file outside the caller's effective-owner
    scope and makes previews resolve under the correct physical path for
    namespaced users — including an admin previewing a foreign owner's file
    via the ``owner`` query param.

    Args:
        collection (str): The caller's logical collection name.
        file_hash (str): The hash of the file to preview.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation.

    Returns:
        FileResponse: A response containing the requested file.

    Raises:
        HTTPException: 404 when the caller does not own the collection or the
            file cannot be found.
    """
    physical = _require_owned_collection(collection, principal)
    path = _resolve_source_file_path(physical, file_hash)
    if path is None:
        raise HTTPException(status_code=404, detail="File not found")
    op.record(target=Target(kind="document", ids=[file_hash], count=1))
    # Browsers refuse to *display* text/markdown and text/csv — they hand both
    # to the download manager, in a tab and in the preview dialog's iframe
    # alike. This endpoint exists to show a source, so serve those as plain
    # text; downloads go through the session-ZIP endpoint.
    if path.suffix.lower() in {".md", ".csv"}:
        return FileResponse(path, media_type="text/plain; charset=utf-8")
    return FileResponse(path)


@app.get("/sources/thumbnail", tags=["Sources"])
def source_thumbnail(
    collection: str,
    image_id: str,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("query", "source.thumbnail")),  # noqa: B008 — FastAPI dependency marker
) -> Response:
    """Serve the picture behind an image finding, addressed by the image itself.

    ``/sources/preview`` serves the file a finding came from, and for a video
    keyframe or a PDF figure that is the clip or the document — nothing an
    ``<img>`` can show. This route answers with the stored thumbnail on the
    ``_images`` companion instead, which every kind of image point carries
    and which is the only copy of a keyframe's pixels. A point stored before
    thumbnails existed falls back to its own image file, never to a clip or
    a document.

    Args:
        collection (str): The caller's logical collection name.
        image_id (str): The image's content hash.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``query`` operation, recorded before
            either form of the picture is returned.

    Returns:
        Response: The thumbnail, or the image file it would have been made from.

    Raises:
        HTTPException: 404 when the caller does not own the collection or the
            image has no picture to show.
    """
    physical = _require_owned_collection(collection, principal)
    thumbnail: Response | None = None
    try:
        points, _ = rag.qdrant_client.scroll(
            collection_name=rag._image_collection_name(physical),
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="image_id", match=models.MatchValue(value=image_id))]
            ),
            limit=1,
            with_payload=["thumbnail_b64", "thumbnail_mime"],
            with_vectors=False,
        )
        payload = (points[0].payload or {}) if points else {}
        stored = payload.get("thumbnail_b64")
        if isinstance(stored, str) and stored:
            mime = str(payload.get("thumbnail_mime") or "")
            thumbnail = Response(
                base64.b64decode(stored, validate=True), media_type=mime if mime.startswith("image/") else "image/jpeg"
            )
    except Exception as exc:
        logger.warning("Stored thumbnail of image '{}' unavailable: {}", image_id, exc)
    if thumbnail is not None:
        op.record(target=Target(kind="image", ids=[image_id], count=1), criteria={"stored_thumbnail": True})
        return thumbnail
    path = _resolve_source_file_path(physical, image_id)
    if path is None or not (mimetypes.guess_type(path.name)[0] or "").startswith("image/"):
        raise HTTPException(status_code=404, detail="Image not found")
    op.record(target=Target(kind="image", ids=[image_id], count=1), criteria={"stored_thumbnail": False})
    return FileResponse(path)


@app.post("/translate", tags=["Translate"])
def translate_text(
    payload: TranslateIn,
    principal: Principal = Depends(resolve_principal),  # noqa: B008 — FastAPI dependency marker
    op: Operation = Depends(audited("ai_call", "translate.snippet")),  # noqa: B008 — FastAPI dependency marker
) -> dict[str, Any]:
    """Translate a client-supplied snippet into the operator's locale.

    Authenticated for consistency, but not collection-scoped: it translates text
    the caller already holds, so there is no store re-fetch. Its cache is kept
    per user (``cache_scope``), so a fast cached answer never tells the caller
    that another user sent the same text.
    Fail-soft — a transport error returns ``ok: false`` with the original shape.
    Text already in the operator's locale returns ``ok: true`` with
    ``same_language: true`` and no translation.

    The snippet still goes to the chat model, so the call is an ``ai_call``:
    by the snippet's length and hash, never its text.

    Args:
        payload (TranslateIn): The snippet to translate.
        principal (Principal): The resolved request principal.
        op (Operation): The audited ``ai_call`` operation.

    Returns:
        dict[str, Any]: ``{ok, translation, model, target_lang, error, same_language}``.
    """
    with metering() as meter:
        result = translate(payload.text)
    op.record(
        target=Target(kind="text", count=1),
        criteria={
            "text_sha256": sha256_text(payload.text),
            "chars": len(payload.text),
            "target_lang": result.target_lang,
            "same_language": result.same_language,
            # A cached translation sent nothing to the model this time.
            "cached": not meter,
        },
        recipient="inference:chat",
        ai=AiCall(
            model_alias=str(result.model or "unknown"),
            output_sha256=sha256_text(result.translation) if result.translation else None,
        ),
        outcome="ok" if result.ok else "error",
    )
    return {
        "ok": result.ok,
        "translation": result.translation,
        "model": result.model,
        "target_lang": result.target_lang,
        "error": result.error,
        "same_language": result.same_language,
    }
