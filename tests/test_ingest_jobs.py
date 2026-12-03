"""Unit tests for the in-memory ingest job registry."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _pytest.logging import LogCaptureFixture

import docint.core.jobs as jobs_module
from docint.core.jobs import (
    MAX_UPLOAD_LEAD_S,
    TERMINAL_STATUSES,
    IngestJobManager,
    IngestJobState,
    JobStatus,
    _clamp_lead,
    format_sse,
)
from docint.utils.logfmt import ProgressLogThrottle, describe_inputs


def _state() -> IngestJobState:
    return IngestJobState(
        job_id="job-1",
        owner="alice",
        logical_name="mydocs",
        physical="u000000000000__mydocs",
        batch_dir=Path("/nonexistent/batch"),
        hybrid=True,
        ner=None,
        hate_speech=None,
        resolve=False,
    )


def _events(frames: list[str]) -> list[str]:
    return [line[len("event: ") :] for f in frames for line in f.splitlines() if line.startswith("event: ")]


def _data_of(frame: str) -> dict[str, Any]:
    """Return one SSE frame's decoded payload."""
    for line in frame.splitlines():
        if line.startswith("data: "):
            return json.loads(line[len("data: ") :])
    raise AssertionError(f"frame carries no data line: {frame!r}")


def test_history_keeps_only_the_latest_progress_frame() -> None:
    """Test that history collapses progress frames to the latest only."""
    state = _state()
    state.record("ingestion_started", format_sse("ingestion_started", {"collection": "mydocs"}))
    for i in range(1, 501):
        state.record("ingestion_progress", format_sse("ingestion_progress", {"message": f"chunk {i}"}))

    assert _events(state.history()) == ["ingestion_started", "ingestion_progress"]
    assert "chunk 500" in state.history()[-1]


def test_history_keeps_every_warning() -> None:
    """Test that all warning frames are retained in history."""
    state = _state()
    state.record("ingestion_started", format_sse("ingestion_started", {"collection": "mydocs"}))
    state.record("warning", format_sse("warning", {"message": "first"}))
    state.record("ingestion_progress", format_sse("ingestion_progress", {"message": "working"}))
    state.record("warning", format_sse("warning", {"message": "second"}))

    assert _events(state.history()) == [
        "ingestion_started",
        "warning",
        "warning",
        "ingestion_progress",
    ]


def test_history_ends_with_the_terminal_frame() -> None:
    """Test that terminal frames always appear at the end of history."""
    state = _state()
    state.record("ingestion_started", format_sse("ingestion_started", {"collection": "mydocs"}))
    state.record("ingestion_progress", format_sse("ingestion_progress", {"message": "working"}))
    state.record("ingestion_complete", format_sse("ingestion_complete", {"collection": "mydocs"}))

    assert _events(state.history())[-1] == "ingestion_complete"


def test_record_tracks_latest_message() -> None:
    """Test that record method extracts and updates message from frames."""
    state = _state()
    state.record("ingestion_progress", format_sse("ingestion_progress", {"message": "working"}))
    assert state.message == "working"


def test_snapshot_is_json_serializable() -> None:
    """Test that snapshot produces JSON-serializable output without physical name."""
    state = _state()
    state.status = JobStatus.RUNNING
    payload = json.loads(json.dumps(state.snapshot()))
    assert payload["job_id"] == "job-1"
    assert payload["collection"] == "mydocs"
    assert payload["status"] == "running"
    # The physical (owner-namespaced) name is internal and must never be echoed.
    assert "u000000000000__mydocs" not in json.dumps(payload)


@pytest.fixture
def anyio_backend() -> str:
    """Run the async tests on asyncio only (trio is not a dependency)."""
    return "asyncio"


def _noop_runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
    push("ingestion_progress", {"message": "working"})
    return {"empty": False, "resolution": None}


async def _create(manager: IngestJobManager, *, owner: str = "alice", physical: str = "p1") -> IngestJobState:
    return await manager.create(
        owner=owner,
        logical_name="mydocs",
        physical=physical,
        batch_dir=Path("/nonexistent/batch"),
        hybrid=True,
        ner=None,
        hate_speech=None,
        resolve=False,
    )


async def _drain(manager: IngestJobManager, state: IngestJobState) -> None:
    """Wait for a job to reach a terminal status."""
    for _ in range(200):
        if state.status in TERMINAL_STATUSES:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"job did not finish; status={state.status}")


@pytest.mark.anyio
async def test_worker_runs_to_completion_with_no_subscriber() -> None:
    """The bug this replaces: work was abandoned when nobody was attached."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)
    await _drain(manager, state)

    assert state.status is JobStatus.COMPLETED
    assert state.message == "working"
    assert state.finished_at is not None
    await manager.stop()


@pytest.mark.anyio
async def test_completed_job_logs_how_long_the_whole_run_took(
    loguru_caplog_info: LogCaptureFixture,
) -> None:
    """The job's terminal line reports the run an operator waited for.

    The window logged here is the one ``snapshot()`` reports and the one the
    SPA's ingest card freezes on. Timing any single stage instead — the
    pipeline call alone, say — logs a number roughly half the card's, which
    is the mismatch this pins.
    """
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)
    await _drain(manager, state)

    completed = [r for r in loguru_caplog_info.messages if "Ingest job completed" in r]
    assert completed, f"no completion line logged; got {loguru_caplog_info.messages}"
    assert re.search(rf"job_id={state.job_id} .*duration=\d{{2}}:\d{{2}} ", completed[-1]), completed[-1]
    await manager.stop()


@pytest.mark.anyio
async def test_completion_line_reports_what_the_run_actually_did(
    loguru_caplog_info: LogCaptureFixture,
) -> None:
    """A duration and an opaque job id are not a summary.

    Files processed, skipped and failed, plus chunk counts, existed only as
    locals inside ``ingest_docs`` and were reachable exclusively through the
    ``INGEST_BENCHMARK_ENABLED`` line — so a default deployment finished a
    run and reported nothing about it.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
    """

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        return {
            "empty": False,
            "resolution": {"minted": 214, "attached": 57, "processed": 900, "skipped": 3},
            "stats": {
                "files_processed": 3,
                "files_skipped": 1,
                "files_failed": 0,
                "docs": 3,
                "nodes": 1284,
            },
        }

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    line = next(m for m in loguru_caplog_info.messages if "Ingest job completed" in m)
    assert "collection='mydocs'" in line
    assert "files_processed=3 files_skipped=1 files_failed=0 docs=3 nodes=1284" in line
    assert "entities_minted=214 entities_attached=57" in line
    assert "empty=false" in line
    # Both forms, so the log and the SPA's ingest card cannot disagree.
    assert f"duration_ms={state.duration_ms}" in line
    await manager.stop()


@pytest.mark.anyio
async def test_failed_job_logs_how_long_it_ran_before_failing(
    loguru_caplog_info: LogCaptureFixture,
) -> None:
    """A failure reports its duration too — a slow failure is a symptom.

    An ingest that dies after twenty minutes on an unreachable endpoint and
    one that dies immediately on a bad payload read identically without it.
    """

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        raise RuntimeError("boom")

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    failed = [r for r in loguru_caplog_info.messages if "Ingest job failed" in r]
    assert failed, f"no failure line logged; got {loguru_caplog_info.messages}"
    assert re.search(rf"job_id={state.job_id} .*duration=\d{{2}}:\d{{2}} ", failed[-1]), failed[-1]
    # A failed run produced no counters, so it must not claim empty=false.
    assert "empty=" not in failed[-1]
    await manager.stop()


@pytest.mark.anyio
async def test_run_banner_names_every_staged_file_with_size_and_type(
    loguru_caplog_info: LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """Nothing in the log said what a run was about to ingest.

    Filenames used to appear only as a side effect of whichever reader
    happened to log one, non-PDF inputs produced no per-file line at all,
    and no line anywhere carried a size or a type.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
        tmp_path (Path): Temporary batch directory.
    """
    (tmp_path / "annual-report.pdf").write_bytes(b"x" * 2048)
    (tmp_path / "meeting-notes.docx").write_bytes(b"y" * 512)

    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="field-notes",
        physical="u000000000000__field-notes",
        batch_dir=tmp_path,
        hybrid=True,
        ner=True,
        hate_speech=False,
        resolve=True,
    )
    await _drain(manager, state)

    combined = "\n".join(loguru_caplog_info.messages)
    assert f"Ingest job started | job_id={state.job_id} collection='field-notes' files=2" in combined
    assert "bytes=2.5 KB" in combined
    assert "hybrid=true ner=true hate_speech=false summary=default resolve=true topics=default" in combined
    assert "file='annual-report.pdf' type=pdf bytes=2.0 KB" in combined
    assert "file='meeting-notes.docx' type=docx bytes=512 B" in combined
    await manager.stop()


@pytest.mark.anyio
async def test_run_banner_distinguishes_an_off_summary_from_an_unspecified_one(
    loguru_caplog_info: LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """A run that skipped the summary must say so, not read as the default.

    The summary rebuild is the longest tail of an ingest, so "this run chose
    not to" and "this deployment does not" are different answers to why a
    run ended where it did.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
        tmp_path (Path): Temporary batch directory.
    """
    (tmp_path / "notes.txt").write_bytes(b"x" * 16)

    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="field-notes",
        physical="u000000000000__field-notes",
        batch_dir=tmp_path,
        summary=False,
        topics=True,
    )
    await _drain(manager, state)

    combined = "\n".join(loguru_caplog_info.messages)
    assert "hybrid=default ner=default hate_speech=default summary=false resolve=false topics=true" in combined
    await manager.stop()


@pytest.mark.anyio
async def test_started_frame_carries_the_staged_file_count(tmp_path: Path) -> None:
    """A client that attached late has no other source for the run's denominator.

    The upload leg's own total lives in the browser that did the uploading, so
    after a reload every progress bar would render against nothing.
    """
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        (tmp_path / name).write_bytes(b"x")

    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="field-notes",
        physical="u000000000000__field-notes",
        batch_dir=tmp_path,
        hybrid=True,
        ner=None,
        hate_speech=None,
        resolve=False,
    )
    await _drain(manager, state)

    started = next(frame for frame in state.history() if "ingestion_started" in frame)
    assert '"total_files": 3' in started
    await manager.stop()


@pytest.mark.anyio
async def test_started_frame_omits_the_count_when_there_is_no_batch(tmp_path: Path) -> None:
    """A summary or extract job stages nothing; claiming zero files would be a lie."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="field-notes",
        physical="u000000000000__field-notes",
        batch_dir=None,
        hybrid=None,
        ner=None,
        hate_speech=None,
        resolve=False,
        kind="summary",
    )
    await _drain(manager, state)

    started = next(frame for frame in state.history() if "summary_started" in frame)
    assert "total_files" not in started
    await manager.stop()


@pytest.mark.anyio
async def test_run_banner_truncates_a_large_batch_but_says_so(
    loguru_caplog_info: LogCaptureFixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A capped listing that did not admit it would read as complete.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
        tmp_path (Path): Temporary batch directory.
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
    """
    monkeypatch.setattr(jobs_module, "describe_inputs", lambda root, _limit: describe_inputs(root, limit=2))
    for i in range(5):
        (tmp_path / f"doc-{i}.pdf").write_bytes(b"x" * 10)

    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="field-notes",
        physical="u000000000000__field-notes",
        batch_dir=tmp_path,
        hybrid=True,
        ner=None,
        hate_speech=None,
        resolve=False,
    )
    await _drain(manager, state)

    combined = "\n".join(loguru_caplog_info.messages)
    assert "files=5" in combined
    assert f"Ingest inputs truncated | job_id={state.job_id} listed=2 omitted=3" in combined
    await manager.stop()


@pytest.mark.anyio
async def test_summary_job_banner_carries_identity_only(
    loguru_caplog_info: LogCaptureFixture,
) -> None:
    """A summary rebuild stages no files, so it has no inventory to report.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
    """
    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="field-notes",
        physical="u000000000000__field-notes",
        kind="summary",
    )
    await _drain(manager, state)

    combined = "\n".join(loguru_caplog_info.messages)
    assert f"Summary job started | job_id={state.job_id} collection='field-notes'" in combined
    assert "Summary input" not in combined
    await manager.stop()


@pytest.mark.anyio
async def test_an_unreadable_batch_dir_never_fails_the_run(
    loguru_caplog_info: LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """The banner describes a run; it must not be able to stop one.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
        tmp_path (Path): Temporary directory whose child does not exist.
    """
    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="field-notes",
        physical="u000000000000__field-notes",
        batch_dir=tmp_path / "never-created",
        hybrid=True,
        ner=None,
        hate_speech=None,
        resolve=False,
    )
    await _drain(manager, state)

    assert state.status is JobStatus.COMPLETED
    assert any("Ingest job started" in m for m in loguru_caplog_info.messages)
    await manager.stop()


@pytest.mark.anyio
async def test_runner_progress_reaches_the_log(
    loguru_caplog_info: LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Progress went to the client stream and nowhere else.

    The CLI passed ``logger.info`` as the pipeline's progress sink and got a
    readable run; the API passed an SSE publisher and got six-minute silences
    in the container log. Same code, same run.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
    """
    monkeypatch.setenv("LOG_PROGRESS_INTERVAL_S", "0")
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)
    await _drain(manager, state)

    assert any(f"Job {state.job_id} (ingest) progress: working" in m for m in loguru_caplog_info.messages), (
        f"progress never reached the log; got {loguru_caplog_info.messages}"
    )
    await manager.stop()


@pytest.mark.anyio
async def test_runner_warnings_reach_the_log(
    loguru_caplog_info: LogCaptureFixture,
) -> None:
    """A pushed warning used to produce no log line at all.

    "No staged files found" is exactly the kind of thing an operator goes
    to the log for, and it was visible only to an attached browser.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
    """

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        push("warning", {"message": "No ingestable files found."})
        return {"empty": True, "resolution": None}

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    assert any("warning: No ingestable files found." in m for m in loguru_caplog_info.messages), (
        f"warning never reached the log; got {loguru_caplog_info.messages}"
    )
    await manager.stop()


@pytest.mark.anyio
async def test_per_chunk_ticks_are_throttled_but_the_last_one_survives(
    loguru_caplog_info: LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hundreds of ticks collapse to a heartbeat without losing the tail.

    A raw tee of the progress stream would bury the log; dropping the held
    tick would end the stage mid-count. Neither is acceptable.

    Args:
        loguru_caplog_info (LogCaptureFixture): Bridged INFO capture.
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
    """
    monkeypatch.setenv("LOG_PROGRESS_INTERVAL_S", "3600")

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        for n in range(1, 201):
            push("ingestion_progress", {"message": f"Extracting entities: {n}/500 chunks processed"})
        return {"empty": False, "resolution": None}

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    ticks = [m for m in loguru_caplog_info.messages if "Extracting entities" in m]
    assert len(ticks) == 2, f"expected an opening tick and a flushed tail, got {ticks}"
    assert "1/500" in ticks[0]
    assert "200/500" in ticks[1], "the last thing the stage said must survive the throttle"
    await manager.stop()


@pytest.mark.anyio
async def test_a_throwing_log_tee_never_fails_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """The log tee describes a run; it must not be able to end one.

    ``ingestion_pipeline`` re-raises whatever a progress callback threw via
    ``future.result()``, so an exception raised while deciding whether to
    log would fail the batch it was only meant to narrate. The client
    stream must be unaffected too.

    Args:
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
    """

    def _boom(self: ProgressLogThrottle, message: str) -> list[str]:
        """Fail the way a future refactor might.

        Args:
            self (ProgressLogThrottle): The throttle instance.
            message (str): The progress message.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("throttle exploded")

    monkeypatch.setattr(ProgressLogThrottle, "observe", _boom)

    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)
    await _drain(manager, state)

    assert state.status is JobStatus.COMPLETED
    # The client stream still carries the progress the log could not render.
    assert state.message == "working"
    await manager.stop()


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (12.5, 12.5),
        (MAX_UPLOAD_LEAD_S + 1, MAX_UPLOAD_LEAD_S),
        (float("inf"), 0.0),
        (float("nan"), 0.0),
    ],
)
def test_upload_lead_is_clamped_to_a_plausible_run(reported: float, expected: float) -> None:
    """A caller-reported lead bounds a log line, so it must stay sane.

    Args:
        reported (float): What the client claimed it spent uploading.
        expected (float): The value the job is allowed to run with.
    """
    assert _clamp_lead(reported) == expected


@pytest.mark.anyio
async def test_terminal_frame_carries_the_run_duration() -> None:
    """The SPA renders the server's number instead of deriving its own.

    Two nearly equal durations floored on either side of the wire disagree by
    a whole second whenever their difference straddles a boundary, so the card
    must read the value the completion line logged, not one of its own.
    """
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)
    await _drain(manager, state)

    payload = _data_of(state.history()[-1])
    assert payload["duration_ms"] == state.duration_ms
    assert isinstance(payload["duration_ms"], int)
    await manager.stop()


@pytest.mark.anyio
async def test_failure_frame_carries_the_run_duration() -> None:
    """A failed run reports its duration too — a slow failure is a symptom."""

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        raise RuntimeError("boom")

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    payload = _data_of(state.history()[-1])
    assert payload["code"] == "ingestion_failed"
    assert payload["duration_ms"] == state.duration_ms
    await manager.stop()


@pytest.mark.anyio
async def test_upload_lead_is_folded_into_the_run_duration(
    loguru_caplog_info: LogCaptureFixture,
) -> None:
    """The run starts when the user did, not when the job was created.

    The upload leg happens before any job exists, so the client reports it and
    the job carries it. Without this the log undercounts exactly the stretch
    the ingest card was already ticking through.
    """
    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(
        owner="alice",
        logical_name="mydocs",
        physical="p1",
        batch_dir=Path("/nonexistent/batch"),
        upload_lead_s=30.0,
    )
    await _drain(manager, state)

    assert state.duration_s is not None
    assert state.duration_s >= 30.0
    assert state.run_started_at < state.created_at
    completed = [r for r in loguru_caplog_info.messages if "Ingest job completed" in r]
    assert re.search(r"duration=00:3\d ", completed[-1]), completed[-1]
    await manager.stop()


@pytest.mark.anyio
async def test_queue_wait_counts_toward_the_run_duration() -> None:
    """A job that waited for a worker slot waited as far as the user is concerned.

    The clock starts at creation, not at slot acquisition: with concurrency 1
    the second run's card ticks through the queue, so its logged duration has
    to as well.
    """

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        time.sleep(0.05)
        return {"empty": False, "resolution": None}

    manager = IngestJobManager(runner=runner, concurrency=1)
    first = await _create(manager, physical="p1")
    second = await _create(manager, physical="p2")
    await _drain(manager, first)
    await _drain(manager, second)

    assert first.duration_s is not None
    assert second.duration_s is not None
    # The second job ran the same 50 ms as the first, plus the first's whole
    # run spent queued — so it is strictly longer, with a wide margin.
    assert second.duration_s > first.duration_s
    await manager.stop()


@pytest.mark.anyio
async def test_snapshot_reports_the_run_window() -> None:
    """A reattaching client gets the same anchor and the same total."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)
    assert state.snapshot()["duration_ms"] is None  # unfinished: no total yet
    await _drain(manager, state)

    payload = state.snapshot()
    assert payload["duration_ms"] == state.duration_ms
    assert payload["run_started_at"] == state.run_started_at.isoformat()
    await manager.stop()


@pytest.mark.anyio
async def test_resolution_summary_is_recorded() -> None:
    """Test that a runner's entity-resolution summary lands on the job state."""

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        return {"empty": False, "resolution": {"processed": 3, "minted": 1}}

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    assert state.resolution == {"processed": 3, "minted": 1}
    await manager.stop()


@pytest.mark.anyio
async def test_failed_runner_marks_job_failed_without_leaking_detail() -> None:
    """Test that a raised exception fails the job with static copy only."""

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        raise RuntimeError("connection string user:hunter2@host")

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    assert state.status is JobStatus.FAILED
    assert state.error == "Ingestion failed."
    assert "hunter2" not in json.dumps(state.snapshot())
    await manager.stop()


@pytest.mark.anyio
async def test_failed_runner_error_frame_carries_machine_readable_code() -> None:
    """The terminal SSE ``error`` frame carries ``code: "ingestion_failed"``.

    This is the machine-readable contract API/frontend consumers switch on
    (as opposed to ``state.error``, which is prose for display). Pinned here
    at the source (``IngestJobManager._worker``'s failure path) rather than
    at the API layer, where driving ``/ingest/jobs/events`` — which never
    terminates on its own — through an HTTP test transport isn't viable; see
    ``tests/test_api_generic_errors.py::test_ingest_finalize_job_error_is_generic_and_logged``.
    """

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        raise RuntimeError("boom")

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    await _drain(manager, state)

    terminal = state.history()[-1]
    assert "event: error" in terminal
    assert '"code": "ingestion_failed"' in terminal
    await manager.stop()


@pytest.mark.anyio
async def test_create_if_idle_is_atomic_under_concurrent_calls() -> None:
    """Two concurrent ``create_if_idle`` calls for one collection must not both create a job.

    Regression guard for the TOCTOU a separate ``active_for()`` check +
    ``create()`` call would have: two ``/ingest/finalize`` requests
    interleaving between those two lock acquisitions could both observe "no
    job in flight" and both create one, defeating the double-write guard the
    409 exists to enforce. ``asyncio.gather`` races two calls through the
    *same* manager; because both go through ``create_if_idle``'s single lock
    acquisition, the outcome is deterministic regardless of which one the
    event loop happens to run first: exactly one creates a job, and the other
    is handed that same job back.
    """
    manager = IngestJobManager(runner=_noop_runner)
    kwargs: dict[str, Any] = {
        "owner": "alice",
        "logical_name": "mydocs",
        "physical": "p1",
        "batch_dir": Path("/nonexistent/batch"),
        "hybrid": True,
        "ner": None,
        "hate_speech": None,
        "resolve": False,
    }

    (state_a, created_a), (state_b, created_b) = await asyncio.gather(
        manager.create_if_idle(**kwargs), manager.create_if_idle(**kwargs)
    )

    assert {created_a, created_b} == {True, False}
    assert state_a.job_id == state_b.job_id
    await _drain(manager, state_a)
    await manager.stop()


@pytest.mark.anyio
async def test_get_is_owner_scoped() -> None:
    """Test that get() returns a job for its owner and None for anyone else."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager, owner="alice")
    await _drain(manager, state)

    assert await manager.get(state.job_id, owner="alice") is state
    assert await manager.get(state.job_id, owner="bob") is None
    await manager.stop()


@pytest.mark.anyio
async def test_active_for_finds_only_unfinished_jobs() -> None:
    """Test that active_for() only matches queued/running jobs, not finished ones."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager, physical="p1")

    assert await manager.active_for("alice", "p1") is not None
    await _drain(manager, state)
    assert await manager.active_for("alice", "p1") is None
    await manager.stop()


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["ingest", "summary", "extract"])
async def test_any_active_for_sees_every_kind_and_owner(kind: str) -> None:
    """Retention must not delete a collection any job is still working on, whoever started it."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await manager.create(owner="bob", logical_name="mydocs", physical="p1", kind=kind)

    assert await manager.any_active_for("p1") is True
    assert await manager.any_active_for("p2") is False
    await _drain(manager, state)
    assert await manager.any_active_for("p1") is False
    await manager.stop()


@pytest.mark.anyio
async def test_subscribe_owner_replays_history_then_live_tails() -> None:
    """Test that a late subscriber gets the replay, then live frames, on one stream."""
    gate = asyncio.Event()

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        push("ingestion_progress", {"message": "step one"})
        asyncio.run_coroutine_threadsafe(_wait(gate), state_loop).result(timeout=5)
        push("ingestion_progress", {"message": "step two"})
        return {"empty": False, "resolution": None}

    async def _wait(event: asyncio.Event) -> None:
        await event.wait()

    state_loop = asyncio.get_running_loop()
    manager = IngestJobManager(runner=runner)
    await _create(manager)

    # Let the first push land, then attach — the replay must carry it. The
    # replay also carries the (separate, always-first) ingestion_started
    # frame ahead of it — see IngestJobState.history() — so drain until
    # "step one" appears rather than asserting on the very first frame.
    await asyncio.sleep(0.1)
    stream = manager.subscribe_owner("alice")
    replayed: list[str] = []
    while "step one" not in "".join(replayed):
        replayed.append(await asyncio.wait_for(stream.__anext__(), timeout=5))

    gate.set()
    seen: list[str] = []
    while "ingestion_complete" not in "".join(seen):
        seen.append(await asyncio.wait_for(stream.__anext__(), timeout=5))
    assert any("step two" in frame for frame in seen)

    await stream.aclose()
    await manager.stop()


@pytest.mark.anyio
async def test_concurrency_of_one_serializes_jobs() -> None:
    """Test that concurrency=1 never runs two jobs' runners overlapping."""
    running = 0
    peak = 0

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        import time

        time.sleep(0.05)
        running -= 1
        return {"empty": False, "resolution": None}

    manager = IngestJobManager(runner=runner, concurrency=1)
    states = [await _create(manager, physical=f"p{i}") for i in range(3)]
    for state in states:
        await _drain(manager, state)

    assert peak == 1
    await manager.stop()


@pytest.mark.anyio
async def test_remove_is_owner_scoped() -> None:
    """Test that remove() refuses a non-owner and drops the job for its owner."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager, owner="alice")
    await _drain(manager, state)

    assert await manager.remove(state.job_id, owner="bob") is False
    assert await manager.remove(state.job_id, owner="alice") is True
    assert await manager.get(state.job_id, owner="alice") is None
    await manager.stop()


@pytest.mark.anyio
async def test_remove_refuses_a_running_job() -> None:
    """Test that remove() refuses a queued/running job even for its owner.

    A removed-but-running job would keep writing with nobody watching, and
    would silently defeat active_for()'s double-write guard — both only ever
    see self._jobs, so a removed running job drops out of both at once.
    """
    gate = asyncio.Event()

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        asyncio.run_coroutine_threadsafe(_wait(gate), state_loop).result(timeout=5)
        return {"empty": False, "resolution": None}

    async def _wait(event: asyncio.Event) -> None:
        await event.wait()

    state_loop = asyncio.get_running_loop()
    manager = IngestJobManager(runner=runner)
    state = await _create(manager, physical="p1")

    for _ in range(200):
        if state.status is JobStatus.RUNNING:
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("job never reached RUNNING")

    assert await manager.remove(state.job_id, owner="alice") is False
    assert await manager.get(state.job_id, owner="alice") is state
    assert await manager.active_for("alice", "p1") is state

    gate.set()
    await _drain(manager, state)
    await manager.stop()


def test_warning_history_is_capped_with_a_dropped_count() -> None:
    """A pathological run must not retain every warning frame forever.

    Warnings are the one event class kept in full for replay, so a run where
    most files warn grows the history without bound and replays all of it to
    every reattaching tab.
    """
    state = IngestJobState(
        job_id="j1",
        owner="alice",
        logical_name="mydocs",
        physical="p1",
        batch_dir=Path("/nonexistent/batch"),
        hybrid=True,
        ner=None,
        hate_speech=None,
        resolve=False,
    )
    overflow = IngestJobState.MAX_RETAINED_WARNINGS + 5
    for i in range(overflow):
        state.record("warning", format_sse("warning", {"message": f"skipped file {i}"}))

    history = state.history()
    assert len(history) == IngestJobState.MAX_RETAINED_WARNINGS + 1

    # The earliest warnings are kept - they explain what started going wrong.
    assert "skipped file 0" in history[0]
    # The client is told what it is not seeing rather than silently losing it.
    assert "5" in history[-1]


def test_warning_history_uncapped_below_the_limit() -> None:
    """A normal run keeps every warning and gains no sentinel frame."""
    state = IngestJobState(
        job_id="j1",
        owner="alice",
        logical_name="mydocs",
        physical="p1",
        batch_dir=Path("/nonexistent/batch"),
        hybrid=True,
        ner=None,
        hate_speech=None,
        resolve=False,
    )
    for i in range(3):
        state.record("warning", format_sse("warning", {"message": f"skipped file {i}"}))

    assert len(state.history()) == 3


@pytest.mark.anyio
async def test_terminal_jobs_are_capped_per_owner() -> None:
    """Finished jobs must not accumulate for a client that never dismisses.

    The registry is in-memory and only pruned by an explicit client dismiss,
    so a long-lived backend otherwise retains every job an owner ever ran.
    """
    manager = IngestJobManager(runner=_noop_runner)
    cap = IngestJobManager.MAX_TERMINAL_JOBS_PER_OWNER

    created = []
    for i in range(cap + 3):
        state = await _create(manager, physical=f"p{i}")
        await _drain(manager, state)
        created.append(state)

    retained = await manager.list_for_owner("alice")
    assert len(retained) == cap

    # The oldest terminal jobs are the ones evicted.
    retained_ids = {s.job_id for s in retained}
    assert created[0].job_id not in retained_ids
    assert created[-1].job_id in retained_ids


class TestExtractJobs:
    """``kind="extract"`` jobs carry an artifact the other kinds do not."""

    @pytest.mark.anyio
    async def test_extract_job_emits_extract_events(self) -> None:
        """A ``kind="extract"`` job frames ``extract_started``/``extract_completed``."""

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            push("extract_progress", {"message": "Rendering 1/2", "rendered": 1, "total_units": 2})
            return {"empty": False, "resolution": None}

        manager = IngestJobManager(runner=runner, extract_concurrency=1)
        state = await manager.create(owner="owner-a", logical_name="col", physical="phys", kind="extract")
        await _drain(manager, state)

        history = "".join(state.history())
        assert "event: extract_started" in history
        assert "event: extract_progress" in history
        assert "event: extract_completed" in history
        assert state.snapshot()["kind"] == "extract"
        await manager.stop()

    @pytest.mark.anyio
    async def test_terminal_frame_carries_the_stored_artifact(self) -> None:
        """A client learns what to download from the frame that ends the run."""
        record = {"extract_id": "20260102-030405-deadbeef", "filename": "col-extract.zip", "size": 12}

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            return {"empty": False, "resolution": None, "artifact": record}

        manager = IngestJobManager(runner=runner, extract_concurrency=1)
        state = await manager.create(owner="o", logical_name="c", physical="p", kind="extract")
        await _drain(manager, state)

        assert state.artifact == record
        assert state.snapshot()["artifact"] == record
        assert "20260102-030405-deadbeef" in "".join(state.history())
        await manager.stop()

    @pytest.mark.anyio
    async def test_a_job_without_an_artifact_omits_the_key(self) -> None:
        """An ingest job's terminal frame is unchanged by the extract kind."""

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            return {"empty": False, "resolution": None}

        manager = IngestJobManager(runner=runner, extract_concurrency=1)
        state = await manager.create(owner="o", logical_name="c", physical="p", kind="extract")
        await _drain(manager, state)

        assert state.artifact is None
        assert '"artifact"' not in "".join(state.history())
        await manager.stop()

    @pytest.mark.anyio
    async def test_the_target_rides_the_snapshot(self) -> None:
        """A per-source job says which source it is for."""
        manager = IngestJobManager(runner=lambda state, push: {"empty": False, "resolution": None})
        state = await manager.create(owner="o", logical_name="c", physical="p", kind="extract", target="a1b2c3d4")
        await _drain(manager, state)

        assert state.snapshot()["target"] == "a1b2c3d4"
        await manager.stop()

    @pytest.mark.anyio
    async def test_extract_failure_uses_its_own_code(self) -> None:
        """A failed extract must not read as a failed ingest."""

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            raise RuntimeError("boom")

        manager = IngestJobManager(runner=runner, extract_concurrency=1)
        state = await manager.create(owner="o", logical_name="c", physical="p", kind="extract")
        await _drain(manager, state)

        assert state.status is JobStatus.FAILED
        assert '"code": "extract_failed"' in "".join(state.history())
        await manager.stop()

    @pytest.mark.anyio
    async def test_extract_runs_on_its_own_semaphore(self) -> None:
        """A bundle render must not consume the single ingest worker slot."""
        gate = asyncio.Event()
        loop = asyncio.get_running_loop()

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            if state.kind == "ingest":
                asyncio.run_coroutine_threadsafe(gate.wait(), loop).result(timeout=5)
            return {"empty": False, "resolution": None}

        manager = IngestJobManager(runner=runner, concurrency=1, extract_concurrency=1)
        ingest = await manager.create(owner="o", logical_name="c", physical="p", kind="ingest")
        extract = await manager.create(owner="o", logical_name="c", physical="p", kind="extract")
        await _drain(manager, extract)

        assert extract.status is JobStatus.COMPLETED
        assert ingest.status is JobStatus.RUNNING
        gate.set()
        await _drain(manager, ingest)
        await manager.stop()


class TestReportPdfJobs:
    """``kind="report_pdf"`` renders a report's PDF off the request, in the extract's render slot."""

    @staticmethod
    def _done(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        return {"empty": False, "resolution": None}

    @pytest.mark.anyio
    async def test_a_report_pdf_job_frames_and_replays_its_own_events(self) -> None:
        """A reloading tab replays the render's start, latest page and end."""

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            push("report_pdf_progress", {"message": "Laying out page 1", "stage": "layout", "page": 1})
            push("report_pdf_progress", {"message": "Laying out page 2", "stage": "layout", "page": 2})
            return {"empty": False, "resolution": None, "artifact": {"report_id": 7, "filename": "report-7.pdf"}}

        manager = IngestJobManager(runner=runner)
        state = await manager.create(owner="o", logical_name="c", physical="report#7#t", kind="report_pdf", target="7")
        await _drain(manager, state)

        history = state.history()
        assert _events(history) == ["report_pdf_started", "report_pdf_progress", "report_pdf_completed"]
        assert _data_of(history[1])["page"] == 2
        assert _data_of(history[2])["artifact"] == {"report_id": 7, "filename": "report-7.pdf"}
        await manager.stop()

    @pytest.mark.anyio
    async def test_a_failed_render_uses_its_own_code(self) -> None:
        """A failed PDF must not read as a failed ingest or extract."""

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            raise RuntimeError("boom")

        manager = IngestJobManager(runner=runner)
        state = await manager.create(owner="o", logical_name="c", physical="report#7#t", kind="report_pdf")
        await _drain(manager, state)

        assert state.status is JobStatus.FAILED
        assert _data_of(state.history()[-1])["code"] == "report_pdf_failed"
        await manager.stop()

    @pytest.mark.anyio
    async def test_a_render_waits_for_the_slot_an_extract_holds(self) -> None:
        """Two WeasyPrint renders at once run the container out of memory, so they queue."""
        gate = asyncio.Event()
        loop = asyncio.get_running_loop()

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            if state.kind == "extract":
                asyncio.run_coroutine_threadsafe(gate.wait(), loop).result(timeout=5)
            return {"empty": False, "resolution": None}

        manager = IngestJobManager(runner=runner, extract_concurrency=1)
        extract = await manager.create(owner="o", logical_name="c", physical="p", kind="extract")
        report = await manager.create(owner="o", logical_name="c", physical="report#7#t", kind="report_pdf")
        await asyncio.sleep(0.1)

        assert report.status is JobStatus.QUEUED
        assert report.history() == []
        gate.set()
        await _drain(manager, extract)
        await _drain(manager, report)
        assert report.status is JobStatus.COMPLETED
        await manager.stop()

    @pytest.mark.anyio
    async def test_a_render_never_takes_the_ingest_slot(self) -> None:
        """A long ingest must not hold an export hostage."""
        gate = asyncio.Event()
        loop = asyncio.get_running_loop()

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            if state.kind == "ingest":
                asyncio.run_coroutine_threadsafe(gate.wait(), loop).result(timeout=5)
            return {"empty": False, "resolution": None}

        manager = IngestJobManager(runner=runner, concurrency=1)
        ingest = await manager.create(owner="o", logical_name="c", physical="p", kind="ingest")
        report = await manager.create(owner="o", logical_name="c", physical="report#7#t", kind="report_pdf")
        await _drain(manager, report)

        assert report.status is JobStatus.COMPLETED
        assert ingest.status is JobStatus.RUNNING
        gate.set()
        await _drain(manager, ingest)
        await manager.stop()

    @pytest.mark.anyio
    async def test_the_started_frame_names_the_target(self) -> None:
        """A tab that attaches mid-run learns which report a render is for from its first frame."""
        manager = IngestJobManager(runner=self._done)
        report = await manager.create(owner="o", logical_name="c", physical="report#7#t", kind="report_pdf", target="7")
        ingest = await manager.create(owner="o", logical_name="c", physical="p")
        await _drain(manager, report)
        await _drain(manager, ingest)

        assert _data_of(report.history()[0])["target"] == "7"
        assert "target" not in _data_of(ingest.history()[0])
        await manager.stop()

    @pytest.mark.anyio
    @pytest.mark.parametrize("kind", sorted(jobs_module.KIND_EVENTS))
    async def test_every_kind_runs_to_completion(self, kind: str) -> None:
        """Each kind has events and a worker slot; a missing slot would leave its job queued forever."""
        manager = IngestJobManager(runner=self._done)
        state = await manager.create(owner="o", logical_name="c", physical="p", kind=kind)
        await _drain(manager, state)

        assert state.status is JobStatus.COMPLETED
        await manager.stop()

    @pytest.mark.anyio
    async def test_an_unknown_kind_is_refused_at_creation(self) -> None:
        """A job no worker could run must never be registered as queued and block its target."""
        manager = IngestJobManager(runner=self._done)

        with pytest.raises(ValueError, match="report_png"):
            await manager.create(owner="o", logical_name="c", physical="p", kind="report_png")
        assert await manager.list_for_owner("o") == []
        await manager.stop()


class TestSummaryJobs:
    """``kind="summary"`` jobs share the registry but frame their own events."""

    @pytest.mark.anyio
    async def test_summary_job_emits_summary_events(self) -> None:
        """A ``kind="summary"`` job frames ``summary_started``/``summary_completed``."""

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            push("summary_progress", {"message": "Summarizing 1/2 documents", "mapped": 1, "total_units": 2})
            return {"empty": False, "resolution": None}

        manager = IngestJobManager(runner=runner, concurrency=1, summary_concurrency=1)
        state = await manager.create(owner="owner-a", logical_name="col", physical="phys", kind="summary")
        await _drain(manager, state)

        history = "".join(state.history())
        assert "event: summary_started" in history
        assert "event: summary_progress" in history
        assert "event: summary_completed" in history
        assert state.snapshot()["kind"] == "summary"
        await manager.stop()

    @pytest.mark.anyio
    async def test_summary_failure_uses_summary_code(self) -> None:
        """A failed summary job carries ``summary_failed``/its own error copy."""

        def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            raise RuntimeError("boom")

        manager = IngestJobManager(runner=runner, summary_concurrency=1)
        state = await manager.create(owner="o", logical_name="c", physical="p", kind="summary")
        await _drain(manager, state)

        assert state.status is JobStatus.FAILED
        assert state.error == "Summary generation failed."
        assert '"code": "summary_failed"' in "".join(state.history())
        await manager.stop()

    @pytest.mark.anyio
    async def test_ingest_and_summary_jobs_do_not_block_each_other(self) -> None:
        """``create_if_idle`` keys idleness on ``(owner, physical, kind)``."""
        gate = asyncio.Event()

        def blocking_runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            asyncio.run_coroutine_threadsafe(gate.wait(), state_loop).result(timeout=5)
            return {"empty": False, "resolution": None}

        state_loop = asyncio.get_running_loop()
        manager = IngestJobManager(runner=blocking_runner, concurrency=1, summary_concurrency=1)
        ingest, created_i = await manager.create_if_idle(
            owner="o",
            logical_name="c",
            physical="p",
            batch_dir=Path("/nonexistent"),
            hybrid=None,
            ner=None,
            hate_speech=None,
            resolve=False,
            kind="ingest",
        )
        summary, created_s = await manager.create_if_idle(owner="o", logical_name="c", physical="p", kind="summary")
        assert created_i and created_s

        dup, created_dup = await manager.create_if_idle(owner="o", logical_name="c", physical="p", kind="summary")
        assert not created_dup
        assert dup.job_id == summary.job_id

        gate.set()
        await _drain(manager, ingest)
        await _drain(manager, summary)
        await manager.stop()

    @pytest.mark.anyio
    async def test_summary_jobs_run_on_their_own_semaphore(self) -> None:
        """A summary job reaches RUNNING while an ingest job still holds its slot.

        Regression guard for a single shared semaphore: if ``__init__``
        aliased ``kind="ingest"`` and ``kind="summary"`` to the same
        ``asyncio.Semaphore`` (concurrency=1 each), the summary job below
        would stay QUEUED behind the still-running ingest job instead of
        starting immediately — the exact "a summary rebuild cannot consume an
        ingest worker slot" guarantee this task exists to provide.
        """
        gate = asyncio.Event()

        def blocking_runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
            asyncio.run_coroutine_threadsafe(gate.wait(), state_loop).result(timeout=5)
            return {"empty": False, "resolution": None}

        async def _wait_running(state: IngestJobState) -> None:
            for _ in range(200):
                if state.status is JobStatus.RUNNING:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError(f"job never reached RUNNING; status={state.status}")

        state_loop = asyncio.get_running_loop()
        manager = IngestJobManager(runner=blocking_runner, concurrency=1, summary_concurrency=1)

        ingest = await manager.create(owner="o", logical_name="c1", physical="p1", kind="ingest")
        await _wait_running(ingest)

        summary = await manager.create(owner="o", logical_name="c2", physical="p2", kind="summary")
        # If both kinds shared one semaphore, this would time out with
        # summary still QUEUED, since the ingest job above holds the only slot.
        await _wait_running(summary)

        assert ingest.status is JobStatus.RUNNING
        assert summary.status is JobStatus.RUNNING

        gate.set()
        await _drain(manager, ingest)
        await _drain(manager, summary)
        await manager.stop()

    @pytest.mark.anyio
    async def test_default_kind_is_ingest_and_ingest_events_unchanged(self) -> None:
        """Regression: default-kind jobs still emit ``ingestion_*`` frames."""
        manager = IngestJobManager(runner=_noop_runner)
        state = await _create(manager)
        await _drain(manager, state)

        history = "".join(state.history())
        assert "event: ingestion_started" in history
        assert "event: ingestion_progress" in history
        assert "event: ingestion_complete" in history
        assert state.kind == "ingest"
        assert state.snapshot()["kind"] == "ingest"
        await manager.stop()


@pytest.mark.anyio
async def test_eviction_never_drops_an_unfinished_job() -> None:
    """A still-running job survives eviction regardless of the cap.

    Dropping one would strand a worker writing to Qdrant with no way for the
    owner to observe it.
    """
    import threading

    gate = threading.Event()

    def _hold_one(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        """Block forever on the "held" job; finish every other immediately."""
        if state.physical == "held":
            gate.wait(timeout=5)
        return {"empty": False, "resolution": None}

    manager = IngestJobManager(runner=_hold_one, concurrency=8)
    cap = IngestJobManager.MAX_TERMINAL_JOBS_PER_OWNER

    in_flight = await _create(manager, physical="held")
    for i in range(cap + 2):
        await _drain(manager, await _create(manager, physical=f"p{i}"))

    retained_ids = {s.job_id for s in await manager.list_for_owner("alice")}
    assert in_flight.job_id in retained_ids
    assert in_flight.status is not JobStatus.COMPLETED
    gate.set()


@pytest.mark.anyio
async def test_create_if_idle_carries_the_extract_options_onto_the_job() -> None:
    """The queued job is the only place the runner reads these from.

    ``target`` was accepted and then dropped, so every extract queued through
    the route rendered the whole collection instead of the one source it
    named — the 413 fallback for an oversize postings table among them.
    """
    manager = IngestJobManager(runner=_noop_runner)
    state, created = await manager.create_if_idle(
        owner="alice",
        logical_name="mydocs",
        physical="p1",
        kind="extract",
        target="a1b2c3d4",
        reference_number="AZ-12/26",
        operator="A. Analyst",
    )

    assert created
    assert state.target == "a1b2c3d4"
    assert state.reference_number == "AZ-12/26"
    assert state.operator == "A. Analyst"
    await _drain(manager, state)
    await manager.stop()


@pytest.mark.anyio
async def test_a_cancelled_run_stops_at_its_next_checkpoint() -> None:
    """A worker thread cannot be killed, so stopping is cooperative.

    Every stage that reports progress is a checkpoint: the pushed callback
    raises, and the runner is required to let that through.
    """
    ticks: list[int] = []
    cancel_now = threading.Event()
    requested = threading.Event()

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        for i in range(100):
            if i == 3:
                cancel_now.set()
                requested.wait(timeout=5)
            push("ingestion_progress", {"message": f"Reading files: {i}/100 files read"})
            ticks.append(i)
        return {"empty": False, "resolution": None}

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    while not cancel_now.is_set():
        await asyncio.sleep(0.01)
    assert await manager.request_cancel(state.job_id, "alice") is state
    requested.set()
    await _drain(manager, state)

    assert state.status is JobStatus.CANCELLED
    # The tick that raised never reached its body, so the run stopped there.
    assert ticks == [0, 1, 2]
    # An abort is not a failure, and reporting it as one sends an operator
    # looking for a fault that is not there.
    assert state.error is None
    assert state.duration_ms is not None
    assert _events(state.history())[-1] == "ingestion_cancelled"
    await manager.stop()


@pytest.mark.anyio
async def test_cancelling_is_refused_for_a_finished_job() -> None:
    """There is nothing to stop, and saying otherwise would leave a client waiting."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)
    await _drain(manager, state)

    assert await manager.request_cancel(state.job_id, "alice") is None
    assert state.status is JobStatus.COMPLETED
    await manager.stop()


@pytest.mark.anyio
async def test_cancelling_someone_elses_job_does_nothing() -> None:
    """Cross-owner is indistinguishable from unknown, as everywhere else in the registry."""
    manager = IngestJobManager(runner=_noop_runner)
    state = await _create(manager)

    assert await manager.request_cancel(state.job_id, "bob") is None
    assert await manager.request_cancel("no-such-job", "alice") is None
    await _drain(manager, state)
    assert state.status is JobStatus.COMPLETED
    await manager.stop()


@pytest.mark.anyio
async def test_a_cancelled_job_can_be_dismissed_like_any_finished_one() -> None:
    """Cancelled is terminal, so the registry treats it as finished throughout."""
    started = threading.Event()
    release = threading.Event()

    def runner(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        started.set()
        release.wait(timeout=5)
        push("ingestion_progress", {"message": "working"})
        return {"empty": False, "resolution": None}

    manager = IngestJobManager(runner=runner)
    state = await _create(manager)
    while not started.is_set():
        await asyncio.sleep(0.01)
    await manager.request_cancel(state.job_id, "alice")
    release.set()
    await _drain(manager, state)

    assert state.status is JobStatus.CANCELLED
    assert await manager.remove(state.job_id, "alice") is True
    await manager.stop()


@pytest.mark.anyio
async def test_a_question_list_run_has_its_own_events_and_slot() -> None:
    """A ``questions`` job frames its lifecycle under its own names, on its own semaphore."""
    manager = IngestJobManager(runner=_noop_runner, questions_concurrency=1)
    state, created = await manager.create_if_idle(
        owner="alice", logical_name="mydocs", physical="p1", kind="questions", target="session-1"
    )
    await _drain(manager, state)
    frames = state.history()

    assert created
    assert _events(frames)[0] == "questions_started"
    assert _events(frames)[-1] == "questions_completed"
    assert _data_of(frames[0])["target"] == "session-1"
    await manager.stop()


@pytest.mark.anyio
async def test_a_jobs_payload_reaches_no_snapshot_frame_or_repr() -> None:
    """The questions a run carries are the user's own words: the registry never echoes them."""
    question = "Who signed the ZEBRA-7731 minutes?"
    manager = IngestJobManager(runner=_noop_runner)
    state, _ = await manager.create_if_idle(
        owner="alice",
        logical_name="mydocs",
        physical="p1",
        kind="questions",
        target="session-1",
        payload={"questions": (question,)},
    )
    await _drain(manager, state)

    assert state.payload == {"questions": (question,)}
    assert "ZEBRA-7731" not in json.dumps(state.snapshot())
    assert all("ZEBRA-7731" not in frame for frame in state.history())
    assert "ZEBRA-7731" not in repr(state)
    await manager.stop()


@pytest.mark.anyio
async def test_find_active_names_the_unfinished_job_for_a_target() -> None:
    """Owner, kind and target must all match, and a finished job no longer counts."""
    release = threading.Event()

    def _blocked(state: IngestJobState, push: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        release.wait(5)
        return {"empty": False, "resolution": None}

    manager = IngestJobManager(runner=_blocked)
    state, _ = await manager.create_if_idle(
        owner="alice", logical_name="mydocs", physical="p1", kind="questions", target="session-1"
    )

    assert manager.find_active("alice", "questions", "session-1") is state
    assert manager.find_active("bob", "questions", "session-1") is None
    assert manager.find_active("alice", "questions", "session-2") is None
    assert manager.find_active("alice", "extract", "session-1") is None
    release.set()
    await _drain(manager, state)
    assert manager.find_active("alice", "questions", "session-1") is None
    await manager.stop()
