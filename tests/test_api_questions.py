"""Question-list runs: a text file's lines answered one after another as turns of one new chat.

Through the real routes and the real job runner, over ``test_api``'s ``DummyRAG``
with a session store that keeps rows. Every question, answer and id is invented.
"""

from __future__ import annotations

import io
import json
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
from _pytest.logging import LogCaptureFixture
from fastapi.testclient import TestClient
from test_api import DummyRAG, DummySessionManager
from typing_extensions import override

import docint.core.api as api_module
from docint.core.jobs import IngestJobManager, JobStatus
from docint.core.state.session_manager import SessionGoneError
from docint.utils.audit_event import sha256_text
from docint.utils.audit_runtime import PURPOSE_HEADER, encode_purpose
from docint.utils.env_cfg import QuestionListConfig

OWNER = "test-operator"
#: Text that must never reach a frame, a snapshot, a log line or an audit event.
SECRET = "ZEBRA-7731"
TERMINAL = {"completed", "failed", "cancelled"}


class _RunSessions(DummySessionManager):
    """A session store that keeps rows and turn counts, as the run reads and writes them."""

    def __init__(self, rag: _RunRAG) -> None:
        """Start empty.

        Args:
            rag (_RunRAG): The RAG double, whose active collection a new row is pinned to.
        """
        super().__init__()
        self._rag = rag
        self.rows: dict[str, dict[str, Any]] = {}

    def start_session(
        self, requested_id: str | None = None, owner: str | None = None, *, require_existing: bool = False
    ) -> str:
        """Ensure a row, pinned to the active collection.

        Args:
            requested_id (str | None): The session id.
            owner (str | None): Its owner.
            require_existing (bool): Refuse to create the row.

        Returns:
            str: The id.

        Raises:
            SessionGoneError: With ``require_existing`` and no row.
        """
        session_id = requested_id or "minted"
        if session_id not in self.rows:
            if require_existing:
                raise SessionGoneError(session_id)
            self.rows[session_id] = {"owner": owner, "collection": self._rag.qdrant_collection, "turns": 0}
        return session_id

    def get_session_collection(self, session_id: str, owner: str | None) -> str | None:
        """Return the pinned collection of an owned row.

        Args:
            session_id (str): The session id.
            owner (str | None): The caller.

        Returns:
            str | None: The collection, or ``None``.
        """
        row = self.rows.get(session_id)
        return row["collection"] if row is not None and row["owner"] == owner else None

    def delete_if_empty(self, session_id: str, owner: str | None) -> bool:
        """Drop an owned row without turns.

        Args:
            session_id (str): The session id.
            owner (str | None): The caller.

        Returns:
            bool: Whether it was dropped.
        """
        row = self.rows.get(session_id)
        if row is None or row["owner"] != owner or row["turns"]:
            return False
        del self.rows[session_id]
        return True

    def delete_session(self, session_id: str, owner: str | None) -> bool:
        """Drop an owned row.

        Args:
            session_id (str): The session id.
            owner (str | None): The caller.

        Returns:
            bool: Whether it was dropped.
        """
        row = self.rows.get(session_id)
        if row is None or row["owner"] != owner:
            return False
        del self.rows[session_id]
        return True


class _RunRAG(DummyRAG):
    """``DummyRAG`` whose chat stores turns in :class:`_RunSessions` and can fail or hold a question."""

    def __init__(self) -> None:
        """Start with no question failing or held."""
        super().__init__()
        self.sessions = _RunSessions(self)
        self.asked: list[dict[str, Any]] = []
        self.failing: set[str] = set()
        self.held: dict[str, threading.Event] = {}
        self.on_hold: dict[str, Any] = {}
        self.after: dict[str, Any] = {}

    @override
    def chat(self, question: str, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        """Answer one question into its session, or fail it, or hold it until released.

        Args:
            question (str): The question.
            **kwargs (Any): The turn's keywords, recorded.

        Returns:
            dict[str, Any]: The turn's payload, ``turn_idx`` included.

        Raises:
            RuntimeError: For a failing question.
            SessionGoneError: When the session must exist and does not.
        """
        self.asked.append({"question": question, "collection": self.qdrant_collection, **kwargs})
        gate = self.held.get(question)
        if gate is not None:
            hook = self.on_hold.get(question)
            if hook is not None:
                hook()
            gate.wait(5)
        if question in self.failing:
            raise RuntimeError("the invented model is down")
        session_id = kwargs["session_id"]
        row = self.sessions.rows.get(session_id)
        if row is None:
            raise SessionGoneError(session_id)
        turn_idx = row["turns"]
        row["turns"] += 1
        hook = self.after.get(question)
        if hook is not None:
            hook()
        return {
            "response": f"Answer {turn_idx}.",
            "sources": [{"id": turn_idx + 1}],
            "retrieval_query": question,
            "coverage_unit": "documents",
            "retrieval_mode": "rewrite_compact",
            "turn_idx": turn_idx,
        }


@pytest.fixture
def rag(monkeypatch: pytest.MonkeyPatch) -> _RunRAG:
    """Put the run double behind the app, with the dev default identity.

    Args:
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.

    Returns:
        _RunRAG: The double.
    """
    monkeypatch.delenv("DOCINT_AUTH_HEADER", raising=False)
    monkeypatch.setenv("DOCINT_DEFAULT_IDENTITY", OWNER)
    dummy = _RunRAG()
    monkeypatch.setattr(api_module, "rag", dummy)
    return dummy


@pytest.fixture
def manager() -> IngestJobManager:
    """A job registry of the test's own, on the real runner.

    Returns:
        IngestJobManager: The registry.
    """
    return IngestJobManager(runner=api_module._run_job)


def _settle(manager: IngestJobManager) -> None:
    """Wait until no job of the registry is queued or running.

    Args:
        manager (IngestJobManager): The registry.
    """
    for _ in range(500):
        if all(state.status not in (JobStatus.QUEUED, JobStatus.RUNNING) for state in manager._jobs.values()):
            return
        time.sleep(0.01)


@pytest.fixture
def client(rag: _RunRAG, manager: IngestJobManager) -> Iterator[TestClient]:
    """Run the app with its lifespan; held questions are released and jobs drained before it stops.

    Args:
        rag (_RunRAG): The RAG double.
        manager (IngestJobManager): The registry.

    Yields:
        TestClient: The client.
    """
    api_module.app.dependency_overrides[api_module.get_job_manager] = lambda: manager
    try:
        with TestClient(api_module.app) as test_client:
            yield test_client
            for gate in rag.held.values():
                gate.set()
            _settle(manager)
    finally:
        api_module.app.dependency_overrides.pop(api_module.get_job_manager, None)


def _start(client: TestClient, text: str, **settings: Any) -> Any:
    """Post a question list for the ``alpha`` collection.

    Args:
        client (TestClient): The client.
        text (str): The file's text.
        **settings (Any): Further body fields.

    Returns:
        Any: The response.
    """
    return client.post("/sessions/question-runs", json={"collection": "alpha", "text": text, **settings})


def _wait(client: TestClient, job_id: str) -> dict[str, Any]:
    """Poll a job until it ends.

    Args:
        client (TestClient): The client.
        job_id (str): The job.

    Returns:
        dict[str, Any]: Its final snapshot.
    """
    for _ in range(500):
        snapshot = client.get(f"/ingest/jobs/{job_id}").json()
        if snapshot["status"] in TERMINAL:
            return snapshot
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not end")


def _until(predicate: Any) -> None:
    """Wait for a condition a worker thread brings about.

    Args:
        predicate (Any): A callable returning truthy once it holds.
    """
    for _ in range(500):
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition never held")


def _frames(manager: IngestJobManager, job_id: str) -> list[tuple[str, dict[str, Any]]]:
    """Return a job's replayed frames as ``(event, payload)``.

    Args:
        manager (IngestJobManager): The registry.
        job_id (str): The job.

    Returns:
        list[tuple[str, dict[str, Any]]]: The frames.
    """
    out = []
    for frame in manager._jobs[job_id].history():
        event = next(line[len("event: ") :] for line in frame.splitlines() if line.startswith("event: "))
        data = next(line[len("data: ") :] for line in frame.splitlines() if line.startswith("data: "))
        out.append((event, json.loads(data)))
    return out


def test_every_line_is_answered_as_an_independent_turn_of_one_new_chat(client: TestClient, rag: _RunRAG) -> None:
    """The server splits the file, opens the chat, and fills it in order; nothing reads the history.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
    """
    response = _start(client, "\ufeffWho signed the minutes?\r\n\r\n  When was the pier closed?  \nWhere?\n")

    assert response.status_code == 202
    body = response.json()
    assert body["questions"] == 3
    snapshot = _wait(client, body["job_id"])
    assert snapshot["status"] == "completed"
    assert snapshot["kind"] == "questions"
    assert snapshot["target"] == body["session_id"]
    assert snapshot["artifact"] == {"session_id": body["session_id"], "questions": 3, "answered": 3, "failed": []}
    asked = [entry["question"] for entry in rag.asked]
    assert asked == ["Who signed the minutes?", "When was the pier closed?", "Where?"]
    assert {entry["session_id"] for entry in rag.asked} == {body["session_id"]}
    assert all(entry["independent"] and entry["require_session"] for entry in rag.asked)
    assert {entry["collection"] for entry in rag.asked} == {"alpha"}
    assert rag.sessions.rows[body["session_id"]]["turns"] == 3
    # Its answers are read back from history only, so each verdict is stored on its turn.
    assert [update["turn_idx"] for update in rag.sessions.validation_updates] == [0, 1, 2]


def test_every_question_is_asked_under_the_settings_the_run_started_with(client: TestClient, rag: _RunRAG) -> None:
    """Answer-from target, filters and the reasoning switch are frozen at start and sent with each question.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
    """
    rule = {"field": "mimetype", "operator": "eq", "value": "application/pdf"}
    response = _start(client, "Who?\nWhen?", retrieval_target="documents", reasoning=True, metadata_filters=[rule])

    _wait(client, response.json()["job_id"])
    assert [entry["retrieval_target"] for entry in rag.asked] == ["documents", "documents"]
    assert all(entry["metadata_filters_active"] for entry in rag.asked)
    assert [entry["metadata_filter_rules"][0].value for entry in rag.asked] == ["application/pdf"] * 2


@pytest.mark.parametrize(
    ("text", "detail"),
    [
        ("\n  \n", {"code": "empty", "limit": None, "index": None}),
        ("a?\nb?\nc?\n", {"code": "too_many", "limit": 2, "index": None}),
        ("short?\n" + "x" * 11, {"code": "too_long", "limit": 10, "index": 2}),
    ],
    ids=["empty", "too many", "too long"],
)
def test_a_list_over_a_limit_is_refused_whole_and_opens_no_chat(
    client: TestClient, rag: _RunRAG, monkeypatch: pytest.MonkeyPatch, text: str, detail: dict[str, Any]
) -> None:
    """422 with the code, the limit and the first long question's number; no chat, no question asked.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
        text (str): The file's text.
        detail (dict[str, Any]): The expected refusal.
    """
    monkeypatch.setattr(api_module, "QUESTION_LIST", QuestionListConfig(max_questions=2, max_chars=10))

    response = _start(client, text)

    assert response.status_code == 422
    assert response.json()["detail"] == detail
    assert rag.sessions.rows == {}
    assert rag.asked == []


def test_the_config_advertises_the_limits_in_force(client: TestClient) -> None:
    """The SPA checks a file against the same limits before it sends it.

    Args:
        client (TestClient): The running app.
    """
    config = client.get("/config").json()

    assert config["question_list_max_questions"] == api_module.QUESTION_LIST.max_questions
    assert config["question_list_max_chars"] == api_module.QUESTION_LIST.max_chars


def test_a_second_list_in_the_same_collection_is_refused_with_the_first(client: TestClient, rag: _RunRAG) -> None:
    """409 naming the run in flight and its chat; the second request leaves no chat of its own.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
    """
    rag.held["Who?"] = threading.Event()
    first = _start(client, "Who?\nWhen?").json()
    _until(lambda: rag.asked)

    second = _start(client, "Where?")

    assert second.status_code == 409
    assert second.json()["detail"]["job_id"] == first["job_id"]
    assert second.json()["detail"]["session_id"] == first["session_id"]
    assert list(rag.sessions.rows) == [first["session_id"]]


def test_a_typed_turn_into_a_chat_being_filled_is_refused(client: TestClient, rag: _RunRAG) -> None:
    """Both chat routes refuse with 409 ``question_run_active`` until the run ends, then answer again.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
    """
    rag.held["Who?"] = threading.Event()
    run = _start(client, "Who?").json()
    _until(lambda: rag.asked)
    turn = {"question": "And then?", "collection": "alpha", "session_id": run["session_id"]}

    refused = client.post("/query", json=turn)
    streamed = client.post("/stream_query", json=turn)
    stateless = client.post("/query", json={**turn, "retrieval_mode": "stateless"})
    rag.held["Who?"].set()
    _wait(client, run["job_id"])
    after = client.post("/query", json=turn)

    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "question_run_active"
    assert streamed.status_code == 409
    assert stateless.status_code == 200
    assert after.status_code == 200


def test_a_failed_question_is_numbered_and_the_run_goes_on(
    client: TestClient, rag: _RunRAG, manager: IngestJobManager
) -> None:
    """The failed question's number rides the progress frames and the result; the others are answered.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
        manager (IngestJobManager): The registry.
    """
    rag.failing.add("When?")
    run = _start(client, "Who?\nWhen?\nWhere?").json()

    snapshot = _wait(client, run["job_id"])

    assert snapshot["status"] == "completed"
    assert snapshot["artifact"]["answered"] == 2
    assert snapshot["artifact"]["failed"] == [2]
    progress = [payload for event, payload in _frames(manager, run["job_id"]) if event == "questions_progress"]
    assert progress[-1] == {
        "job_id": run["job_id"],
        "message": "Question 3 of 3",
        "done": 3,
        "total": 3,
        "answered": 2,
        "failed": [2],
    }


def test_failures_in_a_row_stop_the_run(client: TestClient, rag: _RunRAG, manager: IngestJobManager) -> None:
    """After three failed questions in a row the run fails with a coded warning and asks no more.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
        manager (IngestJobManager): The registry.
    """
    rag.failing.update({"a?", "b?", "c?", "d?"})
    run = _start(client, "a?\nb?\nc?\nd?").json()

    snapshot = _wait(client, run["job_id"])

    assert snapshot["status"] == "failed"
    assert snapshot["error"] == "Question run failed."
    assert [entry["question"] for entry in rag.asked] == ["a?", "b?", "c?"]
    warnings = [payload for event, payload in _frames(manager, run["job_id"]) if event == "warning"]
    assert [(w["code"], w["failed"]) for w in warnings] == [("questions_aborted", [1, 2, 3])]
    # No question was answered, so the run leaves no empty chat behind.
    assert rag.sessions.rows == {}


def test_a_stop_lands_between_questions_and_keeps_what_was_answered(
    client: TestClient, rag: _RunRAG, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The question in flight finishes and stays; the next is never asked; uploads keep their preprocessing.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
    """
    dropped: list[str] = []
    pool = api_module.get_preprocess_pool()
    monkeypatch.setattr(pool, "cancel_collection", lambda physical: dropped.append(physical) or 0)
    rag.held["Who?"] = threading.Event()
    run = _start(client, "Who?\nWhen?").json()
    _until(lambda: rag.asked)

    assert client.post(f"/ingest/jobs/{run['job_id']}/cancel").status_code == 202
    rag.held["Who?"].set()
    snapshot = _wait(client, run["job_id"])

    assert snapshot["status"] == "cancelled"
    assert [entry["question"] for entry in rag.asked] == ["Who?"]
    assert rag.sessions.rows[run["session_id"]]["turns"] == 1
    assert dropped == []


def test_a_chat_deleted_mid_run_ends_the_run_and_stays_deleted(
    client: TestClient, rag: _RunRAG, manager: IngestJobManager
) -> None:
    """The question in flight is refused at storing time, the run ends cancelled, and nothing recreates the chat.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
        manager (IngestJobManager): The registry.
    """
    rag.held["Who?"] = threading.Event()
    run = _start(client, "Who?\nWhen?").json()
    _until(lambda: rag.asked)

    assert client.delete(f"/sessions/{run['session_id']}").status_code == 200
    rag.held["Who?"].set()
    snapshot = _wait(client, run["job_id"])

    assert snapshot["status"] == "cancelled"
    assert run["session_id"] not in rag.sessions.rows
    assert [entry["question"] for entry in rag.asked] == ["Who?"]
    warnings = [payload["code"] for event, payload in _frames(manager, run["job_id"]) if event == "warning"]
    assert warnings == ["session_gone"]


def test_a_chat_deleted_between_questions_is_noticed_before_the_next_is_asked(client: TestClient, rag: _RunRAG) -> None:
    """The run checks its chat before each question, so a deletion costs no further model call.

    Args:
        client (TestClient): The running app.
        rag (_RunRAG): The RAG double.
    """
    rag.after["Who?"] = lambda: rag.sessions.rows.clear()
    run = _start(client, "Who?\nWhen?").json()

    snapshot = _wait(client, run["job_id"])

    assert snapshot["status"] == "cancelled"
    assert [entry["question"] for entry in rag.asked] == ["Who?"]
    assert rag.sessions.rows == {}


def test_no_question_text_reaches_frames_snapshots_or_the_log(
    client: TestClient, manager: IngestJobManager, loguru_caplog_info: LogCaptureFixture
) -> None:
    """Counts and numbers only: the questions are the user's words, and they are dropped when the run ends.

    Args:
        client (TestClient): The running app.
        manager (IngestJobManager): The registry.
        loguru_caplog_info (LogCaptureFixture): Captures loguru at INFO.
    """
    run = _start(client, f"Who signed the {SECRET} minutes?\nWhen?").json()

    snapshot = _wait(client, run["job_id"])

    assert SECRET not in json.dumps(snapshot)
    assert all(SECRET not in frame for frame in manager._jobs[run["job_id"]].history())
    assert SECRET not in loguru_caplog_info.text
    assert manager._jobs[run["job_id"]].payload is None


def test_each_question_is_audited_like_a_typed_turn_and_the_run_once(
    client: TestClient, audit_stream: io.StringIO
) -> None:
    """One ``query`` per question (by hash, numbered, with its ``ai_call``), then one ``chat.questions``.

    Args:
        client (TestClient): The running app.
        audit_stream (io.StringIO): The test's audit stream.
    """
    headers = {PURPOSE_HEADER: encode_purpose("case-0001", "weekly review")}
    run = client.post(
        "/sessions/question-runs",
        json={"collection": "alpha", "text": f"Who signed the {SECRET} minutes?\nWhen?"},
        headers=headers,
    ).json()
    _wait(client, run["job_id"])

    events = [json.loads(line) for line in audit_stream.getvalue().splitlines()]
    ops = [event for event in events if event["action"] != "lifecycle" and event["operation"] != "config.audit"]
    queries = [event for event in ops if event["operation"] == "chat.query"]
    answers = [event for event in ops if event["operation"] == "chat.answer"]
    (whole,) = [event for event in ops if event["operation"] == "chat.questions"]

    assert [event["criteria"]["question_index"] for event in queries] == [1, 2]
    assert queries[0]["criteria"]["question_sha256"] == sha256_text(f"Who signed the {SECRET} minutes?")
    assert all(event["criteria"]["independent"] for event in queries)
    assert {event["criteria"]["job_id"] for event in queries} == {run["job_id"]}
    assert {event["purpose"]["case_ref"] for event in [*queries, whole]} == {"case-0001"}
    assert [answer["parent_event_id"] for answer in answers] == [event["event_id"] for event in queries]
    assert whole["outcome"] == "ok"
    assert whole["target"] == {"kind": "session", "ids": [run["session_id"]], "count": 1, "container": "alpha"}
    assert (whole["criteria"]["questions"], whole["criteria"]["answered"], whole["criteria"]["failed"]) == (2, 2, 0)
    assert SECRET not in audit_stream.getvalue()


def test_a_list_needs_a_purpose_where_queries_do(rag: _RunRAG, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under a purpose rule for ``query`` a list without a stated purpose is refused before any chat opens.

    Args:
        rag (_RunRAG): The RAG double.
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
    """
    monkeypatch.setenv("AUDIT_REQUIRE_PURPOSE", "query")
    with TestClient(api_module.app) as client:
        response = _start(client, "Who?")

    assert response.status_code == 428
    assert rag.sessions.rows == {}
