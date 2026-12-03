"""SQLite-backed session manager coordinating conversations, turns, and citations."""

from __future__ import annotations

import hashlib
import itertools
import json
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
from llama_index.core import Response
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from llama_index.core.vector_stores.types import MetadataFilters
from loguru import logger
from sqlalchemy.orm import Session

from docint.agents.assessment.bounded import NoSlot
from docint.agents.assessment.split import LabelledAnswer, compose_labelled_answer
from docint.agents.context import TurnContext as AgentTurnContext
from docint.agents.turn.budget import history_allowance_tokens
from docint.agents.turn.history import (
    RECENT_EXCHANGES,
    CarriedPassage,
    ConversationTurn,
    ConversationWindow,
    build_window,
    cited_node_ids,
    last_answered,
    question_block,
    recent_positions,
)
from docint.agents.turn.loop import AgentResult, ToolsUnavailable
from docint.agents.turn.scope import EvidenceDoesNotFit
from docint.agents.turn.workbench_tool import PythonTurn
from docint.agents.types import AgentProgress, AnswerMode, PriorTurn
from docint.core.retention import ExpiringItem, inherit
from docint.core.retention_sources import source_expiry
from docint.core.retrieval.visual import DEFAULT_RETRIEVAL_TARGET, RetrievalTarget
from docint.core.state.base import _make_session_maker
from docint.core.state.citation import Citation
from docint.core.state.conversation import Conversation
from docint.core.state.turn import Turn
from docint.core.state.turn_analysis import TurnAnalysis, analysis_summary, stamp_analysis
from docint.core.summary.units import source_file_hash
from docint.utils.env_cfg import load_agent_env

if TYPE_CHECKING:
    from docint.core.rag import RAG


def _log_turn_summary(
    *,
    collection: str,
    session_id: str | None,
    turn_idx: int | None,
    response: dict[str, Any],
    elapsed_s: float,
) -> None:
    """Log one line describing a finished chat turn.

    A turn produced no success-path log line at any level: every statement
    on the retrieval path was an error or a degradation, so a healthy
    backend answering questions was indistinguishable from an idle one, and
    a slow turn left nothing to attribute the time to.

    Everything below already exists on the response and was discarded —
    retrieval mode, scope size, the three-state rerank stamp, the source
    counts.

    **The query and the answer are never logged**, only their shapes. That
    is the whole reason this takes a response dict rather than the text:
    there is no path here through which document or question content can
    reach the log.

    Args:
        collection (str): The physical collection the turn ran against.
        session_id (str | None): The conversation this turn belongs to.
        turn_idx (int | None): Index of the turn within that conversation.
        response (dict[str, Any]): The normalized turn payload.
        elapsed_s (float): Wall-clock seconds the turn took.
    """
    try:
        sources = response.get("sources") or []
        images = sum(1 for src in sources if isinstance(src, dict) and src.get("image_id"))
        rerank = response.get("rerank")
        if not isinstance(rerank, dict):
            # None is a third state, not a synonym for "not applied": it
            # means no reranker was in the loop at all (a scoped turn, or
            # zero sources to rank).
            rerank_state = "none"
        elif rerank.get("applied"):
            rerank_state = "applied"
        else:
            rerank_state = "failed"

        fields = [
            f"collection={collection!r}",
            f"session={session_id}",
            f"turn={turn_idx}",
            f"mode={response.get('retrieval_mode')}",
            f"target={response.get('retrieval_target')}",
            f"sources={len(sources)}",
            f"images={images}",
            f"rerank={rerank_state}",
            f"duration={elapsed_s:.1f}s",
        ]
        scoped = response.get("scoped_chunk_count")
        if scoped is not None:
            fields.insert(4, f"scoped_chunks={scoped}")
        agent = response.get("agent")
        if isinstance(agent, dict):
            # Counts and protocol tokens only: agent.actions carry user-derived queries.
            fields.insert(-1, f"answer={response.get('answer_mode') or 'lookup'}")
            fields.insert(-1, f"steps={agent.get('steps')}")
            fields.insert(-1, f"outcome={agent.get('answer')}")
            fields.insert(-1, f"reason={agent.get('reason') or 'none'}")
        logger.info("Turn complete | {}", " ".join(fields))
    except Exception:
        # A turn has already been answered and persisted by this point.
        # Describing it must not be able to undo that.
        pass


def _load_trail(raw: str | None) -> dict[str, Any] | None:
    """Parse a turn's persisted agent trail.

    Args:
        raw (str | None): The stored JSON, or ``None`` on a turn without one.

    Returns:
        dict[str, Any] | None: The trail, or ``None`` when absent or unreadable.
    """
    if not raw:
        return None
    try:
        trail = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return trail if isinstance(trail, dict) else None


def _load_analysis(raw: str | None) -> dict[str, Any] | None:
    """Parse a stored analysis's payload.

    Args:
        raw (str | None): The stored JSON.

    Returns:
        dict[str, Any] | None: The analysis, or ``None`` when absent or unreadable.
    """
    if not raw:
        return None
    try:
        analysis = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return analysis if isinstance(analysis, dict) else None


def _stamped(
    analyses: Sequence[Mapping[str, Any]], *, question: str, session_id: str, turn_idx: int
) -> list[dict[str, Any]]:
    """Stamp a turn's analyses as they are stored, each under the id minted for it.

    Args:
        analyses (Sequence[Mapping[str, Any]]): The analyses, in order, each with its ``id``.
        question (str): The message the turn answered.
        session_id (str): The turn's session.
        turn_idx (int): The turn's index in it.

    Returns:
        list[dict[str, Any]]: The stamped analyses (see :func:`~docint.core.state.turn_analysis.stamp_analysis`).
    """
    return [
        stamp_analysis(
            analysis, analysis_id=str(analysis["id"]), question=question, session_id=session_id, turn_idx=turn_idx
        )
        for analysis in analyses
    ]


def _load_topic_focus(raw: str | None) -> dict[str, Any] | None:
    """Parse a session's persisted topic focus.

    Args:
        raw (str | None): The stored JSON, or ``None`` on a session without one.

    Returns:
        dict[str, Any] | None: ``{"run_id", "topic_id", "label"}``, or ``None``
            when absent or not of that shape.
    """
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    run_id, topic_id, label = parsed.get("run_id"), parsed.get("topic_id"), parsed.get("label", "")
    # ``bool`` is an ``int`` to isinstance; a stored ``true`` names no topic.
    if not isinstance(run_id, str) or not isinstance(topic_id, int) or isinstance(topic_id, bool):
        return None
    return {"run_id": run_id, "topic_id": topic_id, "label": label if isinstance(label, str) else ""}


def _evidence_chars(raw: str | None) -> int | None:
    """Read where a turn's source-backed part ends from its persisted trail.

    Args:
        raw (str | None): The stored trail JSON, or ``None`` on a turn without one.

    Returns:
        int | None: The recorded boundary, or ``None`` when the trail has none.
    """
    trail = _load_trail(raw)
    evidence_chars = trail.get("evidence_chars") if trail else None
    return evidence_chars if isinstance(evidence_chars, int) else None


def _answer_mode_of(turn: Turn) -> str:
    """Name how a stored turn was answered, for the readers that report it.

    A row written before the mode was stored has none. Only assessments kept a
    trail then, so on such a row a trail marks one.

    Args:
        turn (Turn): The stored turn.

    Returns:
        str: ``assessment`` or ``lookup``.
    """
    return turn.answer_mode or ("assessment" if turn.agent_trail else "lookup")


def _aware(value: datetime | None) -> datetime | None:
    """Read a stored timestamp as aware UTC (SQLite keeps them naive).

    Args:
        value (datetime | None): As stored.

    Returns:
        datetime | None: Aware UTC, or ``None``.
    """
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


class AgentTurnFallback(Exception):
    """An agent turn handed its message to the plain path before it showed anything.

    Raised by :meth:`SessionManager.stream_agent_turn` on its first ``next()``.

    Attributes:
        trail (dict[str, Any] | None): What the plain answer reports and stores as its
            ``agent`` trail; ``None`` when the client is told nothing.
    """

    def __init__(self, trail: dict[str, Any] | None = None) -> None:
        """Record the trail the plain answer reports.

        Args:
            trail (dict[str, Any] | None): The trail, or ``None``.
        """
        super().__init__("The agent turn falls back to the plain path.")
        self.trail = trail


@dataclass(frozen=True)
class AgentTurnStart:
    """How an agent turn began: its output from the first item on, or a hand-over to the plain path.

    Attributes:
        items (Iterator[AgentProgress | str | dict[str, Any]] | None): The turn's output, its
            first item included, which closes the turn when it is closed once begun; ``None``
            when the plain path answers instead.
        trail (dict[str, Any] | None): On a hand-over, the trail the plain answer reports;
            ``None`` when the client is told nothing.
    """

    items: Iterator[AgentProgress | str | dict[str, Any]] | None
    trail: dict[str, Any] | None = None


def start_agent_turn(manager: SessionManager, user_msg: str, **turn: Any) -> AgentTurnStart:
    """Start an agent turn and pull its first item, the one point at which it may still hand over.

    Args:
        manager (SessionManager): Runs the turn (:meth:`SessionManager.stream_agent_turn`).
        user_msg (str): The user's message, verbatim.
        **turn (Any): The rest of :meth:`SessionManager.stream_agent_turn`'s keywords.

    Returns:
        AgentTurnStart: The turn's output from its first item on; or, when the plain path is to
        answer instead, no output and the trail that answer reports.
    """
    stream = manager.stream_agent_turn(user_msg, **turn)
    try:
        first = next(stream, None)
    except AgentTurnFallback as fallback:
        return AgentTurnStart(items=None, trail=fallback.trail)
    return AgentTurnStart(items=_resumed(first, stream))


def _resumed(
    first: AgentProgress | str | dict[str, Any] | None,
    stream: Iterator[AgentProgress | str | dict[str, Any]],
) -> Iterator[AgentProgress | str | dict[str, Any]]:
    """Yield a turn's first item again, then the rest of the turn, which closes with it.

    Args:
        first (AgentProgress | str | dict[str, Any] | None): The item already pulled; ``None``
            when the turn yielded nothing.
        stream (Iterator[AgentProgress | str | dict[str, Any]]): The rest of the turn.

    Yields:
        AgentProgress | str | dict[str, Any]: The turn's output.
    """
    try:
        if first is not None:
            yield first
        yield from stream
    finally:
        _close(stream)


def _close(items: Iterator[Any]) -> None:
    """Close a generator now, so it hands back what it holds whoever else still references it.

    A client that stops reading closes the outermost generator; without this, the turn's own
    generators, and the model slot a suspended round holds, would wait for garbage collection.

    Args:
        items (Iterator[Any]): The generator; an iterator without ``close`` is left as it is.
    """
    close = getattr(items, "close", None)
    if callable(close):
        close()


def _fallback_trail(reason: str) -> dict[str, Any]:
    """Build the trail a plain answer reports when an agent turn handed it the message.

    Args:
        reason (str): The ``agent.reason`` token saying why.

    Returns:
        dict[str, Any]: A trail of no steps, answered as a lookup.
    """
    return {"steps": 0, "actions": [], "reason": reason, "answer": "plain"}


def _agent_answer(raw_text: str) -> tuple[AnswerMode, LabelledAnswer | None]:
    """Name how an agent turn answered: an assessment exactly when its reply carries the sentinel.

    Args:
        raw_text (str): The reply as the model wrote it, reasoning left out.

    Returns:
        tuple[AnswerMode, LabelledAnswer | None]: ``assessment`` with the labelled answer, or
        ``lookup`` with ``None`` for a reply without the sentinel, an empty one included.
    """
    labelled = compose_labelled_answer(raw_text)
    # A reply without the sentinel comes back labelled whole ("unsplit"), an empty one "empty".
    if labelled.outcome == "unsplit" or not raw_text.strip():
        return "lookup", None
    return "assessment", labelled


def _first_item(
    run: Iterator[AgentProgress | str | AgentResult],
) -> AgentProgress | str | AgentResult | None:
    """Pull an agent loop's first item; a failure that leaves the plain path open becomes a fallback.

    Nothing has been shown before the first item, so the plain path can still answer the
    turn. Logs say why in counts and tokens alone, never the endpoint's own words; a refusal of
    tools is noted at INFO, since the API, which keeps agent turns off after one, gives the warning.

    Args:
        run (Iterator[AgentProgress | str | AgentResult]): The loop's output.

    Returns:
        AgentProgress | str | AgentResult | None: The first item; ``None`` when there is none.

    Raises:
        AgentTurnFallback: When the endpoint refused tools (the trail says
            ``tools_unavailable``), the pinned evidence does not fit, no model slot came
            free, or the prompt overflowed the context window.
        Exception: Any other failure, as it came.
    """
    try:
        return next(run, None)
    except ToolsUnavailable as exc:
        logger.info(
            "The chat endpoint refused a request offering tools (HTTP {}); answering as a lookup",
            getattr(exc.__cause__, "status_code", None),
        )
        raise AgentTurnFallback(_fallback_trail("tools_unavailable")) from exc
    except EvidenceDoesNotFit as exc:
        logger.warning("Pinned evidence does not fit an agent turn ({} passages); answering as a lookup", exc.passages)
        raise AgentTurnFallback from exc
    except NoSlot as exc:
        logger.warning("No model slot came free for an agent turn; answering as a lookup")
        raise AgentTurnFallback from exc
    except ValueError as exc:
        if "context window" not in str(exc).lower():
            raise
        logger.warning(
            "An agent turn overflowed the model's context window before it showed anything; answering as a lookup"
        )
        raise AgentTurnFallback from exc


def _answer_plain(engine: Any, user_msg: str, *, retrieval_query: str) -> Any:
    """Retrieve with the rewritten query, then answer the user's own words.

    The rewrite exists to find evidence. The answer is asked the message as typed, with the
    rewrite labelled beside it (:func:`question_block`), so a follow-up such as "Are those all?"
    is answered as asked.

    Args:
        engine (Any): The turn's query engine: its ``retrieve`` finds and ranks, its ``synthesize`` answers.
        user_msg (str): The user's message, verbatim.
        retrieval_query (str): The history-resolved rewrite, what retrieval runs on.

    Returns:
        Any: The engine's response, which streams when the engine does.
    """
    nodes = engine.retrieve(QueryBundle(retrieval_query))
    return engine.synthesize(QueryBundle(question_block(user_msg, retrieval_query)), nodes)


class SessionCollectionMismatchError(Exception):
    """Raised when a chat turn targets a session pinned to another collection.

    A conversation is pinned (on creation) to the physical collection it was
    started under. Resuming it against a different collection would retrieve
    evidence from the wrong corpus, so the runtime refuses the turn and the API
    layer surfaces it as HTTP 409.
    """

    def __init__(self, *, session_id: str, pinned: str, requested: str) -> None:
        """Initialize the mismatch error.

        Args:
            session_id (str): The conversation id that was reused.
            pinned (str): The physical collection the session is pinned to.
            requested (str): The physical collection the request resolved to.
        """
        self.session_id = session_id
        self.pinned = pinned
        self.requested = requested
        super().__init__(f"Session '{session_id}' is pinned to collection '{pinned}', not '{requested}'.")


class SessionGoneError(Exception):
    """Raised when a turn that must land in an existing session finds it deleted.

    A question-list run writes into the session its route created. If the user,
    retention or a collection delete removed that session meanwhile, writing the
    turn would quietly create it again, so the turn is refused instead.
    """

    def __init__(self, session_id: str) -> None:
        """Initialize the error.

        Args:
            session_id (str): The session that no longer exists.
        """
        self.session_id = session_id
        super().__init__(f"Session '{session_id}' no longer exists.")


@dataclass(slots=True)
class SessionManager:
    """Owns chat session state, persistence, and exports.

    The runtime is **per request, not per instance**: ``start_session`` only
    ensures the persistent conversation row exists and ``chat`` / ``stream_chat``
    take the ``(session_id, owner)`` explicitly and build their engine + memory
    as locals. No per-turn state (active session id, owner, chat engine) is held
    on the instance, so concurrent turns from different principals on the shared
    FastAPI threadpool can never cross-attribute. The active *collection* is
    likewise per request, carried by :meth:`docint.core.rag.RAG.collection_scope`
    (a :class:`contextvars.ContextVar`), and read here via
    ``self.rag.qdrant_collection``.
    """

    rag: RAG
    agent_contexts: dict[str, AgentTurnContext] = field(default_factory=dict, init=False)
    _agent_contexts_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _SessionMaker: Any | None = field(default=None, init=False, repr=False)
    session_store: str = field(default="", init=False)

    def __post_init__(self) -> None:
        """Post-initialization to set up the session store."""
        self.session_store = self.rag.session_store

    def init_session_store(self, db_url: str | None = None) -> None:
        """Initialize the session store.

        Args:
           db_url (str | None): Optional database URL to override default.
        """
        if db_url:
            self.session_store = db_url
        self._SessionMaker = _make_session_maker(self.session_store)

    def reset_runtime(self) -> None:
        """No-op retained for backward compatibility.

        Per-turn chat state is no longer held on the instance -- it is threaded
        per request and built as locals -- so there is nothing to reset. The
        method (and its caller ``RAG.reset_session_state``) is kept so
        collection switches and existing call sites/tests work unchanged.
        """
        return None

    def start_session(
        self, requested_id: str | None = None, owner: str | None = None, *, require_existing: bool = False
    ) -> str:
        """Ensure a conversation row exists and return its id (no runtime state).

        Pure and idempotent: it mints an id when none is supplied, ensures the
        per-session agent context, and ensures the persistent ``Conversation``
        row (stamping ``owner`` and the active ``collection_name`` on creation
        via :meth:`_load_or_create_convo`). It deliberately builds **no** chat
        engine or memory and mutates **no** instance state, so concurrent
        callers never interfere; the engine is built per turn inside
        :meth:`chat` / :meth:`stream_chat`.

        Args:
            requested_id (str | None, optional): The ID of the session to start
                or resume. A new UUID is minted when omitted. Defaults to None.
            owner (str | None, optional): The principal that owns this session.
                Stamped on a newly created conversation only. Defaults to None.
            require_existing (bool): Refuse to create the row; the session must
                already exist.

        Returns:
            str: The ID of the started or resumed session.

        Raises:
            SessionCollectionMismatchError: If ``requested_id`` names an existing
                conversation pinned to a different collection than the request's
                active collection.
            SessionGoneError: With ``require_existing``, when the row is gone.
        """
        if not requested_id:
            requested_id = str(uuid.uuid4())

        # Ensure the per-session agent context exists (thread-safe).
        self.get_agent_context(requested_id)

        with self._session_scope() as s:
            self._load_or_create_convo(s, requested_id, owner, require_existing=require_existing)
        return requested_id

    def get_agent_context(self, session_id: str) -> AgentTurnContext:
        """Return the agent context for a session, creating it if missing.

        Access is guarded by a lock so concurrent turns for distinct sessions
        can initialize their contexts without racing on the shared dict.

        Args:
            session_id (str): The ID of the session.

        Returns:
            AgentTurnContext: The agent context for the session.
        """
        with self._agent_contexts_lock:
            return self.agent_contexts.setdefault(session_id, AgentTurnContext(session_id=session_id))

    def _get_session_context(self, session_id: str) -> str:
        """Build a context string from rolling summary plus recent unsummarized turns.

        Args:
            session_id (str): The ID of the session.

        Returns:
            str: The context string.
        """
        with self._session_scope() as s:
            conv = s.get(Conversation, session_id)
            if not conv:
                return ""

            summary = cast(str | None, conv.rolling_summary) or ""
            turns = conv.turns

            # Reconstruct recent history not covered by summary
            # Matches logic in _maybe_update_summary (every 5 turns)
            # If turns=6, 6%5=1, last 1 turn is not in summary.
            # If turns=4, 4%5=4, last 4 turns are not in summary.
            remainder = len(turns) % 5

            if remainder == 0:
                return summary

            recent_turns = turns[-remainder:]
            parts = []
            if summary:
                parts.append(summary)

            for t in recent_turns:
                parts.append(f"User: {t.user_text}\nAssistant: {t.model_response}")

            return "\n\n".join(parts)

    def _bind_prior_turn_context(
        self,
        engine: Any,
        prior_turn: PriorTurn | None,
    ) -> None:
        """Bind ``{prior_turn_context}`` on the engine's QA/refine templates.

        Uses :meth:`llama_index.core.PromptTemplate.partial_format` to
        override the default sentinel set in
        :meth:`docint.core.rag.RAG._build_grounded_text_qa_template`.

        Only the source-backed part of the exchange is bound
        (:meth:`PriorTurn.evidence_only`): every lookup path binds here, and a
        grounded prompt must never carry an assessment's judgement as if a
        source had said it. No-op when nothing remains to bind (the default
        sentinel renders fine as-is). Failures (e.g., the engine does not expose
        ``update_prompts``) are logged and swallowed because the prior-turn
        block is a soft enhancement; the engine remains usable with the
        default binding.

        Args:
            engine: The active query engine (typically a ``RetrieverQueryEngine``).
            prior_turn: The immediately preceding user/assistant exchange, if any.
        """
        if prior_turn is None:
            return
        prior_turn = prior_turn.evidence_only()
        if prior_turn is None:
            return
        update_prompts = getattr(engine, "update_prompts", None)
        if update_prompts is None:
            return
        profile = self.rag._infer_collection_profile()
        social_table = bool(profile.get("is_social_table"))
        prior_turn_block = (
            f"Previous user question: {prior_turn.user_text.strip()}\n"
            f"Previous assistant answer: {prior_turn.assistant_text.strip()}"
        )
        try:
            qa_tmpl = self.rag._build_grounded_text_qa_template(social_table=social_table).partial_format(
                prior_turn_context=prior_turn_block
            )
            refine_tmpl = self.rag._build_grounded_refine_template(social_table=social_table).partial_format(
                prior_turn_context=prior_turn_block
            )
            update_prompts(
                {
                    "response_synthesizer:text_qa_template": qa_tmpl,
                    "response_synthesizer:refine_template": refine_tmpl,
                }
            )
        except Exception as exc:
            logger.warning(
                "Failed to bind prior_turn_context on query engine; continuing with the default sentinel: {}",
                exc,
            )

    def _retrieval_mode(self, scoped_node_ids: Sequence[str] | None) -> str:
        """Name how this turn found its evidence.

        A scoped turn ran no retrieval at all, so it reports ``"scoped"``
        rather than a rewrite/response-mode label — that is what lets a client
        tell a hand-picked answer from an ordinary one that merely looked like
        it. Shared by :meth:`chat` and :meth:`stream_chat` so the two can never
        disagree about what happened.

        Args:
            scoped_node_ids (Sequence[str] | None): The turn's pinned scope, if any.

        Returns:
            str: The retrieval mode reported to the caller.
        """
        if scoped_node_ids:
            return "scoped"
        return f"rewrite_{self.rag._resolve_chat_response_mode().value}"

    def chat(
        self,
        user_msg: str,
        *,
        session_id: str | None = None,
        owner: str | None = None,
        metadata_filters: MetadataFilters | None = None,
        metadata_filters_active: bool = False,
        metadata_filter_rules: Sequence[Any] | None = None,
        vector_store_kwargs: dict[str, Any] | None = None,
        prior_turn: PriorTurn | None = None,
        skip_query_rewrite: bool | None = None,
        scoped_node_ids: Sequence[str] | None = None,
        replace_turn_idx: int | None = None,
        retrieval_target: RetrievalTarget = DEFAULT_RETRIEVAL_TARGET,
        agent: bool = False,
        independent: bool = False,
        require_session: bool = False,
    ) -> dict[str, Any]:
        """Handle a chat message from the user.

        The grounded pipeline retrieves with the rewritten query and answers
        the message itself, the rewrite labelled beside it (see :func:`_answer_plain`).

        Args:
            user_msg (str): The message from the user.
            session_id (str | None): The conversation to append this turn to.
                Threaded explicitly per request (never read from shared state);
                a new session is minted when ``None``.
            owner (str | None): The principal that owns the session. Used when
                creating the conversation row so the turn is attributed
                correctly under concurrency.
            metadata_filters (MetadataFilters | None): Optional vector-store
                metadata filters for this turn only.
            metadata_filters_active (bool): Whether a request-scoped metadata
                filter was supplied.
            metadata_filter_rules (Sequence[Any] | None): Optional raw request
                filter payloads for post-filtering auxiliary image sources.
            scoped_node_ids (Sequence[str] | None): When set, answer from
                exactly these chunks instead of retrieving — the session's
                pinned search scope.
            vector_store_kwargs (dict[str, Any] | None): Optional native
                vector-store query kwargs.
            prior_turn (PriorTurn | None): Prior user/assistant exchange.
                When provided, the ``prior_turn_context`` placeholder is
                bound on the engine's generation templates so the
                synthesizer can quote and elaborate on the prior assistant
                answer. The binding goes on an engine built for this turn,
                never on the collection's cached one, which every request
                shares and nothing resets.
            skip_query_rewrite (bool | None): Whether to skip the internal
                ``rewrite_retrieval_query``. Defaults to ``None``, which
                skips the rewrite exactly when ``prior_turn`` is supplied
                (the agent orchestrator already produced a history-aware
                query). Pass ``False`` to bind ``prior_turn`` for generation
                while still running the internal retrieval rewrite (the
                ``/stream_query`` path); pass ``True`` to skip it regardless.
            replace_turn_idx (int | None): When set, overwrite this existing
                turn instead of appending one — the corrective retry's second
                attempt. The rolling summary is left alone in that case: the
                turn count has not changed, and folding in the answer that was
                just discarded would poison later context.
            retrieval_target (RetrievalTarget): Which evidence may answer the
                turn: ``all``, ``documents`` or ``visual``. A scope outranks
                it. See :mod:`docint.core.retrieval.visual`.
            agent (bool): Answer as an agent turn (see
                :meth:`stream_agent_turn`). It runs ahead of the history
                rewrite, which only a turn that falls
                back to the grounded pipeline pays for; that fallback binds no
                prior turn, since the engine may be the shared one. ``False``
                (default) runs the grounded pipeline unchanged.
            independent (bool): Answer the message as if the session held no
                earlier turns — an agent turn reads no window, a plain one
                retrieves with the message itself and binds no prior turn —
                while still storing the turn in it. A question of a list is
                answered this way, so its answer does not depend on the
                questions before it. The rolling summary still advances, so a
                turn typed afterwards reads the session as usual.
            require_session (bool): The session must already exist, now and
                when the turn is stored; a deleted one is never created again.

        Returns:
            dict[str, Any]: The response data, including ``turn_idx`` — the
                index of the persisted turn, an internal join key callers use
                to attach validation or to replace the turn on a retry.

        Raises:
            ValueError: If the user message is empty.
            SessionGoneError: With ``require_session``, when the session is gone.
        """
        if not user_msg.strip():
            logger.error("ValueError: Chat prompt cannot be empty.")
            raise ValueError("Chat prompt cannot be empty.")

        turn_started_at = time.monotonic()
        # A scope must never reuse the cached engine: that one retrieves.
        # Neither may a non-default target: the cached engine is the
        # ``all`` one, and reusing it would answer a visual turn from text.
        own_engine = bool(
            scoped_node_ids
            or metadata_filters is not None
            or vector_store_kwargs
            or retrieval_target != DEFAULT_RETRIEVAL_TARGET
        )
        engine = (
            self.rag.build_query_engine(
                metadata_filters=metadata_filters,
                vector_store_kwargs=vector_store_kwargs,
                metadata_filter_rules=metadata_filter_rules,
                metadata_filters_active=metadata_filters_active,
                scoped_node_ids=scoped_node_ids,
                retrieval_target=retrieval_target,
            )
            if own_engine
            else self.rag.query_engine
        )
        if engine is None:
            # Mirror RAG.run_query's lazy fallback: a default-path chat after a
            # collection switch can legitimately see query_engine=None.
            logger.debug("Query engine not initialized; building lazily for SessionManager.chat.")
            engine = self.rag.build_query_engine()
            self.rag.query_engine = engine

        # Resolve the session per request: ``start_session`` is pure/idempotent
        # (ensures the row, enforces the collection pin) and returns the id we
        # persist under -- no shared instance field is read.
        session_id = self.start_session(session_id, owner=owner, require_existing=require_session)
        coverage_unit = str(self.rag._infer_collection_profile().get("coverage_unit") or "documents")

        fallback_trail: dict[str, Any] | None = None
        if agent:
            started = start_agent_turn(
                self,
                user_msg,
                engine=engine,
                scoped_node_ids=scoped_node_ids,
                coverage_unit=coverage_unit,
                metadata_filters_active=metadata_filters_active,
                metadata_filter_rules=metadata_filter_rules,
                vector_store_kwargs=vector_store_kwargs,
                retrieval_target=retrieval_target,
                session_id=session_id,
                owner=owner,
                replace_turn_idx=replace_turn_idx,
                turn_started_at=turn_started_at,
                persist=True,
                independent=independent,
                require_session=require_session,
            )
            if started.items is not None:
                final: dict[str, Any] = {}
                for item in started.items:
                    if isinstance(item, dict):
                        final = item
                return final
            fallback_trail = started.trail
            # Bind none, like any /query lookup: the cached engine is shared and would keep it.
            prior_turn = None

        # ``skip_query_rewrite`` decouples "bind the prior turn for generation"
        # from "skip the internal retrieval rewrite". Default (``None``) skips
        # the rewrite exactly when ``prior_turn`` is supplied — the agent
        # orchestrator already produced a history-aware query, so re-running the
        # stricter SessionManager rewrite (which bans prior assistant claims)
        # would clobber it. ``/stream_query`` passes ``False`` to keep its own
        # rewrite while still binding the prior turn below.
        if independent:
            # Nothing of the session reaches the turn: no prior turn bound, no history-aware rewrite.
            prior_turn = None
            skip_query_rewrite = True
        should_skip_rewrite = prior_turn is not None if skip_query_rewrite is None else skip_query_rewrite
        if should_skip_rewrite:
            retrieval_query = user_msg.strip()
        else:
            session_context = self._get_session_context(session_id)
            retrieval_query = self.rag.rewrite_retrieval_query(
                user_msg=user_msg,
                conversation_context=session_context,
            )
        retrieval_mode = self._retrieval_mode(scoped_node_ids)

        if not own_engine and prior_turn is not None and prior_turn.evidence_only() is not None:
            # The cached engine serves every request on the collection; a bound turn would stay on it.
            engine = self.rag.build_query_engine()
        self._bind_prior_turn_context(engine, prior_turn)
        resp = _answer_plain(engine, user_msg, retrieval_query=retrieval_query)
        response = self.rag._normalize_response_data(
            user_msg,
            resp,
            metadata_filters_active=metadata_filters_active,
            metadata_filter_rules=metadata_filter_rules,
            retrieval_query=retrieval_query,
            coverage_unit=coverage_unit,
            retrieval_mode=retrieval_mode,
        )
        response["retrieval_target"] = retrieval_target
        if retrieval_target == "visual" and not scoped_node_ids and response.get("visual") is None:
            # See RAG.run_query: zero is a degraded visual turn, absent is a
            # turn that never targeted imagery.
            response["visual"] = {"images_attached": 0}
        if scoped_node_ids:
            response["scoped_chunk_count"] = len(list(scoped_node_ids))
        if fallback_trail is not None:
            response["agent"] = fallback_trail
        response["turn_idx"] = self._persist_turn(
            session_id,
            user_msg,
            resp,
            response,
            owner=owner,
            replace_idx=replace_turn_idx,
            agent_trail=fallback_trail,
            answer_mode="lookup",
            require_existing=require_session,
        )
        if replace_turn_idx is None:
            self._maybe_update_summary(session_id)
        _log_turn_summary(
            collection=self.rag.qdrant_collection,
            session_id=session_id,
            turn_idx=response.get("turn_idx"),
            response=response,
            elapsed_s=time.monotonic() - turn_started_at,
        )
        return response

    def stream_chat(
        self,
        user_msg: str,
        *,
        session_id: str | None = None,
        owner: str | None = None,
        metadata_filters: MetadataFilters | None = None,
        metadata_filters_active: bool = False,
        metadata_filter_rules: Sequence[Any] | None = None,
        vector_store_kwargs: dict[str, Any] | None = None,
        prior_turn: PriorTurn | None = None,
        skip_query_rewrite: bool | None = None,
        scoped_node_ids: Sequence[str] | None = None,
        replace_turn_idx: int | None = None,
        retrieval_target: RetrievalTarget = DEFAULT_RETRIEVAL_TARGET,
        agent: bool = False,
        retrieval_query: str | None = None,
        fallback_trail: dict[str, Any] | None = None,
    ) -> Iterator[AgentProgress | str | dict[str, Any]]:
        """Handle a streaming chat message from the user.

        Retrieves and answers as :meth:`chat` does.

        Args:
            user_msg (str): The message from the user.
            session_id (str | None): The conversation to append this turn to.
                Threaded explicitly per request (never read from shared state);
                a new session is minted when ``None``.
            owner (str | None): The principal that owns the session. Used when
                creating the conversation row so the turn is attributed
                correctly under concurrency.
            metadata_filters (MetadataFilters | None): Optional vector-store
                metadata filters for this turn only.
            metadata_filters_active (bool): Whether a request-scoped metadata
                filter was supplied.
            metadata_filter_rules (Sequence[Any] | None): Optional raw request
                filter payloads for post-filtering auxiliary image sources.
            scoped_node_ids (Sequence[str] | None): When set, answer from
                exactly these chunks instead of retrieving — the session's
                pinned search scope.
            vector_store_kwargs (dict[str, Any] | None): Optional native
                vector-store query kwargs.
            prior_turn (PriorTurn | None): Prior user/assistant exchange.
                See :meth:`chat` for semantics.
            skip_query_rewrite (bool | None): See :meth:`chat`. The
                ``/stream_query`` path passes ``False`` to keep its internal
                retrieval rewrite while binding the prior turn for generation.
            replace_turn_idx (int | None): See :meth:`chat`. Set by the
                corrective retry so its second answer overwrites the rejected
                one rather than appending a turn the user never asked for.
            retrieval_target (RetrievalTarget): Which evidence may answer the
                turn: ``all``, ``documents`` or ``visual``. A scope outranks
                it. See :mod:`docint.core.retrieval.visual`.
            agent (bool): See :meth:`chat`. A turn that falls back binds the
                source-backed part of ``prior_turn``: its engine is its own.
            retrieval_query (str | None): A query to retrieve with as given, in
                place of the rewrite: the corrective retry's reformulation. The
                answer is still asked ``user_msg``, the query labelled beside it
                (see :func:`_answer_plain`). ``None`` rewrites, or skips the
                rewrite as ``skip_query_rewrite`` says.
            fallback_trail (dict[str, Any] | None): The trail of an agent turn
                that handed this turn to the plain path, reported and stored
                with the plain answer: the corrective retry of such a turn
                passes its first pass's, so a reload still says why. A turn that
                falls back here reports its own.

        Yields:
            AgentProgress | str | dict[str, Any]: Chunks of text, followed by a
            dict with metadata. An agent turn also yields
            :class:`AgentProgress` steps as its tools answer.

        Raises:
            ValueError: If the user message is empty.
            RuntimeError: If the index has not been initialized.
        """
        if not user_msg.strip():
            logger.error("ValueError: Chat prompt cannot be empty.")
            raise ValueError("Chat prompt cannot be empty.")

        # Ensure index exists
        if self.rag.index is None:
            self.rag.create_index()

        if self.rag.index is None:
            raise RuntimeError("Index not initialized")

        turn_started_at = time.monotonic()
        streaming_engine = self.rag.build_query_engine(
            metadata_filters=metadata_filters,
            streaming=True,
            vector_store_kwargs=vector_store_kwargs,
            metadata_filter_rules=metadata_filter_rules,
            metadata_filters_active=metadata_filters_active,
            scoped_node_ids=scoped_node_ids,
            retrieval_target=retrieval_target,
        )

        # Resolve the session per request (see :meth:`chat`): pure/idempotent,
        # enforces the collection pin, returns the id we persist under.
        session_id = self.start_session(session_id, owner=owner)
        coverage_unit = str(self.rag._infer_collection_profile().get("coverage_unit") or "documents")

        if agent:
            started = start_agent_turn(
                self,
                user_msg,
                engine=streaming_engine,
                scoped_node_ids=scoped_node_ids,
                coverage_unit=coverage_unit,
                metadata_filters_active=metadata_filters_active,
                metadata_filter_rules=metadata_filter_rules,
                vector_store_kwargs=vector_store_kwargs,
                retrieval_target=retrieval_target,
                session_id=session_id,
                owner=owner,
                replace_turn_idx=replace_turn_idx,
                turn_started_at=turn_started_at,
                persist=True,
            )
            if started.items is not None:
                yield from started.items
                return
            fallback_trail = started.trail
            prior_turn = prior_turn.evidence_only() if prior_turn is not None else None

        # See :meth:`chat`: ``skip_query_rewrite`` decouples prior-turn binding
        # from the internal rewrite (``None`` -> skip iff ``prior_turn`` given).
        should_skip_rewrite = prior_turn is not None if skip_query_rewrite is None else skip_query_rewrite
        if retrieval_query is not None:
            retrieval_query = retrieval_query.strip()
        elif should_skip_rewrite:
            retrieval_query = user_msg.strip()
        else:
            session_context = self._get_session_context(session_id)
            retrieval_query = self.rag.rewrite_retrieval_query(
                user_msg=user_msg,
                conversation_context=session_context,
            )
        retrieval_mode = self._retrieval_mode(scoped_node_ids)

        self._bind_prior_turn_context(streaming_engine, prior_turn)
        response = _answer_plain(streaming_engine, user_msg, retrieval_query=retrieval_query)
        response_gen = getattr(response, "response_gen", None)
        if response_gen is None:
            logger.error("RuntimeError: Streaming response generator is unavailable.")
            raise RuntimeError("Streaming response generator is unavailable.")
        if hasattr(response_gen, "__aiter__"):
            logger.error("RuntimeError: Async streaming is not supported by this interface.")
            raise RuntimeError("Async streaming is not supported by this interface.")
        if not hasattr(response_gen, "__iter__"):
            logger.error("RuntimeError: Invalid streaming response generator.")
            raise RuntimeError("Invalid streaming response generator.")

        token_iter = cast(Iterator[str], response_gen)
        full_text = ""
        # response.response_gen is the generator
        for token in token_iter:
            full_text += token
            yield token

        # Create a Response object to reuse normalization logic
        final_response = Response(response=full_text, source_nodes=response.source_nodes)

        normalized = self.rag._normalize_response_data(
            user_msg,
            final_response,
            metadata_filters_active=metadata_filters_active,
            metadata_filter_rules=metadata_filter_rules,
            retrieval_query=retrieval_query,
            coverage_unit=coverage_unit,
            retrieval_mode=retrieval_mode,
        )
        normalized["retrieval_target"] = retrieval_target
        if retrieval_target == "visual" and not scoped_node_ids and normalized.get("visual") is None:
            normalized["visual"] = {"images_attached": 0}
        turn_idx = self._persist_turn(
            session_id,
            user_msg,
            final_response,
            normalized,
            owner=owner,
            replace_idx=replace_turn_idx,
            agent_trail=fallback_trail,
            answer_mode="lookup",
        )
        if replace_turn_idx is None:
            self._maybe_update_summary(session_id)

        # Yield metadata. ``turn_idx`` is an internal join key the API layer
        # uses to attach validation results after the stream completes; it
        # must be stripped before forwarding to clients.
        final: dict[str, Any] = {
            "response": normalized.get("response"),
            "sources": normalized.get("sources", []),
            "session_id": session_id,
            "reasoning": normalized.get("reasoning"),
            "retrieval_query": normalized.get("retrieval_query"),
            "coverage_unit": normalized.get("coverage_unit"),
            "retrieval_mode": normalized.get("retrieval_mode"),
            "rerank": normalized.get("rerank"),
            "retrieval_target": normalized.get("retrieval_target"),
            "visual": normalized.get("visual"),
            "turn_idx": turn_idx,
        }
        if scoped_node_ids:
            final["scoped_chunk_count"] = len(list(scoped_node_ids))
        if fallback_trail is not None:
            final["agent"] = fallback_trail
        # Logged before the yield: a client that disconnects mid-stream must
        # not be able to erase the record of a turn the backend fully paid for.
        _log_turn_summary(
            collection=self.rag.qdrant_collection,
            session_id=session_id,
            turn_idx=turn_idx,
            response=final,
            elapsed_s=time.monotonic() - turn_started_at,
        )
        yield final

    def stream_agent_turn(
        self,
        user_msg: str,
        *,
        engine: Any,
        scoped_node_ids: Sequence[str] | None,
        coverage_unit: str,
        metadata_filters_active: bool,
        metadata_filter_rules: Sequence[Any] | None,
        vector_store_kwargs: dict[str, Any] | None,
        retrieval_target: RetrievalTarget,
        session_id: str | None,
        owner: str | None,
        replace_turn_idx: int | None,
        turn_started_at: float,
        persist: bool,
        independent: bool = False,
        require_session: bool = False,
    ) -> Iterator[AgentProgress | str | dict[str, Any]]:
        """Answer one turn as an agent turn: the model reads the conversation, calls tools, and answers.

        The model reads the user's message verbatim after the session's window, read before
        this turn is stored and built for the request's reasoning, as the turn's budget is;
        a stateless turn has none. The turn starts out holding the passages the window's
        answers cite, loaded under its target and filters (see :meth:`_agent_window`). It
        writes its own searches, so there is no rewrite. A
        pinned scope is what the scoped engine retrieves, answered in one round without tools;
        an empty one is still a scope. Its reply is an assessment when it carries the sentinel,
        labelled and stored with its boundary; otherwise a lookup, whose trail answers
        ``plain``. Closing it closes the loop, so a suspended round's model slot comes back at
        once. A stored turn (``persist``, with a session and an owner) is also handed what
        ``run_python`` needs: its owner, its session and its deadline, the turn's start plus
        ``AGENT_TIME_BUDGET_S``, the loop's own.

        Args:
            user_msg (str): The user's message, verbatim.
            engine (Any): The turn's query engine, built with its filters, target and scope.
            scoped_node_ids (Sequence[str] | None): A pinned scope, if any.
            coverage_unit (str): The collection's coverage unit.
            metadata_filters_active (bool): Whether request filters are active.
            metadata_filter_rules (Sequence[Any] | None): Raw request filter rules.
            vector_store_kwargs (dict[str, Any] | None): Native query kwargs, the compiled
                filter in them.
            retrieval_target (RetrievalTarget): The turn's target.
            session_id (str | None): The conversation; ``None`` when stateless.
            owner (str | None): The owning principal.
            replace_turn_idx (int | None): Turn to overwrite instead of appending; it is left
                out of the window with every turn after it.
            turn_started_at (float): ``time.monotonic()`` at turn start.
            persist (bool): Whether to write the turn (``False`` when stateless).
            independent (bool): Read no window, as a stateless turn reads none, while the turn
                is still stored in the session (see :meth:`chat`).
            require_session (bool): Store the turn only in a session that still exists.

        Yields:
            AgentProgress | str | dict[str, Any]: Steps and answer text as they come, then the
            final payload (``turn_idx`` included, ``None`` if not persisted).

        Raises:
            AgentTurnFallback: On the first ``next()``, before anything is yielded, when the
                plain path answers instead: no room for tool replies, or a failure
                :func:`_first_item` lets fall back. After the first item every failure
                propagates and nothing is stored.
            RuntimeError: If the loop ends without a result.
        """
        scoped = bool(scoped_node_ids)
        window, carried = self._agent_window(
            None if independent else session_id,
            owner,
            replace_turn_idx,
            scoped=scoped,
            retrieval_target=retrieval_target,
            metadata_filter_rules=metadata_filter_rules,
            metadata_filters_active=metadata_filters_active,
        )
        # A scoped engine fetches exactly the pinned chunks, numbered, whatever the query.
        pinned = list(engine.retrieve(QueryBundle(user_msg))) if scoped else None
        # Only a stored turn can keep an analysis, so only it is offered ``run_python``.
        python_turn = (
            PythonTurn(owner, session_id, turn_started_at + load_agent_env().time_budget_s)
            if persist and session_id is not None and owner is not None
            else None
        )
        turn = self.rag.agent_turn(
            engine,
            retrieval_target=retrieval_target,
            scoped=scoped,
            pinned_count=len({scored.node.node_id for scored in pinned or []}),
            window=window,
            message=user_msg,
            metadata_filter_rules=metadata_filter_rules,
            metadata_filters_active=metadata_filters_active,
            vector_store_kwargs=vector_store_kwargs,
            python_turn=python_turn,
        )
        if turn is None:
            # The factory has logged the numbers.
            raise AgentTurnFallback
        run = turn.loop.run(window=window, message=user_msg, ledger=turn.ledger, pinned=pinned, carried=carried)
        result: AgentResult | None = None
        try:
            first = _first_item(run)
            for item in itertools.chain(() if first is None else (first,), run):
                if isinstance(item, AgentResult):
                    result = item
                else:
                    yield item
        finally:
            _close(run)
        if result is None:
            raise RuntimeError("The agent turn ended without a result.")
        yield self._finish_agent_turn(
            user_msg,
            result,
            scoped_node_ids=scoped_node_ids,
            coverage_unit=coverage_unit,
            metadata_filters_active=metadata_filters_active,
            metadata_filter_rules=metadata_filter_rules,
            retrieval_target=retrieval_target,
            session_id=session_id,
            owner=owner,
            replace_turn_idx=replace_turn_idx,
            turn_started_at=turn_started_at,
            persist=persist,
            require_session=require_session,
        )

    def _agent_window(
        self,
        session_id: str | None,
        owner: str | None,
        replace_turn_idx: int | None,
        *,
        scoped: bool,
        retrieval_target: RetrievalTarget,
        metadata_filter_rules: Sequence[Any] | None,
        metadata_filters_active: bool,
    ) -> tuple[ConversationWindow, list[NodeWithScore]]:
        """Build the conversation an agent turn reads before its message, with the passages it carries.

        Built at the history allowance for the request's reasoning and at the turn's ratio,
        as the turn's budget is measured: a window built for the plain allowance would leave
        a thinking model's turn no room. The passages the answers of the exchanges it sends
        cite are loaded under the turn's target and filters (see
        :meth:`~docint.core.rag.RAG.agent_carried_evidence`), each listed under its label; the
        window keeps the newest that fit. A scoped turn carries none.

        Args:
            session_id (str | None): The conversation; ``None`` when stateless.
            owner (str | None): The owning principal.
            replace_turn_idx (int | None): A turn being written over: it and every later
                turn stay out.
            scoped (bool): Whether the turn answers a pinned scope.
            retrieval_target (RetrievalTarget): The turn's target.
            metadata_filter_rules (Sequence[Any] | None): Raw request filter rules.
            metadata_filters_active (bool): Whether request filters are active.

        Returns:
            tuple[ConversationWindow, list[NodeWithScore]]: The window, empty without a session,
            and the passages its list carries, in its order, the first being ``[1]``.
        """
        if session_id is None:
            return ConversationWindow(), []
        allowance = history_allowance_tokens(self.rag.reasoning_requested)
        turns, summary = self.get_conversation(session_id, owner, before=replace_turn_idx, sources_for=RECENT_EXCHANGES)
        nodes: list[NodeWithScore] = (
            []
            if scoped
            else self.rag.agent_carried_evidence(
                cited_node_ids(turns, recent_positions(turns, allowance)),
                retrieval_target=retrieval_target,
                metadata_filter_rules=metadata_filter_rules,
                metadata_filters_active=metadata_filters_active,
            )
        )
        passages = [CarriedPassage(node_id=n.node.node_id, label=self.rag.agent_passage_label(n)) for n in nodes]
        window = build_window(
            turns,
            summary,
            allowance_tokens=allowance,
            char_token_ratio=self.rag.agent_char_token_ratio,
            carried=passages,
        )
        # The window keeps the newest run that fits, so its passages are picked by id, never sliced.
        by_id = {n.node.node_id: n for n in nodes}
        return window, [by_id[passage.node_id] for passage in window.carried]

    def _finish_agent_turn(
        self,
        user_msg: str,
        result: AgentResult,
        *,
        scoped_node_ids: Sequence[str] | None,
        coverage_unit: str,
        metadata_filters_active: bool,
        metadata_filter_rules: Sequence[Any] | None,
        retrieval_target: RetrievalTarget,
        session_id: str | None,
        owner: str | None,
        replace_turn_idx: int | None,
        turn_started_at: float,
        persist: bool,
        require_session: bool = False,
    ) -> dict[str, Any]:
        """Normalize, store and log a finished agent turn, and build its final payload.

        An assessment's sentinel becomes the localized label in the stored text, so history,
        transcripts and report exports show the boundary without knowing the protocol. The
        sources are the turn's evidence in number order. A scoped turn reports
        ``retrieval_mode="scoped"``, as the client checks; any other agent turn ``agent``. A
        stored turn's analyses get their ids here and are stored with it; the payload carries
        them as stored, which is what the turn's validator reads. A turn not stored keeps none.

        Args:
            user_msg (str): The user's message, verbatim.
            result (AgentResult): What the loop produced.
            scoped_node_ids (Sequence[str] | None): A pinned scope, if any.
            coverage_unit (str): The collection's coverage unit.
            metadata_filters_active (bool): Whether request filters are active.
            metadata_filter_rules (Sequence[Any] | None): Raw request filter rules.
            retrieval_target (RetrievalTarget): The turn's target.
            session_id (str | None): The conversation; ``None`` when stateless.
            owner (str | None): The owning principal.
            replace_turn_idx (int | None): Turn to overwrite instead of appending.
            turn_started_at (float): ``time.monotonic()`` at turn start.
            persist (bool): Whether to write the turn.
            require_session (bool): Store it only in a session that still exists.

        Returns:
            dict[str, Any]: The final payload, ``turn_idx`` included (``None`` if not persisted),
            and ``analyses``, stamped as stored (empty if not persisted).
        """
        mode, labelled = _agent_answer(result.raw_text)
        trail: dict[str, Any] = {"steps": result.steps, "actions": result.actions, "reason": result.reason}
        if labelled is None:
            trail["answer"] = "plain"
            reply = result.raw_text
        else:
            trail.update(answer=labelled.outcome, evidence_chars=labelled.evidence_chars)
            # A reply of nothing but the sentinel is no answer; the normalizer would show the token as text.
            reply = "" if labelled.outcome == "empty" else result.raw_text
        final_response = Response(response=reply, source_nodes=result.nodes)
        normalized = self.rag._normalize_response_data(
            user_msg,
            final_response,
            reason=result.reasoning,
            metadata_filters_active=metadata_filters_active,
            metadata_filter_rules=metadata_filter_rules,
            retrieval_query=None,
            coverage_unit=coverage_unit,
            retrieval_mode="scoped" if scoped_node_ids else "agent",
        )
        if labelled is not None and labelled.outcome != "empty":
            normalized["response"] = labelled.text
        normalized["retrieval_target"] = retrieval_target
        if retrieval_target == "visual" and not scoped_node_ids:
            # Zero is a visual answer that saw no pixels; absent is a turn that never targeted imagery.
            normalized["visual"] = {"images_attached": result.images_attached}

        turn_idx: int | None = None
        analyses: list[dict[str, Any]] = []
        if persist and session_id is not None:
            minted = [{**analysis, "id": uuid.uuid4().hex} for analysis in result.analyses]
            turn_idx = self._persist_turn(
                session_id,
                user_msg,
                final_response,
                normalized,
                owner=owner,
                replace_idx=replace_turn_idx,
                agent_trail=trail,
                answer_mode=mode,
                analyses=minted,
                require_existing=require_session,
            )
            analyses = _stamped(minted, question=user_msg, session_id=session_id, turn_idx=turn_idx)
            if replace_turn_idx is None:
                self._maybe_update_summary(session_id)

        final: dict[str, Any] = {
            "response": normalized.get("response"),
            "sources": normalized.get("sources", []),
            "session_id": session_id,
            "reasoning": normalized.get("reasoning"),
            "retrieval_query": normalized.get("retrieval_query"),
            "coverage_unit": normalized.get("coverage_unit"),
            "retrieval_mode": normalized.get("retrieval_mode"),
            "rerank": normalized.get("rerank"),
            "retrieval_target": retrieval_target,
            "visual": normalized.get("visual"),
            "answer_mode": mode,
            "agent": trail,
            "analyses": analyses,
            "turn_idx": turn_idx,
        }
        if scoped_node_ids:
            final["scoped_chunk_count"] = len(list(scoped_node_ids))
        _log_turn_summary(
            collection=self.rag.qdrant_collection,
            session_id=session_id,
            turn_idx=turn_idx,
            response=final,
            elapsed_s=time.monotonic() - turn_started_at,
        )
        return final

    def export_session(self, session_id: str | None = None, out_dir: str | Path = "session") -> Path:
        """Export the chat session to a directory.

        Args:
            session_id (str | None, optional): The ID of the session to export. Defaults to None.
            out_dir (str | Path, optional): The output directory. Defaults to "session".

        Returns:
            Path: The path to the exported session directory.

        Raises:
            ValueError: If the session ID is None or the session does not exist.
            RuntimeError: If the session store is not initialized.
        """
        with self._session_scope() as s:
            if session_id is None:
                raise ValueError("Session ID cannot be None.")
            conv = s.get(Conversation, session_id)
            if conv is None:
                logger.error(
                    "ValueError: No conversation found for session_id={}",
                    session_id,
                )
                raise ValueError(f"No conversation found for session_id={session_id}")

            out_dir = Path(out_dir) / session_id
            out_dir.mkdir(parents=True, exist_ok=True)

            rolling_summary = cast(str | None, conv.rolling_summary) or ""
            session_meta = {
                "schema_version": "1.1.0",
                "session_id": conv.id,
                "created_at": conv.created_at.replace(tzinfo=UTC).isoformat(),
                "turn_count": len(conv.turns),
                "rolling_summary": rolling_summary,
                "models": {
                    "embed_model_id": self.rag.embed_model_id,
                    "sparse_model_id": self.rag.sparse_model_id,
                    "rerank_model_id": self.rag.text_model_id,
                    "text_model_id": self.rag.text_model_id,
                },
                "retrieval": {
                    "similarity_top_k": self.rag.retrieve_similarity_top_k,
                    "top_n": self.rag.rerank_top_n,
                },
                "vector_store": {
                    "type": "qdrant",
                    "url": self.rag.qdrant_host,
                    "collection": self.rag.qdrant_collection,
                },
            }
            (out_dir / "session.json").write_text(
                json.dumps(session_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            with (out_dir / "messages.jsonl").open("w", encoding="utf-8") as f:
                for t in conv.turns:
                    obj = {
                        "turn_idx": t.idx,
                        "created_at": t.created_at.replace(tzinfo=UTC).isoformat(),
                        "user_text": t.user_text,
                        "rewritten_query": t.rewritten_query,
                        "assistant_text": t.model_response,
                        "reasoning": t.reasoning,
                        "answer_mode": _answer_mode_of(t),
                        "agent": _load_trail(t.agent_trail),
                    }
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")

            self._export_citations(out_dir, conv)
            self._export_transcript(out_dir, conv, rolling_summary)
            self._write_manifest(out_dir)
            return out_dir

    def init_session_store_if_needed(self) -> None:
        """Initialize the session store if it has not been initialized yet."""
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
    def _read_scope(self) -> Iterator[Session]:
        """A session whose reads all see one state of the database, until it closes.

        SQLite's Python driver runs each SELECT outside a transaction, so a write can commit
        between two reads of one method: a corrective retry writing over a turn could pair the
        old answer's text with the new answer's citations. ``BEGIN`` opens one read transaction
        before the first read, so every read sees the same state; closing the session rolls it
        back. Other databases read at their own isolation level, as
        :meth:`~docint.core.state.report_manager.ReportManager._write_scope` leaves them.

        Yields:
            Iterator[Session]: A session already inside its read transaction.
        """
        with self._session_scope() as session:
            if session.get_bind().dialect.name == "sqlite":
                session.connection().exec_driver_sql("BEGIN")
            yield session

    def _load_or_create_convo(
        self, session: Session, session_id: str, owner: str | None = None, *, require_existing: bool = False
    ) -> Conversation:
        """Load an existing conversation or create a new one.

        A pre-existing conversation keeps its recorded owner and collection;
        ``owner`` and the active collection are stamped only when the row is
        created, so a second principal cannot rebind an existing session id. The
        active collection is read from ``self.rag.qdrant_collection`` -- the
        per-request value bound by :meth:`docint.core.rag.RAG.collection_scope`.
        An existing conversation pinned to a different collection than the
        request's active one is refused.

        Args:
            session (Session): The database session.
            session_id (str): The ID of the session.
            owner (str | None, optional): Principal to stamp on a newly
                created conversation. Defaults to None.
            require_existing (bool): Refuse to create the row.

        Returns:
            Conversation: The loaded or created conversation.

        Raises:
            SessionCollectionMismatchError: When an existing conversation is
                pinned to a collection other than the request's active one.
            SessionGoneError: With ``require_existing``, when there is no row.
        """
        active_collection = self.rag.qdrant_collection
        conv = session.get(Conversation, session_id)
        if conv is None and require_existing:
            raise SessionGoneError(session_id)
        if conv is None:
            conv = Conversation(id=session_id)
            if active_collection:
                conv.collection_name = cast(Any, active_collection)
            if owner is not None:
                conv.owner = cast(Any, owner)
            session.add(conv)
            session.commit()
            return conv

        pinned = cast(str | None, conv.collection_name)
        if (
            isinstance(active_collection, str)
            and active_collection
            and isinstance(pinned, str)
            and pinned
            and pinned != active_collection
        ):
            raise SessionCollectionMismatchError(session_id=session_id, pinned=pinned, requested=active_collection)
        return conv

    def get_session_collection(self, session_id: str, owner: str | None) -> str | None:
        """Return the collection a session the caller owns is pinned to.

        Owner-scoped like :meth:`get_session_history`: a session that does not
        exist or belongs to another principal yields ``None`` (no existence
        leak), so the caller cannot probe other users' sessions. Used to resolve
        the physical collection for session-scoped helpers (e.g. the session
        source-bundle ZIP) without relying on any process-global active
        collection.

        Args:
            session_id (str): The session id to resolve.
            owner (str | None): The principal requesting the lookup; ``None``
                matches legacy un-owned rows.

        Returns:
            str | None: The pinned physical collection name, or ``None`` when
                the session is missing or not owned by ``owner``.
        """
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return None
            return cast(str | None, conv.collection_name)

    def get_scope(self, session_id: str, owner: str | None) -> list[str]:
        """Return the chunk ids a session's answers are restricted to.

        Owner-scoped like :meth:`get_session_collection`: a session that does
        not exist or belongs to another principal yields ``[]``, so the caller
        cannot probe other users' sessions.

        Args:
            session_id (str): The session to read.
            owner (str | None): The principal requesting the lookup.

        Returns:
            list[str]: The scoped chunk ids; empty when unscoped, missing, or
                not owned by ``owner``.
        """
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return []
            raw = cast(str | None, conv.scope_chunk_ids)
            if not raw:
                return []
            try:
                parsed = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                logger.warning("Discarding unparseable scope on session {}.", session_id)
                return []
            return [str(entry) for entry in parsed] if isinstance(parsed, list) else []

    def set_scope(self, session_id: str, owner: str | None, chunk_ids: Sequence[str]) -> bool:
        """Restrict a session's answers to a fixed set of chunks.

        Args:
            session_id (str): The session to scope.
            owner (str | None): The principal that must own it.
            chunk_ids (Sequence[str]): Qdrant point ids to answer from. An
                empty sequence clears the scope.

        Returns:
            bool: ``True`` when stored, ``False`` when the session is missing
                or not owned by ``owner``.
        """
        ids = [str(entry) for entry in chunk_ids if str(entry).strip()]
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return False
            conv.scope_chunk_ids = cast(Any, json.dumps(ids) if ids else None)
            conv.scope_set_at = cast(Any, datetime.now(UTC) if ids else None)
            # ``_session_scope`` only closes the session; callers commit.
            s.commit()
            return True

    def clear_scope(self, session_id: str, owner: str | None) -> bool:
        """Return a session to normal retrieval.

        Args:
            session_id (str): The session to unscope.
            owner (str | None): The principal that must own it.

        Returns:
            bool: ``True`` when cleared, ``False`` when missing or not owned.
        """
        return self.set_scope(session_id, owner, [])

    def get_topic_focus(self, session_id: str, owner: str | None) -> dict[str, Any] | None:
        """Return the topic a session was opened with through "Ask in chat".

        Owner-scoped like :meth:`get_scope`: a session that does not exist or
        belongs to another principal has no topic, so the caller cannot probe
        other users' sessions.

        Args:
            session_id (str): The session to read.
            owner (str | None): The principal requesting the lookup.

        Returns:
            dict[str, Any] | None: ``{"run_id", "topic_id", "label"}``, or
                ``None`` when the session has none, is missing, or is not
                owned by ``owner``.
        """
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return None
            raw = cast(str | None, conv.topic_focus)
        focus = _load_topic_focus(raw)
        if raw and focus is None:
            logger.warning("Discarding an unreadable topic focus on session '{}'.", session_id)
        return focus

    def set_topic_focus(self, session_id: str, owner: str | None, focus: Mapping[str, Any] | None) -> bool:
        """Store the topic a session belongs to, or clear it.

        Args:
            session_id (str): The session to update.
            owner (str | None): The principal that must own it.
            focus (Mapping[str, Any] | None): ``{"run_id", "topic_id",
                "label"}``; ``None`` clears the topic.

        Returns:
            bool: ``True`` when stored, ``False`` when the session is missing
                or not owned by ``owner``.
        """
        payload = (
            json.dumps(
                {
                    "run_id": str(focus["run_id"]),
                    "topic_id": int(focus["topic_id"]),
                    "label": str(focus.get("label") or ""),
                }
            )
            if focus is not None
            else None
        )
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return False
            conv.topic_focus = cast(Any, payload)
            # ``_session_scope`` only closes the session; callers commit.
            s.commit()
            return True

    def clear_topic_focus(self, session_id: str, owner: str | None) -> bool:
        """Drop a session's topic, so its answers are no longer narrowed to one.

        Args:
            session_id (str): The session to update.
            owner (str | None): The principal that must own it.

        Returns:
            bool: ``True`` when cleared, ``False`` when missing or not owned.
        """
        return self.set_topic_focus(session_id, owner, None)

    def _persist_turn(
        self,
        session_id: str,
        user_msg: str,
        resp: Any,
        data: dict[str, Any],
        *,
        owner: str | None = None,
        replace_idx: int | None = None,
        agent_trail: dict[str, Any] | None = None,
        answer_mode: AnswerMode | None = None,
        analyses: Sequence[Mapping[str, Any]] = (),
        require_existing: bool = False,
    ) -> int:
        """Persist a user message and the assistant's response in the database.

        Args:
            session_id (str): The ID of the session.
            user_msg (str): The user message.
            resp (Any): The assistant's response.
            data (dict): Additional data to persist. Its ``retrieval_target`` is
                stored as the evidence target the turn answered under, except
                on a scoped turn (``retrieval_mode == "scoped"``): the pinned
                scope outranks the target and ran no retrieval to apply it to,
                so nothing is recorded.
            owner (str | None): The principal that owns the session. Threaded
                from the chat turn and used only if the conversation row has to
                be created here as a fallback (it normally already exists).
            replace_idx (int | None): When set, overwrite this existing turn
                instead of appending a new one — the corrective retry's second
                attempt, which must not read back as a second user message.
                ``user_text`` is deliberately preserved: the retry's
                ``user_msg`` is a machine-reformulated query the user never
                typed. Falls back to appending when the row is missing.
            agent_trail (dict[str, Any] | None): The agent trail to store, for
                a turn of any answer mode; ``None`` on a turn the agent loop
                did not answer, which also clears a replaced turn's trail.
            answer_mode (AnswerMode | None): How the turn was answered. Stored
                as given, so a lookup that carries a trail is not read back as
                an assessment. ``None`` stores NULL, so readers infer the mode
                from the trail; on a replaced turn it also resets the stored
                mode, as ``agent_trail=None`` resets the trail.
            analyses (Sequence[Mapping[str, Any]]): The analyses the turn's
                ``run_python`` runs kept, in order, each with the ``id`` minted
                for it. Stored stamped (see :func:`_stamped`), with ``user_msg``
                as their question. A replaced turn's are cleared first, as its
                citations are.
            require_existing (bool): Refuse to create the conversation row: a
                session deleted while the turn was answered stays deleted.

        Returns:
            int: The 0-based index of the persisted turn within the
                conversation. Used by the API layer to attach validation
                results that complete after this row is written.

        Raises:
            SessionGoneError: With ``require_existing``, when the session is gone.
        """
        with self._session_scope() as s:
            trail_json = json.dumps(agent_trail, ensure_ascii=False) if agent_trail is not None else None
            conv = self._load_or_create_convo(s, session_id, owner, require_existing=require_existing)

            meta = getattr(resp, "metadata", {}) or {}
            rewritten_candidate = (
                data.get("retrieval_query") or meta.get("query_str") or meta.get("compressed_query_str")
            )
            rewritten = str(rewritten_candidate).strip() if isinstance(rewritten_candidate, str) else None

            reasoning = data.get("reasoning")
            retrieval_target = None if data.get("retrieval_mode") == "scoped" else data.get("retrieval_target")
            existing = (
                s.query(Turn).filter_by(conversation_id=conv.id, idx=replace_idx).one_or_none()
                if replace_idx is not None
                else None
            )
            if replace_idx is not None and existing is None:
                logger.warning(
                    "_persist_turn: no turn to replace for session={} idx={}; appending instead",
                    session_id,
                    replace_idx,
                )

            if existing is not None and replace_idx is not None:
                next_idx = replace_idx
                t = existing
                t.rewritten_query = rewritten  # type: ignore[assignment]
                t.model_response = data.get("response") or ""  # type: ignore[assignment]
                t.reasoning = reasoning  # type: ignore[assignment]
                t.agent_trail = trail_json
                t.answer_mode = answer_mode
                t.retrieval_target = retrieval_target
                # Flush the delete-orphan cascade before the replacements are
                # inserted, so the turn never momentarily holds both sets and
                # replay cannot renumber citations against a stale row.
                t.citations.clear()
                t.analyses.clear()
                s.flush()
            else:
                next_idx = len(conv.turns)
                t = Turn(
                    conversation_id=conv.id,
                    idx=next_idx,
                    user_text=user_msg,
                    rewritten_query=rewritten,
                    model_response=data.get("response") or "",
                    reasoning=reasoning,
                    agent_trail=trail_json,
                    answer_mode=answer_mode,
                    retrieval_target=retrieval_target,
                )
                s.add(t)
            s.flush()

            cited: set[str] = set()
            for src_node in getattr(resp, "source_nodes", []) or []:
                node = getattr(src_node, "node", None)
                meta_node = getattr(node, "metadata", {}) or {}
                filename = (
                    meta_node.get("file_name")
                    or meta_node.get("filename")
                    or meta_node.get("file_path")
                    or meta_node.get("source")
                    or meta_node.get("document_id")
                    or ""
                )
                filetype = meta_node.get("mimetype") or meta_node.get("filetype") or meta_node.get("content_type") or ""
                file_hash = source_file_hash(meta_node) or None
                if file_hash:
                    cited.add(str(file_hash))
                source_kind = meta_node.get("source", "")
                page = meta_node.get("page_label") or meta_node.get("page") or None
                table_meta = meta_node.get("table") or {}
                row_index = table_meta.get("row_index")
                node_id = None
                if node is not None:
                    node_id = getattr(node, "node_id", None) or getattr(node, "id_", None)

                # A hand-picked chunk carries no score — ``_ScopedRetriever``
                # has nothing to rank — so "has a score attribute" is not the
                # same as "has a score", and float(None) would kill the turn
                # after the answer was already generated.
                raw_score = getattr(src_node, "score", None)
                score = float(raw_score) if raw_score is not None else None

                s.add(
                    Citation(
                        turn_id=t.id,
                        node_id=str(node_id) if node_id is not None else None,
                        score=score,
                        filename=filename,
                        file_hash=file_hash,
                        filetype=filetype,
                        source=source_kind,
                        page=int(page) if page is not None else None,
                        row=int(row_index) if row_index is not None else None,
                    )
                )

            for position, stamped in enumerate(
                _stamped(analyses, question=user_msg, session_id=session_id, turn_idx=next_idx)
            ):
                t.analyses.append(
                    TurnAnalysis(id=stamped["id"], position=position, payload=json.dumps(stamped, ensure_ascii=False))
                )

            self._lower_session_expiry(conv, cited, agent=bool(agent_trail))
            s.commit()
            return next_idx

    def _lower_session_expiry(self, conv: Conversation, cited: set[str], *, agent: bool = False) -> None:
        """Lower a session's deadline to the earliest of the documents this turn drew on.

        A turn that names no source, an agent-answered turn (its tools may
        list topics or keywords of the whole collection), or a session with a
        scope or a topic focus may have drawn on anything in the collection,
        so the collection's oldest live document counts. Never raises the
        deadline. Best-effort: a failure leaves the deadline as it was and is
        logged.

        Args:
            conv (Conversation): The session, inside the open transaction.
            cited (set[str]): The file hashes this turn's citations name.
            agent (bool): Whether an agent answered the turn.
        """
        try:
            collection_wide = agent or not cited or bool(conv.scope_chunk_ids) or bool(conv.topic_focus)
            physical = conv.collection_name or self.rag.qdrant_collection
            if not isinstance(physical, str):
                return
            inherited = source_expiry(self.rag, physical, set() if collection_wide else cited, now=datetime.now(UTC))
            if not isinstance(inherited, datetime):
                return
            current = conv.expires_at
            if current is not None and current.tzinfo is None:
                current = current.replace(tzinfo=UTC)
            lowered = inherit(current, inherited)
            if lowered != current:
                conv.expires_at = lowered
        except Exception as exc:
            # A date that may be later than this turn's sources is worse than
            # none: the next sweep derives it again from every turn.
            conv.expires_at = None
            logger.warning("Session deadline not updated; the next sweep derives it again: {}", exc)

    def update_turn_validation(
        self,
        session_id: str,
        turn_idx: int,
        *,
        validation_checked: bool | None,
        validation_mismatch: bool | None,
        validation_reason: str | None,
        retried: bool | None = None,
        retry_query: str | None = None,
    ) -> None:
        """Backfill validation results onto an existing turn row.

        Validation runs in the API layer after ``stream_chat`` has already
        persisted the row, so this method lets the caller attach the result
        without restructuring the streaming contract.

        Args:
            session_id (str): Conversation id the turn belongs to.
            turn_idx (int): 0-based turn index within the conversation.
            validation_checked (bool | None): Validation outcome flag.
            validation_mismatch (bool | None): Mismatch flag.
            validation_reason (str | None): Validator-supplied explanation.
            retried (bool | None): Whether the answer came from a corrective
                retry rather than the turn's first attempt.
            retry_query (str | None): The reformulated retrieval query the
                retry used, shown as provenance beside the answer.
        """
        with self._session_scope() as s:
            t = s.query(Turn).filter_by(conversation_id=session_id, idx=turn_idx).one_or_none()
            if t is None:
                logger.warning(
                    "update_turn_validation: no turn found for session={} idx={}",
                    session_id,
                    turn_idx,
                )
                return
            t.validation_checked = validation_checked  # type: ignore[assignment]
            t.validation_mismatch = validation_mismatch  # type: ignore[assignment]
            t.validation_reason = validation_reason  # type: ignore[assignment]
            t.retried = retried  # type: ignore[assignment]
            t.retry_query = retry_query  # type: ignore[assignment]
            s.commit()

    def _maybe_update_summary(self, session_id: str, every_n_turns: int = 5) -> None:
        """Update the rolling summary for a conversation if the conditions are met.

        Args:
            session_id (str): The ID of the session.
            every_n_turns (int, optional): The frequency of updates. Defaults to 5.
        """
        with self._session_scope() as s:
            conv = s.get(Conversation, session_id)
            if not conv or len(conv.turns) == 0 or (len(conv.turns) % every_n_turns) != 0:
                return

            slice_text = []
            for turn in conv.turns[-every_n_turns:]:
                slice_text.append(f"User: {turn.user_text}\nAssistant: {turn.model_response}")
            prompt = self.rag.conversation_summary_prompt + "\n\n".join(slice_text)

            summary_resp = self.rag.text_model.complete(prompt)
            existing_summary = cast(str | None, conv.rolling_summary) or ""
            new_summary = (existing_summary + "\n" + summary_resp.text).strip()
            conv.rolling_summary = new_summary
            s.commit()

    def _export_citations(self, out_dir: Path, conv: Conversation) -> None:
        """Export citations from a conversation to a Parquet file.

        Args:
            out_dir (Path): The output directory.
            conv (Conversation): The conversation object.
        """
        try:
            rows: list[dict[str, Any]] = []
            for t in conv.turns:
                for c in t.citations:
                    rows.append(
                        {
                            "turn_idx": t.idx,
                            "node_id": c.node_id,
                            "score": c.score,
                            "filename": c.filename,
                            "filetype": c.filetype,
                            "source": c.source,
                            "page": c.page,
                            "row": c.row,
                        }
                    )
            if rows:
                df = pd.DataFrame(rows)
                df.to_parquet(out_dir / "citations.parquet", index=False)
            else:
                empty_columns = [
                    "turn_idx",
                    "node_id",
                    "score",
                    "filename",
                    "filetype",
                    "source",
                    "page",
                    "row",
                ]
                empty_source: dict[str, list[Any]] = {col: [] for col in empty_columns}
                pd.DataFrame(empty_source).to_parquet(out_dir / "citations.parquet", index=False)
        except Exception as e:
            logger.warning(
                "Skipping citations.parquet export (pandas/pyarrow not available?): {}",
                e,
            )

    def list_sessions(self, owner: str | None, collection: str | None = None) -> list[dict[str, Any]]:
        """List the caller's sessions ordered by creation date (descending).

        Args:
            owner (str | None): The principal whose sessions to list; ``None``
                matches legacy un-owned (NULL) rows.
            collection (str | None): When provided, restrict the listing to
                conversations pinned to this **physical** collection name. When
                ``None`` (default), every session the owner has is returned. A
                session whose ``collection_name`` is ``NULL`` never matches a
                non-``None`` filter.

        Returns:
            list[dict[str, Any]]: A list of session dictionaries owned by
                ``owner`` (optionally scoped to ``collection``).
        """
        with self._session_scope() as s:
            query = s.query(Conversation).filter(Conversation.owner == owner)
            if collection is not None:
                query = query.filter(Conversation.collection_name == collection)
            convs = query.order_by(Conversation.created_at.desc()).all()
            results = []
            for c in convs:
                title = "New Chat"
                if c.turns:
                    first_turn = c.turns[0]
                    title = (
                        first_turn.user_text[:50] + "..." if len(first_turn.user_text) > 50 else first_turn.user_text
                    )

                results.append(
                    {
                        "id": c.id,
                        "created_at": c.created_at.isoformat(),
                        "title": title,
                        "collection": c.collection_name,
                    }
                )
            return results

    def get_session_history(self, session_id: str, owner: str | None) -> list[dict[str, Any]]:
        """Get the full message history for a session the caller owns.

        A session owned by a different principal is treated as not found
        (empty list), so the API layer can return 404 without leaking
        whether the id exists.

        Args:
            session_id (str): The ID of the session.
            owner (str | None): The principal requesting the history; ``None`` matches legacy un-owned rows.

        Returns:
            list[dict[str, Any]]: A list of message dictionaries, or an
                empty list when the session is missing or not owned by
                ``owner``. An assistant entry carries the turn's
                ``retrieval_target`` when one was recorded, and ``analyses``,
                one summary each (see
                :func:`~docint.core.state.turn_analysis.analysis_summary`), when
                the turn kept any.
        """
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return []

            messages: list[dict[str, Any]] = []
            # Citations persist only a node id; the text is rehydrated from
            # the collection's store. That lookup is collection-scoped, so
            # replaying history has to re-bind the conversation's pinned
            # collection -- the read endpoints take no ``collection`` param,
            # and without this the lookup resolves against the ambient
            # collection and silently returns sources with no text.
            with self._pinned_collection_scope(conv):
                for t in conv.turns:
                    # User message
                    messages.append({"role": "user", "content": t.user_text})

                    # Assistant message
                    # Citation rows are ordered by insertion id, which is the
                    # order the generator numbered them in, so position is the
                    # number the stored answer's "source 2" refers to.
                    sources = [
                        self._rehydrate_citation(c, citation_index=index)
                        for index, c in enumerate(t.citations, start=1)
                    ]

                    msg_entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": t.model_response,
                        "sources": sources,
                    }
                    if t.reasoning:
                        msg_entry["reasoning"] = t.reasoning
                    if t.validation_checked is not None or t.validation_reason is not None:
                        msg_entry["validation_checked"] = t.validation_checked
                        msg_entry["validation_mismatch"] = t.validation_mismatch
                        msg_entry["validation_reason"] = t.validation_reason
                    if t.retried:
                        msg_entry["retried"] = True
                        msg_entry["retry_query"] = t.retry_query
                    trail = _load_trail(t.agent_trail)
                    if trail is not None:
                        msg_entry["answer_mode"] = _answer_mode_of(t)
                        msg_entry["agent"] = trail
                    if t.retrieval_target:
                        msg_entry["retrieval_target"] = t.retrieval_target
                    analyses = [
                        analysis_summary(payload, row.position + 1)
                        for row in t.analyses
                        if (payload := _load_analysis(row.payload)) is not None
                    ]
                    if analyses:
                        msg_entry["analyses"] = analyses
                    messages.append(msg_entry)

            return messages

    def _stored_analysis(
        self, analysis_id: str, owner: str | None, session_id: str | None = None
    ) -> tuple[dict[str, Any], str, str | None] | None:
        """Read a stored analysis the caller owns, with its session and the collection that session is pinned to.

        The owner, and the session when one is named, are in the query's own ``WHERE`` clause, so another
        principal's row is never loaded.

        Args:
            analysis_id (str): The analysis's id.
            owner (str | None): The principal asking; ``None`` matches legacy un-owned rows.
            session_id (str | None): The session it must belong to; ``None`` for any of the owner's.

        Returns:
            tuple[dict[str, Any], str, str | None] | None: The analysis, its session id and its physical
            collection; ``None`` when it is missing, unreadable or owned by someone else.
        """
        with self._session_scope() as s:
            query = (
                s.query(TurnAnalysis.payload, Conversation.id, Conversation.collection_name)
                .join(Turn, TurnAnalysis.turn_id == Turn.id)
                .join(Conversation, Turn.conversation_id == Conversation.id)
                .filter(TurnAnalysis.id == analysis_id, Conversation.owner == owner)
            )
            if session_id is not None:
                query = query.filter(Conversation.id == session_id)
            row = query.one_or_none()
        if row is None:
            return None
        raw, found_session, collection = row
        payload = _load_analysis(raw)
        if payload is None:
            return None
        return payload, found_session, collection

    def get_analysis(self, session_id: str, analysis_id: str, owner: str | None) -> dict[str, Any] | None:
        """Read an analysis of a session the caller owns, as it was stored.

        Owner-scoped like :meth:`get_session_history`: an analysis of another session or
        another principal, or one that does not exist, yields ``None`` (no existence leak).

        Args:
            session_id (str): The session it must belong to.
            analysis_id (str): The analysis's id.
            owner (str | None): The principal asking; ``None`` matches legacy un-owned rows.

        Returns:
            dict[str, Any] | None: The stored analysis, or ``None``.
        """
        found = self._stored_analysis(analysis_id, owner, session_id)
        return None if found is None else found[0]

    def find_analysis(self, analysis_id: str, owner: str | None) -> tuple[dict[str, Any], str | None] | None:
        """Find an analysis the caller owns by its id alone, with the collection its session is pinned to.

        Args:
            analysis_id (str): The analysis's id.
            owner (str | None): The principal asking; ``None`` matches legacy un-owned rows.

        Returns:
            tuple[dict[str, Any], str | None] | None: The stored analysis and its session's physical
            collection (``None`` for an unpinned legacy session); ``None`` when not found for ``owner``.
        """
        found = self._stored_analysis(analysis_id, owner)
        return None if found is None else (found[0], found[2])

    def get_prior_turn(self, session_id: str, owner: str | None) -> PriorTurn | None:
        """Read the last exchange of a session the caller owns.

        Reads only the newest turn's text and trail. Building it from the full
        history rehydrated every citation of every turn just to look at one.

        Args:
            session_id (str): The ID of the session.
            owner (str | None): The principal requesting it; ``None`` matches
                legacy un-owned rows.

        Returns:
            PriorTurn | None: The previous exchange, or ``None`` for a new,
            missing or foreign session.
        """
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return None
            turn = s.query(Turn).filter_by(conversation_id=session_id).order_by(Turn.idx.desc()).first()
            if turn is None or not (turn.model_response or "").strip():
                return None
            return PriorTurn(
                user_text=(turn.user_text or "").strip(),
                assistant_text=turn.model_response.strip(),
                evidence_chars=_evidence_chars(turn.agent_trail),
            )

    def get_conversation(
        self, session_id: str, owner: str | None, *, before: int | None = None, sources_for: int = 0
    ) -> tuple[list[ConversationTurn], str]:
        """Read a session the caller owns as the agent loop's conversation.

        Reads the turns' text and trails and the rolling summary, never their stored
        reasoning. The window built from it keeps its own bounds, so this returns everything
        stored before ``before``: the summary grows by appending, so its end is the newest
        part. Citations are read only for the last ``sources_for`` answered turns (see
        :func:`~docint.agents.turn.history.last_answered`), in one query, in the order they
        were stored, which is the order their answer numbered them in. Every read sees one
        state of the store (see :meth:`_read_scope`), so a turn written over meanwhile cannot
        pair one answer's text with another's citations.

        Args:
            session_id (str): The ID of the session.
            owner (str | None): The principal requesting it; ``None`` matches
                legacy un-owned rows.
            before (int | None): Leave out the turn at this position and every later one, as
                a turn written over an earlier one reads the conversation; ``None`` keeps all.
            sources_for (int): How many of the last answered turns get their citations read;
                ``0`` reads none.

        Returns:
            tuple[list[ConversationTurn], str]: The turns, oldest first, with where an
            assessment's source-backed part ends and, on the turns ``sources_for`` names, the
            stored node of each citation number (``None`` where a citation keeps no id); and
            the rolling summary. Both empty for a new, missing or foreign session.
        """
        with self._read_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if not conv or conv.owner != owner:
                return [], ""
            rows = (
                s.query(Turn.id, Turn.user_text, Turn.model_response, Turn.agent_trail)
                .filter(Turn.conversation_id == session_id)
                .order_by(Turn.idx)
                .all()
            )[:before]
            turns = [
                ConversationTurn(
                    user_text=(user_text or "").strip(),
                    assistant_text=(model_response or "").strip(),
                    evidence_chars=_evidence_chars(agent_trail),
                )
                for _, user_text, model_response, agent_trail in rows
            ]
            # last_answered with a count of 0 finds every answered turn; 0 reads none.
            answered: list[int] = last_answered(turns, sources_for) if sources_for > 0 else []
            positions = {rows[position][0]: position for position in answered}
            if positions:
                cited: dict[int | None, list[str | None]] = {}
                for turn_id, node_id in (
                    s.query(Citation.turn_id, Citation.node_id)
                    .filter(Citation.turn_id.in_(list(positions)))
                    .order_by(Citation.id)
                ):
                    cited.setdefault(turn_id, []).append(node_id)
                for turn_id, position in positions.items():
                    turns[position] = replace(turns[position], sources=tuple(cited.get(turn_id, ())))
            return turns, (cast(str | None, conv.rolling_summary) or "").strip()

    def _pinned_collection_scope(self, conv: Conversation) -> AbstractContextManager[Any]:
        """Bind the collection a conversation was pinned to on creation.

        Read paths (history replay, transcript export) carry no request
        ``collection`` parameter, so the ambient scope is whatever the
        surrounding request left bound -- usually nothing. Any node-id lookup
        made there resolves against the wrong (or an empty) collection and
        yields no text. Re-binding the pin makes those reads resolve in the
        corpus the turn was actually answered from.

        Args:
            conv (Conversation): The conversation being read.

        Returns:
            AbstractContextManager[Any]: The active-collection scope, or a
            no-op scope for legacy rows with no pin.
        """
        collection = str(getattr(conv, "collection_name", "") or "")
        if not collection:
            return nullcontext()
        return cast("AbstractContextManager[Any]", self.rag.collection_scope(collection))

    def _rehydrate_citation(self, c: Citation, *, citation_index: int | None = None) -> dict[str, Any]:
        """Rebuild a source payload from a persisted citation row.

        The row stores only locators (node id, filename, page/row, score);
        the chunk text is looked up from the active collection's store. Must
        be called inside :meth:`_pinned_collection_scope`.

        Args:
            c (Citation): The persisted citation row.
            citation_index (int | None): The source's number within its turn,
                as the generator numbered it. Passed by the caller because it
                is a property of the row's position, not of the row itself.

        Returns:
            dict[str, Any]: The normalized source payload, with the chunk text
            when it could be resolved and empty text when it could not.
        """
        node_id = str(c.node_id or "")
        score = cast("float | None", c.score)

        src: dict[str, Any] | None = None
        if node_id:
            try:
                src = self.rag.get_source_by_node_id(node_id, score=score)
            except Exception:
                src = None

        if src is None:
            text_val = ""
            if node_id:
                try:
                    text_val = self._get_node_text_by_id(node_id) or ""
                except Exception:
                    text_val = ""
            src = {
                "text": text_val,
                "preview_text": text_val[:280].strip() if text_val else "",
            }

        src.setdefault("filename", c.filename)
        src.setdefault("filetype", c.filetype)
        src.setdefault("source", c.source)
        src.setdefault("score", score)
        if c.page is not None:
            src.setdefault("page", c.page)
        if c.row is not None:
            src.setdefault("row", c.row)
        src.setdefault("file_hash", c.file_hash)
        if citation_index is not None:
            src["citation_index"] = citation_index
        return src

    def due_sessions(self, now: datetime) -> list[tuple[str, str | None, str | None]]:
        """List sessions whose inherited deadline has been reached.

        Args:
            now (datetime): The current time.

        Returns:
            list[tuple[str, str | None, str | None]]: ``(id, owner, physical collection)``.
        """
        with self._session_scope() as s:
            rows = (
                s.query(Conversation.id, Conversation.owner, Conversation.collection_name)
                .filter(Conversation.expires_at.is_not(None), Conversation.expires_at <= now.replace(tzinfo=None))
                .all()
            )
            return [(str(row[0]), row[1], row[2]) for row in rows]

    def sessions_without_deadline(self) -> list[tuple[str, str | None, set[str], bool]]:
        """List sessions no deadline was stamped on yet (they predate retention).

        Returns:
            list[tuple[str, str | None, set[str], bool]]: ``(id, physical collection,
                cited file hashes, collection-wide)`` per session.
        """
        with self._session_scope() as s:
            found = []
            for convo in s.query(Conversation).filter(Conversation.expires_at.is_(None)).all():
                cited = {str(c.file_hash) for t in convo.turns for c in t.citations if c.file_hash}
                agent = any(t.agent_trail for t in convo.turns)
                wide = agent or not cited or bool(convo.scope_chunk_ids) or bool(convo.topic_focus)
                found.append((str(convo.id), convo.collection_name, cited, wide))
            return found

    def set_session_expiry(self, session_id: str, expires_at: datetime) -> None:
        """Stamp a session's deadline (lowering only).

        Args:
            session_id (str): The session.
            expires_at (datetime): The deadline.
        """
        with self._session_scope() as s:
            convo = s.get(Conversation, session_id)
            if convo is None:
                return
            current = convo.expires_at
            if current is not None and current.tzinfo is None:
                current = current.replace(tzinfo=UTC)
            lowered = inherit(current, expires_at)
            if lowered != current:
                convo.expires_at = lowered
                s.commit()

    def expiring_sessions(self, until: datetime | None) -> list[ExpiringItem]:
        """Return every owner's sessions with a deadline by ``until``.

        A session is named like the session list names it: its first
        question, cut to 50 characters.

        Args:
            until (datetime | None): The horizon; ``None`` for every deadline.

        Returns:
            list[ExpiringItem]: With the physical collection; the caller resolves its logical name.
        """
        with self._session_scope() as s:
            query = s.query(Conversation).filter(Conversation.expires_at.is_not(None))
            if until is not None:
                query = query.filter(Conversation.expires_at <= until.astimezone(UTC).replace(tzinfo=None))
            found = []
            for convo in query.all():
                title = "New Chat"
                if convo.turns:
                    text = convo.turns[0].user_text
                    title = text[:50] + "..." if len(text) > 50 else text
                found.append(
                    ExpiringItem(
                        "session",
                        convo.collection_name,
                        None,
                        convo.owner,
                        str(convo.id),
                        title,
                        _aware(convo.created_at),
                        _aware(convo.expires_at),
                    )
                )
            return found

    def shift_session_expiries(self, sooner: timedelta, *, floor: datetime) -> int:
        """Move every session's deadline ``sooner`` forward, never before ``floor`` and never later.

        Args:
            sooner (timedelta): How much shorter the period became.
            floor (datetime): The end of the new notice period.

        Returns:
            int: Sessions whose deadline moved.
        """
        moved = 0
        with self._session_scope() as s:
            for convo in s.query(Conversation).filter(Conversation.expires_at.is_not(None)).all():
                current = _aware(convo.expires_at)
                if current is None:
                    continue
                lowered = min(current, max(current - sooner, floor))
                if lowered != current:
                    convo.expires_at = lowered
                    moved += 1
            s.commit()
        return moved

    def clear_session_expiries(self) -> int:
        """Forget every session's deadline, for the sweep to stamp again under a new period.

        Deadlines only ever go down, so a changed period could leave a session
        outliving its sources; the sweep re-derives each from its sources.

        Returns:
            int: Sessions cleared.
        """
        with self._session_scope() as s:
            cleared = (
                s.query(Conversation)
                .filter(Conversation.expires_at.is_not(None))
                .update({Conversation.expires_at: None}, synchronize_session=False)
            )
            s.commit()
        return int(cleared)

    def delete_session(self, session_id: str, owner: str | None) -> bool:
        """Delete a session the caller owns.

        A session owned by a different principal is treated as not found
        (returns ``False``), so the API layer can return 404 without
        leaking whether the id exists.

        Args:
            session_id (str): The ID of the session to delete.
            owner (str | None): The principal requesting the deletion; ``None`` matches legacy un-owned rows.

        Returns:
            bool: True if deleted, False when missing or not owned by
                ``owner``.
        """
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if conv and conv.owner == owner:
                s.delete(conv)
                s.commit()
                return True
            return False

    def delete_if_empty(self, session_id: str, owner: str | None) -> bool:
        """Delete a session the caller owns if it holds no turns.

        A question-list run creates its session before the first answer, so a
        run stopped or failed before any question was answered would otherwise
        leave an empty chat behind.

        Args:
            session_id (str): The session.
            owner (str | None): Its owner; another principal's session is left alone.

        Returns:
            bool: Whether it was deleted.
        """
        with self._session_scope() as s:
            conv = s.query(Conversation).filter_by(id=session_id).first()
            if conv is None or conv.owner != owner or conv.turns:
                return False
            s.delete(conv)
            s.commit()
            return True

    def delete_sessions_for_collection(self, collection: str) -> int:
        """Delete every conversation pinned to a physical collection.

        Called when a collection is deleted so its chat sessions do not outlive
        it. Deletes the ``Conversation`` ORM objects (not a bulk ``DELETE``
        query) so the ``Conversation.turns`` -> ``Turn.citations`` cascades
        fire, removing the turns and citations too. Matched by physical
        ``collection_name`` alone: the API delete path has already proven the
        caller owns the collection, and physical names are owner-namespaced, so
        this also reaps any legacy ``NULL``-owner session pinned to it.
        Idempotent — a re-run deletes nothing and returns 0.

        Args:
            collection (str): The physical Qdrant collection name whose sessions
                should be deleted.

        Returns:
            int: The number of conversations deleted.
        """
        if not collection:
            return 0
        with self._session_scope() as s:
            convs = s.query(Conversation).filter(Conversation.collection_name == collection).all()
            count = 0
            for conv in convs:
                s.delete(conv)
                count += 1
            if count:
                s.commit()
            return count

    def _export_transcript(self, out_dir: Path, conv: Conversation, rolling_summary: str) -> None:
        """Export the conversation transcript to a Markdown file.

        Args:
            out_dir (Path): The output directory.
            conv (Conversation): The conversation object.
            rolling_summary (str): The rolling summary of the conversation.
        """
        conv_id = str(conv.id)
        lines = ["# Transcript", f"Session: `{conv_id}`", ""]
        if rolling_summary:
            lines += ["## Rolling Summary", "", rolling_summary, ""]
        with self._pinned_collection_scope(conv):
            self._append_transcript_turns(lines, conv)
        (out_dir / "transcript.md").write_text("\n".join(lines), encoding="utf-8")

    def _append_transcript_turns(self, lines: list[str], conv: Conversation) -> None:
        """Append one Markdown block per turn, quoting each cited excerpt.

        Excerpt lookup is collection-scoped; call inside
        :meth:`_pinned_collection_scope`.

        Args:
            lines (list[str]): Transcript lines accumulated so far, extended in place.
            conv (Conversation): The conversation being exported.
        """
        for t in conv.turns:
            lines += [
                f"## Turn {t.idx}",
                f"**User**: {t.user_text}",
                f"**Rewritten**: {t.rewritten_query or ''}",
                f"**Assistant**: {t.model_response}",
            ]
            if t.reasoning:
                lines += [f"<details><summary>Reasoning</summary>\n\n{t.reasoning}\n\n</details>"]
            if t.citations:
                lines += ["**Citations (with source excerpts):**"]
                for c in t.citations:
                    loc = f"page {c.page}" if c.page is not None else (f"row {c.row}" if c.row is not None else "")
                    header = f"- {c.filename} {loc} (score={c.score})"
                    excerpt = None
                    if c.node_id:
                        excerpt = self._get_node_text_by_id(c.node_id)
                    if excerpt is None:
                        excerpt = "[source text unavailable]"
                    else:
                        excerpt = excerpt.strip()
                        max_chars = 800
                        if len(excerpt) > max_chars:
                            excerpt = excerpt[:max_chars].rstrip() + " …"
                    lines += [
                        header,
                        ">\n> " + "\n> ".join(excerpt.splitlines()) + "\n>",
                    ]
            lines += [""]

    def _write_manifest(self, out_dir: Path) -> None:
        """Write a manifest file for the exported conversation data.

        Args:
            out_dir (Path): The output directory.
        """

        def sha256_file(p: Path) -> str:
            """Compute the SHA256 hash of a file.

            Args:
                p (Path): The path to the file.

            Returns:
                str: The SHA256 hash of the file.
            """
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()

        manifest = {}
        for name in ["session.json", "messages.jsonl", "transcript.md"]:
            fp = out_dir / name
            if fp.exists():
                manifest[name] = {
                    "sha256": sha256_file(fp),
                    "bytes": fp.stat().st_size,
                }
        parquet_fp = out_dir / "citations.parquet"
        if parquet_fp.exists():
            manifest["citations.parquet"] = {
                "sha256": sha256_file(parquet_fp),
                "bytes": parquet_fp.stat().st_size,
            }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def _get_node_text_by_id(self, node_id: str) -> str | None:
        """Retrieve the text content of a node by its ID.

        Args:
            node_id (str): The ID of the node.

        Returns:
            str | None: The text content of the node, or None if not found.
        """
        try:
            index = self.rag.index
            if index is None:
                return None
            docstore = getattr(index, "storage_context", None)
            if docstore is not None:
                docstore = getattr(docstore, "docstore", None)
            else:
                docstore = getattr(index, "docstore", None)
            if docstore is None:
                return None
            for getter in ("get_node", "get", "get_document"):
                fn = getattr(docstore, getter, None)
                if callable(fn):
                    try:
                        node = fn(node_id)
                    except Exception:
                        continue
                    if node is None:
                        continue
                    text = getattr(node, "text", None)
                    if isinstance(text, str) and text:
                        return text
                    if isinstance(node, BaseNode) and hasattr(node, "get_content") and callable(node.get_content):
                        content = node.get_content()
                        if isinstance(content, str) and content:
                            return content
        except Exception:
            pass

        try:
            recs = self.rag.qdrant_client.retrieve(collection_name=self.rag.qdrant_collection, ids=[node_id])
            if recs:
                payload = getattr(recs[0], "payload", None)
                if isinstance(payload, dict):
                    txt = payload.get("text") or payload.get("chunk") or payload.get("content")
                    if isinstance(txt, str) and txt.strip():
                        return txt.strip()
        except Exception:
            return None
        return None
