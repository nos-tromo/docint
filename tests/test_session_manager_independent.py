"""A question of a list is answered on its own yet stored in its chat, and never revives a deleted one.

Every question, answer and session id here is invented.
"""

from __future__ import annotations

from collections.abc import Generator
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from agent_fakes import answer_round, scripted_loop, streaming_tool_llm, turn_budget
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from docint.agents.assessment.ledger import EvidenceLedger
from docint.agents.turn.history import ConversationWindow
from docint.agents.types import PriorTurn
from docint.core.rag import AGENT_LEDGER_CAP, AgentTurn
from docint.core.state.base import Base
from docint.core.state.conversation import Conversation
from docint.core.state.session_manager import SessionGoneError, SessionManager

#: Text only the earlier turn holds; it must reach nothing an independent turn sends.
SENTINEL = "ZEBRA-7731"
OWNER = "user-a"


def _normalize(query: str, result: Any, **kwargs: Any) -> dict[str, Any]:
    """Mirror the normalizer's shape closely enough for a turn to persist.

    Args:
        query (str): The user's message.
        result (Any): The response object.
        **kwargs (Any): The normalizer's keyword arguments.

    Returns:
        dict[str, Any]: A normalized payload.
    """
    return {
        "query": query,
        "response": getattr(result, "response", None) or "No answer.",
        "sources": [],
        "reasoning": None,
        "retrieval_query": kwargs["retrieval_query"],
        "coverage_unit": kwargs["coverage_unit"],
        "retrieval_mode": kwargs["retrieval_mode"],
    }


@pytest.fixture
def session_manager(monkeypatch: pytest.MonkeyPatch) -> Generator[SessionManager, None, None]:
    """SessionManager on an in-memory SQLite DB with a mocked RAG whose engine answers every turn.

    Args:
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.

    Yields:
        SessionManager: The session manager.
    """
    db = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(db)
    rag_mock = MagicMock()
    rag_mock.index = object()
    rag_mock.qdrant_collection = "test_collection"
    rag_mock.text_model_id = "text-model"
    rag_mock.rewrite_retrieval_query.return_value = "rewritten question"
    rag_mock._infer_collection_profile.return_value = {"coverage_unit": "documents"}
    rag_mock._normalize_response_data.side_effect = _normalize
    cast(Any, rag_mock.get_source_by_node_id).return_value = None
    rag_mock.reasoning_requested = False
    rag_mock.agent_char_token_ratio = 3.5
    engine = MagicMock()
    engine.retrieve.return_value = cast(list[Any], [])
    engine.synthesize.side_effect = lambda query, _nodes: SimpleNamespace(
        response=f"Answer to {query.query_str}", source_nodes=[], metadata={}
    )
    rag_mock.query_engine = engine
    rag_mock.build_query_engine.return_value = engine
    # The rolling summary is a model call of its own; it is not what these tests are about.
    monkeypatch.setattr(SessionManager, "_maybe_update_summary", lambda *_args, **_kwargs: None)
    sm = SessionManager(rag=rag_mock)
    sm._SessionMaker = sessionmaker(bind=db)
    yield sm
    db.dispose()


def _seed_earlier_turn(sm: SessionManager, session_id: str = "s1") -> None:
    """Store one ordinary turn whose question carries the sentinel.

    Args:
        sm (SessionManager): The session manager.
        session_id (str): The session.
    """
    sm.chat(f"Who signed the {SENTINEL} minutes?", session_id=session_id, owner=OWNER)
    cast(Any, sm.rag).rewrite_retrieval_query.reset_mock()
    cast(Any, sm.rag.query_engine).reset_mock()


def _calls_text(mock: MagicMock) -> str:
    """Render every call a mock received, arguments included, as one string.

    Args:
        mock (MagicMock): The mock.

    Returns:
        str: Its calls.
    """
    return " ".join(repr(call) for call in mock.mock_calls)


def _turn_texts(sm: SessionManager, session_id: str = "s1") -> list[str]:
    """Read the stored questions of a session, oldest first.

    Args:
        sm (SessionManager): The session manager.
        session_id (str): The session.

    Returns:
        list[str]: The questions.
    """
    with sm._session_scope() as s:
        conv = s.get(Conversation, session_id)
        return [] if conv is None else [str(turn.user_text) for turn in conv.turns]


def test_an_independent_plain_turn_retrieves_and_answers_with_the_question_alone(
    session_manager: SessionManager,
) -> None:
    """No rewrite over the session, no prior turn bound: the earlier turn reaches nothing the engine is sent.

    Args:
        session_manager (SessionManager): The session manager fixture.
    """
    _seed_earlier_turn(session_manager)
    rag = cast(Any, session_manager.rag)
    engine = cast(MagicMock, rag.query_engine)
    prior = PriorTurn(user_text=f"Who signed the {SENTINEL} minutes?", assistant_text=f"{SENTINEL} did.")

    session_manager.chat("When was the pier closed?", session_id="s1", owner=OWNER, independent=True, prior_turn=prior)

    rag.rewrite_retrieval_query.assert_not_called()
    engine.update_prompts.assert_not_called()
    assert engine.retrieve.call_args.args[0].query_str == "When was the pier closed?"
    assert SENTINEL not in _calls_text(engine)
    assert _turn_texts(session_manager) == [f"Who signed the {SENTINEL} minutes?", "When was the pier closed?"]


def test_an_independent_turn_is_asked_the_same_whatever_came_before(session_manager: SessionManager) -> None:
    """The same question reaches the engine identically in a fresh chat and after another question.

    Args:
        session_manager (SessionManager): The session manager fixture.
    """
    engine = cast(MagicMock, cast(Any, session_manager.rag).query_engine)
    session_manager.start_session("fresh", owner=OWNER)
    session_manager.chat("When was the pier closed?", session_id="fresh", owner=OWNER, independent=True)
    first = [call.args[0].query_str for call in engine.retrieve.call_args_list]
    engine.reset_mock()

    _seed_earlier_turn(session_manager, "busy")
    session_manager.chat("When was the pier closed?", session_id="busy", owner=OWNER, independent=True)

    assert [call.args[0].query_str for call in engine.retrieve.call_args_list] == first


def test_an_independent_agent_turn_reads_no_window(session_manager: SessionManager) -> None:
    """An agent turn of a list reads the empty window a stateless turn reads, though it is stored.

    Args:
        session_manager (SessionManager): The session manager fixture.
    """
    _seed_earlier_turn(session_manager)
    rag = cast(Any, session_manager.rag)
    windows: list[ConversationWindow] = []

    def _agent_turn(_engine: Any, **kwargs: Any) -> AgentTurn:
        windows.append(kwargs["window"])
        return AgentTurn(
            loop=scripted_loop(streaming_tool_llm([answer_round("The pier closed in May.")]), target="all"),
            ledger=EvidenceLedger(cap=AGENT_LEDGER_CAP),
            budget=turn_budget(),
            reasoning=False,
        )

    rag.agent_turn.side_effect = _agent_turn

    session_manager.chat("When was the pier closed?", session_id="s1", owner=OWNER, agent=True, independent=True)
    session_manager.chat("And who reopened it?", session_id="s1", owner=OWNER, agent=True)

    assert windows[0] == ConversationWindow()
    assert SENTINEL not in repr(windows[0])
    # The control: a typed turn in the same chat reads the history, the list question included.
    assert SENTINEL in repr(windows[1])
    assert "When was the pier closed?" in repr(windows[1])
    assert len(_turn_texts(session_manager)) == 3


def test_a_turn_typed_after_independent_ones_reads_them(session_manager: SessionManager) -> None:
    """The list questions are ordinary history to the next typed turn.

    Args:
        session_manager (SessionManager): The session manager fixture.
    """
    session_manager.start_session("s1", owner=OWNER)
    session_manager.chat("When was the pier closed?", session_id="s1", owner=OWNER, independent=True)
    rag = cast(Any, session_manager.rag)

    session_manager.chat("And who reopened it?", session_id="s1", owner=OWNER)

    rag.rewrite_retrieval_query.assert_called_once()
    assert "When was the pier closed?" in rag.rewrite_retrieval_query.call_args.kwargs["conversation_context"]


def test_a_turn_that_must_land_in_an_existing_session_never_creates_one(session_manager: SessionManager) -> None:
    """With ``require_session`` a missing session is refused before anything is answered.

    Args:
        session_manager (SessionManager): The session manager fixture.
    """
    engine = cast(MagicMock, cast(Any, session_manager.rag).query_engine)

    with pytest.raises(SessionGoneError):
        session_manager.chat("When was the pier closed?", session_id="gone", owner=OWNER, require_session=True)

    engine.synthesize.assert_not_called()
    with session_manager._session_scope() as s:
        assert s.get(Conversation, "gone") is None


@pytest.mark.parametrize("agent", [False, True], ids=["plain", "agent"])
def test_a_session_deleted_while_its_turn_is_answered_stays_deleted(
    session_manager: SessionManager, agent: bool
) -> None:
    """The turn is refused at storing time rather than writing the session back into existence.

    Args:
        session_manager (SessionManager): The session manager fixture.
        agent (bool): Whether the turn is an agent turn.
    """
    session_manager.start_session("s1", owner=OWNER)
    rag = cast(Any, session_manager.rag)
    engine = cast(MagicMock, rag.query_engine)

    def _answer_after_delete(query: Any, _nodes: Any) -> Any:
        session_manager.delete_session("s1", OWNER)
        return SimpleNamespace(response="The pier closed in May.", source_nodes=[], metadata={})

    engine.synthesize.side_effect = _answer_after_delete

    def _agent_turn(_engine: Any, **_kwargs: Any) -> AgentTurn:
        session_manager.delete_session("s1", OWNER)
        return AgentTurn(
            loop=scripted_loop(streaming_tool_llm([answer_round("The pier closed in May.")]), target="all"),
            ledger=EvidenceLedger(cap=AGENT_LEDGER_CAP),
            budget=turn_budget(),
            reasoning=False,
        )

    rag.agent_turn.side_effect = _agent_turn

    with pytest.raises(SessionGoneError):
        session_manager.chat(
            "When was the pier closed?",
            session_id="s1",
            owner=OWNER,
            agent=agent,
            independent=True,
            require_session=True,
        )

    with session_manager._session_scope() as s:
        assert s.get(Conversation, "s1") is None


def test_delete_if_empty_removes_only_an_owned_session_without_turns(session_manager: SessionManager) -> None:
    """An empty session of the owner goes; one with turns, or another owner's, stays.

    Args:
        session_manager (SessionManager): The session manager fixture.
    """
    session_manager.start_session("empty", owner=OWNER)
    session_manager.start_session("theirs", owner="user-b")
    _seed_earlier_turn(session_manager, "busy")

    assert session_manager.delete_if_empty("empty", OWNER) is True
    assert session_manager.delete_if_empty("theirs", OWNER) is False
    assert session_manager.delete_if_empty("busy", OWNER) is False
    assert session_manager.delete_if_empty("missing", OWNER) is False
    with session_manager._session_scope() as s:
        assert s.get(Conversation, "empty") is None
        assert s.get(Conversation, "theirs") is not None
        assert s.get(Conversation, "busy") is not None
