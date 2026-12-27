"""WS-15.F5: a running chat is never summarized as a finished one.

The first context of a new chat summarizes the earlier sessions of the person (WS-17.15). Only the caller that stores the
turns of the chat under the same id may ask for that: therapy came with an id of its own, so memory took the chat that was
still running for an earlier one. Synthetic data only.
"""
from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.memory_service.src.api import router
from services.memory_service.src.schemas import (
    THERAPY_CONTEXT_REQUEST_EXAMPLE,
    ContextAssemblyRequest,
)
from services.memory_service.tests.test_mvp_142_previous_session_consolidation import (  # noqa: F401 - two are fixtures
    ORDINARY,
    _patient_context,
    _Repo,
    _service,
    _warm_lexicon,
)


def _ask(service, obo_headers, user_id, session_id, **body) -> str:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/memory")
    app.state.memory_service = service
    response = TestClient(app).post("/api/v1/memory/context", headers=obo_headers(str(user_id)), json={
        "user_id": str(user_id), "session_id": session_id and str(session_id), "current_message": "hello again", **body})
    assert response.status_code == 200, response.text
    return response.json()["assembled_context"]


@pytest.mark.parametrize("session", ["another id", "none"])
def test_a_caller_with_an_id_of_its_own_does_not_summarize_the_running_chat(obo_headers, session) -> None:
    """The probe of the finding: four turns are stored under the id of the chat, and therapy asks with another one."""
    user_id, chat = uuid4(), uuid4()
    repo = _Repo(user_id, chat, ORDINARY)
    service = _service(repo)
    context = _ask(service, obo_headers, user_id, uuid4() if session == "another id" else None)
    assert repo.searches == [] and repo.summaries == [] and repo.facts == []
    assert "Previous Session Summary" not in context


def test_the_chat_is_summarized_whole_when_the_next_one_begins(obo_headers) -> None:
    user_id, chat, following = uuid4(), uuid4(), uuid4()
    repo = _Repo(user_id, chat, ORDINARY)
    service = _service(repo)
    for _ in range(3):  # its own turns, before which therapy asks too
        _ask(service, obo_headers, user_id, chat, summarize_previous=True)
        _ask(service, obo_headers, user_id, chat)
    assert repo.summaries == []
    repo.add(chat, ["my medication was changed", "I feel stressed again"] * 5, at=10)
    context = _ask(service, obo_headers, user_id, following, summarize_previous=True)
    [summary] = repo.summaries
    assert (summary["session_id"], summary["message_count"]) == (chat, 14)
    assert summary["summary_text"] in context


def test_a_refused_ask_does_not_use_up_the_one_of_the_chat(obo_headers) -> None:
    """Therapy can be the first to ask when the call of the orchestrator was lost."""
    user_id, chat = uuid4(), uuid4()
    repo = _Repo(user_id, uuid4(), ORDINARY)
    service = _service(repo)
    _ask(service, obo_headers, user_id, chat)
    assert repo.searches == []
    _ask(service, obo_headers, user_id, chat, summarize_previous=True)
    assert len(repo.summaries) == 1


def test_an_older_caller_does_not_ask_for_it() -> None:
    assert ContextAssemblyRequest(user_id=uuid4()).summarize_previous is False
    assert ContextAssemblyRequest(**THERAPY_CONTEXT_REQUEST_EXAMPLE).summarize_previous is False
