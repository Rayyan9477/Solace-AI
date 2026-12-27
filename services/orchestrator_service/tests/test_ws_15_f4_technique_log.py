"""WS-15.F4: the log says that a therapy reply had a technique, and not which. Synthetic data only."""
from __future__ import annotations

from uuid import UUID

import httpx
import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src.agents import chat_agent, configure_agent_runtime
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgent, TherapyResponse
from services.orchestrator_service.src.infrastructure import clients
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import graph_builder
from solace_common.request_context import acting_as_user

USER = "8a3f0d4e-0000-4000-8000-000000000001"
THREAD = "3c5e7a90-0000-4000-8000-000000000009"
TURN = "4b6f1c2a-0000-4000-8000-000000000002"
SID = "7d2b9c1e-0000-4000-8000-000000000003"
TECHNIQUE = {"technique_id": "6f1e2d3c-0000-4000-8000-000000000005", "name": "Zebra Technique", "modality": "CBT",
             "category": "relaxation", "description": "Zebra description"}
HOMEWORK = {"homework_id": "6f1e2d3c-0000-4000-8000-000000000006", "title": "Practice: Zebra Technique",
            "description": "Zebra homework", "technique_id": TECHNIQUE["technique_id"]}


@pytest.mark.parametrize("technique", [TECHNIQUE, None], ids=["applied", "none"])
def test_ws_15_f4_the_log_of_a_therapy_reply_does_not_name_the_technique(technique) -> None:
    reply = TherapyResponse.from_dict({"response_text": "ok", "technique_applied": technique})
    with capture_logs() as logs:
        update = TherapyAgent()._build_state_update(reply, [])
    line, = (entry for entry in logs if entry["event"] == "therapy_agent_complete")
    assert "zebra" not in str(logs).lower() and TECHNIQUE["technique_id"] not in str(logs)
    assert line["technique_applied"] is (technique is not None)
    # the caller still gets the name
    applied = update["agent_results"][0]["metadata"]["technique_applied"]
    assert (applied and applied["name"]) == (technique and technique["name"])


async def test_ws_15_f4_no_log_line_of_a_whole_turn_names_the_technique(monkeypatch, calm_screen) -> None:
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": f"Bearer {target}"}

    async def therapy(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/start"):
            return httpx.Response(201, json={
                "session_id": SID, "user_id": USER, "session_number": 1, "current_phase": "opening",
                "initial_message": "Hello", "suggested_agenda": ["Zebra agenda"]})
        return httpx.Response(200, json={
            "session_id": SID, "user_id": USER, "response_text": "Let us try the Zebra Technique.",
            "current_phase": "working", "technique_applied": TECHNIQUE, "homework_assigned": [HOMEWORK],
            "safety_alerts": [], "next_steps": ["Practice the Zebra Technique"], "processing_time_ms": 12})

    monkeypatch.setattr(clients, "service_auth_headers", headers)
    monkeypatch.setattr(graph_builder, "get_supervisor_llm_client", lambda: None)
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    threads = InMemoryThreadRegistry()
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(therapy)), threads=threads)
    builder = graph_builder.OrchestratorGraphBuilder(graph_builder.GraphBuilderSettings(enable_checkpointing=False))
    builder.compile()
    with acting_as_user(USER), capture_logs() as logs:
        await threads.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="rest")
        result = await builder.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", turn_id=UUID(TURN),
                                        channel="rest", message="I need coping strategies")
    assert "Zebra Technique" in str(result)  # the person still gets it
    line, = (entry for entry in logs if entry["event"] == "therapy_agent_complete")
    assert line["technique_applied"] is True and line["homework_assigned"] == 1
    assert [entry["event"] for entry in logs
            if "zebra" in str(entry).lower() or TECHNIQUE["technique_id"] in str(entry)] == []
