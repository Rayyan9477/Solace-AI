"""WS-12.13 (MVP-174): the clients and the settings that nothing used are gone, and what the service runs on is not."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from services.orchestrator_service.src import agents, infrastructure
from services.orchestrator_service.src.agents import safety_agent
from services.orchestrator_service.src.infrastructure import clients
from services.orchestrator_service.src.langgraph.graph_builder import GraphBuilderSettings, OrchestratorGraphBuilder

SRC = Path(__file__).resolve().parents[1] / "src"
DEAD = {"SafetyServiceClient", "BaseServiceClient", "MemoryServiceClient", "trigger_escalation"}


def test_ws12_13_the_unused_clients_are_gone():
    defined = {
        f"{path.relative_to(SRC)}:{node.name}"
        for path in SRC.rglob("*.py") for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and node.name in DEAD
    }
    assert defined == set()
    for module in (agents, safety_agent, infrastructure, clients):
        assert not [name for name in DEAD if hasattr(module, name)], module.__name__
    for package in (agents, infrastructure):
        assert not [name for name in package.__all__ if not hasattr(package, name)], package.__name__


def test_ws12_13_the_settings_are_the_ones_that_something_reads():
    assert set(safety_agent.SafetyAgentSettings.model_fields) == {"service_url", "timeout_seconds"}
    assert set(GraphBuilderSettings.model_fields) == {"enable_checkpointing"}
    assert set(safety_agent.SafetyAgent().get_statistics()) == {"total_checks", "service_url"}


@pytest.mark.parametrize("value", ["false", "0"])
def test_ws12_13_an_old_variable_switches_no_safety_check_off(monkeypatch, value):
    for name in ("GRAPH_ENABLE_SAFETY_PRECHECK", "GRAPH_ENABLE_SAFETY_POSTCHECK", "SAFETY_AGENT_ENABLE_ESCALATION"):
        monkeypatch.setenv(f"ORCHESTRATOR_{name}", value)
    graph = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False)).get_compiled_graph().get_graph()
    assert {"safety_precheck", "safety_agent", "crisis_handler", "safety_postcheck"} <= set(graph.nodes)
    flags = safety_agent.SafetyAgent()._build_fallback_response("", {"risk_level": "HIGH"})["safety_flags"]
    assert flags["crisis_detected"] is flags["requires_escalation"] is True
