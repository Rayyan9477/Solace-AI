"""WS-18.7: errors of the personality ML code and event bus are logged by type only, and an empty fusion is neutral."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import structlog

from services.personality_service.src.events import EventBus, EventType
from services.personality_service.src.ml import llm_detector
from services.personality_service.src.ml.multimodal import FusionStrategy, MultimodalFusion

MARKER = "synthetic private detail"


def _logged(logs: list) -> str:
    return json.dumps(logs, default=str)


@pytest.mark.parametrize("error", [ValueError(MARKER), RuntimeError(MARKER)])
async def test_a_failed_llm_call_is_logged_by_type_only(error):
    settings = llm_detector.LLMDetectorSettings(retry_attempts=1)
    detector = llm_detector.LLMPersonalityDetector(
        settings=settings, llm_client=SimpleNamespace(generate=AsyncMock(side_effect=error)))
    with structlog.testing.capture_logs() as logs:
        await detector.detect("a text that is long enough to be analysed by the detector " * 3)
    failed = [entry for entry in logs if entry["event"].startswith("llm_analysis_")]
    assert len(failed) == 3  # two attempts and the final line
    assert {entry["error_type"] for entry in failed} == {type(error).__name__}
    assert MARKER not in _logged(logs)


def test_an_unreadable_llm_reply_is_logged_by_type_only():
    with structlog.testing.capture_logs() as logs:
        llm_detector.ResponseParser().parse('{"openness": ' + MARKER + "}")
    (entry,) = (entry for entry in logs if entry["event"] == "json_parse_error")
    assert entry["error_type"] == "JSONDecodeError"
    assert "error" not in entry and MARKER not in _logged(logs)


async def test_a_failing_event_handler_is_logged_by_type_only():
    bus = EventBus()

    async def handler(event):
        raise RuntimeError(MARKER)

    bus.subscribe_all(handler)
    with structlog.testing.capture_logs() as logs:
        await bus.publish(SimpleNamespace(event_type=list(EventType)[0]))
    (entry,) = (entry for entry in logs if entry["event"] == "event_handler_error")
    assert entry["error_type"] == "RuntimeError" and MARKER not in _logged(logs)


@pytest.mark.parametrize("strategy", [None, *FusionStrategy])
async def test_a_fusion_of_nothing_is_neutral_and_does_not_raise(strategy):
    scores, fusion = await MultimodalFusion().fuse_with_metadata([], strategy)
    assert scores.trait_scores == [] and fusion.modalities_used == []
    assert {scores.openness, scores.conscientiousness, scores.extraversion, scores.agreeableness, scores.neuroticism} == {0.5}
