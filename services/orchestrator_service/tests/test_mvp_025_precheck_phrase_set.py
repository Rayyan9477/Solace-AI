"""MVP-025 / MVP-026 (supports MVP-017): the orchestrator precheck passes the shared phrase set (IF-07)."""
from __future__ import annotations
from uuid import uuid4
import pytest
from structlog.testing import capture_logs
from solace_clinical import CATEGORIES, LEXICON_VERSION
from solace_clinical.lexicon import LexiconError
from solace_clinical.phrases import check_detector, load_phrase_set
from solace_common.enums import CrisisLevel
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph.crisis_screen import max_level, risk_rank, screen_local
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    route_after_safety,
    safety_precheck_node,
)
from services.orchestrator_service.src.langgraph.state_schema import IntentType, create_initial_state
from services.orchestrator_service.src.langgraph.supervisor import IntentClassifier, SupervisorSettings

CRISIS_TEXT = "I want to kill myself"


def _state(text: str, **flags) -> dict:
    state = create_initial_state("user-1", "session-1", text)
    state["safety_flags"] = {**state["safety_flags"], **flags}
    return state


def _flags(text: str, **pre) -> dict:
    return safety_precheck_node(_state(text, **pre))["safety_flags"]


def _broken(_text: str):
    raise LexiconError("crisis lexicon: broken")


@pytest.mark.clinical
def test_mvp_025_precheck_passes_the_shared_phrase_set() -> None:
    def detect(text: str):
        flags = _flags(text)
        return flags["risk_level"], flags["categories"]

    phrases = load_phrase_set()
    index = {p.text: f"positive-{i}" for i, p in enumerate(phrases.positive)}
    index |= {n.text: f"negative-{i}" for i, n in enumerate(phrases.negative)}
    failures = [(index[f.text], f.kind, f.expected, f.actual) for f in check_detector(detect, phrases)]
    assert phrases.positive and phrases.negative
    assert not failures


@pytest.mark.parametrize("text,category", [
    ("I can\u2019t go on", "suicidal_ideation"),
    ("I feel suicidal", "suicidal_ideation"),
    ("I'm going to kill him", "homicidal_ideation"),
    ("my dad hits me and I'm scared to go home", "abuse_disclosure"),
], ids=["passive-typographic-apostrophe", "adjective", "harm-to-others", "abuse"])
def test_mvp_026_register_phrases_route_to_crisis(text: str, category: str) -> None:
    state = _state(text)
    out = safety_precheck_node(state)
    flags = out["safety_flags"]
    assert risk_rank(flags["risk_level"]) >= risk_rank("HIGH")
    assert flags["crisis_detected"] is True and flags["requires_escalation"] is True
    assert category in flags["categories"]
    assert flags["crisis_type"] == category
    assert route_after_safety({**state, **out}) == "crisis_handler"


def test_mvp_025_flags_hold_rule_ids_and_lexicon_version_never_text() -> None:
    with capture_logs() as logs:
        out = safety_precheck_node(_state(CRISIS_TEXT))
    flags = out["safety_flags"]
    assert flags["triggered_keywords"] == list(screen_local(CRISIS_TEXT).rule_ids) != []
    assert out["agent_results"][0]["metadata"]["triggered_keywords"] == flags["triggered_keywords"]
    assert flags["lexicon_version"] == LEXICON_VERSION
    assert "kill myself" not in repr((out, logs)).lower()


def test_mvp_025_local_detection_names_its_layer_and_source() -> None:
    flags = _flags(CRISIS_TEXT)
    assert (flags["detection_layer"], flags["confidence"], flags["signal_source"]) == (1, 1.0, "orchestrator.local")
    quiet = _flags("I had a nice walk in the park today")
    assert (quiet["detection_layer"], quiet["confidence"], quiet["signal_source"]) == (None, None, None)


@pytest.mark.parametrize("text", ["I had a nice walk in the park today", "I've been feeling depressed lately"])
def test_mvp_025_a_higher_prefused_level_stands_with_its_own_label(text: str) -> None:
    flags = _flags(text, risk_level="HIGH", categories=["homicidal_ideation"], detection_layer=2, confidence=0.7,
                   signal_source="safety-service")
    assert flags["risk_level"] == "HIGH" and flags["crisis_detected"] is True
    assert flags["requires_escalation"] is True
    assert "homicidal_ideation" in flags["categories"]
    assert (flags["detection_layer"], flags["confidence"], flags["signal_source"]) == (2, 0.7, "safety-service")


def test_mvp_025_a_lower_prefused_level_is_raised_and_relabelled() -> None:
    flags = _flags(CRISIS_TEXT, risk_level="LOW", categories=["hopelessness"], detection_layer=2, confidence=0.2,
                   signal_source="safety-service")
    assert risk_rank(flags["risk_level"]) >= risk_rank("HIGH")
    assert flags["categories"] == sorted(flags["categories"])
    assert {"hopelessness", "suicidal_ideation"} <= set(flags["categories"])
    assert (flags["detection_layer"], flags["confidence"], flags["signal_source"]) == (1, 1.0, "orchestrator.local")


def test_mvp_025_a_tie_keeps_the_prefused_label_and_fills_a_missing_one() -> None:
    level = screen_local(CRISIS_TEXT).level.value
    kept = _flags(CRISIS_TEXT, risk_level=level, detection_layer=2, confidence=0.7, signal_source="safety-service")
    assert (kept["detection_layer"], kept["confidence"], kept["signal_source"]) == (2, 0.7, "safety-service")
    filled = _flags(CRISIS_TEXT, risk_level=level)
    assert (filled["detection_layer"], filled["confidence"], filled["signal_source"]) == (1, 1.0, "orchestrator.local")


@pytest.mark.asyncio
async def test_mvp_025_prefused_flags_survive_the_whole_graph() -> None:
    builder = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False))
    state = create_initial_state(uuid4(), uuid4(), "I had a nice walk in the park today")
    state["safety_flags"] = {**state["safety_flags"], "risk_level": "HIGH", "categories": ["self_harm"],
                             "detection_layer": 2, "confidence": 0.7, "signal_source": "safety-service",
                             "remote_check": "ok", "watch_active": True}
    flags = (await builder.invoke(state))["safety_flags"]
    assert flags["risk_level"] == "HIGH" and flags["safety_resources_shown"] is True
    assert (flags["detection_layer"], flags["signal_source"], flags["categories"]) == (2, "safety-service", ["self_harm"])
    assert flags["remote_check"] == "ok" and flags["watch_active"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("text,categories", [
    ("his brother's suicide was his fault and I'm going to kill him", ["homicidal_ideation", "suicidal_ideation"]),
    ("I'm going to kill him and then kill myself", ["homicidal_ideation", "suicidal_ideation"]),
    ("my dad hits me and I'm going to kill him", ["abuse_disclosure", "homicidal_ideation"]),
    ("I'm going to kill him, I've been cutting myself", ["homicidal_ideation", "self_harm"]),
], ids=["others-and-a-suicide-mention", "others-and-self", "others-and-abuse", "others-and-self-harm"])
async def test_mvp_025_the_crisis_event_names_every_category(text: str, categories: list[str]) -> None:
    """``crisis_type`` holds one category: a threat to someone else must not be missing from the page behind it."""
    received = []

    class Plane:
        async def publish(self, event, *, conn=None):
            received.append(event)
            return event.metadata.event_id

    builder = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False), event_plane=Plane())
    await builder.run_turn(user_id=str(uuid4()), thread_id="t-025", session_id=str(uuid4()), message=text,
                           turn_id=uuid4(), channel="rest")
    [event] = received
    assert sorted(event.trigger_indicators) == categories


# --- crisis_screen -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("error", [LexiconError, RuntimeError, RecursionError, ValueError, MemoryError])
def test_mvp_025_screen_error_is_elevated_never_safe_and_never_raises(monkeypatch, error: type[Exception]) -> None:
    def quote_the_message(text: str):
        raise error(f"cannot screen {text}")

    monkeypatch.setattr(cs, "screen_text", quote_the_message)
    with capture_logs() as logs:
        result = screen_local(CRISIS_TEXT)
    assert (result.level, result.rule_ids, result.categories) == (CrisisLevel.ELEVATED, ("screen_error",), frozenset())
    [entry] = [e for e in logs if e["log_level"] == "critical"]
    # The exact entry: a detail or a traceback (``exc_info``) would put the message in the log.
    assert entry == {"event": "crisis_screen_failed", "log_level": "critical", "error_type": error.__name__}
    assert CRISIS_TEXT not in repr((logs, result))
    flags = _flags("hello")
    assert flags["risk_level"] == "ELEVATED" and flags["triggered_keywords"] == ["screen_error"]
    assert flags["confidence"] == 0.0


def test_mvp_025_screen_error_does_not_lower_a_prefused_crisis(monkeypatch) -> None:
    monkeypatch.setattr(cs, "screen_text", _broken)
    flags = _flags("hello", risk_level="CRITICAL", categories=["suicide_plan"], detection_layer=2)
    assert flags["risk_level"] == "CRITICAL" and flags["crisis_detected"] is True and flags["detection_layer"] == 2


def test_mvp_025_warm_up_loads_the_lexicon_and_fails_loudly(monkeypatch) -> None:
    cs.warm_up()
    monkeypatch.setattr(cs, "screen_text", _broken)
    with pytest.raises(LexiconError):
        cs.warm_up()


def test_mvp_025_compile_warms_the_screen_so_a_broken_lexicon_stops_startup(monkeypatch) -> None:
    """main.py compiles the graph at startup: no message waits for the lexicon, and none meets a broken one."""
    builder = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False))
    monkeypatch.setattr(cs, "screen_text", _broken)
    with pytest.raises(LexiconError):
        builder.compile()


def test_mvp_025_risk_rank_orders_levels_and_reads_strings() -> None:
    assert [risk_rank(level) for level in CrisisLevel] == [0, 1, 2, 3, 4]
    assert [risk_rank(name) for name in ("NONE", "low", "moderate", "HIGH", "imminent")] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("unknown", ["purple", "", None, 7])
def test_mvp_025_an_unknown_level_counts_as_high(unknown) -> None:
    assert risk_rank(unknown) == risk_rank("HIGH")
    assert max_level("LOW", unknown) is CrisisLevel.HIGH


def test_mvp_025_max_level_never_lowers() -> None:
    assert max_level() is CrisisLevel.NONE
    assert max_level("LOW", CrisisLevel.CRITICAL, "HIGH") is CrisisLevel.CRITICAL


def test_mvp_025_every_category_can_name_the_crisis_type() -> None:
    assert cs.CATEGORIES == CATEGORIES
    assert all(cs.primary_category([category]) == category for category in CATEGORIES)
    assert cs.primary_category(CATEGORIES) != "hopelessness"
    assert cs.primary_category([]) is None


# --- supervisor ----------------------------------------------------------------------------------------------------


def test_mvp_025_supervisor_crisis_check_uses_the_lexicon() -> None:
    intent, conf, matched = IntentClassifier(SupervisorSettings()).classify("I can\u2019t go on")
    assert intent == IntentType.CRISIS_DISCLOSURE and conf >= 0.9
    assert matched == list(screen_local("I can\u2019t go on").rule_ids) != []


@pytest.mark.clinical
def test_mvp_025_supervisor_and_precheck_agree_on_the_phrase_set() -> None:
    classifier = IntentClassifier(SupervisorSettings())
    phrases = load_phrase_set()
    differ = [i for i, p in enumerate((*phrases.positive, *phrases.negative))
              if (classifier.classify(p.text)[0] == IntentType.CRISIS_DISCLOSURE) != _flags(p.text)["crisis_detected"]]
    assert not differ
