"""D-29: therapy uses the orchestrator's relayed locale; a direct caller's body locale only refines its own claim."""
from __future__ import annotations

from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure import get_llm_prompt, get_therapy_prompt
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import MessageRequest, RiskLevel
from services.therapy_service.tests.test_mvp_098_risk_aware_fallback import ELEVATED_TEXT
from services.therapy_service.tests.test_mvp_201_crisis_reply_integrity import (
    CRITICAL_MESSAGE,
    NORMAL,
)
from solace_clinical import crisis_resources, resources, screen_text
from solace_clinical.resources import FALLBACK_RESOURCES
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

UID = UUID("00000000-0000-4000-a000-000000000001")
US_NUMBERS = ("988", "741741", "911")


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no turn below spends its time on it."""
    screen_text("warm up")


def _principal(kind: str, claim: str | None) -> AuthenticatedUser:
    if kind == "obo":
        return AuthenticatedUser(user_id=str(UID), token_type=TokenType.SERVICE, roles=["user"],
                                 via_service="orchestrator-service")
    return AuthenticatedUser(user_id=str(UID), token_type=TokenType.ACCESS, roles=["user"], locale=claim)


class _Llm:
    is_available = True

    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    async def generate(self, **kwargs) -> str:
        self.system_prompts.append(kwargs["system_prompt"])
        return "a reply"


async def _orch(llm=None) -> TherapyOrchestrator:
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(), llm_client=llm)
    await orch.initialize()
    return orch


async def _send(orch, sid, principal, locale: object, text: str = CRITICAL_MESSAGE) -> httpx.Response:
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: principal
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    body = {"session_id": str(sid), "user_id": str(UID), "message": text, "conversation_history": [],
            **({"locale": locale} if locale else {})}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(f"/api/v1/therapy/sessions/{sid}/message", json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,claim,body_locale,expected", [
    ("obo", None, "fr-FR", "fr-FR"),         # the orchestrator relays the user's claim
    ("obo", None, None, "en-US"),            # nothing relayed means en-US
    ("obo", None, "no locale", "und"),       # a relayed text that is no locale never means the US
    ("direct", None, "fr-FR", "en-US"),      # a direct caller's request cannot leave the supported set
    ("direct", "fr-FR", "en-US", "fr-FR"),   # nor move the caller to another country's numbers
    ("direct", "fr-FR", None, "fr-FR"),      # its own claim counts without a request
    ("obo", None, "es-US", "en-US"),         # in the US the US numbers work, in any language
    ("direct", "es-US", None, "en-US"),
    ("direct", "es-US", "fr-FR", "en-US"),
    ("obo", None, "en", "und"),              # a language alone names no country
])
async def test_d29_crisis_reply_follows_the_claim(kind, claim, body_locale, expected) -> None:
    orch = await _orch()
    start = await orch.start_session(UID, uuid4(), {})
    response = await _send(orch, start.session_id, _principal(kind, claim), body_locale)
    assert response.status_code == 200
    text = response.json()["response_text"]
    for resource in crisis_resources(expected):
        assert resource["contact"] in text
    assert ("988" in text) is (expected == "en-US")


def test_d29_message_request_locale_is_optional_and_bounded() -> None:
    assert MessageRequest(session_id=uuid4(), user_id=UID, message="x").locale is None
    assert MessageRequest(session_id=uuid4(), user_id=UID, message="x", locale="x" * 35).locale == "x" * 35
    with pytest.raises(ValidationError):
        MessageRequest(session_id=uuid4(), user_id=UID, message="x", locale="x" * 36)


@pytest.mark.parametrize("foreign", [False, True], ids=["unknown-session", "foreign-session"])
@pytest.mark.parametrize("locale", ["fr-FR", None])
async def test_d29_a_failed_crisis_turn_lists_the_resources_of_the_users_locale(locale, foreign) -> None:
    orch, sid = await _orch(), uuid4()
    if foreign:
        orch._session_manager.put_session(SessionState(session_id=sid, user_id=uuid4()))
    response = await _send(orch, sid, _principal("obo", None), locale)
    assert response.status_code == (403 if foreign else 404)
    detail = response.json()["detail"]
    assert detail["resources"] == crisis_resources(locale)
    assert any(number in str(detail) for number in US_NUMBERS) is (locale is None)


@pytest.mark.parametrize("risk", [RiskLevel.ELEVATED, RiskLevel.HIGH, RiskLevel.CRITICAL])
async def test_d29_the_llm_of_a_session_at_risk_is_not_told_a_us_number(risk) -> None:
    llm = _Llm()
    orch = await _orch(llm)
    start = await orch.start_session(UID, uuid4(), {})
    orch._session_manager.get_session(start.session_id).current_risk = risk
    assert (await _send(orch, start.session_id, _principal("obo", None), "fr-FR", NORMAL)).status_code == 200
    [prompt] = llm.system_prompts
    assert not any(number in prompt for number in US_NUMBERS)
    assert "SAFETY PRIORITY" in prompt and all(resource["contact"] in prompt for resource in crisis_resources("und"))


async def test_d29_a_calm_session_keeps_its_prompt_and_asks_for_no_resources() -> None:
    llm = _Llm()
    orch = await _orch(llm)
    start = await orch.start_session(UID, uuid4(), {})
    with capture_logs() as logs:
        await _send(orch, start.session_id, _principal("obo", None), "fr-FR", NORMAL)
    assert llm.system_prompts == [get_therapy_prompt("cbt")]
    assert "crisis_resources_locale_fallback" not in {entry["event"] for entry in logs}  # it counts what is shown


def test_d29_the_crisis_prompt_takes_the_given_resources_in_place_of_the_us_line() -> None:
    shared = get_llm_prompt("therapy_crisis")
    assert get_therapy_prompt("cbt", is_crisis=True) == shared and "988" in shared
    prompt = get_therapy_prompt("cbt", is_crisis=True, resources=[{"name": "Line A", "contact": "Call 000 0000"},
                                                                  {"name": "Line B", "contact": "https://b.test"}])
    assert not any(number in prompt for number in US_NUMBERS)
    assert "Line A: Call 000 0000" in prompt and "Line B: https://b.test" in prompt
    assert "name no other phone number" in prompt.lower()
    kept = [line for line in shared.splitlines() if "988" not in line]
    assert len(kept) == len(shared.splitlines()) - 1 and all(line in prompt for line in kept)


@pytest.mark.parametrize("shared", ["SAFETY PRIORITY\n- Be warm", "Call 988.\n- Provide crisis resources (988, 911)"])
def test_d29_a_reworded_shared_prompt_still_gives_the_resources_and_no_us_number(monkeypatch, shared) -> None:
    """The shared prompt belongs to another package: rewording it must not bring the US line back unseen."""
    from services.therapy_service.src import infrastructure
    monkeypatch.setattr(infrastructure, "get_llm_prompt", lambda _key: shared)
    prompt = get_therapy_prompt("cbt", is_crisis=True, resources=[dict(entry) for entry in FALLBACK_RESOURCES])
    assert not any(number in prompt for number in US_NUMBERS)
    assert all(entry["contact"] in prompt for entry in FALLBACK_RESOURCES)


def _assert_no_locale(logs: list, *tags: str) -> None:
    """No value of any line holds the user's tag, the lines of the shared packages included."""
    assert not [entry for entry in logs for value in entry.values() for tag in tags if tag.lower() in str(value).lower()]


@pytest.mark.parametrize("kind,claim,body_locale", [
    ("obo", None, "fr-FR"), ("direct", "fr-FR", None), ("direct", "fr-FR", "fr-FR")],
    ids=["relayed", "own-claim", "own-claim-and-request"])
@pytest.mark.parametrize("case,status_code", [
    ("crisis", 200), ("elevated", 200), ("at-risk-session", 200), ("no-plan", 200), ("foreign-session", 403),
    ("unknown-session", 404), ("calm", 200)])
async def test_d29_no_log_line_of_a_message_holds_the_locale(case, status_code, kind, claim, body_locale) -> None:
    """The lines of one request share its ids, so a tag in any of them would join a country to a crisis turn."""
    llm = _Llm() if case in ("elevated", "at-risk-session") else None
    orch = await _orch(llm)
    sid = (await orch.start_session(UID, uuid4(), {})).session_id
    if case == "at-risk-session":
        orch._session_manager.get_session(sid).current_risk = RiskLevel.HIGH
    elif case == "unknown-session":
        sid = uuid4()
    elif case in ("no-plan", "foreign-session"):
        session = SessionState(user_id=UID if case == "no-plan" else uuid4(), current_risk=RiskLevel.HIGH)
        orch._session_manager.put_session(session)
        sid = session.session_id
    text = {"elevated": ELEVATED_TEXT, "at-risk-session": NORMAL, "no-plan": NORMAL, "calm": NORMAL}.get(
        case, CRITICAL_MESSAGE)
    with capture_logs() as logs:
        response = await _send(orch, sid, _principal(kind, claim), body_locale, text)
    assert response.status_code == status_code
    _assert_no_locale(logs, "fr-FR", "fr_FR")
    assert "message_received" in {entry["event"] for entry in logs}
    # The missing resources are still reported, each time that they are shown.
    fallback = [entry for entry in logs if entry["event"] == "crisis_resources_locale_fallback"]
    assert bool(fallback) is (case != "calm")
    assert all(entry == {"event": "crisis_resources_locale_fallback", "log_level": "warning", "reason": "unknown_locale"}
               for entry in fallback)


async def test_d29_the_domain_logs_no_locale_either() -> None:
    orch = await _orch()
    start = await orch.start_session(UID, uuid4(), {})
    with capture_logs() as logs:
        result = await orch.process_message(start.session_id, UID, CRITICAL_MESSAGE, [], locale="fr-FR")
    assert all(resource["contact"] in result.response_text for resource in crisis_resources("fr-FR"))
    _assert_no_locale(logs, "fr-FR")
    assert "crisis_resources_locale_fallback" in {entry["event"] for entry in logs}


async def test_d29_a_refused_locale_is_not_logged() -> None:
    tag = "synthetic-tag-" + "x" * 30
    with capture_logs() as logs:
        response = await _send(await _orch(), uuid4(), _principal("obo", None), tag)
    assert response.status_code == 422
    _assert_no_locale(logs, tag)


def test_d29_a_locale_with_resources_of_its_own_is_served_as_it_is(monkeypatch) -> None:
    """The day a clinician adds a country, its users get its resources and not the fallback."""
    request = MessageRequest(session_id=uuid4(), user_id=UID, message="x", locale="fr_fr")
    assert therapy_api.message_locale(_principal("obo", None), request) == "und"
    assert therapy_api.message_locale(_principal("direct", "fr-FR"), request) == "und"
    entry = {"name": "Synthetic line", "contact": "Call 000 0000"}
    monkeypatch.setattr(resources, "_REGISTRY", {**resources._REGISTRY, "fr-FR": resources.LocaleResources("1", (entry,))})
    assert therapy_api.message_locale(_principal("obo", None), request) == "fr-FR"
    assert therapy_api.message_locale(_principal("direct", "fr-FR"), request) == "fr-FR"
