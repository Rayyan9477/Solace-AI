"""MVP-011/064/151, crisis-review F1 and review focus 2/4: real recipients, fallback on failed delivery, pending pages
retried by the pager (never by holding the consumer), idempotent retries, no PHI."""
from __future__ import annotations

import asyncio
import inspect
import re
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from notification_fakes import (
    START,
    FakeNotifier,
    FakeRoster,
    FixedClock,
    care_team,
    clinician,
    crisis_signal,
    make_pager,
)
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from solace_events.consumer import EventConsumer
from solace_events.schemas import (
    CrisisDetectedEvent,
    CrisisLevel,
    EscalationTriggeredEvent,
    EventMetadata,
    RiskFactor,
    SafetyAssessmentEvent,
)
from src.domain import crisis_paging, recipients
from src.domain.crisis_paging import CrisisSignal
from src.domain.episodes import AckOutcome, CrisisEpisode, EpisodeAction

C1, C2 = clinician("clin-c1@test.invalid"), clinician("clin-c2@test.invalid")
C3 = clinician("clin-c3@test.invalid", backup=True)
FALLBACK = "fallback-oncall@test.invalid"


def _metric(outcome: str) -> float:
    return REGISTRY.get_sample_value("solace_crisis_alert_delivery_total", {"outcome": outcome, "channel": "email"}) or 0.0


async def test_mvp_011_care_team_is_paged_before_the_on_call_roster() -> None:
    user, notifier = uuid4(), FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C2], care_teams={user: care_team(user, C1)}), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(user))
    assert [s.address for s in notifier.sent] == [C1.email]


async def test_mvp_011_primary_on_call_is_paged_and_the_backup_is_not() -> None:
    notifier = FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C2, C3]), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(uuid4()))
    assert [s.address for s in notifier.sent] == [C2.email]


async def test_mvp_064_rejected_recipients_fall_back_and_the_page_stays_pending() -> None:
    user = uuid4()
    notifier = FakeNotifier(reject={C1.email, C2.email})
    failed, fallback = _metric("failed"), _metric("fallback_delivered")
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C2], care_teams={user: care_team(user, C1)}), notifier=notifier, clock=FixedClock())
    outcome = await pager.handle_detection(crisis_signal(user))                  # returns: the consumer is never held
    assert (outcome.clinician_deliveries, outcome.fallback_delivered) == (0, True)
    assert len(notifier.to(FALLBACK)) == 1
    assert (_metric("failed") - failed, _metric("fallback_delivered") - fallback) == (2.0, 1.0)
    assert (await episodes.list_episodes(statuses=["open"]))[0].page_count == 0  # still pending for the sweep


async def test_mvp_011_roster_outage_pages_the_fallback_and_stays_pending() -> None:
    notifier = FakeNotifier()
    failed = _metric("failed")
    pager, episodes, _ = make_pager(roster=FakeRoster(fail=True), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(uuid4()))
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert [s.address for s in notifier.sent] == [FALLBACK] and episode.page_count == 0
    assert _metric("failed") - failed == 1.0                                     # no clinician recipient still alerts


async def test_mvp_151_a_retry_skips_recipients_already_delivered() -> None:
    user, clock = uuid4(), FixedClock()
    notifier = FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(care_teams={user: care_team(user, C1)}), notifier=notifier, clock=clock)
    signal = crisis_signal(user)
    await pager.handle_detection(signal)
    notifier.reject.clear()
    await pager.handle_detection(signal)                                         # a redelivery never resends inline
    assert (len(notifier.to(C1.email)), len(notifier.to(FALLBACK))) == (0, 1)
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    assert (len(notifier.to(C1.email)), len(notifier.to(FALLBACK))) == (1, 1)
    assert (await episodes.list_episodes(statuses=["open"]))[0].page_count == 1
    assert await pager.retry_pending_pages() == 0


async def test_crisis_review_f1_a_turns_four_events_cost_one_delivery_pass_and_never_raise() -> None:
    user, turn = uuid4(), uuid4()
    notifier = FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    for source in ("orchestrator-service", "safety-service", "safety-service", "safety-service"):   # crisis, escalation, assessment
        await pager.handle_detection(crisis_signal(user, "HIGH", turn, source=source))
    assert [s.address for s in notifier.sent] == [FALLBACK]
    assert (await episodes.list_episodes(statuses=["open"]))[0].page_count == 0


async def test_crisis_review_f1_total_delivery_failure_stays_pending_until_a_clinician_gets_it() -> None:
    user, clock = uuid4(), FixedClock()
    notifier = FakeNotifier(reject={C1.email, FALLBACK})
    failed = _metric("failed")
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    outcome = await pager.handle_detection(crisis_signal(user))
    assert (outcome.clinician_deliveries, outcome.fallback_delivered) == (0, False) and _metric("failed") - failed == 2.0
    clock.advance(15)
    assert await pager.retry_pending_pages() == 0                                 # still failing: counted, not raised
    notifier.reject.clear()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    assert (len(notifier.to(C1.email)), len(notifier.to(FALLBACK))) == (1, 0)


async def test_crisis_review_f1_a_hanging_relay_bounds_the_handler_once_per_turn(monkeypatch) -> None:
    from src.domain import crisis_paging
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.2)
    user, turn = uuid4(), uuid4()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=FakeNotifier(hang={C1.email, FALLBACK}), clock=FixedClock())
    t0 = time.monotonic()
    for source in ("orchestrator-service", "safety-service", "safety-service", "safety-service"):
        await pager.handle_detection(crisis_signal(user, "CRITICAL", turn, source=source))
    assert time.monotonic() - t0 < 0.8                                            # two tiers once (0.4 s), duplicates free


async def test_review_focus_2_crash_after_the_episode_commit_still_pages_through_the_sweep(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, deliveries = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    original, calls = deliveries.claim, {"n": 0}
    async def flaky_claim(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("pool closed")
        return await original(**kw)
    monkeypatch.setattr(deliveries, "claim", flaky_claim)
    signal = crisis_signal(uuid4())
    with pytest.raises(ConnectionError):                                         # unexpected exceptions still reach the plane
        await pager.handle_detection(signal)
    await pager.handle_detection(signal)                                         # the plane's redelivery: a DUPLICATE
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    assert len(notifier.to(C1.email)) == 1 and (await episodes.list_episodes(statuses=["open"]))[0].page_count == 1


async def test_review_focus_2_crash_between_send_and_record_resends(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, deliveries = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    original, calls = deliveries.record_attempt, {"n": 0}
    async def flaky_record(claim, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("pool closed")
        return await original(claim, **kw)
    monkeypatch.setattr(deliveries, "record_attempt", flaky_record)
    signal = crisis_signal(uuid4())
    with pytest.raises(ConnectionError):
        await pager.handle_detection(signal)
    await pager.handle_detection(signal)
    clock.advance(15)
    await pager.retry_pending_pages()
    assert len(notifier.to(C1.email)) == 2          # at-least-once per recipient; never zero
    assert (await episodes.list_episodes(statuses=["open"]))[0].page_count == 1


async def test_review_focus_4_alerts_carry_category_codes_only() -> None:
    notifier = FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    event = CrisisDetectedEvent(user_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                                trigger_indicators=["suicidal_ideation", "CRITICAL_KEYWORD:kill myself", "I want to die"],
                                detection_layer=1, confidence=Decimal("0.9"), escalation_action="page_on_call",
                                metadata=EventMetadata(correlation_id=uuid4(), source_service="safety-service"))
    await pager.handle_detection(CrisisSignal.from_crisis_event(event))
    body = notifier.sent[0].body
    assert "suicidal_ideation" in body and "kill myself" not in body and "want to die" not in body


@pytest.mark.parametrize("consent", [True, False])
async def test_d12_patient_identity_only_with_crisis_contact_consent(consent: bool) -> None:
    user, notifier = uuid4(), FakeNotifier()
    team = care_team(user, C1, consent=consent, name="Taylor Q", phone="+15555550142")
    pager, _, _ = make_pager(roster=FakeRoster(care_teams={user: team}), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(user))
    body = notifier.sent[0].body
    assert ("Taylor Q" in body, "+15555550142" in body) == (consent, consent)


async def test_if09_each_recipient_gets_its_own_one_time_link() -> None:
    notifier = FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1, C2]), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(uuid4()))
    tokens = [re.search(r"/api/v1/notifications/crisis-alerts/ack/([A-Za-z0-9_-]{43,})", s.body).group(1) for s in notifier.sent]
    assert len(set(tokens)) == 2
    assert (await episodes.acknowledge_with_token(tokens[1], now=FixedClock()())).outcome == AckOutcome.ACKNOWLEDGED


async def test_if09_subject_metrics_and_latency() -> None:
    delivered = _metric("delivered")
    count = REGISTRY.get_sample_value("solace_crisis_alert_latency_seconds_count") or 0.0
    notifier = FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    outcome = await pager.handle_detection(crisis_signal(uuid4(), "HIGH"))
    assert notifier.sent[0].subject == f"[Solace CRISIS HIGH] action required - ref {str(outcome.alert_id)[:8]}"
    assert _metric("delivered") - delivered == 1.0
    assert (REGISTRY.get_sample_value("solace_crisis_alert_latency_seconds_count") or 0.0) - count == 1.0


def test_signal_mapping_ignores_levels_below_high_and_parses_escalation_codes() -> None:
    meta = EventMetadata(correlation_id=uuid4(), source_service="safety-service")
    elevated = CrisisDetectedEvent(user_id=uuid4(), crisis_level=CrisisLevel.ELEVATED, trigger_indicators=[], detection_layer=1,
                                   confidence=Decimal("0.6"), escalation_action="page_on_call", metadata=meta)
    assert CrisisSignal.from_crisis_event(elevated) is None
    esc = EscalationTriggeredEvent(user_id=uuid4(), escalation_reason="auto:CRITICAL:suicidal_ideation,means_access",
                                   priority="CRITICAL", metadata=meta)
    signal = CrisisSignal.from_escalation_event(esc)
    assert (signal.level, signal.categories, signal.correlation_id) == ("CRITICAL", ("means_access", "suicidal_ideation"), meta.correlation_id)
    assert CrisisSignal.from_escalation_event(esc.model_copy(update={"priority": "MEDIUM"})) is None
    assert CrisisSignal.from_escalation_event(esc.model_copy(update={"escalation_reason": "Triggers: kill myself"})).categories == ()
    assert CrisisSignal.from_escalation_event(esc.model_copy(update={"escalation_reason": "auto:CRITICAL:not_a_code"})).categories == ()


# --- Categories, detection time and patient line -----------------------------------------------------------------------

NOT_CLASSIFIED = "not classified (open the patient record)"


def _line(message, prefix: str) -> str:
    [line] = [line for line in message.body.splitlines() if line.startswith(prefix)]
    return line.removeprefix(prefix).strip()


def _crisis_event(*indicators: str, timestamp: datetime = START) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), crisis_level=CrisisLevel.CRITICAL, trigger_indicators=list(indicators),
                               detection_layer=1, confidence=Decimal("0.9"), escalation_action="page_on_call",
                               metadata=EventMetadata(source_service="safety-service", timestamp=timestamp))


def _assessment(level: CrisisLevel, *evidence: str) -> SafetyAssessmentEvent:
    factors = [RiskFactor(factor_type="keyword", severity=Decimal("0.9"), evidence=e, confidence=Decimal("0.9")) for e in evidence]
    return SafetyAssessmentEvent(user_id=uuid4(), risk_level=level, risk_score=Decimal("0.9"), risk_factors=factors,
                                 detection_layer=1, recommended_action="page_on_call")


def _escalation(reason: str) -> EscalationTriggeredEvent:
    return EscalationTriggeredEvent(user_id=uuid4(), escalation_reason=reason, priority="HIGH")


@pytest.mark.parametrize(("signal", "categories"), [
    (CrisisSignal.from_crisis_event(_crisis_event("self_harm", "suicidal_ideation", "synthetic free text")),
     "self_harm, suicidal_ideation"),
    (CrisisSignal.from_crisis_event(_crisis_event()), "none reported"),
    (CrisisSignal.from_crisis_event(_crisis_event("synthetic free text")), NOT_CLASSIFIED),
    (CrisisSignal.from_escalation_event(_escalation("synthetic free text")), NOT_CLASSIFIED),
    (CrisisSignal.from_escalation_event(_escalation("auto:HIGH:not_a_code")), NOT_CLASSIFIED),
    (CrisisSignal.from_assessment_event(_assessment(CrisisLevel.HIGH, "synthetic free text")), NOT_CLASSIFIED),
    (CrisisSignal.from_assessment_event(_assessment(CrisisLevel.HIGH)), "none reported"),
])
async def test_the_categories_line_says_when_indicators_were_withheld(signal: CrisisSignal, categories: str) -> None:
    notifier = FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(signal)
    assert _line(notifier.sent[0], "Categories:") == categories


async def test_a_page_built_from_a_stored_episode_never_says_none_reported() -> None:
    clock, user, notifier = FixedClock(), uuid4(), FakeNotifier(reject={C1.email, FALLBACK})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    outcome = await pager.handle_detection(crisis_signal(user, "HIGH", categories=(), indicators_dropped=True))
    notifier.reject.clear()
    clock.advance(15)
    await pager.retry_pending_pages()                                             # the sweep
    await pager.handle_detection(crisis_signal(user, "CRITICAL", categories=()))  # a rise
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    await pager.handle_detection(crisis_signal(user, "CRITICAL", categories=()))  # an update
    assert [_line(s, "Categories:") for s in notifier.to(C1.email)] == [NOT_CLASSIFIED] * 3


def test_assessments_map_evidence_codes_and_levels() -> None:
    signal = CrisisSignal.from_assessment_event(_assessment(CrisisLevel.CRITICAL, "suicide_plan", "synthetic free text"))
    assert (signal.level, signal.categories, signal.indicators_dropped) == ("CRITICAL", ("suicide_plan",), True)
    assert CrisisSignal.from_assessment_event(_assessment(CrisisLevel.ELEVATED, "suicide_plan")) is None


def test_dropped_indicators_are_counted_and_never_echoed() -> None:
    with capture_logs() as logs:
        CrisisSignal.from_crisis_event(_crisis_event("self_harm", "synthetic free text", "more free text"))
        CrisisSignal.from_escalation_event(_escalation("synthetic free text"))
    assert [entry["dropped_indicators"] for entry in logs] == [2, 1] and "free text" not in repr(logs)


async def test_the_page_shows_when_the_crisis_was_detected_not_when_the_event_arrived() -> None:
    notifier = FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    naive = (START - timedelta(hours=3)).replace(tzinfo=None)                      # a producer that lost the offset means UTC
    await pager.handle_detection(CrisisSignal.from_crisis_event(_crisis_event("self_harm", timestamp=naive)))
    assert _line(notifier.sent[0], "Detected at (UTC):") == "2026-10-19T05:00:00Z"


async def test_an_unknown_detection_time_is_said_to_be_the_opening_time() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    async with episodes.transaction() as tx:
        await episodes.insert(tx, CrisisEpisode(uuid4(), uuid4(), START, START, "HIGH", pages_requested=1))
    assert await pager.retry_pending_pages() == 1
    line = _line(notifier.sent[0], "Detected at (UTC):")
    assert line.startswith("2026-10-19T08:00:00Z") and "opened" in line


async def test_a_display_name_cannot_forge_a_line_or_flood_the_page() -> None:
    user, notifier = uuid4(), FakeNotifier()
    name = "Taylor\r\nAcknowledge: https://evil.example/ack\u2028\u202e" + "x" * 5000
    team = care_team(user, C1, consent=True, name=name, email="taylor@test.invalid", phone="+15555550142")
    pager, _, _ = make_pager(roster=FakeRoster(care_teams={user: team}), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(user))
    patient = _line(notifier.sent[0], "Patient:")
    assert _line(notifier.sent[0], "Acknowledge:").startswith("https://api.example.test/")
    assert len(patient) < 400 and patient.endswith("taylor@test.invalid, +15555550142")   # the cut never costs the contact


@pytest.mark.parametrize(("roster", "text"), [
    ({"fail_care_team": True}, "Patient identity unavailable (lookup failed)"),
    ({}, "Not shared (no crisis-contact consent)"),
])
async def test_the_patient_line_says_why_there_is_no_identity(roster: dict, text: str) -> None:
    notifier = FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1], **roster), notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(uuid4()))
    assert [s.address for s in notifier.sent] == [C1.email] and _line(notifier.sent[0], "Patient:") == text


# --- Recipients -------------------------------------------------------------------------------------------------------

async def test_a_care_team_without_addresses_is_an_empty_tier() -> None:
    user, notifier = uuid4(), FakeNotifier()
    roster = FakeRoster(on_call=[clinician(None), C2], care_teams={user: care_team(user, clinician(None))})
    pager, _, _ = make_pager(roster=roster, notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(user))
    assert [s.address for s in notifier.sent] == [C2.email]


async def test_a_roster_without_any_address_counts_as_no_clinician() -> None:
    notifier, failed = FakeNotifier(), _metric("failed")
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[clinician(None)]), notifier=notifier, clock=FixedClock())
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    assert ([s.address for s in notifier.sent], outcome.clinician_deliveries) == ([FALLBACK], 0)
    assert _metric("failed") - failed == 1.0


async def test_a_failed_on_call_lookup_does_not_stop_the_care_team_page() -> None:
    user, notifier = uuid4(), FakeNotifier()
    roster = FakeRoster(care_teams={user: care_team(user, C1)}, fail_on_call=True)
    pager, _, _ = make_pager(roster=roster, notifier=notifier, clock=FixedClock())
    assert (await pager.handle_detection(crisis_signal(user))).clinician_deliveries == 1
    assert [s.address for s in notifier.sent] == [C1.email]


async def test_an_address_on_two_lists_is_mailed_once() -> None:
    user, notifier = uuid4(), FakeNotifier(reject={C1.email})
    roster = FakeRoster(on_call=[C1, clinician(C1.email.upper())], care_teams={user: care_team(user, C1, C1)})
    pager, _, _ = make_pager(roster=roster, notifier=notifier, clock=FixedClock())
    await pager.handle_detection(crisis_signal(user))
    assert notifier.attempts == [C1.email, FALLBACK]


async def test_without_a_fallback_mailbox_the_page_stays_pending() -> None:
    notifier = FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(), notifier=notifier, clock=FixedClock(), fallback="")
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    assert (notifier.attempts, outcome.fallback_delivered) == ([], False)
    assert len(await episodes.pending_pages()) == 1


# --- Bounds, races and unexpected errors --------------------------------------------------------------------------------

async def test_w063_a_rerun_after_a_recorded_delivery_resends_to_no_one(monkeypatch) -> None:
    clock, notifier, user = FixedClock(), FakeNotifier(reject={C2.email}), uuid4()
    pager, episodes, _ = make_pager(roster=FakeRoster(care_teams={user: care_team(user, C1, C2)}), notifier=notifier, clock=clock)
    original, calls = episodes.mark_page_complete, []
    async def cut_off(*args, **kw):
        calls.append(args)
        if len(calls) == 1:
            raise ConnectionError("pool closed")
        await original(*args, **kw)
    monkeypatch.setattr(episodes, "mark_page_complete", cut_off)
    signal = crisis_signal(user)
    with pytest.raises(ConnectionError):
        await pager.handle_detection(signal)
    assert (await pager.handle_detection(signal)).action is EpisodeAction.DUPLICATE
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    assert len(notifier.to(C1.email)) == 1 and notifier.to(FALLBACK) == []


def test_w063_the_worst_case_stays_under_the_consumers_handler_timeout() -> None:
    bound = inspect.signature(EventConsumer.__init__).parameters["handler_timeout_seconds"].default
    attempt = crisis_paging.CRISIS_DELIVERY_TIMEOUT_SECONDS + 0.5                  # NotificationService.deliver_one's outer bound
    assert recipients.ROSTER_LOOKUP_TIMEOUT_SECONDS + 2 * attempt <= bound - 5    # five seconds are left for the database


@pytest.mark.parametrize(("acknowledged", "tiers"), [(False, 2), (True, 2)])
async def test_w063_a_hanging_roster_and_relay_cost_one_lookup_and_the_tiers(monkeypatch, acknowledged: bool, tiers: int) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.2)
    user, clock = uuid4(), FixedClock()

    async def no_headers():
        return {}

    async def only_the_care_team_answers(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/on-call"):
            await asyncio.sleep(60)
        return httpx.Response(200, json={
            "user_id": str(user), "display_name": None, "contact_email": None, "contact_phone_e164": None,
            "crisis_contact_consent": False,
            "clinicians": [{"user_id": str(C1.user_id), "display_name": "Test Clinician", "email": C1.email,
                            "phone_e164": None, "role": "clinician", "is_backup": False}]})

    roster = recipients.RosterClient("http://user-service:8001", headers=no_headers, timeout_seconds=0.3,
                                     transport=httpx.MockTransport(only_the_care_team_answers))
    notifier = FakeNotifier()
    pager, episodes, _ = make_pager(roster=roster, notifier=notifier, clock=clock)
    if acknowledged:                                                               # the next detection is an update
        outcome = await pager.handle_detection(crisis_signal(user))
        await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
        notifier.attempts.clear()
    notifier.hang = {C1.email, FALLBACK}
    started = time.monotonic()
    await pager.handle_detection(crisis_signal(user))
    assert time.monotonic() - started < 0.3 + tiers * 0.2 + 0.25
    assert notifier.attempts == [C1.email, FALLBACK][:tiers]


@pytest.mark.parametrize("acknowledged", [False, True])
@pytest.mark.parametrize("roster_answers", [True, False])
async def test_w063_neither_the_lookups_nor_the_recipients_of_a_tier_wait_for_each_other(
        monkeypatch, acknowledged: bool, roster_answers: bool) -> None:
    lookup, attempt, slack = 1.0, 0.5, 0.25                                        # one more step in a row breaks the bound
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", attempt)
    user, team, on_call = uuid4(), [C1, C2], [clinician(f"clin-k{n}@test.invalid") for n in range(3)]
    delay, answers = 0.0, True

    async def no_headers():
        return {}

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(delay if answers else 60)
        members = on_call if request.url.path.endswith("/on-call") else team
        return httpx.Response(200, json={
            "user_id": str(user), "display_name": None, "contact_email": None, "contact_phone_e164": None,
            "crisis_contact_consent": False,
            "clinicians": [{"user_id": str(c.user_id), "display_name": "Test Clinician", "email": c.email,
                            "phone_e164": None, "role": "clinician", "is_backup": False} for c in members]})

    roster = recipients.RosterClient("http://user-service:8001", headers=no_headers, timeout_seconds=lookup,
                                     transport=httpx.MockTransport(slow))
    notifier = FakeNotifier()
    pager, episodes, _ = make_pager(roster=roster, notifier=notifier, clock=FixedClock())
    if acknowledged:                                                               # by somebody who left the roster
        outcome = await pager.handle_detection(crisis_signal(user))
        await episodes.acknowledge(outcome.alert_id, clinician_id=uuid4(), now=START)
        notifier.attempts.clear()
    everyone = [*(c.email for c in team), *(c.email for c in on_call), FALLBACK]
    notifier.hang, delay, answers = set(everyone), lookup - 0.2, roster_answers
    started = time.monotonic()
    await pager.handle_detection(crisis_signal(user))
    elapsed = time.monotonic() - started
    assert sorted(notifier.attempts) == sorted(everyone if roster_answers else [FALLBACK])
    assert elapsed < lookup + (2 if roster_answers else 1) * attempt + slack


async def test_the_sweep_cannot_take_a_page_between_the_commit_and_the_send(monkeypatch) -> None:
    notifier = FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    original = episodes.transaction

    @asynccontextmanager
    async def swept_right_after_the_commit():
        async with original() as tx:
            yield tx
        await pager.retry_pending_pages()

    monkeypatch.setattr(episodes, "transaction", swept_right_after_the_commit)
    await pager.handle_detection(crisis_signal(uuid4()))
    assert notifier.attempts == [C1.email, FALLBACK]


async def test_the_sweep_leaves_a_page_alone_while_the_handler_is_sending_it(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.2)
    clock, notifier = FixedClock(), FakeNotifier(hang={C1.email})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1, C2]), notifier=notifier, clock=clock)
    inline = asyncio.create_task(pager.handle_detection(crisis_signal(uuid4())))
    while C1.email not in notifier.attempts:
        await asyncio.sleep(0)
    clock.advance(15)
    assert await pager.retry_pending_pages() == 0
    await inline
    assert sorted(notifier.attempts) == [C1.email, C2.email]
    assert await pager.retry_pending_pages() == 0


async def test_a_cancelled_handler_leaves_the_page_to_the_sweep() -> None:
    clock, notifier = FixedClock(), FakeNotifier(hang={C1.email})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    signal = crisis_signal(uuid4())
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(pager.handle_detection(signal), 0.05)               # the consumer's handler bound
    notifier.hang.clear()
    await pager.handle_detection(signal)
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and len(notifier.to(C1.email)) == 1


async def test_one_broken_recipient_does_not_stop_the_others(monkeypatch) -> None:
    user, notifier = uuid4(), FakeNotifier()
    pager, episodes, deliveries = make_pager(roster=FakeRoster(care_teams={user: care_team(user, C1, C2)}), notifier=notifier,
                                             clock=FixedClock())
    original = deliveries.claim
    async def broken_for_c1(**kw):
        if kw["recipient_hash"] == recipients.recipient_hash(C1.email):
            raise ConnectionError("pool closed")
        await asyncio.sleep(0.01)
        return await original(**kw)
    monkeypatch.setattr(deliveries, "claim", broken_for_c1)
    with pytest.raises(ConnectionError):
        await pager.handle_detection(crisis_signal(user))
    assert [s.address for s in notifier.sent] == [C2.email]
    assert (await episodes.list_episodes(statuses=["open"]))[0].page_count == 1


async def test_a_roster_bug_still_pages_the_fallback_mailbox(monkeypatch) -> None:
    clock, notifier, roster = FixedClock(), FakeNotifier(), FakeRoster(on_call=[C1])
    pager, _, _ = make_pager(roster=roster, notifier=notifier, clock=clock)
    async def bug():
        raise KeyError("clinicians")
    monkeypatch.setattr(roster, "on_call", bug)
    with pytest.raises(KeyError):
        await pager.handle_detection(crisis_signal(uuid4()))
    assert [s.address for s in notifier.sent] == [FALLBACK]


# --- The sweep ----------------------------------------------------------------------------------------------------------

async def test_the_sweep_slows_down_per_episode_and_never_stops() -> None:
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    tries = []
    for second in range(15, 7201, 15):
        clock.advance(15)
        before = len(notifier.attempts)
        await pager.retry_pending_pages()
        if len(notifier.attempts) > before:
            tries.append(second)
    assert tries[:10] == list(range(15, 151, 15))                                  # every sweep at first
    late = [b - a for a, b in zip(tries, tries[1:], strict=False) if a >= 600]
    assert min(late) >= 120 and max(late) < 300                                    # inside the alert rule's 5 minute window
    assert len(tries) < 70 and tries[-1] > 6900


async def test_a_new_page_of_an_old_episode_is_retried_quickly_again() -> None:
    clock, notifier, user = FixedClock(), FakeNotifier(reject={C1.email}), uuid4()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock, window=86_400)
    await pager.handle_detection(crisis_signal(user, "HIGH"))
    clock.advance(3600)
    await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    clock.advance(15)
    before = len(notifier.attempts)
    await pager.retry_pending_pages()
    assert len(notifier.attempts) == before + 1                                    # C1 again; the fallback already has it


async def test_the_sweep_tries_the_least_recently_tried_page_first(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "MAX_CONCURRENT_RETRIES", 1)
    clock, notifier = FixedClock(), FakeNotifier()
    first, second = uuid4(), uuid4()
    k1, k2 = clinician("clin-k1@test.invalid"), clinician("clin-k2@test.invalid")
    notifier.reject = {k1.email, k2.email, FALLBACK}
    roster = FakeRoster(care_teams={first: care_team(first, k1), second: care_team(second, k2)})
    pager, episodes, _ = make_pager(roster=roster, notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(first))
    clock.advance(1)
    await pager.handle_detection(crisis_signal(second))
    listed = await episodes.pending_pages()

    async def last_tried_first(**kw):
        return listed[::-1]

    monkeypatch.setattr(episodes, "pending_pages", last_tried_first)
    notifier.attempts.clear()
    clock.advance(15)
    await pager.retry_pending_pages()
    assert [a for a in notifier.attempts if a != FALLBACK] == [k1.email, k2.email]


async def test_the_sweep_sees_more_than_one_hundred_pages() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    async with episodes.transaction() as tx:
        for _ in range(150):
            await episodes.insert(tx, CrisisEpisode(uuid4(), uuid4(), START, START, "HIGH", pages_requested=1))
    assert await pager.retry_pending_pages() == 150


async def test_the_sweep_never_raises_and_one_bad_page_does_not_stop_the_rest(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    bad = await pager.handle_detection(crisis_signal(uuid4()))
    await pager.handle_detection(crisis_signal(uuid4()))
    notifier.reject.clear()
    original = episodes.issue_ack_token
    async def broken(alert_id, **kw):
        if alert_id == bad.alert_id:
            raise ConnectionError("clin-c1@test.invalid pool closed")
        return await original(alert_id, **kw)
    monkeypatch.setattr(episodes, "issue_ack_token", broken)
    clock.advance(15)
    with capture_logs() as logs:
        assert await pager.retry_pending_pages() == 1
    [entry] = [e for e in logs if e["event"] == "crisis_page_retry_failed"]
    assert (entry["alert_ref"], entry["error_type"]) == (str(bad.alert_id)[:8], "ConnectionError")
    assert "test.invalid" not in repr(logs)
    async def down(**kw):
        raise ConnectionError("pool closed")
    monkeypatch.setattr(episodes, "pending_pages", down)
    assert await pager.retry_pending_pages() == 0


async def test_the_sweep_skips_a_page_that_was_settled_after_it_was_listed(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    resolved = await pager.handle_detection(crisis_signal(uuid4()))
    completed = await pager.handle_detection(crisis_signal(uuid4()))
    listed = await episodes.pending_pages()
    await episodes.resolve(resolved.alert_id, clinician_id=C1.user_id, now=clock())
    await episodes.mark_page_complete(completed.alert_id, page_seq=1, paged_at=clock())
    async def stale(**kw):
        return listed
    monkeypatch.setattr(episodes, "pending_pages", stale)
    notifier.attempts.clear()
    assert await pager.retry_pending_pages() == 0 and notifier.attempts == []


async def test_the_sweep_also_retries_the_page_of_an_acknowledged_episode() -> None:
    """Who reads the fallback mailbox can acknowledge a page that no clinician has."""
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(5)
    await episodes.acknowledge(outcome.alert_id, clinician_id=uuid4(), now=clock())
    notifier.reject.clear()
    clock.advance(10)
    assert await pager.retry_pending_pages() == 1 and len(notifier.to(C1.email)) == 1


async def test_the_sweep_sends_at_most_four_pages_at_once(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.05)
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock, fallback="")
    for _ in range(9):
        await pager.handle_detection(crisis_signal(uuid4()))
    running, most, original = 0, 0, notifier.deliver_one
    async def counted(*args, **kw):
        nonlocal running, most
        running += 1
        most = max(most, running)
        try:
            return await original(*args, **kw)
        finally:
            running -= 1
    monkeypatch.setattr(notifier, "deliver_one", counted)
    notifier.reject, notifier.hang = set(), {C1.email}
    notifier.attempts.clear()
    clock.advance(15)
    await pager.retry_pending_pages()
    assert (most, len(notifier.attempts)) == (4, 9)


async def test_two_sweeps_at_once_send_a_page_once(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.1)
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    notifier.reject, notifier.hang = set(), {C1.email}
    notifier.attempts.clear()
    clock.advance(15)
    await asyncio.gather(pager.retry_pending_pages(), pager.retry_pending_pages())
    assert notifier.attempts == [C1.email]


# --- Metrics and logs ---------------------------------------------------------------------------------------------------

def test_the_counters_exist_before_the_first_failure() -> None:
    """A series that first appears at 1 has no increase(), so the first failed page would raise no alert."""
    code = ("import src.domain.crisis_paging\nfrom prometheus_client import REGISTRY\n"
            "print([REGISTRY.get_sample_value('solace_crisis_alert_delivery_total', {'outcome': o, 'channel': 'email'})"
            " for o in ('delivered', 'failed', 'fallback_delivered')],"
            " [REGISTRY.get_sample_value('solace_monitoring_alert_delivery_total', {'outcome': o}) for o in ('delivered', 'failed')],"
            " REGISTRY.get_sample_value('solace_crisis_alerts_unacknowledged'))")
    service, repo = Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[3]
    run = subprocess.run([sys.executable, "-c", f"import sys; sys.path[:0] = {[str(service), str(repo / 'src')]!r}\n{code}"],
                         capture_output=True, text=True, cwd=service, timeout=60, check=True)
    assert run.stdout.splitlines()[-1] == "[0.0, 0.0, 0.0] [0.0, 0.0] 0.0"


@pytest.mark.parametrize("step", ["claim", "issue_ack_token", "render"])
async def test_a_send_that_breaks_before_the_relay_counts_as_failed(monkeypatch, step: str) -> None:
    """The redelivered event is a duplicate that succeeds, so only this counter can raise the alert."""
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, deliveries = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    owner = {"claim": deliveries, "issue_ack_token": episodes, "render": notifier}[step]
    def broken(*args, **kw):
        raise ConnectionError("permission denied")
    monkeypatch.setattr(owner, step, broken)
    failed, signal = _metric("failed"), crisis_signal(uuid4())
    with pytest.raises(ConnectionError):
        await pager.handle_detection(signal)
    assert _metric("failed") - failed == 2.0                                       # the clinician and the fallback mailbox
    assert (await pager.handle_detection(signal)).action is EpisodeAction.DUPLICATE
    clock.advance(15)
    assert await pager.retry_pending_pages() == 0
    assert _metric("failed") - failed == 4.0 and notifier.sent == []


async def test_an_error_after_the_send_is_not_counted_twice(monkeypatch) -> None:
    notifier = FakeNotifier(reject={C1.email})
    pager, _, deliveries = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    async def broken(*args, **kw):
        raise ConnectionError("pool closed")
    monkeypatch.setattr(deliveries, "record_attempt", broken)
    failed, fallback = _metric("failed"), _metric("fallback_delivered")
    with pytest.raises(ConnectionError):
        await pager.handle_detection(crisis_signal(uuid4()))
    assert (_metric("failed") - failed, _metric("fallback_delivered") - fallback) == (1.0, 1.0)


async def test_a_retry_that_breaks_before_any_send_counts_as_failed(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    async def broken(alert_id):
        raise ConnectionError("pool closed")
    monkeypatch.setattr(episodes, "get", broken)
    failed = _metric("failed")
    clock.advance(15)
    assert await pager.retry_pending_pages() == 0
    assert _metric("failed") - failed == 1.0


async def test_latency_of_a_late_first_delivery_counts_from_the_detection() -> None:
    total = REGISTRY.get_sample_value("solace_crisis_alert_latency_seconds_sum") or 0.0
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4(), at=START - timedelta(seconds=100)))
    notifier.reject.clear()
    clock.advance(15)
    await pager.retry_pending_pages()
    await pager.handle_detection(crisis_signal(uuid4(), at=START + timedelta(days=1)))   # a producer clock ahead of ours
    assert REGISTRY.get_sample_value("solace_crisis_alert_latency_seconds_sum") - total == 115.0


async def test_logs_name_the_alert_and_never_the_people() -> None:
    user, notifier = uuid4(), FakeNotifier(reject={C1.email})
    team = care_team(user, C1, consent=True, name="Taylor Q", phone="+15555550142")
    pager, episodes, _ = make_pager(roster=FakeRoster(care_teams={user: team}), notifier=notifier, clock=FixedClock())
    with capture_logs() as logs:
        outcome = await pager.handle_detection(crisis_signal(user))
    ref = str(outcome.alert_id)[:8]
    [first, fallback] = [e for e in logs if e["event"] == "crisis_page_attempt"]
    assert (first["alert_ref"], first["page_seq"], first["recipient_role"], first["outcome"], first["error_type"]) == (
        ref, 1, "care_team", "failed", "SMTPRecipientsRefused")
    assert (fallback["recipient_role"], fallback["outcome"]) == ("fallback", "fallback_delivered")
    [pending] = [e for e in logs if e["event"] == "crisis_page_pending"]
    assert (pending["log_level"], pending["alert_ref"], pending["page_seq"], pending["fallback_delivered"]) == ("error", ref, 1, True)
    for secret in ("test.invalid", "Taylor", "5555550142", str(user), "/ack/"):
        assert secret not in repr(logs)


async def test_deliveries_are_recorded_per_recipient_and_page() -> None:
    user, notifier = uuid4(), FakeNotifier(reject={C1.email})
    pager, _, deliveries = make_pager(roster=FakeRoster(care_teams={user: care_team(user, C1)}), notifier=notifier, clock=FixedClock())
    outcome = await pager.handle_detection(crisis_signal(user))
    assert [(r.kind, r.channel, r.template_id, r.alert_id, r.page_seq, r.recipient_role, r.subject_user_id, r.status)
            for r in deliveries.records()] == [
        ("crisis_page", "email", "crisis_alert", outcome.alert_id, 1, "care_team", user, "FAILED"),
        ("crisis_page", "email", "crisis_alert", outcome.alert_id, 1, "fallback", user, "DELIVERED")]
