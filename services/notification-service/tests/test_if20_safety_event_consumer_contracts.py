"""IF-20 consumer half: notification accepts every producer's contract example; one turn from all producers is one page (MVP-299)."""
from __future__ import annotations

import sys
from pathlib import Path
from uuid import UUID, uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from notification_fakes import FakeNotifier, FakeRoster, FixedClock, clinician, make_pager
from solace_clinical import CATEGORIES
from solace_events.consumer import ProcessingStatus
from solace_events.schemas import EVENT_REGISTRY, BaseEvent, SessionStartedEvent, get_topic_for_event
from solace_events.service_plane import ServiceEventPlane
from solace_testing.contracts import EventContract, load_event_contracts, verify_event_consumer
from src.consumers import NOTIFICATION_GROUP, handle_safety_event, register_safety_handlers
from src.domain.monitoring import RiskDigest

pytestmark = pytest.mark.contract
CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"
K = clinician("clin-k@test.invalid")
EXPECTED = {("orchestrator-service", "safety.crisis.detected"), ("safety-service", "safety.crisis.detected"),
            ("safety-service", "safety.escalation.triggered"), ("safety-service", "safety.assessment.completed"),
            ("therapy-service", "safety.crisis.detected"), ("diagnosis-service", "safety.crisis.detected")}
LEVEL_FIELD = {"safety.crisis.detected": "crisis_level", "safety.escalation.triggered": "priority",
               "safety.assessment.completed": "risk_level"}
NOT_CLASSIFIED = "not classified (open the patient record)"
NOT_CODES = ("none reported", NOT_CLASSIFIED)  # what the Categories line says when the page has no code
FREE_TEXT = "synthetic free text"


def _contracts() -> list[EventContract]:
    # user.deleted goes to the erasure consumer, another group (test_mvp_029_notification_erasure_wiring.py).
    return [c for c in load_event_contracts(CONTRACTS)
            if c.consumer == "notification-service" and c.event_type != "user.deleted"]


def _name(contract: EventContract) -> str:
    return f"{contract.producer}:{contract.event_type}"


every_contract = pytest.mark.parametrize("contract", _contracts(), ids=_name)


def _harness():
    notifier, clock, monitored = FakeNotifier(), FixedClock(), []
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[K]), notifier=notifier, clock=clock)
    async def monitor(**kw):
        monitored.append(kw)
    return pager, episodes, notifier, monitor, monitored, clock


def _subscribed():
    """The service's own subscription, on a plane with a mock broker."""
    pager, episodes, notifier, _, _, clock = _harness()
    digest = RiskDigest(episodes=episodes, deliveries=pager._deliveries, roster=pager._roster, notifier=notifier,
                        settings=pager.settings, clock=clock, monotonic=clock.monotonic)
    plane = ServiceEventPlane("notification-service-test", pool=None, strict=False, use_mock=True)
    register_safety_handlers(plane, pager=pager, digest=digest)
    return plane, episodes, notifier


def _event(contract: EventContract, *, user: str, turn: str, level: str, codes: list[str] | None = None) -> BaseEvent:
    """The contract's example as another event: a new id, this user, turn and level, and ``codes`` if given."""
    example = contract.example
    data = {**example, "user_id": user, LEVEL_FIELD[contract.event_type]: level,
            "metadata": {**example["metadata"], "event_id": str(uuid4()), "correlation_id": turn}}
    if codes is not None:
        if contract.event_type == "safety.crisis.detected":
            data["trigger_indicators"] = codes
        elif contract.event_type == "safety.escalation.triggered":
            data["escalation_reason"] = ":".join(["auto", level, *([",".join(codes)] if codes else [])])
        else:
            data["risk_factors"] = [{**example["risk_factors"][0], "evidence": code} for code in codes]
    return EVENT_REGISTRY[contract.event_type].model_validate(data)


def _example_codes(contract: EventContract) -> set[str]:
    example = contract.example
    if contract.event_type == "safety.crisis.detected":
        return set(example["trigger_indicators"])
    if contract.event_type == "safety.escalation.triggered":
        return set(example["escalation_reason"].split(":")[2].split(","))
    return {factor["evidence"] for factor in example["risk_factors"]}


def _categories(body: str) -> str:
    [line] = [line for line in body.splitlines() if line.startswith("Categories:")]
    return line.removeprefix("Categories:").strip()


def _page_codes(body: str) -> set[str]:
    text = _categories(body)
    return set() if text in NOT_CODES else {code.strip() for code in text.split(",")}


def test_every_crisis_producer_has_a_contract_for_notification() -> None:
    assert {(c.producer, c.event_type) for c in _contracts()} >= EXPECTED


@every_contract
async def test_if20_dispatcher_accepts_the_contract_example(contract) -> None:
    pager, episodes, notifier, monitor, monitored, _ = _harness()
    await verify_event_consumer(contract, lambda e: handle_safety_event(e, pager=pager, monitor=monitor))
    codes = _example_codes(contract)
    assert codes and codes <= CATEGORIES
    if contract.example[LEVEL_FIELD[contract.event_type]] in ("HIGH", "CRITICAL"):
        [page], [episode] = notifier.sent, await episodes.list_episodes(statuses=["open"])
        assert monitored == [] and _page_codes(page.body) == codes
        assert episode.sources == [contract.producer] and str(episode.user_id) == contract.example["user_id"]
        assert [str(c) for c in episode.correlation_ids] == [contract.example["metadata"]["correlation_id"]]
    else:
        assert notifier.sent == [] and [set(m["categories"]) for m in monitored] == [codes]


@every_contract
async def test_if20_the_contract_event_gets_through_the_subscription(contract) -> None:
    """A type or a topic that the service does not subscribe to would never reach the dispatcher."""
    plane, _, notifier = _subscribed()
    event = _event(contract, user=str(uuid4()), turn=str(uuid4()), level="CRITICAL")
    group, topic = plane._groups[NOTIFICATION_GROUP], get_topic_for_event(event)
    assert topic in group.topics
    result = await group.consumer._process_message(topic, 0, 0, event.to_dict())
    assert result.status is ProcessingStatus.SUCCESS and len(notifier.sent) == 1


@pytest.mark.parametrize(("level", "store_call"), [("CRITICAL", "lock_user"), ("ELEVATED", "record_risk")],
                         ids=["page", "monitor"])
@every_contract
async def test_an_event_that_could_not_be_stored_is_retried_and_kept_as_a_dead_letter(
        contract, level, store_call, monkeypatch) -> None:
    """An error that stayed in the handler would mark the event as processed, and the detection would be lost."""
    plane, episodes, notifier = _subscribed()
    calls = []
    async def down(*args, **kw):
        calls.append(store_call)
        raise ConnectionError("pool closed")
    monkeypatch.setattr(episodes, store_call, down)
    if contract.event_type == "safety.escalation.triggered" and level == "ELEVATED":
        level = "MEDIUM"
    event = _event(contract, user=str(uuid4()), turn=str(uuid4()), level=level)
    consumer = plane._groups[NOTIFICATION_GROUP].consumer
    result = await consumer._process_message(get_topic_for_event(event), 0, 0, event.to_dict())
    assert result.status is ProcessingStatus.FAILED and len(calls) == consumer._max_attempts > 1
    assert not await plane._idempotency_store.was_processed(event.metadata.event_id, NOTIFICATION_GROUP)
    assert await plane._dlq_store.count_unresolved_by_group([NOTIFICATION_GROUP]) == {NOTIFICATION_GROUP: 1}
    assert notifier.sent == []


async def test_mvp_299_one_turn_reported_by_every_producer_is_one_page() -> None:
    pager, episodes, notifier, monitor, _, _ = _harness()
    user, turn = str(uuid4()), str(uuid4())
    for c in [c for c in _contracts() if c.event_type == "safety.crisis.detected"]:
        await handle_safety_event(_event(c, user=user, turn=turn, level="CRITICAL"), pager=pager, monitor=monitor)
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert len(notifier.sent) == 1
    assert set(episode.sources) == {"orchestrator-service", "safety-service", "therapy-service", "diagnosis-service"}


@pytest.mark.parametrize("first", range(len(_contracts())), ids=[_name(c) for c in _contracts()])
async def test_mvp_299_one_turn_is_one_page_whoever_is_first_and_however_late_the_rest(first) -> None:
    """The turn id joins the events, not the coalescing window: a producer's backlog can arrive after it closed."""
    pager, episodes, notifier, monitor, monitored, clock = _harness()
    user, turn, contracts = str(uuid4()), str(uuid4()), _contracts()
    for contract in contracts[first:] + contracts[:first]:
        await handle_safety_event(_event(contract, user=user, turn=turn, level="CRITICAL"), pager=pager, monitor=monitor)
        clock.advance(pager.settings.alert_coalesce_seconds + 1)
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert len(notifier.sent) == 1 and monitored == [] and episode.correlation_ids == [UUID(turn)]
    assert set(episode.sources) == {c.producer for c in contracts}
    assert set(episode.categories) == set().union(*(_example_codes(c) for c in contracts))


async def test_a_turn_that_rises_to_critical_in_another_producer_pages_again() -> None:
    pager, episodes, notifier, monitor, _, _ = _harness()
    user, turn = str(uuid4()), str(uuid4())
    by_name = {_name(c): c for c in _contracts()}
    for name, level in [("orchestrator-service:safety.crisis.detected", "HIGH"),
                        ("safety-service:safety.assessment.completed", "HIGH"),
                        ("safety-service:safety.crisis.detected", "CRITICAL"),
                        ("safety-service:safety.escalation.triggered", "CRITICAL"),
                        ("diagnosis-service:safety.crisis.detected", "HIGH")]:
        await handle_safety_event(_event(by_name[name], user=user, turn=turn, level=level), pager=pager, monitor=monitor)
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert episode.max_level == "CRITICAL"
    assert [next(level for level in ("CRITICAL", "HIGH") if level in s.subject) for s in notifier.sent] == ["HIGH", "CRITICAL"]


@every_contract
@pytest.mark.parametrize("codes", [[], [FREE_TEXT]], ids=["no_code_sent", "free_text_sent"])
async def test_a_page_without_codes_never_says_that_nothing_was_reported(contract, codes) -> None:
    """The page has a basis: a producer sends no code for a flag it cannot name, and free text is withheld here."""
    pager, _, notifier, monitor, monitored, _ = _harness()
    event = _event(contract, user=str(uuid4()), turn=str(uuid4()), level="HIGH", codes=codes)
    await handle_safety_event(event, pager=pager, monitor=monitor)
    [page] = notifier.sent
    assert _categories(page.body) == NOT_CLASSIFIED and monitored == []
    assert FREE_TEXT not in page.subject + page.body


@pytest.mark.parametrize("raw", ["ELEVATED", "LOW"])
@every_contract
async def test_the_same_event_below_high_pages_nobody(contract, raw) -> None:
    """ELEVATED is monitored; an escalation calls it MEDIUM. LOW is monitored only when somebody escalated it."""
    pager, episodes, notifier, monitor, monitored, _ = _harness()
    user, turn = uuid4(), uuid4()
    escalation = contract.event_type == "safety.escalation.triggered"
    level = "MEDIUM" if escalation and raw == "ELEVATED" else raw
    await handle_safety_event(_event(contract, user=str(user), turn=str(turn), level=level), pager=pager, monitor=monitor)
    expected = {"user_id": user, "level": raw, "categories": sorted(_example_codes(contract)), "correlation_id": turn}
    assert monitored == ([expected] if raw == "ELEVATED" or escalation else [])
    assert notifier.sent == [] and await episodes.count_open() == 0


async def test_unrelated_event_types_are_ignored() -> None:
    pager, episodes, notifier, monitor, monitored, _ = _harness()
    await handle_safety_event(SessionStartedEvent(user_id=uuid4(), session_number=1), pager=pager, monitor=monitor)
    assert notifier.sent == [] and monitored == [] and await episodes.count_open() == 0
