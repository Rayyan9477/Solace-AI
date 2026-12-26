"""MVP-029 (supporting): notification erases delivery records and pseudonymizes crisis episodes (D-24)."""
from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import structlog

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
import src.main as main
from notification_fakes import FakeNotifier, FakeRoster, FixedClock, clinician, crisis_signal, make_pager
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_infrastructure.gdpr.erasure import ErasureIncomplete
from solace_security.phi_codec import crisis_pseudonym, reset_phi_codec
from solace_testing.contracts import load_event_contracts, verify_event_producer
from src.domain.alert_metrics import MONITORING_ALERT_DELIVERY_TOTAL
from src.domain.episodes import AckOutcome, EpisodeAction
from src.domain.erasure import build_notification_erasure
from src.domain.monitoring import RiskDigest
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository

STORES = ("notification_delivery_records", "notification_risk_windows", "crisis_episodes_pseudonymized")
C1, BACKUP = clinician("clin-c1@test.invalid"), clinician("clin-backup@test.invalid", backup=True)
FALLBACK = "fallback-oncall@test.invalid"
EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"


def _pseudonym(user_id: UUID) -> UUID:
    return UUID(int=user_id.int ^ 0xFFFF)


def test_mvp_029_registers_exactly_the_notification_stores() -> None:
    erasure = build_notification_erasure(deliveries=InMemoryDeliveryRepository(), episodes=InMemoryCrisisAlertRepository(),
                                         pseudonym=_pseudonym)
    assert erasure.store_names == STORES


async def test_mvp_029_erasure_keeps_episodes_under_a_pseudonym_and_is_idempotent() -> None:
    clock, episodes, deliveries = FixedClock(), InMemoryCrisisAlertRepository(), InMemoryDeliveryRepository()
    user, other = uuid4(), uuid4()
    mine = await contract.open_episode(episodes, clock, user=user)
    theirs = await contract.open_episode(episodes, clock, user=other)
    claim = await deliveries.claim(**dict(contract.KEY, alert_id=mine.alert_id, page_seq=1, subject_user_id=user), now=clock())
    await deliveries.record_attempt(claim, delivered=True, error_code=None, duration_ms=5, now=clock())
    await episodes.record_risk(user_id=user, level="ELEVATED", categories=[], now=clock())
    erasure = build_notification_erasure(deliveries=deliveries, episodes=episodes, pseudonym=_pseudonym, clock=clock)
    report = await erasure.erase(str(user))
    assert report.deleted == {"notification_delivery_records": 1, "notification_risk_windows": 1, "crisis_episodes_pseudonymized": 1}
    kept = await episodes.get(mine.alert_id)
    assert (kept.user_id, kept.max_level, kept.categories) == (_pseudonym(user), "CRITICAL", ["suicidal_ideation"])
    assert episodes.pseudonymized_at == {mine.alert_id: clock()}
    assert (await episodes.get(theirs.alert_id)).user_id == other
    assert (await erasure.erase(str(user))).total_deleted == 0


async def test_mvp_029_without_a_pseudonym_the_erasure_is_incomplete_and_the_episode_is_kept() -> None:
    """The user's id must never be left behind in silence, and never cost the record of the crisis."""
    clock, episodes, deliveries = FixedClock(), InMemoryCrisisAlertRepository(), InMemoryDeliveryRepository()
    episode = await contract.open_episode(episodes, clock)
    def no_salt(user_id: UUID) -> UUID:
        raise RuntimeError("no salt")
    with pytest.raises(ErasureIncomplete) as exc:
        await build_notification_erasure(deliveries=deliveries, episodes=episodes, pseudonym=no_salt).erase(str(episode.user_id))
    assert exc.value.failed == {"crisis_episodes_pseudonymized": "RuntimeError"}
    assert await episodes.get(episode.alert_id) == episode


# --- the pager and the digest beside an erasure -------------------------------------------------------------------


class _Env:
    def __init__(self) -> None:
        self.clock, self.notifier, self.roster = FixedClock(), FakeNotifier(), FakeRoster(on_call=[C1, BACKUP])
        self.pager, self.episodes, self.deliveries = make_pager(roster=self.roster, notifier=self.notifier, clock=self.clock)
        self.digest = RiskDigest(episodes=self.episodes, deliveries=self.deliveries, roster=self.roster, notifier=self.notifier,
                                 settings=self.pager.settings, clock=self.clock, monotonic=self.clock.monotonic)

    async def erase(self, user: UUID):
        return await build_notification_erasure(deliveries=self.deliveries, episodes=self.episodes, pseudonym=_pseudonym,
                                                clock=self.clock).erase(str(user))

    def erase_during_the_next_send(self, monkeypatch, user: UUID) -> None:
        original = self.notifier.deliver_one
        async def erased_meanwhile(*args, **kw):
            monkeypatch.setattr(self.notifier, "deliver_one", original)
            await self.erase(user)
            return await original(*args, **kw)
        monkeypatch.setattr(self.notifier, "deliver_one", erased_meanwhile)


async def test_d24_an_open_episode_of_an_erased_user_is_still_repaged_and_its_link_works() -> None:
    env, user = _Env(), uuid4()
    alert_id = (await env.pager.handle_detection(crisis_signal(user))).alert_id
    [first] = env.notifier.to(C1.email)
    await env.erase(user)
    env.clock.advance(900)
    assert await env.pager.repage_due() == 1
    assert len(env.notifier.to(BACKUP.email)) == len(env.notifier.to(FALLBACK)) == 1
    assert {record.subject_user_id for record in env.deliveries.records()} == {_pseudonym(user)}
    token = re.search(r"/ack/([\w-]+)", first.body).group(1)
    acknowledged = await env.episodes.acknowledge_with_token(token, now=env.clock())
    assert (acknowledged.outcome, acknowledged.alert_id) == (AckOutcome.ACKNOWLEDGED, alert_id)


async def test_d24_a_page_in_hand_during_the_erasure_is_sent_again_and_not_lost(monkeypatch) -> None:
    env, user = _Env(), uuid4()
    env.roster.on_call_clinicians = [C1]
    env.erase_during_the_next_send(monkeypatch, user)
    with pytest.raises(LookupError):
        await env.pager.handle_detection(crisis_signal(user))
    [episode] = await env.episodes.pending_pages()
    assert episode.user_id == _pseudonym(user)
    assert await env.pager.retry_pending_pages() == 1
    assert len(env.notifier.to(C1.email)) == 2 and await env.episodes.pending_pages() == []


async def test_d24_a_second_event_of_the_turn_after_the_erasure_pages_and_the_repeated_erasure_clears_it() -> None:
    """A late event of an erased user is unknown here. It pages once more, and WS-14.F3 repeats the erasure later."""
    env, user, turn = _Env(), uuid4(), uuid4()
    first = await env.pager.handle_detection(crisis_signal(user, turn=turn))
    await env.erase(user)
    second = await env.pager.handle_detection(crisis_signal(user, turn=turn))
    assert (second.action, second.clinician_deliveries) == (EpisodeAction.OPEN, 1)
    assert (await env.erase(user)).deleted == dict(zip(STORES, (1, 0, 1), strict=True))
    assert {(await env.episodes.get(o.alert_id)).user_id for o in (first, second)} == {_pseudonym(user)}


async def _due_windows(env: _Env, *users: UUID) -> None:
    for user in users:
        await env.digest.record(user_id=user, level="ELEVATED", categories=[], correlation_id=uuid4())
        env.clock.advance(1)
    env.clock.advance(900)


def _failed_digests() -> float:
    return MONITORING_ALERT_DELIVERY_TOTAL.labels(outcome="failed")._value.get()


async def test_mvp_156_a_window_erased_during_its_digest_does_not_stop_the_next_one(monkeypatch) -> None:
    env, erased, other, failed = _Env(), uuid4(), uuid4(), _failed_digests()
    env.notifier.reject = {FALLBACK}
    await _due_windows(env, erased, other)
    env.erase_during_the_next_send(monkeypatch, erased)
    assert await env.digest.send_due() == 1
    assert f"User id: {other}" in env.notifier.sent[-1].body
    assert env.notifier.attempts == [C1.email, C1.email]                           # no fallback mail about the erased user
    assert {record.subject_user_id for record in env.deliveries.records()} == {other}
    assert _failed_digests() == failed                                             # an erasure is not a failed delivery
    assert await env.digest.send_due() == 0                                        # nothing is owed for either


async def test_d24_a_window_erased_while_an_earlier_digest_is_sent_is_never_mailed(monkeypatch) -> None:
    env, first, erased, last = _Env(), uuid4(), uuid4(), uuid4()
    await _due_windows(env, first, erased, last)
    env.erase_during_the_next_send(monkeypatch, erased)
    assert await env.digest.send_due() == 2
    assert [str(erased) in mail.body for mail in env.notifier.sent] == [False, False]
    assert {record.subject_user_id for record in env.deliveries.records()} == {first, last}


async def test_d24_a_digest_ends_as_soon_as_its_record_is_gone_even_before_the_window_is(monkeypatch) -> None:
    """The erasure deletes the records first. Between its two parts the window is still there."""
    env, user, failed = _Env(), uuid4(), _failed_digests()
    await _due_windows(env, user)
    original = env.notifier.deliver_one
    async def records_erased_meanwhile(*args, **kw):
        await env.deliveries.erase_subject(user)
        return await original(*args, **kw)
    monkeypatch.setattr(env.notifier, "deliver_one", records_erased_meanwhile)
    assert await env.digest.send_due() == 0
    assert env.notifier.attempts == [C1.email] and env.deliveries.records() == [] and _failed_digests() == failed


async def test_d24_a_window_erased_after_the_clinicians_failed_does_not_reach_the_fallback_mailbox(monkeypatch) -> None:
    env, user, failed = _Env(), uuid4(), _failed_digests()
    env.notifier.reject = {C1.email}
    await _due_windows(env, user)
    record_attempt = env.deliveries.record_attempt
    async def then_erased(*args, **kw) -> None:
        await record_attempt(*args, **kw)
        await env.erase(user)
    monkeypatch.setattr(env.deliveries, "record_attempt", then_erased)
    assert await env.digest.send_due() == 0
    assert env.notifier.attempts == [C1.email] and env.deliveries.records() == [] and _failed_digests() == failed


async def test_d24_a_window_erased_after_its_last_failed_mail_does_not_stop_the_next_one(monkeypatch) -> None:
    env, erased, other = _Env(), uuid4(), uuid4()
    env.notifier.reject = {C1.email, FALLBACK}
    await _due_windows(env, erased, other)
    record_attempt = env.deliveries.record_attempt
    async def then_erased_after_the_fallback(*args, **kw) -> None:
        await record_attempt(*args, **kw)
        if env.notifier.attempts == [C1.email, FALLBACK]:
            await env.erase(erased)
    monkeypatch.setattr(env.deliveries, "record_attempt", then_erased_after_the_fallback)
    assert await env.digest.send_due() == 0
    assert env.notifier.attempts == [C1.email, FALLBACK] * 2
    [window] = await env.episodes.due_risk_windows(now=env.clock(), window_seconds=0)
    assert (window.user_id, window.attempts) == (other, 1)


async def test_d24_a_late_assessment_after_the_erasure_does_not_bring_the_old_digest_back(monkeypatch) -> None:
    """The new window is another one: the old summary is not sent for it, and it is neither closed nor charged."""
    env, first, user = _Env(), uuid4(), uuid4()
    await _due_windows(env, first, user)
    original = env.notifier.deliver_one
    async def erased_and_assessed_again(*args, **kw):
        monkeypatch.setattr(env.notifier, "deliver_one", original)
        await env.erase(user)
        await env.digest.record(user_id=user, level="ELEVATED", categories=[], correlation_id=uuid4())
        return await original(*args, **kw)
    monkeypatch.setattr(env.notifier, "deliver_one", erased_and_assessed_again)
    assert await env.digest.send_due() == 1
    assert [str(user) in mail.body for mail in env.notifier.sent] == [False]
    [window] = await env.episodes.due_risk_windows(now=env.clock(), window_seconds=0)
    assert (window.user_id, window.window_started_at, window.attempts) == (user, env.clock(), 0)


@pytest.mark.parametrize(("broken_part", "records"), [("deliver_one", 2), ("render", 0)])
async def test_mvp_156_a_lookup_bug_is_a_failure_and_not_an_erasure(monkeypatch, broken_part, records) -> None:
    env, user, failed = _Env(), uuid4(), _failed_digests()
    await _due_windows(env, user)
    def broken(*args, **kw):
        raise KeyError("synthetic")
    monkeypatch.setattr(env.notifier, broken_part, broken)
    assert await env.digest.send_due() == 0
    assert _failed_digests() == failed + 1 and len(env.deliveries.records()) == records  # a broken mail: both tiers
    [window] = await env.episodes.due_risk_windows(now=env.clock(), window_seconds=0)
    assert window.attempts == 1


# --- the lifespan's consumer ---------------------------------------------------------------------------------------


class _Plane:
    def __init__(self) -> None:
        self.handlers, self.published, self.task = {}, [], object()

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.handlers[topic, tuple(event_types), group_id] = handler

    def long_running_tasks(self) -> dict:
        return {f"consumer:{group}": self.task for _, _, group in self.handlers}

    async def publish(self, event, *, conn=None):
        self.published.append(event)

    async def stop(self) -> None: ...


def _runtime(plane) -> SimpleNamespace:
    tasks: dict = {}
    return SimpleNamespace(event_plane=plane, tasks=tasks, register_background_task=tasks.__setitem__,
                           register_shutdown=lambda name, closer: None)


@pytest.fixture
def salt(monkeypatch):
    reset_phi_codec()
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "unit-test-search-salt-0123456789abcdef")
    yield
    reset_phi_codec()


async def test_mvp_029_the_service_erases_on_user_deleted_with_the_salted_pseudonym_and_reports(monkeypatch, salt) -> None:
    async def no_events(user_id) -> int:
        return 0
    async def no_audit(*args, **kw) -> None: ...
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", no_events)
    monkeypatch.setattr("solace_security.audit_runtime.audit", no_audit)
    episodes, deliveries, plane = InMemoryCrisisAlertRepository(), InMemoryDeliveryRepository(), _Plane()
    episode = await contract.open_episode(episodes, FixedClock())
    runtime = _runtime(plane)
    main._start_erasure_consumer(runtime, episodes=episodes, deliveries=deliveries)
    group = "solace-group-erasure-notification-service"
    [(key, handler)] = plane.handlers.items()
    assert key == ("solace.users", ("user.deleted",), group)
    assert runtime.tasks == {f"consumer:{group}": plane.task}                      # /live sees a dead consumer
    await handler(UserDeletedKafkaEvent(user_id=episode.user_id, reason="user_request",
                                        metadata=EventMetadata(source_service="user-service")))
    [report] = plane.published
    assert (report.service_name, report.stores) == (
        "notification-service", {**dict(zip(STORES, (0, 0, 1), strict=True)), "event_tables": 0})
    assert await episodes.get(episode.alert_id) == replace(episode, user_id=crisis_pseudonym(episode.user_id))
    [promised] = load_event_contracts(EVENTS / "notification__user")  # MVP-357: what user-service is promised
    assert verify_event_producer(promised, report) == []
    assert set(report.stores) == set(promised.example["stores"])


def test_mvp_029_without_an_event_plane_the_service_warns_and_boots(monkeypatch) -> None:
    monkeypatch.setattr(main, "logger", structlog.get_logger("main.test"))
    with structlog.testing.capture_logs() as logs:
        main._start_erasure_consumer(_runtime(None), episodes=object(), deliveries=object())
    assert [(entry["event"], entry["log_level"]) for entry in logs] == [("user_erasure_not_consumed", "warning")]
