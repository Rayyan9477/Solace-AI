"""MVP-063/151/150 on real Kafka, Postgres (solace_app) and mailpit: from the topic to the mailbox, through the plane."""
from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import AsyncIterator
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

import src.main as main
from notification_fakes import care_team, clinician
from solace_events import service_plane
from solace_events.config import KafkaSettings
from solace_events.schemas import (
    CrisisDetectedEvent,
    CrisisLevel,
    EscalationTriggeredEvent,
    EventMetadata,
    SafetyAssessmentEvent,
)
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_infrastructure.runtime.bootstrap import ServiceRuntime
from src.consumers import NOTIFICATION_GROUP, register_safety_handlers
from src.domain.alert_settings import AlertSettings
from src.domain.channels import EmailConfig
from src.domain.crisis_paging import CrisisPager
from src.domain.monitoring import RiskDigest
from src.domain.recipients import CareTeam, Clinician
from src.domain.service import create_notification_service
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository
from src.infrastructure.delivery_repository import PostgresDeliveryRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration, pytest.mark.timeout(240)]

CRISIS_SUBJECT = "[Solace CRISIS"


class StaticRoster:
    """A roster that a test can change while the service runs."""

    def __init__(self, on_call: list[Clinician]) -> None:
        self.on_call_clinicians, self.care_teams = on_call, dict[UUID, CareTeam]()

    async def on_call(self) -> list[Clinician]:
        return list(self.on_call_clinicians)

    async def care_team(self, user_id: UUID) -> CareTeam:
        return self.care_teams.get(user_id) or care_team(user_id)


class Alerts:
    """The notification side of one test: its own topic, group, roster and mailboxes on the shared containers.

    The database is shared, so ``retry_pending_pages`` also finds what an earlier test left pending: count pages per
    episode (``ref``) after a sweep.
    """

    def __init__(self, plane, pg, kafka, mail, *, fallback: str | None = None) -> None:
        self.tag = tag = uuid4().hex[:8]
        self.plane, self.pg, self.kafka, self.mail = plane, pg, kafka, mail
        self.topic, self.group = f"test.safety.{tag}", f"{NOTIFICATION_GROUP}-{tag}"
        self.clin, self.fallback = f"clin-{tag}@test.invalid", fallback or f"fallback-{tag}@test.invalid"
        self.roster = StaticRoster([clinician(self.clin)])
        self.episodes = PostgresCrisisAlertRepository(pg.app_pool)
        parts = dict(episodes=self.episodes, deliveries=PostgresDeliveryRepository(pg.app_pool), roster=self.roster,
                     notifier=create_notification_service(email_config=EmailConfig(
                         smtp_host=mail.smtp_host, smtp_port=mail.smtp_port, tls_mode="none", from_email="alerts@test.invalid")),
                     settings=AlertSettings(fallback_oncall_email=self.fallback, ack_base_url="https://api.example.test",
                                            user_service_url="http://user-service:8001"))
        self.pager, self.digest = CrisisPager(**parts), RiskDigest(**parts)
        register_safety_handlers(plane, pager=self.pager, digest=self.digest, topic=self.topic, group_id=self.group)

    async def produce(self, event) -> None:
        await self.kafka.produce(self.topic, event)

    async def page(self, address: str, subject: str = CRISIS_SUBJECT, timeout: float = 60):
        return await asyncio.to_thread(self.mail.wait_for, address, subject, timeout)

    async def pages(self, address: str, subject: str = CRISIS_SUBJECT) -> int:
        return len(await asyncio.to_thread(self.mail.messages, address, subject))

    async def episode(self, user: UUID):
        [row] = await self.pg.superuser_fetch(
            "SELECT alert_id, status, page_count, pages_requested, correlation_ids FROM crisis_alerts WHERE user_id = $1", user)
        return row

    async def ref(self, user: UUID) -> str:
        return f"ref {str((await self.episode(user))['alert_id'])[:8]}"

    async def dead_letters(self, resolved: bool = False) -> list:
        return await self.pg.superuser_fetch(
            "SELECT event_id, event_type, original_topic FROM event_dead_letter WHERE consumer_group = $1 AND resolved = $2",
            self.group, resolved)

    async def wait_committed(self, messages: int, timeout: float) -> None:
        """Every partition of the topic is committed; together they hold ``messages``."""
        async with asyncio.timeout(timeout):
            while True:
                offsets = [await self.kafka.committed_offset(self.group, self.topic, p) for p in range(3)]
                if sum(offset or 0 for offset in offsets) >= messages:
                    return
                await asyncio.sleep(0.5)


@pytest_asyncio.fixture(loop_scope="session")
async def plane(pg_migrated, kafka_bootstrap) -> AsyncIterator[service_plane.ServiceEventPlane]:
    name = f"notification-service-{uuid4().hex[:8]}"
    yield await start_service_event_plane(name, pool=pg_migrated.app_pool, strict=False,
                                          kafka_settings=KafkaSettings(bootstrap_servers=kafka_bootstrap.bootstrap))
    await shutdown_service_event_plane(name)


@pytest_asyncio.fixture(loop_scope="session")
async def alerts(plane, pg_migrated, kafka_bootstrap, smtp_sink) -> Alerts:
    return Alerts(plane, pg_migrated, kafka_bootstrap, smtp_sink)


def _meta(turn: UUID | None = None, source: str = "safety-service") -> EventMetadata:
    return EventMetadata(correlation_id=turn or uuid4(), source_service=source)


def _crisis(user: UUID, level=CrisisLevel.CRITICAL, turn: UUID | None = None, source: str = "safety-service") -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=user, crisis_level=level, trigger_indicators=["suicidal_ideation"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call", metadata=_meta(turn, source))


async def test_mvp_151_redelivered_crisis_pages_once(alerts) -> None:
    user, turn = uuid4(), uuid4()
    event = _crisis(user, turn=turn)
    for message in (event, event, _crisis(user, turn=turn)):
        await alerts.produce(message)
    await alerts.page(alerts.clin, "[Solace CRISIS CRITICAL]")
    await asyncio.sleep(10)
    assert await alerts.pages(alerts.clin) == 1 and await alerts.pages(alerts.fallback) == 0
    [row] = await alerts.pg.superuser_fetch("SELECT page_count, status FROM crisis_alerts WHERE $1 = ANY(correlation_ids)", turn)
    assert tuple(row) == (1, "open")


async def test_mvp_150_page_is_recorded_without_body(alerts) -> None:
    user = uuid4()
    await alerts.produce(_crisis(user).model_copy(update={"trigger_indicators": ["suicidal_ideation", "synthetic free text"]}))
    mail = await alerts.page(alerts.clin)
    assert "https://api.example.test/api/v1/notifications/crisis-alerts/ack/" in mail.text
    assert "synthetic free text" not in mail.text and str(user) not in mail.text
    await alerts.wait_committed(1, 10)
    [row] = await alerts.pg.superuser_fetch(
        "SELECT kind, status, body, html_body, recipient_hash FROM notifications WHERE alert_id = $1", (await alerts.episode(user))["alert_id"])
    assert tuple(row) == ("crisis_page", "DELIVERED", None, None, hashlib.sha256(alerts.clin.encode()).hexdigest())


async def test_mvp_063_rejected_recipient_pages_the_fallback_without_holding_the_consumer(alerts) -> None:
    alerts.roster.on_call_clinicians = [clinician(f"reject-{alerts.tag}@test.invalid")]
    user = uuid4()
    await alerts.produce(_crisis(user))
    await alerts.page(alerts.fallback)
    await alerts.wait_committed(1, 10)
    assert await alerts.dead_letters() == []
    row = await alerts.episode(user)
    assert (row["page_count"], row["pages_requested"], row["status"]) == (0, 1, "open")
    for _ in range(3):
        await alerts.pager.retry_pending_pages()
    assert await alerts.pages(alerts.fallback, await alerts.ref(user)) == 1


async def test_crisis_review_f1_one_users_unreachable_recipient_does_not_delay_another_users_page(alerts) -> None:
    user_a, user_b, turn = uuid4(), uuid4(), uuid4()
    alerts.roster.care_teams[user_a] = care_team(user_a, clinician(f"reject-{alerts.tag}@test.invalid"))
    alerts.roster.on_call_clinicians = [clinician(alerts.clin)]
    high = CrisisLevel.HIGH
    for event in (
        _crisis(user_a, high, turn, "orchestrator-service"), _crisis(user_a, high, turn),
        EscalationTriggeredEvent(user_id=user_a, priority="HIGH", escalation_reason="auto:HIGH:suicidal_ideation", metadata=_meta(turn)),
        SafetyAssessmentEvent(user_id=user_a, risk_level=high, risk_score=Decimal("0.8"), detection_layer=1,
                              recommended_action="page_on_call", metadata=_meta(turn)),
        _crisis(user_b),
    ):
        await alerts.produce(event)
    await alerts.page(alerts.clin, "[Solace CRISIS CRITICAL]", timeout=20)
    await alerts.wait_committed(5, 20)
    ref_a, ref_b = await alerts.ref(user_a), await alerts.ref(user_b)
    assert await alerts.pages(alerts.clin, ref_b) == 1
    # A's own clinician is unreachable, so A's page goes on to the next tier: who is on call, and the fallback mailbox
    assert await alerts.pages(alerts.clin, ref_a) == 1
    assert await alerts.pages(alerts.fallback, ref_a) == 1
    assert await alerts.pages(alerts.fallback, ref_b) == 0


async def test_crisis_review_f1_total_failure_is_retried_by_the_sweep_until_delivered(plane, pg_migrated, kafka_bootstrap, smtp_sink) -> None:
    alerts = Alerts(plane, pg_migrated, kafka_bootstrap, smtp_sink, fallback=f"reject-fallback-{uuid4().hex[:8]}@test.invalid")
    alerts.roster.on_call_clinicians = [clinician(f"reject-{alerts.tag}@test.invalid")]
    user = uuid4()
    await alerts.produce(_crisis(user))
    await alerts.wait_committed(1, 30)
    await asyncio.sleep(20)
    assert await alerts.dead_letters() == [] and (await alerts.episode(user))["page_count"] == 0
    alerts.roster.on_call_clinicians = [clinician(alerts.clin)]
    await alerts.pager.retry_pending_pages()
    ref = await alerts.ref(user)
    await alerts.page(alerts.clin, ref, timeout=10)
    await alerts.pager.retry_pending_pages()
    assert await alerts.pages(alerts.clin, ref) == 1 and (await alerts.episode(user))["page_count"] == 1


async def test_b4_a_crisis_event_whose_handler_failed_is_a_dead_letter_and_pages_once_redriven(alerts, monkeypatch) -> None:
    """The episode cannot be stored: the event is retried, then kept, never recorded as processed, and paged later."""
    from solace_events.reaper import DLQReaper

    async def down(tx, user_id) -> None:
        raise ConnectionError("synthetic")
    monkeypatch.setattr(alerts.episodes, "lock_user", down)
    group = alerts.plane._groups[alerts.group].consumer
    monkeypatch.setattr(group, "_retry_base_seconds", 0.05)
    user = uuid4()
    event = _crisis(user)
    await alerts.produce(event)
    async with asyncio.timeout(60):
        while not (rows := await alerts.dead_letters()):
            await asyncio.sleep(0.25)
    assert [(row["event_id"], row["event_type"], row["original_topic"]) for row in rows] == [
        (event.metadata.event_id, "safety.crisis.detected", alerts.topic)]
    assert not await alerts.plane._idempotency_store.was_processed(event.metadata.event_id, alerts.group)
    monkeypatch.undo()
    reaper: DLQReaper = alerts.plane._reaper
    async with asyncio.timeout(60):
        while await alerts.dead_letters():
            await reaper.run_once()
            await asyncio.sleep(0.5)
    await alerts.page(alerts.clin, timeout=10)
    assert await alerts.pages(alerts.clin) == 1


async def test_a_bad_message_is_a_dead_letter_of_the_watched_group_and_does_not_block_the_next_page(alerts) -> None:
    await alerts.kafka.produce(alerts.topic, b"not-json\n")
    await alerts.produce(_crisis(uuid4()))
    await alerts.page(alerts.clin)
    async with asyncio.timeout(10):
        while not (rows := await alerts.dead_letters()):
            await asyncio.sleep(0.25)
    assert len(rows) == 1 and rows[0]["original_topic"] == alerts.topic


async def test_mvp_086_monitoring_mail_is_one_digest_per_window(alerts) -> None:
    user = uuid4()
    for code in ("hopelessness", "self_harm"):
        await alerts.produce(CrisisDetectedEvent(
            user_id=user, crisis_level=CrisisLevel.ELEVATED, trigger_indicators=[code], detection_layer=1,
            confidence=Decimal("0.6"), escalation_action="monitor", metadata=_meta()))
    await alerts.wait_committed(2, 30)
    assert await alerts.pages(alerts.clin, "[Solace") == 0
    await alerts.pg.superuser_fetch(
        "UPDATE risk_alert_windows SET window_started_at = window_started_at - interval '901 seconds' WHERE user_id = $1", user)
    await alerts.digest.send_due()
    mail = await alerts.page(alerts.clin, "[Solace RISK ELEVATED] monitoring summary - 2 assessment(s)", timeout=10)
    assert "Categories: hopelessness, self_harm" in mail.text and str(user) in mail.text
    [window] = await alerts.pg.superuser_fetch("SELECT status FROM risk_alert_windows WHERE user_id = $1", user)
    assert window["status"] == "sent"


async def test_cr_2_a_consumer_that_stopped_polling_is_not_ready(plane, monkeypatch) -> None:
    """The consumer task lives and the broker answers, but the poll loop hangs: only the age of the last poll shows it."""
    monkeypatch.setattr(service_plane, "CONSUMER_POLL_MAX_AGE_SECONDS", 3.0)
    monkeypatch.setattr("solace_infrastructure.runtime.bootstrap.READINESS_CACHE_SECONDS", 0.0)
    runtime = ServiceRuntime(main.SPEC)
    runtime.event_plane = plane

    async def plane_ready() -> tuple[bool, str]:  # as the runtime registers it
        return plane.readiness()

    runtime.register_readiness_check("event_plane", plane_ready, critical=True)
    main._start_crisis_consumer(runtime, pager=SimpleNamespace(), digest=SimpleNamespace(record=None))
    async with asyncio.timeout(60):
        while not (report := await runtime.evaluate_readiness()).ready:
            await asyncio.sleep(0.25)
    assert report.checks["safety_consumer"].ok

    async def stuck(*args, **kwargs):
        await asyncio.sleep(3600)

    adapter = plane._groups[NOTIFICATION_GROUP].consumer._consumer
    monkeypatch.setattr(adapter, "poll", stuck)
    since = time.monotonic()
    async with asyncio.timeout(15):
        while (report := await runtime.evaluate_readiness()).ready:
            await asyncio.sleep(0.25)
    assert report.checks["event_plane"].detail == f"consumer {NOTIFICATION_GROUP} not polling"
    assert time.monotonic() - since < 8 and runtime.dead_background_task() is None  # /live is green: only /ready sees it
