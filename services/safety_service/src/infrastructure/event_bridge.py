"""
Solace-AI Safety Service - Kafka Event Bridge.
Publishes safety domain events to Kafka for inter-service communication.

This bridge connects the safety service's internal event system to the
Kafka event infrastructure, enabling real-time notifications for crisis events.
"""
from __future__ import annotations

from typing import Any

import structlog

from ..events import (
    SafetyEvent,
    SafetyEventHandler,
    EventType,
    get_event_publisher,
    to_kafka_event,
)

from solace_events.config import KafkaSettings
from solace_events.errors import EventPlaneNotStartedError
from solace_events.publisher import EventPublisher, OutboxPoller
from solace_events.service_plane import get_or_create_service_event_plane, get_service_event_plane

logger = structlog.get_logger(__name__)

# Event types that should be forwarded to Kafka
_BRIDGED_EVENT_TYPES = frozenset({
    EventType.CRISIS_DETECTED,
    EventType.CRISIS_RESOLVED,
    EventType.ESCALATION_TRIGGERED,
    EventType.ESCALATION_ACKNOWLEDGED,
    EventType.ESCALATION_RESOLVED,
    EventType.SAFETY_CHECK_COMPLETED,
    EventType.RISK_LEVEL_CHANGED,
    EventType.INCIDENT_CREATED,
    EventType.INCIDENT_RESOLVED,
    EventType.SAFETY_PLAN_CREATED,
    EventType.SAFETY_PLAN_ACTIVATED,
    EventType.SAFETY_PLAN_UPDATED,
    EventType.OUTPUT_FILTERED,
    EventType.TRAJECTORY_ALERT,
})


class KafkaEventBridge(SafetyEventHandler):
    """
    Event handler that bridges safety events to Kafka.

    Converts local safety domain events to shared event schemas
    and publishes them to the appropriate Kafka topics for
    inter-service communication.
    """

    def __init__(
        self,
        kafka_settings: KafkaSettings | None = None,
        use_mock: bool = False,
        postgres_pool: Any = None,
    ) -> None:
        self._started = False
        # Only the bridge that made the plane stops it: a plane that the runtime started is the runtime's.
        try:
            get_service_event_plane("safety-service")
            self._created_plane = False
        except EventPlaneNotStartedError:
            self._created_plane = True
        # An existing plane is reused as it is. Strict environments refuse an unsafe one (EventPlaneConfigError).
        self._plane = get_or_create_service_event_plane(
            "safety-service", pool=postgres_pool, kafka_settings=kafka_settings, use_mock=use_mock,
        )
        logger.info("kafka_event_bridge_initialized", use_mock=use_mock)

    @property
    def _publisher(self) -> EventPublisher:
        """The plane's outbox publisher."""
        return self._plane.publisher

    @property
    def _poller(self) -> OutboxPoller | None:
        """The plane's outbox poller, while the plane runs."""
        return self._plane.poller

    async def start(self) -> None:
        """Start the event plane. If that fails, the plane has released what it started, and the error is raised."""
        if self._started:
            return
        await self._plane.start()
        self._started = True
        logger.info("kafka_event_bridge_started")

    async def stop(self) -> None:
        """Stop the event plane if this bridge made it. Safe after a failed start, and to repeat."""
        was_started = self._started
        try:
            if self._created_plane:
                # Not by service name: another plane may be registered under it by now.
                await self._plane.stop()
        finally:
            self._started = False
        if was_started:
            logger.info("kafka_event_bridge_stopped")

    async def handle(self, event: SafetyEvent) -> None:
        """Handle a safety event by converting and publishing to Kafka. The plane counts a failed capture."""
        if not self._started:
            # The event is lost here: a service must stop what sends events before it stops the bridge.
            logger.error("kafka_bridge_not_started", event_type=event.event_type.value)
            return

        try:
            kafka_event = to_kafka_event(event)
            if kafka_event:
                await self._plane.publish(kafka_event)
                logger.info(
                    "safety_event_published_to_kafka",
                    event_type=event.event_type.value,
                    event_id=str(event.event_id),
                    kafka_event_type=kafka_event.event_type,
                )
            else:
                logger.debug("event_not_bridged_to_kafka", event_type=event.event_type.value)
        except Exception as e:
            # Types only: an error message can quote the event (PHI).
            logger.error(
                "kafka_publish_failed",
                event_type=event.event_type.value,
                event_id=str(event.event_id),
                error_type=type(e).__name__,
            )


class SafetyCrisisNotificationBridge:
    """
    High-level bridge for crisis notifications.

    Integrates with the safety service's event publisher to automatically
    send crisis and escalation events to Kafka for notification service
    consumption.
    """

    def __init__(
        self,
        kafka_settings: KafkaSettings | None = None,
        use_mock: bool = False,
        postgres_pool: Any = None,
    ) -> None:
        self._bridge = KafkaEventBridge(
            kafka_settings=kafka_settings,
            use_mock=use_mock,
            postgres_pool=postgres_pool,
        )
        self._registered = False

    async def start(self) -> None:
        """Start the bridge and register with the event publisher. A failure releases what was started."""
        await self._bridge.start()

        if not self._registered:
            try:
                publisher = get_event_publisher()
                for event_type in _BRIDGED_EVENT_TYPES:
                    publisher.register_handler(event_type, self._bridge)
            except BaseException:
                await self._bridge.stop()
                raise
            self._registered = True
            # The publisher writes to the outbox itself and ignores the handlers (WS-12.8): the bridge runs the plane.
            logger.info("safety_notification_bridge_started")

    async def stop(self) -> None:
        """Stop the bridge."""
        await self._bridge.stop()
        logger.info("safety_notification_bridge_stopped")


_notification_bridge: SafetyCrisisNotificationBridge | None = None


def get_notification_bridge() -> SafetyCrisisNotificationBridge:
    """Get the singleton notification bridge instance."""
    global _notification_bridge
    if _notification_bridge is None:
        _notification_bridge = SafetyCrisisNotificationBridge()
    return _notification_bridge


async def initialize_notification_bridge(
    kafka_settings: KafkaSettings | None = None,
    use_mock: bool = False,
    postgres_pool: Any = None,
) -> SafetyCrisisNotificationBridge:
    """Initialize and start the notification bridge."""
    global _notification_bridge
    _notification_bridge = None  # a start that fails leaves no bridge behind
    bridge = SafetyCrisisNotificationBridge(
        kafka_settings=kafka_settings,
        use_mock=use_mock,
        postgres_pool=postgres_pool,
    )
    await bridge.start()
    _notification_bridge = bridge
    return bridge
