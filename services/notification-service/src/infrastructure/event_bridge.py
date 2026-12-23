"""
Solace-AI Notification Service - Kafka Event Bridge.
Bridges notification delivery events to Kafka for analytics tracking.
"""
from __future__ import annotations

from typing import Any

import structlog

from ..events import NotificationEvent, to_kafka_event

from solace_events.config import KafkaSettings
from solace_events.errors import EventPlaneNotStartedError
from solace_events.publisher import EventPublisher, OutboxPoller
from solace_events.service_plane import get_or_create_service_event_plane, get_service_event_plane

logger = structlog.get_logger(__name__)


class KafkaEventBridge:
    """Bridges notification events to Kafka."""

    def __init__(
        self,
        kafka_settings: KafkaSettings | None = None,
        use_mock: bool = False,
        postgres_pool: Any = None,
    ) -> None:
        self._started = False
        # Only the bridge that made the plane stops it: a plane that the runtime started is the runtime's.
        try:
            get_service_event_plane("notification-service")
            self._created_plane = False
        except EventPlaneNotStartedError:
            self._created_plane = True
        # An existing plane is reused as it is. Strict environments refuse an unsafe one (EventPlaneConfigError).
        self._plane = get_or_create_service_event_plane(
            "notification-service", pool=postgres_pool, kafka_settings=kafka_settings, use_mock=use_mock,
        )
        logger.info("notification_kafka_bridge_initialized")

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
        logger.info("notification_kafka_bridge_started")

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
            logger.info("notification_kafka_bridge_stopped")

    async def bridge_event(self, event: NotificationEvent) -> bool:
        """Convert and publish a notification event to Kafka.

        Returns True if the event was captured for Kafka, False otherwise. The plane counts a failed capture.
        """
        if not self._started:
            # The event is lost here: a service must stop what sends events before it stops the bridge.
            logger.error("notification_kafka_bridge_not_started", event_type=event.event_type.value)
            return False
        try:
            kafka_event = to_kafka_event(event)
            if kafka_event:
                await self._plane.publish(kafka_event)
                logger.debug(
                    "notification_event_bridged",
                    event_type=event.event_type.value,
                    kafka_type=kafka_event.event_type,
                )
                return True
            return False
        except Exception as e:
            # Types only: an error message can quote the event (PHI).
            logger.error(
                "notification_kafka_bridge_error",
                event_type=event.event_type.value,
                error_type=type(e).__name__,
            )
            return False


_bridge: KafkaEventBridge | None = None


def get_event_bridge() -> KafkaEventBridge | None:
    """Get the singleton event bridge instance."""
    return _bridge


async def initialize_event_bridge(
    kafka_settings: KafkaSettings | None = None,
    use_mock: bool = False,
    postgres_pool: Any = None,
) -> KafkaEventBridge:
    """Initialize and start the Kafka event bridge."""
    global _bridge
    _bridge = None  # a start that fails leaves no bridge behind
    bridge = KafkaEventBridge(kafka_settings=kafka_settings, use_mock=use_mock, postgres_pool=postgres_pool)
    await bridge.start()
    _bridge = bridge
    return bridge
