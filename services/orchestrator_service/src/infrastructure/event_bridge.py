"""
Solace-AI Orchestrator Service - Kafka Event Bridge.
Bridges orchestrator lifecycle events to Kafka for analytics and inter-service messaging.

Auto-subscribes to the EventBus on start() so all events are automatically bridged,
matching the pattern used by therapy and personality services.
"""
from __future__ import annotations

from typing import Any

import structlog

from ..events import EventBus, OrchestratorEvent, to_kafka_event

from solace_events.config import KafkaSettings
from solace_events.errors import EventPlaneNotStartedError
from solace_events.publisher import EventPublisher, OutboxPoller
from solace_events.service_plane import get_or_create_service_event_plane, get_service_event_plane

logger = structlog.get_logger(__name__)


class KafkaEventBridge:
    """Bridges orchestrator events to Kafka via the local EventBus.

    Accepts an EventBus and auto-subscribes on start(), so all published
    events are automatically converted and forwarded to Kafka.
    """

    def __init__(
        self,
        event_bus: EventBus | None = None,
        kafka_settings: KafkaSettings | None = None,
        use_mock: bool = False,
        postgres_pool: Any = None,
    ) -> None:
        self._event_bus = event_bus
        self._subscribed = False
        self._started = False
        # Only the bridge that made the plane stops it: a plane that the runtime started is the runtime's.
        try:
            get_service_event_plane("orchestrator-service")
            self._created_plane = False
        except EventPlaneNotStartedError:
            self._created_plane = True
        # An existing plane is reused as it is. Strict environments refuse an unsafe one (EventPlaneConfigError).
        self._plane = get_or_create_service_event_plane(
            "orchestrator-service", pool=postgres_pool, kafka_settings=kafka_settings, use_mock=use_mock,
        )
        logger.info("orchestrator_kafka_bridge_initialized")

    @property
    def _publisher(self) -> EventPublisher:
        """The plane's outbox publisher."""
        return self._plane.publisher

    @property
    def _poller(self) -> OutboxPoller | None:
        """The plane's outbox poller, while the plane runs."""
        return self._plane.poller

    async def start(self) -> None:
        """Start the event plane and subscribe to the EventBus. A failure releases what was started, and is raised."""
        if self._started:
            return
        try:
            await self._plane.start()
            if self._event_bus and not self._subscribed:  # a bus cannot drop this handler again
                self._event_bus.subscribe_all(self._handle_event)
                self._subscribed = True
        except BaseException:
            await self.stop()
            raise
        self._started = True
        logger.info("orchestrator_kafka_bridge_started")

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
            logger.info("orchestrator_kafka_bridge_stopped")

    async def _handle_event(self, event: OrchestratorEvent) -> None:
        """Handle domain event by converting and publishing to Kafka."""
        await self.bridge_event(event)

    async def bridge_event(self, event: OrchestratorEvent) -> bool:
        """Manually bridge a single event (for use outside EventBus).

        Returns True if the event was captured for Kafka, False otherwise. The plane counts a failed capture.
        """
        if not self._started:
            # The event is lost here: a service must stop what sends events before it stops the bridge.
            logger.error("orchestrator_kafka_bridge_not_started", event_type=event.event_type.value)
            return False
        try:
            kafka_event = to_kafka_event(event)
            if kafka_event:
                await self._plane.publish(kafka_event)
                logger.debug(
                    "orchestrator_event_bridged",
                    event_type=event.event_type.value,
                    kafka_type=kafka_event.event_type,
                )
                return True
            return False
        except Exception as e:
            # Types only: an error message can quote the event (PHI).
            logger.error(
                "orchestrator_kafka_bridge_error",
                event_type=event.event_type.value,
                error_type=type(e).__name__,
            )
            return False


_bridge: KafkaEventBridge | None = None


def get_event_bridge() -> KafkaEventBridge | None:
    """Get the singleton event bridge instance."""
    return _bridge


async def initialize_event_bridge(
    event_bus: EventBus | None = None,
    kafka_settings: KafkaSettings | None = None,
    use_mock: bool = False,
    postgres_pool: Any = None,
) -> KafkaEventBridge:
    """Initialize and start the Kafka event bridge.

    When event_bus is provided, the bridge auto-subscribes to all events
    so they are automatically forwarded to Kafka.
    """
    global _bridge
    _bridge = None  # a start that fails leaves no bridge behind
    bridge = KafkaEventBridge(
        event_bus=event_bus, kafka_settings=kafka_settings,
        use_mock=use_mock, postgres_pool=postgres_pool,
    )
    await bridge.start()
    _bridge = bridge
    return bridge


async def shutdown_event_bridge() -> None:
    """Stop the event bridge."""
    global _bridge
    if _bridge:
        await _bridge.stop()
        _bridge = None
