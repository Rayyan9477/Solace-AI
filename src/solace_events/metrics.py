"""Prometheus metrics of the event plane (IF-05, MVP-353), on the default ``prometheus_client.REGISTRY``.

The names and labels are fixed: ``infrastructure/prometheus/rules/solace.yml`` alerts on them. Label values are service
names, consumer group ids, topics and registered event types only, never anything a message or a user supplies.

Several planes export the lag of the same group and topic, so rules aggregate ``solace_consumer_lag`` with ``max``.
"""
from __future__ import annotations

from typing import Any

from prometheus_client import REGISTRY, Counter, Gauge


def _metric(cls: type, name: str, documentation: str, labelnames: tuple[str, ...]) -> Any:
    """Create a metric on ``REGISTRY``, or return the one an earlier import of this module registered.

    The twin of the helper in ``solace_infrastructure.runtime.metrics``, which this package must not import: the runtime
    imports ``solace_events``.
    """
    try:
        return cls(name, documentation, labelnames)
    except ValueError:
        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if isinstance(existing, cls) and tuple(getattr(existing, "_labelnames", ())) == labelnames:
            return existing
        raise


OUTBOX_PENDING = _metric(
    Gauge, "solace_outbox_pending", "Events in the service's outbox that Kafka has not received yet.", ("service",))
OUTBOX_OLDEST_PENDING_SECONDS = _metric(
    Gauge, "solace_outbox_oldest_pending_seconds",
    "Age in seconds of the oldest event in the service's outbox that Kafka has not received yet; 0 without one.",
    ("service",))
CONSUMER_LAG = _metric(
    Gauge, "solace_consumer_lag", "Messages of the topic that the consumer group has not committed yet.",
    ("group", "topic"))
DLQ_UNRESOLVED = _metric(
    Gauge, "solace_dlq_unresolved",
    "Unresolved dead letters of the consumer group, or of a service's outbox as 'outbox:<service>'.", ("group",))
EVENT_PUBLISH_FAILURES = _metric(
    Counter, "solace_event_publish_failures_total", "Events the service failed to publish: they were not captured.",
    ("service",))
EVENT_PAYLOAD_REDACTIONS = _metric(
    Counter, "solace_event_payload_redactions_total",
    "Events the service published with text in them, which was taken out: a defect of the producer.",
    ("service", "event_type"))
CONSUMER_HANDLER_FAILURES = _metric(
    Counter, "solace_consumer_handler_failures_total", "Failed attempts to handle an event, by group and event type.",
    ("group", "event_type"))

__all__ = [
    "CONSUMER_HANDLER_FAILURES",
    "CONSUMER_LAG",
    "DLQ_UNRESOLVED",
    "EVENT_PAYLOAD_REDACTIONS",
    "EVENT_PUBLISH_FAILURES",
    "OUTBOX_OLDEST_PENDING_SECONDS",
    "OUTBOX_PENDING",
]
