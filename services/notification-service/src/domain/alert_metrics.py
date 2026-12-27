"""
Solace-AI Notification Service - Alert delivery metrics (IF-09), on the default registry that ``/metrics`` renders.

The label values are a contract with the alert rules of WS-04.7. Every series the rules read exists from import: a
counter that first appears at 1 has no ``increase()``, so the first failed page would raise no alert.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ``delivered`` reached a clinician, ``fallback_delivered`` only the fallback mailbox. ``failed`` counts every failed
# recipient, also when an error stopped the send before the relay, and once a pass that had no clinician to try or a
# retry that broke off.
CRISIS_ALERT_DELIVERY_TOTAL = Counter(
    "solace_crisis_alert_delivery_total", "Crisis alert delivery attempts, by outcome and channel.", ["outcome", "channel"],
)
for _outcome in ("delivered", "failed", "fallback_delivered"):
    for _channel in ("email", "sms"):
        CRISIS_ALERT_DELIVERY_TOTAL.labels(outcome=_outcome, channel=_channel)

CRISIS_ALERT_LATENCY_SECONDS = Histogram(
    "solace_crisis_alert_latency_seconds", "Seconds from the detection to the first delivery to a clinician.",
    buckets=(1, 5, 15, 30, 60, 120, 300, 900),
)
CRISIS_ALERTS_UNACKNOWLEDGED = Gauge(
    "solace_crisis_alerts_unacknowledged", "Open crisis episodes that no clinician acknowledged yet.",
)
MONITORING_ALERT_DELIVERY_TOTAL = Counter(
    "solace_monitoring_alert_delivery_total", "Risk monitoring summaries, by outcome.", ["outcome"],
)
for _outcome in ("delivered", "failed"):
    MONITORING_ALERT_DELIVERY_TOTAL.labels(outcome=_outcome)
