"""MVP-235: REST-ingested events are counted from their payload and need WRITE_ANALYTICS (WS-18.10)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC))
from api import IngestEventRequest, router, set_dependencies  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from solace_common.enums import CrisisLevel  # noqa: E402
from solace_events.schemas import TherapyModality  # noqa: E402
from solace_security.middleware import (  # noqa: E402
    AuthenticatedService,
    AuthenticatedUser,
    find_unguarded_service_routes,
    get_current_service,
    get_current_user,
)
from solace_security.service_auth import (  # noqa: E402
    ServiceIdentity,
    ServicePermission,
    resolve_service_permissions,
)

URL = "/api/v1/analytics/events/ingest"
CRISIS = {"event_type": "safety.crisis.detected",
          "payload": {"crisis_level": "CRITICAL", "detection_layer": 3, "event_type": "system.spoof"}}
GRANT = [ServicePermission.WRITE_ANALYTICS.value]
REFUSED = {"accepted": False, "event_id": None, "message": "Event processing failed"}
FREE_TEXT = "SENTINEL patient said this"


def _app(aggregator, reports, consumer, permissions) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    set_dependencies(aggregator, reports, consumer)
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=permissions)
    return app


def test_mvp_235_payload_fields_reach_the_counters(analytics_aggregator, report_service, analytics_consumer) -> None:
    app = _app(analytics_aggregator, report_service, analytics_consumer, GRANT)
    response = TestClient(app).post(URL, json={**CRISIS, "user_id": str(uuid4())})
    assert response.status_code == 200 and response.json()["accepted"] is True
    buckets = analytics_aggregator.store._buckets["safety.crisis_events"]
    assert [b.labels for b in buckets.values()] == [{"risk_level": "CRITICAL", "detection_layer": "3"}]


def test_mvp_235_ingest_requires_write_analytics(analytics_aggregator, report_service, analytics_consumer) -> None:
    app = _app(analytics_aggregator, report_service, analytics_consumer, [ServicePermission.READ_SAFETY.value])
    response = TestClient(app).post(URL, json={**CRISIS, "user_id": str(uuid4())})
    assert response.status_code == 403
    assert find_unguarded_service_routes(app) == []
    assert "safety.crisis_events" not in analytics_aggregator.store._buckets


@pytest.mark.parametrize("identity", list(ServiceIdentity))
def test_mvp_235_no_service_holds_the_grant_by_default(
    identity, analytics_aggregator, report_service, analytics_consumer
) -> None:
    permissions = resolve_service_permissions(identity.value)
    app = _app(analytics_aggregator, report_service, analytics_consumer, permissions)
    assert TestClient(app).post(URL, json={**CRISIS, "user_id": str(uuid4())}).status_code == 403


def test_mvp_235_caller_cannot_override_reserved_or_server_set_fields(
    analytics_aggregator, report_service, analytics_consumer
) -> None:
    seen = []

    async def capture(event) -> None:
        seen.append(event)

    analytics_consumer.processor.register_default_handler(capture)
    app = _app(analytics_aggregator, report_service, analytics_consumer, GRANT)
    user_id, spoof = uuid4(), str(uuid4())
    response = TestClient(app).post(URL, json={
        "event_type": "session.started",
        "user_id": str(user_id),
        "payload": {"event_type": "system.spoof", "user_id": spoof, "session_id": spoof,
                    "metadata": {"source_service": "spoof"}, "channel": "web"},
        "metadata": {"event_id": spoof, "timestamp": "1999-01-01T00:00:00+00:00", "correlation_id": spoof,
                     "source_service": "safety-service", "trace": "kept"},
    })

    assert response.json()["accepted"] is True
    (event,) = seen
    assert event.event_type == "session.started"
    assert event.user_id == user_id
    assert event.session_id is None and event.payload["session_id"] is None
    assert event.event_id == UUID(response.json()["event_id"])
    assert event.timestamp.year > 1999
    assert event.correlation_id != UUID(spoof)
    assert event.source_service == "orchestrator-service"
    assert event.payload["metadata"]["source_service"] == "orchestrator-service"
    assert event.payload["metadata"]["trace"] == "kept"
    assert event.payload["channel"] == "web"


@pytest.mark.parametrize(("event_type", "payload"), [
    ("diagnosis.completed", {"note": "SENTINEL-free-text"}),
    ("diagnosis.completed", {"note": {"SENTINEL-free-text": 1}}),
])
def test_mvp_235_bad_value_is_refused_and_not_logged(
    event_type, payload, analytics_aggregator, report_service, analytics_consumer, monkeypatch
) -> None:
    log = MagicMock()
    monkeypatch.setattr(sys.modules[type(analytics_consumer).__module__], "logger", log)

    async def fail(event) -> None:  # a handler error whose message carries the payload
        raise ValueError(event.payload["note"])

    analytics_consumer.processor.register_default_handler(fail)
    app = _app(analytics_aggregator, report_service, analytics_consumer, GRANT)

    response = TestClient(app, raise_server_exceptions=False).post(
        URL, json={"event_type": event_type, "user_id": str(uuid4()), "payload": payload})

    assert response.status_code == 200
    assert response.json() == {"accepted": False, "event_id": None, "message": "Event processing failed"}
    assert log.error.call_args.args == ("event_processing_failed",)
    assert set(log.error.call_args.kwargs) == {"event_type", "error_type"}
    assert log.error.call_args.kwargs["event_type"] == event_type
    assert "SENTINEL" not in str(log.mock_calls)


@pytest.mark.parametrize(("key", "value"), [
    ("user_engagement_score", "NaN"),
    ("user_engagement_score", "SENTINEL-free-text"),
    ("user_engagement_score", float("inf")),
    ("user_engagement_score", -1),
    ("duration_seconds", "5" * 1000),
    ("duration_seconds", float("nan")),
    ("duration_seconds", True),
    ("generation_time_ms", 1e30),
    ("generation_time_ms", {"a": 1}),
    ("user_engagement_score", 1.01),
    ("user_engagement_score", 10**12),
    pytest.param("user_engagement_score", "0." + "5" * 100_000, id="user_engagement_score-long"),
    ("duration_seconds", 10**12 + 1),
    ("stepped_care_level", -1),
    ("stepped_care_level", 5),
    ("stepped_care_level", 1e308),
    ("stepped_care_level", 2.5),
    ("stepped_care_level", True),
    pytest.param("stepped_care_level", "9" * 4300, id="stepped_care_level-long"),
    ("stepped_care_level", "SENTINEL-free-text"),
    ("stepped_care_level", {"SENTINEL-free-text": 1}),
    ("detection_layer", 0),
    ("detection_layer", 5),
    ("detection_layer", float("inf")),
    ("detection_layer", "SENTINEL-free-text"),
])
def test_mvp_235_unusable_number_is_refused_before_the_store(
    key, value, analytics_aggregator, report_service, analytics_consumer, capsys
) -> None:
    app = _app(analytics_aggregator, report_service, analytics_consumer, GRANT)
    event_type = {
        "user_engagement_score": "therapy.intervention.delivered",
        "stepped_care_level": "diagnosis.completed",
        "detection_layer": "safety.crisis.detected",
    }.get(key, "session.ended")
    body = json.dumps({"event_type": event_type, "user_id": str(uuid4()), "payload": {key: value}})

    response = TestClient(app, raise_server_exceptions=False).post(
        URL, content=body, headers={"content-type": "application/json"})

    assert response.status_code == 200
    assert response.json() == {"accepted": False, "event_id": None, "message": "Event processing failed"}
    assert analytics_aggregator.store._buckets == {}
    assert "SENTINEL" not in "".join(capsys.readouterr())


def test_mvp_235_usable_numbers_are_counted(analytics_aggregator, report_service, analytics_consumer) -> None:
    client = TestClient(_app(analytics_aggregator, report_service, analytics_consumer, GRANT))
    for event_type, payload in (
        ("therapy.intervention.delivered", {"user_engagement_score": "0.85"}),
        ("session.ended", {"duration_seconds": 61.5, "generation_time_ms": 40, "tokens_used": None}),
    ):
        body = {"event_type": event_type, "user_id": str(uuid4()), "payload": payload}
        assert client.post(URL, json=body).json()["accepted"] is True
    assert {"therapy.engagement_score", "session.duration_ms", "response.generation_time_ms"} <= set(
        analytics_aggregator.store._buckets)


LABELS = [  # event type, payload key, metric, a usable value
    ("session.response.generated", "model_used", "response.generation_time_ms", "us.anthropic.claude-x-20251001-v1:0"),
    ("safety.crisis.detected", "crisis_level", "safety.crisis_events", "HIGH"),
    ("safety.assessment.completed", "risk_level", "safety.assessments", "ELEVATED"),
    ("safety.escalation.triggered", "priority", "safety.escalations", "MEDIUM"),
    ("safety.escalation.triggered", "crisis_level", "safety.escalations", "CRITICAL"),
    ("therapy.intervention.delivered", "modality", "therapy.interventions", "CBT"),
    ("therapy.intervention.delivered", "technique", "therapy.interventions", "thought_record"),
    ("diagnosis.completed", "severity", "diagnosis.assessments", "MODERATE"),
]


def _label_body(event_type, key, value) -> str:
    payload = {"primary_hypothesis": {"severity": value}} if key == "severity" else {key: value}
    if key == "model_used":
        payload["generation_time_ms"] = 40
    return json.dumps({"event_type": event_type, "user_id": str(uuid4()), "payload": payload})


@pytest.mark.parametrize("value", [
    7, True, ["SENTINEL"], {"SENTINEL": 1}, "", "\ud800", "HIGH\n", FREE_TEXT, "A" * 101,
], ids=["int", "bool", "list", "dict", "empty", "surrogate", "newline", "free-text", "long"])
@pytest.mark.parametrize(("event_type", "key", "metric", "usable"), LABELS, ids=[f"{t}-{k}" for t, k, _, _ in LABELS])
def test_mvp_235_unusable_label_reaches_neither_store_nor_log(
    event_type, key, metric, usable, value, analytics_aggregator, report_service, analytics_consumer, capsys
) -> None:
    app = _app(analytics_aggregator, report_service, analytics_consumer, GRANT)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uuid4()), token_type="access", roles=["admin"], permissions=[])
    client = TestClient(app, raise_server_exceptions=False)
    headers = {"content-type": "application/json"}

    response = client.post(URL, content=_label_body(event_type, key, value), headers=headers)

    assert response.status_code == 200
    assert response.json() == REFUSED
    assert analytics_aggregator.store._buckets == {}
    assert "SENTINEL" not in "".join(capsys.readouterr())

    # One refused value does not cost the staff the metric or its report.
    assert client.post(URL, content=_label_body(event_type, key, usable), headers=headers).json()["accepted"] is True
    query = client.post("/api/v1/analytics/metrics/query", json={"metric_name": metric})
    assert query.status_code == 200
    assert [usable in m["labels"].values() for m in query.json()["metrics"]] == [True]
    assert client.get("/api/v1/analytics/reports/operational_health").status_code == 200


@pytest.mark.parametrize(("event_type", "payload"), [
    *(("safety.crisis.detected", {"crisis_level": level.value, "detection_layer": 1}) for level in CrisisLevel),
    *(("safety.escalation.triggered", {"priority": p}) for p in ("LOW", "MEDIUM", "HIGH", "CRITICAL")),
    *(("therapy.intervention.delivered", {"modality": m.value}) for m in TherapyModality),
    *(("diagnosis.completed", {"primary_hypothesis": {"severity": s}}) for s in ("MILD", "MODERATE", "SEVERE")),
    ("diagnosis.completed", {"primary_hypothesis": None, "stepped_care_level": 0}),
    ("diagnosis.completed", {"stepped_care_level": 4}),
    ("safety.assessment.completed", {"risk_level": "LOW", "detection_layer": 4}),
    ("safety.assessment.completed", {"risk_level": None, "detection_layer": None}),
    ("session.response.generated", {"model_used": None, "generation_time_ms": 40}),
    ("therapy.intervention.delivered", {"user_engagement_score": 0}),
    ("therapy.intervention.delivered", {"user_engagement_score": "1.00"}),
])
def test_mvp_235_every_schema_value_is_counted(
    event_type, payload, analytics_aggregator, report_service, analytics_consumer
) -> None:
    app = _app(analytics_aggregator, report_service, analytics_consumer, GRANT)
    body = {"event_type": event_type, "user_id": str(uuid4()), "payload": payload}
    assert TestClient(app).post(URL, json=body).json()["accepted"] is True
    assert analytics_aggregator.store._buckets


@pytest.mark.parametrize(("event_type", "payload", "absent"), [
    ("safety.escalation.triggered", {"priority": None, "crisis_level": None}, {}),
    ("safety.crisis.detected", {"crisis_level": None, "risk_level": None, "detection_layer": None}, {}),
    ("safety.crisis.detected", {"crisis_level": None, "risk_level": "HIGH"}, {"risk_level": "HIGH"}),
    ("safety.assessment.completed", {"risk_level": None, "crisis_level": None, "detection_layer": None}, {}),
    ("therapy.intervention.delivered", {"modality": None, "technique": None, "user_engagement_score": None}, {}),
    ("diagnosis.completed", {"primary_hypothesis": None, "stepped_care_level": None}, {}),
    ("diagnosis.completed", {"primary_hypothesis": {"severity": None}}, {"primary_hypothesis": {}}),
    ("session.response.generated", {"model_used": None, "generation_time_ms": 40, "tokens_used": None},
     {"generation_time_ms": 40}),
    ("session.ended", {"duration_seconds": None, "generation_time_ms": None}, {}),
    ("memory.stored", {"memory_type": None, "collection": None, "importance": None}, {}),
    ("personality.updated", {"trait_type": None, "confidence": None, "detection_method": None}, {}),
])
def test_mvp_235_null_is_counted_as_absent(
    event_type, payload, absent, analytics_aggregator, report_service, analytics_consumer
) -> None:
    client = TestClient(_app(analytics_aggregator, report_service, analytics_consumer, GRANT))
    buckets = analytics_aggregator.store._buckets
    stored = []
    for sent in (absent, payload):
        body = {"event_type": event_type, "user_id": str(uuid4()), "payload": sent}
        assert client.post(URL, json=body).json()["accepted"] is True
        stored.append({(name, tuple(sorted(b.labels.items()))) for name, by_key in buckets.items()
                       for b in by_key.values()})
        buckets.clear()

    assert stored[0] and stored[1] == stored[0]


@pytest.mark.parametrize("event_type", [
    f"session.{FREE_TEXT}", "session.started\n", "session.", "session..started", "session.\u0660",
])
def test_mvp_235_event_type_is_a_dotted_name(
    event_type, analytics_aggregator, report_service, analytics_consumer, capsys
) -> None:
    app = _app(analytics_aggregator, report_service, analytics_consumer, GRANT)
    response = TestClient(app).post(URL, json={"event_type": event_type, "user_id": str(uuid4())})

    assert response.status_code == 422
    assert analytics_aggregator.store._buckets == {}
    assert "SENTINEL" not in "".join(capsys.readouterr())
    with pytest.raises(ValidationError) as refused:
        IngestEventRequest(event_type=event_type, user_id=uuid4())
    assert "SENTINEL" not in refused.value.errors()[0]["msg"]


def test_mvp_235_without_solace_security_the_guard_still_refuses(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "solace_security.middleware", None)
    spec = importlib.util.spec_from_file_location("api_without_security", SRC / "api.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    with pytest.warns(UserWarning, match="stub auth"):
        spec.loader.exec_module(module)

    app = FastAPI()
    app.include_router(module.router)
    module.set_dependencies(None, None, MagicMock())
    response = TestClient(app, raise_server_exceptions=False).post(URL, json={**CRISIS, "user_id": str(uuid4())})

    assert response.status_code >= 400
    guard = module.require_service_permission(module.ServicePermission.WRITE_ANALYTICS.value)
    with pytest.raises((NotImplementedError, HTTPException)):
        guard().send(None)  # no event loop: asyncio.run here would unset the loop other tests use
