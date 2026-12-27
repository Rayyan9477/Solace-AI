"""MVP-357 (WS-05.7, WS-05.14): the crisis-chain and erasure-chain event contracts under tests/contracts/events.

Every file is a real ``to_dict()`` output of its ``EVENT_REGISTRY`` class whose IF-06 rules hold, and the
crisis chain names every producer that can page notification-service. Producers verify their real events
against these files with ``verify_event_producer``; notification verifies its handler with
``verify_event_consumer``. The erasure chain (IF-16, D-24) pins ``user.deleted`` into every service that
holds a user's data (analytics: its dead letters, WS-18.F2) and each
service's ``user.erasure.completed`` back into user-service. Synthetic data only.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from solace_testing.contracts import load_event_contracts, validate_event_contract

pytestmark = pytest.mark.contract  # the contract tier runs tests/contracts with -m contract (IF-20, IF-21)
CONTRACTS = Path(__file__).resolve().parent
CRISIS_EVENTS = {"safety.crisis.detected", "safety.escalation.triggered", "safety.assessment.completed"}
PHI_SERVICES = {"orchestrator-service", "safety-service", "therapy-service", "diagnosis-service", "memory-service",
                "personality-service", "notification-service", "analytics-service"}
# The stores each service reports (D-24). Every one also erases its own event rows.
ERASURE_STORES = {
    "orchestrator-service": {"orchestrator_checkpoints", "orchestrator_threads"},
    "safety-service": {"escalations", "safety_assessments", "safety_plans", "safety_in_memory_state", "safety_events",
                       "contraindication_checks", "safety_user_risk_state"},
    "therapy-service": {"treatment_plans", "therapy_sessions", "outcome_measures", "therapy_redis"},
    "diagnosis-service": {"diagnosis_postgres", "diagnosis_redis_session"},
    "memory-service": {"memory_postgres", "memory_redis"},
    "personality-service": {"personality_postgres"},
    "notification-service": {"notification_delivery_records", "notification_risk_windows",
                             "crisis_episodes_pseudonymized"},
    "analytics-service": set(),
}


@pytest.mark.parametrize("contract", load_event_contracts(CONTRACTS / "events"), ids=lambda c: f"{c.producer}__{c.consumer}:{c.event_type}")
def test_event_contract_example_is_valid(contract):
    assert validate_event_contract(contract) == []


def test_crisis_chain_covers_every_producer():
    by_type = defaultdict(set)
    for c in load_event_contracts(CONTRACTS / "events"):
        if c.event_type not in CRISIS_EVENTS:
            continue
        assert c.consumer == "notification-service"
        by_type[c.event_type].add(c.producer)
    assert by_type["safety.crisis.detected"] == {"orchestrator-service", "safety-service", "therapy-service", "diagnosis-service"}
    assert by_type["safety.escalation.triggered"] == by_type["safety.assessment.completed"] == {"safety-service"}


def test_every_contract_file_matches_contract_schema():
    schema = json.loads((CONTRACTS / "contract.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    files = sorted(p for p in CONTRACTS.rglob("*.json") if p.name != "contract.schema.json")
    assert files, "no contract files under tests/contracts"
    bad = {str(p.relative_to(CONTRACTS)): [f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.validator}"
                                           for e in validator.iter_errors(json.loads(p.read_text(encoding="utf-8")))]
           for p in files}
    assert {k: v for k, v in bad.items() if v} == {}


def test_crisis_detected_contracts_carry_the_if06_rules():
    for c in load_event_contracts(CONTRACTS / "events"):
        assert c.rules["metadata.source_service"] == f"equals:{json.dumps(c.producer)}"
        assert c.rules["metadata.correlation_id"] == c.rules["user_id"] == "uuid"
        if c.event_type == "safety.crisis.detected":
            assert c.rules["trigger_indicators"] == "categories"
            assert c.rules["escalation_action"] == 'equals:"page_on_call"'
            assert c.rules["requires_human_review"] == "equals:true"
    assessment = [c for c in load_event_contracts(CONTRACTS / "events")
                  if c.event_type == "safety.assessment.completed"]
    assert [c.rules["risk_factors[*].evidence"] for c in assessment] == ["categories"]


def _erasure_chain():
    contracts = load_event_contracts(CONTRACTS / "events")
    return ([c for c in contracts if c.event_type == "user.deleted"],
            [c for c in contracts if c.event_type == "user.erasure.completed"])


def test_erasure_chain_covers_every_phi_service():
    deleted, completed = _erasure_chain()
    assert {c.consumer for c in deleted} == PHI_SERVICES
    assert {c.producer for c in completed} == PHI_SERVICES
    assert {c.producer for c in deleted} == {c.consumer for c in completed} == {"user-service"}


def test_the_guide_names_every_service_of_the_erasure_chain():
    """Who adds a participant follows the README: a service that it leaves out is taken for one that does not belong."""
    guide = (CONTRACTS / "README.md").read_text(encoding="utf-8")
    section = guide.split("## The erasure chain", 1)[1].split("\n## ", 1)[0]
    assert set(re.findall(r"`([a-z]+-service)`", section)) == PHI_SERVICES


def test_erasure_chain_contracts_carry_their_rules():
    deleted, completed = _erasure_chain()
    assert deleted and completed
    common = {"user_id": "uuid", "metadata.correlation_id": "uuid"}
    for c in deleted:
        assert c.rules == {**common, "metadata.source_service": 'equals:"user-service"'}
    for c in completed:
        name = f"equals:{json.dumps(c.producer)}"
        assert c.rules == {**common, "metadata.source_service": name, "service_name": name,
                           "erasure_request_id": "uuid"}


def test_erasure_chain_examples_are_one_request():
    """One ``user.deleted`` reaches all eight; each answer names that request and that event (IF-16).

    A contract rule cannot compare two fields, so the equalities are held here.
    """
    deleted, completed = _erasure_chain()
    assert deleted and completed
    event = deleted[0].example
    assert all(c.example == event for c in deleted)
    assert event["reason"] == "user_request"
    request_id = event["metadata"]["correlation_id"]
    for c in completed:
        metadata = c.example["metadata"]
        assert c.example["erasure_request_id"] == metadata["correlation_id"] == request_id
        assert metadata["causation_id"] == event["metadata"]["event_id"]
        assert c.example["user_id"] == event["user_id"]
    assert len({c.example["metadata"]["event_id"] for c in completed}) == len(completed)


def test_erasure_completion_examples_name_the_real_stores():
    _, completed = _erasure_chain()
    assert {c.producer: set(c.example["stores"]) for c in completed} == {
        service: stores | {"event_tables"} for service, stores in ERASURE_STORES.items()}


def test_erasure_completion_store_counts_must_be_numbers():
    """No rule kind says "an object of integers": the event class does, and every example is held to the class."""
    _, completed = _erasure_chain()
    assert completed
    for c in completed:
        for bad in ({"event_tables": "none"}, {"event_tables": "1"}, ["event_tables"], None):
            broken = c.model_copy(update={"example": {**c.example, "stores": bad}})
            assert validate_event_contract(broken) != [], (c.producer, bad)
