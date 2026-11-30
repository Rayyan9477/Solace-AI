"""MVP-357 (WS-05.7): the crisis-chain event contracts under tests/contracts/events (IF-20, IF-06).

Every file is a real ``to_dict()`` output of its ``EVENT_REGISTRY`` class whose IF-06 rules hold, and the
crisis chain names every producer that can page notification-service. Producers verify their real events
against these files with ``verify_event_producer``; notification verifies its handler with
``verify_event_consumer``. Synthetic data only.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from solace_testing.contracts import load_event_contracts, validate_event_contract

pytestmark = pytest.mark.contract  # the contract tier runs tests/contracts with -m contract (IF-20, IF-21)
CONTRACTS = Path(__file__).resolve().parent


@pytest.mark.parametrize("contract", load_event_contracts(CONTRACTS / "events"), ids=lambda c: f"{c.producer}__{c.consumer}:{c.event_type}")
def test_event_contract_example_is_valid(contract):
    assert validate_event_contract(contract) == []


def test_crisis_chain_covers_every_producer():
    by_type = defaultdict(set)
    for c in load_event_contracts(CONTRACTS / "events"):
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
