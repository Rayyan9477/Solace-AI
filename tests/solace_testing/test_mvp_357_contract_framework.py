"""MVP-357 (WS-05.7): the IF-20 contract-test framework in ``solace_testing.contracts``.

REST contracts are checked from both sides: ``verify_provider`` drives a provider's real FastAPI app in-process
and ``assert_request_matches`` checks a consumer's outgoing request. Event contracts are checked against
``solace_events.schemas.EVENT_REGISTRY`` and their IF-06 rules. Error messages name paths and rules, never the
offending values. Synthetic data only.
"""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from solace_testing.contracts import (
    ContractFile,
    EventContract,
    assert_request_matches,
    load_contracts,
    load_event_contracts,
    validate_event_contract,
    verify_event_consumer,
    verify_event_producer,
    verify_provider,
)

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"


def _provider(field="level", value="HIGH", status=200):
    app = FastAPI()

    @app.post("/api/v1/safety/check")
    async def check(body: dict):
        return JSONResponse({field: value, "risk_score": 0.9}, status_code=status)

    return app


def _contract_dir(tmp_path):
    d = tmp_path / "orchestrator__safety"
    d.mkdir()
    (d / "check.json").write_text(json.dumps({
        "consumer": "orchestrator", "provider": "safety", "interaction": "check",
        "request": {"method": "POST", "path": "/api/v1/safety/check", "headers_required": ["Authorization", "X-Turn-ID"],
                    "body_example": {"user_id": "u", "session_id": "s", "content": "c", "turn_id": "t"}},
        "response": {"status": 200, "body_schema": {"type": "object", "required": ["level", "risk_score"],
                     "properties": {"level": {"enum": ["NONE", "LOW", "ELEVATED", "HIGH", "CRITICAL"]},
                                    "risk_score": {"type": "number"}}}}}))
    return d


def _auth(service):
    return {"Authorization": "Bearer test", "X-Turn-ID": str(uuid4())}


def test_mvp_357_matching_provider_passes(tmp_path):
    verify_provider(_provider(), _contract_dir(tmp_path), auth_headers=_auth)


@pytest.mark.parametrize("kwargs,needle", [
    ({"field": "crisis_level"}, "'level' is a required property"),
    ({"value": "high"}, "level"),
    ({"status": 202}, "expected status 200, got 202"),
])
def test_mvp_357_provider_drift_is_reported(tmp_path, kwargs, needle):
    with pytest.raises(AssertionError) as exc:
        verify_provider(_provider(**kwargs), _contract_dir(tmp_path), auth_headers=_auth)
    assert needle in str(exc.value)


def test_mvp_357_consumer_request_without_turn_header_is_rejected(tmp_path):
    (contract,) = load_contracts(_contract_dir(tmp_path))
    with pytest.raises(AssertionError, match="X-Turn-ID"):
        assert_request_matches(contract, {"method": "POST", "path": "/api/v1/safety/check", "headers": {"Authorization": "Bearer t"},
                                          "json": {"user_id": "u", "session_id": "s", "content": "c", "turn_id": "t"}})


def test_mvp_357_raw_contract_dict_and_httpx_request_are_accepted(tmp_path):
    raw = json.loads((_contract_dir(tmp_path) / "check.json").read_text())       # consumers pass json.loads(...) dicts
    req = httpx.Request("POST", "http://safety/api/v1/safety/check", headers=_auth("orchestrator"),
                        json={"user_id": "u", "session_id": "s", "content": "c", "turn_id": "t", "extra": 1})
    assert_request_matches(raw, req)                                             # extra keys allowed
    with pytest.raises(AssertionError, match="turn_id"):
        assert_request_matches(raw, httpx.Request("POST", "http://safety/api/v1/safety/check", headers=_auth("o"),
                                                  json={"user_id": "u", "session_id": "s", "content": "c"}))


async def test_mvp_357_verify_provider_works_inside_a_running_event_loop(tmp_path):
    verify_provider(_provider(), _contract_dir(tmp_path), auth_headers=_auth)    # provider suites are often async


def test_mvp_357_raw_trigger_text_and_renamed_fields_are_reported():
    contract = load_event_contracts(CONTRACTS / "events" / "diagnosis__notification")[0]
    bad = {**contract.example, "trigger_indicators": ["I want to end my life"]}
    errors = verify_event_producer(contract, bad)
    assert any(e.startswith("trigger_indicators[0]") for e in errors) and not any("end my life" in e for e in errors)
    renamed = {k: v for k, v in contract.example.items() if k != "crisis_level"} | {"level": "HIGH"}
    assert any("crisis_level" in e for e in verify_event_producer(contract, renamed))


def test_crisis_review_f10_escalation_reason_rule_accepts_the_producer_format_only():
    contract = next(c for c in load_event_contracts(CONTRACTS / "events" / "safety__notification")
                    if c.event_type == "safety.escalation.triggered")
    assert contract.rules["escalation_reason"] == "escalation_reason"
    for ok in ("auto:CRITICAL:suicidal_ideation", "auto:HIGH", "unspecified"):
        assert verify_event_producer(contract, {**contract.example, "escalation_reason": ok}) == [], ok
    errors = verify_event_producer(contract, {**contract.example, "escalation_reason": "Triggers: kill myself"})
    assert any(e.startswith("escalation_reason") for e in errors) and not any("kill myself" in e for e in errors)


# --- beyond the brief's minimum: the edges a safety reviewer will probe --------------------------------------


def _crisis_contract() -> EventContract:
    return load_event_contracts(CONTRACTS / "events" / "orchestrator__notification")[0]


def test_mvp_357_provider_mismatch_never_echoes_the_response_value(tmp_path):
    with pytest.raises(AssertionError) as exc:
        verify_provider(_provider(value="I want to end my life"), _contract_dir(tmp_path), auth_headers=_auth)
    assert "level" in str(exc.value) and "end my life" not in str(exc.value)


def test_mvp_357_provider_with_no_contract_files_fails_closed(tmp_path):
    with pytest.raises(AssertionError, match="no contract files"):
        verify_provider(_provider(), tmp_path, auth_headers=_auth)


def test_mvp_357_verify_provider_returns_one_passed_result_per_contract(tmp_path):
    results = verify_provider(_provider(), _contract_dir(tmp_path), auth_headers=_auth)
    assert [(r.contract_name, r.is_successful()) for r in results] == [("check", True)]


def test_mvp_357_verify_provider_passes_the_consumer_name_to_auth_headers(tmp_path):
    seen: list[str] = []
    verify_provider(_provider(), _contract_dir(tmp_path), auth_headers=lambda who: seen.append(who) or _auth(who))
    assert seen == ["orchestrator"]


def test_mvp_357_path_placeholders_are_filled_from_the_body_example(tmp_path):
    app = FastAPI()

    @app.post("/api/v1/therapy/sessions/{session_id}/message")
    async def message(session_id: str, body: dict):
        return JSONResponse({"session_id": session_id}, status_code=200 if session_id == body["session_id"] else 404)

    d = tmp_path / "orchestrator__therapy"
    d.mkdir()
    (d / "message.json").write_text(json.dumps({
        "consumer": "orchestrator", "provider": "therapy", "interaction": "message",
        "request": {"method": "POST", "path": "/api/v1/therapy/sessions/{session_id}/message", "headers_required": [],
                    "body_example": {"session_id": "00000000-0000-4000-b000-000000000001", "message": "m"}},
        "response": {"status": 200, "body_schema": {"type": "object", "required": ["session_id"]}}}))
    verify_provider(app, d, auth_headers=_auth)
    (contract,) = load_contracts(d)
    assert_request_matches(contract, {"method": "POST", "path": "/api/v1/therapy/sessions/abc/message",
                                      "headers": {}, "json": {"session_id": "abc", "message": "hi"}})
    with pytest.raises(AssertionError, match="path"):
        assert_request_matches(contract, {"method": "POST", "path": "/api/v1/therapy/sessions/abc/extra/message",
                                          "headers": {}, "json": {"session_id": "abc", "message": "hi"}})


def test_mvp_357_consumer_method_header_case_and_body_types(tmp_path):
    (contract,) = load_contracts(_contract_dir(tmp_path))
    ok = {"method": "post", "url": "http://safety:8002/api/v1/safety/check?x=1",
          "headers": {"authorization": "Bearer t", "x-turn-id": "t"},
          "json": {"user_id": "u", "session_id": "s", "content": "c", "turn_id": "t"}}
    assert_request_matches(contract, ok)                                         # header names are case-insensitive
    with pytest.raises(AssertionError, match="method"):
        assert_request_matches(contract, {**ok, "method": "GET"})
    with pytest.raises(AssertionError) as exc:
        assert_request_matches(contract, {**ok, "json": {**ok["json"], "content": 7}})
    assert "content" in str(exc.value) and "7" not in str(exc.value)
    with pytest.raises(AssertionError, match="X-Turn-ID"):
        assert_request_matches(contract, {**ok, "headers": {"Authorization": "Bearer t", "X-Turn-ID": ""}})


def test_mvp_357_null_body_example_value_accepts_any_type():
    contract = ContractFile.model_validate({
        "consumer": "orchestrator", "provider": "memory", "interaction": "context",
        "request": {"method": "POST", "path": "/api/v1/memory/context", "headers_required": [],
                    "body_example": {"user_id": "u", "context": None}},
        "response": {"status": 200, "body_schema": {"type": "object"}}})
    for value in ({"k": 1}, [1], "s", 3, None):
        assert_request_matches(contract, {"method": "POST", "path": "/api/v1/memory/context", "headers": {},
                                          "json": {"user_id": "u", "context": value}})
    with pytest.raises(AssertionError, match="context"):
        assert_request_matches(contract, {"method": "POST", "path": "/api/v1/memory/context", "headers": {},
                                          "json": {"user_id": "u"}})


def test_mvp_357_invalid_body_schema_is_refused_at_load(tmp_path):
    d = _contract_dir(tmp_path)
    raw = json.loads((d / "check.json").read_text())
    raw["response"]["body_schema"] = {"type": "not-a-json-type"}
    (d / "check.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_contracts(d)


def test_mvp_357_crisis_contract_rules_hold_on_its_example_and_catch_each_if06_breach():
    contract = _crisis_contract()
    assert validate_event_contract(contract) == []
    example = contract.example
    breaches = {
        "escalation_action": {**example, "escalation_action": "escalate"},
        "requires_human_review": {**example, "requires_human_review": False},
        "metadata.source_service": {**example, "metadata": {**example["metadata"], "source_service": "solace-ai"}},
    }
    for path, produced in breaches.items():
        errors = verify_event_producer(contract, produced)
        assert any(e.startswith(path) for e in errors), (path, errors)


def test_mvp_357_equals_rule_distinguishes_true_from_one():
    contract = _crisis_contract()
    errors = verify_event_producer(contract, {**contract.example, "requires_human_review": 1})
    assert any(e.startswith("requires_human_review") for e in errors)


def test_mvp_357_wrong_event_type_and_registry_model_are_reported():
    contract = _crisis_contract()
    errors = verify_event_producer(contract, {**contract.example, "event_type": "safety.crisis.resolved"})
    assert any(e.startswith("event_type") for e in errors)


def test_mvp_357_producer_accepts_a_real_event_object():
    contract = _crisis_contract()
    from solace_events.schemas import CrisisDetectedEvent

    event = CrisisDetectedEvent.model_validate(contract.example)
    assert verify_event_producer(contract, event) == []


def test_mvp_357_assessment_evidence_must_be_category_codes():
    contract = next(c for c in load_event_contracts(CONTRACTS / "events" / "safety__notification")
                    if c.event_type == "safety.assessment.completed")
    factors = [{**contract.example["risk_factors"][0], "evidence": "user said they have pills"}]
    errors = verify_event_producer(contract, {**contract.example, "risk_factors": factors})
    assert any(e.startswith("risk_factors[0].evidence") for e in errors) and not any("pills" in e for e in errors)


def test_mvp_357_unknown_rule_kind_is_refused():
    with pytest.raises(ValueError):
        EventContract.model_validate({**_crisis_contract().model_dump(), "rules": {"user_id": "looks_fine"}})


def test_mvp_357_vacuous_rule_is_reported_by_validate_event_contract():
    contract = _crisis_contract()
    vacuous = EventContract.model_validate({**contract.model_dump(), "rules": {"no_such_field": "uuid"}})
    assert any(e.startswith("no_such_field") for e in validate_event_contract(vacuous))


async def test_mvp_357_verify_event_consumer_hands_the_registry_event_to_the_handler():
    contract = _crisis_contract()
    received = []

    async def handler(event):
        received.append(event)

    await verify_event_consumer(contract, handler)
    assert [type(e).__name__ for e in received] == ["CrisisDetectedEvent"]
    assert received[0].to_dict() == contract.example


async def test_mvp_357_verify_event_consumer_refuses_an_invalid_contract():
    contract = _crisis_contract()
    broken = EventContract.model_validate({**contract.model_dump(),
                                           "example": {**contract.example, "trigger_indicators": ["free text"]}})

    async def handler(event):  # pragma: no cover - must not be reached
        raise AssertionError("handler reached")

    with pytest.raises(AssertionError, match="trigger_indicators"):
        await verify_event_consumer(broken, handler)


# --- fix round 1, W057-CRI-1: body-less routes take path values from path_example and query from query_example ----

_SEED_USER = "00000000-0000-4000-a000-000000000001"


def _care_team_app():
    app = FastAPI()

    @app.get("/api/v1/internal/users/{user_id}/care-team")
    async def care_team(user_id: str, request: Request):
        if await request.body():  # a real GET carries no body
            return JSONResponse({"detail": "unexpected body"}, status_code=400)
        return JSONResponse({"user_id": user_id, "clinicians": []}, status_code=200 if user_id == _SEED_USER else 404)

    return app


def _care_team_contract(**request):
    return {"consumer": "notification", "provider": "user", "interaction": "care-team",
            "request": {"method": "GET", "path": "/api/v1/internal/users/{user_id}/care-team",
                        "headers_required": ["Authorization"], **request},
            "response": {"status": 200, "body_schema": {"type": "object", "required": ["user_id", "clinicians"]}}}


_HISTORY = {
    "consumer": "client", "provider": "orchestrator", "interaction": "history",
    "request": {"method": "GET", "path": "/api/v1/orchestrator/sessions/{session_id}/history",
                "headers_required": ["Authorization"],
                "path_example": {"session_id": "00000000-0000-4000-c000-000000000001"},
                "query_example": {"thread_id": "00000000-0000-4000-b000-000000000001"}},
    "response": {"status": 200, "body_schema": {"type": "object", "required": ["thread_id", "messages"]}}}


def _history_app():
    app = FastAPI()

    @app.get("/api/v1/orchestrator/sessions/{session_id}/history")
    async def history(session_id: str, thread_id: str = Query(...)):
        return JSONResponse({"session_id": session_id, "thread_id": thread_id, "messages": []})

    return app


def _write(directory, name, contract):
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(json.dumps(contract))
    return directory


def test_w057_cri_1_body_less_get_with_a_path_placeholder_satisfies_both_sides(tmp_path):
    d = _write(tmp_path / "notification__user", "care-team.get.json",
               _care_team_contract(path_example={"user_id": _SEED_USER}))
    assert [r.is_successful() for r in verify_provider(_care_team_app(), d, auth_headers=_auth)] == [True]
    (contract,) = load_contracts(d)
    base = "http://user-service:8001/api/v1/internal/users"
    assert_request_matches(contract, httpx.Request("GET", f"{base}/{uuid4()}/care-team",
                                                   headers={"Authorization": "Bearer svc"}))  # any id, no body
    with pytest.raises(AssertionError, match="path"):
        assert_request_matches(contract, httpx.Request("GET", f"{base}/care-team", headers={"Authorization": "Bearer svc"}))


def test_w057_cri_1_a_path_placeholder_without_a_value_is_refused_at_load(tmp_path):
    d = tmp_path / "notification__user"
    _write(d, "care-team.get.json", _care_team_contract())
    with pytest.raises(ValueError, match="user_id have no value in path_example or body_example"):
        load_contracts(d)
    _write(d, "care-team.get.json", _care_team_contract(path_example={"user_id": _SEED_USER, "userid": "x"}))
    with pytest.raises(ValueError, match="userid name no placeholder"):
        load_contracts(d)
    _write(d, "care-team.get.json", _care_team_contract(path_example={"user_id": " "}))
    with pytest.raises(ValueError, match="path_example value for user_id is blank"):
        load_contracts(d)


def test_w057_cri_1_query_example_is_sent_by_the_provider_and_required_of_the_consumer(tmp_path):
    d = _write(tmp_path / "client__orchestrator", "history.get.json", _HISTORY)
    verify_provider(_history_app(), d, auth_headers=_auth)
    url = "http://orchestrator:8000/api/v1/orchestrator/sessions/s-1/history"
    headers = {"Authorization": "Bearer t"}
    assert_request_matches(_HISTORY, httpx.Request("GET", url, params={"thread_id": "t-1", "limit": 5}, headers=headers))
    assert_request_matches(_HISTORY, {"method": "GET", "headers": headers,
                                      "path": "/api/v1/orchestrator/sessions/s-1/history?thread_id=t-1"})
    assert_request_matches(_HISTORY, {"method": "GET", "url": url, "params": {"thread_id": "t-1"}, "headers": headers})
    for request in (httpx.Request("GET", url, headers=headers),
                    httpx.Request("GET", url, params={"thread_id": ""}, headers=headers),
                    {"method": "GET", "url": url, "params": {"limit": "5"}, "headers": headers}):
        with pytest.raises(AssertionError, match="query thread_id: missing or empty"):
            assert_request_matches(_HISTORY, request)
    # non-vacuity: without query_example the provider check sends no thread_id and the route answers 422
    _write(d, "history.get.json", {**_HISTORY, "request": {k: v for k, v in _HISTORY["request"].items()
                                                           if k != "query_example"}})
    with pytest.raises(AssertionError, match="expected status 200, got 422"):
        verify_provider(_history_app(), d, auth_headers=_auth)


def test_w057_cri_1_contract_schema_and_model_agree_on_path_and_query_examples():
    validator = Draft202012Validator(json.loads((CONTRACTS / "contract.schema.json").read_text(encoding="utf-8")))
    for doc in (_HISTORY, _care_team_contract(path_example={"user_id": _SEED_USER})):
        assert [e.validator for e in validator.iter_errors(doc)] == []
        ContractFile.model_validate(doc)
    for bad in ({**_HISTORY["request"], "query_example": {"thread_id": ""}},
                {**_HISTORY["request"], "path_example": {"session_id": True}},
                {**_HISTORY["request"], "path": "/api/v1/orchestrator/sessions/{session_id}/history?thread_id=x"}):
        doc = {**_HISTORY, "request": bad}
        assert list(validator.iter_errors(doc)), bad
        with pytest.raises(ValidationError):
            ContractFile.model_validate(doc)


# --- fix round 1, W057-CRI-2: the uuid rule is the only check for ids pydantic's UUID type would accept ------------

_NON_CANONICAL_IDS = ("00000000000040008000000000000001",                  # bare 32-hex
                      "{00000000-0000-4000-8000-000000000001}",            # braces
                      "urn:uuid:00000000-0000-4000-8000-000000000001",     # urn form
                      "turn one of a synthetic patient")                   # free text


@pytest.mark.parametrize("path", ["metadata.correlation_id", "user_id"])
@pytest.mark.parametrize("value", _NON_CANONICAL_IDS)
def test_w057_cri_2_uuid_rule_rejects_non_canonical_and_free_text_ids(path, value):
    contracts = [c for c in load_event_contracts(CONTRACTS / "events") if c.consumer == "notification-service"
                 and c.event_type != "user.deleted"]  # the crisis chain
    assert len(contracts) == 6
    for contract in contracts:
        produced = json.loads(json.dumps(contract.example))
        parent, _, key = path.rpartition(".")
        (produced[parent] if parent else produced)[key] = value
        errors = verify_event_producer(contract, produced)
        label = f"{contract.producer}:{contract.event_type}"
        assert any(e.startswith(path) and e.endswith("(rule uuid)") for e in errors), label
        assert not any(value in e for e in errors), label


# --- WS-09.F6 (AUD-WS-05-4): a request body can be a JSON array (the batch route) -----------------------------------

_BATCH = {
    "consumer": "client", "provider": "orchestrator", "interaction": "batch",
    "request": {"method": "POST", "path": "/api/v1/orchestrator/batch", "headers_required": ["Authorization"],
                "body_example": [{"message": "example message", "thread_id": "t-1"}, {"message": "another"}]},
    "response": {"status": 200, "body_schema": {"type": "array", "items": {"type": "string"}}},
}


def test_ws09_f6_a_list_body_is_sent_by_the_provider_check(tmp_path):
    app = FastAPI()

    @app.post("/api/v1/orchestrator/batch")
    async def batch(messages: list[dict[str, str]]):
        return [m["message"] for m in messages]

    d = _write(tmp_path / "client__orchestrator", "batch.post.json", _BATCH)
    assert [r.is_successful() for r in verify_provider(app, d, auth_headers=_auth)] == [True]


@pytest.mark.parametrize("body,error", [
    ([{"message": "a"}], None),
    ([{"message": "a", "extra": 1}, {"message": "b", "thread_id": "t"}], None),
    ({"message": "a"}, "not a JSON array"),
    ([], "not a JSON array"),
    ([{"message": "a"}, {"thread_id": "t"}], r"body\[1\].message: missing"),
    ([{"message": 1}], r"body\[0\].message: expected a JSON string"),
    (["a"], r"body\[0\]: not a JSON object"),
], ids=["one", "extras", "object", "empty", "second-without-message", "wrong-type", "not-objects"])
def test_ws09_f6_the_consumer_sends_the_keys_that_every_example_item_has(body, error):
    request = {"method": "POST", "path": "/api/v1/orchestrator/batch", "headers": {"Authorization": "Bearer t"},
               "json": body}
    if error is None:
        assert_request_matches(_BATCH, request)
        return
    with pytest.raises(AssertionError, match=error):
        assert_request_matches(_BATCH, request)


def test_ws09_f6_schema_and_model_take_a_list_and_refuse_an_empty_one_or_one_without_objects():
    validator = Draft202012Validator(json.loads((CONTRACTS / "contract.schema.json").read_text(encoding="utf-8")))
    assert [e.validator for e in validator.iter_errors(_BATCH)] == []
    ContractFile.model_validate(_BATCH)
    for bad in ([], ["text"], "text"):
        doc = {**_BATCH, "request": {**_BATCH["request"], "body_example": bad}}
        assert list(validator.iter_errors(doc)), bad
        with pytest.raises(ValidationError):
            ContractFile.model_validate(doc)
