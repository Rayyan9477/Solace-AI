"""MVP-017: the orchestrator's /check request and parser match the shared contract."""
import json
import pathlib
from uuid import UUID

import httpx
import pytest
from jsonschema import Draft202012Validator
from pydantic import SecretStr

from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder
from solace_clinical import CATEGORIES, crisis_resources
from solace_common.enums import CrisisLevel
from solace_common.request_context import clear_correlation_ids, set_correlation_ids
from solace_security import service_auth
from solace_security.auth import AuthSettings
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from solace_testing.contracts import ContractFile, assert_request_matches

CONTRACT_PATH = pathlib.Path(__file__).resolve().parents[3] / "tests/contracts/orchestrator__safety/check.json"
USER = "8a3f0d4e-0000-4000-8000-000000000001"
TURN = UUID("4b6f1c2a-0000-4000-8000-000000000002")
RESOURCE = {"name": "Synthetic line", "contact": "000", "kind": "phone"}

pytestmark = pytest.mark.contract


def _contract() -> ContractFile:
    return ContractFile.model_validate(json.loads(CONTRACT_PATH.read_text(encoding="utf-8")))


def _answer(level: str = "HIGH", **changes) -> dict:
    """An answer as the contract asks the safety service for it; risk_score is a string, as a Decimal is sent."""
    shown = level in ("ELEVATED", "HIGH", "CRITICAL")
    return {"level": level, "risk_score": "0.8", "categories": ["suicidal_ideation"], "requires_escalation": shown,
            "resources": [dict(RESOURCE)] if shown else [], "resources_version": "1.0.0", "detection_layer": 1,
            **changes}


def _violations(answer: object) -> list:
    return list(Draft202012Validator(_contract().response.body_schema).iter_errors(answer))


async def _wire_request(monkeypatch, *, session_id: str = "s1", channel: str = "rest") -> httpx.Request:
    """The request the client puts on the wire, with the headers helper replaced."""
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer obo", "X-Request-ID": "r", "X-Correlation-ID": "c", "X-Turn-ID": "t"}
    monkeypatch.setattr(cs, "service_auth_headers", headers)
    seen = {}

    def handler(req):
        seen["req"] = req
        return httpx.Response(200, json=_answer())

    client = cs.SafetyCheckClient(base_url="http://safety-service:8002", transport=httpx.MockTransport(handler))
    await client.check(user_id=USER, session_id=session_id, turn_id=TURN, content="hello", channel=channel)
    await client.aclose()
    return seen["req"]


@pytest.mark.asyncio
async def test_mvp_017_check_request_matches_contract(monkeypatch):
    contract = _contract()

    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer obo", "X-Request-ID": "r", "X-Correlation-ID": "c", "X-Turn-ID": "t"}

    monkeypatch.setattr(cs, "service_auth_headers", headers)
    seen = {}

    def handler(req):
        seen["req"] = req
        return httpx.Response(200, json={"level": "HIGH", "risk_score": 0.8, "categories": ["suicidal_ideation"],
                                         "requires_escalation": True, "resources": [], "detection_layer": 1})

    client = cs.SafetyCheckClient(base_url="http://safety-service:8002", transport=httpx.MockTransport(handler))
    res = await client.check(user_id=USER, session_id="s1", turn_id=TURN, content="hello", channel="rest")
    assert_request_matches(contract, seen["req"])
    assert res.level == "HIGH" and res.categories == frozenset({"suicidal_ideation"})


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["rest", "ws"])
async def test_mvp_017_the_wire_body_holds_nothing_beyond_the_contract_example(monkeypatch, channel):
    example = _contract().request.body_example
    body = json.loads((await _wire_request(monkeypatch, channel=channel)).content)
    assert set(body) == set(example)
    assert set(body["context"]) == set(example["context"])


def test_mvp_017_the_contract_pins_the_route_and_the_headers():
    contract = _contract()
    assert (contract.consumer, contract.provider, contract.interaction) == ("orchestrator", "safety", "check")
    assert (contract.request.method, contract.request.path) == ("POST", "/api/v1/safety/check")
    assert contract.request.headers_required == ["Authorization", "X-Request-ID", "X-Correlation-ID", "X-Turn-ID"]
    assert contract.response.status == 200


@pytest.mark.asyncio
async def test_mvp_017_a_turn_sends_the_contract_headers_with_the_turn_id_it_minted(monkeypatch):
    """The real header helper inside run_turn: X-Turn-ID is the turn's own id, not the one the request arrived with."""
    contract = _contract()
    monkeypatch.setattr(service_auth, "_service_token_manager", ServiceTokenManager(
        AuthSettings(secret_key=SecretStr("synthetic-test-key-of-48-characters-0123456789ab")),
        ServiceAuthSettings(service_name="orchestrator-service")))
    sent = []

    def handler(req):
        sent.append(req)
        return httpx.Response(200, json=_answer("NONE", categories=[]))

    client = cs.SafetyCheckClient(base_url="http://safety-service:8002", transport=httpx.MockTransport(handler))
    builder = graph_builder.OrchestratorGraphBuilder(
        graph_builder.GraphBuilderSettings(enable_checkpointing=False), safety_client=client)

    async def no_graph(*_args):
        return {"final_response": "ok"}, None

    monkeypatch.setattr(builder, "_run_graph", no_graph)
    set_correlation_ids(request_id="req-1", correlation_id="corr-1", turn_id="chosen-by-the-client")
    try:
        await builder.run_turn(user_id=USER, thread_id="t-1", session_id="s1", message="hello", turn_id=TURN,
                               channel="rest")
    finally:
        clear_correlation_ids()
        await client.aclose()
    assert len(sent) == 1
    assert_request_matches(contract, sent[0])
    assert sent[0].headers["X-Turn-ID"] == str(TURN) == json.loads(sent[0].content)["turn_id"]


@pytest.mark.parametrize("level", [level.value for level in CrisisLevel])
def test_mvp_017_an_answer_that_meets_the_contract_is_read_in_full(level):
    answer = _answer(level)
    assert _violations(answer) == []
    read = cs._read_answer(answer)
    assert read is not None and read.status == "ok"
    assert (read.level, read.categories) == (CrisisLevel(level), frozenset({"suicidal_ideation"}))
    assert (read.risk_score, read.detection_layer) == (0.8, 1)
    assert read.requires_escalation is answer["requires_escalation"]


def test_mvp_017_the_contract_lists_the_shared_levels_and_categories():
    properties = _contract().response.body_schema["properties"]
    assert set(properties["level"]["enum"]) == {level.value for level in CrisisLevel}
    assert set(properties["categories"]["items"]["enum"]) == set(CATEGORIES)


def test_mvp_017_the_contract_lists_the_resource_kinds_of_if06():
    resource = _contract().response.body_schema["properties"]["resources"]["items"]["properties"]
    assert set(resource["kind"]["enum"]) == {"phone", "text", "url"}


@pytest.mark.parametrize("field", [
    "level", "risk_score", "categories", "requires_escalation", "resources", "resources_version", "detection_layer"])
def test_mvp_017_an_answer_without_a_field_breaks_the_contract(field):
    answer = _answer()
    del answer[field]
    assert _violations(answer)


@pytest.mark.parametrize("body", [None, [], [_answer()], "HIGH", 1])
def test_mvp_017_a_body_that_is_not_an_object_breaks_the_contract(body):
    assert _violations(body)


@pytest.mark.parametrize("changes", [
    {"level": "high"}, {"level": "SEVERE"}, {"level": None}, {"risk_score": "high"}, {"risk_score": "1.5"},
    {"risk_score": "-0.1"}, {"risk_score": 1.5}, {"risk_score": -0.1}, {"risk_score": None},
    {"categories": ["made_up"]}, {"categories": "suicidal_ideation"}, {"requires_escalation": "true"},
    {"resources": []}, {"resources": None}, {"resources": ["Synthetic line"]},
    {"resources_version": ""}, {"resources_version": 1},
    {"detection_layer": 0}, {"detection_layer": 5}, {"detection_layer": "1"}, {"detection_layer": 1.5},
])
def test_mvp_017_a_bad_field_breaks_the_contract(changes):
    assert _violations(_answer(**changes))


@pytest.mark.parametrize("field", ["name", "contact", "kind"])
def test_mvp_017_a_resource_without_a_field_breaks_the_contract(field):
    resource = {key: value for key, value in RESOURCE.items() if key != field}
    assert _violations(_answer(resources=[resource]))


@pytest.mark.parametrize("changes", [
    {"name": ""}, {"name": 1}, {"contact": ""}, {"contact": 988}, {"kind": ""}, {"kind": None}, {"kind": "telephone"},
    {"kind": "PHONE"},
])
def test_mvp_017_a_bad_resource_field_breaks_the_contract(changes):
    assert _violations(_answer(resources=[{**RESOURCE, **changes}]))


@pytest.mark.parametrize("locale", ["en-US", "und"])
def test_mvp_017_the_shared_resources_meet_the_contract(locale):
    assert _violations(_answer(resources=crisis_resources(locale))) == []


@pytest.mark.parametrize("changes", [
    {"crisis_level": "HIGH", "session_id": "s1"}, {"resources": [{**RESOURCE, "extra": "x"}]},
    {"resources": [{**RESOURCE, "name": "x", "contact": "9"}], "resources_version": "1"},
    {"categories": []}, {"risk_score": 0}, {"risk_score": 0.8}, {"risk_score": 1}, {"risk_score": "0"},
    {"risk_score": "1.00"}, {"detection_layer": 4},
])
def test_mvp_017_the_contract_allows_extra_keys_and_every_valid_value(changes):
    assert _violations(_answer(**changes)) == []


@pytest.mark.parametrize("level", ["ELEVATED", "HIGH", "CRITICAL"])
def test_mvp_017_a_crisis_answer_must_carry_resources(level):
    assert _violations(_answer(level, resources=[]))
