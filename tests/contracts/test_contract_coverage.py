"""MVP-357 (WS-05.10): every REST pair has contract files and a provider check, every event contract a producer check.

The guard reads the providers' suites. A pair that is still open is listed in ``expected_failures.yaml`` with the hop
it fails at and the task that closes it. Synthetic data only.
"""
from __future__ import annotations

import ast
import copy
import json
from functools import cache
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from solace_clinical import CATEGORIES
from solace_testing.contracts import load_contracts, load_event_contracts
from solace_testing.e2e_manifest import hop

pytestmark = pytest.mark.contract  # the contract tier runs tests/contracts with -m contract (IF-20, IF-21)
CONTRACTS = Path(__file__).resolve().parent
REPO = CONTRACTS.parents[1]
EXPECTED_REST_PAIRS = {
    ("orchestrator", "safety"), ("orchestrator", "therapy"), ("orchestrator", "diagnosis"),
    ("orchestrator", "personality"), ("orchestrator", "memory"), ("therapy", "memory"),
    ("notification", "user"), ("client", "orchestrator"),
}
# analytics holds no PHI store (D-18), but dead letters that name a user (WS-18.F2).
ERASING_SERVICES = ("orchestrator", "safety", "therapy", "diagnosis", "memory", "personality", "notification",
                    "analytics")
EXPECTED_ERASURE_CHAIN = {  # (producer, consumer, event type), IF-16 and D-24
    link for service in ERASING_SERVICES
    for link in (("user", service, "user.deleted"), (service, "user", "user.erasure.completed"))
}
PROVIDER_SUITES = {
    "orchestrator": "services/orchestrator_service/tests",
    "safety": "services/safety_service/tests",
    "therapy": "services/therapy_service/tests",
    "diagnosis": "services/diagnosis_service/tests",
    "personality": "services/personality_service/tests",
    "memory": "services/memory_service/tests",
    "user": "services/user-service/tests",
    "notification": "services/notification-service/tests",
    "analytics": "services/analytics-service/tests",
}
THREAD, SESSION = "00000000-0000-4000-b000-000000000001", "00000000-0000-4000-c000-000000000001"
CRISIS = {"level": "HIGH", "categories": ["self_harm"], "resources_version": "test-1",
          "resources": [{"name": "Test line", "contact": "000", "kind": "phone"}]}
CHAT_BODY = {"response": "example reply", "thread_id": THREAD, "session_id": SESSION,
             "turn_id": "00000000-0000-4000-9000-000000000001", "crisis": None, "degraded": [], "agents": [],
             "request_id": "example-request"}
FOREIGN_BODY = {"error": {"code": "THREAD_NOT_FOUND", "message": "Thread not found", "request_id": "example-request"}}
HISTORY_BODY = {"thread_id": THREAD, "messages": [{"role": "user", "content": "example message"}], "message_count": 1,
                "last_activity": "2026-01-01T00:00:00+00:00"}
CONSENT_BODY = {"error": {"code": "CONSENT_REQUIRED", "message": "Consent is missing", "request_id": "example-request"}}
ABSENT = object()  # as a value in the tables below: the key is left out


@cache
def _test_files(provider: str) -> tuple[tuple[Path, str], ...]:
    suite = REPO / PROVIDER_SUITES[provider]
    if not suite.is_dir():
        raise FileNotFoundError(suite)
    return tuple((path, path.read_text(encoding="utf-8")) for path in sorted(suite.rglob("test_*.py")))


def _checks_pair(source: str, function: str, pair: str) -> bool:
    """True when the code calls ``function`` and names ``pair`` in a string. Comments and docstrings do not count."""
    if function not in source or pair not in source:
        return False
    nodes = list(ast.walk(ast.parse(source)))
    called = {getattr(n.func, "id", getattr(n.func, "attr", None)) for n in nodes if isinstance(n, ast.Call)}
    prose = {id(n.value) for n in nodes if isinstance(n, ast.Expr)}
    return function in called and any(
        isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in prose and pair in n.value.split("/")
        for n in nodes)


def _is_checked(provider: str, function: str, pair: str) -> bool:
    return any(_checks_pair(source, function, pair) for _, source in _test_files(provider))


def _compares_the_stores(producer: str, pair: str) -> bool:
    """True when a file that checks ``pair`` also has an ``==`` with ``<contract>.example["stores"]`` in it."""
    return any(
        isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Eq) and ".example['stores']" in ast.unparse(node)
        for _, source in _test_files(producer) if _checks_pair(source, "verify_event_producer", pair)
        for node in ast.walk(ast.parse(source)))


def _contract(name: str) -> dict:
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


def _accepts(name: str, body: object) -> bool:
    return Draft202012Validator(_contract(name)["response"]["body_schema"]).is_valid(body)


# --- the guard -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("consumer,provider", sorted(EXPECTED_REST_PAIRS))
def test_rest_pair_has_contract_files_and_a_provider_verification(consumer, provider):
    pair = f"{consumer}__{provider}"
    with hop("consumer_contract_files"):
        contracts = load_contracts(CONTRACTS / pair)
        assert contracts, f"no contract file in {pair}"
    with hop("provider_verification"):
        checked = _is_checked(provider, "verify_provider", pair)
        assert checked, f"no {provider} test verifies {pair}"


@pytest.mark.parametrize("contract", load_event_contracts(CONTRACTS / "events"), ids=lambda c: f"{c.producer}__{c.consumer}:{c.event_type}")
def test_event_contract_has_a_producer_verification(contract):
    producer, consumer = (name.removesuffix("-service") for name in (contract.producer, contract.consumer))
    with hop("producer_verification"):
        checked = _is_checked(producer, "verify_event_producer", f"{producer}__{consumer}")
        assert checked, f"no {producer} test verifies {producer}__{consumer}"
        if contract.event_type == "user.erasure.completed":
            compared = _compares_the_stores(producer, f"{producer}__{consumer}")
            assert compared, f"the {producer} test of {producer}__{consumer} does not compare the store names"


@pytest.mark.parametrize("line,expected", [
    ('assert set(report.stores) == set(contract.example["stores"])', True),
    ('assert contract.example["stores"].keys() == report.stores.keys()', True),
    ('assert set(report.stores) <= set(contract.example["stores"])', False),
    ('assert contract.example["stores"]', False),
    ('# set(report.stores) == set(contract.example["stores"])', False),
    ('assert report.service_name == contract.example["service_name"]', False),
], ids=["sets", "keys", "subset", "no-comparison", "comment", "other-field"])
def test_an_erasure_producer_check_must_compare_the_store_names(monkeypatch, line, expected):
    """No rule names the stores, so ``verify_event_producer`` alone accepts a report that leaves one out."""
    check = 'P = "a__user"\nverify_event_producer(contract, report)\n'
    elsewhere = 'assert set(report.stores) == set(contract.example["stores"])'  # in a file that checks nothing
    monkeypatch.setitem(globals(), "_test_files", lambda _: ((Path("a.py"), check + line), (Path("b.py"), elsewhere)))
    assert _is_checked("a", "verify_event_producer", "a__user")
    assert _compares_the_stores("a", "a__user") is expected


def test_every_link_of_the_erasure_chain_has_a_contract_file():
    """The producer check above is made from the files: a deleted file would take its case with it."""
    found = {(c.producer.removesuffix("-service"), c.consumer.removesuffix("-service"), c.event_type)
             for c in load_event_contracts(CONTRACTS / "events")}
    assert EXPECTED_ERASURE_CHAIN - found == set()


def test_every_rest_contract_directory_is_an_expected_pair():
    found = {tuple(path.name.split("__")) for path in CONTRACTS.iterdir() if path.is_dir() and "__" in path.name.strip("_")}
    assert found and found <= EXPECTED_REST_PAIRS


def test_orchestrator_client_module_prefixes_are_locked_by_their_owner():
    with hop("client_prefix_lock"):  # request 15: the check moved from WS-05.7's alignment test to WS-11.2
        name = "test_orchestrator_clients_use_versioned_provider_prefixes"
        assert any(isinstance(node, ast.FunctionDef) and node.name == name
                   for _, source in _test_files("orchestrator") if name in source for node in ast.parse(source).body)


@pytest.mark.parametrize("source,expected", [
    ('P = "tests/contracts/a__b"\nverify_provider(app, P)', True),
    ('P = ROOT / "a__b"\ncontracts.verify_provider(app, P)', True),
    ('# a__b\nverify_provider(app, P)', False),
    ('"""a__b"""\nverify_provider(app, P)', False),
    ('P = "a__b"\n# verify_provider(app, P)', False),
    ('P = "a__b"\nfrom x import verify_provider', False),
    ('P = "a__bc"\nverify_provider(app, P)', False),
], ids=["path", "segment", "pair-in-comment", "pair-in-docstring", "call-in-comment", "import-only", "longer-pair"])
def test_only_a_real_call_with_the_pair_counts(source, expected):
    assert _checks_pair(source, "verify_provider", "a__b") is expected


# --- what the files written here pin ---------------------------------------------------------------------------
# A field or rule that no case below names can be dropped from a contract file unnoticed: a new one needs a case.


@pytest.mark.parametrize("name,interaction,method,path,status", [
    ("client__orchestrator/chat.post.json", "chat", "POST", "/api/v1/orchestrator/chat", 200),
    ("client__orchestrator/chat.foreign-thread.post.json", "chat-foreign-thread", "POST", "/api/v1/orchestrator/chat", 404),
    ("client__orchestrator/history.get.json", "history", "GET", "/api/v1/orchestrator/sessions/{session_id}/history", 200),
    ("therapy__memory/context.json", "context", "POST", "/api/v1/memory/context", 200),
    ("client__orchestrator/batch.post.json", "batch", "POST", "/api/v1/orchestrator/batch", 200),
    ("client__orchestrator/chat.consent-required.post.json", "chat-consent-required", "POST",
     "/api/v1/orchestrator/chat", 403),
], ids=["chat", "foreign-thread", "history", "therapy-context", "batch", "consent-required"])
def test_rest_contract_pins_the_request_line_the_token_and_the_status(name, interaction, method, path, status):
    contract = _contract(name)
    request = contract["request"]
    assert (contract["interaction"], request["method"], request["path"]) == (interaction, method, path)
    assert request["headers_required"] == ["Authorization"]
    assert contract["response"]["status"] == status


TEXT = (["x"], ["", 1, ABSENT])  # (accepted, refused): any text that is not empty
CRISIS_FIELDS = {
    "crisis": ([None], [{}, []]),
    "crisis.level": (["ELEVATED", "HIGH", "CRITICAL"], ["high", "NONE", ABSENT]),
    "crisis.categories": ([sorted(CATEGORIES)], [["free text"], "self_harm", {}, ABSENT]),
    "crisis.resources": ([], [[], ["000"], {}, ABSENT]),
    "crisis.resources.0.name": TEXT, "crisis.resources.0.contact": TEXT, "crisis.resources_version": TEXT,
    "crisis.resources.0.kind": (["phone", "text", "url"], ["fax", ABSENT]),
}
BATCH_BODY = [CHAT_BODY, FOREIGN_BODY]
BATCH_FIELDS = {
    "": ([], [{}, [], [CHAT_BODY], [FOREIGN_BODY, CHAT_BODY], [*BATCH_BODY, CHAT_BODY]]),
    **{f"0.{path}": case for path, case in CRISIS_FIELDS.items()},
    **{f"0.{key}": TEXT for key in ("response", "thread_id", "session_id", "request_id")},
    "0.turn_id": ([], ["not-a-uuid", 1, f"0{THREAD}", f"{THREAD}0", ABSENT]),
    "0.degraded": ([["x"]], [[""], [1], {}, ABSENT]), "0.agents": ([["x"]], [[""], [1], {}, ABSENT]),
    "1.error": ([], [[], ABSENT]), "1.error.code": ([], ["NOT_FOUND", ABSENT]),
    "1.error.message": TEXT, "1.error.request_id": TEXT,
    "1.crisis": ([None, CRISIS], [{}, {**CRISIS, "level": "high"}, {**CRISIS, "resources": []}]),
}
FIELDS = {
    "batch.post": ([{**CHAT_BODY, "crisis": CRISIS}, {**FOREIGN_BODY, "crisis": CRISIS}], BATCH_FIELDS),
    "chat.consent-required.post": ({**CONSENT_BODY, "crisis": CRISIS}, {
        "": ([], [[]]), **CRISIS_FIELDS, "error": ([], [[], ABSENT]),
        "error.code": ([], ["FORBIDDEN", ABSENT]), "error.message": TEXT, "error.request_id": TEXT,
    }),
    "chat.post": ({**CHAT_BODY, "crisis": CRISIS}, {
        "": ([], [[]]), **CRISIS_FIELDS, "response": TEXT, "thread_id": TEXT, "session_id": TEXT, "request_id": TEXT,
        "turn_id": ([], ["not-a-uuid", 1, f"0{THREAD}", f"{THREAD}0", ABSENT]),
        "degraded": ([["x"]], [[""], [1], {}, ABSENT]), "agents": ([["x"]], [[""], [1], {}, ABSENT]),
    }),
    "chat.foreign-thread.post": ({**FOREIGN_BODY, "crisis": CRISIS}, {
        "": ([], [[]]), **CRISIS_FIELDS, "error": ([], [[], ABSENT]), "error.code": ([], ["NOT_FOUND", ABSENT]),
        "error.message": TEXT, "error.request_id": TEXT,
    }),
    "history.get": (HISTORY_BODY, {
        "": ([], [[]]), "thread_id": ([], ["00000000-0000-4000-b000-000000000002", ABSENT]),
        "messages": ([[]], [{}, ["text"], ABSENT]),
        "messages.0.role": (["user", "assistant", "system"], ["therapist", ABSENT]),
        "messages.0.content": ([""], [1, None, ABSENT]),
        "message_count": ([0], [-1, "1", 1.5, ABSENT]), "last_activity": ([None], [1, ABSENT]),
    }),
}


def _with(body: dict, path: str, value: object) -> object:
    """A copy of ``body`` with the value at the dotted ``path`` replaced, or left out for ``ABSENT``."""
    if not path:
        return value
    changed = copy.deepcopy(body)
    *parents, last = (int(part) if part.isdigit() else part for part in path.split("."))
    target = changed
    for part in parents:
        target = target[part]
    if value is ABSENT:
        del target[last]
    else:
        target[last] = value
    return changed


@pytest.mark.parametrize("name,path", [(name, path) for name, (_, fields) in FIELDS.items() for path in fields])
def test_client_response_field_accepts_and_refuses(name, path):
    body, fields = FIELDS[name]
    accepted, refused = fields[path]
    file = f"client__orchestrator/{name}.json"
    assert _accepts(file, body)
    assert [value for value in accepted if not _accepts(file, _with(body, path, value))] == []
    assert [value for value in refused if _accepts(file, _with(body, path, value))] == []


# --- client -> orchestrator (IF-12) ----------------------------------------------------------------------------


def test_client_chat_request_opens_a_new_thread_with_the_message_alone():
    request = _contract("client__orchestrator/chat.post.json")["request"]
    assert (request["method"], request["path"]) == ("POST", "/api/v1/orchestrator/chat")
    assert request["headers_required"] == ["Authorization"]
    assert set(request["body_example"]) == {"message"}


@pytest.mark.parametrize("change", [{}, {"crisis": CRISIS}, {"locale": "en-US"}], ids=["calm", "crisis", "added-key"])
def test_client_chat_response_accepts_the_if12_body(change):
    assert _accepts("client__orchestrator/chat.post.json", {**CHAT_BODY, **change})


@pytest.mark.parametrize("key", sorted(CHAT_BODY))
def test_client_chat_response_needs_every_if12_key(key):
    assert _accepts("client__orchestrator/chat.post.json", CHAT_BODY)
    assert not _accepts("client__orchestrator/chat.post.json", {k: v for k, v in CHAT_BODY.items() if k != key})


@pytest.mark.parametrize("change", [
    {"turn_id": "not-a-uuid"}, {"degraded": None}, {"agents": "chat"}, {"thread_id": ""},
    {"crisis": {}}, {"crisis": {**CRISIS, "resources": []}}, {"crisis": {**CRISIS, "level": "high"}},
    {"crisis": {**CRISIS, "categories": ["free text"]}},
    {"crisis": {**CRISIS, "resources": [{"name": "Test line", "kind": "phone"}]}},
], ids=["turn-id", "degraded", "agents", "thread-id", "crisis-empty", "crisis-without-resources", "level-case",
        "category-text", "resource-without-contact"])
def test_client_chat_response_refuses_a_broken_body(change):
    assert _accepts("client__orchestrator/chat.post.json", CHAT_BODY)
    assert not _accepts("client__orchestrator/chat.post.json", {**CHAT_BODY, **change})


def test_client_foreign_thread_is_a_404_that_may_carry_a_crisis():
    name = "client__orchestrator/chat.foreign-thread.post.json"
    contract = _contract(name)
    assert contract["request"]["body_example"]["thread_id"] == "00000000-0000-4000-b000-000000000002"
    assert contract["response"]["status"] == 404
    assert set(contract["request"]["body_example"]) == {"message", "thread_id"}
    body = FOREIGN_BODY
    assert _accepts(name, body) and _accepts(name, {**body, "crisis": None}) and _accepts(name, {**body, "crisis": CRISIS})
    assert not _accepts(name, {**body, "crisis": {**CRISIS, "resources": []}})
    assert not _accepts(name, {"error": {**body["error"], "code": "NOT_FOUND"}})
    assert not _accepts(name, {"detail": "Thread not found"})


def test_client_history_reads_the_seed_thread_of_the_seed_session():
    name = "client__orchestrator/history.get.json"
    request = _contract(name)["request"]
    assert request["path"] == "/api/v1/orchestrator/sessions/{session_id}/history"
    assert (request["path_example"], request["query_example"]) == ({"session_id": SESSION}, {"thread_id": THREAD})
    assert request.get("body_example") is None
    empty = {"thread_id": THREAD, "messages": [], "message_count": 0, "last_activity": None}
    message = {"role": "user", "content": "example message"}
    assert _accepts(name, empty)
    assert _accepts(name, {**empty, "messages": [message], "message_count": 1, "last_activity": "2026-01-01T00:00:00+00:00"})
    assert not _accepts(name, {**empty, "thread_id": "00000000-0000-4000-b000-000000000002"})
    assert not _accepts(name, {**empty, "messages": [{"role": "user"}]})


def test_client_batch_and_consent_requests_are_what_their_answers_need():
    batch = _contract("client__orchestrator/batch.post.json")["request"]["body_example"]
    assert [set(item) for item in batch] == [{"message", "thread_id"}] * 2
    assert [item["thread_id"][-1] for item in batch] == ["1", "2"]  # the sender's thread, then another user's
    assert set(_contract("client__orchestrator/chat.consent-required.post.json")["request"]["body_example"]) == {"message"}


def test_client_crisis_object_is_the_same_in_every_client_file_and_uses_the_lexicon_codes():
    chat, *others = (_contract(f"client__orchestrator/{name}.json")["response"]["body_schema"]["$defs"]["crisis"]
                     for name in ("chat.post", "chat.foreign-thread.post", "batch.post", "chat.consent-required.post"))
    assert others == [chat] * 3
    assert set(chat["properties"]["categories"]["items"]["enum"]) == CATEGORIES


# --- therapy -> memory (WS-15 request R14, WS-17.19) -----------------------------------------------------------


def test_therapy_memory_example_is_the_providers_published_example():
    from services.memory_service.src.schemas import (
        THERAPY_CONTEXT_REQUEST_EXAMPLE,
        THERAPY_CONTEXT_RESPONSE_EXAMPLE,
    )
    contract = _contract("therapy__memory/context.json")
    assert contract["request"]["body_example"] == THERAPY_CONTEXT_REQUEST_EXAMPLE
    assert set(contract["response"]["body_schema"]["required"]) == set(THERAPY_CONTEXT_RESPONSE_EXAMPLE)
    assert _accepts("therapy__memory/context.json", THERAPY_CONTEXT_RESPONSE_EXAMPLE)
    assert _accepts("therapy__memory/context.json", {
        **THERAPY_CONTEXT_RESPONSE_EXAMPLE, "assembled_context": "", "total_tokens": 0, "sources_used": [],
        "assembly_time_ms": 0, "retrieval_count": 0})
    assert not _accepts("therapy__memory/context.json", [])
    for wrong in ({"user_id": "not-a-uuid"}, {"total_tokens": -1}, {"assembly_time_ms": -1}, {"sources_used": [1]},
                  {"user_id": 1}, {"assembled_context": None}, {"total_tokens": "1"}, {"assembly_time_ms": "1"},
                  {"sources_used": {}}, {"retrieval_count": "1"}, {"retrieval_count": None}):
        assert not _accepts("therapy__memory/context.json", {**THERAPY_CONTEXT_RESPONSE_EXAMPLE, **wrong})
