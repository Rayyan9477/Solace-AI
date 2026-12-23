"""MVP-011/MVP-064: recipients come from IF-08 with a service token; failures are loud, never an empty roster."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import traceback
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from jsonschema import Draft202012Validator
from structlog.testing import capture_logs

from solace_testing.contracts import assert_request_matches, load_contracts
from src.domain import recipients
from src.domain.recipients import (
    AlertRecipient,
    Clinician,
    RosterClient,
    RosterUnavailable,
    recipient_hash,
)

CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "notification__user"
C1 = uuid4()
CLINICIAN = {"user_id": str(C1), "display_name": "Dr A", "email": "clin-a@test.invalid",
             "phone_e164": "+15555550100", "role": "clinician", "is_backup": False}


async def _headers() -> dict[str, str]:
    return {"Authorization": "Bearer svc-token", "X-Request-ID": "r-1", "X-Correlation-ID": "c-1"}


def _client(handler, headers=_headers, **kwargs) -> RosterClient:
    return RosterClient("http://user-service:8001", headers=headers, transport=httpx.MockTransport(handler), **kwargs)


def _contract(name: str):
    return next(c for c in load_contracts(CONTRACTS) if c.interaction == name)


def _as_request(r: httpx.Request) -> dict:
    return {"method": r.method, "path": r.url.path, "headers": dict(r.headers), "json": None}


def _team(user: UUID, **override) -> dict:
    return {"user_id": str(user), "display_name": "Taylor Q", "contact_email": "user-t@test.invalid",
            "contact_phone_e164": "+15555550142", "crisis_contact_consent": True, "clinicians": [CLINICIAN], **override}


async def test_mvp_011_on_call_lookup_uses_the_internal_route_and_a_service_token() -> None:
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"clinicians": [CLINICIAN]})

    [clinician] = await _client(handler).on_call()
    assert seen[0].url.path == "/api/v1/internal/clinicians/on-call"
    assert seen[0].headers["Authorization"] == "Bearer svc-token"
    assert (clinician.user_id, clinician.email, clinician.is_backup) == (C1, "clin-a@test.invalid", False)
    assert_request_matches(_contract("on-call"), _as_request(seen[0]))


async def test_mvp_011_every_clinician_field_reaches_the_pager() -> None:
    """is_backup and role choose the tier, so a dropped field pages the wrong people."""
    user, row = uuid4(), {**CLINICIAN, "role": "supervisor", "is_backup": True}
    expected = Clinician(C1, "Dr A", "clin-a@test.invalid", "+15555550100", "supervisor", True)
    assert await _client(lambda r: httpx.Response(200, json={"clinicians": [row]})).on_call() == [expected]
    team = await _client(lambda r: httpx.Response(200, json=_team(user, clinicians=[row]))).care_team(user)
    assert team.clinicians == (expected,)


async def test_mvp_011_a_trailing_slash_on_the_base_url_does_not_change_the_route() -> None:
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"clinicians": []})

    await RosterClient("http://user-service:8001/", headers=_headers, transport=httpx.MockTransport(handler)).on_call()
    assert seen[0].url.path == "/api/v1/internal/clinicians/on-call"


async def test_mvp_011_care_team_without_consent_never_carries_identity() -> None:
    user = uuid4()

    def handler(request):
        return httpx.Response(200, json=_team(user, crisis_contact_consent=False))

    team = await _client(handler).care_team(user)
    assert (team.display_name, team.contact_email, team.contact_phone_e164) == (None, None, None)
    assert [c.user_id for c in team.clinicians] == [C1]


async def test_mvp_011_care_team_with_consent_carries_identity_and_matches_the_contract() -> None:
    user, seen = uuid4(), []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=_team(user))

    team = await _client(handler).care_team(user)
    assert (team.user_id, team.display_name, team.contact_email, team.contact_phone_e164) == (
        user, "Taylor Q", "user-t@test.invalid", "+15555550142")
    assert team.crisis_contact_consent is True
    assert seen[0].url.path == f"/api/v1/internal/users/{user}/care-team"
    assert_request_matches(_contract("care-team"), _as_request(seen[0]))
    assert_request_matches(_contract("care-team-unknown-user"), _as_request(seen[0]))


# The three shapes a provider can answer: the contract's, a plain HTTPException and one with a dict detail.
@pytest.mark.parametrize("body", [
    {"code": "USER_NOT_FOUND"}, {"detail": "USER_NOT_FOUND"}, {"detail": {"code": "USER_NOT_FOUND"}}])
async def test_mvp_011_unknown_user_has_an_empty_care_team(body: dict) -> None:
    user = uuid4()
    team = await _client(lambda r: httpx.Response(404, json=body)).care_team(user)
    assert (team.user_id, team.clinicians, team.crisis_contact_consent) == (user, (), False)


@pytest.mark.parametrize("response", [
    httpx.Response(404, json={"detail": "Not Found"}), httpx.Response(404, json={"code": "NOT_FOUND"}),
    httpx.Response(404, json={"detail": {"code": "NOT_FOUND"}}), httpx.Response(404, json=["USER_NOT_FOUND"]),
    httpx.Response(404, content=b"not json"), httpx.Response(404)])
async def test_mvp_011_a_404_that_does_not_name_the_user_is_a_failed_lookup(response: httpx.Response) -> None:
    """A missing route or a wrong peer also answers 404; that is not 'unknown user'."""
    with pytest.raises(RosterUnavailable, match="^404$"):
        await _client(lambda r: response).care_team(uuid4())


async def test_mvp_011_only_a_404_can_name_an_unknown_user() -> None:
    with pytest.raises(RosterUnavailable, match="^500$"):
        await _client(lambda r: httpx.Response(500, json={"code": "USER_NOT_FOUND"})).care_team(uuid4())


async def test_mvp_011_on_call_404_is_a_failed_lookup_whatever_the_body() -> None:
    with pytest.raises(RosterUnavailable, match="^404$"):
        await _client(lambda r: httpx.Response(404, json={"code": "USER_NOT_FOUND"})).on_call()


@pytest.mark.parametrize("failure", ["401", "307", "500", "timeout", "connect", "bad_json"])
async def test_mvp_011_lookup_failures_raise_instead_of_returning_nobody(failure: str) -> None:
    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if failure == "connect":
            raise httpx.ConnectError("refused", request=request)
        if failure == "bad_json":
            return httpx.Response(200, content=b"not json")
        return httpx.Response(int(failure), json={"detail": "x"})

    expected = {"timeout": "ReadTimeout", "connect": "ConnectError", "bad_json": "JSONDecodeError"}
    with pytest.raises(RosterUnavailable) as exc:
        await _client(handler).on_call()
    assert str(exc.value) == expected.get(failure, failure)
    with pytest.raises(RosterUnavailable):
        await _client(handler).care_team(uuid4())


async def test_mvp_011_a_service_token_failure_is_a_failed_lookup() -> None:
    """service_auth_headers raises RuntimeError before service auth is initialized; the pager must still fall back."""
    async def no_token():
        raise RuntimeError("service auth is not initialized")

    client = _client(lambda r: httpx.Response(200, json={"clinicians": [CLINICIAN]}), headers=no_token)
    for lookup in (client.on_call(), client.care_team(uuid4())):
        with pytest.raises(RosterUnavailable, match="^RuntimeError$"):
            await lookup


@pytest.mark.parametrize("body", [
    [], {}, {"clinicians": None}, {"clinicians": {}}, {"clinicians": [None]},
    *({"clinicians": [CLINICIAN, {k: v for k, v in CLINICIAN.items() if k != field}]} for field in CLINICIAN),
    {"clinicians": [{**CLINICIAN, "user_id": "not-a-uuid"}]}, {"clinicians": [{**CLINICIAN, "is_backup": "false"}]}])
async def test_mvp_011_a_malformed_roster_raises(body: object) -> None:
    with pytest.raises(RosterUnavailable):
        await _client(lambda r: httpx.Response(200, json=body)).on_call()


async def test_mvp_011_a_malformed_or_foreign_care_team_raises() -> None:
    user = uuid4()
    missing = [{k: v for k, v in _team(user).items() if k != field} for field in _team(user)]
    for body in (_team(uuid4()), _team(user, crisis_contact_consent="true"), _team(user, clinicians=None), *missing):
        with pytest.raises(RosterUnavailable):
            await _client(lambda r, body=body: httpx.Response(200, json=body)).care_team(user)


@pytest.mark.parametrize("blank", [None, "", " "])
@pytest.mark.parametrize("field", ["email", "phone_e164"])
async def test_mvp_011_a_clinician_without_contact_details_is_kept(field: str, blank: str | None) -> None:
    """The contract allows a null phone but not a null email; refusing either would hide everyone else on call."""
    user, row = uuid4(), {**CLINICIAN, field: blank}
    [on_call] = await _client(lambda r: httpx.Response(200, json={"clinicians": [row]})).on_call()
    team = await _client(lambda r: httpx.Response(200, json=_team(user, clinicians=[row]))).care_team(user)
    [assigned] = team.clinicians
    expected = {"email": CLINICIAN["email"], "phone_e164": CLINICIAN["phone_e164"], field: None}
    for clinician in (on_call, assigned):
        assert (clinician.user_id, clinician.email, clinician.phone_e164) == (C1, *expected.values())


async def test_mvp_011_an_empty_on_call_roster_is_an_answer_not_a_failure() -> None:
    assert await _client(lambda r: httpx.Response(200, json={"clinicians": []})).on_call() == []


@pytest.mark.parametrize("slow", ["token", "request"])
async def test_mvp_011_the_timeout_bounds_the_whole_lookup(slow: str) -> None:
    """httpx timeouts are per phase; the pager's delivery budget needs a total, token minting included."""
    async def headers():
        if slow == "token":
            await asyncio.sleep(30)
        return await _headers()

    async def handler(request):
        await asyncio.sleep(30)

    started = time.monotonic()
    with pytest.raises(RosterUnavailable, match="^TimeoutError$"):
        await _client(handler, headers=headers, timeout_seconds=0.05).on_call()
    assert time.monotonic() - started < 5
    assert recipients.ROSTER_LOOKUP_TIMEOUT_SECONDS == 3.0


async def test_mvp_011_cancellation_is_not_reported_as_a_failed_lookup() -> None:
    entered = asyncio.Event()

    async def handler(request):
        entered.set()
        await asyncio.sleep(30)

    task = asyncio.create_task(_client(handler).on_call())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_mvp_011_missing_correlation_headers_are_filled() -> None:
    """A Kafka handler or a sweep has no request context, so service_auth_headers returns only Authorization."""
    seen: list[httpx.Request] = []

    async def only_token():
        return {"Authorization": "Bearer svc-token"}

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"clinicians": []})

    await _client(handler, headers=only_token).on_call()
    await _client(handler).on_call()
    UUID(seen[0].headers["X-Request-ID"])
    UUID(seen[0].headers["X-Correlation-ID"])
    assert_request_matches(_contract("on-call"), _as_request(seen[0]))
    assert (seen[1].headers["X-Request-ID"], seen[1].headers["X-Correlation-ID"]) == ("r-1", "c-1")


async def test_mvp_011_failures_log_the_route_template_and_error_type_only(monkeypatch) -> None:
    monkeypatch.setattr(recipients, "logger", recipients.structlog.get_logger("roster-test"))
    user = uuid4()
    with capture_logs() as logs, pytest.raises(RosterUnavailable) as exc:
        await _client(lambda r: httpx.Response(200, json=_team(user, clinicians="nobody"))).care_team(user)
    assert logs == [{"event": "roster_lookup_failed", "log_level": "error",
                     "route": "/api/v1/internal/users/{user_id}/care-team", "error_type": "ValidationError"}]
    rendered = "".join(traceback.format_exception(exc.value))
    assert not [leak for leak in (str(user), "Taylor Q", "user-t@test.invalid", "+15555550142") if leak in rendered]


async def test_mvp_011_reprs_never_carry_contact_details() -> None:
    user = uuid4()
    team = await _client(lambda r: httpx.Response(200, json=_team(user))).care_team(user)
    text = repr(team) + repr(AlertRecipient("clin-a@test.invalid", "on_call", C1, "+15555550100"))
    assert not [leak for leak in ("Taylor Q", "user-t@", "+1555", "Dr A", "clin-a@") if leak in text]


def test_recipient_hash_normalizes_case_and_whitespace() -> None:
    expected = hashlib.sha256(b"clin-a@test.invalid").hexdigest()
    assert recipient_hash(" Clin-A@Test.invalid ") == expected
    assert AlertRecipient(" Clin-A@Test.invalid ", "care_team").hash == expected


# --- the contract files the provider (WS-14) is held to ---------------------------------------------------------


def _errors(name: str, body: object) -> list[str]:
    return [e.validator for e in Draft202012Validator(_contract(name).response.body_schema).iter_errors(body)]


def test_notification_user_contracts_pin_the_if08_shapes() -> None:
    contracts = load_contracts(CONTRACTS)
    assert {(c.interaction, c.consumer, c.provider, c.response.status) for c in contracts} == {
        ("on-call", "notification", "user", 200), ("care-team", "notification", "user", 200),
        ("care-team-unknown-user", "notification", "user", 404)}
    assert all(c.request.headers_required == ["Authorization", "X-Request-ID", "X-Correlation-ID"] for c in contracts)
    assert _errors("on-call", {"clinicians": [CLINICIAN, {**CLINICIAN, "phone_e164": None}]}) == []
    assert _errors("care-team", _team(C1, clinicians=[{**CLINICIAN, "phone_e164": None}])) == []


_NULL_IDENTITY = {"display_name": None, "contact_email": None, "contact_phone_e164": None}
_WRONG_CLINICIAN = {"user_id": (None, 1, "not-a-uuid"), "display_name": (None, 1), "email": (None, 1),
                    "phone_e164": (1,), "role": (None, 1), "is_backup": (None, 1, "false")}
_WRONG_TEAM = {"user_id": (None, 1, "not-a-uuid"), "display_name": (1,), "contact_email": (1,),
               "contact_phone_e164": (1,), "crisis_contact_consent": (None, 1, "true"),
               "clinicians": (None, {}, "nobody")}


def _broken(row: dict, wrong: dict) -> list[dict]:
    """``row`` with each field missing, then with each of its wrong values."""
    assert wrong.keys() == row.keys()
    return [{k: v for k, v in row.items() if k != field} for field in row] + [
        {**row, field: value} for field, values in wrong.items() for value in values]


def test_notification_user_contracts_refuse_every_missing_or_mistyped_field() -> None:
    """A schema that is loosened anywhere would let the provider (WS-14.12) go green on a body the client refuses."""
    for row in [*_broken(CLINICIAN, _WRONG_CLINICIAN), None, "nobody"]:
        assert _errors("on-call", {"clinicians": [row]}), row
        assert _errors("care-team", _team(C1, clinicians=[row])), row
    for body in ([], {}, {"clinicians": None}, {"clinicians": {}}):
        assert _errors("on-call", body), body
    # Null identity, so that only the broken field can be refused and not the consent rule.
    for body in [*_broken(_team(C1, **_NULL_IDENTITY), _WRONG_TEAM), []]:
        assert _errors("care-team", body), body


def test_care_team_contract_forbids_identity_without_consent() -> None:
    assert _errors("care-team", _team(C1)) == []
    assert _errors("care-team", _team(C1, crisis_contact_consent=False, **_NULL_IDENTITY)) == []
    for field in _NULL_IDENTITY:
        leaked = {**_NULL_IDENTITY, field: "x"}
        assert _errors("care-team", _team(C1, crisis_contact_consent=False, **leaked)), field


@pytest.mark.parametrize("consent", [True, False])
async def test_mvp_011_the_client_reads_null_identity_as_the_contract_allows(consent: bool) -> None:
    """Null identity is required without consent and legal with it; either way the clinicians must be paged."""
    body = _team(C1, crisis_contact_consent=consent, **_NULL_IDENTITY)
    assert _errors("care-team", body) == []
    team = await _client(lambda r: httpx.Response(200, json=body)).care_team(C1)
    assert (team.display_name, team.contact_email, team.contact_phone_e164) == (None, None, None)
    assert (team.crisis_contact_consent, [c.user_id for c in team.clinicians]) == (consent, [C1])


@pytest.mark.parametrize("field", _NULL_IDENTITY)
async def test_mvp_011_one_null_identity_field_keeps_the_others(field: str) -> None:
    body = _team(C1, **{field: None})
    assert _errors("care-team", body) == []
    team = await _client(lambda r: httpx.Response(200, json=body)).care_team(C1)
    assert {name: getattr(team, name) for name in _NULL_IDENTITY} == {name: body[name] for name in _NULL_IDENTITY}


async def test_mvp_011_the_client_reads_the_loosest_body_the_contract_allows() -> None:
    """A client stricter than its contract pages nobody while the provider's contract test stays green."""
    user = UUID("11111111-1111-1111-1111-111111111111")  # the contract pins the format, not the version
    row = {"user_id": str(user), "display_name": "", "email": "", "phone_e164": None, "role": "", "is_backup": True,
           "added_later": 1}
    roster = {"clinicians": [CLINICIAN, row], "added_later": 1}
    team = _team(user, display_name="", contact_email="", contact_phone_e164="", clinicians=[row], added_later=1)
    unassigned = _team(user, clinicians=[])
    assert _errors("on-call", roster) == _errors("care-team", team) == _errors("care-team", unassigned) == []
    on_call = await _client(lambda r: httpx.Response(200, json=roster)).on_call()
    assert [c.user_id for c in on_call] == [C1, user]
    assigned = await _client(lambda r: httpx.Response(200, json=team)).care_team(user)
    assert [c.user_id for c in assigned.clinicians] == [user]
    assert (await _client(lambda r: httpx.Response(200, json=unassigned)).care_team(user)).clinicians == ()


def test_unknown_user_contract_pins_the_code_and_its_own_never_seeded_id() -> None:
    assert _errors("care-team-unknown-user", {"code": "USER_NOT_FOUND"}) == []
    for body in ({"detail": "Not Found"}, {"code": "NOT_FOUND"}, {"code": None}, {}, []):
        assert _errors("care-team-unknown-user", body), body
    unknown = _contract("care-team-unknown-user")
    assert unknown.request.path == _contract("care-team").request.path
    assert unknown.request.path_example != _contract("care-team").request.path_example
    assert "never seed" in json.dumps(unknown.response.body_schema).lower()
