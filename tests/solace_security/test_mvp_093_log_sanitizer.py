"""MVP-093 / MVP-315 / MVP-316: the structlog PHI processor redacts free text, handles any value and never raises."""
from __future__ import annotations

import ast
import datetime as dt
import enum
import gc
import itertools
import json
import logging
import time
import traceback
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import asyncpg
import jinja2
import pytest
import structlog
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime.logging import configure_service_logging, redact_credentials
from solace_security import phi_protection
from solace_security.phi_protection import (
    PHIDetector,
    PHISanitizer,
    PHISettings,
    phi_sanitizer_processor,
)


def _p(**event):
    return phi_sanitizer_processor(None, "info", {"event": "evt", **event})


def test_mvp_093_free_text_values_are_redacted():
    out = _p(message="I'm going to take all my pills tonight", content="I want to end it all")
    assert "pills" not in str(out) and "end it all" not in str(out)
    assert out["message"].startswith("[REDACTED")


def test_mvp_093_nested_event_payload_is_redacted():
    out = _p(event_data={"trigger_indicators": ["I'm going to take all my pills tonight"],
                         "metadata": {"source_service": "diagnosis-service"}})
    assert "pills" not in str(out)


def test_mvp_093_prose_under_an_unknown_key_is_redacted():
    out = _p(note_for_dev="the patient said she wants to die soon")
    assert "wants to die" not in str(out)


def test_mvp_093_db_error_detail_redacted_but_class_kept():
    error = ('duplicate key value violates unique constraint "users_email_key" '
             "DETAIL: Key (display_name)=(Jane Roe) already exists.")
    out = _p(error=error)
    assert "Jane Roe" not in out["error"]
    assert "duplicate key value violates unique constraint" in out["error"]


def test_mvp_093_exception_objects_reduced_to_type():
    assert _p(exc_obj=ValueError("I want to die"))["exc_obj"] == "ValueError: [REDACTED]"


def test_mvp_093_traceback_messages_redacted_frames_kept():
    traceback = ('Traceback (most recent call last):\n  File "/app/src/x.py", line 10, in handler\n'
                 "    raise ValueError(msg)\nValueError: I want to die tonight")
    out = _p(exception=traceback)["exception"]
    assert 'File "/app/src/x.py", line 10, in handler' in out
    assert "die tonight" not in out and "ValueError: [REDACTED]" in out


def test_mvp_093_tuple_values_are_sanitized():
    assert "life" not in str(_p(items=("I want to end my life now",))["items"])


def test_mvp_093_identifiers_and_codes_untouched():
    out = _p(user_id="u-123", status_code=403, route="/api/v1/users/{user_id}", reason="rehydrate_failed",
             hint="Install portkey-ai: pip install portkey-ai")
    assert out == {"event": "evt", "user_id": "u-123", "status_code": 403, "route": "/api/v1/users/{user_id}",
                   "reason": "rehydrate_failed", "hint": "Install portkey-ai: pip install portkey-ai"}


def test_mvp_315_non_string_keys_do_not_raise_and_render():
    out = _p(by_level={1: "a"}, keyed={uuid.UUID(int=7): "s"}, rows=[{2: "z"}])
    assert out["by_level"] == {"1": "a"}
    assert out["rows"] == [{"2": "z"}]
    structlog.processors.JSONRenderer()(None, "info", out)


def test_mvp_315_processor_never_raises():
    class Boom:
        def __str__(self):
            raise RuntimeError("cannot render")

    assert _p(weird=Boom())["weird"] == "[REDACTED:unrenderable]"


def test_mvp_316_substring_keys_are_not_masked():
    out = _p(health_status="unhealthy", account_id="acc-9f", card_layout="grid")
    assert out == {"event": "evt", "health_status": "unhealthy", "account_id": "acc-9f", "card_layout": "grid"}
    assert PHISanitizer().sanitize_dict({"health_status": "unhealthy"}) == {"health_status": "unhealthy"}


def test_mvp_316_contact_keys_are_still_masked():
    out = _p(clinician_email="dr.smith@clinic.org", ip_address="10.1.2.3", fallback_email="x@y.org")
    assert "dr.smith" not in out["clinician_email"]
    assert "10.1.2.3" not in out["ip_address"]
    assert "x@y.org" not in out["fallback_email"]


# =========================================================================== the policy, in detail
# The controller's readiness section for WS-09.13 and the W0 bug round (A-1, A-2). All text below is
# synthetic.

PATIENT_TEXT = "Margaret can't stop crying"
PATIENT_WORDS = ("Margaret", "crying")
NAME = "Jane Roe"


def _assert_absent(text: str, *words: str) -> None:
    for word in words:
        assert word not in text, f"{word!r} reached the log output"


# --- keys ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["name", "display_name", "displayName", "api_key", "apiKey", "client_secret",
                                 "patient_name", "clinician_name", "emergency_contact_name"])
def test_identity_and_credential_keys_are_always_redacted(key):
    assert _p(**{key: "Jane"})[key] == "[REDACTED]"
    assert _p(**{key: 12345678})[key] == "[REDACTED]"
    assert _p(**{key: ["Jane", {"x": "Jane"}]})[key] == "[REDACTED]"
    assert _p(**{key: None})[key] is None


@pytest.mark.parametrize("key", ["pool_name", "service_name", "template_name", "total_tokens", "token_type",
                                 "access_token_minutes"])
def test_operational_names_and_token_counts_stay(key):
    assert _p(**{key: "alpha"})[key] == "alpha"


@pytest.mark.parametrize("key", ["emails", "phones", "clientEmail", "homePhone", "emailAddress", "phone2",
                                 "useremail", "ssn_last4", "MRN", "date-of-birth", "medical_record_number"])
def test_contact_keys_match_plurals_camel_case_and_joined_words(key):
    out = _p(**{key: "Zebediah"})[key]
    assert "ebedia" not in out
    assert "ebedia" not in PHISanitizer().sanitize_dict({key: "Zebediah"})[key]


@pytest.mark.parametrize("key", ["health_status", "account_id", "card_layout", "discard", "scoreboard",
                                 "unhealthy", "dobby", "sociable", "discard_number"])
def test_operational_keys_are_not_contact_keys(key):
    assert _p(**{key: "alpha"})[key] == "alpha"
    assert PHISanitizer().sanitize_dict({key: "alpha"}) == {key: "alpha"}


def test_a_contact_value_that_is_only_partly_a_pattern_is_masked_whole():
    out = _p(address="12 Oak Street, call 555-867-5309")["address"]
    _assert_absent(out, "Oak", "Street", "5309")


def test_contact_values_that_are_not_text_are_masked():
    out = _p(phone=5558675309, dob=dt.date(1990, 4, 17), email_count=3, email_enabled=True, phones=["Jane"])
    _assert_absent(str(out), "555867", "1990", "Jane")
    assert (out["email_count"], out["email_enabled"]) == (3, True)


class _State(enum.Enum):
    MA = "Boston"


_CONTACT_CONTAINERS = {
    "address": {"line1": "12 Main St", "city": "Boston", "zip": 2101, "verified": True},
    "home_address": [{"line1": "12 Main St", "geo": {"parts": [{"city": "Boston"}]}}],
    "patient_phone": {"home": 5558675309, "area": 555, "text": "boston", "extra": ("Boston", 555)},
    "email": {"user": "margaret", "error": "Boston", "exception": "BostonError", "status": "Boston"},
    "emails": ({"user": "margaret"}, ["margaret"]),
    "dob": [1985, 3, 14],
    "birth": {"year": 1985, "month": "March", "day": 14, "ratio": 19.85, "cost": Decimal("1985")},
    "contact_phone": {"state": _State.MA, "12 Main St": 1, "at": dt.time(19, 85 - 60)},
}
_CONTACT_WORDS = ("Main", "Boston", "boston", "2101", "555", "margaret", "1985", "March", "14", "19.85", "19:25")


@pytest.mark.parametrize("key", list(_CONTACT_CONTAINERS))
def test_everything_in_a_container_under_a_contact_key_is_masked(key):
    out = _p(**{key: _CONTACT_CONTAINERS[key]})
    _assert_absent(str(out), *_CONTACT_WORDS)
    assert phi_sanitizer_processor(None, "info", dict(out)) == out


def test_a_container_under_a_contact_key_keeps_its_shape():
    out = _p(address={"line1": "12 Main St", "verified": True, "unit": None, "name": "Jane", "more": [{"zip": 2101}]})
    assert out["address"] == {
        "line1": "1********t", "verified": True, "unit": None, "name": "[REDACTED]", "more": [{"zip": "2**1"}]}


@pytest.mark.parametrize("key", ["exception", "stack", "exc_info", "stack_info", "stack_trace", "traceback"])
def test_a_mapping_under_a_traceback_key_is_replaced(key):
    assert _p(**{key: {"exc_value": NAME, "line": 3}})[key] == "[REDACTED:dict items=2]"
    assert _p(**{key: [{"exc_value": NAME}, NAME]})[key] == ["[REDACTED:dict items=1]", "[REDACTED]"]


def test_sanitize_dict_coerces_its_keys():
    assert PHISanitizer().sanitize_dict({1: "a", None: {2: "b"}}) == {"1": "a", "None": {"2": "b"}}


def test_text_used_as_a_nested_key_is_masked():
    out = _p(scores={"I want to die": 1, "jane.doe@example.com": 2, ("Jane Roe",): 3, "low": 4})["scores"]
    _assert_absent(str(out), "want", "jane.doe", "Jane")
    assert sorted(out.values()) == [1, 2, 3, 4] and out["low"] == 4


# --- values --------------------------------------------------------------------------------------


class _Mood(enum.Enum):
    LOW = "low"


def test_plain_scalars_are_unchanged():
    values = {"count": 3, "ratio": 0.5, "ok": True, "nothing": None, "cost": Decimal("1.5"),
              "at": dt.datetime(2026, 12, 23, 10, 15), "ref": uuid.UUID(int=7), "mood": _Mood.LOW}
    assert _p(**values) == {"event": "evt", **values}


def test_bytes_sets_models_and_deep_structures():
    class Row(BaseModel):
        name: str
        step: str

    deep: Any = "Jane"
    for _ in range(phi_protection.MAX_DEPTH + 3):
        deep = {"a": deep}
    out = _p(blob=b"Jane", view=bytearray(b"Jane"), group=frozenset({"alpha"}), row=Row(name="Jane", step="one"), deep=deep)
    _assert_absent(str(out), "Jane")
    assert out["blob"] == out["view"] == "[REDACTED:bytes len=4]"
    assert out["group"] == ["alpha"] and out["row"] == {"name": "[REDACTED]", "step": "one"}
    assert "[REDACTED:depth]" in str(out["deep"])


def test_a_self_referencing_value_ends():
    loop: dict[str, Any] = {}
    loop["me"] = loop
    assert "[REDACTED:depth]" in str(_p(loop=loop)["loop"])


@pytest.mark.parametrize("value", [KeyError(NAME), ValueError(NAME), ExceptionGroup(NAME, [ValueError(NAME)])])
@pytest.mark.parametrize("key", ["problem", "error", "message", "hint", "event"])
def test_a_short_name_in_an_exception_never_shows(key, value):
    assert phi_sanitizer_processor(None, "info", {"event": "evt", key: value})[key] == f"{type(value).__name__}: [REDACTED]"


@pytest.mark.parametrize("key", ["problem", "error", "event"])
def test_a_short_name_in_the_repr_of_an_exception_never_shows(key):
    _assert_absent(str(phi_sanitizer_processor(None, "info", {"event": "evt", key: repr(KeyError(NAME))})), "Jane")


@pytest.mark.parametrize("text", ["{'n':'Jane'}", '{"n":"Jane"}', "Patient(n='Jane')", "b'Jane'", "<Record n='Jane'>",
                                  "said 'Jane", "\"Jane said \"hi\" x\""])
def test_quoted_parts_under_error_and_unknown_keys_are_redacted(text):
    out = _p(error=text, holder=text)
    _assert_absent(str(out), "Jane")


def test_error_text_is_cut_to_300_characters():
    assert _p(error="refused " * 100)["error"] == ("refused " * 100)[:300]


def test_an_apostrophe_is_not_a_quote():
    assert _p(error="can't connect to db")["error"] == "can't connect to db"


def test_prose_is_recognised_without_spaces():
    out = _p(url="/find?q=I+want+to+die", link="/find?q=I%20want%20to%20die", said="\u6211\u60f3\u7ed3\u675f\u751f\u547d")
    assert all(out[key].startswith("[REDACTED:free_text") for key in ("url", "link", "said"))


def test_nested_safe_keys_do_not_open_a_way_for_prose():
    _assert_absent(str(_p(record={"event": "she wants to die soon", "version": 3})), "die")


def test_free_text_containers_are_replaced_and_codes_are_kept():
    out = _p(data={"Jane": 1}, history=["insomnia", "panic"], reason="no_redis_url", detail="555-867-5309")
    assert out["data"] == "[REDACTED:dict items=1]" and out["history"] == "[REDACTED:list items=2]"
    assert out["reason"] == "no_redis_url" and out["detail"] == "******5309"


@pytest.mark.parametrize("key", sorted(phi_protection.FREE_TEXT_KEYS))
def test_a_path_is_a_code_only_under_loc(key):
    out = _p(**{key: "/margaret-hollis"})[key]
    assert out == ("/margaret-hollis" if key == "loc" else "[REDACTED:free_text len=16]")


def test_the_policy_is_the_one_that_was_agreed():
    # The sets of the brief; "ctx", "loc" and "errors" come from bug round A-1, "stack_trace" and
    # "traceback" from the first review.
    assert phi_protection.SAFE_KEYS == set(
        "event level log_level timestamp logger logger_name service service_name method route path status "
        "status_code request_id correlation_id turn_id trace_id span_id duration_ms hint func_name lineno module "
        "event_type template template_id topic group_id consumer_group pool_name environment version reason_code "
        "error_type error_code violations missing fields checks".split())
    assert phi_protection.ALWAYS_REDACT_KEYS == set(
        "display_name name full_name first_name last_name bio password token access_token refresh_token "
        "authorization api_key secret".split())
    assert phi_protection.FREE_TEXT_KEYS == set(
        "message msg content text body payload prompt response completion transcript query notes summary reason "
        "description input output user_message event_data raw data context history messages detail details args "
        "kwargs trigger_indicators evidence risk_factors symptoms diagnosis escalation_reason ctx loc errors".split())
    assert phi_protection.ERROR_KEYS == {"error", "error_message", "err", "exc"}
    assert phi_protection.TRACEBACK_KEYS == {
        "exception", "exc_info", "stack", "stack_info", "stack_trace", "traceback"}
    assert phi_protection.SENSITIVE_KEY_TOKENS == {
        "ssn", "social", "phone", "email", "address", "dob", "birth", "birthdate", "mrn"}
    assert (phi_protection.PROSE_MIN_WORDS, phi_protection.MAX_DEPTH) == (4, 8)


def test_every_key_of_the_policy_has_its_effect():
    for key in phi_protection.ALWAYS_REDACT_KEYS:
        assert _p(**{key: "alpha"})[key] == "[REDACTED]", key
    for key in phi_protection.FREE_TEXT_KEYS:
        assert _p(**{key: NAME})[key] == "[REDACTED:free_text len=8]", key
    for key in phi_protection.ERROR_KEYS:
        assert _p(**{key: f"refused by the '{NAME}' host today"})[key] == "refused by the [REDACTED] host today", key
    for key in phi_protection.SAFE_KEYS - {"event"}:
        assert _p(**{key: "set the value before the start"})[key] == "set the value before the start", key
    for key in phi_protection.TRACEBACK_KEYS:
        assert _p(**{key: f"ValueError: {NAME}"})[key] == "ValueError: [REDACTED]", key


def test_the_input_value_of_an_error_is_redacted_without_quotes():
    out = _p(error="bad field [type=int_type, input_value=12345, input_type=int]")["error"]
    assert out == "bad field [type=int_type, input_value=[REDACTED], input_type=int]"


def test_four_words_are_prose_and_three_are_not():
    out = _p(first="alpha beta gamma", second="alpha beta gamma delta")
    assert (out["first"], out["second"]) == ("alpha beta gamma", "[REDACTED:free_text len=22]")


def test_eight_levels_are_rendered_and_no_more():
    deep: Any = "alpha"
    for _ in range(9):
        deep = {"a": deep}
    out = json.dumps(_p(deep=deep["a"])["deep"])
    assert out.count('"a"') == 8 and "alpha" in out
    out = json.dumps(_p(deep=deep)["deep"])
    assert out.count('"a"') == 8 and "[REDACTED:depth]" in out and "alpha" not in out


def test_detail_keeps_its_structure_but_no_text():
    out = _p(detail={"code": "slot_taken", "why": "Jane Roe", "name": "jane", "more": [{"note": "Jane R"}]})["detail"]
    _assert_absent(str(out).lower(), "jane")
    assert out["code"] == "slot_taken"


@pytest.mark.parametrize("event", ["audit_config_refused", "event_plane_config_refused", "phi_codec_config_refused"])
def test_the_two_fixed_start_up_reasons_stay_readable(event):
    reason = "KAFKA_BOOTSTRAP_SERVERS is not set; set it before the start"
    assert phi_sanitizer_processor(None, "error", {"event": event, "reason": reason})["reason"] == reason
    assert _p(reason=reason)["reason"].startswith("[REDACTED:free_text")
    assert "pills" not in str(_p(nested={"event": event, "reason": "take all my pills tonight"}))


def test_violations_and_hints_stay_readable():
    violations = ["AUTH_SECRET_KEY is shorter than 32 characters", "REDIS_URL uses the dev default"]
    hint = "Set AUTH_SECRET_KEY; calls to other services fail without it"
    assert _p(violations=violations, hint=hint) == {"event": "evt", "violations": violations, "hint": hint}


@pytest.mark.parametrize("text", ["[withheld: I want to die]", "[REDACTED] I want to die tonight",
                                  "[REDACTED: Jane]", "1 validation error for Age and I want to die"])
def test_a_text_that_imitates_a_placeholder_is_not_kept(text):
    _assert_absent(str(_p(message=text)), "die", "Jane")


# --- database and validation text (A-1, A-2) -----------------------------------------------------


def _unique_violation() -> asyncpg.PostgresError:
    return asyncpg.PostgresError.new({
        "S": "ERROR", "V": "ERROR", "C": "23505",
        "M": 'duplicate key value violates unique constraint "users_name_key"',
        "D": f"Key (display_name)=({NAME}) already exists."}, query="insert")


def _data_error() -> asyncpg.PostgresError:
    return asyncpg.PostgresError.new({
        "S": "ERROR", "V": "ERROR", "C": "22P02",
        "M": f'invalid input syntax for type uuid: "{NAME}"',
        "W": f"unnamed portal parameter $1 = '{NAME}'"}, query="select")


@pytest.mark.parametrize("make", [_unique_violation, _data_error])
@pytest.mark.parametrize("key", ["event", "error", "hint", "problem", "message"])
def test_database_error_text_never_shows_the_row(key, make):
    out = phi_sanitizer_processor(None, "error", {"event": "evt", key: f"save failed: {make()}"})
    _assert_absent(str(out), "Jane", "Roe")


@pytest.mark.parametrize("tail", [f"CONTEXT:  COPY t, line 1: {NAME}", f"QUERY:  SELECT {NAME}",
                                  f"Failing row contains (1, {NAME}).", f"Key (display_name)=({NAME}) already exists.",
                                  f"exception=KeyError({NAME})>", f"Value error, {NAME}", f"Assertion failed, {NAME}"])
def test_the_event_text_is_cut_at_a_marker(tail):
    out = _event(f"save failed: {tail}")
    _assert_absent(out, "Jane")
    assert out.startswith("save failed: ") and "[REDACTED]" in out


def _event(text: str) -> str:
    return phi_sanitizer_processor(None, "info", {"event": text})["event"]


class _HiddenInput(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    mood: str

    @field_validator("mood")
    @classmethod
    def known_mood(cls, value: str) -> str:
        raise ValueError(f"unknown mood: {value}")


class _Outcome(BaseModel):
    errors: list[dict[str, Any]]


def _hidden_error() -> ValidationError:
    try:
        _HiddenInput(mood=PATIENT_TEXT)
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")  # pragma: no cover


def _hidden_errors() -> list[dict[str, Any]]:
    return _hidden_error().errors()


def _emit(via: str, event: str, **values: Any) -> None:
    if via == "structlog":
        structlog.get_logger("svc").warning(event, **values)
    else:
        logging.getLogger("svc").warning("%s %s", event, " ".join(str(v) for v in values.values()))


@pytest.fixture
def chain(capsys) -> Iterator[Any]:
    """The production chain, with structlog and the stdlib loggers put back afterwards."""
    saved = structlog.get_config()
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    structlog.contextvars.clear_contextvars()
    configure_service_logging(ServiceRuntimeSpec(service_name="safety-service", environment="production"))
    capsys.readouterr()

    def _output() -> tuple[str, list[dict[str, Any]]]:
        captured = capsys.readouterr()
        return captured.out + captured.err, [json.loads(line) for line in captured.out.splitlines()]

    yield _output
    structlog.configure(**saved)
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
    root.setLevel(level)
    logging.captureWarnings(False)


@pytest.mark.parametrize("via", ["structlog", "stdlib"])
@pytest.mark.parametrize("shape", ["error_dict", "msg", "ctx", "model_repr", "model", "text", "error_text"])
def test_a1_validation_input_never_reaches_a_line(chain, via, shape):
    error = _hidden_errors()[0]
    values = {
        "error_dict": error,
        "msg": {"why": error["msg"]},
        "ctx": {"ctx": error["ctx"]},
        "model_repr": {"outcome": repr(_Outcome(errors=[{k: v for k, v in error.items() if k != "input"}]))},
        "model": {"outcome": _Outcome(errors=[{"type": "custom", "loc": ("mood",), "msg": PATIENT_TEXT}])},
        "text": {"detail": str(_hidden_error())},
        "error_text": {"error": str(_hidden_error())},
    }[shape]
    _emit(via, "checkin rejected", **values)
    text, lines = chain()
    _assert_absent(text, *PATIENT_WORDS)
    assert len(lines) == 1 and lines[0]["event"].startswith("checkin rejected")


def test_a1_a_one_word_input_in_a_spread_error_dict_is_redacted(chain):
    structlog.get_logger("svc").warning(
        "checkin_rejected", type="literal_error", loc=("body", "margaret_hollis"), msg="hollis", input="margaret", ctx={"x": "margaret"})
    text, [line] = chain()
    _assert_absent(text, "margaret", "hollis")
    assert line["type"] == "literal_error"


def test_a1_text_of_hidden_input_models_keeps_its_title(chain):
    structlog.get_logger("svc").warning(f"row rejected: {_hidden_error()}", detail=str(_hidden_error()))
    _, [line] = chain()
    assert line["event"] == "row rejected: 1 validation error for _HiddenInput"
    assert line["detail"] == "1 validation error for _HiddenInput"


@pytest.mark.parametrize("via", ["structlog", "stdlib"])
@pytest.mark.parametrize("make", [_unique_violation, _data_error])
def test_a2_database_errors_never_show_the_row(chain, via, make):
    error = make()
    _emit(via, "save failed", error=error)
    _emit(via, "save failed", error=str(error))
    try:
        raise error
    except asyncpg.PostgresError:
        if via == "structlog":
            structlog.get_logger("svc").exception("save_failed")
        else:
            logging.getLogger("svc").exception("save failed")
    text, lines = chain()
    _assert_absent(text, "Jane", "Roe")
    assert len(lines) == 3 and "in test_a2_database_errors_never_show_the_row" in lines[2]["exception"]


def test_a2_an_unretrieved_task_does_not_quote_its_exception(chain):
    import asyncio

    async def scenario() -> None:
        async def fail() -> None:
            raise KeyError(NAME)

        task = asyncio.get_running_loop().create_task(fail())
        await asyncio.sleep(0.01)
        del task
        gc.collect()

    asyncio.run(scenario())
    text, lines = chain()
    _assert_absent(text, "Jane")
    assert any(line["event"].startswith("Task exception was never retrieved") for line in lines)


@dataclass
class _Row:
    label: str


def test_the_chain_applies_the_value_rules(chain):
    at = dt.datetime(2026, 12, 23, 10, 15)
    ref = uuid.UUID("3f2b8c1e-5d4a-4b6f-9a7c-0e1d2c3b4a5f")
    structlog.get_logger("svc").warning(
        "values", problem=KeyError(NAME), error=ValueError(NAME), ref=ref, at=at, cost=Decimal("1.5"),
        mood=_Mood.LOW, born=dt.date(1990, 4, 17), blob=b"Jane", row=_Row(NAME), by_ref={ref: 1})
    text, [line] = chain()
    _assert_absent(text, "Jane", "1990")
    assert (line["problem"], line["error"]) == ("KeyError: [REDACTED]", "ValueError: [REDACTED]")
    assert (line["ref"], line["at"], line["cost"], line["mood"]) == (str(ref), at.isoformat(), "1.5", "low")
    assert line["blob"] == "[REDACTED:bytes len=4]" and line["by_ref"] == {str(ref): 1}


@pytest.mark.parametrize("key", list(_CONTACT_CONTAINERS))
def test_the_chain_masks_containers_under_contact_keys(chain, key):
    structlog.get_logger("svc").warning("profile_updated", **{key: _CONTACT_CONTAINERS[key]})
    _, [line] = chain()
    _assert_absent(json.dumps(line[key]), *_CONTACT_WORDS)


def test_the_chain_replaces_mappings_under_traceback_keys(chain):
    structlog.get_logger("svc").warning("failed", exception={"value": NAME}, stack=[{"exc_value": NAME}])
    text, [line] = chain()
    _assert_absent(text, "Jane")
    assert (line["exception"], line["stack"]) == ("[REDACTED:dict items=1]", ["[REDACTED:dict items=1]"])


def _function_local_class() -> type[Exception]:
    class NotFound(Exception):
        pass

    return NotFound


def _named(qualname: str) -> type[Exception]:
    return type("E", (Exception,), {"__qualname__": qualname})


@pytest.mark.parametrize("make", [_function_local_class, lambda: _named("f.<locals>.<lambda>.<locals>.E"),
                                  lambda: _named("Box[int]"), lambda: _named("an odd name"), lambda: _named("\u00c9chec")])
def test_every_message_line_of_any_exception_class_is_redacted(chain, make):
    error = make()("patient\nMargaret\nHollis: overdose tonight\n    wants\n  File is lost\nJane")
    try:
        raise error
    except Exception:
        structlog.get_logger("svc").exception("x1")
    _, [line] = chain()
    _assert_absent(line["exception"], "patient", "Margaret", "Hollis", "overdose", "wants", "File is lost", "Jane")
    assert line["exception"].endswith("[REDACTED]") and "raise error" in line["exception"]


def test_a_function_local_class_keeps_its_name(chain):
    try:
        raise _function_local_class()(NAME)
    except Exception:
        structlog.get_logger("svc").exception("x1")
    _, [line] = chain()
    assert line["exception"].endswith("._function_local_class.<locals>.NotFound: [REDACTED]")


def test_the_text_that_a_syntax_error_quotes_is_redacted(chain):
    text = "I want to die tonight"
    try:
        ast.literal_eval(text)
    except SyntaxError:
        structlog.get_logger("svc").exception("parse_failed")
    _, [line] = chain()
    _assert_absent(line["exception"], "want", "die")
    assert '  File "<unknown>", line 1\n' in line["exception"]
    assert "in literal_eval" in line["exception"] and "SyntaxError: [REDACTED]" in line["exception"]


def test_a_leaked_connection_still_shows_where_it_was_acquired(chain):
    frames = "".join(traceback.format_stack())
    structlog.get_logger("svc").warning("potential_connection_leak", stack_trace=frames)
    _, [line] = chain()
    assert line["stack_trace"] == frames


def test_the_chain_survives_a_self_referencing_value(chain):
    loop: list[Any] = []
    loop.append(loop)
    structlog.get_logger("svc").warning("loop", items=loop)
    _, [line] = chain()
    assert "[REDACTED:depth]" in str(line["items"])


# --- tracebacks ----------------------------------------------------------------------------------


def _group_traceback() -> str:
    message = f"{NAME}\n{NAME} again\n\n  File is lost\nNote: {NAME}"

    def dive(depth: int) -> None:
        if depth:
            dive(depth - 1)
        raise ValueError(message)

    try:
        try:
            dive(20)
        except ValueError as exc:
            exc.add_note(NAME)
            raise ExceptionGroup(NAME, [exc, KeyError(NAME)]) from exc
    except ExceptionGroup:
        return traceback.format_exc()


@pytest.mark.parametrize("key", ["exception", "stack", "exc_info"])
def test_a_grouped_traceback_keeps_frames_and_loses_every_message_line(key):
    raw = _group_traceback()
    out = phi_sanitizer_processor(None, "error", {"event": "evt", key: raw})[key]
    _assert_absent(out, "Jane", "Roe", "File is lost")
    for kept in ("The above exception was the direct cause of the following exception:",
                 "  + Exception Group Traceback (most recent call last):", "[Previous line repeated",
                 "    | Traceback (most recent call last):", "+---------------- 2 ----------------",
                 "dive(depth - 1)", "    | ValueError: [REDACTED]", "    | KeyError: [REDACTED]"):
        assert kept in out, kept
    frames = [line for line in raw.splitlines() if ", line " in line]
    assert [line for line in out.splitlines() if ", line " in line] == frames


def test_a_traceback_in_the_event_text_keeps_only_an_unquoted_first_line():
    # Starlette's lifespan failure arrives as the event itself, and its reason must stay readable.
    frame = '  File "/app/x.py", line 3, in f\n    raise RuntimeError(reason)\n'
    text = f"Traceback (most recent call last):\n{frame}"
    assert _event(f"{text}RuntimeError: startup step failed\n{NAME}") == (
        f"{text}RuntimeError: startup step failed\n[REDACTED]")
    assert _event(f"load of 'x' failed: {text}KeyError: '{NAME}'") == (
        f"load of 'x' failed: {text}KeyError: [REDACTED]")


def test_caret_lines_and_the_stack_header_are_kept():
    text = ('Stack (most recent call last):\n  File "/app/x.py", line 3, in <module>\n    a = b / c\n        ~~^~~\n'
            "ZeroDivisionError: Jane")
    assert _p(stack=text)["stack"] == text.replace("Jane", "[REDACTED]")


def test_a_message_that_imitates_a_frame_is_redacted():
    text = ('Traceback (most recent call last):\n  File "/app/x.py", line 3, in f\n    g()\nValueError: a\n'
            f'  File "{NAME}", line 1, in f\n    {NAME}\n{NAME}: x\nJane')
    _assert_absent(_p(exception=text)["exception"], "Jane")


def test_a_syntax_error_with_text_of_several_lines_is_redacted():
    try:
        raise SyntaxError("bad", ("<text>", 1, 1, "\n".join(["Jane", "Margaret", "Hollis: x", "    Roe"])))
    except SyntaxError:
        raw = "\n".join(line for line in traceback.format_exc().split("\n") if "raise" not in line)
    assert "\nMargaret\nHollis: x\n" in raw
    out = _p(exception=raw)["exception"]
    _assert_absent(out, "Jane", "Margaret", "Hollis", "Roe")
    assert out.endswith("SyntaxError: [REDACTED]\n")


def test_a_line_that_is_no_frame_does_not_open_the_next_one():
    head = 'Traceback (most recent call last):\n  File "/app/x.py", line 3, in f\n'
    _assert_absent(_p(exception=f"{head}  {NAME}\n    {NAME}\nValueError: {NAME}")["exception"], "Jane")


def test_frames_without_a_header_are_kept_only_at_the_start():
    frame = '  File "/app/x.py", line 3, in f\n    g()\n'
    assert _p(stack_trace=frame * 2)["stack_trace"] == frame * 2
    _assert_absent(_p(stack_trace=f'{NAME}\n  File "{NAME}", line 1, in f\n    {NAME}')["stack_trace"], "Jane")


@pytest.mark.parametrize("text", [NAME, "Jane", f"Jane: {NAME}", f"    {NAME}", f"ValueError: {NAME}"])
def test_text_under_a_traceback_key_that_is_no_traceback_is_redacted(text):
    _assert_absent(_p(exception=text)["exception"], "Jane")


def test_a_traceback_message_with_other_line_breaks_is_redacted():
    text = f'Traceback (most recent call last):\n  File "/x.py", line 3, in f\nValueError: a\r{NAME}\u2028{NAME}'
    _assert_absent(_p(exception=text)["exception"], "Jane")


def _template_traceback() -> str:
    """What a template that fails while it is rendered gives (notification-service renders some)."""

    def fail() -> None:
        raise RuntimeError(NAME)

    try:
        jinja2.Template("Hello\n{% block body %}{{ fail() }}{% endblock %}").render(fail=fail)
    except RuntimeError:
        return traceback.format_exc()
    raise AssertionError("the template did not fail")


@pytest.mark.parametrize("key", ["exception", "event"])
def test_a_template_traceback_keeps_every_frame(key):
    raw = _template_traceback()
    assert 'line 2, in top-level template code\n' in raw and "line 2, in block 'body'\n" in raw
    assert _p(**{key: raw})[key] == raw.replace(NAME, "[REDACTED]" if key == "exception" else NAME)


@pytest.mark.parametrize("name", ["Jane Roe", "block 'Jane Roe'", "block 'a' Jane", "top-level template code Jane"])
def test_a_frame_name_of_other_words_is_redacted(name):
    text = f'Traceback (most recent call last):\n  File "<template>", line 2, in {name}\nValueError: x'
    assert _p(exception=text)["exception"] == "Traceback (most recent call last):\n[REDACTED]\nValueError: [REDACTED]"


# --- never raises, never leaks when it fails -----------------------------------------------------


def _break(monkeypatch: pytest.MonkeyPatch) -> None:
    def _explode(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(NAME)

    monkeypatch.setattr(PHISanitizer, "sanitize_string", _explode)
    monkeypatch.setattr(PHIDetector, "detect", _explode)


def test_an_internal_error_gives_a_fixed_line(monkeypatch):
    _break(monkeypatch)
    for event, shown in (("save_failed", "save_failed"), ("Jane Roe wants help", "log_event"),
                         ("555-867-5309", "log_event"), ("a1234567", "log_event"), (KeyError(NAME), "log_event")):
        out = phi_sanitizer_processor(None, "error", {"event": event, "who": NAME})
        assert out == {"event": shown, "sanitizer_error": "RuntimeError"}


def test_bad_settings_still_fail_when_the_sanitizer_is_built(monkeypatch):
    monkeypatch.setattr(phi_protection, "_structlog_sanitizer", None)
    monkeypatch.setenv("PHI_PARTIAL_MASK_VISIBLE", "5")
    with pytest.raises(ValidationError):
        phi_sanitizer_processor(None, "info", {"event": "evt"})


def test_values_that_cannot_be_read_do_not_lose_the_line():
    class BadMapping(dict):  # type: ignore[type-arg]
        def items(self) -> Any:
            raise RuntimeError(NAME)

    class BadKey:
        def __str__(self) -> str:
            raise RuntimeError(NAME)

    out = _p(bad=BadMapping(a=1), keys={BadKey(): 1}, code=7)
    assert out == {"event": "evt", "bad": "[REDACTED:unrenderable]", "keys": {"[key]": 1}, "code": 7}


# --- applying it twice changes nothing, and it is quick ------------------------------------------


_KEYS = ("event", "hint", "message", "detail", "errors", "error", "exception", "email", "name", "custom", "loc")
_TEXTS = (
    PATIENT_TEXT, NAME, "rehydrate_failed", "555-867-5309", "call +44 20 7946 0123 now please", "123-45-6789",
    "jane.doe@example.com", "KeyError('Jane Roe')", "Value error, Jane", "1 validation error for Age\nage\n  x",
    "2 validation errors:", "[withheld: text quoting validation input]", 'x "a" DETAIL:  Key (a)=(b)',
    "ValueError: [REDACTED]", "x" * 299 + " 1234567890 and more", "ab", "", "/api/v1", "555 867 5309 " * 40,
)


@pytest.mark.parametrize("key", _KEYS)
def test_sanitizing_twice_changes_nothing(key):
    for value in (*_TEXTS, _group_traceback(), list(_TEXTS), {"a": list(_TEXTS), "message": NAME}, KeyError(NAME),
                  _template_traceback(), b"Jane", [[b"Jane"], {"line1": NAME, "zip": 2101}]):
        once = phi_sanitizer_processor(None, "info", {"event": "evt", key: value})
        assert phi_sanitizer_processor(None, "info", dict(once)) == once, value


_TRACEBACK_LINES = (
    "Traceback (most recent call last):", '  File "/a.py", line 3, in f', '  File "/a.py", line None, in f',
    '  File "<text>", line 1', "    g()", "    ~^~", "  Jane x", "", "ValueError: Jane Roe", "Jane Roe was here",
    "During handling of the above exception, another exception occurred:", "  [Previous line repeated 3 more times]",
    "  +-+---------------- 1 ----------------", "    | Traceback (most recent call last):",
    '    |   File "/a.py", line 3, in f', "    |   Jane x", "    | Jane Roe",
)


@pytest.mark.parametrize("key", ["exception", "event"])
def test_a_second_pass_keeps_any_sequence_of_traceback_lines(key):
    changed = []
    for lines in itertools.product(_TRACEBACK_LINES, repeat=3):
        once = _p(**{key: "\n".join((_TRACEBACK_LINES[0], *lines))})
        if _p(**once) != once:
            changed.append(lines)
    assert not changed, f"{len(changed)}, first: {changed[0]}"


def test_an_unknown_frame_line_does_not_cost_the_later_frames_on_a_second_pass():
    raw = ('Traceback (most recent call last):\n  File "/a.py", line None, in f\n'
           f'  File "/b.py", line 7, in g\n    h()\nRuntimeError: {NAME}\n{NAME}')
    once = _p(exception=raw)
    assert once["exception"] == ('Traceback (most recent call last):\n[REDACTED]\n  File "/b.py", line 7, in g\n    h()\n'
                                 "RuntimeError: [REDACTED]\n[REDACTED]")
    assert _p(**once) == once


_BIG = {
    "words": "I want to go home. " * 3450, "one-word": "a" * 65536, "quotes": "'" * 65536, "escaped-quotes": "\\'" * 32768,
    "backslashes": "\\" * 65536, "digits": "7" * 65536, "newlines": "\n" * 65536, "frames": '  File "/x.py", line 1, in f\n    g()\n' * 1700,
    "names": "Jane: a\n" * 8192, "pipes": "| " * 32768, "errors": "aError" * 10922, "invalid": "invalid input syntax " * 3120,
    "carets": "~^" * 32768, "spaces": " " * 65536, "plus": "+" * 65536, "key": "Key (" * 13107,
    "stars": "*" * 65535 + "x", "star-pairs": "* " * 32768,
}


@pytest.mark.parametrize("key", _KEYS)
@pytest.mark.parametrize("shape", list(_BIG))
def test_a_64_kb_value_is_sanitized_quickly(key, shape):
    text = _BIG[shape]
    if key in ("exception", "event") and shape in ("frames", "names"):
        text = "Traceback (most recent call last):\n" + text
    elapsed = float("inf")
    for _ in range(3):  # CPU time, best of three: other work on the machine must not fail this
        started = time.process_time()
        phi_sanitizer_processor(None, "info", {"event": "evt", key: text})
        elapsed = min(elapsed, time.process_time() - started)
        if elapsed < 0.5:
            break
    assert elapsed < 0.5, f"{elapsed:.2f} s"


def test_masking_settings_still_apply():
    quiet = PHISanitizer(PHIDetector(PHISettings(log_detections=False, partial_mask_visible=0)))
    out = phi_protection.LogEventSanitizer(quiet).sanitize_event({"event": "call 555-867-5309", "phone": "555-867-5309"})
    assert out == {"event": "call **********", "phone": "**********"}


_MANY_KEYS = {
    "quoted": lambda i: f"a '{i}", "prose": lambda i: f"a b c d{i}", "address": lambda i: f"10.{i >> 8}.{i & 255}.1",
    "plain": lambda i: f"key_{i}", "numbered": lambda i: f"[key]#{i}" if i % 2 else f"a '{i}",
}


@pytest.mark.parametrize("shape", list(_MANY_KEYS))
def test_a_mapping_of_many_keys_is_sanitized_quickly(chain, shape):  # chain: it loads the key patterns
    # 6000 keys, about 80 KB. Counting from the start for each masked key took 3 s and more.
    rows = {_MANY_KEYS[shape](i): i for i in range(6000)}
    elapsed = float("inf")
    for _ in range(3):
        started = time.process_time()
        redacted = redact_credentials(None, "info", {"event": "evt", "rows": rows})
        out = phi_sanitizer_processor(None, "info", redacted)
        elapsed = min(elapsed, time.process_time() - started)
        if elapsed < 1:
            break
    assert sorted(out["rows"].values()) == list(range(6000))
    assert elapsed < 1, f"{elapsed:.2f} s"


@pytest.mark.parametrize("step", [redact_credentials, phi_sanitizer_processor])
def test_masked_keys_are_numbered_and_never_replace_another(step, chain):
    rows = {"[key]#3": "a", "10.0.0.1": "b", "10.0.0.2": "c", "10.0.0.3": "d", "[key]#2": "e"}
    out = step(None, "info", {"event": "evt", "rows": rows})["rows"]
    assert out == {"[key]#3": "a", "[key]": "b", "[key]#2": "c", "[key]#4": "d", "[key]#2#2": "e"}
