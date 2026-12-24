"""MVP-189 (absorbs MVP-313): UUIDs are never partially masked by the PHI patterns."""
from __future__ import annotations

import json
import logging
import random
import re
import time
import uuid

import pytest
import structlog

from solace_infrastructure.runtime import ServiceRuntimeSpec, http
from solace_infrastructure.runtime import logging as runtime_logging
from solace_security.phi_protection import (
    DEFAULT_PATTERNS,
    PHIType,
    blank_uuids,
    mask_phi,
    phi_sanitizer_processor,
)

_REGISTER = "b1504008-d310-4e84-bacb-e41e216706e9"
# Synthetic ids whose groups look like a licence, a card and a health plan number.
_FLAGGED = (
    _REGISTER,
    "07296153-9086-4418-a5c3-1f2e3d4c5b6a",
    "12345678-1234-4123-8123-123456789012",
)


def _uuids(n):
    rng = random.Random(189)  # noqa: S311 - reproducible test ids, not a secret
    return [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in range(n)]


def _log(**fields):
    return phi_sanitizer_processor(None, "info", {"event": "e", **fields})


def test_mvp_189_20000_uuids_survive_the_log_processor():
    altered = [u for u in _uuids(20000) if _log(user_id=u)["user_id"] != u]
    assert altered == []


def test_mvp_189_uuids_inside_text_survive_mask_phi():
    assert [u for u in _uuids(5000) if u not in mask_phi(f"escalation {u} created")] == []


def test_mvp_189_register_examples():
    for value in (_REGISTER, "07296153-9086-4418-a5c3-1f2e3d4c5b6a"):
        assert _log(escalation_id=value)["escalation_id"] == value


def test_mvp_189_real_licence_and_plan_numbers_still_masked():
    assert "D1234567" not in mask_phi("licence D1234567 on file")
    assert "ABC123456789" not in mask_phi("plan ABC123456789")


def test_mvp_189_lower_case_licence_numbers_stay_masked():
    assert "d1234567" not in mask_phi("licence d1234567 on file")


@pytest.mark.parametrize("value", [u.upper() for u in _FLAGGED] + list(_FLAGGED))
@pytest.mark.parametrize(
    "key", ["user_id", "request_id", "error", "reason", "note", "exception", "email"]
)
def test_mvp_189_a_value_that_is_one_uuid_is_returned_unchanged(key, value):
    assert _log(**{key: value})[key] == value


@pytest.mark.parametrize("key", ["token", "password", "name"])
def test_mvp_189_a_uuid_under_a_secret_key_is_still_redacted(key):
    assert _log(**{key: _REGISTER})[key] == "[REDACTED]"


@pytest.mark.parametrize("uid", _FLAGGED)
@pytest.mark.parametrize(
    ("after", "masked"),
    [
        (" 555-867-5309", " ******5309"),
        (" +44 20 7946 0123", " ********0123"),
        ("+15558675309", "*******5309"),
        (" 4111 1111 1111 1111", " ************1111"),
        (" 123-45-6789", " ***-**-6789"),
    ],
)
def test_mvp_189_a_number_after_a_uuid_is_still_masked(uid, after, masked):
    assert mask_phi(f"id {uid}{after}") == f"id {uid}{masked}"


@pytest.mark.parametrize(
    "text",
    [
        f"{_REGISTER}@example.com",
        f"{_REGISTER}%40example.com",
        f"{_REGISTER}\\u0040example.com",
        f"{_REGISTER}.jane@example.com",
        f"jane.{_REGISTER}@example.com",
    ],
)
def test_mvp_189_a_uuid_in_an_email_address_is_masked(text):
    assert _REGISTER not in mask_phi(text)


@pytest.mark.parametrize(
    "text",
    [f"{before}{_REGISTER}" for before in ("a", "7", "_", "%", ".", "+", "-")]
    + [f"{_REGISTER}{after}" for after in ("a", "7", "_", "-", "@host", "%40host")],
)
def test_mvp_189_a_uuid_glued_to_its_neighbours_is_searched_like_any_text(text):
    assert blank_uuids(text) == text


@pytest.mark.parametrize(
    "text",
    [_REGISTER, f"id={_REGISTER}.", f"/users/{_REGISTER}/x", f"session:{_REGISTER}, then"],
)
def test_mvp_189_a_uuid_on_its_own_is_blanked_in_place(text):
    assert blank_uuids(text) == text.replace(_REGISTER, "\0" * len(_REGISTER))


@pytest.mark.parametrize("uid", _FLAGGED)
def test_mvp_189_a_uuid_as_a_dict_key_stays(uid):
    assert _log(by_id={uid: 1})["by_id"] == {uid: 1}


@pytest.fixture
def restored_logging():
    """Put structlog and stdlib logging back after a test that configures the service chain."""
    saved = structlog.get_config()
    names = ("", "uvicorn", "uvicorn.error", "uvicorn.access", "aiokafka", "asyncpg", "httpx",
             "httpcore", "solace_security.phi_protection")  # fmt: skip
    loggers = {
        name: (list(lg.handlers), lg.level, lg.propagate)
        for name in names
        for lg in [logging.getLogger(name)]
    }
    yield
    structlog.configure(**saved)
    for name, (handlers, level, propagate) in loggers.items():
        lg = logging.getLogger(name)
        lg.handlers[:] = handlers
        lg.setLevel(level)
        lg.propagate = propagate


@pytest.mark.parametrize("uid", _FLAGGED)
def test_mvp_189_a_uuid_key_and_value_pass_the_whole_log_chain(capsys, restored_logging, uid):
    runtime_logging.configure_service_logging(
        ServiceRuntimeSpec(service_name="safety-service", environment="production")
    )
    capsys.readouterr()
    structlog.get_logger("t").info("e", by_id={uid: uuid.UUID(uid)}, note=f"case {uid}")
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["by_id"] == {uid: uid}
    assert line["note"] == f"case {uid}"


@pytest.mark.parametrize("uid", [_REGISTER, _REGISTER.upper(), _FLAGGED[2]])
def test_mvp_189_an_inbound_uuid_turn_id_is_kept(uid):
    assert http._accept_or_mint(uid.encode()) == (uid, False)


def test_mvp_189_an_inbound_phi_like_id_is_still_replaced():
    value, replaced = http._accept_or_mint(b"555-867-5309")
    assert replaced and value != "555-867-5309"


# repr(), json.dumps and URLs end an escape in a letter or a digit that is no part of the text.
_ESCAPES = ("\\n", "\\xa0", "\\u2066", "\\\\n", "%20", "%2520", "%3D")


@pytest.mark.parametrize("escape", _ESCAPES)
@pytest.mark.parametrize("uid", _FLAGGED)
def test_mvp_189_a_uuid_after_an_escape_stays(uid, escape):
    assert mask_phi(f"case {escape}{uid} open") == f"case {escape}{uid} open"


@pytest.mark.parametrize("escape", _ESCAPES)
def test_mvp_189_an_email_address_after_an_escape_is_still_masked(escape):
    assert _REGISTER not in mask_phi(f"{escape}{_REGISTER}@example.com")


# --- Fix round 1: an address that holds a UUID anywhere is masked as if the UUID were any text ---
_AT_SIGNS = ("@", "%40", "%2540", "%252540", "\\x40", "\\u0040", "\\\\u0040")
_DOMAINS = (".com", ".example.com", ".clinic.org", ".x-1.example.com")
_ADDRESSES = [f"jane.doe{at}{_REGISTER}.example.com" for at in _AT_SIGNS]


@pytest.mark.parametrize("domain", _DOMAINS)
@pytest.mark.parametrize("at", _AT_SIGNS)
@pytest.mark.parametrize("uid", [*_FLAGGED, _REGISTER.upper()])
def test_mvp_189_an_address_whose_domain_starts_with_a_uuid_is_masked(uid, at, domain):
    masked = mask_phi(f"mail <jane.doe{at}{uid}{domain}> now")
    assert masked.startswith(f"mail <j*******{at}") and masked.endswith(f"{domain}> now")


@pytest.mark.parametrize(
    "address",
    [
        f"jane%2B{_REGISTER}\\u002btag@example.com",
        f"jane%2B{_REGISTER}\\u00e9@example.com",
        f"jane\\u00e9{_REGISTER}\\xc3\\xa9@example.com",
        f"jane%2B{_REGISTER}.{'a' * 80}@example.com",
        f"jane%2B{_REGISTER}.x%2B{_REGISTER}@{_REGISTER}.example.com",
    ],
)
def test_mvp_189_an_address_with_a_uuid_deep_in_its_local_part_is_masked(address):
    assert "jane" not in mask_phi(f"mail {address} now")


@pytest.mark.parametrize("address", _ADDRESSES)
def test_mvp_189_an_address_with_a_uuid_domain_is_masked_in_log_values_and_keys(address):
    line = _log(target=address, error=f"550 mailbox {address} unavailable", by={address: 1})
    assert "jane.doe" not in repr(line)


@pytest.mark.parametrize("address", _ADDRESSES)
def test_mvp_189_an_address_with_a_uuid_domain_never_passes_the_log_chain(
    capsys, restored_logging, address
):
    runtime_logging.configure_service_logging(
        ServiceRuntimeSpec(service_name="safety-service", environment="production")
    )
    capsys.readouterr()
    assert runtime_logging._safe_key(address) == "[key]"
    structlog.get_logger("t").info("e", by={address: 1}, target=address)
    out = capsys.readouterr().out
    assert '"target"' in out and "jane.doe" not in out


@pytest.mark.parametrize("address", _ADDRESSES)
def test_mvp_189_an_inbound_id_that_is_an_address_with_a_uuid_domain_looks_like_phi(address):
    assert http._looks_like_phi(address)


@pytest.mark.parametrize("end", ["%20", "%26", "%3D", "%0A", "%2520", "%26email%3D", "%3Cmailto%3A"])
@pytest.mark.parametrize("at", ["@", "%40"])
@pytest.mark.parametrize("uid", _FLAGGED)
def test_mvp_189_a_uuid_before_an_encoded_delimiter_and_an_address_stays(uid, at, end):
    assert mask_phi(f"id={uid}{end}jane{at}example.com") == f"id={uid}{end}j***{at}example.com"


@pytest.mark.parametrize("text", [f"worker@{_REGISTER} up", f"worker%40{_REGISTER}. Done"])
def test_mvp_189_a_uuid_after_an_at_sign_without_an_address_stays(text):
    assert mask_phi(text) == text


def _email_spans(text):
    """The email matches of ``text`` with the UUIDs in it blanked, and as it is."""
    regex = next(re.compile(p.pattern, re.IGNORECASE) for p in DEFAULT_PATTERNS
                 if p.phi_type == PHIType.EMAIL)  # fmt: skip
    return [[m.span() for m in regex.finditer(t)] for t in (blank_uuids(text), text)]


def test_mvp_189_blanking_never_hides_an_address_from_the_search():
    rng = random.Random(914)  # noqa: S311 - reproducible test text, not a secret
    parts = ["jane", "a", "é", ".", "-", "+", "_", " ", "/", "=", ":", "<", "example", ".com", ".org",
             "%20", "%2B", "%26", "%C3%A9", "\\u00e9", "\\n", "\\u002b", *_AT_SIGNS,
             *_FLAGGED, *_FLAGGED, _REGISTER.upper()]  # fmt: skip
    addresses = 0
    for _ in range(20000):
        local, domain, rest = (rng.choices(parts, k=rng.randint(0, 4)) for _ in range(3))
        text = "".join([*local, rng.choice(_AT_SIGNS), *domain, ".com", *rest])
        blanked, plain = _email_spans(text)
        covered = {i for start, end in blanked for i in range(start, end)}
        assert all(covered.issuperset(range(*span)) for span in plain), text
        addresses += bool(plain)
    assert addresses > 1000


@pytest.mark.parametrize(
    "unit",
    [f"{_REGISTER} ", f"%2B{_REGISTER}.", f"a@{_REGISTER}.com ", f"\\n{_REGISTER}\\u00e9", "a@b.co "],
)
def test_mvp_189_blanking_stays_linear(unit):
    def cost(size):
        text = (unit * (size // len(unit) + 1))[:size]
        times = []
        for _ in range(3):
            start = time.process_time()
            blank_uuids(text)
            times.append(time.process_time() - start)
        return min(times)

    # Four times the text: about 4 times the time, 16 times if the scan were quadratic.
    assert cost(200_000) < 10 * cost(50_000) + 0.05
