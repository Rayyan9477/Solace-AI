"""WS-09.F3: PHI in escaped and URL-encoded text is masked in logs.

Every value is synthetic: a counting sequence such as 123-45-6789, the 555-01xx and 7946 0xxx fiction
ranges, documentation IP addresses, example.com. The number generators are those of WS-09.F2.
"""

from __future__ import annotations

import json
import random
import re
from urllib.parse import quote, quote_plus, urlencode

import httpx
import pytest

from solace_infrastructure.runtime import logging as runtime_logging
from solace_security.phi_protection import (
    PHIDetector,
    PHISettings,
    PHIType,
    mask_phi,
    phi_sanitizer_processor,
)
from tests.solace_security.test_ws09_f2_phone_masking import (
    _ESCAPED_PREFIXES,
    _KINDS,
    _TO_TEXT,
    E164,
    SEPARATED,
    _best_seconds,
    _digits,
    _log_value,
    _old_mask,
)

# One value or more of every type the detector has a pattern for.
VALUES = {
    "ssn": "123-45-6789",
    "ssn-joined": "123456789",
    "us-phone": "555-867-5309",
    "us-phone-brackets": "(555) 867-5309",
    "us-phone-joined": "5558675309",
    "phone-e164": "+442079460123",
    "phone-00": "0044 20 7946 0123",
    "email": "jane.doe@example.com",
    "email-digit": "4jane@example.com",
    "email-hex-letters": "deb@example.com",
    "medical-record": "MRN: 12345678",
    "card": "4111 1111 1111 1111",
    "card-joined": "4111111111111111",
    "birth-date": "04/17/1990",
    "birth-date-iso": "1990-04-17",
    "ip": "192.0.2.10",
    "health-plan": "ABC123456789",
    "licence": "D1234567",
}
_MASK = PHIDetector(PHISettings(log_detections=False)).detect


def _mask(text: str) -> str:
    return _MASK(text).masked_text


def test_every_type_of_the_detector_has_a_value():
    detector = PHIDetector()
    found = {t for value in VALUES.values() for t in _MASK(value).phi_types_found}
    assert found == {p.phi_type for p in detector._patterns}


# --- 1. directly after an escape ----------------------------------------------------------------

# The prefixes of WS-09.F2 and the other marks and blanks it handles.
_PREFIXES = [
    *(p for p in _ESCAPED_PREFIXES if p),
    "\r", "\x0b", "\x0c", "\x08", "\x1b", "\u2007", "\u202f", "\u3000", "\u200b", "\u2060", "\u00ad",
    "\u2011", "\u2212", "\U000e0020",
]  # fmt: skip


@pytest.mark.parametrize("to_text", [t for t in _TO_TEXT if t != "str"])
@pytest.mark.parametrize("name", VALUES)
def test_a_value_after_an_escape_is_masked_as_it_is_without_it(name, to_text):
    value = VALUES[name]
    wrong = {}
    for prefix in _PREFIXES:
        text = _TO_TEXT[to_text](f"{prefix}{value}")
        # The value itself has no character that is escaped, so it stands in the text as it is.
        assert text.count(value) == 1
        if (masked := _mask(text)) != text.replace(value, _mask(value)):
            wrong[text] = masked
    assert wrong == {}


@pytest.mark.parametrize("escape", [r"\n", r"\\n", r"\xa0", r"\\\\xa0", r"\u2066", r"\u00A0", r"\\u2066"])
def test_the_escape_stays_intact(escape):
    assert mask_phi(f"a{escape}123-45-6789{escape}b") == f"a{escape}***-**-6789{escape}b"
    assert mask_phi(f"a{escape}jane@example.com{escape}b") == f"a{escape}j***@example.com{escape}b"
    assert mask_phi(f"a{escape}D1234567{escape}b") == f"a{escape}********{escape}b"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # An upper-case letter after a backslash is no escape, nor is a letter outside the list.
        (r"CLINIC\N1234567", r"CLINIC" + "\\" + "*" * 8),
        (r"CLINIC\d1234567", r"CLINIC" + "\\" + "*" * 8),
        (r"CLINIC\abc123456789", r"CLINIC" + "\\" + "*" * 12),
        (r"CLINIC\Nancy@example.com", r"CLINIC\N****@example.com"),
        (r"CLINIC\jane@example.com", r"CLINIC\j***@example.com"),
        # "%12" is not taken for an encoded character when the digits from there are a value.
        ("ILIKE '%123-45-6789%'", "ILIKE '%***-**-6789%'"),
        ("ILIKE '%123456789%'", "ILIKE '%***-**-6789%'"),
        ("ILIKE '%5558675309%'", "ILIKE '%******5309%'"),
        ("ILIKE '%deb@example.com%'", "ILIKE '%***@example.com%'"),
        ("ILIKE '%1985jane@example.com%'", "ILIKE '%********@example.com%'"),
        ("ILIKE '%192.0.2.10%'", "ILIKE '%**********%'"),
        ("ILIKE '%192.168.100.200%'", "ILIKE '%***************%'"),
        ("ILIKE '%100.64.12.34%'", "ILIKE '%************%'"),
        ("ILIKE '%4111 1111 1111 1234%'", "ILIKE '%************1234%'"),
        ("ILIKE '%2520 4111 1111 1234 5678%'", "ILIKE '%************1234 5678%'"),
        # "%20" and "3.0.113.5", or a percent sign and "203.0.113.5": all of it is hidden.
        ("ILIKE '%203.0.113.5%'", "ILIKE '%***********%'"),
    ],
)
def test_a_backslash_or_a_percent_sign_that_starts_no_escape_hides_nothing(text, expected):
    assert mask_phi(text) == expected


@pytest.mark.parametrize("to_text", [t for t in _TO_TEXT if t != "str"])
@pytest.mark.parametrize("blank", "\u00a0\t\u202f\u2007", ids=ascii)
def test_an_escaped_blank_inside_a_value_does_not_hide_it(blank, to_text):
    for value, shown in (
        (f"(555){blank}867-5309", "5309"),
        (f"555{blank}867{blank}5309", "5309"),
        (f"4111{blank}1111{blank}1111{blank}1111", "1111"),
        (f"MRN:{blank}12345678", ""),
    ):
        text = _TO_TEXT[to_text](f"see {value} now")
        masked = _mask(text)
        assert _digits(re.sub(r"\\+(?:x[0-9a-f]{2}|u[0-9a-f]{4})", "", masked)) == shown, text


# What people, phones and language models put between the groups of a number, besides "-".
_MARKS = (
    "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d\u30fc"  # dashes
    "\u00a0\u2002\u2003\u2007\u2008\u2009\u200a\u202f\u205f\u3000"  # spaces
    "\u00b7\u2022\u2024\u2027\u2219"  # dots
    "\u2044\u2215"  # slashes
    "\u00ad\u200b\u200c\u200d\u200e\u2060\u2066\u2069\ufeff"  # characters without a width
)
_MARKED_VALUES = {
    "ssn": ("123{0}45{0}6789", "6789"),
    "us-phone": ("555{0}867{0}5309", "5309"),
    "us-phone-brackets": ("(555) 867{0}5309", "5309"),
    "us-phone-tight-brackets": ("(555){0}867{0}5309", "5309"),
    "phone": ("+44 20{0}7946{0}0123", "0123"),
    "card": ("4111{0}1111{0}1111{0}1111", "1111"),
    "birth-date": ("04{0}17{0}1990", ""),
    "birth-date-iso": ("1990{0}04{0}17", ""),
}


def _shown(text: str) -> str:
    """The digits outside the escapes and the encoded characters."""
    return _digits(re.sub(r"\\+(?:x[0-9a-f]{2}|u[0-9a-f]{4})|%(?:25)*[0-9A-F]{2}", "", text))


@pytest.mark.parametrize("to_text", [*_TO_TEXT, "quote", "quote-twice"])
@pytest.mark.parametrize("name", _MARKED_VALUES)
def test_a_typographic_separator_does_not_hide_a_value(name, to_text):
    """Dashes, spaces, dots and marks of any kind, one or two or three together."""
    encode = {"quote": quote, "quote-twice": lambda t: quote(quote(t))}
    convert = _TO_TEXT.get(to_text) or encode[to_text]
    pattern, last = _MARKED_VALUES[name]
    leaks = {}
    for mark in [*_MARKS, "\u2009\u2013\u2009", "\u2060\u2011\u2060", "\u2060-\u2060"]:
        # A dash with a mark on each side, or two marks, is no separator of a "+" number in WS-09.F2.
        text = convert(f"see {pattern.format(mark)} now")
        result = _MASK(text)
        if not result.contains_phi or _shown(result.masked_text) not in (last, ""):
            leaks[text] = result.masked_text
    assert leaks == {}


@pytest.mark.parametrize("to_text", ["json", "json-in-json", "bytes", "repr"])
def test_no_digit_of_an_escaped_value_that_was_masked_before_is_shown_now(to_text):
    """The old licence pattern hid "u20115309" by accident: 20,000 generated values in all."""
    rng = random.Random(f"ws-09.f3-marks-{to_text}")  # noqa: S311
    around = [m for m in _MARKS if m in "\u2002\u2003\u2007\u2009\u200a\u202f\u200b\u2060\u2066\u2069"]
    worse, hidden_before = {}, 0
    for _ in range(5000):
        shape, last = rng.choice(list(_MARKED_VALUES.values()))
        gaps = [
            rng.choice(["", "", rng.choice(around)]) + rng.choice(_MARKS) + rng.choice(["", rng.choice(around)])
            for _ in range(3)
        ]
        text = _TO_TEXT[to_text](f"see {shape.replace('{0}', '{}').format(*gaps)} now")
        before = _shown(_old_mask(text))
        hidden_before += before != _shown(text)
        # The last four digits of a number may be shown, as they are without the escapes.
        if (after := _shown(_mask(text))) not in (last, "") and len(after) > len(before):
            worse[text] = after
    assert dict(list(worse.items())[:5]) == {}
    if to_text in ("json", "json-in-json"):
        assert hidden_before > 1000


@pytest.mark.parametrize(
    "line",
    [
        "pages 100\u2013200, 300\u20133000",
        "04-17-1990",  # with ASCII hyphens as before
        "123 45 6789",
        "100\u2192200\u21923000",
        "2019\u20132020",
        "10\u201320\u201330",
    ],
)
def test_typographic_marks_between_other_numbers_change_nothing(line):
    assert mask_phi(line) == line
    assert mask_phi(json.dumps(line)) == json.dumps(line)


# Local parts that EmailStr accepts (RFC 6531): the last, the first and an inner letter.
_INTERNATIONAL_LOCAL_PARTS = [
    "Jos\u00e9", "\u00e9lodie", "jos\u00e9.garcia", "garcia.jos\u00e9", "bj\u00f6rn_1", "\u674e\u96f7",
    "\u4f50\u3005\u6728", "\u7530\u4e2d.taro", "\u0438\u0432\u0430\u043d", "\uae40\ucca0\uc218",
    "\u0928\u093f\u0936\u093e", "Jose\u0301", "j\u00f3+tag", "\U00020bb7\u7530",
]  # fmt: skip


_TO_LOG = {
    **_TO_TEXT,
    "ascii": ascii,
    "latin-1": lambda t: repr(t.encode("latin-1")),
    "quote": lambda t: quote(t, safe=""),
    "quote-twice": lambda t: quote(quote(t, safe=""), safe=""),
}


@pytest.mark.parametrize("to_log", _TO_LOG)
@pytest.mark.parametrize("local", _INTERNATIONAL_LOCAL_PARTS, ids=ascii)
def test_an_address_with_letters_outside_ascii_is_masked(local, to_log):
    convert = _TO_LOG[to_log]
    wrong = {}
    for before in ("to ", "to=", "x\n", "<", "\u00a0", "\u2066", "\u201c"):
        if to_log == "latin-1" and max(before + local) > "\xff":
            continue
        # The first character stays, as it does for every address: of an escape it is "\\" or "%".
        start, end = convert(f"{before}Q@example.com, seen").split("Q")
        written = convert(f"{before}{local}@example.com, seen")[len(start) : -len(end)]
        masked = _mask(f"{start}{written}{end}")
        if masked != f"{start}{written[0]}{'*' * (len(written) - 1)}{end}":
            wrong[start + written + end] = masked
    assert wrong == {}


@pytest.mark.parametrize("to_text", [*_TO_TEXT])
def test_a_symbol_or_a_mark_before_an_address_stays(to_text):
    for before in "\u2022\u2192\u201c\u20ac\u00ab\uff1a\u3010\uff0c\U0001f600\u00a0\u2066\ufeff":
        text = _TO_TEXT[to_text](f"to {before}jane@example.com")
        assert _mask(text) == text.replace("jane@", "j***@")


@pytest.mark.parametrize("to_text", [t for t in _TO_TEXT if t != "str"])
def test_phone_digits_written_as_escapes_are_masked(to_text):
    for zero in (0xFF10, 0x0660, 0x06F0):
        for plus in ("+", "\uff0b"):
            for number in ("442079460123", "92 300 0000123"):
                digits = "".join(chr(zero + int(c)) if c != " " else c for c in number)
                text = _TO_TEXT[to_text](f"call {plus}{digits} now")
                masked = _mask(text)
                # An escaped digit is not shown, a raw one (repr keeps them) only among the last four.
                assert re.search(r"call \*{8,}(?:\d{4})? now", masked), text


def test_escaped_digits_leave_a_mask_when_no_digit_may_be_shown():
    detector = PHIDetector(PHISettings(partial_mask_visible=0, log_detections=False))
    text = "call +" + r"\uff14" * 12 + " now"
    assert re.fullmatch(r"call \*+ now", detector.detect(text).masked_text)


# --- 2. URL-encoded text ------------------------------------------------------------------------

_PHONES = {**{f"e164-{k}": v for k, v in E164.items()}, **SEPARATED}
# "+61.491.570.006" also reads as an IPv4 address and is masked to the last digit.
del _PHONES["australia-dot"]
_ENCODERS = {
    "quote": lambda t: quote(t, safe=""),
    "quote-plus": quote_plus,
    "twice": lambda t: quote(quote(t, safe=""), safe=""),
    "form-twice": lambda t: quote(quote_plus(t), safe=""),
    "lower-case": lambda t: re.sub(r"%..", lambda m: m.group().lower(), quote(t, safe="")),
}


@pytest.mark.parametrize("encoder", _ENCODERS)
@pytest.mark.parametrize("name", _PHONES)
def test_an_encoded_phone_number_is_masked_and_the_url_stays(name, encoder):
    number = _PHONES[name]
    encoded = _ENCODERS[encoder](number)
    for place in (
        "GET https://api.example.com/v1/sms?to={}&page=2 200",
        "/sms?next=%2Fv1%2Fsms%3Fto%3D{}%26page%3D2",
        "path=/contacts/{}/notes",
        "call%20{}%20now",
        "{}",
    ):
        masked = _mask(place.format(encoded))
        shown = re.fullmatch(re.escape(place).replace(r"\{\}", r"(.*)"), masked)
        assert shown, masked
        digits = _digits(re.sub(r"%(?:25)*2[0-9a-f]", "", shown[1]))
        # "%2000-01-23" also reads as a date, which hides the last digits too.
        assert digits in (_digits(number)[-4:], ""), masked


@pytest.mark.parametrize(
    ("encoded", "expected"),
    [
        ("%2B44%2D20%2D7946%2D0123", "********0123"),
        ("%2b44%2d20%2d7946%2d0123", "********0123"),
        ("%2B1%2D555%2D555%2D0100", "*******0100"),
        ("0044%2D20%2D7946%2D0123", "**********0123"),
        ("%252B44%252D20%252D7946%252D0123", "********0123"),
        ("%2B%2044%2D20%2D7946%2D0123", "********0123"),
        ("555%2D867%2D5309", "******5309"),
    ],
)
def test_an_encoded_hyphen_inside_a_number_is_a_separator(encoded, expected):
    # quote() leaves "-" as it is; stricter encoders write "%2D".
    assert mask_phi(f"/sms?to={encoded}&page=2") == f"/sms?to={expected}&page=2"


@pytest.mark.parametrize("encoder", _ENCODERS)
@pytest.mark.parametrize(
    "email", ["jane.doe@example.com", "jane+tag@example.com", "j-d_1@mail.example.org", "4j@example.com"]
)
def test_an_encoded_email_address_is_masked_and_the_url_stays(email, encoder):
    encode = _ENCODERS[encoder]
    encoded = encode(email)
    local, domain = email.split("@")
    at = encode("@")
    expected = f"{local[0]}{'*' * (len(encode(local)) - 1)}{at}{domain}"
    for place in (
        "GET https://api.example.com/v1/users?email={}&page=2 200",
        "/x?next=%2Fv1%2Fusers%3Femail%3D{}%26page%3D2",
        "/x?next=%252Fusers%253Femail%253D{}%2526page%253D2",
        "/users/{}/notes",
        "to%20{}%20now",
        "mailto%3A{}",
        "a%2C{}%2Cb",
        "%22{}%22",
    ):
        assert _mask(place.format(encoded)) == place.format(expected)


def test_a_plain_address_in_encoded_text_keeps_the_text_before_it():
    assert mask_phi("next=%2Fusers%3Femail%3Djane@example.com") == (
        "next=%2Fusers%3Femail%3Dj***@example.com"
    )


@pytest.mark.parametrize("name", VALUES)
def test_every_type_is_masked_directly_after_an_encoded_character(name):
    value = VALUES[name]
    for before in ("%20", "%3D", "%2F", "%3A", "%0A", "%22", "%C2%A0", "%2520", "%E2%81%A6"):
        text = f"q=a{before}{value}"
        if name == "card" and before[-2:].isdigit():
            # "204 111 1111" reads as a US number as well: the masked part starts at the "%".
            assert re.fullmatch(r"q=a%(?:25)?\*+1111", _mask(text)), text
            continue
        assert _mask(text) == f"q=a{before}{_mask(value)}", text


def test_an_encoded_character_does_not_shift_the_digits_of_a_value():
    # Read from the "%", "2520 4111 1111 1111" is a card number and leaves the last group readable.
    assert _mask("%25204111 1111 1111 2345") == "%" + "*" * 12 + "2345"
    assert _mask("%2525204111 1111 1111 2345") == "%" + "*" * 22 + "2345"
    assert _mask("%20192.0.2.10") == "%20" + "*" * 10
    assert _mask("%2520192.0.2.10") == "%2520" + "*" * 10
    # "201.2.3.4" is an address too.
    assert _mask("%201.2.3.4") == "%" + "*" * 9
    assert _mask("ILIKE '%4111 1111 1111 2345%'") == "ILIKE '%" + "*" * 12 + "2345%'"


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("(555) 867-5309", "5309"),
        ("555 867 5309", "5309"),
        ("555-867-5309", "5309"),
        ("4111 1111 1111 1111", "1111"),
        ("04/17/1990", ""),
        ("MRN: 12345678", ""),
        ("MRN#12345678", ""),
    ],
)
def test_encoded_separators_of_the_other_values(value, shown):
    for encoded in (quote(value, safe="").replace("-", "%2D"), quote_plus(value)):
        if value.startswith("4111") and "+" in encoded:
            continue  # "4111+1111+1111+1111" is a sum of four numbers
        masked = _mask(f"/x?q={encoded}&page=2")
        assert masked.startswith("/x?q=") and masked.endswith("&page=2")
        assert _digits(re.sub(r"%(?:2[0-9]|3A)", "", masked)) == shown + "2", masked


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        ("+44 20 7946 0123", "********0123"),
        ("+1 (555) 555-0100", "*******0100"),
        ("(555) 867-5309", "%28******5309"),
        ("(555) 867 5309", "%28******5309"),
        ("555 867 5309", "******5309"),
        ("+15555550100", "*******0100"),
        ("0044 20 7946 0123", "**********0123"),
        ("00 44 (0)20 7946 0123", "***********0123"),
    ],
)
def test_the_urls_that_httpx_and_urlencode_write(number, expected):
    params = {"to": number, "email": "jane+x@example.com", "page": "2"}
    for url in (
        str(httpx.URL("https://api.example.com/sms", params=params)),
        "https://api.example.com/sms?" + urlencode(params),
    ):
        assert mask_phi(f"HTTP Request: GET {url}") == (
            "HTTP Request: GET https://api.example.com/sms"
            f"?to={expected}&email=j*******%40example.com&page=2"
        )


def test_the_log_chain_masks_a_logged_url(monkeypatch):
    patterns = runtime_logging._load_phi_key_patterns()
    monkeypatch.setattr(runtime_logging, "_phi_key_patterns", patterns)
    event = {
        "event": "GET /sms?to=%2B44+20+7946+0123&email=jane%40example.com",
        "error": ValueError("line\n123-45-6789"),
        "by_contact": {("jane%40example.com",): "seen", (r"\n123-45-6789",): "seen"},
    }
    redacted = runtime_logging.redact_credentials(None, "error", event)
    logged = json.dumps(phi_sanitizer_processor(None, "error", redacted))
    assert not re.search(r"7946|jane|123-45", logged)
    assert "/sms?to=" in logged


# --- 3. the 00 prefix ---------------------------------------------------------------------------

_ZERO_FORMS = {
    "uk": "0044 20 7946 0123",
    "uk-hyphen": "0044-20-7946-0123",
    "uk-dot": "0044.20.7946.0123",
    "uk-trunk-zero": "0044 (0)20 7946 0123",
    "uk-brackets": "(0044) 20 7946 0123",
    "uk-joined-area": "004420 7946 0123",
    "uk-one-gap": "0044 2079460123",
    "uk-spaced": "00 44 20 7946 0123",
    "uk-spaced-joined": "00 442079460123",
    "uk-spaced-hyphen": "00-44-20-7946-0123",
    "us": "001 555 555 0100",
    "us-hyphen": "001-555-555-0100",
    "us-brackets": "001 (555) 555-0100",
    "pakistan": "0092 300 0000123",
    "pakistan-joined-area": "0092300 0000123",
    "germany-slash": "0049 30/23125123",
    "denmark": "0045 12 34 56 78",
    "iceland": "00354 555 0123",
    "russia": "007 (555) 555-01-00",
    "uk-nbsp": "0044\u00a020\u00a07946\u00a00123",
    # Joined: the code and the length fit E.164.
    "uk-joined": "00442079460123",
    "us-joined": "0015555550100",
    "pakistan-joined": "00923000000123",
    "denmark-joined": "004512345678",
    "iceland-joined": "003545550123",
}


@pytest.mark.parametrize("name", _ZERO_FORMS)
def test_a_number_with_the_00_prefix_is_masked(name):
    number = _ZERO_FORMS[name]
    for place in ("{}", "call {} now", "tel:{}", '"{}"', "to={}", "({})", "\n{}\n", "{}, then", "{}ext"):
        for to_text in ("str", "repr", "json", "json-in-json"):
            masked = _mask(_TO_TEXT[to_text](place.format(number)))
            digits = _digits(re.sub(r"\\+(?:x[0-9a-f]{2}|u[0-9a-f]{4})", "", masked))
            assert digits == _digits(number)[-4:], masked
    assert _MASK(number).phi_types_found == [PHIType.PHONE]
    for encoder in ("quote", "quote-plus", "twice", "form-twice"):
        if encoder == "form-twice":
            masked = _mask(quote(f"/sms?{urlencode({'to': number})}&x", safe=""))
            assert _digits(re.sub(r"%(?:25)*[23][0-9A-F]", "", masked)) == _digits(number)[-4:], masked
            continue
        masked = _mask(f"to={_ENCODERS[encoder](number)}&x")
        assert _digits(re.sub(r"%(?:25)*[2C][0-9A]", "", masked)) == _digits(number)[-4:], masked


@pytest.mark.parametrize(
    "line",
    [
        "00000000000012345678.log",
        "id 0000442079460123",
        "seq 00123456789012",  # +1 and twelve digits
        "seq 0012345678",
        "order 00998123",
        "ratio 0.0044207946012",
        "ratio 0.00442079460123",
        "1.00442079460123e-05",
        "INV00442079460123",
        "10:15:00 442079 ms",
        "10:15:00 44 20 7946",
        "0044 1024",
        "0044 rows, 7946 0123",
        "00 0000 0000 0000",
        "exit 00 1024 2048",
        "0030 23.12.2026 10:15",
        "10%3A15%3A00%2044%2020%207946",
    ],
)
def test_other_values_that_start_with_00_stay_readable(line):
    assert mask_phi(line) == _old_mask(line)


def _zero_value(rng: random.Random, kind: str) -> str:
    n = rng.randrange
    stamp = f"2026-{n(1, 13):02}-{n(1, 29):02}"
    return {
        # Counters of up to six digits, padded to a fixed width, as offsets and sequences are.
        "padded": lambda: f"seq {n(10 ** n(1, 7)):0{rng.choice([8, 10, 12, 16, 20])}}",
        "padded-large": lambda: f"seq {n(10 ** n(7, 10)):0{rng.choice([16, 18, 20])}}",
        "padded-pair": lambda: f"{n(100):04} {n(10 ** n(1, 6))}ms {n(10**3)}",
        "segment": lambda: f"{n(10 ** n(1, 13)):020}.log",
        "fraction": lambda: f"p={n(10**12) / 10**15:.17f} q=0.00{n(10**12)}",
        "clock": lambda: f"00:{n(60):02}:{n(60):02} {n(10 ** n(1, 12))}",
        "clock-zero-seconds": lambda: f"{stamp} {n(24):02}:{n(60):02}:00 {n(10 ** n(1, 9))} {n(10**4)}",
        "clock-millis": lambda: f"{n(24):02}:{n(60):02}:{n(60):02},00{n(10)} {n(10 ** n(1, 9))}",
        "minutes": lambda: f"00{n(60):02} {stamp} {n(24):02}:{n(60):02}",
        "exit": lambda: f"exit 00 after {n(10**9)} ms, 00 {n(10 ** n(1, 8))} rows",
        "hex-dump": lambda: " ".join(f"{b:02x}" for b in [0, *rng.randbytes(15)]),
        "hex": lambda: f"00{rng.getrandbits(152):038x}",
        "uuid": lambda: f"00{rng.getrandbits(24):06x}-0000-4000-8000-{rng.getrandbits(48):012x}",
        "money": lambda: f"{n(100)},{n(1000):03}.00 {n(10**6)}.00 {n(10**4)}.00",
    }[kind]()


_ZERO_KINDS = [
    "padded", "padded-large", "padded-pair", "segment", "fraction", "clock", "clock-zero-seconds",
    "clock-millis", "minutes", "exit", "hex-dump", "hex", "uuid", "money",
]  # fmt: skip


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # Accepted: these have the exact shape of a number with the 00 prefix.
        ("0046 66073 191 ms", "********3191 ms"),
        ("id 0012345678901", "id *********8901"),
    ],
)
def test_a_zero_padded_value_in_the_shape_of_a_number_is_masked(line, expected):
    assert mask_phi(line) == expected


@pytest.mark.parametrize("kind", _ZERO_KINDS)
def test_generated_values_with_leading_zeros_read_as_before(kind):
    """14 kinds of 1,500 values: 21,000 in all."""
    rng = random.Random(f"ws-09.f3-00-{kind}")  # noqa: S311
    values = [_zero_value(rng, kind) for _ in range(1500)]
    # A UUID is never masked, whatever the old patterns did with it (WS-09.14).
    changed = [
        (v, m) for v in values if (m := _mask(v)) != (v if kind == "uuid" else _old_mask(v))
    ]
    assert changed[:5] == []


# --- 4. nothing else becomes masked -------------------------------------------------------------


@pytest.mark.parametrize("kind", _KINDS)
def test_operational_values_read_exactly_as_before(kind):
    """The 30 kinds of WS-09.F2, 1,000 values each with another seed: 30,000 in all."""
    rng = random.Random(f"ws-09.f3-{kind}")  # noqa: S311
    values = [_log_value(rng, kind) for _ in range(1000)]
    # A UUID is never masked, whatever the old patterns did with it (WS-09.14).
    changed = [
        (v, m) for v in values if (m := _mask(v)) != (v if kind == "uuid" else _old_mask(v))
    ]
    assert changed[:5] == []


@pytest.mark.parametrize("kind", _KINDS)
def test_an_operational_value_stays_readable_when_it_is_escaped_or_encoded(kind):
    """What is readable as it is stays readable after an escape and in a URL: up to 22,500 texts."""
    rng = random.Random(f"ws-09.f3-encoded-{kind}")  # noqa: S311
    changed = []
    for _ in range(250):
        value = _log_value(rng, kind)
        if _mask(value) != value:
            continue
        # Not as a form: "x+=+66002489" reads as a number after a plus sign and is masked.
        for text in (rf"\n{value}; \u2066{value}", rf"\\xa0{value}", quote(value, safe="")):
            if (masked := _mask(text)) not in (text, _old_mask(text)):
                changed.append((text, masked))
    assert changed[:5] == []


@pytest.mark.parametrize(
    "line",
    [
        "/v1/items?from=2026%2F12&q=a%20b%2Bc&page=10&size=100",
        "/files/a%2Fb%2Fc%3Fv%3D1.4.2%2Bbuild.7",
        "since=10%3A15%3A00%2B05%3A30&limit=1000",
        "/npm/%40types%2Fnode",
        "cpu 95% of 12345678",
        "progress 50%25 done",
        r"C:\new\table\report 2026",
        r"a\nb\tc\u00a0d 12345",
        r"\n1234567 rows",
        "a+b=12+30+4000",
        "total=100+2048576",
    ],
)
def test_a_line_close_to_an_encoded_value_stays_readable(line):
    assert mask_phi(line) == line


# --- 5. linear time -----------------------------------------------------------------------------

_LINES = {
    "percent": "%",
    "percent-25": "%25",
    "percent-20": "%20",
    "percent-letter": "%a",
    "percent-long-runs": "%g" + "a" * 64,
    "encoded-plus": "%2B4",
    "encoded-plus-code": "%2B44+20+79+",
    "encoded-plus-spaces": "%2B44%20",
    "pluses": "%2B44++",
    "dots": "a.",
    "letters": "a",
    "encoded-at": "a%40",
    "at": "a@a.",
    "encoded-equals": "a%3D",
    "zeros": "0",
    "zero-code": "0044 ",
    "zero-near-miss": "0044 20 79 x ",
    "zero-spaces": "00 ",
    "zero-numbers": "0044 20 7946 0123 ",
    "backslashes": "\\",
    "newline-escapes": "\\n",
    "escape-ssn": "\\n123-45-678",
    "escape-licence": "\\u2066",
    "mrn-escapes": "MRN\\n\\xa0%20",
    "mrn-one": None,
    "escaped-digits": "+\\uff14\\uff14",
    "escaped-us": "555\\xa0867\\xa0530 ",
    # Encoded plus signs, blanks and digits mixed: every blank of a form is "%2B" in a URL in a URL.
    "form-pluses": "%252B%2b%2b%252B12",
    "form-pluses-after-digit": "4%2520%2B%2B%2b1",
    "form-pluses-twelve": "%2B12%2B",
    "form-pluses-code": "%252B44%2B%2B",
    "form-sum": "%2B1+2+3+4+",
    "form-zeros": "=0044%2B%2B",
    # The slowest shapes a random search over these pieces found.
    "zeros-in-brackets": "7%20%2800\u00a0\u2060",
    "plus-between-marks": "\u20601 \u206044\\n%2b",
    "marks-escaped": "555\\u2011\\u2011867\\u2011530 ",
    "marks-only": "\\u2011",
    "ssn-marks": "123\\u2060\\u2011\\u206045\\u2011678 ",
    "email-letters-escaped": "\\u00e9",
    "email-letters-and-runs": "\\u00e9" + "a" * 64,
    "email-letters-long-runs": "\\u00e9" + "a" * 512,
    "email-letters-bytes": "\\xc3\\xa9a",
    "email-letters-raw": "\u00e9",
    "email-letters-encoded": "%C3%A9a",
    "email-dots-escaped": "\\u00e9.a",
}


@pytest.mark.parametrize("shape", _LINES)
def test_a_long_line_is_scanned_in_linear_time(shape):
    unit = _LINES[shape]

    def line(size: int) -> str:
        return ("MRN" + "%20\\n" * size)[:size] if unit is None else (unit * size)[:size]

    small = _best_seconds(line(25_000))
    assert small < 0.75
    large = _best_seconds(line(100_000))
    limit = 1.5 if shape.startswith(("form", "email", "marks")) else 3.0
    if large >= min(limit, 8 * max(small, 0.005)):  # a busy machine; a quadratic scan fails again
        small, large = _best_seconds(line(25_000)), _best_seconds(line(100_000))
    print(f"{shape}: 25,000 chars {small * 1000:.1f} ms, 100,000 chars {large * 1000:.1f} ms")
    assert large < 8 * max(small, 0.005)
    assert large < limit
