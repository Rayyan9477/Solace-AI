"""WS-09.F2: phone numbers written with a country code are masked in logs.

Every number here is synthetic: reserved fiction ranges (US 555-01xx, UK 7946 0xxx and 7700 900xxx,
Germany 30 23125 xxx, Australia 5550 xxxx and 491 570 xxx), a counting sequence such as 12345678,
or a shape no operator assigns.
"""

from __future__ import annotations

import gc
import json
import random
import re
import time
import traceback
import uuid

import pytest

from solace_infrastructure.runtime import logging as runtime_logging
from solace_security.phi_protection import (
    PHIDetector,
    PHIMasker,
    PHISettings,
    PHIType,
    mask_phi,
    phi_sanitizer_processor,
)

# The E.164 form the platform stores, one or two per country.
E164 = {
    "us": "+15555550100",
    "uk": "+442079460123",
    "uk-mobile": "+447700900123",
    "india": "+915555501234",
    "pakistan": "+923000000123",
    "germany": "+493023125123",
    "germany-short": "+493012345",
    "australia": "+61255501234",
    "australia-mobile": "+61491570006",
    "shortest": "+29012345",
    "longest": "+491234567890123",
}

SEPARATED = {
    "us-hyphen": "+1-555-555-0100",
    "us-space": "+1 555 555 0100",
    "us-dot": "+1.555.555.0100",
    "us-brackets": "+1 (555) 555-0100",
    "us-tight-brackets": "+1(555)555-0100",
    "us-joined-code": "+1555-555-0100",
    "us-two-groups": "+1 555 5550100",
    "us-odd-groups": "+15555 550100",
    "us-late-gap": "+15555550 100",
    "uk-space": "+44 20 7946 0123",
    "uk-hyphen": "+44-20-7946-0123",
    "uk-dot": "+44.20.7946.0123",
    "uk-trunk-zero": "+44 (0)20 7946 0123",
    "uk-trunk-zero-spaced": "+44 (0) 20 7946 0123",
    "uk-brackets": "+44 (20) 7946 0123",
    "uk-code-in-brackets": "+(44) 20 7946 0123",
    "uk-joined-code": "+4420 7946 0123",
    "uk-late-gap": "+44207946 0123",
    "uk-mobile": "+44 7700 900123",
    "uk-nbsp": "+44\u00a020\u00a07946\u00a00123",
    "uk-nb-hyphen": "+44\u201120\u20117946\u20110123",
    "india-space": "+91 55555 01234",
    "india-hyphen": "+91-55555-01234",
    "india-one-gap": "+91 5555501234",
    "india-dot": "+91.55555.01234",
    "pakistan-space": "+92 300 0000123",
    "pakistan-joined-code": "+92300-0000123",
    "pakistan-hyphen": "+92-300-0000123",
    "pakistan-brackets": "+92 (300) 0000123",
    "germany-space": "+49 30 23125 123",
    "germany-slash": "+49 30/23125123",
    "germany-spaced-hyphen": "+49 30 - 23125123",
    "germany-trunk-zero": "+49 (0)30 23125-123",
    "germany-dot": "+49.30.23125.123",
    "germany-mobile": "+49 1512 0000123",
    "australia-space": "+61 2 5550 1234",
    "australia-mobile": "+61 491 570 006",
    "australia-hyphen": "+61-2-5550-1234",
    "australia-brackets": "+61 (2) 5550 1234",
    "australia-dot": "+61.491.570.006",
    "france-pairs": "+33 1 55 50 12 34",
    "ireland": "+353 20 912 3456",
    "russia": "+7 (555) 555-01-00",
    # Fix round 1. Area codes of four and five digits, and other groupings after +1 and +7.
    "russia-four-digit-code": "+7 (4852) 00-01-23",
    "russia-four-digit-spaces": "+7 4852 000123",
    "russia-five-digit-code": "+7 (48535) 0-01-23",
    "kazakhstan": "+7 (7172) 00-01-23",
    "kazakhstan-joined-code": "+77172 00 01 23",
    "us-four-digit-group": "+1 5555 550 100",
    "us-pairs": "+1 55 55 55 01 00",
    # Every separator is also accepted after a closing bracket, and spaces inside brackets.
    "us-bracket-spaced-hyphen": "+1 (555) - 555 - 0100",
    "us-bracket-two-spaces": "+1 (555)  555-0100",
    "us-bracket-hyphen-space": "+1 (555)- 555-0100",
    "us-bracket-space-hyphen": "+1 (555) -555-0100",
    "us-spaces-in-brackets": "+1 ( 555 ) 555-0100",
    "us-bracket-after-hyphen": "+1 - (555) - 555-0100",
    "uk-trunk-zero-hyphen": "+44 (0) - 20 7946 0123",
    "uk-trunk-zero-two-spaces": "+44  (0)  20 7946 0123",
    "uk-spaces-in-code-brackets": "+( 44 ) 20 7946 0123",
    "germany-trunk-zero-hyphen": "+49 (0) - 30 - 23125 - 123",
    "germany-trunk-zero-two-spaces": "+49 (0)  30  23125 123",
    # A dash or slash with a space on one side only.
    "us-space-hyphen": "+1 555 -555 -0100",
    "us-space-hyphen-first": "+1 -555-555-0100",
    "uk-space-hyphen": "+44 20 7946 -0123",
    "uk-space-hyphen-twice": "+44 20 -7946 -0123",
    "uk-hyphen-space": "+44 20- 7946- 0123",
    "uk-joined-space-hyphen": "+442079460 -123",
    "germany-space-hyphen": "+49 30 23125 -123",
    "germany-slash-space": "+49 30/ 23125123",
    "germany-space-slash": "+49 30 /23125123",
    # A space after the plus sign.
    "uk-space-after-plus": "+ 44 20 7946 0123",
    "uk-space-after-plus-hyphen": "+ 44-20-7946-0123",
    "us-space-after-plus": "+ 1 (555) 555-0100",
    # Fix round 3. A dash or slash with spaces around it right after the code.
    "uk-space-after-plus-spaced-hyphen": "+ 44 - 20 7946 0123",
    "uk-space-after-plus-spaced-en-dash": "+ 44 \u2013 20 7946 0123",
    "uk-space-after-plus-all-hyphens-spaced": "+ 44 - 20 - 7946 - 0123",
    "uk-space-after-plus-space-hyphen": "+ 44 -20 7946 0123",
    "uk-space-after-plus-hyphen-space": "+ 44- 20 7946 0123",
    "uk-space-after-plus-trunk-zero": "+ 44 - (0) 20 7946 0123",
    "uk-space-after-plus-joined-code": "+ 4420 - 7946 - 0123",
    "us-space-after-plus-spaced-hyphen": "+ 1 - 555 - 555 - 0100",
    "us-space-after-plus-bracket": "+ 1 - (555) - 555-0100",
    "germany-space-after-plus-slash": "+ 49 / 30 / 23125123",
    "germany-space-after-plus-tight-slash": "+ 49/30 23125123",
    # One separator, or none.
    "denmark-space-after-plus": "+ 45 12345678",
    "denmark-space-after-plus-hyphen": "+ 45-12345678",
    "denmark-space-after-plus-spaced-hyphen": "+ 45 - 12345678",
    "denmark-space-after-plus-space-hyphen": "+ 45 -12345678",
    "denmark-space-after-plus-spaced-slash": "+ 45 / 12345678",
    "denmark-space-after-plus-slash": "+ 45/12345678",
    "iceland-space-after-plus-spaced-hyphen": "+ 354 - 5550123",
    "china-space-after-plus-long-middle": "+ 86 - 10012345 - 678",
    "denmark-space-after-plus-brackets": "+ 45 (12345678)",
    "myanmar-space-after-plus-spaced-hyphen": "+ 95 - 1234567",
    "iceland-space-after-plus": "+ 354 5550123",
    "greenland-space-after-plus": "+ 299 123456",
    "greenland-space-after-plus-spaced-hyphen": "+ 299 - 123456",
    "china-space-after-plus": "+ 86 13812345678",
    "china-space-after-plus-spaced-hyphen": "+ 86 - 13812345678",
    "uk-space-after-plus-one-hyphen": "+ 44-2079460123",
    "uk-space-after-plus-joined": "+ 442079460123",
    # R3-CRITICAL-1: a dot after a spaced plus, with blanks around it or before other separators.
    "uk-after-plus-spaced-dot": "+ 44 . 20 7946 0123",
    "uk-after-plus-spaced-dots": "+ 44 . 20 . 7946 . 0123",
    "uk-after-plus-dot-spaces": "+ 44.20 7946 0123",
    "uk-after-plus-dot-hyphens": "+ 44.20-7946-0123",
    "dk-after-plus-dot-spaces": "+ 45.12 34 56 78",
    "de-after-plus-dot-slash": "+ 49.30/23125123",
}

NUMBERS = [pytest.param(n, id=f"e164-{k}") for k, n in E164.items()] + [
    pytest.param(n, id=k) for k, n in SEPARATED.items()
]

# The digits in a template are not the number's: they stay readable after it.
PLACES = [
    "{}",
    "call {}",
    "{} called",
    'to="{}"',
    "to='{}'",
    "tel:{}",
    "phone={}",
    "({})",
    "[{}]",
    "{{{}}}",
    "<{}>",
    "a,{},b",
    "a/{}/b",
    "line\n{}\nline",
    "\t{}\t",
    "sent to {}.",
    "sent to {}, then",
    "is it {}?",
    "sent to {}!",
    "sent to {}; done",
    "sent to {}: done",
    "{}-",
    "tel{}",
    "{}ext",
    "{}_home",
    "{}:10",
    "{}:10 parts",
    "{}:15:30",
]


# This one also reads as an IPv4 address, which was and stays masked down to the last digit
# (not before a letter or "_", where it cannot be an address).
IP_SHAPED = SEPARATED["australia-dot"]


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _expected(number: str, visible: int = 4) -> str:
    digits = _digits(number)
    return "" if number == IP_SHAPED else digits[len(digits) - visible :]


# --- 1. masked wherever it stands ---------------------------------------------------------


@pytest.mark.parametrize("number", NUMBERS)
def test_only_the_visible_trailing_digits_stay_readable(number):
    leaks = {
        place: masked
        for place in PLACES
        if _digits(masked := mask_phi(place.format(number)))
        != (_digits(number)[-4:] if place in ("{}ext", "{}_home") else _expected(number))
        + _digits(place)
    }
    assert leaks == {}


@pytest.mark.parametrize("visible", [0, 1, 4])
@pytest.mark.parametrize("number", NUMBERS)
def test_the_visible_digits_setting_is_respected(number, visible):
    detector = PHIDetector(PHISettings(partial_mask_visible=visible, log_detections=False))
    result = detector.detect(f"call {number} now")
    assert _digits(result.masked_text) == _expected(number, visible)
    assert result.phi_types_found == [PHIType.PHONE]
    assert result.match_count == 1


@pytest.mark.parametrize("length", range(8, 16))
def test_every_e164_length_is_masked(length):
    rng = random.Random(length)  # noqa: S311
    for _ in range(300):
        number = "+" + rng.choice("123456789") + "".join(rng.choices("0123456789", k=length - 1))
        assert _digits(mask_phi(f"to={number} ok")) == number[-4:], number


def test_the_log_processor_masks_values_nested_values_and_the_event_text():
    event = phi_sanitizer_processor(
        None,
        "info",
        {
            "event": "sms to +442079460123 failed",
            "recipient": "+15555550100",
            "detail": {"numbers": ["+92 300 0000123", "+61 491 570 006"]},
        },
    )
    assert event == {
        "event": "sms to ********0123 failed",
        "recipient": "*******0100",
        "detail": {"numbers": ["********0123", "*******0006"]},
    }


def test_two_numbers_next_to_each_other_are_both_masked():
    for joiner in (" ", ", ", "/", "", "\n"):
        masked = mask_phi(f"+15555550100{joiner}+442079460123")
        assert _digits(masked) == "01000123", joiner


# US and Canadian area codes that read like a UTC offset; 345 is the Cayman Islands and +13:45.
_OFFSET_LIKE_AREA_CODES = ["215", "315", "330", "345", "415", "430", "445"]


@pytest.mark.parametrize("area", _OFFSET_LIKE_AREA_CODES)
def test_a_us_number_after_a_clock_time_is_not_taken_for_a_utc_offset(area):
    leaks = [
        text
        for clock in ("10:15", "10:15:00", "10:15:00.123", "2026-12-23 10:15:00")
        for number in (
            f"+1{area} 555 0100",
            f"+1{area}-555-0100",
            f"+1{area}.555.0100",
            f"+1{area} (555) 0100",
            f"+1{area} 5550100",
            f"+1 {area} 555 0100",
            f"+1{area}5550100",
        )
        if not mask_phi(text := f"at {clock} {number}").endswith(f" {'*' * 7}0100")
    ]
    assert leaks == []


@pytest.mark.parametrize(
    "text",
    [
        "+ 442079460123",
        "to=+ 442079460123",
        "to: + 442079460123,",
        '"+ 442079460123"',
        "+ 15555550100",
    ],
)
def test_a_joined_number_with_a_space_after_the_plus_is_masked(text):
    assert _digits(mask_phi(text)) == _digits(text)[-4:]


# --- escaped text: repr() and JSON carried as text ------------------------------------------

# A separator that repr() or json.dumps writes as an escape.
_ESCAPED_SEPARATORS = {
    "nbsp": "\u00a0",
    "figure-space": "\u2007",
    "thin-space": "\u2009",
    "narrow-nbsp": "\u202f",
    "tab": "\t",
    "nb-hyphen": "\u2011",
    "en-dash": "\u2013",
    # Fix round 2: what documents and East Asian input methods write.
    "em-space": "\u2003",
    "ideographic-space": "\u3000",
    "minus": "\u2212",
    "small-hyphen": "\ufe63",
    "full-width-hyphen": "\uff0d",
    "long-vowel-mark": "\u30fc",
    "full-width-slash": "\uff0f",
    "full-width-dot": "\uff0e",
    "middle-dot": "\u00b7",
    "zero-width-space": "\u200b",
    "word-joiner": "\u2060",
    "soft-hyphen": "\u00ad",
}
# What stands before a number copied from an address book, a document or a web page.
_ESCAPED_PREFIXES = [
    "",
    "\u00a0",
    "\u2066",
    "\u202a",
    "\u200e",
    "\ufeff",
    "\n",
    "\t",
    "\x07",
    "x\u2069",
]
_TO_TEXT = {
    "str": str,
    "repr": repr,
    "exception": lambda t: repr(ValueError(t)),
    "key-error": lambda t: str(KeyError(t)),
    "bytes": lambda t: repr(t.encode()),
    "json": lambda t: json.dumps({"text": t}),
    "json-in-json": lambda t: json.dumps({"body": json.dumps({"text": t})}),
    "repr-of-json": lambda t: repr(json.dumps({"text": t})),
    "json-3-deep": lambda t: json.dumps(json.dumps(json.dumps(t))),
}


def _digits_outside_escapes(text: str) -> str:
    return _digits(re.sub(r"\\+(?:x[0-9a-f]{2}|u[0-9a-f]{4})", "", text))


@pytest.mark.parametrize("to_text", _TO_TEXT)
@pytest.mark.parametrize("separator", _ESCAPED_SEPARATORS)
def test_an_escaped_separator_is_a_separator(separator, to_text):
    sep = _ESCAPED_SEPARATORS[separator]
    numbers = [
        f"+44{sep}20{sep}7946{sep}0123",
        f"+1{sep}555{sep}555{sep}0100",
        f"+1{sep}(555){sep}555{sep}0100",
        f"+44{sep}(0){sep}20{sep}7946{sep}0123",
        f"+7{sep}(4852){sep}00{sep}01{sep}23",
        f"+4420{sep}7946{sep}0123",
    ]
    leaks = {
        text: masked
        for number in numbers
        if _digits_outside_escapes(
            masked := mask_phi(text := _TO_TEXT[to_text](f"call {number} now"))
        )
        # "u20070123" also reads as a licence number, which was and stays masked to the last digit.
        not in (_digits(number)[-4:], "")
    }
    assert leaks == {}


@pytest.mark.parametrize("to_text", _TO_TEXT)
@pytest.mark.parametrize("prefix", _ESCAPED_PREFIXES, ids=ascii)
def test_an_escape_before_the_plus_does_not_hide_the_number(prefix, to_text):
    leaks = {
        text: masked
        for number in ("+442079460123", "+44 20 7946 0123", "+15555550100", "+ 44 20 7946 0123")
        if _digits_outside_escapes(
            masked := mask_phi(text := _TO_TEXT[to_text](f"{prefix}{number}\u2069"))
        )
        != _digits(number)[-4:]
    }
    assert leaks == {}


# Characters without a width: zero-width space, joiners, direction marks, soft hyphen, BOM.
_ZERO_WIDTH = "\u200b\u200c\u200d\u200e\u200f\u202a\u202c\u2060\u2066\u2069\u00ad\ufeff"


@pytest.mark.parametrize("to_text", _TO_TEXT)
@pytest.mark.parametrize("mark", _ZERO_WIDTH, ids=ascii)
def test_a_zero_width_character_anywhere_in_a_number_does_not_hide_it(mark, to_text):
    leaks = {}
    for number in (
        "+1 (555) 555-0100",
        "+1.555.555.0100",
        "+44 20 7946 0123",
        "+44 (0) - 20 7946 0123",
        "+44 -20-7946-0123",
        "+49 30 / 23125 123",
        "+7 (4852) 00-01-23",
        "+ 44 20 7946 0123",
    ):
        # Beside every separator: not between two joined digits, where nobody types one.
        for at in range(1, len(number)):
            if number[at - 1].isdigit() and number[at].isdigit():
                continue
            text = _TO_TEXT[to_text](f"call {number[:at]}{mark}{number[at:]} now")
            masked = mask_phi(text)
            # "u200b0123" can read as a licence number, which is masked to the last digit.
            if _digits_outside_escapes(masked) not in (_digits(number)[-4:], ""):
                leaks[text] = masked
    assert leaks == {}


@pytest.mark.parametrize("to_text", _TO_TEXT)
@pytest.mark.parametrize("plus", "\uff0b\ufe62\u2795", ids=ascii)
def test_a_typographic_plus_starts_a_number(plus, to_text):
    leaks = {
        text: masked
        for number in (
            "442079460123",
            "81 90 1234 5678",
            "1\u2212555\u2212555\u22120100",
            " 44 20 7946 0123",
        )
        if _digits_outside_escapes(
            masked := mask_phi(text := _TO_TEXT[to_text](f"call {plus}{number} now"))
        )
        not in (_digits(number)[-4:], "")  # "u22120100" reads as a licence number
    }
    assert leaks == {}


@pytest.mark.parametrize(
    "number",
    [
        "+1\uff08555\uff09555\uff0d0100",
        "\uff0b81\u300090\u30001234\u30005678",
        "+ 44\u201120\u20117946\u20110123",
        "+ 1\u2212555\u2212555\u22120100",
        "\uff0b\uff14\uff14\uff12\uff10\uff17\uff19\uff14\uff16\uff10\uff11\uff12\uff13",
        "\uff0b\uff18\uff11 \uff19\uff10 \uff11\uff12\uff13\uff14 \uff15\uff16\uff17\uff18",
        "+\u0669\u0662 \u0663\u0660\u0660 \u0660\u0660\u0660\u0660\u0661\u0662\u0663",
        "+\u06f9\u06f2\u06f3\u06f0\u06f0\u06f0\u06f0\u06f0\u06f0\u06f1\u06f2\u06f3",
    ],
    ids=ascii,
)
def test_a_number_from_an_input_method_is_masked(number):
    assert _digits(mask_phi(f"call {number} now")) == _digits(number)[-4:]


@pytest.mark.parametrize("plus", [r"\u002b", r"\u002B", r"\\u002b", r"\x2b", r"\uFF0B"])
def test_an_escaped_plus_starts_a_number(plus):
    for number in ("442079460123", "44 20 7946 0123", "1 (555) 555-0100"):
        for text in (f"to={plus}{number}", f'{{"to":"{plus}{number}"}}', f"{plus}{number}"):
            masked = mask_phi(text)
            assert _digits(masked) == _digits(number)[-4:], text


def test_an_escaped_slash_is_a_separator():
    assert mask_phi(r"to +49 30\/23125\/123 ok") == "to ********5123 ok"


def test_the_visible_digits_of_an_escaped_number_are_its_own():
    # The digits of the escapes themselves are neither counted nor shown.
    assert mask_phi(r"'+44\xa020\xa07946\xa00\xa0123'") == "'********0123'"
    assert mask_phi(r"'+44\u00a020\u00a07946\u00a0012\u00a03'") == "'********0123'"


def test_the_log_chain_masks_escaped_numbers_in_exceptions_bodies_and_keys(monkeypatch):
    # configure_service_logging loads these; the rest of the chain needs no set-up.
    patterns = runtime_logging._load_phi_key_patterns()
    monkeypatch.setattr(runtime_logging, "_phi_key_patterns", patterns)
    number = "+44\u00a020\u00a07946\u00a00123"
    try:
        raise KeyError(number)
    except KeyError as exc:
        event = {
            "event": "body " + json.dumps({"text": f"call\u00a0{number}"}),
            "error": exc,
            "wrapped": ValueError("\u2066+442079460123\u2069"),
            "exception": traceback.format_exc(),
            "by_contact": {(number,): "seen"},
        }
    redacted = runtime_logging.redact_credentials(None, "error", event)
    logged = phi_sanitizer_processor(None, "error", redacted)
    assert not re.search(r"7946|2079", json.dumps(logged))
    assert logged["error"] == "KeyError: [REDACTED]"
    assert logged["by_contact"] == {"[key]": "seen"}


# --- a match that overlaps another must not uncover its tail -------------------------------


@pytest.mark.parametrize(
    ("text", "readable"),
    [
        ("+44 20 7946 0123 555-867-5309", "5309"),
        ("+44 20 7946 0123 555 867 5309", "5309"),
        ("+49 30 23125 123 123-45-6789", "6789"),
        ("+44 20 7946 0123 - 1990-04-17", ""),
        ("+44 20 7946 0123 1990-04-17", ""),
        ("+49 30 1990-04-17", ""),
        ("+44 20 7946 0123someone@example.com", ""),
        ("+442079460123 555-867-5309", "01235309"),
    ],
)
def test_phi_next_to_a_number_shows_no_more_than_it_did_alone(text, readable):
    masked = mask_phi(text)
    assert _digits(masked) == readable
    assert "someone" not in masked


def test_an_email_that_starts_with_a_number_shows_no_digit_of_it():
    assert mask_phi("+442079460123@example.com") == "+************@example.com"


# --- 2. nothing else becomes masked --------------------------------------------------------

# The patterns and the overlap rule as they stood before WS-09.F2, frozen for comparison.
_OLD_PATTERNS = [
    (PHIType.SSN, r"\b\d{3}-\d{2}-\d{4}\b", 0.95),
    (PHIType.PHONE, r"\b\+1[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", 0.95),
    (PHIType.EMAIL, r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b", 0.95),
    (PHIType.MEDICAL_RECORD, r"\bMRN[:\s#]*\s*\d{6,12}\b", 0.95),
    (PHIType.PHONE, r"\b\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", 0.90),
    (PHIType.CREDIT_CARD, r"\b(?:\d{4}[-\s]?){3}\d{4}\b", 0.90),
    (PHIType.DATE_OF_BIRTH, r"\b(?:0[1-9]|1[0-2])/(?:0[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b", 0.85),
    (PHIType.DATE_OF_BIRTH, r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b", 0.85),
    (PHIType.IP_ADDRESS, r"\b(?:\d{1,3}\.){3}\d{1,3}\b", 0.85),
    (PHIType.HEALTH_PLAN, r"\b[A-Z]{3}\d{9}\b", 0.80),
    (PHIType.SSN, r"\b\d{9}\b", 0.80),
    (PHIType.LICENSE_NUMBER, r"\b[A-Z]\d{7,8}\b", 0.80),
]
_OLD_COMPILED = [(t, re.compile(p, re.IGNORECASE), c) for t, p, c in _OLD_PATTERNS]


def _old_mask(text: str) -> str:
    masker = PHIMasker(PHISettings())
    found = [(m.start(), -c, m, t) for t, rx, c in _OLD_COMPILED for m in rx.finditer(text)]
    found.sort(key=lambda f: f[:2])
    out, end = "", 0
    for start, _, match, phi_type in found:
        if start >= end:
            out += text[end:start] + masker.mask(match.group(), phi_type)
            end = match.end()
    return out + text[end:]


# Offsets with minutes and no colon, as "UTC+530".
_HHMM = [330, 530, 545, 700, 800, 845, 930, 1200, 1245, 1300, 1400]


def _date(rng: random.Random) -> str:
    year, month, day = rng.randrange(2024, 2030), rng.randrange(1, 13), rng.randrange(1, 29)
    sep = rng.choice("-/.")
    parts = rng.choice(
        [
            (year, f"{month:02}", f"{day:02}"),
            (year, month, day),
            (f"{day:02}", f"{month:02}", year),
            (day, month, year),
            (f"{month:02}", f"{day:02}", year),
        ]
    )
    return sep.join(map(str, parts))


def _log_value(rng: random.Random, kind: str) -> str:
    n = rng.randrange
    stamp = f"2026-{n(1, 13):02}-{n(1, 29):02}T{n(24):02}:{n(60):02}:{n(60):02}"
    # Above +11 only offsets that exist: +1215 or +1415 is an area code. +1345 has its own test.
    offset = rng.choice(
        [(f"{hour:02}", minute) for hour in range(12) for minute in ("00", "15", "30", "45")]
        + [("12", "00"), ("12", "45"), ("13", "00"), ("14", "00")]
    )
    version = f"{n(10)}.{n(30)}.{n(30)}"
    return {
        "uuid": lambda: str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        "hex": lambda: f"{rng.getrandbits(4 * n(4, 41)):x}",
        "iso": lambda: f"{stamp}+{offset[0]}:{offset[1]}",
        "iso-fraction": lambda: f"{stamp}.{n(10**6):06}+{offset[0]}:{offset[1]}",
        "iso-compact": lambda: f"{stamp}+{offset[0]}{offset[1]} {n(10 ** n(1, 9))}",
        "iso-hour": lambda: f"{stamp}+{offset[0]} {n(10 ** n(1, 9))}",
        "clf": lambda: f"[{n(1, 29):02}/Dec/2026:10:{n(60):02}:{n(60):02} +{offset[0]}{offset[1]}] {n(600)}",
        "spaced-offset": lambda: f"10:{n(60):02}:{n(60):02} +{offset[0]}{offset[1]} {n(10 ** n(1, 9))}",
        "version": lambda: f"v{version}+build.{n(10**6)}",
        "version-date": lambda: f"{version}+2026{n(1, 13):02}{n(1, 29):02}",
        "version-pre": lambda: f"{version}-beta+2026{n(1, 13):02}{n(1, 29):02}{n(24):02}{n(60):02}{n(60):02}",
        "version-epoch": lambda: f"{version}-rc+{n(1_600_000_000, 1_800_000_000)}",
        "version-number": lambda: f"{version}+{n(10 ** n(1, 13))}",
        "kafka": lambda: f"topic-{n(12)}@{n(10 ** n(1, 14))} lag={n(10**6)}",
        "port": lambda: f"redis:{n(1024, 65536)} -> {n(1024, 65536)}",
        "duration": lambda: f"took {n(10**6)}ms (+{n(10**4)}ms), +{n(1000)}.{n(1000)}s",
        "integer": lambda: str(n(10 ** n(1, 19))),
        "retry": lambda: f"retry +{n(1, 10)} of {n(10, 20)} after {n(10**5)}",
        "retry-code": lambda: f"retry +1 {n(100, 600)} {n(10**6)}",
        "arithmetic": lambda: f"{n(10**6)}+{n(10**6)}={n(10**6)} a+{n(10**7)} x + {n(10**9)}",
        "delta": lambda: f"+{n(10**4)} -{n(10**4)} +{n(10**4)}/-{n(10**4)}, +{n(10**7)} bytes",
        "ratio": lambda: f"+{n(1000, 10**4)}/{n(1000, 10**4)}",
        "diffstat": lambda: f"+{n(10**4)} -{n(10**4)} {n(10**6)}",
        "sum": lambda: f"x + {n(10 ** n(1, 9))} - {n(10 ** n(1, 9))} = y + {n(10**4)} / {n(10**6)}",
        "utc-hour": lambda: (
            f"UTC+{n(15)} {stamp.replace('T', ' ')} UTC+{n(15)} {n(1, 29):02}/12/2026 {n(24):02}:{n(60):02}"
        ),
        "utc-date": lambda: (
            f"UTC+{rng.choice([*range(1, 15), *_HHMM])}{rng.choice([' ', ' - ', ' ('])}"
            f"{_date(rng)} {rng.choice([f'{n(24)}:{n(60):02}', str(n(10 ** n(1, 7)))])} events"
        ),
        "operand-sum": lambda: (
            f"{rng.choice(['lag', 'batch', 'offset 5', 'f(x)', 'x ', 'queue_a', '9%'])} + "
            f"{n(10 ** n(1, 6))}{rng.choice([' = ', ', ', ' ms ', '; ', ' bytes, ', ' * '])}"
            f"{n(10 ** n(8, 14))} bytes"
        ),
        "escaped-json": lambda: json.dumps(
            json.dumps(
                {"t": f"{stamp}+{offset[0]}:{offset[1]}\n{version}\tretry +{n(10)}\u00a0{n(600)}"}
            )
        ),
        "escaped-plus": lambda: f"{stamp}\\u002b{offset[0]}:{offset[1]} {version}\\u002b{n(10**9)}",
        "escaped-version": lambda: f"\\u00a0{version}+2026{n(1, 13):02}{n(1, 29):02}\\n+{n(10**6)}",
    }[kind]()


_KINDS = [
    "uuid", "hex", "iso", "iso-fraction", "iso-compact", "iso-hour", "clf", "spaced-offset",
    "version", "version-date", "version-pre", "version-epoch", "version-number", "kafka", "port",
    "duration", "integer", "retry", "retry-code", "arithmetic", "delta", "ratio",
    "diffstat", "sum", "utc-hour", "utc-date", "operand-sum", "escaped-json", "escaped-plus",
    "escaped-version",
]  # fmt: skip


@pytest.mark.parametrize("kind", _KINDS)
def test_operational_values_read_exactly_as_before(kind):
    """30 kinds of 1,500 values, 45,000 in all: the output equals the old output."""
    rng = random.Random(f"ws-09.f2-{kind}")  # noqa: S311
    detector = PHIDetector(PHISettings(log_detections=False))
    changed = [
        (value, masked)
        for value in (_log_value(rng, kind) for _ in range(1500))
        # A UUID is never masked, whatever the old patterns did with it (WS-09.14).
        if (masked := detector.detect(value).masked_text)
        != (value if kind == "uuid" else _old_mask(value))
    ]
    assert changed[:5] == []


def test_a_known_operational_line_stays_readable():
    line = "retry +1 at 10:15:00+05:30 (+0000) build 1.4.2+20261223 id 9f86d081 port 5432 lag 48123"
    assert mask_phi(line) == line


@pytest.mark.parametrize(
    "line",
    [
        "at 10:15:00 +1345 48123",
        "at 10:15:00 +1200 1234567",
        "at 10:15:00 +1245 1234567 ms",
        "at 10:15:00 +1300 123 4567",
        "at 10:15:00 +1400 1234567",
        "retry +1 503 123456",
        "+291 -45678 1024",
        "+1 -5000 123456",
        "x + 44 / 12345678 = y",
        "y + 299 / 123456",
        "x + 299 - 123456 = y",
        "x + 45 - 123456",
        # Fix round 2: a UTC offset and a date in day-first order.
        "UTC+7 23-12-2026 14 events",
        "UTC+12 23.12.2026 5 errors",
        "GMT+1 23/12/2026 10:15",
        "UTC+1200 3-12-2026 ok",
        "UTC+530 23-12-2026 5 errors",
        "UTC + 7 23/12/2026 10:15",
        # Fix round 2 and 3: a sum with an operator, a unit or a comma after it.
        "x + 44.5 1024 8192",
        "x + 45 - 12345678 = y",
        "x + 45.12345678",
        "x + 3.141592653589793",
        "x + 1766480000000",
        "lag + 45, 10485760 bytes",
        "lag + 45 bytes (10485760 total)",
        "offset 5 + 30 = 12345678",
        "(lag + 45), 10485760 bytes",
        "f(x) + 45 * 10485760",
        "retry + 1 503 123456",
        "+291 \u221245678 1024",
    ],
)
def test_a_line_close_to_a_phone_form_stays_readable(line):
    assert mask_phi(line) == line


@pytest.mark.parametrize(
    "line",
    [
        # An ISO date is masked on its own, as before the task; the rest stays readable.
        "UTC+12 2026-12-23 5 errors",
        "UTC+1 2026-12-23 14 events",
        "UTC+7 2026-12-23 14 events",
        "UTC+14 2026-12-23 5 errors",
        "UTC+7 12/23/2026 10:15",
    ],
)
def test_a_utc_offset_before_a_masked_date_stays_readable(line):
    assert mask_phi(line) == re.sub(r"\d{4}-12-23|12/23/2026", "*" * 10, line)


# No word list can tell "lag" from "call", a name or another language, so none is used.
_BEFORE_A_SPACED_PLUS = [
    "",
    " ",
    "to: ",
    "to:  ",
    "line\n",
    "line\n  ",
    "| ",
    "- ",
    "call ",
    "sms to ",
    "reach me on ",
    "number is ",
    "whatsapp  ",
    "Dr Khan ",
    "tel\u00e9fono ",
    "contact 2 ",
    "x) ",
    "f(x) ",
    "[mobile] ",
    '"phone" ',
    "100% ",
    "lag ",
    "offset 5 ",
    "tel",
]


@pytest.mark.parametrize("before", _BEFORE_A_SPACED_PLUS)
@pytest.mark.parametrize("name", [k for k in SEPARATED if "after-plus" in k])
def test_the_text_before_a_spaced_plus_does_not_hide_the_number(name, before):
    number = SEPARATED[name]
    masked = mask_phi(f"{before}{number} now")
    assert masked.startswith(before)
    assert _digits(masked) == _digits(before) + _digits(number)[-4:]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("sms to + 65 81234567 failed", "sms to ******4567 failed"),
        ("call + 86 13812345678", "call *********5678"),
        ("whatsapp + 55 11912345678", "whatsapp *********5678"),
        (
            '{"text": "reach me on + 47 41234567 please"}',
            '{"text": "reach me on ******4567 please"}',
        ),
        ("contact 2 + 45 12345678", "contact 2 ******5678"),
        ("x) + 45 12345678", "x) ******5678"),
        # Accepted: a sum in the exact shape of a phone number loses its values.
        ("lag + 45 10485760 bytes", "lag ******5760 bytes"),
        ("lag  + 45 10485760 bytes", "lag  ******5760 bytes"),
        ("offset 5 + 30 12345678", "offset 5 ******5678"),
        ("f(x) + 45 10485760", "f(x) ******5760"),
        ("(lag + 45) 10485760 bytes", "(lag ******5760 bytes"),
        ("lag + 45 (10485760 bytes)", "lag ******5760 bytes)"),
        ("lag + 45 10485760 5 errors", "lag *******7605 errors"),
        ("x + 44 / 12345678", "x ******5678"),
        ("free + 45 - 10485760 bytes", "free ******5760 bytes"),
        ("x + 442079460123", "x ********0123"),
        ("(x) + 442079460123", "(x) ********0123"),
    ],
)
def test_a_phone_shape_after_a_spaced_plus_is_masked_whatever_the_line_means(line, expected):
    assert mask_phi(line) == expected


# --- 4. linear time -----------------------------------------------------------------------

_LINES = {
    "plus": "+",
    "digits": "5",
    "spaces": " ",
    "hyphens": "-",
    "plus-digit": "+4",
    "plus-code-space": "+44 ",
    "digit-space": "4 ",
    "digit-hyphen": "4-",
    "near-miss": "+44 20 79 ",
    "near-miss-long": "+44 20 7946 01234567890123456789 ",
    "brackets": "+44 (0) ",
    "numbers": "+442079460123 ",
    "us-numbers": "555-867-5309 ",
    "mrn-spaces": None,
    "brackets-spaced": "+44  (0)  - ",
    "brackets-open": "+44 ( ",
    "plus-spaces": "+  ",
    "space-hyphen": "+44 20 -79 -",
    "backslashes": "\\",
    "plus-backslashes": "+44\\\\\\",
    "escaped-spaces": "+44\\xa0",
    "escaped-digits": "4\\u00a0",
    "escaped-plus": "\\u002b4",
    "seven": "+7 4 ",
    "zero-width": "\u200b",
    "digit-zero-width": "4\u200b",
    "code-zero-width-dots": "+44\u200b.\u200b2\u200b.\u200b",
    "escaped-zero-width": "4\\u200b",
    "bracket-zero-width": "+44\u200b(\u200b0\u200b)\u200b - \u200b",
    "operand-spaced-plus": "x + 44 2079 ",
    "offset-dates": "UTC+12 23-12-2026 ",
    "spaced-plus-spaced-hyphen": "x + 44 - 20 - ",
    "spaced-plus-near-miss": "x + 44 - 1234567 ",
    "spaced-plus-brackets": "+ 44 - (0) - ",
}


def _best_seconds(text: str) -> float:
    detector = PHIDetector(PHISettings(log_detections=False))
    best = float("inf")
    gc.collect()
    gc.disable()  # a collection inside one run adds up to half its time
    try:
        for _ in range(3):
            start = time.process_time()  # CPU time: another process on the machine must not fail this
            detector.detect(text)
            best = min(best, time.process_time() - start)
    finally:
        gc.enable()
    return best


@pytest.mark.parametrize("shape", _LINES)
def test_a_long_line_is_scanned_in_linear_time(shape):
    unit = _LINES[shape]

    def line(size: int) -> str:
        return "MRN" + " " * size if unit is None else (unit * size)[:size]

    small = _best_seconds(line(25_000))
    assert small < 0.75  # stops here before a quadratic scan of the long line takes minutes
    large = _best_seconds(line(100_000))
    if large >= 8 * max(small, 0.005):  # a busy machine; a quadratic scan fails again
        small, large = _best_seconds(line(25_000)), _best_seconds(line(100_000))
    print(f"{shape}: 25,000 chars {small * 1000:.1f} ms, 100,000 chars {large * 1000:.1f} ms")
    # Linear is 4 times, quadratic is 16. The floor absorbs timer noise on tiny values.
    assert large < 8 * max(small, 0.005)
    assert large < 3.0
