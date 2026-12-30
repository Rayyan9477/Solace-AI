"""Solace-AI PHI Protection - Detection and masking of Protected Health Information.

This module provides a structlog processor (PHISanitizer) that automatically
redacts emails, phone numbers, SSNs, and other PHI patterns from log output.
Injected into the structlog chain before the renderer in all service main.py
files. See also: user-service api.py _mask_email() for explicit masking.

Patterns cannot recognise a name or what a patient wrote, so the processor also applies a policy
per key (LogEventSanitizer, WS-09.13): free text, exception messages and quoted database values
leave the line, codes and identifiers stay.
"""

from __future__ import annotations
import contextvars
import logging
import re
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Callable, Mapping
from datetime import date, datetime, time, timezone
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

logger = structlog.get_logger(__name__)
# Gets the phi_detected counter while a log event is being sanitized (MVP-180).
_chain_logger = logging.getLogger(__name__)

# True while phi_sanitizer_processor sanitizes an event in this context (MVP-180). It is set
# and reset by token. A callback scheduled meanwhile (call_soon copies the context) inherits
# it; that callback's lines are then masked as nested events, never passed through.
_phi_sanitizing: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_phi_sanitizing", default=False
)


class PHIType(str, Enum):
    """Types of Protected Health Information."""

    SSN = "ssn"
    PHONE = "phone"
    EMAIL = "email"
    ADDRESS = "address"
    DATE_OF_BIRTH = "date_of_birth"
    MEDICAL_RECORD = "medical_record"
    HEALTH_PLAN = "health_plan"
    ACCOUNT_NUMBER = "account_number"
    LICENSE_NUMBER = "license_number"
    VEHICLE_ID = "vehicle_id"
    DEVICE_ID = "device_id"
    IP_ADDRESS = "ip_address"
    BIOMETRIC = "biometric"
    PHOTO = "photo"
    NAME = "name"
    CREDIT_CARD = "credit_card"
    DIAGNOSIS = "diagnosis"
    MEDICATION = "medication"


class PHISettings(BaseSettings):
    """PHI protection configuration."""

    enable_detection: bool = Field(default=True)
    enable_masking: bool = Field(default=True)
    mask_character: str = Field(default="*")
    # Trailing phone digits left visible. 0 masks every digit; above 4 is not partial masking.
    partial_mask_visible: int = Field(default=4, ge=0, le=4)
    log_detections: bool = Field(default=True)
    strict_mode: bool = Field(default=False)
    # hide_input_in_errors: a rejected setting is never echoed in the ValidationError text.
    model_config = SettingsConfigDict(
        env_prefix="PHI_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )


class PHIMatch(BaseModel):
    """Detected PHI match information."""

    phi_type: PHIType
    value: str
    masked_value: str
    start_pos: int
    end_pos: int
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    context: str | None = None


class PHIDetectionResult(BaseModel):
    """Result of PHI detection scan."""

    contains_phi: bool
    matches: list[PHIMatch] = Field(default_factory=list)
    original_text: str
    masked_text: str
    scan_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    phi_types_found: list[PHIType] = Field(default_factory=list)

    @property
    def match_count(self) -> int:
        return len(self.matches)


class PHIPattern(BaseModel):
    """Pattern definition for PHI detection."""

    phi_type: PHIType
    pattern: str
    confidence: float = Field(default=1.0)
    description: str = ""


# Minimum confidence threshold for PHI detection to reduce false positives
# Patterns below this threshold are considered low-confidence and may need additional context
MIN_CONFIDENCE_THRESHOLD = 0.80

# --- Escaped and URL-encoded text (WS-09.F2, WS-09.F3) ---
# repr() and json.dumps write a no-break space, a bidi mark or a dash as an escape, and JSON
# inside JSON doubles its backslashes. A URL writes "+", "@" or a space as "%2B", "%40" or "%20",
# and a URL inside a URL as "%252B". The escapes are part of the patterns themselves, so a caller
# that only searches DEFAULT_PATTERNS (the runtime's key and id checks) sees them too.
_ESCAPE = r"\\{1,16}"
_PERCENT = r"%(?:25){0,2}"
_BYTE = rf"(?:{_ESCAPE}x|{_PERCENT})"
_HEX = "[0-9a-f]"


def _escaped(escapes: str, utf8: str) -> str:
    """A character as repr() or JSON escapes it, or byte by byte (a space joins UTF-8 bytes)."""
    return rf"(?:{_ESCAPE}(?:{escapes})|{_BYTE}(?:{utf8.replace(' ', _BYTE)}))"


def _phone_char(*classes: tuple[str, str, str]) -> str:
    """One character of the classes, each given as (raw, escapes, utf8), or one of its escapes."""
    raw, escapes, utf8 = zip(*classes, strict=True)
    escaped = _escaped("|".join(escapes), "|".join(utf8))
    return rf"(?:[{''.join(raw)}]|(?=[\\%]){escaped})"


def _not_inside_an_escape() -> str:
    r"""No match starts among the letters and digits of "\xa0", "\u2066", "\n" or "%2B"."""
    starts = [(r"\\(?-i:x)", 2, 2), (r"\\(?-i:u)", 2, 4), (r"\\(?-i:U)", 2, 8)]
    starts += [(f"%{'25' * nested}", 1 + 2 * nested, 2) for nested in range(3)]
    # A lookbehind has one width, so the prefixes are grouped by theirs.
    by_width: dict[int, list[str]] = {}
    for prefix, width, digits in starts:
        for done in range(digits):
            by_width.setdefault(width + done, []).append(rf"{prefix}{_HEX}{{{done}}}")
    return rf"(?!{_ESCAPE_BODY})" + "".join(rf"(?<!{'|'.join(v)})" for v in by_width.values())


# What follows the backslash of an escape. repr() and JSON write these letters in lower case, so
# "CLINIC\N1234567" holds none.
_ESCAPE_BODY = (
    rf"(?<=\\)(?-i:[abfnrtv]|x{_HEX}{{2}}|u(?i:{_HEX}){{4}}|U00(?:0{_HEX}|10){_HEX}{{4}})"
)
# The last character of an escape ("\xa0", "\u2066", "\n", "%2B") is neither a letter nor a digit
# of the text. "\b" sees no boundary there, so a pattern that starts with it needs _START.
_AFTER_ESCAPE = (
    rf"(?:(?<=\\(?-i:x){_HEX}{{2}})|(?<=\\(?-i:u){_HEX}{{4}})|(?<=\\(?-i:U){_HEX}{{8}})"
    rf"|(?<=\\(?-i:[abfnrtv]))"
    rf"|(?<=%{_HEX}{{2}})|(?<=%25{_HEX}{{2}})|(?<=%2525{_HEX}{{2}}))"
)
# "%12" can also be a percent sign and a number (LIKE '%123-45-6789%'), so "\b" stays first.
_START = rf"(?:\b|{_AFTER_ESCAPE})"

# --- Phone numbers written as "+" and a country code (WS-09.F2) ---
# Each class also lists what documents and East Asian input methods write: the minus sign, the
# full-width forms, the long vowel mark used as a dash, the middle dot.
_PHONE_PLUS = (
    r"(?:(?<!\\)"
    + _phone_char(
        (
            r"+\uff0b\ufe62\u2795",
            "u002b|uff0b|ufe62|u2795",
            "2b|ef bc 8b|ef b9 a2|e2 9e 95",
        )
    )
    + r"|\+)"
)
_ESCAPED_BLANK = _escaped(
    "t|u(?:0009|0020|00a0|200[0-9a]|202f|205f|3000)",
    "09|20|a0|c2 a0|e2 80 (?:8[0-9a]|af)|e2 81 9f|e3 80 80",
)
# A form writes a space as "+" ("to=%2B44+20+7946+0123"). Only a number whose own plus sign is
# encoded, or whose "00" follows "=" or "%28", reads it so: "+44+20+7946" is a sum. A form inside a
# URL encodes both once more: "%252B44%2B20", inside another URL "%25252B44%252B20". The blank of a
# form is never its plus sign, so the next plus sign ends a number and a run of them stays fast.
_FORM_VALUE = r"(?:(?<==)|(?<=%3d)|(?<=%253d))"
_FORM_NUMBER = (
    rf"(?:(?=(?P<form>%2b|(?:{_FORM_VALUE}|(?<=%28))00))|)"
    r"(?:(?=(?P<form_1>%252b|(?:(?<=%3d)|(?<=%253d)|(?<=%2528))00))|)"
    r"(?:(?=(?P<form_2>%25252b|(?<=%253d)00))|)"
)
_FORM_BLANK = (
    r"(?:(?(form)\+|(?!))|(?(form_1)%2b|(?!))|(?(form_2)%252b|(?!)))"
)
_PHONE_BLANK = (
    r"(?:[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]"
    rf"|(?=[\\%+])(?:{_ESCAPED_BLANK}|{_FORM_BLANK}))"
)
# Soft hyphen, zero-width space and joiners, direction marks, BOM.
_PHONE_ZERO_WIDTH = _phone_char(
    (
        r"\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff",
        "u(?:00ad|200[b-f]|202[a-e]|206[0-9]|feff)",
        "ad|c2 ad|e2 80 (?:8[b-f]|a[a-e])|e2 81 a[0-9]|ef bb bf",
    )
)
_DASHES = (
    r"\-\u2010-\u2015\u2212\u30fc\ufe58\ufe63\uff0d",
    "u(?:002d|201[0-5]|2212|30fc|fe58|fe63|ff0d)",
    "2d|e2 80 9[0-5]|e2 88 92|e3 83 bc|ef b9 (?:98|a3)|ef bc 8d",
)
_SLASHES = (
    r"/\u2044\u2215\uff0f",
    "/|u(?:002f|2044|2215|ff0f)",
    "2f|e2 81 84|e2 88 95|ef bc 8f",
)
# A bullet or a middle dot is no full stop, so a space may stand on one side of it only.
_BULLETS = (
    r"\u00b7\u2022\u2024\u2027\u2219",
    "u(?:00b7|202[247]|2219)",
    "b7|c2 b7|e2 80 a[247]|e2 88 99",
)
_FULL_STOPS = (r".\uff0e", "uff0e", "2e|ef bc 8e")
_PHONE_DASH = _phone_char(_DASHES)
_PHONE_SLASH = _phone_char(_SLASHES)
_PHONE_HYPHEN = _phone_char(_DASHES, _SLASHES)
_PHONE_JOINER = _phone_char(_DASHES, _SLASHES, _BULLETS)
_PHONE_FULL_STOP = _phone_char(_FULL_STOPS)
_PHONE_DOT = _phone_char(_BULLETS, _FULL_STOPS)
# A space or two, with zero-width characters among them, or zero-width characters alone.
_PHONE_SPACE = rf"(?:(?=\W)(?:{_PHONE_BLANK}|{_PHONE_ZERO_WIDTH}))"
_PHONE_NOT_WIDE = r"(?!(?:[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]|\\{1,16}t|%20){3})"
_PHONE_SPACES = rf"{_PHONE_NOT_WIDE}{_PHONE_SPACE}{{1,4}}"
_PHONE_SPACES_OR_NONE = rf"{_PHONE_NOT_WIDE}{_PHONE_SPACE}{{0,4}}"
# What may stand between two digits: a space or two, a dash or a slash (with or without spaces
# around it) or a dot, before or after it brackets around a code. ", ", ". " and " ." are not
# separators. It can be empty. Every quantifier is bounded, a separator reads in one way only (hence
# the atomic group: trying it again cannot help) and every step below takes exactly one digit, so the
# scan is linear.
_PHONE_OPEN = (
    _phone_char((r"(\uff08", "u0028|uff08", "28|ef bc 88")) + _PHONE_SPACES_OR_NONE
)
_PHONE_CLOSE = _PHONE_SPACES_OR_NONE + _phone_char(
    (r")\uff09", "u0029|uff09", "29|ef bc 89")
)
_PHONE_GAP_NO_DOT = (
    rf"(?:{_PHONE_SPACES}(?:{_PHONE_HYPHEN}{_PHONE_SPACES_OR_NONE})?"
    rf"|{_PHONE_HYPHEN}{_PHONE_SPACES_OR_NONE})"
)
_PHONE_GAP = (
    rf"(?:{_PHONE_ZERO_WIDTH}{{0,2}}{_PHONE_FULL_STOP}{_PHONE_ZERO_WIDTH}{{0,2}}"
    rf"|{_PHONE_BLANK}{{1,2}}{_PHONE_FULL_STOP}{_PHONE_BLANK}{{1,2}}"
    rf"|{_PHONE_SPACES}(?:{_PHONE_JOINER}{_PHONE_SPACES_OR_NONE})?"
    rf"|{_PHONE_JOINER}{_PHONE_SPACES_OR_NONE})"
)
_PHONE_SEP = rf"(?>(?=\d)|(?:{_PHONE_CLOSE})?{_PHONE_GAP}?(?:{_PHONE_OPEN})?)"
_PHONE_NEXT = rf"{_PHONE_SEP}\d"
# Country codes of two and three digits (ITU-T E.164). Codes 1 and 7 have a fixed length below.
_PHONE_CODE_2 = r"(?:2[07]|3[0-469]|4[013-9]|5[1-8]|6[0-6]|8[1246]|9[0-58])"
_PHONE_CODE_3 = r"(?:2[1-69]|3[578]|42|5[09]|6[7-9]|8[0578]|9[679])\d"
# After a letter or a digit, "+" can also start a version's build part ("1.4.2-beta+20261223").
# A date, or a number that starts with 1 and cannot be +1 and ten digits, is not a phone there.
_PHONE_NOT_BUILD = (
    rf"(?!{_PHONE_PLUS}(?:20[23]\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:\d{{4}}(?:\d{{2}})?)?(?!\d)"
    rf"|1(?!(?:{_PHONE_NEXT}){{10}}(?!\d))\d{{7}}))"
)
# "+" right after a digit is arithmetic or a version, unless that digit ends a long number.
_PHONE_START = (
    # In a form, the "+" after "%2B" is a blank ("x+%2B+45"): the spaced plus below reads it.
    rf"(?!(?<=%2b)\+)(?:(?<!\w)|{_AFTER_ESCAPE}"
    rf"|(?:(?<=[^\W\d])|(?<=\d{{8}})){_PHONE_NOT_BUILD}){_PHONE_PLUS}{_PHONE_ZERO_WIDTH}{{0,2}}"
)
# A UTC offset followed by another number is not a phone. No area code starts with 0 or 1, and
# 200, 245, 300 and 400 are not area codes. +1345 is the Cayman Islands as well as +13:45, so
# it is not listed: a complete +1 number after it is masked.
_AFTER_CLOCK = (
    r"(?:(?<=:\d\d:\d\d \+)|(?<=%3a\d\d%3a\d\d%20%2b)|(?<=%3a\d\d%3a\d\d\+%2b))"
)
_PHONE_NOT_OFFSET = (
    rf"(?!1[01](?:00|15|30|45)(?!\d))(?!{_AFTER_CLOCK}1(?:200|245|300|400)(?!\d))"
)
# "+291 -4567" is two signed numbers: " -" does not come first after the "+" and up to 7 digits,
# unless another dash follows it directly ("+1 -555-555-0100").
_PHONE_NOT_SIGNED = (
    rf"(?!\d{{1,7}}{_PHONE_BLANK}{{1,2}}{_PHONE_HYPHEN}\d{{1,15}}"
    rf"(?!\d|{_PHONE_ZERO_WIDTH}{{0,2}}{_PHONE_HYPHEN}{_PHONE_ZERO_WIDTH}{{0,2}}\d))"
)
# "+ 44 20 ...", with a space after the plus. The shape alone decides, not the text before it:
# "lag + 45 10485760" cannot be told from "call + 45 12345678" (nor from a name or another
# language before the number), so both are masked. What stays readable is a sum that goes on with
# an operator, a unit or a comma, a decimal ("x + 44.5 1024"), an equation
# ("x + 45 - 12345678 = y") and a short one ("x + 44 / 123456").
_EQUALS = rf"(?: |{_PERCENT}20|{_FORM_BLANK}){{0,2}}(?:=|{_PERCENT}3d)"
_PHONE_SPACED_DASH = rf"{_PHONE_SPACES_OR_NONE}{_PHONE_DASH}{_PHONE_SPACES_OR_NONE}"
_PHONE_SPACED_PLUS = (
    rf"(?:(?<!\d)|{_AFTER_ESCAPE}){_PHONE_PLUS}{_PHONE_SPACES}(?="
    # A code in brackets, or a number of a phone's full length without separators.
    rf"{_PHONE_OPEN}\d{{1,5}}{_PHONE_CLOSE}"
    r"|(?:[2-9]\d{9,14}|1\d{10})(?!\d)"
    # One separator after the code: a space, a bracket or a dash without spaces.
    rf"|\d{{1,5}}(?:{_PHONE_CLOSE}|{_PHONE_SPACES_OR_NONE}{_PHONE_OPEN}|{_PHONE_SPACES}\d"
    rf"|{_PHONE_ZERO_WIDTH}{{0,2}}{_PHONE_DASH}{_PHONE_ZERO_WIDTH}{{0,2}}\d"
    # Any dash or slash, when brackets, a second separator or a long group follows it.
    rf"|{_PHONE_GAP_NO_DOT}(?:{_PHONE_OPEN}\d{{1,5}}{_PHONE_CLOSE}"
    rf"|\d{{1,8}}{_PHONE_GAP}(?:{_PHONE_OPEN})?\d|\d{{8}}(?!{_EQUALS}))"
    # A dot: twice, with blanks around it, or before two digits or more and a further group. One digit
    # after the dot is a decimal ("x + 44.5 1024 8192").
    rf"|{_PHONE_DOT}\d{{1,7}}{_PHONE_DOT}\d"
    rf"|{_PHONE_BLANK}{{1,2}}{_PHONE_DOT}{_PHONE_BLANK}{{1,2}}\d{{1,8}}{_PHONE_GAP}\d"
    rf"|{_PHONE_DOT}\d{{2,7}}(?:{_PHONE_HYPHEN}\d|{_PHONE_GAP_NO_DOT}\d{{1,7}}{_PHONE_GAP}\d))"
    rf"|(?:\d{{3}}{_PHONE_GAP_NO_DOT}\d{{7}}|\d{{2}}{_PHONE_SPACED_DASH}\d{{7}}"
    rf"|\d{{3}}{_PHONE_SPACED_DASH}\d{{6}})(?!\d|{_EQUALS}))"
)
# "UTC+7 2026-12-23 10:15" and "GMT+1 23/12/2026 10:15" are an offset, a date and a time. Only a
# real date with a four-digit year counts: anything else after +1 or +7 is read as a phone.
_DATE_SEP = rf"(?:{_PHONE_HYPHEN}|\.)"
_DATE_PART = r"(?:0?[1-9]|[12]\d|3[01])"
_PHONE_DATE = (
    rf"(?!\d){_PHONE_SEP}(?:20[23]\d(?:0[1-9]|1[0-2])[0-3]\d"
    rf"|(?:19|20)\d\d{_DATE_SEP}{_DATE_PART}{_DATE_SEP}{_DATE_PART}"
    rf"|{_DATE_PART}{_DATE_SEP}{_DATE_PART}{_DATE_SEP}(?:19|20)\d\d)(?!\d)"
)
_PHONE_NOT_DATE = rf"(?!(?:1(?:[0-4]|200|245|300|400)?|7(?:00)?){_PHONE_DATE})"
# The same for an offset with minutes ("UTC+530 23-12-2026 5"), which starts like a country code.
_PHONE_NOT_OFFSET_DATE = rf"(?!(?:[2-9](?:00|30)|[58]45){_PHONE_DATE})"
# "00" in place of the "+" (WS-09.F3). Counters are padded with zeros and a clock time ends in
# "00", so a country code and nine digits or more must follow. Separated, the first gap stands after
# the code or the area code; joined, the length has to fit the code. Not after a sign (an offset) or
# a digit and a dot, comma, colon or slash, and neither a date ("0030 23.12.2026") nor a hex dump.
_PHONE_ZEROS_START = (
    rf"(?:(?<![\w+-])(?<!\d[.,:/])"
    rf"|(?<!\\u002b)(?<!\\x2b)(?<!%2b)(?<!\d%3a)(?<!\d%2c)(?<!\d%2f){_AFTER_ESCAPE})"
)
_PHONE_ZEROS = (
    rf"{_PHONE_ZEROS_START}00(?!\d{{0,3}}{_PHONE_DATE})(?!(?: {_HEX}{{2}}){{7}}(?!\w)){_PHONE_SEP}"
    rf"(?=\d(?:{_PHONE_NEXT}){{8}})"
    rf"(?=\d{{1,5}}(?:{_PHONE_CLOSE}{_PHONE_GAP}?|{_PHONE_GAP}|(?={_PHONE_OPEN}))(?:{_PHONE_OPEN})?\d"
    rf"|(?:1[2-9]\d{{9}}|7\d{{10}}|{_PHONE_CODE_2}\d{{8,13}}|{_PHONE_CODE_3}\d{{7,12}})(?!\d|{_HEX}{{2}}))"
)
# Digits that repr() or JSON escapes: full-width, Arabic, Urdu.
_ESCAPED_DIGIT = _escaped("uff1[0-9]|u066[0-9]|u06f[0-9]", "ef bc 9[0-9]|d9 a[0-9]|db b[0-9]")
_INTERNATIONAL_PHONE = (
    # The first characters any of them can have: it saves most of the time on ordinary text.
    rf"(?=[+0%\\\uff0b\ufe62\u2795]){_FORM_NUMBER}"
    rf"(?:{_PHONE_START}{_PHONE_NOT_OFFSET}{_PHONE_NOT_SIGNED}|{_PHONE_SPACED_PLUS}|{_PHONE_ZEROS})"
    rf"{_PHONE_NOT_OFFSET_DATE}(?:"
    # +1 and +7: ten digits, grouped 3-3-4 or 3-3-2-2, or in any way once four are joined to +1.
    rf"[17]{_PHONE_SEP}\d{{3}}{_PHONE_SEP}\d{{3}}{_PHONE_SEP}\d{{2}}{_PHONE_SEP}\d{{2}}"
    rf"|1\d{{4}}(?:{_PHONE_NEXT}){{6}}"
    # Any other grouping of ten digits: Russian area codes have three to five digits.
    rf"|{_PHONE_NOT_DATE}(?:1{_PHONE_SEP}[2-9]|7{_PHONE_NEXT})(?:{_PHONE_NEXT}){{9}}"
    # A complete number without separators ends there, whatever number follows it.
    r"|[1-9]\d{10,14}"
    # A country code and a separator: 8 digits or more. One more than 15 allows a "(0)".
    rf"|(?:{_PHONE_OPEN})?{_PHONE_CODE_2}(?!\d){_PHONE_SEP}\d(?:{_PHONE_NEXT}){{5,13}}"
    rf"|(?:{_PHONE_OPEN})?{_PHONE_CODE_3}(?!\d){_PHONE_SEP}\d(?:{_PHONE_NEXT}){{4,12}}"
    # The code joined to the next digits: 10 digits or more, so "+2048/1024" stays readable.
    rf"|(?:{_PHONE_OPEN})?{_PHONE_CODE_2}\d(?:{_PHONE_NEXT}){{7,12}}"
    rf"|(?:{_PHONE_OPEN})?{_PHONE_CODE_3}\d(?:{_PHONE_NEXT}){{6,11}}"
    # E.164 as the platform stores it: 8 to 15 digits.
    r"|[1-9]\d{7,14}"
    # Digits of another script (full-width, Arabic, Urdu): 8 to 15 in any grouping.
    rf"|(?![0-9])\d(?:{_PHONE_NEXT}){{7,14}}"
    rf"|{_ESCAPED_DIGIT}(?:{_PHONE_SEP}(?:{_ESCAPED_DIGIT}|\d)){{7,14}}"
    r")(?!\d)"
)
# The escapes that a match can hold. Their digits are not the number's digits.
_PHONE_ESCAPES = re.compile(rf"{_ESCAPE}u{_HEX}{{4}}|{_BYTE}{_HEX}{{2}}", re.IGNORECASE)

# --- The other patterns (WS-09.F3): their separators as they are, escaped or encoded ---
# Language models, phones and documents write other dashes, spaces, dots and invisible marks between
# the groups. The shapes below are exact, so any character of General Punctuation (U+2000 to U+206F)
# may stand there, as may up to three together (a thin space, an en dash, a thin space).
_MARK = _phone_char(
    (
        r"\u00a0\u00ad\u00b7\u2000-\u206f\u2212\u2215\u2219\u3000\u30fc\ufe58\ufe63\ufeff\uff0d\uff0e",
        "u(?:00a0|00ad|00b7|20[0-6][0-9a-f]|2212|2215|2219|3000|30fc|fe58|fe63|feff|ff0d|ff0e)",
        "a0|ad|b7|c2 a0|c2 ad|c2 b7|e2 80 [89ab][0-9a-f]|e2 81 [89a][0-9a-f]|e2 88 9[259]|e3 80 80|e3 83 bc"
        "|ef b9 98|ef b9 a3|ef bb bf|ef bc 8[de]",
    )
)
_MARKS = rf"[-.]?(?:{_MARK}[-.]?){{1,3}}"
_HYPHEN = rf"(?:-|{_escaped('u002d', '2d')}|{_MARKS})"
_SLASH = rf"(?:{_PHONE_SLASH}|{_MARKS})"
_US_SEP = (
    rf"(?:[-.\s]|{_ESCAPED_BLANK}|{_escaped('u002d', '2d')}|{_FORM_BLANK}|{_MARKS})?"
)
_US_PHONE = (
    rf"(?=[(\d])(?:(?!{_AFTER_ESCAPE})\b\(?|{_AFTER_ESCAPE})\d{{3}}"
    rf"(?:\)|(?P<form>%29)|(?P<form_1>%2529)|(?P<form_2>%252529))?{_US_SEP}\d{{3}}{_US_SEP}\d{{4}}\b"
    # A form with spaces between the groups. "=" alone does not make "=100+2048576" a number.
    rf"|{_FORM_VALUE}\d{{3}}(?:\+|{_PERCENT}2b)\d{{3}}(?:[-+]|{_PERCENT}2b)\d{{4}}\b"
)
# An encoded delimiter, blank or mark ends an address: "email%3Djane%40example.com" starts at "jane".
# Any other "%" belongs to it ("jane%2Btag", "%C3%A9"). No encoder writes the control codes 10 to 19,
# so "%1985jane@example.com" is a percent sign and an address.
_EMAIL_PERCENT = (
    rf"%(?!(?:25){{0,2}}(?:0{_HEX}|1[a-f]|2[02367-9cf]|3[a-f]|40|5[b-d]|7[b-df]|c2{_PERCENT}[89ab]{_HEX}"
    rf"|e2{_PERCENT}[89ab]{_HEX}|e3{_PERCENT}80(?!{_PERCENT}8[567])|ef{_PERCENT}bb))"
)
# The second or third byte of such a character starts no address either.
_EMAIL_NOT_INSIDE = (
    rf"{_not_inside_an_escape()}(?!(?:(?<=%[89a-f]{_HEX})|(?<=%25[89a-f]{_HEX})|(?<=%2525[89a-f]{_HEX}))"
    rf"{_PERCENT}[89ab]{_HEX})"
)
# The local part may hold letters outside ASCII (RFC 6531; EmailStr accepts them): the letters and
# accents from U+00C0, without the symbols, the blanks and the punctuation of East Asian text.
_EMAIL_CHAR = (
    r"[A-Za-z0-9._+\-\u00aa\u00b5\u00ba\u00c0-\u1fff\u3005-\u3007\u3031-\u3035\u3041-\ud7ff\uf900-\ufdff"
    r"\ufe70-\ufefc\uff10-\uff19\uff21-\uff3a\uff41-\uff5a\uff66-\uffdc\U00020000-\U0003ffff]"
)
# The same letters as repr() and JSON escape them: "\u00e9", "\ud842\udfb7", "\xe9", "\xc3\xa9".
_BYTE_REST = rf"{_ESCAPE}x[89ab]{_HEX}"
_EMAIL_ESCAPED = (
    rf"{_ESCAPE}(?:u(?:00(?:2[bde]|5f|aa|b5|ba|[c-f]{_HEX})|0[1-9a-f]{_HEX}{{2}}|1{_HEX}{{3}}"
    rf"|30(?:0[5-7]|3[1-5]|[4-9a-f]{_HEX})|3[1-9a-f]{_HEX}{{2}}|[4-9a-c]{_HEX}{{3}}|d[0-7]{_HEX}{{2}}"
    rf"|f[9a-d]{_HEX}{{2}}|fe[7-9a-e]{_HEX}|ff(?:1[0-9]|[2-57-9a-d]{_HEX}|6[6-9a-f])"
    rf"|d8[4-9a-f]{_HEX}{_ESCAPE}ud[c-f]{_HEX}{{2}})"
    rf"|U000[23]{_HEX}{{4}}"
    rf"|x(?:(?:c[3-9a-f]|d{_HEX}){_BYTE_REST}|(?!e3{_ESCAPE}x80{_ESCAPE}x(?!8[567]))"
    rf"e[013-9a-d]{_BYTE_REST}{_BYTE_REST}"
    rf"|ef{_ESCAPE}x(?:a[4-9a-f]|b[0-8]|bd){_BYTE_REST}|f0{_ESCAPE}x[ab]{_HEX}{_BYTE_REST}{_BYTE_REST}"
    rf"|[c-f]{_HEX}(?!{_BYTE_REST})))"
)
_EMAIL_AT = rf"(?:@|{_escaped('u0040', '40')})"
# With escapes in it, a local part starts where its run of characters starts, so that each run is
# read from there and after an escape only; without, it is bounded. Both keep the scan linear.
_EMAIL = (
    rf"{_EMAIL_NOT_INSIDE}(?:"
    rf"(?:(?<!{_EMAIL_CHAR})|{_AFTER_ESCAPE}){_EMAIL_CHAR}*+"
    rf"(?:(?:{_EMAIL_PERCENT}|{_EMAIL_ESCAPED}){_EMAIL_CHAR}*+){{1,64}}+"
    rf"|{_EMAIL_CHAR}{{1,64}}+)"
    rf"{_EMAIL_AT}[A-Za-z0-9.-]{{1,253}}\.[A-Za-z]{{2,24}}\b"
)
_EMAIL_AT_SIGN = re.compile(_EMAIL_AT, re.IGNORECASE)
# "%2520" and "4111 1111 1111 2345" also match from the "2", which would leave the last group
# readable: there the match takes the digits of the encoded character with it. An IP address ends in
# the same place from both starts ("%201.2.3.4"), so the first one hides all of it.
_CARD = rf"(?:\d{{4}}(?:[-\s]|{_ESCAPED_BLANK}|{_escaped('u002d', '2d')}|{_MARKS})?){{3}}\d{{4}}\b"
_IP = r"(?:\d{1,3}\.){3}\d{1,3}\b"
_MRN_SEP = rf"(?:[:\s#+]|{_ESCAPED_BLANK}|{_escaped('[nr]', '0[ad]|23|3a')})*+"

# --- UUIDs are identifiers, never PHI (WS-09.14: MVP-189) ---
_UUID = rf"{_HEX}{{8}}-(?:{_HEX}{{4}}-){{3}}{_HEX}{{12}}"
_WHOLE_UUID = re.compile(_UUID, re.IGNORECASE)
# A UUID that stands on its own; the letter or digit that ends an escape ("\n", "%20") is no
# neighbour. Glued to what precedes or follows it, it is searched like any other text. The first
# lookahead keeps the scan fast.
_UUID_IN_TEXT = re.compile(
    rf"(?={_HEX}{{8}}-)(?:(?<![\w%.+\-])|{_AFTER_ESCAPE}){_UUID}(?![\w\-]|{_EMAIL_AT})",
    re.IGNORECASE,
)
_ADDRESS = re.compile(_EMAIL, re.IGNORECASE)


def blank_uuids(text: str) -> str:
    """``text`` with each UUID replaced by as many NULs, so that no PHI pattern reads into one.

    A UUID in an email address, in its local part or its domain, stays: without it the pattern
    would miss the address, or a part of it. The email pattern itself decides what an address is.

    Only for searching: positions stay the same, so a match found here is cut from ``text``. A
    number after a UUID is still found, which dropping the matches that overlap one would not do.
    """
    if not _UUID_IN_TEXT.search(text):
        return text
    addresses = [match.span() for match in _ADDRESS.finditer(text)]
    ends = [end for _, end in addresses]

    def blank(match: re.Match[str]) -> str:
        # The first address that ends after the UUID starts is the only one that can hold it.
        nearest = bisect_right(ends, match.start())
        if nearest < len(ends) and addresses[nearest][0] < match.end():
            return match.group()
        return "\0" * len(match.group())

    return _UUID_IN_TEXT.sub(blank, text)


DEFAULT_PATTERNS: list[PHIPattern] = [
    # High-confidence patterns (0.90+) - reliable detection
    PHIPattern(
        phi_type=PHIType.SSN,
        pattern=rf"(?=\d){_START}\d{{3}}{_HYPHEN}\d{{2}}{_HYPHEN}\d{{4}}\b",
        confidence=0.95,
        description="SSN format XXX-XX-XXXX",
    ),
    PHIPattern(
        phi_type=PHIType.PHONE,
        pattern=rf"(?<=\w)(?:\+|{_PERCENT}2b)1[-.\s]?\d{{3}}[-.\s]?\d{{3}}[-.\s]?\d{{4}}\b",
        confidence=0.95,
        # Kept for a "+1" right after a digit, which the international pattern leaves out.
        description="US phone with country code",
    ),
    PHIPattern(
        phi_type=PHIType.EMAIL,
        # Bounded runs keep the scan linear: the unbounded form took about 17 s on 64 KB of
        # "a." (MVP-180). No leading \b, so a local part over 64 characters is still masked.
        pattern=_EMAIL,
        confidence=0.95,
        description="Email address",
    ),
    PHIPattern(
        phi_type=PHIType.PHONE,
        # After EMAIL: "+<number>@host" is masked as an email address, which shows no digit.
        pattern=_INTERNATIONAL_PHONE,
        confidence=0.95,
        description="Phone number with a country code",
    ),
    PHIPattern(
        phi_type=PHIType.MEDICAL_RECORD,
        # One run only: a second \s* made the scan quadratic on "MRN" and many spaces.
        pattern=rf"(?=M){_START}MRN{_MRN_SEP}\d{{6,12}}\b",
        confidence=0.95,
        description="Medical Record Number",
    ),
    PHIPattern(
        phi_type=PHIType.PHONE,
        pattern=_US_PHONE,
        confidence=0.90,
        description="US phone number",
    ),
    PHIPattern(
        phi_type=PHIType.CREDIT_CARD,
        pattern=rf"(?=\d){_START}(?:(?:(?<=%)|(?<=%25))(?={_CARD})25\d\d(?={_CARD}))?{_CARD}",
        confidence=0.90,
        description="Credit card number",
    ),
    # Medium-confidence patterns (0.80-0.89) - generally reliable
    PHIPattern(
        phi_type=PHIType.DATE_OF_BIRTH,
        pattern=(
            rf"(?=\d){_START}(?:0[1-9]|1[0-2]){_SLASH}(?:0[1-9]|[12]\d|3[01]){_SLASH}(?:19|20)\d{{2}}\b"
        ),
        confidence=0.85,
        description="Date MM/DD/YYYY",
    ),
    PHIPattern(
        phi_type=PHIType.DATE_OF_BIRTH,
        pattern=(
            rf"(?=\d){_START}(?:19|20)\d{{2}}{_HYPHEN}(?:0[1-9]|1[0-2]){_HYPHEN}(?:0[1-9]|[12]\d|3[01])\b"
        ),
        confidence=0.85,
        description="Date YYYY-MM-DD",
    ),
    PHIPattern(
        phi_type=PHIType.IP_ADDRESS,
        pattern=rf"(?=\d){_START}{_IP}",
        confidence=0.85,
        description="IPv4 address",
    ),
    PHIPattern(
        phi_type=PHIType.HEALTH_PLAN,
        # "\xab" before nine digits is an escape, not a prefix.
        pattern=rf"(?=[A-Z]){_START}(?!(?<=\\)(?-i:x){_HEX}{{2}})[A-Z]{{3}}\d{{9}}\b",
        confidence=0.80,
        description="Health plan beneficiary number",
    ),
    PHIPattern(
        phi_type=PHIType.SSN,
        # Not after an escaped plus sign: "1.4.2\u002b123456789" is a version. Where no digit stands
        # before the plus sign, the pattern for country codes masks it.
        pattern=rf"(?=\d){_START}(?<!\\u002b)(?<!\\x2b)(?<!%2b)\d{{9}}\b",
        confidence=0.80,
        description="SSN without dashes",
    ),
    PHIPattern(
        phi_type=PHIType.LICENSE_NUMBER,
        # "\n1234567" is a line break and a count, "\u2066123" a mark and a number.
        pattern=rf"(?=[A-Z]){_START}(?!{_ESCAPE_BODY})[A-Z]\d{{7,8}}\b",
        confidence=0.80,
        description="Driver's license",
    ),
]


class PHIMasker:
    """Mask PHI values for safe display."""

    def __init__(self, settings: PHISettings | None = None) -> None:
        self._settings = settings or PHISettings()

    def mask(self, value: str, phi_type: PHIType) -> str:
        """Mask a PHI value based on its type."""
        if not value:
            return value
        mask_char = self._settings.mask_character
        visible = self._settings.partial_mask_visible
        if phi_type == PHIType.EMAIL:
            return self._mask_email(value, mask_char)
        elif phi_type == PHIType.PHONE:
            return self._mask_phone(value, mask_char, visible)
        elif phi_type == PHIType.SSN:
            return (
                f"{mask_char * 3}-{mask_char * 2}-{value[-4:]}"
                if len(value) >= 4
                else mask_char * len(value)
            )
        elif phi_type == PHIType.CREDIT_CARD:
            return (
                f"{mask_char * 12}{value[-4:]}"
                if len(value) >= 4
                else mask_char * len(value)
            )
        elif phi_type in (PHIType.NAME, PHIType.ADDRESS):
            return self._mask_partial(value, mask_char, 2)
        else:
            return mask_char * len(value)

    def _mask_email(self, email: str, mask_char: str) -> str:
        at_signs = list(_EMAIL_AT_SIGN.finditer(email))
        if not at_signs:
            return mask_char * len(email)
        at = at_signs[-1].start()
        local, at_and_domain = email[:at], email[at:]
        # A local part of one character has no first letter to keep: it would be the whole of it.
        masked_local = local[0] + mask_char * (len(local) - 1) if len(local) > 1 else mask_char
        return f"{masked_local}{at_and_domain}"

    def _mask_phone(self, phone: str, mask_char: str, visible: int) -> str:
        digits = re.sub(r"\D", "", _PHONE_ESCAPES.sub("", phone))
        if visible <= 0:
            # digits[-0:] is the whole string, so 0 (or a value that skipped validation) would
            # otherwise show every digit. Digits written as escapes are not counted.
            return mask_char * (len(digits) or len(phone))
        if len(digits) <= visible:
            return mask_char * len(phone)
        masked = mask_char * (len(digits) - visible) + digits[-visible:]
        return masked

    def _mask_partial(self, value: str, mask_char: str, visible_chars: int) -> str:
        if len(value) <= visible_chars:
            return mask_char * len(value)
        return value[:visible_chars] + mask_char * (len(value) - visible_chars)


def _log_detection(count: int, phi_types: list[PHIType]) -> None:
    """Log the ``phi_detected`` counter. It carries the count and the types, never a value.

    While a log event is being sanitized, the counter goes to the stdlib logger at DEBUG. A
    structlog line at that point would run the chain again, and ``merge_contextvars`` would
    bring back the bound value that caused this detection, so every log call would recurse
    until ``RecursionError`` (MVP-180).
    """
    types = sorted(t.value for t in phi_types)
    if _phi_sanitizing.get():
        _chain_logger.debug("phi_detected count=%d types=%s", count, ",".join(types))
        return
    logger.info("phi_detected", count=count, types=types)


class PHIDetector:
    """Detect PHI in text using pattern matching."""

    def __init__(
        self,
        settings: PHISettings | None = None,
        patterns: list[PHIPattern] | None = None,
    ) -> None:
        self._settings = settings or PHISettings()
        self._patterns = patterns or DEFAULT_PATTERNS
        self._masker = PHIMasker(self._settings)
        self._compiled = [
            (p, re.compile(p.pattern, re.IGNORECASE)) for p in self._patterns
        ]

    def detect(self, text: str) -> PHIDetectionResult:
        """Detect PHI in text and return results."""
        if not text or not self._settings.enable_detection:
            return PHIDetectionResult(
                contains_phi=False, original_text=text, masked_text=text
            )
        matches: list[PHIMatch] = []
        searched = blank_uuids(text)
        for pattern, regex in self._compiled:
            for match in regex.finditer(searched):
                value = match.group()
                masked = self._masker.mask(value, pattern.phi_type)
                phi_match = PHIMatch(
                    phi_type=pattern.phi_type,
                    value=value,
                    masked_value=masked,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=pattern.confidence,
                )
                matches.append(phi_match)
        matches.sort(key=lambda m: (m.start_pos, -m.confidence))
        unique_matches = self._deduplicate_matches(matches)
        masked_text = (
            self._apply_masks(text, unique_matches)
            if self._settings.enable_masking
            else text
        )
        phi_types = list(set(m.phi_type for m in unique_matches))
        if unique_matches and self._settings.log_detections:
            _log_detection(len(unique_matches), phi_types)
        return PHIDetectionResult(
            contains_phi=len(unique_matches) > 0,
            matches=unique_matches,
            original_text=text,
            masked_text=masked_text,
            phi_types_found=phi_types,
        )

    def _deduplicate_matches(self, matches: list[PHIMatch]) -> list[PHIMatch]:
        """Resolve overlaps in matches sorted by start position; the first match wins.

        When a later match ends after the one it overlaps, its uncovered tail is kept as a match
        of its own, so an overlap never leaves part of a detected value readable (WS-09.F2). A
        number shows its trailing digits only when they are its own: not when a later match runs
        past them, or covers digits that its own type hides (a date, an IP address). The kept
        matches never overlap and their ends only grow, so the last one is enough to compare.
        """
        mask_char = self._settings.mask_character
        result: list[PHIMatch] = []
        covered = 0
        for match in matches:
            overlaps = match.start_pos < covered
            runs_past = match.end_pos > covered
            if overlaps and result[-1].phi_type != PHIType.EMAIL:
                if runs_past or not re.search(r"\d", match.masked_value):
                    hidden = re.sub(r"\d", lambda _: mask_char, result[-1].masked_value)
                    result[-1] = result[-1].model_copy(update={"masked_value": hidden})
            if not runs_past:
                continue
            if overlaps:
                tail = match.value[covered - match.start_pos :]
                match = match.model_copy(
                    update={
                        "value": tail,
                        "masked_value": self._masker.mask(tail, match.phi_type),
                        "start_pos": covered,
                    }
                )
            result.append(match)
            covered = match.end_pos
        return result

    def _apply_masks(self, text: str, matches: list[PHIMatch]) -> str:
        """Apply masks to detected PHI in text. The matches are sorted and do not overlap."""
        parts: list[str] = []
        end = 0
        for match in matches:
            parts += (text[end : match.start_pos], match.masked_value)
            end = match.end_pos
        parts.append(text[end:])
        return "".join(parts)

    def contains_phi(self, text: str) -> bool:
        """Quick check if text contains any PHI."""
        return self.detect(text).contains_phi


class PHISanitizer:
    """Sanitize data structures by detecting and masking PHI."""

    def __init__(self, detector: PHIDetector | None = None) -> None:
        self._detector = detector or PHIDetector()

    def sanitize_string(self, text: str) -> str:
        """Sanitize a string by masking detected PHI."""
        return self._detector.detect(text).masked_text

    def sanitize_dict(
        self, data: dict[str, Any], sensitive_keys: list[str] | None = None
    ) -> dict[str, Any]:
        """Sanitize dictionary values."""
        result = {}
        sensitive = {k.lower() for k in sensitive_keys} if sensitive_keys else set()
        for raw_key, value in data.items():
            key = str(raw_key)
            if isinstance(value, str):
                is_sensitive = key.lower() in sensitive or self._is_sensitive_key(key)
                if is_sensitive:
                    detection = self._detector.detect(value)
                    if detection.contains_phi:
                        result[key] = detection.masked_text
                    else:
                        result[key] = self._mask_sensitive_value(value)
                else:
                    detection = self._detector.detect(value)
                    result[key] = (
                        detection.masked_text if detection.contains_phi else value
                    )
            elif isinstance(value, dict):
                result[key] = self.sanitize_dict(value, sensitive_keys)
            elif isinstance(value, list):
                result[key] = self.sanitize_list(value, sensitive_keys)
            else:
                result[key] = value
        return result

    def _mask_sensitive_value(self, value: str) -> str:
        """Mask a sensitive value that wasn't detected as PHI."""
        if len(value) <= 2:
            return "*" * len(value)
        return value[0] + "*" * (len(value) - 2) + value[-1]

    def sanitize_list(
        self, data: list[Any], sensitive_keys: list[str] | None = None
    ) -> list[Any]:
        """Sanitize list values."""
        result = []
        for item in data:
            if isinstance(item, str):
                result.append(self._detector.detect(item).masked_text)
            elif isinstance(item, dict):
                result.append(self.sanitize_dict(item, sensitive_keys))
            elif isinstance(item, list):
                result.append(self.sanitize_list(item, sensitive_keys))
            else:
                result.append(item)
        return result

    def _is_sensitive_key(self, key: str) -> bool:
        return _is_sensitive_name(_key_tokens(key))


# --- The policy for log events (WS-09.13: MVP-093, MVP-315, MVP-316) ---
# Keys are compared as their words joined with "_", so "displayName" and "display-name" are
# "display_name".
SAFE_KEYS = frozenset({
    "event", "level", "log_level", "timestamp", "logger", "logger_name", "service", "service_name",
    "method", "route", "path", "status", "status_code", "request_id", "correlation_id", "turn_id",
    "trace_id", "span_id", "duration_ms", "hint", "func_name", "lineno", "module", "event_type",
    "template", "template_id", "topic", "group_id", "consumer_group", "pool_name", "environment",
    "version", "reason_code", "error_type", "error_code", "violations", "missing", "fields", "checks",
})  # fmt: skip
ALWAYS_REDACT_KEYS = frozenset({
    "display_name", "name", "full_name", "first_name", "last_name", "bio", "password", "token",
    "access_token", "refresh_token", "authorization", "api_key", "secret",
})  # fmt: skip
FREE_TEXT_KEYS = frozenset({
    "message", "msg", "content", "text", "body", "payload", "prompt", "response", "completion",
    "transcript", "query", "notes", "summary", "reason", "description", "input", "output",
    "user_message", "event_data", "raw", "data", "context", "history", "messages", "detail",
    "details", "args", "kwargs", "trigger_indicators", "evidence", "risk_factors", "symptoms",
    "diagnosis", "escalation_reason", "ctx", "loc", "errors",
})  # fmt: skip
ERROR_KEYS = frozenset({"error", "error_message", "err", "exc"})
TRACEBACK_KEYS = frozenset(
    {"exception", "exc_info", "stack", "stack_info", "stack_trace", "traceback"}
)
SENSITIVE_KEY_TOKENS = frozenset(
    {"ssn", "social", "phone", "email", "address", "dob", "birth", "birthdate", "mrn"}
)
# The short reference of a crisis alert: the first eight characters of its random UUID, which a page
# shows and the person on call looks for in the log. One in seventy reads like a licence number
# ("b6907068"), so this value stays, as a whole UUID does (WS-09.F5). Only as a field of the event
# itself, under exactly this key: no user or provider may ever choose what is logged there.
_ALERT_REF_KEY = "alert_ref"
_ALERT_REF = re.compile(r"[0-9a-f]{8}")
# Text of this many words or more under a key without a rule is prose.
PROSE_MIN_WORDS = 4
# A list or a mapping nested deeper than this is not rendered.
MAX_DEPTH = 8

# "clientSecret", "patient_name": the end of a key that names a person or a credential.
_ALWAYS_REDACT_ENDINGS = (
    *(f"_{key}" for key in sorted(ALWAYS_REDACT_KEYS - {"name", "token"})),
    *("_auth_token", "_id_token", "patient_name", "clinician_name", "user_name", "contact_name"),
)
# Words that are often written together with others: "useremail", "homephone", "birthday".
_SENSITIVE_WORD_PARTS = ("phone", "email", "address", "birth")
_SENSITIVE_PHRASES = ("medical_record", "health_plan", "card_number", "account_number")
# Free-text keys whose containers keep their structure: the reduced errors of the runtime, and
# "detail", where every string below follows the free-text rule whatever its own key is.
_ERROR_LIST_KEY = "errors"
_DETAIL_KEY = "detail"
_LOCATION_KEY = "loc"
# The reason of these start-up events is a fixed text that names variables, never a value.
_FIXED_REASON_EVENTS = frozenset({"audit_config_refused", "event_plane_config_refused", "phi_codec_config_refused"})
# One dict of pydantic's errors() has "type", "loc" and some of the others, which quote the input.
_ERROR_DICT_KEYS = frozenset({"type", "loc"})
_ERROR_DICT_TEXT = frozenset({"msg", "input", "ctx"})

_REDACTED = "[REDACTED]"
_MASKED_KEY = "[key]"
_ERROR_TEXT_LIMIT = 300
# Longer text is no code and no masked value, so it need not be searched for patterns.
_SHORT_TEXT = 256
_CODE_LIKE = re.compile(r"[a-z0-9_.:\-]{1,64}")
_PATH_LIKE = re.compile(r"/[a-z0-9_.{}/\-]{0,63}")
# An event name that may be shown when the event could not be sanitized: no run of digits.
_PLAIN_EVENT = re.compile(r"(?!.*\d{4})[a-z][a-z0-9_.:\-]{0,63}")
_PLAIN_KEY = re.compile(r"[A-Za-z_.\-]{1,64}|\[key\](?:#\d{1,6})?")
# A key that can only be the name of a field, not an address or a number.
_FIELD_KEY = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_.\-]{0,63}|\[key\])(?:#\d{1,6})?")
# The first line of a pydantic or FastAPI validation message.
_VALIDATION_TITLE = r"(?<!\d)\d{1,6} validation errors?(?: for [^\s\\'\"]{1,200})?:?"
# What this module and the runtime's redact_credentials write themselves. Exact, so that a
# patient's own "[REDACTED ...]" is not kept.
_PLACEHOLDER = re.compile(
    rf"{_VALIDATION_TITLE}|\[REDACTED(?::[a-z_]{{1,64}}(?: (?:len|items)=\d{{1,12}})?)?\]"
    r"|\[withheld: text quoting validation input\]|[A-Za-z_]\w{0,100}: \[REDACTED\]"
)
# From one of these on, a text quotes a stored row, a statement's arguments or validation input.
_QUOTE_MARK_ESCAPED = r"(?:\\{0,16}['\"]|\\{1,16}u00(?:22|27))"
_QUOTING_TEXT = re.compile(
    rf"(?P<title>{_VALIDATION_TITLE})"
    r"|DETAIL:|CONTEXT:|QUERY:|STATEMENT:|Failing row contains|Key (?=\([^)\n]{1,200}\)=\()"
    r"|invalid input (?:syntax|value|for query argument)[^:\n]{0,100}:|out of range:|malformed \w{1,30} literal:"
    r"|(?:Value error|Assertion failed),|\b[A-Za-z_]\w{0,80}(?:Error|Exception)\(|\bexception=\w{1,80}\("
    rf"|{_QUOTE_MARK_ESCAPED}loc{_QUOTE_MARK_ESCAPED}\s{{0,4}}:"
)
_INPUT_VALUE = re.compile(r"input_value=.*?(?=, input_type=|\Z)", re.DOTALL)
# A quotation mark. An apostrophe between two letters ("can't") is none.
_ANY_QUOTE = re.compile(r"[\"'`\u00ab\u00bb\u2018-\u201f]")
_QUOTATION = re.compile(
    r"[\"`\u00ab\u00bb\u201a-\u201f]|['\u2018\u2019](?:(?<![^\W\d_].)|(?![^\W\d_]))"
)
# "+" and "%20" are the blanks of a URL. Chinese, Japanese, Thai, Lao, Burmese and Khmer write no
# blanks between words, so each of their letters counts as one.
_WORD_BREAK = re.compile(r"(?:\s|\+|%20)+")
_UNSPACED_LETTER = re.compile(
    r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)

_TRACEBACK_HEADER = re.compile(
    r"(?:(?:Exception Group )?Traceback|Stack) \(most recent call last\):"
)
_TRACEBACK_IN_TEXT = re.compile(rf"{_TRACEBACK_HEADER.pattern}(?=\n|\Z)")
_TRACEBACK_LINK = re.compile(
    r"The above exception was the direct cause of the following exception:"
    r"|During handling of the above exception, another exception occurred:"
)
# "  | " or "  + " before each line of an exception group, and the lines between its members.
_GROUP_PREFIX = re.compile(r" {0,64}[|+] | {0,64}\|(?=\Z)")
_GROUP_RULE = re.compile(r" {0,64}\+(?:-\+)?-{4,64}(?: (?:\d{1,6}|\.\.\.) -{4,64})?")
# A SyntaxError adds a frame without a name; the line after it is the text that was parsed.
# Jinja2 names the frames of a template "top-level template code" and "block 'name'".
_FRAME = re.compile(
    r"  File \"[^\"\n]{1,1024}\", line \d{1,9}(, in (?:\S{1,300}|top-level template code|block '\w{1,100}'))?"
)
_SOURCE = re.compile(r" {4}.*", re.DOTALL)
_MARKER = re.compile(r" {4}[ ~^]*[~^][ ~^]*")
_REPEATED = re.compile(r"  \[Previous line repeated \d{1,9} more times?\]")
# A class defined in a function is "module.function.<locals>.Name".
_EXCEPTION_LINE = re.compile(
    r"((?:(?:[A-Za-z_]\w{0,100}|<locals>|<lambda>)\.){0,20}[A-Za-z_]\w{0,100})(?::(.*))?", re.DOTALL
)
_EXCEPTION_NAME = re.compile(r".*(?:Error|Exception|Exit|Interrupt|Iteration|Warning|Group)", re.DOTALL)

_LIST_BREAK = re.compile(r"[\s,;]+")
_CAMEL_BREAK = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NOT_WORD = re.compile(r"[^a-z0-9]+")


def _key_tokens(key: str) -> list[str]:
    """The words of a key in lower case: "clientEmail" and "client-email" are client, email."""
    return [t for t in _NOT_WORD.split(_CAMEL_BREAK.sub("_", key).lower()) if t]


def _is_sensitive_name(tokens: list[str]) -> bool:
    """Whether a key names contact data: by whole words, their plurals, or words run together."""
    for token in tokens:
        word = token.rstrip("0123456789")
        if word in SENSITIVE_KEY_TOKENS or word.removesuffix("s") in SENSITIVE_KEY_TOKENS:
            return True
        if word.startswith(_SENSITIVE_WORD_PARTS) or word.endswith(_SENSITIVE_WORD_PARTS):
            return True
    name = "_".join(("", *tokens, ""))
    return any(f"_{phrase}_" in name for phrase in _SENSITIVE_PHRASES)


def _is_alert_ref(value: Any) -> bool:
    return isinstance(value, str) and _ALERT_REF.fullmatch(value) is not None


def _cut_quoting_text(text: str) -> str:
    """``text`` up to the point where it starts to quote a row, an argument or an input."""
    match = _QUOTING_TEXT.search(text)
    if match is None:
        return text
    if match["title"]:
        return text[: match.end()]
    return f"{text[: match.end()].rstrip()} {_REDACTED}"


def _redact_quoted(text: str) -> str:
    """Everything from the first to the last quotation mark, as one ``[REDACTED]``.

    Postgres writes a value between quotes without escaping the quotes inside it, so pairing them
    would show parts of the value. A quotation that does not end reaches to the end of the text.
    """
    marks = list(_QUOTATION.finditer(text))
    if not marks:
        return text
    first, last = _ANY_QUOTE.search(text), marks[-1]
    start = min(first.start(), marks[0].start()) if first else marks[0].start()
    opens = text[last.end() : last.end() + 1].isalnum() and not text[: last.start()][-1:].isalnum()
    end = len(text) if opens or len(marks) % 2 else last.end()
    return text[:start] + _REDACTED + text[end:]


def _error_text(text: str) -> str:
    return _redact_quoted(_INPUT_VALUE.sub(f"input_value={_REDACTED}", _cut_quoting_text(text)))


def _word_count(text: str) -> int:
    words = sum(1 for word in _WORD_BREAK.split(text) if word)
    return words + len(_UNSPACED_LETTER.findall(text))


def _redacted_text(text: str) -> str:
    return f"[REDACTED:free_text len={len(text)}]"


def _redact_traceback(text: str, message: Callable[[str], str] | None = None) -> str:
    """Traceback text without its messages: headers, frames, source lines and class names stay.

    An exception's message can have any number of lines, so after the line with the class name
    everything is redacted until the next header, link sentence or group rule. ``message`` says
    what the first line of a message becomes (default: ``[REDACTED]``).
    """
    lines: list[str] = []
    # "start": no header or rule seen yet, or text that a SyntaxError quotes; "frames": a frame or
    # the exception follows; "source": the line after a frame; "message": inside a message.
    state, prefix = "start", ""
    # format_stack() text has no header, so its first line may be a frame.
    first = True
    for raw in text.split("\n"):
        if state != "source" or not raw.startswith(prefix):
            match = _GROUP_PREFIX.match(raw)
            prefix = match.group() if match else ""
        line = raw[len(prefix) :]
        if _GROUP_RULE.fullmatch(raw):
            state, prefix, line = "frames", "", raw
        elif _TRACEBACK_HEADER.fullmatch(line):
            state = "frames"
        elif _TRACEBACK_LINK.fullmatch(line):
            state = "message"
        elif not line.strip():
            pass
        elif (first or state in ("frames", "source")) and (frame := _FRAME.fullmatch(line)):
            state = "source" if frame[1] else "start"
        elif state == "source" and _SOURCE.fullmatch(line):
            state = "frames"
        elif state == "frames" and _MARKER.fullmatch(line):
            pass
        elif state in ("frames", "source") and _REPEATED.fullmatch(line):
            pass
        else:
            named = _EXCEPTION_LINE.fullmatch(line) if state != "message" else None
            if named and (state != "start" or _EXCEPTION_NAME.fullmatch(named[1])):
                state = "message"
                if named[2] is not None:
                    shown = message(named[2].strip()) if message else _REDACTED
                    line = f"{named[1]}: {shown}"
            else:
                if state != "start" and not line.startswith(" ") and line != _REDACTED:
                    # A class name that is not known as one: the lines after it are its message.
                    # What an earlier pass left in place of a line says nothing about the next one.
                    state = "message"
                elif state == "source":
                    state = "frames"
                line = _REDACTED
        first = first and not line.strip()
        line = prefix + line
        # A long message is one line, not thousands.
        repeats = bool(lines) and lines[-1] == line
        if not (repeats and (line.endswith(_REDACTED) or not line.strip(" |"))):
            lines.append(line)
    return "\n".join(lines)


def _free_name(name: str, taken: Mapping[str, Any], next_suffix: dict[str, int]) -> str:
    """``name``, or ``name#2``, ``name#3``... if it is taken. The count goes on from the last one:
    starting again for every masked key of a large mapping takes seconds."""
    if name not in taken:
        return name
    suffix = next_suffix.get(name, 2)
    while f"{name}#{suffix}" in taken:
        suffix += 1
    next_suffix[name] = suffix + 1
    return f"{name}#{suffix}"


class _UnrenderableError(Exception):
    """A value whose own code failed while it was read."""


def _read(render: Callable[[], Any]) -> Any:
    """What ``render`` returns. Its exception can quote the value, so it is not passed on."""
    try:
        return render()
    except Exception:
        raise _UnrenderableError from None


class _Rule(Enum):
    """What happens to a string, by the key that holds it."""

    REDACT = "redact"  # never shown
    SENSITIVE = "sensitive"  # contact data: masked
    SENSITIVE_PART = "sensitive_part"  # inside a container of contact data: short numbers too
    TRACEBACK = "traceback"
    FREE_TEXT = "free_text"  # codes only; a container is replaced
    LOCATION = "location"  # as FREE_TEXT, and a path stays
    TEXT = "text"  # codes only; a container keeps its structure
    ERROR = "error"
    SAFE = "safe"
    OTHER = "other"


_CONTACT_RULES = (_Rule.SENSITIVE, _Rule.SENSITIVE_PART)


def _key_rule(key: str) -> _Rule:
    tokens = _key_tokens(key)
    name = "_".join(tokens)
    if name in SAFE_KEYS:
        return _Rule.SAFE
    if name in ALWAYS_REDACT_KEYS or name.endswith(_ALWAYS_REDACT_ENDINGS):
        return _Rule.REDACT
    if name in TRACEBACK_KEYS:
        return _Rule.TRACEBACK
    if name in (_ERROR_LIST_KEY, _DETAIL_KEY):
        return _Rule.TEXT
    if name == _LOCATION_KEY:
        return _Rule.LOCATION
    if name in FREE_TEXT_KEYS:
        return _Rule.FREE_TEXT
    if name in ERROR_KEYS:
        return _Rule.ERROR
    return _Rule.SENSITIVE if _is_sensitive_name(tokens) else _Rule.OTHER


class LogEventSanitizer:
    """Apply the log policy to one event: a rule per key, then the PHI patterns.

    It returns a new dict that holds JSON-friendly data and is safe to sanitize again: a second
    pass changes nothing. ``sanitizer`` brings the patterns and the masking settings.
    """

    def __init__(self, sanitizer: PHISanitizer) -> None:
        self.source = sanitizer
        # One class, never alternatives that can match the same text: that would be exponential.
        run = rf"[*{re.escape(sanitizer._detector._settings.mask_character)}]+"
        # What the masking of this module leaves behind, e.g. "******5309" or "j***@example.com".
        self._masked = re.compile(
            rf"{run}\d{{0,4}}|(?:{run}-){{2}}\d{{4}}|\S{run}(?:\S|(?:@|%40)[A-Za-z0-9.\-]{{1,253}})"
        )

    def sanitize_event(self, event_dict: Mapping[Any, Any]) -> dict[str, Any]:
        """The event with every value reduced to what its key allows."""
        event = event_dict.get("event")
        fixed_reason = isinstance(event, str) and event in _FIXED_REASON_EVENTS
        return self._mapping(event_dict, 0, strict=False, fixed_reason=fixed_reason)

    def _mapping(
        self,
        mapping: Mapping[Any, Any],
        depth: int,
        *,
        strict: bool,
        contact: bool = False,
        fixed_reason: bool = False,
    ) -> dict[str, Any]:
        items = _read(lambda: list(mapping.items()))
        names = {key for key, _ in items if isinstance(key, str)}
        # An errors() dict, logged as it is or spread into the event: "loc" can be a sender's key.
        error_dict = names >= _ERROR_DICT_KEYS and not names.isdisjoint(_ERROR_DICT_TEXT)
        result: dict[str, Any] = {}
        next_suffix: dict[str, int] = {}
        for raw_key, value in items:
            key = self._key(raw_key)
            if contact and not _FIELD_KEY.fullmatch(key):
                key = _MASKED_KEY
            rule = _key_rule(key)
            if error_dict and (key == "loc" or key in _ERROR_DICT_TEXT):
                rule = _Rule.REDACT
            elif contact:
                # "line1" or "home" says nothing by itself: what holds it is contact data.
                rule = rule if rule is _Rule.REDACT else _Rule.SENSITIVE_PART
            elif key == "reason" and fixed_reason:
                rule = _Rule.SAFE
            elif strict and rule in (_Rule.SAFE, _Rule.ERROR, _Rule.OTHER):
                rule = _Rule.TEXT
            elif depth and rule is _Rule.SAFE:
                # Only the event's own fields are known to be written by code.
                rule = _Rule.OTHER
            name = _free_name(key, result, next_suffix)
            if not depth and key == _ALERT_REF_KEY and _is_alert_ref(value):
                result[name] = value
                continue
            below = strict or key == _DETAIL_KEY
            try:
                result[name] = self._value(value, rule, depth + 1, strict=below)
            except _UnrenderableError:
                result[name] = "[REDACTED:unrenderable]"
        return result

    def _key(self, key: Any) -> str:
        """A key as text; text that is no identifier becomes ``[key]``."""
        try:
            text = _read(lambda: str(key))
        except _UnrenderableError:
            return _MASKED_KEY
        if _PLAIN_KEY.fullmatch(text):
            return text
        if _word_count(text) >= PROSE_MIN_WORDS or _QUOTATION.search(text):
            return _MASKED_KEY
        return text if self.source.sanitize_string(text) == text else _MASKED_KEY

    def _value(self, value: Any, rule: _Rule, depth: int, *, strict: bool) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if rule is _Rule.REDACT:
            return _REDACTED
        if isinstance(value, Enum):
            if rule not in _CONTACT_RULES:
                return value
            value = value.value
        if isinstance(value, str):
            return self._string(value, rule)
        if isinstance(value, int | float | Decimal | datetime | date | time | UUID):
            return self._scalar(value, rule)
        if isinstance(value, BaseException):
            return f"{type(value).__name__}: {_REDACTED}"
        if isinstance(value, bytes | bytearray | memoryview):
            return f"[REDACTED:bytes len={len(value)}]"
        if isinstance(value, BaseModel):
            hidden = {n for n, field in type(value).model_fields.items() if not field.repr}
            model = value
            value = _read(lambda: model.model_dump(mode="json", exclude=hidden, warnings=False))
        if isinstance(value, Mapping | list | tuple | set | frozenset):
            is_mapping = isinstance(value, Mapping)
            replaced = rule in (_Rule.FREE_TEXT, _Rule.LOCATION)
            # A mapping is no traceback, and its own keys do not say that it quotes a message.
            if replaced or (is_mapping and rule is _Rule.TRACEBACK):
                kind = "dict" if is_mapping else type(value).__name__.lower()
                return f"[REDACTED:{kind[:64]} items={len(value)}]"
            if depth > MAX_DEPTH:
                return "[REDACTED:depth]"
            contact = rule in _CONTACT_RULES
            if is_mapping:
                return self._mapping(value, depth, strict=strict, contact=contact)
            if contact:
                rule = _Rule.SENSITIVE_PART
            return [self._value(item, rule, depth + 1, strict=strict) for item in value]
        return self._string(_read(lambda: str(value)), rule)

    def _scalar(self, value: Any, rule: _Rule) -> Any:
        """Numbers, dates and ids stay, unless the key says that they are a phone or a birthday."""
        if rule in _CONTACT_RULES and not isinstance(value, UUID):
            text = str(value)
            # A single short number can be a count ("email_count"); a part of a whole is not.
            part = rule is _Rule.SENSITIVE_PART
            if part or isinstance(value, date) or sum(map(str.isdigit, text)) >= 7:
                return self._string(text, rule)
        return value

    def _string(self, text: str, rule: _Rule) -> str:
        if _WHOLE_UUID.fullmatch(text):
            return text
        if rule is _Rule.TRACEBACK:
            if text.startswith("[REDACTED") and _PLACEHOLDER.fullmatch(text):
                return text
            return self._mask(_redact_traceback(text))
        if rule in _CONTACT_RULES:
            return self._sensitive(text)
        if rule is _Rule.SAFE:
            return self._mask(self._safe(text))
        if _PLACEHOLDER.fullmatch(text):
            return text
        if rule is _Rule.ERROR:
            masked = self._mask(_error_text(text))
            if len(masked) > _ERROR_TEXT_LIMIT:
                # Masked again: the cut can leave a number that reads like another pattern.
                masked = self._mask(masked[:_ERROR_TEXT_LIMIT])[:_ERROR_TEXT_LIMIT]
            return masked
        if rule is _Rule.OTHER:
            masked = self._mask(_redact_quoted(_cut_quoting_text(text)))
            is_prose = _word_count(masked) >= PROSE_MIN_WORDS and not _PLACEHOLDER.fullmatch(masked)
            return _redacted_text(text) if is_prose else masked
        return self._free_text(text, path=rule is _Rule.LOCATION)

    def _free_text(self, text: str, *, path: bool) -> str:
        """A code, a masked value or a validation error's title; anything else only as its length."""
        title = _cut_quoting_text(text)
        if _PLACEHOLDER.fullmatch(title):
            return title
        if len(text) <= _SHORT_TEXT:
            masked = self._mask(text)
            if not masked or _CODE_LIKE.fullmatch(masked) or self._masked.fullmatch(masked):
                return masked
            if path and _PATH_LIKE.fullmatch(masked):
                return masked
        return _redacted_text(text)

    def _safe(self, text: str) -> str:
        """Text written by code: only a quoted row, an input or an exception's message leaves it."""
        header = _TRACEBACK_IN_TEXT.search(text)
        if header is None:
            return _cut_quoting_text(text)
        start = text.rfind("\n", 0, header.start()) + 1
        if text[start : header.start()].strip(" +|"):
            start = header.start()
        before = _cut_quoting_text(text[:start])
        if before != text[:start]:
            before += "\n"  # the cut took the line break with it
        # An event can be a whole traceback (Starlette's lifespan failure).
        return before + _redact_traceback(text[start:], _error_text)

    def _sensitive(self, text: str) -> str:
        """Contact data: the pattern's mask if a pattern covers all of it, else first and last."""
        parts = [part for part in _LIST_BREAK.split(text) if re.search(r"\w|\*", part)]
        if _PLACEHOLDER.fullmatch(text) or all(map(self._masked.fullmatch, parts)):
            return text
        found = self.source._detector.detect(text)
        if found.contains_phi:
            rest, end = [], 0
            for match in found.matches:
                rest.append(text[end : match.start_pos])
                end = match.end_pos
            covered = not re.search(r"\w", "".join((*rest, text[end:])))
            # A mask that hides nothing does not count.
            if covered and found.masked_text != text:
                return found.masked_text
        return self.source._mask_sensitive_value(text)

    def _mask(self, text: str) -> str:
        return self.source.sanitize_string(text)


def create_phi_detector(settings: PHISettings | None = None) -> PHIDetector:
    """Factory function to create PHI detector."""
    return PHIDetector(settings)


def create_phi_sanitizer(detector: PHIDetector | None = None) -> PHISanitizer:
    """Factory function to create PHI sanitizer."""
    return PHISanitizer(detector)


def detect_phi(text: str) -> PHIDetectionResult:
    """Convenience function to detect PHI in text."""
    return PHIDetector().detect(text)


def mask_phi(text: str) -> str:
    """Convenience function to mask PHI in text."""
    return PHIDetector().detect(text).masked_text


_structlog_sanitizer: PHISanitizer | None = None
# The policy for log events, built from _structlog_sanitizer (tests replace that object).
_event_sanitizer: LogEventSanitizer | None = None
# Masks events logged while another event is being sanitized. Its detector never logs, so it
# cannot start another round of the chain (MVP-180).
_nested_sanitizer: LogEventSanitizer | None = None


def _quiet_copy(sanitizer: PHISanitizer) -> PHISanitizer:
    """The same settings and patterns as ``sanitizer``, with detection logging off."""
    detector = sanitizer._detector
    settings = detector._settings.model_copy(update={"log_detections": False})
    return PHISanitizer(PHIDetector(settings, detector._patterns))


def _sanitize_or_drop(sanitizer: LogEventSanitizer, event_dict: Mapping[Any, Any]) -> dict[str, Any]:
    """The sanitized event, or a fixed line when that fails: never an exception, never raw text."""
    try:
        return sanitizer.sanitize_event(event_dict)
    except Exception as exc:
        event = event_dict.get("event")
        shown = isinstance(event, str) and _PLAIN_EVENT.fullmatch(event) is not None
        return {"event": event if shown else "log_event", "sanitizer_error": type(exc).__name__}


def phi_sanitizer_processor(
    logger_: Any, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor that applies the log policy (``LogEventSanitizer``) to an event.

    Add to the structlog processor chain after ``format_exc_info`` and before the renderer:
        processors=[
            ...,
            phi_sanitizer_processor,
            structlog.processors.JSONRenderer(),
        ]

    Sanitizing an event never raises (MVP-315): an internal error gives the event's name, if it
    reads like one, and the error's type. Building the sanitizer does raise on invalid ``PHI_*``
    settings, so that a service does not start with them.

    Re-entry guard (MVP-180). Lines can be logged while an event is being sanitized: the
    stdlib DEBUG ``phi_detected`` counter, but also GC finalizers, ``__del__`` methods,
    asyncio's exception handler, signal handlers, and callbacks scheduled from there (they
    copy the context, guard included). Such a nested event is masked by ``_nested_sanitizer``.
    That sanitizer's detector never logs, so the chain never recurses and nothing is emitted
    unmasked.
    """
    global _structlog_sanitizer, _event_sanitizer, _nested_sanitizer
    if _phi_sanitizing.get():
        nested = _nested_sanitizer
        if nested is None:
            nested = _nested_sanitizer = LogEventSanitizer(
                PHISanitizer(PHIDetector(PHISettings(log_detections=False)))
            )
        return _sanitize_or_drop(nested, event_dict)
    if _structlog_sanitizer is None:
        _structlog_sanitizer = PHISanitizer()
    source, sanitizer = _structlog_sanitizer, _event_sanitizer
    if sanitizer is None or sanitizer.source is not source:
        # Built here, outside the guard, so a nested call (a finalizer, say) never has to.
        _nested_sanitizer = LogEventSanitizer(_quiet_copy(source))
        sanitizer = _event_sanitizer = LogEventSanitizer(source)
    token = _phi_sanitizing.set(True)
    try:
        return _sanitize_or_drop(sanitizer, event_dict)
    finally:
        _phi_sanitizing.reset(token)
