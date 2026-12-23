"""Solace-AI PHI Protection - Detection and masking of Protected Health Information.

This module provides a structlog processor (PHISanitizer) that automatically
redacts emails, phone numbers, SSNs, and other PHI patterns from log output.
Injected into the structlog chain before the renderer in all service main.py
files. See also: user-service api.py _mask_email() for explicit masking.
"""

from __future__ import annotations
import contextvars
import logging
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum
from typing import Any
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

# --- Phone numbers written as "+" and a country code (WS-09.F2) ---
# repr() and json.dumps write a no-break space, a bidi mark or a dash as an escape, and JSON
# inside JSON doubles its backslashes. The escapes are part of the pattern itself, so a caller
# that only searches DEFAULT_PATTERNS (the runtime's key and id checks) sees them too.
_ESCAPE = r"\\{1,16}"


def _phone_char(raw: str, escapes: str) -> str:
    """One character of the class ``raw``, or one of its escapes (a space joins UTF-8 bytes)."""
    return rf"(?:[{raw}]|{_ESCAPE}(?:{escapes.replace(' ', _ESCAPE)}))"


# Each class also lists what documents and East Asian input methods write: the minus sign, the
# full-width forms, the long vowel mark used as a dash, the middle dot.
_PHONE_PLUS = (
    r"(?:(?<!\\)"
    + _phone_char(
        r"+\uff0b\ufe62\u2795",
        "u002b|x2b|uff0b|ufe62|u2795|xef xbc x8b|xef xb9 xa2|xe2 x9e x95",
    )
    + r"|\+)"
)
_PHONE_BLANK = _phone_char(
    r" \t\u00a0\u2000-\u200a\u202f\u205f\u3000",
    "t|x09|x20|xa0|u(?:0009|0020|00a0|200[0-9a]|202f|205f|3000)"
    "|xc2 xa0|xe2 x80 x(?:8[0-9a]|af)|xe2 x81 x9f|xe3 x80 x80",
)
# Soft hyphen, zero-width space and joiners, direction marks, BOM.
_PHONE_ZERO_WIDTH = _phone_char(
    r"\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff",
    "xad|u(?:00ad|200[b-f]|202[a-e]|206[0-9]|feff)"
    "|xc2 xad|xe2 x80 x(?:8[b-f]|a[a-e])|xe2 x81 xa[0-9]|xef xbb xbf",
)
_PHONE_DASH = _phone_char(
    r"\-\u2010-\u2015\u2212\u30fc\ufe58\ufe63\uff0d",
    "u(?:002d|201[0-5]|2212|30fc|fe58|fe63|ff0d)"
    "|xe2 x80 x9[0-5]|xe2 x88 x92|xe3 x83 xbc|xef xb9 x(?:98|a3)|xef xbc x8d",
)
_PHONE_HYPHEN = rf"(?:{_PHONE_DASH}|{_phone_char(r'/\uff0f', '/|u002f|uff0f|xef xbc x8f')})"
_PHONE_DOT = _phone_char(r".\u00b7\uff0e", "xb7|u00b7|uff0e|xc2 xb7|xef xbc x8e")
# A space or two, with zero-width characters among them, or zero-width characters alone.
_PHONE_SPACE = rf"(?:{_PHONE_BLANK}|{_PHONE_ZERO_WIDTH})"
_PHONE_NOT_WIDE = r"(?!(?:[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]|\\{1,16}t){3})"
_PHONE_SPACES = rf"{_PHONE_NOT_WIDE}{_PHONE_SPACE}{{1,4}}"
_PHONE_SPACES_OR_NONE = rf"{_PHONE_NOT_WIDE}{_PHONE_SPACE}{{0,4}}"
# What may stand between two digits: a space or two, a dash or a slash (with or without spaces
# around it) or a dot, before or after it brackets around a code. ", ", ". " and " ." are not
# separators. It can be empty. Every quantifier is bounded, a separator reads in one way only and
# every step below takes exactly one digit, so the scan is linear.
_PHONE_OPEN = rf"{_phone_char(r'(\uff08', 'uff08|xef xbc x88')}{_PHONE_SPACES_OR_NONE}"
_PHONE_CLOSE = rf"{_PHONE_SPACES_OR_NONE}{_phone_char(r')\uff09', 'uff09|xef xbc x89')}"
_PHONE_GAP_NO_DOT = (
    rf"(?:{_PHONE_SPACES}(?:{_PHONE_HYPHEN}{_PHONE_SPACES_OR_NONE})?"
    rf"|{_PHONE_HYPHEN}{_PHONE_SPACES_OR_NONE})"
)
_PHONE_GAP = (
    rf"(?:{_PHONE_ZERO_WIDTH}{{0,2}}{_PHONE_DOT}{_PHONE_ZERO_WIDTH}{{0,2}}"
    rf"|{_PHONE_BLANK}{{1,2}}{_PHONE_DOT}{_PHONE_BLANK}{{1,2}}"
    rf"|{_PHONE_GAP_NO_DOT})"
)
_PHONE_SEP = rf"(?:{_PHONE_CLOSE})?{_PHONE_GAP}?(?:{_PHONE_OPEN})?"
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
# The last character of an escape ("\xa0", "\u2066", "\n") is neither a letter nor a digit.
_AFTER_ESCAPE = (
    r"(?:(?<=\\x[0-9a-f]{2})|(?<=\\u[0-9a-f]{4})|(?<=\\U[0-9a-f]{8})|(?<=\\[abfnrtv]))"
)
# "+" right after a digit is arithmetic or a version, unless that digit ends a long number.
_PHONE_START = (
    rf"(?:(?<!\w)|{_AFTER_ESCAPE}"
    rf"|(?:(?<=[^\W\d])|(?<=\d{{8}})){_PHONE_NOT_BUILD}){_PHONE_PLUS}{_PHONE_ZERO_WIDTH}{{0,2}}"
)
# A UTC offset followed by another number is not a phone. No area code starts with 0 or 1, and
# 200, 245, 300 and 400 are not area codes. +1345 is the Cayman Islands as well as +13:45, so
# it is not listed: a complete +1 number after it is masked.
_PHONE_NOT_OFFSET = (
    r"(?!1[01](?:00|15|30|45)(?!\d))(?!(?<=:\d\d:\d\d \+)1(?:200|245|300|400)(?!\d))"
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
    rf"|\d{{1,8}}{_PHONE_GAP}(?:{_PHONE_OPEN})?\d|\d{{8}}(?! {{0,2}}=))"
    # A dot: twice, with blanks around it, or before two digits or more and a further group. One digit
    # after the dot is a decimal ("x + 44.5 1024 8192").
    rf"|{_PHONE_DOT}\d{{1,7}}{_PHONE_DOT}\d"
    rf"|{_PHONE_BLANK}{{1,2}}{_PHONE_DOT}{_PHONE_BLANK}{{1,2}}\d{{1,8}}{_PHONE_GAP}\d"
    rf"|{_PHONE_DOT}\d{{2,7}}(?:{_PHONE_HYPHEN}\d|{_PHONE_GAP_NO_DOT}\d{{1,7}}{_PHONE_GAP}\d))"
    rf"|(?:\d{{3}}{_PHONE_GAP_NO_DOT}\d{{7}}|\d{{2}}{_PHONE_SPACED_DASH}\d{{7}}"
    rf"|\d{{3}}{_PHONE_SPACED_DASH}\d{{6}})(?!\d| {{0,2}}=))"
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
_INTERNATIONAL_PHONE = (
    rf"(?:{_PHONE_START}{_PHONE_NOT_OFFSET}{_PHONE_NOT_SIGNED}|{_PHONE_SPACED_PLUS})"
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
    r")(?!\d)"
)
# The escapes that a match can hold. Their digits are not the number's digits.
_PHONE_ESCAPES = re.compile(rf"{_ESCAPE}(?:x[0-9a-f]{{2}}|u[0-9a-f]{{4}})", re.IGNORECASE)

DEFAULT_PATTERNS: list[PHIPattern] = [
    # High-confidence patterns (0.90+) - reliable detection
    PHIPattern(
        phi_type=PHIType.SSN,
        pattern=r"\b\d{3}-\d{2}-\d{4}\b",
        confidence=0.95,
        description="SSN format XXX-XX-XXXX",
    ),
    PHIPattern(
        phi_type=PHIType.PHONE,
        pattern=r"\b\+1[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",
        confidence=0.95,
        # Kept for a "+1" right after a digit, which the international pattern leaves out.
        description="US phone with country code",
    ),
    PHIPattern(
        phi_type=PHIType.EMAIL,
        # Bounded runs keep the scan linear: the unbounded form took about 17 s on 64 KB of
        # "a." (MVP-180). No leading \b, so a local part over 64 characters is still masked.
        pattern=r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b",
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
        pattern=r"\bMRN[:\s#]*\d{6,12}\b",
        confidence=0.95,
        description="Medical Record Number",
    ),
    PHIPattern(
        phi_type=PHIType.PHONE,
        pattern=r"\b\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        confidence=0.90,
        description="US phone number",
    ),
    PHIPattern(
        phi_type=PHIType.CREDIT_CARD,
        pattern=r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
        confidence=0.90,
        description="Credit card number",
    ),
    # Medium-confidence patterns (0.80-0.89) - generally reliable
    PHIPattern(
        phi_type=PHIType.DATE_OF_BIRTH,
        pattern=r"\b(?:0[1-9]|1[0-2])/(?:0[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b",
        confidence=0.85,
        description="Date MM/DD/YYYY",
    ),
    PHIPattern(
        phi_type=PHIType.DATE_OF_BIRTH,
        pattern=r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b",
        confidence=0.85,
        description="Date YYYY-MM-DD",
    ),
    PHIPattern(
        phi_type=PHIType.IP_ADDRESS,
        pattern=r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
        confidence=0.85,
        description="IPv4 address",
    ),
    PHIPattern(
        phi_type=PHIType.HEALTH_PLAN,
        pattern=r"\b[A-Z]{3}\d{9}\b",
        confidence=0.80,
        description="Health plan beneficiary number",
    ),
    PHIPattern(
        phi_type=PHIType.SSN,
        pattern=r"\b\d{9}\b",
        confidence=0.80,
        description="SSN without dashes",
    ),
    PHIPattern(
        phi_type=PHIType.LICENSE_NUMBER,
        pattern=r"\b[A-Z]\d{7,8}\b",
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
        if "@" not in email:
            return mask_char * len(email)
        local, domain = email.rsplit("@", 1)
        masked_local = local[0] + mask_char * (len(local) - 1) if local else mask_char
        return f"{masked_local}@{domain}"

    def _mask_phone(self, phone: str, mask_char: str, visible: int) -> str:
        digits = re.sub(r"\D", "", _PHONE_ESCAPES.sub("", phone))
        if visible <= 0:
            # digits[-0:] is the whole string, so 0 (or a value that skipped validation) would
            # otherwise show every digit.
            return mask_char * len(digits)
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
        for pattern, regex in self._compiled:
            for match in regex.finditer(text):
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
        for key, value in data.items():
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
        sensitive_patterns = [
            "ssn",
            "social",
            "phone",
            "email",
            "address",
            "dob",
            "birth",
            "medical",
            "health",
            "card",
            "account",
        ]
        key_lower = key.lower()
        return any(p in key_lower for p in sensitive_patterns)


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
# Masks events logged while another event is being sanitized. Its detector never logs, so it
# cannot start another round of the chain (MVP-180).
_nested_sanitizer: PHISanitizer | None = None
# The _structlog_sanitizer that _nested_sanitizer was copied from.
_nested_source: PHISanitizer | None = None


def _quiet_copy(sanitizer: PHISanitizer) -> PHISanitizer:
    """The same settings and patterns as ``sanitizer``, with detection logging off."""
    detector = sanitizer._detector
    settings = detector._settings.model_copy(update={"log_detections": False})
    return PHISanitizer(PHIDetector(settings, detector._patterns))


def phi_sanitizer_processor(
    logger_: Any, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor that sanitizes PHI from log event dicts.

    Add to the structlog processor chain before the renderer:
        processors=[
            ...,
            phi_sanitizer_processor,
            structlog.processors.JSONRenderer(),
        ]

    Re-entry guard (MVP-180). Lines can be logged while an event is being sanitized: the
    stdlib DEBUG ``phi_detected`` counter, but also GC finalizers, ``__del__`` methods,
    asyncio's exception handler, signal handlers, and callbacks scheduled from there (they
    copy the context, guard included). Such a nested event is masked by ``_nested_sanitizer``.
    That sanitizer's detector never logs, so the chain never recurses and nothing is emitted
    unmasked.
    """
    global _structlog_sanitizer, _nested_sanitizer, _nested_source
    if _phi_sanitizing.get():
        nested = _nested_sanitizer
        if nested is None:
            nested = _nested_sanitizer = PHISanitizer(
                PHIDetector(PHISettings(log_detections=False))
            )
        return nested.sanitize_dict(event_dict)
    if _structlog_sanitizer is None:
        _structlog_sanitizer = PHISanitizer()
    sanitizer = _structlog_sanitizer
    if _nested_source is not sanitizer:
        # Built here, outside the guard, so a nested call (a finalizer, say) never has to.
        _nested_sanitizer, _nested_source = _quiet_copy(sanitizer), sanitizer
    token = _phi_sanitizing.set(True)
    try:
        return sanitizer.sanitize_dict(event_dict)
    finally:
        _phi_sanitizing.reset(token)
