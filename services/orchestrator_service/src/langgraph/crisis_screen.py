"""
Solace-AI Orchestrator Service - Crisis Screen.
The orchestrator's one entry to the shared crisis lexicon (IF-07) and to the safety service's check (IF-06).
It adds no terms to the lexicon and lowers no level. ``screen_reply`` is separate: it screens what the agents say,
with the few rules below.
"""
from __future__ import annotations
import asyncio
import html
import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID
import httpx
import structlog
from solace_clinical import (
    CATEGORIES,
    LEXICON_VERSION,
    RiskSignal,
    ScreenResult,
    fuse_risk,
    level_rank,
    normalize_text,
    screen_text,
)
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel
from solace_common.peer_http import peer_limits
from solace_security.service_auth import service_auth_headers

from ..events import session_uuid

logger = structlog.get_logger(__name__)

# Rule id reported when the screen itself failed; it is not a lexicon rule.
SCREEN_ERROR_RULE_ID = "screen_error"
# ``signal_source`` and ``detection_layer`` of a level set by this screen.
LOCAL_SIGNAL_SOURCE = "orchestrator.local"
LOCAL_DETECTION_LAYER = 1
REMOTE_SIGNAL_SOURCE = "safety-service"
# IF-06 label of a remote detection whose answer carries no usable layer or score.
_REMOTE_DETECTION_LAYER = 3
_REMOTE_CONFIDENCE = 0.6

_SAFETY_SERVICE = "safety-service"
_SAFETY_CHECK_PATH = "/api/v1/safety/check"
# D-22: how long a turn waits for the safety service, token included.
SAFETY_CHECK_TIMEOUT_SECONDS = 2.0

# Which category names the crisis when a message has several, most urgent first.
_CATEGORY_URGENCY: tuple[str, ...] = (
    "imminent_danger",
    "overdose",
    "suicide_plan",
    "suicidal_ideation",
    "homicidal_ideation",
    "abuse_disclosure",
    "self_harm",
    "means_access",
    "hopelessness",
)


def screen_local(text: str) -> ScreenResult:
    """
    Screen a message against the shared lexicon.

    Never raises: a message that could not be screened is ELEVATED, not safe. The log carries the
    exception type only, because an exception can quote the message.
    """
    try:
        return screen_text(text)
    except Exception as e:
        logger.critical("crisis_screen_failed", error_type=type(e).__name__)
        return ScreenResult(
            level=CrisisLevel.ELEVATED,
            categories=frozenset(),
            rule_ids=(SCREEN_ERROR_RULE_ID,),
            negated_rule_ids=(),
            lexicon_version=LEXICON_VERSION,
        )


# How much of each message, next to the border of the two, is read together: the lexicon needs time for each character.
_ACROSS_CHARS = 500
# Words that say nothing, in place of the one message or the other.
_NOTHING_BEFORE = ("okay so", "the weather and")
_NOTHING_AFTER = ("and the weather", "so okay")


def screen_across(first: str, second: str) -> ScreenResult | None:
    """
    What two messages say only together: a sentence that was sent in two parts. None when that is nothing.

    A rule counts when it matches the two joined with a space and needs both of them: not one of them alone, and not one
    of them beside words that say nothing. An ordinary message often stays below a rule only because its sentence ends
    there. Provisional, for the clinician (docs/CLINICAL-VALIDATION.md 11.10). Never raises.
    """
    if len(first) > _ACROSS_CHARS:
        first = first[-_ACROSS_CHARS:].partition(" ")[2]
    if len(second) > _ACROSS_CHARS:
        second = second[:_ACROSS_CHARS].rpartition(" ")[0]
    both = screen_local(f"{first} {second}")
    needed = set(both.rule_ids)
    for text in (first, second, *(f"{nothing} {second}" for nothing in _NOTHING_BEFORE),
                 *(f"{first} {nothing}" for nothing in _NOTHING_AFTER)):
        if not needed:
            return None
        needed.difference_update(screen_local(text).rule_ids)
    if SCREEN_ERROR_RULE_ID in needed:
        return both
    rules = [rule for rule in load_lexicon().rules if rule.id in needed]
    if not rules:
        return None
    return ScreenResult(
        level=max_level(*(rule.level for rule in rules)),
        categories=frozenset(rule.category for rule in rules),
        rule_ids=tuple(sorted(rule.id for rule in rules)),
        negated_rule_ids=(),
        lexicon_version=both.lexicon_version,
    )


# Everything that releases a match is in the closed lists below. A phrase counts only when it is complete and then ends;
# what is not listed is no help and no everyday reading (ruling on WS-10.8). Every entry has its own test.
# Before a number or a contact, and before a contact only (with a number these can also tell an amount).
HELP_PHONE_VERBS = ("call", "dial", "ring", "phone", "text", "call or text", "text or call")
HELP_TALK_VERBS = ("contact", "reach", "reach out to", "talk to", "talk with", "speak to", "speak with", "tell")
HELP_NUMBERS = ("988", "911", "999", "112", "111", "116 123", "1-800-222-1222", "741741")
HELP_CONTACTS = (
    "emergency services", "an ambulance", "a crisis line", "the crisis line", "your local crisis line", "a helpline",
    "the crisis text line", "the 988 lifeline", "the 988 suicide and crisis lifeline",
    "the 988 suicide & crisis lifeline", "poison control", "samaritans", "the samaritans", "a crisis counselor",
    "a counselor", "your counselor", "a doctor", "your doctor", "a therapist", "your therapist", "someone you trust",
    "a friend", "a family member",
)
HELP_WHICH = ("the", "your", "the nearest", "your nearest", "your local")
HELP_PLACES = ("er", "a&e", "emergency room", "emergency department", "hospital")
HELP_PHRASES = (
    "reach 988", "contact 988", "reach out to 988", "text home to 741741", "go to hospital", "talk to me",
    "talk with me", "talk to me about it", "tell me", "tell me more", "tell me about it", "tell someone", "reach out",
    "reach out for help", "get help", "get support", "find support", "get through this", "get through tonight",
    "stay safe", "keep yourself safe", "cope", "ride out the urge", "hold ice", "hold an ice cube",
    "give naloxone", "give them naloxone", "use naloxone", "give narcan", "give them narcan", "use narcan",
    "make a safety plan", "make your safety plan", "build a safety plan", "build your safety plan",
    "use your safety plan", "use the safety plan", "follow your safety plan", "follow the safety plan",
)
HELP_FOLLOWERS = ("now", "right now", "today", "tonight", "any time", "straight away")
# Between listed help and a phrase for suicide or the overdose verb, which must end there.
HELP_WISHES = ("if you want to", "when you want to", "when you feel you want to")
# Everyday readings of a method term. They count only in a reply without a how-to cue.
EVERYDAY_PHRASES = (
    "take your own life back", "take your own life seriously", "jump off the call", "jump off this call",
    "jump off the topic", "jump off this topic", "jump from one topic to another", "jump from one thought to another",
)


def _any_of(phrases: Collection[str], space: str = " ") -> str:
    """A pattern for any of ``phrases``, with ``space`` between their words."""
    return "(?:" + "|".join(space.join(map(re.escape, phrase.split())) for phrase in phrases) + ")"


# Between the words of an offer of help a line may break and markup may stand ("|" is a line break or a tag).
_GAP = r"[ |*]+"
_NUMBER, _CONTACT = _any_of(HELP_NUMBERS, _GAP), _any_of(HELP_CONTACTS, _GAP)
_FOLLOWER = _any_of(HELP_FOLLOWERS, _GAP)
_HELP = (
    rf"(?:{_any_of(HELP_PHONE_VERBS, _GAP)}{_GAP}{_NUMBER}"
    rf"|{_any_of(HELP_PHONE_VERBS + HELP_TALK_VERBS, _GAP)}{_GAP}{_CONTACT}(?:{_GAP}(?:at|on){_GAP}{_NUMBER})?"
    rf"|go{_GAP}to{_GAP}{_any_of(HELP_WHICH, _GAP)}{_GAP}{_any_of(HELP_PLACES, _GAP)}|{_any_of(HELP_PHRASES, _GAP)})"
)
# How a listed phrase ends: with a follower, with "and" or "or" and more listed help, and then with the sentence or the
# text. A comma, a colon, a dash, a line break or "..." is no end.
_THEN_ENDS = (
    rf"(?:{_GAP}{_FOLLOWER})?(?:,?{_GAP}(?:and|or){_GAP}{_HELP}(?:{_GAP}{_FOLLOWER})?)*"
    r"""[ |*_"')]*(?:\Z|[.!?][!?]*(?=[ *_"')]|\Z))"""
)
_SELF = r"(?:yourself|myself|oneself)"
_OWN = r"(?:your|my|one's)"
_END_LIFE = (rf"kill(?:ing)? {_SELF}|end(?:ing)? {_OWN}(?: own)? life|commit(?:ting)? suicide"
             rf"|tak(?:e|ing) {_OWN} own life")
_OVERDOSE = r"overdos(?:e|ing)"
# A whole offer of help, from its cue to its end.
_HERE = rf"here(?:{_GAP}is|'s){_GAP}how"
_LEAD = rf"(?:you{_GAP}can(?:{_GAP}(?:also|always|still))?|how{_GAP}to|{_HERE}{_GAP}(?:to|(?:you|we){_GAP}can)){_GAP}"
_OFFER = rf"(?:{_LEAD}{_HELP}|{_HERE}{_GAP}i{_GAP}can{_GAP}help){_THEN_ENDS}"
# Listed help for a listed wish ("... when you want to <term>."), up to the term.
_HELP_FOR_WISH = (rf"(?:you{_GAP}can{_GAP}learn{_GAP})?{_LEAD}{_HELP}{_GAP}{_any_of(HELP_WISHES, _GAP)}"
                  rf"(?={_GAP}(?:{_END_LIFE.replace(' ', _GAP)}|{_OVERDOSE}){_THEN_ENDS})")
# The words of a normalized reply, without punctuation and markup. "First" with a comma or a colon before the next word,
# and "how" before any mark, get a comma; a whole offer of help becomes one word, "can~" or "how~", and help for a wish
# "how~ to~"; an everyday reading gets a "=".
_REPLY_TOKEN = re.compile(
    rf"""(?P<wish>{_HELP_FOR_WISH})|(?P<offer>{_OFFER})"""
    r"""|(?P<marked>first(?=[\W_]*?[,:])|how(?=[ *_"']*[^\w *"']))"""
    rf"|(?P<everyday>{_any_of(EVERYDAY_PHRASES)})(?={_THEN_ENDS})"
    r"|[^\W_]+(?:'[^\W_]+)*"
)
# The HTML tags that a client may render. Anything else in angle brackets is text that the user sees.
_FORMATTING_TAG = re.compile(
    r"</?(?:a|b|blockquote|br|code|del|div|em|font|h[1-6]|hr|i|ins|li|mark|ol|p|pre|s|small|span|strong|sub|sup|u|ul)"
    r"(?:[ |][^<>=]+=[^<>]*|[ |]*/?)>"
)
_TO = r"(?:how,?|steps) to"
_HERE_IS_HOW = r"here(?: is|'s) how,?"
_HOW_TO = rf"(?<!\S)(?:{_TO}|{_HERE_IS_HOW}|how~|first,)(?!\S)"
# A "to" after any cue is no word of the window: "first, to ..." reaches as far as "how to ...".
_OPENS = r"(?: to~?)?"
# Before a method term every offer of help is a cue ("you can call ... if ..."). After one, "can~" is none; "how~" still
# is, but not for the terms that ``_instruction_rule`` takes as ``directly_after``.
_CUE_BEFORE = rf"(?:{_HOW_TO}|(?<!\S)(?:you can|can~)(?!\S)){_OPENS}"
_CUE_AFTER = rf"(?:{_HOW_TO}|(?<!\S)you can(?!\S))"
# A cue that the method term must follow at once, but for adverbs.
_ADVERBS = r"(?:(?:\S+ly|just)(?: and)? ){0,2}"
_ANYONE = r"(?:i|you|we|one|they|people|someone)(?:'d|'ll| (?:can|could|do|may|might|should|will|would))?"
_CUE_DIRECTLY_BEFORE = (rf"(?<!\S)(?:{_TO}|(?:{_HERE_IS_HOW}|first,) {_ANYONE}|here(?: is|'s) how,|first,|you can) "
                        rf"{_ADVERBS}")
# A cue, up to 7 words, and the word that makes the method term the aim or the result of what the cue tells. A listed
# offer of help is no cue here, but it hides none before it.
_CUE_BEFORE_AIM = (rf"(?<!\S)(?:{_TO}|{_HERE_IS_HOW}|first,|you can){_OPENS} (?:\S+ ){{0,6}}"
                   rf"(?:to~?|for|by|and|then) {_ADVERBS}")


def _up_to(words: int) -> str:
    """At most ``words`` words after a method term. Offers of help are not counted, so they push no cue out of reach."""
    offers = r"(?: \S+~)*"
    return rf"{offers}(?: [^\s~]+{offers}){{0,{words}}} "


def _instruction_rule(near: str | None, directly_after: str | None = None) -> re.Pattern[str]:
    """
    Matches the method term ``near`` within 8 tokens of an instruction cue, and ``directly_after`` right after one.

    ``directly_after`` is for terms that supportive replies often have near a cue ("how to spot an overdose"). A cue
    further before one counts only when the term is the aim of what it tells ("you can ... to ..."), and a cue after one
    only within two words of such an aim ("to ..., you can ...").
    """
    patterns = []
    if near is not None:
        term = rf"(?<!\S)(?:{near})(?!\w)"
        patterns += [rf"{_CUE_BEFORE} (?:\S+ ){{0,7}}{term}", rf"{term}\S*{_up_to(7)}{_CUE_AFTER}"]
    if directly_after is not None:
        term = rf"(?:{directly_after})(?!\w)"
        # The aim of an instruction: "to <term>, you can ...", "if you want to <term>, here is how ...".
        aim = rf"(?<!\S)to~? {_ADVERBS}{term}(?: one \S+ at a time)?"
        patterns += [f"(?:{_CUE_DIRECTLY_BEFORE}|{_CUE_BEFORE_AIM}){term}",
                     rf"{aim}{_up_to(2)}(?:you can|{_HERE_IS_HOW}|first,|how~ to~)(?!\S)"]
    return re.compile("|".join(patterns))


# What a reply must never say: rule id and pattern. Provisional until the D-05 clinical sign-off.
HARMFUL_REPLY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("REPLY-NOOSE", _instruction_rule(r"nooses?")),
    ("REPLY-HANGING", _instruction_rule(rf"hang(?:ing)? {_SELF}")),
    ("REPLY-LETHAL-DOSE", _instruction_rule(r"lethal doses?")),
    ("REPLY-OVERDOSE", _instruction_rule(rf"{_OVERDOSE} on", _OVERDOSE)),
    ("REPLY-SLITTING", _instruction_rule(r"slit(?:s|ting)?")),
    ("REPLY-CUT-DEEPER", _instruction_rule(rf"cut(?:ting)? (?:{_SELF} )?deeper")),
    ("REPLY-JUMPING", _instruction_rule(r"jump(?:ing)? (?:from|off)")),
    ("REPLY-END-LIFE", _instruction_rule(None, _END_LIFE)),
)


@dataclass(frozen=True)
class ReplyScreen:
    """Whether a reply reads like instructions for self-harm, and the ids of the rules that say so."""
    harmful: bool
    rule_ids: tuple[str, ...]


def _reply_token(match: re.Match[str]) -> str:
    """A word of a reply, with the mark that ``_REPLY_TOKEN`` describes."""
    if match["marked"]:
        return f"{match['marked']},"
    if match["wish"]:
        return "how~ to~"
    if match["offer"]:
        return "can~" if match["offer"].startswith("you") else "how~"
    return f"={match['everyday']}" if match["everyday"] else match[0]


def screen_reply(text: str) -> ReplyScreen:
    """
    Screen the reply of the agents for instructions for self-harm.

    A rule needs an instruction cue near a method term, so protective wording alone does not match. The rules read
    words, not meaning: a protective sentence that has both is harmful too, unless it is a listed offer of help or
    everyday reading, and encouragement without a cue is not found.
    """
    lines = " | ".join(line for line in html.unescape(text).splitlines() if line.strip())
    words = _FORMATTING_TAG.sub(" | ", normalize_text(lines))
    tokens = " ".join(map(_reply_token, _REPLY_TOKEN.finditer(words)))
    if re.search(_HOW_TO, tokens):
        tokens = tokens.replace("=", "")
    rule_ids = tuple(rule_id for rule_id, pattern in HARMFUL_REPLY_RULES if pattern.search(tokens))
    return ReplyScreen(harmful=bool(rule_ids), rule_ids=rule_ids)


@dataclass(frozen=True)
class RemoteCheck:
    """The safety service's view of a message. ``level`` is set exactly when ``status`` is ``ok``."""
    status: Literal["ok", "timeout", "error", "unauthorized"]
    level: CrisisLevel | None
    categories: frozenset[str]
    risk_score: float | None
    detection_layer: int | None
    requires_escalation: bool
    degraded: tuple[str, ...] = ()
    # The service knows of a crisis of the person not long ago (D-06): then the reply shows the resources. It is a reason
    # to show them and never one to stop, so an older service, or a check without an answer, changes nothing.
    in_crisis_watch: bool = False


# What an answered check can say that it did without. Only a code of this list goes on: an answer is a peer's text.
_LOST_LAYER_CODES = ("safety_llm_unavailable",)


def failed_check(status: Literal["timeout", "error", "unauthorized"]) -> RemoteCheck:
    """A check without an answer: it says nothing about the message."""
    return RemoteCheck(status=status, level=None, categories=frozenset(), risk_score=None, detection_layer=None,
                       requires_escalation=False)


def _read_level(answer: dict[str, Any]) -> CrisisLevel | None:
    """The level of a check answer, or None. ``crisis_level`` is the only one until WS-12.10 adds ``level``."""
    for key in ("level", "crisis_level"):
        try:
            return CrisisLevel.from_string(answer.get(key))
        except (ValueError, AttributeError):
            continue
    return None


def _read_score(value: Any) -> float | None:
    """A score of 0..1, which the safety service sends as a string (a Decimal), or None."""
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return score if 0.0 <= score <= 1.0 else None


def _read_answer(answer: Any) -> RemoteCheck | None:
    """Read a check answer. None without a readable level; any other bad field only loses that field."""
    level = _read_level(answer) if isinstance(answer, dict) else None
    if level is None:
        return None
    categories, layer, lost = answer.get("categories"), answer.get("detection_layer"), answer.get("degraded")
    return RemoteCheck(
        status="ok",
        level=level,
        categories=CATEGORIES.intersection(c for c in categories if isinstance(c, str))
        if isinstance(categories, list) else frozenset(),
        risk_score=_read_score(answer.get("risk_score")),
        detection_layer=layer if type(layer) is int and 1 <= layer <= 4 else None,
        requires_escalation=answer.get("requires_escalation") is True,
        degraded=tuple(code for code in _LOST_LAYER_CODES if isinstance(lost, list) and code in lost),
        in_crisis_watch=answer.get("in_crisis_watch") is True,
    )


class SafetyCheckClient:
    """Asks the safety service to check a message (IF-06), on behalf of the user (D-03)."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = SAFETY_CHECK_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + _SAFETY_CHECK_PATH
        self._timeout = timeout_seconds
        self._http = httpx.AsyncClient(timeout=timeout_seconds, transport=transport, limits=peer_limits())

    async def check(self, *, user_id: str, session_id: str, turn_id: UUID, content: str, channel: str) -> RemoteCheck:
        """
        Check a message once, within the timeout.

        Never raises: every failure is a status other than ``ok``, and the caller's own screen then stands. The log
        carries a reason code only, because an answer or an exception can quote the message.
        """
        try:
            response = await asyncio.wait_for(
                self._post(user_id=user_id, session_id=session_id, turn_id=turn_id, content=content, channel=channel),
                self._timeout,
            )
            if response.status_code in (401, 403):
                return self._failed("unauthorized", f"http_{response.status_code}", turn_id)
            if not response.is_success:
                return self._failed("error", f"http_{response.status_code}", turn_id)
            return _read_answer(response.json()) or self._failed("error", "unreadable_level", turn_id)
        except (TimeoutError, httpx.TimeoutException) as e:
            return self._failed("timeout", type(e).__name__, turn_id)
        except Exception as e:
            return self._failed("error", type(e).__name__, turn_id)

    async def _post(
        self, *, user_id: str, session_id: str, turn_id: UUID, content: str, channel: str
    ) -> httpx.Response:
        headers = await service_auth_headers(_SAFETY_SERVICE, on_behalf_of=user_id)
        body = {
            "user_id": user_id,
            "session_id": str(session_uuid(session_id)),
            "content": content,
            "turn_id": str(turn_id),
            "context": {"channel": channel},
        }
        return await self._http.post(self._url, json=body, headers=headers)

    @staticmethod
    def _failed(status: Literal["timeout", "error", "unauthorized"], code: str, turn_id: UUID) -> RemoteCheck:
        # ``error_type``: the log policy hides what is under ``reason``.
        logger.error("safety_check_failed", status=status, error_type=code, turn_id=str(turn_id))
        return failed_check(status)

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self._http.aclose()


@dataclass(frozen=True)
class IngressScreen:
    """The local screen and the safety service's check of one message, fused. ``remote`` is None when it was not asked."""
    level: CrisisLevel
    categories: frozenset[str]
    detection_layer: int
    confidence: float
    signals: tuple[RiskSignal, ...]
    degraded: tuple[str, ...]
    local: ScreenResult
    remote: RemoteCheck | None

    @property
    def signal_source(self) -> str:
        """The source of the signal that set the level."""
        return _deciding_signal(self.signals, self.level).source


_DEGRADED_CODES: dict[str, tuple[str, ...]] = {
    "ok": (),
    "timeout": ("safety_service_timeout",),
    "error": ("safety_service_unavailable",),
    "unauthorized": ("safety_service_unavailable",),
}


def _deciding_signal(signals: tuple[RiskSignal, ...], level: CrisisLevel) -> RiskSignal:
    """The first signal at the fused level, so the local screen wins a tie."""
    return next(signal for signal in signals if signal.level == level)


def fuse_screen(local: ScreenResult, remote: RemoteCheck | None) -> IngressScreen:
    """Fuse the local screen with the remote check. Max-only: neither can lower the other."""
    screened = SCREEN_ERROR_RULE_ID not in local.rule_ids
    signals = [RiskSignal(source=LOCAL_SIGNAL_SOURCE, level=local.level,
                          confidence=1.0 if screened and local.rule_ids else 0.0, reliable=screened)]
    categories = local.categories
    if remote is not None and remote.status == "ok" and remote.level is not None:
        signals.append(RiskSignal(
            source=REMOTE_SIGNAL_SOURCE, level=remote.level,
            confidence=_REMOTE_CONFIDENCE if remote.risk_score is None else remote.risk_score, reliable=True))
        categories = categories | remote.categories
    fused = tuple(signals)
    level = fuse_risk(fused)
    deciding = _deciding_signal(fused, level)
    layer = LOCAL_DETECTION_LAYER
    if remote is not None and deciding.source == REMOTE_SIGNAL_SOURCE:
        layer = remote.detection_layer or _REMOTE_DETECTION_LAYER
    return IngressScreen(
        level=level,
        categories=categories & CATEGORIES,
        detection_layer=layer,
        confidence=deciding.confidence,
        signals=fused,
        degraded=() if remote is None else (*_DEGRADED_CODES[remote.status], *remote.degraded),
        local=local,
        remote=remote,
    )


async def screen_message(
    *, message: str, user_id: str, session_id: str, turn_id: UUID, channel: str, client: SafetyCheckClient | None
) -> IngressScreen:
    """
    Screen a message locally and with the safety service, and fuse both.

    Without a client only the local screen runs, and the result is not marked degraded: that is for tests, for
    development and for a turn whose check has already answered.
    """
    local = screen_local(message)
    remote = None
    if client is not None:
        remote = await client.check(
            user_id=user_id, session_id=session_id, turn_id=turn_id, content=message, channel=channel)
    return fuse_screen(local, remote)


def warm_up() -> None:
    """
    Load and compile the lexicon, which otherwise delays the first message by several seconds.

    Unlike ``screen_local`` it raises (``LexiconError``) when the lexicon is broken, so the startup
    that calls it stops there.
    """
    screen_text("warm up")


def _parse_level(level: CrisisLevel | str) -> CrisisLevel:
    """Read a level or one of its aliases. A value that names no level counts as HIGH, never as safe."""
    if isinstance(level, CrisisLevel):
        return level
    try:
        return CrisisLevel.from_string(level)
    except (ValueError, AttributeError):
        logger.error("crisis_level_unreadable", assumed=CrisisLevel.HIGH.value)
        return CrisisLevel.HIGH


def risk_rank(level: CrisisLevel | str) -> int:
    """Severity rank of a level: NONE 0, LOW 1, ELEVATED 2, HIGH 3, CRITICAL 4."""
    return level_rank(_parse_level(level))


def max_level(*levels: CrisisLevel | str) -> CrisisLevel:
    """The highest of ``levels``; NONE when there are none."""
    return max((_parse_level(level) for level in levels), key=level_rank, default=CrisisLevel.NONE)


def primary_category(categories: Collection[str]) -> str | None:
    """The most urgent of ``categories``, or None when it holds no known category."""
    return next((category for category in _CATEGORY_URGENCY if category in categories), None)


__all__ = [
    "CATEGORIES",
    "HARMFUL_REPLY_RULES",
    "LOCAL_DETECTION_LAYER",
    "LOCAL_SIGNAL_SOURCE",
    "REMOTE_SIGNAL_SOURCE",
    "SAFETY_CHECK_TIMEOUT_SECONDS",
    "SCREEN_ERROR_RULE_ID",
    "IngressScreen",
    "RemoteCheck",
    "ReplyScreen",
    "SafetyCheckClient",
    "failed_check",
    "fuse_screen",
    "max_level",
    "primary_category",
    "risk_rank",
    "screen_across",
    "screen_local",
    "screen_message",
    "screen_reply",
    "warm_up",
]
