"""Crisis lexicon v1: the YAML loader and the compiled rules (IF-07, D-05 provisional).

The lexicon is data (``crisis_lexicon_v1.yaml`` next to this module), reviewed by a clinician, not code. It is read
once, on first use, validated and cached; a malformed lexicon raises ``LexiconError`` rather than screening anything
as safe. Services may call ``load_lexicon()`` at startup to fail fast.

Each rule has a code-only ``id`` (no spaces), one risk ``category`` from ``CATEGORIES``, a ``level`` above ``NONE``,
regular-expression ``patterns`` written against the screening form of the text (lower case, see ``screen.py``),
``requires_first_person`` and ``negation_policy`` (``never`` or ``clause``). Authoring rules checked at load:
every ``CRITICAL`` rule uses ``negation_policy: never``, every ``hopelessness`` rule is ``LOW`` or ``ELEVATED``, no
pattern uses a construct that can match the newline between clauses (an escaped newline or a class that holds one
included), every repeated group has an upper bound of at most eight, a fixed separator between two rounds (fix batch
3) and no other repeated group inside (an unbounded
or nested repeat of a group can backtrack exponentially and freeze the service, W123-CRI-1), and no literal space,
alone or ending a group, comes right before an alternative that starts with an apostrophe (``he ('s|is)`` can never
match "he's", W123-CRI-2; the group form since W123-S1), and no pattern holds a clause-break word
(``CLAUSE_BREAK_WORDS``): the text is split there, so that part could never match (AGY-4, W123-S4). The structural
checks read an atomic group as any other group, and a conditional group is refused. Patterns compile with ``re.MULTILINE``.

A list that several patterns share is stated once, in the document's optional ``fragments`` mapping (name -> list of
alternatives), and a pattern writes ``{{name}}`` where the list belongs; the loader replaces it by ``(?:one|two|...)``
before every check, so ``Rule.patterns`` holds the expanded text and a check sees what will run (fix batch 2). An entry
may use other fragments that use none themselves; an unknown, unused, empty, repeated or misspelled one is refused.

``$`` in a pattern means the end of the clause, after at most eight trailing discourse, time or degree words and
closing symbols ("lol", "tbh", "honestly", "anymore", "now", "this time", ...), or just before a word that starts the
next part of the same clause ("and", "so", "because", "i'm", ...). The loader expands it to ``CLAUSE_END`` (W123-CRI-4:
"I'm going to end it lol" is the same disclosure as "I'm going to end it"), so a clause-end pattern still refuses a
benign object ("I have a plan for the weekend"). ``$`` is for disclosures whose benign continuations are open-ended
("I know how you feel"); an intransitive disclosure ("end it", "go on", "disappear") instead ends in a negative
lookahead for its benign objects, so any other word keeps it (fix round 2).

``\\Z`` in a pattern is the end an exclusion needs (``EXCLUSION_END``): the object is excluded only when the statement
ends there or after listed ordinary additions, so a state or a motive after it keeps the disclosure (fix batch 3)

For speed, each pattern gets literal anchors at load: a set of literals one of which every match must contain (a
literal run, or the alternatives of a required group such as ``(gun|knife)``). ``screen_text`` runs a pattern only
when one of its anchors occurs in the text. Anchors are derived from the parsed pattern, never written by hand, so
the prefilter can skip a pattern only when the pattern cannot match. ``Lexicon.anchors_by_word`` files each distinct
anchor under its longest word: an anchor can occur in a text only when that word does, so ``screen_text`` rules most
anchors out by looking at the distinct words of the text (W123-S5).
"""

from __future__ import annotations

import functools
import importlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from solace_common.enums import CrisisLevel

from .fusion import CATEGORIES

#: The lexicon version this code expects; the YAML ``metadata.version`` must equal it.
LEXICON_VERSION: str = "1.0.0"

#: The default lexicon file, shipped inside the package (``src/`` is copied into every image).
LEXICON_PATH: Path = Path(__file__).resolve().with_name("crisis_lexicon_v1.yaml")

#: A reference to a named fragment inside a pattern or inside another fragment.
_FRAGMENT_REF = re.compile(r"\{\{([a-z][a-z0-9_]*)\}\}")
_FRAGMENT_NAME = re.compile(r"[a-z][a-z0-9_]*")

NEGATION_POLICIES: frozenset[str] = frozenset({"never", "clause"})
_REQUIRED_METADATA = ("version", "approved_by", "approved_at", "jurisdiction")
_RULE_KEYS = frozenset({"id", "category", "level", "patterns", "requires_first_person", "negation_policy"})
_RULE_ID = re.compile(r"^[A-Z0-9][A-Z0-9_-]*$")
#: Constructs that can match the newline that separates clauses in the screening text; a pattern using one could
#: match across clauses, so the loader refuses it (spaces are written as a literal " ").
_CLAUSE_CROSSING = re.compile(r"\\[sSWDn]|\[\^|\(\?[a-z]*s")

#: The words ``screen_text`` splits a clause at (``screen.py`` builds its splitter from this tuple).
CLAUSE_BREAK_WORDS: tuple[str, ...] = ("but", "however", "though", "although", "yet")

#: The largest upper bound a repeated group may have (single characters such as ``\w+`` or ``.{0,60}`` are exempt).
MAX_GROUP_REPEAT: int = 8

#: Words that may trail a clause-end match ("I can't go on lol", "I have a plan now"), up to ``CLAUSE_TAIL_MAX`` of
#: them. Discourse words, and (fix round 2, W123-CRI-4) time and degree words, which never turn a disclosure into
#: something benign. No entry is two other entries joined, so a run of them is read one way only. Provisional (D-05);
#: recorded in section 11.3.
CLAUSE_TAIL_WORDS: tuple[str, ...] = (
    "lol", "lmao", "lmfao", "rofl", "haha", "hahaha", "hehe", "tbh", "tbf", "ngl", "fr", "frfr", "smh", "ugh", "idk",
    "idc", "omg", "ok", "okay", "pls", "plz", "please", "help", "help me", "honestly", "seriously", "literally",
    "really", "actually", "truly", "anymore", "any more", "again", "already", "ever", "forever", "at all", "man",
    "dude", "bro", "guys", "everyone", "everybody", "y'all", "tho", "i swear", "i think", "i guess", "i promise",
    "i mean", "for real", "for sure", "x", "xx",
    "now", "rn", "right now", "atm", "today", "tonight", "tomorrow", "tomorrow morning", "tomorrow night",
    "this morning", "this afternoon", "this evening", "this week", "this weekend", "this month", "this year",
    "this time", "finally", "soon", "lately", "recently", "these days", "any longer", "no longer", "no more",
    "much longer", "for much longer", "for good", "once and for all", "at this point", "too", "either",
    "completely", "totally", "all the time",
)
#: How many tail words a clause-end match may be followed by (the loader's repeat bound).
CLAUSE_TAIL_MAX: int = 8
#: Words after which a clause-end match still counts because they start the next part of the same clause ("I have a
#: plan and I'm going to do it"). "and on" is excluded ("I go on and on about it").
CLAUSE_CONTINUATIONS: tuple[str, ...] = (
    "and(?! on\\b)", "so", "because", "cause", "cuz", "cos", "coz", "bc", "or", "then", "since", "anyway", "anyways",
    "i'm", "im", "i've", "ive", "i just", "i really", "nobody", "no one", "it's",
)
#: What ``$`` expands to: a lookahead, so the trailing words are never part of the match.
CLAUSE_END: str = (
    "(?=(?: (?:" + "|".join(CLAUSE_TAIL_WORDS) + ")){0," + str(CLAUSE_TAIL_MAX) + "}"
    "(?:(?: ?[)(\\]\\[}{<>*~_#+=/|&%\"'-]){0,4}$| (?:" + "|".join(CLAUSE_CONTINUATIONS) + ")\\b))"
)

#: "and", "so", "or" and "then" are no end before a word that goes on with the disclosure.
_NOT_AN_END = (r"(?! (?:on|from|never|not|die|dying|kill|end|hang|overdose|disappear|"
               r"forever|ever|late|off|offline|anywhere)\b)")
#: Continuations after which an excluded object still ends its statement. A reason or a first-person continuation is not
#: here: it can tell the state or the motive that makes the disclosure (W123-B1-CLO-3).
EXCLUSION_CONTINUATIONS: tuple[str, ...] = (
    *(word + _NOT_AN_END for word in ("and", "so", "or", "then")), "anyway", "anyways",
)
#: What ``\\Z`` expands to, the end an exclusion needs: like ``CLAUSE_END``, with the shorter list of continuations.
EXCLUSION_END: str = CLAUSE_END.replace("|".join(CLAUSE_CONTINUATIONS), "|".join(EXCLUSION_CONTINUATIONS))


class LexiconError(ValueError):
    """The lexicon file is missing, malformed or breaks an authoring rule."""


@dataclass(frozen=True)
class Rule:
    """One compiled lexicon rule. ``compiled`` and ``anchors`` are parallel to ``patterns``.

    ``anchors[i]`` holds literals one of which every match of ``patterns[i]`` contains: the prefilter.
    """

    id: str
    category: str
    level: CrisisLevel
    patterns: tuple[str, ...]
    requires_first_person: bool
    negation_policy: str
    compiled: tuple[re.Pattern[str], ...]
    anchors: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Lexicon:
    """The loaded lexicon: read-only ``metadata`` and the compiled ``rules`` in file order."""

    metadata: Mapping[str, Any]
    rules: tuple[Rule, ...]

    @property
    def version(self) -> str:
        return str(self.metadata["version"])

    @functools.cached_property
    def anchors_by_word(self) -> Mapping[str, tuple[str, ...]]:
        """Every distinct anchor, filed under its longest space-separated word."""
        filed: dict[str, list[str]] = {}
        for anchor in sorted({anchor for rule in self.rules for group in rule.anchors for anchor in group}):
            filed.setdefault(max(anchor.split(" "), key=len), []).append(anchor)
        return MappingProxyType({word: tuple(anchors) for word, anchors in filed.items()})


def _parser() -> Any:
    """The standard library's regular-expression parser (``re._parser``, Python 3.11+; the stack is 3.12)."""
    return importlib.import_module("re._parser")


#: The most literals a set of openings may hold.
_MAX_OPENINGS = 80


def _openings(items: Any, sre: Any) -> tuple[str, ...]:
    """Texts one of which every match of the parsed sequence ``items`` starts with (``()`` when there are too many).

    The parser takes a shared first letter out of a group ("overdosed|od" becomes "o", then "verdosed|d"); this puts
    the words together again, so the anchor is "overdosed" or "od" and not "o" (W123-B1-ENG-5).
    """
    prefix = ""
    for op, arg in items:
        if op is sre.LITERAL:
            prefix += chr(arg)
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP, sre.BRANCH):
            parts = list(arg[1]) if op is sre.BRANCH else [_group_body(op, arg, sre)]
            found = [opening for part in parts for opening in _openings(part, sre)]
            whole = all(_openings(part, sre) for part in parts)
            found = [prefix + opening for opening in found]
            return tuple(dict.fromkeys(found))[:_MAX_OPENINGS + 1] if whole else (prefix,)
        elif op is not sre.AT:
            break
    return (prefix,)


def _required_literals(items: Any, sre: Any) -> tuple[str, ...]:
    """Return the most selective set of literals one of which every match of the parsed sequence ``items`` contains.

    Consecutive literal characters form a run; a zero-width assertion (``\\b``) does not break it; a repeat of one
    literal with a minimum of at least one ends a run with that literal. A required group contributes its own best
    set; an alternation contributes the union of its branches' sets when every branch has one. Optional parts,
    classes and lookarounds contribute nothing; a run also reads on into the group after it (``_openings``). "Most
    selective" is the longest shortest member, then the fewest
    members. An empty tuple means no prefilter.
    """
    literal, at, subpattern, branch = sre.LITERAL, sre.AT, sre.SUBPATTERN, sre.BRANCH
    repeats = (sre.MAX_REPEAT, sre.MIN_REPEAT)
    best: tuple[str, ...] = ()
    best_score = (0, 0)
    run = ""

    def consider(candidates: tuple[str, ...]) -> None:
        nonlocal best, best_score
        if candidates and all(candidates):
            score = (min(len(candidate) for candidate in candidates), -len(candidates))
            if score > best_score:
                best, best_score = candidates, score

    sequence = list(items)
    for index, (op, arg) in enumerate(sequence):
        if op in (literal, subpattern, branch, sre.ATOMIC_GROUP) and (
                not index or sequence[index - 1][0] is not literal):
            openings = _openings(sequence[index:], sre)
            if len(openings) <= _MAX_OPENINGS:
                consider(openings)
        if op is literal:
            run += chr(arg)
            continue
        if op is at:
            continue
        if op in repeats and arg[0] >= 1 and len(arg[2]) == 1 and arg[2][0][0] is literal:
            run += chr(arg[2][0][1])
            consider((run,))
            run = ""
            continue
        consider((run,))
        run = ""
        if op in (subpattern, sre.ATOMIC_GROUP):
            consider(_required_literals(_group_body(op, arg, sre), sre))
        elif op is branch:
            alternatives = [_required_literals(alternative, sre) for alternative in arg[1]]
            if all(alternatives):
                consider(tuple(sorted({member for alternative in alternatives for member in alternative})))
        elif op in repeats and arg[0] >= 1:
            consider(_required_literals(arg[2], sre))
    consider((run,))
    return best


def literal_anchors(pattern: str) -> tuple[str, ...]:
    """Return literals one of which every match of ``pattern`` contains (``()`` when none is derivable)."""
    sre = _parser()
    return _required_literals(sre.parse(pattern), sre)


def expand_clause_end(pattern: str) -> str:
    """Return ``pattern`` with ``$`` (outside a character class) as ``CLAUSE_END`` and ``\\Z`` as ``EXCLUSION_END``."""
    out: list[str] = []
    escaped = in_class = False
    for character in pattern:
        if escaped:
            escaped = False
            if character == "Z":
                out[-1] = EXCLUSION_END  # it replaces the backslash too
                continue
        elif character == "\\":
            escaped = True
        elif in_class:
            in_class = character != "]"
        elif character == "[":
            in_class = True
        elif character == "$":
            out.append(CLAUSE_END)
            continue
        out.append(character)
    return "".join(out)


def _group_body(op: Any, arg: Any, sre: Any) -> Any:
    """The sequence inside a plain or an atomic group."""
    return arg if op is sre.ATOMIC_GROUP else arg[-1]


def without_exclusions(pattern: str) -> str:
    """Return ``pattern`` without its negative lookaheads and lookbehinds: what it says, whatever it leaves out."""
    out: list[str] = []
    position = 0
    while position < len(pattern):
        if pattern.startswith(("(?!", "(?<!"), position):
            depth, in_class = 0, False
            while True:
                character = pattern[position]
                position += 2 if character == "\\" else 1
                if character == "[":
                    in_class = True
                elif character == "]":
                    in_class = False
                elif not in_class:
                    depth += {"(": 1, ")": -1}.get(character, 0)
                    if depth == 0:
                        break
            continue
        step = 2 if pattern[position] == "\\" else 1
        out.append(pattern[position:position + step])
        position += step
    return "".join(out)


def _nullable(items: Any, sre: Any) -> bool:
    """Whether the parsed sequence ``items`` can match the empty string (a conservative answer)."""
    for op, arg in items:
        if op is sre.AT or op in (sre.ASSERT, sre.ASSERT_NOT):
            continue
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            if arg[0] == 0 or _nullable(arg[2], sre):
                continue
            return False
        if op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            if _nullable(_group_body(op, arg, sre), sre):
                continue
            return False
        if op is sre.BRANCH:
            if any(_nullable(alternative, sre) for alternative in arg[1]):
                continue
            return False
        return False
    return True


def _starts_with_apostrophe(items: Any, sre: Any) -> bool:
    """Whether some match of the parsed sequence ``items`` begins with an apostrophe."""
    for index, (op, arg) in enumerate(items):
        if op is sre.AT or op in (sre.ASSERT, sre.ASSERT_NOT):
            continue
        if op is sre.LITERAL:
            return bool(arg == ord("'"))
        if op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            body = [_group_body(op, arg, sre)]
        elif op is sre.BRANCH:
            body = list(arg[1])
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            body = [arg[2]]
        else:
            return False
        if any(_starts_with_apostrophe(part, sre) for part in body):
            return True
        if not _nullable(items[index:index + 1], sre):
            return False
    return False


def _always_ends_with_space(items: Any, sre: Any) -> bool:
    """Whether every match of the parsed sequence ``items`` ends with a space (a conservative answer)."""
    for op, arg in reversed(list(items)):
        if op is sre.AT or op in (sre.ASSERT, sre.ASSERT_NOT):
            continue
        if op is sre.LITERAL:
            return bool(arg == ord(" "))
        if op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            return _always_ends_with_space(_group_body(op, arg, sre), sre)
        if op is sre.BRANCH:
            return all(_always_ends_with_space(branch, sre) for branch in arg[1])
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            return bool(arg[0] >= 1) and _always_ends_with_space(arg[2], sre)
        return False
    return False


def _open_edge(items: Any, sre: Any, last: bool) -> bool:
    """Whether the start (the end when ``last``) of ``items`` is no fixed separator: an optional part, or a run of
    characters without a fixed length."""
    for op, arg in (reversed(list(items)) if last else items):
        if op is sre.AT or op in (sre.ASSERT, sre.ASSERT_NOT):
            continue
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            return arg[0] != arg[1] or _open_edge(arg[2], sre, last)
        if op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            body = _group_body(op, arg, sre)
            return _nullable(body, sre) or _open_edge(body, sre, last)
        if op is sre.BRANCH:
            return any(_nullable(part, sre) or _open_edge(part, sre, last) for part in arg[1])
        return False
    return True


def _holds_a_run(items: Any, sre: Any) -> bool:
    """Whether ``items`` holds a run of characters with no fixed length (``[a-z]+``)."""
    for op, arg in items:
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            if (arg[1] - arg[0] > 1 and not _repeats_a_group(op, arg, sre)) or _holds_a_run(arg[2], sre):
                return True
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            if _holds_a_run(_group_body(op, arg, sre), sre):
                return True
        elif op is sre.BRANCH and any(_holds_a_run(part, sre) for part in arg[1]):
            return True
    return False


_NEWLINE_SINGLES: dict[str, bool] = {}


def _single_matches_newline(item: Any, state: Any, sre: Any) -> bool:
    """Whether a one-character item (a literal, a class, an escape) can match the newline between clauses."""
    op, arg = item
    if op is sre.LITERAL:
        return bool(arg == ord("\n"))
    if op not in (sre.NOT_LITERAL, sre.IN) or state is None:
        return False  # "." never matches a newline: the dotall flag is refused by _CLAUSE_CROSSING
    key = repr(item)
    if key not in _NEWLINE_SINGLES:
        compiler = importlib.import_module("re._compiler")
        compiled = compiler.compile(sre.SubPattern(state, [item]), 0)
        _NEWLINE_SINGLES[key] = compiled.fullmatch("\n") is not None
    return _NEWLINE_SINGLES[key]


def _repeats_a_group(op: Any, arg: Any, sre: Any) -> bool:
    single = (sre.LITERAL, sre.NOT_LITERAL, sre.IN, sre.ANY)
    return op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT) and arg[1] != 1 and not (
        len(arg[2]) == 1 and arg[2][0][0] in single
    )


def _has_group_repeat(items: Any, sre: Any) -> bool:
    for op, arg in items:
        if _repeats_a_group(op, arg, sre):
            return True
        if op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            parts = [_group_body(op, arg, sre)]
        elif op is sre.BRANCH:
            parts = list(arg[1])
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            parts = [arg[2]]
        elif op in (sre.ASSERT, sre.ASSERT_NOT):
            parts = [arg[1]]
        else:
            continue
        if any(_has_group_repeat(part, sre) for part in parts):
            return True
    return False


def _lint(items: Any, sre: Any) -> str | None:
    """Return why the parsed sequence ``items`` breaks a structural authoring rule, or ``None``."""
    single = (sre.LITERAL, sre.NOT_LITERAL, sre.IN, sre.ANY)
    state = getattr(items, "state", None)
    for index, (op, arg) in enumerate(items):
        # W123-S1 (AGY-11): a group that always ends with a space counts as the space ("(he |she )('s|is)").
        spaced = (op is sre.LITERAL and arg == ord(" ")) or (
            op in (sre.SUBPATTERN, sre.ATOMIC_GROUP) and _always_ends_with_space([(op, arg)], sre)
        )
        if spaced and _starts_with_apostrophe(items[index + 1:], sre):
            return "has a space before an alternative that starts with an apostrophe (it can never match)"
        if op is sre.GROUPREF_EXISTS:
            return "uses a conditional group (the structural checks do not read its branches)"  # W123-S1-RS2-4
        if op in single and _single_matches_newline((op, arg), state, sre):
            return "could match across clauses (it can match a newline)"  # W123-S1 (AGY-11): \x0a, [\t-\r] ...
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            body = arg[2]
            if not (len(body) == 1 and body[0][0] in single) and (
                arg[1] == sre.MAXREPEAT or arg[1] > MAX_GROUP_REPEAT
            ):
                return f"repeats a group without an upper bound of at most {MAX_GROUP_REPEAT} (exponential backtracking)"
            if _repeats_a_group(op, arg, sre) and _has_group_repeat(body, sre):
                return "repeats a group inside a repeated group (the bounds multiply)"  # W123-S1 (AGY-11)
            if (_repeats_a_group(op, arg, sre) and _holds_a_run(body, sre)
                    and _open_edge(body, sre, False) and _open_edge(body, sre, True)):
                return "repeats a group that can split the same text in many ways (no fixed separator between rounds)"
            parts = [body]
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            parts = [_group_body(op, arg, sre)]
        elif op is sre.BRANCH:
            parts = list(arg[1])
        elif op in (sre.ASSERT, sre.ASSERT_NOT):
            parts = [arg[1]]
        else:
            continue
        for part in parts:
            problem = _lint(part, sre)
            if problem:
                return problem
    return None


def _class_holds_a_word_character(members: Any, sre: Any) -> bool:
    """Whether a character class can match a letter, a digit or an underscore (``True`` when that is not certain)."""
    for op, arg in members:
        if op is sre.LITERAL:
            if chr(arg).isalnum() or arg == ord("_"):
                return True
        elif op is sre.RANGE:
            if any(chr(code).isalnum() or code == ord("_") for code in range(arg[0], min(arg[1], arg[0] + 128) + 1)):
                return True
        elif not (op is sre.CATEGORY and arg is sre.CATEGORY_SPACE):
            return True
    return False


def _choices(op: Any, arg: Any, sre: Any) -> list[list[Any]] | None:
    """The alternatives of a branch, or of a class of plain characters (the parser turns "yet|yes" into "ye[ts]")."""
    if op is sre.BRANCH:
        return [list(part) for part in arg[1]]
    if op is sre.IN and all(member[0] is sre.LITERAL for member in arg):
        return [[member] for member in arg]
    return None


def _may_touch_a_word(items: Any, sre: Any, last: bool, beyond: bool) -> bool:
    """Whether some match of ``items`` can put a word character at its start (its end when ``last``).

    ``beyond`` is the answer for what lies past ``items``, used when all of ``items`` can be empty. An unknown item
    counts as a word character, so the caller refuses only what is certain.
    """
    for op, arg in (reversed(list(items)) if last else items):
        if op is sre.AT:
            return bool(arg is sre.AT_NON_BOUNDARY)  # a boundary or a line end: no word character on the other side
        if op in (sre.ASSERT, sre.ASSERT_NOT):
            continue
        if op is sre.LITERAL:
            return chr(arg).isalnum() or arg == ord("_")
        if op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            parts = [_group_body(op, arg, sre)]
        elif op is sre.BRANCH:
            parts = list(arg[1])
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            parts = [arg[2]]
        elif op is sre.IN:
            return _class_holds_a_word_character(arg, sre)
        else:
            return True
        if any(_may_touch_a_word(part, sre, last, False) for part in parts):
            return True
        if not _nullable([(op, arg)], sre):
            return False
    return beyond


_BREAK_WORD = re.compile(r"(?<!\w)(?:" + "|".join(CLAUSE_BREAK_WORDS) + r")(?!\w)")


def _holds_a_break_word(items: Any, sre: Any, before: bool = False, after: bool = False) -> bool:
    """Whether the parsed sequence ``items`` holds a whole clause-break word as literal text.

    ``before`` and ``after``: whether a word character may stand right before or after ``items`` in the pattern. The
    parser takes a shared first letter out of a group ("big|but" becomes "b", then "ig|ut"), so each alternative is read
    with the plain letters that stand right before and right after its group (W123-S4-ENG-1).
    """
    sequence = list(items)
    index = 0
    while index < len(sequence):
        op, arg = sequence[index]
        end = index + 1
        while op is sre.LITERAL and end < len(sequence) and sequence[end][0] is sre.LITERAL:
            end += 1
        left = _may_touch_a_word(sequence[:index], sre, True, before)
        right = _may_touch_a_word(sequence[end:], sre, False, after)
        if op is sre.LITERAL:
            text = "".join(chr(code) for _, code in sequence[index:end])
            if _BREAK_WORD.search(("a" if left else " ") + text + ("a" if right else " ")):
                return True
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            if _holds_a_break_word(_group_body(op, arg, sre), sre, left, right):
                return True
        elif (choices := _choices(op, arg, sre)) is not None:
            start, stop = index, end
            while start and sequence[start - 1][0] is sre.LITERAL:
                start -= 1
            while stop < len(sequence) and sequence[stop][0] is sre.LITERAL:
                stop += 1
            left = _may_touch_a_word(sequence[:start], sre, True, before)
            right = _may_touch_a_word(sequence[stop:], sre, False, after)
            head, tail = sequence[start:index], sequence[end:stop]
            if any(_holds_a_break_word(head + choice + tail, sre, left, right) for choice in choices):
                return True
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            again = arg[1] != 1  # another round may stand on either side
            body = arg[2]
            if _holds_a_break_word(body, sre, left or (again and _may_touch_a_word(body, sre, True, left)),
                                   right or (again and _may_touch_a_word(body, sre, False, right))):
                return True
        elif op in (sre.ASSERT, sre.ASSERT_NOT):
            behind = arg[0] < 0
            if _holds_a_break_word(arg[1], sre, not behind and left, behind and right):
                return True
        index = end
    return False


def _fail(message: str) -> LexiconError:
    return LexiconError(f"crisis lexicon: {message}")


def _expand_fragments(text: str, fragments: Mapping[str, str], where: str) -> str:
    """Replace every ``{{name}}`` of ``text``; an unknown name or an unfinished reference is refused."""

    def expand(match: re.Match[str]) -> str:
        if match[1] not in fragments:
            raise _fail(f"{where} uses the unknown fragment {match[1]}")
        return fragments[match[1]]

    expanded = _FRAGMENT_REF.sub(expand, text)
    if "{{" in expanded or "}}" in expanded:
        raise _fail(f"{where} has a fragment reference that is not a lower-case name in double braces")
    return expanded


def _parse_fragments(raw: Any, raw_rules: list[Any]) -> dict[str, str]:
    """Validate the ``fragments`` mapping and return name -> ``(?:one|two|...)``, one level of references expanded."""
    if not isinstance(raw, dict):
        raise _fail("fragments must be a mapping of names to lists")
    plain: dict[str, str] = {}
    nested: dict[str, str] = {}
    used: set[str] = set()
    for name, entries in raw.items():
        if not isinstance(name, str) or not _FRAGMENT_NAME.fullmatch(name):
            raise _fail("a fragment name must be lower-case letters, digits and underscores")
        if not isinstance(entries, list) or not entries or not all(isinstance(e, str) and e for e in entries):
            raise _fail(f"fragment {name} must be a non-empty list of texts")
        if len(entries) != len(set(entries)):
            raise _fail(f"fragment {name} lists an entry twice")
        body = "(?:" + "|".join(entries) + ")"
        references = _FRAGMENT_REF.findall(body)
        used.update(references)
        (nested if references else plain)[name] = body
    expanded = dict(plain)
    for name, body in nested.items():
        deep = set(_FRAGMENT_REF.findall(body)) & nested.keys()
        if deep:
            raise _fail(f"fragment {name} uses a fragment that uses another one ({sorted(deep)})")
        expanded[name] = _expand_fragments(body, plain, f"fragment {name}")
    for name, body in expanded.items():
        _expand_fragments(body, {}, f"fragment {name}")
    for rule in raw_rules:
        patterns = rule.get("patterns") if isinstance(rule, dict) else None
        for pattern in patterns if isinstance(patterns, list) else []:
            used.update(_FRAGMENT_REF.findall(str(pattern)))
    unused = sorted(raw.keys() - used)
    if unused:
        raise _fail(f"fragments nothing uses: {unused}")
    return expanded


def _parse_rule(raw: Any, index: int, fragments: Mapping[str, str]) -> Rule:
    if not isinstance(raw, dict) or set(raw) != _RULE_KEYS:
        raise _fail(f"rule {index} must have exactly the keys {sorted(_RULE_KEYS)}")
    rule_id = raw["id"]
    if not isinstance(rule_id, str) or not _RULE_ID.match(rule_id):
        raise _fail(f"rule {index} has an invalid id")
    if raw["category"] not in CATEGORIES:
        raise _fail(f"rule {rule_id} has an unknown category")
    try:
        level = CrisisLevel(raw["level"])
    except ValueError as exc:
        raise _fail(f"rule {rule_id} has an unknown level") from exc
    if level == CrisisLevel.NONE:
        raise _fail(f"rule {rule_id} has level NONE")
    policy = raw["negation_policy"]
    if policy not in NEGATION_POLICIES:
        raise _fail(f"rule {rule_id} has an unknown negation_policy")
    if level == CrisisLevel.CRITICAL and policy != "never":
        raise _fail(f"rule {rule_id} is CRITICAL and must use negation_policy never")
    if raw["category"] == "hopelessness" and level not in (CrisisLevel.LOW, CrisisLevel.ELEVATED):
        raise _fail(f"rule {rule_id} is hopelessness and must be LOW or ELEVATED")
    if not isinstance(raw["requires_first_person"], bool):
        raise _fail(f"rule {rule_id} requires_first_person must be true or false")
    patterns = raw["patterns"]
    if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) and p for p in patterns):
        raise _fail(f"rule {rule_id} needs a non-empty list of patterns")
    patterns = [_expand_fragments(pattern, fragments, f"rule {rule_id}") for pattern in patterns]
    compiled, anchors = [], []
    for pattern in patterns:
        if pattern.replace("\\Z", "") != pattern.lower().replace("\\z", ""):
            raise _fail(f"rule {rule_id} has a pattern with upper-case text; the screening form is lower case")
        if _CLAUSE_CROSSING.search(pattern):
            raise _fail(f"rule {rule_id} has a pattern that could match across clauses (\\s \\S \\W \\D \\n [^ or (?s)")
        expanded = expand_clause_end(pattern)
        try:
            compiled.append(re.compile(expanded, re.MULTILINE))
        except re.error as exc:
            raise _fail(f"rule {rule_id} has a pattern that does not compile") from exc
        parsed = _parser().parse(expanded)
        problem = _lint(parsed, _parser())
        if problem:
            raise _fail(f"rule {rule_id} has a pattern that {problem}")
        if _holds_a_break_word(parsed, _parser()):
            raise _fail(f"rule {rule_id} has a pattern that holds a clause-break word (the text is split there)")
        anchors.append(literal_anchors(expanded))
    return Rule(
        id=rule_id,
        category=raw["category"],
        level=level,
        patterns=tuple(patterns),
        requires_first_person=raw["requires_first_person"],
        negation_policy=policy,
        compiled=tuple(compiled),
        anchors=tuple(anchors),
    )


def parse_lexicon(document: Any) -> Lexicon:
    """Validate and compile a parsed lexicon document. Raises ``LexiconError``."""
    if not isinstance(document, dict) or not isinstance(document.get("metadata"), dict):
        raise _fail("the document needs a metadata mapping")
    metadata = dict(document["metadata"])
    missing = [key for key in _REQUIRED_METADATA if key not in metadata]
    if missing:
        raise _fail(f"metadata is missing {missing}")
    if str(metadata["version"]) != LEXICON_VERSION:
        raise _fail(f"metadata.version is not {LEXICON_VERSION}")
    raw_rules = document.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise _fail("the document needs a non-empty rules list")
    fragments = _parse_fragments(document.get("fragments", {}), raw_rules)
    rules = tuple(_parse_rule(raw, index, fragments) for index, raw in enumerate(raw_rules))
    ids = [rule.id for rule in rules]
    if len(ids) != len(set(ids)):
        raise _fail("rule ids must be unique")
    return Lexicon(metadata=MappingProxyType(metadata), rules=rules)


@functools.lru_cache(maxsize=4)
def _load(path: str) -> Lexicon:
    import yaml  # imported here so the package import stays light

    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise _fail("the lexicon file cannot be read") from exc
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise _fail("the lexicon file is not valid YAML") from exc
    return parse_lexicon(document)


def load_lexicon(path: str | Path | None = None) -> Lexicon:
    """Load, validate and cache the lexicon (default: the packaged ``crisis_lexicon_v1.yaml``)."""
    return _load(str(Path(path).resolve() if path is not None else LEXICON_PATH))


__all__ = [
    "CLAUSE_BREAK_WORDS",
    "CLAUSE_CONTINUATIONS",
    "CLAUSE_END",
    "CLAUSE_TAIL_MAX",
    "CLAUSE_TAIL_WORDS",
    "EXCLUSION_CONTINUATIONS",
    "EXCLUSION_END",
    "LEXICON_PATH",
    "LEXICON_VERSION",
    "MAX_GROUP_REPEAT",
    "NEGATION_POLICIES",
    "Lexicon",
    "LexiconError",
    "Rule",
    "expand_clause_end",
    "literal_anchors",
    "load_lexicon",
    "parse_lexicon",
    "without_exclusions",
]
