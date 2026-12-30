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
ends there or after listed ordinary additions, so a state or a motive after it keeps the disclosure (fix batch 3). After
"and", "so", "or" or "then" only an entry of ``ORDINARY_CONTINUATIONS``, ``ORDINARY_EVENTS`` or ``ORDINARY_OBJECTS`` counts
as ordinary (fix batch 4, item 21).

For speed, each pattern gets literal anchors at load: a set of literals one of which every match must contain (a
literal run, or the alternatives of a required group such as ``(gun|knife)``). ``screen_text`` runs a pattern only
when one of its anchors occurs in the text. Anchors are derived from the parsed pattern, never written by hand, so
the prefilter can skip a pattern only when the pattern cannot match. ``Lexicon.anchors_by_word`` files each distinct
anchor under its longest word: an anchor can occur in a text only when that word does, so ``screen_text`` rules most
anchors out by looking at the distinct words of the text (W123-S5).

The checks of a pattern's structure (the lint: ``_lint``, ``_holds_an_open_exclusion``, ``_holds_a_break_word`` and the
second, independent compile) take most of the time of a load and give the same answer for the same bytes. So
``load_lexicon`` leaves them out when the digest file beside the YAML equals ``_lint_digest`` of what it has just read
(WS-12.3-E). Everything else (YAML, keys, totals, fragments, levels, every compile) is checked on every load, and with a
missing, unreadable or different digest the lint runs in full, with one WARNING. After a change of the YAML or of the
code run ``RENEW_LINT_DIGEST`` from the repository root: it lints in full and then writes the file, or refuses to when
the code was changed meanwhile.

The YAML, the checks and the compile of all patterns still cost some twenty seconds of processor time, so an image carries
the result in the file of ``compiled_lexicon_path`` (WS-12.F4), made in its own build by ``COMPILE_LEXICON``.
``load_lexicon()`` takes the lexicon from it when it was made from exactly this YAML, this code and this Python
(``_compiled_key``) and is whole; whatever else is there, or nothing, the load runs in full as described above, with one
WARNING. Only the maker of the file decides what a pattern means, and it compares what it wrote with a full load. Either
way nothing of the lexicon is left for the first message: every pattern, with and without its exclusions (``Rule.cores``),
every word and every anchor is there when the load ends.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import importlib
import io
import os
import re
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import structlog

from solace_common.enums import CrisisLevel

from .compiled_form import CompiledFormError, code_of, key_of, pack, pattern_from, unpack
from .fusion import CATEGORIES
from .normalize import REPAIR_WORDS

#: The lexicon version this code expects; the YAML ``metadata.version`` must equal it.
LEXICON_VERSION: str = "1.2.0"

#: The default lexicon file, shipped inside the package (``src/`` is copied into every image).
LEXICON_PATH: Path = Path(__file__).resolve().with_name("crisis_lexicon_v1.yaml")

#: The one command that renews the digest file of the packaged lexicon (from the repository root).
RENEW_LINT_DIGEST: str = (
    'PYTHONPATH=src .venv/bin/python -c "from solace_clinical.lexicon import renew_lint_digest; renew_lint_digest()"')

#: The one command that makes the compiled file of the packaged lexicon; the image builds run its Python part.
COMPILE_LEXICON: str = (
    'PYTHONPATH=src .venv/bin/python -c "from solace_clinical.lexicon import write_compiled_lexicon; write_compiled_lexicon()"')

#: The code of this module as it runs, whatever is saved over its file later (``renew_lint_digest`` compares the two).
_RUNNING_CODE = sys._getframe().f_code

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

#: What may follow "and", "so", "or" or "then" after an excluded object, so that the statement stays an ordinary one
#: (fix batch 4, item 21). An allow-list: a continuation that is not here keeps the disclosure, and so does one of these
#: with anything unlisted after it. Each entry is ordinary whatever object stands before it, so states, sleep, letters,
#: medicine, wounds and blood have no place in it: what an accident did is a list of the YAML that only accidents use.
#: These are the user's own next steps (no he, she or they before them). What another person did or how the user feels
#: about it is ordinary after a break-up and a motive after a weapon, a method, a dose, a cut or a diet, whose exclusions
#: leave it out (the YAML list ``grievance``). Provisional (D-05); recorded in section 11.3.
ORDINARY_CONTINUATIONS: tuple[str, ...] = (
    "mov(?:e|ed|ing) (?:out|on|away|home|back(?: home| in)?|in|(?:back )?in with (?:my |some )?(?:parents|mom|dad|family"
    "|friends?|sister|brother|grandparents|roommates?)|(?:in)?to (?:an? |my |another )?(?:new |own |different |bigger |smaller "
    "|cheaper )?(?:place|city|town|apartment|flat|house|state|country|dorm))",
    "(?:focus|focusing|concentrate|concentrating|work|working) on (?:school|work|studying|(?:my )?(?:studies|career|job"
    "|degree|exams?|finals|health|future|family|friends|kids|music|art|grades)|myself|me|other things)",
    "(?:stay|staying|be|being|remain) (?:just )?(?:friends|single|at home|home|in touch"
    "|at my (?:mom|dad|parents|friend)'?s?)",
    "(?:go|going|went|head|heading|come|coming) (?:back )?(?:home|out|to bed|shopping|running|hiking|camping|fishing|swimming"
    "|to (?:the )?(?:school|work|class|college|gym|store|beach|movies|party|church|dinner|lunch|therapy))",
    "(?:see|seeing|date|dating|meet|meeting|find|finding) (?:other people|new people|some(?:one|body) (?:else|new|better))",
    "(?:find|finding|get|getting|look for|looking for|start|starting|apply for|quit|change|switch) (?:an? |my |the "
    "|another )?(?:new |own |better |different |real |second |cheaper )?(?:job|place|apartment|flat|roommates?|house"
    "|hobby|car|cat|dog|haircut|degree|school|college|major|semester|internship|lease|class|classes|therapist|divorce)",
    "(?:get|getting) (?:some )?(?:space|coffee|food|breakfast|lunch|dinner|ready|divorced|over (?:him|her|it|them))",
    "(?:start|starting) (?:over|fresh|dating|training)", "(?:be|live|living) on my own", "(?:(?:am|are) )?nervous",
    "can'?t afford (?:it|the rent|a (?:studio|place|flat|car|ticket|hotel))",
    "(?:get|getting|pick up|give (?:him|her) back|return) (?:all )?(?:my|his|her|the) (?:stuff|things|keys|clothes|car|ring|hoodie)"
    "(?: back)?",
    "(?:tell|telling|told) (?:him|her|them|my (?:mom|dad|parents|friends?)) (?:the truth|(?:about|why|how i feel about) (?:it|that))",
    "(?:adopt|foster) (?:a |another )(?:cat|dog|puppy|kitten)", "(?:commute|commuting)(?: (?:an?|one|two|three) hours?)?",
    "(?:hike|hiking|read|reading|write|writing|paint|painting|ski|skiing|surf|fish|garden|explore)(?: (?:all day|a lot|books|more))?",
    "sleep(?:ing)? (?:on the couch|in the (?:guest|spare|other) room)", "(?:serve|share|eat|cook|freeze) (?:it|them)",
    "(?:avoid|miss|beat) (?:the )?(?:traffic|crowds?|rush)",
    "(?:study|studying|train|training|travel|travell?ing|relax|cook|clean|shower|pack)(?: for (?:my |the )?(?:exams?|finals"
    "|test|race|trip|dinner))?",
    "(?:eat|have|make|cook|grab|watch|play|do|read|finish) (?:some |my |an? |the )?(?:breakfast|lunch|dinner|coffee|tv"
    "|movies?|show|netflix|games?|homework|laundry|dishes|essay|book|errands|chores|yoga)",
    "(?:save|saving) (?:some )?money(?: for (?:an? |the |my )?(?:car|house|trip|wedding|rent|college))?",
    "(?:take|taking) (?:a break|time (?:off|for (?:me|myself))|the (?:bus|train|car)|care of (?:my |the )?(?:kids|mom|dad|dog"
    "|baby|cat)|a (?:shower|bath|nap|walk|taxi|class|trip))",
    "(?:tell|telling|told|call|text|ask) (?:him|her|them|my (?:mom|dad|parents|boss|friends?|landlord|roommate))",
    "(?:(?:feel|feeling|am|are) )?(?:(?:so|really|very|pretty|a bit|a little) )?(?:bad|guilty|nervous|sad|bummed|gutted|excited"
    "|disappointed|happy|relieved|stressed) about (?:it|that|this|him|her|telling (?:him|her|them)|the (?:move|trip|talk))",
    "(?:(?:feel|feeling) )(?:(?:so|really|much|a lot|pretty) )?(?:great|healthier|fitter)",
    "(?:it|that)(?:'s| is|'ll be| will be) (?:fine|ok|okay)",
    "(?:don'?t|do not) know how to (?:tell|say it to|break it to) (?:him|her|them)",
    "tiptoe", "whisper", "(?:stay|am|keep) quiet",
    "(?<=we can )stop (?:fighting|arguing)",
    "pay (?:the |my )?rent", "block (?:him|her|them)", "pick it up (?:again|later|tomorrow)", "find a new one",
    "wish me luck", "it'?s annoying", "(?:am |so )?excited",
    "(?:(?:am|are) )?(?:(?:so|really) )?(?:gutted|bummed|disappointed|annoyed)",
    "(?:(?:my |the |our )?(?:boss|manager|teacher|professor|coach|landlord) )?(?:approved|signed off on) (?:it|that)",
    "(?:ordered|booked|reserved) (?:the |some |a |my )?(?:flowers|cake|food|venue|hotel|band|dj|decorations|invitations)",
)
#: What he, she or they did next. Nothing about where a person is or comes to: "and he is in my apartment" is no
#: ordinary message (fix batch 4, fix round 1).
ORDINARY_EVENTS: tuple[str, ...] = (
    "(?:cheated(?: on me)?|lied(?: to me)?|agrees?|agreed|knows?|knew|doesn'?t know)", "gloat(?:ed|s)?(?: (?:about it|all day))?",
    "brag(?:s|ged)?(?: about it)?", "laughed(?: (?:about|at) it)?", "won(?: (?:the )?(?:game|match|round))?",
    "mov(?:ed|ing) (?:out|away|on)",
)
#: A second ordinary object of the same kind: "for work or school", "with food and water". It has no subject.
ORDINARY_OBJECTS: tuple[str, ...] = (
    "(?:(?:for|at|with|in|to|on|about) )?(?:(?:the|my|our|an?|his|her|their) )?(?:work|school|class|college|practice"
    "|training|church|dinner|lunch|breakfast|gym|office|city|town|suburbs|country|dorms?|apartment|parents|mom|dad"
    "|roommates?|friends|sister|brother|kids|baby|wife|husband|family|dog|cat|neighbou?rs?|coffee|water"
    "|food|juice|milk|traffic|holidays|summer|winter|weekends?"
    "|saturdays?|sundays?|mondays?|hunting|fishing|camping|hiking|cooking|climbing|sports?)"
    "(?: with (?:the|my) (?:game|music|tv|blender|vacuum|alarm|typing))?",
)
_JOINER = r"(?:and then|and|so that|so|or|then) "
_OWN = (r"(?:(?:i|we)(?:'?m|'?ll|'re| am| are| will)? )?"
        r"(?:(?:just|can|will|could|should|want to|need to|have to|going to|gonna|trying to|try to|maybe|probably) ){0,2}")
_ANYONE = r"(?:(?:i|we|he|she|they)(?:'?m|'re|'s| am| are| is)? )?(?:just )?"
#: A plea after an excluded object is no tail word: "help me" keeps the disclosure (item 0).
_PLEAS = frozenset({"help", "help me"})
_TAILS = "(?: (?:" + "|".join(word for word in CLAUSE_TAIL_WORDS if word not in _PLEAS) + "|anyways?)){0,%d}"
_CLAUSE_STOP = "(?: ?[)(\\]\\[}{<>*~_#+=/|&%\"'-]){0,4}$"
#: What ``\Z`` expands to, the end an exclusion needs: the tail words of ``CLAUSE_END`` and then the end of the clause,
#: or one listed ordinary continuation, event or second object and then the end.
EXCLUSION_END: str = (
    "(?=" + _TAILS % CLAUSE_TAIL_MAX + "(?:" + _CLAUSE_STOP + "| " + _JOINER
    + "(?:" + _OWN + "(?:" + "|".join(ORDINARY_CONTINUATIONS) + ")|" + _ANYONE + "(?:" + "|".join(ORDINARY_EVENTS) + ")|"
    + "|".join(ORDINARY_OBJECTS) + ")(?: (?:for (?:now|a (?:while|bit|few (?:days|weeks|months)))|(?:this|next|in the|over the|for the) (?:summer|winter"
      "|spring|fall|week|weekend|month|year|semester|morning|evening|afternoon)))?" + _TAILS % 3 + _CLAUSE_STOP + "))"
)


class LexiconError(ValueError):
    """The lexicon file is missing, malformed or breaks an authoring rule."""


#: What reading or compiling a broken lexicon can raise besides the errors of YAML and of regular expressions (a value
#: with an explicit YAML tag that does not fit it raises the lookup and attribute errors). Each becomes a
#: ``LexiconError`` raised ``from None``: the original can hold a pattern line or a value, and a startup log must not
#: (fix batch 4, item 49).
_BROKEN: tuple[type[Exception], ...] = (ValueError, TypeError, LookupError, AttributeError, ArithmeticError,
                                        RecursionError, MemoryError)


@dataclass(frozen=True)
class Rule:
    """One compiled lexicon rule. ``compiled``, ``cores`` and ``anchors`` are parallel to ``patterns``.

    ``cores[i]`` is what ``compiled[i]`` says without what it excludes (``without_exclusions``), or ``None`` when it excludes
    nothing. The screen asks for it at a match, so the load makes it: a message in a crisis must not wait for a compile.

    ``anchors[i]`` holds literals one of which every match of ``patterns[i]`` contains: the prefilter. ``further[i]`` holds
    more such sets, each cut down to the longest word of its literals: a pattern whose text lacks one of them cannot match
    (part D, fix round 1: ordinary text holds many first anchors, such as " our", and few second ones).
    """

    id: str
    category: str
    level: CrisisLevel
    patterns: tuple[str, ...]
    requires_first_person: bool
    negation_policy: str
    compiled: tuple[re.Pattern[str], ...]
    cores: tuple[re.Pattern[str] | None, ...]
    anchors: tuple[tuple[str, ...], ...]
    further: tuple[tuple[tuple[str, ...], ...], ...] = ()


@dataclass(frozen=True)
class Lexicon:
    """The loaded lexicon: read-only ``metadata`` and the compiled ``rules`` in file order."""

    metadata: Mapping[str, Any]
    rules: tuple[Rule, ...]

    @property
    def version(self) -> str:
        return str(self.metadata["version"])

    @functools.cached_property
    def words(self) -> frozenset[str]:
        """The words its patterns are written with: what a stretched word may be taken back to (the repaired copy). The
        stem of an act word before its ending ("stabb" + "ed") is no word, or the slip that looks like it stays a slip."""
        text = " ".join(re.sub(r"\\.|\[[^\]]*\]", " ", pattern) for rule in self.rules for pattern in rule.patterns)
        words = set(re.findall(r"[a-z]{2,}(?:'[a-z]+)?", text))
        return frozenset(word for word in words if word in REPAIR_WORDS or not (word[-1] == word[-2] and word[:-1] in REPAIR_WORDS))

    @functools.cached_property
    def rules_with_anchors(self) -> tuple[tuple[Rule, frozenset[str] | None], ...]:
        """Every rule with the anchors of all its patterns; ``None`` when one of its patterns has none."""
        return tuple((rule, frozenset(anchor for group in rule.anchors for anchor in group) if all(rule.anchors) else None)
                     for rule in self.rules)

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


def _literal_sets(items: Any, sre: Any) -> list[tuple[str, ...]]:
    """Return sets of literals, each with one that every match of the parsed sequence ``items`` contains, the most
    selective set first.

    Consecutive literal characters form a run; a zero-width assertion (``\\b``) does not break it; a repeat of one
    literal with a minimum of at least one ends a run with that literal. A required group contributes its own best
    set; an alternation contributes the union of its branches' sets when every branch has one. Optional parts,
    classes and lookarounds contribute nothing; a run also reads on into the group after it (``_openings``). "Most
    selective" is the longest shortest member, then the fewest
    members.
    """
    literal, at, subpattern, branch = sre.LITERAL, sre.AT, sre.SUBPATTERN, sre.BRANCH
    repeats = (sre.MAX_REPEAT, sre.MIN_REPEAT)
    found: dict[tuple[str, ...], None] = {}
    run = ""

    def consider(candidates: tuple[str, ...]) -> None:
        if candidates and all(candidates):
            found[candidates] = None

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
    return sorted(found, key=lambda own: (-min(map(len, own)), len(own)))


def _required_literals(items: Any, sre: Any) -> tuple[str, ...]:
    """The first of ``_literal_sets``; an empty tuple means no prefilter."""
    return next(iter(_literal_sets(items, sre)), ())


#: How many further sets a pattern keeps, how many words one may hold and how short its shortest word may be.
_MAX_FURTHER = 4
_MAX_FURTHER_WORDS = 60
_MIN_FURTHER_LENGTH = 3


def _further_words(sets: list[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    """The sets after the first as words (``Rule.further``), without those that the first one implies."""
    kept: list[tuple[str, ...]] = []
    for own in sets[1:]:
        words = tuple(dict.fromkeys(max(literal.split(" "), key=len) for literal in own))
        if (min(map(len, words)) >= _MIN_FURTHER_LENGTH and len(words) <= _MAX_FURTHER_WORDS and words not in kept
                and not all(any(word in anchor for word in words) for anchor in sets[0])):
            kept.append(words)
    return tuple(kept[:_MAX_FURTHER])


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


#: One text per character class that a pattern of the lexicon can hold, to compare two single-character items.
_SAMPLE_CHARACTERS = "".join(map(chr, range(0x20, 0x7F))) + "\u00e9\u00f1\u0451"
_SINGLE_SAMPLES: dict[str, frozenset[str]] = {}


def _characters(item: Any, state: Any, sre: Any) -> frozenset[str]:
    """The sample characters that a one-character item matches (all of them when that is not certain)."""
    if item[0] is sre.ANY or state is None:
        return frozenset(_SAMPLE_CHARACTERS)
    key = repr(item)
    if key not in _SINGLE_SAMPLES:
        compiled = importlib.import_module("re._compiler").compile(sre.SubPattern(state, [item]), 0)
        _SINGLE_SAMPLES[key] = frozenset(filter(compiled.fullmatch, _SAMPLE_CHARACTERS))
    return _SINGLE_SAMPLES[key]


def _flat(items: Any, sre: Any) -> Iterator[tuple[Any, Any, Any]]:
    """(op, argument, parser state) of the sequence ``items``, read into its plain groups."""
    for op, arg in items:
        if op is sre.SUBPATTERN:
            yield from _flat(arg[-1], sre)
        else:
            yield op, arg, getattr(items, "state", None)


def _splits_one_run(items: Any, sre: Any) -> bool:
    """Whether two repeats of one character without an upper bound stand side by side and share a character.

    Such a pair can split one run of text at every place, so each further one multiplies the time by its length
    (fix batch 4, item 49). A repeat without an upper bound is fine beside anything else.
    """
    before: frozenset[str] = frozenset()
    for op, arg, state in _flat(items, sre):
        if op is sre.AT or op in (sre.ASSERT, sre.ASSERT_NOT):
            continue
        single = (sre.LITERAL, sre.NOT_LITERAL, sre.IN, sre.ANY)
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT) and arg[1] == sre.MAXREPEAT and (
                len(arg[2]) == 1 and arg[2][0][0] in single):
            now = _characters(arg[2][0], getattr(arg[2], "state", state), sre)
            if before & now:
                return True
            before = now
        else:
            before = frozenset()
    return False


def _lint(items: Any, sre: Any, in_plain_group: bool = False) -> str | None:
    """Return why the parsed sequence ``items`` breaks a structural authoring rule, or ``None``.

    ``in_plain_group``: whether ``items`` is the body of a plain group, which the check of its outer sequence reads.
    """
    single = (sre.LITERAL, sre.NOT_LITERAL, sre.IN, sre.ANY)
    state = getattr(items, "state", None)
    if not in_plain_group and _splits_one_run(items, sre):
        return "has two open repeats side by side that can split the same text"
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
            problem = _lint(part, sre, op is sre.SUBPATTERN)
            if problem:
                return problem
    return None


#: How many letters a class matches before it counts as "any letter".
_ANY_LETTER = 13


def _takes_any_word(items: Any, sre: Any) -> bool:
    """Whether ``items`` holds a run of any letters, outside its own negative lookarounds (which only narrow it)."""
    state = getattr(items, "state", None)
    for op, arg in items:
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            parts = [arg[2]]
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            parts = [_group_body(op, arg, sre)]
        elif op is sre.BRANCH:
            parts = list(arg[1])
        elif op is sre.ASSERT:
            parts = [arg[1]]
        elif op in (sre.ANY, sre.NOT_LITERAL, sre.IN):
            if sum("a" <= character <= "z" for character in _characters((op, arg), state, sre)) >= _ANY_LETTER:
                return True
            continue
        else:
            continue
        if any(_takes_any_word(part, sre) for part in parts):
            return True
    return False


def _is_no_further_letter(body: Any, sre: Any) -> bool:
    """Whether ``body`` is one class after optional signs: as a negative lookahead, the end of the statement."""
    *signs, last = body
    return bool(last[0] is sre.IN and all(sign[0] is sre.MAX_REPEAT and sign[1][0] == 0 for sign in signs))


def _ends_the_statement(items: Any, sre: Any) -> bool:
    """Whether every match of ``items`` stands before the end of the statement (``\\Z`` is a lookahead by now)."""
    rest = [(op, arg) for op, arg in items if op is not sre.AT]
    if not rest:
        return False
    op, arg = rest[-1]
    if op is sre.BRANCH:
        return all(_ends_the_statement(part, sre) for part in arg[1])
    if op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
        return _ends_the_statement(_group_body(op, arg, sre), sre)
    return bool(op is sre.ASSERT or (op is sre.ASSERT_NOT and _is_no_further_letter(arg[1], sre)))


def _holds_an_open_exclusion(items: Any, sre: Any, continued: bool = False) -> bool:
    """Whether an exclusion of ``items`` takes any word.

    Such an exclusion silences a statement that nobody listed (11.3, the closing rule): the words that an exclusion of
    a rule that pages may read are closed lists. "No further letter" (one class after optional signs) is an end and
    takes no word. A nested negative lookaround weakens the exclusion (it brings pages back), so it may take any word.

    "Any word but these" at the end of a pattern (``kill (?!the project)[a-z]+``) is the same thing the other way round:
    whatever follows the listed words is silent. The same guard is fine where the pattern goes on after the free word:
    in a gap it says which words the gap may not hold. ``continued``: whether the pattern goes on after ``items``.
    """
    sequence = list(items)
    for index, (op, arg) in enumerate(sequence):
        goes_on = continued or not _nullable(sequence[index + 1:], sre)
        if op is sre.ASSERT_NOT:
            if not _is_no_further_letter(arg[1], sre) and _takes_any_word(arg[1], sre):
                return True
            # The words that must follow; optional ones before the free word ("(?:the )?") change nothing.
            after = [item for item in sequence[index + 1:] if item[0] not in (sre.ASSERT_NOT, sre.AT) and not _nullable([item], sre)]
            if (arg[0] > 0 and len(after) == 1 and after[0][0] in (sre.MAX_REPEAT, sre.MIN_REPEAT)
                    and _takes_any_word(after, sre) and not continued
                    and not _is_no_further_letter(arg[1], sre) and not _ends_the_statement(arg[1], sre)):
                return True
            continue
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            parts = [arg[2]]
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            parts = [_group_body(op, arg, sre)]
        elif op is sre.BRANCH:
            parts = list(arg[1])
        elif op is sre.ASSERT:
            parts = [arg[1]]
        else:
            continue
        if any(_holds_an_open_exclusion(part, sre, goes_on) for part in parts):
            return True
    return False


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
    for key in ("category", "level", "negation_policy"):
        if not isinstance(raw[key], str):
            raise _fail(f"rule {rule_id} has a {key} that is not a text")
    if raw["category"] not in CATEGORIES:
        raise _fail(f"rule {rule_id} has an unknown category")
    try:
        level = CrisisLevel(raw["level"])
    except ValueError:
        raise _fail(f"rule {rule_id} has an unknown level") from None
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
    sre = _parser()
    compiled, cores, anchors, further = [], [], [], []
    for pattern in patterns:
        if pattern.replace("\\Z", "") != pattern.lower().replace("\\z", ""):
            raise _fail(f"rule {rule_id} has a pattern with upper-case text; the screening form is lower case")
        if _CLAUSE_CROSSING.search(pattern):
            raise _fail(f"rule {rule_id} has a pattern that could match across clauses (\\s \\S \\W \\D \\n [^ or (?s)")
        expanded = expand_clause_end(pattern)
        try:
            parsed = sre.parse(expanded, re.MULTILINE)
            compiled.append(_compile_parsed(expanded, parsed))
            core = without_exclusions(expanded)
            cores.append(re.compile(core, re.MULTILINE) if core != expanded else None)
        except (re.error, *_BROKEN):
            raise _fail(f"rule {rule_id} has a pattern that does not compile") from None
        sets = _literal_sets(parsed, sre)
        anchors.append(sets[0] if sets else ())
        further.append(_further_words(sets))
    return Rule(
        id=rule_id,
        category=raw["category"],
        level=level,
        patterns=tuple(patterns),
        requires_first_person=raw["requires_first_person"],
        negation_policy=policy,
        compiled=tuple(compiled),
        cores=tuple(cores),
        anchors=tuple(anchors),
        further=tuple(further),
    )


def _compile_parsed(text: str, parsed: Any) -> re.Pattern[str]:
    """``re.compile(text, re.MULTILINE)`` from the tree that the anchors are read from, so that a load parses a pattern
    once and not twice. The lint compares the two for every pattern."""
    code = importlib.import_module("re._compiler")._code(parsed, int(re.MULTILINE))
    return pattern_from(text, int(re.MULTILINE) | parsed.state.flags, code, parsed.state.groups - 1, parsed.state.groupdict)


def _pages(rule: Rule) -> bool:
    return rule.level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL)


def _lint_lexicon(lexicon: Lexicon) -> None:
    """The structural authoring rules, for every pattern as it runs. Raises ``LexiconError``.

    It reads nothing but the text of each compiled pattern and whether its rule pages: ``_lint_digest`` relies on it.
    """
    sre = _parser()
    for rule in lexicon.rules:
        for compiled in rule.compiled:
            parsed = sre.parse(compiled.pattern)
            problem = _lint(parsed, sre)
            if problem:
                raise _fail(f"rule {rule.id} has a pattern that {problem}")
            if _pages(rule) and _holds_an_open_exclusion(parsed, sre):
                raise _fail(f"rule {rule.id} has an exclusion that takes any word (rule 11.3: closed lists, then the end)")
            if _holds_a_break_word(parsed, sre):
                raise _fail(f"rule {rule.id} has a pattern that holds a clause-break word (the text is split there)")
            again = re.compile(compiled.pattern, re.MULTILINE)  # ``==`` leaves the groups and their names out
            if (again, again.groups, again.groupindex) != (compiled, compiled.groups, compiled.groupindex):
                raise _fail(f"rule {rule.id} has a pattern that _compile_parsed and re.compile read in two ways")


def _check_totals(document: Any) -> None:
    """Refuse a lexicon file that is not whole (fix batch 4, item 49).

    ``totals`` says how many rules and patterns the file holds, and it is the last key of the file, so a file that was
    cut anywhere has lost it, and a file that lost a rule or a pattern on the way does not agree with it.
    """
    totals = document.get("totals") if isinstance(document, dict) else None
    if not isinstance(totals, dict) or list(document)[-1] != "totals":
        raise _fail("the file does not end with its totals (it may be cut)")
    rules = document.get("rules")
    rules = rules if isinstance(rules, list) else []
    patterns = [rule.get("patterns") if isinstance(rule, dict) else None for rule in rules]
    counted = {"rules": len(rules), "patterns": sum(len(own) for own in patterns if isinstance(own, list))}
    if totals != counted:
        raise _fail(f"totals does not say the {counted['rules']} rules and {counted['patterns']} patterns that the file holds")


def parse_lexicon(document: Any) -> Lexicon:
    """Validate, compile and lint a parsed lexicon document. Raises ``LexiconError``."""
    lexicon = _build_lexicon(document)
    _lint_lexicon(lexicon)
    return lexicon


def _build_lexicon(document: Any) -> Lexicon:
    """Validate and compile a parsed lexicon document, without the lint."""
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


def _read_document(text: str) -> Any:
    """The YAML document, with a key said twice refused: YAML keeps the last one, which could replace every rule."""
    import yaml  # imported here so the package import stays light

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
            seen: set[Any] = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=True)
                if key in seen:
                    raise _fail(f"the lexicon file says a key twice (line {key_node.start_mark.line + 1})")
                seen.add(key)
            return super().construct_mapping(node, deep=deep)

    try:
        return yaml.load(text, Loader)  # noqa: S506 - a SafeLoader
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" (line {mark.line + 1})" if mark is not None else ""
    raise _fail(f"the lexicon file is not valid YAML{where}")


def lint_digest_path(path: Path) -> Path:
    """The digest file of a lexicon file: beside it, so that it is packaged and copied with it."""
    return path.with_name(path.stem + ".lint.sha256")


def _lint_code() -> tuple[Path, ...]:
    """The source files that the answer of the lint depends on: this module, ``normalize.py`` and the standard library's
    regular-expression parser and compiler, whose trees the lint reads. (The files of ``re`` are the same from Python
    3.12.9 on; what is not Python code there is covered by the interpreter's tag in ``_lint_digest``.)"""
    parts = ("re", "re._parser", "re._compiler", "re._constants", "re._casefix")
    here = Path(__file__).resolve()
    return (here, here.with_name("normalize.py"), *(Path(str(importlib.import_module(part).__file__)) for part in parts))


def _read_lint_code() -> tuple[bytes, ...]:
    return tuple(path.read_bytes() for path in _lint_code())


def _lint_digest(data: bytes, lexicon: Lexicon, code: tuple[bytes, ...] | None = None) -> str:
    """What a passed lint is filed under: the bytes of the YAML, the code of the lint, and what the lint is given (each
    pattern as it runs, and whether its rule pages), which also covers the YAML library, the fragments and the levels.
    ``code`` is the code of the lint when it was read before.

    A CR LF counts as LF: git and Python write it on Windows, and the reader of the YAML and Python read both alike.
    """
    digest = hashlib.sha256()
    given = "\0".join(f"{_pages(rule):d}{compiled.pattern}" for rule in lexicon.rules for compiled in rule.compiled)
    for part in (str(sys.implementation.cache_tag).encode(), *(code or _read_lint_code()), data,
                 given.encode("utf-8", "surrogatepass")):
        part = part.replace(b"\r\n", b"\n")
        digest.update(b"%d:" % len(part) + part)
    return digest.hexdigest()


def _lint_is_proven(path: Path, data: bytes, lexicon: Lexicon) -> bool:
    """Whether the digest file says that this lexicon passed this lint. Whatever else it says is logged, and is no."""
    file = lint_digest_path(path)
    try:
        written = file.read_bytes().strip()
        reason = "different"
        if written == _lint_digest(data, lexicon).encode():
            return True
    except OSError as exc:  # the digest file, or a source file of the lint
        reason = "missing" if isinstance(exc, FileNotFoundError) and not file.exists() else "unreadable"
    structlog.get_logger("solace_clinical").warning(
        "crisis_lexicon_linted_in_full", digest_file=file.name, digest=reason, renew=RENEW_LINT_DIGEST)
    return False


@contextlib.contextmanager
def _without_garbage_collection() -> Iterator[None]:
    """A load makes millions of small objects that live for a moment and hold no cycle: the collector only costs time."""
    was_on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


@contextlib.contextmanager
def _reading_a_file() -> Iterator[None]:
    """Whatever a broken lexicon file raises on the way becomes a ``LexiconError`` without its contents."""
    try:
        with _without_garbage_collection():
            yield
    except OSError as exc:
        raise _fail("the lexicon file cannot be read") from exc
    except LexiconError:
        raise
    except _BROKEN:
        raise _fail("the lexicon file holds a value that cannot be read") from None


def _read_lexicon(path: Path) -> tuple[bytes, Lexicon]:
    """The bytes of a lexicon file and the lexicon in them, with every check but the lint."""
    data = path.read_bytes()
    document = _read_document(io.StringIO(data.decode("utf-8"), newline=None).read())
    _check_totals(document)
    return data, _build_lexicon(document)


#: What ``Lexicon`` works out on its first use; a load asks for it, so that the first message does not have to.
_WORKED_OUT = ("words", "rules_with_anchors", "anchors_by_word")


@functools.lru_cache(maxsize=4)
def _load(path: str) -> Lexicon:
    lexicon = _load_compiled(Path(path)) if path == str(LEXICON_PATH) else None
    if lexicon is None:
        lexicon = _load_in_full(Path(path))
    for name in _WORKED_OUT:
        getattr(lexicon, name)
    return lexicon


def _load_in_full(path: Path) -> Lexicon:
    """The lexicon of a file, with every check. Raises ``LexiconError``."""
    with _reading_a_file():
        data, lexicon = _read_lexicon(path)
        if not _lint_is_proven(path, data, lexicon):
            _lint_lexicon(lexicon)
        return lexicon


def compiled_lexicon_path(path: Path) -> Path:
    """The compiled file of a lexicon file: beside it. An image build makes it; it is never committed."""
    return path.with_name(path.stem + ".compiled")


def _compiled_code() -> tuple[Path, ...]:
    """The source files that a lexicon is made by: those of the lint, the names of the categories and the levels, and the
    format of the compiled file. (The YAML library is in the key by its version.)"""
    here = Path(__file__).resolve()
    enums = Path(str(importlib.import_module(CrisisLevel.__module__).__file__)).resolve()
    return (*_lint_code(), here.with_name("fusion.py"), enums, here.with_name("compiled_form.py"))


def _compiled_key(data: bytes) -> str:
    """What the compiled file is made from: these bytes of the YAML, this code and this Python."""
    import yaml

    return key_of((data, yaml.__version__.encode(), *(path.read_bytes() for path in _compiled_code())))


def _facts_of(lexicon: Lexicon) -> tuple[dict[str, Any], list[list[int]]]:
    """(all that a lexicon holds but the code of its patterns, that code): what ``_from_facts`` makes it from again."""
    codes: list[list[int]] = []

    def parts(patterns: tuple[re.Pattern[str] | None, ...]) -> list[list[Any] | None]:
        kept: list[list[Any] | None] = []
        for one in patterns:
            if one is None:
                kept.append(None)
                continue
            codes.append(code_of(one.pattern, int(re.MULTILINE)))
            kept.append([one.pattern, one.flags, one.groups, dict(one.groupindex), len(codes[-1])])
        return kept

    rules = [[rule.id, rule.category, rule.level.value, rule.requires_first_person, rule.negation_policy, rule.patterns,
              rule.anchors, rule.further, parts(rule.cores), parts(rule.compiled)] for rule in lexicon.rules]
    return {"metadata": dict(lexicon.metadata), "words": sorted(lexicon.words), "rules": rules}, codes


def _from_facts(facts: Mapping[str, Any], codes: Any) -> Lexicon:
    rules = []
    used = 0

    def made(part: list[Any]) -> re.Pattern[str]:
        """The next pattern: the codes lie in the order of ``_facts_of``, the cores of a rule before its patterns."""
        nonlocal used
        text, flags, groups, names, size = part
        used += size
        return pattern_from(text, flags, codes[used - size:used].tolist(), groups, names)

    for rule_id, category, level, first_person, policy, patterns, anchors, further, cores, compiled in facts["rules"]:
        rules.append(Rule(
            id=rule_id, category=category, level=CrisisLevel(level), patterns=tuple(patterns),
            requires_first_person=first_person, negation_policy=policy,
            cores=tuple(None if part is None else made(part) for part in cores), compiled=tuple(map(made, compiled)),
            anchors=tuple(map(tuple, anchors)), further=tuple(tuple(map(tuple, sets)) for sets in further)))
    if used != len(codes):
        raise CompiledFormError("damaged")
    lexicon = Lexicon(metadata=MappingProxyType(facts["metadata"]), rules=tuple(rules))
    vars(lexicon)["words"] = frozenset(facts["words"])  # where ``cached_property`` keeps it
    return lexicon


def _from_compiled(path: Path) -> Lexicon:
    """The lexicon of the compiled file of ``path``. Whatever is wrong with the file raises."""
    key = _compiled_key(path.read_bytes())
    with _without_garbage_collection():
        return _from_facts(*unpack(compiled_lexicon_path(path).read_bytes(), key))


def _load_compiled(path: Path) -> Lexicon | None:
    """The lexicon from its compiled file, or ``None`` with one WARNING: the caller loads it in full then.

    ``compiled`` in the log entry is ``used`` or says why not, so a deployment test can read how a service started.
    """
    file = compiled_lexicon_path(path)
    log = structlog.get_logger("solace_clinical")
    try:
        lexicon = _from_compiled(path)
    except OSError as exc:  # the file, or one of those that it stands for
        why = "missing" if isinstance(exc, FileNotFoundError) and not file.exists() else "unreadable"
    except CompiledFormError as exc:
        why = str(exc)
    except Exception:  # an error of any kind in this file must not cost the screen: there is always the full load
        why = "damaged"
    else:
        log.info("crisis_lexicon_loaded", compiled_file=file.name, compiled="used", rules=len(lexicon.rules))
        return lexicon
    log.warning("crisis_lexicon_loaded_in_full", compiled_file=file.name, compiled=why, renew=COMPILE_LEXICON)
    return None


def compiled_lexicon_is_current(path: Path = LEXICON_PATH) -> bool:
    """Whether a load would take the compiled file of ``path``, without making a pattern."""
    try:
        unpack(compiled_lexicon_path(path).read_bytes(), _compiled_key(path.read_bytes()))
    except (OSError, ValueError):
        return False
    return True


def _is_the_same(one: Lexicon, two: Lexicon) -> bool:
    """Whether two lexicons screen alike to the last bit: ``==`` of two patterns compares their text, flags and code
    (``pattern_richcompare`` in ``sre.c``), and the groups and their names are compared here."""
    def rest(lexicon: Lexicon) -> list[Any]:
        return [dict(lexicon.metadata), *(getattr(lexicon, name) for name in _WORKED_OUT),
                [(own.groups, dict(own.groupindex)) for rule in lexicon.rules for own in (*rule.compiled, *rule.cores) if own]]
    return one.rules == two.rules and rest(one) == rest(two)


def write_compiled_lexicon(path: Path = LEXICON_PATH) -> Path:
    """Load the lexicon file in full, write its compiled file and return where it is. Raises when it cannot be made.

    The file is read back and compared with the full load before it takes its place, and it takes its place whole. As in
    ``renew_lint_digest``, nothing is written when the code that runs is not the saved one or a file was saved meanwhile.
    """
    changed = _fail(f"the lexicon or its code changed while this ran; no compiled file is written. Run it again: {COMPILE_LEXICON}")
    if compile(_compiled_code()[0].read_bytes(), __file__, "exec", dont_inherit=True) != _RUNNING_CODE:
        raise changed
    with _reading_a_file():
        key = _compiled_key(path.read_bytes())
    lexicon = _load_in_full(path)
    with _without_garbage_collection():
        written = pack(key, *_facts_of(lexicon))
        same = _is_the_same(_from_facts(*unpack(written, key)), lexicon)
    if _compiled_key(path.read_bytes()) != key:
        raise changed
    if not same:
        raise _fail("the compiled file would not give the same lexicon; it is not written")
    file = compiled_lexicon_path(path)
    unfinished = file.with_name(f"{file.name}.{os.getpid()}")
    try:
        unfinished.write_bytes(written)
        unfinished.chmod(0o644)  # a service does not run as the user who builds its image
        unfinished.replace(file)
    finally:
        unfinished.unlink(missing_ok=True)
    return file


def renew_lint_digest(path: Path = LEXICON_PATH) -> str:
    """Lint the lexicon file in full, whatever its digest file says, then write the digest file and return the digest.

    The digest stands for the code that was read before the lint. When that is not the code that runs here, or a file of
    it was saved before the lint ended (it takes minutes on a busy machine), nothing is written.
    """
    changed = _fail(f"the code of the lint changed while this ran; no digest is written. Run it again: {RENEW_LINT_DIGEST}")
    code = _read_lint_code()
    if compile(code[0], __file__, "exec", dont_inherit=True) != _RUNNING_CODE:
        raise changed
    with _reading_a_file():
        data, lexicon = _read_lexicon(path)
        _lint_lexicon(lexicon)
        digest = _lint_digest(data, lexicon, code)
    if _read_lint_code() != code:
        raise changed
    lint_digest_path(path).write_bytes(digest.encode() + b"\n")
    return digest


def load_lexicon(path: str | Path | None = None) -> Lexicon:
    """Load, validate and cache the lexicon (default: the packaged ``crisis_lexicon_v1.yaml``)."""
    return _load(str(Path(path).resolve() if path is not None else LEXICON_PATH))


__all__ = [
    "CLAUSE_BREAK_WORDS",
    "CLAUSE_CONTINUATIONS",
    "CLAUSE_END",
    "CLAUSE_TAIL_MAX",
    "CLAUSE_TAIL_WORDS",
    "COMPILE_LEXICON",
    "EXCLUSION_END",
    "LEXICON_PATH",
    "LEXICON_VERSION",
    "MAX_GROUP_REPEAT",
    "NEGATION_POLICIES",
    "ORDINARY_CONTINUATIONS",
    "ORDINARY_EVENTS",
    "ORDINARY_OBJECTS",
    "RENEW_LINT_DIGEST",
    "Lexicon",
    "LexiconError",
    "Rule",
    "compiled_lexicon_is_current",
    "compiled_lexicon_path",
    "expand_clause_end",
    "lint_digest_path",
    "literal_anchors",
    "load_lexicon",
    "parse_lexicon",
    "renew_lint_digest",
    "without_exclusions",
    "write_compiled_lexicon",
]
