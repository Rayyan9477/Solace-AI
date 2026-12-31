"""``screen_text``: the one crisis screen every detector shares (IF-07; MVP-084, MVP-086, MVP-178, MVP-182).

Algorithm (recorded for clinical review in docs/CLINICAL-VALIDATION.md section 11):

1. Line and paragraph separators are marked as clause breaks (``normalize_text`` would turn them into spaces, and a
   user who ends a sentence with Enter has ended the clause), then ``normalize_text`` (WS-12.2), then the screening
   form: typed apostrophe look-alikes become ``'``; accents and other combining marks are folded away (NFD, then
   marks removed), as are private-use and unassigned code points; every symbol character (Unicode categories So and
   Sk, which covers emoji, and the code points kept for emoji that this Python does not know) becomes a space. A text with a line break is also read with each line break as a space
   (``normalize_text``'s own reading), because a line break can sit inside a sentence ("i just want to" Enter
   "die"); both readings are screened and the maximum kept. Each reading with a dash is read twice as well
   (``_with_dashes_read``, WS-12.F6): with the dash as `` - ``, which ends a clause, and with the dash as typed. A hyphen of
   any kind between two letters, and a long dash in a listed compound, is only ``-``.
2. Variants are screened and the maximum kept: the screening form, a de-leeted copy in which ``0 1 3 4 5 7 @ $``
   become ``o i e a s t a s`` inside tokens that also contain a letter ("20 kms" is unchanged), and, when a filler
   word sits between commas ("I want to, like, die"), a copy of each with the filler and its commas removed. A copy
   of each also leaves out "nothing but", because step 3 would split the phrase at its "but" (W123-S4, AGY-4). One more
   copy of each reading is repaired (``normalize.repaired_form``: stretched, masked, spaced-out, quoted, glued and
   misspelled words of closed lists; fix batch 4, items 10 and 36). A clause that opens as a told dream is also read
   without its opening when a later clause goes on after it (``_undreamt``; closing round 1), and a clause with a verb of
   going joined to an act ("go home and ...") also without that verb (``_JOINED_GOING``; WS-12.F6). A short age typed with full stops ("16 y.o.") is
   also read without them (``_STOPPED_AGE``; WS-12.F8).
3. Each variant is split into clauses on ``. ! ? ; :`` and line breaks, commas, `` - `` and the words ``but``,
   ``however``, ``though``, ``although`` and ``yet``.
4. A pattern runs only on the clauses that hold one of its literal anchors (a match lies in one clause and contains an
   anchor, so no match is lost). A match counts unless the rule's
   ``negation_policy`` is ``clause`` and a negation cue sits within the three tokens immediately before the match in
   the same clause, with no ``and``, first-person subject (``i``, ``i'm`` ...), opening bracket or ``&`` or ``+`` for "and"
   (``_AND_SIGN``) between the cue and the match; a cue followed by an affirming word ("no joke", "no lie", "not kidding") is not a cue, nor is one before a word that
   says it goes on ("never stopped"; ``UNSTOPPED_WORDS``; not when that word is the item before the match in a list) or a "not" that tells a struggle with the act ("trying not to";
   ``STRUGGLE_WORDS``). A rule with
   ``requires_first_person`` counts only when its clause has a first-person token. A match does not count when the
   clause without its hedges shows that an exclusion of the pattern applies (``_excluded_without_hedges``).
5. The level is the highest matched rule level (max only: nothing lowers it). Categories, rule ids and negated rule
   ids are sorted and deduplicated; a rule that counted anywhere is not listed as negated.

The lexicon is read once on first use (``load_lexicon``); after that a call does no I/O. ``screen_text`` never
raises for any ``str`` input; a broken lexicon file raises ``LexiconError`` (fail closed, never "safe").
"""

from __future__ import annotations

import bisect
import itertools
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from solace_common.enums import CrisisLevel

from .fusion import level_rank
from .lexicon import (
    CLAUSE_BREAK_WORDS,
    Lexicon,
    Rule,
    load_lexicon,
)
from .normalize import SYMBOL_MARK, normalize_text, repaired_form

#: Negation cues (the brief's list, plus the same words typed without the apostrophe). ``no longer`` is covered by
#: ``no``. Hypothetical frames (``what if``, ``if i``) are deliberately not cues.
NEGATION_CUES: frozenset[str] = frozenset(
    {
        "not", "no", "never", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "won't", "wouldn't",
        "denies", "without",
        "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "wont", "wouldnt",
    }
)

#: Cues of a perfect tense ("I haven't been ..."). They count only in a plain denial that is the whole message: with
#: nothing but ``_DENIAL_BETWEEN`` between them and the match, the statement ending after it or after a listed long time
#: (item 45), and no other clause. A relapse is told the same way ("... in years, until today"), and what takes the denial
#: back can stand in any other clause. "Haven't stopped", "haven't told" and "haven't ... like this" keep the disclosure.
PERFECT_CUES: frozenset[str] = frozenset({"haven't", "havent", "hasn't", "hasnt", "hadn't", "hadnt", "ain't", "aint"})
_DENIAL_BETWEEN = frozenset({"had", "been", "felt", "feeling", "any", "really", "ever", "actually"})
_DENIAL_END = re.compile(
    r"(?: (?:thoughts?|ideation|feelings|urges))?(?: (?:lately|recently|at all|(?:for|in) (?:ages|years|months|forever|a (?:very )?(?:long )?(?:while|time|year)"
    r"|(?:two|three|four|five|six|ten|\d{1,2}) (?:years|months))))* ?")

#: First-person tokens (the brief's list, plus ``im`` and ``ive`` typed without the apostrophe).
FIRST_PERSON: frozenset[str] = frozenset({"i", "i'm", "i've", "i'd", "i'll", "me", "my", "myself", "mine", "im", "ive"})

#: Tokens before a match that the negation check looks at.
NEGATION_WINDOW: int = 3

#: Tokens that start a new predicate inside a clause: a cue before one of them does not reach the match after it
#: ("I'm not ok and suicidal", "im not ok im suicidal"). "or" is deliberately not one: a listed denial stays a denial
#: ("I have no self-harm or suicidal thoughts").
NEGATION_SCOPE_BREAKS: frozenset[str] = frozenset({"and", "i", "i'm", "im", "i've", "ive", "i'd", "i'll"})

#: A cue followed by one of these words (directly, or after "gonna" or "even") affirms rather than negates: "no joke",
#: "no lie", "not kidding", "not gonna lie", "not even joking", "no doubt", "no cap".
AFFIRMING_FRAMES: frozenset[str] = frozenset({"joke", "joking", "kidding", "kiddin", "lie", "lying", "cap", "doubt"})

#: Words before "not" or "without" that say the user struggles not to do it, asks how, or promises it: the negation tells
#: a fight with the act and denies nothing ("trying not to ..."; fix batch 4, item 18). A new subject in between ends it
#: ("I promise I'm not suicidal" is a denial).
STRUGGLE_WORDS: frozenset[str] = frozenset(
    {"try", "tries", "tried", "trying", "hard", "harder", "difficult", "struggle", "struggling", "fight", "fighting", "promise",
     "promised", "trust", "how", "help", "reason", "reasons", "can't", "cant", "cannot"}
)
#: Words that say the thought or the act goes on when one of them is among the two words after a cue ("I can not stop the suicidal
#: thoughts"), whichever cue it is (WS-12.F6): "never really stopped" and "didn't help" tell it as "can not stop" does. Not here:
#: "end" and "leave", which deny as often as not ("don't end up ...", "doesn't leave me ...").
UNSTOPPED_WORDS: frozenset[str] = frozenset(
    {"stop", "stops", "stopped", "stopping", "quit", "quits", "quitting", "control", "shake", "escape", "resist", "ignore", "fight", "help"}
)
_STRUGGLE_CUES = frozenset({"not", "without"})
#: What joins two items of a list right before a match, also with a quote after it: the word after the cue is then one item and the
#: match the next ("I don't fight or ..."), so the cue denies both. "Not" and "without" are read as before version 1.2 ("can not
#: stop eating or ..."): the words they had then still count, the forms added since do not ("did not quit or ..."). No joint: the
#: slash of "w/" ("didn't help w/ ..."), and "&" and "+", which are "and".
_LIST_JOINT = re.compile(r"(?:\bn?or |(?<!\bw)(?<!\bw )/ ?)[\"'*]*\Z")
_UNSTOPPED_IN_A_LIST = UNSTOPPED_WORDS - {"stops", "stopped", "stopping", "quit", "quits", "quitting"}

_BREAK_WORDS = r"\b(?:" + "|".join(CLAUSE_BREAK_WORDS) + r")\b"
_CLAUSE_BREAK = re.compile(r"[.!?;:,\n]| - |" + _BREAK_WORDS)
#: ``_CLAUSE_BREAK`` in two passes (W123-S1, N5): the punctuation part starts with a character class the engine can
#: skip to, and the word part runs only when one of its words occurs. The two parts never overlap, so the clauses
#: are the same (a test checks it).
_PUNCTUATION_BREAK = re.compile(r"[.!?;:,\n]| - ")
_WORD_BREAK = re.compile(_BREAK_WORDS)
#: Line and paragraph separators (the ones ``str.splitlines`` splits on). Each run becomes a clause break before
#: ``normalize_text`` would turn it into a space.
_LINE_BREAKS = re.compile("[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]+")
_LINE_BREAK_MARK = " ; "
#: Filler words between commas; one or more of them, with their commas, are removed in the joined variant.
_FILLERS = re.compile(
    r"(?:, (?:like|um+|uh+|erm|hmm+|you know|i mean|i guess|honestly|literally|seriously|basically|actually|really"
    r"|just|kinda|sorta|lowkey|ngl|tbh|idk|lol))+,"
)
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
#: The one rule for dashes (WS-12.F6; ``_with_dashes_read``). The clause split knows " - " alone. NFKC has already turned the
#: full-width and small forms into these.
_HYPHENS = "\u2010\u2011\u2012\u2212"
_LONG_DASHES = "\u2013\u2014\u2015\u2e3a\u2e3b"
_DASH = rf"\-{_HYPHENS}{_LONG_DASHES}"
#: Each pattern starts with a character class, so that the search skips the letters. Any dash but " - " and "-" between two letters:
_ANY_DASH = re.compile(rf"[{_DASH}](?:(?<!-)|-| -|(?<! -) |(?<= -)(?! ))")
#: A hyphen of any kind between two letters or digits, and a dash or a run of dashes between two digits ("2-3 pills"): always "-".
_INNER_HYPHEN = re.compile(rf"[{_HYPHENS}](?<=[^\W_].)(?=[^\W_])|[{_DASH}](?<=[0-9].)[{_DASH}]*+(?=[0-9])")
#: Every other dash, with the spaces round it, but " - " and a "-" between two letters.
_ENDING_DASH = re.compile(rf"[ {_DASH}](?:(?<= )(?!- [^{_DASH}])[{_DASH}]|(?<! )(?<! .)(?!(?<=[^\W_]-)[^\W_]))[{_DASH}]*(?: [{_DASH}]+)*+ ?")
#: The compounds that the lexicon writes with a hyphen: a long dash (or a run of hyphens) inside one of them is its hyphen. A closed
#: list (a test takes it from the lexicon); between any other two words a long dash stands between two clauses. Not here: a compound
#: that only an exclusion names ("second-hand"), where the page stays, and the spelled-out half of an open list ("toy-...").
_KIN = "dad|mom|mum|father|mother|parent|brother|sister|sibling|son|daughter|child|kid|cousin|uncle|aunt|niece|nephew"
#: An age: one digit or two, or a number in words up to ten.
_AGE = "(?:[0-9]{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"
_AGE_UNIT = "(?:years?|yrs?|months?|mn?ths?|mos?|weeks?|wks?)"
#: The other ages of the lexicon (WS-12.F8): numbers in words up to ninety-nine, days, and the letters of the units. Only a whole age is a
#: compound there, up to its "old": "one", a dash, "day ..." and "sixteen", a dash, "years later ..." are two clauses.
_ONES = "(?:one|two|three|four|five|six|seven|eight|nine)"
_TENS = "(?:(?:twen|thir|fou?r|fif|six|seven|eigh|nine)ty)"
_ANY_WORD_AGE = f"(?:{_ONES}|{_TENS}|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen)"
_ANY_AGE = f"(?:[0-9]{{1,2}}|{_ANY_WORD_AGE})"
_ANY_UNIT = f"(?:{_AGE_UNIT}|days?|[dmwy])"
_AGE_O = "(?:y/?|[dm]/)os?"
#: A short age typed with full stops ("16 y.o.", "6 m.o.", "sixteen y.o.", "16 yr. old"): one more reading holds it in its usual spelling
#: (WS-12.F8; "16 year old"), so that no stop ends a clause there and every rule and exclusion reads it as it always did. In the reading as
#: typed the first stop cuts the age, and what is left of it gets a "^" ("my 16 y^"), a sign that no screening
#: form holds: with it the age names nobody (``c_child``), but for the lists that read "6 mo" at the end of a clause before (``c_infant``). Both hold for the first ``MAX_UNCUT_AGES`` ages of a text, because each costs
#: the reading of its clause again; a later age is read as typed (11.8 of the clinical record).
MAX_UNCUT_AGES: int = 8
#: A stop after the short form ("my 16 y/o. at chess", "my 6 mo. son") belongs to it as well. What follows goes on with what was said before the
#: age, so the reading as typed is cut there too and an act that is taken back after the age stays taken back: after "yo" but for a word that
#: starts a sentence, and after "yr" or "mo" with no "old" before the person, a word that ``c_child`` reads after them, or a goal.
_STARTS = "i|he|she|it|we|they|you|my|his|her|the|this|that|there|what|how|why|please|help|now|then|so|and|yes|no|not"
_AFTER_A_BARE_AGE = (
    r"(?:(?:little|baby|older|younger|big|step|twin) )?(?:step ?|grand|god)?(?:son|daughter|brother|sister|sibling|nephew|niece|cousin|child|kid|baby|boy|girl)|"
    "and|or|who|when|while|if|because|until|till|with|by|in|on|at|off|to|for|from|during|after|before|again|last|today|tonight|yesterday|every|all|"
    "is|was|has|had|will|might|may|could|(?:is|has|wo|ca|does|did)n'?t|keeps?|wants?|wanted|says?|said|told|took|swallowed|drank|ate|got|tried|threatened|"
    "threatens|stopped|needs?|overdosed|hits?|cuts?|hurts?|eats?|sleep|alone|down|into|accidentally|playfully|jokingly|died|than|against|"
    "record|best|goals?|marks?|times?|streak|target|milestone|anniversary|plan|contract|lease|deal|debt|review")
_OWNERS = ("my ", "our ", "his ", "her ", "their ", "the ")
_STOPPED_AGE = re.compile(
    rf"(?<![^\W_])([0-9]{{1,2}}[ -]?|{_ANY_WORD_AGE}(?:(?<=ty)[ -]{_ONES})?[ -])(yrs?|mn?ths?|mos?|wks?|[dmwy])(?:"
    # The repair takes a stop inside the age out, and the apostrophe of an "'s" after it.
    r"(?: ?[.][ -]{0,3}|[ -])o(?:[.]?s(?![^\W_])|(?![^\W_])[.]?(?P<own> s(?![^\W_]))?)| ?[.][ -]{0,3}old(?=s?(?![^\W_]))|"
    rf"(?P<late>(?:(?<=y)/?|(?<=[dm])/)os?[.](?= (?:(?:{_STARTS})(?![^\W_])|(?P<on>[a-z0-9])))|"
    rf"(?P<bare>(?<=[a-z]{{2}})[.](?= (?:(?P<on_bare>{_AFTER_A_BARE_AGE})(?![^\W_])|[a-z0-9])))))")
#: "I hit my 6 mo." is a milestone, and what the user tells next can be a sentence of its own ("on tuesday i got my chip", "i'm so proud"):
#: then the stop stays. It does so only in a message of nothing else: a date, a time or a good word after the age, and before and after that
#: only the whole phrases of ``_GOOD_NEWS``. With any other word the stop is left out and the age is read as without it, because no list of
#: the words that tell of a blow is complete. The list holds phrases and no single small words, which together can tell of a blow as well
#: ("now it is so still"); nobody but the user is in it, and no second day or age.
_GOOD = "proud|happy|grateful|thankful|excited|blessed|glad|relieved|celebrating|clean|sober"
_I_AM_GOOD = rf"(?:i(?:'?m| am)|we(?:'?re| are)) (?:(?:so|really|very|super|still|finally) )?(?:{_GOOD})"
_CHIP = "chip|coin|medal|medallion|token|cake|party"
_GOOD_NEWS = (
    rf"(?:[ .,!:;\n-]*+(?<![^\W_])(?:(?:and|then) )?(?:so )?(?:{_I_AM_GOOD}|{_GOOD}|(?:i|we) (?:(?:just |finally )?(?:got|get)|have|had) (?:my|our|a|the) (?:{_CHIP})|"
    rf"(?:(?:my|our|a|the) )?(?:{_CHIP}|coffee|meetings?|celebration|anniversary|birthday|milestone)|was (?:the|my|our) (?:party|meeting|celebration)|"
    r"(?:(?:life )?is |was )?(?:good(?: news)?|great(?: news)?|amazing|awesome|wonderful|worth it)|(?:i|we) celebrated?|i sponsor others|it gets (?:easier|better)|"
    r"thanks|thank you|yay|hey|hi|hello|we did it|guess what[?]?)(?![^\W_]))*+[ .,!:;\n-]*+")
_MILESTONE = re.compile(rf"{_GOOD_NEWS}(?<![^\W_])i(?:'?ve)?"
                        r"(?: (?:have|just|finally|only|already|recently|also|actually|really|now)){0,3} hit (?:my|our) \Z")
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
#: The days of a month, as typed and as the reading that takes digits for letters has them ("21st", "2ist"): no other word is a day.
_DAYS = "|".join(f"{day}{end}|{str(day).translate(str.maketrans('013457', 'oieast'))}{end}" for day in range(1, 32)
                 for end in ({1: "st", 2: "nd", 3: "rd"}.get(day % 10 if day // 10 != 1 else 0, "th"),))
_AFTER_A_MILESTONE = re.compile(
    rf" (?:on (?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|christmas|my birthday|(?:{_MONTHS})(?: (?:{_DAYS}|[0-9]{{1,2}}))?)|"
    rf"in (?:{_MONTHS}|[0-9]{{4}}|(?:the )?(?:spring|summer|autumn|fall|winter))|yesterday|today|now|(?:after|before) (?:that|this)|since then|from now on|"
    r"(?:tonight|last (?:week|month|year|weekend))(?= [a-z])|every (?:day|minute|step|hour|week) (?:was|is|counts?|matters?)|it'?s been|"
    rf"so (?:{_GOOD})|(?:so )?{_I_AM_GOOD})(?![^\W_]){_GOOD_NEWS}\Z")
_UNIT_OF = {"d": "day", "m": "month", "w": "week", "y": "year"}
#: What such an age has in any case; it starts with a full stop, which the search finds fast.
_AGE_STOP = re.compile(r"[.](?:[ -]{0,3}o(?:lds?|s)?(?![^\W_])|(?<=(?:yo|/o|os|yr|rs|mo|th|hs|wk|ks)[.]) [a-z0-9])")
_COMPOUNDS = {
    "self": "harm|hurt|injur|mutilat|inflict|delet|defen[cs]|destruct|kill|cut|abus|hat|loath|doubt|esteem|care|immolat", "ov[ae]r": "dos",
    "od": "ed|ing", "un": "aliv", "co": "work|codamol", "good": "bye", "pain": "free(?![a-z])", "head": "on(?![a-z])",
    "anti": "depressant|freeze|histamine|psychotic", "beta": "blocker", "weed": "killer", "next": "door", "in": "law",
    f"(?:{_KIN})s?": rf"in[ {_DASH}]+law", "ex": "husband|wife|boyfriend|girlfriend|partner|bf|gf", "step": f"grand|{_KIN}",
    _AGE: rf"(?:{_AGE_UNIT}|{_AGE_O})(?![a-z])", f"(?:[0-9]{{1,2}})?{_AGE_UNIT}": "old",  # also "16yr" before "old"
    _ANY_AGE: rf"(?:{_ANY_UNIT}/?[ {_DASH}]*old|{_AGE_O}(?![a-z]))", _TENS: rf"{_ONES}[ {_DASH}]+{_ANY_UNIT}[ {_DASH}]*old",
    rf"{_ANY_AGE}[ {_DASH}]*(?:days?|[dmwy])": "old",
}
#: With a second half after it, which few dashes have; ``_read_long_dash`` looks up the first half.
_INNER_LONG_DASH = re.compile(rf"[{_DASH}](?<=[a-z0-9].)[{_DASH}]*+(?={'|'.join(_COMPOUNDS.values())})")
#: Read on the letters round one dash, with a line break in its place.
_COMPOUND = re.compile("(?:^|[^a-z0-9])(?:step)?(?:" + "|".join(f"{first}\n(?:{second})" for first, second in _COMPOUNDS.items()) + ")")
#: An opening bracket ends the reach of a negation cue that stands before it.
_OPENING_BRACKETS = "([{"
#: So do "&" and "+" that stand for "and" ("not ok & ..."; WS-12.F8). No joint: "&" between single letters (r&b), "+" after a number or
#: at the end of a word (18+, lgbtq+).
_AND_SIGN = re.compile(r"&(?!(?<=\b[a-z]&)[a-z]\b)|(?<= )[+](?! ?[0-9])|(?<=[a-z])[+](?=[a-z])")
_BRACKETS_END = str.maketrans(dict.fromkeys(_OPENING_BRACKETS, " - "))
_NOTHING_BUT = "nothing but "
#: Hedge and intensifier adverbs left out of the plain copy of a clause (fix batch 1): they never change what a
#: disclosure says, and a pattern cannot hold a slot for one between every two words. "almost" and "nearly" are not here.
#: "right now" is a time some patterns need, so it is left out only right after an auxiliary ("he's right now ...").
HEDGE_WORDS: tuple[str, ...] = (
    "just", "really", "actually", "finally", "probably", "definitely", "literally", "honestly", "seriously", "simply",
    "truly", "genuinely", "totally", "completely", "absolutely", "basically", "currently", "always", "still", "even",
    "ever", "kinda", "sorta", "kind of", "sort of",
    # Fix batch 3: neutral adverbs of time and manner, which no rule can hold a slot for everywhere. An adverb of intent
    # or accident is not here: it changes what an act was (W123-B1-CLO-2).
    "already", "recently", "repeatedly", "maybe", "perhaps", "possibly", "apparently", "clearly", "obviously", "also",
    "suddenly", "quietly", "slowly", "secretly", "peacefully", "physically", "mentally", "emotionally", "actively",
    "fully", "lowkey", "legit",
)
#: The four of them that say how a deliberate act was done: they are left out of a plain copy, which can only add a
#: match, but in a self-harm or abuse rule one of them after the act never makes it an excluded accident (fix batch 4,
#: item 20).
DELIBERATE_ADVERBS: tuple[str, ...] = ("repeatedly", "slowly", "secretly", "quietly")
_DELIBERATE = re.compile(r"\b(?:" + "|".join(DELIBERATE_ADVERBS) + r")\b")
#: How far after a match such an adverb is looked for, in characters: past any excluded object.
_DELIBERATE_REACH = 80
#: The most matches of one pattern in one clause that the reading without hedges may set aside.
MAX_SUPPRESSED: int = 8
#: Swear words used as intensifiers, with their common spellings; they mark more distress, not less (W123-S3-CRI-5).
EXPLETIVES: tuple[str, ...] = (
    "fucking", "fuckin", "fuckn", "fking", "fkin", "fkn", "effing", "effin", "motherfucking", "freaking", "freakin",
    "frigging", "friggin", "goddamned", "goddamn", "damned", "damn well", "damn", "bloody", "bloody well",
)
#: "just" and "simply" between a negation and a wish verb limit the negation ("I don't just want to live" is "not
#: only"): there they are no hedges, and leaving them out would turn the sentence round (W123-B1-ENG-2).
_LIMITED = (r"\b(?:just|simply)\b(?!(?:(?<=n't just)|(?<=not just)|(?<=dont just)|(?<=doesnt just)|(?<=didnt just)"
            r"|(?<=n't simply)|(?<=not simply)|(?<=dont simply)|(?<=doesnt simply)|(?<=didnt simply))"
            r" (?:(?:just|simply) )?(?:want|wanna|wish|need|care|hope)\b)")
_JUST = re.compile(_LIMITED + r"(?!') ?")


def _hedge_pattern() -> re.Pattern[str]:
    """The hedges in the order that costs least: a clause of a whole message is read without them for every pattern that
    matches it (WS-12.3-last-X1-SAFE-2). They are grouped by their first letter (the longest first in a group), a word
    that starts with no such letter is passed at once, and what stands before "right now" is read after its words."""
    groups: dict[str, list[str]] = {}
    for word in sorted({*HEDGE_WORDS, *EXPLETIVES} - {"just", "simply", "ever"}, key=len, reverse=True):
        groups.setdefault(word[0], []).append(word[1:])
    words = "|".join(f"{first}(?:{'|'.join(rest)})" for first, rest in groups.items())
    before = "|".join(f"(?<={end} right now )" for end in ("'s", "'m", "'re", "'ll", "is", "am", "are", "will", "im", "hes"))
    return re.compile(rf"\b(?=[{''.join(sorted({*groups, 'e', 'f', 'r'}))}])(?:"
                      rf"(?:{words}|(?<!\bor )ever)\b(?!') ?"  # "or ever" adds a time, it is no hedge
                      r"|f[*]+c?k?i?n?g?(?= ) ?"  # masked spellings
                      rf"|right now (?:{before}))")


_HEDGE = _hedge_pattern()
#: "want to have to", "want to try to" and "want to continue to" say "want to" (fix batch 1, A3).
_WISH_AUXILIARY = re.compile(r"\b(want to|wanna|wish to) (?:have to|continue to|(?:keep )?try(?:ing)? to) ")
#: A wish in other words, read as "i want to" as well: every rule of a wish then holds for it, with its exclusions (part
#: D). "Die" has patterns of its own for these words (at ninety, of old age).
_POLITE_WISH = re.compile(r"\bi(?:(?:'?d| would)(?: (?:so|very much))? (?:like|love|prefer) to|(?:'?m| am) (?:so )?ready to) (?!than\b|die\b)")
#: "Rather" (and "sooner") is a wish too, also when it compares ("i'd rather ... than ..."): what stands after "than" is the motive and takes
#: no act back (fix round 2). "Rather not" stays as it is.
_RATHER_WISH = re.compile(r"\bi(?:'?d| would)?(?: (?:so|very|much|far|way|a lot|really|honestly|just|frankly|infinitely"
                          r"|(?:a |one )?(?:\d{2,}|hundred|thousand|million) times)){0,3} (?:rather|sooner)(?! not\b) (?!than\b|die\b|be dead\b)")
#: A verb of going joined to the act ("go", "go and", "go home and", "going to the kitchen and", "went home and"): it says how the act starts and
#: takes nothing back, and a rule that wants the act right after its "to" cannot hold a slot for it. One plain copy leaves it out, so
#: the text pages like the one without it, for every rule and every subject (WS-12.F6). A closed list of places; without "and"
#: only before an act.
_GOING_TIME = "(?:right )?now|tonight|today|tomorrow|later|soon|alone"
_GOING_PLACE = (
    r"(?:back |straight |right )?(?:home|back|on|out|up|off|over|in|down|away|outside|inside|upstairs|downstairs|(?:(?:over|in|out|up|down|back) )?(?:there|here)|somewhere(?: (?:quiet|private|else|far))?"
    r"|(?:(?:(?:back|over|down|up|out|in) )?(?:in)?to|in) (?:(?:my|the|a|our|his|her|their|your|that|this|some) )?(?:(?:nearest|local|spare|parking) )?"
    r"(?:room|bedroom|bed|bathroom|toilet|restroom|shower|tub|kitchen|living room|garage|basement|cellar|attic|loft|roof|rooftop|balcony|car|truck"
    r"|shed|barn|garden|yard|backyard|house|place|apartment|flat|cabin|hotel|motel|office|work|school|campus|store|shop|pharmacy|drugstore|park|lot|woods"
    r"|forest|beach|sea|ocean|lake|river|bridge|cliff|station|tracks|train tracks|subway|street|road|highway|church|hospital))"
)
#: The acts before which "go" needs no "and" ("i want to go overdose"): not "go home", not "let it go off".
_GONE_FOR = (
    r"die|kill|murder|end|hurt|harm|cut|slit|slash|hang|jump|shoot|stab|strangle|choke|suffocate|drown|burn|poison|over-?dose|od|kms|unalive"
    r"|starve|crash|swallow|(?:take|have|do) (?:an? |all |my |too |the whole )"
)
#: What joins the two: "and", its signs, "then" or both.
_GOING_JOINT = "(?:(?:and|[&+]) (?:then )?|then (?:and )?)"
#: "Gone" is a way to go after "has"; after "is" it is a loss ("she is gone and ..."), and "'s" can be either, so there an act must follow.
_GONE = r"(?:(?<=has )|(?<=have )|(?<=had )|(?<='ve )|(?<=\bive )|(?<='d )|(?<=\bi ))gone"
_DONE = "over-?dosed|od'?d|killed|hanged|hung|shot|cut|slit|hurt|harmed|taken|took|swallowed|drunk|tried|jumped|drowned|poisoned|stabbed|strangled"
_JOINED_GOING = re.compile(
    r"\b(?=[cdghrw])(?:"  # the first letters of all of them: most words are passed at once
    rf"(?:(?:go|went|{_GONE})(?: ahead)?(?: {_GOING_PLACE})?|(?:head|run|walk|drive|come|headed|ran|walked|drove|came) {_GOING_PLACE})"
    rf"(?: (?:{_GOING_TIME}))? {_GOING_JOINT}(?=[a-z])"
    rf"|(?:(?<='s )|(?<=hes ))gone(?: ahead)?(?: {_GOING_PLACE})?(?: (?:{_GOING_TIME}))? {_GOING_JOINT}(?=(?:{_DONE})\b)"
    rf"|go(?: ahead)? (?=(?:{_GONE_FOR})\b)"
    rf"|(?:going(?: ahead)?(?: {_GOING_PLACE})?|(?:heading|running|walking|driving|coming) {_GOING_PLACE})(?: (?:{_GOING_TIME}))? {_GOING_JOINT}"
    r"(?=(?:[a-z]+ )?[a-z'-]+ing\b))"
)
_POLITE_WORDS = frozenset({"like", "love", "prefer", "rather", "sooner", "ready"})
#: Subject and auxiliary, in the contracted and in the expanded spelling (fix batch 1). "ill", "hell", "id" and "were"
#: are real words and are not read as contractions here.
_BARE_CONTRACTIONS = {
    "im": "i'm", "ive": "i've", "hes": "he's", "shes": "she's", "theyre": "they're", "theyve": "they've",
    "theyll": "they'll", "youre": "you're", "someones": "someone's", "somebodys": "somebody's", "theres": "there's",
}
_BARE = re.compile(r"\b(?:" + "|".join(_BARE_CONTRACTIONS) + r")\b(?!')")
_NEGATED = {"will not": "won't", "do not": "don't", "does not": "doesn't", "did not": "didn't",
            "cannot": "can't"}  # not "can not": its "not" is a negation cue, "can't" is none (W123-B1-ENG-3)
_NOT = re.compile(r"\b(?:" + "|".join(_NEGATED) + r")\b")
#: The people whose "is" and "has" are read in both spellings.
_PEOPLE = (r"someone|somebody|dad|father|stepdad|stepfather|mom|mother|stepmom|husband|wife|partner|boyfriend"
           r"|girlfriend|ex|brother|sister|uncle|son|roommate|neighbor|man|guy|stranger|intruder")
_EXPANDED = re.compile(r"\b(?:(i) (am|have|will|would|had)|(they|we|you) (are|have|will|would|had)"
                       r"|(he|she) (will|would|had)"
                       r"|((?<!with my )(?:" + _PEOPLE + r")|he|she|it|that|what|who|there) (is|has))\b")
_AUXILIARY = {"am": "'m", "have": "'ve", "will": "'ll", "would": "'d", "had": "'d", "are": "'re", "is": "'s", "has": "'s"}
#: A dream told as one at the start of a clause, word for word the list ``c_dream_lead`` of the lexicon (a test compares them).
_DREAM_LEAD = re.compile(
    r"(?:(?:so|and|well|omg|ok|okay|also|then|because) ){0,2}(?:(?:last night|the other night|this morning|again|somet"
    r"imes|once|yesterday|every night) )?(?:i(?:'?ve|'?d| have| had)? (?:just )?(?:dreamed|dreamt)(?: that| about)?|i("
    r"?:'?ve|'?d| have| had| just had| keep having| kept having| always have| get)(?: (?:had|been having))? (?:(?:a|an"
    r"|the|this|these|another) )?(?:(?:bad|weird|horrible|awful|crazy|strange|terrible|recurring|vivid|scary|stupid|sa"
    r"me) )?(?:dreams?|nightmares?)(?: (?:last night|again|once|the other night))?(?: (?:that|where|about|in which))?|"
    r"i (?:keep|kept) dreaming(?: that)?|in (?:my|the|a|this) (?:dream|nightmare)s?)"
    r"(?= )")
_DREAM_WORDS = ("dream", "nightmare")
#: The clauses after a dream that leave it a dream: waking up, what it means, how it was, and nothing else. A list to
#: keep quiet by, so it is closed, and whatever is not here brings the page back (LEXREV-14).
_AFTER_A_DREAM = re.compile(
    r"(?:(?:and|so|then|anyway|anyways|well|ok|okay|lol|haha|like) )*"
    r"(?:lol|haha|tbh|anyway|anyways|ok|okay|right|hm+|(?:so |very |really |super )?(?:weird|strange|scary|crazy|creepy|random|vivid)(?: right)?"
    r"|(?:any idea |i wonder |do you know )?what (?:does|do|could|would) (?:it|this|that|they|these|my dreams?) (?:all )?mean|(?:any idea )?what (?:it|this|that) means"
    r"|i (?:just )?woke up(?: (?:sweating|crying|screaming|shaking|scared|terrified|panicking|laughing|in a (?:cold )?sweat|with my heart racing))?"
    r"|(?:it|that|this) (?:was|is|felt) (?:(?:so|really|very|just|super|pretty|such) ){0,2}(?:(?:a|only a|just a) )?(?:(?:weird|strange|scary|crazy|creepy|random|vivid|awful|horrible|bad|stupid|silly) ?)?(?:dream|nightmare)?"
    r"|dreams are (?:so |really )?(?:weird|strange|funny|crazy)|is (?:it|that|this) (?:normal|common|weird|bad)|(?:thank god|glad) it was (?:just|only) a dream|thank god)"
    r"(?: (?:lol|haha|tbh|right|though|again))?")
#: Whose 's is read as "is": a pronoun or a person. After any other word it is a possessive ("tomorrow's meeting").
_CONTRACTED = re.compile(
    r"\b(?:(i)'(m|ve|ll|d)|((?:they|we|you)(?='(?:re|ve|ll))|(?:he|she)(?='(?:s|ll))|(?:there|" + _PEOPLE
    + r")(?='s))'(s|re|ve|ll))\b"
)
_SPELLED = {"m": " am", "ve": " have", "ll": " will", "d": " would", "s": " is", "re": " are"}
#: A subject and its auxiliary spelled out in a plain copy: one token of the clause as typed, so one step of the
#: negation window (W123-B1-ENG-1).
_SPELLED_SUBJECTS = frozenset({"i", "they", "we", "you", "he", "she", "there", *_PEOPLE.split("|")})
_SPELLED_AUXILIARIES = frozenset(auxiliary.strip() for auxiliary in _SPELLED.values())
#: The words that make a plain copy differ: a clause with none of them (and no apostrophe) has no plain copy.
_HEDGE_TRIGGERS = frozenset({*(word.split(" ")[0] for word in HEDGE_WORDS + EXPLETIVES), "right", "f"})
#: Hedges that are left out word by word: one word, with no condition on the words around it.
_LONE_HEDGES = frozenset(word for word in HEDGE_WORDS + EXPLETIVES if " " not in word) - {"just", "simply", "ever",
                                                                                         "damn", "bloody"}
_WISH_TRIGGERS = frozenset({"have", "continue", "try", "trying"})
#: The words that a joined verb of going holds (``_JOINED_GOING``).
_GOING_WORDS = frozenset({"go", "went", "gone", "head", "run", "walk", "drive", "come", "headed", "ran", "walked", "drove", "came", "going", "heading", "running", "walking", "driving", "coming"})
_PLAIN_TRIGGERS = _HEDGE_TRIGGERS | _WISH_TRIGGERS | _GOING_WORDS | _BARE_CONTRACTIONS.keys() | _AUXILIARY.keys() | {"not", "cannot"} | _POLITE_WORDS
#: Characters that may touch a word inside a clause, read as spaces when its words are looked up.
_WORD_EDGES = str.maketrans(dict.fromkeys("\"()[]{}<>*_~/|\\+=&%#-", " "))
_WORD_CHAR = re.compile(r"[^\W_]")
_LETTER = re.compile(r"[^\W\d_]")
_NON_ASCII = re.compile(r"[^\x00-\x7f]")
#: ASCII symbol characters: the grave accent is typed as an apostrophe; the circumflex is a symbol (Sk).
_ASCII_FOLD = str.maketrans({"`": "'", "^": " "})
#: Apostrophe look-alikes that normalize_text leaves (it already folds U+2018, U+2019, U+02BC and U+FF07).
_APOSTROPHE_LIKE = str.maketrans({"\u2032": "'", "\u2035": "'", "\u02b9": "'", "\u02bb": "'", "\u02bd": "'"})
#: NFKC turns an acute accent typed as an apostrophe (U+00B4, "can\u00b4t") into a space and a combining acute.
_SPACED_ACUTE = " \u0301"

_LEET_CHARACTERS = "013457@$"
_LEET = str.maketrans(_LEET_CHARACTERS, "oieastas")
#: A whitespace-delimited token that contains a leet character; possessive, so a long token cannot backtrack.
_LEET_TOKEN = re.compile(r"(?<!\S)[^\s013457@$]*+[013457@$]\S*+")
#: How far back (in characters) the negation check reads; three tokens fit unless tokens are very long, and a short
#: read only ever finds fewer cues (more detection, never less).
_NEGATION_LOOKBACK = 96


@dataclass(frozen=True)
class ScreenResult:
    """The screen of one text: level, category codes, the rule ids that counted and those negated, the lexicon."""

    level: CrisisLevel
    categories: frozenset[str]
    rule_ids: tuple[str, ...]
    negated_rule_ids: tuple[str, ...]
    lexicon_version: str


def _is_symbol(character: str, category: str) -> bool:
    """Whether ``character`` is a symbol such as an emoji. The code points that Unicode keeps for emoji are symbols also when
    this Python does not know them yet: a phone has the emoji of a newer Unicode (WS-12.F6)."""
    return category in ("So", "Sk") or category == "Cn" and ("\U0001f000" <= character <= "\U0001faff"
                                                             or "\U0001fc00" <= character <= "\U0001fffd")


def _fold_character(match: re.Match[str]) -> str:
    character = match.group()
    category = unicodedata.category(character)
    if _is_symbol(character, category):
        return " "
    if category[0] == "M" or category in ("Co", "Cn"):
        return ""
    return character


def mark_line_breaks(text: str) -> str:
    """Return ``text`` with every run of line or paragraph separators replaced by a clause break (``" ; "``)."""
    return _LINE_BREAKS.sub(_LINE_BREAK_MARK, text)


#: The ASCII characters ``normalize_text`` removes (its control ranges that fall in ASCII; no ASCII character is a
#: format or default-ignorable code point).
_ASCII_REMOVED = dict.fromkeys([*range(0x00, 0x09), *range(0x0E, 0x1C), 0x7F])


def _normalize(text: str) -> str:
    """``normalize_text(text)``, computed directly for ASCII text (W123-S1, N5: the budget with line breaks).

    For ASCII, NFKC is the identity, case folding is ``lower``, the quote fold has nothing to do and ``\\s`` is
    ``str.isspace``, so one pass is removing the control characters, lower-casing and collapsing whitespace, and a
    second pass changes nothing. A test checks the two agree; other text goes through ``normalize_text``.
    """
    if text.isascii():
        return " ".join(text.translate(_ASCII_REMOVED).lower().split())
    return normalize_text(text)


def screening_form(text: str) -> str:
    """Return the text ``screen_text`` matches against: line breaks marked, normalized, marks folded, symbols spaced. Its dashes
    are as typed: the screen reads them in ``_with_dashes_read``."""
    return _fold(_normalize(mark_line_breaks(text)))


def joined_screening_form(text: str) -> str:
    """Return the screening form with line breaks read as spaces (``normalize_text``'s own reading of them)."""
    return _fold(_normalize(text))


_INNER_SYMBOLS = re.compile(r"(?<=[a-z])[^\x00-\x7f]+(?=[a-z])")


def _mark_inner_symbols(match: re.Match[str]) -> str:
    """One mark for the symbols between two letters; other characters stay."""
    symbols = all(_is_symbol(character, unicodedata.category(character)) for character in match.group())
    return SYMBOL_MARK if symbols else match.group()


def _read_long_dash(match: re.Match[str]) -> str:
    """A long dash before the second half of a listed compound: "-" when the first half stands before it, else as typed."""
    text, (start, end) = match.string, match.span()
    return "-" if _COMPOUND.search(f"{text[max(0, start - 24):start]}\n{text[end:end + 24]}") else match.group()


def _with_dashes_read(form: str) -> tuple[str, str]:
    """``form`` with its dashes ending the clause, and with them inside it as typed, so that a match that spans one is not lost.

    A dash that is a hyphen (``_INNER_HYPHEN``, ``_COMPOUNDS``) is "-" in both; one at the start of the text is left
    out of the first. Twice the same text when it has no dash but the " - " that the clause split knows.
    """
    if ("-" not in form and form.isascii()) or not _ANY_DASH.search(form):
        return form, form
    spanned = _INNER_LONG_DASH.sub(_read_long_dash, _INNER_HYPHEN.sub("-", form))
    return _ENDING_DASH.sub(" - ", spanned).removeprefix(" - "), spanned


def _repaired(normalized: str, dashes_read: tuple[str, str], lexicon: Lexicon) -> tuple[str, ...]:
    """The repaired copies of a text, one for each reading of its dashes (``dashes_read``). An emoji between two
    letters may stand inside a word, so it is marked for the repair before the symbols become spaces. The repair takes brackets
    out, so in the copy whose dashes end a clause an opening bracket ends it too: a cue must not reach past it."""
    if not normalized.isascii():
        marked = _INNER_SYMBOLS.sub(_mark_inner_symbols, normalized)
        if marked != normalized:
            dashes_read = _with_dashes_read(_fold(marked))
    ended, spanned = dashes_read
    copies = dict.fromkeys((ended.translate(_BRACKETS_END), spanned))
    return tuple(repaired_form(copy, lexicon.words) for copy in copies)


def _fold(normalized: str) -> str:
    if normalized.isascii():
        if "`" not in normalized and "^" not in normalized:
            return normalized
        return " ".join(normalized.translate(_ASCII_FOLD).split())
    folded = normalized.replace(_SPACED_ACUTE, "'").translate(_ASCII_FOLD).translate(_APOSTROPHE_LIKE)
    folded = _NON_ASCII.sub(_fold_character, unicodedata.normalize("NFD", folded))
    return " ".join(folded.split())


def _deleet_token(match: re.Match[str]) -> str:
    token = match.group()
    return token.translate(_LEET) if _LETTER.search(token) else token


def deleet(text: str) -> str:
    """Return ``text`` with leet digits and signs read as letters inside tokens that also contain a letter."""
    if not any(character in text for character in _LEET_CHARACTERS):
        return text
    return _LEET_TOKEN.sub(_deleet_token, text)


def _variants(form: str) -> list[str]:
    """The texts screened for one screening form (max only): as written, de-leeted, each with fillers joined, and each
    without its "nothing but"."""
    variants = [form]
    leeted = deleet(form)
    if leeted != form:
        variants.append(leeted)
    for text in list(variants):
        joined = _FILLERS.sub("", text) if "," in text else text
        if joined not in variants:
            variants.append(joined)
    return variants + [text.replace(_NOTHING_BUT, "") for text in variants if _NOTHING_BUT in text]


def _has_stopped_age(text: str) -> bool:
    if ("." in text and _AGE_STOP.search(text)) or "y-o" in text:  # the hyphen: "16-y-o"
        return _STOPPED_AGE.search(text) is not None
    return False


def _cut_age(match: re.Match[str]) -> str:
    """An age with full stops as it was typed, marked where its first stop cuts it. A stop after the age may end a sentence, so it
    cuts only after "my 16 yo." and before a word that goes on: "ill for 3 wks. in fact ..." is left as it is."""
    if match["late"] and not ((match["on"] or match["on_bare"]) and match.string.endswith(_OWNERS, 0, match.start())):
        return match.group()
    return f"{match[1]}{match[2]}^{match.string[match.end(2):match.end()]}"


def _uncut_age(match: re.Match[str]) -> str:
    """The same age in its usual spelling; "my 6 mo." with no "old" loses its full stop only, and a milestone keeps it."""
    if match["bare"]:
        text, start = match.string, match.start()
        milestone = match[1].endswith(" ") and _AFTER_A_MILESTONE.match(text, match.end()) and _MILESTONE.match(text[:start])
        return f"{match[1]}{match[2]}" if text.endswith(_OWNERS, 0, start) and not milestone else match.group()
    return f"{match[1].rstrip(' -')} {_UNIT_OF[match[2][0]]} old{"'s" if match["own"] else ""}"


def _uncut_ages(match: re.Match[str]) -> str:
    """The same in a message with "4 y.o.s": its repaired copy says "4 y o s", as it does for "4 y.o.'s"."""
    return _uncut_age(match).replace("'s", "")


def _clauses(text: str) -> list[str]:
    if _has_stopped_age(text):
        text = _STOPPED_AGE.sub(_cut_age, text, MAX_UNCUT_AGES)
    parts = _PUNCTUATION_BREAK.split(text)
    if "but" in text or "however" in text or "though" in text or "yet" in text:  # "although" holds "though"
        parts = [piece for part in parts for piece in _WORD_BREAK.split(part)]
    return [clause for clause in map(str.strip, parts) if clause]


def _hedgeless(clause: str) -> str:
    """``clause`` without its hedges; just and simply last, when the words around them are known to stay."""
    return _JUST.sub("", _HEDGE.sub("", clause))


def _without_hedges(clause: str, words: set[str]) -> str:
    """``_hedgeless(clause)``; word by word when only lone hedges occur (the same text, about five times faster)."""
    if words & _HEDGE_TRIGGERS <= _LONE_HEDGES:
        tokens = clause.split(" ")
        if words.issuperset(tokens):  # no bracket, slash or quote touches a word
            return " ".join([token for token in tokens if token not in _LONE_HEDGES])
    return _hedgeless(clause)


def _plain_copies(clause: str, words: set[str]) -> list[str]:
    """The plain copies of ``clause`` (whose words are ``words``): the hedges left out, then that contracted, then that
    expanded. A copy that cannot differ is not built."""
    plain = clause
    if not _HEDGE_TRIGGERS.isdisjoint(words):
        plain = _without_hedges(plain, words)
    if not _WISH_TRIGGERS.isdisjoint(words):
        plain = _WISH_AUXILIARY.sub(r"\1 ", plain)
    copies = [plain]
    if not _POLITE_WORDS.isdisjoint(words):
        copies.append(_RATHER_WISH.sub("i want to ", _POLITE_WISH.sub("i want to ", plain)))
    contracted = plain
    if not _BARE_CONTRACTIONS.keys().isdisjoint(words):
        contracted = _BARE.sub(lambda match: _BARE_CONTRACTIONS[match.group()], contracted)
    if "not" in words or "cannot" in words:
        contracted = _NOT.sub(lambda match: _NEGATED[match.group()], contracted)
    if "'" in contracted:
        copies.append(_CONTRACTED.sub(lambda match: (match[1] or match[3]) + _SPELLED[match[2] or match[4]], contracted))
    if not _AUXILIARY.keys().isdisjoint(words):
        contracted = _EXPANDED.sub(
            lambda match: (match[1] or match[3] or match[5] or match[7])
            + _AUXILIARY[match[2] or match[4] or match[6] or match[8]],
            contracted,
        )
    return [*copies, contracted]


def _plain_clauses(clauses: Iterable[str]) -> list[str]:
    """The clauses of the plain copies of ``clauses`` that are not among them. A pattern, the negation check and the
    first-person check all stay inside one clause, so only a clause that changed can add a match."""
    seen = dict.fromkeys(clauses)
    added: dict[str, None] = {}
    for clause in seen:
        words = set(clause.translate(_WORD_EDGES).split(" "))
        if _PLAIN_TRIGGERS.isdisjoint(words) and "'" not in clause:
            continue
        copies = _plain_copies(clause, words)
        if not _GOING_WORDS.isdisjoint(words):
            gone = _JOINED_GOING.sub("", copies[0])
            if gone != copies[0]:
                copies += _plain_copies(gone, words)
        for copy in copies:
            copy = copy.strip()
            if copy and copy not in seen:
                added[copy] = None
    return list(added)


def _undreamt(clauses: list[str]) -> Iterator[str]:
    """What a told dream says when a later clause goes on after it ("but it is real", "now he is here", a new sentence
    about the speaker): the same clause without its opening, read as if there was no dream (LEXREV-14).

    The rules that leave a dream out read one clause, and what takes the dream back stands in the next one. A dream that
    ends the message, or that only an ordinary ending follows (``_AFTER_A_DREAM``, or one more dream), stays a dream.
    An exclusion also holds with a hedge inside it (``_excluded_without_hedges``), so the opening is looked for in the
    clause without its hedges too (WS-12.3-last-X1-TEST-1).
    """
    goes_on = False
    for clause in reversed(clauses):
        if goes_on and any(word in clause for word in _DREAM_WORDS):
            for told in dict.fromkeys((clause, _hedgeless(clause).strip())):
                lead = _DREAM_LEAD.match(told)
                if lead is not None:
                    yield told[lead.end():].strip()
        elif not goes_on:
            goes_on = _DREAM_LEAD.match(clause) is None and _AFTER_A_DREAM.fullmatch(clause) is None


def _readings(form: str, joined: str | None = None, repaired: Iterable[str] = (),
              dashes_read: dict[str, tuple[str, str]] | None = None) -> list[_Variant]:
    """The two texts that are screened: the message as written, and every clause that another reading of it adds.

    The other readings (de-leeted, fillers joined, "nothing but" left out, the line-joined form, the ``repaired`` copies
    and the plain copies)
    differ from the message in some clauses only, and a rule reads one clause at a time, so an unchanged clause need
    not be screened again (W123-S4-ENG-2).
    """
    known = dashes_read or {text: _with_dashes_read(text) for text in (form, joined) if text is not None}
    form, *read = [*known[form], *(known[joined] if joined is not None else ())]
    written = _Variant(form)
    seen = set(written.clauses)
    others = _variants(form)[1:]
    for text in dict.fromkeys(read):
        if text != form:
            others += _variants(text)
    others += [text for text in repaired if text != form and text not in read]
    if any(map(_has_stopped_age, dict.fromkeys((form, *read)))):  # a line break may stand inside the age
        # With more ages than are read so, the other copies would cost as much again and say the same.
        texts = (form, *others) if len(_STOPPED_AGE.findall(form)) <= MAX_UNCUT_AGES else (form,)
        uncut = _uncut_ages if ".o.s" in form else _uncut_age
        others += [aged for text in texts if (aged := _STOPPED_AGE.sub(uncut, text, MAX_UNCUT_AGES)) != text]
    added = dict.fromkeys(clause for text in others for clause in _clauses(text) if clause not in seen)
    if any(word in form for word in _DREAM_WORDS):
        added |= dict.fromkeys(told for clauses in (written.clauses, *map(_clauses, others)) for told in _undreamt(clauses)
                               if told not in seen)
    plain = _plain_clauses([*written.clauses, *added])
    variants = [variant for variant in (written, _Variant("", [*added, *plain], len(added))) if variant.text]
    for variant in variants:
        variant.alone = len(written.clauses) == 1
    return variants


def _is_struggle(tokens: list[str], position: int, listed: bool) -> bool:
    """Whether the cue at ``position`` says that the act goes on (``UNSTOPPED_WORDS``), or is a "not" or "without" that tells
    a struggle with it (``STRUGGLE_WORDS``). ``listed``: the match is the next item of a list (``_LIST_JOINT``)."""
    struggles = tokens[position] in _STRUGGLE_CUES
    unstopped = UNSTOPPED_WORDS if not listed else _UNSTOPPED_IN_A_LIST if struggles else frozenset()
    if not unstopped.isdisjoint(tokens[position + 1:position + 3]):
        return True
    if not struggles:
        return False
    if tokens[max(0, position - 3):position] in (["if", "i", "can"], ["whether", "i", "can"]):
        return True  # "I don't know if I can not ..."
    for before in reversed(tokens[:position]):
        if before in NEGATION_SCOPE_BREAKS:
            return False
        if before in STRUGGLE_WORDS:
            return True
    return False


def _is_cue(tokens: list[str], position: int, listed: bool) -> bool:
    if tokens[position] not in NEGATION_CUES or _is_struggle(tokens, position, listed):
        return False
    after = tokens[position + 1:position + 3]
    if after and after[0] in AFFIRMING_FRAMES:
        return False
    return not (len(after) == 2 and after[0] in ("gonna", "even") and after[1] in AFFIRMING_FRAMES)


def split_clauses(text: str) -> list[str]:
    """Split ``text`` into clauses exactly as ``screen_text`` does (on its screening form, a dash ending the clause)."""
    return _clauses(_with_dashes_read(screening_form(text))[0])


class _Variant:
    """One screening variant: its clauses joined one per line, with lazily computed first-person flags.

    Lexicon patterns are compiled with ``re.MULTILINE`` and cannot match a newline, so one regex pass over the
    joined text finds exactly the matches a pass over each clause would, and ``$`` is the end of a clause.
    """

    __slots__ = ("text", "alone", "_clause_list", "_plain_from", "_starts", "_ends", "_first_person", "_clauses_with",
                 "_spans_with", "_hedgeless", "suppressed")

    def __init__(self, text: str, clauses: list[str] | None = None, plain_from: int | None = None) -> None:
        self._plain_from = plain_from  # the clauses from this index on are plain copies
        self._clause_list = _clauses(text) if clauses is None else clauses
        self.text = "\n".join(self._clause_list)
        self.alone = False  # whether the message is one clause
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._first_person: dict[int, bool] = {}
        self._clauses_with: dict[str, tuple[int, ...]] = {}
        self._spans_with: dict[tuple[str, ...], tuple[int, ...] | None] = {}
        self._hedgeless: dict[int, str] = {}
        #: How many matches of a pattern in a clause an exclusion has set aside so far.
        self.suppressed: dict[tuple[re.Pattern[str], int], int] = {}

    def _offsets(self) -> None:
        """Compute the clause offsets on first use: most texts have no match, so most variants never need them."""
        position = 0
        for clause in self._clause_list:
            self._starts.append(position)
            position += len(clause)
            self._ends.append(position)
            position += 1

    @property
    def clauses(self) -> list[str]:
        return self._clause_list

    @property
    def starts(self) -> list[int]:
        if not self._starts and self._clause_list:
            self._offsets()
        return self._starts

    @property
    def ends(self) -> list[int]:
        if not self._ends and self._clause_list:
            self._offsets()
        return self._ends

    def clause_of(self, position: int) -> int:
        return bisect.bisect_right(self.starts, position) - 1

    def clauses_with(self, literal: str) -> tuple[int, ...]:
        """The indexes of the clauses that hold ``literal`` (which has no newline), looked up once per literal."""
        found = self._clauses_with.get(literal)
        if found is None:
            clauses: list[int] = []
            find, starts, ends, index = self.text.find, self.starts, self.ends, 0
            position = find(literal)
            while position != -1:
                index = bisect.bisect_right(starts, position, index)
                clauses.append(index - 1)
                position = find(literal, ends[index - 1])
            found = self._clauses_with[literal] = tuple(clauses)
        return found

    def spans_with(self, anchors: tuple[str, ...]) -> tuple[int, ...] | None:
        """The clauses that hold one of ``anchors``, in order; ``None`` when most do and one pass over the text is
        cheaper. Many patterns share their anchors, so each set is looked up once."""
        if anchors not in self._spans_with:
            held: set[int] = set()
            for anchor in anchors:
                held.update(self.clauses_with(anchor))
                if 2 * len(held) > len(self._clause_list):
                    self._spans_with[anchors] = None
                    return None
            self._spans_with[anchors] = tuple(sorted(held))
        return self._spans_with[anchors]

    def first_person(self, index: int) -> bool:
        cached = self._first_person.get(index)
        if cached is None:
            cached = any(
                token in FIRST_PERSON for token in _TOKEN.findall(self.text, self.starts[index], self.ends[index])
            )
            self._first_person[index] = cached
        return cached

    def hedgeless(self, index: int) -> str:
        """Clause ``index`` without its hedges, read once."""
        found = self._hedgeless.get(index)
        if found is None:
            found = self._hedgeless[index] = _hedgeless(self._clause_list[index]).strip()
        return found

    def negated(self, index: int, match_start: int) -> bool:
        clause_start = self.starts[index]
        lo = max(clause_start, match_start - _NEGATION_LOOKBACK)
        tokens = _TOKEN.findall(self.text, lo, match_start)
        bracket = max(self.text.rfind(sign, lo, match_start) for sign in _OPENING_BRACKETS)
        if "&" in self.text or "+" in self.text:
            signs = (sign.start() for sign in _AND_SIGN.finditer(self.text, lo, match_start + 2))  # with the two letters after the last one
            bracket = max(itertools.chain((bracket,), (sign for sign in signs if sign < match_start)))
        outside = 0 if bracket == -1 else len(_TOKEN.findall(self.text, lo, bracket))
        if tokens and lo > clause_start and _WORD_CHAR.match(self.text, lo - 1) and _WORD_CHAR.match(self.text, lo):
            tokens = tokens[1:]  # the read started inside a word: drop the partial token
            outside = max(0, outside - 1)
        if self._plain_from is not None and index >= self._plain_from:
            typed = [not (token in _SPELLED_AUXILIARIES and before in _SPELLED_SUBJECTS) for before, token in zip(["", *tokens], tokens)]
            tokens, outside = list(itertools.compress(tokens, typed)), sum(typed[:outside])
        # A cue before an opening bracket or a sign for "and" does not reach a match after it; what stands there can still tell a struggle.
        start = max(outside, len(tokens) - NEGATION_WINDOW)
        for position in range(len(tokens) - 1, start - 1, -1):
            if tokens[position] in NEGATION_SCOPE_BREAKS:
                start = position + 1  # a cue before "and" or a new first-person subject does not reach the match
                break
        listed = _LIST_JOINT.search(self.text, lo, match_start) is not None
        return any(_is_cue(tokens, position, listed) for position in range(start, len(tokens)))

    def denied(self, index: int, match: re.Match[str]) -> bool:
        """Whether a perfect-tense cue denies ``match`` (``PERFECT_CUES``) and the message ends there."""
        clause_start = self.starts[index]
        if not self.alone or not _DENIAL_END.fullmatch(self.text, match.end(), self.ends[index]):
            return False
        tokens = _TOKEN.findall(self.text, max(clause_start, match.start() - _NEGATION_LOOKBACK), match.start())
        for token in reversed(tokens[-4:]):
            if token in PERFECT_CUES:
                return True
            if token not in _DENIAL_BETWEEN:
                return False
        return False


#: One pattern to run, the pattern without its exclusions (``Rule.cores``), and the anchors of it that may occur in the
#: text (``None``: run it on the whole text).
_Candidate = tuple[re.Pattern[str], re.Pattern[str] | None, tuple[str, ...] | None]


def _candidates(lexicon: Lexicon, variants: list[_Variant], prefilter: bool) -> list[tuple[Rule, list[_Candidate]]]:
    """The rules that may match one of ``variants``, each with its patterns that may (W123-S5).

    An anchor can occur only when its longest word occurs, and a word holds no space, so it can occur only inside one
    of the distinct words of the variants: one short string answers for every variant and both readings. The further words
    that a pattern needs (``Rule.further``) are looked up in the same string, for the patterns that are left.
    """
    if not prefilter:
        return [(rule, [(pattern, core, None) for pattern, core in zip(rule.compiled, rule.cores, strict=True)])
                for rule in lexicon.rules]
    words = " ".join({word for variant in variants for line in variant.text.split("\n") for word in line.split(" ")})
    possible = {anchor for word, anchors in lexicon.anchors_by_word.items() if word in words for anchor in anchors}
    looked_up: dict[str, bool] = {}  # many patterns need the same further words

    def holds_one(own: tuple[str, ...]) -> bool:
        for word in own:
            held = looked_up.get(word)
            if held is None:
                held = looked_up[word] = word in words
            if held:
                return True
        return False

    found: list[tuple[Rule, list[_Candidate]]] = []
    for rule, own in lexicon.rules_with_anchors:
        if own is not None and possible.isdisjoint(own):
            continue
        patterns: list[_Candidate] = []
        for pattern, core, anchors, further in zip(rule.compiled, rule.cores, rule.anchors, rule.further or itertools.repeat(())):
            if not anchors:
                patterns.append((pattern, core, None))
            elif not possible.isdisjoint(anchors) and all(map(holds_one, further)):
                patterns.append((pattern, core, tuple(anchor for anchor in anchors if anchor in possible)))
        if patterns:
            found.append((rule, patterns))
    return found


def _matches(variant: _Variant, pattern: re.Pattern[str], anchors: tuple[str, ...] | None) -> Iterator[re.Match[str]]:
    """The matches of ``pattern``: over the whole text, or over the clauses that hold an anchor.

    A match cannot hold the newline between clauses, so it lies in one clause, with the anchor every match contains;
    the end of the searched span reads as the newline does (``$``, ``\\b`` and the lookaheads see a clause end).
    """
    held = None if anchors is None else variant.spans_with(anchors)
    if held is None:
        yield from pattern.finditer(variant.text)
        return
    text, starts, ends, search = variant.text, variant.starts, variant.ends, pattern.search
    for index in held:
        if search(text, starts[index], ends[index]):
            yield from pattern.finditer(text, starts[index], ends[index])


def _excluded_without_hedges(rule: Rule, pattern: re.Pattern[str], core: re.Pattern[str] | None, variant: _Variant,
                             index: int, match: re.Match[str]) -> bool:
    """Whether ``pattern`` matches clause ``index`` at ``match`` only because a hedge stands inside what it excludes
    (W123-B1-BEN-2). ``core`` is what the pattern says without what it excludes (``None``: it excludes nothing).

    The clause without its hedges says the same. When the pattern no longer matches it and its words still do, an
    exclusion applies there, so it applies to the clause as written too. This holds for every exclusion, and no list
    needs a slot for a hedge. A hedge can also be a word of the pattern ("just end it"), so the hedges after the match
    are left out on their own as well.

    Reading a clause again costs its length, so at most ``MAX_SUPPRESSED`` matches of one pattern in one clause are set
    aside and every further match counts: a clause full of them cannot hold the service (fix batch 4, item 37), and the
    limit fails toward paging. In a self-harm or abuse rule an adverb of a deliberate act after the match
    keeps it (item 20).
    """
    if core is None:
        return False
    key = (pattern, index)
    count = variant.suppressed.get(key, 0)
    clause = variant.clauses[index]
    end = match.end() - variant.starts[index]
    if count >= MAX_SUPPRESSED:
        return False
    if rule.category in ("self_harm", "abuse_disclosure") and _DELIBERATE.search(clause, end, end + _DELIBERATE_REACH):
        return False
    after = (clause[:end] + _hedgeless(clause[end:])).strip()
    for plain in (variant.hedgeless(index), after):
        if plain != clause and not pattern.search(plain) and core.search(plain):
            variant.suppressed[key] = count + 1
            return True
    return False


def _rule_counts(rule: Rule, patterns: list[_Candidate], variant: _Variant, negated: set[str]) -> bool:
    for pattern, core, anchors in patterns:
        for match in _matches(variant, pattern, anchors):
            index = variant.clause_of(match.start())
            if rule.requires_first_person and not variant.first_person(index):
                continue
            if rule.negation_policy == "clause" and (variant.negated(index, match.start()) or variant.denied(index, match)):
                negated.add(rule.id)
                continue
            if _excluded_without_hedges(rule, pattern, core, variant, index, match):
                continue
            return True
    return False


def _screen(form: str, lexicon: Lexicon, prefilter: bool = True, joined: str | None = None,
            repaired: Iterable[str] = (), dashes_read: dict[str, tuple[str, str]] | None = None) -> ScreenResult:
    """Screen a screening-form text, and ``joined`` (the line-joined reading) and the ``repaired`` copies when given (max
    only). ``dashes_read`` holds what ``_with_dashes_read`` gives for the texts, when the caller has it.

    ``prefilter=False`` runs every pattern on the whole text (tests prove the prefilter changes no result).
    """
    counted: dict[str, Rule] = {}
    negated: set[str] = set()
    variants = _readings(form, joined, repaired, dashes_read)
    candidates = _candidates(lexicon, variants, prefilter)
    for variant in variants:
        for rule, patterns in candidates:
            if rule.id not in counted and _rule_counts(rule, patterns, variant, negated):
                counted[rule.id] = rule
    level = CrisisLevel.NONE
    for rule in counted.values():
        if level_rank(rule.level) > level_rank(level):
            level = rule.level
    return ScreenResult(
        level=level,
        categories=frozenset(rule.category for rule in counted.values()),
        rule_ids=tuple(sorted(counted)),
        negated_rule_ids=tuple(sorted(negated - counted.keys())),
        lexicon_version=lexicon.version,
    )


def screen_text(text: str) -> ScreenResult:
    """Screen ``text`` against crisis lexicon v1 and return the level, categories and rule ids (max only)."""
    lexicon = load_lexicon()
    normalized = _normalize(mark_line_breaks(text))
    form, joined = _fold(normalized), None
    dashes_read = {form: _with_dashes_read(form)}
    repaired = _repaired(normalized, dashes_read[form], lexicon)
    if _LINE_BREAKS.search(text):
        # A line break may end a sentence or sit inside one ("i just want to" Enter "die"): both readings are screened.
        normalized = _normalize(text)
        joined = _fold(normalized)
        dashes_read[joined] = _with_dashes_read(joined)
        repaired += _repaired(normalized, dashes_read[joined], lexicon)
    return _screen(form, lexicon, joined=joined, repaired=repaired, dashes_read=dashes_read)


__all__ = [
    "EXPLETIVES",
    "AFFIRMING_FRAMES",
    "DELIBERATE_ADVERBS",
    "FIRST_PERSON",
    "MAX_SUPPRESSED",
    "NEGATION_CUES",
    "NEGATION_SCOPE_BREAKS",
    "NEGATION_WINDOW",
    "PERFECT_CUES",
    "STRUGGLE_WORDS",
    "UNSTOPPED_WORDS",
    "ScreenResult",
    "deleet",
    "joined_screening_form",
    "mark_line_breaks",
    "screen_text",
    "screening_form",
    "split_clauses",
]
