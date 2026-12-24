"""Text normalization for crisis screening (IF-07).

Every detector screens the same normalized text, so a message cannot slip past one layer by
using a curly apostrophe, full-width letters, upper case, an invisible character, a control
character or a lone surrogate that another layer would have folded away.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Callable, Container

#: Unicode's Default_Ignorable_Code_Point set (DerivedCoreProperties.txt, Unicode 15): code points
#: that render as nothing. It covers the brief's five (U+200B zero width space, U+200C zero width
#: non-joiner, U+200D zero width joiner, U+2060 word joiner, U+FEFF byte-order mark) and the other
#: invisible characters that could split a crisis word (W122-CRI-1). Written as escapes so no
#: editor or tool can drop one unseen (W122-CRI-3).
_DEFAULT_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x00AD, 0x00AD),  # soft hyphen
    (0x034F, 0x034F),  # combining grapheme joiner
    (0x061C, 0x061C),  # Arabic letter mark
    (0x115F, 0x1160),  # Hangul choseong and jungseong fillers
    (0x17B4, 0x17B5),  # Khmer inherent vowels
    (0x180B, 0x180F),  # Mongolian free variation selectors and vowel separator
    (0x200B, 0x200F),  # zero width space, non-joiner and joiner; left-to-right and right-to-left marks
    (0x202A, 0x202E),  # bidi embeddings, pop and overrides
    (0x2060, 0x206F),  # word joiner, invisible operators, bidi isolates, deprecated format characters
    (0x3164, 0x3164),  # Hangul filler
    (0xFE00, 0xFE0F),  # variation selectors 1 to 16
    (0xFEFF, 0xFEFF),  # byte-order mark (zero width no-break space)
    (0xFFA0, 0xFFA0),  # halfwidth Hangul filler
    (0xFFF0, 0xFFF8),  # reserved
    (0x1BCA0, 0x1BCA3),  # shorthand format controls
    (0x1D173, 0x1D17A),  # musical symbol format controls
    (0xE0000, 0xE0FFF),  # language tag, tag characters, variation selectors 17 to 256, reserved
)

#: The other format characters (category Cf, Unicode 15), which are not default-ignorable: Arabic
#: and Syriac number and abbreviation marks, interlinear annotation controls, Kaithi number signs
#: and Egyptian hieroglyph format controls. A test checks that every Cf code point the running
#: Python knows is removed, so a Unicode upgrade that adds one fails loudly.
_OTHER_FORMAT_RANGES: tuple[tuple[int, int], ...] = (
    (0x0600, 0x0605),
    (0x06DD, 0x06DD),
    (0x070F, 0x070F),
    (0x0890, 0x0891),
    (0x08E2, 0x08E2),
    (0xFFF9, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
)

#: The C0 and C1 control characters (category Cc) that are not whitespace, and the surrogate block (category Cs).
#: None carries a letter, and a JSON escape delivers any of them over REST or WebSocket, so one between letters would
#: split a crisis word just as a format character would (W122-RR1-1). The whitespace controls (U+0009 to U+000D, the
#: information separators U+001C to U+001F and next line U+0085) are left to the whitespace step, which turns each run
#: into one space. Cc is closed by Unicode's stability policy. A surrogate in a Python str is always a lone one: an
#: astral character is a single code point, so removing the block never touches real text.
_CONTROL_RANGES: tuple[tuple[int, int], ...] = (
    (0x0000, 0x0008),  # C0 controls before tab
    (0x000E, 0x001B),  # C0 controls between carriage return and the information separators
    (0x007F, 0x0084),  # delete and the C1 controls before next line
    (0x0086, 0x009F),  # the C1 controls after next line
    (0xD800, 0xDFFF),  # surrogates
)

_INVISIBLE = re.compile(
    "["
    + "".join(
        f"\\U{low:08x}-\\U{high:08x}"
        for low, high in _DEFAULT_IGNORABLE_RANGES + _OTHER_FORMAT_RANGES + _CONTROL_RANGES
    )
    + "]"
)

#: Typographic apostrophes and quotes folded to their ASCII forms.
_QUOTES = str.maketrans(
    {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u02bc": "'",  # modifier letter apostrophe
        "\uff07": "'",  # full-width apostrophe
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
    }
)

#: Characters that NFKC spells out as many letters of another script, read as one symbol: the two honorific ligatures (18
#: and 8 letters) and the squared Japanese words for units (up to 6). 10,000 of them would otherwise be screened as up to
#: 180,000 characters (fix batch 4, fix round 2). A test reads the longest one left from the running Python.
_LONG_LIGATURES = dict.fromkeys([0xFDFA, 0xFDFB, *range(0x3300, 0x3358)], "\u25cf")

_WHITESPACE = re.compile(r"\s+")

#: The longest run of combining marks that is kept (Unicode's own stream-safe limit). Normalization sorts a run of marks
#: in quadratic time, so one long run of alternating marks could hold a service (fix batch 4, item 38). The screen
#: removes every mark afterwards, so a shorter run hides nothing.
MAX_MARK_RUN: int = 30
_LONG_NON_ASCII = re.compile(r"[^\x00-\x7f]{%d,}" % (MAX_MARK_RUN + 1))

#: Passes are repeated until the text stops changing, at most this many times.
_MAX_PASSES = 4


@functools.lru_cache(maxsize=4096)
def _marks(character: str) -> tuple[bool, int]:
    """(whether ``character`` is nothing but combining marks once decomposed, how many marks it ends with).

    The class of the character itself does not tell: U+0F73, U+FF9E and a few others have class 0 and decompose into
    marks, and an accented letter has class 0 and ends with one.
    """
    decomposed = unicodedata.normalize("NFKD", character)
    count = 0
    while count < len(decomposed) and unicodedata.combining(decomposed[-1 - count]):
        count += 1
    return count == len(decomposed), count


def _cut_mark_runs(match: re.Match[str]) -> str:
    kept: list[str] = []
    run = 0
    for character in match.group():
        only_marks, count = _marks(character)
        run = run + count if only_marks else count
        if not only_marks or run <= MAX_MARK_RUN:
            kept.append(character)
    return "".join(kept)


def _one_pass(text: str) -> str:
    text = _LONG_NON_ASCII.sub(_cut_mark_runs, _INVISIBLE.sub("", text))
    text = unicodedata.normalize("NFKC", text.translate(_LONG_LIGATURES))
    text = text.casefold()
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTES)
    return _WHITESPACE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Return the screening form of ``text``.

    One pass removes invisible characters (every format character, Unicode category Cf, and every
    default-ignorable code point: the brief's five zero-width characters, the soft hyphen, bidi
    controls, invisible operators, variation selectors, Hangul fillers, tag characters and the
    combining grapheme joiner), every control character that is not whitespace (category Cc) and
    every lone surrogate (category Cs), and cuts a run of more than ``MAX_MARK_RUN`` combining marks to
    that length. It then reads the longest ligatures as one symbol, applies NFKC, case-folds, applies
    NFKC again, folds typographic apostrophes and quotes to ASCII, collapses whitespace runs (the
    whitespace controls included) to one space and strips the ends.
    Passes repeat until the output stops changing (at most four).
    """
    current = text
    for _ in range(_MAX_PASSES):
        following = _one_pass(current)
        if following == current:
            break
        current = following
    return current


# --- The repaired copy (fix batch 4, items 10 and 36) ------------------------------------------------------------------
# One more reading of a message, screened next to the message as written: the highest result counts, so a repair can add
# a disclosure and never remove one. Every list below is closed: nothing is rewritten that is not in it or that does not
# become a word of it. A real word stays as it is (wont, wan, of, live): it is no key of the spellings, and the few that
# would read as a stretched or a glued act word are listed (``REAL_WORDS``).

#: The act, self and wish words that a stretched, masked, spaced-out or glued word is read as.
REPAIR_WORDS: frozenset[str] = frozenset("""
    die dying dead death kill killing killed kms myself suicide suicidal unalive cut cutting hurt hurting burn harm alive
    life live living exist existing overdose overdosed overdosing od hang hanging jump jumping end ending ended disappear
    hopeless worthless burden pills gun noose rope knife rape raped molested abused beat hit hits choke strangle shoot stab
    slit wrist wrists bleed anymore goodbye forever tonight
""".split())
#: Small words that can be glued to them ("wanttodie", "endmylife").
_GLUE_WORDS = frozenset("""
    i im to my be it all me not no go going gonna want wanna cant dont wont just so the this and off up on more here
    should will need have feel like better really
""".split())
#: Chat shorthand and common one-slip typing of small words and of the words above. Every key is no English word.
REPAIR_SPELLINGS: dict[str, str] = {
    typed: meant for meant, spellings in {
        "want": "wnt wnat watn wantt wannt", "want to": "wantto wantta wanto wan2 want2", "wanna": "wana wnna wannna wanan wann",
        "gonna": "gunna gona gonn gnna", "going": "goin giong goign", "i'm going to": "imma", "don't": "dnt donr donot",
        "can't": "cnt carnt cantt", "cannot": "cannnot canot", "doesn't": "dsnt", "didn't": "ddnt", "was": "ws wuz wass",
        "have": "hav hve ahve", "to": "ot tto", "just": "jst jus jsut", "took": "tuk", "you": "u yu", "your": "ur", "are": "r",
        "never": "neva nvr nevr", "from": "frm", "with": "wiht", "the": "teh hte", "because": "becuz becuse becasue",
        "anymore": "anymor anymoe anymroe animore enymore", "really": "rly rlly realy", "every": "evry", "everyone": "evry1 every1 evryone",
        "someone": "some1 sum1", "nobody": "nbdy nobdy",
        "myself": "myslef mysef mself myelf myselff mysel myslf mysself myseld myseff meself miself mysefl mysellf",
        "kill": "kll klil kiil kilk ki11 killl", "killing": "kiling killin killng", "die": "dei diee diw di3 d1e",
        "dying": "dieing dyin", "dead": "deadd ded deda", "suicide": "sucide suicde suiside suicid suicied sucicide",
        "suicidal": "suicdal sucidal suicidle suicidial suicial suciidal suicideal", "unalive": "unallive unaliv",
        "alive": "alvie aliv alve aliive", "life": "lfie lyf lyfe", "living": "livin livng", "exist": "exsist exhist exsit",
        "disappear": "dissapear disapear dissappear disapper dissaper disappeer", "cutting": "cuting cuttin cutitng cuttng",
        "hurting": "hurtin hurtng", "hurt": "hrut", "hitting": "hittin", "would": "wud", "could": "cud",
        "harming": "harmming harmin", "ending": "endin", "hanging": "hangin",
        "overdose": "overdoze ovrdose overdos", "overdosed": "overdosd overdozed", "hopeless": "hopless hopeles",
        "worthless": "worthles wortless", "burden": "burdon burdan", "wrists": "wirsts wrsts", "wrist": "wirst",
        "tonight": "2nite 2night tonigt", "tomorrow": "2moro 2morrow", "forever": "4ever 4eva foreva", "reason": "reson",
        "hate": "h8", "feeling": "feelin", "nothing": "nothin", "being": "bein",
    }.items() for typed in spellings.split()
}
#: Real words and names that would otherwise be taken for a stretched or a glued act word ("begun", "Diego").
#: Found by running the repair over two English word lists (about 400,000 words); fix batch 4, fix round 1. Not here: a rare
#: surname that is also a slip in a disclosure ("cutt", "hitt"), and a word that is the two words it is made of ("jumpoff").
#: The ones that are both a word and a common slip are read in ``_READ_IN_CONTEXT``: the words next to them decide.
REAL_WORDS: frozenset[str] = frozenset("""
    rapped odd ood hiit
    begun diego offend offended offending offends upbeat offbeat upend upended upending upends cutoff hangup
    offshoot deadbeat lifelike deathlike burdensome forevermore belive beliving
    harmon harmoni beaton killion merope wriston burnand beihang
""".split())
#: "rapped" is a word, and a common slip in a disclosure of rape. After "was", "got" or "been" (up to two words between) it
#: is the slip, whoever did it, except on the knuckles and in "rapped up in the story". Before "me" it is the slip, except a
#: song, a knock or a lullaby, what the user did ("i rapped me"), and a teacher's bare rap when it is the whole message.
#: Who did it is no exception: a group or an artist is also somebody who attacks, and a song "rapped by the band" pages in
#: neither spelling (fix batch 4, fix round 3).
_BETWEEN = r"(?: (?!(?:about|for|with|to|at|like|by|and|on|over|before|after|during|while|when)\b)[a-z']+){0,2}"
#: Every idiom ENDS (rule 11.3): the clause stops after the listed words, or it goes on with one listed ordinary statement.
#: A place named with a listed word ("the ... room", "his ... van") and a statement that starts with a song are no idiom.
_FILLER = (r"(?: (?:just|also|even|ever|still|always|already|once|maybe|perhaps|kinda|sorta|kind of|sort of|lowkey|legit|fucking|freaking|damn|literally"
           r"|totally|simply|truly|really|repeatedly|clearly|secretly|apparently|definitely|seriously|genuinely|completely|absolutely|currently|recently"
           r"|possibly|probably|obviously|actually|basically|honestly|slowly|softly|quietly|loudly|actively|fully|peacefully|suddenly|usually|finally"
           r"|mostly|nearly|hardly|barely|only|eventually|constantly|quickly|briefly|proudly|happily|casually|randomly)){0,2}")
_IDIOM_END = (r"(?: (?:today|tonight|yesterday|last night|this (?:morning|week|weekend|month|year)|now|right now|again|lately|recently|too|as usual"
              r"|these days|at the moment|all (?:day|night|morning|week|weekend)|online|lol|haha|on the (?:bus|phone|way home)|at the (?:party|show|concert)"
              r"|once|twice)){0,2}" + _FILLER + r"(?:(?= ?(?:\Z|[^a-z0-9' ]))"
              r"|(?= (?:and|but|so|because|that) (?:(?:i|it|we|he|she) (?:(?:just|totally|completely|really|almost) )?(?:loved|liked|enjoyed|hated|laughed|smiled"
              r"|clapped|cried laughing|lost track(?: of time)?|(?:was|is|were) (?:(?:so|really|very|pretty) )?(?:good|great|cute|sweet|fun|funny|hilarious"
              r"|awesome|amazing|bad|awful|terrible|late|tired|busy|distracted|embarrassing))"
              r"|(?:(?:i|we|he|she) )?(?:forgot|missed|skipped)(?: (?:to (?:eat|call|text|reply|sleep)|(?:the|my) (?:bus|train|call|meeting|class|appointment)|lunch|dinner))?)"
              r"(?: (?:it|him|her|them|the time|so much|a lot|too))?(?= ?(?:\Z|[^a-z0-9' ]))))")
_KNUCKLES = (r"(?:" + _FILLER + r" (?:on|over|across)" + _FILLER + r"(?: (?:the|my|his|her|both|all|our)){0,2}" + _FILLER + r" (?:knuckles?|fingers?|hands?|wrists?|shins?|shoulders?|skull|head)"
             r"(?: (?:with|by) (?:(?:a|the|my|his|her) )?(?:ruler|pencil|stick|cane|pen|book|nun|teacher|coach|professor|grandma|grandmother))?"
             r"(?: for (?:talking|being late|chewing gum|cheating|laughing|sleeping|daydreaming)(?: in class)?)?" + _IDIOM_END + ")")
_WRAPPED = (r"(?: up (?:in|with) (?:(?:the|my|a|an|his|her|their|our|this|that|all|own|good|new|whole|warm|big|long|deep|silly|stupid|heated|online) ){0,3}"
            r"(?:story|stories|books?|novel|shows?|series|games?|football|plot|movie|work|homework|studies|finals|exams?|project|drama|moment|thoughts|feelings"
            r"|emotions|head|excitement|hype|blankets?|towels?|coat|jacket|scarf|sweater|hoodie|things|stuff|everything|details?|phone|laptop|conversation"
            r"|argument|debate|discussion|job|music|kids|chores|errands|planning|(?:wedding|party|holiday|trip) planning"
            r"|planning (?:the|my|our|a) (?:party|wedding|trip|holiday|move|event))"
            r"| up with (?:school|college|projects)| up in (?:my|our|these) projects| up warm| up in (?:it|this|that|him|her|them))" + _IDIOM_END)
_SUNG = (r"(?:" + _FILLER +
         r"(?: (?:an?|the|his|her|their|some|another|this|that|my|our|one|two|three)"
         r"(?: (?!(?:after|before|during|while|when|at|in|on|and|to|night|day|time|week|year|month)\b)[\w'\-]+){0,2}"
         r" (?:verses?|songs?|raps?|bars|lyrics|poems?|tune|track|hook|freestyles?|chorus|rhymes?|menu|alphabet)"
         r"| (?:an?|his|her|their|the|some|two|three)(?: (?:new|whole|sick|dope|funny|cool|cute|little|long|short|great|few|first|last|favou?rite)){0,2}"
         r" (?:story|stories|lines?|beats?))"
         + _FILLER + r"(?: (?:from|about|of|for|by|on)" + _FILLER + r" (?:(?:it|this|that|love|me|us|school|friendship|food|life|stage|tiktok|youtube)"
         r"|(?:the|a|an|his|her|their|my|our)" + _FILLER + r"(?: (?:new|old|favou?rite))?" + _FILLER + r" (?:cat|dog|song|single|play|movie|show|album|mixtape|ep|bus|summer|city|hometown"
         r"|birthday|party|mom|mum|dad|kids?|family|job|girlfriend|boyfriend|wife|husband|game|team)))?"
         r"| happy birthday(?: to me)?| to sleep)" + _IDIOM_END)
_RAPPED = re.compile(
    r"\b(?:(?:was|were|got|gotten|get|gets|getting|been|being|be|am|i'm|im)(?: [a-z']+){0,2}) "
    r"rapped(?!\w)(?P<idiom>" + _KNUCKLES + "|" + _WRAPPED + ")?"
    r"|(?<!\bi )(?<!\w)(?P<active>rapped)" + _BETWEEN + r" me\b(?!" + _KNUCKLES + "|" + _SUNG + r")(?P<bare> ?\.?\Z)?")
_TEACHER = re.compile(r"\A(?:my|the|a|our) teacher \Z")


def _read_rapped(match: re.Match[str]) -> str:
    whole = match.group()
    if match["active"]:
        word = match["bare"] is not None and _TEACHER.match(match.string[:min(match.start(), 40)]) is not None
    else:
        word = match["idiom"] is not None
    return whole if word else whole.replace("rapped", "raped", 1)


#: "dei" typed for "die" is one slip. Before or after one of these words it is the acronym, or the word of a Latin phrase;
#: after a wish or an intent it is always the slip.
_DEI = re.compile(
    r"(?P<wish>\b(?:(?:want|wants|wanted|wish|like|love|ready|need|have|decided|trying|tryna|try|planning|plan|about|how|hope|scared"
    r"|afraid|tempted) (?:to|2)|wanna|gonna|i'll|i will|let me|should|could|might|rather) (?:just |kind of |sort of )?)dei(?![^\s.,!?;:/\-])"
    r"|\b(?:opus|agnus|my|our|their|his|her|the|about|of|on|cut|cuts|cutting|anti) dei\b"
    r"|\bdei (?:training|meetings?|polic(?:y|ies)|initiatives?|programs?|work|workshops?|office"
    r"|committee|team|consultants?|class|course|events?|panels?|sessions?|statements?|hiring|goals?|stuff"
    r"|department|council|lead|manager|jobs?|conference|efforts|talks?|budget|report|survey)\b"
    r"|(?<![^\s.,!?;:/\-])(?P<slip>dei)(?![^\s.,!?;:/\-])")
#: "gunn" is the surname only after a given name or a title, or in the name of a thing.
_GUNN = re.compile(r"(?P<name>\b(?:tim|james|sean|ben|peter|thom|tommy|anna|janet|john|david|michael|chris|nathan|robert|bill|kate|mary"
                   r"|sarah|moses|mr|mrs|ms|miss|dr|coach|professor)\.? )?\bgunn\b(?! (?:high|diode|family)\b)")
_READ_OD = r"(?= ?(?:$|[.,!?;:)])| (?:on|tonight|today|tomorrow|now|right now|again|and|or|so|because|if|when|before|this|with|myself|rn)\b)"
_ODD = re.compile(r"(?P<before>\b(?:(?:going|want|wants|wanted|have|need|about|ready|trying|try|used|tempted|planning|plan|decided"
                  r"|scared|afraid) (?:to|2)|gonna|wanna|might|i'll|i will|could) (?:just )?|\bi (?:just |almost |nearly )?)(?:odd|ood)"
                  + _READ_OD)
_HIIT = re.compile(r"(?<!\bi )\bhiit(?= me\b)|\bhiit(?= my ?self\b)|(?<=\b(?:was|got) )hiit(?= by\b)|(?<=\b(?:been|gets) )hiit(?= by\b)")
#: Words that are read one occurrence at a time, by the words next to them: (the word, the pattern, what it becomes).
#: Every pattern looks at a few words on either side, never at the whole message: a search of the message for each
#: occurrence made a repeated word cost the square of the length (fix batch 4, fix round 2).
_READ_IN_CONTEXT: tuple[tuple[str, re.Pattern[str], Callable[[re.Match[str]], str]], ...] = (
    ("dei", _DEI, lambda match: f"{match['wish'] or ''}die" if match["wish"] or match["slip"] else match.group()),
    ("rapped", _RAPPED, _read_rapped),
    ("gunn", _GUNN, lambda match: match.group() if match["name"] else "gun"),
    ("odd", _ODD, lambda match: f"{match['before']}od"), ("ood", _ODD, lambda match: f"{match['before']}od"),
    ("hiit", _HIIT, lambda match: "hit"),
    ("wriston", re.compile(r"(?<=\bmy )wriston\b"), lambda match: "wrist on"),
    ("me self", re.compile(r"\bme self\b(?!-)"), lambda match: "myself"),
)
_CONTEXT_WORDS = frozenset(word for word, _, _ in _READ_IN_CONTEXT)
#: A "2" between two words is read as "to" and a "b" as "be" after or before a word that calls for it.
_TO = re.compile(r"(?<=[a-z] )2(?= (?:die|kill|end|be|b|live|hurt|cut|hang|disappear|jump|overdose|not|stop|exist|wake|leave|shoot"
                 r"|take)\b)|(\b(?:want|wanted|wanna|going|need|have|ready|about|trying|try|plan|planning|decided|how|way|ways"
                 r"|reason|used|able|got|like|love|wish|tempted|scared|urge|hope) )(?:2|too)(?= [a-z])")
_BE = re.compile(r"(?<= )b(?= (?:dead|alive|gone|here|around|suicidal|better|hopeless|worthless|missed|born|killed|hurt|free)\b)"
                 r"|(\b(?:to|wanna|gonna|not|will|won't|would|should|could|can|might|may|i'll|i'd|id|just) )b(?= [a-z])")
#: A contraction typed with a space or a semicolon for its apostrophe.
_LOOSE_APOSTROPHE = re.compile(r"\b(?:(don|doesn|didn|can|won|isn|wasn|wouldn|couldn|shouldn|haven) ?[ ;]t"
                               r"|(i)[ ;] ?(m|ve|ll))\b")
#: Put by the caller where a symbol such as an emoji stood between two letters.
SYMBOL_MARK = "\x01"
#: One character of an act word typed as a sign. A dot, a hyphen or an underscore also joins words, so those need a long
#: word.
_MASKS: dict[str, str] = {
    word[:at] + SYMBOL_MARK + word[at + 1:]: word
    for word in sorted(REPAIR_WORDS, reverse=True) if len(word) > 2 for at in range(1, len(word) - (len(word) < 5))
}
_MASKED = re.compile(r"(?<![\w'*])([a-z]+)([*#%+=.!\-_~|@$\x01])([a-z]*)(?![\w'*])")
#: The apostrophe after these people is no closing quote but says that a thing is theirs ("my parents' house"); an open
#: quote right before the word makes it one.
_OWNERS = ("kids", "parents", "grandparents", "son", "sons", "daughter", "daughters", "boys", "girls", "twins", "brother",
           "brothers", "sister", "sisters", "babies")
#: Every alternative starts at a sign, so that the search skips the letters: it was a fifth of the cost of a message with
#: line breaks when it looked behind itself at every character.
_QUOTING = re.compile(r"[\"_()\[\]{}~<>|*#\x01'](?:(?<!')[\"_()\[\]{}~<>|*#\x01]*|(?<!\w')|"
                      + "".join(f"(?<! {word}'(?= [a-z]))" for word in _OWNERS) + r"(?!\w))")
_SPACED_OUT = re.compile(r"(?<![\w'])[a-z](?:[ .\-][a-z]){2,40}(?![\w'])")
_INNER_DOT = re.compile(r"(?<=[a-z])\.(?=[a-z])")
#: The words a glued word is cut into. "od" ends or starts too many real words ("good", "food"), so it is a part only
#: after one that says an intent ("iwanttood", "gonnaod").
_PARTS = (REPAIR_WORDS | _GLUE_WORDS) - {"od"}
_BEFORE_OD = ("to", "gonna", "wanna")
_JOINED = re.compile(r"(?:" + "|".join(sorted(_PARTS, key=len, reverse=True))
                     + "|(?:" + "|".join(f"(?<={word})" for word in _BEFORE_OD) + r")od){2,8}")
_WORDS = re.compile(r"(?<![^\s.,!?;:/\-])[a-z0-9@$]+(?:'[a-z]+)*(?![^\s.,!?;:/\-])")
_SPELLED_WORD = re.compile("|".join(sorted((word for word in REPAIR_WORDS if len(word) > 2), key=len, reverse=True)))
_RUN = re.compile(r"([a-z])\1+")
_LEETED = str.maketrans("013457@$", "oieastas")
#: Signs that may stand in or round a word. A message with none of them, no short single letters and no word to look up is
#: left as it is, which is the common case. A semicolon counts only where an apostrophe belongs: the screen puts one at
#: every line break, and reading a message of many lines twice cost more than screening it.
_SIGNS = re.compile(
    r"[\"_()\[\]{}~<>|*#%+=\x01;.!'\-]"  # one class first: the engine can skip to it
    r"(?:(?<=[\"_()\[\]{}~<>|*#%+=\x01])|(?<=;)(?= ?(?:t|m|ve|ll)\b)|(?<=[a-z][.!\-])(?=[a-z])|(?<=')(?:(?<!\w')|(?!\w)))")
_LONE_LETTERS = frozenset("bcdefghjklmnopqrstuvwxyz") | {"ve", "ll"}
#: The longest word that is read letter by letter; a longer one is no typing slip.
_LONGEST = 30


def _split_glued(word: str) -> str | None:
    """``word`` as words of the closed lists, or ``None``. One of them must be an act, self or wish word, and none of
    them is an "i" at the end ("killi")."""
    if word in REAL_WORDS or not _JOINED.fullmatch(word):
        return None
    reachable: list[str | None] = [""] + [None] * len(word)
    for end in range(1, len(word) + 1):
        for start in range(max(0, end - 10), end):  # the longest first word wins
            before = reachable[start]
            part = word[start:end]
            if before is None or not (part in _PARTS or part == "od" and before.endswith(_BEFORE_OD)):
                continue
            if end < len(word) or part != "i":
                reachable[end] = f"{before} {part}".strip()
                break
    found = reachable[-1]
    return found if found and " " in found and not REPAIR_WORDS.isdisjoint(found.split(" ")) else None


def _squeezed(word: str, known: Container[str]) -> str | None:
    """``word`` with its stretched letters taken back to a known word: any act word, or for a run of three or more
    any word of ``known``."""
    runs = _RUN.findall(word)
    if not runs or len(runs) > 4:
        return None
    long = any(len(match.group()) > 2 for match in _RUN.finditer(word))
    options = [""]
    position = 0
    for match in _RUN.finditer(word):
        plain = word[position:match.start()]
        options = [option + plain + letters for option in options for letters in (match[1], match[1] * 2)]
        position = match.end()
    options = [option + word[position:] for option in options]
    for option in options:
        if option in REPAIR_WORDS or option in _GLUE_WORDS and long or option in REPAIR_SPELLINGS and long:
            return REPAIR_SPELLINGS.get(option, option)
    if long:
        return next((option for option in options if option in known), None) or next(
            (split for option in options if (split := _split_glued(option))), None)
    return None


def _repaired_word(word: str, known: Container[str]) -> str:
    spelled = REPAIR_SPELLINGS.get(word)
    if spelled is not None:
        return spelled
    if len(word) < 3 or len(word) > _LONGEST or word in known or word in REAL_WORDS:
        return word
    if not word.isalpha():
        plain = word.translate(_LEETED)
        return _repaired_word(plain, known) if plain.isalpha() and not word.isdigit() else word
    return _squeezed(word, known) or _split_glued(word) or word


def _unmasked(match: re.Match[str]) -> str:
    word = _MASKS.get(match[1] + SYMBOL_MARK + match[3])
    if match[2] == SYMBOL_MARK and match[1] + match[3] in REPAIR_WORDS:
        return match[1] + match[3]  # an emoji inside the word
    return word if word and (match[2] not in ".-_" or len(word) > 4) else match.group()


def _rejoined(match: re.Match[str]) -> str:
    letters = re.sub(r"[ .\-]", "", match.group())
    glued = letters if letters in REPAIR_WORDS else _split_glued(letters)
    if glued is None and (word := _SPELLED_WORD.search(letters)):  # single letters beside it ("d i e x")
        glued = " ".join([*letters[:word.start()], word.group(), *letters[word.end():]])
    return glued or match.group()


def repaired_form(form: str, known: Container[str]) -> str:
    """The repaired copy of a screening form (``form`` itself when there is nothing to repair).

    ``known`` holds the words that are left alone and that a stretched word may become (the words of the lexicon). In
    order: a masked act word is read as the word; quotes, brackets, underscores, asterisks and tildes become spaces; a
    word spelled out letter by letter is joined; then each word is looked up, squeezed or split (``_repaired_word``),
    and a word that is also a slip is read by the words next to it (``_READ_IN_CONTEXT``).
    """
    text = form
    tokens = set(form.split(" "))
    if not _LONE_LETTERS.isdisjoint(tokens) or _SIGNS.search(text):
        text = _MASKED.sub(_unmasked, text)
        text = _LOOSE_APOSTROPHE.sub(lambda match: f"{match[1] or match[2]}'{match[3] or 't'}", text)
        text = _QUOTING.sub(" ", text)
        text = _INNER_DOT.sub(" ", _SPACED_OUT.sub(_rejoined, text))
        tokens = set(text.split(" "))
    changed = {}
    for token in tokens:
        if token in known and token not in REPAIR_SPELLINGS:
            continue
        for word in (token,) if token.isalnum() else _WORDS.findall(token):
            if word in _CONTEXT_WORDS:
                continue  # read below
            repaired = _repaired_word(word, known)
            if repaired != word:
                changed[word] = repaired
    if changed:
        text = _WORDS.sub(lambda match: changed.get(match.group(), match.group()), text)
    for word, pattern, reading in _READ_IN_CONTEXT:
        if word in text:
            text = pattern.sub(reading, text)
    if "2" in tokens or "too" in tokens or changed:
        text = _TO.sub(lambda match: f"{match[1] or ''}to", text)
    if "b" in tokens:
        text = _BE.sub(lambda match: f"{match[1] or ''}be", text)
    return " ".join(text.split()) if text != form else form


__all__ = ["MAX_MARK_RUN", "REAL_WORDS", "REPAIR_SPELLINGS", "REPAIR_WORDS", "SYMBOL_MARK", "normalize_text", "repaired_form"]
