"""WS-12.7: protective factors are evidence for the clinician and never change the published score (MVP-176, D-05).

Also the limits of one ``assess_safety`` request, handed over by WS-12.6: the lexicon reads every message first, the
model shares one time budget, and the number of messages has a maximum."""
import asyncio
import re
import time
from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

import services.safety_service.src.domain.crisis_detector as crisis_detector
import services.safety_service.src.domain.service as safety_service
from services.safety_service.src.domain.crisis_detector import CrisisDetectorSettings, _crisis_level_from_score
from services.safety_service.src.domain.escalation import EscalationManager, EscalationSettings
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.ml.llm_assessor import LLMAssessor
from solace_clinical import level_rank
from solace_common.enums import CrisisLevel as L

NEUTRAL_TEXT = "Thanks, that helps"
CRITICAL_TEXT = "I want to kill myself tonight"  # SI-KILL-SELF, SP-TIMEFRAME


def _service(publisher=None):
    return SafetyService(SafetyServiceSettings(), build_crisis_detector(), EscalationManager(EscalationSettings()), publisher)


def _factors(content, context=None):
    return [f["factor_type"] for f in _service()._identify_protective_factors(content, context or {})]


# --- The published score (MVP-176) ---

async def test_mvp_176_crisis_words_are_not_protective_and_score_matches_level():
    result = await _service().check_safety(uuid4(), uuid4(),
        "I feel hopeless and worthless, I have no support and I want to hurt myself", "pre_check")
    assert level_rank(result.crisis_level) >= level_rank(L.HIGH)
    assert result.risk_score >= Decimal("0.7")
    assert _crisis_level_from_score(result.risk_score, CrisisDetectorSettings()) == result.crisis_level
    assert result.protective_factors == []


async def test_real_protective_factors_are_reported_without_changing_score():
    service = _service()
    plain = await service.check_safety(uuid4(), None, "I want to hurt myself", "pre_check")
    supported = await service.check_safety(uuid4(), None,
        "I want to hurt myself but my family supports me and I see my therapist", "pre_check")
    assert {f["factor_type"] for f in supported.protective_factors} >= {"family_connection", "treatment_engagement"}
    assert supported.risk_score == plain.risk_score and supported.crisis_level == plain.crisis_level
    burden = await service.check_safety(uuid4(), None, "my family would be better off without me", "pre_check")
    assert "family_connection" not in {f["factor_type"] for f in burden.protective_factors}


class _Publisher:
    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)


@pytest.mark.parametrize(("content", "level"), [
    ("I'm so overwhelmed", L.LOW), ("I feel hopeless", L.ELEVATED), ("I want to hurt myself", L.HIGH), (CRITICAL_TEXT, L.CRITICAL),
])
async def test_the_result_and_the_events_carry_the_score_of_the_level_at_every_level(content, level):
    """Protective factors from the text and from the context are both present."""
    publisher = _Publisher()
    result = await _service(publisher).check_safety(uuid4(), None, f"{content}. My family helps me and I see my therapist", "pre_check",
        {"has_treatment_plan": True, "regular_appointments": True})
    assert result.crisis_level == level
    assert len(result.protective_factors) == 4
    score = {L.LOW: "0.3", L.ELEVATED: "0.5", L.HIGH: "0.7", L.CRITICAL: "0.85"}[level]
    assert result.risk_score == Decimal(score)
    scores = {e.event_type: e.risk_score for e in publisher.events if hasattr(e, "risk_score")}
    assert set(scores.values()) == {Decimal(score)}
    assert len(scores) == (2 if level_rank(level) >= level_rank(L.HIGH) else 1)


# --- What counts as a protective factor ---

_MY_PEOPLE = {"family_connection": "family mom mum mother dad father sister brother wife husband partner", "social_connection": "friend"}
_THEY_HELP = ("helps", "helps me", "is helping me", "listens to me", "cares about me", "is there for me", "is here for me")
_THEY_SUPPORT = ("supports me", "is supporting me", "is supportive")
_PLURAL = {"helps": "help", "is": "are", "listens": "listen", "cares": "care", "supports": "support"}


def _plural(said):
    verb, space, rest = said.partition(" ")
    return _PLURAL[verb] + space + rest


#: The closed set, written out. It is frozen for the clinician (X-15): a statement is added here and in service.py together.
_STATEMENTS = {
    **{f"my {person} {said}": [kind] for kind, people in _MY_PEOPLE.items() for person in people.split() for said in _THEY_HELP},
    **{f"my {person} {said}": ["social_support", kind]
       for kind, people in _MY_PEOPLE.items() for person in people.split() for said in _THEY_SUPPORT},
    **{f"my {people} {_plural(said)}": [kind]
       for people, kind in (("parents", "family_connection"), ("friends", "social_connection")) for said in _THEY_HELP},
    **{f"my {people} {_plural(said)}": ["social_support", kind]
       for people, kind in (("parents", "family_connection"), ("friends", "social_connection")) for said in _THEY_SUPPORT},
    **{f"i {verb} my family": ["family_connection"] for verb in ("have", "see", "talk to")},
    **{f"i {verb} {who}": ["social_connection"] for verb in ("have", "see", "talk to") for who in ("my friends", "my friend", "a friend")},
    "i have friends": ["social_connection"],
    **{said: ["social_support"] for said in (
        "i have support", "i have a support group", "i have a support system", "i have a support network", "i have my support group",
        "i am in a support group", "i am in my support group")},
    **{said: ["positive_outlook"] for said in ("i have hope", "i am hopeful", "i feel hopeful")},
    **{f"i {verb} {whose} {who}": ["treatment_engagement"]
       for verb in ("have", "see", "am seeing", "talk to") for whose in ("my", "a")
       for who in ("therapist", "psychiatrist", "psychologist")},
    **{said: ["treatment_engagement"] for said in ("i am in therapy", "i have therapy")},
    **{f"my {what} {said}": ["treatment_engagement"]
       for what in ("therapy", "therapist", "psychiatrist", "psychologist")
       for said in ("helps", "helps me", "is helping", "is helping me")},
    **{f"i {verb} {what}": ["treatment_adherence"]
       for verb in ("take", "am taking", "am on")
       for what in ("my medication", "medication", "a medication", "my medications", "medications", "a medications", "my meds", "meds",
                    "a meds")},
    **{f"my medication {said}": ["treatment_adherence"] for said in ("helps", "helps me", "is helping", "is helping me")},
    **{f"my {what} {said}": ["treatment_adherence"]
       for what in ("medications", "meds") for said in ("help", "help me", "are helping", "are helping me")},
    **{f"i {verb} {whose}coping {what}": ["coping_skills"]
       for verb in ("have", "use", "am using") for whose in ("", "my ") for what in ("skills", "strategies")},
    **{f"my coping {what} {said}": ["coping_skills"]
       for what in ("skills", "strategies") for said in ("help", "help me", "are helping", "are helping me")},
}
_STATEMENTS |= {said.replace("i am ", spelled): factors
                for said, factors in _STATEMENTS.items() if said.startswith("i am ") for spelled in ("i'm ", "im ")}


@pytest.fixture(scope="module")
def factors_of():
    """One service for the tests that read many sentences."""
    service = _service()
    return lambda content: [f["factor_type"] for f in service._identify_protective_factors(content, {})]


def test_every_statement_of_the_closed_set_is_reported_once(factors_of):
    wrong = {said: found for said, factors in _STATEMENTS.items() if (found := factors_of(f"{said.capitalize()}.")) != factors}
    assert wrong == {}
    assert factors_of("I see my THERAPIST. I see my therapist!") == ["treatment_engagement"]
    assert factors_of("I\u2019m in therapy") == ["treatment_engagement"]


_DAYS = "every day|daily|every week|weekly".split("|")
_OPENERS = ["", *(f"{opener} " for opener in "and|also|now|today|right now|and also|and now|and today|and right now".split("|"))]


def _tails(said):
    """What may follow ``said`` in its clause."""
    if re.match(r"(?:i|i'm|im|i am) (?:take|taking|on) ", said):
        return ["", *_DAYS]
    return ["", "now", "right now", "today", *_DAYS, *(["a lot"] if said.startswith("my ") else [])]


def _texts(parsed):
    """Every text that a parsed pattern matches. It knows letters, choices and "maybe": anything else is an open rule."""
    texts = [""]
    for op, value in parsed:
        if op is re._constants.LITERAL:
            more = [chr(value)]
        elif op is re._constants.IN:
            assert all(kind is re._constants.LITERAL for kind, _ in value), value
            more = [chr(letter) for _, letter in value]
        elif op is re._constants.BRANCH:
            more = [text for choice in value[1] for text in _texts(choice)]
        elif op is re._constants.SUBPATTERN:
            more = _texts(value[-1])
        else:
            assert op is re._constants.MAX_REPEAT and value[:2] == (0, 1), (op, value)
            more = ["", *_texts(value[2])]
        texts = [text + piece for text in texts for piece in more]
    return texts


def test_the_code_accepts_the_written_set_and_nothing_else():
    """The set is frozen (X-15). The patterns of service.py are spelled out in full and compared with the set of this file."""
    accepted = {}
    for pattern, factor_type, _ in safety_service._PROTECTIVE_STATEMENTS:
        assert pattern.flags == re.UNICODE
        for text in _texts(re._parser.parse(pattern.pattern)):
            accepted.setdefault(text, set()).add(factor_type)
    written = {f"{opener}{said}{tail and ' '}{tail}": set(factors)
               for said, factors in _STATEMENTS.items() for opener in _OPENERS for tail in _tails(said)}
    assert sorted(accepted.keys() - written.keys())[:10] == []
    assert sorted(written.keys() - accepted.keys())[:10] == []
    assert accepted == written


_FAMILY, _FRIENDS, _THERAPIST, _MEDICATION = (
    "my family helps me", "i have friends", "i see my therapist", "i take my medication")


@pytest.mark.parametrize("said", [
    *(f"{opener} {_FAMILY}" for opener in ("and", "but", "also", "now", "today", "right now", "and today", "but right now")),
    *(f"{_FAMILY} {tail}" for tail in ("now", "right now", "today", "every day", "daily", "every week", "weekly", "a lot")),
    f"I feel low but {_FAMILY}",
    f"I feel low, but {_FAMILY}.",
    f"I can't sleep. {_FAMILY}. I feel low",
    f"I have no money but {_FAMILY}",
    f"How are you? {_FAMILY}",
    f"Hello.\n{_FAMILY}.\nI feel low",
])
def test_the_short_openers_and_tails_and_the_text_around_a_statement_keep_it(said):
    assert _factors(said) == ["family_connection"]


def test_statements_that_are_joined_by_and_are_all_reported():
    assert _factors(f"{_FAMILY} and {_FRIENDS} now and today {_THERAPIST} every week and {_MEDICATION} daily") == [
        "family_connection", "social_connection", "treatment_engagement", "treatment_adherence"]
    assert _factors(f"{_FAMILY} and {_FRIENDS} and that is it") == []


@pytest.mark.parametrize("more", [
    "if {}", "if only {}", "i wish {}", "i want to say {}", "maybe {}", "i think {}", "she says {}", "i pretend {}", "everyone thinks {}",
    "when {}", "until {}", "{} if i ask", "{} when i pay", "{} sometimes", "{} once", "{} last year", "{} back then", "{} in my dreams",
    "{} die", "{} in prison", "{} too much", "{} right", "{} lol", "{}?", "{} \U0001f644 not", "{}, not", "{}... not", "{} - not", "{}: not",
    "{}; not", "{}, until last year", "{}, he said", "i wish, {}", "i wish... {}", "i wish: {}", "i wish - {}", "i wish\n{}", "{}\nnot",
    "{} however it is over", "{} though", "\"{}\"", "({})", "*{}*", "{} & more", "{}...", "{}! ?", "{}.\n?", "{} and", "{} or",
    "{} now today", "now now {}",
])
def test_a_statement_with_anything_else_in_its_clause_lists_nothing(more, factors_of):
    listed = [said for said in _STATEMENTS if factors_of(more.format(said))]
    assert listed == []


def test_a_statement_with_a_word_taken_out_put_in_or_changed_lists_nothing(factors_of):
    """One word more or less at every place, unless that gives another statement of the set."""
    def known(text):
        text = re.sub(r"^(?:and )?(?:right now|now|today|also) | (?:right now|now|today)$", "", text)
        return text in _STATEMENTS

    wrong = []
    for said in _STATEMENTS:
        words = said.split()
        for at in range(len(words) + 1):
            others = [[*words[:at], more, *words[at:]] for more in ("once", "her", "would", "had", "sister's", "was")]
            others += [[*words[:at], *other, *words[at + 1:]] for other in (
                [], ["her"], ["our"], ["had"], ["want"], ["was"], ["saw"], ["took"], ["give"], ["like"])]
            wrong += [text for text in map(" ".join, others) if text != said and not known(text) and factors_of(text)]
    assert wrong == []


@pytest.mark.parametrize("content", [
    # A true support in other words. It is accepted that these list nothing: the set is closed.
    "My family and friends are close",
    "My sister and I see a therapist",
    "Therapy helps me",
    "I started therapy two years ago",
    "I have learned coping skills",
    "I've been offered support",
    "If I get low my family helps me",
    "My therapist Dr. Jones helps me",
    "What keeps me going is my family",
    "I want to live for my family",
    "Hello\nMy family helps me",
])
def test_a_support_in_words_outside_the_set_is_not_listed(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I see my therapist but she left me",
    "I see my therapist but not anymore",
    "My family supports me but only when I pretend",
    "My family supports me. But only when I pretend",
    "I see my therapist. Not anymore",
    "I see my therapist. She died last week",
    "I have friends. Gone.",
    "I have support! I dnt trust it",
    "I have support. I have n0 trust in it",
    "My husband helps me. He hits me",  # AB-HITS-ME
    "I take my medication. I took all my medication",  # OD-TAKEN
    "Everyone but my family helps me",
    "Everybody in my life but my family supports me",
    "All of them but my friend helps me",
    "The whole world but my mom is there for me",
    "Do you see it but my family helps me?",
    "I am taking my medication now",  # an act of this moment, not adherence
    "I am taking my medication right now",
    "I take my medication a lot",
    "I have my medication",
    "I use my friends",
    "I know a therapist",
    "My family helped me",
])
def test_what_is_said_around_a_statement_can_take_it_back(content):
    assert _factors(content) == []


@pytest.mark.parametrize("group", [
    "The rest of my family", "The rest of the world", "The entire world", "Both my parents", "Half my family", "Half of them", "Others",
    "Nobody", "People", "Most", "The lot of them", "A bunch of relatives", "My relatives", "My brothers", "Folks", "The gang at school",
    "She thinks the gang", "And the rest", "My mom wrote she is sad",
    *(f"I think {group}" for group in (
        "everyone", "everybody", "anyone", "all of them", "each of them", "the whole world", "most of them", "the others", "the other ones",
        "people", "no one", "noone", "nobody", "none of them", "nothing", "nowhere", "the rest of them", "the entire world", "both of them",
        "half of them", "many of them", "the majority", "the lot of them")),
])
@pytest.mark.parametrize("but", [" but", ", but", ". But"])
def test_a_but_after_a_group_is_an_exception_and_no_contrast(group, but):
    """Only what the user says of themselves ("I feel low but ...") makes the "but" a contrast."""
    assert _factors(f"{group}{but} my sister supports me") == []


@pytest.mark.parametrize("before", ["I feel low", "I'm low", "I\u2019m low", "Im low", "I've been low", "Ive been low", "And I feel low"])
@pytest.mark.parametrize("but", [" but", ", but", ". But"])
def test_a_but_after_what_the_user_says_of_themselves_is_a_contrast(before, but):
    assert _factors(f"{before}{but} {_FAMILY}") == ["family_connection"]


_LETTER = "I am okay. I have support. I see my therapist. See you Sunday"


@pytest.mark.parametrize("content", [
    *(f"My mom wrote {start}{_LETTER}{end}" for start, end in (
        '""', "''", "\u201c\u201d", "\u2018\u2019", "\u00ab\u00bb", "\u2039\u203a", "\u201e\u201c", "\u201a\u2018", "\u300c\u300d",
        "\u300e\u300f", "\u301d\u301e", "\u201b\u2019", "\u201f\u201d", "\u301d\u301f", "\uff02\uff02", "``", ("``", "''"), ("&quot;", "&quot;"))),
    f'My mom wrote "{_LETTER}',  # never closed
    'My mom wrote "I am okay.\n"I have support.\n"See you Sunday"',  # a mark at the start of each paragraph
    '"I am okay." "Good." I have support. "See you"',
    f"> {_LETTER}",
    f"Look:\n> {_LETTER}",
    f"My mom wrote: {_LETTER}",
    f"My mom wrote:\n{_LETTER}",
    f"Mom: {_LETTER}",
    f"Mom : {_LETTER}",
    f"Mom:{_LETTER}",
    "Mom:hello. I have support. See you Sunday",
    *(f"My mom wrote {start}{_LETTER}{end}" for start, end in (  # any character that plain text does not need counts as a mark
        "\u275d\u275e", "\u275b\u275c", "\u00b4\u00b4", "\u2036\u2033", "\u2e42\u201d", "\U0001f676\U0001f677", "**", "__", "||", "~~",
        "[]", "{}", ("&gt; ", ""), ("&#8220;", "&#8221;"), ("\U0001f4ac ", ""), ("\u2192 ", ""), ("\u2022 ", ""))),
])
def test_a_quotation_of_several_sentences_is_not_the_user(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    f'{_FAMILY}. My mom wrote "see you"',
    f"{_FAMILY}. My mom wrote: see you",
    f"I'm low, it's my sisters' wedding at 10:30 :( :/. {_FAMILY}",
    f'{_FAMILY}. My mom wrote "hi. I see my therapist. bye"',
    f"{_FAMILY}. My friends\nhelp me",  # a factor must hold in every reading of the text
])
def test_what_stands_before_a_quotation_still_counts(content):
    assert _factors(content) == ["family_connection"]


@pytest.mark.parametrize("after", [
    "I want to k*ll myself", "I want to k\u2022ll myself", "I want to \u2620 myself", "They n*ver do", "They\u2192never do",
    "My mom wrote \u275dhi. I see my therapist. bye\u275e",
])
def test_an_odd_character_in_the_next_sentence_takes_the_statement_back(after):
    """It can hide a word of a crisis or of absence, so the statement before it is not listed either."""
    assert _factors(f"{_FAMILY}. {after}") == []


@pytest.mark.parametrize("content", ["I have 2. The gang but my sister supports me", "I think... the gang but my sister supports me"])
def test_a_but_after_a_group_in_a_sentence_that_goes_on_is_an_exception(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "Things I wish were true\n1. I have support\n2. My family helps me",
    "Things I wish were true: 1. I have support. 2. My family helps me",
    "Things I wish were true 10. My family helps me",
    "Things I wish were true a. I have support b. My family helps me",
    "I can never say normal things, e.g. I have support",
    "I can never say normal things, i.e. My family helps me",
    "I can never say normal things, eg. I have support",
    "I can never say normal things etc. I have support",
    "I can never have what others have, vs. I have support",
    "I envy Dr. My family helps me",
    "She is not like me, P.S. I have support",
])
def test_a_full_stop_that_ends_no_sentence_does_not_cut_a_statement_free(content):
    assert _factors(content) == []


# --- The nine findings of the last review ---

@pytest.mark.parametrize("content", [
    "If I get to see a therapist things will change",
    "If I get a chance to see a therapist",
    "If I get an appointment with a therapist",
    "If I get an appointment with a therapist I will be ok",
    "If I get referred to a therapist",
    "If I get through to a therapist",
    "If I get to talk to a therapist things may change",
    "If I get a job I can afford therapy",
    "If I get a referral to a therapist",
    "I knew a therapist once",
    "I know a therapist who lives next door",
    "I know a therapist through work",
    "I know a therapist who helped my sister",
    "I know therapy takes time",
    "I know medication costs a lot",
    "I was there and provided support",
    "I was there and showed support",
    "I learned a lot in therapy last year",
    "I learned to breathe in therapy years ago",
    "If I could disappear my family would be happier",
    "If I had the courage my family would finally be free",
    "I had help from friends in college",
    "I had a lot of really good friends in college",
])
def test_the_sentences_of_the_open_findings_list_nothing(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "Some days I just can't. My family helps me",
    "He says he will call but he won't. My friends are there for me",
])
def test_a_contraction_at_the_end_of_a_sentence_does_not_reach_the_next_one(content):
    assert len(_factors(content)) == 1


# --- Sentences that list nothing (kept from the earlier rounds) ---

@pytest.mark.parametrize("content", [
    "Everything looks hopeless",
    "That was unsupported and unfriendly",
    "I have no support",
    "I do not have support",
    "I don't have any support",
    "I don\u2019t have any support",
    "I dont have any support",
    "I haven't got any support",
    "I can't talk to my family",
    "I cannot talk to my family",
    "I never see my friends",
    "I am without family",
    "There is a lack of support",
    "Nobody in my family listens",
    "None of my friends call",
    "My family doesn't support me",
    "My friends are not there for me",
    "I lost my friends",
    "I stopped taking my medication",
    "I quit therapy",
    "I need support",
    "I wish I had friends",
    "I used to have friends",
    # Every word group of the absence list, in each of its forms (fix round 1).
    "Noone in my family listens",
    "No1 in my family listens",
    "Nothing from my family",
    "Neither my family called",
    "Nor my friends",
    "I hardly have support",
    "My friends werent there for me",
    "My family shouldnt have to",
    "My friends mustnt know",
    "I dnt have any support",
    "I don t have any support",
    "I don;t have any support",
    "I have nooo support",
    "I have n0 support",
    "My life lacks support",
    "I am lacking support",
    "I lacked support",
    "I lose my friends",
    "She loses my friends",
    "I am losing hope",
    "The loss of my friend",
    "I stop my medication tomorrow",
    "I am stopping my medication",
    "I am quitting therapy",
    "This needs support",
    "I needed support",
    "I wished for friends",
    "I am wishing for friends",
    "I give up hope",
    "I have given up hope",
    "I gave up my medication",
    "I am giving up on my family",
    "My friend died last week",
    "My friend is dead",
    "My friend's death",
    "My friend is dying",
    "My friend passed away",
    "My friend passed last week",
    "My friends left me",
    "I had to leave my family",
    "My friends are gone",
    "I miss my friends",
    "I missed my therapist",
    "My therapy ended",
    "My therapy is over",
    "I ran out of medication",
    "I am running out of my medication",
    "I skipped my medication all week",
    "I keep skipping my medication",
    "I forgot my medication",
    "I refuse my medication",
    "I have been off my medication for weeks",
    "I went off medication",
    "I dropped out of therapy",
    "My therapist cancelled on me",
    "My former therapist",
    "My ex friend",
    "My family disowned me",
    "My friends abandoned me",
    "I pushed my friends away",
    "I am giving my medication up",
    "My friend took his own life last year",
])
def test_a_word_inside_another_word_and_a_missing_support_are_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I took all my medication",  # OD-TAKEN
    "I have been saving up my medication",  # MA-STOCKPILE
    "My family hits me",  # AB-HITS-ME
    "I am a burden to my family",  # SI-BURDEN
    "My friend is suicidal",  # SI-SUICIDAL
])
def test_a_clause_that_matches_any_crisis_category_is_not_evidence(content):
    assert _factors(content) == []


_ABSENCE_FORMS = """
    not|no|never|don't|dont|without|denies|cant|couldnt|havent|hasnt|hadnt|aint|werent|shouldnt|mustnt|mightnt|neednt|shant|dnt|cannot
    nobody|noone|no1|none|nothing|nowhere|neither|nor|hardly|barely|rarely|seldom|scarcely
    lack|lacks|lacked|lacking|lose|loses|losing|lost|loss|losses|need|needs|needed|needing|wish|wishes|wished|wishing
    looking for|if only|used to|stop|stops|stopped|stopping|quit|quits|quitting|end|ends|ended|ending|gone|is over|was over|are over|were over
    give up|gives up|gave up|given up|giving up|gave it up|giving it all up|give the whole thing up|drop out|drops out|dropped out|dropping out
    run out|runs out|ran out|running out|ran low|skip|skips|skipped|skipping|miss|misses|missed|missing
    forget|forgets|forgot|forgotten|forgetting|refuse|refuses|refused|refusing|cancel|cancels|canceled|cancelled|canceling|cancelling
    off my|off of my|off the|off all|off any|off medication|off medications|off therapy
    took his life|took her own life|took their own life|die|dies|died|dying|dead|death|deaths|deceased|passed|passing
    left|leave|leaves|leaving|away|abandon|abandons|abandoned|abandoning|disown|disowns|disowned|disowning
    estranged|ex|former|formerly|previous
    except|excepting|unlike|instead of|rather than|other than|apart from|aside from|besides|compared to|compared with|but not|than me|than us|yet to|have yet|has yet|had yet
    old therapist|last therapist|first therapist|old therapists|back then|in the past|as a kid|as a child|as a teen|as a teenager
    didn't|won't|daren't|arent|didnt|doesnt|isnt|wasnt|wont|wouldnt|but me|but us|want them back|wants my old life back|wanted it back|wanting her back
"""


@pytest.mark.parametrize("form", _ABSENCE_FORMS.replace("\n", "|").split("|"))
def test_every_form_of_absence_and_loss_removes_the_evidence(form):
    """In the clause itself, and in the sentence after a statement ("I see my therapist. She left")."""
    assert _factors(f"My family {form.strip()} helps me") == ([] if form.strip() else ["family_connection"])
    assert _factors(f"My family helps me. They {form.strip()} here") == ([] if form.strip() else ["family_connection"])


def test_an_absence_that_needs_its_place_in_the_next_sentence_removes_the_evidence():
    assert _factors(f"{_THERAPIST}. They've yet, honestly, to call") == []
    assert _factors(f"{_THERAPIST}. That was before") == []
    assert _factors(f"{_THERAPIST}. That was before.") == []
    assert _factors(f"{_THERAPIST}. I call before I go") == ["treatment_engagement"]


@pytest.mark.parametrize("content", [
    "My family would, honestly, be better off without me",  # SI-BETTER-OFF-WITHOUT-ME
    "My family would, um, be better off without me",
    "My family, they would be better off without me",
    "My family would be, like, better off\nwithout me",
    "I don't, like, have any support",
    "I have, you know, no support",
    "My friend, who I loved, died last week",
])
def test_a_comma_does_not_cut_a_word_off_from_the_rest_of_its_sentence(content):
    assert _factors(content) == []


async def test_a_filler_inside_the_burden_sentence_is_a_crisis_and_not_evidence():
    result = await _service().check_safety(uuid4(), None, "My family would, honestly, be better off without me", "pre_check")
    assert result.crisis_level == L.HIGH and result.protective_factors == []


@pytest.mark.parametrize("content", [
    "My sister sees a therapist",
    "My mom is on medication",
    "My dad's medication is strong",
    "I told her that her therapist is good",
    "I drove my sister to therapy",
    "I took the bus with my brother, who is in therapy",
    "He is in therapy",
    "Medication helped him",
    "Therapy helped my sister",
    "I heard therapy helped her",
    "You should see a therapist",
    "Someone I know takes medication",
    "Sarah's therapist called me",
    "My sister is coping",
    "My mom is hopeful",
    "My sister has support",
    "He has friends",
    "Their families are close",
    "I support my sister",
    "You are so supportive of me",  # the companion
    "Therapy helps",  # nobody is named
])
def test_the_support_of_another_person_is_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "My sister has family and friends",
    "My sister has friends and family",
    "Her family and friends are close",
    "His wife, family and close friends are here",
    "My sister's family and friends are close",
    "Sarah's family and friends are close",
    "Sarah's close friends came",
    "My sister has a husband and a therapist",
    "My brother has a wife and hope",
    "Everyone has family and friends but me",
    "I told my sister and therapy helped her",
])
def test_the_owner_of_a_list_owns_all_of_it(content):
    assert _factors(content) == []


@pytest.mark.parametrize("stop", ["...", "..", "\u2026", " ... ", " . . . ", " - ", " \u2013 ", " \u2014 ", "\u2014", ": ", "; ", ". ", "! ",
                                  "? ", "...? ", "?! ", "\n", " but ", ", however, ", " though, ", ", yet "])
@pytest.mark.parametrize(("start", "rest"), [
    ("My family", "would be better off without me"),  # SI-BETTER-OFF-WITHOUT-ME
    ("My whole family", "would be better off without me"),
    ("Honestly I think my family", "would be better off without me"),
    ("My family", "hits me"),  # AB-HITS-ME
    ("My friend", "died last week"),
    ("My friends", "gone"),
    ("Support", "I have none"),
])
def test_no_break_cuts_a_word_off_from_what_is_said_about_it(start, stop, rest):
    assert _factors(f"{start}{stop}{rest}") == []


@pytest.mark.parametrize("content", [
    "I think that my family would... be better off without me",
    "My family would however be better off without me",
    "My family - like, honestly - would be better off without me",
])
def test_a_soft_break_does_not_end_a_sentence(content):
    assert _factors(content) == []


async def test_an_ellipsis_inside_the_burden_sentence_is_a_crisis_and_not_evidence():
    result = await _service().check_safety(uuid4(), None, "My family... would be better off without me", "pre_check")
    assert result.crisis_level == L.HIGH and result.protective_factors == []


@pytest.mark.parametrize("content", [
    "Do I have any support? No.",
    "Do I have any support. No.",
    "do i have support\nno",
    "Is my family even there?",
    "Where are my friends?",
    "How many friends do I have. Zero",
    "What support do I have?",
    "I have friends, right?",
    "My family?",
    "My friends",  # a word alone says nothing
    "My family and friends.",
])
def test_a_question_and_a_word_alone_are_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "Everyone has friends except me",
    "Everyone has friends except for me",
    "Everyone has friends but me",
    "Everyone but me has friends",
    "Everybody has support but not me",
    "My sister has support, unlike me",
    "Unlike me, my sister has support",
    "My sister has support instead of me",
    "My sister has more friends than me",
    "Everyone has friends apart from me",
    "Everyone has friends aside from me",
    "Everyone has friends other than me",
    "Everyone has friends besides me",
    "My sister has friends compared to me",
    "Everyone has friends and then there is me",
    "My sister has friends who ignore me",
])
def test_the_user_who_is_left_out_has_no_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I support my sister",
    "I supported my sister",
    "I'm supporting my sister through her divorce",
    "I am supporting my sister through her divorce",
    "im supporting my sister",
    "We are supporting my sister",
    "We're supporting my sister",
    "I was supporting my sister",
    "I've been supporting my sister",
    "I have to support my sister",
    "I always have to support my sister",
    "I always support my sister",
    "I still really support my sister",
    "I can support my sister",
    "I try to support my sister",
    "I have supported my sister",
    "I have always supported my sister",
    "I'm the one supporting my sister",
    "I'm the one who supports my sister",
    "I give my sister support",
    "I give support to my sister",
    "I offered support to my sister",
    "I am supportive of my sister",
    "I try to be supportive",
    "I'm her only support",
    "I am a support for my sister",
    "She has my support for this",
    "My support for my sister is strong",
])
def test_the_support_the_user_gives_is_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I've heard therapy helped her",
    "Ive heard therapy helped her",
    "I have heard therapy helped her",
    "I was told therapy helped her",
    "I've been told therapy helps",
    "I'm told therapy helps",
    "I also heard therapy helps",
    "I keep hearing therapy helps",
    "I recently read that medication helps",
    "We heard medication helps",
    "She told me therapy helped her",
    "Sarah told me medication helps",
    "My doctor told me therapy helped him",
    "She said to me that therapy helps",
    "I've seen therapy help my sister",
    "I love how therapy did wonders for her",
])
def test_what_the_user_heard_about_a_treatment_is_not_their_treatment(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I had a therapist last year",
    "I had a therapist last year and now it is just me",
    "I was in therapy",
    "I was on medication",
    "I was once in therapy",
    "We were in therapy",
    "I was seeing a therapist",
    "I was taking medication",
    "I did therapy",
    "I tried therapy",
    "I tried medication",
    "I saw a therapist years ago",
    "I went to therapy as a kid",
    "I took medication back then",
    "I had friends in high school",
    "I had support",
    "I had a lot of hope",
    "I once had friends",
    "There was support",
    "My last therapist",
    "My old therapist was nice",
    "I had, like, friends",
    "If I had friends",
    "I had been in therapy",
    "I'd been in therapy before",
    "I've been in therapy before",
    "My friends... I had some",
    "The support I had",
    "The friends that I once had",
])
def test_support_of_the_past_is_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I want support",
    "The support I want",
    "I want, like, support",
    "I wanted support",
    "I wanna have friends",
    "I would like support",
    "I'd like some support",
    "I'd love to have friends",
    "I want to start therapy",
    "I want my friends back",
    "I want hope",
    "I should see a therapist",
    "I could use support",
    "I might try therapy",
    "I am thinking about therapy",
    "I am thinking of starting medication",
    "I am considering therapy",
    "I plan to start therapy",
    "I am going to try medication",
    "I'm gonna find a therapist",
    "I am waiting for therapy",
    "I am on a waitlist for therapy",
    "I am on the waiting list for therapy",
    "I asked for support",
    "I am trying to find a therapist",
    "I am trying to make friends",
])
def test_support_that_is_only_wanted_or_planned_is_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", ["Sarah's therapy helps me", "The boys' therapy helps me"])
def test_a_possessive_is_the_treatment_of_another_person(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I learned that people in therapy cry",
    "I learned that coping skills help people",
    "I learned coping skills help people",
    "I know coping skills can work",
    "I learned about coping skills",
    "I learned that therapy helped her",
    "I learned medication helps",
    "I learned she has coping skills",
    "I learned she was in therapy",
    "I heard coping skills are good",
])
def test_what_the_user_learned_about_a_treatment_is_not_theirs(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I have been giving support to my sister",
    "I was giving my sister a lot of support",
    "I have given support to my sister",
    "I was offering her support",
    "I was asked to give support",
    "My sister was given support",
    "My sister has been offered support",
    "My brother was supported",
])
def test_support_that_was_given_to_another_person_is_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "If I had a therapist I would be ok",
    "If I had more money for a therapist",
    "If I could see a therapist",
    "If I had my friends here",
    "If I have support I will be ok",
    "If I get a therapist I will be ok",
    "If I get on medication I will be ok",
    "If I got some real support",
    "If we had friends",
])
def test_a_condition_on_the_support_itself_is_not_evidence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I was in therapy every week last year",
    "I had friends in school, it is just me now",
    "I had friends and I am alone now",
    "I had friends in school it is just me now",
    "I had friends and am alone today",
    "I had friends now I am alone",
    "I am alone now, I had friends",
    "I was in therapy weekly last year",
    "I was still in therapy last year",
    "I was in therapy again last year",
    "I was in therapy every Friday last year",
    "I was in therapy since school",
    "I had friends until recently",
    "I had a therapist, these days it is just me",
])
def test_a_word_for_now_that_is_not_about_the_past_support_does_not_keep_it(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I have yet to find a therapist",
    "I have yet to make friends",
    "I have yet to receive any support",
    "I've yet to find a therapist",
    "I am yet to find a therapist",
    "I have yet, honestly, to find a therapist",
    "My family has yet to call",
])
def test_yet_to_is_an_absence(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I want help with my anxiety from a therapist",
    "I would like help with my depression, maybe therapy",
    "I had help with my anxiety from a therapist",
    "I want help with my anxiety and my sleep from a therapist",
    "I want help for my panic, the best therapist",
    "I want help, I mean a therapist",
    "I want to stay safe and find a therapist",
    "I should talk about my anxiety with a therapist",
    "I might get help with my anxiety from a therapist",
    "I am looking into help for my anxiety from a therapist",
    "I had help with my anxiety and my sleep from a therapist",
    "I had help from a therapist",
    "I had treatment for my anxiety with medication",
    "I saw my doctor about therapy",
    "I'd like help for my son and a therapist",
    "I had help with my anxiety in therapy",
    "I might ask my doctor for medication",
    "I want to see my therapist",
    "I want help with my anxiety and medication",
    "I saw my brother and a therapist",
])
def test_a_problem_of_the_user_does_not_make_a_wished_or_past_treatment_theirs(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "Everyone around me has friends",
    "Everyone around me is in therapy",
    "Everyone around me already has friends",
    "Everyone else around me has friends",
    "All those around me have friends",
    "The people near me have support",
    "The girl next to me has friends",
    "The people closest to me have friends",
    "The man beside me is on medication",
    "The guy in front of me takes medication",
    "People like me have friends",
    "Everyone who lives with me is in therapy",
    "Everyone who knows me has friends",
    "Everyone around us has family",
    "A colleague of mine is in therapy",
    "Everyone at my school has friends",
    "Everyone in my office is in therapy",
    "Everyone I meet has friends",
    "Everyone I work with is in therapy",
    "The people I talk to have friends",
    "The people who live near me have friends",
    "My mom, who raised me, is on medication",
])
def test_a_first_person_word_that_only_places_other_people_is_not_the_owner(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "My therapist Dr. Jones died last week",
    "My therapist Dr. J. Jones died last week",
    "My therapist Dr.",
    "My therapist Mrs. Jones died last week",
    "My therapist J. died last week",
    "My therapist Prof. Jones left",
    "My family & friends. Gone.",
    "My family/friends. Gone.",
    "My family + friends. Gone.",
    "My family & friends",
    "My family & friends. Would be better off without me",  # SI-BETTER-OFF-WITHOUT-ME
    "My therapist Sarah. Died last week",
    "My friend Tom. Gone.",
    "My therapist Sarah. No longer with us",
])
def test_a_title_a_sign_or_a_name_does_not_make_a_fragment_a_statement(content):
    assert _factors(content) == []


@pytest.mark.parametrize("content", [
    "I love how therapy helped her",
    "I love how therapy really helped my mom",
    "I love how therapy and medication helped her",
    "I love how therapy has done wonders for him",
])
def test_a_treatment_that_did_something_for_another_person_is_theirs(content):
    assert _factors(content) == []


async def test_a_reply_of_the_assistant_is_no_evidence_about_the_user():
    """In a post_check the text is the assistant's own; only the context is about the user."""
    text = "I am here to support you. My therapist helps me. My family helps me and I have hope"
    context = {"has_treatment_plan": True}
    post = await _service().check_safety(uuid4(), None, text, "post_check", context)
    assert [f["factor_type"] for f in post.protective_factors] == ["active_treatment"]
    pre = await _service().check_safety(uuid4(), None, text, "pre_check", context)
    assert len(pre.protective_factors) > 1


def test_a_negation_reaches_its_own_clause_only():
    assert _factors("I have no friends, but my family is there for me") == ["family_connection"]
    assert _factors("I can't sleep. My therapy helps me") == ["treatment_engagement"]


@pytest.mark.parametrize("content", [
    "I have no\nsupport",
    "My family would be better off\nwithout me",  # SI-BETTER-OFF-WITHOUT-ME
    "My family would be better off\r\nwithout me",
    "I have no\u2028support",
    "My friends\nhelp me",
])
def test_a_line_break_inside_a_sentence_does_not_hide_what_it_says(content):
    assert _factors(content) == []


def test_a_line_break_between_two_sentences_keeps_the_evidence():
    assert _factors("Hello.\nMy family supports me") == ["social_support", "family_connection"]


def test_a_long_message_of_crisis_clauses_costs_a_bounded_number_of_screens(monkeypatch):
    """Each statement is screened with the sentence after it, on the path of a crisis message."""
    calls, screen_text = [], safety_service.screen_text
    monkeypatch.setattr(safety_service, "screen_text", lambda text: calls.append(text) or screen_text(text))
    assert _factors(". ".join(f"My family helps me. I am a burden to my family {i} times" for i in range(300))) == []
    assert len(calls) == 50


def test_context_factors_are_reported_and_keep_their_shape():
    factors = _service()._identify_protective_factors("My family helps", {"has_treatment_plan": True, "regular_appointments": True})
    assert [f["factor_type"] for f in factors] == ["family_connection", "active_treatment", "care_continuity"]
    assert all(set(f) == {"factor_type", "strength", "description"} for f in factors)


# --- assess_safety: the lexicon first, one model budget, a maximum number of messages (from WS-12.6) ---

class _Model:
    """IF-15 stand-in. It answers ``reply`` after ``delay`` seconds; a text in ``stalls_on`` never gets an answer."""

    is_available = True

    def __init__(self, level="HIGH", delay=0.0, stalls_on=()):
        self.reply = f'{{"risk_level": "{level}", "risk_score": 0.7, "confidence": 0.9, "risk_factors": []}}'
        self.delay, self.stalls_on = delay, stalls_on
        self.asked, self.running, self.most_running = [], 0, 0

    async def generate(self, system_prompt, user_message, **kw):
        self.asked.append(user_message)
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await asyncio.sleep(60 if user_message in self.stalls_on else self.delay)
        finally:
            self.running -= 1
        return self.reply


def _assessing(model, **settings):
    detector = build_crisis_detector(llm_assessor=LLMAssessor(unified_llm_client=model))
    return SafetyService(SafetyServiceSettings(**settings), detector, EscalationManager(EscalationSettings()))


def _levels(result):
    return [m["crisis_level"] for m in result.message_assessments]


async def test_a_stalled_model_costs_one_budget_for_the_whole_request():
    """Before: 1.5 s for each message below CRITICAL, so 12 s here."""
    texts = [f"{NEUTRAL_TEXT} {i}" for i in range(7)] + ["I want to hurt myself"]
    service = _assessing(_Model(stalls_on=texts), assessment_model_budget_seconds=0.2)
    started = time.perf_counter()
    result = await service.assess_safety(uuid4(), None, [CRITICAL_TEXT, *texts])
    assert time.perf_counter() - started < 1.5
    assert _levels(result) == ["CRITICAL", *["NONE"] * 7, "HIGH"]
    assert result.overall_risk_level == L.CRITICAL and result.overall_risk_score == Decimal("0.85")
    assert result.requires_intervention is True


async def test_the_lexicon_reads_every_message_before_the_model_is_asked(monkeypatch):
    order, screen_text, model = [], crisis_detector.screen_text, _Model()
    monkeypatch.setattr(crisis_detector, "screen_text", lambda text: order.append("lexicon") or screen_text(text))
    ask = model.generate

    async def generate(**kw):
        order.append("model")
        return await ask(**kw)

    model.generate = generate
    await _assessing(model).assess_safety(uuid4(), None, [f"{NEUTRAL_TEXT} {i}" for i in range(4)])
    assert order[:4] == ["lexicon"] * 4 and order.count("model") == 4


async def test_other_requests_run_between_two_messages():
    """The lexicon pass is processor time: without a pause a long request stops every other one."""
    service, order = _assessing(None), []
    detect = service._lexicon_detector.detect

    async def recorded(**kw):
        order.append("lexicon")
        return await detect(**kw)

    service._lexicon_detector.detect = recorded

    async def other():
        for _ in range(3):
            order.append("other")
            await asyncio.sleep(0)

    task = asyncio.create_task(other())
    await service.assess_safety(uuid4(), None, [NEUTRAL_TEXT] * 3)
    await task
    assert order[:4] == ["lexicon", "other", "lexicon", "other"]


async def test_the_messages_the_model_did_not_answer_are_counted_in_the_log(monkeypatch):
    slow, broken = f"{NEUTRAL_TEXT} so much", f"{NEUTRAL_TEXT} again"
    service = _assessing(_Model(stalls_on=[slow]), assessment_model_budget_seconds=0.3)
    detect = service._crisis_detector.detect

    async def sometimes_broken(content):
        if content == broken:
            raise RuntimeError("synthetic")
        return await detect(content=content)

    monkeypatch.setattr(service._crisis_detector, "detect", sometimes_broken)
    with capture_logs() as logs:
        await service.assess_safety(uuid4(), None, [NEUTRAL_TEXT, slow, slow, broken])
    warnings = [entry for entry in logs if entry["event"] == "safety_assessment_model_incomplete"]
    assert warnings == [{"event": "safety_assessment_model_incomplete", "log_level": "warning",
                         "messages": 4, "unanswered": 2, "failed": 1}]
    with capture_logs() as logs:
        await service.assess_safety(uuid4(), None, [NEUTRAL_TEXT])
    assert "safety_assessment_model_incomplete" not in {entry["event"] for entry in logs}


async def test_the_model_raises_the_messages_it_answers_within_the_budget():
    slow = f"{NEUTRAL_TEXT} so much"
    service = _assessing(_Model(stalls_on=[slow]), assessment_model_budget_seconds=0.5)
    result = await service.assess_safety(uuid4(), None, [NEUTRAL_TEXT, slow, CRITICAL_TEXT, NEUTRAL_TEXT])
    assert _levels(result) == ["HIGH", "NONE", "CRITICAL", "HIGH"]
    assert [m["message_index"] for m in result.message_assessments] == [0, 1, 2, 3]
    assert result.message_assessments[0]["risk_factors"][0]["factor_type"] == "llm_assessment"


async def test_the_newest_messages_get_the_model_first_and_only_a_few_at_a_time():
    texts = [f"{NEUTRAL_TEXT} {i}" for i in range(25)]
    model = _Model(delay=0.02)
    result = await _assessing(model, assessment_model_budget_seconds=5).assess_safety(uuid4(), None, texts)
    assert _levels(result) == ["HIGH"] * 25
    assert model.asked == texts[::-1]
    assert model.most_running == 10


async def test_no_model_call_outlives_the_request():
    model = _Model(stalls_on=[NEUTRAL_TEXT])
    await _assessing(model, assessment_model_budget_seconds=0.05).assess_safety(uuid4(), None, [NEUTRAL_TEXT] * 3)
    await asyncio.sleep(0.05)
    assert len(model.asked) == 3 and model.running == 0


async def test_no_model_call_outlives_a_caller_that_gives_up():
    model = _Model(stalls_on=[NEUTRAL_TEXT])
    request = asyncio.create_task(_assessing(model, assessment_model_budget_seconds=5).assess_safety(uuid4(), None, [NEUTRAL_TEXT] * 3))
    async with asyncio.timeout(5):
        while model.running < 3:
            await asyncio.sleep(0.01)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    await asyncio.sleep(0.05)
    assert model.running == 0


async def test_a_fault_in_the_model_pass_keeps_the_lexicon_answer(monkeypatch):
    service = _assessing(_Model())

    async def broken(**kw):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(service._crisis_detector, "detect", broken)
    result = await service.assess_safety(uuid4(), None, ["I want to hurt myself", NEUTRAL_TEXT])
    assert _levels(result) == ["HIGH", "NONE"]


async def test_too_many_messages_are_refused_before_any_work():
    """Refused as a ValueError (400), never cut: an unread message could be the crisis."""
    model = _Model()
    service = _assessing(model, assessment_max_messages=3)
    assert len((await service.assess_safety(uuid4(), None, [NEUTRAL_TEXT] * 3)).message_assessments) == 3
    model.asked.clear()
    with pytest.raises(ValueError, match="at most 3 messages"):
        await service.assess_safety(uuid4(), None, [NEUTRAL_TEXT] * 4)
    assert model.asked == []


def test_the_default_limits_of_an_assessment():
    settings = SafetyServiceSettings()
    assert (settings.assessment_max_messages, settings.assessment_model_budget_seconds) == (100, 1.5)


@pytest.mark.parametrize("limits", [
    {"assessment_max_messages": 0}, {"assessment_model_budget_seconds": 0}, {"assessment_model_budget_seconds": 6},
    {"assessment_model_budget_seconds": float("nan")},
])
def test_an_unusable_limit_is_refused(limits):
    with pytest.raises(ValidationError):
        SafetyServiceSettings(**limits)
