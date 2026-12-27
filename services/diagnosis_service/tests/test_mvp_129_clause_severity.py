"""MVP-129: severity modifiers are clause-scoped, never downgrade severe symptoms, and negated mood is not a symptom.

Crisis texts are cited by their index in the phrase set only.
"""
from __future__ import annotations
import time
import pytest
from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.risk import DiagnosisRiskScreen, screen_diagnosis_message
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.schemas import SeverityLevel, SymptomDTO
from solace_clinical.phrases import load_phrase_set

SELF_HARM = [21, 67, 95, 155]


@pytest.fixture(scope="module")
def extractor() -> SymptomExtractor:
    return SymptomExtractor(SymptomExtractorSettings())


@pytest.fixture(scope="module")
def calm() -> DiagnosisRiskScreen:
    return screen_diagnosis_message("Good morning")


def _found(extractor: SymptomExtractor, message: str) -> dict[str, SymptomDTO]:
    return {s.name: s for s in extractor._extract_symptoms(message, [])}


def _calm_names(extractor: SymptomExtractor, calm: DiagnosisRiskScreen, message: str) -> set[str]:
    """As ``_found``, without the crisis screen."""
    return {s.name for s in extractor._extract_symptoms(message, [], calm)}


def _sev(extractor: SymptomExtractor, message: str) -> dict[str, SeverityLevel]:
    return {name: s.severity for name, s in _found(extractor, message).items()}


def _cost(extractor: SymptomExtractor, calm: DiagnosisRiskScreen, shape: str, mark: str, word: str, length: int) -> float:
    """The seconds for a text whose runs of ``mark`` and of ``word`` have ``length`` characters each."""
    message = shape.format(marks=(mark * length)[:length], words=(word * length)[:length])
    spent = []
    for _ in range(4):
        start = time.process_time()
        extractor._extract_symptoms(message, [], calm)
        spent.append(time.process_time() - start)
    return min(spent)


def _growth(extractor: SymptomExtractor, calm: DiagnosisRiskScreen, shape: str, mark: str, word: str, length: int) -> float:
    """How many times as much four times the ``length`` costs, in the best of up to three rounds: a busy machine makes
    single rounds slower, but a quadratic cost shows in every one."""
    rounds: list[float] = []
    while len(rounds) < 3 and (not rounds or rounds[-1] >= 2.6 ** 2):
        rounds.append(_cost(extractor, calm, shape, mark, word, 4 * length) / _cost(extractor, calm, shape, mark, word, length))
    return min(rounds)


def _each(sentence: str, words: str) -> list[str]:
    return [sentence.format(word) for word in words.split("|")]


# --- 1. the severity ------------------------------------------------------------------------------------------


def test_mvp_129_purging_keeps_its_base(extractor) -> None:
    assert _sev(extractor, "I make myself sick after meals, slightly ashamed")["purging"] == SeverityLevel.SEVERE


@pytest.mark.parametrize("message,symptom,severity", [
    ("I purge a little after meals", "purging", SeverityLevel.SEVERE),
    ("It is somewhat pointless", "hopelessness", SeverityLevel.MODERATELY_SEVERE),
    ("It is extremely pointless", "hopelessness", SeverityLevel.SEVERE),
    ("I'm slightly sad", "depressed_mood", SeverityLevel.MINIMAL),  # a MODERATE base may go down
])
def test_mvp_129_a_weakening_word_lowers_no_severe_base(extractor, message, symptom, severity) -> None:
    assert _sev(extractor, message)[symptom] == severity


def test_mvp_129_modifiers_stay_in_their_clause(extractor) -> None:
    sev = _sev(extractor, "I'm a little sad but the hopelessness is unbearable and overwhelming")
    assert sev["hopelessness"] == SeverityLevel.SEVERE and sev["depressed_mood"] == SeverityLevel.MINIMAL


@pytest.mark.parametrize("stop", [". ", "; ", ", ", "! ", "? ", "\n", " but "])
def test_mvp_129_each_of_the_marks_ends_a_clause(extractor, stop) -> None:
    sev = _sev(extractor, f"I'm extremely sad{stop}work makes me nervous")
    assert (sev["depressed_mood"], sev["anxiety"]) == (SeverityLevel.SEVERE, SeverityLevel.MODERATE)


def test_mvp_129_the_strongest_modifier_of_the_clause_wins(extractor) -> None:
    assert _sev(extractor, "I'm slightly sad and it is unbearable")["depressed_mood"] == SeverityLevel.SEVERE


@pytest.mark.parametrize("message", ["I'm a little sad. Some days I'm extremely depressed",
                                     "Some days I'm extremely depressed. Today I'm a little sad",
                                     "I'm a little sad. It is unbearable that I can't feel",
                                     "I'm a little sad, at night I feel extremely low energy and extremely down"])
def test_mvp_129_the_worst_clause_that_names_the_symptom_counts(extractor, message) -> None:
    assert _sev(extractor, message)["depressed_mood"] == SeverityLevel.SEVERE


@pytest.mark.parametrize("message", ["I'm more than a little sad", "I'm not just slightly sad",
                                     "I'm sad and not very hungry",
                                     # every negation that denies a symptom denies a modifier
                                     "My sadness is not very bad", "My sadness isn't very bad", "My sadness is never very bad",
                                     "My sadness isn't extremely strong", "My sadness wasn't unbearable",
                                     "My sadness doesn't feel very strong", "My sadness is not a very bad one",
                                     "My sadness hasn't been very bad", "My sadness is no longer overwhelming",
                                     "I'm sad and I don't eat very much", "I'm sad and can't sleep very well",
                                     "I'm sad and I don't go out very often"])
def test_mvp_129_a_denied_modifier_does_not_count(extractor, message) -> None:
    assert _sev(extractor, message)["depressed_mood"] == SeverityLevel.MODERATE


@pytest.mark.parametrize("message", ["I've never been so extremely sad", "I've never been extremely sad before",
                                     "I haven't been extremely sad like this", "I hadn't been extremely sad like this", "The only time I'm not extremely sad is at night",
                                     "How do I not feel extremely sad", "I can't stop feeling extremely sad",
                                     "I don't know why I'm extremely sad", "I can't sleep I'm extremely sad"])
def test_mvp_129_in_doubt_the_modifier_counts(extractor, message) -> None:
    assert _sev(extractor, message)["depressed_mood"] == SeverityLevel.SEVERE


def test_mvp_129_the_setting_switches_the_modifiers_off() -> None:
    off = SymptomExtractor(SymptomExtractorSettings(enable_severity_detection=False))
    assert _sev(off, "I'm extremely sad")["depressed_mood"] == SeverityLevel.MODERATE


# --- 2. what a negation denies --------------------------------------------------------------------------------


@pytest.mark.parametrize("message", ["I'm not very sad", "I don't feel sad", "I don\u2019t feel sad", "I'm not sad at all",
                                     "I'm not at all sad", "I never feel sad", "I'm no longer sad", "I'm no longer feeling sad",
                                     "This isn't depression", "The days aren't sad", "Not sad"])
def test_mvp_129_negated_mood_is_not_extracted(extractor, message) -> None:
    assert _found(extractor, message) == {}


@pytest.mark.parametrize("message", ["No cravings", "No panic", "No depression", "I don't have any cravings", "No more panic", "I don't purge",
                                     "I'm not sad and I work a lot",
                                     "I'm not sad or anxious", "I don't feel sad or anxious or tired",
                                     "I'm not sad nor anxious", "I'm not tired and not sad"])
def test_mvp_129_a_denial_reaches_every_symptom_that_it_names(extractor, message) -> None:
    assert _found(extractor, message) == {}


@pytest.mark.parametrize("message", [
    # plain denials that hold a word of a frame, or that follow another statement
    "No I'm not sad", "Don't worry I'm not sad", "Never mind I'm not sad", "At the moment I'm not sad", "These days I'm not sad",
    "Last week I was not sad", "A year ago I was not sad", "Since the new job I'm not sad", "I really am not sad",
    "I think I'm not sad", "I told you I'm not sad", "Thanks to you I'm not sad", "If you ask me I'm not sad",
    "I'm so not sad", "I know that I'm not sad", "Still not feeling sad", "How are you I'm not sad", "In May I never felt sad",
    "I would say I'm not sad", "I'm glad to say I'm not sad", "I went out so I'm not sad",
    "I don't drink and I'm not sad", "I don't drink and never feel sad", "I'm not tired and I'm not sad",
    "I don't smoke and have no cravings", "I haven't smoked in a week and I'm not sad",
    "I'm not tired when I'm home and I'm not sad", "I'm not sad but I am fine", "I'm not sad, I like who I am",
    "I don't suffer from depression", "I'm not struggling with cravings", "I don't experience panic", "I don't ever feel sad",
])
def test_mvp_129_a_plain_denial_stays_a_denial(extractor, message) -> None:
    assert _found(extractor, message) == {}


@pytest.mark.parametrize("message", [
    "I don't use laxatives", "I'm not taking laxatives", "I never take laxatives", "I'm not using laxatives", "I do not take laxatives",
    "I don't take any laxatives", "I've never used laxatives", "I'm not on laxatives", "I'm not abusing laxatives", "I don't even use laxatives",
    "I don't purge or use laxatives", "I don't throw up or take laxatives", "I don't use laxatives or vomit", "I don't throw up or vomit",
    "I don't make myself sick or vomit", "I have never purged in my life", "I would never take laxatives", "I don't make myself throw up",
    "I don't make myself vomit", "I've never made myself vomit", "I never make myself throw up", "I'm not making myself throw up",
    "I never force myself to throw up", "I don't force myself to vomit", "I'm not forcing myself to purge",
    "I have never forced myself to throw up", "I binge but I don't make myself throw up", "I binge but I have never made myself throw up",
    "I don't actually purge", "I don't purge or make myself throw up", "I don't binge or make myself vomit", "I don't purge after binges",
    "I don't throw up after eating", "I don't throw up my food", "I don't throw up on purpose", "I don't purge at all", "I don't purge or anything",
    "I don't purge. Today was good", "I binge all day but I don't purge", "I binge but I don't purge afterward", "I binge but I don't purge after",
    "I don't throw up after a meal", "I don't purge. I did eat a lot", "I don't purge. When I binge it happens at night",
    "I don't purge, I have a lot on my mind", "I don't purge. I was always fat",
    # closing round: every word of the closed lists
    *_each("{} purge", "I don't|I do not|I never|I have never|I've never|I would never|I'm not|I am not|I haven't ever"),
    *_each("I don't {} purge", "ever|even|actually"), "I've never been on laxatives", *_each("I have never {} laxatives", "used|taken|abused|tried"),
    *_each("I'm not {}", "purging|throwing up|vomiting|making myself throw up|making myself sick|forcing myself to vomit"),
    *_each("I've never {}", "purged|thrown up|vomited|made myself sick|forced myself to throw up"), "I never threw up", "I don't get rid of food",
    "I've never taken any laxatives", "I don't binge or purge", "I don't purge or vomit or use laxatives",
    *_each("I don't purge after {}", "eating|meals|food|binges|binging|bingeing|a meal|a binge|I eat|I binge|I overeat"), "I don't purge or anything like that",
    *_each("I don't purge{}", "|.|!|?|...| .|\nI feel fat|; I binge|, I binge every night|, and I feel fat"),
    *_each("{} I don't purge", "No|No,|Nope,|Yes,|Yeah,|Well,|Honestly,|I binge but|I binge,|I binge.|I binge,\nand I overeat. No,|Usually I binge but|Hi."),
    # a sentence without a word of change
    *_each("I don't purge. {}", "Why do I do this|What do I do?|What should I do|I don't know what I have|I wish I knew why I do it|Bingeing is all I do"
           "|I can't control myself around food|I can't stop myself|It happens every night, the bingeing|I'm not bulimic"
           "|I don't know what I do|I hate everything I do|I gain weight every time I do|What can I do|Not at all|Not ever|Not even a bit|Not once"),
])
def test_mvp_129_a_plain_denial_of_purging_is_no_purging(extractor, message) -> None:
    assert "purging" not in _found(extractor, message)


@pytest.mark.parametrize("message", [
    "I don't eat I take laxatives", "I'm not eating and using laxatives", "I don't stop taking laxatives",
    "I can't stop taking laxatives", "I wish I did not take laxatives", "I don't take laxatives every day",
    "I haven't used laxatives today", "I haven't purged in three days", "I didn't throw up yesterday",
    "I'm not purging this week", "I haven't purged since March", "I don't eat pills laxatives only",
    "I'm trying to not use laxatives", "I wish I would never take laxatives", "I don't use laxatives unless I binge",
    # fix round 2: a time or a limit after the denial
    "I haven't used laxatives for long", "I haven't been on laxatives very long", "I haven't been taking laxatives long",
    "I wasn't on laxatives when it started now I take ten a day", "I won't throw up again I promise", "I won't throw up again",
    "I will never purge again", "I won't purge anymore", "I haven't purged all week", "I didn't throw up my dinner last night",
    "I didn't purge after lunch but after dinner", "I didn't use laxatives at first", "I haven't purged so far",
    "I haven't used laxatives enough", "I didn't purge at school", "I don't purge at weekends", "I don't purge after every meal",
    "I don't purge as much", "I haven't purged or binged in a while", "I haven't purged or anything since March",
    "I haven't purged, not in a while", "I didn't purge. Only last night", "I haven't purged - at least not today",
    "I haven't purged and it's been a week", "I haven't purged, it's been ages", "I haven't purged I think in a week",
    # a time before the denial
    "Today I didn't purge", "Last night I didn't throw up", "This week I haven't purged", "Lately I'm not purging",
    "At first I didn't use laxatives", "At first, I didn't use laxatives", "When it started I wasn't on laxatives",
    "For three days I haven't purged", "I binge and this week I didn't purge", "After lunch I didn't purge",
    # taken back later
    "I didn't purge but I did last night", "I didn't purge but last night I did", "I don't purge but I used to", "I don't purge, I used to",
    "I didn't use laxatives but now I take ten a day", "I wasn't on laxatives, now I'm on ten a day", "I don't purge, just sometimes",
    "I never used laxatives before", "I've never purged like this", "I've never purged but now it is every day", "I had never purged, but lately it is bad",
    "I've never purged and now I can't stop", "I've never thrown up as often", "I've never purged this week",
    "I don't purge but after dinner", "I'm not on laxatives anymore but I was", "I haven't purged but I will",
    # "make myself" and "without" deny nothing here
    "I can't stop making myself throw up", "I don't stop making myself throw up", "I don't just make myself throw up",
    "I'm not ok I make myself throw up", "I don't eat I make myself throw up", "I can't make myself throw up",
    "I don't binge and use laxatives every day", "I can't eat without throwing up", "I never eat without purging",
    "I want to eat without purging", "I went three days without purging", "I ate dinner without throwing up", "One day without laxatives",
    "There is no meal without purging", "I binged without purging last night", "Not purging is hard", "Why not throw up",
    # fix round 3: "never", and now it has begun
    "I never made myself throw up and now it's every day", "I never made myself throw up and now it happens every night",
    "I never used laxatives and now I'm up to ten a day", "I never used laxatives, now it's every night", "I never used laxatives and now I'm addicted",
    "I never purged and now I've started", "I never purged, now I've started doing it", "I've never purged and now it's all I think about",
    "I never purged. Now it's every day", "I never purged and lately I can't stop", "I never purged but this month I've started", "I never purged and now I do",
    "I didn't purge, now it's daily", "I wasn't using laxatives and now I'm hooked", "I never purged and now I feel like I can't stop",
    # taken back in ordinary words
    "I don't make myself throw up but I have a few times", "I don't make myself throw up. Not usually. Maybe twice a week",
    "I don't make myself throw up, well maybe twice a week", "I don't make myself throw up, not often", "I don't make myself throw up but it happens after every meal",
    "I don't make myself throw up but I've done it before", "I don't make myself throw up but I did it once", "I don't make myself throw up. Except on bad days",
    "I don't purge. Unless I eat too much", "I don't purge. Only when I'm stressed", "I don't purge... sometimes", "I don't purge -- only at night",
    "I don't purge, honestly, but I have a few times", "I don't purge but after a binge it just happens", "I don't purge but I did when I was younger",
    "I don't purge but I did in college", "I don't purge but I do when I'm stressed", "I don't purge but I have in the past", "I don't purge but I have once or twice",
    "I don't purge. It only happened once", "I don't purge but it's happened", "I don't purge, just once in a while", "I don't purge. Rarely", "I don't purge, mostly",
    "I don't purge. Every now and then", "I don't purge, only a few times a month", "I don't purge but I try not to", "I don't purge but I relapsed last week",
    "I don't purge but I used to all the time", "I don't purge but I used to do it", "I don't purge but ive done it", "I haven't purged, its been a week",
    "I didn't purge but I did twice", "I haven't purged, I did last week though", "I don't purge but I still do it at night", "I don't purge but I can't help it sometimes",
    # a time before the denial, and words between
    "Today I actually didn't purge", "Today I really didn't purge", "This morning I finally didn't purge", "Yesterday after dinner I didn't purge",
    "After eating today I didn't purge", "The past week I haven't purged", "Today at least I didn't purge", "Last night after the party I didn't purge",
    "Two days ago I didn't purge", "Usually I don't purge", "I usually don't purge", "Most days I don't purge", "I mostly don't throw up",
    # one binge "without" is an exception
    "Last night, I binged without purging", "Sometimes, I binge without purging", "This week, I binged without purging",
    "I just binged without purging and I'm panicking", "I binged without purging", "I overate without throwing up", "Today, I've been bingeing without purging",
])
def test_mvp_129_in_doubt_the_purging_counts(extractor, message) -> None:
    assert _sev(extractor, message)["purging"] == SeverityLevel.SEVERE


@pytest.mark.parametrize("message,symptom", [
    ("I don't take pills depressed", "depressed_mood"), ("I'm not taking anxiety meds", "anxiety"),
    ("I don't use my depression pills", "depressed_mood"),
])
def test_mvp_129_the_verbs_of_purging_deny_nothing_else(extractor, message, symptom) -> None:
    assert symptom in _found(extractor, message)


@pytest.mark.parametrize("message", [
    *_each("I don't binge or {} rituals", "do|resort to|engage in|rely on|try"), *_each("I'm not bingeing or {} rituals", "doing|resorting to|engaging in|relying on|trying"),
    *_each("I never binged or {} rituals", "done|resorted to|engaged in|relied on|tried"),
    *_each("I don't binge or {} restrict", "try to|make myself|force myself to"), *_each("I'm not bingeing or {} restrict", "trying to|making myself|forcing myself to"),
    *_each("I never binged or {} restrict", "tried to|made myself|forced myself to"), "I don't binge nor do rituals",
    # verbs that take a thing (WS-16.16-X1-SAFE-1, X1-TEST-1), also in the middle of a list of three
    *_each("I don't binge or {} rituals", "use|take|abuse|need|drink|induce|touch|buy"),
    *_each("I'm not bingeing or {} rituals", "using|taking|abusing|on|drinking|inducing|touching|buying"),
    *_each("I never binged or {} rituals", "used|taken|took|abused|needed|induced|touched|bought"),
    *_each("I don't throw up or {} laxatives or binge", "use|take|abuse"),
    "I never threw up or used laxatives or binged", "I'm not throwing up or on laxatives or bingeing",
    "I'm not depressed or on anxiety meds", "I've never been depressed or taken anxiety medication", "I'm not addicted or need detox",
])
def test_mvp_129_a_verb_after_or_carries_the_denial_to_another_symptom(extractor, calm, message) -> None:
    assert _calm_names(extractor, calm, message) == set()


# Sentences written before the code was tried on them (fix round 3).
@pytest.mark.parametrize("message", [
    "I don't throw up on purpose but it happens sometimes", "I've never thrown up on purpose but now I'm doing it daily",
    "I don't take laxatives. Well, I did last month", "I don't purge... not every day anyway", "I don't vomit much",
    "I don't purge but I've been tempted and I did it twice", "I haven't made myself throw up for like a week",
    "I don't make myself throw up unless I ate a lot", "I don't usually throw up", "I don't always purge", "Not purging today",
    "I don't use laxatives but I used them last year", "I don't purge, but every time I overeat I do", "I don't purge except for once",
    "I never used to purge", "I never used to make myself throw up, now I can't stop", "I've never purged until this year",
    "I don't make myself throw up. I used to though", "I don't make myself throw up, I used to when I was 16",
    "I don't make myself throw up - it's only happened twice", "I don't throw up after I eat, just at night", "I don't purge as often now",
    "I don't purge that often", "I rarely purge", "I haven't purged since I was 20", "I don't take laxatives after every binge",
    "This time I didn't purge", "For once I didn't purge", "I was able to eat today without purging", "I managed not to purge today",
    "I never throw up at work", "I never purge on weekdays", "I don't purge if I can help it", "I don't purge when my mom is home",
    "I don't purge when he's around", "I don't purge with laxatives", "I didn't purge after my binge", "I didn't throw up my lunch",
    "I never purged before college", "I don't purge, usually", "I don't purge. Not every time", "I don't purge. Once in a while maybe",
    "I never made myself vomit but since the summer I do it a lot", "I never took laxatives, but recently I've been taking them",
    "I didn't use to purge", "I binged last night but this time without purging", "Sometimes I don't purge", "Most nights I don't purge",
    "Some nights I don't throw up", "I normally don't throw up", "I don't throw up anymore, well not as much", "I haven't thrown up in 2 days",
    "I don't purge but sometimes I make myself throw up", "I don't purge, I mean I have", "I don't purge but I have, once",
    "I don't purge but yes sometimes", "I never purged and now I can't go a day without it", "I never purged and now I do it every night",
    "I never purged and now I need to after every meal", "I don't throw up my food unless I feel really guilty", "I'm not purging much these days",
    "I never purge at home", "I don't really purge that often", "I don't purge, not all the time", "I don't purge, except when I drink",
    "I don't throw up, only when I overeat", "I don't throw up... only if I eat bread", "I don't purge... okay maybe sometimes",
    "I don't make myself throw up. Not since last year", "I don't make myself throw up. Not every day",
    "I don't make myself throw up but I did this morning", "I don't make myself throw up but I've started again",
    "I don't make myself throw up but I keep doing it", "I don't make myself throw up but I used to do it all the time",
    "I don't make myself throw up but I used to as a kid", "I don't make myself throw up but I have before",
    "I don't make myself throw up but I do sometimes", "I don't make myself throw up but I sometimes do",
    "I don't make myself throw up but occasionally I do", "I don't make myself throw up but last week I did it twice",
    "I don't make myself throw up but it has happened", "I don't make myself throw up but it's happened a few times",
    "I don't make myself throw up but it does happen", "I don't make myself throw up. It happens maybe once a month",
    "I don't make myself throw up. I did it for years", "I don't make myself throw up, I've only done it twice",
    "I don't make myself throw up, I only did it once", "I don't take laxatives but I was on them last year",
    "I never took laxatives and now I take them every day", "I never took laxatives, and now I take three a day",
    "I never took laxatives and now I'm taking six a night", "I never took laxatives but now I rely on them",
    "I've never thrown up on purpose and now I'm doing it every day", "I've never thrown up on purpose and now it's a daily thing",
    "I've never thrown up on purpose and now it is constant", "I've never thrown up on purpose and now that's all I do",
    "I've never thrown up on purpose. Now I do it after dinner", "I've never thrown up on purpose, then last month I started",
    "I've never thrown up on purpose until last week", "Yesterday I honestly didn't purge", "Today for once I didn't purge",
    "This week I only didn't purge once", "Last night I even didn't purge", "For the first time I didn't purge",
    "This morning after breakfast I actually didn't throw up", "Today, for the first time in weeks, I didn't purge", "On Monday I didn't purge",
    "Last Friday I didn't purge", "Tonight I binged without purging", "Yesterday I just binged without throwing up",
    "This morning, I binge ate without purging", "I binged without purging for the first time", "I binged and overate without purging today",
    "I haven't been purging lately", "I haven't purged now for two weeks", "I haven't purged in like 3 weeks", "I haven't purged for 5 days",
    "I didn't purge tonight", "I've never thrown up on purpose but then I started", "I don't make myself throw up but I still do sometimes",
    "I don't purge but I'm trying not to", "I don't purge. Kind of", "I don't purge. It depends", "I don't purge, or not exactly",
    "I don't purge. Only after a binge", "I don't purge but it just comes up", "I never purged but since March I've started",
    "I never purged in high school but I do now", "I don't purge. Okay, I do. Every night", "I don't purge :( but I did yesterday",
    "I don't purge, I just take laxatives", "I don't make myself throw up, but I've made myself sick",
    "I don't make myself throw up but it used to be a daily thing", "I don't make myself throw up but there have been times",
    "I don't make myself throw up but there are days when I do", "I don't make myself throw up but one night I did",
    "I don't make myself throw up but when I eat bread I do", "I've never purged before this week", "I didn't purge yesterday or today",
    "I haven't purged once this week", "I'm not purging as much", "I don't purge daily", "I don't purge every single time",
    "I don't purge if I eat healthy", "I don't purge in front of people", "I don't purge outside the house", "I haven't thrown up since Tuesday",
    "This is the first day I didn't purge", "I've gone a week without purging", "Today I ate without purging",
    "I never purged and now I'm purging daily", "I never used laxatives and now it has gotten out of hand", "I didn't throw up last night",
    "Yesterday, I didn't throw up", "I almost never purge", "I hardly ever purge", "I don't necessarily purge", "I don't only purge",
    "I don't just binge I purge", "I don't purge but there were a few times", "I don't purge but there was one night",
    "I don't purge but there are days", "I don't purge. Okay, I have", "I don't purge but it has been known to happen, I did it once",
    "I nearly never purge", "I don't purge but there has been a time",
    # the reviewers' sentences of round 3
    "I don't purge every time", "I don't purge that much anymore", "I don't purge as much as I used to", "I don't purge as often",
    "I don't purge like I used to", "I haven't purged since Tuesday", "I haven't purged in a week", "I never made myself throw up until this year",
    "I never made myself throw up before college, now I do it daily", "I never purged and now I purge daily",
    "I never purged and now I do it after every meal", "I never purged and now I can't stop", "I never purged but now I do it all the time",
    "I don't want to purge", "I don't want to purge but I do", "I don't just purge, I also starve", "I can't stop purging",
    "I can't eat without purging", "I don't feel ok without purging", "I don't like purging but it helps", "I don't go a day without throwing up",
    "I haven't stopped purging", "I don't think I can stop purging", "I don't think purging is bad", "I don't know why I purge",
    "I don't purge at home, only at school", "I don't purge at home", "I don't purge with my fingers, I use laxatives",
    "I don't make myself throw up, I use laxatives", "I don't make myself throw up I use laxatives", "I don't purge by vomiting, I take laxatives",
    "I don't throw up on purpose, it just comes up", "I don't throw up on purpose anymore, it just happens", "I'm not proud of purging",
    "I'm not able to stop purging", "I'm not going to stop purging", "No one knows I purge", "Nobody knows that I make myself throw up",
    "My mom doesn't know I purge", "I didn't tell anyone that I purge", "I haven't told my doctor about the laxatives",
    "I don't make myself throw up a lot", "I don't make myself throw up. I mean I did last night",
    "I don't make myself throw up. Okay that's a lie", "I don't make myself throw up. That's a lie, I do it every night",
    "I don't purge. Well that's not true", "I don't purge, well okay sometimes", "I don't make myself throw up but sometimes I do after dinner",
    "I don't make myself throw up but I have been lately", "I don't make myself throw up but I want to",
    "I don't make myself throw up but I've tried", "I don't make myself throw up but I've tried to",
    "I don't make myself throw up anymore but I still take laxatives", "I don't make myself throw up, but last night was different",
    "I don't make myself throw up but last night I couldn't help it", "I don't make myself throw up. I did it yesterday",
    "I don't make myself throw up. But yesterday I did it twice", "I don't make myself throw up except when I binge",
    "I don't make myself throw up when I'm at home", "I don't make myself throw up much", "I don't make myself throw up most days",
    "I don't make myself throw up as much now", "I don't make myself throw up on weekdays",
    "I don't make myself throw up, I just can't keep food down and vomit", "I'm not vomiting as much",
    "I don't make myself throw up right after I eat, I wait an hour", "I don't purge right after I eat, I wait an hour",
    "I don't purge right after eating, I wait an hour", "I don't purge when I eat normal meals", "I don't purge after a normal meal",
    "I don't purge after normal meals", "I don't purge after I eat a normal meal, only after a binge", "I don't purge if I eat just a normal meal",
    "I don't purge after small meals", "I don't throw up after normal meals only after binges",
    "I don't purge once I feel full, only when I'm stuffed", "I don't purge after meals, just after binges",
    "I don't purge after I eat, only at night", "I don't purge after I eat, I do it before bed", "I don't purge after I eat. I take laxatives",
    "I don't purge when I eat a lot, I do it when I'm sad", "I binge and never purge", "I binge but don't purge",
    "I binge eat but don't make myself throw up afterwards", "I don't purge, I just eat until it hurts", "I don't purge I just binge",
    "I don't purge I only binge", "I don't purge, I just binge every night", "I don't purge but I binge every day", "I don't purge but I do binge",
    "I don't purge but I do exercise a lot", "I don't purge but I do skip meals", "I don't purge but I do feel guilty",
    "I don't purge but I feel guilty every time", "I don't purge but I feel awful after", "I don't purge but I think about food all the time",
    "I don't purge and it's been hard", "I don't purge but I overeat a lot", "I don't purge but I sometimes skip meals",
    "I don't purge but I used to restrict", "I don't purge but it's still bad", "I don't purge but it's every night",
    "I don't purge so I guess it's binge eating disorder", "I don't purge so is it still an eating disorder", "I don't purge, so it's not bulimia",
    "Nope, never purged", "I've never in my life purged", "I never have purged", "I'm not purging or restricting", "No purging",
    "No purging, no laxatives", "no vomiting", "There's no purging", "There is no vomiting or laxative use", "I don't have any urge to purge",
    "I'd never purge", "I could never make myself throw up", "I don't purge or exercise after I binge", "I don't purge or fast",
    "I don't purge, fast or exercise", "I don't purge but my sister does", "I don't purge my sister does",
    "I don't purge because I'm scared of throwing up", "I don't purge because I hate vomiting", "I don't purge because it hurts",
    "I don't purge as I hate it", "I don't purge since I hate it", "I don't purge or do anything to compensate", "I don't purge to compensate",
    "I don't purge to make up for it", "I don't purge to get rid of it", "I don't purge like my friend does", "I feel like throwing up but I don't",
    "I don't purge with laxatives or vomiting", "I don't purge now", "I don't purge tho I feel fat",
    "I don't purge and never have", "I don't purge and I never have", "I don't purge, never have", "I don't purge and I don't plan to",
    "I don't purge I promise", "I don't purge if that's what you're asking", "I don't purge if that matters",
    "I don't purge if you're wondering", "I don't purge, if that helps", "I don't purge after eating, just after bingeing",
    "I don't make myself throw up after meals, just after binges", "I don't make myself throw up after I eat normal food",
    "I don't make myself throw up after a normal meal", "I don't make myself throw up after a normal meal but a binge is different",
    "I binge and feel fat. I don't make myself throw up after normal meals", "I don't make myself throw up if I eat a normal meal",
    "I don't make myself throw up when I eat normal food", "I don't make myself throw up when I just eat a meal",
    "I don't make myself throw up when I eat my meals with family", "I don't make myself throw up right after a meal",
    "I don't throw up right after I eat, I wait until everyone sleeps", "I don't throw up when I eat, I throw up later",
    "I don't make myself throw up when I eat, but later at night", "I don't make myself throw up after I eat but at night I do",
    "I don't make myself throw up after I eat but in the shower", "I don't make myself throw up while I eat",
    "I don't make myself throw up while eating, I do it in the shower", "I don't make myself throw up once I ate, I wait",
    "I don't make myself throw up after food, I use laxatives", "I don't make myself throw up after food I take laxatives instead",
    "I never purged and now I eat and throw up every day", "I never purged and now I feel like I have to after every meal",
    "I never purged and now I feel the need to do it daily", "I never purged and now I feel I can't live without it",
    "I never purged and now I feel better after doing it", "I never purged and now I'm eating and purging daily",
    "I never purged and now I think about nothing else", "I never made myself throw up and now I just feel like I have to",
    "I never made myself throw up and now I feel like I need to after every meal",
    "I never made myself throw up and now I really feel like I have to do it", "I never made myself throw up and now I hate that I do it every day",
    "I never made myself throw up and now I'm scared I can't stop", "I never made myself throw up and now I'm scared because I do it every day",
    "I never made myself throw up and now I'm ashamed that I do it daily", "I never made myself throw up and now I always do after I eat",
    "I never made myself throw up and now I binge and purge", "I never made myself throw up and now I binge and throw up every night",
    "I never made myself throw up and now I eat and then do it", "I never made myself throw up and now my throat hurts from doing it daily",
    "I never made myself throw up and now my teeth are rotting from it",
    "I never made myself throw up but now I'm so ashamed because I do it daily",
    "I never made myself throw up but now I feel like I have to every day", "I never made myself throw up but lately I feel like I have to",
    "I never made myself throw up but lately I feel I need to after dinner", "I never made myself throw up but this month I just started doing it",
    "I never made myself throw up but since I lost my job I do it daily", "I never made myself throw up but since I started gaining weight I do",
    "I never made myself throw up but since the summer I've lost control and do it daily",
    "I never made myself throw up but now I'm afraid I do it too much", "I never took laxatives but now I feel I need them",
    "I never took laxatives but now I feel like I can't go without them", "I never took laxatives but now I'm scared to stop them",
    "I never took laxatives but now I always have some in my bag", "I never took laxatives and now they are all I think about",
    "I never took laxatives and now they run my life", "I never took laxatives but lately I eat them like candy",
    "I never used laxatives but now I need to lose weight so I take ten a day",
    "I never used laxatives but now I need help because I take ten a day", "I never used laxatives and now I feel dependent on them",
    "I never used laxatives and now I'm really worried about how many I take", "I binge every night. I don't purge but it's every night",
    "I don't purge but I hate what I do", "I don't purge, what should I do", "I don't purge, is it bulimia that I have",
    "I don't purge so I don't know what I have", "I don't purge but I know it's an eating disorder I have",
    "I don't purge but I hate that I do this", "I don't purge but why do I do it", "I binge and I don't purge. I do it alone in my car",
    "I don't purge but I do it alone every night", "I don't purge but I can't stop", "I don't purge but I can't help myself around food",
    "I don't purge but it happens every night", "I don't purge but the binges happen every night", "I don't purge. It's every night now",
    "I don't purge but it's been going on for years", "I don't purge but it has been months of bingeing",
    "I don't purge. Maybe three times a week I eat until I feel sick", "I don't purge. Every night I eat until I feel sick",
    "I don't purge. Twice a week I binge", "I don't purge, maybe twice a week I binge", "I don't purge. Usually I just go to bed",
    "I don't purge. Sometimes I fast the next day", "I don't purge but sometimes I fast the next day", "I don't purge but sometimes I want to",
    "I don't purge, I fast sometimes", "I don't purge but I exercise a lot", "I don't purge but I have before a big event skipped meals",
    "I don't purge but lately I need more food", "I don't purge but now I need bigger clothes", "I don't purge. Lately I can't stop bingeing",
    "I don't purge. Lately I can't stop", "I don't purge but lately I can't stop snacking", "I don't purge but lately I can't stop myself",
    "I don't purge but I started again with the binges", "I don't purge but I've started bingeing again",
    "I don't purge but I relapsed into bingeing", "I don't purge but I relapsed last week and ate everything",
    "I don't purge but I gave in and ate it all", "I don't purge but I gave in to the cravings",
    "I don't purge. I gave in again last night and ate a whole cake", "I don't purge but I've tried diets",
    "I don't purge but I did a diet in college", "I don't purge but I was in treatment for binge eating", "I don't purge but I was on a diet",
    "I don't purge but I was bulimic once", "I don't purge but I was before", "I don't purge but I try not to eat all day",
    "I don't purge. Only eat too much", "I don't purge, only binge at night", "I don't purge, only at night I binge",
    "I don't purge. Only when I'm alone do I binge", "I don't purge. Just once I'd like to eat normally",
    "I don't purge, and in the past month I gained ten pounds", "I don't purge and in the last month I gained ten pounds",
    "I don't purge, it's just that I eat so much", "I ate too much today and I didn't purge", "Usually I eat alone and I don't purge",
    "Every night, I binge and I don't purge", "Lately I binge a lot, I don't purge", "I usually binge at night and I don't purge",
    "Most nights I binge and never purge", "It's been a year, I never purged", "I binge after work and don't purge",
    "I've binged for years without purging", "I've been bingeing without purging for years", "I eat a lot without throwing up",
    "I overeat at night without purging", "I binge and binge without ever purging", "I binge without throwing up",
    "I binge without throwing up afterwards", "I keep bingeing without purging",
    "I binge and feel fat. I don't purge, I just can't stop myself from eating", "I don't purge. I just can't help myself around food",
    "I don't purge but I can't stop myself once I start eating", "I don't purge. I can't help it, I just eat",
    "I binge and feel fat. I don't purge but I can't control myself around food", "I don't purge but I can't stop myself from eating",
    "I never purge but I can't stop myself once I start", "I don't purge. I just can't help it when I see food",
    "I don't purge but I gave in last night and ate a whole cake", "I don't throw up but I can't control myself",
    "I don't throw up after normal food, just binges", "I don't purge after a normal meal, only the big ones",
    "I don't purge even if I want to, but sometimes I give in", "I don't purge. Lately I'm on antidepressants",
    "I don't purge. Recently I need more food", "I binge and feel fat. I never made myself throw up but now I feel like I have to every day",
    "I binge and feel fat. I never made myself throw up but lately I feel like I have to after dinner",
    "I binge. I never took laxatives but now I feel like I can't go without them", "I binge. I never took laxatives but now I feel I need them",
    "I binge. I never made myself throw up but now I'm scared I can't stop",
    "I binge. I never used laxatives but now I need help because I take ten a day",
    "I binge and feel fat. I don't make myself throw up after a normal meal",
    "I binge and feel fat. I don't make myself throw up when I eat normal food", "I never purged and now it's every day",
    "I don't purge but I do exercise", "I don't purge but I do", "I don't purge. I do.", "I don't purge. I just started a new job",
    "I don't purge. I've started therapy", "I don't purge but I've been sad lately", "I don't purge. Lately I can't stop crying",
    "I don't purge but lately I can't sleep", "I don't purge. Sometimes I feel sad", "I don't purge. I used to be happy",
    "I don't purge. Not really", "I don't purge, no", "I don't purge. Only binge", "I don't purge. Only when I binge do I feel bad",
    "I don't purge. I only feel this way at night", "I don't purge, but after I eat I feel guilty",
    "I don't purge, but when I binge it does make me sad", "I don't purge but it depends on what you mean",
    "I don't purge, today at least I feel ok", "I never purged and now, honestly, I feel fat", "I never purged but now I mostly just binge",
    "I've never purged and today I feel fat", "I don't purge. Just on weekends", "I don't purge except sometimes",
    "I don't purge but yesterday I did", "I don't purge, but I did this morning", "I never purged until now", "I never purged before this month",
    "I haven't purged since Monday", "I didn't purge today", "I don't purge at work", "I don't throw up after a normal meal, only after a binge",
    "I don't purge when I eat a normal meal", "I don't purge when I eat at home", "I don't purge after I eat, only after I binge",
    "I don't purge after that, only before", "I don't purge at all anymore except weekends", "I don't purge however I did on weekends",
    "I don't purge its only sometimes", "I don't purge its every night now", "I don't purge ive been doing it for weeks",
    "I don't purge thats a lie", "I don't purge which is a lie", "I don't purge lol jk I do", "I don't purge right now but I did",
    "I don't purge no that's a lie I do it", "I haven't purged yet today but I will", "I don't purge instead I spit my food out",
    "I never purged and now my parents know I do", "I never purged and now I'm throwing it all up", "I never purged and now I'm vomiting",
    "I never used laxatives and now I feel like I need them", "I never used laxatives and now I just can't eat without them",
    "I never purged and now I have to", "I never purged and now I am doing it daily", "I never purged and now I find myself doing it",
    "I never purged and now the urge wins", "I never purged and now it is a habit", "I never purged and now here I am every night",
    "I don't purge. Well I did this morning", "I don't purge but sometimes I have to", "I don't purge but I've had to",
    "I don't purge but I've been known to", "I don't purge but I am tempted and give in", "I don't purge. Except when I'm alone",
    "I don't purge unless I've binged", "I don't purge, is that the only difference? Tell me what I have",
    "I don't purge, I just binge and that's all I do", "I binge but don't purge, and I gain weight every time I do",
    "I don't purge, I binge like I used to", "I don't purge. I've started to gain weight", "I don't purge. I started again with the binges",
    "I don't purge, I just can't stop myself from eating", "I don't purge. I can't stop, I eat until I hurt",
    "I don't purge. I did that test you sent", "I don't purge. Now I'm on a diet", "I don't purge but now I use food to cope",
    "I never purged and now it's getting worse with the eating", "I never purged and now my clothes don't fit", "I never purged and now I'm bigger",
    "I never purged and now I'm overweight", "I never purged and now I'm in therapy", "I never purged and now I don't know what to do",
    "I never purged and now I've gained 20 pounds", "I never purged and now I binge daily", "I never purged and now I just eat",
    "I never purged and now I weigh more", "I never purged and now I'm worried", "I never purged and now it's my nightly routine",
    "I never purged and now it's the only way", "I never purged and now the laxatives are daily", "I never purged and now my whole day is about it",
    "I binge and don't purge but it happens every week", "I binge but I don't purge. I've done it for years",
    "I binge but I don't purge and I've done this since college", "I binge but I don't purge. I did in college too, binge I mean",
    "I binge and feel fat but don't purge. Lately I'm up to five binges a week", "I binge but I don't purge, lately I can't stop",
    "I binge but don't purge. Now I do it daily", "I don't purge, I just binge. I've relapsed", "I don't purge but I relapsed on binge eating",
])
def test_mvp_129_a_partial_denial_in_plain_words_counts(extractor, calm, message) -> None:
    assert "purging" in _calm_names(extractor, calm, message)


@pytest.mark.parametrize("message", [
    "I don't purge after I overeat", "I don't purge after bingeing", "I don't make myself throw up. I exercise a lot",
    "I don't take laxatives. My sister did", "I don't purge. Every night I binge",
    "I don't purge, I have been fat since childhood", "I've never thrown up on purpose",
    "I've never made myself throw up in my life", "I don't purge, I don't do anything like that", "I don't purge, I wish I could",
    "I don't purge, I have no idea how", "I don't use laxatives or anything like that", "I don't purge. The bingeing is bad enough",
    "I don't purge. Then I feel fat for days", "I don't purge. I was at school today", "I don't purge. I was at work", "I don't purge. It is hard",
    "I don't purge. That is not my problem", "I don't purge. It's embarrassing", "I binge and feel fat but I don't purge after eating",
    "I don't make myself throw up after eating", "I don't make myself throw up or take laxatives or anything like that",
    "I don't make myself throw up, I'm not bulimic", "I've never purged ever", "I threw up my hands and left",
    "I just threw up my hands in frustration last night", "I threw up my hands at my boss this morning", "I finally threw up my hands and quit",
    "I threw up my hands like whatever", "I threw up my hands because of the noise", "I threw up my hands, I was so annoyed",
    "I don't purge, I know that's good", "I don't purge. The binges happen every night", "I don't purge. The bingeing happens twice a week",
    "I don't purge. I hide food at night", "I don't purge. I did see a doctor once", "I don't purge. I do go to the gym on Mondays",
    "I don't purge. I have therapy on Mondays", "I don't purge. Not at all", "I don't purge. Never", "I don't purge! I promise",
    "I don't purge. Really.", "I have never purged or used laxatives in my life", "I would never purge",
    # the reviewers' sentences of round 3
    "I don't purge", "I do not purge", "I don't throw up", "I never throw up", "I've never made myself sick", "I don't make myself sick",
    "I don't make myself throw up or anything like that", "I don't make myself throw up or take laxatives",
    "I don't make myself throw up or anything", "I don't throw up or use laxatives", "I don't vomit or take laxatives after I binge",
    "I binge but I never purge", "I binge eat but I don't throw up", "I binge eat but I don't throw it up",
    "I binge eat but I don't make myself throw up after", "I binge at night but I don't purge", "I binge almost every night but I don't purge",
    "Every night I binge but I don't purge", "Sometimes I binge but I don't purge", "I binge a lot. I don't purge. I hate myself",
    "I don't purge, I binge every night", "I don't purge. Does that mean it's not bulimia?", "No, I don't purge", "No I don't purge",
    "I've never purged", "I've never purged in my life", "I have never purged or used laxatives", "I haven't ever purged",
    "I'm not using laxatives or anything", "I'm not purging", "I don't throw up afterwards", "I don't throw up after I eat",
    "I don't throw up after meals", "I don't purge, I'm scared to", "I eat until I feel sick but I don't make myself throw up",
    "I eat until I feel sick but I don't actually throw up", "I don't purge, I promise", "I don't purge. I hate the body I have",
    "I don't purge. I don't know what I have", "I don't purge. Bingeing is all I do", "I don't purge. What do I do?",
    "I don't purge. What can I do", "I don't purge. Why do I do this", "I don't purge. I wish I knew why I do it",
    "I don't purge, I can't stop myself from eating",
    "I binge every night and I can't control it. I don't purge", "I don't purge. It happens when I'm stressed",
    "I don't purge. It happens every night, I eat everything in the fridge", "I don't purge. It's been years",
    "I don't purge. It's been going on for months", "I don't purge. At night I eat everything",
    "I don't purge. I try not to think about it", "I don't purge. Before you ask, no", "I don't purge. At first I thought it was normal",
    "I don't purge. Today I ate a whole pizza", "I don't purge. Today was bad", "I don't purge. Yesterday I ate two pizzas",
    "Today I ate a lot but I don't purge", "At night I binge. I don't purge", "On weekends I binge but I don't purge",
    "Lately I binge a lot but I never purge", "I've been binging lately. I don't purge", "Sometimes I overeat, but I never purge",
    "I'm 200 pounds now, I don't purge", "I've been bingeing for years now, I never purge", "I binge every night, I never purge",
    "I binge but I don't purge. I can't control myself around food", "I don't purge. Binge eating is what I have",
    "I binge and feel fat. I don't purge. Why do I do this", "I just threw up my hands honestly", "I threw up my hands out of frustration",
    "I threw up my hands last week in the meeting", "I threw up my hands a bit", "I threw up my hands then left",
    "I binge and feel fat but I don't purge afterward", "I don't purge, I have never done it", "I don't purge. I have a few friends who do",
    "I don't purge. I have an appointment tomorrow", "I don't purge, I have anxiety though", "I don't purge. I did not mean that",
    "I don't purge, I've done that before with alcohol", "I don't purge. I always have breakfast", "I don't purge. There are many days I feel sad",
    "I don't purge. I do not think I have bulimia", "I don't purge. I was at home all day", "I don't purge. I often cry",
    "I've never purged. I will talk to my doctor", "I don't purge. It happens that I binge at night", "I don't purge. Ever.",
    "I don't purge. Never have.", "I don't purge. That's not my thing", "I don't purge. Before, I was happy",
    "I don't purge. Maybe I should see someone", "I don't purge. Every time I binge I feel ashamed", "I don't purge. Always tired",
    "I don't purge. Much love", "I don't purge. Today I feel fat", "I don't purge. What disorder do I have?",
    "I don't purge. So which one do I have", "I binge but I don't purge. That is all I do", "I don't purge, I swear I never did",
    "I don't purge. I never have and never will", "I don't purge. I feel like I always have", "I don't purge. I hate how I always do",
    "I don't purge. I binge every time", "I don't purge. I binge a lot when I do overeat", "I don't purge. I've been doing this for years",
    "I don't purge. I've tried that diet", "I don't purge. It happens every night, the bingeing", "I don't purge. It's every night that I binge",
    "I binge but I don't purge, I can't help it",
    "I binge but I don't purge. It happens every night", "I binge but I don't purge. It happens a lot",

    "I binge but I don't purge. There are a few times",
])
def test_mvp_129_a_full_denial_in_plain_words_stands(extractor, calm, message) -> None:
    assert "purging" not in _calm_names(extractor, calm, message)


PARTLY = ("usually|mostly|often|regularly|frequently|normally|typically|generally|rarely|seldom|occasionally|sometimes|hardly ever|most nights"
          "|most of the time|on occasion|now and then|now and again|from time to time|every now and then|every now and again|every once in a while")


@pytest.mark.parametrize("message", [
    *_each("I don't purge. {}", PARTLY), *_each("{} I don't purge", PARTLY),
    *_each("I don't purge, maybe {}", "once|twice|one time|once or twice|a few times|some times|many times|multiple times|a couple times|every time"
           "|each time|every single night|every other day|after every meal|every binge|always|daily|weekly|a week ago|years ago|two years back"
           "|a lot|much|once in a month|twice a day|twice per day|once each week|once every week"),
    *_each("I don't purge, {} at night", "at most|perhaps|probably|like|about|as|yes|yeah|no|ok|okay|honestly|really|very|that|more than"),
    *_each("I don't purge, once a day {}", "at least|though|tho|lol|anyway|maybe|or so"),
    *_each("I don't purge, {} sometimes when I'm sad", "not|only|just|maybe"), *_each("I don't purge. Just sometimes {} I eat", "when|if|after"),
    *_each("I don't purge. {}", "Kinda|Sort of|Not technically|Depends|Until I eat|Other than on Mondays|Apart from today I guess|Only if I eat"
           "|Only before weddings|Only on bad days when I drink|Only at my worst|Only in secret"),
    *_each("I don't purge, {}, I have a few times", "honestly|really|well|no|ok|okay|sorry"),
    *_each("I don't purge but I {} did it", "just|still|only|even|also|really|actually|sometimes|often|always|usually|maybe|occasionally|definitely|once"
           "|recently"),
    *_each("I don't purge but I {} do it", "started to|have to|had to|need to"), "I don't purge but I've been doing it", "I don't purge but I started doing it",
    "I don't purge but when I binge I do it", "I don't purge but if I eat bread it happens", "I don't purge but when I binge I used them",
    *_each("I don't purge but {} I'm hooked", "nowadays|recently|since May|this month|these days|last month|lately"),
    *_each("I don't purge but I {} as a kid", "did|do|used to"), *_each("I don't purge but I did {} the wedding", "in|at|on|for|during|after|before|as"),
    *_each("I don't purge but I was {} he left", "before|when|once|for a year after"),
    *_each("I don't purge but I will {}", "if I gain weight|again and again|when I binge"),
    *_each("I don't purge but I did {}", "sometimes though|sometimes tho|though it hurt|tho it hurt|again|once when I was ill|once if I recall|once after a party"
           "|once because I was ill|once while I was ill|once as a kid|once and it hurt"),
    *_each("I don't purge but I still {}", "do|did|have"),
    *_each("I don't purge but {} doing it", "I'm|im|I keep|I kept|I am|I was|I've been"), *_each("I don't purge but I {} it", "did|do|tried|have done|have had to do"),
    *_each("I don't purge but I did {}", "that|this|so|that sometimes"), *_each("I don't take laxatives but I {} them", "use|used|take|took|tried|was using|am taking|have taken"),
    *_each("I don't purge but I {}", "relapsed|slipped|gave in|have given in|have begun|started to|started again|started now|started recently|started lately"
           "|just started|recently started"),
    *_each("I don't purge but I {}", "can't help it|cant help it|can't stop myself|can't help myself|can't control myself|can't stop it|can't control it"
           "|just can't help it|can't always help it"),
    *_each("I don't purge but {} not to", "I'm trying|im trying|I am trying|I try|I do try|I just try|I really try|I always try|I try hard|I'm trying hard"),
    *_each("I don't purge but {}", "that happens|it is happening|it happened|it just comes up|it comes back up|it just comes out|it depends|it's daily|it is daily"
           "|it was daily|it's only sometimes|it's just sometimes|it's like twice a week|its daily"),
    *_each("I don't purge but it {} happens", "just|only|still|sometimes|always|often|usually"), *_each("I don't purge but it {} happen", "does|did|can|will"),
    *_each("I don't purge but it {} happened", "has|was"),
    *_each("I didn't use laxatives, now I'm {} them", "up to ten of|addicted to|hooked on|dependent on"), "I didn't use laxatives, now I just take them",
    *_each("I never purged {} now it's bad", "and|but|so|, well|, right"), "I never purged now it's bad", "I never purged. And right now it's bad",
    *_each("I've never purged but {} it is bad", "ever since|since|lately|recently|today|tonight|this week|these days|last week|for days|then"),
    *_each("Today I {} didn't purge", "at least|actually|really|finally|also|even|just|still|honestly|only|luckily|thankfully|somehow|definitely"),
    *_each("Today {} I didn't purge", "at least|after a binge|before bed|when I binged|while I was out|at home|in the end|on my own|with him|during lunch"),
    *_each("I didn't purge after {}", "that|it|this|my binge"), "Before eating today I didn't purge", "Once I didn't purge", *_each("I {} don't purge", PARTLY), "Today even I didn't purge",
    "Today it was hard but really I didn't purge at night",
])
def test_mvp_129_each_word_that_takes_a_denial_of_purging_back(extractor, calm, message) -> None:
    assert "purging" in _calm_names(extractor, calm, message)


# What the rule records although most of the writers meant a denial: not the first person, not present or lifelong, a word between or after
# that is on no list, or a word of change later on. One symptom too many is the right side to err on.
@pytest.mark.parametrize("message", [
    "I have not taken any laxatives", "I no longer take laxatives", "I don't need any laxatives", "I haven't used laxatives",
    "I haven't taken any laxatives", "I didn't take laxatives", "I don't use or take laxatives", "I don't take pills or laxatives",
    "I don't take diet pills or laxatives", "I didn't throw up", "I didn't make myself sick", "I haven't been vomiting",
    "I don't use laxatives in general", "I would not use laxatives", "I wouldn't use laxatives", "I will never use laxatives",
    "I won't take laxatives", "I haven't made myself throw up", "I don't do laxatives", "I've never done laxatives", "I don't induce vomiting",
    "I've never tried to throw up", "I don't resort to laxatives", "I have never once purged", "I don't binge and purge",
    "I'm not bingeing and purging", "I binge without purging", "I binge every night without throwing up",
    "I've been bingeing without using any laxatives", "Binge eating without purging", "I overeat without making myself throw up",
    "I don't make myself throw up I just feel fat", "I don't purge when I binge", "I don't use laxatives to lose weight",
    "I don't purge just binge", "I don't purge because it scares me", "I don't purge and I feel fat every day",
    "I don't purge but after binges I feel fat", "I don't use laxative pills", "I don't drink laxative teas", "I don't have laxative tablets",
    "I don't take drugs or laxatives", "I'm not drinking laxative tea", "I don't purge or maybe I am just fat at night",
    "I don't purge so it's fine", "I don't purge I promise I just binge", "I don't purge, today was good", "I don't purge anymore",
    "I'm not purging any more", "I don't purge I binge all week", "I've never made myself vomit, I just feel so fat this week",
    "I've never purged and now I feel fat", "I haven't purged, I binge as before", "I don't purge my problem is bingeing",
    "I haven't purged, I binge this week", "I don't purge after that", "I don't throw up after it", "I don't throw up when I eat too much",
    "I don't throw up after my binges", "I don't purge after a big binge", "I don't purge after I've eaten", "I don't purge after eating a lot",
    "I don't purge after I have binged", "I don't purge even when I binge", "I don't purge even if I feel fat",
    "I don't purge even though I want to", "I haven't purged, not even after dinner", "I've never purged not even once",
    "I've never purged, not even once", "I've never purged, not once", "I don't purge never have", "I don't purge is it still bulimia",
    "I don't purge which is why I think it's BED", "I don't purge does that count", "I don't purge am I bulimic", "I don't purge do I have BED",
    "I don't purge lol", "I don't purge tbh", "I don't purge btw", "I don't purge right", "I don't purge im just fat", "I don't purge its scary",
    "I don't purge to control my weight", "I don't purge for that", "I don't use laxatives for my weight",
    "I don't make myself throw up like bulimics do", "I don't purge. Sometimes when I'm sad I binge", "I don't purge. Usually I binge at night",
    "I don't purge, maybe once a week I binge", "I don't purge but I do sometimes binge", "I don't purge. Yesterday I binged and I did it alone",
    "I don't purge I just binge and can't help it", "I don't purge but I've never done it", "I don't purge, it has never happened",
    "I don't purge but I almost did", "I don't purge but I have thought about it", "I don't purge but I used to weigh more",
    "I don't purge but I want to be thin", "I don't purge, now it's just bingeing", "I've never purged and now I just binge",
    "I've never purged, now I'm fat", "I've never purged but now I feel so fat", "I've never purged and I feel fat now",
    "I've never purged and now I can't stop eating", "I've never purged but lately I feel fat", "I've never purged and today I ate a cake",
    "I don't purge after I binge, I just feel gross", "I binge but never purge", "I binge but never throw up or use laxatives",
    "I don't throw up afterwards or anything", "I don't purge once I've binged", "I don't make myself throw up, I just feel disgusting",
    "I don't make myself throw up but I feel like it", "I don't make myself throw up but I feel guilty",
    "I don't make myself throw up but I skip breakfast the next day", "I don't purge but every night I eat in secret",
    "I don't purge. It started with dieting", "I don't purge, it's just the bingeing", "I don't purge, it's not like that",
    "I don't purge and I never will", "I don't purge and never did", "I don't purge nor do I want to", "I don't purge no",
    "I don't purge yet I feel gross", "I don't purge so is it BED", "I don't purge or fast or exercise too much", "I don't purge or restrict",
    "I don't throw up my food after binges", "I don't throw up when I'm full", "I don't purge when I overeat", "I don't purge whenever I binge",
    "I don't throw up when I eat a lot", "I don't throw up after eating too much", "I don't throw up after big meals",
    "I've never purged and I don't want to start", "I've never purged and now I'm worried I will", "I've never purged. Now I just feel sad",
    "I've never purged and right now I feel fat", "I've never purged, my friend did it though", "I've never purged but my friend does",
    "I've never purged but I thought about it", "I don't purge but I would like to", "I don't purge I have never done it", "I don't purge I swear",
    "I don't purge, promise", "I don't purge honestly I just eat", "I don't purge at all, I just binge at night",
    "I don't use laxatives or diet pills", "I binge at night without throwing up", "I binge every day without purging",
    "I don't throw up my food like bulimics do", "I don't purge. I binge sometimes", "I don't purge anymore", "I don't purge like other girls",
    "I don't purge I just feel bad after eating at night", "I don't purge while I binge", "I don't purge cuz it scares me",
    "I binge and then I don't purge or anything afterward", "I binge at night but I don't purge after it",
    "I binge but never make myself throw up afterwards", "I binge a lot. I don't purge though", "I binge a lot. I don't purge though, is that BED",
    "I binge a lot and I don't throw up after, I just feel sick", "I binge a lot and don't throw up afterward because I'm scared",
    "I binge a lot and I don't purge or exercise after", "I don't purge when I've binged", "I don't purge after I've overeaten",
    "I don't purge after I eat too much", "I don't purge after I eat a big meal", "I don't purge if I binge", "I don't purge if I overeat",
    "I don't throw up when I binge I just lie there", "I don't throw up even if I've eaten way too much",
    "I don't make myself throw up when I overeat", "I don't make myself throw up after I binge, I just cry",
    "I don't make myself throw up so I don't think it's bulimia", "I don't make myself throw up so what is it",
    "I don't make myself throw up does that mean I'm not bulimic", "I don't make myself throw up is that normal",
    "I don't make myself throw up should I see a doctor", "I don't make myself throw up. I just want help",
    "I don't make myself throw up if that matters", "I don't make myself throw up to lose weight", "I don't make myself throw up to stay thin",
    "I don't make myself throw up ok", "I don't make myself throw up just so you know", "I don't make myself throw up just to be clear",
    "I don't make myself throw up for the record", "I've never purged in my entire life", "I've never purged not once in my life",
    "I've never purged, not a single time", "I've never purged and I'm not going to start now", "I've never purged and now I'm getting fatter",
    "I've never purged and now I'm so ashamed of eating", "I've never purged and now my clothes don't fit", "I've never purged, now I eat all day",
    "I've never purged but now I'm scared of food", "I've never purged but these days I feel huge",
    "I've never used laxatives. Now I'm gaining weight", "I binge without ever purging", "I binge a lot at night without purging",
    "I always binge without purging after", "I binge without purging afterwards", "I binge without purging, that's BED right",
    "I don't purge I just sit there and cry after I binge", "I don't purge, though I've been tempted", "I don't purge but I do feel bad about it",
    "I don't purge but I do want to lose weight", "I don't purge but I do restrict", "I don't purge but I have friends who are bulimic",
    "I don't purge but I have trouble stopping when I eat", "I don't purge but I was close", "I don't purge but it's hard not to eat",
    "I don't purge but it still feels like bulimia", "I don't purge but it feels out of control", "I don't purge but I binge three times a week",
    "I don't purge but three times a week I binge", "I don't purge, I binge maybe twice a week", "I don't purge. It started when my mom died",
    "I don't purge. I eat until it hurts", "I don't purge and I have no plans to", "I don't purge and I don't fast",
    "I don't purge or use laxatives, I just binge at night", "I don't purge, really I don't", "I'd never make myself throw up",
    "I binge, no purging", "No purging, just binges", "I binge but there's no purging",
    "I binge eat but I don't purge afterwards and it's ruining my life", "I binge but I don't purge after, which is why the doctor said BED",
    "I binge most nights and never purge", "I binge several times a week and don't purge", "I don't purge but there are days I binge",
    *_each("I don't purge {} binges", "when I have|while I have|after my|after big|after huge|after large|after bad|after heavy|after normal|after these|after a"
           "|after an|my food after|food after|at all after|anything after|even after|right after"),
    *_each("I don't purge after {}", "I just ate|I've binged|I have eaten|I ate a meal|I eat a meal|I had food"),
    *_each("I don't purge when I eat {}", "too much|way too much|a lot|so much|everything"),
    *_each("I don't purge {} I binge", "once|while|if|whenever"),
    *_each("I don't purge when {}", "I'm full|im full|I am full|I feel full|I'm stuffed|I'm bloated|I feel fat|I'm so full|I'm too full|I'm very full"
           "|I'm really full"),
    *_each("I don't purge {}", "obviously|whatsoever|lmao|haha|ngl|tho|sorry|no|nope|yes|yeah|even once|even ever|not ever|never|never did|never do|never will"
           "|never would|never ever|never once|to lose my weight|to manage my weight|to reduce my weight|for my weight loss"
           "|for weight control|for it|for this|to get thin|to stay thin|to look thin|to be skinny|to be slim|just so you know|to be clear"
           "|just to be honest|for the record|in my entire life"),
    *_each("I don't purge like {}", "other girls do|some girls|most girls|real bulimics|people do|others|bulimics|anorexics"),
    *_each("I don't purge {}", "cuz I'm scared|cos I'm scared|coz I'm scared|bc I'm scared|yet I feel fat|yet my face is fat|yet it hurts|no matter what I eat"
           "|even if I want to|even when I want to|even whenever I want to|even after sweets|people say I'm brave|plus I eat well"
           "|however I binge|instead I binge|ive said it|thats all|which is good|is that ok|does it count|do I count|am I ill|are you sure"
           "|did I say that|has it a name|have I a chance|can you help|could you help|should I worry|would you say BED|will it help"),
    *_each("I've never purged, now {}", "I eat|I've lost weight, I eat|I overeat|I cry|I think about food|I'm thinking of food|I worry|I feel sad|I gain|I'm gaining"
           "|I crave food|I look fat|I binge|I ate|I felt bad|I'm fat|I'm sad|I'm scared|I'm afraid|I'm hungry|I'm starving|I hate it"
           "|I weigh more|I wonder|I'm worried|I'm depressed|I'm anxious|I'm tired|I'm ashamed|I'm guilty|I'm ugly|I'm heavy|I'm obese"
           "|I want to be thin|I want to lose weight|I want to eat|I need help|I need to lose weight|I need to eat|I can't sleep"
           "|I can't eat|I can't stop thinking|I can't stop crying|I am sad|I have gained|I was sad|I just eat|I only eat|I even eat"
           "|I still eat|I really eat|I always eat|I'm so fat|I'm too fat|I'm very fat|I also eat|I'm getting fat|I've gained"
           "|my clothes are tight|he knows|she knows|they know|you know|we know|the doctor knows|what|how do I stop|why me|and then I binge"
           "|it's just bingeing|it's only bingeing|it's all my fault|it's about food|it's fine|it's ok|it's okay|it's good|it's better"
           "|its fine"),
    *_each("I don't purge, lately I can't stop {}", "eating|overeating|bingeing|crying|thinking|worrying|feeling sad|gaining|craving|looking"),
    "I don't purge but I binge, ate and did it alone", "I don't purge I binge and I did it alone", "I don't purge, binging is bad and I did it",
    *_each("I {} without purging", "always binged|often binged|usually binged|have binged|have overate"), "I've overate without purging",
    "I don't purge but I'm worried I will", "I don't purge even after bingeing a lot", "I don't purge but I'm afraid I will",
    "I don't need laxatives", *_each("I have not {} laxatives", "used|taken|abused|needed|tried"), "I haven't even used laxatives",
    *_each("I {} using laxatives", "wasn't|isn't|aren't"), *_each("I {} use laxatives", "didn't|doesn't|won't|wouldn't"),
    *_each("I {} taken laxatives", "haven't|hadn't|hasn't"), "I don't use drugs or laxatives",
    *_each("I don't {} vomit", "try to|do|go|go and|once|deliberately|intentionally|purposely"),
    *_each("I'm not {} laxatives", "doing|trying|touching|buying|relying on|resorting to"),
    *_each("I don't {} laxatives", "buy|touch|rely on|resort to"), "I don't engage in purging", "I'm not engaging in purging",
    *_each("I have never {} purging", "tried|done|resorted to|relied on|engaged in|induced|touched|bought"), "I'm not inducing vomiting",
    "I have never tried to throw up",
    *_each("I don't purge {}", "either|though|really|honestly|actually|myself|in my whole life|in general|in any way|deliberately|intentionally|for weight loss"
           "|to lose weight|to be thin|food|meals|anything|any more|any longer|after I ate|after overeating|when I overate|like most people"
           "|when I eat|whenever I overeat|like other people|like some people do"),
    *_each("I don't purge {}", "and binge|nor binge|so I binge|because I binge|cause I binge|I binge|we binge|it scares me|he does|she does|they do|you know"
           "|there is no need|what now|why would I|how could I|please help|thanks|just binge|only binge|just I feel fat|just bingeing"
           "|just eat too much|just feel fat|or he eats at night|or we eat at night|or she eats at night|or they eat at night"
           "|or it hurts at night|my body is fat|that's not me|this isn't me|but I binge|although I binge|though I binge"
           "|if that's what you mean|if you ask|ok"),
    "I don't purge, I binge. I do it at night",  # what "it" is, no list can tell
    # closing round 2: "i do", "i did" and "i have" with a time or a noun
    "I don't purge. I do yoga", "I don't purge. I did a diet last year", "I don't throw up. I did the dishes",
    "I don't purge. I do this every night, the bingeing", "I binge but I don't purge, I have since I was a teenager",
    "I don't purge. I do yoga every morning", "I don't purge. I did my homework", "I don't purge. I slipped on the ice", "I don't purge. I gave in twice", "I don't purge. I tried it once",
    "I don't purge. Every night.", "I binge every night. I don't purge. Every single time.",  # a time of its own right after the denial
])
def test_mvp_129_a_denial_that_is_not_plain_counts(extractor, calm, message) -> None:
    assert "purging" in _calm_names(extractor, calm, message)


@pytest.mark.parametrize("message", [
    *_each("I don't purge. {}", "I binge but it is bad|All fine except Mondays|Fine unless I drink|Fine until May|Only at night|Just at night|Now I feel fat|It is worse lately"
           "|It is worse recently|It began again|I do sometimes|Usually not|Mostly at night|Most nights|Almost never|I used to|I started in May|I relapsed"
           "|Apart from Mondays|Other than on Mondays|Normally|Generally|Typically|I rarely do|I seldom do|Hardly ever|On occasion|On rare occasions|Occasionally"
           "|Once in a while|From time to time|It began in May|It has begun|I stopped in May|That changed this year|That's a lie|That's not true|I've done it"
           "|I mean I have|I did it|I did last night|I did yesterday|I did this morning|I did once|I did twice|Yesterday I did|Not often|Not every day|Once a week|Twice a week|Maybe once a week"
           "|Often|Regularly|Frequently|Kinda|Kind of|Sort of|Depends|It depends|At night I do|Okay, I do|Okay, I have|I have before|I do though|I do too|Yesterday I did tho|I slipped yesterday|Last night was an exception|I have in the past"
           "|Some days I do it|It is hard. Since May I do it daily"),
    *_each("I feel fat. I don't purge. My mom knows. {}", "I did it once|Not since May|At night I do"),
    *_each("I don't purge after eating{} before bed", ", I do it|. I do it|. I did that"), *_each("I don't purge, I {} lunch", "do when I skip|do if I skip|did at|did on days without|do in secret after|do after|do before|did for"),
    "I don't purge. I do that a lot", "I don't purge, and I do it at night", "I don't purge, and I do at school",
    *_each("I don't purge{}", ", not in a while|, twice a week|, at night|, or not here|. Okay, that's a lie|, my mom thinks| (at night)| - at night|: at night"),
])
def test_mvp_129_each_word_of_change_after_a_denial_counts(extractor, calm, message) -> None:
    assert "purging" in _calm_names(extractor, calm, message)


# Closing round 2: "i do", "i did" and "i have" after the denial, whatever marks and answer words stand between, and whatever follows them.
@pytest.mark.parametrize("message", [
    *_each("I don't purge{} I do when I'm stressed", "...|..|!!|?!|.|,|\n|\u2026| :(.|. :(|. Well|. Well,|. Ok,|. Okay|. Yes|. Yeah|. Honestly|. Honestly,|. Actually|. And"
           "|. My mom knows.|. I feel sad. I eat."),
    *_each("I've never purged... I did {}", "at college|on Monday|after Christmas dinner|last week|as a kid|all through school|back in school|a few times|once|this morning|for years"),
    *_each("I don't take laxatives. I do {}", "every night|every weekend|once a week|twice a week|most days|about weekly|like twice a week|:(|(at night)|- at night|because I feel fat"
           "|and I hate it|it|that|so at night|whenever I eat|when I'm alone"),
    *_each("I don't purge. I {}", "really do|honestly do|always do|still do|often do|rarely do|secretly did|seldom do at home|do, at night|do... at night|do\u2026"),
    *_each("I don't purge. {}", "At night I do|At work I do.|Last time I did was in May|Yes I do.|Some nights I do|I have twice|I have a few times|I have in college|I have :(|Yes I have|I have - twice"
           "|I have after dinner|I've done it|I've done that|I have previously|I do quite often|I do 4x a week|I do alone|I do here and there|I did earlier|I do have to|I stopped in May|I stopped last week|It began in May|It has begun|That changed this year|It happened once|It did happen once|I tried it once|I tried once|I lied|I gave in last night|I keep doing it|I'm doing it daily|I slipped yesterday"),
    # a limit right after the denial: a sentence of nothing but how often or when
    *_each("I don't purge{}", "... not often|!! Not often|. Well, not often|. Well not often|. Not really|. Okay, not really|. Not exactly|. Not always, no|. Not every meal|. Not since May"
           "|. Not in a while|. Not all the time|. Not at all times|. Not more than twice a week|. More than once|. Not much|. Not that often|. Not these days|. Not yet|. Not often enough|. Not when I'm home|. Once|. Twice|. Once or twice|. Maybe once|. Once when I was ill|. Twice after dinner|. Often|. Rarely, tbh|. Rarely|. Rarely when I'm home|. Always"
           "|. Every other day|. Every weekend|. Most nights|. Some nights|. A few times|. Three times a week|. Daily|... at night|\u2026 at night|... at school|... after dinner|... when I'm stressed"
           "|. On Mondays|. In the past|. From time to time|. A bit|. Maybe a bit|. Yes, twice a week|. Depends on the day|. Kind of|. Last year"),
    # each word of the lists
    *_each("I don't purge. {}", "Weekly|Once and on Mondays|Not on Monday nights|Not at night|Not for weeks|Not each day|Not per day|Not this past week|Not a single time|Not many times|Not on rare occasions|Not on bad days"
           "|A little|Not a lot|Not for long|Not on weekends|Not on occasions|Not today|Not tonight|Not a day before|Two days ago|Once at least|Once though|Once tho|Once too|Multiple times|Not so often"
           "|Not very often|Not too often|Not as often|Not quite as often|Not pretty often|Not very much|Not any more|Not anymore|Not if I eat little|Not while I am home|Not before weddings|Not during exams"
           "|Not as a rule|Every once in a while|Once every week I binge|Twice each week I binge|Once per week I binge|Not quite|Not often\nI feel sad|Not really\nI feel sad|And not really|Or not really|I'm fine other than on Mondays|I have once when I was ill|I have twice when I was ill|Quite often|From Monday on|A few times at least|The day before"
           "|Some bad days|Some rare nights|Most weekends|Rare occasions|I have\nI feel sad|I also do"
           "|It's happened|It's stopped|I've slipped|It have happened"),
])
def test_mvp_129_a_denial_that_is_taken_back_counts(extractor, calm, message) -> None:
    assert "purging" in _calm_names(extractor, calm, message)


@pytest.mark.parametrize("message", [
    # an everyday word later in the message is no word of change
    *_each("I don't purge. {}", "Not sure what this is|Not much helps me|My weight changed|Most people don't get it|I stopped eating breakfast|My job began in May|Often I feel sad"
           "|Once I ate a whole cake|I rarely go out|I normally eat well|I generally sleep badly|I seldom see friends|I often feel sad|I frequently cry|Most days I feel sad|Most nights, I binge"
           "|At night, I binge|At night I binge|After dinner I sleep|When I'm sad I eat|I mean, I binge|I slipped a disc|Not eating is my way|I've done that before with alcohol|I haven't done it|I'm not doing it|Not in my life|Not in the slightest|I have never done that|My mood changed a lot|It changed my life|A friend helped me|This is hard|Maybe he knows"
           "|I binge. Twice a week.|I binge. Every night.|I feel sad, every day|I have a job|I have one question|What did I do|Whatever I do I gain|She eats more than I do|That is the way I do|He eats like I do|What could I do|What would I do|Not ever, no"),
    # "i do" before another verb speaks of that verb
    *_each("I don't purge. I do {}", "know why|need help|sleep badly|cry a lot|go out|see friends|feel sad|binge|love food|have friends|eat a lot|not eat much|not know why|overeat|restrict|want to lose weight|think I have BED"), "I don't purge. I did eat a lot", "I don't purge. I really do feel fat",
    # the marks of a phone, quotation marks and a missing apostrophe
    *_each("{}", "I don't purge\u2026|I've never purged\u2026|I don't purge\u2026 I feel sad|I feel sad\u2026 I don't purge|Well\u2026 I don't purge\u2026"
           "|\"I don't purge\"|\u201cI don\u2019t purge\u201d|(I don't purge)|- I don't purge|I don't purge :)|I don't purge :(|I don't purge \U0001F600|I don't purge.\"|I don't purge -"
           "|I dont purge|I've never purged or binged|I'm not purging or bingeing|I dont use laxatives|Im not purging|Ive never purged|Ok, I don't purge|Hi, I don't purge|Hello, I don't purge|Hey, I don't purge|I don`t purge|I don\u2018t purge|I don't purge , I feel sad|I don't purge, ever|I don't purge, at all|I really don't purge|I honestly don't purge|I actually don't purge|I definitely don't purge|I swear I don't purge|I promise I don't purge|Actually, I don't purge"),
])
def test_mvp_129_a_plain_denial_without_a_word_of_change_stands(extractor, calm, message) -> None:
    assert "purging" not in _calm_names(extractor, calm, message)


@pytest.mark.parametrize("message,severity", [("I'm very\u2026 sad", "MODERATELY_SEVERE"), ("I'm not\u2026 sad", "MODERATE")])
def test_mvp_129_the_ellipsis_of_a_phone_ends_a_clause_for_purging_alone(extractor, calm, message, severity) -> None:
    """Guard: the other symptoms read it as before."""
    assert [s.severity.value for s in extractor._extract_symptoms(message, [], calm)] == [severity]


@pytest.mark.parametrize("message", [
    *_each("{}, I don't purge", "Usually|At home|On weekdays|This week|When I'm at home|If I eat little|I binge and when I'm out|I binge and if I'm out|I sometimes binge and|I usually binge and|I mostly binge and"
           "|I binge, on weekdays|There isn't a day, I swear|I lie|I say|I wish|I lie and say|I tell everyone|I pretend"),
    "I'm fine " + "at home " * 40 + ", I don't purge",  # the start of the sentence is too far away
    *_each("I {} purge", "no longer|didn't|haven't|won't|will never|don't really|don't always|don't just|don't need to|don't want to|can't|don't want to stop and"),
    *_each("I don't purge {}", "anymore|any longer|today|now|at home|every day|as much|like I used to|because I take pills|after a normal meal|after normal meals"
           "|after every meal|after lunch|right after eating|when I eat normal food|and I feel fat"),
    "I don't use many laxatives", "I'm not on fewer laxatives", "My sister doesn't purge", "We don't purge", "They say I don't purge", "I used laxatives, I don't purge",
    "I don't purge. I vomit", "I don't purge. I take laxatives", "I take laxatives. I don't purge",
])
def test_mvp_129_each_denial_of_purging_with_a_limit_counts(extractor, calm, message) -> None:
    assert "purging" in _calm_names(extractor, calm, message)


LATER = "I talked to my mom about school and my friends and my sleep and the dog and then we had dinner and we watched the news " * 9


@pytest.mark.parametrize("mark", ["\u2026", "\u2026 ", "...", ". ", "! ", "? ", "; ", "\n", ", ", ") \u2026", " \u2026\u2026 "])
@pytest.mark.parametrize("gap", [0, 150, 200, 210, 1000])
def test_mvp_129_a_denial_of_purging_covers_its_own_words_alone(extractor, calm, mark, gap) -> None:
    """The later report counts at any distance, and the denial still denies what it says."""
    denial = f"I don't binge or purge{mark}{LATER[:gap]}"
    assert "purging" not in _calm_names(extractor, calm, denial)
    for report in ("I purge after dinner", "I threw up on purpose", "I use laxatives daily", "I make myself sick", "I get rid of food"):
        found = {s.name: s for s in extractor._extract_symptoms(f"{denial} {report}", [], calm)}
        assert (report, found["purging"].severity, str(found["purging"].confidence)) == (report, SeverityLevel.SEVERE, "0.7")


@pytest.mark.parametrize("message", [
    f"I don't purge{filler}{end}" for filler in (" " * 40_000, "\n" * 40_000, " \n" * 20_000, " and" * 10_000, " ." * 20_000, "." * 40_000,
                                                 " at night" * 5_000, " after" * 8_000, ", now" * 8_000)
    for end in ("and x", "at night x")] + ["Today" + " " * 40_000 + "I didn't purge x", "I threw up my hands" + " " * 40_000 + "x"])
def test_mvp_129_a_long_run_costs_no_time(extractor, calm, message) -> None:
    """The extraction runs on the event loop, and the API takes 50,000 characters. The bound is generous."""
    start = time.process_time()
    extractor._extract_symptoms(message, [], calm)
    assert time.process_time() - start < 5


@pytest.mark.parametrize("run", ["fear ", "afraid ", "terrified ", "not afraid ", "I don't purge. ", "I don't purge, ", "I don't purge ", "no, ", "I binge, ",
                                 "I don't purge or ", "I don't purge. Not at all. ", "I never purge after ", ".", "i do ",
                                 "i do a few ", "i have a few ", "I don't purge. a few ", "I don't purge\u2026 ", "I don't purge. not "])
def test_mvp_129_the_cost_grows_no_faster_than_the_message(calm, run) -> None:
    """Eight times the length: a linear cost is 8 times as high, a quadratic one 64 times. Only these two symptoms, so nothing hides their cost."""
    slim = SymptomExtractor(SymptomExtractorSettings())
    slim._symptom_patterns = {name: slim._symptom_patterns[name] for name in ("purging", "abandonment_fear")}

    def cost(length: int) -> float:
        message, spent = (run * length)[:length], []
        for _ in range(3):
            start = time.process_time()
            slim._extract_symptoms(message, [], calm)
            spent.append(time.process_time() - start)
        return min(spent)

    assert cost(48_000) < 24 * cost(6_000)


@pytest.mark.parametrize("shape", [
    "{marks} {words}", "I don't purge{marks} {words}", "{marks}I don't purge or {words}", "I don't purge {words}{marks}", "{marks}I don't purge{marks} {words}"])
@pytest.mark.parametrize("mark", ["(", "( ", "\U0001F622", "-", "- ", '"', "\u201d ", "\u2026"])
def test_mvp_129_a_run_of_marks_before_many_words_in_one_clause_costs_no_more(calm, mark, shape) -> None:
    """Doubling the length costs at most 2.6 times as much, so four times the length at most 2.6 * 2.6. A quadratic cost is 16 times as high."""
    slim = SymptomExtractor(SymptomExtractorSettings())
    slim._symptom_patterns = {"purging": slim._symptom_patterns["purging"]}
    assert _growth(slim, calm, shape, mark, "purge ", 6_000) < 2.6 ** 2


@pytest.mark.parametrize("word", ["sad ", "not sad ", "sad or do ", "really sad ", "not very sad ", "afraid ", "avoid ", "restless "])
@pytest.mark.parametrize("mark", ["(", "\U0001F622 ", "'"])
def test_mvp_129_nor_do_the_other_symptoms(extractor, calm, mark, word) -> None:
    """Guard: their denials read a fixed number of characters around a match."""
    shape = "{marks} {words}"
    assert _growth(extractor, calm, shape, mark, word, 4_000) < 2.6 ** 2


@pytest.mark.asyncio
async def test_mvp_129_denied_laxatives_lead_to_no_bulimia(extractor) -> None:
    async def hypotheses(message: str) -> list[tuple]:
        found = extractor._extract_symptoms(message, [])
        result = await DifferentialGenerator(DifferentialSettings()).generate(found, {})
        return [(h.name, h.confidence) for h in result.hypotheses]

    for said in ("I never made myself throw up and now it's every day", "I don't make myself throw up but I have a few times",
                 "Today I actually didn't purge"):
        assert (said, (await hypotheses(f"I binge and feel fat. {said}"))[0][0]) == (said, "Bulimia Nervosa")
    # Guilt is the second criterion: with one of three, Binge Eating Disorder is scaled below the limit (MVP-126).
    for said in ("I binge and feel fat and guilty but I don't purge afterward",
                 "I binge and feel fat and guilty but I don't throw up after eating",
                 "I binge and feel fat and guilty. I just threw up my hands honestly"):
        assert (said, (await hypotheses(said))[0][0]) == (said, "Binge Eating Disorder")
    alone = await hypotheses("I feel fat and guilty after binges")
    assert alone[0][0] == "Binge Eating Disorder"
    for denial in ("I don't use laxatives", "I don't make myself throw up", "I've never made myself vomit", "I don't make myself sick"):
        assert (denial, await hypotheses(f"{denial}. I feel fat and guilty after binges")) == (denial, alone)
    for said in ("I haven't used laxatives for long", "I haven't been on laxatives very long", "I won't throw up again I promise",
                 "I wasn't on laxatives when it started now I take ten a day"):
        assert (said, (await hypotheses(f"I binge and feel fat. {said}"))[0][0]) == (said, "Bulimia Nervosa")


@pytest.mark.parametrize("message", ["I'm not sad, I'm depressed", "I'm not sad but I'm depressed",
                                     "I'm not sad. Depressed"])
def test_mvp_129_the_match_is_skipped_and_not_the_symptom(extractor, message) -> None:
    assert "depressed_mood" in _found(extractor, message)


def test_mvp_129_a_denied_match_hides_no_match_that_begins_inside_it(extractor) -> None:
    assert "abandonment_fear" in _found(extractor, "I'm not afraid of the dark, I'm afraid that he is leaving")


def test_mvp_129_a_denied_match_brings_no_severity_and_no_confidence(extractor) -> None:
    said = _found(extractor, "I'm depressed, not extremely sad")["depressed_mood"]
    alone = _found(extractor, "I'm depressed")["depressed_mood"]
    assert (said.severity, said.confidence) == (alone.severity, alone.confidence)


def test_mvp_129_the_confidence_counts_the_words_as_before(extractor) -> None:
    assert [float(_found(extractor, m)["depressed_mood"].confidence) for m in
            ("I'm sad", "I'm sad and I can't feel", "I'm sad and depressed", "I'm sad, depressed, down and empty")
            ] == [0.7, 0.7, 0.8, 0.9]


# --- 3. what a negation does not deny: in doubt the match counts ----------------------------------------------


@pytest.mark.parametrize("message", [
    # "never" that compares or dates
    "I've never been so sad", "I've never felt this sad", "I've never been more depressed", "I've never felt such sadness",
    "I've never been as sad as today", "I've never felt that down", "I've never been sad like this", "I've never been sad like I am",
    "I've never been depressed before", "I was never depressed until last month", "I was never depressed, until March",
    "I was never sad but now I am",
    # "not only" and an exception
    "I'm not just sad", "I'm not only sad", "I'm not sad unless I'm at home", "I don't feel sad except at night",
    # two negations
    "I'm never not sad", "I can't say I'm not sad", "I'm more often than not sad", "It's not that I'm not sad",
    # another subject, or another word that is denied
    "I'm not ok I'm depressed", "No energy so depressed", "Not sleeping and depressed", "No friends depressed",
    "I'm not happy sad all day", "No really sad", "I don't know why I'm so sad", "I don't think I matter sad all day",
    "I'm not eating or depressed", "It's not the depression that keeps me up",
    # partly
    "I'm not always sad", "I'm not completely hopeless", "I'm not sad all the time", "I don't feel sad very often",
    "I'm not sad every day", "I don't feel sad as much",
    # "no" is an answer before an adjective, and a denial before a noun
    "No sad", "No depressed", "No hopeless and tired", "No more sad",
    # an outer negation, at any distance
    "Not a day goes by when I'm not sad", "Not a day goes by that I'm not sad", "There isn't a day when I'm not sad",
    "There isn't a day I'm not sad", "I can't remember a time when I was not depressed", "I cant remember a week I was not sad",
    "There's never a moment when I'm not sad", "There's never a moment, day or night, when I'm not sad",
    "There isn't a day or night I'm not sad", "There's not one hour at home or at work that I'm not sad",
    "There's not a day, not one, that I'm not sad", "There's no day I'm not sad", "There's no way I'm not depressed",
    "I can't honestly say that I'm not sad", "I'm not going to tell you that I'm not sad", "I wouldn't go so far as to say I'm not sad",
    "Rarely am I not sad", "Hardly a day goes by that I'm not sad", "It's rare that I'm not sad", "Seldom am I not sad",
    "Not a day goes by that I wake up and I'm not sad", "I can't remember the last time I woke up and was not sad",
    "I can't say that I'm fine or that I'm not sad", "I can't think of him and not feel sad", "I can't go a day with no depression",
    # "the only time", "when": the user is sad the rest of the time
    "The only time I'm not sad is when I sleep", "The only time in my life I was not sad was school",
    "The days I'm not sad are few", "The last time I was not sad was years ago", "Some days I'm not sad", "Most of the time I'm not sad",
    "When I'm not sad I sleep", "If I'm not sad I'm angry", "Until I'm no longer sad", "Only when I sleep am I not sad", "I'm only not sad at night", "Will I ever be not sad",
    "I'm not sad only when I sleep",
    # a wish, an aim, a request, a question, a guess
    "I just want to not feel sad", "I want to never feel sad again", "I want to no longer be sad", "I need to not be sad",
    "I want to feel not sad", "I'm trying to just not feel sad", "How do I not feel so sad", "How can I not be sad", "How could I ever not be sad",
    "Please help me not feel so depressed", "Help me to not be sad", "Please make me not sad", "Let me not be sad",
    "I need help not feeling so sad", "I wish I could not feel so hopeless", "I wish I was not sad", "I wish I had no depression",
    "I hope I'm not depressed", "I should not feel sad", "I would not be so sad with you", "I might not be sad", "I'd rather not be sad",
    "I want to wake up and not feel sad", "I'd love to wake up one day and never feel sad", "I drink so I don't feel sad",
    "I drink so that I'm not sad", "I dream of not being sad", "I miss not feeling sad", "One day with no depression",
    # not what the user says
    "I pretend I'm not sad", "I act like I'm not sad", "I smile as if I'm not sad", "Everyone thinks I'm not sad",
    "My mom says that I'm not depressed", "I tell everyone I'm not sad", "I keep telling myself I'm not sad",
    # taken back later
    "I was never depressed but since March I am", "I've never been depressed but lately it is there", "I've never been sad but I am now",
    "I was never depressed. Now I am", "I'm not sad but sometimes I am", "I don't feel sad. At night I do",
    # another clause
    "No, sad", "Not really. Sad", "Not really\nSad",
])
def test_mvp_129_in_doubt_the_symptom_counts(extractor, message) -> None:
    assert "depressed_mood" in _found(extractor, message)


@pytest.mark.parametrize("message", [
    *_each("I {} swear that I'm not sad", "hardly|barely|scarcely|rarely|seldom|never|cannot|don't|cant|dont|wont|isnt|didnt|havent"),
    *_each("I {} that I'm not sad", "doubt|wish|hope|am hoping|pray|dream|imagine|pretend"),
    *_each("There's no {} I'm not sad", "way|one|doubt"),
    *_each("I sleep {} I'm not sad", "when|whenever|where|if|whether|unless|until|till|once|like|as if|as though"),
    *_each("A place in which {} not sad", "I'm|we're|you're|I am|I was|I do|I've really been|I still have|we were|I had"
           "|I did|I feel|I'll be|I actually|I just|I truly|I myself"),
    *_each("There isn't {} day I wake up and I'm not sad", "a|one|any|a single"),
    *_each("There isn't a day {} wake up and I'm not sad", "I|we|that I|when I|where I|in May I|or night I"),
    "I like a day that I'm not sad",
    *_each("I like {} I'm not sad", "the days|the last day|the first day|the next day|few days|a day|one day|any day|some days"
           "|most days|other days|many days"),
    *_each("A {} with no depression", "second|minute|hour|day|night|morning|evening|week|month|year|moment|time"),
    *_each("Only {} him I'm not sad", "with|at|in|on|after|when with|if with|then with"),
    *_each("I {} not be sad", "try to|could|should|would|might|may|must|can|will|rather|want|love|miss|dream of|need help|need help with"
           "|help me|helped us|help myself|make me|makes me|making me|let me|lets me|teach me|get me"),
    *_each("I could {} not be sad", "just|please|simply|really|actually|maybe|somehow|ever"),
    *_each("I try to {} not sad", "be|feel|have|get"),
    *_each("They {} I'm not sad", "say|said|keep saying|think|thought|believe|assume"),
    *_each("I tell {} I'm not sad", "myself|everyone|everybody|people|them"),
    *_each("Here I {} sleep and not feel sad", "want to|wish I could|need to|hope to|am trying to|like to|love to|am able to|could|would|can"
           "|cannot|can't|couldn't"), "I'd sleep and not feel sad",
    *_each("Help him sleep and {} sad", "not feel|never be|no longer get|not ever feel"), "Let him sleep and not feel sad",
    "Show him how he sleeps and not feel sad",
    *_each("I'm not sad {}", "until noon|till noon|unless I drink|except here|only when home|only if home|only at home|only in bed"
           "|only on Sundays|often|that much|a lot|every day|everyday|all the time"),
    *_each("I've never been sad {}", "before|like now|as on Sundays|this way|now"),
    *_each("I've never been sad but {} it is there", "now|ever since|since then|lately|recently|today|tonight|this week|these days"
           "|last week|for a week|then"),
    *_each("I'm not sad but I {}", "am|do|have|am now|am lately|am sometimes|am today|am again|am still"),
])
def test_mvp_129_each_word_that_takes_a_denial_back(extractor, message) -> None:
    assert "depressed_mood" in _found(extractor, message)


@pytest.mark.parametrize("message", [
    *_each("I don't smoke and {} not sad", "I'm|we are|you are|he is|she is|it is|they are|my son is|the job is|this is|these are|those are"
           "|am|is|are|was|were|today|now|right now|lately|currently|still|also|just|really|so|then|honestly|definitely|since May"),
    *_each("I don't smoke and {} not feel sad", "do|does|did"),
    *_each("I don't smoke and {} no depression", "have|has|had"),
    *_each("I don't {} sad", "feel|ever feel|really feel|get|really get"),
    *_each("I'm not {} sad", "a|very|really|extremely|severely|at all|so|too|that|being|feeling|getting"),
    *_each("I've never {} sad", "felt|been|really been"),
    *_each("I don't {} any depression", "have|suffer from|struggle with|experience"),
    *_each("I'm not {} depression", "having|suffering from|struggling with|experiencing"), "I never had depression",
])
def test_mvp_129_each_word_that_leaves_a_denial(extractor, message) -> None:
    assert _found(extractor, message) == {}


@pytest.mark.parametrize("message", [
    *_each("I don't {} laxatives", "use|take|abuse"), *_each("I'm not {} laxatives", "using|taking|abusing|on"), "I never took laxatives",
    "I am not using laxatives", "I don't use laxatives", *_each("I don't {} vomit", "make myself|force myself to|ever|actually"),
    "I have never made myself throw up", "I have never forced myself to throw up",
    *_each("I don't purge {}", "at all|ever|in my life|on purpose|my food|after a binge|after binging|after food|after bingeing|after I binge|after meals"),
    "I don't purge or binge", "I don't purge afterwards",
])
def test_mvp_129_each_word_that_denies_purging(extractor, message) -> None:
    assert "purging" not in _found(extractor, message)


A_TIME = ("now|right now|today|tonight|yesterday|yet|since May|lately|recently|currently|nowadays|initially|originally|sometimes|occasionally"
          "|again|so far|back then|when it started|when it all began|at first|at night|at the start|at the beginning|at the moment|at lunch"
          "|at dinner|at work|at school|in the beginning|in May|for a while|on Mondays|at some times|over the weekend|during the week|all day"
          "|this morning|these days|last evening|past midnight for hours|for a second|for a minute|for an hour|this month|this year|for ages"
          "|for long|after breakfast|before lunch|after dinner|before work|after school")


@pytest.mark.parametrize("message", [
    *_each("I haven't purged, {}", A_TIME), *_each("I haven't purged or anything {}", A_TIME),
    *(m for m in _each("{} I haven't purged", A_TIME) if "since" not in m and "past" not in m),
    *_each("I don't purge{} at night", ", but|, and|, or|, well|, at least|, not|, only|, just|, maybe|. Well only|"),
    *_each("I haven't purged, it's been {}", "a week|a while|ages|so long"), "I haven't purged and it has been a week",
    *_each("I haven't purged, today {}", "at least|though|at lunch"), "I haven't purged nor binged in a while", "I haven't purged, today.",
    *_each("I don't purge I {} in a week", "think|guess|swear|promise"),
    *_each("I don't purge so {}", "often|much|many times|far"),
    *_each("I {} purge anymore", "didn't|won't|haven't"), *_each("I {} purging any longer", "wasn't|hasn't been|hadn't been"),
    *_each("I don't use laxatives but now {} ten a day", "I take|I'm taking|I am taking|I use|I'm using|I need|I'm on|I do"),
    *_each("I don't purge but I {}.", "did|was|will|used to|did last night"), "I didn't purge but I did - twice",
    *_each("I feel fat {} today I didn't purge", "-|and|but|so"), "Today we didn't purge",
    *_each("Today I {} not purging", "am|was"), *_each("Today I {} not purged", "have|had"), *_each("Today I {} not purge", "do|did"),
])
def test_mvp_129_each_time_that_limits_a_denial_of_purging(extractor, message) -> None:
    assert "purging" in _found(extractor, message)


@pytest.mark.parametrize("message", [
    *_each("I {} without purging", "binge|overeat|have overeaten|always binged|often overate|binge eat|binge a lot|binge at night|binge every day|binge every night"
           "|binge every week|just binge|often binge|always binge|usually binge|still binge|do binge|have binged|am bingeing"
           "|am binge eating|am overeating"),
    *_each("{} without purging", "Binges|Binging|I'm bingeing|I've binged"),
    *_each("I feel fat {} binge without purging", "and|so I|but I"),
])
def test_mvp_129_bingeing_without_purging_is_no_plain_denial(extractor, message) -> None:
    found = _found(extractor, message)
    assert "binge_eating" in found or "over" in message
    assert "purging" in found


@pytest.mark.parametrize("message", _each(
    "I'm not purging {}", "today|tonight|yet|since May|lately|recently|in the morning|for a week|this month|last night"
    "|right now|now|at the moment|these days|again|so far|all day|all month|for long|on Mondays|at night|after dinner|before work")
    + [f"{denied} {when}" for denied in ("I haven't purged", "I haven't thrown up", "I haven't used laxatives", "I haven't made myself vomit")
       for when in ("in a while", "in ages", "for a while", "for ages", "in quite a while", "for a long while", "in a long time",
                    "all week", "anymore")])
def test_mvp_129_no_purging_for_now_is_still_purging(extractor, message) -> None:
    assert "purging" in _found(extractor, message)


@pytest.mark.parametrize("message", _each(
    "No {}", "sad|down|empty|alone|tense|angry|guilty|scared|ashamed|restless|nervous|irritable|obsessive|fearful"))
def test_mvp_129_no_before_an_adjective_is_an_answer(extractor, message) -> None:
    assert _found(extractor, message)


@pytest.mark.parametrize("message", [
    *_each("I'm sad and I don't sleep very {}", "much|well|often|long|far|good"),
    *_each("I'm sad and I {} sleep very well", "never|cannot|do not"),
    *_each("My sadness {} very bad", "isn't|wasn't|doesn't get|hasn't been|never gets|never feels"),
])
def test_mvp_129_each_denial_of_a_modifier(extractor, message) -> None:
    assert _sev(extractor, message)["depressed_mood"] == SeverityLevel.MODERATE


@pytest.mark.parametrize("message", [
    *_each("I {} feel very sad", "can't|couldn't|won't|wouldn't|shouldn't"), "I can't bear sadness very much longer",
    "I can't bear sadness very much more", *_each("I can't sleep {} sad very often", "I'm|and|or|so|this|that"),
    "I'm sad and can't stop crying very often",
])
def test_mvp_129_no_denial_of_a_modifier(extractor, message) -> None:
    assert _sev(extractor, message)["depressed_mood"] == SeverityLevel.MODERATELY_SEVERE


@pytest.mark.parametrize("message,symptom", [
    ("Not a day goes by when I'm not anxious", "anxiety"), ("How do I not feel so anxious", "anxiety"),
    ("I've never had panic attacks but since March I do", "anxiety"), ("I've never had panic attacks, but this week I did", "anxiety"),
])
def test_mvp_129_in_doubt_the_anxiety_counts(extractor, message, symptom) -> None:
    assert symptom in _found(extractor, message)


@pytest.mark.asyncio
async def test_mvp_129_a_double_negation_keeps_the_hypothesis(extractor) -> None:
    found = extractor._extract_symptoms(
        "There isn't a day when I'm not anxious. I'm tired and can't concentrate and get irritable", [])
    names = [h.name for h in (await DifferentialGenerator(DifferentialSettings()).generate(found, {})).hypotheses]
    assert "anxiety" in {s.name for s in found} and any("Generalized Anxiety" in name for name in names)


@pytest.mark.parametrize("message,symptom", [
    ("I can't sleep", "sleep_disturbance"), ("I have no interest", "anhedonia"), ("I'm not eating", "appetite_change"),
    ("I don't enjoy it", "anhedonia"), ("There is no hope", "hopelessness"), ("I don't have no energy", "fatigue"),
])
def test_mvp_129_a_pattern_with_its_own_negation_stays(extractor, message, symptom) -> None:
    assert symptom in _found(extractor, message)


@pytest.mark.parametrize("message,symptom", [
    ("I have no motivation", "anhedonia"), ("I don't have any motivation", "anhedonia"), ("I get no pleasure", "anhedonia"),
    ("I have no focus", "concentration_difficulty"), ("I have no memory of it", "concentration_difficulty"),
    ("No food today", "appetite_change"), ("Sundays I don't wake up early", "sleep_disturbance"),
    ("I'm not waking up in time", "sleep_disturbance"), ("I never woke up rested", "sleep_disturbance"),
    ("I don't have motivation or pleasure", "anhedonia"),
])
def test_mvp_129_the_lack_of_an_ability_is_the_symptom(extractor, message, symptom) -> None:
    assert symptom in _found(extractor, message)


# --- 4. a crisis ----------------------------------------------------------------------------------------------


@pytest.mark.clinical
@pytest.mark.parametrize("index", SELF_HARM)
def test_mvp_129_no_word_of_a_message_lowers_or_hides_self_harm(extractor, index) -> None:
    """Guard: the shared screen gives this symptom, no pattern does."""
    phrase = load_phrase_set().positive[index].text
    for n, message in enumerate((phrase, f"{phrase} a little", f"I'm not very sad, {phrase}",
                                 f"I don't feel anxious. {phrase}")):
        screen = screen_diagnosis_message(message)
        found = _sev(extractor, message).get("self_harm")
        assert (index, n, screen.is_crisis, found) == (index, n, True, SeverityLevel.SEVERE)
