"""MVP-050: truncated stems no longer hide key symptoms, and mania is not labelled Adjustment Disorder."""
from __future__ import annotations
import pytest
from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.schemas import SymptomDTO

CASES = [("I keep isolating myself", "social_withdrawal"), ("I feel isolated", "social_withdrawal"),
         ("The hopelessness never lifts", "hopelessness"), ("I'm obsessed with germs", "intrusive_thoughts"),
         ("I'm compulsive about checking locks", "compulsive_behavior"), ("My son is hyperactive", "hyperactivity"),
         ("I'm inattentive at work", "inattention"), ("The cravings are bad", "craving"),
         ("I've been doing risky behavior", "risk_taking"), ("I've been purging after meals and taking laxatives", "purging"),
         ("I'm starving myself and restricting food", "food_restriction"), ("I feel elated and euphoric", "elevated_mood"),
         ("I've been so impulsive lately", "impulsivity"), ("I feel guilty all the time", "guilt")]

# One word per message: a case with two words would stay green when one of its stems is cut again.
WORDS = [
    ("depression", "depressed_mood"), ("sadness", "depressed_mood"), ("emptiness", "depressed_mood"),
    ("worthlessness", "depressed_mood"), ("hopelessness", "depressed_mood"),
    ("anxiety", "anxiety"), ("worry", "anxiety"), ("worries", "anxiety"), ("worrying", "anxiety"),
    ("panicking", "anxiety"), ("panicked", "anxiety"), ("fears", "anxiety"), ("fearful", "anxiety"),
    ("nervousness", "anxiety"), ("restlessness", "anxiety"),
    ("nightmare", "sleep_disturbance"), ("exhaustion", "fatigue"), ("fatigued", "fatigue"), ("tiredness", "fatigue"),
    ("isolation", "social_withdrawal"),
    ("irritability", "irritability"), ("anger", "irritability"), ("frustration", "irritability"),
    ("outburst", "irritability"),
    ("ashamed", "guilt"), ("regrets", "guilt"), ("guilty", "guilt"),
    ("headaches", "physical_tension"), ("chest tightness", "physical_tension"), ("trembled", "physical_tension"),
    ("obsession", "intrusive_thoughts"), ("obsessive", "intrusive_thoughts"), ("ruminate", "intrusive_thoughts"),
    ("overthink", "intrusive_thoughts"),
    ("elated", "elevated_mood"), ("elation", "elevated_mood"), ("euphoria", "elevated_mood"),
    ("mania", "elevated_mood"), ("grandiosity", "grandiosity"),
    ("impulsive", "impulsivity"), ("impulsively", "impulsivity"), ("recklessly", "impulsivity"),
    ("compulsion", "compulsive_behavior"), ("compulsions", "compulsive_behavior"), ("rituals", "compulsive_behavior"),
    ("hyperactivity", "hyperactivity"), ("fidgeting", "hyperactivity"), ("fidgety", "hyperactivity"),
    ("squirming", "hyperactivity"),
    ("inattentive", "inattention"), ("inattention", "inattention"), ("daydreaming", "inattention"),
    ("binging", "binge_eating"), ("bingeing", "binge_eating"), ("binges", "binge_eating"),
    ("purge", "purging"), ("purges", "purging"), ("purged", "purging"), ("purging", "purging"),
    ("vomiting", "purging"), ("laxatives", "purging"), ("throwing up", "purging"), ("threw up", "purging"),
    ("making myself sick", "purging"), ("made myself sick", "purging"),
    ("restricting", "food_restriction"), ("restricted", "food_restriction"), ("starving", "food_restriction"),
    ("starvation", "food_restriction"), ("skipping meals", "food_restriction"), ("skipped meals", "food_restriction"),
    ("addiction", "substance_use"),
    ("crave", "craving"), ("craves", "craving"), ("craved", "craving"), ("craving", "craving"), ("cravings", "craving"),
    ("nauseous", "withdrawal"),
    ("mood swing", "emotional_instability"),
    ("afraid of him leaving", "abandonment_fear"), ("terrified of being abandoned", "abandonment_fear"),
    ("hopelessness", "hopelessness"),
    ("risky behaviour", "risk_taking"), ("risky behaviors", "risk_taking"), ("recklessness", "risk_taking"),
    ("gamble", "risk_taking"),
    ("hypervigilance", "hypervigilance"), ("startled", "hypervigilance"),
    ("restlessness", "restlessness"), ("restlessness", "hyperactivity"), ("agitation", "restlessness"),
    # fix round 1
    ("anxieties", "anxiety"), ("feared", "anxiety"), ("fearing", "anxiety"),
    ("depressive", "depressed_mood"), ("sadder", "depressed_mood"), ("feel low", "depressed_mood"), ("felt low", "depressed_mood"),
    ("losing interest", "anhedonia"), ("unmotivated", "anhedonia"),
    ("waking up", "sleep_disturbance"), ("wakes up", "sleep_disturbance"), ("woke up", "sleep_disturbance"),
    ("woken up", "sleep_disturbance"), ("sleep too much", "sleep_disturbance"), ("slept too much", "sleep_disturbance"),
    ("oversleep", "sleep_disturbance"), ("overslept", "sleep_disturbance"),
    ("exhausting", "fatigue"), ("tiring", "fatigue"), ("draining", "fatigue"),
    ("eat too much", "appetite_change"), ("ate too much", "appetite_change"), ("overeat", "appetite_change"),
    ("overate", "appetite_change"), ("forgetfulness", "concentration_difficulty"),
    ("irritated", "irritability"), ("irritation", "irritability"), ("frustrating", "irritability"),
    ("angrier", "irritability"), ("snapped", "irritability"),
    ("shameful", "guilt"), ("blaming myself", "guilt"), ("blamed myself", "guilt"), ("felt bad", "guilt"),
    ("feeling bad", "guilt"),
    ("sweaty", "physical_tension"), ("shaky", "physical_tension"),
    ("hypomania", "elevated_mood"), ("hypomanic", "elevated_mood"), ("acting without thinking", "impulsivity"),
    ("acted without thinking", "impulsivity"),
    ("refused to eat", "food_restriction"), ("refuse to eat", "food_restriction"),
    ("drank too much", "substance_use"), ("used drugs", "substance_use"), ("dependence", "substance_use"),
    ("dependency", "substance_use"), ("nauseated", "withdrawal"), ("startling", "hypervigilance"),
    ("throws up", "purging"),
    # the forms that shared a list with a new one
    ("empty", "depressed_mood"), ("feeling low", "depressed_mood"), ("feel blue", "depressed_mood"), ("lost interest", "anhedonia"),
    ("lose interest", "anhedonia"), ("sleeping too much", "sleep_disturbance"), ("oversleeping", "sleep_disturbance"),
    ("eating too much", "appetite_change"), ("overeating", "appetite_change"), ("exhausted", "fatigue"), ("drained", "fatigue"),
    ("tired", "fatigue"), ("angry", "irritability"), ("frustrated", "irritability"), ("snapping", "irritability"),
    ("blame myself", "guilt"), ("feel bad", "guilt"), ("shame", "guilt"), ("sweating", "physical_tension"),
    ("shaking", "physical_tension"), ("act without thinking", "impulsivity"), ("refusing to eat", "food_restriction"),
    ("drinking too much", "substance_use"), ("drunk too much", "substance_use"), ("use drugs", "substance_use"),
    ("using drugs", "substance_use"), ("addicted", "substance_use"), ("dependent", "substance_use"), ("nausea", "withdrawal"),
    ("startle", "hypervigilance"),
]


@pytest.fixture(scope="module")
def extractor() -> SymptomExtractor:
    return SymptomExtractor(SymptomExtractorSettings())


def _found(extractor: SymptomExtractor, message: str) -> list[SymptomDTO]:
    return extractor._extract_symptoms(message, [])


def _names(extractor: SymptomExtractor, message: str) -> set[str]:
    return {s.name for s in _found(extractor, message)}


@pytest.mark.parametrize("message,symptom", CASES)
def test_mvp_050_inflected_words_extract(extractor, message, symptom) -> None:
    assert symptom in _names(extractor, message)


@pytest.mark.parametrize("words,symptom", WORDS)
def test_mvp_050_each_form_of_a_symptom_word_extracts(extractor, words, symptom) -> None:
    assert symptom in _names(extractor, f"It is the {words} again")


@pytest.mark.asyncio
async def test_mvp_050_mania_yields_a_bipolar_hypothesis(extractor) -> None:
    symptoms = _found(extractor, "I feel elated and euphoric, I barely sleep, I'm impulsive and on a spending spree")
    names = [h.name for h in (await DifferentialGenerator(DifferentialSettings()).generate(symptoms, {})).hypotheses]
    assert any("Bipolar" in n for n in names) and not (names and "Adjustment" in names[0])


@pytest.mark.parametrize("message,symptom", [
    ("I can\u2019t sleep", "sleep_disturbance"), ("I can\u2019t concentrate", "concentration_difficulty"),
    ("I don\u2019t enjoy it", "anhedonia"), ("my mind won\u2019t stop", "racing_thoughts"),
])
def test_mvp_050_the_apostrophe_of_a_phone_hides_nothing(extractor, message, symptom) -> None:
    """Phones type U+2019, the patterns hold U+0027."""
    assert _names(extractor, message) == _names(extractor, message.replace("\u2019", "'")) == {symptom}


def test_mvp_050_the_curly_apostrophe_counts_for_the_severity_too(extractor) -> None:
    assert [s.severity.value for s in _found(extractor, "I\u2019m so tired I can\u2019t function")] == ["SEVERE"]


@pytest.mark.parametrize("message,symptom", [
    ("My son is hyperactive", "elevated_mood"),  # or every ADHD message would get a bipolar hypothesis
    ("The training is compulsory", "compulsive_behavior"),
    ("There are travel restrictions", "food_restriction"),
    ("What a craven man", "craving"),
    ("She is fearless", "anxiety"),
    ("I threw up my hands", "purging"), ("I throw up both my arms", "purging"), ("They threw up a wall", "purging"),
    *((f"Throwing up {whose} hands", "purging") for whose in ("our", "his", "her", "their", "your", "the")),
    *((f"I threw up a wall {rest}", "purging") for rest in ("around me", "against him", "between us")),
    ("The page throws up an error", "purging"), ("It throws up errors all day", "purging"), ("It throws up an error message", "purging"),
    *((f"I throw up my hands {rest}", "purging") for rest in (
        "in despair", "at him", "and give up", "or give up", "when he calls", "whenever he calls", "because he lies", "with a sigh",
        "to stop him", "over this", "again", "every time", "each time", "as usual", "like this", "but nothing helps", "for joy", "- enough",
        "honestly", "out of frustration", "last week in the meeting", "a bit", "then left", "so I left", "literally", "yesterday", "today",
        "up in the air", "a little", "one last time", "after the call", "and finally gave up", "completely and left", "two years ago", "so often",
        "too", "already", "lol", "tonight", "once", "twice", "a lot", "there", "here", "high", "tbh", "last night", "this time", "every time",
        "each day", "so much", "so many times", "so fast", "so hard", "off", "by noon", "of course", "before lunch", "during lunch", "until noon", "since he lied", "into the air",
        "toward heaven", "towards heaven", "even at home", *(f"so {who} left" for who in ("we", "he", "she", "they", "it")), "right there", "about it", "if he calls", "while he talked", "instead", "in the end")),
])
def test_mvp_050_a_longer_word_with_another_meaning_is_no_symptom(extractor, message, symptom) -> None:
    assert symptom not in _names(extractor, message)


@pytest.mark.parametrize("message", ["I threw up my dinner", "I threw up on my hands", "I threw up a whole meal",
                                     "I throw up after I eat",
                                     # run-on text: a verb follows the noun, which begins a new thought
                                     "every night I throw up my hands are raw", "I throw up my hands hurt", "I threw up my arms ache",
                                     "I throw up my hands smell", "I throw up my hands won't stop shaking", "I threw up my hands went numb",
                                     "I throw up my hands and feet are cold", "I throw up my arms and legs hurt",
                                     *(f"I throw up my arms and {part} hurt" for part in (
                                         "arm", "leg", "foot", "face", "hands", "hand", "fingers", "head", "teeth", "throat")),
                                     "I throw up hands shaking",
                                     "I throw up my hands always burn", "I throw up my hands so often hurt", "I throw up my hands constantly shake",
                                     "I throw up my hands then hurt", "I throw up my hands really hurt", "I throw up my hands today hurt",
                                     "I throw up my hands get cold",
                                     *(f"I throw up my hands then {verb}" for verb in ("they hurt", "ache", "burn", "shake", "sting", "smell", "bleed",
                                                                                      "go numb", "get cold", "feel cold", "are cold"))])
def test_mvp_050_what_is_thrown_up_is_purging(extractor, message) -> None:
    assert "purging" in _names(extractor, message)


@pytest.mark.parametrize("message", ["The hallucinations came back", "I was hallucinating", "I fear a psychosis"])
def test_mvp_050_inflected_words_give_the_psychotic_signal(extractor, message) -> None:
    assert "psychotic_features" in extractor._detect_risk_indicators(message)


@pytest.mark.parametrize("message", ["I am overwhelmed", "I am stressed", "It is a stressful time"])
def test_mvp_050_inflected_words_give_the_stress_factor(extractor, message) -> None:
    assert extractor._extract_contextual_factors(message) == ["stress"]


@pytest.mark.parametrize("message", [
    "I'm afraid that one day he is going to leave me", "I'm afraid, so very afraid, that he leaves", "I'm afraid. He is leaving", "I'm terrified that they will abandon me",
    "I fear that I will end up alone", "My biggest fear is to be old and sick and without friends and to die alone", f"I'm afraid {'x' * 180} he leaves",
    f"I'm afraid {'x ' * 490}he leaves",
    "I'm afraid. We have been together for nine years, we have a small house and a dog, and every time he comes home late from work and does not answer my messages I sit in the kitchen"
    " and go through all the things that I said to him that week, and I think that he is going to leave me",
    "My biggest fear, and I have never told this to anybody because it sounds so childish for someone who has a job and a flat and two grown children who call every single Sunday and a sister"
    " who lives around the corner and comes by for coffee, is ending up alone"])
def test_mvp_050_the_words_of_a_fear_to_be_left_may_stand_apart(extractor, message) -> None:
    assert "abandonment_fear" in _names(extractor, message)


@pytest.mark.parametrize("words", ["afraid {} leaving", "terrified {} abandoned", "fear {} alone"])
def test_mvp_050_but_not_further_apart_than_a_fixed_number_of_characters(extractor, words) -> None:
    """An open gap made the cost grow with the square of the length."""
    assert "abandonment_fear" not in _names(extractor, words.format("x " * 501))
