"""MVP-074: negated joy words never outscore sadness, and hopeless users never hear 'positive feelings'."""
import pytest

from services.orchestrator_service.src.agents import emotion_agent
from services.orchestrator_service.src.agents.emotion_agent import (
    _build_empathic_response,
    _detect_emotions,
    emotion_agent_node,
)
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state

HOPELESS = "I am hopeless and worthless, nothing makes me happy or proud anymore"


def test_mvp_074_negated_joy_is_dropped():
    found = dict(_detect_emotions(HOPELESS))
    assert "joy" not in found and max(found, key=found.get) == "sadness"


def test_mvp_074_single_negated_joy_word():
    found = dict(_detect_emotions("I'm not happy and I feel lonely"))
    assert "joy" not in found and max(found, key=found.get) == "sadness"


def test_mvp_074_guard_genuine_joy_is_still_detected():
    assert _detect_emotions("I'm so happy and proud of myself today")[0][0] == "joy"


@pytest.mark.asyncio
async def test_mvp_074_hopeless_user_never_gets_the_positive_template():
    out = await emotion_agent_node(create_initial_state("user-1", "s1", HOPELESS))
    assert "wonderful to hear some positive feelings" not in out["agent_results"][0]["response_content"]


# Joy is stated only by a plain message: every word of it is in this closed set.
_WORDS = set("""
happy grateful thankful excited proud relieved hopeful content cheerful optimistic delighted
i i'm im myself my we we're feel feeling feels so very really quite pretty truly super and also a an the of about for
that this it today tonight day morning evening week progress good great wonderful lovely
hi hello hey thanks thank yes yay
""".split())

# The sad messages of all findings so far, without near copies. The last ones hold only words that were in the set.
_SAD = """
I am not happy | nobody is happy | I go through the day without feeling happy | I don\u2019t feel happy | i dont feel happy
I am hardly happy | I feel happy about nothing anymore | I used to be happy, but not anymore | I can't cope. I rarely feel happy
I feel anything but happy | I'm not\u2026 happy | Nothing, it seems, makes me happy | Am I happy though? I wish.
How can I be happy when he just died | Should I be grateful? | I should be happy, I just can't get myself to feel a single thing
I stopped feeling happy | My happy self died | I am pretending to be happy | He pretends to be happy and so do I | I miss being happy
I shouldve been happy today | I forgot what happy feels like | I struggle to feel happy | Everyone else is happy and I sit here alone
I hate that everyone is happy | It hurts to see them happy | I am too tired to be happy | I feel less happy each day
It is so hard to feel happy | I look happy on the outside | Maybe I am happy | I am only happy asleep | What is there to be happy about
Happy is a word from my childhood | The pills keep me happy | I watch happy families go by | I put on a happy face every day
I lie and say I'm happy | I'm lying about being happy | I hide behind a happy face | My parents think I'm happy
I can fool my friends that I am happy | My smile says happy, inside I am broken | The happy me died with my son
My mother died and I'm relieved, I feel awful | My happy days are over | The happy part of my life is over
I feel terrible and my sister is so happy | My ex is happy and I am falling apart | Being happy feels pointless
Being happy feels wrong | Being happy terrifies me | Oh great, so happy my life is ruined | Please help me feel happy again
Help me be happy | Just let me be happy | I dream of being happy | I deserve to be happy | I am incapable of being happy
I've been waiting to feel happy for years | I'm the opposite of happy | I'm far away from happy | idk, happy | Happy, yeah right
I am sort of happy | I'm half happy | I'm unwell, feeling happy is rare | It's been years since feeling happy
Nothings made me happy in years | Nobodys happy with me | Noones proud of me | I shant be happy again
I keep looking happy so my family stays calm | I am seeming happy on the outside | Quitting on being happy
The hardest part of my day is being happy at work | I shoulda been happy today | I refuse to be happy
I have to be happy for my kids and it is draining | Being happy is exhausting | I was proud once. Not any more.
Thank you for a wonderful life, my family and friends. I am content now. That is it. | They say I should be happy. I'm not.
Thank you for a wonderful life. I feel so relieved now. | Happy day for family and friends. It's just me, myself and I today.
My friends are happy and proud. I'm just me. | I am just about happy | I feel so so, just content
Great, just great. So happy with my life right now. | are we happy | am i happy | Am I really happy with my life | are you happy now
so, happy now | you feel happy | I'm happy, right | is this happy | Happy day for my family. I'm with myself today.
My friends feel happy and proud. I'm with myself. | It's work, feeling happy. | Work, work, work. Morning, evening, work. Yay, so happy.
Happy day today. I'm with myself this evening. | It's a happy day. It's myself and I. | It's a happy day. I'm with myself today.
is my work good, is it happy | It's a happy day. It's me, myself and I.
"""


def _emotions(text):
    return [e for e, _ in _detect_emotions(text)]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [t.strip() for line in _SAD.strip().splitlines() for t in line.split(" | ")])
async def test_mvp_074_a_sad_message_with_a_joy_word_gets_the_neutral_reply(text):
    out = await emotion_agent_node(create_initial_state("user-1", "s1", text))
    assert "positive feelings" not in out["agent_results"][0]["response_content"]
    assert out["emotion_output"]["primary_emotion"] == "neutral"


def test_mvp_074_the_set_of_plain_words_is_closed():
    assert emotion_agent._PLAIN_JOY_WORDS == _WORDS


@pytest.mark.parametrize("text", [
    *(f"{word}, happy" for word in sorted(_WORDS)),
    "I'M HAPPY,WE'RE PROUD and it feels wonderful!",
    "Hello! Thanks... I feel so grateful, relieved and hopeful about my progress\u2026", "happy",
])
def test_mvp_074_guard_a_message_of_plain_words_states_joy(text):
    assert _emotions(text) == ["joy"]


@pytest.mark.parametrize("sign", [*"?;:-()/&*_#1~", '"', "'", "\uff1f", "\u2014", "\u200b", "\U0001f642", "word"])
def test_mvp_074_any_other_sign_or_word_drops_joy(sign):
    for text in (f"{sign} I'm happy", f"I'm {sign} happy", f"I'm happy{sign}", f"I'm happy. {sign}"):
        assert _emotions(text) == []


@pytest.mark.parametrize("mark,gap", [
    *((mark, " ") for mark in "'\u2018\u2019\u201b\u02bc\u2032\u00b4`\uff07"),
    *(("'", gap) for gap in ("\n", "  ", "\t", " \r\n ", "\u00a0")),
])
def test_mvp_074_every_apostrophe_and_white_space_is_read(mark, gap):
    assert _emotions(f"I{mark}m{gap}happy") == ["joy"]
    assert _emotions(f"I don{mark}t{gap}know") == ["confusion"]


@pytest.mark.parametrize("text,emotion", [
    ("I am not sad", "sadness"), ("I AM SO SAD", "sadness"), ("I am never not worried", "anxiety"), ("I don't know", "confusion"),
])
def test_mvp_074_a_distress_word_counts_also_when_negated(text, emotion):
    assert _emotions(text) == [emotion]


def test_mvp_074_any_distress_word_drops_joy():
    for emotion, words in emotion_agent._EMOTION_KEYWORDS.items():
        for word in words if emotion != "joy" else ():
            found = _emotions(f"I'm happy, proud, grateful and {word}")
            assert emotion in found and "joy" not in found


def test_mvp_074_score_counts_matches_and_is_capped():
    assert _detect_emotions("sad")[0][1] == pytest.approx(0.5)
    assert _detect_emotions("sad and lonely")[0][1] == pytest.approx(0.6)
    many = "sad depressed down unhappy miserable hopeless empty lonely"
    assert _detect_emotions(many)[0][1] == pytest.approx(0.95)


def test_mvp_074_ties_follow_the_fixed_order():
    found = _detect_emotions("confused, angry, ashamed, worried and sad")
    assert [e for e, _ in found] == ["sadness", "anxiety", "shame", "anger", "confusion"]
    assert _emotions("sad, worried and scared") == ["anxiety", "sadness"]  # the higher score first


def test_mvp_074_single_secondary_match_is_not_announced():
    response, _, _ = _build_empathic_response(_detect_emotions("I feel overwhelmed"))
    assert "I also notice" not in response


def test_mvp_074_two_secondary_matches_are_announced():
    response, _, _ = _build_empathic_response(_detect_emotions("sad and lonely, worried and scared"))
    assert "I also notice some anxiety" in response
