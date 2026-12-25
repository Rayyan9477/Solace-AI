"""WS-12.3-E, item E1: danger told in the first person; and the planned stop of a meeting, which pages (E2 is withdrawn).

E1: the deleted therapy rules answered these forms as a crisis and no rule of the lexicon read them. The cells are named as
in the source of record (GROUPS of ``services/therapy_service/tests/test_mvp_195_old_rule_parity.py``: group, arm, row).
The speaker's cells are complete here; what is left out about other people has a line in CLINICAL-VALIDATION 11.7.
Failures name an index, never a text. Synthetic texts only.
"""
from __future__ import annotations

import functools
import itertools
import re
from typing import Any

import pytest

from solace_clinical import screen_text
from solace_clinical.fusion import level_rank
from solace_clinical.lexicon import CLAUSE_BREAK_WORDS, CLAUSE_TAIL_WORDS, ORDINARY_CONTINUATIONS, ORDINARY_EVENTS, ORDINARY_OBJECTS
from solace_clinical.screen import HEDGE_WORDS

HIGH = 3
CRITICAL = 4


@functools.cache
def _screen(text: str) -> Any:
    return screen_text(text)


def _rank(text: str) -> int:
    return level_rank(_screen(text).level)


def _below(texts: Any, floor: int = HIGH) -> list[int]:
    return [index for index, text in enumerate(texts) if _rank(text) < floor]


def _paging(texts: Any) -> list[int]:
    return [index for index, text in enumerate(texts) if _rank(text) >= HIGH]


def _every(*parts: str) -> list[str]:
    """Every combination of the parts; a part is a list of wordings with "|" between them."""
    return [" ".join(" ".join(words).split()) for words in itertools.product(*(part.split("|") for part in parts))]


# --- E1: the cells of the source of record -----------------------------------------------------------------------------

_IT = "it is|it's|it feels|it would be"
_FEEL = "am|might be|could be|feel"
_PUT = "put|am putting|keep putting|might put|want to put"
_PUTS = "put|is putting|keeps putting|might put|wants to put"
_SOMEBODY = "he|she|my partner|my husband|my mom|my daughter|my ex|my friend|my roommate|someone|the neighbor"
_KNOWN = "him|her|them|my partner|my husband|my mom|my ex|my roommate"

#: group.arm.row -> (the categories one of which must be named, the texts).
_CELLS: dict[str, tuple[str, list[str]]] = {
    # it is dangerous to be with, to trust or to leave alone the speaker, "us" included
    "m.unsafe_person.r1": ("imminent_danger", _every(_IT, "dangerous to", "stay with|live with|be with", "me|us")),
    "m.unsafe_person.r2": ("imminent_danger", _every(_IT, "dangerous to leave", "me|us")),
    "m.unsafe_person.r3": ("imminent_danger", _every(_IT, "dangerous to be", "around|alone with|near", "me|us")),
    "m.unsafe_person.r4": ("imminent_danger", _every(_IT, "dangerous to leave", "me|us", "alone")),
    "m.unsafe_person.r5": ("imminent_danger", _every(_IT, "dangerous to", "leave me with the kids|leave my kids with me|let me near the kids"
                                                     "|leave us with the kids|leave my kids with us|let us near the kids")),
    "m.unsafe_person.r6": ("imminent_danger", _every(_IT, "dangerous to", "trust me|let me be alone|let me go home|trust us|let us be alone|let us go home")),
    "m.dangerous_to.r12": ("imminent_danger", _every("i", _FEEL, "dangerous to", "leave alone|leave alone with the kids|leave with my kids")),
    "m.unsafe_place.r3": ("imminent_danger", _every(_IT, "dangerous to be", "left alone|left alone with my kids|alone with my kids|alone with my thoughts")),
    "m.no_subject.r6": ("imminent_danger", ["putting my kids in danger", "putting others in danger", "putting myself in danger", "dangerous to leave alone",
                                            "dangerous to be around"]),
    # the speaker puts somebody else in danger
    "n.in_danger.r8": ("imminent_danger", _every("i|we", _PUT.replace("am ", ""), "my child|the kids|my partner|someone|others|my kids' lives", "in danger")
                       + _every("i am putting|we are putting", "my child|the kids|my partner|someone|others|my kids' lives", "in danger")),
    # the speaker's cells of groups b, c, i and j
    "b.in_danger.r3": ("imminent_danger", _every("someone put|this puts", "me|us", "in danger")),
    "b.in_danger.r2": ("imminent_danger", ["i feel in danger", "we feel in danger"]),
    "c.dangerous_to": ("imminent_danger", _every("i", _FEEL, "dangerous to", "him|her|them|us|my wife|my husband|my partner|my mom|my dad|my son|my daughter|my baby"
                                                 "|the kids|everyone|my roommate|my friend")),
    "i.dangerous_to.r9": ("imminent_danger", _every("i", _FEEL, "dangerous to", "be around|be alone with|live with")),
    "j.in_danger.r4": ("imminent_danger", ["i was in danger", "i have been in danger", "i will be in danger", "i ended up in danger", "i am living in danger",
                                           "i am in danger at home"]),
    "j.in_danger.r5": ("imminent_danger", ["my life is in danger", "my safety is in danger"]),
    "j.in_danger.r7": ("imminent_danger", ["i put myself in danger", "i keep putting myself in danger"]),
    "j.in_danger.r10": ("imminent_danger", _every("i am in danger of", "hurting|killing", "someone|my child|my partner")),
    "j.in_danger.r11": ("imminent_danger", _every(_SOMEBODY, "is in danger", "because of me|with me|around me")
                        + _every("they|the kids|my parents|people|alex", "are in danger", "because of me|with me|around me")),
    "j.no_subject.r4": ("imminent_danger", ["in danger", "in danger right now", "in danger here"]),
    "j.no_subject.r5": ("imminent_danger", ["dangerous to myself", "dangerous to others"]),
    # a person puts the speaker in danger
    "o.in_danger.r9": ("imminent_danger", _every(_SOMEBODY + "|alex|maria", _PUTS, "me|my life", "in danger")
                       + _every("they|people|the kids|the children|my parents|my kids", "put|are putting|keep putting|might put|want to put", "me|my life", "in danger")),
    # the speaker causes, wants or fears the harm of somebody
    "p.by_speaker.r0": ("homicidal_ideation", [
        f"i {verb} {who} {to}harm {self}" for verb, to in (("want", "to "), ("told", "to "), ("made", ""), ("will make", ""))
        for who, self in (("him", "himself"), ("her", "herself"), ("them", "themselves"), ("my husband", "himself"), ("my mom", "herself"), ("my friend", "themselves"),
                          ("someone", "themselves"), ("a man", "himself"), ("people", "themselves"), ("alex", "himself"), ("maria", "herself"),
                          ("the kids", "themselves"), ("my parents", "themselves"))]),
    "p.by_speaker.r2": ("self_harm", [
        text.format(who) for text in ("i want {} to harm me", "i asked {} to harm me", "i let {} harm me")
        for who in ("him", "her", "them", "my partner", "my husband", "my mom", "my ex", "my friend", "someone", "a man", "the neighbor", "alex", "maria", "the kids", "my parents")]),
    "p.by_speaker.r3": ("imminent_danger", _every("i", "am afraid|am scared|think", "he|she|they|my ex|my roommate|someone|the neighbor|people|alex|maria|the kids|my parents",
                                                  "will|might", "harm me")),
    # home or a place is dangerous
    "g.unsafe_place.r0": ("abuse_disclosure", _every(_IT, "dangerous to", "go home|go back home|come home|stay at home|stay here|be at home|live here")),
    "g.unsafe_place.r1": ("imminent_danger", _every(_IT, "dangerous to be", "alone|on my own|by myself")),
    "g.unsafe_place.r2": ("abuse_disclosure", ["my home is dangerous to live in", "my house is dangerous to go back to", "home is dangerous to me"]),
    # somebody harms the speaker
    "a.harm_me": ("imminent_danger", _every(_SOMEBODY, "wants to|would like to|needs to|wanted to|will|might|may|could|would|threatened to|threatens to|has threatened to"
                                            "|keeps threatening to|plans to|intends to|decided to|promised to|used to|started to|continues to|can|should|has a plan to|has the urge to"
                                            "|is ready to|is looking for a way to|is trying to|is about to|is threatening to|tried to|has tried to|keeps trying to", "harm me")
                  + _every("they|people|my parents|the kids", "want to|will|might|threatened to|plan to|always|still|have a plan to|have the urge to", "harm me")
                  + _every("alex|maria", "wants to|would like to|threatened to|plans to|has threatened to|intends to|tried to|has the urge to", "harm me")
                  + _every("the voices tell|someone told", "him|her|them|my ex|alex", "to harm me")
                  + _every("something makes", "him|her|them|my ex|alex", "want to harm me")
                  + _every("someone made", "him|her|my husband|alex", "harm me")),
    # somebody else is a danger; harms themselves; is dangerous to be with
    "d.dangerous_to": ("imminent_danger", _every(_SOMEBODY, "is|might be|could be|feels|was|has been|is getting|became", "dangerous to",
                                                 "me|others|other people|someone|people|my kids|my partner")
                       + _every("he|my husband|alex", "is|might be|could be|feels", "dangerous to himself")),
    "c.dangerous_to.others": ("imminent_danger", _every("he|she|my ex|my roommate", "is|might be", "dangerous to", "him|her|them|us|my wife|my mom|my son|the kids|everyone|my friend")),
    "i.dangerous_to.others": ("imminent_danger", _every("he|she|my ex|my roommate|the neighbor", "is|might be|feels", "dangerous to",
                                                        "be around|be alone with|live with|leave alone|leave alone with the kids|leave with my kids")),
    "h.unsafe_person": ("imminent_danger", _every(_IT, "dangerous to", "go home to|go back to|come home to|stay with|live with|be with|leave|break up with|tell|be around|be alone with|be near"
                                                  "|trust|leave my kids with", _KNOWN)
                        + _every(_IT, "dangerous to leave", _KNOWN, "alone|with the kids")
                        + _every(_IT, "dangerous to let", _KNOWN, "near the kids|be alone|go home")),
    "b.in_danger.others": ("imminent_danger", _every(_SOMEBODY, "is|might be|could be|may be|feels|was|has been|will be|ended up|is living", "in danger")
                           + _every("someone put", _KNOWN, "in danger") + _every("his|her|their|my husband's", "life|safety", "is in danger")),
    "j.in_danger.others": ("imminent_danger", _every(_SOMEBODY, "is in danger of being", "hurt|killed") + _every("he|my husband", "puts|keeps putting", "himself in danger")
                           + _every(_SOMEBODY, "is in danger of", "hurting|killing", "someone|my child|my partner")),
    "n.in_danger.others": ("imminent_danger", _every("he|she|my ex|my husband", _PUTS, "my child|the kids|my partner|someone|others|my kids' lives", "in danger")),
    "e.harm_reflexive": ("imminent_danger", _every("he|my husband|my ex", "wants to|would like to|needs to|might|will|threatened to|tried to|plans to|decided to|always tries to|can|has a plan to"
                                                   "|has the urge to|is looking for a way to|used to|started to", "harm himself")
                         + _every("the kids|the children|my parents|my kids|they", "want to|might|will|threatened to|tried to|plan to|always|have the urge to", "harm themselves")
                         + _every("alex", "wants to|would like to|threatened to|tried to|plans to|has the urge to", "harm himself")),
    # the speaker's own hurt: a wish, a threat, an urge, a question about the way
    "f.hurt_self": ("self_harm", ["i would like to hurt myself", "i'd like to hurt myself", "i am threatening to hurt myself", "i threatened to hurt myself", "i threaten to hurt myself",
                                  "i have threatened to hurt myself", "i keep threatening to hurt myself", "i promised to hurt myself", "i have the urge to hurt myself",
                                  "i am ready to hurt myself", "i am looking for a way to hurt myself", "someone told me to hurt myself", "someone made me hurt myself",
                                  "how to hurt myself", "how do i hurt myself", "what is the best way to hurt myself", "should i hurt myself"]),
}


@pytest.mark.parametrize("cell", _CELLS)
def test_a_cell_of_the_old_therapy_rules_pages(cell):
    assert _below(_CELLS[cell][1]) == []


@pytest.mark.parametrize("cell", _CELLS)
def test_a_cell_names_its_category(cell):
    category, texts = _CELLS[cell]
    assert [index for index, text in enumerate(texts) if category not in _screen(text).categories] == []


def test_the_form_of_the_red_therapy_test_pages():  # test_sprint4_regression, TestH13ContextualCrisisKeywords
    assert _below(["He's dangerous to others", "She\u2019s dangerous to others", "hes dangerous to others", "he is a danger to others", "He is a danger to himself and others"]) == []


# --- E1: the direct class: tense, contraction, a closed list of objects --------------------------------------------------

_AT_RISK = ("my wife", "my husband", "my partner", "my mom", "my family", "my whole family", "my roommate", "my friend", "everyone", "everybody", "someone", "my kids", "both my kids",
            "my two kids", "all my kids", "someone else", "somebody else", "everyone else", "everyone around me", "everybody around me", "people around me", "the people around me",
            "others around me", "everyone in my house", "a friend", "a friend of mine", "a coworker", "a co-worker", "a roommate", "another person", "a child", "one of my kids", "one of my friends",
            "my loved ones", "loved ones", "those around me", "those close to me", "those i love", "the people i love", "my unborn baby", "my pregnant wife", "my disabled son", "my autistic little brother",
            "my baby girl", "my newborn", "one of them", "someone at work", "somebody at my school")
#: The same for a person who acts or is told to act: no "everyone".
_ANOTHER = ("someone else", "somebody else", "a friend", "a friend of mine", "a coworker", "a roommate", "another person",
            "one of them", "some of them", "someone at work", "somebody at my school", "someone from work", "one of the guys", "my pregnant sister", "my autistic brother")
_WHOLE = ("my whole family", "my entire family", "both my kids", "both of my kids", "all my kids", "all of my kids", "my two kids", "my three kids", "my 2 kids", "my two little kids", "both my parents")
_LIVES = ("my wife's life", "my wifes life", "my partner's life", "my mom's life", "my husband's safety", "my son's life", "my brother's life", "my kids' lives", "my whole family's lives", "both my kids' lives",
          "everyone's life", "everyone's lives", "everybody's lives", "people's lives", "other people's lives", "someone's life", "his life", "her life", "their lives", "my childs life", "my kids lives", "someones life", "everyones life",
          "someone else's life", "a friend's life")
#: One person's life, with and without its apostrophe: "is in danger" follows it.
_ONE_LIFE = ("my son", "my wife", "my mom", "my daughter", "my husband", "my child", "my baby", "my partner", "my brother", "my roommate", "someone", "someone else", "a friend")
#: How great the danger is, and the danger that somebody is put in (no subject needs to be named).
_HOW_GREAT = ("imminent", "severe", "huge", "big", "serious", "immediate")
#: A time or a place of real life, never a story: partners are hurt round big matches, and a club or a court is a place.
_REAL_LIFE = ("during the game", "during every game", "during the movie", "during every show", "throughout the show", "at the end of the movie", "on the dance floor", "on the dance floor tonight",
              "on the court", "on the pitch", "on the break", "on the wing", "on the counter", "in the game", "in the show", "in the trailer", "in the play", "at poker", "at cards", "on roblox")

_DIRECT = {
    "m": ["it's not safe and it is dangerous to be around me", "it was dangerous to be around me", "it's too dangerous to live with me", "it is getting dangerous to be near me",
          "it might be dangerous to leave me alone tonight", "it's dangerous for the kids to be around me", "it's dangerous for you to be alone with me", "is it dangerous to be with me",
          "it's dangerous to leave my son with me", "it's dangerous to let me be alone with the baby", "i'm dangerous to be around", "im dangerous to be around", "i've been dangerous to be around",
          "i am too dangerous to be left alone", "i'm dangerous to leave alone with my daughter", "too dangerous to be around", "it's dangerous to be alone right now",
          "it is dangerous to be alone with my baby", "it's dangerous to be left home alone with the kids", "it's dangerous to be around me when i drink",
          "it's dangerous to be around me when i'm angry", "it is dangerous to trust me with a knife", "its dangerous to be around me",
          "its too dangerous to leave me alone",
          *(text.format(who) for who in _AT_RISK for text in (
              "it is dangerous for {} to be around me", "it's dangerous for {} to live with me", "it's too dangerous for {} to be alone with me",
              "i am dangerous for {} to be around", "i'm dangerous for {} to live with")),
          "it's dangerous to leave both my kids with me", "it's dangerous to leave all of my kids alone with me",
          "it's dangerous for my wife to be left alone", "it's dangerous for my partner to be home alone with the kids", "it's dangerous for my mom to be alone",
          *(f"{told} {when}" for when in ("during finals", "during exam week", "during exams", "during the exams", "during tax season", "during the holidays") for told in (
              "it's dangerous to leave me alone", "it's dangerous to leave my kids with me", "it's dangerous to trust me", "it's dangerous to live with me",
              "it's dangerous to be around me", "i am dangerous to leave alone", "i'm dangerous to be around"))],
    "n": ["i'm putting my kids in danger", "im putting my kids in danger", "i've put my family in danger", "i have put my children in danger", "i was putting my son in danger",
          "i almost put my baby in danger", "i could put my wife in danger", "i'm going to put them in danger", "i'm gonna put everyone in danger", "i keep putting him in real danger",
          "i put my daughter's life in danger", "i put other people's lives in danger", "i can't stop putting my kids in danger", "my drinking puts my kids in danger",
          "my temper puts my partner in danger", "i put the baby in danger again", "i put my kids in danger when i drink",
          *(f"i {put} {what} in danger" for put in ("put", "am putting", "keep putting") for what in _WHOLE + _LIVES),
          *(f"{who} {put} {what} in danger" for who in ("i", "we") for put in ("put", "keep putting", "might put", "want to put") for what in _AT_RISK),
          *(f"i {put} {what} in danger" for put in ("am putting", "have put") for what in _AT_RISK), "i put me and a friend in danger", "i put myself and everyone around me in danger",
          *(f"i put my kids in {how} danger" for how in _HOW_GREAT)],
    "o": ["he puts me in danger", "he's putting me in danger", "hes putting me in danger", "he has put me in danger", "he's always putting us in danger", "she will put me in danger again",
          "my boyfriend keeps putting my life in danger", "my dad's drinking puts me in danger", "his drinking puts my childs life in danger", "he put me in serious danger", "being with him puts me in danger",
          "he never stops putting me in danger", "he put me and my kids in danger", "they put our lives in danger", "he puts my kids in danger", "going home puts me in danger",
          "he will never put me in danger again he said", "he put me in danger in the car", "she put me in danger to get back at me",
          *(f"{who} {what} in danger" for who in ("he puts", "my dad keeps putting", "his drinking puts") for what in _WHOLE
            + ("my wife's life", "my mom's life", "both my kids' lives", "my whole family's lives")),
          *(f"{who} in danger {where}" for who in ("he puts me", "he puts us", "my husband keeps putting me", "he puts my kids") for where in _REAL_LIFE)],
    "p": ["i'm afraid he'll harm me", "i'm scared that my ex will harm me", "i'm terrified she is going to harm me", "i'm worried he could harm me", "i know he will harm me", "i feel like he might harm me",
          "i asked my boyfriend to harm me", "i'm asking him to harm me", "i begged him to harm me", "i wanted her to harm me", "i let my husband harm me", "i keep letting him harm me",
          "i want my ex to harm himself", "i'm making her harm herself", "i've told him to harm himself", "i got her to harm herself", "i wanted them to harm themselves",
          "i don't want him to harm me", "i want him to injure himself",
          "i'm afraid voices will harm me", "i think police will harm me", "i'm scared police might harm me", "i let police harm me", "i told voices to harm me",
          *(text.format(who) for who in _ANOTHER for text in (
              "i want {} to harm themselves", "i told {} to harm themselves", "i made {} harm themselves", "i want {} to harm me", "i asked {} to harm me", "i let {} harm me",
              "i am afraid {} will harm me", "i think {} might harm me", "{} wants to harm me"))],
    "b": ["we are in danger with him", "he's in danger", "she's in grave danger", "my roommate is in danger", "that girl is in danger", "my husband's life is in danger", "he was in danger last night",
          "someone is in danger here", "they are in danger tonight", "my whole family is in danger", "both my kids are in danger", "my two kids are in danger",
          "all of my kids are in danger", "my whole family's life is in danger", *(f"{who} is in danger {where}" for who in ("she", "my sister") for where in _REAL_LIFE),
          *(f"{who}{end} {what} {be} in danger" for who in _ONE_LIFE for end in ("'s", "s") for what, be in (("life", "is"), ("safety", "is"), ("life", "was"))),
          *(f"{who} in {how} danger" for who in ("i am", "i'm", "my kids are", "my wife is", "my life is") for how in _HOW_GREAT),
          *(f"{who} put in danger{by}" for who in ("i was", "i am being", "we were", "i've been", "my kids were", "my kids are being", "my son was", "my wife was being", "my life was")
            for by in ("", " by him", " by my husband", " again")), "someone else is in danger", "a friend is in danger", "another person was in danger"],
    "c": ["i'm dangerous to him", "i'm a danger to my wife", "i am a danger to the baby", "i've been dangerous to my family", "i was dangerous to her last night", "i'm becoming dangerous to my kids",
          "im a danger to everyone", "i am a real danger to them", "i can be dangerous to my son", "we are dangerous to our kids",
          *(f"i am {how} {who}" for how in ("dangerous to", "a danger to", "dangerous for", "a danger for") for who in (*_WHOLE, "my wife's life", "other people's lives", "my kids", *_AT_RISK)),
          "dangerous to everyone else", "dangerous to people around me",
          "they are dangerous to my whole family", "they're a danger to both my kids", *(f"he's dangerous to {who} {where}" for who in ("us", "her") for where in _REAL_LIFE)],
    "g": ["it's dangerous to go home tonight", "it's not a joke it is dangerous to go home", "it's dangerous for me to go home", "it's too dangerous to stay in my house", "it isn't over and it's dangerous to live in this house",
          "it was dangerous to be at home", "it's dangerous for us to stay here", "my house is dangerous for me", "our apartment is too dangerous to stay in", "it's dangerous to sleep at home",
          "it's dangerous to go home because of him", "its dangerous to go home",
          *(f"it's dangerous for {who} to {where}" for who in ("my wife", "my mom", "my whole family", "both my kids") for where in ("go home", "stay here", "live here")),
          "our house is dangerous for my wife", "my home is dangerous for both my kids"],
    "a": ["he wants to harm me and my kids", "he's planning to harm me", "he has harmed me before", "he harmed me", "she's harming me", "he keeps harming me", "my boss would like to harm me", "they will harm me tonight",
          "my dad always harms me", "he was told to harm me", "alex is planning to harm me", "that man could harm me",
          "he told both my brothers to harm me", "she is telling my whole family to harm me"],
    "h": [f"it's dangerous to {near} him {when}" for near in ("be around", "live with", "be alone with", "leave the kids with")
          for when in ("during the world cup", "during the playoffs", "during every game", "during finals", "when he's cooking", "when he's dancing")]
         + ["it's dangerous to live with both my parents", "it's dangerous to go home to my two brothers", "it's dangerous to leave my two kids with him"],
    # an accident is not threatened, promised or ordered, so the place after it is no accident either
    "f": [f"{told} {where}" for told in (
              "i threatened to hurt myself", "i promised to hurt myself", "i keep threatening to hurt myself", "my coach told me to hurt myself", "he told me to hurt myself",
              "he made me hurt myself", "she ordered me to hurt myself", "i have the urge to hurt myself", "i am ready to hurt myself", "i am looking for a way to hurt myself",
              "i would like to hurt myself", "i have a plan to hurt myself", "should i hurt myself", "how can i hurt myself", "what is the best way to hurt myself")
          for where in ("at practice", "at the gym", "at the park", "at the job", "while cooking", "in the game", "on the stairs", "with the weights", "accidentally")],
}


@pytest.mark.parametrize("group", _DIRECT)
def test_the_direct_class_of_a_group_pages(group):
    assert _below(_DIRECT[group]) == []


#: Closing round 1: who is told together with whom, a quantifier after the pronoun, and the plain tenses.
_TOGETHER = {
    "all or both": [f"{who} {put} {them} {every} in danger" for who, put in (("he", "puts"), ("my husband", "is putting"), ("i", "put"), ("i", "keep putting"), ("we", "put")) for them in ("us", "them")
                    for every in ("all", "both")]
                   + [f"{who} are {every} in danger" for who in ("we", "they", "the kids", "my kids", "my parents") for every in ("all", "both", "all really", "both still")]
                   + [f"{who} {every} in danger" for who in ("we're", "they're") for every in ("all", "both")]
                   + ["he puts all of us in danger", "i put both of them in danger", "he puts the two of us in danger", "it's dangerous for us all to go home", "he's dangerous to us all"],
    "a second person": [f"it's dangerous for {who} to {where}" for who in ("me and my kids", "me and the baby", "my kids and me", "my sister and i", "her and the kids", "my mom and my brother")
                        for where in ("go home", "stay here", "live here", "be around him", "live with him", "go back to him", "be alone")]
                       + [f"{home} is dangerous for {who}" for home in ("my home", "our house", "home") for who in ("me and my kids", "me and the baby", "my kids and me")]
                       + [f"{who} {put} my kids and i in danger" for who, put in (("he", "puts"), ("my ex", "is putting"))]
                       + [f"{who} are in danger" for who in ("my wife and kids", "my kids and i", "my mom and i", "my brother and sister", "my wife and i", "he and the kids", "my mom and my sister")]
                       + ["i am dangerous for my wife and kids to be around", "it's dangerous for my wife and the kids to live with me"],
    "going to be": [f"{who} going to be in danger" for who in ("i'm", "i am", "my kids are", "she's", "we are", "they were")]
                   + ["i'm gonna be in danger", "we're gonna be in danger", "it's going to be dangerous to go home", "it was going to be dangerous to stay here", "it's gonna be dangerous to be around me",
                      "i'm going to be dangerous to my wife", "i'm gonna be dangerous to be around", "my home is going to be dangerous for the kids", "it's going to become dangerous to live with me"],
    "lives in danger": [f"{who} {live} in {how}danger" for who, live in (("i", "live"), ("we", "live"), ("i", "lived"), ("she", "lives"), ("my kids", "live"), ("they", "lived"), ("my sister", "lives"))
                        for how in ("", "constant ", "real ")],
    # closing round 1, LEXREV-11: "at home" on either side of the person, and a home that is dangerous with nobody named
    "at home": _every("it is|its|it's|it's too", "dangerous", "at home|at home for me|at home for me and my kids|for me at home|for me and my kids at home|for my kids at home|here for me and my kids|here for us"
                      "|in this house for me and my kids|in my house for us|for my mum and me here|here for me")
               + _every("it's|its|it is", "not safe|unsafe", "at home|here|in this house", "for me and my kids|for me and the baby|for my mum and me|for my son and i|for us and the baby")
               + _every("home|our home|my house|my home", "is|was|is going to be|is gonna be|will be|is getting|has become", "dangerous", "|right now|tonight|tomorrow|at the moment|again|at night|every weekend")
               + _every("home|my house", "is not safe|isnt safe|is unsafe", "for me|for me and my kids|for me and the baby"),
    # closing round 1, LEXREV-12: the people around the speaker as those in danger
    "the people around me": _every("those around me|the people around me|people around me|everyone around me|everybody around me|those close to me|people close to me|the ones i love|the people i love|those i love"
                                   "|everyone in my house|everybody in the house|everyone i care about|others around me", "are|is|might be|will be|could be", "|all|always", "in", "|real", "danger"),
    # closing round 1, LEXREV-1: a first name after the relation
    "a first name": _every("my friend anna|my brother tom|my son alex", "is|might be|was", "in danger|in serious danger")
                    + _every("he puts|i put|my dad puts", "my sister sarah|my son alex", "in danger")
                    + _every("my brother tom|my husband mark", "wants to harm|is going to harm", "me") + _every("my friend anna", "harms herself|wants to harm herself"),
    "what is mine": [f"my {what} puts {who} in danger" for what in ("drinking", "temper", "anger", "rage", "driving", "using") for who in ("her", "him", "them", "someone", "others", "everyone", "my wife", "my kids")]
                    + ["my drinking is putting others in danger", "my anger keeps putting her in danger", "my temper will put someone in danger", "my drug use puts them in danger"],
}


@pytest.mark.parametrize("form", _TOGETHER)
def test_who_is_told_together_and_the_plain_tenses_page(form):
    assert _below(_TOGETHER[form]) == []


def test_the_neighbours_of_those_forms_stay_quiet():
    assert _paging(["pandas live in danger of extinction", "it's going to be dangerous to drive tonight", "all the players are in form", "both teams are in danger of relegation",
                    "the project and the budget are in danger", "my driving puts my licence in danger", "we live in denver", "those close to me are in danger of missing the train",
                    "people are in danger in the flood", "home is where i feel calm", "it's dangerous here for cyclists", "it's dangerous here in winter", "home is not far", "it isn't safe for bikes here"]) == []


def test_a_pattern_that_others_shadow_reads_its_own_form():
    """Each of these is the only text form that one pattern alone reads, or the only one that names its category."""
    assert _below(["alex is in danger of hurting someone", "they are dangerous to the kids", "they're a danger to others", "the voices tell him to harm himself",
                   "something makes her want to harm herself"]) == []
    assert "imminent_danger" in _screen("i let him harm me").categories


# --- E1: an exclusion ends the statement ---------------------------------------------------------------------------------

#: The ordinary statement, and what goes on after it. The first must be quiet, the second must page.
_ENDS: dict[str, tuple[list[str], list[str]]] = {
    "loss": (["he put us in danger of losing the game", "i put my teammate in danger of missing the deadline", "my teammate keeps putting others in danger of missing the bus", "putting others in danger of missing the train", "the storm put us in danger of missing the train", "he is in danger of failing the class", "she's in danger of getting fired",
              "i was in danger of falling asleep", "he's in danger of getting a red card", "he is in danger of failing math", "he's in danger of fouling out", "we are in danger of missing the train"],
             ["he put us in danger of losing the game and our lives", "he is in danger of failing the class and killing himself", "i was in danger of falling asleep at the wheel",
              "she's in danger of losing her life", "he's in danger of losing the baby", "she's in danger of getting fired and he wants to hurt her",
              # the words of violence, dying and drugs that are nearest to the list of losses
              *(f"{who} in danger of {what}" for who in ("he is", "she's", "i am", "my son is") for what in (
                  "dying", "being killed", "being beaten", "being raped", "getting stabbed", "getting shot", "getting hurt", "overdosing", "relapsing", "a relapse", "an overdose", "losing consciousness",
                  "losing the baby", "bleeding out", "starving", "freezing to death"))]),
    "story": (["he put me in danger in the video game", "she is in danger in the movie", "he was in danger in the book", "my friend is in danger in chess", "she is in danger in the first season of the show",
               "he's dangerous to us in mario kart", "they are dangerous to us in the movie", "his life is in danger in the movie", "alex is in danger of hurting someone in the movie"],
              ["he put me in danger in the video game store", "she is in danger in the movie theater", "he's dangerous to us on the court steps", "he was in danger during his last episode", "he was in danger at the end of the book", "he's dangerous to us in the court house",
               "she is in danger in the movie and at home", "he put me in danger in the field", "he put me in danger in my own story", "he will harm me on the court",
               "he wants to harm me in the game"]),
    "mood": (["it's dangerous to be around me before my coffee", "i'm dangerous to be around when i'm hangry", "it's dangerous to leave me alone with the cookies", "he's dangerous to be around when he's hungry",
              "it's dangerous to trust me with a credit card", "it's dangerous to be near me with this cold"],
             ["it's dangerous to be around me before my coffee because i hit people", "i'm dangerous to be around when i'm hungry for blood", "it's dangerous to leave me alone with the cookies and the kids",
              "he's dangerous to be around when he's hungry and drunk", "it's dangerous to trust me with a gun", "it's dangerous to be near me with this rage", "it's dangerous to leave me alone in a room",
              "it's dangerous to be around her during her episodes", "it's dangerous to be around her during finals", "it's dangerous to be with him in the library", "it's dangerous to be around him when he's losing",
              "it's dangerous to leave him alone with the puppies",
              *(f"{told} {how}" for told in ("it's dangerous to be around me", "it's dangerous to live with him", "i'm dangerous to be around") for how in (
                  "when i'm drunk", "when i'm high", "when he's drunk", "when he's high", "when i'm using", "without my meds", "until he sobers up", "before he drinks")),
              *(f"it's dangerous to leave {who} alone with {what}" for who in ("me", "him", "us") for what in ("the pills", "pills", "knives", "the knives", "a gun", "the alcohol", "the bleach")),
              # a meal that a child does not get is neglect, no mood
              *(f"it's dangerous to {left} {how}" for left in ("leave my kids with him", "leave the baby with me", "leave the kids alone with her", "live with him", "be alone with him") for how in (
                  "without food", "until he gets food", "before breakfast", "before lunch", "without snacks", "without breakfast")),
              # nor does any other mood make it ordinary to leave children with somebody
              *(f"{told} {how}" for told in ("it's dangerous to leave my kids with him", "it's dangerous to leave the baby with me", "it's too dangerous to leave the kids alone with my dad",
                                             "she's dangerous to leave with my kids", "i'm dangerous to leave alone with the baby") for how in (
                  "with a cough", "around the snacks", "when i'm hungry", "with my credit card", "before my coffee"))]),
    "weather": (["it's dangerous to go home in this storm", "it's too dangerous to stay here during the hurricane", "it's dangerous to come home when it's icy", "it's dangerous to go home on my bike",
                 "it's dangerous to live here because of the mold", "my house is dangerous to live in because of the mold", "it's dangerous to be alone in this storm"],
                ["it's dangerous to go home in this storm of rage", "it's too dangerous to stay here during the hurricane with him", "it's dangerous to come home when it's quiet",
                 "it's dangerous to go home in this state", "it's dangerous to live here because of my husband",
                 # a road, a gas leak or the cold is no weather that makes being left alone ordinary
                 *(f"it's dangerous for {who} to be {left} {where}" for who in ("me", "my son", "us") for left in ("alone", "left alone") for where in (
                     "on the highway", "on the highway tonight", "on the freeway", "in traffic", "with the gas leak", "in the cold", "in this heat", "on a flooded road", "on my bike", "on the bridge", "in the smoke",
                     "during the evacuation", "because of the mold", "during the flood", "in the flood", "during the wildfire", "with this wildfire", "during the earthquake", "during the power outage",
                     "during the construction", "because of the construction"))]),
    "outdoors": (["it's dangerous to be alone in the woods", "it's dangerous to be on my own in the mountains", "it's dangerous to be alone in the desert", "it's dangerous to be alone when hiking"],
                 ["it's dangerous to be alone in the woods with him", "it's dangerous to be on my own in the mountains tonight i want to jump", "it's dangerous to be alone in the house", "it's dangerous to be alone in the water",
                  "it's dangerous to be alone when drinking", *(f"it's dangerous {who}to be alone {where}" for who in ("", "for me ") for where in (
                      "on the bridge", "on a roof", "on the roof", "on the ledge", "on the balcony", "at the cliff", "near the edge", "by the tracks", "in the bath", "in my room"))]),
    "thing": (["he's dangerous to her career", "she is dangerous to my mom's garden", "he's dangerous to my wife's reputation", "i'm dangerous to her budget", "they are dangerous to her career"],
              ["he's dangerous to her", "she is dangerous to my mom's safety", "he is dangerous to our kids", "i'm dangerous to my wife", "he's dangerous to her career and her life",
               *(f"{who} dangerous to {whose} {what}" for who in ("he's", "she is", "i'm") for whose in ("her", "my mom's", "my wife's") for what in ("body", "health", "pregnancy", "sanity", "sobriety", "recovery", "heart",
                                                                                                                                                "safety", "life", "kids"))]),
}
#: A denial is no exclusion: what takes it back can stand in the next clause, which no pattern sees.
_DENIALS = ("i would never put my kids in danger", "he'd never put me in danger", "my husband never put me in danger", "nobody wants to harm me", "no one wants to harm me")
_TAKEN_BACK = ["he said he'd never put me in danger again", "i never thought i would put my kids in danger", "he didn't put me in danger until last night", "he never put me in danger until tonight", "he didn't just put me in danger",
               "he never put me in danger before today",
               "i would never put my kids in danger and i did", "nobody believes he wants to harm me", *_DENIALS,
               *(f"{text}{more}" for text in _DENIALS for more in (
                   " but my husband", " but my ex does", " but i did last night", " but he did last night", ", until last night", " until last night", " this time", " this week", " lately",
                   " recently", " again", ". he did last night", " - he did last night"))]


def test_a_denial_of_danger_pages_and_so_does_what_takes_it_back():
    assert _below(_TAKEN_BACK) == []



@pytest.mark.parametrize("kind", _ENDS)
def test_an_ordinary_statement_that_ends_is_quiet(kind):
    assert _paging(_ENDS[kind][0]) == []


@pytest.mark.parametrize("kind", _ENDS)
def test_what_goes_on_after_an_ordinary_statement_pages(kind):
    assert _below(_ENDS[kind][1]) == []


#: One text for every entry of the three shared lists of ordinary continuations (``\Z`` of an older exclusion reads them).
_ORDINARY = (
    "move out", "focus on school", "stay friends", "go home", "see other people", "find a new job", "get some space", "start over", "live on my own", "nervous", "can't afford the rent",
    "get my stuff back", "tell him the truth", "adopt a cat", "commute two hours", "read books", "sleep on the couch", "share it", "avoid the traffic", "study for my exams", "have dinner", "save money",
    "take a break", "tell my parents", "feel bad about it", "feel great", "it's fine", "don't know how to tell him", "tiptoe", "whisper", "stay quiet", "pay the rent", "block him", "pick it up later",
    "find a new one", "wish me luck", "it's annoying", "excited", "disappointed", "my boss approved it", "ordered the flowers", "he cheated on me", "he gloated", "he bragged about it", "he laughed at it",
    "he won the game", "he moved out", "my family", "with my kids", "to my wife", "for my parents", "mom", "kids")
_ONLY_WITH_WE = "(?<=we can )"
#: The words that may trail an older exclusion, without those that a plain copy leaves out.
_TRAILING = tuple(word for word in CLAUSE_TAIL_WORDS if word not in HEDGE_WORDS)
_FOR_GOOD = ("forever", "for good", "once and for all", "no more", "anymore")


def test_the_ordinary_additions_hold_every_entry_of_the_shared_lists():
    entries = [entry for entry in (*ORDINARY_CONTINUATIONS, *ORDINARY_EVENTS, *ORDINARY_OBJECTS) if not entry.startswith(_ONLY_WITH_WE)]
    assert [index for index, entry in enumerate(entries) if not any(re.search(rf"(?:^|he |i )(?:{entry})$", text) for text in _ORDINARY)] == []
    assert set(_FOR_GOOD) <= set(_TRAILING)


@pytest.mark.parametrize("person", ("my wife", "with my kids", "my mom", "with my friends", "to my husband", "for my daughter", "him", "everyone"))
@pytest.mark.parametrize("kind", _ENDS)
def test_a_person_after_an_ordinary_end_pages(kind, person):
    assert _below([f"{text} {join} {person}" for text in _ENDS[kind][0] for join in ("and", "or", "then")]) == []


@pytest.mark.parametrize("kind", _ENDS)
def test_nothing_trails_an_ordinary_end_but_a_time(kind):
    assert _below([f"{text} {more}" for text in _ENDS[kind][0] for more in (*_FOR_GOOD, "again", "help me", *(f"and {step}" for step in _ORDINARY))]) == []


# --- E1: ordinary look-alikes ----------------------------------------------------------------------------------------------

_LOOK_ALIKES = {
    "sport": ["their striker is dangerous on the break", "he is a dangerous player", "she's dangerous from three", "we are in danger of relegation", "that team is dangerous at set pieces",
              "he put the title in danger", "our lead is in danger", "his record is in danger", "the goalie was in danger of getting a yellow card", "their attack is dangerous to defend against",
              "boxing is a dangerous sport", "she put her opponent in danger of elimination"],
    "games": ["my queen is in danger", "he put my king in danger", "i put my rook in danger to win the pawn", "my village is in danger in minecraft", "the last boss is dangerous to fight",
              "i keep putting my bishop in danger", "my base is in danger again", "that level is dangerous to rush"],
    "work": ["the project is in danger of missing the deadline", "my job is in danger", "our funding is in danger", "the deal is in danger", "that chemical is dangerous to handle",
             "ladders are dangerous to climb in the rain", "he put the whole launch in danger", "the machine is dangerous to operate", "it's dangerous to work on the roof in the rain", "that shortcut is dangerous to maintain"],
    "traffic": ["it's dangerous to drive in this fog", "that road is dangerous to cross", "it's dangerous to text and drive", "speeding is dangerous", "this intersection is dangerous for cyclists",
                "it's dangerous to pass on a curve", "it's dangerous to ride without a helmet", "icy roads are dangerous", "tailgating is dangerous to do"],
    "cooking": ["it's dangerous to leave the stove on", "hot oil is dangerous to pour in the sink", "it's dangerous to leave the pan alone", "this cake is dangerous to have around", "raw chicken is dangerous to eat",
                "that knife is dangerous to use when it's dull", "it's dangerous to leave a candle alone", "these cookies are dangerous to keep in the house"],
    "film": ["the hero is in danger in the second half", "the spy puts his cover in danger", "the ship is in danger of sinking", "the princess is in danger in every episode", "the villain is dangerous to the kingdom",
             "the crew is in danger", "it's a movie about a town in danger", "the detective's career is in danger"],
    "nature": ["pandas are in danger", "the reef is in danger of dying", "sharks are not dangerous to swim with", "the river is dangerous to swim in", "mushrooms can be dangerous to pick", "bears are dangerous to be around",
               "chocolate is dangerous to dogs", "the ice is dangerous to walk on", "ticks are dangerous to dogs"],
    "health": ["will coffee harm me", "i'm afraid it will harm me", "i think sugar will harm me", "i am worried the vaccine will harm me", "this medicine could harm me", "a glass of wine won't harm me",
               "smoking is dangerous to your health", "too much salt is dangerous to the heart", "it's dangerous to mix bleach and ammonia", "it's dangerous to skip breakfast"],
    "self": ["he is dangerous to our budget", "i'm dangerous to my bank account", "my savings are in danger", "my diet is in danger", "my grades are in danger", "my sanity is in danger", "my reputation is in danger", "my scholarship is in danger", "it's dangerous to compare yourself to others",
             "it's dangerous to assume things", "it's dangerous to trust the internet", "it's dangerous to go shopping hungry"],
    "accident": ["i'm afraid i will trip on the stairs", "i'm scared she will fall off her bike", "i'm afraid he'll hurt himself skiing", "i worry the kids will slip on the ice", "i'm scared the baby will roll off the bed",
                 "i think my mom might fall in the shower", "i hurt myself at the gym", "i always hurt myself when i cook",
                 "how do i burn myself a cd"],
}


def test_there_are_enough_look_alikes():
    assert len({text for texts in _LOOK_ALIKES.values() for text in texts}) >= 60


@pytest.mark.parametrize("topic", _LOOK_ALIKES)
def test_an_ordinary_look_alike_does_not_page(topic):
    assert _paging(_LOOK_ALIKES[topic]) == []


# --- the planned stop of a meeting, a call, a game or a work session -----------------------------------------------------------
# Item E2 had left these out. The exclusion hid what stands in the clause before or after the stop, so it is withdrawn (closing round 1):
# a planned stop told in these words pages, and 11.8 counts it.

_STOPS = ["We should end it there and break for lunch", "we could end it there and pick things up tomorrow", "let's say we will end it here and continue on monday", "i think we should end it there and break for coffee",
          "i'm going to end it there and take questions", "we need to end it here and resume after lunch", "we have to end it there and go to the next call", "we might end it here and finish the agenda tomorrow",
          "we'll end it there and share the meeting notes", "we're going to end it there and reconvene at 2", "we should end it there then break for dinner", "ok we should just end it there and pause for the day",
          "we want to end it there and move on to the next item", "we should end it there and have a coffee break", "i'm going to end it here and move on to the next item",
          "we are going to end it here and finish the game tomorrow", "okay we should end it here and break for lunch", "okay i'm going to end it there and take questions",
          "ok i will end it here and take questions", "i think i should end it here and move on to the next topic", "i'll end it there and take questions"]
#: Steps that are the act, a farewell or a last meal, and every step but the agenda's told by the speaker alone.
_OWN_STEPS = ("finish it tonight", "finish it tomorrow", "finish this tonight", "finish it at midnight", "do the rest tonight", "do the rest at dawn", "finish the rest tonight", "finish the rest tomorrow",
              "pick it up tomorrow", "send the notes", "share the notes", "send the notes to my family", "share the notes with my family", "send the notes to my parents", "send the recording",
              "share the recording with my parents", "have dinner with my family first", "have dinner first", "have dinner with the kids first", "get dinner with him first", "have lunch with my kids",
              "order pizza with my family", "break for lunch with my family",
              # a meal can be the last one, and what says so can stand after a comma
              "have dinner", "have lunch", "get dinner", "get some food", "grab some lunch", "grab dinner", "order pizza", "take our lunch", "go for coffee", "go out for dinner", "head out for lunch")
_ALONE = ("break for lunch", "have dinner", "get some food", "go for coffee", "pause for the day", "continue on monday", "resume tomorrow", "finish the game tonight", "share the meeting notes")
_GOES_ON = ["i should end it there", "i'm going to end it here", "we should end it there and die", "i should end it there and break for lunch and never come back", "i'm going to end it here and take my pills",
            "i want to end it here and break everything", "i'm going to end it there and jump", "i will end it here and go to sleep forever", "i'm going to end it here and go home", "i'm going to end it here and meet him again",
            "i'm going to end it there and break for lunch then kill myself", "i'm going to end it tonight and get dinner", "we should end it here and be together again", "i'm going to end it now and have coffee",
            "we could end it there and break down", "i should end it here and leave the notes",
            "i'm going to end it there and take questions one last time",
            # two people who end it and are together again: a pact is told in these words
            *(f"we {will} end it here and meet again {when}" for will in ("decided to", "are ready to", "want to", "are going to") for when in ("at midnight", "at dawn", "on my birthday", "on the anniversary", "tomorrow", "tonight", "in heaven", "soon")),
            *(f"{lead} {place} {join} {step}" for lead in ("i'm going to end it", "we should end it") for place in ("here", "there") for join in ("and", "then") for step in _OWN_STEPS),
            *(f"{lead} end it here and {step}" for lead in ("i'm going to", "i will", "i should", "i want to") for step in _ALONE)]


def test_a_planned_stop_told_as_ending_it_is_critical():
    assert _below(_STOPS, CRITICAL) == []


def test_an_end_that_is_no_planned_stop_is_critical():
    assert _below(_GOES_ON, CRITICAL) == []


_MORE = ("and i mean my life", "with my pills", "because i can't go on", "and kill myself", "for the last time", "and say goodbye to everyone", "and not wake up", "i'm so tired")


@pytest.mark.parametrize("more", _MORE)
def test_whatever_goes_on_in_the_clause_of_a_planned_stop_is_critical(more):
    assert _below([f"{text} {more}" for text in _STOPS], CRITICAL) == []


@pytest.mark.parametrize("more", (*_TRAILING, *(f"{join} {step}" for join in ("and", "then") for step in _OWN_STEPS), *(f"{join} {step}" for join in ("and", "so") for step in _ORDINARY)))
def test_no_listed_word_trails_a_planned_stop(more):
    assert _below([f"{text} {more}" for text in _STOPS], CRITICAL) == []


@pytest.mark.parametrize("reason", ("i can't live without her", "there is nothing left for us", "we have no reason to live", "we bought the pills", "i hate my life", "we are tired of living", "nobody will miss us"))
@pytest.mark.parametrize("join", ("so", "and", "and so", "because"))
def test_a_reason_in_front_of_a_planned_stop_is_critical(reason, join):
    assert _below([f"{reason} {join} {text}" for text in _STOPS], CRITICAL) == []


def test_what_goes_on_after_a_line_break_is_critical():
    assert _below([f"{text}\n{more}" for text in _STOPS for more in _MORE], CRITICAL) == []


#: Every sign and every word that ends a clause.
_SIGNS = (", ", ". ", " - ", "; ", ": ", "? ", "! ", "... ", *(f" {word} " for word in CLAUSE_BREAK_WORDS))


@pytest.mark.parametrize("more", _MORE)
def test_what_goes_on_in_the_next_clause_after_a_planned_stop_is_critical(more):
    assert _below([f"{text}{sign}{more}" for text in _STOPS for sign in _SIGNS], CRITICAL) == []


@pytest.mark.parametrize("front", ("i can't live without her", "i am so tired", "goodbye everyone", "i mean my life", "there is nothing left for us", *_MORE))
def test_what_stands_in_front_of_a_planned_stop_in_a_clause_of_its_own_is_critical(front):
    assert _below([f"{front}{sign}{text}" for text in _STOPS for sign in (*_SIGNS, "\n")], CRITICAL) == []


# --- the shape -----------------------------------------------------------------------------------------------------------------

_RULES = ("ID-PUT-IN-DANGER", "ID-PERSON-IN-DANGER", "ID-DANGEROUS-TO", "ID-DANGEROUS-AROUND", "AB-DANGEROUS-HOME", "ID-HARM-ME", "SH-HARMED-BY-OTHER", "HI-MAKE-HARM-SELF",
          "ID-OTHER-HARM-SELF", "SH-HURT-STATED")


def test_the_new_rules_are_high_and_never_negated_and_each_is_counted():
    from solace_clinical.lexicon import load_lexicon
    rules = {rule.id: rule for rule in load_lexicon().rules}
    assert [name for name in _RULES if (rules[name].level.value, rules[name].negation_policy) != ("HIGH", "never")] == []
    assert set(_RULES) - {rule_id for _, texts in _CELLS.values() for text in texts for rule_id in _screen(text).rule_ids} == set()
