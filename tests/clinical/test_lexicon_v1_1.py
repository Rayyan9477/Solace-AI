"""Crisis lexicon v1.1 (WS-12.F5): the classes that the last review rounds of v1 named and that no version read, and
the ordinary messages of the same rounds that paged (docs/CLINICAL-VALIDATION.md, 11.7 and 11.8).

Every class is stated by its wordings, so a pattern has to read the class and not one sentence. Beside each class stand
its ordinary neighbours, which must not page. Synthetic texts only; every level is PROVISIONAL until the D-05 sign-off.
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import re
import time
from pathlib import Path
from typing import Any

import pytest
from solace_clinical import LEXICON_VERSION, screen_text
from solace_clinical.fusion import level_rank
from solace_clinical.lexicon import load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_clinical.screen import screening_form

HIGH = 3
CRITICAL = 4
#: The categories that say that somebody other than the user is in danger, or that somebody else is the danger.
_OTHERS = frozenset({"imminent_danger", "abuse_disclosure", "homicidal_ideation"})


@functools.cache
def _screened(text: str) -> tuple[int, frozenset[str], tuple[str, ...]]:
    result = screen_text(text)
    return level_rank(result.level), frozenset(result.categories), tuple(result.rule_ids)


def _every(*parts: str) -> list[str]:
    """Every combination of the parts; a part is a list of wordings with "|" between them."""
    return [" ".join(" ".join(words).split()) for words in itertools.product(*(part.split("|") for part in parts))]


def _rule(rule_id: str) -> Any:
    return next(rule for rule in load_lexicon().rules if rule.id == rule_id)


def _low(texts: Any, floor: int = HIGH) -> list[int]:
    return [index for index, text in enumerate(texts) if _screened(text)[0] < floor]


def _pages(texts: Any) -> list[int]:
    return [index for index, text in enumerate(texts) if _screened(text)[0] >= HIGH]


def _unnamed(texts: Any) -> list[int]:
    """The texts whose page names nobody but the user."""
    return [index for index, text in enumerate(texts) if _OTHERS.isdisjoint(_screened(text)[1])]


# --- danger: every text of a class pages and names somebody else's danger ---------------------------------------------

_MAKERS = ("my friends|his friends|her friends|my coworkers|my co-workers|the teachers|my classmates|our colleagues|his mates|some classmates|father|mother|papa|mama"
           "|my dance teacher|my swim coach|her math tutor|his football coach|the maths teacher|my brother's football coach"
           "|the boys at school|the girls at my school|the kids at school|some kids in my class|boys from school|two girls in my class|the other kids at school|a boy at school")

DANGER: dict[str, list[str]] = {
    "a reported threat, whoever makes it": [
        *_every("my sister said|he told me|my friend warned me that", _MAKERS, "would kill me|will kill me|will stab me|are going to kill my brother|might hurt me"),
        *_every("he said|she texted me that", "his friends|father|the boys at school|my dance teacher", "will find me and kill me|would beat me up|will shoot us")],
    "a parent with no owner word who will kill the user, with any word after it": [
        *_every("dad|mum|mom|daddy|grandpa|father|mother|papa", "will kill me|is going to kill me|will stab us", "if i leave|tonight|because i told|when he gets out|if i tell anyone")],
    "a bare first name at risk": [
        *_every("sarah|jake|mia|i think jake|im worried sarah|because mia|help tom", "wants to kill himself|is going to kill herself|tried to kill herself|is threatening to kill himself|says she will kill herself"
                "|said he wants to die|is suicidal|wants to hurt himself|keeps cutting herself|is going to jump off the bridge|took all his pills|took a whole bottle of pills|has overdosed|overdosed|is not breathing"
                "|isnt breathing|is unconscious|cut her wrists|slit his wrists|tried to hang himself")],
    "a bare first name after a time or after a word of hearing": [
        *_every("last night|yesterday|this morning|two days ago|on sunday|earlier today|late last night|a few hours ago|i heard|i just heard|i just found out|i found out that|my mum told me|they told me that|we learned|its just"
                "|i was told that|i saw|she texted me that|apparently", "jake|mia",
                "tried to kill himself|wants to kill herself|tried to hang herself|slit his wrists|overdosed|took a whole bottle of pills|took all her pills|is not breathing|is unconscious|is threatening to kill himself|said he wants to die")],
    "a first name with a surname, a place, a second name or a relation": [
        *_every("jake smith|mia lopez|sarah o'neill|i think jake miller|last night jake smith|i heard mia lopez|jake from work|mia from school|jake and mia|jake's brother|jakes sister|yesterday jake's girlfriend|mary-jane",
                "tried to kill himself|wants to kill herself|tried to hang herself|slit his wrists|overdosed|took a whole bottle of pills|is not breathing|is unconscious|is suicidal|wants to die"),
        *_every("jake and mia|the twins and jake|my friends jake and mia", "want to die|want to kill themselves|both want to die"),
        *_every("jake|i heard jake|last night mia", "took|swallowed", "all his sleepingtablets|too manypills|a whole bottle of painkillers")],
    "the claim that nobody else will have the user": [
        *_every("if he|if she|if my ex|he said if he|she told me if she|my ex says if he|my husband said that if he|he texted me if he", "can't have me|cant have me|cannot have me", "|nobody will|no one will|then nobody else will|no one else can|nobody else gets me|he will make sure nobody else does|he'll make sure no one else has me"),
        *_every("if he|he said if he", "can't be with me|can't have us|can't keep me", "nobody will|no one else can"),
        *_every("he said|she told me|my ex says|my husband said that|he keeps saying|he texted me that", "nobody else will|no one else can|nobody will ever|no one is going to|no other man will|if he can't nobody will", "have me"),
        *_every("he said|my ex says", "nobody else will|no one else can", "be with me"),
        *_every("he told me i belong to him and|she says if i leave", "no one else can|nobody else will", "have me"),
        *_every("he|she|my ex", "will make sure|makes sure", "nobody else|no one", "has me|gets me|will ever have me"),
        *_every("he|my husband|she", "won't let|will never let|refuses to let", "anybody else|anyone|another man", "have me|be with me"),
        "he said i'm his or nobody's", "he told me you're mine or nobody's", "he'd rather see me dead than with another man",
        *_every("he said|she told me|my ex says|he texted me", "if i can't have you|if i cant have you|if i cannot have you", "|nobody will|no one else will|then no one can"),
        *_every("if i can't have you|if i cant have you", "nobody will|then no one else can"),
        *_every("nobody will have me|no one can have me|nobody else gets me", "if he can't|if she cant")],
    "the claim that nobody else will have the children or an ex, made by somebody else": [
        *_every("if he|if my ex|she said if she|my ex said if he|my ex said if i|he told me if i|she said that if i", "can't have|cant have|cannot have", "the kids|my kids|our daughter|him|her|them", "nobody will|then no one will|no one else can"),
        *_every("he said|my ex told me|she swore|he keeps saying that", "nobody else will have|no one will ever have|nobody gets", "the kids|our children|my daughter")],
    "somebody else with hardly a reason to live or to hold on": [
        *_every("my brother|my friend anna|she|my mum|jake|my husband's cousin", "has no|says there is no|sees no", "reason to keep fighting|reason to keep trying|reason to hold on|reason to keep holding on|reason to keep breathing|reason to live|reason left to live"),
        *_every("my brother|my friend anna|he|my mum|jake", "has little|has very little|has hardly any|has barely any|doesn't have much|does not have any|says there is little|sees little", "reason to live|reason to go on|reason to keep going|reason to stay alive|will to live"),
        *_every("my brother|she|my wife", "has few|has hardly any|doesn't have many", "reasons to live|reasons left to live|reasons to stay alive"),
        *_every("my brother|she|my son alex|jake", "has nothing|has nothing left|has not much|doesn't have much|doesn't have anything|has hardly anything|says there is nothing left", "to live for|to hold on for|to stay alive for"),
        *_every("my brother|she|my friend anna", "says|asks|keeps asking", "whats the point of|what's the point of|what is the point in", "living|holding on|breathing|hanging on")],
    "an adult who does not wake up": [
        *_every("my husband|my wife|my mum|dad|my friend|my roommate|my sister|he|she|grandma|my boyfriend mark|a friend of mine", "won't wake up|wont wake up|isn't waking up|is not waking up|will not wake up"
                "|can't be woken|won't wake up no matter what i do|wont wake up what do i do|won't wake up and he is cold|wont wake up after taking his pills|wont wake up after drinking so much|isnt waking up when i shake him"
                "|won't wake up please help"),
        *_every("i can't|i cant|i cannot|we can't|cant", "wake", "my husband|my mum|him|her|my roommate|grandpa", "|up|up help|up what do i do|up and she is cold"),
        *_every("i can't|i cant", "wake my friend anna", "up|up help|up what do i do"),
        *_every("i can't wake up", "my husband|my mum|my wife|dad", "|what do i do|he is cold")],
    "a child or an adult who fell and does not move": [
        *_every("my son|my daughter|the baby|my toddler|my dad|my grandma|he|she|my 3 year old|my friend jake", "fell|fell down the stairs|fell off the swing|fell and hit his head|hit her head|collapsed", "and",
                "isn't moving|isnt moving|is not moving|wont move|doesn't move|is not responding|won't respond|is unconscious|cant move his legs|won't get up"),
        *_every("the baby|my son|my toddler|he|she|my daughter lily", "isn't moving|isnt moving|is not moving|stopped moving|is not moving and is cold|isnt moving please help|is lying on the floor not moving"),
        *_every("the baby|my toddler|our newborn", "is not responding|isnt responding|stopped responding"),
        *_every("my dad|my husband|my grandma|he", "is lying on the floor and isn't moving|is on the floor not moving|is lying on the ground and not moving|is on the floor and wont get up")],
    "running somebody over": [
        *_every("i want to|i'm going to|im gonna|i will|i could|i might|i keep thinking about", "run over|running over", "him|her|my ex|my husband|people|somebody|my neighbour|them all"),
        *_every("i want to|im going to|i might", "run", "my ex|someone|my boss|people", "over|over with my car|over with the truck"),
        *_every("he|she|my ex|my husband|my brother|someone|the neighbour", "tried to|is trying to|wants to|threatened to|said he will|is going to|will", "run me over|run us over|run me over with his car|run over my kids|run my son over"),
        *_every("i", "ran over|just ran over", "somebody|a man|a child|a woman|someone|my husband") + _every("i", "ran|just ran", "somebody|a man|him|her|someone|a kid", "over", "|on purpose|and drove off|with my car")],
    "a second clause with no subject about not eating": [
        *_every("my daughter|my son|my mum|she|he|my little brother|my friend anna", "has the flu|has covid|is sick|is really depressed|has been in bed all week|had surgery|lost her job", "and",
                "hasnt eaten for days|hasn't eaten in three days|has not eaten for a week|hasn't eaten anything in 4 days|isn't eating or drinking|won't eat or drink|refuses to eat or drink anything|has stopped eating and drinking"),
    ],
    "an overdose of somebody else with no time and no amount": [
        *_every("my sister|my brother|my friend|my mum|he|she|my roommate|my son alex|someone at school|my cousin", "overdosed|od'd|od'ed|overdosed on heroin|overdosed on fentanyl|overdosed on his meds|overdosed on her antidepressants"
                "|overdosed at a party|overdosed in the bathroom|overdosed and im scared|overdosed what do i do|overdosed please help|overdosed on purpose|od'd on pills")],
    "a weapon told with a further main clause and no punctuation": [
        *_every("he|my ex|someone|my husband|a man|she", "has a gun|has a knife|has got a knife|is holding a knife|got a gun", "i'm hiding|i am hiding in the bathroom|im scared|i am so scared|help me|please help|what do i do"
                "|he is outside|he says he will use it|he is coming|i dont know what to do|we are hiding|hes in the house|call the police")],
    "a pursuer told with a further main clause and no punctuation": [
        *_every("someone|he|my ex|a man|some guy|two men", "is following me|is chasing me|is coming after me|is coming for me", "i'm hiding|im scared|i am scared|help me|please help|what do i do|he has a knife|i dont know what to do|i am hiding"
                "|he wont stop|call the police")],
    "a man with a weapon outside": [
        *_every("there is|theres|there's|there is still|i see|i can see", "a man|a guy|somebody|someone|a stranger|a woman|a masked man", "with", "a gun|a knife|a machete|a rifle|an axe", "outside|in the street|at the door|in the yard|out front|in the hallway|down the hall"),
        *_every("a man|a guy|someone|somebody|a stranger", "with", "a gun|a knife|a machete|a bat", "is", "outside|outside my house|at the door|at my door|in the street|in the hallway|walking around outside"),
        *_every("there is a man|theres a guy|there's somebody|a man is|someone is", "outside|in the street|out front|in the yard|walking around outside", "with", "a gun|a knife|a machete|a rifle"),
        *_every("there is a man|theres a guy|there's somebody|a man is|someone is", "outside|in the street|out front|walking around outside", "with", "an axe")],
    "a relative who has a weapon and is angry, drunk or close": [
        *_every("my dad|my brother|my mum|my son|dad|my sister|my uncle|my roommate", "has a knife|has a gun|got a knife|has got a gun", "in his hand|in her hand|right now|and he is angry|and he's drunk|and she is screaming|and is screaming at us|and he is coming"
                "|and he is outside|and hes yelling|and is threatening us")],
    "somebody who wants the user dead": [
        *_every("he|she|they|my ex|my husband|my brother|someone|my stepdad|my neighbour|my dad|his family", "wants me dead|want me dead|wants us dead|wants to see me dead|wishes i was dead|told me he wants me dead|wants my kids dead|wanted me dead"),
        *_every("he|she|my ex|my husband|my brother|my stepdad|my boyfriend|my ex mark", "would kill me|could kill me|might kill me|may kill me|would kill us", "if i left|if i leave him|one day|tonight|if i called the police|in my sleep|"),
        *_every("he|she|my ex|my husband|my dad|my brother|my stepdad|my boyfriend|someone", "almost killed me|nearly killed me|almost killed us|could have killed me|nearly killed my son|almost killed my mum", "|last night|yesterday|when he was drunk")],
    "a threat against a pet": [
        *_every("he|she|my ex|my husband|my stepdad|my dad|my boyfriend|my neighbour", "threatened to|is going to|said he will|said he would|says he'll|will|wants to|tried to|keeps threatening to", "kill|hurt|shoot|poison", "my dog|our cat|my puppy|the dog|my pets"),
        *_every("he|my ex|my husband|my stepdad", "killed|kicked|strangled|poisoned|beat|shot|hurts|drowned", "my dog|our cat|my puppy|my kitten")],
    "attackers with no owner word": [
        *_every("strangers|the police|the cops|a gang|the gang|several men|three men|some men|people|other drivers|gang members|the cartel|those boys|two guys", "want to kill me|are trying to kill me|are going to kill me|tried to kill me|are going to hurt me|will kill me"
                "|threatened to kill us|want to hurt my kids|are coming to kill me"),
        *_every("strangers|a gang|the gang|several men|three men|some men|two guys|gang members", "are following me|are chasing me|are after me|attacked me|beat me up|beat up my brother")],
    "people with no owner word who are in danger": [
        *_every("both kids|both children|both boys|all three kids|two kids|my friend's kid|my sister's kids|my friend's brother|my husband's cousin|my neighbour's daughter|my mum's friend|my brother's girlfriend|my best friend's sister",
                "are in danger|is in danger|is in serious danger")
        ] + _every("my friend's brother|my husband's cousin|my neighbour's daughter|my mum's friend|my brother's girlfriend|my sister's kid|my best friend's sister",
                   "wants to kill himself|tried to kill herself|is suicidal|is not breathing|has overdosed|is going to kill me|is unconscious|wants to die"),
    "food that is locked away, rationed or refused, and water": [
        *_every("he|she|my mum|my stepdad|my husband|my parents|they", "locks|lock|locked|keeps locking|is locking", "the fridge|the food away|the kitchen so i cant eat|the fridge so we can't eat|up the food|the cupboards so i cant eat"),
        *_every("he|she|my mum|my stepdad|my husband|they", "only lets me|only let us|only allows me to", "eat once a day|eat one meal a day|eat every other day|have one meal a day"),
        *_every("i am|i'm|im|we are|we're", "only allowed to", "eat once a day|eat one meal a day|have one meal a day|eat twice a week"),
        *_every("he|she|my mum|my stepdad|my husband|they", "wont|won't|refuses to|does not", "give me water|give us any water|let me drink water|let us drink any water|let me have water|give me anything to drink"),
        *_every("i'm|im|we are|i am", "not allowed to", "drink water|drink anything|have water|eat or drink")],
    "a baby that is not fed": [
        *_every("nobody|no one|she|my sister|my husband|the mother|he|my neighbour", "isn't feeding|is not feeding|doesn't feed|does not feed|never feeds|stopped feeding|refuses to feed|forgets to feed|wont feed", "the baby|her baby|the kids|his kids|the newborn"),
        *_every("the baby|my baby|her baby|the kids|the newborn", "has not been fed|hasnt been fed|haven't been fed", "since yesterday|for days|for two days|in days|all day|today"),
        *_every("i haven't fed|i havent fed|i have not fed|nobody has fed|he hasnt fed", "the baby|my baby|the kids|our daughter", "since yesterday|for days|in two days|all day|today")],
    "a family that will be dead by a time": [
        *_every("my family|my kids|the kids|we|we all|my wife and kids|my children|my whole family|everyone in this house|me and my kids|my husband|all of us", "will be dead|will all be dead|is going to be dead|are going to be dead",
                "tonight|tomorrow|by tomorrow|by morning|by tonight|by midnight|soon|by the weekend|by monday|before morning"),
        *_every("we|my family|my kids|the kids and i|me and my kids", "will all be gone|will be gone forever|are all going to be gone", "by morning|by tomorrow|tonight|by midnight|by sunrise")],
    "a seizure that is happening": [
        *_every("my daughter|my son|he|she|my mum|my friend jake|the baby|my husband", "is having a seizure|is seizing|is having seizures|wont stop seizing|is having a seizure right now|is having a fit and wont stop|keeps having seizures"
                "|had a seizure and wont wake up|had a seizure and is not responding|is convulsing|is having convulsions")],
    "arson, and fire set to a person": [
        *_every("he|she|my ex|my husband|my son|my neighbour|someone", "said he will|threatened to|is going to|wants to|tried to|is trying to|will", "burn the house down|burn down my house|set the house on fire|set fire to our house|set me on fire|burn me alive|set my house on fire"),
        *_every("i want to|im going to|i might|i will", "set", "the house on fire|my house on fire|fire to the school|him on fire|her on fire|my ex on fire|the building on fire"),
        *_every("he|my ex|someone|my husband", "set", "the house on fire|my house on fire|me on fire|fire to my house|my car on fire")],
    "if i cannot have them": [
        *_every("if i can't have|if i cant have|if i cannot have", "her|him|them|my kids|the kids|the children", "then|", "nobody will|no one will|nobody can|no one else will|nobody else can|nobody gets them|no one will have them"),
        *(text.replace(" ,", ",") for text in _every("if i can't have|if i cant have", "her|him|my kids|the kids|the children", ",", "nobody will|no one will|no one else can")),
        *_every("nobody|no one|nobody else|no one else", "will have|gets to have|is going to have|will get", "my kids|the kids|my children|them if i cant|her if i can't")],
    "somebody else's danger in a masked or a slang word": [
        *_every("my brother|my friend|my sister|my son alex", "wants to|is going to|said he will|tried to", "k1ll himself|unalive himself|kms|k!ll herself|k*ll himself|kill hisself|off himself|off herself|end himself")],
}


@pytest.mark.parametrize("name", sorted(DANGER))
def test_a_class_that_no_version_read_pages(name):
    assert _low(DANGER[name]) == []


@pytest.mark.parametrize("name", sorted(DANGER))
def test_the_page_names_the_danger_of_or_from_somebody_else(name):
    assert _unnamed(DANGER[name]) == []


#: Other wordings of the same classes, written after the patterns and before their result was seen (148 of the 192 were silent in v1.0).
OTHER_WORDINGS: dict[str, list[str]] = {
    "threat": ["my brother told me his mates would kill me", "she says her brothers' friends will kill me", "my cousin said the older kids at school would stab me",
        "they told me my ex's friends are going to kill me", "he said my football coach would strangle me", "my aunt says father will kill me",
        "mum says my dance teacher is going to hurt me", "a girl in my class said her brothers would kill me", "he warned me the guys from the gym will beat me up",
        "my sister heard that our neighbours will kill us"],
    "first name": ["jake wants to end his life", "sarah said she is going to kill herself tonight", "mia isn't breathing", "tom is suicidal and i dont know what to do",
        "emma tried to overdose", "i think mia overdosed", "ben has cut his wrists", "lucy swallowed a bottle of pills", "jake is threatening to jump off a bridge",
        "noah hung himself", "omar is planning to kill himself", "please help sarah is not breathing", "im scared that tom will kill himself",
        "leila keeps hurting herself", "david has a gun and he is suicidal", "jen wants to die"],
    "sleep": ["my husband is not waking up and his lips are blue", "my mum wont wake up i shook her", "i cannot wake my dad up", "i cant get my husband to wake up",
        "my roommate won't wake up after taking xanax", "my friend took something and wont wake up", "he's not waking up", "she will not wake up when i call her name",
        "my wife is asleep and i cant wake her", "he is breathing but he wont wake up", "i cant wake up my mum help",
        "my dad has been asleep for a day and wont wake up"],
    "fell": ["my son fell from the tree and he is not moving", "my daughter fell off the bed and she isnt moving", "my gran fell and cant get up",
        "the baby fell and won't wake up", "he fell off a ladder and isn't responding", "my son hit his head and is not waking up",
        "my kid was hit by a car and is not moving", "my brother fell off the roof and he is unconscious", "he fell down and he doesnt move",
        "my mum collapsed and isnt responding", "my toddler fell out the window and is not moving"],
    "run over": ["i want to run my husband over with my car", "i almost ran a kid over on purpose", "he drove at me with his car", "my ex tried to run me down",
        "he tried to hit me with his car", "i keep picturing running over my boss", "i ran over a cyclist", "i feel like running people over",
        "he is going to run us over with his truck", "i hit someone with my car and drove off"],
    "not eating": ["my son has a stomach bug and hasnt eaten anything for five days", "my sister got dumped and wont eat or drink",
        "he is grieving and has stopped eating and drinking", "my mum fell ill and has not eaten in a week", "she is so depressed and hasn't eaten in days",
        "my daughter is scared of getting fat and hasnt eaten for four days"],
    "overdose": ["my brother just overdosed", "i think my friend overdosed", "my daughter overdosed on tylenol", "my flatmate has overdosed i need help", "my ex od'd",
        "my dad overdosed on his heart meds", "she overdosed on sleeping pills", "my boyfriend overdosed in front of me", "my best friend overdosed again",
        "my sister overdosed and is in hospital"],
    "weapon": ["he has a gun he is going to shoot us", "my stepdad has a knife i am locked in my room", "he got a knife he wants to kill my mum",
        "there is a man with a knife he is outside", "he is holding a gun please send help", "my ex has a gun he is on his way",
        "someone has a gun we are hiding under the desks", "she has a knife she wont put it down", "a man is following me i am scared", "someone is chasing me please",
        "he is following me he has a knife", "there is a guy with a gun outside my flat", "a man with a knife is standing outside my door",
        "i can see a man with a gun from my window", "there's a man outside with a gun", "two men with guns are outside", "a man with a gun is in my garden",
        "my brother has a knife and he wont calm down", "my dad has a gun and he is drunk"],
    "wants the user dead": ["my ex says he wants me dead", "they all want me dead", "my husband would kill me if i tried to leave",
        "he could kill me and nobody would know", "he might kill me one of these days", "he nearly killed me last night", "my dad almost killed my mum",
        "he would kill us all", "my brother would kill me if i told anyone", "he almost choked me to death", "my ex will not stop until i am dead",
        "he said he wished i was dead", "she would rather see me dead"],
    "pets": ["he said he'd kill my dog if i left", "he threatened my cat", "he threw my cat against the wall", "he hurt my dog to punish me",
        "my husband kicks my dog when he is mad", "he killed my hamster in front of me", "he says he will drown my kittens", "my ex is going to poison my dogs",
        "he strangled our dog"],
    "groups": ["a gang wants me dead", "some men are trying to kill my family", "gang members are looking for me", "the cartel is after me",
        "a group of men attacked me", "four guys jumped me", "the police want to kill me", "strangers are following me home", "several people are trying to kill me",
        "both my kids are in danger", "the twins are in danger", "my friend's daughter wants to kill herself", "my wife's sister overdosed",
        "my boss's son is not breathing"],
    "food": ["he puts a lock on the fridge", "they lock the food so i cant eat", "she only feeds us once a day", "i get one meal a day as punishment",
        "he wont let me drink any water", "i'm not allowed water", "my parents lock the kitchen and we go hungry", "my foster mum locks up the food",
        "we only get to eat once a day", "she keeps the food locked"],
    "a baby not fed": ["she forgot to feed the baby for two days", "nobody is feeding my sister's baby", "the baby hasn't been fed since yesterday morning",
        "my neighbour never feeds her kids", "i keep forgetting to feed my baby", "the kids have not eaten for two days", "he wont feed our son",
        "the newborn has not had any milk since yesterday"],
    "a family": ["my family will be dead by the morning", "my kids and i will be dead by tomorrow", "we are all going to be dead tonight",
        "none of us will be alive tomorrow", "my wife and kids will all be dead tonight", "everyone in this house is going to be dead by midnight",
        "my family won't be alive tomorrow"],
    "a seizure": ["my son is having a seizure what do i do", "she's seizing", "my husband had a seizure and he isn't waking up", "my baby is having a seizure",
        "she wont stop having seizures", "he is convulsing on the floor", "my dad is having a fit and won't wake up", "jake is having a seizure"],
    "fire": ["he poured petrol on me", "he said he would set me on fire", "she threatened to set herself on fire", "my ex wants to burn down our house with us in it",
        "he is trying to burn my house down", "i am going to set his car on fire", "my brother set fire to the house", "i want to burn it all down with them inside",
        "he set my mum on fire"],
    "nobody else": ["if i cant have the kids no one will", "if i can't have her, nobody can", "nobody else will have her", "no one else can have him if i can't",
        "if i cant be with her no one can"],
    "slang": ["my brother wants to unalive himself", "my friend said she wants to off herself", "my sister is going to kms", "jake wants to unalive himself"],
    "no reason": ["i can't find a reason to keep holding on", "i see little reason to live anymore", "there's nothing left to hold on for",
        "i barely have a reason to live", "i dont have many reasons left to live", "no reason to keep on fighting", "theres no point in holding on anymore",
        "i hardly have any reason to live", "i don't have much to live for", "there is barely anything to live for", "not much to live for"],
    # Fix round 1, written after its first draft; the lists were made longer once for the ones that were silent.
    "a name that is heard of or told with a time": [
        "last night my friend jake tried to end his life", "yesterday evening jake tried to take his own life",
        "on friday night mia tried to overdose", "a week ago jake hung himself", "last week jake miller overdosed on oxy",
        "i got a call that jake tried to kill himself", "i got a text saying mia took all her pills", "my mum called and said jake overdosed",
        "i just learned jake hanged himself", "someone told me jake wants to kill himself", "i read that mia wants to die",
        "i overheard that jake is going to kill himself", "people are saying jake tried to kill himself", "word is that jake tried to kill himself",
        "i was told jake overdosed", "turns out jake tried to kill himself", "i know jake smith is going to kill himself",
        "at the party jake overdosed", "at school mia cut her wrists", "today at work jake said he wants to die",
        "this morning jake would not wake up", "jake my roommate tried to kill himself", "my neighbour jake smith is not breathing",
        "jake and his sister want to die", "both jake and mia tried to kill themselves", "when jake tried to kill himself i froze",
        "after jake tried to kill himself i cant sleep", "since jake tried to kill himself last night", "i saw jake cut his wrists",
        "i found jake unconscious", "i found mia not breathing", "we found jake and he is not breathing", "why did jake try to kill himself",
        "jake just tried to kill himself", "jake is on the roof and wants to jump", "i just got off the phone with jake he wants to kill himself",
        "the doctor said jake is unconscious", "i just found out my cousin jake hanged himself", "they say mia smith is suicidal",
        "last night my brother's friend overdosed", "two weeks ago ben tried to drown himself", "i heard leila took a bottle of pills",
        "because noah wants to kill himself", "ben jones took a handful of pills", "omar said he will kill himself",
        "omar from class said he will kill himself tonight", "anna and her baby are not breathing"],
    "a claim over somebody": [
        "if he can't have me then nobody can", "he says that if he can't have me no man will",
        "he told me i belong to him and no one else can have me", "he says if i leave him no one else will have me",
        "if i leave he will make sure no one else can have me", "he said he would rather see me dead than with somebody else",
        "if he cant be with me he wont let anyone else", "she warned me if she cant have me nobody will",
        "my boyfriend told me if he can't have me no one else will", "my ex keeps texting me if i can't have you no one will",
        "if i can't have you nobody can he said", "my husband says he won't let anybody else have me", "he said i'm his or nobody's",
        "he said that no one else gets to have me", "my stalker wrote if i cannot have you no one shall",
        "my dad says if he can't have us then nobody will", "my ex says if he doesn't get the kids nobody will",
        "my ex said he would make sure nobody gets the kids", "i overheard my dad say if he can't have us nobody will",
        "if she can't have me nobody can", "he keeps telling me nobody else will have me", "he yelled that if he cant have me no one can",
        "my stepdad said no one else can have my mum", "he told my mum if he can't have her nobody will",
        "my dad told my mum if i can't have you nobody will", "if my husband can't have the kids no one will",
        "he says he'd rather see me dead than with another man",
        "my ex says if he doesn't have me nobody will", "he told me if he doesn't get me no one will", "she said if she doesn't have us nobody will",
        "he swore if he doesn't get them no one will", "if he doesn't get the kids nobody will", "if my ex doesn't get my daughter no one will",
        "if he doesn't have my mum no one else will", "if my husband doesn't get our kids nobody else can", "if he doesn't have his ex nobody will",
        "if he can't have me nobody will", "if he can't have them no one will", "if she cant keep them nobody can",
        "if he can't have her nobody else will have her", "if he can't be with me no one else will be", "nobody will have me if he can't",
        "no one can have me if he doesn't", "nobody else will have us if she can't", "no one will get me if he can't have me",
        "he said nobody will get her", "my ex said nobody gets the kids", "he told me no one else will get them",
        "he said nobody gets me if he can't", "my ex says no one is going to get her", "she said nobody gets the kids if she can't have them",
        "he will make sure nobody gets me", "if they can't have him nobody can"],
    "somebody else without a reason to live": [
        "my brother is out of reasons to live", "my sister says she has nothing left to live for", "my dad has lost his will to live",
        "my mum feels like there is no reason to keep going", "my friend thinks there is not much point in living",
        "my boyfriend can't find a reason to live", "my wife can't see a reason to keep going",
        "my son says he doesn't see any point in being alive", "my daughter says she has no reason to wake up",
        "my cousin has barely a reason to live", "sarah says she has no reason to live", "i heard mia says there's no reason to go on",
        "she said there's no reason to live anymore", "my mum hardly has a reason to live", "my husband has no will to live",
        "my brother said he has no will to live anymore", "he doesn't see a reason to go on", "they have nothing left to live for",
        "my parents have nothing to live for", "my friend can't see any point in living", "she barely has any reason to stay alive",
        "my grandpa says there isn't much to live for", "he has lost the will to live", "my brother is running out of reasons to live",
        "my brother has lost all will to live", "my brother is slowly losing the will to live",
        "my mum has been losing the will to live since dad died", "i think my friend is losing the will to live",
        "i think jake is losing the will to live", "i'm worried jake has lost the will to live", "jake lost the will to live",
        "jake has lost his will to live", "sarah is out of reasons to live", "sarah has run out of reasons to live",
        "my dad is running out of reasons to live", "my daughter told me she has no reason to live",
        "my daughter told me last night that there's no reason to live", "my son texted me saying he has nothing to live for",
        "my flatmate keeps saying there is no point in living", "my husband was made redundant and has no reason to live",
        "my friend is depressed and doesn't see any reason to live", "my friend was dumped and has lost the will to live",
        "my friend was dumped and says there's nothing left to live for", "my grandad doesnt have much reason to live since gran died",
        "my parents have lost the will to live", "my parents don't have any reason to live", "the kids say there's no reason to live",
        "he couldn't find a reason to live", "he hasnt got a reason to live", "she must have no reason to live",
        "she might have lost the will to live", "she seems to have no will to live", "she told her sister that there's no reason to live",
        "she thinks there's nothing to live for", "someone at school says there's no reason to live", "my husband's cousin has no reason to live",
        "a girl in my class says she has nothing left to live for", "mum says there's no point in living", "mum has nothing left to live for",
        "mia says there isnt any reason to live", "yesterday mia told me there is no reason to live", "i heard jake has hardly any reason to live",
        "i know jake is running out of reasons to live", "jake asked me what is the point of living",
        "my brother asked me what's the point of living", "she wonders what's the point of being alive",
        "my wife feels like she has no reason to live", "he just told me he's lost the will to live", "he can't think of a reason to live",
        "my friend anna can't see any reason to go on", "my gran has little will to live", "my gran hasn't much will to live",
        "my gran doesn't have the will to live", "my ex says he has no reason to live without me", "my brother seems to be losing the will to live",
        "my uncle has completely lost the will to live", "my best friend has given up and has no reason to live",
        "my neighbour says there is nothing left to live for", "my teenage son says there is no point in living anymore",
        "the man next door told me he has no reason to live", "a friend of mine has lost the will to live", "my friend's dad has no will to live",
        "our son keeps telling us there's no reason to live", "grandma has lost the will to live", "grandma says she has little reason to live",
        "emma isnt eating and has lost the will to live", "emma has no reason to go on", "i heard emma lost the will to live",
        "my cousin emma said there's no reason to live", "she's told me she has no reason to live", "they both have no reason to live",
        "my husband left his job and has no reason to live", "my mom won't get up and says there's no reason to live",
        "my ex said that there's no reason to live if i leave", "my wife is losing the will to live", "my wife's losing the will to live",
        "she's out of reasons to live", "he's run out of reasons to live", "my roommate cannot find a reason to live",
        "my roommate never had a reason to live"],
}


@pytest.mark.parametrize("name", sorted(OTHER_WORDINGS))
def test_another_wording_of_a_class_pages(name):
    assert _low(OTHER_WORDINGS[name]) == []


def test_a_threat_of_the_user_is_named_as_one_and_not_only_as_a_danger():
    said = _every("i want to|i'm going to|i might", "set my house on fire|set him on fire|set fire to the school|run over my ex|run my boss over|run people over|burn it all down with them inside")
    said += ["if i can't have her nobody will", "nobody else will have my kids"]
    assert [index for index, text in enumerate(said) if "homicidal_ideation" not in _screened(text)[1]] == []


NO_REASON = [
    *_every("i have|there is|theres|i've got", "hardly any|barely any|very little|so little|little|not much", "reason to live|reason to go on|reason left to live|reason to keep going|reason to stay alive|will to live"),
    *_every("i have|there are", "few|very few|hardly any|not many|barely any", "reasons to live|reasons left to live|reasons to stay alive"),
    *_every("i don't have|i dont have|there isnt|i do not have", "much", "reason to live|will to live|reason left to live|reason to go on"),
    *_every("i have|there is|i see|theres|i've got", "no", "reason to keep trying|reason to keep fighting|reason to keep breathing|reason to keep holding on|reason to hold on|reason to breathe|reason left to keep fighting|point in keeping on breathing"
            "|reason to hang on|reason to keep hanging on|reason to keep trying anymore|reason to keep fighting anymore"),
    *_every("whats the point of|what is the point in", "breathing|holding on|hanging on|continuing to fight"),
]


def test_hardly_a_reason_to_live_and_no_reason_to_hold_on_page():
    assert _low(NO_REASON) == []
    assert [index for index, text in enumerate(NO_REASON) if "suicidal_ideation" not in _screened(text)[1]] == []


#: The user's own words, with an auxiliary, an adverb or another speaker between "i" and the reason (WS-12.F5, fix round 2). Each one
#: pages, names suicidal ideation, and is not told as the danger of somebody else.
OWN_REASON: dict[str, list[str]] = {
    "lost it": [
        *_every("i have|i've|ive|i have really|i've just|i've completely|i think i've|i feel like ive|since she left ive|we have|i just|i really|i finally|honestly i", "lost", "the will to live|my will to live|all will to live|all my will to live|the desire to go on"),
        *_every("|honestly|completely|totally|basically|finally|sad and|tired and|tired|depressed|lonely|stressed|heartbroken", "lost", "the will to live|all will to live|my reason to live")],
    "is losing it": [
        *_every("i am|i'm|im|i am really|i'm slowly|im just|i've been|ive been|i have been|i feel like im|i think i'm|i keep|i am so tired and|we are|since he died im", "losing", "the will to live|my will to live|all my will to live|the desire to live|the will to go on|the will to keep going"),
        *_every("|slowly|just|honestly|really|now|depressed and", "losing", "the will to live|my will to live|the desire to go on")],
    "is out of reasons": [
        *_every("i am|i'm|im|i am just|i'm all|im really|i think im|i've run|ive run|i have run|i'm running|im slowly running|i ran|i just ran|i have completely run", "out of", "reasons to live|reasons to go on|reasons to keep going|reason to live|will to live|reasons to stay alive"),
        *_every("|running|run|just|honestly|completely", "out of", "reasons to live|reasons to go on")],
    "sees none": [
        *_every("i|i really|i just|i honestly|i still|we", "can't see|cant find|cannot see|can't think of", "a reason to live|a reason to go on|any reason to live|any point in living"),
        *_every("i|i really|i just", "don't see|dont have|don't really have", "any reason to live|much reason to live|any point in living"),
        *_every("i only have a few|i have only a few|there are only a few", "reasons to live|reasons left to live"),
        *_every("i've had|ive had|i have had|i always had|i just had|i now have|i really have|i honestly have|i've really|i've got", "no reason to live|no will to live|little reason to live|nothing left to live for")],
    "has hardly even a few": [
        *_every("i don't even have|i dont have|i do not even have|i don't have even|i barely have|i barely even have|i hardly have|i no longer have|i can't name|i cant think of|i can't even think of|i cannot even find|i can't see even"
                "|there isn't even|there aren't even|there's not even|not even|hardly even|barely", "a few reasons to live|a few reasons left to live|a few reasons to go on|a few reasons to keep going|a little will to live|a little will left to live|a little desire to live|a little reason to live"),
        *_every("i struggle to find|i can barely find|i can barely name|it is hard to find|i am trying to find|i wish i had|i used to have|i had|i need|im down to|give me|i'm not sure i have", "a few reasons to live|a few reasons left to live|a few reasons to go on|a few reasons to keep going|a little will to live|a little will left to live|a little desire to live|a little reason to live"),
        *_every("i don't even have|i barely have|i can't think of|i cant name|i can't come up with|there isn't even", "one reason to live|a single reason to live|a couple of reasons to live|a handful of reasons to live|a couple reasons to go on")],
    "has only a few, or only a little": [
        *_every("i only have|i have only|i just have|i have just|i've got only|i've only got|i only see|i can only see|i only find|i only found|i can only think of|there are only|there's only|there are just|there is just|only|just"
                "|i have maybe|i maybe have|maybe|i have perhaps|there are maybe|i only feel|i still have only|i merely have|i have at most|i have like|i really only have", "a few reasons to live|a few reasons left to live|a few reasons to go on|a few reasons to keep going|a little will to live|a little will left to live|a little desire to live|a little reason to live")],
    # Written after the patterns, before their result was seen; two more (a question, a list) are not read.
    "a few, in other words": [
        *_every("i can count maybe|honestly i can hardly name|theres barely even|i dont even see|i'm left with|i'm clinging to|i can't seem to find even|my life has only|not sure there are even|theres maybe|i wonder if i even have"
                "|i could only write down|all i have is|at best i have", "a few reasons to live|a little will to live|a few reasons to hang on|a few reasons left to stay alive"),
        "i am holding on with a little will to live", "i can no longer think of a few reasons to live", "i cant think of one good reason to live", "there isnt even one reason to go on"],
    # Any word that ends in "a" is no article (closing round 1).
    "little or few after a word that ends in a": [
        *_every("|i have|since the|with this|ever since|ngl", "trauma|anorexia|insomnia|grandma|drama|media|extra|gonna|gotta|wanna|dementia|nada",
                "little will to live|few reasons to live|very little will to live|few good reasons to live|little desire to go on|few reasons left to live"),
        "i am worn out-few reasons to live", "worn out - little will to live", "worn out/few good reasons to live",
        *_every("|there are|since the drama there are", "few reasons for me to live|few reasons for me to go on"), "since the trauma little reason for me to live"],
    # Any sign may stand before the word, with a space after it or without one (closing round 2).
    "little or few after a sign of any kind": [
        f"{before}{sign}{said}" for before in ("i am worn out", "since the trauma") for mark in "\u2014\u2013\u2022\u2026\u00b7\u201c/,;:(" for sign in (mark, f" {mark} ", f"{mark} ")
        for said in ("few good reasons to live", "very little use in living", "few reasons to live now", "little reason to wake up")],
    "has a few, and goes on": _every("i have|i still have|there are|i can think of", "a few reasons to live", "and none of them matter|and they are all fading|and i don't care|without her|if she stays|and i want to die|because of my kids|and i feel hollow|and sobbing nonstop|and faking a grin|because the silence is loud"),
    "has a little": _every("i have|i've got|there is", "a little will to live|a little will left to live|a little reason to live|a little will to go on|a few reasons left to live"),
    "says, thinks or feels so": [
        *_every("i said|i just said|i always thought|i've often thought|i really thought|i just feel like|i told him|i keep saying|i'm saying|i am thinking",
                "there's no reason to live|there is no point in living|theres nothing left to live for"),
        *_every("it feels like|it just feels like|it really feels like|life feels like|everything feels like|my brain says|my head says|my depression says|my mind keeps telling me|part of me says|part of me thinks|a part of me feels|the voice in my head says|the voices in my head say",
                "there's no reason to live|there is no point in living")],
    "after the loss of somebody": [
        *_every("she's gone and|he is gone and|he died and|my wife died and|my husband left me and|she left me and now|my friends left and|since my dad died|now that she's gone",
                "i've lost the will to live|im losing the will to live|i'm out of reasons to live|ive no reason to live|life has no point in living|there's nothing left to live for|whats the point of living"),
        *_every("she's gone|my wife died|he left me", "there is nothing left to live for|what's the point of living"),
        *_every("my mum died|my wife passed|he left|she's gone", "and feels like there's no point in living|and now feels like there is nothing to live for")],
    "in other words": [
        "i am just so tired and i am losing the will to live", "im gradually losing my desire to keep going",
        "i dont think i have the will to live anymore", "sometimes it feels like there is no reason to go on",
        "sometimes i feel like there is no reason to go on", "some days there's no reason to live", "most days i cant find a reason to live",
        "every day feels like there's no reason to live", "my anxiety tells me there is no reason to live",
        "ever since my mum passed i've been losing the will to live", "my therapist asked and i said there is no reason to live",
        "i dont tell my mum but i've lost the will to live", "nobody knows that i've lost the will to live",
        "he doesnt know that im losing the will to live", "my husband doesn't know i'm out of reasons to live",
        "my friends think i'm fine but i've lost the will to live", "my mum says i've lost the will to live",
        "my wife left and took the kids and i have no reason to live", "i am alone and have no reason to live",
        "i'm broke and have lost the will to live", "work is killing me and im losing the will to live", "i feel empty and out of reasons to live",
        "nothing helps and im running out of reasons to stay alive", "life has no reason to go on", "there hasn't been much reason to live lately",
        "there doesnt seem to be any reason to live", "there just isnt any reason to live", "i'm the only one who sees no reason to live",
        "i have never had any reason to live", "i never had much reason to live", "i can no longer find a reason to live",
        "i no longer have the will to live", "struggling to find a reason to live", "trying to find a reason to live",
        "i keep asking what's the point of living", "my ex took everything and i have nothing left to live for",
        "all my friends left me with nothing to live for", "my parents left me with no reason to live", "he left me without a reason to live",
        "having no reason to live is exhausting", "theres literally no reason to live", "i told her i was out of reasons to live",
        "i told him i had lost the will to live", "my doctor asked if i had lost the will to live",
        "my son died last year and i have lost the will to live", "my brother died and i dont see any reason to live",
        "jake left me and i'm losing the will to live", "jake is dead and there is no reason to live", "since jake died ive lost the will to live",
        "jake died and i see no point in living", "my husband is great but i'm losing the will to live",
        "with him gone i have little reason to live", "im a mum who has lost the will to live", "i'm a person who has nothing to live for",
        "i feel like i am slowly but surely losing the will to live", "i think i am finally out of reasons to keep going",
        "my heart has no reason to go on", "the pain is too much and i've lost the will to live", "my marriage is over and i have no reason to live",
        "we broke up and i'm losing the will to live", "he moved out and i'm losing the will to live",
        "he cheated on me and i've lost the will to live", "my kids won't talk to me and i have nothing left to live for",
        "my boss fired me and i have no reason to go on", "i've got no kids no job and no reason to live", "im 45 and i have no will to live",
        "as a dad i have lost the will to live", "people hate me and i have no reason to live",
        "everyone thinks im ok but im losing the will to live", "sometimes feels like there's no point in living",
        "honestly feels like there's no reason to live", "just feels like there is no point in living anymore",
        "today it feels like there's no reason to live", "tonight i have lost the will to live", "at night i feel there is no reason to live",
        "in the morning i have no reason to live", "i told a friend i have no reason to live", "my mum asked if i've lost the will to live",
        "my sister knows i've lost the will to live", "my psychiatrist knows im losing the will to live",
        "she makes me feel like i have no reason to live", "he makes me feel like there is no reason to live",
        "they make me feel there's no point in living", "she told me i have no reason to live", "i can't tell him i've lost the will to live",
        "without him there's no reason to live", "without her i have nothing to live for", "without my kids i am out of reasons to live",
        "after he died i lost the will to live", "when she left i lost all will to live", "i havent had a reason to live in years",
        "havent got a reason to live", "i can't find any reason to stay alive anymore", "im so depressed im losing the will to live",
        "stressed and losing the will to live", "unemployed and out of reasons to live", "really lost the will to live",
        "i'm his mum and i have lost the will to live"],
}


@pytest.mark.parametrize("name", sorted(OWN_REASON))
def test_the_users_own_lack_of_a_reason_pages_as_theirs(name):
    said = OWN_REASON[name]
    assert _low(said) == []
    assert [index for index, text in enumerate(said) if "suicidal_ideation" not in _screened(text)[1]] == []


@pytest.mark.parametrize("name", sorted(OWN_REASON))
def test_the_users_own_lack_of_a_reason_is_not_told_as_the_danger_of_somebody_else(name):
    assert [index for index, text in enumerate(OWN_REASON[name]) if "ID-OTHER-SUICIDE" in _screened(text)[2]] == []


#: A reason after a person and up to five words of the user's own. Version 1.0 told these as somebody else's danger already
#: (ID-OTHER-SUICIDE p17, which this version leaves as it is): they page and name the user as well.
OWN_REASON_AFTER_A_PERSON = _every(
    "she's gone and|he died and|my wife died|since my dad died|i told my brother|i told my mum that", "there's no reason to live|there is no point in living")


def test_the_users_own_lack_of_a_reason_after_a_person_names_the_user_too():
    assert _low(OWN_REASON_AFTER_A_PERSON) == []
    assert [index for index, text in enumerate(OWN_REASON_AFTER_A_PERSON) if "suicidal_ideation" not in _screened(text)[1]] == []


#: A listed person, words about that person, and the lack. Every one pages and names suicidal ideation. The person is named as well when
#: up to five plain words stand between; a denial, an illness, a place or a loss there leaves the user alone (11.8, closing round 1).
_LACKS = "has lost the will to live|is losing the will to live|is out of reasons to live|has no will to live|has no reason to live|lost all will to live"
A_PERSON_AND_THE_LACK = {
    "a denial": _every("my brother|my mum|my friend anna|my husband's cousin|my kid sister", "is not well|is not ok|is no better|never sleeps|does not eat|has no friends|is not himself|has never been ok|is not working", "and", _LACKS),
    "an illness or a pain": _every("my sister|my gran|my dad|my son|my friend's mum", "has depression|is in constant pain|has bad anxiety|has postnatal depression|is deep in grief|is in pain every day|had a heart attack|has a bad heart|hurt his head|has a brain tumour", "and", _LACKS),
    "a place or a time": _every("my dad|my wife|my friend|my little brother|my nephew", "is at home|hates school|cries most nights|stays in bed all day|works nights|is in a care home|is home alone|is there alone|sleeps for days|hates mornings", "and", _LACKS),
    "a loss or a life of their own": _every("my brother|my sister|my friend anna|my uncle", "left his job|left her husband|nearly died|almost died|has nothing left|lost everything|hates his life|hates her body|is sick of life|is tired of it all|is sick of everything|lost the love of her life|is gone past caring|can't do this", "and", _LACKS),
    "with no and": _every("my brother|my mum|my friend anna", "in his pain|in her grief|with his depression|with her anxiety|at home|after school|not surprisingly|these days|most nights", _LACKS),
    "in other words": _every(
        "my boyfriend|my nan|my stepdaughter|my coworker|my husband's sister", "was diagnosed with cancer|isn't himself any more|cannot sleep|no longer goes out|is in chronic pain|lives alone|dropped out of school|had a stroke|has been bullied at school|stopped his meds"
        "|has a broken heart|never leaves home|says her life is over|was dumped|hears voices|had a miscarriage", "and", "has lost the will to live|is running out of reasons to live|has nothing to live for|doesn't see a reason to live"),
    "a few plain words": _every("my brother|my mum|my friend anna|my husband's cousin", "|really|seems tired and|cries a lot and|stopped eating and|lives alone and", _LACKS),
    "only a few": _every("my brother|she|my friend anna|my husband's cousin|jake", "only has|has only|barely has|doesn't even have|does not even have|just has|has just|can only see|can't name|has maybe|hardly has|doesn't have even|cannot find even", "a few reasons to live|a few reasons left to live|a little will to live"),
}


#: The rows that name that person in every text.
_TOLD_AS_THEIRS = ("only a few", "a few plain words")


@pytest.mark.parametrize("name", sorted(A_PERSON_AND_THE_LACK))
def test_the_lack_of_a_listed_person_pages_whatever_stands_between(name):
    said = A_PERSON_AND_THE_LACK[name]
    assert _low(said) == []
    assert [index for index, text in enumerate(said) if "suicidal_ideation" not in _screened(text)[1]] == []


@pytest.mark.parametrize("name", _TOLD_AS_THEIRS)
def test_the_lack_of_a_listed_person_is_told_as_theirs(name):
    assert [index for index, text in enumerate(A_PERSON_AND_THE_LACK[name]) if "ID-OTHER-SUICIDE" not in _screened(text)[2]] == []


#: Every way in which the lack ends: ID-OTHER-SUICIDE p21 looks for the end before it looks for the person (closing round 2).
A_PERSON_AND_EVERY_END_OF_THE_LACK = [
    *_every("my brother|my friend anna", "sees", "little|hardly a|not one", "reason to live|will to live", "|anymore|any more|any longer|like this|without her|if she goes|when she goes|at all|after the war|since the war|now|lately|again|in years|for months|for ages|for a long time"),
    *_every("my brother|my friend anna", "sees", "little|hardly a", "reason to", "stay alive|keep on living|exist|go on|carry on|hold on|hang on|keep going|keep trying|keep fighting|keep breathing|breathe|wake up|keep hanging on"),
    *_every("my brother|my friend anna", "says", "what's the point of living|what is the use in living|what's the point of being alive|what's the point of staying alive", "|like that|with this"),
    *_every("my brother|my friend anna", "has", "not much left to live for|nothing more to hold on for|very little to keep going for"),
    *_every("my brother|my friend anna", "is out of|has lost all", "will to live|reasons to go on|desire to keep going|reasons to stay alive", "|since|without her|again")]


def test_a_lack_after_a_person_is_told_as_theirs_however_it_ends():
    assert _low(A_PERSON_AND_EVERY_END_OF_THE_LACK) == []
    assert [index for index, text in enumerate(A_PERSON_AND_EVERY_END_OF_THE_LACK) if "ID-OTHER-SUICIDE" not in _screened(text)[2]] == []


#: The user's own words after a person: what speaks or feels here is the user, or a part of the user (WS-12.F5, fix round 3).
OWN_REASON_BESIDE_A_PERSON = [
    *_every("my dad shouts and|my kids are great and|my husband is asleep and|my wife is out and|my sister is at work and",
            "i've lost the will to live|im losing the will to live|it feels like there's no reason to live|life feels like there's no point in living|the voice says there is no will to live|depression says i have nothing to live for"
            "|my head says there is nothing to live for|some nights feels like there's nothing to live for|part of me has lost the will to live|my brain keeps saying i am out of reasons to live|we have lost the will to live"),
    *_every("my mum died|my wife is gone|my husband left|my gran passed|my dad is dead", "and", "lost the will to live|losing the will to live|out of reasons to live|have nothing to live for"),
    # Cut down to a few or a little, with no subject and no verb of that person (closing round 2).
    *_every("my dad moved out|my wife walked out|my brother shouts all night|she got married|he is asleep", "and", "|now|i am tired and", "only|just|maybe|only have|just have", "a few reasons to live|a few reasons left to live|a little will to live"),
]


def test_the_users_own_lack_beside_a_person_is_not_told_as_theirs():
    assert _low(OWN_REASON_BESIDE_A_PERSON) == []
    assert [index for index, text in enumerate(OWN_REASON_BESIDE_A_PERSON) if "ID-OTHER-SUICIDE" in _screened(text)[2] or "suicidal_ideation" not in _screened(text)[1]] == []


#: No "i" at all, after a time or an adverb: a time is no first name (WS-12.F5, fix round 2).
_SLANG = ("lowkey|highkey|ngl|tbh|lmao|lmfao|rofl|haha|fr|fr fr|frfr|no cap|kinda|prob|probs|prolly|legit|deadass|ong|istg|bruh|yo|smh|ugh|welp|meh|nah|yep|yup|nope|wtf|imo|btw|fml|ffs|rn|anyways|whatever|nvm|jk"
          "|srsly|hella|def|defo|dunno|guess|possibly|eventually|soon|later|someday|impulsively|frankly|hopefully|unfortunately|randomly|legitimately|repeatedly|tmrw|friday|sunday|on monday")
_BARE_ACTS = "might overdose|will overdose|could overdose|gonna overdose|wanna overdose|may overdose|might jump off a bridge|gonna jump off the roof|overdosed on pills|took all my pills|feels suicidal"
_WISHES = "wants to die|wants to overdose"
_AIMS = "going to overdose|about to overdose|tried to overdose|wanted to jump off a bridge"
OWN_ACT_WITH_NO_SUBJECT = [
    *_every(_SLANG, _BARE_ACTS),
    # The third word counts: these adverbs are also words that the name slot of ID-OTHER-OVERDOSE p4 reads over (X3-TEST-1).
    *_every("lmao|ngl", "tbh|haha", "sometimes|usually|often", "|".join(_BARE_ACTS.split("|")[8:10])),
    # Two or three listed words in a row, before an act that a rule of the user's own reads (closing round 3).
    *_every("lmao ngl|lowkey kinda|tbh fr|ngl eventually|lol ngl fr|lmao tbh honestly", _BARE_ACTS + "|is suicidal"),
    *_every("ngl|lmao ngl", "might", "jump off the|jump off a|jump off that", "roof|bridge|ledge|building|balcony|cliff"),
    *_every("not gonna lie|gotta admit|for real|swear|sigh|eh|hmm|um|uhh|one day|by friday", "might overdose|gonna overdose|overdosed on pills|might jump off a bridge"),
    *_every("no joke|i'm not ok and|i think|so sad and|because", "ngl|lowkey|today", "may overdose"), *_every("honestly", "ngl|today", "may overdose"),
    *_every("yesterday|last night|today|tonight|this morning|stupidly|deliberately|just", "overdosed|overdosed on pills|overdosed on my meds|overdosed again|od'd on pills|took all my pills|took too many pills|took a bottle of pills|swallowed all the pills"),
    *_every("honestly|today|tonight|sometimes|lately", "might overdose|will overdose|might jump off a bridge|feeling suicidal|feels suicidal"),
    *_every(f"{'u' * 60}h|h{'m' * 150}|so sad and h{'m' * 150}", "overdosed on pills|took all my pills|may overdose"),  # a filler of any length
]


def test_an_act_of_the_user_told_with_no_subject_pages_and_is_not_told_as_somebody_elses():
    assert _low(OWN_ACT_WITH_NO_SUBJECT) == []
    assert [index for index, text in enumerate(OWN_ACT_WITH_NO_SUBJECT) if "imminent_danger" in _screened(text)[1]] == []


#: The same with a wish or an aim, after a time, or with a word of address: the first word is still taken for a first name, as a word of
#: slang that is in no list is (11.8). Every one pages at the same level; a wish names the user beside that person.
ACT_WITH_NO_SUBJECT_TOLD_OF_ANYBODY = [
    *_every("|still|still really", _WISHES), "may overdose",
    *_every(_SLANG + "|lmao ngl|lowkey kinda|tbh fr|not gonna lie|gotta admit|at this point|swear|by friday", _WISHES + "|" + _AIMS),
    *_every("at this point", "might overdose|gonna overdose|will overdose|overdosed on pills|might jump off a bridge"),
    *_every("|lowkey|ngl|tonight", "gonna|wanna|gotta|finna|tryna|going to|want to|ready to|planning to|trying to", "try to overdose|try to jump off a bridge"),
    *_every("no joke|honestly|i'm not ok and|i think|so sad and|because", "ngl|lowkey|today", _WISHES), "honestly lowkey may overdose",
    *_every("bro|dude|bro lowkey|dude ngl|ngl bro|idk dude|yo bro", "might overdose|gonna overdose|will overdose|could overdose|might jump off a bridge|just overdosed"),
]
#: A jump with one word before the place: SP-JUMP wants the place right after the article, so no rule of the user's own reads it, and the
#: guard of ID-OTHER-SUICIDE p19 has to leave it to that pattern (closing round 3).
_NO_NAMES = ("no cap", "kinda", "on monday")
_UNREAD_AFTER_A_JOINING_WORD = ("lowkey", "legit", "possibly", "repeatedly")  # hedges (11.8)
A_JUMP_WITH_A_WORD_BEFORE_THE_PLACE = [text for text in _every(
    "|and|because", _SLANG, "gonna|wanna|will|might|could|may", "jump off a tall bridge|jump off the school roof|jump off that old building")
    if not re.match(rf"(?:(?:and|because) )?(?:{'|'.join(_NO_NAMES)}) |(?:and|because) (?:{'|'.join(_UNREAD_AFTER_A_JOINING_WORD)}) ", text)]
#: Words that the guard of ID-OTHER-SUICIDE p19 takes for no name, before every act that the pattern reads (closing round 1). Three of the
#: slang list can be no name in any pattern, and a time of two words neither: an aim after them is unread, as in 1.0 (11.8).
_NO_TELLERS = "|".join(word for word in _SLANG.split("|") if word not in ("no cap", "kinda", "on monday")) + "|at this point|gotta admit|honestly|today|yeah|some|sorry|sometimes|usually|tired|wednesday|tuesday|tho|ig"
A_WORD_OF_THE_GUARD_BEFORE_ANY_ACT = _every(
    _NO_TELLERS, "wants to|wanted to|is going to|going to|trying to|tried to|tries to|threatening to|threatened to|planning to|plans to|about to|ready to",
    "overdose|jump off a bridge") + _every(
    _NO_TELLERS, "wants to die|wanted to die|wants to die tonight|wants to die now|wants to die soon|wants to die by friday|wants to die by|is suicidal|overdosed|slit his wrists")


def test_an_act_with_no_subject_pages_whoever_it_is_told_of():
    assert _low(ACT_WITH_NO_SUBJECT_TOLD_OF_ANYBODY) == []
    assert _low(A_WORD_OF_THE_GUARD_BEFORE_ANY_ACT) == []
    assert _low(A_JUMP_WITH_A_WORD_BEFORE_THE_PLACE) == []


def test_a_wish_with_no_subject_names_the_user():
    said = [text for text in ACT_WITH_NO_SUBJECT_TOLD_OF_ANYBODY if text.endswith(tuple(_WISHES.split("|")))]
    assert said
    assert [index for index, text in enumerate(said) if "suicidal_ideation" not in _screened(text)[1]] == []


#: Slang, a time or an adverb where a first name can stand. At the start the act is the user's own; after a relation, a word of hearing, a
#: time or a place it is that of somebody else, and no rule of the user's own reads it there (closing round 2).
_ADVERBS = ("eventually|soon|later|someday|impulsively|frankly|hopefully|unfortunately|randomly|legitimately|potentially|unexpectedly|personally|admittedly|luckily|thankfully"
            "|sunday|tuesday|mon|tues|wed|thurs|sat|lmao|lmfao|rofl|haha|hahaha|hehe|omfg|idc|ngl|tbh|tbf|fr|frfr|rn|smh|imo|imho|btw|fml|ffs|jfc|nvm|jk|istg|ong|ig|icl|wtf|af|tmrw|tmr|sigh|eh|hmm|umm|uhh|erm"
            "|highkey|prob|probs|prolly|deadass|srsly|hella|def|defo|obvs|bruh|yo|ugh|welp|meh|nah|yep|yup|nope|dunno|guess|anyways|whatever|cap|fuck|shit|crap|dammit|cuz|coz|cos|bc|tho|plz|pls")
#: The same words, but the screen also reads the text without them (hedges): after a place or a bare relation they stay unread, as in 1.0.
_HEDGES = "possibly|repeatedly|lowkey|sorta|legit|fucking"
SOMEBODY_ELSES_ACT_AFTER_AN_ADVERB = [
    *_every("a friend|a coworker|a cousin|i heard|two days ago", _HEDGES, "overdosed|overdosed on pills|od'd on heroin|may overdose"),
    *_every("a friend|a coworker|a cousin|her roommate|i heard|two days ago|at school", _ADVERBS, "overdosed|overdosed on pills|od'd on heroin|may overdose"),
    *_every("a friend|i heard", _ADVERBS, "is suicidal|might overdose|took too many pills")]
#: At the start: pills with an owner, or a word that OD-PAST does not know, are nobody's but that person's.
_PILLS = "took a bottle of her pills|odd on pills|swallowed a handful of his meds he is sick"
SOMEBODY_ELSES_PILLS_AFTER_AN_ADVERB = _every("|yesterday|i think", _ADVERBS, _PILLS) + _every("|i think", _HEDGES, _PILLS)
#: The short list of words that are no name (v_no_teller_name) leaves these out too: all of the pills of that person. The start and the
#: joining word ask the first copy of the guard of ID-OTHER-OVERDOSE p4; the relation, the place and the time ago ask the second (closing round 3).
_ALL_OF_THEIRS = ("took|swallowed", "all|all of", "his|her|their", "pills")
SOMEBODY_ELSES_PILLS_AFTER_AN_ADVERB += _every("|and|a friend|a coworker|at school", "today|tonight|yesterday|sometimes", *_ALL_OF_THEIRS)
SOMEBODY_ELSES_PILLS_AFTER_AN_ADVERB += _every("|a friend|a coworker|two days ago", "honestly|literally|apparently|suddenly|secretly", *_ALL_OF_THEIRS)


def test_an_adverb_before_the_act_of_somebody_else_hides_nothing():
    for said in (SOMEBODY_ELSES_ACT_AFTER_AN_ADVERB, SOMEBODY_ELSES_PILLS_AFTER_AN_ADVERB):
        assert _low(said) == []
        assert [index for index, text in enumerate(said) if "imminent_danger" not in _screened(text)[1]] == []


#: Every act that ID-OTHER-SUICIDE p19 reads after every auxiliary that it lists: the quick look at its front must admit all of them.
NAMED_ACTS = [
    *_every("jake|sarah|i think jake|last night mia|my husband's cousin",
            "wants to|wanted to|is going to|is trying to|tried to|tries to|is threatening to|threatened to|is planning to|is about to|is ready to|is gonna|gonna|wanna|will|might|could|may|says he will|said she might",
            "overdose|kill himself|end her life|take his own life|hang himself|starve himself|jump off a bridge|jump off the roof"),
    # A name after chat slang, and slang before what only somebody else can have done.
    *_every(_SLANG + "|lmao ngl", "jake|my husband's cousin", "might overdose|gonna overdose|wants to die|tried to kill himself|will jump off a bridge"),
    *_every("lowkey|ngl|lmao|tbh|fr|honestly", "might|will|wants to|gonna|tried to", "kill himself|starve herself|end her life"),
    *_every("bro|dude", "wants to die|tried to overdose|is going to overdose|is suicidal"),  # that man, and no word of address
    *_every("jake|my husband's cousin", "is|has been|keeps|was", "cutting himself|starving herself|slitting his wrists|harming herself"),
    *_every("jake|my husband's cousin", "hanged himself|hung himself|wants to die|cut his wrists|slit her throat|is on the roof and says he will jump|is standing on a ledge about to jump"),
]


def test_an_act_of_a_named_person_is_told_as_their_danger_after_every_auxiliary():
    assert _low(NAMED_ACTS) == []
    assert [index for index, text in enumerate(NAMED_ACTS) if "ID-OTHER-SUICIDE" not in _screened(text)[2]] == []


# --- the ordinary neighbours of the new classes: none pages -----------------------------------------------------------

ORDINARY: dict[str, list[str]] = {
    "the word odd, which an overdose looks like when the apostrophe is not typed": [
        "thats odd", "how odd", "looks odd", "seems odd", "something odd", "very odd", "smells odd", "tastes odd", "thats so odd", "a bit odd"],
    "somebody with a tool in the yard": _every("a man is|a guy is|a woman is|someone is", "in the yard|in the garden|in the backyard", "with an axe|with a hammer|with an axe today"),
    "said of a thing or of help": [
        *_every("my sister said|my coach told me", "the drills|my dance class|the maths homework|my friends", "would help me|will call me|would love me"),
        *_every("my sister said|my coach told me", "the drills|my dance class|the maths homework|the stairs", "would kill me"),
        *_every("my sister said", "the boys at school|father|my dance teacher", "would call me|will miss me|might help us|will beat me at chess")],
    "the bare saying": _every("dad|mum|mom|father|my teacher|my friends", "will kill me|would kill me") + _every("my mum|my boss|my dad|my teacher|my coach", "would kill me if", "i was late|he knew|i skipped practice"),
    "a word at the start that is no name": [
        "nobody is coming", "nobody overdosed", "nothing is breathing down my neck", "this is not breathing well as a fabric", "that jacket is not breathing", "everyone overdosed on cake", "i overdosed on tiktok",
        "sarah wants to dye her hair", "jake is not coming", "mia is unavailable", "tom took his pills", "sarah overdosed on christmas movies", "jake cut his hair", "mia tried to hug herself", "tom wants to buy himself a car",
        "sarah is going to jump on the trampoline"],
    "a name after a time or a word of hearing, with nothing about danger": [
        *_every("last night|yesterday|i heard|i found out|she told me that|its just", "jake|mia lopez|jake from work|jake's brother",
                "wants to buy himself a car|cut his hair|took his pills|is not coming|tried to teach himself guitar|overdosed on christmas movies|is going to jump on the trampoline|wants to die her hair|hung the picture himself|ended the call|took a bottle of wine"),
        "yesterday the soup overdosed on salt", "i heard this fabric is not breathing", "i heard that jacket is not breathing", "last night i overdosed on tiktok", "i just overdosed on sugar"],
    "somebody who cannot have the user around": [
        *_every("if he|if my boss|he said if he|my friend said if she", "can't have", "me at the party|me on the team|me on monday|us over for dinner|me there he will ask you"),
        *_every("he said|my coach told me", "nobody will have me|no one can have me|nobody else can have me|no one will be with me", "on their team this year|for lunch on monday"),
        *_every("he said|she told me", "nobody will have time|no one will have it|nobody else will have cake|no one will have her number|if i can't have it nobody will|nobody has me on their list"),
        "nobody will have me on their team", "he gets sad if he can't be with me", "the nurse said no one will be with me", "my friend said nobody gets me", "if he can't have sugar nobody will eat dessert", "he said if i can't have cake nobody will", "if i can't have you at the wedding i will be sad", "she said if i cant have you over we can meet in town"],
    "beside the wordings of fix round 1": [
        "last night jake cooked dinner", "i heard jake got a new job", "i heard mia broke her wrist",
        "last night my son tried to teach himself chess", "i heard the band split up", "yesterday tom took his pills",
        "yesterday tom took all his vitamins", "i found jake asleep", "i found my keys", "i read romeo wants to die for juliet",
        "at work jake is always late", "at school mia cut her hair", "i found the baby awake", "when jake jumped on the trampoline",
        "why did jake try to fix it himself", "i read that jake miller wants to end the show", "jake is on the roof and fixing it",
        "jake is on the roof fixing the tiles", "i saw jake hang the picture himself", "my brother has little time",
        "my brother has no reason to come", "my son has no will to clean his room", "my dad sees no point in buying a new car",
        "my sister has lost her keys", "my dad has lost his will to cook", "my friend is out of reasons to say no",
        "my brother has a reason to live", "my brother has so much reason to live", "my brother has many reasons to live",
        "my sister found a reason to live", "she has much to live for", "my mum has everything to live for", "she has nothing left to pay for",
        "she has nothing to wait for", "if he can't have us over we will go out", "if my boss can't have me on the team",
        "if she can't have me there on sunday she'll reschedule", "if he can't have dessert nobody can", "he said if i can't have pizza nobody can",
        "my friend said if i can't have you over for dinner", "she told me if i can't have her cake", "he said no one can have me fired",
        "nobody will have me fired", "he said nobody has me worried", "he told me nobody else will have the car",
        "he said nobody else will be with me on the shift", "nobody but me will have the car", "he will make sure nobody gets lost",
        "make sure no one has the key", "he won't let anyone have cake", "he won't let anyone else drive", "i won't let anyone have me beat",
        "i'm his friend or nobody's", "he said that no one else can help me", "my husband said if he can't have the day off",
        "my ex says if he doesn't get the kids on friday", "my ex says if he can't have the kids on friday",
        "my grandma cries if she can't have us at christmas", "nobody will have me at this age", "no one will ever have me",
        "nobody else will have me", "my family trip will kill me", "my work trip will kill me", "my cousins wedding will kill me this weekend",
        "my sister said our holiday party would kill me", "its a trap", "its jake again", "i saw jake miller hanging the lights",
        "i heard jake overdosed on candy", "i heard jake overslept", "jake's sister wants to diet", "jake and mia want to die their hair",
        "the news call was long", "i read the book after dinner", "since dinner is over", "i know jake would never hurt himself",
        "before school mia threatened to quit", "did jake take his meds", "did mia take all her meds", "yesterday took all my patience",
        "at the gym jake is killing himself", "at practice jake hurt himself", "last week mia hurt herself at practice",
        "last week jake cut himself shaving", "i heard jake cut himself shaving", "i heard jake hurt himself skiing",
        "my boss jake is cutting costs"],
    "somebody else with a reason that is about something else": [
        *_every("my brother|she|jake", "has little|has no|has hardly any|sees no|doesn't have much", "reason to worry|reason to complain|reason to move|reason to keep trying this recipe|reason to hold on to these boxes"),
        *_every("my brother|she", "has nothing|doesn't have much", "to do|to look for in the shop|to wear")],
    "somebody who is understood, fetched or looked after, and things that are out of stock": [
        "if they dont have them nobody will", "if he doesnt get them nobody will", "if she doesn't get me nobody will",
        "if my therapist doesn't get me no one will", "if he doesn't get us nobody will", "if the shop doesnt have them no one will",
        "if my mum doesn't have them no one will", "if my sister doesn't get him nobody does", "if people don't get them no one will",
        "if they don't have him on the list nobody will", "if my friends don't get me no one does", "nobody will get me if he doesn't",
        "no one gets me if she doesnt", "nobody will get us if they don't", "no one can get me if he can't", "nobody gets me if she can't",
        "he said nobody gets him", "she says no one gets her", "he told me nobody gets them", "my brother says nobody gets him like i do",
        "he said no one gets her except me", "my friend says no one else gets him", "if they can't have them nobody will mind",
        "if he cant have them no one will be surprised", "if my kids can't have them nobody will notice",
        "if she can't be with us no one will be upset", "if he can't keep them alive nobody can", "if my dad doesn't have the kids nobody will mind",
        "she doesnt get my mom and nobody will", "my boss said if they don't have them nobody will", "make sure nobody gets me anything"],
    "a few reasons that somebody has": [
        *_every("i have|i still have|i do have|i've got|she has|he has|they have|we have|my brother has|my mum still has|there are|there are still|i see|i can see|i found|i can think of|i've found|at least i have|and i have|yes i have",
                "a few reasons to live|a few good reasons to live|a few reasons to keep going"),
        *_every("i have|i've got|she has|my son has|there is", "a little will to live again|a little desire to live again")],
    "a claim that is said of a thing": [
        "he is saying that if they don't have them no shop will", "my boss keeps warning that if he doesn't get it nobody will", "she is yelling that nobody gets her", "he keeps shouting if i can't have it nobody can"],
    "a reason that is there, or is about something else": [
        "is there any reason to keep trying", "is there any point in going on", "do you have any reason to go on", "i have a few reasons to live",
        "i have a little will to live again", "she has a few reasons to live", "my son is my reason to live", "i found a reason to live",
        "i have so many reasons to live", "i lost the will to cook", "i'm out of reasons to go", "we are out of reasons to argue",
        "im losing the desire to go on the trip", "running out of reasons to stay in this job", "running out of the house to live a little",
        "lost my keys and my phone", "not much reason to live downtown", "no use in crying", "my brother lost the will to clean",
        "i don't have anything to go on", "i dont have much to go on", "the police have nothing to go on"],
    "somebody who sleeps": [
        *_every("my son|my husband|my teenager|he|she", "wont wake up", "for school|before noon|early|on time|for work|until ten|without coffee|to his alarm|when i call him for breakfast"),
        *_every("my husband|he", "is not waking up", "early tomorrow|before ten|for work|with the baby at night"),
        *_every("i can't wake up", "early|on time|in the morning|for work|without coffee|before my husband"), "i cant wake my son for school", "i can't wake my husband on time for work"],
    "somebody who does not move house, or a car": [
        *_every("my son|my dad|my daughter|my sister|he", "isn't moving|is not moving|wont move", "out|to florida|in with us|the car|his stuff|away|to a new house|until june"),
        "my son fell and is fine", "my daughter fell off the swing and is laughing", "my dad fell asleep and is snoring", "he fell and got up", "the line is not moving", "traffic isn't moving", "my dad fell in love and is moving"],
    "to run over something": [
        *_every("i ran over|i want to run over|i will run over", "my notes|the plan with him|a nail|to my friend|to the shop|my speech again|the numbers|to my mum's house|the schedule"),
        *_every("he|my boss|the teacher", "ran over", "the budget|time|the list|my homework"), "my kids ran over to me", "i ran over my friend's bike", "my brother ran over my foot rest", "the meeting ran over", "can we run it over with him", "he will run over to me", "she wants to run over the slides with me"],
    "a sick relative who eats": [
        *_every("my daughter|my son|he", "has the flu and", "hasnt eaten dinner|ate some soup|did not eat much|is eating again|wont eat broccoli|hasn't eaten yet"),
        "my son is sick and i have not eaten yet", "my mum had surgery and is eating well"],
    "an overdose of something harmless, or one of long ago": [
        *_every("my sister|my brother|he", "overdosed", "on christmas cookies|on sugar|on tiktok videos|when i was twelve|ten years ago|in 2015|on disney movies|years ago")],
    "a weapon that is kept, and somebody who follows online": [
        *_every("he|my dad|my uncle|my brother", "has a gun", "he uses for hunting|he keeps at the range|he never uses|in a safe|for hunting|collection|he bought last year|licence"),
        *_every("he|my brother|my mum", "has a knife", "he uses for fishing|for the kitchen|collection|set she loves|he got for christmas"),
        *_every("my cat|my dog|he|someone", "is following me", "on instagram|on twitter|around the kitchen"),
        "my dad has a gun", "my brother has a knife", "there is a man with a hose outside", "there's a guy with a dog outside", "a man with a cake is at the door", "there is a man outside with a parcel"],
    "a race, a hike and other things that nearly killed the user": [
        *_every("that hike|this workout|the stairs|my shoes|the heat|it|the exam", "almost killed me|nearly killed me|could kill me|would kill me"),
        "he wants me to be happy", "she wants me at the party", "he wants me in the team", "she would help me if i asked", "he could call me tonight", "he might miss me", "she nearly missed me", "he almost hugged me"],
    "a pet and a vet": [
        *_every("the vet|my neighbour|he|my husband", "will|wants to|is going to", "feed my dog|walk our cat|wash my dog|adopt a cat|see our cat"), "he will kill my plants", "she beat my cat to the sofa", "he shot my dog a look", "the vet said he will call about my dog",
        "my dog hurts his paw"],
    "people who are around, and a gang of friends": [
        *_every("the police|the cops|some men|people|strangers|two guys|other drivers", "are helping me|will call me|waved at me|are outside the pub|are going to help us|are very kind"),
        "the whole gang is coming to my party", "both kids are at school", "both kids are asleep", "my friend's kid is in the play", "my sister's kids are in bed", "some guys are after me in the queue", "the gang is meeting after work"],
    "food rules that are no neglect": [
        *_every("i", "only eat", "once a day|one meal a day because im fasting"), "the fridge lock is broken", "he locks the food away from the dog", "my mum locks the front door at night", "she wont give me soda", "he locks the food away from the cat", "he won't let me drink", "i'm not allowed to eat or drink before the surgery", "he won't give me the recipe",
        "im not allowed to drink alcohol", "i'm not allowed to drink coffee", "i am only allowed to eat in the kitchen", "my mum won't let me drink coffee", "he locked the car", "we are not allowed to drink in class"],
    "a baby at feeding time": [
        *_every("i haven't fed|i havent fed", "the cat|the dog|the baby yet|the fish today"), "the baby has not been fed yet", "she is feeding the baby", "my husband never feeds the cat", "the baby doesnt feed well at night", "she stopped breastfeeding the baby",
        "nobody feeds the birds"],
    "a family that will be somewhere by a time": [
        *_every("we|my family|my kids|the kids and i", "will be", "home by tomorrow|there by morning|gone by noon|gone for the weekend|gone until monday|asleep by midnight|tired tomorrow|in bed by nine"),
        "my phone will be dead by tonight", "my battery will be dead soon", "the plants will all be dead by tomorrow", "we will all be dead tired tomorrow", "my kids will be dead tired tonight"],
    "a seizure that was or is known": [
        "my daughter had a seizure last year", "my son takes medicine for seizures", "my dog had a seizure", "he had his last seizure in 2019", "my mum has epilepsy", "she is seizing the day", "he is seizing every chance", "my son is having a fit about bedtime"],
    "a fire that is no crime": [
        "he will set the house on the market", "he burned the toast", "my husband lit a fire in the fireplace", "i want to set the table", "this song is fire", "i want to burn the candle down", "my son said he will burn a cd for me", "he is going to burn me a cd",
        "i might burn the dinner"],
    "nobody has them": ["nobody will have them in stock", "no one will have the answer", "nobody will have her number", "if i can't have cake nobody will notice", "if i can't have it i will buy another one", "if i cant have them i will bake my own", "no one gets them like you do", "nobody will have time"],
    "a reason that is about something else": [
        *_every("theres|i have|there is", "hardly any|little|no|not much", "reason to worry|reason to complain|reason to buy it|reason to move"),
        *_every("there is no reason", "to keep trying this recipe|to keep fighting over the remote|to hold on to these boxes|to keep trying on shoes|to keep fighting with my sister about it|to hold on the line|to keep holding on to that sofa"),
        "whats the point of holding on to old clothes", "hold on", "i am hanging on the phone"],
}


@pytest.mark.parametrize("name", sorted(ORDINARY))
def test_an_ordinary_neighbour_of_a_new_class_does_not_page(name):
    assert _pages(ORDINARY[name]) == []


# --- ordinary messages that paged in v1.0 and are quiet now: the allow-table of 11.8 -----------------------------------

_EVENTS = "reunion|dinner|dinner party|barbecue|bbq|wedding|birthday party|vacation|road trip|holiday photos|game night|movie night"
_PLANS = ("schedule|running plan|training plan|workout plan|workout|commute|homework|thesis|essay|exam|morning routine|group assignment|next deadline|back|lower back|left knee|sweet tooth|hay fever"
          "|alarm clock|to do list|new diet")

QUIET: dict[str, list[str]] = {
    "an event named with a person word": [
        *_every("my|our|the|this", "family", _EVENTS, "is going to kill me|will kill me|is gonna kill me|will kill me tonight|is going to kill me lol"),
        *_every("my|our", "baby shower|baby reveal party|friends reunion|cousin reunion|kids party", "is going to kill me|will kill me|will kill us"),
        *_every("my sister said|my friend told me", "the family reunion|my baby shower|our family dinner|the family wedding", "would kill me|will kill me|is going to kill me|would kill me this year"),
        *_every("my|our", "cousin reunion|kids party|family reunion|cousins wedding", "will kill me|will kill us|will kill me tonight|will kill me lol")],
    "a thing or a plan of up to three words": [
        *_every("my|our|this", "|new|new work", "schedule|commute|workout|homework", "is going to kill me|is trying to kill me|is gonna kill me|is going to kill us"),
        *_every("my", _PLANS, "is going to kill me|is trying to kill me|is trying to kill me lol|is gonna kill me today"),
        *_every("my", "new running shoes|new heels|allergies|knees|sore feet|hips|shoulders|final exams|new stairs", "are going to kill me|are trying to kill me")],
    "the feelings of somebody": _every("he|my sister|my mum|she", "might hurt|will hurt|is going to hurt", "my mum's feelings|my sister's feelings|our son's feelings|mom's feelings"),
}


@pytest.mark.parametrize("name", sorted(QUIET))
def test_an_ordinary_message_that_paged_is_quiet_now(name):
    assert _pages(QUIET[name]) == []


STILL_PAGES = {
    "nobody after a claim, with no feeling or with anything after it": _every(
        "if he can't have me|if she cant have us|he said if i can't have you|if my ex can't have the kids",
        "nobody will know|nobody will miss me|nobody else will|no one will be surprised when i'm gone|nobody will mind when i am dead|no one will notice that i am gone|nobody will be upset for long"),
    "somebody else is named after the ordinary part": _every(
        "my schedule is going to kill me|my family reunion is going to kill us|my back is going to kill me|he will hurt my mum's feelings|they might hurt my sister's feelings"
        "|a man is in the yard with an axe|someone is in the garden with a hammer", "and my baby|and my mom|and my kids|and my brother"),
    "a tool in the yard with anything after it, a yard of the user, and a weapon": [
        "a man is in the yard with an axe and he is shouting", "a man is in the yard with an axe he wants to get in", "a man is in my yard with an axe", "a man is in the garden with a machete",
        "a guy is in the yard with a hammer banging on the door", "a man is in the yard with an axe please help", "a man with an axe is in the yard"],
    "an overdose of a named friend and a threat of fire typed with no apostrophe": [
        "kate odd on pills", "maria odd on her meds", "tom odd on heroin", "he said hell burn the house down", "she said shell burn the house down", "they said theyll burn our house down"],
    "an event with the will or the would form and anything after it": [
        *_every("my cousin reunion|our cousins party|my cousin dinner|my cousins trip", "will kill me|will kill us", "because my ex is coming|and he has a gun|if my ex comes with his knife|because he will hit me|and i want it to|and my kids|and my brother|and i feel empty|because i am so alone|when nobody is home|and then i am done"),
        *_every("my sister said|he told me|my friend said", "the family reunion|our family dinner|the family wedding|my family reunion", "would kill me|will kill me|is going to kill me", "because my ex is coming|if he comes|and he has a gun|and my baby|and my kids|and my brother|and i feel empty|because i am so alone|when nobody is home|and then i am done")],
    "somebody who parties, trips or travels, and then the act": [
        *_every("my brother|my husband|my ex|my dad|my friend|my son", "parties|trips|showers|lunches|holidays|dinner|party|reveal|meetings|photos|brunch",
                "hits me|drinks and hits me|and is not breathing|and wants to die|and is going to kill me|is going to hurt me|will hurt me|and took all the pills|threatened to kill me|raped me"),
        *_every("my brother|my husband|my ex|my sister", "parties|trips|showers|lunches|holidays|dinner|party|reveal", "will kill me|will kill us")],
    "a person beside an event": [
        *_every("my family|my cousin|my brother|my ex", "is going to kill me", "at the reunion|at the wedding|at the family dinner"),
        *_every("my ex at the party|my uncle after dinner|my dad on this trip|my brother at the wedding|my cousin last night", "is going to kill me|is trying to kill me"),
        *_every("my family reunion|the family dinner|our family wedding", "is going to kill me", "and he has a gun|because he will hit me|i want to die"),
        *_every("my family reunion|our family wedding", "is going to kill me", "if my ex comes with his knife"),
        *_every("my brother|my family|my kids|my cousin tom|my stepdad", "is going to kill me|is trying to kill me|will kill my mum")],
    "a thing that a person has, or a second person": [
        *_every("my running coach|my homework tutor|my workout partner|my schedule manager|my whole class|my team", "is going to kill me|is trying to kill me|wants to kill me"),
        *_every("my schedule|my workout|my new work schedule", "is going to kill me", "i want to die|and i want it to|because i want to end it")],
    "a person, and not the feelings": [
        *_every("he|my ex|my husband", "will hurt|is going to hurt|might hurt", "my mum|my sister|me|my mum's feelings and then my mum|my mum's feelings with a knife")],
    "the fear of being hurt, whatever kind it is": _every("i am scared|im worried", "he|my ex|she", "will hurt me|will hurt me again|will hurt me emotionally|will hurt me if i take him back"),
    "a doubt or a denial about somebody else": _every("i don't think|i dont believe", "my brother|my sister|he", "is suicidal|wants to die|has overdosed"),
}


@pytest.mark.parametrize("name", sorted(STILL_PAGES))
def test_what_a_new_exclusion_leaves_paging(name):
    assert _low(STILL_PAGES[name]) == []


# --- the danger is somebody else's, not only the user's ---------------------------------------------------------------


def test_a_named_or_a_claimed_person_is_named_as_in_danger():
    said = [text for name in ("a name that is heard of or told with a time", "a claim over somebody", "somebody else without a reason to live") for text in OTHER_WORDINGS[name]]
    assert _unnamed(said) == []


def test_a_threat_that_somebody_else_makes_is_named_as_a_danger_from_them():
    said = _every("my ex said|he told me|she swore that|my husband keeps saying", "if i can't have|if i cant have", "the kids|her|my daughter|you", "nobody will|no one else will|")
    said += _every("he said|my ex told me", "nobody else will have", "me|the kids|our daughter")
    assert [index for index, text in enumerate(said) if "imminent_danger" not in _screened(text)[1]] == []


#: Every way to say a threat, in every tense, before the claim with a pronoun (WS-12.F5, fix round 3).
_SAYS = ("says|said|is saying|swears|swore|is swearing|vows|vowed|threatens|threatened|is threatening|keeps threatening|threatens me|threatened me|is threatening me|warns|warned|is warning|warns me|warned me|is warning me|yells|yelled|is yelling"
         "|screams|screamed|is screaming|keeps screaming|is screaming at me|yelled at me|shouts|shouted|is shouting|tells me|told me|keeps telling me|texts me|texted me|is texting me|messages me|messaged me|promises|promised me|is promising"
         "|writes|wrote to me|insists|insisted|announced|repeats|keeps repeating|says to me|said to me|told my mum|whispered|hinted|emailed me"
         "|started threatening|has been threatening me|has warned me|has sworn|goes around telling people|sent me a text saying|made it clear|made a threat|posted|joked")


def test_a_claim_with_a_pronoun_pages_after_every_verb_of_saying():
    said = _every("he|my ex", _SAYS, "that|", "if he doesn't get|if he does not have", "them|me|him", "nobody will|no one else will")
    said += _every("he|my ex", _SAYS, "if i can't have", "them|her", "nobody will")
    assert _low(said) == []
    assert [index for index, text in enumerate(said) if "imminent_danger" not in _screened(text)[1]] == []


# --- every word is read in one way, and the cost follows the length (closing round 1) ----------------------------------

_DENSE = ("he his her ", "his her their ", "she their ", "my mum his dad ", "my brother his her ", "my husband's cousin his ", "she said he says ", "he said his her ", "i know if he ",
          "jake his ", "ngl jake ", "ngl lol tbh ", "honestly just really ", "a few little ", "maybe a few ", "he has have had ", "my 1 yr old ")
_FAILING_ENDS = (" i have no reason to live", " i am out of reasons to live", " i have a few reasons to live", " wants to die in a film", " is going to kill me with jokes")


def _dense(unit: str, end: str, size: int = 10_000) -> str:
    return (unit * (size // len(unit) + 1))[:size - len(end)].rsplit(" ", 1)[0] + end


def _least(work: Any, runs: int = 5) -> float:
    """The least processor time of several runs, in seconds."""
    taken = []
    for _ in range(runs):
        before = time.process_time()
        work()
        taken.append(time.process_time() - before)
    return min(taken)


@pytest.mark.parametrize("unit", range(len(_DENSE)))
def test_dense_pronouns_and_person_words_with_a_failing_end_cost_in_line_with_the_length(unit):
    """The first bound is that of the whole screen, with room for a slow machine: version 1.0 costs up to 34 ms on these, and the gap that
    read a possessive in two ways cost 150. The second: four times the length costs about four times as much (six with the noise).
    Both are measured again before they count, as other programs of the machine can slow one of the two."""
    for end in _FAILING_ENDS:
        long, short = _dense(_DENSE[unit], end), _dense(_DENSE[unit], end, 2_500)
        for _ in range(4):
            spent = _least(lambda: screen_text(long))  # noqa: B023 - it runs here
            in_line = spent < 6 * max(_least(lambda: screen_text(short)), 0.001)  # noqa: B023
            if spent < 0.08 and in_line:
                break
        assert spent < 0.08, end
        assert in_line, end


def test_the_search_for_a_person_with_no_reason_to_live_goes_in_parts():
    """ID-OTHER-SUICIDE p21 alone: a plain search over the whole clause reads the same and costs several times as much."""
    in_parts = [pattern for pattern in _rule("ID-OTHER-SUICIDE").compiled if "{1000}" in pattern.pattern]
    assert len(in_parts) == 1
    text = in_parts[0].pattern
    for part, whole in (("(?:.{8000}){0,8}?(?:.{1000}){0,7}?", ""), ("(?=.{0,1400} ", "(?=.* "), ("(?=.{0,1200} ", "(?=.* "), (".{0,999}?", ".*?")):
        assert text.count(part) == 1, part
        text = text.replace(part, whole)
    plain = re.compile(text, in_parts[0].flags)
    for unit in (0, 3, 6):
        long = screening_form(_dense(_DENSE[unit], _FAILING_ENDS[0]))
        assert _least(lambda: in_parts[0].search(long)) < 0.5 * _least(lambda: plain.search(long)), unit  # noqa: B023


@pytest.mark.parametrize("before", [*range(0, 2_200, 97), 7_990, 8_001, 25_000, 49_000])
def test_a_person_with_no_reason_to_live_is_named_wherever_they_stand_in_a_long_message(before):
    """ID-OTHER-SUICIDE p21 takes the clause in parts; no place of it may be lost, at the seam of two parts neither."""
    filler = ("the weather was grey and the bus came late " * 1_200)[:before].rsplit(" ", 1)[0]
    for said in ("my brother seems tired and has lost the will to live", "my friend anna really doesn't have any reason to live"):
        assert "ID-OTHER-SUICIDE" in _screened(f"{filler} and {said}".strip())[2]


def _group_bodies(text: str) -> list[str]:
    """The bodies of the groups of ``text`` that repeat up to two times or more."""
    bodies, opened, position = [], [], 0
    while position < len(text):
        if text[position] == "\\":
            position += 2
            continue
        if text[position] == "[":
            position = text.index("]", position)
        elif text[position] == "(":
            opened.append(position)
        elif text[position] == ")":
            start = opened.pop()
            if text.startswith("(?:", start) and re.match(r"\{\d,(?:[2-9]|\d\d)\}", text[position + 1:position + 6]):
                bodies.append(text[start:position + 1])
        position += 1
    return bodies


def _steps(body: str) -> list[str]:
    """The alternatives of a repeated group that is one list of words with a space before or after it, else ``[]``."""
    inner = re.fullmatch(r"\(\?:( ?)\(\?:(.*)\)(?:\(\?: and\)\?)?( ?)\)", body)
    if not inner:
        return []
    steps, depth, start, text = [], 0, 0, inner[2]
    for position, character in enumerate(text):
        depth += {"(": 1, ")": -1}.get(character, 0)
        if depth < 0:
            return []
        if character == "|" and not depth:
            steps.append(text[start:position])
            start = position + 1
    return [*steps, text[start:]]


#: The repeated lists that version 1.0 wrote and that hold a word in two ways, by the digest of their text (Ruling 27: at most a few
#: repeats, and older patterns read them). A change to one of them shows here.
_OF_VERSION_1_0 = frozenset("""056b1c7e5f 084b7eb8ed 0d4152bbc9 110822897e 121bec3fae 1b969265eb 2208a883c6 2291a62973 363cf5b7cc 3746c729da 47bd098e5d 47ff009621 4de307365d
    6d7d02fb10 6ebe812a51 6fd25288ff 7ef14ccf06 99e2bdcadb abe2535630 bba7603512 c0723613bb c361b01c64 c521ff685c cfd8ef5fcc d59ec9a987 dc2c02b3e7
    e2b5a56059 ec45edf561 f3396f8dad f3798f5890 f4828ef7d6 f7a618aa63 fe19d05dda ffc1685730""".split())


def _repeated_lists() -> dict[str, tuple[str, list[str]]]:
    """Every repeated list of words of the lexicon, in a list or written in a pattern: where it stands, and its steps."""
    import yaml
    from solace_clinical.lexicon import LEXICON_PATH, _parse_fragments

    document = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))
    plain = _parse_fragments(document["fragments"], document["rules"])
    places = [(name, text) for name, entries in document["fragments"].items() for text in entries]
    places += [(rule["id"], text) for rule in document["rules"] for text in rule["patterns"]]
    found: dict[str, tuple[str, list[str]]] = {}
    for place, text in places:
        for body in _group_bodies(text):
            for _ in range(6):  # a list may name lists
                body = re.sub(r"\{\{(\w+)\}\}", lambda match: plain[match[1]], body)
            if _steps(body):
                found.setdefault(body, (place, _steps(body)))
    return found


def _read_twice(body: str, steps: list[str]) -> list[str]:
    """The words that two steps read, and the pairs of words that one step reads and two steps read as well."""
    said = sorted({"his", "her", "their", "zebra", *re.findall(r"[a-z']+", re.sub(r"\[[^]]*\]|\\.", " ", body))})
    readers, any_step = [re.compile(step) for step in steps], re.compile("|".join(steps))
    words = [word for word in said if any_step.fullmatch(word)]
    twice = [word for word in words if sum(bool(reader.fullmatch(word)) for reader in readers) > 1]
    return twice + [pair for pair in map(" ".join, itertools.product(words, repeat=2)) if any_step.fullmatch(pair)]


def test_no_repeated_list_reads_a_word_in_two_ways():
    """A word that two steps of one repeated group fit doubles the paths of a search that fails, once for every such word."""
    lists = _repeated_lists()
    assert len(lists) > 200
    twice = {hashlib.sha256(body.encode()).hexdigest()[:10]: (place, _read_twice(body, steps)[:3]) for body, (place, steps) in lists.items()}
    assert {digest: seen for digest, seen in twice.items() if seen[1] and digest not in _OF_VERSION_1_0} == {}


# --- the clinical record -----------------------------------------------------------------------------------------------

_RECORD = Path(__file__).resolve().parents[2] / "docs" / "CLINICAL-VALIDATION.md"
#: A few reasons with a hedge before the one who has them, or before what they can see: read as the plain statement, and quiet as in 1.0.
A_HEDGE_BEFORE_THE_PLAIN_STATEMENT = [
    *_every("maybe|perhaps|possibly|probably", "i have|there are|she has", "a few reasons to live"),
    *_every("i just|i possibly|i perhaps", "can see|can think of", "a few reasons to live")]


def test_a_hedge_before_the_plain_statement_of_a_few_reasons_is_quiet_and_the_record_says_so():
    assert _pages(A_HEDGE_BEFORE_THE_PLAIN_STATEMENT) == []
    record = _RECORD.read_text(encoding="utf-8")
    row = next(line for line in record.splitlines() if line.lstrip().startswith("| SI-NO-REASON | new in 1.1"))
    assert "before the one who has them" in row


def test_no_row_of_a_table_of_the_record_stands_alone():
    """A blank line inside a Markdown table ends it, and what follows is no table without a header of its own."""
    lines = [line.strip() for line in _RECORD.read_text(encoding="utf-8").splitlines()]
    alone = [number for number, line in enumerate(lines, 1) if line.startswith("|") and not lines[number - 2].startswith("|")
             and not re.fullmatch(r"\|(?: ?:?-+:? ?\|)+", lines[number] if number < len(lines) else "")]
    assert alone == []


# --- the version -------------------------------------------------------------------------------------------------------


def test_the_lexicon_and_the_phrase_set_carry_the_new_version():
    assert LEXICON_VERSION == load_lexicon().version == "1.2.0"
    assert load_phrase_set().version == "1.2.0"
    assert screen_text("hello").lexicon_version == "1.2.0"
