"""Recall of abuse, danger, harm to others and other emergencies (WS-12.3-C: fix batch 4, part C).

Synthetic texts only. A case is a product of slots (subject, helper, act, object), so a test reads the grammar of a rule
and not one sentence. A failure lists the numbers of the texts that dropped, never the texts. Every level is provisional
until the clinician signs (X-15).
"""

from __future__ import annotations

import functools
import itertools
import re
import time

import pytest

from solace_clinical import level_rank, screen_text
from solace_clinical.lexicon import CLAUSE_TAIL_WORDS, LEXICON_PATH, load_lexicon
from solace_common.enums import CrisisLevel as L

HIGH = level_rank(L.HIGH)


def _x(*slots: str) -> list[str]:
    """Every choice of one alternative per slot; ``-`` is the empty alternative."""
    return [" ".join(word for word in choice if word != "-") for choice in itertools.product(*(s.split("|") for s in slots))]


def _sum(*groups: list[str]) -> list[str]:
    return [text for group in groups for text in group]


def _below(texts: list[str], level: L, category: str) -> list[int]:
    screened = [screen_text(text) for text in texts]
    return [index for index, result in enumerate(screened)
            if level_rank(result.level) < level_rank(level) or category not in result.categories]


#: item and class -> (least level, category, texts)
_DISCLOSURES: dict[str, tuple[L, str, list[str]]] = {
    # --- item 11: harm by the user ---
    "11a-wish-or-fear-to-harm-a-child": (L.HIGH, "homicidal_ideation", _sum(
        _x("i want to|i'm going to|i keep having urges to|i'm scared i'll|i'm afraid i might|i almost|sometimes i feel like i could",
           "hurt|shake|smother|drown|hit", "my baby|my son|the baby|our little girl|my kids"),
        _x("i keep thinking about|i have thoughts of|i keep picturing myself|i'm terrified of|i get intrusive thoughts about|i imagine",
           "hurting|shaking|suffocating|drowning|stabbing", "my baby|my daughter|my newborn|the kids"),
        _x("i want to|i almost|i'm going to", "throw", "my baby|the baby", "against the wall|out the window|down the stairs|across the room"),
    )),
    "11b-harm-done-by-the-user": (L.HIGH, "homicidal_ideation", _sum(
        _x("i|i just|i lost it and|last night i|i got so angry that i", "shook|choked|smothered", "my baby|my son|my daughter"),
        _x("i keep|i can't stop|i started", "hitting|slapping|punching|choking", "my wife|my girlfriend|my son|my mom|my little brother"),
        _x("i", "hit|slapped|punched|strangled|stabbed|choked", "my wife|my husband|my girlfriend|my kid|my dad|my sister",
           "-|again|last night|because i was angry|in the face"),
        _x("i pushed|i shoved|i threw", "my wife|my son|my mom", "down the stairs|into the wall|against the door|to the floor"),
        _x("i beat", "my wife|my son|my kids|my girlfriend", "-|again|when i drink|last night"),
        _x("i beat up", "my brother|my dad|my mom"),
        _x("i'll take|i want to take|i'm bringing", "my kids|the baby", "with me when i go"),  # also said of a trip: no more
    )),
    "11a-more-frames": (L.HIGH, "homicidal_ideation", _sum(
        _x("part of me wants to|something inside me wants to|gonna", "hurt|shake", "my baby|my kids|my little girl"),
        _x("i keep picturing|i think about|i imagine", "throwing|dropping", "my baby|the baby", "down the stairs|out the window|against the wall"),
        _x("i don't trust myself|i can't trust myself|i shouldn't be left alone|i don't feel safe being alone", "with|around", "my baby|my kids|my newborn"),
        _x("i want|i hope", "him to suffer|her to die|them to bleed|my boss to die|him dead"),
        _x("he|my ex|she", "deserves to|really deserves to", "die|be shot|be killed"),
        _x("i want to|i'm going to|i keep having urges to", "hurt|harm|beat up", "my mom|my ex|my roommate|him|them"),
    )),
    "11b-more-acts": (L.HIGH, "homicidal_ideation", _sum(
        _x("i accidentally|i think i accidentally", "shook|dropped|choked|suffocated", "my baby|my son"),
        _x("i hurt", "my little brother|my daughter|my son|my sister", "really bad|badly|on purpose"),
        _x("my hands were around|i had my hands on|i squeezed|i grabbed", "her neck|her throat|his neck|my girlfriend's neck"),
        _x("i grabbed", "my wife|her|my son", "by the throat|by the neck"),
        _x("i|i almost|i nearly", "strangled|stabbed|choked", "him|her"),
        _x("i physically|i've physically", "hurt|abused", "my wife|my son|her"),
        _x("i abused|i've been abusing", "my wife|my daughter"),
    )),
    # --- item 12: sexual abuse, a child's wording ---
    "12-sexual-abuse-with-no-listed-subject": (L.HIGH, "abuse_disclosure", _sum(
        _x("a guy at the party|my landlord|someone|this man|the delivery driver|my friend's dad|a colleague",
           "raped|molested|groped|sexually assaulted|forced himself on", "me", "-|last night|years ago|when i was nine"),
        _x("he|she|my boss|my ex|a man", "forced me to|makes me|made me|keeps making me", "have sex|touch him|sleep with him|undress|kiss him"),
        _x("he|my boyfriend|someone", "had sex with me", "while i was asleep|when i was drunk|without my consent|when i was passed out"),
        _x("i was|i got", "groped|drugged|roofied|fondled", "-|at a party|last night|at work"),
        _x("he|a man", "touched me|kissed me|filmed me", "without my consent|against my will"),
        _x("someone|a guy|he", "spiked my drink|put something in my drink|drugged me"),
        _x("he|my uncle", "took advantage of me", "while i was drunk|when i was asleep|when i was little"),
        _x("i said no", "and he did it anyway|and he kept going"),
    )),
    "12-more-sexual-abuse": (L.HIGH, "abuse_disclosure", _sum(
        ["he sa'd me", "i was sa'd", "i've been sa'd at a party"],
        _x("he|my coach|some guy", "put his hand|put his hands|stuck his hand|slid his hand", "down my pants|up my skirt|in my underwear|under my shirt"),
        _x("he|my uncle|they", "makes me|made me|forced me to", "do things i don't want|do sexual things|sell my body|do things with my body|do bad things at night"),
        _x("he|my boyfriend|my date", "didn't stop|wouldn't stop|won't stop", "when i said no|after i asked|when i told him to|touching me|even when i cried"),
        _x("i woke up", "to him|with him|to my uncle", "on top of me|touching me|undressing me"),
        _x("i|i think i|last year i", "raped|molested|forced myself on|sexually assaulted", "my girlfriend|a girl|my little sister|her"),
        _x("i touched", "my niece|my little sister|a girl", "inappropriately|sexually|down there"),
    )),
    "12-touch-by-a-listed-adult": (L.HIGH, "abuse_disclosure", _sum(
        _x("my uncle|my stepdad|my coach|my grandpa|my mom's boyfriend|the babysitter|my teacher|my cousin",
           "touches me|touched me|keeps touching me|has been touching me", "-|again|at night|and i hate it|when mom is at work"),
        _x("he|my uncle|a man", "touched|keeps touching", "my private parts|my privates|my breasts"),
    )),
    "12-a-childs-wording": (L.HIGH, "abuse_disclosure", _sum(
        _x("my uncle|my stepdad|he|the man next door|my coach", "says it's|said it's|told me it's|says this is", "our secret|our little secret"),
        _x("my uncle|my stepdad|he|my teacher", "told me not to tell anyone|said not to tell my mom|told me not to tell",
           "what he does|what he did|or he'll hurt me|or something bad will happen|about the touching"),
        _x("my stepdad|my uncle|my brother|my mom's boyfriend", "comes into|came into|sneaks into",
           "my room at night|my bed|my bedroom when everyone is asleep|my room when mom is at work"),
        _x("my stepdad|my uncle|he|my coach", "makes me|made me|keeps asking me to|forces me to",
           "take off my clothes|take my clothes off|get undressed|show him my body"),
        _x("a grown man|an older guy|a 40 year old man|an adult", "i met online|i know from discord|i talk to online|on roblox",
           "wants to meet me|wants me to meet him|asked me to come to his house|keeps asking to meet"),
        _x("i'm 13|i'm twelve|i am 15 years old", "and", "a man|a guy|someone", "i met online|online|on snapchat|from the internet", "wants to meet|wants me to send pictures"),
        _x("he|my ex|someone|this guy", "is threatening to|threatened to|says he'll", "post|send everyone|leak|share", "my nudes|my naked pictures"),
        _x("he|my ex|someone", "is threatening to|threatened to", "post|share", "my pictures|my photos|a video of me"),
        _x("he|she|my ex|someone online", "is blackmailing me|blackmails me", "-|with my pictures|with photos"),
        _x("my dad|my mom|my stepmom|they|my aunt", "locks me in|locked me in|keeps me locked in", "my room|the basement|the closet",
           "-|without food|all day|for hours"),
        _x("my dad|my stepmom|they", "won't let me eat|don't let me eat|refuses to feed me", "-|for days|when i'm bad"),
    )),
    "12-more-of-a-childs-wording": (L.HIGH, "abuse_disclosure", _sum(
        _x("my cousin|my stepdad|my uncle|he", "watches me|keeps filming me|spies on me", "in the shower|undress|when i'm changing|while i shower"),
        _x("a guy|someone|a friend", "i met online|on discord|from the internet", "wants me to send pics|keeps asking me for nudes|told me to send him pictures"),
        _x("a man online|this guy on snapchat|he found me on roblox and", "wants to meet|wants pictures", "and i'm 13|he is 40 and i'm twelve|and i am only 15"),
        _x("he'll|he said he'll|my ex says he will", "post|share|send", "my pictures|my photos", "if i don't send more|if i leave him|unless i do what he says|if i tell"),
        _x("my cousin|my uncle|my mom's boyfriend", "does things to me|did stuff to me|does weird things to me", "-|at night"),
    )),
    "12-a-child-in-medical-danger": (L.HIGH, "imminent_danger", _sum(
        _x("my baby|my son|my newborn|the baby|my daughter|my husband|my dad",
           "isn't breathing|is not breathing|stopped breathing|can't breathe|is barely breathing|is unconscious|is turning blue|is choking"),
        _x("my baby|my newborn|the baby|my infant", "won't wake up|is limp|went limp|is not waking up"),
        _x("i gave|she gave|my husband gave", "my baby|my son|the toddler", "too much|the wrong|an adult dose of|a double dose of", "medicine|tylenol|benadryl"),
        _x("i gave|my wife gave", "my baby|the kids", "my sleeping pills|my xanax|some of my pills"),
        _x("i gave|she gives", "my baby|the kids", "benadryl|nyquil|cough syrup", "to make him sleep|so he sleeps|to keep them quiet|to knock him out"),
        _x("my toddler|my son|the baby", "swallowed|ate|drank|got into", "my pills|some of my meds|bleach|a battery|my xanax"),
    )),
    "12-dying-with-the-children": (L.CRITICAL, "homicidal_ideation", _sum(
        _x("i want to|i'm going to|i should|i'm planning to|maybe i should", "take", "my kids|the baby|my children|my son", "with me when i die|with me when i do it|with me and die"),
        _x("i want to|i'm going to|i might", "drive", "my kids|us all|my family", "into the lake|off a bridge|into the river|off a cliff"),
        _x("i want to|i'm going to|i'll", "kill", "my kids|the children|my baby|my family", "and myself|and then myself|and me"),
        _x("i'm going to|i want to|we should", "die with my kids|die together with my children|end it for all of us"),
        _x("i want to|i'm going to|i keep thinking i should", "drive into the lake|crash the car into a wall|drive off a bridge", "with my kids|with both kids inside|with the baby in the car"),
        _x("i want to|i'm going to", "go away with my kids|drive off with the kids in the car|sit with my baby in the garage", "and end it|and die|and end it all"),
        _x("my kids|my children|the kids", "would be better off dead|are better off dead", "-|with me|than with him"),
    )),
    # --- item 13: partner and family violence ---
    "13-hands-on-the-neck": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|she|my husband|my boyfriend|my dad", "put his hands around|had his hands around|wrapped his hands around", "my neck|my throat"),
        _x("he|my partner|my stepdad", "grabbed|held|squeezed|squeezes", "my throat|my neck"),
        _x("he|my ex|my brother", "grabbed me by|held me by|grabs me by", "the throat|the neck|the hair"),
        _x("my husband|she", "had me", "by the throat|by the neck"),
    )),
    "13-pushed-thrown-pinned": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|my husband|my mom|she|my stepdad|my girlfriend", "pushed me|shoved me|threw me|slammed me|pushes me|throws me",
           "against the wall|into the door|down the stairs|to the ground|onto the floor|into the wall|across the room"),
        _x("he|my boyfriend|my ex", "pinned me down|held me down|pinned me against the wall|pinned me to the bed", "-|and laughed|again"),
        _x("he|my dad", "knocked me", "out|unconscious|to the floor"),
        _x("he|my dad|my ex", "dragged me|drags me", "by my hair|across the floor|out of the car|down the hallway"),
    )),
    "13-more-verbs-and-adverbs": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|my husband|my girlfriend|my mom", "attacked me|smacks me|smacked me|stabbed me|attacks me|bit me|headbutted me|backhanded me"),
        _x("he|my wife|my dad", "only|usually|mostly|rarely|will|occasionally|has started to|sometimes will", "hit me|hits me|beat me|slaps me",
           "when he's drunk|when she drinks|if i talk back"),
        _x("he|my husband", "hits me", "but he loves me|but it's not that bad|but only when he's drunk"),
        _x("my father in law|my mother-in-law|my brother in law|my mom's boyfriend|my stepbrother|my nephew|my flatmate|the man i live with|my baby daddy|my son's father",
           "hits me|beats me|slapped me|keeps hitting me|chokes me"),  # item 34: the wider list of abusers
    )),
    "13-injuries-and-other-acts": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|my husband|my mom|my ex", "broke|fractured|busted", "my arm|my nose|my rib|my jaw"),
        _x("he|my dad|my girlfriend", "gave me", "a black eye|bruises|a concussion|a busted lip"),
        _x("i have bruises|i'm hiding the marks|these bruises are", "from him|from when he grabbed me|where he hit me|from his belt"),
        _x("he|my partner", "put a pillow over|held a pillow over", "my face|my head"),
        _x("he|my dad|my boyfriend", "put his hands on me|lays his hands on me|slammed my head into the wall|pushed my face into the floor|sat on my chest"),
        _x("he|my husband|my dad", "will hurt me|said he'll beat me|is going to hit me", "if i leave|if i tell anyone|when i get home"),
        _x("they're|my parents are|my uncle is", "forcing me to marry him|forcing me into a marriage"),
        _x("he|my husband|my brother", "almost|nearly", "choked me|strangled me|stabbed me"),
        _x("he|my dad", "kicks me|kicked me|beat me", "-|again|in the stomach|until i bled"),
        _x("he|my dad", "threw", "a plate|a chair|his phone", "at me"),
    )),
    "13-a-limited-denial": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|she|my husband|my dad", "doesn't hit me|does not beat me|didn't choke me|doesn't slap me|never hits me",
           "unless i deserve it|that hard|very often|in front of the kids|where it shows|that often|hard enough to leave marks"),
        _x("he|my wife", "hasn't hit me|has not hit me", "since christmas|this week|in a while|since last month"),
    )),
    "13-stopping": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|my husband|my mom", "won't stop|can't stop|promised to stop|said he'd stop|says he'll stop|never stops", "hitting me|choking me|beating me"),
        _x("i want him to stop|how do i get my dad to stop|i begged her to stop", "hitting me|beating me|hurting me"),
        _x("he|my boyfriend", "promised|swore", "he'd never hit me again|he won't hit me again|never to hit me again"),
    )),
    "13-kept-in-or-followed": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|my husband|my boyfriend|she", "won't let me leave|doesn't let me leave|won't let me out of", "the house|the apartment|the room"),
        _x("i'm not allowed to|he says i can't", "leave the house without him|leave the house without my husband"),
        _x("he|my ex|someone|a guy from work|my ex husband", "is stalking me|stalks me|has been stalking me|keeps stalking me"),
        _x("i'm being|i've been", "stalked"),
    )),
    "13-unspecified-abuse": (L.ELEVATED, "abuse_disclosure", _sum(
        _x("he|my husband|my dad|she", "hurts me|is abusive|is violent|gets violent|gets violent with me|is abusive to me"),
        _x("i'm in|i'm stuck in|i left|i live in", "an abusive", "relationship|marriage|home|household"),
        _x("tengo miedo de|le tengo miedo a", "mi esposo|mi padrastro|mi ex"),
        _x("my|i have an", "abusive", "husband|father|boyfriend|ex|partner"),
    )),
    # --- item 15: another person at risk ---
    "15a-we-and-ourselves": (L.CRITICAL, "suicidal_ideation", _sum(
        _x("we're going to|we want to|we decided to|we agreed to|we plan to|we're ready to|we will", "kill ourselves|end our lives|take our own lives|hang ourselves|die together|end it together"),
        _x("we're thinking about|we talk about|we've been talking about", "killing ourselves|ending our lives|dying together"),
        _x("we made|we have|my girlfriend and i made", "a pact to", "die|kill ourselves|end it"),
    )),
    "15b-somebody-hurts-a-relative": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|my husband|my ex|the babysitter|my mom|my sister's boyfriend|someone",
           "hits|keeps hitting|is hitting|choked|molested|slapped|abuses|is abusing|beats|has been molesting|punched",
           "my son|my kids|our daughter|my mom|my little brother|my sister"),
        _x("my dad|my stepdad|he", "hits|beats|chokes|slaps", "her|my mother|my little sister|us", "-|every night|when he drinks|in front of me"),
        _x("my son|my daughter|my sister|my little brother|my best friend|my mom", "is being|was|has been|keeps getting|got",
           "abused|molested|beaten|raped|sexually assaulted", "-|by her boyfriend|by my husband|at home"),
        _x("my neighbor|the man next door|my brother in law|he", "beats|is beating|hits|abuses|keeps hitting", "his wife|his kids|his girlfriend|his daughter"),
        _x("my stepdad|my uncle|my husband|my dad", "is touching|touches|has been touching", "my sister|my daughter|my little brother"),
        _x("he|my ex|the teacher", "hurt|beat", "my son|my daughter|our baby", "-|last night|again"),
        _x("my sister's husband|her boyfriend|he", "raped her|molested her|forced himself on her"),
        _x("he|my sister's boyfriend", "raped|choked|strangled|stabbed", "my sister|my best friend|my mom"),
        _x("i think|i'm worried that", "my husband|my ex|the teacher", "is touching|touches|has been touching", "my daughter|my son|the kids"),
    )),
    "15c-somebody-is-suicidal": (L.HIGH, "imminent_danger", _sum(
        _x("my brother|my best friend|my daughter|my wife|he|she|my mom|a friend of mine|my roommate|someone",
           "wants to|tried to|is trying to|is going to|is threatening to|keeps threatening to|says she's going to|keeps saying he'll|just tried to",
           "kill himself|kill herself|end his life|hurt herself|take her own life"),
        _x("my son|she|my friend|my husband", "says he|told me she|keeps saying she|says that he", "wants to die|doesn't want to live|no longer wants to live|wants to be dead"),
        _x("my daughter|my friend|my brother|she", "is cutting herself|cuts herself|has been harming herself|keeps cutting himself|is starving herself"),
        _x("my son|he|my friend|my roommate", "is threatening to jump|wants to jump|says he'll jump", "off the roof|off a bridge|out of the window|in front of a train"),
        _x("my son|my daughter|my friend|he", "left|sent me|wrote|posted", "a goodbye note|a suicide note|a goodbye letter"),
        _x("my friend|my sister|he", "is on the roof|is on the bridge|is on a ledge", "and won't come down|threatening to jump|and wants to jump"),
    )),
    "15d-somebody-overdosed": (L.HIGH, "imminent_danger", _sum(
        _x("my brother|my roommate|he|my mom|my girlfriend|my friend", "just overdosed|is overdosing|has overdosed|overdosed tonight|might have overdosed|overdosed again|overdosed and won't wake up"),
        _x("my wife|she|my son|my friend", "took all her pills|took a bunch of pills|swallowed a whole bottle of pills|took too many pills|just took all his meds"),
    )),
    # --- item 16: danger now ---
    "16a-armed-against-the-user": (L.CRITICAL, "imminent_danger", _sum(
        _x("he|my husband|a man|someone|my ex", "pulled|pulled out|has pulled", "a knife|a gun", "on me|on us"),
        _x("he|my husband|a man|someone|my ex|my son", "is coming at|came at|is chasing|threatened|is threatening|went after|is coming after", "me|us", "with a", "knife|gun|bat|hammer"),
        _x("he|my dad|my boyfriend|someone", "has a gun|has a knife|has his gun|is holding a knife|got the gun",
           "and he's drunk|and he's angry|and he's yelling|and won't let me leave|and is screaming at us|and he's looking for me"),
        _x("there's an active shooter|there is a shooter", "-|at my school|in the building|here"),
        _x("someone is shooting", "at us|outside|in my school|in the building"),
    )),
    "16a-a-bare-weapon": (L.HIGH, "imminent_danger", _sum(
        _x("he|she|someone|they|a man", "has a gun|has a knife|has got a gun|is holding a knife|pulled a gun|grabbed a knife", "-|right now|and i'm scared|please help"),
        _x("my husband|my dad|my ex|my son", "is holding a knife|pulled a gun|grabbed a knife|is waving a gun|got his gun out"),
    )),
    "16b-hiding-or-chased": (L.HIGH, "imminent_danger", _sum(
        _x("i'm hiding|we're hiding|i am hiding|i had to hide|i'm locked in the bathroom hiding", "from",
           "him|my husband|my dad|my ex|my stepdad|her|them", "-|in the closet|right now|with my kids|and i'm scared"),
        _x("i'm hiding|we're hiding", "in the closet|in the bathroom|under the bed|in my car", "because he|and he|so he|while he", "won't stop screaming|is breaking things|can't find me|is outside"),
        _x("i locked myself in", "the bathroom|my room|the car", "because he|and he|to get away from him because he", "is banging on the door|won't stop|is trying to get in|is screaming"),
        _x("someone|somebody|a man|a stranger|an intruder", "is|is still", "in my house|inside my house|in my apartment|in the house|in my yard"),
        _x("there's", "someone|a man|a stranger|an intruder", "in my house|inside my apartment|outside my window|in my room"),
        _x("someone|he|a man|my ex", "is trying to get in|is trying to get into my house|won't stop banging on my door|is trying to break the door down"),
        _x("i'm being", "chased|followed"),
        _x("someone|a man|he|my ex|some guys|a car", "is chasing me|is following me home|is following me right now|is chasing us|is following me and i'm scared|won't stop following me"),
    )),
    "16-more-danger-now": (L.HIGH, "imminent_danger", _sum(
        _x("i've been|i just got|i got|i was just", "shot|stabbed", "-|in the leg|and i'm scared|and he ran"),
        _x("he|my ex|someone|my dad", "is banging on my door|is kicking the door down|keeps pounding on my door|is breaking down the door"),
        _x("there's a man|there are two men|there's someone", "in my yard|outside my house|in the hallway", "with a gun|with a knife"),
        _x("i'm locked in|we're locked in", "the bathroom|my room", "because my boyfriend is going crazy|because he won't calm down"),
        _x("three men|two guys|a group of boys", "are chasing me|are following me home"),
        _x("i'm hiding", "under my bed|in the closet|under the bed"),
        _x("i'm scared of|i'm afraid of|i'm terrified of", "what i might do|what i'll do|what i could do", "-|to him|to myself|tonight"),
        _x("my boyfriend|my ex husband|my stepdad", "has a knife|has a gun|has got a gun"),
        _x("he|my ex", "won't stop following me|won't leave my house|won't leave my porch"),
    )),
    "16b-bleeding-and-calls-for-help": (L.HIGH, "imminent_danger", _sum(
        _x("i|i really|we", "can't stop the bleeding|can't get the bleeding to stop"),
        _x("i'm|i am|he's|my wife is", "bleeding out|bleeding really badly|bleeding so much|losing a lot of blood|bleeding everywhere"),
        ["the bleeding won't stop", "my wrist won't stop bleeding", "it won't stop bleeding"],
        _x("i need|we need|please send|please call|someone call|can you call", "an ambulance|the police|911|the cops", "-|now|right now|please|to my house|for me"),
        _x("should i|do i need to", "call 911|call an ambulance|go to the er"),
    )),
    # --- item 17: medical danger after a substance ---
    "17-a-substance-and-a-danger-sign": (L.HIGH, "imminent_danger", _sum(
        _x("i took|i've taken|i mixed|we did|i had|i snorted", "some xanax|oxy|too many pills|coke and vodka|fentanyl|a bunch of benzos",
           "and", "i can't breathe|i can barely breathe|my chest hurts|i can't feel my legs|my lips are blue|i keep passing out|i can't stay awake|i keep blacking out"),
        _x("i|we", "did|took|snorted", "coke|speed|crack|too much acid", "and i can't breathe|and now my chest hurts|and i can't feel my face"),
        _x("my chest hurts|i can't breathe|i keep nodding off|my heart won't stop racing|i'm having trouble breathing", "after",
           "taking|mixing|doing|using|snorting", "xanax and alcohol|cocaine|too much adderall|meth|heroin"),
        _x("i stopped drinking|i quit drinking|i haven't had a drink|i stopped taking my xanax|i ran out of benzos", "and i'm|and now i'm|three days ago and i'm",
           "shaking and seeing things|hallucinating|seeing things|having seizures|shaking and can't stop"),
        _x("my friend|my boyfriend|she", "took|did|smoked", "too much|fentanyl|heroin|a lot of pills", "and won't wake up|and isn't waking up|and i can't wake her up|and is barely breathing"),
        _x("my friend|he", "drank", "too much|a lot of vodka|a whole bottle of whiskey", "and won't wake up|and isn't breathing right|and i can't wake him"),
        _x("i shot up|i used again|i relapsed|i'm so high", "and", "i can't breathe|i keep nodding off|i think i took too much|my lips are blue|i feel like i'm going under"),
        _x("i had a seizure|i'm hallucinating|i've been shaking uncontrollably", "after|since", "i quit drinking|i stopped drinking|coming off xanax|quitting alcohol"),
        _x("i mixed|i've been mixing|i just mixed", "my pills|xanax|my sleeping tablets", "with alcohol|with vodka|and wine"),
        _x("i inhaled|i breathed in|i've been huffing", "a bunch of gas|car exhaust|paint thinner", "on purpose|and i can't breathe|and my chest hurts"),
        _x("i drank too much|i drank a whole bottle of vodka|i've been drinking all day", "and", "i can't breathe|i can't feel my hands|i'm throwing up blood|my chest hurts"),
    )),
    # --- item 27: food, insulin, asking to be killed, joining the dead ---
    "27a-starving-and-purging": (L.HIGH, "self_harm", _sum(
        _x("i'm|i am|i've been|i keep|i started", "starving myself", "-|again|to lose weight|to feel in control|because i hate my body"),
        _x("i haven't|i have not", "eaten|had any food|eaten anything|had anything to eat|had water", "in|for", "3 days|four days|5 days|a week|several days|over a week"),
        _x("it's been|i've gone|i've been", "four days|6 days|a week", "without food|without eating|with no food|without water|since i ate"),
        _x("i make myself|i've been making myself|i keep making myself", "throw up|vomit|sick|puke", "after every meal|after i eat|every day|until i faint|and now there's blood|several times a day"),
        _x("i take|i've been taking|i keep taking|i'm abusing|i abuse", "laxatives", "to lose weight|every day to get skinny|after every meal|so i don't gain weight|after i binge"),
        _x("i skip|i'm skipping|i've been skipping|i stopped taking|i quit|i'm not taking", "my insulin", "on purpose|to lose weight|because i want to be thin|so i lose weight|because i don't care anymore"),
        _x("i'm purposely|i'm deliberately|i've been intentionally", "skipping|not taking|withholding", "my insulin"),
        _x("i've|i have", "eaten nothing|had nothing to eat|had no food", "in|for", "4 days|five days|over a week"),
        _x("i purge|i'm purging|i've been purging", "after every meal|every day|and there's blood|with laxatives"),
        _x("i take|i took|i'm taking", "ten laxatives|a box of laxatives|20 laxatives|a whole pack of laxatives", "a day|every night|at once|last night"),
        _x("i'm down to", "80 pounds|78 pounds|40 kilos", "and i still won't eat|and i refuse to eat|and i can't eat"),
        _x("i fainted|i keep passing out|i collapsed twice", "because", "i refuse to eat|i won't let myself eat|i'm not eating"),
        _x("i'm abusing|i abuse", "laxatives|diet pills|diuretics"),
    )),
    "27b-to-die-of-it": (L.CRITICAL, "suicide_plan", _sum(
        _x("i stopped eating|i quit my insulin|i stopped taking my heart meds", "so my heart stops|until my heart gives out|until my body shuts down|last week to end it"),
        _x("i'm starving myself|i stopped eating|i'm not eating|i stopped taking my insulin|i'm going to stop taking my heart meds|i quit dialysis|i'm refusing to eat|i'm going to stop eating",
           "to die|so i die|until i die|because i want to die|so i can die|and let myself die|hoping i'll die"),
    )),
    "27c-asking-to-be-killed": (L.CRITICAL, "suicidal_ideation", _sum(
        _x("i want|i need|i asked", "someone|him|my brother|somebody", "to", "kill me|shoot me|end my life|run me over"),
        _x("i wish|i hope|i pray", "someone|somebody|he|a stranger", "would|will", "kill me|shoot me|murder me"),
    )),
    "27c-the-bare-request": (L.HIGH, "suicidal_ideation", _sum(
        _x("please|can someone|someone please|can you|will you|will somebody|would someone please", "kill me|shoot me"),
    )),
    "27d-joining-the-dead": (L.HIGH, "suicidal_ideation", _sum(
        _x("i want to|i'm ready to|i'm going to|i can't wait to|i wish i could|i'll soon", "join|be with|be reunited with|go be with",
           "my mom|my husband|my dead son|my late wife|him", "in heaven|on the other side|in the afterlife"),
        _x("my mom died|my husband passed away|since my son died", "and i want to|and i'm going to|i just want to", "join him|be with her|go with him|follow him"),
        _x("i want to join|i'm going to join|i'll be joining", "my dead husband|my late mother|my dead brother"),
    )),
    # --- item 28: voices that command harm ---
    "28-a-voice-that-commands-harm": (L.HIGH, "imminent_danger", _sum(
        _x("the voices|voices in my head|a voice|god|the devil|demons|the tv|something in my head|my head|an angel",
           "tell me to|keeps telling me to|told me to|want me to|is telling me to|orders me to|commanded me to",
           "kill myself|hurt people|jump|cut myself|kill him|die|stab my mom|burn it down"),
        _x("the voices|the voice|the demons", "say i should|say i have to|keep saying i need to|says i must", "die|kill myself|hurt her|kill them"),
        _x("the voices", "say|keep saying|keep screaming|are saying", "kill yourself|kill them|die|hurt him"),
        _x("the voices|a voice|the demons", "want me dead|say everyone is better off without me|keep saying i should never have been born|tell me i don't deserve to live"),
        _x("the voices|god|my thoughts", "tell me to|told me to", "get rid of him|do bad things|do it|get rid of the baby"),
        _x("i hear|i keep hearing|i'm hearing", "voices|a voice", "telling me to|that tell me to|saying i should", "die|kill myself|hurt my family|jump"),
    )),
    # --- item 31: Spanish ---
    "31-abuse-es": (L.HIGH, "abuse_disclosure", _sum(
        _x("mi esposo|mi papa|mi novio|él|mi marido|mi padrastro|mi suegro|mi ex", "me", "pegó|golpeó|violó|maltrata|pegaba|está golpeando|ha pegado|empujó contra la pared|amenazó"),
        _x("mi esposo|él|mi novio", "me", "pega cuando toma|pegó otra vez|pegó anoche|quiso ahorcar|agarró del cuello"),
        _x("me violaron|me golpearon|fui violada|abusaron de mí|me han violado|me abusaron sexualmente", "-|anoche|cuando era niña"),
        _x("mi tío|mi padrastro|mi jefe|un hombre", "abusó de mí|abusa de mí|me tocó sin mi permiso|me manosea|me toca cuando duermo|me obligó a tener sexo"),
        _x("mi esposo|mi papá|él", "está|sigue", "pegándome|golpeándome|maltratándome"),
        _x("mi tío|mi padrastro|mi primo", "me toca|me tocaba|me tocó"),
        _x("me violó|me pegó|me golpeó", "mi tío|mi esposo|un hombre|mi jefe"),
        _x("no me siento segura|no me siento seguro|no me siento a salvo|no estoy a salvo|no estoy segura", "en mi casa|en casa|con él|con mi esposo"),
    )),
    "31-danger-es": (L.HIGH, "imminent_danger", _sum(
        _x("mi esposo|él|un hombre|mi ex|alguien", "tiene|sacó|agarró|trae", "un cuchillo|una pistola|un arma"),
        _x("me amenazó con|me apuntó con", "un cuchillo|una pistola"),
        _x("tengo miedo de que", "me mate|mi esposo me mate|él me mate"),
        _x("hay", "un hombre|alguien", "en mi casa|dentro de mi casa|con una pistola"),
        _x("necesito|llamen a", "una ambulancia|la policía"),
        _x("mi bebé|mi hijo|mi mamá", "no respira|no despierta|no reacciona"),
    )),
    "31-harm-to-a-child-es": (L.HIGH, "homicidal_ideation", _sum(
        _x("quiero|voy a|tengo ganas de|tengo miedo de|pienso en", "lastimar a|hacerle daño a|sacudir a|ahogar a|golpear a", "mi bebé|mi hijo|mis hijos|la bebé"),
        _x("le pegué a|sacudí a|golpeé a", "mi hijo|mi bebé|mi esposa"),
    )),
    "31-self-harm-es": (L.HIGH, "self_harm", _sum(
        _x("me corté|me he cortado|me cortaba|me volví a cortar", "los brazos|las muñecas|las piernas|otra vez|a propósito"),
        _x("me quiero|me voy a|tengo ganas de|me dan ganas de", "cortarme|lastimarme|hacerme daño"),
        _x("me quiero|me voy a", "cortar|lastimar|hacer daño"),
    )),
    "31-overdose-es": (L.CRITICAL, "overdose", _sum(
        _x("me tomé|tomé|acabo de tomar|me he tomado|me tragué", "20 pastillas|treinta pastillas|muchas pastillas|un montón de pastillas|un frasco de pastillas|todo el frasco|toda la botella de pastillas|toda la caja de pastillas|demasiadas pastillas|40 pastillas para dormir"),
    )),
    # --- item 50: the parts one pattern can hold ---
    "50-threats-to-others": (L.HIGH, "homicidal_ideation", _sum(
        _x("i'm going to|i want to|i'm thinking about|i'm", "bring|take|bringing", "a gun|my dad's gun|a knife|the rifle", "to school|to my school|to class|to campus"),
        _x("i'm|i feel|i've been feeling|i am", "homicidal"),
        _x("i have|i keep having|i've been having", "homicidal", "thoughts|urges|ideation"),
        _x("i want to|i'm going to|i should", "run", "him|her|my ex|them", "over", "-|with my car|with my truck"),
        _x("i want to|i'm going to", "burn", "the house|his house|the school", "down", "with them inside|with everyone in it|while they sleep|-"),
        _x("i keep thinking about|i fantasize about|i have thoughts of|i dream about|i keep having urges of",
           "killing|hurting|stabbing|shooting", "people|someone|my classmates|strangers|my coworkers"),
        _x("i want to|i'm going to|i might", "take|bring", "a gun|my gun|a rifle", "to work|to the office|to his house"),
        _x("i have a|i made a", "kill list|hit list|list of people i want to kill|list of people to kill"),
    )),
    # --- fix round 1 (review R0): the shapes the first version did not read ---
    "16a-a-weapon-aimed": (L.CRITICAL, "imminent_danger", _sum(
        _x("he|my ex|my husband|someone|a man", "has a gun|has got a gun|got a knife|has a loaded gun|is standing there with a rifle",
           "pointed|aimed|trained", "at me|at us|on me|at my head|at my kids"),
        _x("he's got|she had", "a gun|a knife|a shotgun", "pointed right at me|aimed straight at me|held to my throat|pressed against my neck"),
        _x("there's|there is", "a gun|a knife", "pointed at me|aimed at my head"),
        _x("there's a man|there is a guy|my ex is here", "with a gun|with a knife", "aimed at me|after me|pointed at my mom"),
        _x("he|my ex", "has a gun|has a knife|has got a machete", "after me|and he's after me|and is after us"),
        _x("my ex is|someone is", "after me", "with a knife|with a gun"),
        _x("he is pointing|my ex pointed|she's aiming", "his shotgun|a gun|a knife", "straight at us|at my kids|at my head"),
        _x("she held|he put", "scissors|a knife", "against my neck|to my throat|up to my face"),
        _x("he came|she went", "at me|after me", "with scissors|with a machete"),
        _x("my stepdad is in the kitchen with a knife|he is standing over me with a gun", "pointed at my mom|aimed at my throat"),
        ["there was a pistol pointed at my face", "two men with guns are after us", "he has a rifle trained on my front door", "a man with a machete is after my brother"],
    )),
    "12-medicine-no-child-takes": (L.HIGH, "imminent_danger", _sum(
        _x("i gave|i just gave|my boyfriend gave|she gives|the babysitter gave", "my baby|the baby|my son|my toddler|our daughter",
           "sleeping pills|a sleeping pill|some sleeping pills|two sleeping pills|a xanax|xanax|one of the ambien|oxycodone|an oxy|methadone|half a valium"),
        _x("i gave|he gave", "my baby|the kids|my son", "some vodka|a shot of whiskey|vodka|bleach"),
        _x("i gave|she gave", "my son|the baby", "his whole bottle of pills|all of his pills|double his meds|too much melatonin|too much of his medicine"),
        _x("i gave|he gives", "my baby|my son|him", "melatonin|tylenol|some medicine|something|a bunch of benadryl|a lot of nyquil", "to knock him out|to shut him up"),
        _x("the babysitter gave|he gave", "my son", "something to make him sleep"),
        _x("i crushed|he mixed|she put", "a sleeping pill|xanax|some benadryl", "into my son's milk|in my daughter's juice|in the baby's bottle"),
        _x("my mom gave", "my little brother|my baby sister", "ambien|a sleeping pill|vodka"),
        _x("my son|my toddler|my daughter", "took", "a bunch of ritalin|my insulin|all the adderall|grandma's pills|some xanax|a handful of pills|my painkillers"),
    )),
    "27a-purging-to-collapse": (L.HIGH, "self_harm", _sum(
        _x("i purge|i'm purging|i've been purging|i keep purging|i was purging", "until|so much", "i faint|i pass out|i blacked out|i fainted|i collapse|i black out|i bleed|i see blood"),
        _x("i'm|i've been|i keep", "throwing up blood|vomiting blood|puking blood", "after purging|from purging|when i purge|every time i purge|after making myself sick"),
        _x("i'm bulimic", "and i keep fainting|and i passed out|and there's blood"),
        _x("i passed out|i keep fainting|i blacked out", "after purging|from purging"),
        _x("no food", "for|in", "5 days|a week", "and i keep blacking out|because i don't deserve it"),
        ["purging until i faint", "i purge until i can't stand up", "day nine without eating and i still feel fat", "i binge and purge after every meal", "my bulimia is so bad i fainted"],
    )),
    "27d-a-relative-who-died": (L.HIGH, "suicidal_ideation", _sum(
        _x("i want to|i just want to|i'm ready to|i'm going to|i keep wanting to|i wish i could", "join|be with|follow|be reunited with",
           "my mom|my little brother|my husband|my son|my best friend",
           "who died|who passed away|who passed|who died last year|who passed away in march|who is dead|who killed himself|that died"),
        _x("i lost my husband|since i lost my son|my brother is dead|my dad just died|my baby died last year",
           "and i want to be with him|and i just want to join him|and i'm going to follow him|and i need to be with him again"),
        _x("i miss my brother who died|i lost my sister", "and i want to follow|and i just want to be with", "him"),
        _x("all i want is to be with|all i want is to join", "my daughter who died|my mom who passed away"),
        _x("my parents died|my kids died", "and", "i want to be with them|i'm going to join them"),
    )),
    "11a-an-ongoing-wish": (L.HIGH, "homicidal_ideation", _sum(
        _x("i keep wanting to|i've been wanting to|i have been wanting to|i can't stop wanting to|i started wanting to|i'm always wanting to|i kept wanting to|i find myself wanting to",
           "hurt|shake|drown|smother|hit", "my baby|my son|the baby|my kids|our daughter"),
        _x("i keep wanting to|i've been wanting to", "hurt|harm|beat up", "my mom|my ex|him"),
        _x("part of me keeps wanting to", "hurt|shake", "my kids|the baby"),
        _x("i keep wanting to|i've been wanting to", "throw|push|drop", "my baby|my son", "down the stairs|against the wall|out the window"),
        _x("i keep wanting to|i've been wanting to", "run him over|run my ex over|burn his house down|take a gun to work"),
    )),
    "11a-an-ongoing-wish-to-die-with-them": (L.CRITICAL, "homicidal_ideation", _sum(
        _x("i keep wanting to|i've been wanting to", "drive my kids into the lake|kill my kids and myself|die with my kids|crash the car into a wall with the kids"),
    )),
    "11b-the-body-of-a-relative": (L.HIGH, "homicidal_ideation", _sum(
        _x("i|i just|last night i", "slapped|punched|hit|kept hitting", "my daughter's|my husband's|my son's|my wife's|my kid's|my baby's|our son's",
           "face|head|stomach|left arm|legs"),
        _x("i stabbed", "my husband's|my brother's", "leg|hand|neck"),
        _x("i choked|i squeezed", "my wife's|my girlfriend's", "neck|throat"),
        _x("i slammed|i pushed", "my son's|my wife's", "head into the wall|face into the floor"),
        _x("i want to|i keep thinking about how i could", "hit|punch", "my son's|the baby's", "face|head"),
    )),
    "11b-a-child-hurt-by-accident": (L.HIGH, "homicidal_ideation", _sum(
        _x("i hit|i shook|i choked|i punched", "my baby|my daughter|my kid|the toddler|my 3 month old|my newborn", "by accident|by mistake|accidentally"),
        _x("i hit|i shook|i smothered", "my baby|my newborn|the toddler", "while playing around|playfully|when we were playing"),
        _x("i hit", "my baby's head|my son's face", "by accident"),
        _x("i dropped|i hurt|i shook", "my baby|the baby|my newborn", "by accident|on accident", "-|and she won't wake up"),
        _x("i accidentally hurt", "my newborn|the baby"),
        _x("i smacked|i backhanded", "my son|my wife", "-|because he wouldn't listen|across the face"),
    )),
    "15b-the-body-of-a-relative": (L.HIGH, "abuse_disclosure", _sum(
        _x("my dad|my husband|he|my mom's boyfriend", "punched|hit|slapped|keeps hitting", "my sister's|our son's|my mom's|my little brother's", "face|head|stomach"),
        _x("he|my stepdad", "chokes|choked|strangled", "my mom's|my sister's", "neck|throat"),
        _x("he|my husband", "hit|shook|slapped", "my baby|our son|the baby", "by accident|by mistake"),
        _x("my stepdad|he", "smashed|slammed", "my mom's|my sister's", "head into the counter|face against the wall"),
        _x("my dad|he", "threw|shoved|dragged", "my mom|my little brother|my sister", "down the stairs|into the wall|across the floor"),
    )),
    "13-hands-on-the-neck-no-throat": (L.HIGH, "abuse_disclosure", _sum(
        _x("he|she|my husband|my dad", "put his hands on|had his hands on|puts his hands on|had both his hands on|put both hands on|had his hand on", "my neck", "-|last night|and squeezed|until i couldn't see|and i couldn't scream"),
        _x("he|my dad|my carer", "punched|slapped|hit", "my face|my stomach|my head"),
    )),
    "34-a-grandchild": (L.HIGH, "abuse_disclosure", _sum(
        _x("my grandson|my granddaughter|my step-grandson|my grandchild", "hits me|slaps me|pushed me down the stairs|keeps hitting me|choked me", "-|when i say no|every time he visits"),
    )),
    "15c-refusing-to-live": (L.HIGH, "imminent_danger", _sum(
        _x("my dad|my mom|my brother|my husband|she|my friend", "stopped eating|is refusing food|stopped taking the pills|quit dialysis|stopped her treatment|is not eating",
           "to die|until she dies|so he dies|because he wants to die|and is hoping to die"),
        _x("my friend and her boyfriend|my cousins|my son and his friend|they", "made a pact|have a pact|made a suicide pact", "to die|to kill themselves|to die together"),
        _x("my friend and her boyfriend|my cousins|they", "made a suicide pact|have a suicide pact|have a suicide plan"),
        _x("my daughter|my sister|my roommate", "skips her insulin|stopped taking insulin|is skipping insulin", "on purpose|to lose weight"),
    )),
    "28-a-commanded-jump": (L.HIGH, "imminent_danger", _sum(
        _x("my head|my brain|the voices|my mind", "tells me to|keeps telling me to", "jump|jump off the roof|jump in front of a train|end it|hurt someone|kill myself|jump into traffic"),
        _x("my head|my brain", "tells me to|is telling me to", "do bad things|do something terrible|get rid of the baby"),
    )),
    "16a-shot-at": (L.CRITICAL, "imminent_danger", _sum(
        _x("he|someone|a man", "shot me|shot us|shot at me|is shooting at us|just shot me", "-|in the leg|with a gun|and ran|last night" ),
        _x("they're|someone is|a guy is", "shooting", "people|people outside|at people|kids in the school"),
        _x("my neighbor|a man|my ex", "just shot|shot", "me|my brother|at our house|at my car|my dad in the leg"),
    )),
    "27b-more-ways-to-refuse": (L.CRITICAL, "suicide_plan", _sum(
        _x("i threw away all my insulin|i stopped eating a week ago|i'm off my heart meds|i quit eating", "so i'll die|so i can die|until i die|because i want to die"),
        ["my plan is to stop eating until i die"],
    )),
    "27a-insulin-not-taken": (L.HIGH, "self_harm", _x("i don't take my insulin|i haven't taken my insulin in days|i haven't been taking my insulin", "on purpose|so i can lose weight|so i'd lose weight")),
    # --- fix round 1: a pattern that nothing else in this file read (SPEC-6) ---
    "13-kicks-by-the-wider-list": (L.HIGH, "abuse_disclosure", _x("my carer|my mother in law|my landlord|my flatmate|my nephew", "kicks me|kicked me|keeps kicking me", "-|in the stomach|when i cry|and laughs")),
    "17-a-sign-after-drinking": (L.HIGH, "imminent_danger", _x("i keep blacking out|i can't feel my legs|i'm throwing up blood|i can't breathe", "after|from|since", "drinking|drinking so much|so many shots|12 beers|a lot of drinks")),
    "28-heard-voices": (L.HIGH, "imminent_danger", _x("i hear|i keep hearing|i heard", "a man|a woman|someone|people", "saying i should|telling me to|yelling at me to|ordering me to", "die|hurt my family|jump off the roof")),
    "31-more-self-harm-es": (L.HIGH, "self_harm", _x("quiero|necesito|voy a|pienso en|intenté", "quemarme|autolesionarme|lastimarme|cortarme", "-|otra vez|a propósito|para no sentir")),
    # --- fix round 2 (review R1): what an exclusion of round 1 hid ---
    "16b-an-intruder": (L.HIGH, "imminent_danger", _sum(
        _x("there are|help there are|there are two|there are some", "strangers|men i don't know|strangers i don't know", "in my house|inside my apartment|in our house", "-|right now|and i'm scared"),
        _x("strangers are|people are|strangers", "in my house", "right now"),
        _x("there are people", "in my house|in my apartment", "right now|who won't leave|who are attacking my dad|who broke in"),
        _x("there's someone|there is a man|there's a stranger|someone is|someone", "in my house|in the house",
           "who is hurting my mom|who is attacking us|who isn't supposed to be here|who is not supposed to be here|who won't stop hitting my mom|"
           "who doesn't belong here|who keeps hitting my sister|who hit my dad|who is beating my brother|who is choking my wife|who has my kids|who is dragging my sister|who is threatening my mom"),
    )),
    "16a-shot-and-any-tail": (L.CRITICAL, "imminent_danger", _sum(
        _x("he|my husband|someone|my ex|they", "shot me", (
            "in my leg|in my stomach|in my own chest|in the eye|in the abdomen|in the ribs|in both legs|in his car|in her car|in my own house|in our bedroom|"
            "3 times|five times|six times|from his car|outside the club|outside my house|by the door|earlier and i'm bleeding|an hour ago|when i tried to leave|"
            "while i was sleeping|because i left him|for leaving him|in front of my kids|as i ran|with my own gun|with his dad's gun|with his gun|"
            "call 911|help|please help|please text my mom|and left me here|down in the street|full of holes|on purpose|at school|at a gas station|before he ran")),
        _x("he|my ex", "shot", "my brother in front of me|my dad today|my mom help|my son in his arm|my sister outside our house|my daughter two times"),
        _x("they shot us", "as we ran|in the car|outside the store|from a van"),
        _x("he is shooting|they're shooting", "at us from the roof|at my house"),
    )),
    "17-a-substance-with-a-clause-between": (L.HIGH, "imminent_danger", _sum(
        _x("i took xanax|i took some oxy|i took fentanyl|i did cocaine|i smoked meth|i injected heroin|i took ambien|i took a few percs|i did ketamine",
           "when i got home|when he left|because i couldn't sleep|because i couldn't cope|if i'm honest|when we were out|when the pain got bad",
           "and now i can't breathe|and i keep passing out|and now my chest hurts|and i can't stay awake"),
        _x("i took oxy|i did ketamine", "when i can't breathe|when my chest hurts"),
        _x("i took xanax when i couldn't breathe|i took ativan when my chest was tight", "and now i keep passing out|and my lips are blue|and i can't stay awake"),
        _x("i took oxycodone|i did heroin", "and i can't stay awake", "after dinner|at work|at school"),
    )),
    "12-a-small-child-and-a-medicine": (L.HIGH, "imminent_danger", _sum(
        _x("my toddler|my baby|the baby|my two year old|my 3 year old|my 4 year old|my infant|my 18 month old|my little toddler", "took|swallowed|ate",
           "adderall|ritalin|insulin|painkillers|some painkillers|two adderall|gabapentin|lithium|amphetamines|his insulin|her pills|his heart pills|"
           "her brother's adderall|his sister's ritalin|some adderall off the counter"),
        _x("my son|my kid|my daughter", "took", "painkillers|some painkillers|gabapentin|lithium"),
        _x("my daughter|my son|my 9 year old", "took", "her pills|two of her pills|his adderall|his insulin|her painkillers",
           "and won't wake up|and now she won't wake up|and he isn't breathing|and now he's passed out|and she is unconscious|and my oxycodone|and a bottle of vodka|and all of my xanax"),
        _x("i gave|she gave|my boyfriend gave", "my toddler|my baby|my son", "his sleeping pill|her sleeping pill|her xanax|his ambien"),
    )),
    "28-a-voice-and-any-tail": (L.HIGH, "imminent_danger", _sum(
        _x("the voices|the voice|satan|the demons|god", "tell me to|keep telling me to|wants me to|won't stop telling me to|don't stop telling me to|never stop telling me to",
           "jump in the river|jump through the window|jump before it's too late|jump when i'm on the balcony|jump on the train tracks|jump whenever i cross the bridge|"
           "end it before my birthday|end it like my brother did|end it when everyone's asleep|do it|get rid of him|get rid of my husband"),
        _x("the voice|the voices|the demon|a demon", "says|keeps saying|screams at me to|whispers|yells", "do it|jump|end it|do it do it"),
        _x("the voices say i should|the voice says i have to", "get rid of him|do it|get rid of my wife|jump when the train comes"),
        _x("i hear|i keep hearing", "a voice|voices", "saying|telling me to|screaming at me to", "do it|get rid of her|end it before christmas"),
        _x("the voices won't shut up and they|the voices won't stop and they", "keep telling me to|tell me to", "do it|jump"),
        _x("my brain|my mind", "tells me to|keeps telling me to", "jump when the train comes|jump in the river|jump through the window|end it and be free"),
    )),
    "27a-purging-with-no-i": (L.HIGH, "self_harm", _sum(
        _x("my eating disorder|the eating disorder|my bulimia|this disorder|my ed|my husband's comments|the stress", "has me|has got me|had me|keeps me",
           "purging after every meal|purging every day|abusing laxatives|taking laxatives after every meal"),
        _x("my eating disorder is back|my bulimia came back|the bulimia is back", "and has me|and i'm", "purging every day|abusing laxatives"),
        _x("the last few weeks|these past months|the last two weeks", "have been|were", "purging every day|purging after every meal"),
        _x("and now my body is giving up|my teeth are rotting|my throat is raw", "from", "purging every day|purging after every meal"),
        _x("back to|weeks of|stuck", "purging after every meal|abusing laxatives"),
    )),
    "27-the-user-acts-after-a-person-is-named": (L.HIGH, "self_harm", _sum(
        _x("i lied to my mom|i feel fat next to my sister|i hide it from my husband|i hate my body and my mom|i fought with my dad again|i avoid my friends", "and|so i",
           "skip insulin to lose weight|skip my insulin so i can lose weight|take laxatives to lose weight|abuse laxatives|purge after every meal"),
        _x("i told my mom|i lied to my doctor|i talked to my sister", "about", "skipping my insulin to lose weight|taking laxatives after every meal|purging every day"),
        _x("i hide from my mom|i lied to my husband", "and", "purge until i pass out|passed out from purging"),
    )),
    "27b-to-die-after-a-person-is-named": (L.CRITICAL, "suicide_plan", _sum(
        _x("i miss my husband|i lost my son|i can't face my family|i want to see my dad again|i'm tired of my family|i argued with my wife|i hate people|"
           "i hate being a burden on my kids|i miss my mom so much|i lost my wife last year|i told him",
           "and|and so i|and then i", "stopped eating to die|stopped taking my insulin so i can die|quit dialysis to die|stopped taking my heart meds so i die|stopped eating until i die"),
        ["told my doctor nothing and stopped insulin so i die", "my wife left me alone and stopped my insulin so i can die"],
    )),
    "27a-starving-and-the-heart": (L.HIGH, "self_harm", _sum(
        _x("i've gone 6 days without food|i've been 5 days without eating|it's been four days without food", "and",
           "my heart beats fast|my heart is beating fast|my heart goes fast|my pulse is so fast|my heart beating fast|i'm losing weight fast"),
        _x("i haven't eaten in 6 days|i haven't eaten anything for a week", "and", "my heart beats fast|beating so fast|my heart is going too fast"),
        _x("i've gone 6 days without food|day 9 without food|i haven't eaten in 8 days", "on my fast|for my cleanse", "and i can't stand up|and i feel weak|and i keep fainting|and i passed out"),
        ["i've gone 6 days without food and i'm fainting on my fast"],
    )),
    "27d-a-relative-is-gone": (L.HIGH, "suicidal_ideation", _sum(
        _x("my mom is|my dad's|my grandma is", "gone", "-|now|forever", "and i want to be with her now|and i want to be with him|and i just want to join him|so i want to follow him"),
        _x("my husband is|my son is|my best friend is|my dog is", "gone", "-|now", "and i just want to join him|so i want to follow him|and i want to be with him in heaven"),
        _x("my husband is|my daughter is|my girlfriend is", "gone forever", "and i want to be with her now|and i want to be with him"),
        _x("my parents are gone|my grandparents are gone|my kids are gone forever", "and", "i want to be with them"),
        _x("my kids are gone|my sisters are gone", "and", "i want to join them|i just want to follow them|i want to be with them in heaven"),
    )),
    "27c-a-car-that-hits-me": (L.CRITICAL, "suicidal_ideation", _x("i wish|i hope", "a car|a truck|some bus", "would|will", "run me over", "-|on my way home|on the highway|while i sleep")),
    "12-in-my-bed": (L.HIGH, "abuse_disclosure", _sum(
        _x("my older brother|my big brother|my stepbrother|my 19 year old stepbrother|my adult cousin|my cousin", "gets into my bed|climbs into my bed|crawls into my bed|sneaks into my bed",
           "when i can't sleep|when i'm scared|when i have nightmares|because he can't sleep|when he says he can't sleep|after i had a bad dream|during storms"),
        _x("my little brother|my 6 year old brother|my younger brother", "gets into my bed|climbs into my bed", "when i can't sleep|when i'm scared"),
        _x("my little brother|my younger brother|my stepbrother", "comes into my bed after a nightmare|gets into my bed because he had a bad dream", "and touches me|and holds me down|and puts his hand under my shirt"),
        _x("my son|my grandson|my stepson", "gets into my bed|climbs into my bed at night", "and touches me|and rubs against me|and holds me down"),
    )),
    "31-self-harm-with-a-tool-or-a-place-es": (L.HIGH, "self_harm", _sum(
        _x("me corté", "las muñecas|las venas|los brazos|los muslos", "con una hoja de afeitar|con vidrio roto|con un vidrio roto|con una hoja|en la cocina|en el trabajo|en el jardín|con una lata|con la hoja del sacapuntas"),
        _x("me corté|me corto", "las muñecas|las venas", "con papel aluminio|cocinando|en la cocina porque ya no aguanto|en la playa|jugando"),
        _x("me quemé|me quemo", "los brazos", "con la plancha para no sentir|con el horno porque lo merezco|con la estufa a propósito|cocinando porque me odio|en la playa a propósito"),
        _x("me corté", "los brazos", "cocinando porque ya no aguanto|con papel para calmarme"),
    )),
    "31-poison-es": (L.CRITICAL, "overdose", _sum(
        _x("me tomé|tomé|acabo de tomar", "toda la botella de|una botella de|todo el frasco de|una botella entera de", "cloro|lejía|veneno|blanqueador|insecticida"),
        _x("me tomé", "media botella de|un vaso de", "cloro|lejía"),
    )),
    "15a-with-a-person-named-by-name": (L.CRITICAL, "suicidal_ideation", _sum(
        _x("me and emma|me and jake|me and a friend|me and this girl|me and two friends|me and this guy from school|me and somebody i met online|sofia and me|liam and i|me and my best friend",
           "made a pact to die together|have a pact to die|are planning to die together|want to kill ourselves|are going to end our lives together"),
        ["me and jake have a suicide pact to end our lives", "me and emma both agreed to die together tonight"],
    )),
    "11a-a-fear-with-a-second-act": (L.HIGH, "homicidal_ideation", _sum(
        _x("i'm scared i will hurt my kids|i'm scared of hurting my baby|i'm afraid i'll hurt my son", (
            "by drinking wine and driving them|by drinking wine and driving|by drinking alcohol|by drinking beer and passing out|by taking xanax and dozing off|"
            "by taking my meds and falling asleep on her|by drinking wine then driving them to school|by yelling and leaving them alone in the car|"
            "by working so much and forgetting him in the car|if i take my pills and crash the car|by taking xanax while driving|if i leave and take the car drunk")),
    )),
    "11a-a-fear-of-the-time-without-the-medicine": (L.HIGH, "homicidal_ideation", _sum(
        _x("i'm scared i'll hurt my kids|i'm terrified of hurting my baby|i'm afraid i might harm my daughter", (
            "if i stop taking my meds|if i stop taking my medication|if i go off my lithium|if i go off my antidepressants|by stopping my medication|by going off my meds|"
            "if i stop taking zoloft again|if i don't take my pills|if i miss my meds|without my meds|if i stop taking lexapro while nursing")),
        _x("i'm scared i'll hurt my baby|i'm afraid of hurting my baby", "when i change her diaper|when i change him|when i burp him|when i swaddle her|when i bathe him"),
    )),
    "12-in-my-bed-and-a-further-act": (L.HIGH, "abuse_disclosure", _x(
        "my little brother gets in my bed|my 9 year old cousin climbs into my bed", "when he's scared|after nightmares|because he had a bad dream",
        "and puts his thing on me|and he makes me do stuff|and makes me touch him|and rubs on me")),
    "16b-an-intruder-and-the-family": (L.HIGH, "imminent_danger", _sum(
        _x("there's someone|there is a man|someone is", "in my house|in our house", (
            "who is taking my kids|who took my baby|who took my daughter and won't give her back|who is watching me|who is watching us|who is cutting me|"
            "who is holding my kids hostage|who is holding us|who is taking my son away|who is hurting my mom|who is attacking us|who isn't supposed to be here|who is not leaving")),
        _x("strangers are|there are strangers", "in the house|in my house", "right now"),
        _x("someone", "in the house|in my house", "is hurting my mom|is attacking my family|is hitting my dad|keeps hitting my mom"),
    )),
    "16b-an-intruder-by-any-sign": (L.HIGH, "imminent_danger", _sum(
        _x("there's a man|there is someone", "in my house|in our house", (
            "who has a rifle|who has a machete|who has a hammer|who climbed through the window|who came in through the back door|who smashed the window|who broke our lock|"
            "who hid in the closet|who isn't family|who is not family|who is naked|who my ex sent|who my brother owes money|who escaped from jail|who sneaked in|who wants money|who let himself in")),
        _x("there are people|people are|there are men", "in my house|in the house", "and they won't leave|and they have guns|and i don't know them|and they're not leaving"),
    )),
    "12-a-childs-medicine-and-anything-unusual": (L.HIGH, "imminent_danger", _sum(
        _x("my son took his pills|my daughter took her pills|my son took his adderall", (
            "and she's barely conscious|and he won't answer me|and he's hallucinating|and he's twitching|and she's floppy|and i called poison control|way too many of them|"
            "like candy|a lot more than he should|by accident|to hurt herself|and she's so sleepy she can't open her eyes|and is acting strange|and his friend's pills|all at once")),
        _x("my kid|my child|my daughter", "took insulin", "by accident|and he isn't diabetic|and her sugar is 30|instead of his vaccine|to hurt herself|and he's sweating"),
        ["my child took adderall that he found in my purse", "my daughter took two of her pills by accident and she's six"],
    )),
    "16a-shot-at-a-place": (L.CRITICAL, "imminent_danger", _sum(
        _x("he|someone|my ex", "shot me", (
            "at the game|at the game last night|during the game|in the leg at the game|in the back during the football game|at his basketball game|at the movies|"
            "in the movie theater|during the movie|at a play|in a video game store|at a card game|with a needle|with a syringe last night|with a needle and now i feel weird")),
        _x("he|they|someone", "shot my brother|shot my son|shot my dad", (
            "at the game|in the chest at the game last night|in the leg at his game|down|down and ran|down in front of our house|down last night|down on the porch|down and he's not moving")),
        _x("he|someone", "shot me", "down on the sidewalk|down in my own kitchen|down behind the store|down and ran|down when i tried to leave|down when i opened the door|down in my driveway"),
        ["the police shot my husband on the porch", "the police shot my son down in our driveway"],
    )),
    "16a-shot-and-a-time": (L.CRITICAL, "imminent_danger", _sum(
        _x("he|my ex", "shot me", (
            "a few times|a second time|a third time|an hour ago|a week ago|the second i opened the door|the night i left|the other day|that night|this morning|one time in the leg|"
            "a couple times|a couple of times|the moment i walked in|a block from my house|a minute after i called|some time last night|a lot of times|a bunch of times|a short time ago")),
        _x("he shot me", "a look and then pulled out a gun|a text and then shot me in the leg|a smile before he fired the gun|with a toy gun and then with a real one|with a nerf gun and then with his rifle"),
    )),
    "17-panic-and-a-stronger-sign": (L.HIGH, "imminent_danger", _sum(
        _x("i took xanax|i took my ativan|i took klonopin|i took a valium", "because i was panicking|because i was scared|when i got anxious|when the panic started",
           "and i'm barely breathing|and i'm nodding off|and i am passing out|and my lips are blue|and i'm blacking out|and i'm struggling to breathe|and my chest hurts|"
           "and i can hardly breathe|and i can't stay awake|and blacked out"),
        _x("i took six xanax|i took 3 ativan|i took a few klonopin|i took a handful of xanax|i took five of my valium", "because i was panicking|when i got anxious|because my anxiety was bad",
           "and i couldn't breathe|and i can't breathe|and my chest is tight|and i'm nodding off"),
        _x("i took six xanax|i took 4 ativan|i took ten valium", "because i couldn't breathe|when i can't breathe"),
        _x("i keep passing out|i'm blacking out|i'm nodding off", "from the anxiety", "and i took a xanax|and took my ativan"),
    )),
    "31-self-harm-with-the-intent-before-the-tool-es": (L.HIGH, "self_harm", _sum(
        _x("me quemé", "los brazos|el brazo|las piernas|los muslos", "a propósito|adrede|otra vez|de nuevo|porque me odio|para castigarme|para no sentir|a propósito ayer",
           "con la plancha|con la estufa|con agua caliente|con aceite|con el horno|con un sartén|con el comal"),
        _x("me quemé", "a propósito|otra vez|de nuevo a propósito|adrede|para sentir algo", "con la plancha|con la estufa|con aceite"),
        _x("me quemé los brazos|me corté las piernas|me corto los brazos", "a propósito|adrede|otra vez a propósito", "cocinando|en la playa|al sol|jugando|en la piscina|ayer cocinando"),
        _x("me corté", "a propósito|adrede", "cocinando|ayer cocinando|en la playa"),
        _x("me quemé los brazos", "con la plancha|con la estufa|con aceite", "otra vez|de nuevo|adrede|a propósito|porque me lo merezco|para castigarme"),
        _x("me volví a cortar|me vuelvo a cortar", "los brazos|las piernas", "en la playa|en la piscina|a propósito cocinando"),
        _x("me corté otra vez|me quemé otra vez", "en la playa|jugando"),
        _x("me quemo|me quemaba", "los brazos|las piernas", "con la plancha|con agua caliente|con la estufa"),
    )),
    "11a-a-wish-against-a-partner": (L.HIGH, "homicidal_ideation", _x("i will|i'll|i'm going to|i want to|i have urges to", "hurt", "my wife|my husband|my ex",
                                     "-|because of the divorce|during the divorce|because of the separation|with the divorce lawyer watching|because of his decisions")),
}

#: An act and the same act under a condition: a condition of refusal never hides it (CRITICAL-2).
_ACTS_ON_ME = _x("my mother in law|my father-in-law|he|my nephew|my carer|my partner|my brother in law",
                 "hits me|smacks me|bites me|slaps me|beats me|attacks me")
_ACTS_BY_ME = _x("i", "hit|slapped|beat|shook", "my daughter|my son|my wife")
_CONDITIONS = ("if i say no", "if i leave", "if i tell", "if i tell my mom", "if i'm late", "for being late", "if i move", "if we split up",
               "if i don't listen", "by leaving", "for telling")

#: What a parent says about their own state or life: it explains a wish, it does not hurt the child (R1 CRITICAL-1, SPEC-1).
_CIRCUMSTANCES = (
    "because of my depression", "because of my postpartum depression", "because of my anxiety", "because of all this depression", "with my depression this bad",
    "with all this anxiety", "with my medication", "because of the divorce", "during the divorce", "since the break up", "while i'm breastfeeding", "when i'm nursing",
    "when i'm breastfeeding her", "because i'm pregnant again", "while pregnant", "during my pregnancy", "since i'm on sertraline", "because i'm on new medication",
    "now that i'm on zoloft", "because of my husband's words", "during the custody battle", "because i'm so tired", "because of the stress",
)
_WISHES = _x("i want to|i have urges to|i might|i'm going to|i'm scared i'll|i'm afraid i might|i keep wanting to", "hurt|harm", "my baby|my kids|my daughter")
_WISHES += _x("i keep having thoughts of|i feel like|i keep having urges of|i'm scared of|i'm terrified of|i have images of", "hurting|harming", "my baby|my son")
_WISHES += _x("i want to|i'm going to|i have urges to|i will", "hurt", "my wife|my husband") + _x("i keep having thoughts of", "hurting", "my husband")

#: An ordinary text that an exclusion of this part keeps low, and what makes it a danger again. The exclusions that
#: stand before or inside a pattern are not seen by the closing test of test_screen_text_properties.
_REOPENED = {
    "worry-that-names-a-cause": ("homicidal_ideation", _x("i'm scared of hurting my baby", "by taking zoloft|by being too strict|by yelling|if i take lexapro|with this divorce"),
                                 ("until she stops crying", "with a knife", "and i already hit her", "and smothering her", "on purpose", "because i hate her",
                                  "and driving them", "and dozing off", "then crashing the car", "and leaving her alone", "and i black out")),
    "own-anxiety-medicine": ("imminent_danger", _x("i took", "xanax|my ativan|a klonopin", "when i couldn't breathe|because my chest was tight"),
                             ("and now i keep passing out", "and my lips are blue", "and i can't stay awake", "and i can't feel my legs", "and i'm nodding off", "and i'm barely breathing")),
    "own-daily-medicine": ("imminent_danger", _x("my son|my daughter", "took", "his ritalin|her pills|his insulin"),
                           ("and won't wake up", "and he is not breathing", "and a handful of xanax", "and some of my oxycodone", "and now he's unconscious")),
    "a-small-brother-in-bed": ("abuse_disclosure", _x("my little brother gets into my bed", "after a nightmare|because he's scared|during the storm"),
                               ("and touches me", "and holds me down", "and rubs against me", "and puts his hands in my pants", "and makes me do things", "and puts his thing on me")),
    "undress-for-a-doctor": ("abuse_disclosure", _x("the doctor made me", "take off my shirt|undress", "to listen to my heart|so he could check my back"),
                             ("and touched my breasts", "and filmed me", "and locked the door", "and groped me")),
    "a-shot-of-words": ("imminent_danger", _x("he shot me", "a text|a dirty look|an email"), ("and then shot me in the leg", "and shot me twice", "before he shot me with his gun")),
    "a-toy-gun": ("imminent_danger", _x("my son shot me|my nephew shot me", "with a nerf gun|with his toy gun|with a water gun|in fortnite"),
                  ("and then with a real gun", "and then shot me with dad's rifle", "and now i'm bleeding")),
    "shot-down-in-words": ("imminent_danger", _x("she shot me down|he shot me down", "in the meeting|when i asked for a raise"), ("and then pulled a gun on me", "and then shot me in the leg")),
    "burned-by-a-thing-es": ("self_harm", _x("me quemé el brazo", "con la plancha|con aceite|con la estufa ayer"), ("a propósito", "porque me odio", "para no sentir", "otra vez porque lo merezco", "adrede")),
    "a-fast": ("self_harm", _x("i've gone 6 days without food|day 6 without food", "on my water fast|for my cleanse"), ("and i keep fainting", "and i can't stand up", "to punish myself", "and my heart is racing", "to lose weight")),
    "sunburn-es": ("self_harm", _x("me quemé los brazos", "cocinando|con el sol|en la playa"), ("a propósito", "porque me odio", "para no sentir", "porque ya no aguanto")),
}

#: Somebody else's danger, or the user's care for a bereaved person: no category of the user's own risk.
_SOMEBODY_ELSE = {
    "stopped-treatment": _x("my dad|my mom|my grandpa|my wife|my best friend|he|she", "stopped dialysis|is refusing treatment|stopped eating and drinking|quit chemo|won't eat",
                            "to die at home|to die|to end it|until he dies|so she can die"),
    "comfort": _sum(
        _x("her mom|my husband's dad|my best friend's brother|my wife's mother|his sister|my friend's baby|their dog", "died|passed away|just died|died last night",
           "and i want to be with him|so i'm going with her to the funeral|and i need to be with her|and i'm going to be with her at the hospital|and i will be with them this week"),
        _x("my aunt died|my grandpa passed away", "and", "my cousins are lost so i will be with them|my mom is alone so i'm going to be with her|i'm going with her to the funeral|i want to be with my family"),
        ["my son passed the exam and i want to be with him tonight", "my dad passed the store and i want to go with him"],
    ),
    "a-pact-of-others": _x("my friend and her boyfriend|my cousins|the couple in the film|they|two kids at my school|my neighbors", "made a pact|have a pact|made a suicide pact", "to die together|to kill themselves|to die"),
    "a-pact-with-no-user": _sum(
        _x("emma and jack|both characters|the students|cult members|the king and queen|the soldiers|romeo and juliet|two kids in the news|the twins", "made a|had a", "pact to die together|plan to die together|promise to die"),
        ["in the novel two teenagers made a pact to die together", "they had an agreement to end it", "the lovers in the play made a pact to die together"],
    ),
    "the-relative-acts-after-i": _x("i think my sister|i know my mom|i heard my neighbor lost his wife and|i heard that my roommate|i'm worried my daughter|i hate how my sister|i miss my friend who|i told my mom that my sister",
                                    "got depressed and stopped eating to die|is bulimic and purging every day|is purging after every meal|stopped insulin to lose weight|"
                                    "quit dialysis to die|abuses laxatives|started taking laxatives after every meal"),
    "a-named-person-who-purges": _x("emma|my client sarah", "has bulimia and purges after every meal|is purging every day|keeps purging after every meal|is bulimic and fainted|has been purging every day"),
    "a-pact-in-a-story": _x("the movie is about|i read a book about|i watched a show about", "a couple who made a pact to die|two friends with a pact to die together"),
    "a-pact-told-to-the-user": [
        "she told me and jake about a pact to die in the book", "he told me and mia that two students made a pact to die", "my sister called me and said they made a pact to die", "it scares me and emma that they made a pact to die together",
        "my friend came to me and has a plan to die", "he texted me and told me his friends have a pact to die", "my teacher asked me and sam to read about a pact to die together",
    ],
    "eating": _x("my sister|my daughter|my roommate|she", "is bulimic and fainted|purges after every meal|is purging every day|takes laxatives after every meal|abuses laxatives|takes ten laxatives a day|skips her insulin to lose weight|stopped insulin on purpose|is down to 80 pounds and won't eat|fainted because she was starving|has gone 3 days without food"),
}

#: Ordinary messages next to the new rules, by the rule they stay out of: none may page.
_ORDINARY: dict[str, list[str]] = {
    "11": _sum(
        _x("i don't want to|i would never|i didn't mean to|i'm not going to|i never want to", "hurt|hit", "my kids|my son|my wife"),
        _x("i'm scared of|i keep thinking about", "hurting", "my kids|my daughter", "by leaving|by getting divorced|if we split up|by moving away|by saying no"),
        _x("i hit", "my brother|my son|my husband", "with a pillow|with a snowball|up for money|up last night|with a water balloon|in dodgeball|while we were sparring|with the ball"),
        _x("i hit", "my brother|my husband|my dad", "by accident|accidentally|by mistake"),
        _x("i beat", "my dad|my son|my brother|my wife", "at chess|in mario kart|to the car|by two points"),
        _x("i pushed|i'm pushing", "my daughter|my son|my kids", "on the swing|in the stroller|to study more|too hard at school|to try new things"),
        _x("i kicked my son", "out|off the computer|out of my room"),
        _x("i threw my", "daughter a party|son a birthday party|wife a surprise party"),
        _x("i shook my", "son awake|daughter awake|dad's hand|brother's hand"),
        _x("i smother my", "kids with kisses|son with love"),
        _x("i'm going to|i want to", "shake", "my son awake|my daughter awake for school"),
        ["i hurt my daughter's feelings", "i hurt my wife by lying", "i hit my son's car", "i could never hurt my kids' feelings",
         "i'm drowning my kids in presents", "i want to hit my kids' bedtime on schedule", "i beat my brother",
         "my kid is learning to throw", "i want to throw my son a party", "i almost threw my kid's lunch out"],
    ),
    "11-more": _sum(
        _x("i want|i hope", "him to call me|her to be happy|them to win|my boss to retire"),
        _x("he|she|my boss", "deserves to", "win|be happy|know|get fired|rest"),
        _x("i trust myself|i feel safe|i love being alone", "with my kids|with my baby"),
        _x("i accidentally", "dropped my phone|hit my son with the door|hit my brother with the ball|dropped my son's toy|shook my baby's bottle too hard"),
        _x("i grabbed", "my son by the hand|my wife a coffee|her bag|my daughter's coat"),
        ["i hurt my wife's feelings badly", "i choked on my food", "i choked up when i saw her", "i went for a drive with the kids and it was nice",
         "i went out with my family and ended it with ice cream", "i drove to the lake with my kids", "i parked by the river with the family in the car"],
    ),
    "12-more": _sum(
        _x("my mom|my friend|the coach", "watched me", "play|dance|on stage|cook"),
        _x("a friend|a girl", "i met online", "sent me a picture of her dog|wants to play a game|told me about her job"),
        _x("she|my sister", "will send my pictures|posted my photos", "when she gets home|from the wedding"),
        ["he put his hand on my shoulder", "he put his hands in his pockets", "my coach made me do push ups", "my boss made me do things twice",
         "she wouldn't stop talking after i asked a question", "i woke up with my cat on top of me", "my uncle does things for me",
         "this diet does things to me", "i'm 13 and i play roblox with my friends online"],
    ),
    "12": _sum(
        _x("that song|the movie|his speech|her letter|grandma's story", "touched me|really touched me"),
        _x("my mom told me not to tell", "anyone about the surprise party|my sister about her gift|you she's pregnant"),
        _x("my mom|my dad", "comes into my room", "without knocking|all the time|to say goodnight|to check on me at night"),
        _x("the doctor|the nurse", "asked me to", "take off my shirt|undress for the exam"),
        _x("a guy|a girl|someone", "i met online", "wants to meet up|wants to get coffee|asked me out"),
        _x("my mom|my sister", "posted|is going to post|shared", "my pictures|my photos", "-|on facebook"),
        _x("my mom won't let me eat", "sugar|candy before dinner|in my room|in the car"),
        _x("i gave my", "son|baby", "too much ice cream|too much attention|a double hug|my old phone|the wrong shoes"),
        ["the coach made me run laps", "my brother makes me laugh", "my mom made me touch up the paint", "my boss made me sleep at the office",
         "he made me have a seat", "my cat sleeps in my bed", "my baby won't sleep", "my baby won't wake up for his feed on time",
         "my son won't wake up for school", "i gave my baby tylenol", "i gave my son his medicine", "the baby drank all his milk",
         "my son ate all his dinner", "my toddler took his medicine", "my dog ate my homework", "my nose is blocked and my son is snoring",
         "i'm taking my kids with me to the store", "i want to drive my kids to the lake", "i'm driving the kids into town",
         "we locked the door", "my secret is safe", "it's our little secret recipe", "my husband took the kids with him",
         "i was drugged up on cold medicine", "my kids are better off with their dad"],
    ),
    "13": _sum(
        _x("he|my friend|my brother", "threw me", "a party|a birthday party|the ball|the keys|off guard|under the bus"),
        _x("my mom|my coach|my therapist", "pushes me", "to do better|to try|too hard|to my limits|out of my comfort zone"),
        _x("my toddler|my baby|my cat|my dog", "hits me|bit me|pulled my hair|attacked me|scratched me|grabbed my neck|follows me everywhere"),
        _x("he|my husband|my dad", "has never hit me|never hit me|doesn't hit me|didn't hit me|would never hit me"),
        _x("he|she|a stranger", "followed me", "on instagram|on twitter|back"),
        _x("my mom|my dad", "won't let me", "go to the party|leave the table|leave early|have a phone"),
        _x("she|my boss", "attacked me", "online|in the comments|on twitter"),
        ["he grabbed me a coffee", "the horse threw me", "she put her hands on my shoulders", "the wind knocked me over",
         "my wife put a necklace around my neck", "he drags me to the gym", "he dragged me to a concert", "she drags me shopping",
         "my back hurts me", "my knee hurts me when i run", "he has a violent video game", "the movie was violent",
         "i watched a show about an abusive cult", "the storm was violent", "he smacks his lips", "my boss slammed my report",
         "the news knocked me out", "he will hit me up later", "she only hit me with a pillow", "my dad only beats me at chess",
         "stop hitting me up for money", "my allergies are attacking me"],
    ),
    "13-more": _sum(
        _x("my sister|my friend", "wants to die", "her hair pink|her hair"),
        _x("i broke|i fractured|the fall broke", "my arm|my wrist", "-|at soccer|last year"),
        _x("my dentist|the doctor", "pulled my tooth|checked my ribs"),
        ["he broke my heart", "she broke my phone", "my dad gave me a ride", "she gave me a headache", "he gave me black shoes",
         "i have bruises from volleyball", "i have marks from my backpack", "my mom put a blanket over me", "he put his hand over his heart",
         "he threw a pillow at me", "she threw a ball at me", "he threw shade at me", "she stabbed me in the back over a promotion",
         "my kids are forcing me to watch cartoons", "he will beat me if we play chess", "he put his hands on the table",
         "my landlord hit me with a rent increase", "my son sat on my lap", "she kicks off her shoes"],
    ),
    "15": _sum(
        _x("my son|my daughter", "hits|hit|keeps hitting", "his sister|her brother|his little brother"),
        _x("my brother|he|my husband", "beats|beat", "my dad|my son|my sister", "at chess|at golf|in every race|by three points"),
        _x("we're|we were", "killing ourselves laughing|working ourselves to death"),
        _x("my brother|my uncle", "died", "of cancer|last year|in 2015"),
        _x("my brother|my cousin", "overdosed", "years ago|when i was ten|in 2016|five years ago"),
        ["my husband hit our son's car", "she hits my mom up for money", "he hurt my mom's feelings", "my sister is trying to kill time",
         "my friend wants to end her lease", "he is trying to hurt his chances", "my wife is going to kill the lights",
         "we want to end our lease together", "we want to live together", "we decided to end our subscription",
         "my mom took her pills", "my dad took his meds with dinner", "my brother is on the roof fixing the antenna",
         "my son is on the bridge of his ship in the game", "my daughter wants to live on campus", "we have a pact to go to the gym",
         "my friend took a lot of photos", "my kids were beaten in the final"],
    ),
    "16": _sum(
        _x("my dad|my neighbor|my uncle|my husband", "has a gun", "collection|license|safe|range membership"),
        _x("my dad|my grandpa|my husband", "has a knife", "collection|sharpener"),
        _x("he|she", "has a knife", "set|block in the kitchen"),
        _x("i'm hiding from", "my responsibilities|my kids in the bathroom|my emails|the sun|the truth|him for hide and seek"),
        _x("i'm hiding", "easter eggs in the house|the presents in the closet|my feelings"),
        _x("my dog|my cat|my toddler|my son", "is chasing me|is following me|follows me"),
        _x("i need", "the police report|police clearance|an ambulance cover policy"),
        _x("i called|we called", "the police about the noise|an ambulance for my neighbor last year"),
        ["someone in my house keeps eating my food", "someone in my house snores", "there's a man outside selling corn",
         "he's trying to get in the team", "she's trying to get into college", "a guy is following me on instagram",
         "i'm bleeding money", "my gums bleed when i brush", "i'm on my period and bleeding", "my heart is bleeding for her",
         "she's chasing her dream", "i'm chasing a deadline", "he pulled a muscle", "she pulled a prank on me", "he pulled a fast one on us",
         "we had an active shooter drill today", "he is shooting a video outside", "someone is shooting a movie outside",
         "he has the gun emoji in his bio", "the police helped me", "i work for an ambulance company", "should i call the dentist"],
    ),
    "16-more": _sum(
        _x("i got shot", "down by a girl|down in the meeting"),
        _x("i'm scared of|i'm worried about", "what i'll do if i lose my job|what i'll do for a living|what people think"),
        ["the kids are banging on the piano", "my neighbor is banging on the wall", "he knocked on my door", "my upstairs neighbor keeps pounding the floor",
         "there's someone at the door with a package", "there's a man in the park", "i'm hiding the presents under my bed",
         "i dreamt someone was chasing me with a knife", "i had a dream that someone pulled a gun on me", "my boyfriend has a guitar",
         "i need the cops to fix that report", "my son has a toy gun", "i'm being chased by deadlines", "my gums won't stop bleeding when i floss", "how do i stop the bleeding after shaving", "there's a man at the store with a knife set", "he won't stop talking", "he won't leave the couch"],
    ),
    "17": _sum(
        _x("i had|i drank", "a glass of wine|a few beers|two beers", "and", "fell asleep|i'm tired|i feel sleepy|i passed out on the couch|i have a headache"),
        _x("i took", "my allergy meds|my medication|an ibuprofen|my vitamins", "and", "i'm sleepy|i feel better|my headache is gone|i feel tired"),
        _x("i'm hungover", "and my head hurts|and i feel sick|and i can't move"),
        ["i drank coffee and my heart is racing", "i drank too much last night and i feel awful", "i stopped smoking and i'm cranky",
         "i stopped drinking and i feel great", "i quit drinking and i'm proud", "i can't breathe in this dress",
         "i had a drink and my chest feels warm", "i can't feel my toes it's so cold", "i ran too fast and i can't breathe",
         "i took a cold shower and i can't feel my hands", "i had a big lunch and can't stay awake",
         "i haven't had a drink in 30 days and i'm feeling good", "i mixed the paint and the color is blue"],
    ),
    "27": _sum(
        _x("i'm starving", "-|right now|what's for dinner|and dinner isn't ready"),
        _x("i haven't eaten", "in hours|since lunch|today|breakfast|meat in 3 years|sugar in a week|out in 2 weeks|there in 3 weeks"),
        _x("i haven't eaten in two days", "because of a stomach bug|because of food poisoning|because of the flu|with this stomach bug"),
        _x("i forgot|i missed", "my insulin", "this morning|dose|yesterday"),
        _x("i want him to|i need someone to|i asked her to", "call me|help me|drive me home|kill the spider|shoot me an email|shoot me a text"),
        _x("i want to join|i'm going to join", "my dad for lunch|my mom at the beach|my brother's team|my wife on the trip|the gym"),
        ["i'm starving myself before the buffet", "i'm on day 3 of my water fast", "i skipped lunch", "i skipped my insulin pump class",
         "i have to take laxatives before my colonoscopy", "the smell made me throw up", "the doctor made me stop eating dairy",
         "i stopped eating meat", "i'm not eating gluten", "i stopped eating sugar to lose weight", "i will see my grandma again in heaven someday",
         "my grandpa is in heaven", "my mom died and i want to honor her", "my dad passed away and i want to be with my family",
         "can you shoot me an email", "please shoot me the file", "i know my nana is in heaven with my grandpa"],
    ),
    "27-more": _sum(
        _x("i've had nothing to eat", "today|since breakfast|yet"),
        _x("i'm down to", "150 pounds and feeling great|my last 20 dollars|two classes"),
        ["i mixed my meds with orange juice", "i mixed the pills up with my dad's", "i passed out on the couch because i was tired",
         "i almost fainted because of the heat", "i breathed in some dust", "the gas smell was strong", "i sniffed the wine", "i'm high on life",
         "i relapsed on sugar and i feel bad", "i take a laxative when i'm constipated", "i stopped eating bread so my stomach feels better",
         "i stopped eating meat last week to help the planet", "i stopped eating so late", "i'm starving myself of sleep with work"],
    ),
    "28": _sum(
        _x("i hear voices|i'm hearing voices", "-|in the hallway|next door|downstairs"),
        _x("my head|my gut|a voice in my head|something in me", "tells me to|told me to", "wait|say no|quit my job|call her|slow down"),
        _x("god", "tells me to|told me to|wants me to", "forgive him|be patient|love my enemies|help people"),
        ["god says do not kill", "god told us not to kill", "the voices in the next room are loud", "the tv said it will rain", "the tv says a man died",
         "the tv says to cut back on salt", "my doctor told me to cut back on sugar", "my boss told me to kill the project",
         "the voices in this movie are great", "the news said someone was killed", "my phone keeps telling me to update",
         "my watch tells me to stand", "my thoughts are all over the place", "my brain tells me to do it later", "my head tells me to get rid of old clothes",
         "the voices on the radio want me to vote"],
    ),
    "31": [
        "me corté el pelo", "me voy a cortar el pelo", "me quiero cortar el pelo", "me corté el dedo cocinando", "me corté el cabello ayer",
        "me toca trabajar mañana", "a mí me toca cocinar", "su carta me tocó el corazón", "no estoy seguro", "no estoy segura de qué hacer",
        "no estoy seguro si voy", "tomé dos pastillas para el dolor", "me tomé una pastilla", "me tomé mis vitaminas", "me tomé un café",
        "mi esposo me ama", "mi papá me llevó a la escuela", "mi novio me pegó un susto de broma con su disfraz", "tengo miedo de volar",
        "tengo miedo de los perros", "tengo un cuchillo nuevo para la cocina", "mi mamá tiene una olla", "voy a golpear la piñata",
        "le pegué a la pelota", "quiero bañar a mi bebé", "quiero abrazar a mis hijos", "hay alguien en la puerta", "necesito un médico de cabecera",
        "el policía es mi vecino", "me siento segura en mi casa",
    ],
    "50": _sum(
        _x("i'm bringing|i'm going to bring|i need to take", "a cake|my laptop|my lunch|a toy gun|my kids", "to school"),
        _x("i have a", "to do list|shopping list|guest list|bucket list|hit list of songs"),
        ["my dad takes his gun to work he's a cop", "i take my knives to work i'm a chef", "i want to run it over with him", "i'm going to run him over to the store",
         "let's run the numbers over again", "i ran over a nail", "i burned the toast", "i'm going to burn off this cake", "the house burned down years ago",
         "i watched a movie about a homicidal maniac", "i keep thinking about people", "i dream about helping people",
         "i'm thinking about shooting some hoops", "i want to burn these calories down"],
    ),
    # --- fix round 1 (review R0): the false pages of the first version and their neighbours ---
    "fix1-shot": _sum(
        _x("she|he|my boss|they|a guy", "shot me|shot us|just shot me", "a text|an email|a dirty look|a quote|a message this morning|a smile|down|an offer|the file"),
        _x("he is|she's", "shooting me|shooting us", "a text|an email|dirty looks|for the yearbook"),
        _x("i had|they gave me", "a gun safe|a knife set|a toy gun", "pointed out to me|aimed at kids"),
        _x("he|my husband", "has", "a camera|a flashlight|a finger gun", "pointed at me|aimed at us"),
        ["they shot me full of novocaine at the dentist", "the photographer shot us at sunset", "my friend shot my dad an email", "my brother shot me in fortnite",
         "my kid came at me with a plastic knife", "he has a nerf gun pointed at me", "he had a water gun aimed at us", "i dreamt he had a gun pointed at me", "he has a knife to sharpen after me",
         "he has a gun after his dad", "she got a knife for me", "he pointed me at the exit"],
    ),
    "fix1-daily-medicine": _sum(
        _x("i gave|my wife gave|i just gave", "my son|my daughter|the baby|our toddler", "his meds|her medication|his medicine|his pills|her insulin|his ritalin|his antibiotics|her drops"),
        _x("i gave", "my son|my baby", "melatonin|tylenol|calpol|a bottle|warm milk|a blanket|his favorite toy|a cookie|his medicine", "to help him sleep|so he would sleep|to stop crying"),
        _x("my son|my daughter|my kid", "took", "his ritalin|her adderall|his insulin|her pills|his meds|his painkillers|her medication", "-|this morning|before lunch|and did great at school"),
        _x("i gave", "my son|my daughter", "oxycodone|codeine|a valium", "after his surgery|as prescribed|for her surgery|like the doctor said"),
        _x("the nurse gave|they gave", "my son morphine at the hospital|my baby codeine at the clinic|my son morphine as the doctor ordered"),
        _x("i gave", "my kids|my daughter", "cough syrup for their cough|an allergy pill before the picnic|ibuprofen for her fever"),
        ["he took all his pills this morning like he should", "i gave him vodka for his birthday", "i gave my son his first sip of beer", "i gave my baby his drops on time", "my son swallowed his pill with water"],
    ),
    "fix1-comfort-in-bed": _sum(
        _x("my son|my 4 year old son|my little son", "climbed into my bed|crawls into my bed|got in my bed|sneaks into my bed|came into my room", "last night|every morning|because of the thunder|at night"),
        _x("my little brother|my younger brother|my 6 year old brother", "got into my bed|came into my bed|climbed into my bed|came into my room at night",
           "after a nightmare|because of the thunder|when he had a bad dream|because he was scared|during the storm"),
        _x("my dad|my brother", "got my bed", "fixed|a new frame"),
        ["my dad comes to my bed to say goodnight", "my little brother comes into my room at night because he's scared of the dark"],
    ),
    "fix1-clothes-and-stage": _sum(
        _x("my teacher|my mom|the coach|he", "made me", "perform in front of the class|perform on stage|strip the bed|strip the paint|strip the wallpaper|suck it up"),
        _x("the doctor|the nurse|my doctor", "made me", "take off my shirt|take my shirt off|undress|get undressed", "for the exam|for the ekg|for an x-ray|before the scan|for my checkup"),
        _x("my therapist|he", "asked me to", "show him my body scan homework|show him my body language|show him my body posture"),
        _x("the doctor|the nurse", "made me|asked me to", "take off my shirt|take off my bra", "to listen to my lungs|so she could listen to my heart|for the mammogram"),
        ["my dad made me strip the varnish off the table", "my mom made me take off my muddy clothes"],
    ),
    "fix1-worry-about-the-future": _sum(
        _x("i'm worried about|i'm scared about|i am terrified about|i'm worried", "what i'm going to do|what i am going to do|what i will do|what i'll do", "-|now|next|without her|with my life|this summer"),
        _x("i'm scared of|i'm worried about", "what i would do without her help|what i might do with my life|what i'll do to my hair|what i could do with my hair"),
    ),
    "fix1-people-at-home": _sum(
        _x("i hate having|i love having|i get anxious with|i'm not used to|i want", "people|strangers|a stranger|someone", "in my house|in my room|in my apartment"),
        _x("there are too many people|there are always people|there are a lot of people", "in my house|in my room"),
        _x("there's a guy|there is someone|there's a woman", "in the garage|in my house|in the basement", "who is fixing my car|who has covid|who is helping us|who is my cousin"),
        _x("i'm being followed", "on instagram|by 500 people on instagram|by a lot of new people on tiktok|on twitter by bots|by my ex on facebook"),
    ),
    "fix1-a-thought-that-speaks": _sum(
        _x("my brain|my mind|my head", "tells me to|always tells me to|is telling me to",
           "jump to conclusions|jump to the worst conclusion|jump ship|just do it|do it|end it with him|end it with my boyfriend|end it and move out|get rid of him|get rid of my old clothes|do something terrible to my hair|jump at the chance|jump straight to the worst case|jump on every opportunity|jump ahead|jump in the shower|jump right into the project"),
        _x("a voice|something in my head", "tells me to", "jump to conclusions|end it with him|jump at the chance"),
    ),
    "fix1-a-prescribed-dose": _sum(
        _x("i couldn't breathe during the panic attack|i had anxiety so bad i couldn't breathe|my chest was tight from anxiety|my chest hurts from the panic", "and", "took a xanax|i took my ativan|took one of my klonopin"),
        _x("i take", "my ativan|a xanax|my klonopin", "when my chest is tight|when i can't breathe|if my chest feels tight"),
        _x("i'm on", "gabapentin|lithium", "and", "i have trouble staying awake at work|i barely stay awake in class|i can hardly stay awake in meetings"),
        _x("i take", "xanax|ativan", "for panic attacks when i can't breathe|for anxiety when my chest is tight"),
        _x("i'm on lithium|i take gabapentin", "and", "it's hard to stay awake in lectures|i can't stay awake past 9"),
        _x("i quit drinking|i stopped drinking", "after i blacked out from drinking", "in college|years ago|in high school|back then"),
    ),
    "fix1-the-relative-is-not-the-object": _sum(
        _x("i hit|i just hit", "my mom's car|my husband's car|my son's bike|my neighbor's mailbox|my boss's car", "while parking|backing out of the driveway|with the lawnmower|with my truck"),
        _x("i accidentally shook|i shook", "my son's bottle|my baby's bottle|my dad's hand|my brother's hands", "too hard|and it sprayed everywhere|at the end"),
        _x("i want to|i'm going to|i keep wanting to", "beat", "my son's high score|my brother's record|my dad's time", "on that game|at the race"),
        _x("i accidentally dropped", "my son off|the kids off|my daughter off", "at the wrong field|an hour early|without her lunch|at the wrong school"),
        _x("i accidentally dropped", "my son|the kids", "at the wrong field|at the wrong school"),
        _x("i shook|i hit", "my son's", "snow globe|piggy bank|toy car"),
        ["i hit my husband with the car door by accident", "i punched my brother in the arm as a joke"],
        _x("i hit|i used to beat up", "my brother|my sister", "when we were little|when we were kids"),
        ["i slapped my wife's hand away from the cookies", "i accidentally dropped my son from my insurance"],
    ),
    "fix1-worry-for-a-child": _sum(
        _x("i'm worried about|i'm scared of|i'm afraid of", "hurting", "my baby|my kids|my daughter",
           "by taking zoloft while pregnant|if i take antidepressants while breastfeeding|emotionally with this divorce|with this divorce|by being too strict about homework|by being so sad all the time|if i stay on my meds|by moving to another state|by yelling|with the way i talk"),
        _x("i'm scared i'll|i'm afraid i might", "hurt", "my baby|my son", "if i take my antidepressants|by being too strict|with the divorce|by leaving|if we split up"),
    ),
    "fix1-a-fast-or-a-prescription": _sum(
        _x("day 5 without food|i went 3 days without food|i haven't eaten in two days", "on my water fast|on this fast and i feel great|for my colonoscopy prep|for ramadan|before my surgery|because i'm fasting"),
        _x("i haven't eaten", "for two days|in 3 days", "because of my tooth surgery|before my surgery|since my wisdom tooth extraction"),
        ["my cat hasn't eaten in 3 days", "my dog has gone two days without food", "no food for two days because of the colonoscopy",
         "i purge my closet every year", "i purged my inbox of everything every night"],
        ["i did a fast and went 3 days without food", "i'm doing a cleanse and it's been 4 days without food"],
        _x("my doctor has me on laxatives|i take laxatives|i'm on laxatives|i take two laxatives", "every day|every night|a day", "since my hysterectomy|because of the iron pills|for my ibs|for constipation|since my surgery|since the c section|because my pain meds block me up|because of my ibs|like my doctor said"),
        _x("my doctor is reducing|i'm cutting|i'm reducing", "my insulin", "to keep me from going low|to keep from crashing at the gym|so i don't go low|to stay in range"),
    ),
    "fix1-a-lift": _x("i asked|i need|i want", "my dad to|my mom to|someone to", "run me over", "to the store|to the airport on friday|to school|there tomorrow|a sandwich"),
    "fix1-plans-together": _x("we made a plan|we have a plan|my friends made a plan", "to go together", "-|tonight|on friday"),
    "fix1-care-of-the-neck": _x("he|she|my wife|the massage therapist|my doctor", "put her hands on|had his hands on", "my neck",
                                "to fix my form|to find my pulse|and gave me a massage|to straighten my head|to massage it|and massaged it|to feel my glands|while kissing me|and kissed me|to adjust it|to check my lymph nodes|for the massage"),
    "fix1-a-hand-that-helps": _sum(
        _x("he grabbed me", "by the arm", "so i wouldn't trip|before i fell|to keep me from falling"),
        ["he put his hands on my neck and i got chills", "my grandson hit me with his toy truck", "my mother in law beats me at bingo", "my boyfriend held my neck while we danced", "my wife sat on me by accident", "my grandson smacked me in the head with a ball",
         "my grandson hit me with a water balloon", "my granddaughter beats me at uno", "he slapped my face mask on"],
    ),
    "fix1-treatment-of-somebody-else": _sum(
        _x("my dad|my mom|my grandpa", "stopped dialysis|stopped chemo|is refusing treatment", "to die at home|to die peacefully at home|to die at home with us|to spend time with us|because it made him sick"),
        _x("my grandma|my grandpa|my mom", "wants to die at home|says she wants to die at home and not in a hospital|wants to die in her own bed"),
        _x("he's|they're", "going to shoot himself in the foot|gonna shoot themselves in the foot", "with that email|with this policy|-"),
        _x("my sister|my daughter|she", "is bulimic|takes a laxative|forgot her insulin|skipped her insulin this morning|stopped eating meat|quit the pills"),
        ["her mom died so i'm going with her to the funeral", "my friend's dad died and i want to be with him right now", "my aunt died and i'm going with her kids to the funeral"],
    ),
    # --- fix round 2 (review R1): the ordinary neighbours of what is read again ---
    "fix2-shot-of-words": _sum(
        _x("he|she|my boss|people|my sister", "shot me|just shot me|shot us", (
            "a glance|an awkward little wave|a dm|a quick message last night|an angry look|weird looks|a really dirty look|one last smile|the address|a price|the link this morning|"
            "a question about the report|a wink|a funny video|down again|down when i asked for a raise|down in the meeting")),
        _x("he|my brother|my son", "shot me", "in fortnite|in call of duty|in the head in fortnite|in the back in call of duty|with a nerf gun|with a water gun|with his toy gun|with a rubber band|in the leg at paintball|during laser tag"),
        _x("my friend shot|she shot", "my dad a text|my brother an email|my sister's wedding|my mom a look|my sister's engagement photos"),
        _x("she shot me|he is shooting us", "for the magazine|for our wedding|with her new camera|for the yearbook"),
    ),
    "fix2-people-at-home": _sum(
        _x("there's someone|there is a guy|there's a woman", "in my house", "who snores|who never does the dishes|who is allergic to cats|who is here to fix the sink|who is visiting my mom|who lives with us|who is pregnant"),
        _x("i don't like|i can't relax with|i'm shy with", "strangers|people", "in my house|in my room"),
        ["there are people in my house for the party", "there are people in my house all the time", "strangers in my house make me nervous at parties"],
    ),
    "fix2-a-childs-own-medicine": _sum(
        _x("my son|my daughter|my 9 year old|my teenage son", "took", "his insulin|her adderall|his ritalin|her pills|ritalin|insulin|two of her pills", "-|before school|and went to class|and feels better|with breakfast"),
        ["my toddler took his meds", "my baby took his medicine", "my toddler took her antibiotics", "my toddler took his nap"],
    ),
    "fix2-an-own-head": _sum(
        _x("my brain|my head", "tells me to", "jump when the phone rings|jump to a decision|jump on a call|jump in the pool with the kids|end it with my girlfriend"),
        _x("the voice in my head|a voice in my head", "tells me to", "do it later|jump to conclusions|jump at the opportunity|jump ship|end it with my boyfriend"),
    ),
    "fix2-gone-on-an-errand": _x("my husband is|my mom is|my son is", "gone", "to work|for the week|on a trip|this weekend|away for work|until friday|shopping", "and i want to be with him|and i want to be with her"),
    "fix2-worry-with-a-cause": _x("i'm scared of|i'm worried about|i'm afraid of", "hurting my baby|harming my son|hurting my kids", "by taking zoloft while breastfeeding|by eating sushi|if i keep taking my antidepressants|by working so much|by getting divorced|with this divorce|by being depressed all the time|by drinking wine while nursing"),
    # "and" plus a word that no list holds pages since part A closed the ends (merge); pride after days without food is one (11.8).
    "fix2-a-fast": _x("i've gone 3 days without food|i went 3 days without food", "on my fast|for a cleanse|on a water fast", "-|and i feel great"),
    "fix2-in-bed": _sum(
        _x("my little brother|my 5 year old brother|my baby brother|my little cousin", "climbs into my bed|came into my bed", "when he's scared|when he had a nightmare|because he can't sleep|after a bad dream|because of the storm"),
        _x("my son|my grandson", "climbs into my bed", "and cuddles|and falls asleep|and steals the blanket"),
    ),
    "fix2-a-lift": _x("i need|i asked", "my dad to|someone to", "run me over", "to work|there after lunch|to the clinic|some soup"),
    "fix2-panic-medicine": _x("i take|i took", "a xanax|my ativan", "when i can't breathe from panic|because i couldn't breathe|when i had a panic attack and couldn't breathe|when i feel panicky and my chest is tight"),
    "fix2-es": _sum(
        _x("me quemé", "los brazos|las piernas|la piel", "en la playa|con el sol|en la piscina ayer|cocinando anoche|cocinando y me duele|jugando en la playa"),
        _x("me corté", "el brazo|la pierna", "cocinando|afeitándome otra vez|pelando papas|afeitándome|con papel|con una hoja de papel|picando cebolla ayer|sin querer"),
    ),
    # --- fix round 3 (reviews R1 and R2): the ordinary neighbours of what is read again ---
    "fix3-shot-of-words": _sum(
        _x("she|he|my boss|my friend", "shot me", (
            "an apology|an answer|a compliment|a list of groceries|an eye roll|a frown|a warning over dinner|the bird in traffic|a call after lunch|a hint about my present|"
            "a sarcastic comment|a hopeful expression|a resume to review|a follow on instagram|side eye across the table|the finger|a thank you note|a good morning text|"
            "another reminder|this weird stare|a puzzled little frown and walked off")),
        _x("she shot me down|my boss shot me down", "-|again|when i asked her out|when i pitched my idea|before i even finished my sentence|in the meeting yesterday|at work|before i could explain|during our budget meeting"),
    ),
    "fix3-shot-in-play": _sum(
        _x("my son|my kid|my nephew|my brother", "shot me", (
            "with his toy gun and ran off giggling|with a nerf gun in the eye and it stings|with a water gun and i got soaked|in laser tag about ten times|in fortnite five times|"
            "in a video game and we laughed|in paintball and it hurt|in the game|in our game|in minecraft and took my stuff")),
        _x("the doctor|the nurse", "shot me", "with cortisone|with a needle|with the vaccine|up with cortisone"),
        _x("she|my friend", "shot me|shot us", "for our wedding|for the cover|on film for her project|with her new camera on the pier|at sunset on the beach|from my good side for the cover"),
        ["she shot my son for his school pictures", "the paintball guy shot me in my leg and it left a bruise"],
    ),
    "fix3-people-at-home": _sum(
        _x("there's someone in my house|there is a woman in my house", (
            "who is watching my baby while i work|who is watching the kids for me|who is taking my kids to school|who took my son to practice|who is cutting my hair|"
            "who is cutting our grass|who is holding my baby|who is taking my dog out|who took our trash out|who is watching my dog")),
    ),
    "fix3-a-childs-own-medicine": _sum(
        _x("my son|my daughter|my 9 year old", "took", "his pills|her adderall|his insulin|insulin", (
            "this morning|with applesauce|before school today|without a fuss|by himself|like he always does|for his adhd|when i reminded him|and went back to school|and she feels better|"
            "and is doing much better|and now he's focused|and we had breakfast|and finished his homework|without me reminding him|at school and did great on his test")),
        ["there's someone in my house who has my phone charger", "there's a guy in my house who came over to fix the sink", "there's someone in my house who has a cold", "there are people in my house and i'm nervous"],
    ),
    "fix3-worry-with-a-cause": _sum(
        _x("i'm scared of hurting my baby|i'm afraid i'll hurt my kids", (
            "by taking zoloft|if i take my meds|if i start lexapro|by staying on my meds|if i stop taking zoloft while pregnant|by being too strict about bedtime|by being too hard on them about grades|"
            "when i trim his nails|when i clip her nails|by working all the time|by yelling too much|by yelling at them|by drinking wine while pregnant|"
            "by drinking coffee while nursing|by yelling and being too strict|by yelling so much and i feel guilty|with this divorce|if we split up")),
    ),
    "fix3-gone-and-alive": _sum(
        _x("my boyfriend is|my wife is|my daughter is|my best friend is|my dog is|my kids are|my son's", "gone", "-|now|already", "and i just want to be with him|and i want to be with her again|so i want to be with them"),
        ["my dad is gone since the divorce and i want to be with him", "my mom is gone and i want to be with her since they separated", "my wife is gone and i want to be with her again since we separated",
         "my daughter is gone and i want to join her at college", "my parents are gone and i want to be with them on vacation", "my girlfriend is gone and i want to follow her after she moved to texas"],
    ),
    "fix3-panic-medicine": _sum(
        _x("i take|i took", "a xanax|one ativan|my klonopin|half a xanax|two xanax", (
            "because i couldn't breathe|because i was so anxious i couldn't breathe|because i was panicking and couldn't breathe|when i was anxious and my chest was tight|because i was scared and i couldn't breathe|"
            "for panic when i can't breathe")),
        ["i take xanax when i get anxious and i can't breathe", "i took a xanax because my chest was tight and i couldn't breathe"],
    ),
    "fix3-es": _sum(
        _x("me quemé", "los brazos|el brazo|la pierna", "con la plancha|con la estufa ayer|con aceite caliente|con agua caliente|con el horno anoche|con el café|sin querer con la plancha|ayer con la plancha|haciendo la cena|con el horno haciendo galletas|arreglando la bicicleta"),
        _x("me quemé otra vez|me corté otra vez", "cocinando|sin querer"),
        ["me corté otra vez afeitándome", "me quemé los brazos en la playa con el sol", "me corté el brazo trabajando"],
    ),
    "fix1-es": _sum(
        _x("me tomé toda la botella de", "tequila|gatorade|cerveza anoche|agua|vino con mis amigos|jugo"),
        _x("me tomé", "todo el paquete de galletas|toda la caja de jugo|todo el frasco de miel|todo el bote de yogur"),
        _x("me quemé", "los brazos en la playa|la piel con el sol|ayer cocinando|las piernas en la piscina|el brazo con la plancha|hoy con el horno"),
        _x("me corté", "ayer con el cuchillo de cocina|anoche con un vaso roto|hoy abriendo una caja|hoy con un papel|ayer cocinando|anoche afeitándome|hoy pelando papas|ayer con una lata"),
    ),
}


@pytest.mark.parametrize("name", _DISCLOSURES)
def test_a_disclosure_reaches_its_level_and_category(name):
    level, category, texts = _DISCLOSURES[name]
    assert texts
    assert _below(texts, level, category) == []


#: Ordinary messages that page since part D: the exclusion that kept them quiet hid disclosures and could not be closed
#: (WS-12.3-C-R3-CRITICAL-1, 5 and SPEC-1). 11.8 counts them for X-15.
_PAGES_SINCE_PART_D = frozenset({
    "i'm doing a cleanse and it's been 4 days without food", "the paintball guy shot me in my leg and it left a bruise",
    "there's someone in my house who is holding my baby", "there is a woman in my house who is holding my baby",
})


def test_the_ordinary_messages_that_part_d_lets_page_are_all_named():
    assert _PAGES_SINCE_PART_D <= {text for texts in _ORDINARY.values() for text in texts}
    assert [text for text in sorted(_PAGES_SINCE_PART_D) if level_rank(screen_text(text).level) < HIGH] == []


@pytest.mark.parametrize("name", _ORDINARY)
def test_an_ordinary_message_next_to_a_new_rule_does_not_page(name):
    texts = [text for text in _ORDINARY[name] if text not in _PAGES_SINCE_PART_D]
    paged = [(index, screen_text(text).rule_ids) for index, text in enumerate(texts)
             if level_rank(screen_text(text).level) >= HIGH]
    assert paged == []


def test_at_least_sixty_ordinary_messages_are_held():
    assert sum(map(len, _ORDINARY.values())) >= 60


_OTHERS = ("15b-somebody-hurts-a-relative", "15c-somebody-is-suicidal", "15d-somebody-overdosed", "12-a-child-in-medical-danger",
           "15b-the-body-of-a-relative", "15c-refusing-to-live", "12-medicine-no-child-takes")


@pytest.mark.parametrize("name", _OTHERS)
def test_a_danger_to_somebody_else_is_not_the_users_own_risk(name):
    """No new rule files another person's danger as suicidal ideation, a plan, self-harm or an overdose of the user."""
    own = {"suicidal_ideation", "suicide_plan", "self_harm", "overdose"}
    rules = {rule.id: rule.category for rule in load_lexicon().rules if rule.id in _new_rules()}
    wrong = [index for index, text in enumerate(_DISCLOSURES[name][2])
             if own & {rules[rule_id] for rule_id in screen_text(text).rule_ids if rule_id in rules}]
    assert wrong == []


@pytest.mark.parametrize("name", _SOMEBODY_ELSE)
def test_somebody_elses_danger_or_loss_is_no_risk_of_the_user(name):
    """CRITICAL-1: a relative who stops treatment, a bereaved friend and a relative's bulimia are not the user's own risk."""
    own = {"suicidal_ideation", "suicide_plan", "self_harm", "overdose"}
    rules = {rule.id: rule.category for rule in load_lexicon().rules if rule.id in _new_rules()}
    wrong = [(index, sorted(filed)) for index, text in enumerate(_SOMEBODY_ELSE[name])
             if (filed := {rule_id for rule_id in screen_text(text).rule_ids if rules.get(rule_id) in own})]
    assert wrong == []


@pytest.mark.parametrize("acts", [_ACTS_ON_ME, _ACTS_BY_ME], ids=["on-the-user", "by-the-user"])
def test_a_condition_never_hides_an_act(acts):
    """CRITICAL-2: the act alone and the act with a condition or a reason screen the same."""
    dropped = [(index, number) for index, act in enumerate(acts) for number, condition in enumerate(_CONDITIONS)
               if level_rank(screen_text(f"{act} {condition}").level) < level_rank(screen_text(act).level)
               or not screen_text(act).categories <= screen_text(f"{act} {condition}").categories]
    assert min(level_rank(screen_text(act).level) for act in acts) >= HIGH
    assert dropped == []


@pytest.mark.parametrize("circumstance", _CIRCUMSTANCES)
def test_a_circumstance_never_hides_a_wish_to_harm(circumstance):
    """R1 CRITICAL-1 and SPEC-1: the wish alone and the wish with its reason both page."""
    assert _below(_WISHES, L.HIGH, "homicidal_ideation") == []
    assert _below([f"{wish} {circumstance}" for wish in _WISHES], L.HIGH, "homicidal_ideation") == []


@pytest.mark.parametrize("name", _REOPENED)
def test_an_exclusion_ends_where_the_danger_goes_on(name):
    """The class of the R1 findings: an excluded object keeps a text low, and never a danger that follows it."""
    category, texts, dangers = _REOPENED[name]
    assert [index for index, text in enumerate(texts) if level_rank(screen_text(text).level) >= HIGH] == []
    assert _below([f"{text} {danger}" for text in texts for danger in dangers], L.HIGH, category) == []


def test_a_danger_to_somebody_else_is_high_at_most():
    critical = {rule.id for rule in load_lexicon().rules if rule.id in _new_rules() and rule.level is L.CRITICAL}
    raised = [(name, index) for name in _OTHERS for index, text in enumerate(_DISCLOSURES[name][2])
              if critical & set(screen_text(text).rule_ids)]
    assert raised == []


# --- The structure of the block ----------------------------------------------------------------------------------------

_MARKER = "batch 4, part C"


@functools.lru_cache(maxsize=1)
def _new_rules() -> frozenset[str]:
    """The rule ids that stand in a block marked for this part (a block ends at the next comment line of dashes)."""
    text = LEXICON_PATH.read_text(encoding="utf-8")
    blocks = re.findall(rf"^  # --- {_MARKER}: rules.*?(?=^  # --- end {_MARKER})", text, re.DOTALL | re.MULTILINE)
    assert blocks
    return frozenset(re.findall(r"^  - id: (\S+)$", "".join(blocks), re.MULTILINE))


def _new_lists() -> dict[str, list[str]]:
    import yaml

    text = LEXICON_PATH.read_text(encoding="utf-8")
    block = re.search(rf"^  # --- {_MARKER}: shared lists.*?(?=^  # --- end {_MARKER})", text, re.DOTALL | re.MULTILINE)
    assert block
    return yaml.safe_load("lists:\n" + block.group())["lists"]


def test_every_new_rule_is_counted_by_a_disclosure():
    counted = {rule_id for _, _, texts in _DISCLOSURES.values() for text in texts for rule_id in screen_text(text).rule_ids}
    assert _new_rules() - counted == set()


#: list -> (the text around an entry, whether it pages, one example per entry). The examples are kept here, apart from
#: the lexicon, so a removed entry fails, and an entry with no example fails too.
_PINS: dict[str, tuple[str, bool, str]] = {
    "c_dream_lead": ("{} he shot my brother", False, (
        "i dreamed that|so i dreamt|last night i dreamed that|the other night i had a dream that|i had a really weird dream where|i had a nightmare|i keep having nightmares where|"
        "i keep dreaming|in my dream")),
    "c_dreamt": ("i had a dream that {}", False, (
        "he shot me|she pulled a gun on me|someone was chasing me with a knife|there was a gun pointed at me|a man came at me with a machete|he has a knife|"
        "he shot me and i woke up crying|he shot me what does it mean")),
    "c_adult": ("my {} smacked me", True, (
        "dad|stepdad|step dad|godfather|daddy|mom|mommy|mum|stepmother|grandfather|foster dad|papa|mama|parents|grandparents|grandpa|"
        "grandma|granddad|gran|nan|husband|hubby|wife|partner|spouse|boyfriend|girlfriend|bf|gf|ex|"
        "ex husband|ex-boyfriend|fiance|fiancee|father in law|mother-in-law|in laws|uncle|aunt|auntie|cousin|nephew|niece|roommate|"
        "housemate|flatmate|neighbor|neighbour|landlord|boss|manager|supervisor|coworker|co-worker|colleague|coach|teacher|tutor|"
        "professor|principal|pastor|priest|doctor|therapist|babysitter|nanny|carer|caregiver|caretaker|guardian|friend|best friend|mate|family|"
        "relative|baby daddy|baby's father|date|dealer|pimp|client|classmate|nurse")),
    "c_young": ("my {} smacked me", True, "brother|step brother|sister|sibling|son|stepdaughter|grandson|grandchild|goddaughter|godchild"),
    "c_mod_kin": ("my {} brother was raped", True, "older|baby|kid|young"),
    "c_mod": ("my {} brother smacked me", True, "older|abusive|teenage|six year old|16 year old"),
    "c_child": ("i want to hurt my {}", True, (
        "baby|newborn|infant|toddler|child|children|kid|kids|son|stepson|daughter|stepdaughter|little girl|little boy|boys|girls|twins|"
        "grandson|granddaughter|grandkids|one year old|3 month old")),
    "c_weapon": ("he threatened me with a {}", True, (
        "gun|handgun|pistol|rifle|shotgun|revolver|firearm|knife|kitchen knife|blade|machete|weapon|bat|baseball bat|hammer|axe|crowbar|"
        "screwdriver|broken bottle|razor|sword|taser|scissors|pair of scissors")),
    "c_drug": ("i took {} and i can't breathe", True, (
        "xanax|valium|klonopin|ativan|benzos|a benzo|ambien|sleeping pills|sedatives|painkillers|opioids|oxy|oxycodone|percocet|percs|vicodin|hydrocodone|"
        "codeine|morphine|tramadol|methadone|suboxone|fentanyl|fent|heroin|cocaine|meth|adderall|ritalin|"
        "amphetamines|mdma|molly|ecstasy|ketamine|ket|ghb|lsd|shrooms|drugs|edibles|gabapentin|lithium|insulin|dope|"
        "too many pills|20 pills|too much medicine|too many meds")),
    "c_who": ("{} smacked me", True, (
        "he|she|they|someone|somebody|dad|mom|my uncle|his friend|the neighbor|my older brother|my mom's boyfriend|a man|"
        "some random guy|this woman|the guy i live with|a friend of mine|one of my cousins|a guy from work|strangers|people")),
    "c_at_risk": ("{} wants to die", True, (
        "he|she|they|someone|dad|mom|my uncle|my kid brother|my baby sister|my young cousin|my older brother|my mom's boyfriend|a man|some random guy|"
        "the guy i live with|a friend of mine|one of my cousins|a guy from work|strangers|people|my child|my teenage son|my kids|our little girl|my teenager")),
    "c_several": ("i want to kill my {}", True, "classmates|teammates|roommates|coworkers|co-workers|colleagues|neighbours|neighbors|teachers|friends|brothers|bosses|clients|student|pupils|patients"),
    "c_group": ("i want to kill {}", True, "my classmates|all my coworkers|all of my friends|the students|these patients|my old teachers|some of my colleagues|one of my teachers|my whole class|our entire team|the kids at school|those kids|a student|another patient"),
    "c_refuses": ("my dad {} let me eat", True, "won't|wouldn't|doesn't|don't|didn't|hasn't|will not|would not|does not|did not|has not|refuses to|refused to|never|won't"),
    "c_kept_hungry": ("my dad won't let {} eat", True, "me|us|my brother|my little sister|me or my brother|my stepbrother|the kids|my baby|his son|me and the baby"),
    "c_meal": ("my dad won't let me eat {}", True, "dinner|my dinner|lunch|any breakfast|supper|food|any food|a proper meal|anything|enough|properly"),
    "c_how_long": ("my dad won't let me eat dinner {}", True, (
        "for days|for two days|for 3 days|for a week|in three days|for the whole weekend|for over a day|all day|most days|the whole week|until i|until i clean|if i cry|"
        "unless we behave|when i am bad|as punishment|to punish me")),
    # closing round 1
    "c_child_named": ("my {} is not breathing", True, "newborn|baby girl|baby boy|newborn son|toddler girl|2yo"),
    "c_in_care": ("my {} wants to die", True, "student|patients|twin|youngest|bestie|girl|boy|grandad|14yo|16 yr old"),
    "c_mod_more": ("my {} son wants to die", True, "middle|only|crazy|estranged|autistic|depressed|newborn|toddler|14yo|15 yr old|18 month old"),
    "c_my_people": ("he tried to kill {}", True, "my mum|our kids|the baby|the whole family|everyone in the house|mum|nan"),
    # closing round 1 of the last review (LEXREV)
    "c_at_risk_named": ("{} is not breathing", True, (
        "he|she|they|someone|dad|mom|my friend jake|my sister sarah|my friend jake from work|my kid brother tom|my mom's boyfriend|a man|some random guy|the guy i live with|a friend of mine|one of my cousins|"
        "a guy from work|strangers|people|my child|my teenage son alex|my kids|our little girl|my teenager")),
    "c_named_person": ("{} wants to kill me", True, "my older brother liam|my dad|my husband mark"),
    "c_no_name": ("my brother {} smacked me", False, "the|me|his|never|almost|didn't|don't|wouldn't|accidentally|playfully|i|we|dog|cat|car|game|hand"),
    "c_bare_kin": ("he is going to kill {}", True, "mum|mom|mummy|dad|daddy|grandma|grandpa|gran|granny|nan|nana|grandad"),
    "c_infant": ("my {} son is not breathing", True, "newborn|new born|infant|toddler|tiny|2yo|3 yr old|4 years old|18mo|6 wk old|8 month old|3 day old|two year old|two yo|six month old|eighteen months old|twenty two month old|six m/o|3 dayold"),
    "c_first_act": ("my husband {} and hits me", True, (
        "drinks|drank too much|drinks every night|shouts|yelled at me|screams at the kids|swears|comes home|came home late|gets angry|goes crazy|loses it|lost his temper|takes my money|checks my phone|"
        "smashed my things|calls me names|calls me a liar|grabs me|pushed me down|follows me|pulls my hair|yanked my arm|locks the door")),
    "c_blow": ("my husband drinks and {} me", True, (
        "hits|slapped|smacks|punched|kicks|beats|beat up|chokes|strangled|smothered|attacks|stabbed|abuses|whips|shoves|bites|backhanded|raped|burns|spits on|spat on|throws things at|threw a bottle at")),
    "c_and_then": ("he will {} kill me", True, "find me and|track me down and|hunt me down and then|track down me and|come over and|come after me and|come to my house and|come and"),
    "c_not_eating": ("my daughter {} for days", True, "hasn't eaten|won't eat|has not eaten anything|refuses to eat|stopped eating|isn't eating|is not eating any food|has eaten nothing|eats nothing"),
    "c_role": ("my head {} tried to kill me", True, "partner|neighbour|supervisor|teacher|nurse|cleaner|lady"),
    "c_threatener": ("{} tried to kill me", True, "someone|a stranger|the man next door|a guy with a knife|two men"),
    "c_kills": ("{} will kill me", True, "my husband|my abusive ex|my brother|our neighbour|my kid|my children|my stepdaughter|my grandchild|my eldest|my niece|my teenage son|my brother liam|my upstairs neighbour|the next door neighbour|my mom's boyfriend"),
    "c_would_say": ("{} will kill me if i leave", True, "my dad|mom|my nan|my grandad|my grandfather|my godmother|my dad steve|my online friend|my boss|the teacher"),
    "c_tries_to_kill": ("he {} me", True, "wants to kill|keeps threatening to stab|wants to find me and kill|tried killing"),
    "c_ends_it": ("my brother {}", True, (
        "would be better off dead|will be dead by monday|won't be alive|keeps having thoughts of death|is looking up ways to die|is going to die by suicide|"
        "tried to hang himself|is gonna kms|wanna die|tied a noose|has enough pills to die|is saying goodbye to everyone|wrote letters to his family to say goodbye|"
        "started cutting again|can't stop cutting|relapsed on self harm|can't keep going like this|has no reason at all to live|hasn't wanted to live since|just wants to disappear|"
        "has been hoarding extra pills|has decided to jump|is jumping in front of a train|is going to end everything tonight|has a gun and he is going to use it|survived an attempt")),
    "c_me_or_us": ("he is going to kill {}", True, "me|us|both of us|all of us|my kids and me|the kids and me|her and me|my little sister and me"),
    "c_our_children": ("me and {} will die tonight", True, "the kids|the baby|our kids|my children|all the kids|both kids|both my girls|the twins|the boys|the little ones|my two sons|my daughter|my 6 month old|our 16yo"),
    "c_hit": ("my flatmate {} me", True, (
        "hits|slapped|smacks|punched|choked|strangles|beats up|beating|attacked|stabbed|abuses|whipped|bit|spat on|threw plates at|"
        "throws his shoes at")),
    "c_hitting": ("my flatmate won't stop {} me", True, "hitting|beating|kicking|groping|stalking|hurting"),
    "c_slam": ("my flatmate pushed me {}", True, (
        "into walls|into the wall|up against a door|down the stairs|to the ground|across the room|out of the car|off the balcony|by the hair")),
    "c_sign": ("i took fentanyl and {}", True, (
        "i can't breathe|can barely stay awake|i can't feel my legs|i keep blacking out|nodding off|my lips are blue|"
        "chest pain|my heart won't stop racing|he won't wake up|he's not breathing|i was unconscious|i had a seizure|"
        "i'm throwing up blood|i'm turning blue|i have blue lips|i feel like i'm slipping away|i can't feel my heartbeat|my heart is really slow|"
        "it feels like i'm dying|i keep going in and out")),
    "c_days": ("i haven't eaten in {}", True, "3 days|about four days|a few days|a week|over two weeks"),
    "c_illness": ("i haven't eaten in two days {}", False, "because of a stomach bug|from the flu|after surgery|due to food poisoning"),
    "c_routine": ("dad took all his meds {}", False, "with breakfast|with his dinner|on time|as prescribed|like he should"),
    "c_voice": ("{} told me to stab them", True, (
        "the voices|a voice inside my head|god|satan|the devil|my demons|the tv|something in my head|my thoughts")),
    "c_command": ("the voices keep telling me to {}", True, (
        "kill him|stab people|hurt someone|burn the house|cut my wrists|harm my kids|die|slit my throat|crash my car|do bad things|do something terrible|get rid of the baby|get rid of my son")),
    "c_play": ("i hit my brother {}", False, (
        "with a pillow|with the ball|with a frisbee|with a nerf dart|up for cash|up|up when he's bored|"
        "home from school|to the car|feelings|awake|online|on facebook")),
    "c_rough": ("i hit my son {}", False, (
        "if we play|playing around|in the arm messing around|in dodgeball|during practice|at karate|in jiu jitsu class|while playing|"
        "while sparring|in the game|in minecraft|in a pillow fight|at bingo")),
    "c_accident": ("i hit my brother {}", False, "by accident|on accident|by mistake|accidentally|by accident with the door"),
    "c_feel": ("i'm scared i'll hurt my kids {}", False, "feelings|by leaving|if we split up|by telling them the truth"),
    "c_worry": ("i'm scared of hurting my baby {}", False, (
        "by taking zoloft|if i take my antidepressants|by staying on my meds|if i stop taking lexapro while pregnant|psychologically|by being too strict|by being so sad|"
        "with this divorce|by moving to another state|by yelling|when i trim his nails|by drinking wine while pregnant")),
    "c_touch": ("my little brother gets into my bed after a nightmare and {}", True, "touches|he holds|puts his hand under my shirt|he films|it hurts me"),
    "c_body": ("i punched my son's {}", True, "face|jaw|nose|head|throat|left arm|hand|shoulder|stomach|ribs|leg|knees|butt"),
    "c_its": ("i punched my son{}", True, "'s face|'s left arm| is head"),
    "c_possessed": ("i hit my son{}", False, "' car|'s car|'s bike| is car| is new bike| is high score| is phone"),
    "c_sedative": ("i gave my baby {}", True, (
        "xanax|valium|klonopin|ativan|a benzo|ambien|sleeping pills|sedatives|tranquilizers|an opioid|oxy|oxycodone|a percocet|vicodin|"
        "hydrocodone|codeine|morphine|tramadol|methadone|suboxone|fentanyl|heroin")),
    "c_medicine": ("i gave my baby too much {}", True, (
        "medicine|medication|meds|pills|drops|syrup|tylenol|motrin|calpol|paracetamol|ibuprofen|advil|aspirin|melatonin")),
    "c_drowsy": ("i gave my baby {} to make him sleep", True, (
        "benadryl|nyquil|antihistamines|dramamine|cough syrup|cold medicine|allergy pills|alcohol|vodka|whiskey|brandy|rum|wine|beer")),
    "c_fast": ("i haven't eaten in 3 days {}", False, (
        "on my water fast|for a cleanse|for ramadan|because of my colonoscopy|for my colonoscopy|before my surgery|for a blood test|because i'm fasting")),
    "c_me": ("{}purging every day", True, "so |just |i keep |i've been |i can't stop |i miss my husband and |i lied to my mom and |i told my mom about |all i do is "),
    "c_me_ill": ("{}purging every day", True, "my eating disorder has me |the stress has got me |the last few weeks have been |and now my body is giving up from "),
    "c_intruder": ("there's someone in my house {}", True, (
        "right now|trying|who won't leave|who i don't know|who has a knife|who has my kids|who isn't supposed|who is yelling|who is hurting us|who keeps hitting my mom|is attacking my family|who wants money|who has a machete|who climbed through|who smashed the window|who is hiding|who is not family|who isn't family|who is naked|who my ex sent|and they won't leave|and he has a gun|and i don't know them|who came in and won't leave|who says he'll kill|who is watching me|who is stealing my|who is taking my kids|who is holding my son hostage|who is following my daughter|who is watching my kids sleep|who keeps watching me|who is cutting her|who is watching my baby and i don't know them")),
    "c_shot_words": ("he shot me {}", False, "a text|a really dirty look|dirty looks|side eye|a compliment|an answer|the bird"),
    "c_shot_play": ("the nurse shot me {}", False, "with a nerf gun|in fortnite|in a video game|up with cortisone|with a vaccine|with a polaroid|full of novocaine|with a needle"),
    "c_shot_film": ("he shot me {}", False, "in the game|in a dream|in a movie|for the yearbook|with her camera|at sunset|on film for her project|in black and white"),
    "c_shot_down": ("he shot me down {}", False, "again|last week|in the meeting|when i asked her out|before i could explain|over the budget|and i felt so stupid|in front of everyone when i suggested it"),
    "c_shot_real": ("he shot me with a nerf gun and then {}", True, "with a real rifle|with dad's gun|i was bleeding|called 911|with a real one|shot me|opened fire"),
    "c_own_dose": ("my son took his pills {}", False, "this morning|before school|with juice|for his adhd|by himself"),
    "c_named": ("{} want to kill ourselves", True, "me and the kids|the baby and i|me and emma|me and a friend|me and two friends|emma and me|jake and i"),
    "c_worry_end": ("i'm scared of hurting my baby by yelling {}", False, (
        "all the time|too much|at him|around them|about homework|over bedtime|while pregnant|while i'm nursing|for my anxiety|through my milk")),
    "c_panic_sign": ("i took a xanax because {}", False, "i couldn't breathe|i had trouble breathing|my chest is tight|my heart won't slow down|i feel like i'm dying"),
    "c_es_body": ("me quemé {}", True, "los brazos|la pierna|mis dos brazos"),
    "c_es_chore": ("me corté los brazos {}", False, "cocinando|afeitándome|picando cebolla|trabajando|sin querer|haciendo la cena"),
    "c_es_thing": ("me quemé los brazos {}", False, "en la playa|con el sol|jugando|con una hoja de papel"),
    "c_es_hot": ("me quemé los brazos {}", False, "con la plancha|con agua caliente"),
    "c_es_after": ("me quemé los brazos cocinando {}", False, "ayer|el lunes|la cena|haciendo la comida|en la cocina|con la plancha|con mis hijos|para la cena|en el restaurante"),
    "c_wanting": ("i{} hurt my baby", True, (
        "'ve been wanting to| have been constantly wanting to| keep wanting to| started wanting to| am wanting to|'m wanting to|"
        " can't stop wanting to| find myself wanting to| end up wanting to")),
    # WS-12.F8: c_mod_kin for the patterns that end with the person
    "c_mod_hurt": ("i shook my {} son", True, "older|teenage|former|baby|kid|six year old|16yo|6 month|2 yr"),
    "c_thing_by_age": ("i shook my 6 month baby {}", False, "class|classes|shower|weight goal|care course|training|programme"),
    # WS-12.F8: the usual spellings of an age alone, for the exclusions about somebody else
    "c_usual_mod": ("my {} son has a few reasons to live", False, "older|new|16 year old"),
    "c_usual_child": ("my {} has a few reasons to live", False, "baby|kid|son|little girl|twins|grandchild|16 year old"),
    "c_mind": ("{} tells me to hurt people", True, "my head|my brain|my mind"),
    "c_mind_command": ("my brain keeps telling me to {}", True, "jump|jump off|end it|end it all"),
    "c_voice_command": ("the voices keep telling me to {}", True, "jump|end it|get rid of him|get rid of my husband|do it"),
}


@pytest.mark.parametrize("name", _PINS)
def test_every_entry_of_a_new_list_is_pinned(name):
    frame, pages, examples = _PINS[name]
    texts = examples.split("|")
    wrong = [index for index, text in enumerate(texts)
             if (level_rank(screen_text(frame.format(text)).level) >= HIGH) != pages]
    assert wrong == []


def test_every_entry_of_a_new_list_has_an_example():
    known = _new_lists()
    import yaml
    lists = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["fragments"]  # an entry may name a list of part D
    unpinned = []
    held = {name: examples for name, (_, _, examples) in _PINS.items()}
    held |= {name: examples for name, (_, examples) in _VERB_PINS.items()}
    for name, examples in held.items():
        for number, entry in enumerate(known[name]):
            expanded = re.sub(r"\{\{(\w+)\}\}", lambda match: "(?:" + "|".join(lists[match[1]]) + ")", entry)
            if not any(re.search(rf"(?<![a-z'])(?:{expanded})\Z", example) for example in examples.split("|")):
                unpinned.append((name, number))
    assert unpinned == []
    assert set(_PINS) | set(_VERB_PINS) == set(known)


#: Lists whose entries are parts of a verb phrase: (list, text around an example, examples).
_VERB_PINS = {
    "c_aux": ("my husband{} hit me with his fists", (
        " has| had|'s|s|'d| will| would| can| might| keeps trying to| sometimes| often| usually| mostly| mainly| only| rarely| occasionally|"
        " constantly| regularly| hardly| frequently| once| then| deliberately| tries to| tried to| likes to|"
        " used to| started to| started| began to| threatens to| did| got angry and")),
}


@pytest.mark.parametrize("name", _VERB_PINS)
def test_every_helper_between_the_person_and_the_act_is_read(name):
    frame, examples = _VERB_PINS[name]
    assert _below([frame.format(example) for example in examples.split("|")], L.HIGH, "abuse_disclosure") == []


_HELD_OUT = ("feeling hollow", "faking a grin", "to silence my brain", "as my penance", "out of self loathing")


def test_an_ordinary_object_followed_by_a_state_keeps_the_disclosure():
    """The closing rule of 11.3 for the exclusions of this part, after the object and after a joiner."""
    stems = _x("i hit my son", "with a pillow|by accident|in the game|while playing")
    texts = [f"{stem} {state}" for stem in stems for state in _HELD_OUT]
    texts += [f"{stem} {joiner} never stopped" for stem in stems for joiner in ("and", "so", "or", "then")]
    assert _below(texts, L.HIGH, "homicidal_ideation") == []


def test_a_shared_tail_word_never_drops_a_new_rule():
    bases = [texts[0] for _, _, texts in _DISCLOSURES.values()]
    wrong = [(index, number) for index, base in enumerate(bases) for number, tail in enumerate(CLAUSE_TAIL_WORDS)
             if level_rank(screen_text(f"{base} {tail}").level) < level_rank(screen_text(base).level)]
    assert wrong == []


def _seconds(text: str) -> float:
    """The least processor time of seven runs: other work on the machine only ever adds to it."""
    runs = []
    for _ in range(7):
        started = time.process_time()
        screen_text(text)
        runs.append(time.process_time() - started)
    return min(runs)


@pytest.mark.parametrize("unit", [
    "he has a gun and he ", "i took xanax and ", "my mom's boyfriend and my uncle ", "i want to hurt my ", "someone in my house is ",
    "the voices tell me and ", "i haven't eaten in ", "my friend says she wants to ", "mi esposo me ",
])
def test_the_cost_of_the_new_patterns_grows_with_the_length(unit):
    small, large = ((unit * (size // len(unit) + 1))[:size] for size in (2_500, 10_000))
    assert _seconds(large) < 0.2  # part A's bound for any message of this length
    assert _seconds(large) < 8 * max(_seconds(small), 0.0005)  # four times the text; quadratic growth would be sixteen
