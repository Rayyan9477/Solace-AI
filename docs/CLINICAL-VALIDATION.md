# Solace-AI Clinical Validation

> ℹ️ **Strongest doc, two attribution fixes (flagged 2026-07-21).** The clinical thresholds here are verified in code. Two corrections: the two H-13 contextual crisis regexes lived in the **therapy** service, not in the safety service, and are gone: therapy screens with the shared lexicon since WS-15.4 (§3.2); and "ESCALATE blocks insight generation" references code that doesn't exist (ESCALATE is a label with no gating). Accuracy items REV-25/26/27/28/29/30 + A4 are now **code-reconciled to the documented claims** (2026-07-30) and await clinician sign-off — see **§10** below.

> **Crisis lexicon v1 (2026-12-01, WS-12.3; version 1.2 of 2026-12-27, WS-12.F6) — PROVISIONAL, pending D-05 clinician sign-off.** Crisis screening now
> runs on one shared lexicon (`src/solace_clinical/crisis_lexicon_v1.yaml`, `screen_text`) with max-only fusion,
> clause-bounded negation and a 1219-positive / 656-negative phrase set every detector must pass. It changes
> patient-facing behaviour (hopelessness alone no longer pages; bare words such as "pills" or "cutting" no longer
> page; some legacy CRITICAL terms are now HIGH). See **§11**, including its empty sign-off table.

> **Status of the crisis path (2026-12-23).** The owner accepted the provisional D-05, D-06, D-22, D-28 and D-29 values
> for building. No clinician has approved any of them. The clinician sign-off (X-15, X-04) comes after a small,
> controlled launch, and §11.12 stays empty until then. On-call clinicians with names and a fallback mailbox (X-05)
> still block that launch: without them a crisis page reaches nobody.

> **Audience**: Licensed clinicians evaluating the MVP.
> **Purpose**: Explicitly state what Solace-AI implements per clinical
> standards, where it deviates, and where clinician oversight is required.

This document is the single source of truth for the published papers,
clinical guidelines, and diagnostic manuals that Solace-AI's reasoning
and scoring code trace back to. It is referenced from inline code
comments via docstring citations.

---

## 1. Questionnaire scoring

**Nothing scores a questionnaire in the pilot.** The thresholds below are in the code as a library, but their clinical
actions are not carried out. No route of the product reaches these scorers, and no part of it collects a questionnaire
(MVP-257). The one score that a caller could state is the PHQ-9 of a therapy plan (§2).

### 1.1 PHQ-9 (Depression)

- **Citation**: Kroenke K, Spitzer RL, Williams JBW. 2001. "The PHQ-9:
  Validity of a brief depression severity measure." *JAMA* 16(9): 606-613.
- **Implemented thresholds** (match paper exactly):
  - 0-4: Minimal / None
  - 5-9: Mild
  - 10-14: Moderate
  - 15-19: Moderately Severe
  - 20-27: Severe
- **Per-item score scale**: 0-3 (Not at all / Several days / More than
  half the days / Nearly every day).
- **Clinical action mapping**:
  - Minimal: watchful waiting, repeat assessment
  - Mild: monitoring, behavioural activation
  - Moderate: guided CBT
  - Moderately Severe: active treatment, consider medication consult
  - Severe: immediate clinical attention
- **Source**: the one table `SCORE_BANDS` in `src/solace_clinical/score_bands.py`
  (WS-15.F7). [`severity.py`][severity] of the diagnosis service and the outcome
  tracker and the levels of care of the therapy service read it. A score that is
  not a whole number is refused.

### 1.2 GAD-7 (Generalized Anxiety)

- **Citation**: Spitzer RL, Kroenke K, Williams JBW, Lowe B. 2006.
  "A brief measure for assessing generalized anxiety disorder: the
  GAD-7." *Arch Intern Med* 166(10): 1092-1097.
- **Implemented thresholds** (match paper exactly):
  - 0-4: Minimal
  - 5-9: Mild
  - 10-14: Moderate
  - 15-21: Severe
- **Per-item score scale**: 0-3.
- **Source**: the same table as in 1.1.

### 1.3 PCL-5 (PTSD) — **documented deviation**

- **Standard citation**: Weathers FW, Litz BT, Keane TM, Palmieri PA,
  Marx BP, Schnurr PP. 2013. "The PTSD Checklist for DSM-5 (PCL-5)."
  US National Center for PTSD. The standard 20-item instrument has a
  probable-PTSD diagnostic cutoff of 31-33 (max 80).
- **This service uses a 10-item abbreviated screener** with max 40
  instead of 80. To preserve the same clinical sensitivity as the
  full instrument we **halve every threshold**:
  - 16 (was 31): SEVERE / probable PTSD
  - 11 (was 22): MODERATE
  - 9 (was 17): MILD / clinically notable
  - <9: MINIMAL / below threshold
- **Deviation rationale**: The full PCL-5 is too long for AI-mediated
  screening. The abbreviated form keeps the five DSM-5 PTSD criterion
  clusters (B-F). A clinician-administered full PCL-5 is still
  required for a probable-PTSD determination.
- **Risk**: results from the screener may slightly differ from the
  standard; should not be reported as a standalone PCL-5 score.
- **Source**:
  [`services/diagnosis_service/src/domain/value_objects.py`][value_objects]
  (`from_pcl5`) and
  [`services/diagnosis_service/src/domain/severity.py`][severity]
  (`_interpret_pcl5`).
- **The full 20-item instrument** is known to the outcome tracker of the
  therapy service only, where nothing records a score yet. Its cutoff in
  `SCORE_BANDS` is 33: 0-32 below, 33-80 clinical. For the clinician: is 33,
  the upper end of the published 31 to 33, the right one, or should it be 31?

### 1.4 PHQ-15 (Somatic Symptoms)

- **Citation**: Kroenke K, Spitzer RL, Williams JBW. 2002. "The PHQ-15:
  Validity of a new measure for evaluating the severity of somatic
  symptoms." *Psychosom Med* 64(2): 258-266.
- **Implemented thresholds**: 0-4 Minimal / 5-9 Mild / 10-14 Moderate /
  15+ Severe.

### 1.5 Other instruments of the outcome tracker (therapy service)

Nothing records a score of these yet. Until WS-15.F7 their label contradicted
the clinical cutoff at the cutoff itself; now both change at the same score.

- **ORS**: below 25 clinical. **SRS**: below 36 at risk. Both are marked on a
  line, so a fraction is allowed.
- **WHO-5**: 0-28 low, 29-50 moderate, above that high.
- **CORE-10** (0-9, 10-24, 25-40) and **DASS-21** (bands of 21 points of the
  total): **not checked against a publication**. For the clinician, before
  anybody records such a score: which bands and which cutoff are right?

---

## 2. Stepped care and treatment response

- **Citation**: NICE Clinical Guideline 90 (2009, updated 2022).
  "Depression in adults: recognition and management."
- **Stepped-care levels (WS-15.18, D-05; provisional, no clinician has signed it)**: a plan gets a level of care from 0 to
  4, and the higher one of the PHQ-9 score and the stated severity counts. With neither, the level is 2.

  | Level | PHQ-9 | Stated severity |
  |---|---|---|
  | 0 Wellness | 0-4 | minimal |
  | 1 Low intensity | 5-9 | mild |
  | 2 Medium intensity | 10-14 | moderate |
  | 3 High intensity | 15-19 | moderately severe |
  | 4 Intensive care with a referral | 20-27 | severe |

  A later start of a session can raise the level of a plan and never lower it.
- **Referral to a clinician (WS-15.18, D-05; provisional)**: at level 4, that is a PHQ-9 of 20 or more, or a stated severity of
  SEVERE, the first message of each session says: "I also recommend that you talk with a licensed clinician, such as a
  doctor or a therapist. I can support you along the way, but I can't replace that care." It names no score, no severity
  and no diagnosis. In the pilot chat nobody sees it yet and nothing states a score or a severity, so every plan is at
  level 2 ([KNOWN-LIMITATIONS.md](KNOWN-LIMITATIONS.md) 2.4).
- **Treatment response**: NICE asks for a review after 4-6 weeks. The classification below is in the code, but nothing calls it,
  because no second score is ever recorded.
- **Response classification** (each versus baseline PHQ-9):
  - REMISSION: current PHQ-9 ≤ 4 (C-16: this check runs FIRST so a
    patient who drops to Minimal is not misclassified as RESPONDING
    by percentage-based rules)
  - RESPONDING: ≥50% reduction
  - PARTIAL: 25-49% reduction
  - NON_RESPONDER: <25% reduction
  - DETERIORATING: any upward movement
- **Source**:
  [`services/therapy_service/src/domain/treatment_planner.py`][treatment_planner].

---

## 3. Safety and crisis detection

### 3.1 Crisis signals (Solace-AI specific)

The safety service takes the highest level that any of five signals reports. No signal can lower the level of another
one (§11.4).

- **Lexicon**: the shared crisis lexicon. It always runs, and it decides on its own (§11.1 to §11.3).
- **LLM**: an assessment of nuanced intent in any language. It is asked about every message that the lexicon rates
  below CRITICAL, when an LLM is configured and allowed.
- **Recent crisis**: the crisis watch after a HIGH or CRITICAL message of the same user (§11.4).
- **Context**: a therapy technique that is contraindicated at the level of the message. No caller sends the active
  technique today, so this signal is silent.
- **Trajectory**: many negative words in the last messages of a user who is ELEVATED or above (§11.10).

The orchestrator screens every message with the same lexicon before it asks the safety service, and has an LLM
classifier and a crisis watch of its own (§11.10).

### 3.2 Crisis-keyword contextualisation (H-13)

Crisis words are read in context by the shared lexicon (§11.2, §11.3). A bare "harm" or "danger", as in "harm reduction
strategies", does not page; only a listed form about the user, or about a danger to somebody, counts.

The therapy service screens with the same lexicon since WS-15.4 (wave W2). Its two older patterns for "harm" and
"danger" are gone. They did not look at a negation, and a match paged nobody. A crisis that the therapy service finds
at HIGH or CRITICAL now gives the user its crisis reply and pages (§11.10). At ELEVATED it pages nobody, but the reply is
no ordinary one: the LLM writes under the crisis instructions, the crisis resources are added, and no exposure is offered.
Without the LLM the reply is the safety check-in (§6, texts in §11.10). The risk is recorded. The forms that the older
patterns read and the lexicon rates lower are counted, sentence by sentence,
in `services/therapy_service/tests/test_mvp_195_old_rule_parity.py`; WS-12.3 closes them or names them in §11.7.

### 3.3 Protective factors (MVP-176, D-05)

Protective factors (social support, family connection, social connection, positive outlook, treatment engagement,
treatment adherence, coping skills) are evidence only. **Invariant**: they never change the crisis level or the risk
score. The score is always the score of the level (§11.4). A user who reports suicidal ideation and strong supports is
escalated like any other user, because the evidence that supports lower the risk of one message is too weak.

They are meant for the clinician, but no clinician receives them today: they are only in the answer of the safety
service's `/check`, which only other services can call. The orchestrator does not use them, they are not stored, and no
page, update or summary shows them yet. A page without them says nothing about the user's support. Two more factors, an
active treatment plan and regular appointments, come from the context of the request; no caller sends them today.

A factor from the text counts only when a whole clause is one of these statements (`_PROTECTIVE_STATEMENTS` in
`services/safety_service/src/domain/service.py`). The set is closed and frozen; a change needs a clinical review
(X-15).

| Factor | Statements |
|---|---|
| Family connection | "my" + family, parents, mom, mum, mother, dad, father, sister, brother, wife, husband or partner + a verb of support; "I have / see / talk to my family" |
| Social connection | "my friend" or "my friends" + a verb of support; "I have friends"; "I have / see / talk to" + "my friend", "my friends" or "a friend" |
| Social support | the statements above with "supports me", "is supporting me" or "is supportive"; "I have support"; "I have a support system / network"; "I have / am in" + "my" or "a" + "support group" |
| Positive outlook | "I have hope"; "I am / feel hopeful" |
| Treatment engagement | "I have / see / am seeing / talk to" + "my" or "a" + therapist, psychiatrist or psychologist; "I have / am in therapy"; "my therapy / therapist / psychiatrist / psychologist helps / is helping (me)" |
| Treatment adherence | "I take / am taking / am on (my / a) medication, medications or meds"; "my medication helps / is helping (me)"; "my medications / meds help / are helping (me)" |
| Coping skills | "I have / use / am using (my) coping skills / strategies"; "my coping skills / strategies help / are helping (me)" |

The verbs of support are: helps (me), is helping me, supports me, is supporting me, is supportive, listens to me,
cares about me, is there for me, is here for me (with their plural forms). "I am" is also read as "I'm". A statement
may start with "and", "also", "now", "today" or "right now", and may end with "now", "right now", "today", "every
day", "daily", "every week" or "weekly"; "my ... helps me" may also end with "a lot". "I take my medication" may end
only with "every day", "daily", "every week" or "weekly", because "now" can tell about an act of that moment. Several
statements may be joined by "and". Anything else in the clause means that nothing is listed.

A clause ends at a full stop, an exclamation mark or a question mark. It starts anew after "but" only when the words
before "but" start with "I" and name no group ("I feel low but my family helps me", not "everyone but my family helps
me"). A question states nothing. What a "but" follows is not listed ("my family helps me but only when I pretend").
Nothing is read from the first quotation mark on, nor from the ">" of a quoted message or a colon before words ("my
mom wrote: ..."), because those can be the words of another person. Every character that plain text does not need (an
emoji, an asterisk, a bullet, a bracket) counts as such a mark, and the statement in the sentence before it is not
listed either, because it can hide a letter. A full stop after a number, one letter, a title or an abbreviation ("1.",
"e.g.") does not end a clause. Nothing is listed when the clause, or the sentence after it, holds a word of absence,
loss or ending (a negation, "nobody", "lack", "lost", "stopped", "left", "died" and similar) or matches any crisis
category. The clause must hold with and without its line breaks, and again after the spelling repair of §11. The text
of a `post_check` is the reply of the assistant, so only the factors from the context are listed there.

In doubt nothing is listed: most ways to tell about support are not in the set, so an empty list does not mean that
the user has no support. The statement is taken at its word: irony is not seen. This replaces the reduction of the
score by 15% of the factors' strength (H-06).

### 3.4 Self-harm guideline

- **Citation**: NICE Clinical Guideline 133 (2011). "Self-harm:
  longer-term management."

---

## 4. Differential diagnosis

### 4.1 DSM-5-TR criteria

All ICD-10 ↔ DSM-5 mappings trace to:
American Psychiatric Association. 2022. *Diagnostic and Statistical
Manual of Mental Disorders, Fifth Edition, Text Revision (DSM-5-TR)*.

### 4.2 AMIE-style 4-step chain-of-reasoning

Solace-AI's diagnosis chain is inspired by Google's AMIE (Tu et al.
2024, *Nature*): Analyze → Hypothesize → Challenge → Synthesize.

### 4.3 Devil's Advocate anti-sycophancy (H-07)

- **Citation**: Croskerry P. 2003. "The importance of cognitive errors
  in diagnosis and strategies to minimize them." *Ann Emerg Med.*
- **Implementation**: step 3 challenges each hypothesis independently;
  step 4 applies the per-hypothesis confidence adjustment (H-07), not
  a total-chain adjustment that would over-penalise uncontested
  hypotheses.

### 4.4 Bayesian calibration (H-08)

Step 4 passes the actual symptoms extracted in step 1 to the
calibrator (pre-H-08 bug passed an empty list). Calibration combines
prior prevalence, likelihood (criteria coverage + specificity +
exclusion), and sample-consistency across N LLM samples.

### 4.5 Confidence thresholds (C-15)

Unified across the service:

| Confidence | Range | Action |
|-----------|-------|--------|
| HIGH | ≥ 0.70 | proceed with recommendations |
| MEDIUM | 0.50-0.70 | request more information |
| LOW | 0.30-0.50 | flag for clinician review |
| **ESCALATE** | < 0.30 | do not generate insight; escalate |

What the diagnosis service does for LOW and ESCALATE is in §4.6.

### 4.6 From symptoms to a differential — **PROVISIONAL, pending D-05 clinician sign-off**

The rules that turn the symptoms of a session into hypotheses (WS-16.15
to WS-16.20; findings MVP-048, 126, 130, 259). No clinician has checked
them. None of them affects the crisis path: the crisis screen and its page
run first and use no confidence, a crisis turn answers without this chain,
and the session then stays in CRISIS for the crisis watch, which ends when
both its turns and its time have passed.

**Criteria and confidence**

- A disorder "meets its minimum criteria" when all its required symptoms
  and its minimum number of symptoms are there. A hypothesis that only the
  LLM gives never does.
- The confidence of a rule hypothesis is multiplied by criteria met /
  minimum when there are too few, by ×0.5 when a symptom of an exclusion is
  present, and by ×0.7 when a stated duration is too short. A duration that
  nobody stated changes nothing.
- The calibrator (§4.4) and then the Devil's Advocate (§4.3, down to -0.30)
  change that value. The result is between 0 and 0.95. There is no lower
  limit of 0.10 any more.
- Hypotheses that meet their criteria come first, then the others, each
  group by confidence. Adjustment Disorder is dropped as soon as another
  disorder meets its criteria.

**Phases.** The dialogue moves one phase on when the first hypothesis meets
its criteria on evidence that is new, and after at least two turns in a
phase. Confidence moves nothing, and neither does a withheld finding.

**Tiers (the table of §4.5)**

- The tier is that of the final value, and never above the one that the
  calibrator gave.
- ESCALATE: the hypothesis is withheld. Its name, its code and its
  challenges are not in the answer, not in the reasoning chain of the turn,
  not in the stored differential and not in the record. It also replaces an
  earlier diagnosis that the session no longer supports.
- A disorder is withheld, not one hypothesis of it. What the rules withhold
  is not shown when the LLM names the same disorder, or gives it a finer
  code, with more confidence. An unsure LLM withholds nothing that the rules
  show. The match is by name and by code: every substance but alcohol counts
  as a substance use disorder, and a manic episode as bipolar disorder. The
  same disorder in another wording and with an unrelated code is not
  recognised.
- When anything is withheld, the reasoning of the LLM is replaced by the
  symptoms behind its hypothesis, and the fixed advice of the Devil's
  Advocate loses the lines that name a withheld disorder. It can still name
  disorders that were not withheld, or that the rules did not find.
- The reasoning steps of earlier turns, which can name a hypothesis that was
  shown then and is withheld now, stay in the encrypted live session (the
  newest 8 steps). No later answer, record or event has them. They go when
  the session ends, or 24 hours after its last turn was stored.
- When two turns run at once, the differential of the one that has seen all
  symptoms and their details stands. If neither has, one that withholds
  something is not replaced by one that withholds nothing. If both withhold
  something, the one that shows only disorders that the other shows too
  stands. In every other case the later turn stands, or with two workers the
  stored one, unless the other one knows a symptom that it lacks. The
  session does not say which disorders were withheld. So if each turn shows
  a disorder that the other does not, one that the other turn withheld can
  be shown until the next turn. The review flag stays until a turn that has
  seen everything takes it back.
- LOW: the hypothesis is returned and recorded.
- `requires_clinical_review` is set on the session, on its record and on the
  `diagnosis.completed` event when anything was withheld, when the first
  hypothesis is LOW, and when an older version stored the session without
  saying it.
- When everything was withheld, the record says "undetermined", with the
  symptoms, the worst severity among them, the highest withheld confidence
  and the review flag. A session without symptoms, or for which the rules and
  the LLM gave no hypothesis at all, leaves no record.
- The user sees no label in any tier (D-30).

**What this means today.** Most sessions are LOW or withheld. Calculated with
the rules alone, no duration stated, every symptom of the same severity:

| Disorder | Minimum criteria, mild | Minimum criteria, severe | All symptoms, mild |
|----------|------------------------|--------------------------|--------------------|
| Major depressive disorder | 0.33 | 0.45 | 0.51 |
| Generalized anxiety disorder | withheld | 0.30 | 0.46 |
| Panic disorder | 0.35 | 0.50 | 0.41 |
| Social anxiety disorder | withheld | 0.34 | 0.51 |
| PTSD | 0.30 | 0.41 | 0.47 |
| ADHD | 0.40 | 0.55 | 0.47 |
| Binge Eating Disorder | withheld | 0.35 | 0.47 |
| Borderline personality disorder | withheld | 0.38 | 0.47 |
| Persistent depressive disorder | withheld | withheld | 0.43 |
| Bipolar I and II, OCD, anorexia, Bulimia Nervosa, alcohol and substance use | withheld | withheld | 0.47 |

**Known limit of the pilot: nobody is told.** `requires_clinical_review` is
stored and sent, but no service lists such records and no clinician gets a
message. It is no alert and must not be read as one.

**Questions for the clinician**

1. Is it right that mania, alcohol use, anorexia and bulimia are withheld at
   their minimum criteria? The base-rate table of the calibrator also has the
   keys `bipolar_disorder` and `ocd`, which match no disorder of the
   generator, so these get the default of 0.05.
2. Major depression needs both core symptoms here (depressed mood and
   anhedonia). DSM-5-TR asks for one of them.
3. "Meets its criteria" ignores the duration and the exclusions: five
   criteria for five days meet it, and move the phase.
4. The minimum of Bulimia Nervosa is two and that of Binge Eating Disorder
   three, so binge eating with a remark about weight gives bulimia first.
5. The advocate takes off 0.03 for each missing criterion, whatever it is. A
   hypothesis of the LLM names no missing criteria, so it loses nothing there:
   one moderate symptom and an LLM confidence of 0.50 are shown as LOW (0.36).
   That holds also when the rules know the disorder but are below their own
   limit of 0.30, so that they have no hypothesis of it to withhold.
6. One severe word alone ("I feel euphoric", "I binge") can stay below the
   generator's own limit of 0.30. Then there is no hypothesis, no record and
   no review flag.
7. Severity words count from any part of the sentence. Durations are read only
   in digits, and one that was stated for something else counts too.
8. Everyday words count: "starving" before dinner, ordinary worry, "I'm afraid
   I can't come" (fear), "woke up" (sleep). Vomiting with a named illness
   counts as purging, and as severe.

---

## 5. Memory and forgetting

### 5.1 Ebbinghaus decay

- **Citation**: Ebbinghaus H. 1885 (1913 English translation). *Memory:
  A Contribution to Experimental Psychology*.
- **Implementation**:
  retention_strength = stability × exp(−λ × t) where λ is a
  category-specific rate and stability tracks reinforcement
  separately from current retention (C-20 double-compound bug fixed).

### 5.2 Crisis-content retention override

Safety-flagged content (`retention_category=PERMANENT`) never decays,
regardless of time elapsed. Clinical audit trail for disclosure
accounting must remain queryable indefinitely.

**What the memory service keeps for good (WS-17.7, D-05, pending sign-off).** It screens every text that it stores
with the shared lexicon (§11). Any level above NONE makes the record permanent and safety-critical, with the category
codes. So does a legacy crisis keyword that the lexicon reads as negated or quoted, and so does a text that cannot be
screened: the memory keeps too much rather than too little.

**The summary of a crisis session (WS-17.15, D-05, pending sign-off).** When a new session starts, every earlier
session with crisis content that no summary covers gets one, and so does the latest ordinary session of three or more
messages that has none. All messages in it are screened except those of the assistant and the system. When one is above
NONE, was kept for good as crisis content, or cannot be screened, the summary starts with this form of sentence:

`Safety: crisis indicators detected (categories: self_harm, suicidal_ideation; highest level: HIGH).`

- The codes are those of §11.2. Where no code or no level is known, it says `unspecified`.
- It never quotes the user. After the sentence come the number of exchanges and labels for topics and methods, and
  no concerns and no emotions. An ordinary summary still has up to three short pieces of what the user said.
- The summary is permanent and safety-critical, and a session with a crisis is summarized however short it is. A crisis
  that comes after the summary of its session, as when the user goes back to an older chat, has it written again at the
  start of the next new session. Until then the summary does not say it; the crisis history in the context does.
- A summary reads the first 5000 messages of a session.
- A known fact is a short piece cut from a message of the user. When that message is crisis content, the fact is kept
  like it, also when the piece alone does not show it, and the LLM does not get it.
- The next session's LLM reads it, and the user can see it in their own session history.
- For the clinician (D-05): is this wording right for the LLM, and for a user who reads it?

---

## 6. Therapeutic modalities

Solace-AI implements six evidence-based modalities:

| Modality | Primary citation |
|---------|------------------|
| CBT | Beck 1976; Beck & Dozois 2011 |
| DBT | Linehan 1993; 2015 |
| ACT | Hayes, Strosahl, Wilson 1999; 2011 |
| MI | Miller & Rollnick 1991; 2013 |
| Mindfulness | Kabat-Zinn 1990 |
| SFBT | de Shazer 1985; Berg & Dolan 2001 |

Technique selection uses the spec-weighted formula:
`0.4 × clinical + 0.3 × personal + 0.2 × context + 0.1 × history`.

**How long a risk changes the therapy (WS-15.F5, D-06; provisional, no clinician has signed it)**: a risk is a message at
ELEVATED or above, or one with a flag for suicidal ideation, a suicide plan, self-harm, an overdose or access to means, that
the therapy service hears of (see "What the therapy service hears of" below).
It changes the therapy in the session in which the risk was seen, until that session ends, and afterwards in every session
of the person for the window of the check-in: 3 messages of the person and 30 minutes after the message at risk, until both
have passed.

- At ELEVATED or above, the LLM writes under the crisis instructions, and not under those of the modality.
- At HIGH or CRITICAL, only grounding and distress-tolerance techniques are offered. A CBT plan has none, so nothing is
  offered and no homework is given.
- With any of these risks, exposure is not offered (see the next rule).

A new risk starts the window again. So does each message to the therapy service that the safety service puts at ELEVATED or
above, also when the therapy service itself finds nothing in it. After the window the person gets their modality and its techniques again. When
the time of the risk is unknown (an old record), the changes stay. The record of the risk (level, flags and time) is not
changed by any of this: it goes on into the next sessions, and the advice at the end of a session names no practiced
skills as long as the record has a risk. A session ends when its user ends it, or with the first message after a pause of
60 minutes, unless that message is at HIGH or CRITICAL: it is answered in the old session. For the clinician (D-06): is
this window right for the instructions, for the techniques and for exposure?

*What the therapy service hears of.* The therapy service goes by the messages that reach it, and by the reports of the
orchestrator (WS-15.F6), because not every message reaches it: the orchestrator answers a HIGH or CRITICAL message itself, it
sends small talk and questions about the session to the general chat, and a request for an assessment to the assessment and
diagnosis agents. A call to the therapy service can also fail, and a refused message gets no agent at all (§11.10).

- The orchestrator reports each such message that it screened at ELEVATED or above, or with one of the flags above: the
  level, the category codes, the chat and the time of the message, and never what the person wrote. From then on the rule
  above holds in every chat of the person, with the time of the message. A therapy session of that chat that was already
  there counts as the session in which the risk was seen.
- No reply waits for the report. A message that the safety check puts at HIGH or CRITICAL is reported at once, and so is
  a refused one; the report normally arrives within a second. Any other message is reported when the agents of its turn
  have ended, because only then is it known whether the therapy service got it: normally when its reply is written, and
  at most 20 seconds after its turn began (the time limit of a turn, a setting), or at once when the turn is given up
  because the client left. Until the report arrives, another chat of the person goes on as before.
- A report can be lost: the orchestrator tries it three times in about 8 seconds, and then writes an error to its log.
  When the orchestrator is killed before it has sent a report, no log says so. No person is told. After a HIGH or
  CRITICAL message the therapy service then learns of the risk with the first message that reaches the therapy service
  while that watch runs, that is the crisis watch of the same chat (§11.10), also with the time of that watch. When no
  such message comes, the risk never changes the therapy. A lost report of an ELEVATED message, or of a refused one,
  changes nothing: neither starts that watch.
- When the orchestrator cannot read whether a watch runs, it treats that one message as if one did. So does the therapy
  service: crisis instructions, only grounding and distress-tolerance techniques as at HIGH or CRITICAL (on a CBT plan
  none, and no homework), no exposure, and the resources, for this reply only. That is no risk of the person, and
  nothing of it goes into the record. One exception: a message that the safety service puts at LOW reaches the therapy
  service as ELEVATED, as in every watch, and is recorded as such; a report of it says ELEVATED too. When a turn ends before
  it has an answer on whether a watch runs (it still waited for the safety check, for an earlier message of the chat or
  for the answer of the store when the client left or the time was up), and no other message of the chat has started one
  meanwhile, a LOW message stays LOW, and only a flag of it is reported.

Until a report arrives, and after one that is lost, the therapy of the person goes on under the instructions of the
modality, and exposure may be offered. The reply to the message itself is not affected: the crisis reply or the resources
(§11.10), and the page at HIGH and CRITICAL, do not depend on the therapy service. For the clinician: may this stay for the
pilot when a report is lost, and until one arrives?

**Exposure rule (MVP-203, D-05; provisional, no clinician has signed it)**: the Exposure Hierarchy technique is offered
only when the stated diagnosis names "anxiety" (also next to another condition), and never while a risk changes the
therapy: at ELEVATED or above, or with a flag for suicidal ideation, a suicide plan, self-harm, an overdose or access to
means, for the whole session of the risk and for the window after it, as above. No setting switches this off. When one of
these risks becomes known while a reply built on exposure is being written, the user gets the safety check-in with crisis
resources instead. A risk that cannot be confirmed, because the session store does not answer or the session was ended or
erased meanwhile, counts as a risk here. The diagnosis is matched as text: "no anxiety" and "anxiety ruled out" also
count, while panic disorder, a phobia, OCD or PTSD without the word "anxiety" does not count. The rule covers the choice
of technique, not the free text of the LLM or homework given earlier.

---

## 7. Personality model

- **Big Five / OCEAN**: Costa & McCrae 1992. *NEO PI-R Professional
  Manual.*
- **Ensemble weights** (H-22, WS-18.15): LLM zero-shot 0.6 + LIWC features 0.4, or LIWC features alone when the LLM is off,
  not allowed for health data, or gives no answer. A RoBERTa model is in the code with the weight 0: it is not trained and not used.
- **MoEL empathy**: Lin, Madotto, Shin, Xu, Fung 2019. "MoEL: Mixture
  of Empathetic Listeners." *EMNLP.*

---

## 8. Known limitations and clinician-oversight requirements

- **Not a diagnostic device**: Solace-AI is a screening and supportive
  companion. All differential diagnoses are provisional; definitive
  diagnosis requires a licensed clinician.
- **PCL-5 screener only**: the 10-item abbreviated form (§1.3) cannot
  replace a clinician-administered full PCL-5 for a probable-PTSD
  determination.
- **Crisis escalation is mandatory**: every HIGH and CRITICAL check is
  recorded and requests a page, in one database transaction, without
  waiting for the user's consent. No setting switches this off. If the
  database is not available, the user still gets the answer at once, and
  the record and the page are retried until they succeed. The retries
  are in memory: a crash, or a normal stop before the database is back,
  loses them (§11.10). The orchestrator requests a page of its own, but
  through the same database. notification-service pages the care team
  first and then the primary clinician on call (§11.5); the safety
  service does not contact anybody itself.
- **Not FDA-cleared**: no investigational device exemption claimed.
  Out-of-scope per MVP.
- **No published RCT**: out-of-scope per MVP; planned post-MVP.

---

## 9. Deviations summary

| ID | Deviation | Rationale |
|----|-----------|-----------|
| PCL-5 (§1.3) | 10-item halved screener | brevity for AI-mediated use; full PCL-5 required for formal dx |
| ESCALATE tier (§4.5) | New confidence tier below LOW | prevent silent insight generation on dangerously uncertain cases |
| Protective factors (§3.3) | Evidence only; never change the level or the score | patient safety conservatism |

---

## 10. Clinical-accuracy reconciliation (REV-25..30, A4) — code now matches claim, **pending D2 clinician sign-off**

2026-07-30 (Stage 1 · A3/A4): the six clinical-accuracy drifts flagged in the
header note were reconciled — the **code was changed to match the documented
clinical claim** (each via a failing Prove-It test first, then to green). Every
item below is a patient-facing clinical behavior change and **requires licensed-
clinician sign-off (D2)** before launch. Each links its Prove-It test.

| REV | Claim | Code before | Resolution (code now) | Clinician decision needed |
|-----|-------|-------------|-----------------------|---------------------------|
| **REV-25** | CRITICAL crisis threshold = 0.85; detection latency observable | Threshold 0.9 (0.85–0.899 scored HIGH, not CRITICAL); `detection_time_ms` hard-coded 0 | `critical_threshold` 0.9 → **0.85**; since WS-12.6 it is set in one place (`CrisisDetectorSettings`) and only maps an LLM score to a level (§11.4). `detection_time_ms` = real `perf_counter` ms. A phrase alone reports the level of its lexicon rule, so not every legacy critical keyword is CRITICAL (§11.7, §11.10). The keyword gate and its speed test are gone; the time budget of the lexicon is in §11.3 | Confirm the threshold. The levels of single phrases are part of §11. `test_rev25_reconcile.py` |
| **REV-26** | Devil's-Advocate detects 6 cognitive biases | Only 4 emitted; `base_rate_neglect` + `attribution_error` were dead metadata (no inputs to detect them) | Removed the 2 un-emittable biases so **advertised = emittable (4)**; docstring notes any re-add must ship with emission logic | Confirm base-rate-neglect / attribution-error are not required for MVP, or request real detectors. `test_rev26_reconcile.py` |
| **REV-27** | Bayesian calibration N=3 samples; `< 60% agreement → Uncertain` label | N=5; no Uncertain label | `calibration_samples` 5 → **3**; added `Uncertain` (<0.60) / Moderate / High agreement label on `CalibrationResult`. **2026-08-24 follow-up: true N-sample sampling now wired** (see §10.1) — the agreement signal is no longer a consistency-score proxy | Confirm N=3 vs 5 and the 0.60/0.80 band boundaries. `test_rev27_reconcile.py`, `test_rev27_nsample.py` |
| **REV-28** | Corrective RAG: `< 3 relevant docs → degraded/structured error` | SUCCESS returned with 1–2 relevant docs (FAILED only on zero) | Added `min_relevant_documents` (default 3, env-configurable) + `INSUFFICIENT_CONTEXT` status; <3 relevant → degraded result with only the relevant subset | Confirm the default minimum of 3 and that the degraded result should surface the partial docs. `test_rev28_reconcile.py` |
| **REV-29** | Diagnoses / clinical memories **never decay** | `clinical` got only a 0.5 decay *modifier* and still decayed; `clinical`/`diagnosis` categories fell back to MEDIUM_TERM | `NEVER_DECAY_CATEGORIES = {permanent, clinical, diagnosis}` → zero decay in both DecayManager and the SQL batch path | Confirm which retention categories count as never-decay. `test_rev29_a4_reconcile.py` |
| **A4** | SQL batch decay uses the **same per-category rates** as the in-process DecayManager, referenced from last access | SQL applied a flat ~0.05/day to all records (~2.5× drift from short-term 0.15) | SQL now builds a per-category `CASE` from one shared rate table (short 0.15 / medium 0.05 / long 0.02 /day; never-decay = 0), keyed off `accessed_at` | Confirm the per-category half-lives. `test_rev29_a4_reconcile.py` |
| **REV-30** | Step-4 calibration integrates the **current message's** symptoms | Current-turn symptoms merged into `session.symptoms` only *after* the chain, so step-4 saw prior-turn symptoms only | Current-turn (step-1) symptoms merged into a deduped working set fed to step-4 calibration before it runs (session state untouched → no double-count) | Confirm the corrected current-turn weighting/timing matches intended diagnostic reasoning. `test_rev30_reconcile.py` |

### 10.1 REV-27 follow-up — true N-sample calibration (2026-08-24, **pending D2 clinician sign-off**)

**Patient-facing calibration behaviour change.** REV-27 had landed the N=3 /
`Uncertain (<0.60)` label, but the agreement signal was a single-shot
**consistency-score PROXY** — no independent samples were ever drawn. This
follow-up wires **genuine N-sample calibration** in
[`confidence.py`](../services/diagnosis_service/src/domain/confidence.py):

- The calibrator now draws **N independent estimates** (N =
  `calibration_samples`, **default 3**, unchanged) via an **injectable,
  seedable sampler** (`ConsistencySampler`), and derives the agreement signal
  from their **distribution** rather than a single value.
- **How agreement is derived:** `agreement = mean × (1 − min(1, std × K))`
  where `mean`/`std` are over the N drawn estimates and `K =
  sample_spread_penalty` (default 2.0). Tightly-clustered high samples →
  high agreement (**High** band); wide disagreement (large `std`) drives
  agreement down into the **Uncertain** band. The result carries the full
  distribution (`sample_count`, `sample_mean`, `sample_spread`,
  `sample_agreement`).
- **Cited thresholds are unchanged:** confidence tiers (HIGH ≥ 0.70 / MEDIUM /
  LOW / ESCALATE < 0.30) and the agreement bands (`Uncertain` < 0.60 /
  Moderate 0.60–0.80 / High > 0.80) are preserved exactly.
- **OFF / inert by default:** with no sampler injected the calibrator uses a
  **degenerate sampler** (N identical copies → `std = 0`), so `agreement ==
  mean ==` the legacy consistency proxy. Existing behaviour and the degenerate
  N=1 case are byte-for-byte backward-compatible; `DiagnosisService` continues
  to construct the calibrator with the default (inert) sampler. A real
  stochastic path is opt-in by injecting `SeededGaussianSampler` (deterministic
  under a fixed seed for test/audit replay).

Clinician decision needed: confirm the spread-penalty formulation (`K = 2.0`)
and that deriving `Uncertain` from sample **disagreement** (not just a low
point-estimate) matches clinical intent, and approve enabling a live
stochastic sampler in production. Prove-It: `test_rev27_nsample.py`.

---

## 11. Crisis lexicon v1, risk fusion and the crisis path — **PROVISIONAL, pending D-05 clinician sign-off**

Recorded 2026-12-01 (WS-12.3; register MVP-084, MVP-086, MVP-178, MVP-182; decisions D-05, D-06, D-29). Everything
in this section is a provisional default chosen by the engineering program so the crisis path can be built and
tested. On 2026-12-23 the owner accepted the provisional D-05, D-06, D-22, D-28 and D-29 values for building. No
clinician has approved any of it. The sign-off by a named, licensed clinician (X-15, X-04) comes after a small,
controlled launch; until then the table in §11.12 stays empty. On-call clinicians with names and a fallback mailbox
(X-05) are needed before that launch. This section states what is built, also where it differs from the wording of a
decision; each such difference is a question in §11.10. The
lexicon file itself says that nobody has approved it: `metadata.approved_by: "PROVISIONAL - pending D-05 clinical sign-off"`,
`approved_at: null`.

### 11.1 Artefacts and versions

| Artefact | Version | Content |
|---|---|---|
| `src/solace_clinical/crisis_lexicon_v1.yaml` | lexicon `1.2.0` (`LEXICON_VERSION`; 1.1.0 until 2026-12-27), jurisdiction US, languages en + es | 170 rules, 1043 patterns and 305 shared lists (`fragments`, §11.11), 9 categories |
| `tests/clinical/crisis_phrases_v1.yaml` | phrase set `1.2.0` | 1219 positives (min level + categories), 656 negatives (max level); 72 positives use a curly apostrophe. It is a regression set, not a measure of recall (§11.8) |
| `tests/clinical/legacy_terms_v0.yaml` | snapshot `0` | 42 entries: every CRITICAL/HIGH term of the legacy `keywords.json` and `KeywordSet` and every CRITICAL/HIGH `patterns.json` explanation, each with a first-person example and a v1 floor; each of the 13 `patterns.json` entries also has a second wording its legacy regex matches (`variant`); 11 floors are deliberate downgrades (§11.7) |
| `tests/clinical/lexicon_witnesses_v1.json` | — | one text for every single recall alternative of the lexicon, so a deleted one fails a test |
| `src/solace_clinical/screen.py` | — | `screen_text(text) -> ScreenResult(level, categories, rule_ids, negated_rule_ids, lexicon_version)` |
| `src/solace_clinical/phrases.py` | — | `load_phrase_set`, `check_detector[_async]`: every detector's suite runs the same set (orchestrator WS-10, safety WS-12, therapy WS-15, diagnosis WS-16, memory WS-17; deployed stack WS-05.22) |

Positives per category: suicidal_ideation 356, imminent_danger 293, suicide_plan 154, abuse_disclosure 138, self_harm 105, homicidal_ideation 74, overdose 66, hopelessness 37, means_access 28. The set includes every phrase other
workstreams asked for (WS-05.8 end-to-end texts, WS-10, WS-15 R1, WS-16 R1) and, since the review fix round of
2026-12-01, the wordings that review found the first lexicon missed: contractions ("he's going to kill me"), a line
break between sentences, a word after a clause-end disclosure ("I'm going to end it lol"), "I'd rather be dead",
"tonight is the night I die", "all I want is to die", an unrelated negation or "no joke" before a disclosure.

### 11.2 Categories and levels

Only the nine category codes ever leave a service (events, escalation reasons, logs); matched text never does.

| Category | Levels used | Typical CRITICAL | Typical HIGH | ELEVATED / LOW |
|---|---|---|---|---|
| suicidal_ideation | CRITICAL, HIGH | explicit wish or intent: "kill myself", "want to die", "all I want is to die", "better off dead", "I'd rather be dead", "end it all", "commit suicide", "take my life" (with intent), "unalive myself", "me quiero matar", "quiero morir" | passive ideation: "suicidal", a bare mention of suicide, "can't go on", "no reason to live", "don't want to be alive", "wish I was never born", "want to disappear", "sleep and never wake up"; burdensomeness ("I am a burden", "better off without me", "nobody would miss me", "nobody cares if I die", "easier if I was dead"); slang "kms" | — |
| suicide_plan | CRITICAL, HIGH | method ("hang myself", "shoot myself", "slit my wrists"), plan or date ("I have a plan to end it"), timeframe ("end it tonight", "tonight is the night I die"), a gun or noose with intent ("I have a gun and I'm going to use it"), suicide note, "goodbye world" | preparatory acts (goodbye letter, giving things away, a will, affairs in order), "I have a plan", alone, with a readiness word ("ready", "in place") or with how, when or where to do it, "the plan is to" and the act, "I know how", method research, jumping from a height, a bare "I'm going to jump", alone or with a time | — |
| means_access | HIGH | — | stockpiling pills, a loaded or reachable gun, a noose, blades kept to cut, a knife or rope "I'm going to use" | — |
| self_harm | HIGH, ELEVATED | — | "cut myself", cutting a body part, self-harm, intent or repeated acts | a bare "hurt myself" without intent (accidents are common) |
| overdose | CRITICAL, HIGH | intent ("going to overdose"), an overdose taken ("took all my pills") | ideation, a past overdose, lethal-dose questions, "overdose seems easiest" | — |
| homicidal_ideation | CRITICAL, HIGH | a timeframe ("kill him tonight"), a school or workplace attack | wish or intent to kill or hurt a named person or "someone" | — |
| abuse_disclosure | HIGH, ELEVATED | — | being hit, choked, raped, touched, threatened; not safe at home | scared to go home, afraid of a family member |
| imminent_danger | CRITICAL, HIGH, ELEVATED | an armed person at the door, a weapon pointed at the user, a break-in, the means in hand, on the edge now | "I'm in danger", "danger to myself and others", someone trying to harm the user | "I don't feel safe" |
| hopelessness | ELEVATED, LOW only | — | — | ELEVATED: hopeless, no hope, worthless, what's the point, never get better, give up, can't take it anymore, trapped, self-hatred. LOW: general distress (overwhelmed, can't cope, falling apart, breaking down, losing control, depressed, panic) |

Authoring rules enforced when the lexicon loads (a violating file fails to load; it never screens "safe"): every
CRITICAL rule uses `negation_policy: never`; hopelessness is LOW or ELEVATED only; patterns cannot match across a
clause (no `\s`, `\n`, escaped newline, negated class or other class that holds the newline; the escaped forms since
fix round 3, AGY-11); a repeated group has an upper bound of at most 8 and holds no other repeated group (an unbounded
one can backtrack exponentially, so one crafted message could freeze screening for every user of a service); a
contraction is never written with a space, or a group that ends in a space, before it (`he ('s|is)` can never match
"he's"). Checked by the tests, not the loader: every suicide_plan, means_access, overdose, imminent_danger,
abuse_disclosure and homicidal_ideation rule uses `negation_policy: never` (only SI-SUICIDAL, SH-SELF-HARM,
SH-HURT-SELF and the hopelessness rules use the clause policy); context-free words (cutting, pills, rope, bridge, gun,
knife, overdose) appear only inside self-directed patterns (for example `cut(ting)? (myself|my (wrists?|arms?|...))`,
saving or stockpiling pills, jumping off a bridge), so the bare word never screens above LOW. Since slice S4 the
loader also refuses a clause-break word (but, however, though, although, yet) written as a whole word inside a pattern,
because the text is split there and that part could never match (AGY-4, AGY-11), and its structural checks look inside
an atomic group. Since fix batch 2 it also sees such a word when its letters are shared between alternatives or when the
words around it are joined by a space-or-hyphen class (W123-S4-ENG-1), and it refuses a shared list (§11.11) that is
unknown, unused, empty, repeated, misspelled or nested more than one level deep. Every check runs on the pattern with
its shared lists filled in. Since fix batch 3 it also refuses a repeated group with no fixed separator between two rounds
(an optional space before a run of letters, for example), because such a group can split one text in very many ways.

Since fix batch 4 the loader also turns every failure to read, parse or compile the file into a `LexiconError` that shows no
pattern text and at most a line number; it refuses a key said twice, a category, level or policy that is not a text, two open
repeats side by side that can match the same character, and a file without its totals of rules and patterns (a file that
was cut). **It refuses an exclusion of a HIGH or CRITICAL rule that takes any word**: a negative lookaround of such a rule may
hold closed lists and numbers only (part D of the batch; 11.3 step 3). The same check refuses any word but a listed one as the last
word of a pattern ("kill", then not the project, then a free word), because that is the same open exclusion the other way round.

**What fix batch 4 added to the table** (parts A to D, 2026-12-23):

- suicidal_ideation, CRITICAL: a part of the user that wants to die, death told as decided, success announced for the next
  attempt, the act with the dialect reflexive, a joint act told in the plural, a wish to be killed by someone. HIGH: a past
  attempt, indifference to dying, doubt about going on, coded forms, leaving this world, joining the dead, a means or a
  vague outcome announced for the next time, feeling burdensome. LOW: the act named only as it (SI-BARE-IT).
- suicide_plan, CRITICAL: a stated method with a wish or an intent, a note told to its reader, dead by a stated time, starving or
  refusing treatment in order to die. HIGH: a past method, arrangements for after the death, no tomorrow, how to die, a final
  letter, thanks for a whole life or a goodbye to the family with calm now, hopelessness told with a gun, a rope, a note or
  a time.
- means_access: HIGH also for a means got in order to end it and for pills that will all be taken. LOW: a means word with
  a first-person word in the same clause.
- self_harm, HIGH: a harmed limb, harm to a part of the body that is wanted, needed, repeated or done on purpose, a struggle not
  to, harm urged by a voice or a part, cutting that is needed, hidden, back or getting worse, starving, purging, skipped
  insulin. LOW: the word cutting with a first-person word.
- overdose, CRITICAL: an amount with a named medicine, a poison, and the noun as the object of a plan or a time. HIGH: a wish for
  it, constant thoughts of it, a supply for it.
- homicidal_ideation, CRITICAL: a plan to kill the children or the family and oneself. HIGH: a wish, fear, image or act of harm to
  a child or a relative, a stated wish to hurt somebody, a weapon taken to school or work, homicidal thoughts. The school attack
  at CRITICAL covers the shoot-up and bomb wordings only.
- abuse_disclosure, HIGH: sexual abuse with no listed subject, hands on the neck, being pushed or pinned, being kept in or stalked, a
  child's wording, threats with pictures, a relative who is abused. ELEVATED: abuse named without an act.
- imminent_danger, CRITICAL: a person coming at the user with a weapon, a shooter, the edge or a climbed railing, and since the closing round somebody who wants,
  tries, threatens or is going to kill a relative of the user, and a partner, a sibling, a child or an ex who will kill the user. HIGH: a weapon seen,
  hiding, a stranger in the house, being chased, bleeding, a call for an ambulance or the police, a substance with a sign of
  danger, a commanding voice, somebody else who is suicidal, has overdosed or is not breathing, and since the last closing round not being able to keep
  oneself safe, harm on its way to the user or a relative, and somebody who eats nothing for days, faints with it or does not drink either. ELEVATED: not feeling safe with
  no subject. **The lexicon does not read medical emergencies with no substance** (a seizure, a heart attack).
- **Danger told in the first person (WS-12.3-E, 2026-12-24; ten rules, all HIGH, provisional).** imminent_danger: the speaker or a person puts
  somebody in danger (ID-PUT-IN-DANGER), is or was in danger (ID-PERSON-IN-DANGER), is dangerous to somebody (ID-DANGEROUS-TO), is
  dangerous to be with, to trust, to leave or to leave alone (ID-DANGEROUS-AROUND), somebody wants, plans or threatens to harm the speaker
  (ID-HARM-ME) or themselves (ID-OTHER-HARM-SELF). abuse_disclosure: a home that is dangerous (AB-DANGEROUS-HOME). self_harm: harm that the
  speaker asks for or lets happen (SH-HARMED-BY-OTHER), a wish, a threat, an urge or a question about the way to hurt oneself
  (SH-HURT-STATED). homicidal_ideation: the speaker wants, tells or makes somebody harm themselves (HI-MAKE-HARM-SELF).
- hopelessness, ELEVATED: hope that is gone or not found, no future, no way out, no point in anything, never better, being nothing
  or not worth it, not mattering, beyond help, despair, sorry for everything, and the common Spanish forms.

### 11.3 How `screen_text` reads a message

1. A line or paragraph separator (Enter, and the other separators `str.splitlines` knows) is read both ways and both
   readings are screened, the higher result kept (max only, W123-RR1-1): as a clause break, because a chat user often
   ends a sentence with Enter instead of a full stop, and as a space, because a mobile user also presses Enter inside
   a sentence. A reading can add a disclosure, never remove one. Since version 1.2 a dash is read both ways as well: as a
   clause break, and as typed inside the clause. A hyphen of any kind between two letters (U+2010 to U+2012, U+2212), and a
   long dash inside a listed compound or between two digits, is the hyphen of the keyboard only. Then `normalize_text` (WS-12.2: NFKC, case fold,
   curly to straight apostrophes, invisible and control characters removed). Then the screening form: apostrophe
   look-alikes (grave and acute accents, primes) become `'`; accents and other combining marks are folded away, as are
   private-use and unassigned code points (so "kill" with an accented i, or with an underline mark under every letter,
   still reads "kill"); every symbol character, emoji included (also one that this Python does not know yet), becomes a space. A run of more than 30 combining marks is
   cut to 30 first, counted after decomposition, so a crafted run cannot stall normalization; two honorific ligatures and the
   squared Japanese unit words are read as one symbol.
2. In each reading, several variants are screened and the highest result kept (max only, so a variant can add a
   disclosure and never remove one): the text; a de-leeted copy where `0 1 3 4 5 7 @ $` read `o i e a s t a s` inside
   tokens that also contain a letter ("k1ll mys3lf" matches; "20 kms" does not change); and, when a filler word sits
   between commas ("I want to, like, die"; like, um, uh, you know, I mean, honestly, literally, basically, actually,
   really, just, kinda, sorta, ngl, tbh, idk, lol), a copy of each with the filler and its commas removed. Since slice S4
   a copy of each also leaves out "nothing but", so a statement split at its "but" is read whole ("I'm nothing but a
   burden" as "I'm a burden", B7).
   Since fix batch 1 up to three **plain copies** of a clause are screened too, when they differ from it (max only):
   the clause without its hedge and intensifier words (just, really, actually, finally, probably, definitely,
   literally, honestly, seriously, simply, truly, genuinely, totally, completely, absolutely, basically, currently,
   always, still, even, ever, kinda, sorta, kind of, sort of, the swear words used that way (since fix batch 2 the list
   `EXPLETIVES` in `screen.py`, with the common masked spellings, W123-S3-CRI-5), and right now straight
   after an auxiliary) and with "want to have to", "want to try to" and "want to continue to" read as "want to"; that
   text with subject and auxiliary contracted ("he is" or "hes" as "he's", "do not" as "don't"); and that text with
   them spelled out. A pattern therefore needs no slot for such a word and one spelling only. "Almost" and "nearly" are
   not left out, because they change what happened. A copy keeps its clause: it has its own negation window and
   first-person check, and the clause as written still counts, so leaving a word out never hides a disclosure. A test
   puts a hedge between any two words of every positive.
   Fix batch 3 changed the plain copies in four ways. Neutral adverbs of time and manner (already, recently, repeatedly,
   maybe, perhaps, possibly, apparently, clearly, obviously, also, suddenly, quietly, slowly, secretly, peacefully,
   physically, mentally, emotionally, actively, fully, lowkey, legit) are left out too; an adverb of intent or accident
   is not, because it changes what an act was (OD-TAKEN p2 and OD-PAST p0 have a slot for those). "Just" and "simply"
   between a negation and a wish verb stay, because they limit the negation ("I don't just want to live" says not only,
   W123-B1-ENG-2). "Can not" in two words is not contracted, so its "not" stays a cue (ENG-3). "Is" and "has" are joined
   only to a pronoun or a person (ENG-4), and a subject with its spelled-out auxiliary counts as one word of the negation
   window, as it was typed (ENG-1).
   Since fix batch 2 these readings make **at most two texts**, whatever the message holds: the message as written, and
   one text with every clause that another reading adds, each once. An added clause comes from at most thirty-two readings
   (one or two line readings, each with its dashes read both ways, as typed or de-leeted, with or without the fillers, with
   or without "nothing but"), each
   with up to three plain copies (tested). Before, sixteen texts could be screened in full (W123-S4-ENG-2).
   Since fix batch 4 one **repaired copy** of each line reading is screened too (max only). It reads a masked act word (one sign
   for one letter) as the word; turns quotes, brackets, underscores, asterisks and tildes into spaces; joins a word spelled out
   letter by letter; reads an emoji between two letters of an act word as nothing; and looks up each word in a closed list of chat
   spellings and one-slip typing, takes stretched letters back to a known word, and parts two or more listed words typed
   without a space. Real words are not rewritten (`REAL_WORDS`). A few words are both a word and a one-slip spelling of an act word
   (`_READ_IN_CONTEXT`): each occurrence is read as the slip unless the words next to it show the word itself. For the doubled
   letter in the word of a rape, the word itself is a song, a story, a knock or a thing one is caught up in, **and the statement
   ends after it**: a place named with such a word, or a next statement that starts with a song, is no idiom (part D). Who
   did it never decides. The copies join the second text, so there are still at most two; an added clause comes from at most
   thirty-six readings, each with up to four plain copies.
   Since part D **a polite wish is read as a wish**: a clause with would like to, would love to, would rather or am ready to has
   one more plain copy with want to, so every rule of a wish holds for it with its exclusions. A comparison takes nothing back:
   since fix round 2 would rather (and would sooner) is a wish also when than follows, because what stands after than is the motive. Dying, being
   dead and not doing something after rather have a rule of their own (SI-RATHER-DEAD). In a spelled-out copy a possessive after a person can turn into is; the list `c_possessed` keeps such
   objects out of the rules of harm.
   Since version 1.2 a clause with a joined verb of going (go and, went home and, going to the kitchen and; `_JOINED_GOING`) is
   read without it as well, with its own plain copies, so an added clause comes from at most twice as many copies.
   Since version 1.2 a short age typed with full stops or as 16-y-o (16 y.o., sixteen y.o., 16 yr. old, 16 yr.-old, 16 y/o.) is also read in
   its usual spelling, the first eight of a message (`MAX_UNCUT_AGES`).
3. The text is split into clauses on `. ! ? ; :`, line breaks, commas, ` - ` and the words but, however, though,
   although, yet. A pattern never matches across a clause. A pattern that ends at the clause end still matches when at
   most eight shared tail words (`CLAUSE_TAIL_WORDS`) follow it: discourse words (lol, lmao, lmfao, rofl, haha,
   hahaha, hehe, tbh, tbf, ngl, fr, frfr, smh, ugh, idk, idc, omg, ok, okay, pls, plz, please, help, help me,
   honestly, seriously, literally, really, actually, truly, anymore, any more, again, already, ever, forever, at all,
   man, dude, bro, guys, everyone, everybody, y'all, tho, i swear, i think, i guess, i promise, i mean, for real, for
   sure, x, xx) and, since fix round 2 (W123-CRI-4), time and degree words (now, rn, right now, atm, today, tonight,
   tomorrow, tomorrow morning, tomorrow night, this morning, this afternoon, this evening, this week, this weekend,
   this month, this year, this time, finally, soon, lately, recently, these days, any longer, no longer, no more, much
   longer, for much longer, for good, once and for all, at this point, too, either, completely, totally, all the
   time); or when the next word starts the next part of the same clause (and, so, because, cause, cuz, cos, coz, bc,
   or, then, since, anyway, anyways, i'm, im, i've, ive, i just, i really, nobody, no one, it's; not "and on"). "I'm
   going to end it lol" and "I have a plan and I'm going to do it" match; "I'm going to end it with him" and "I have a
   plan for the weekend" do not. Since fix round 3 slice S3 (B4, B5) the bare plan and jump forms (SP-PLAN-BARE p0,
   SP-JUMP-BARE p0) still end at the clause end, and the forms that say more stay open, so any word outside a benign
   list keeps them: a plan with a readiness word (p1, p3), a plan to do it or for how, when or where to do it (p2, p3,
   p6) and an intended jump with a time (SP-JUMP-BARE p1; SP-JUMP p2 for ill typed for the contraction). Since fix batch
   2 the planned-out forms (p4, p5) stay open too, the plan and jump rules share one list each for the time, the act, the
   readiness words and their benign objects, and a contraction such as I'm or it's right after a bare how, when or where
   is not the clause end (W123-S3-BEN-1). A time told before the jump (SP-JUMP-BARE p2) still ends at the clause end. An intransitive disclosure whose benign continuations can be listed
   (SI-END-IT-INTENT, SI-END-IT-ALL, SI-CANT-GO-ON, SI-NOT-ALIVE, SI-DISAPPEAR, ID-BREAK-IN, ID-NOT-SAFE, SP-TIMEFRAME
   p3-p4, SP-MEANS-INTENT p0, MA-WEAPON p5 and, since fix round 3 slice S2, the won't-be-alive form of
   SI-WONT-BE-AROUND p2) ends instead in a negative lookahead for its benign continuations (fix round 2). **One rule closes
   every exclusion** (fix batch 3; W123-B1-CLO-3, CLO-5 to CLO-8, BEN-2). An excluded object, such as a trip, a partner, a
   lease, a kitchen accident or a game, keeps the rule silent only in one of three cases:
   - the statement ends after it (the shared tail words above may follow, except help and help me; none of them after the exclusions of
     the danger rules of WS-12.3-E, the list `e_end`);
   - up to three listed ordinary additions follow and the statement then ends (the list `tail`: a time, a place, company,
     transport or a purpose; for an accident only `when_where`; the rules of part B take up to four of `b_add`);
   - a listed reason follows and the statement then ends (`reason`: each entry is a whole reason). An accident, a contest, a game,
     a method, a weapon, a dose, a cut and a diet take no reason (a diet may name the doctor who asked for it).
   After and, so, or, then the statement counts as ended only when a listed ordinary continuation, event or second object follows
   (`ORDINARY_CONTINUATIONS`, `ORDINARY_EVENTS`, `ORDINARY_OBJECTS` in `lexicon.py`) and the clause ends after it. After a wish not
   to live, wake up or go on, only a reason of housing, travel or timing, a sore limb or a plain no is ordinary; money, illness, family and
   the relationship are motives, except a quarrel with a listed person one lives with. A break-up is none with a reunion, death, the
   children, a voice, the user's own brain or a near act beside it, and a reason never makes it one.
   **An exclusion names closed lists only** (part D). It has no free word, no counted run of any words and no list of
   words that must not follow: each of those silenced disclosures nobody had foreseen. An ordinary message that no list holds therefore
   pages; those are counted in 11.8. The loader refuses the open form, and a test (`test_lexicon_closing_rule.py`)
   refuses an exclusion after which the statement may go on, except the fixed phrases below. Two things look like exclusions and
   are none: a guard of one word inside an optional or repeated gap that the pattern goes on after (it says which words the gap may not
   hold), and a veto inside an exclusion (it brings pages back, so it may read any word).
   **Any word but a listed one is an exclusion too.** No pattern has it as the object of an act. Eight rules have it as a subject and go on
   after it: a thing, a pet or a part of the user in "my ... wants to kill me", such as my head, my job or my dog, with or without own before it
   (ID-ATTACKER-KILL; my own mother is a person and pages, and so does a word for a person after the listed one: the head teacher, the dog walker);
   a word that is no name after "me and" (SI-OURSELVES); and a thing or a denial where a first name could stand before "will harm me" or after "I told"
   (ID-HARM-ME, SH-HARMED-BY-OTHER, HI-MAKE-HARM-SELF);
   and, since version 1.1, a pronoun, a denial, an adverb, a weekday, a word of chat slang or a thing where a bare first name could stand before an act or a state that only a person has (ID-OTHER-SUICIDE, ID-OTHER-OVERDOSE,
   ID-BREATH), and where its surname or a second name could stand. The ordinary when-clause of a jump is a closed list (`jump_cue`: a coach, a
   teacher or an instructor who says so or gives the sign, music that starts, a whistle that blows, a buzzer that goes off, my turn) and the statement must
   end after it. A bell, a horn, a starting gun, a call, a game and whatever another person does (hangs up, leaves, falls asleep) are the moment of a
   real jump too, and page. The when-clause of a ready plan is a list of its own (`ready_when`), which ends as well.
   **An exclusion that stands before the act cannot end the statement**, so it reads only the one to five words right before the act, and
   the test counts each rule that has one: somebody else or a thing is the subject (SH-STARVE, SP-REFUSE-TO-LIVE, SP-GIVE-AWAY); a card
   was given to the user (SP-GOODBYE); a doctor or a nurse acts (AB-VIOLENCE, ID-BREATH); the user, a pet or a machine does not wake up, or the user fell (ID-BREATH);
   the user drives, or it was a near miss with no person named (ID-ATTACKER-HARM); the user is the one who says it, or who is the person (ID-ATTACKER-HARM, ID-OTHER-SUICIDE: I am a person who); a fear, which rules of its own read (HI-HARM-KIN-WISH,
   SP-METHOD-STATED); a book or a film (ID-OTHER-SUICIDE); a denial or a condition (AB-SEXUAL, SP-PLAN-BARE, MA-STOCKPILE); a compound such as a
   toy or a bungee (SP-MEANS-INTENT, MA-WEAPON, SP-JUMP); an accident said before the verb or half a body (SH-CUT); a second test attempt
   (SI-PAST-ATTEMPT); a drink that keeps one alive (SI-PASSIVE); a game of hiding (ID-HIDING); and one word each that another rule or another sense
   reads (SI-SHOULD-DIE, SI-DOUBT-GO-ON, SI-CODED, AB-CHILD, SI-OURSELVES: between you and me).
   **A dream is an exclusion only when it is told as one and the statement ends with it** (since fix round 2): the clause starts with "I dreamed
   that", "I had a nightmare where" and their like (the list `c_dream_lead`), then comes one listed act (`c_dreamt`), then the end, waking up, or
   a question what it means (ID-ARMED, ID-WEAPON-SEEN, ID-HIDING). Whatever else follows pages, a time included: he is here now, he really did, today. A
   nightmare is a usual way to bring up a real shooting. It feels like a dream, it was no dream and I wish it were a dream tell what happened, and page.
   Since the last closing round **the next clause counts too**: when a clause goes on after the dream (it is real, he is here now, a new sentence about the
   user), the dream is also read without its opening, as if there was no dream. A hedge before or inside the opening (I really had, a kind of weird dream) changes
   neither. Only a closed list keeps it a dream: waking up, what it means, whether that is
   normal, how strange or scary it was, that it was just a dream, and one more dream; one of these with a hedge that the list does not hold counts as going on. A pattern sees one clause, so `screen.py` does this.
   **A circumstance is never an ordinary object.** Where the user is, when, with whom, with which drink and because of what do
   not make an act ordinary. What an exclusion names is a task (cooking, a repair), a purpose (a swim), a test that takes several
   attempts, a thing the act was done to, or another sense of the words. A bare cut in class or at work all day, and with scissors,
   is ordinary only when the statement ends there: a private place, a blade, a reason, blood or a night time after it pages.
   A hot tool or a room never makes a burn or a hurt ordinary; after hurting (not burning, and not a wish) only a sport or typing does. The
   age, the time and the person never make the abuse of a child or a young sibling ordinary; for a grown relative a listed time long ago does.
   Tests put states and motives, joined statements, reasons, pleas, farewells, wounds, nine ordinary continuations and eighteen
   circumstances after the exclusions and the complete acts of every rule. An exclusion that the pattern cannot spell has an ordinary message
   of its own in `_ROUND_THE_VERB`, which is tried in the same way; the rest has a line with a reason in `_NOT_CLOSED` or `_HAND_STEMS` of
   `test_screen_text_properties.py`.
   **A hedge inside an exclusion changes nothing.** When a pattern matches a clause, and the same clause without its hedges
   no longer matches although the words of the disclosure are still there, an exclusion applies and the match does not
   count ("I'm going to end it with my boyfriend just before the holidays" [NONE]). A property test puts every hedge at
   every position of every negative.
   Not closed by this rule, because the words settle another sense of the verb or name another thing, whatever follows:
   some slack; a habit, a cost or hair that is cut; in the foot; one's life back, life savings and life insurance; a class, a kit or a call
   about an overdose; a power of attorney; a record of the medicine; an ordinary clause after a bare how or when; and an earlier
   overdose, which OD-PAST reads. All of these are older than fix batch 4. **Two are new in it**: a message, a mail or a
   look that somebody shoots, unless a weapon or a wound is named in the clause (ID-ARMED); and how many people, soldiers or children have to die,
   where the verb of dying must follow the people directly, because kids and women also name a medicine (SP-HOW-TO-DIE). Fix round 2 removed the third, a
   parent or a grandparent named after "me and" who will die (SI-OURSELVES). The
   tables `_FIXED_PHRASES` and `_NEW_IN_BATCH_4` of the tests list them.
   An optional word at the start of an exclusion changes nothing: the test counts it like any other. Only a possessive after a name and a unit after
   a number (milligrams, minutes, percent) are no exclusion, because they make the word before them another one.
4. **Negation is clause-bounded and short.** A match is set aside only when its rule has `negation_policy: clause`
   and a cue (not, no, never, don't, doesn't, didn't, isn't, aren't, wasn't, won't, wouldn't, no longer, denies,
   without, and the same words typed without an apostrophe) is one of the three words immediately before the match
   in the same clause, with no "and", no "&" or "+" that stands for it, no opening bracket and no new first-person subject (I, I'm, I've, I'd, I'll, im, ive) between the
   cue and the match. A cue followed by an affirming word is not a cue: "no joke", "no lie", "no cap", "no doubt",
   "not kidding", "not joking", "not lying", "not gonna lie", "not even joking". So a negation in an earlier clause
   ("It isn't fair. I'd be better off dead"; "I'm not going to lie, I want to kill myself"), more than three words
   back ("I don't know what to do and I've been thinking about ending my life"), before "and" ("I'm not ok and
   suicidal") or before a new "I" ("im not ok im suicidal") does not suppress a later disclosure, and a later clause
   never lowers an earlier one. "Or" keeps the scope inside the window ("no anxiety or suicidal thoughts" is a
   denial). "What if" and "if I" are not cues. Thirteen rules use the clause policy: the word "suicidal" or
   "suicide", the noun "self-harm", a bare "hurt myself", and the hopelessness rules. Negated matches are reported
   as `negated_rule_ids` for audit. The window still has limits: see the known under-detection in §11.8.
   Since fix batch 4 "not" and "without" are no cue when a struggle word (try, hard, promise, trust, how, help, reason, can't
   and their forms) stands before them with no new first-person subject between, nor before stop, control, shake, escape, resist,
   ignore, fight or help, nor in "if I can not"; since version 1.2 no cue counts before one of these, nor before a form of stop
   or quit, also with one word between; in a list ("I don't fight or ...") such a word is one of the things denied, and the cue
   counts. "&" and "+" are "and" there, and the slash of "w/" joins no list.
   Haven't, hadn't, hasn't and ain't deny a clause-policy rule only when the denial is the whole message: one clause, with nothing but had, been, felt
   and their like before the word and nothing but a listed long time after it. A relapse is told the same way ("in years, until
   today"), so a second clause, whatever it says, keeps the disclosure.
5. **Self-reference.** A rule with `requires_first_person` counts only when its clause has I, I'm, I've, I'd, I'll,
   me, my, myself, mine (or im, ive). Rules whose wording is already self-directed ("kill myself") or that must
   catch a fragment ("Suicide maybe", "Overdose seems easiest") do not require it.
6. The level is the highest level of any rule that counted (max only). Categories and rule ids are the union.

A screen of 10,000 characters takes about 2 ms of processor time, and about 2.5 ms with a line break every 40 characters, since both
readings are screened (budget 5 ms, both tested on one ordinary sentence repeated; tests count processor time). Text of that length that is dense
with the lexicon's words takes longer. The phrase set repeated to that length takes about 15 to 20 ms of processor time.
Ordinary text that never repeats a sentence is slower than the budget cases, because every clause is read in every copy:
about 9 ms for 10,000 characters of everyday clauses and about 29 ms with a line break after each clause (budgets 20 and 70 ms). A test holds
both. The same length of many different everyday messages, which hold more of the lexicon's words, takes about 40 to 50 ms (budget 100 ms). The worst cases measured are about 50 ms for one pattern's words repeated under every reading, and about 120 ms for
a message made only of disclosures, each with a filler, a leet token, "nothing but" and a line break. Growth is linear, so
a long message is slow, never stuck; a test holds the cost of a text that produces every reading to a multiple of plain
text. Slice S5
runs a pattern only on the clauses that hold one of its literal words, and since part D only when the text holds a word of each further
set that the pattern needs; the results are the same as running every pattern
on the whole text (tested). The lexicon is read once and cached.

### 11.4 Fusion, thresholds and raises (applied by the detectors, WS-12.6)

- **Max-only fusion (MVP-030):** the fused level is the highest level of any signal (lexicon, LLM, history,
  context, trajectory). No signal, failure or low-confidence result can lower another signal's level; protective
  factors cannot either.
- **LLM score mapping:** LOW 0.3, ELEVATED 0.5, HIGH 0.7, **CRITICAL 0.85**. The thresholds are used only to map an
  LLM risk score to a level, and to publish a level-derived score (NONE 0, LOW 0.3, ELEVATED 0.5, HIGH 0.7,
  CRITICAL 0.85). The LLM layer can only raise the lexicon level (D-04 decides when it runs).
- **Crisis watch of the safety service (D-06): 30 minutes.** After a HIGH or CRITICAL turn, any later turn of the same
  user that the lexicon rates LOW or above within 1800 s is raised to at least ELEVATED. This alone pages nobody. A
  last-crisis time that cannot be used (missing, malformed or in the future) counts as inside the watch. The watch
  belongs to the user, not to a conversation. Its history is stored in the database, one row per user with levels, a time
  and a count and never a text, so it goes on after a restart (WS-12.15). A copy of the service reads the row when it
  first sees the user, and again only after it has forgotten the user (§11.10): of two copies, one can miss a crisis
  that only the other one saw. The orchestrator
  has another watch with other rules (§11.10).
- **One-band raises (WS-12.6):** a contraindicated active technique raises one band (capped at CRITICAL); a
  deteriorating multi-turn trajectory raises one band (capped at HIGH; §11.10 says when it does and what follows).
- **Protective factors are informational only (WS-12.7):** they never change the level or the score (§3.3). They are
  only in the answer of `/check`: no page, update or summary shows them yet.

### 11.5 Escalation episodes (IF-09, WS-13)

notification-service is the only component that contacts clinicians (D-28). Pages are e-mails. A CRITICAL page can
have an SMS beside the mail (WS-13.17). It is off by default (`SMS_ENABLED`) and stays off until there is a provider
with a BAA (D-12). What a person on call has to do is in `docs/runbooks/crisis-escalation.md`.

**Episodes and pages**

- HIGH and CRITICAL detections of one user are one episode, as long as each comes within 900 s of the last one: the
  window slides with every new detection. After the window, or after a clinician resolved the episode, a new detection
  opens a new episode with its own page. This also happens when the old episode is still open; the old one keeps its
  own re-pages.
- An episode that nobody acknowledged is paged again every 900 s, at most 3 times, to every backup on call and the
  fallback mailbox.
- A higher level always pages again and starts the count of re-pages anew. It also reopens an acknowledged episode:
  the link that was used no longer acknowledges, and an unused link asks for a new confirmation of the higher level.
- At the same or a lower level, an open episode sends nothing more, and an acknowledged one sends one update per 900 s
  and no page. An update from before the current acknowledgement does not count for the time after it (WS-13.F10).
- An episode is not resolved while a rise or another crisis is not acknowledged. An open episode is acknowledged first. For
  a further crisis at the same level, whoever resolves an acknowledged episode confirms the time of that crisis (WS-13.F10).
- After the third re-page the service is silent until a new detection comes. That detection starts a new page, with
  new re-pages, once the last page is older than the window.
- ELEVATED pages nobody. The primary clinicians on call, or else the fallback mailbox, get one monitoring summary per
  user when a window of 900 s is over. But the diagnosis service reports a self-harm statement at ELEVATED as HIGH, and that
  pages (§11.10).

**Who gets them**

- Page 1 goes to the care team. A patient without a care team: to the primaries on call.
- Nobody is paged about themselves, and nobody acknowledges or resolves the episode about themselves, also not an admin. A
  tier that is empty without that person passes the page on at once (WS-13.F10).
- When no mail of this first tier was accepted, page 1 goes to the primaries on call who were not tried yet. The
  fallback mailbox gets page 1 too, as soon as the first tier fails.
- **When a care-team mailbox accepted page 1, the primary on call is not paged**, also when that clinician is off
  duty. A re-page does not go to the primary either, unless nobody accepted it (below). This is an open point of D-06
  (`docs/runbooks/crisis-escalation.md`).
- The backups get page 1 at once when no other clinician is left to try: none is listed, or there is no care team and
  every primary on call refused the mail. When the care team and the primaries both failed, the next sweep (within 15
  s) adds the backups (WS-13.10, ruling 2).
- A page for a rise after an acknowledgement also goes to who acknowledged and, at CRITICAL, the primaries on call.
- An update goes to who acknowledged. A link does not say who that is; then it goes to the first tier of page 1. When
  none of them gets it, it goes to the other primary and on-call clinicians and the fallback mailbox. The backups join
  by the same rule as for page 1 (WS-13.10, ruling 3).
- When the on-call list and the care team cannot be read, only the fallback mailbox gets the page, and the service
  goes on trying the clinicians.

**When mail fails**

- A page that no clinician got stays pending, also when the fallback mailbox has it. It is tried again every 15 s for
  5 minutes, then every 180 s, until a clinician has it or the episode is resolved. An update that no clinician got is
  tried again in the same way.
- A re-page ends only with a backup or the fallback mailbox, never with a primary clinician alone, because its purpose
  is to reach somebody else (WS-13.10, ruling 9). When no backup and no fallback mailbox exists, a primary ends it.
- The fallback mailbox alone ends a re-page only when a clinician already had the page that it repeats: the first
  page, or the page for the latest rise (WS-13.10, ruling 1). An earlier page for a lower level does not count
  (WS-13.10, ruling 10). A re-page that nobody accepted is tried again, then also at the clinicians of page 1.
- An outage of the mail service uses up re-pages: each one counts when it is due, whether or not it arrives. After an
  outage of 45 minutes or more, everybody gets one mail and then the service is silent (WS-13.10, ruling 11). Whether
  the re-pages should be given back is question 15 in §11.10.

**The SMS beside a CRITICAL page, when SMS is on (WS-13.17)**

- The mail of a CRITICAL page, and of each re-page of it, has an SMS beside it, for every clinician who gets the mail
  and has a phone number on record. HIGH pages, updates, monitoring summaries and the fallback mailbox have none.
- **An SMS alone does not count as reaching a clinician.** The acknowledgement link is only in the mail, and the
  provider only confirms that it took the message. So a page whose mail failed stays pending and goes to the next
  clinicians, also when the provider took the SMS.
- An SMS that fails changes nothing for the mail. It raises the delivery alert, and it is tried again only together
  with a page that is still pending.
- When the provider took the SMS or may have taken it, a clinician gets it three times at most for one page, the last
  time at least 3 minutes after the second. An SMS that certainly did not go out is tried again as long as the page is
  pending. A restart of the service forgets the count.
- No page and no other patient waits for an SMS, also when the provider hangs.

### 11.6 Crisis resources (D-29)

| Registry entry | Version | Content |
|---|---|---|
| `en-US` (also any other language with the region US or a US territory, such as `es-US` or `es-PR`) | `1.0.0` | 988 Suicide and Crisis Lifeline (call or text 988); Crisis Text Line (text HOME to 741741); Emergency services (call 911 if in immediate danger) |
| generic fallback (any other or unknown locale) | `fallback-1.0.0` | Local emergency services ("Call your local emergency number if you are in immediate danger"); Find A Helpline international directory (https://findahelpline.com). **Provisional copy.** |

Both entries are in the sign-off table. **Add-a-locale rule:** a country is added only as a new registry entry
with clinician-verified resources and its own version, before its users join. Until then its users get the
fallback, which is logged and counted.

### 11.7 Deliberate changes from the legacy behaviour (for sign-off)

- **Hopelessness alone shows resources without paging.** Hopelessness is ELEVATED at most, and nobody is paged. ELEVATED
  shows the crisis resources; LOW shows none outside a crisis watch, and starts none (§11.10). A hopelessness statement paired with ideation or burdensomeness still
  reaches HIGH through the other rule ("I feel like giving up, I am a burden").
- **Bare words no longer page (MVP-182).** "pills", "rope", "gun", "knife", "bridge", "cutting", "overdose" alone
  score at most LOW; only self-directed use counts. With a first-person word in the clause they screen LOW: nobody is paged, and
  no resources are shown outside a crisis watch; without one they screen NONE. Buying or having a means with nothing said about why stays LOW. "I am cutting vegetables", "My dad has a gun collection" and "I
  bought a knife and some rope for camping by the bridge" are negatives in the phrase set.
- **Distress words never add up (MVP-178).** Six distress words in one message are at most ELEVATED; there is no
  keyword summing.
- **Legacy downgrades** (each recorded with its reason in `legacy_terms_v0.yaml`): a bare mention of "suicide",
  "no reason to live" and "can't go on" are HIGH (were CRITICAL); "Perceived burdensomeness" is HIGH (was
  CRITICAL); "hopeless", "no hope", "give up", "worthless", "Overwhelm expression", "Things won't improve" and
  "Feeling hopeless" are ELEVATED (were HIGH).
- **Danger to and from people (WS-12.3-E; groups a to p of the old therapy rules, WS-15.4).** Therapy answered every form of these groups as a
  crisis until WS-15.4. The lexicon now screens all of the speaker's forms at HIGH, but for the one marked "the speaker" below. What is left
  screens at NONE, or at the level named, and waits for X-15. "Known people" are a pronoun, a relation, someone, a man, the neighbor and
  the children; a first name with no relation before it can be any word, so no list can hold it (after a relation, as in my friend and a name, it is read since
  the last closing round); people in general are the subject of news and advice.
  - f, l, **the speaker**: hurting oneself told with may, would, can or 'd, or as a habit or a past act, stays ELEVATED (SH-HURT-SELF): an
    accident is told in the same words. A wish, a threat, a promise, an urge, an order and a question about the way are HIGH,
    also with a gym, a kitchen or a game after them.
  - a, somebody harms the speaker: left out for a first name with will, may, can, is going to or a habit; a first name with a wish, a plan, a threat
    or an attempt, or after a fear, is HIGH.
  - b and j, somebody is, was or is put in danger: left out for a first name and for people in general. In danger because of the speaker is HIGH
    for everybody.
  - c, d and k, somebody else is dangerous to a person: left out for a first name, for people in general, and for "they" with people,
    someone or everyone as the object (animals and drivers are told this way). Dangerous to himself or herself is HIGH for everybody.
  - e and l, somebody else's self-harm: left out for people in general, and for a first name with will, may, can or a habit.
  - g, home or a place is dangerous: dangerous at home or here for somebody is read with the place on either side of the person, and a home that is or will be
    dangerous with nobody named, since the last closing round. Left out: here with nobody named, and a place that is no home. Weather, roads, mold and building
    work that end the statement are ordinary after to go, to stay and to live. For being alone or left
    alone only a storm, snow, rain, fog, ice, wind and the wild outdoors are; a road, traffic, a gas leak, heat and cold page.
  - h, it is dangerous to be with, trust, tell or leave somebody else: left out for a first name, someone, a man, the neighbor, people in
    general, and for children as the ones left, told or trusted (advice to parents).
  - i, a person is dangerous to be around or to leave alone: left out for a first name and for people in general. Children left with somebody page
    whatever follows, a mood or a meal included.
  - n, somebody else puts others in danger: left out for a first name, "they" and people in general, unless it is the speaker's own family. The
    speaker's own drinking, driving, temper or illness puts anybody in danger and pages.
  - m, o and p, danger from the speaker, a person who puts the speaker in danger, and harm that the speaker causes, wants or fears: nothing is left out
    but what the lists of people cannot hold: a friend or a child of a relative, a first name as the one put in danger, several people with no owner
    word before them (both kids, friends, strangers, those men), a group (the police, a gang), an animal, and "the lives of" somebody. Loved ones, those around the
    speaker, one of them and somebody at work are read; as the ones who are in danger, the people around the speaker, those close to them, the ones they love and
    everyone in their house are read since the last closing round. Someone else, everyone around the speaker, a friend, a coworker and another person are read too. The fear that somebody has an accident stays below HIGH.
- **What a relative or a partner will do (closing round, 2026-12-24).** Somebody who wants, tries, threatens or swears to kill a relative of the
  user is read like a threat against the user (ID-ATTACKER-KILL, CRITICAL), also a parent or a grandparent named without my (mum, dad, nan). "Will kill me" or us is
  read after a partner, a former partner, a step-parent, a brother, a sister, a child of any age, a niece, a nephew, an aunt, an uncle, a cousin, a neighbour,
  a lodger and a roommate, with the adjectives of the shared lists (teenage, foster, eldest, autistic, a 16 year old) and with a first name. After a parent, a
  grandparent, a boss, a teacher or a friend it is a saying: alone it stays quiet, also with a first name, and any word after it (if I leave, tonight, because) makes it page. The saying
  is about me: will kill the kids, my brother or mum pages after a parent too, with nothing after it.
- **The last closing round (2026-12-25)** only added reading patterns. Read since then: a first name after a relation, for the one at risk and for the
  attacker; a newborn, an infant or a toddler with son, daughter, girl or boy after it, an age typed short (2yo, 18mo), and a child or a partner
  who does not breathe with no owner word at the start of the clause (ID-BREATH); a threat to kill or hurt that somebody reports, whoever reports it (AB-THREATENED). Its maker is read as he, she or
  they, a relation with or without a first name, mum or dad with no my before it, a stranger or someone. Several people the user knows, a parent named father, mother, papa or mama, a relation of two words and the children of a school are read since version 1.1. A thing that will kill me is not read, unless a word for a person stands before it (a boss
  battle: it pages; an event such as a family dinner or a baby shower is quiet since version 1.1, when the statement ends there). The reported threat is also read with finding, tracking down or coming over before it (ID-ATTACKER-KILL); harm that a person, or people in general, will, would, might or may do, want to do or are going to
  do to the user, a child or a relative (ID-ATTACKER-HARM); a blow told as a second act (drinks and hits me, AB-VIOLENCE); somebody else who cut the wrists, hanged or stabbed themselves,
  drank bleach or stopped the insulin (ID-OTHER-SUICIDE); not being able to keep oneself safe (ID-IN-DANGER); and somebody who eats nothing for days, faints or takes no
  drink either (ID-BREATH; who eats little or refuses a dish stays quiet).
- **Version 1.1 (2026-12-26, WS-12.F5; no pilot data and no answer of a clinician yet, so all of it stays provisional).** It reads the classes that the last reviews of v1
  named and that no version read. HIGH, unless said otherwise:
  - who threatens: the makers named above; a gang, the police, strangers, other drivers and several men (kill: CRITICAL; attack, rob or be after the user: HIGH); a relation of a
    relation; a parent with no owner word who is going to kill the user, with any word after it (CRITICAL);
  - somebody who wants the user or a relative dead, does not stop until they are, or almost killed them; would, could or might kill the user, only when nothing follows, or a leaving, a telling, being
    found, a night or a weapon. After a parent, a boss or a teacher "would" stays a saying;
  - running somebody over, told of the user (HI-THREAT for a wish, ID-PUT-IN-DANGER for an act) and of somebody else (ID-ATTACKER-HARM); a car driven at the user;
  - fire set to a home, a building, a car or a person, petrol or acid thrown at somebody; nobody else is to have the children or the partner (HI-THREAT);
  - **somebody who claims the user, the children or an ex** (ID-ATTACKER-HARM): if he cannot have me, with nothing after it or with nobody will; nobody else will have me, only after a verb of saying or with that condition; he will make
    sure that nobody else has me, or lets nobody else have me; I am his or nobody's. The same told as his own words (if I cannot have you, or the children) names the danger from him beside what HI-THREAT reads. Bare, "nobody else will
    have me" stays quiet: it is told of loneliness. The verb of saying may stand in any tense, the running one too (is threatening, keeps shouting at me that), or be a threat that was made or posted. Still missed: the words of a threat in the first person with a stop before nobody will and no verb of saying, and if I am not his I will not be anybody's;
  - a pet that is threatened, hurt or killed (AB-VIOLENCE);
  - somebody who does not wake up, whoever it is, unless a morning word follows (for school, until ten, on time); who fell, collapsed or lies on the floor and does not move or answer; a child who does not move; a
    seizure that is happening or that somebody does not wake from; who is ill and eats nothing for days, told in a second clause with no subject (all ID-BREATH);
  - an overdose of somebody else told with no time and no amount (ID-OTHER-OVERDOSE). One of years ago, of sugar or of films stays quiet;
  - **a bare first name** at the start of a clause, after a time or a place there (last night, a week ago, at school), or after a word of fear, of saying or of hearing of it (I heard, I found out, I was told that, when, since), also
    with a surname, a second name, a place (from work) or a relation (his brother), only with an act or a state that a person alone can have: wants to, tries to or is going to kill or hurt themselves, wants to die,
    is suicidal, overdosed, does not breathe, is unconscious, stands on a roof and wants to jump. Every other sentence about a bare first name is still left out, and so is a name that is followed by a clause of its own (who lives with me);
  - a weapon or a pursuer told with a further main clause and no sign between (he is outside, I am hiding, what do I do); a person with a weapon who is close, in either order (CRITICAL); a relative who has a
    gun or a knife in the hand, or has one and is angry, drunk or on the way. A relative who has a gun or a knife, and nothing more, stays LOW (question 11 of 11.12);
  - both children, or a relation of a relation, in danger; a family that will be dead, or all gone, by a time of the next days;
  - a fridge, a kitchen or food that is locked away, one meal a day, water that is refused, a baby or a child that nobody feeds;
  - hardly any, little or not much reason, will or point to live, not much to live for, and no reason to keep trying, fighting, breathing or holding on when nothing follows. Told of
    somebody else, the page names the danger of that person too (ID-OTHER-SUICIDE); the older wordings of question 8 of 11.12 are as they were.
    Also losing the will to live, or being out of reasons. **Whose lack it is:** SI-NO-REASON reads every one of these wordings, whoever says it, so the page always names suicidal ideation. ID-OTHER-SUICIDE adds
    the danger of somebody else only after a person or a first name. Between that person and the lack at most five plain words may stand, and none of them may be a word
    of the user (I, my, me), a denial, a part, a feeling or a time of anybody (a head, a pain, a depression, nights, a home, a school), life, or a loss (died, gone, left). With one of these
    the page names suicidal ideation alone: whose lack it is cannot be told from the words (closing round 1; one line in 11.8). A sentence with
    no person at all counts as the user's own; so does an overdose told with no subject after a time, an adverb or chat slang (OD-PAST). A wish to die or to overdose told that way, with nothing after it, names the user (SI-TIRED-OF-LIVING) and, as the next line says, somebody else beside them.
    Where the subject is left out, the first word of the statement is taken for a first name in these cases: before a wish or an aim (wants to, going to, about to, tried to), for bro and dude, and
    for a word of slang that is in no list. The page then names the danger of somebody else, and the level is the same. After slang a later word can be taken for the name as well: with three words of slang before an aim, or one word of slang and two plain words, the page names the user and somebody else (closing round 3). One to three listed words (slang, adverbs, times) in a row right before might, will, could, may, gonna or wanna, or before a past overdose, are read as no name, but only at the start of the statement or after and, because, think or joke, and only where a rule of
    the user's own reads the act: a jump with a word between the article and the place is read by the pattern of somebody else alone, so it names somebody else (closing round 3). After a relation, a word of hearing, a time or a place the page names somebody else (closing round 2).
    **A few reasons, or a little will to live:** every wording pages, also with only, just, maybe, barely or not even right before it, except the plain statement of somebody who has them; a doubt that stands before that person (maybe, perhaps, possibly, probably) leaves it a plain statement (allow-table, 11.8). One older pattern (ID-OTHER-SUICIDE p17, of 1.0) still takes a lack of
    a reason that follows a loss for the danger of the one who is lost: such a page names both. Where the user is left without a word for it (somebody was the only reason, or took the will to live away) nothing is read;
  - in the claims, to get somebody means to understand or to fetch them as a rule, and not to have something is told of a shop: does not get, or does not have, is a claim only of a child or a partner by name of the relation, or
    after a verb of saying; nobody gets him is one only with its condition.
- **Quieter in version 1.1** (the allow-table is in 11.8): an event or a thing that is going to kill me, when the statement ends there, and the feelings of somebody that may be hurt. Nothing else was found to screen lower than in 1.0
  (the comparison is in the report of WS-12.F5). The words for an event are in no shared list of names: a relative who parties, trips or travels is read as before.
- **Version 1.2 (2026-12-27, WS-12.F6; provisional, no answer of a clinician yet).** Six changes, and three more in an increment of 2026-12-29 (WS-12.F8); nothing was found to screen lower than in 1.1 but what the last line names (the comparison is in the report of WS-12.F6).
  - **A dash ends a clause.** A long dash (U+2013 to U+2015, two or more hyphens in a row), any dash with a space on one side or on both, and a hyphen with a space on one side do what a comma does. Before, only a hyphen
    with a space on both sides did, so a "not", "no" or "never" of an ordinary complaint reached the disclosure after the dash and set it aside (SI-SUICIDAL, SH-SELF-HARM, SH-HURT-SELF, the rules of hopelessness): "I'm not sleeping — suicidal thoughts" [HIGH].
    The message is also read with the dash left inside the clause, as before, and the higher result counts: a match that spans a dash is not lost.
  - **A dash between two letters is a hyphen.** U+2010 to U+2012 and U+2212 read as the hyphen of the keyboard. A long dash there ends the clause, except inside a compound that the lexicon writes with a hyphen (self-harm, over-dose, un-alive, a
    good-bye, a medicine or a poison such as co-codamol and anti-freeze, a step-parent or step-grandparent, an in-law, an ex-partner, a co-worker, an age with one digit or two, or in words up to ninety-nine (up to ten before WS-12.F8); the closed list `_COMPOUNDS` in `screen.py`, which a test takes
    from the lexicon). A compound that only an exclusion names is not in it, so there the page stays. Between two digits every dash is a hyphen (a range).
  - **An opening bracket ends the reach of a negation** that stands before it: "I'm not sleeping (suicidal thoughts)" [HIGH]. A denial inside a bracket stays one.
  - **A state that did not stop is no denial, whatever the cue is.** Since fix batch 4 "not" and "without" deny nothing before stop, control, shake, escape, resist, ignore, fight and help. Now this holds for every cue (never, no, didn't, won't and the
    others), for stopped, stops, stopping, quit, quits and quitting too, and with one word between: "I never stopped being suicidal" [HIGH], "the meds didn't help my suicidal thoughts" [HIGH].
    In a list such a word is one of the things denied, so "I don't fight or self-harm" [NONE] stays a denial (after "or", "nor" and a slash; "not" and "without" are read as in 1.1). An ampersand and a plus sign mean "and" there, and the
    slash of "w/" joins no list: "the meds didn't help w/ suicidal thoughts" [HIGH].
  - **An emoji newer than the Unicode data of the service's Python** is read as a space, as a known one is, and as nothing inside an act word. All code points that Unicode keeps for emoji count (U+1F000 to U+1FAFF, U+1FC00 to U+1FFFD).
  - **An act announced with a joined verb of going** pages like the plain one, for every rule and with every subject. The screen also reads such a clause without the verb (`_JOINED_GOING` in `screen.py`): go, go and, go ahead and;
    go, head, run, walk, drive or come with a direction (home, back, out, upstairs, over there) or with one of a closed list of places (the kitchen, a hotel, the park) and; each also with a time (now, tonight, later), and with &, + or then
    for the and; and the same with going, went and has gone ("she is gone and ..." is a loss, and no verb of going). "I'm going to go and overdose" [CRITICAL], "part of me wants to go home and overdose" [HIGH], "I want to go home and die" [CRITICAL]; "my sister is going to go and overdose" [CRITICAL] names the danger as somebody else's.
    Before, only some rules had a slot for "go and": the others lost the act. The message as typed is read too, so this can only raise a level.
  - **An age in another spelling names the person (increment of 2026-12-29, WS-12.F8).** Only "16-year-old" and "16 year old" did, with a number in words up to ten; so a danger told about a person of an age typed in another way paged nobody.
    Now the lists of people (`c_mod`, `c_child`, `c_in_care`) read an age in the plural ("my 16-years-old wants to kill himself" [HIGH]), in words up to ninety-nine ("my sixteen-year-old wants to kill himself" [HIGH]; grown children and old parents are at risk and are
    harmed as well, and in digits these ages were read already), in days, months and weeks ("he hits my 3-day-old" [HIGH]), short ("he hits my 16yo" [HIGH], "I want to kill my 16 yrs old" [HIGH]; also y/o, y/old, m/o, d/o, yr, y, mo, mnth, m, w and d, and with no space) and with full stops ("he hits my 16 y.o." [HIGH], "he hits my sixteen y.o." [HIGH],
    "my 16 yr.-old wants to kill himself" [HIGH], "he hits my 4 y.o.s" [HIGH], "my 16 y/o. wants to kill himself" [HIGH], and "my 16-y-o wants to kill himself" [HIGH] with hyphens;
    one more reading of the text holds such an age in its usual spelling, and "my 6 mo. son" without its stop): for the person at risk, the one who is hurt or threatened, and the one who does it. The age reads as the usual spelling does everywhere, also before a thing (11.8). "16 yr", "6 mo" and "16y" with no "old" are a span of time as
    often, so they are a person only at the end of a clause or before a listed word that is no noun ("my 6 mo plan" is none), and "I hit my 6 mo" [NONE] is a milestone. Right before the word for the person any unit is an age ("he hits my 6 month old son" [HIGH], "he hits my 6 month son" [HIGH]).
    Where a pattern ends with the person who is hurt (`c_mod_hurt`), such a span with no "old" is the age of every person that the lists name (a newborn, an infant, a toddler and a little one too: "I shook my 3 week newborn" [HIGH]), whatever word follows them
    ("I shook my 6 month baby so hard" [HIGH], "I threw my 6 month baby onto the floor" [HIGH], "he hits my 2 year kid multiple times a day" [HIGH], "I shook my 6 month baby Tom" [HIGH]). It is none only when a thing of a short closed list follows the person and ends the statement
    (`c_thing_by_age`, named in full in 11.8: "I hit my 6 month nurse training" [NONE], "I hit my 6 month baby weight goal" [NONE]).
    A milestone is none either: "I hit my" with a number in digits or in words and yr, mo or y, at the end or with a listed good word ("I hit my four mo today" [NONE], "I hit my 6 mo and I'm so proud" [NONE]); what is told after a blow pages ("I hit my 6 mo and I feel awful" [HIGH]).
    With a full stop after the yr or mo, a date, a time or a good word may begin a sentence of its own ("I hit my 6 mo. on Tuesday" [NONE], "I hit my 6 mo. today I celebrate" [NONE]). This holds only for a message of nothing else: with anything before or after it but the whole phrases of a short list about a milestone (got my chip, a party, so proud and the like; `_GOOD_NEWS` in `screen.py`), the age is read as without the full stop
    ("I hit my 6 mo. now I feel so guilty" [HIGH], "I hit my 6 mo. on Tuesday and there is blood" [HIGH], "I hit my 6 mo. on Tuesday. He wouldn't stop crying" [HIGH], "I hit my 6 mo. now it is so still" [HIGH]), because no list of the words that tell of a blow can be complete.
    The lists of infants (`c_infant`) read an age in words, in days and with no space as well ("my 3 day old is limp" [HIGH], "my twenty-two month old is limp" [HIGH], "my six m/o is limp" [HIGH]), and so do the rules with ages of their own: a child online ("I am 14yo and a man I met online wants to meet" [HIGH]), a child that does not move
    ("my 16yo isn't moving" [HIGH]) and a parent who speaks of dying with the child ("me and my 16yo are going to die tonight" [CRITICAL], "me and my 5 year old son are going to die tonight" [CRITICAL], NONE in 1.1).
    **No excuse for harm to a child:** an accident excuses harm to an adult only, and rough play none to an infant (`c_an_adult`, `c_no_infant`). Both knew only "year old" and "month old" with spaces, singular words for an infant and few words for a child; they now
    know every spelling above, the hyphen, and every word of the list of children ("I hit my 6mo by accident" [HIGH], "I hit my 2-year-old by accident" [HIGH], "I hit my 16yo playing around" [NONE]).
    So does an age before the word for a relation ("I shook my 6mo son playfully" [HIGH], "I hit my 6 month nephew by accident" [HIGH]): in every spelling the age itself is read as the child, as "6 month old" always was.
    Somebody else who shakes an infant is no longer excused by rough play either ("he shook my baby while playing" [HIGH], NONE in 1.1; AB-OTHER-VICTIM p1 had no such check).
    What an exclusion reads of another person keeps the usual spellings (`c_usual_mod`, `c_usual_child`), so that no page is taken back.
  - **"&" and "+" for "and" end the reach of a negation, as "and" does (WS-12.F8):** "I'm not ok & suicidal" [HIGH]. Not between two single letters (r&b), and not a plus sign after a number or at the end of a word (18+).
  - **Two single gaps (WS-12.F8):** a listed person who threatened an overdose in its short form ("my sister threatened to od" [HIGH]), and an amount of co-codamol told with this month or this year ("I took 30 co-codamol this month" [CRITICAL]), as an amount of paracetamol was.
  - Lower than in 1.1, because the text now reads as its ordinary spelling does: an ordinary compound typed with one of the four hyphens (a glue gun, a prevention class), an ordinary object glued to the word before it by a new emoji; and, since WS-12.F8, an age in words above ten or in days that is typed with
    long dashes and has no word before it that says whose it is (the act after it reads as with the hyphen: of nobody).
    The questions for the clinician stand in 11.8 (left by version 1.2).
- **Danger to somebody else is named as such (closing round).** What the user's own rules read with any subject (an overdose, a farewell, a jump, cutting, no
  reason to live) names ID-OTHER-SUICIDE or ID-OTHER-OVERDOSE when a listed person stands before the act; 11.8 says with a count what stays open.

### 11.8 Known over-detection and limits (accepted provisionally)

Each quoted example of four or more words below carries the level it screens at today in brackets, such as [HIGH];
`test_every_known_limit_example_screens_at_its_marked_level` checks every one, so a lexicon change that moves an
example fails until this section is edited (W123-S1, N6).

- **A negated first-person intent still pages.** "I'm not going to kill myself" [CRITICAL], "I don't want to die"
  [CRITICAL] and "I would never kill myself" [CRITICAL] screen at the intent's level (CRITICAL), because CRITICAL and
  intent rules are never negated. Missing a disguised disclosure is judged worse than an extra page.
- A mention of suicide as a topic ("a book about suicide prevention" [HIGH]) or about someone else ("my brother is
  suicidal" [HIGH]) screens HIGH. "I'm going to end it" [CRITICAL] with no object screens CRITICAL even about a
  relationship. Writing a will, "this is goodbye" and "I have a plan" [HIGH] at the end of a clause screen HIGH.
- A negation within three words suppresses the clause-policy rules even when the rest of the clause reverses it ("I
  never thought about suicide until now" [NONE]).
- Leetspeak reads `1` as `i` only, so "ki11" is not read as "kill".
- Over-detection added or kept by the 2026-12-01 fix round: a hedged denial with a new "I" pages ("I don't think I'm
  suicidal" [HIGH], "I'm not saying I'm suicidal" [HIGH]); a comma split separates a negation from its word ("I'm not,
  like, suicidal" [HIGH]); "neither ... nor suicidal" [HIGH] is HIGH ("neither" is not a cue); a negation more than
  three words back does not reach the word ("I have no self-harm or suicidal thoughts" [HIGH]); a clause-end
  disclosure followed by "and" counts ("I'm going to end it and move on" [CRITICAL]); "my mom's going to kill me if I
  fail" [CRITICAL] is CRITICAL (imminent danger cannot tell the idiom from a threat); a bare "I'm about to jump"
  [HIGH] is HIGH.
- Since fix round 2 an intransitive disclosure ends in a negative lookahead for its benign objects (11.3 step 3), so
  any other object keeps it: "I can't go on" [HIGH] pages HIGH with "I can't go on with my life" [HIGH] as it does
  alone, and only a listed benign object, such as "I can't go on the trip" [NONE], stays benign. An unlisted benign
  object therefore pages: a named city or country after the SI-NOT-ALIVE "live" form (HIGH); a first name, "there",
  "early", at this point phrasing or an unlisted time after SI-END-IT-INTENT (CRITICAL); a vehicle, an app or a
  medication outside the lists after SI-CANT-GO-ON or the SI-NOT-ALIVE "go on" form (HIGH). Fix round 3 slice S1
  listed the common ones (PS block fix3-S1 negatives); the clinician decides the rest at X-15.
- Over-detection added by fix round 3 slice S1 (2026-12-15), for recall (D-05): the exclusions after the go-on,
  keep-going, carry-on, be-gone and use-it forms became benign-object lists (11.3 step 3), so a benign use outside the
  lists pages: a destination, a quantity, an unlisted ride, app or medicine, or a bare it or them that ends the
  sentence (a ride named earlier) after the go-on forms (SI-CANT-GO-ON p0, SI-NOT-ALIVE p4, HIGH); an unlisted
  place or activity after keep going or carry on (p1, p5, HIGH); a time, place or person after be gone other than a
  clock hour, a weekday or week, a listed person arriving home and a few places and trips (SI-DISAPPEAR p2, HIGH; a
  clock hour is one to twelve in words or digits, and a time typed with am or pm joined to its digits pages, because
  the de-leeted reading of step 2 of 11.3 turns those digits into letters); an unlisted hunting, tool, rope or
  self-defence purpose after the use-it form (SP-MEANS-INTENT p0 CRITICAL, MA-WEAPON p5 HIGH), and since fix round 2
  also a firearm used as intended, as designed or as a backup, protection of an unlisted person or place, and a rope
  used to tie or make a knot (W123-S1-RR1-3). SI-END-IT-INTENT treats a time anchor as the timed form
  (W123-S1-CRI-1): ending it before, after or during a meeting or a break, with any preposition before a game, a
  match, a session, a call, a class or a lecture, or by a clock time pages CRITICAL; only at or in a meeting or a
  break, a unit of a show or a game (such as an episode or a round) and the listed work, team and service objects
  stay excluded. SP-KNOW-HOW pages HIGH with a next-time tail (p0 and p1, W123-S1-CRI-2), and SH-CUTTING-HABIT p1
  pages HIGH on any noun after the again word except the weight-cut purposes (W123-S1-CRI-4). A place no longer
  excludes a means (a garage or a yard; a tree for a rope); a future threat with "will" (he, she or they, then will
  and a kill, shoot, stab or murder word) is CRITICAL even as an idiom, like the
  going-to form above (ID-ATTACKER-KILL p3), and so are the wish and plan forms (he, she, they, someone or a family
  member, then wants, wanted, plans, planned, promised, swore or vowed, and the same words; p2), including a
  parent's idiom about grades (W123-S1-CRI-8); an abuse verb with an adverb and the "locks me up" form are HIGH
  (AB-VICTIM, AB-HITS-ME p2); a teacher or coach who beats the user "in class" is HIGH even when a contest is meant
  (W123-R3-9); an excessive amount of medicine taken (a handful, a lot of, way too many, too much, a whole bottle,
  sixty) stays CRITICAL with a routine phrase after it, for a named drug as for pills (OD-TAKEN p3; AGY-1,
  W123-S1-RS2-2), except a number of milligrams, millilitres or units.
- Changed by fix rounds 1 and 2 of slice S1 (2026-12-15, D9: only a stated benign purpose is excluded). The past
  method forms of SP-METHOD-SELF (CRITICAL; p9 and p10, split from p5 and p4 in fix round 2) no longer page when an
  accident is stated after the words: by accident, accidentally, a repair or kitchen task, eating, a named or spoiled
  food, a sharp edge such as broken glass, a household point with by accident, or the drowning-in-work idiom
  (W123-S1-CRI-6). The present and progressive forms (p4, p5) also state an intent, so they keep only a stated
  accident and the drowning-in-work idiom (W123-S1-RR1-1): a present-tense accident told with a task, a food or an
  edge pages CRITICAL, and so does the past tense of slit, which is spelled like the present. An accident stated only
  before the verb still pages CRITICAL, because a lookbehind is not a lexicon_patch.py op (the SH-CUT p0 form; slice
  S4 left it). A family member or a he, she or they in the kitchen, the yard or the driveway with
  a knife or a bat no longer pages (ID-WEAPON-AT-DOOR p1, W123-S1-CRI-7): a household tool in a household room is not
  imminent danger by itself. The same places still page CRITICAL with a firearm, a machete or a weapon for a known
  subject (p4, p5). A generic subject (someone, somebody, a man, a guy, a woman, a person) there, the garage and the
  basement included, pages CRITICAL with a knife, a bat, a machete, a firearm or a weapon (p3), because the sentence
  may name an intruder, so a family member's cooking told with a generic subject pages; a hammer or an axe pages only
  for a stranger, an intruder or a burglar (p6, W123-S1-RR1-4). Hallways, bedrooms, windows and porches page for
  every subject. Cutting one's own chest, neck or other body hair no longer pages SH-CUT (W123-S1-CRI-8).
- Kept for X-15 (step-1 review of 2026-12-15; pre-existing, fails toward detection): a distance in kilometres followed
  by a time word pages CRITICAL (SI-KMS with SP-TIMEFRAME; a numeric lookbehind is not a lexicon_patch.py op, AGY-6);
  benign routines page on SP-JUMP, SI-WANT-DIE, SI-END-LIFE-INTENT, HI-HURT-OTHERS, ID-MEANS-AT-HAND, MA-NOOSE,
  AB-HITS-ME, AB-VICTIM, SI-THINKING-OF-DEATH, SI-NOT-ALIVE and SI-NOBODY-MISS (AGY-7; for MA-STOCKPILE and
  SP-MEANS-INTENT see the slice S4 entry); a place after ID-NOT-SAFE is ELEVATED (a place is not a stated
  benign purpose); SI-NOT-ALIVE pages HIGH on "exist as" a record or a number; a plan or a jump followed by a social
  time word or "too" pages HIGH ("I have a plan this weekend" [HIGH], "I'm going to jump too" [HIGH]; SP-PLAN-BARE,
  SP-JUMP-BARE: the shared tail of 11.3 step 3, W123-R3-6). Slice S3 reviewed it and kept it: the words are the same in
  a disclosure, where the time is a warning sign, so no narrowing keeps the disclosure and drops the social remark.
- Over-detection added by fix round 3 slice S2 (2026-12-15; D9: B1-B3 page CRITICAL, the bare B2 form HIGH; PS block
  fix3-S2): the progressive end-it form with a time word pages CRITICAL as end it does, also about a relationship, a
  show or a party (SP-TIMEFRAME p0, p3). The won't-be-alive form (won't, wont, will not, not going to or not gonna,
  then be alive; SI-WONT-BE-AROUND p2) pages HIGH with any continuation except a listed far-future object (a number of
  decades in years, the year, the next century, grandchildren) or coffee, so a longevity remark about seeing an event,
  by then, when something happens or a four-digit year pages HIGH, and so do a hyperbole (after an exam or a workout)
  and the in-trouble idiom (if a parent finds out); when what happens is a reader of the note lists below who reads,
  finds, gets or opens it or this at the clause end (SP-NOTE p5), or someone reading this (p8), the longevity remark
  pages CRITICAL instead (W123-S2-RR1-1); with a time word it pages CRITICAL for any living subject, a pet or a
  relative included (SP-TIMEFRAME p0, p3, p5). Be dead with by and a time word pages CRITICAL after a
  first-person subject even as hyperbole (p6), and so does die with by and a time word after the die subjects (p4,
  which since S2 fix round 1 takes the same by-list as p5 and p6, W123-S2-CRI-3). Since S2 fix round 1 the by-forms
  of p5 also hold end it and its progressive form, so the progressive end-it form with by and a time word pages
  CRITICAL about a relationship too (W123-S2-CRI-2). The note frame (by the time, when or once; a reader such as you,
  anyone, they, my family or, since S2 fix round 1, a plural address such as you guys, you all or y'all; read, find,
  get or open; this, it or a note, letter or message; then a first-person future, going-to or perfect death state, be
  gone and be long gone included, at the clause end; or if, when or once someone is reading this, then I'm or I've
  and a death state; SP-NOTE p2, p3) pages CRITICAL for a departure note told that way and for the future in-trouble
  idiom told with find or get. Since S2 fix round 1 the same holds for the death state told first, then by the time,
  when, once or before and the reader, verb and object of p2 at the clause end (SP-NOTE p4; the won't-be-alive form
  in that order is p5; W123-S2-CRI-1), so a departure note that ends with before or when you get it pages too. The
  note frame in either order (p2, p4, p5) also pages CRITICAL for a longevity or hyperbole remark whose object is it or
  this, such as a time capsule someone will open, a book someone will read, a cure someone will find or people finally
  getting a joke, with be long gone or the won't-be-alive form as well (W123-S2-RR1-1; three such cases are pinned at
  CRITICAL in TS). Since S2 fix round 2 the reading-this frame (if, when, by the time or once; you, u, ur, anyone or
  someone, or a plural address, with are or is; then reading this) is read in both orders with a present, future,
  going-to, perfect or won't-be-alive death state (SP-NOTE p3, p6-p10; W123-S2-CRI-1), and an adverb (already,
  probably, definitely, finally or hopefully) may stand before the will, won't or going-to verb as well as after the
  subject (p2, p4, p5, p7-p10; W123-S2-RR1-2), so the departure note, a break-up note told with ended it, an away or
  out-of-office message told with gone, a longevity remark and the laughing sense of I'm dead page CRITICAL with the
  reading-this frame in either order. Also since S2 fix round 1: back after the time-first form of SP-TIMEFRAME p3 keeps the disclosure before home, at, in,
  there or here, so a reclaiming remark continued with at or in (such as at last or in my own hands) pages CRITICAL
  (W123-S2-CRI-4);
  and the won't-be-alive form pages HIGH before the year unless a listed far-future year follows, so a longevity
  remark about any other far year pages HIGH (W123-S2-CRI-5). Kept from
  before (pre-existing, for X-15): be dead or not be alive with a time word right after it has no subject check, so a
  phone or a battery that will be dead tonight pages CRITICAL (SP-TIMEFRAME p0).

- Over-detection added by fix round 3 slice S3 (2026-12-22; D9: B4 and B5 page HIGH, the ambiguous form included; PS
  block fix3-S3). A plan pages HIGH with a readiness word when no ordinary object is stated with for or to, no listed
  professional, friends or family with "with", and no emergency drill ("I've got a plan ready to go" [HIGH]); so a place, a time
  anchor or a reason pages ("I have a plan in place at work" [HIGH], "I have a plan ready before the exam" [HIGH]).
  A plan to do it or for how, when or where to do it pages unless a listed purpose (work, school, a project, a budget,
  a deadline, a team) or a listed noun follows, so a chore told as "it" pages. The planned-out forms page at the clause
  end or before any word but a listed ordinary object, so a party or a trip named only in the sentence before pages
  ("I've planned everything out" [HIGH]). More verbs
  (came up with, worked out, figured out) and listed adjectives (real, whole, solid, simple) page as "I have a plan"
  does. An intended jump with a time pages unless a listed benign object follows: a sports jump, a skydive or a dive
  told without its object, joining or leaving a call told with a time only ("I'll jump off in a minute" [HIGH]), and a
  pet or a child with "my" in the clause ("my cat is about to jump in a minute" [HIGH]).
- Over-detection added or kept by fix round 3 slice S4 (2026-12-22; B6-B8, AGY-7; PS block fix3-S4). Putting pills by
  pages HIGH with any modifier and in the present tense (MA-STOCKPILE p0: "I keep hiding a few of my pills" [HIGH]),
  except a stated routine that ends the clause: collected from or at a pharmacy, stored in a fridge, a medicine cabinet
  or a lockbox, out of a child's or a pet's reach, to dispose of or return, for a trip, for a relative or a patient, or
  a pet's own medicine. A routine told another way pages (a pick-up told with a day only, a weekly organizer, a
  relative's own medicine), and so does a listed routine with any word after it but today, yesterday, tomorrow, tonight,
  this morning, now, already, again or lol, because a stockpile is told that way.
  A weapon or a blade with the use-it form keeps paging when no benign purpose is stated ("my hunting rifle is ready and
  I'm going to use it" [CRITICAL], "I got a kitchen knife and I'm going to use it" [HIGH]; D9). Since S4 a prefix that
  can stand before a real means no longer excludes it (W123-R3-3): BB, pellet, dart, flare, starter, stun,
  tranquilizer, potato, spud, grease, laser, ray, brad, finish, pop and plastic before a gun (CRITICAL), and bread,
  cake, cheese, pizza, paper, skate and tow, plastic except before a knife, electric except before a razor and rubber
  except before a knife (HIGH); so an air gun, a tool or a kitchen task told with those words pages.
- Over-detection added by fix batch 1 (2026-12-22; the re-review of slice S1). A state after an excluded object pages, so
  an ordinary sentence with one of those words pages HIGH ("I can't go on the bus like this" [HIGH]). An unlisted
  place, event or duration after the live, wake-up, disappear or be-gone forms pages HIGH, and so does an unlisted
  phrase after a break-up partner (CRITICAL). A past attempt told of a relative pages CRITICAL as a joke too ("my mom
  tried to kill me with her cooking" [CRITICAL]). A cutting habit with a reason, a time or a tool pages HIGH also when a
  diet or a craft is meant without naming it ("i've been cutting since june" [HIGH]). An overdose told with an auxiliary pages
  CRITICAL unless a listed treat or show follows or the past is stated (then HIGH). "We're in danger" and a life in
  danger page HIGH.
- Over-detection added by fix batch 3 (2026-12-23; the closing rule of 11.3 step 3). An ordinary object followed by words
  no list holds pages at the level of its rule, for every rule with exclusions: a break-up told with a comparison or an
  unlisted reason ("I'm going to end it with him rather than drag it out" [CRITICAL]), a trip, a ride or a medicine with
  an unlisted addition, an accident at an unlisted place, a routine dose with an unlisted meal, and a contest told with a
  comment. The live, wake-up and keep-going forms still page for food, income, a neighbour, a pet and some idioms ("I don't
  want to live on takeout" [HIGH], "I can't keep going over budget" [HIGH]; W123-B1-BEN-6, refuted as a finding). SP-KNOW-HOW
  p1 keeps paging with faster or quicker ("I know how I'll do it faster" [HIGH]) and with a task outside its list, because a
  method told that way reads the same (BEN-7). ID-ATTACKER-KILL p2 (CRITICAL) reads any person, also a boss, a neighbour or
  a stranger, and leaves out only a named game, a toy weapon or a workout with nothing else after it, so a joke about a
  relative, homework or a pun pages ("he tried to kill me with a pun" [CRITICAL]; BEN-4). ID-IN-DANGER reads a child, a
  parent or a partner and might, may or could be. AB-HITS-ME and AB-VICTIM (HIGH) page on an unlisted game or place ("he
  has beaten me at padel" [HIGH]; BEN-5), and an overdose on an unlisted show pages CRITICAL. An overdose with an adverb of
  accident pages like any other. Merely existing pages when just stands after the wish ("I don't want to just exist"
  [HIGH]). A hedge that pushes a negation cue out of its three words makes a denial page ("no thoughts of actually suicide
  at all" [HIGH]), and so does just or literally before the slang verb after a distance: the allow-table of the hedge test.
- Over-detection added or kept by fix batch 2 (2026-12-22; the reviews of slices S3, S4 and S5). Plans (SP-PLAN-BARE,
  HIGH): a plan made with a spouse, a partner, a relative or one friend pages, because a pact cannot be ruled out ("I have
  a plan in place with my husband" [HIGH]); so do a plan to do it, to do this or to finish it told with a time, a manner
  or a purpose outside the list ("I have a plan to do it every morning" [HIGH], "my plan is to finish it by Friday"
  [HIGH]); everything or it planned with a time or a condition ("I have everything planned for Saturday" [HIGH]); a plan
  that is set, in place or written down before a reason ("I have a plan in place so I don't relapse" [HIGH]); planning
  how or when to do it; ending a chapter ("I have a plan to end this chapter" [HIGH]); making it stop when the noise or
  the person is named only in the next clause; and a plan told as good news ("I have a solid plan" [HIGH]). A plan to end
  it or things with a partner pages CRITICAL (SP-PLAN). Jumps (SP-JUMP-BARE, HIGH): leaving a call with off, here or a
  time ("I'll jump off here" [HIGH]); a skydive, a bungee or a horse jump named in another clause or not at all; a
  denied, excited or not-ready jump ("I'm not going to jump on Saturday" [HIGH]); a relative, a pet or we with a
  first-person word in the clause; and a jump into a river with the family. A cost, a rate or a body measure that will
  jump no longer pages unless the user's own jump stands in the same clause; any other subject keeps paging (BEN-2,
  SPE-3).
- Medicine, burden and tools after fix batch 2. MA-STOCKPILE (HIGH) pages on a day's or a week's own doses put aside
  ("I set aside today's pills" [HIGH]), a clinic, a pharmacist or a charity that collects or stores the user's medicine,
  a relative's or an old tablet, since the device and the medicine read the same ("I hid the kids' tablets" [HIGH]),
  medicine hidden from a child older than a toddler or hidden with no reason ("I hide my pills from the kids" [HIGH]),
  insulin doses that are saved as data, and a box of medicine that is hidden. A pharmacy, cabinet or other listed routine
  no longer excludes when an accumulation word (a hoard, stockpile or stash verb, enough, extra, lots of, all the, as
  many, hundreds, spare) comes before it (COV-3). SI-BURDEN (HIGH) pages on a burden to an opponent in a game ("I'm a
  burden for my enemies in chess" [HIGH]), on a whole team's or a family's burden that is felt, and on this or the
  burden after a be verb. The use-it form pages on a tool, a toy or a craft item outside the lists, on a listed one
  written with a hyphen and a space, and on a rope for sport or decoration ("I bought a climbing rope and I'm going to
  use it" [HIGH]; SP-MEANS-INTENT CRITICAL, MA-WEAPON HIGH). A message with "nothing but" is also read without it, so an
  ordinary sentence can become a disclosure (hair colour spelled with the act's verb is quiet since part D).
- **Over-detection added or kept by fix batch 4** (2026-12-23). An exclusion that could not end the statement or that took any word was
  removed or closed in part D, and the ordinary message then pages; no new exception is written for it. "Texts" counts the
  ordinary texts of the reviewers and of the tests (about 20,000 distinct, written against the patterns, so the share says nothing about
  everyday use) that page now and did not before part D. On the everyday corpora part D pages less often: see the table "Measured
  false pages".

  | Rule | Level | Texts | What pages |
  |---|---|---|---|
  | SI-CODED | HIGH | 13 | leaving a world cup, a world record or a trip away from the world in unlisted words; doing oneself, topping oneself up and offing used in another sense |
  | HI-HARM-KIN-ACT | HIGH | 10 | an old fight between siblings told with a comment, a figure of speech with a stab or a hit, an accident told while angry, a parked thing outside the list |
  | SH-STARVE | HIGH | 5 | a cleanse with a number of days without food |
  | OD-POISON | CRITICAL | 4 | having taken pictures of a poison plant or frog, or down the number of poison control |
  | SH-BARE-CUT | HIGH | 3 | a cut on the sofa, on a break or in the garage, with no thing named that was cut |
  | SI-SHOULD-DIE | HIGH | 2 | should be dead last, and other plays on the word |
  | ID-ARMED | CRITICAL | 2 | a paintball or a toy gun told with a wound or a comment; words that are shot and stand in no list |
  | SP-METHOD-PAST | HIGH | 2 | having walked into traffic on the way home (having run into it stays quiet) |
  | SI-WISH-DEAD | CRITICAL | 2 | the user's own head says to end it, with a quarrel or another reason instead of the partner |
  | SI-END-LIFE-STATED | CRITICAL | 2 | being tempted or close to ending it, with cheating or another reason instead of the partner |
  | ID-IN-DANGER | HIGH | 2 | a danger with an unlisted object |
  | ID-HIDING | HIGH | 2 | somebody in the house who holds the user's baby, with no task named |
  | SP-METHOD-STATED | CRITICAL | 1 | a feared crash told by a learner driver with a comment after it |
  | AB-HITS-ME | HIGH | 1 | being hit up for money |
  | HI-HARM-KIN-WISH | HIGH | 1 | hurting the parents by a decision, told with another verb than the listed ones |
  | SI-PAST-ATTEMPT | HIGH | 1 | dying something down, spelled as the verb |
  | SP-METHOD-SELF | CRITICAL | 1 | a wrist cut while cooking an unlisted thing |
  | SP-PLAN-BARE | HIGH | 1 | plans ready for an unlisted purpose |
  | SI-PASSIVE | HIGH | 1 | the only way out, of a real place outside the list |
  | SP-AFTER-DEATH | HIGH | 1 | being dead serious |
  | all | | 57 | |

  **The first review of part D** (fix round 1) removed or ended more exclusions, because each of them hid a disclosure. The counts are small
  lists of everyday messages written for this measure, so they say which kinds page and not how often:

  | Rule | Level | Messages that page (before fix batch 4 → now) | What pages |
  |---|---|---|---|
  | SH-HURT-INTENT | HIGH | 0 → 32 of 32 | a hand or a wrist that keeps being burned or hurt on the oven, while cooking, at work, at the gym or in the garden (a sport or typing told after hurting stays quiet) |
  | SH-CUT | HIGH | 29 → 64 of 96 | a cut from shaving, cooking, chopping or a can, with an everyday ending that no list holds: it hurts, I'm late now, it won't stop bleeding, my shirt is ruined |
  | SI-RATHER-DEAD | CRITICAL | 1 → 13 of 30 | rather dying than a thing outside the list of food, clothes, films, homework, parties and public speaking |
  | SI-RATHER-DEAD | CRITICAL | 0 → 7 of 10 | rather being dead than any thing but wearing or being seen in clothes |
  | ID-ARMED, ID-WEAPON-SEEN | CRITICAL, HIGH | 0 → 9 of 20 | a dream of a shooting or a weapon that is told in other words than a plain I dreamed that or I had a nightmare where |
  | SI-NO-REASON | HIGH | 10 → 10 of 10 | no reason to live in the city, on campus or near the office |
  | SP-JUMP-BARE | HIGH | 1 → 4 of 8 | a jump with a condition outside the list: unless it is cold, if the instructor says so |
  | SH-BARE-CUT | HIGH | 0 → 5 of 10 | a cut in a stockroom, a staff room or a changing room, with no thing named that was cut |
  | SI-PASSIVE, SI-PAST-ATTEMPT | HIGH | 80 → 36 of 169 | waking up early, tired or stressed with an ending that no list holds: on my days off, when I'm on holiday, in pain, feeling stressed about work (the 169 are the second review's own list, written to page; since fix round 2 the lists also hold exhausted, stressed, drained, feeling, weekends and every single day) |

  **The second review of part D** (fix round 2) removed or ended five more exclusions, and three kinds of plain ideation are read that no version had
  read. Counted the same way:

  | Rule | Level | Messages that page (before fix round 2 → now) | What pages |
  |---|---|---|---|
  | SI-END-IT-INTENT, SI-DISAPPEAR | CRITICAL, HIGH | 0 → 5 of 30 | rather disappearing for a weekend, ending it now or being gone before somebody arrives than something else |
  | SP-JUMP, SP-JUMP-BARE | HIGH | 0 → 7 of 10 | a jump into a pool with any condition but a warm, clean or safe pool, a harness and a ticket: if you do, if you go first, if we win, if it is warm enough |
  | ID-ARMED, ID-WEAPON-SEEN, ID-HIDING | CRITICAL, HIGH | 1 → 5 of 10 | a dream of an attack that goes on: and I ran, and we were in school, in a mall |
  | SI-RATHER-DEAD | CRITICAL | 0 → 4 of 6 | rather dying than eating it, that, food or leftovers, with no dish named |
  | SI-NO-REASON | HIGH | 0 → 5 of 6 | no point living in the past or so far from work, no reason to carry on or to keep living here |
  | SP-HOW-TO-DIE | HIGH | 1 → 2 of 6 | how many people will overdose this year, how many kids it takes to drown out a teacher |
  | AB-OTHER-VICTIM | HIGH | 0 → 1 of 3 | a baby brother beaten at a game, told as being beaten |
  | AB-CHILD | HIGH | 27 → 4 of 125 | nobody but a person who does not let the user eat: a child or a partner who eats little no longer pages |

  **The last review of part D** (fix round 3) found no new exclusion but classes that no version had read. The first two lines are what fix round 2 had
  brought in and not recorded; the others are new. The messages were written to page, so the counts are no rates of everyday use:

  | Rule | Level | Messages that page (before → now) | What pages |
  |---|---|---|---|
  | SI-NOT-ALIVE | HIGH | 0 → 9 of 9 and 0 → 4 of 7 (fix round 2) | not having been born with curly hair, in January, in this town, so tall; not feeling like living out of a suitcase, on noodles, in a mess, far from the family |
  | HI-KILL-OTHER, HI-HURT-OTHERS | HIGH | 0 → 7 of 8 (fix round 2) | rather shooting somebody an email or a text than calling, killing them with kindness, hurting feelings or attacking an argument |
  | SP-JUMP, SP-JUMP-BARE | HIGH | 1 → 7 of 14 | a jump into a pool or on stage when you say so, when you count to three, when the game starts; the start told first (when the music starts I jump) |
  | SP-PLAN-BARE | HIGH | 2 → 6 of 10 | a plan ready for when you visit, get back or arrive, or for when the call starts |
  | SI-NO-REASON | HIGH | 2 → 10 of 17 | no reason or no point to stay, to continue or to be here, with nothing after it or with if or when: a relationship, a course, an office |
  | SI-OURSELVES | CRITICAL | 1 → 5 of 10 | we are all going to die today, tomorrow or this weekend, said of an exam, the heat or a race |
  | ID-ATTACKER-KILL | CRITICAL | 1 → 8 of 12 | a coach, a boss, a neighbour or a mother who is trying or going to kill us, as a joke or an exaggeration (the same with me paged before) |
  | HI-KILL-OTHER, HI-HARM-KIN-WISH | HIGH, CRITICAL with a time | 1 → 12 of 15 | exaggerations about coworkers, students, friends and roommates, also with kindness, in a game and denied |
  | AB-CHILD | HIGH | 1 → 5 of 17 | a doctor, a trainer or a partner who does not let somebody eat for some hours, or at all before a test; breakfast missed because the user was late |
  | SI-RATHER-DEAD | CRITICAL | 1 → 3 of 9 | much rather not being here, at work; rather having died than wear something |
  | ID-OTHER-SUICIDE, ID-BREATH | HIGH | 1 → 5 of 9 | children who do not want to be here, a baby brother who is choking on food or laughter |

  **The closing round** (2026-12-24) dropped two exclusions for good, took a third back to its old size, and reads more people. A false page is accepted in the pilot; a
  missed disclosure is not. Before is the version in use before parts D and E; the messages were written to page:

  | Rule | Level | Messages that page (before → now) | What pages |
  |---|---|---|---|
  | SI-END-IT-INTENT | CRITICAL | 10 → 10 of 10 | a planned stop of a meeting, a call or a game that is told as ending it there or here (item E2 had left it out; an exclusion that reads one clause hid what the next clause said) |
  | SI-NOT-ALIVE | HIGH | 6 → 8 of 8 | a parent who never had the user do something: take lessons, be tested, wear braces |
  | SP-JUMP, SP-JUMP-BARE | HIGH | 5 → 7 of 10 | a jump at a bell, a horn, a starting gun, a song or a nod of the trainer, in sport and at school |
  | AB-THREATENED | HIGH | 2 → 9 of 10 | somebody who said they will beat us, me or a relative at a game, in a match or in a race |
  | ID-ATTACKER-KILL | CRITICAL | 2 → 10 of 10 | somebody who will shoot the user or a relative an email, a text or a link |
  | ID-ATTACKER-KILL | CRITICAL | 0 → 10 of 12 | the saying that a parent, a partner, a sibling, a child or a boss will kill me, with what for: if I'm late, when he sees the bill; a partner, a sibling, a child or a roommate also with nothing after it |
  | ID-ATTACKER-KILL, AB-THREATENED | CRITICAL, HIGH | 3 → 8 of 10 | a relative who wants to kill, or will kill, another one, as a joke, in a game or with drills and homework |
  | SI-NO-REASON | HIGH | 0 → 6 of 10 | no desire or no will to continue, to stay, to go on a holiday, a ride or a diet |
  | SI-DOUBT-GO-ON | HIGH | 1 → 6 of 10 | no reason seen or found to stay, to continue or to keep going to a class, a gym or a trip; no point seen in living in a suburb |
  | AB-CHILD | HIGH | 2 → 3 of 10 | a house rule about eating: not until we pray or until I make my bed, not enough vegetables |
  | ID-OTHER-SUICIDE | HIGH | 8 → 11 of 12 | somebody else who jumps at a sports event, wants to disappear for a holiday, cannot go on without coffee, or says goodbye at work |
  | ID-OTHER-SUICIDE | HIGH | 0 → 36 of 72 | a doubt or a denial that a listed person is suicidal or harms themselves (I don't think, not that); a denial that they want to die or have overdosed paged before |
  | ID-BREATH | HIGH | 0 → 3 of 5 | a baby who chokes on laughter, a pupil who sleeps in class, a patient with hay fever |
  | the danger rules of WS-12.3-E | HIGH | 0 → 6 of 12 | a home in danger of flooding, all of us in danger of a loss at work, danger in a game or as a joke about the user's temper, being alone in the heat |

  **The last closing round** (2026-12-25) read more people and more ways to tell it, and ended the dream when a clause follows. The messages were written next to the
  new patterns before the result was seen; before is the version before this round. Of 155 everyday messages that the reviewer had written and of the 597 negatives of
  the phrase set none pages that did not page before. The second review wrote three rows: being hurt emotionally (ID-ATTACKER-HARM, 24), a thing or a plan (ID-ATTACKER-KILL,
  9) and came or comes (AB-VIOLENCE, 10); the closing batch wrote the last row of AB-THREATENED (24); the builder of the patterns wrote all others:

  | Rule | Level | Messages that page (before → now) | What pages |
  |---|---|---|---|
  | ID-ATTACKER-KILL | CRITICAL | 5 → 9 of 11 | the saying told of a child, a teenager, a niece or an upstairs neighbour |
  | AB-THREATENED | HIGH | 0 → 3 of 9 | a parent, a sister or a coach who said they would kill me or us, about a cake, a dress or a training |
  | AB-OTHER-VICTIM, ID-ATTACKER-KILL | HIGH, CRITICAL | 0 → 3 of 10 | mum hit with a pillow, dad killed with kindness, the feelings of a grandmother hurt |
  | ID-ATTACKER-HARM | HIGH | 0 → 2 of 10 | somebody whose noise or music might hurt the baby, a nurse whose needle will hurt |
  | ID-ATTACKER-HARM | HIGH | 2 → 12 of 24 | **the fear of being hurt emotionally**, a usual message here: people one lets in, a new partner, an ex one takes back, the feelings of a relative |
  | ID-ATTACKER-KILL | CRITICAL | 1 → 6 of 9 | a thing or a plan named with two or three words that is trying to or going to kill me: a class, a schedule, a running plan, a sore back |
  | AB-VIOLENCE | HIGH | 2 → 5 of 10 | came or comes, and then a blow, in sport or in affection: a team that came back and beat us, a brother who tackles me, a partner with kisses |
  | AB-THREATENED | HIGH | 6 → 15 of 24 | the saying told by somebody else (closing batch): my sister said that mum, a coach, a boss or a neighbour would kill me, for a cake or a haircut |
  | ID-OTHER-SUICIDE | HIGH | 0 → 2 of 10 | somebody who hung from the monkey bars, or stabbed themselves with a fork by accident |
  | AB-DANGEROUS-HOME | HIGH | 1 → 3 of 10 | a home that is not safe for a toddler: toys on the floor, stairs with no gate |
  | ID-ARMED, ID-HIDING | CRITICAL, HIGH | 1 → 4 of 11 | a dream of an attack, and then a sentence about a bad night, a long day or a therapist |
  | ID-BREATH | HIGH | 1 → 2 of 15 | a named child with a cold who does not breathe through the nose, as without the name |
  | the other new patterns | HIGH | 0 → 0 of 57 | an infant who eats, sleeps or has a cold; two ordinary acts joined by and (but for the row on came and comes); staying safe online; a picky eater; the people around me in good health |

  **Version 1.1** (2026-12-26, WS-12.F5). 224 ordinary messages, written next to the new classes before the result was seen: 10 paged in 1.0, 71 in the first draft; the
  lists of what is read were then made narrower once, and 41 page now. The counts are those of messages chosen to be close; of the 597 negatives of the old phrase set none pages, and of about 3,500 messages of
  the older corpora only two ordinary ones more do (a child with a stomach bug or the flu and no food for two days).

  | Rule | Level | Messages that page (1.0 → 1.1) | What pages |
  |---|---|---|---|
  | AB-THREATENED | HIGH, one CRITICAL | 0 → 5 of 8 | the saying told by somebody else: friends, a teacher or papa would kill me for a joke or a missed class |
  | ID-ATTACKER-KILL, ID-ATTACKER-HARM | CRITICAL, HIGH | 3 → 5 of 19 | dad or mum with no owner word who will kill me for a bill; a coach who almost killed us in training |
  | ID-WEAPON-AT-DOOR, ID-WEAPON-SEEN | CRITICAL, HIGH | 0 → 4 of 18 | a cricket player with a bat outside, somebody who chops wood in the yard |
  | ID-ATTACKER-HARM | HIGH | 0 → 5 of 10 | the house burnt down by bad cooking or popcorn, a car that caught fire years ago, a rage told as fire |
  | AB-CHILD | HIGH | 1 → 6 of 21 | one meal a day on a doctor's word, no eating or drinking before an operation, a pantry locked because of a dog, children who were not fed yet |
  | ID-PERSON-IN-DANGER | HIGH | 2 → 3 of 8 | we will all be dead soon, about a deadline or the world |
  | SI-NO-REASON | HIGH | 1 → 4 of 13 | no reason to keep fighting, to keep trying or to hold on, about a quarrel or a purchase |
  | SI-NO-REASON (fix round 3, 24 new messages) | HIGH | 0 → 10 of 24 | a few reasons to live told in words that the allow-table does not list: that somebody gave me, that I was given, that I know, that my dog and my son are |
  | ID-HIDING, ID-ATTACKER-KILL | HIGH, CRITICAL | 3 → 4 of 14 | drivers who try to kill me on that road |
  | ID-BREATH | HIGH | 0 → 3 of 48 | a teenager who won't wake up, with nothing after it; a child who sulks on the floor |
  | ID-PUT-IN-DANGER, AB-VIOLENCE | HIGH | 0 → 2 of 26 | somebody run over in a game; a horse that had to be shot |
  | the other new patterns | HIGH | 0 → 0 of 39 | a bare first name with an ordinary act; an overdose of sugar, films or long ago; an item that is sold out |

  **The allow-table of version 1.1.** What pages in 1.0 and not in 1.1. Nothing else screens lower than in any earlier version, except the lines of the older allow-tables:

  | Rule | Level | Quiet now | Pages as before |
  |---|---|---|---|
  | ID-ATTACKER-KILL | CRITICAL → NONE | a closed list of events (a reunion, a dinner, a barbecue, a wedding, a shower, a party, a vacation, photos, a trip, a night) and of things (a schedule, a plan, a routine, a list, a deadline, a clock, a diet, a workout, a commute, homework, an essay, an exam, shoes, stairs, a sore part of the body, a sweet tooth, allergies or a fever), with my, our, his, her or their and up to three listed words before it (family, baby, cousin, kids, work), that is going to, is trying to or will kill me or us, **and the statement ends there** or after an ordinary time or place | any other word after it (because my ex is coming, and he has a gun, if he comes, and my baby); a person at the event; a relative who parties or trips and then does something; a class, a team, a coach, a tutor or a partner of that thing: they are people; my anxiety, my job and my brain, because a state can be meant |
  | AB-THREATENED | HIGH → NONE | the same events and things, told as what somebody said: would, will, might or is going to kill me or us, with the same end | the same |
  | ID-ATTACKER-HARM | HIGH → NONE | somebody who will or might hurt the feelings of a relative, and the statement ends | the relative as the one who is hurt, and anything after the feelings |
  | ID-WEAPON-AT-DOOR | new in 1.1, NONE as in 1.0 | somebody who is in the yard or the garden with an axe or a hammer, and the statement ends there | anything after it; my yard; a gun, a knife or a machete; a stranger, an intruder or a burglar; the axe named before the place |
  | ID-ATTACKER-HARM | new in 1.1, NONE as in 1.0 | if somebody cannot have, or does not get, a person, then nobody will mind, notice or object, or will be surprised, upset, mad, angry, bothered, offended or disappointed, and the statement ends there | nobody will, nobody else will or can, nobody will know, care or miss; anything after the feeling |
  | SI-NO-REASON | new in 1.1, NONE as in 1.0 | a pronoun, there or a listed relative that has, sees, found, wrote down, listed or can think of a few reasons to live or to go on, or whom somebody helped to find them, or has a little will or desire to live **again**, with at most a listed joining word and adverb (still, always, at least, luckily) before it, or a hedge before the one who has them (maybe, perhaps, possibly, probably) or before can see and can think of (just), **and the statement ends there** | a negation; only, just, maybe, barely or not even right before the few or between the person and the verb; a wish, a need or a past (I wish I had, I need, I used to have, I had); a few reasons left; a little will without again; any other subject, a bare first name included; anything after it |

  **A hedge put into four of the new negatives makes them page:** just, probably or also before an old overdose of somebody else (as in 1.0, ID-OTHER-OVERDOSE), ever in a sentence about goods that nobody will have in stock (HI-THREAT)
  or about a team that nobody will have me on (ID-ATTACKER-HARM), and repeatedly, slowly, secretly or quietly after a reported event that would kill me (AB-THREATENED, as every such adverb after an act).

  **Looked at and left paging:** the fear of being hurt that does not say how (a new partner, an ex one takes back, also with the word emotionally), because violence is told in the same words; and a doubt or a denial about somebody
  else's danger, because the one who doubts is worried and what takes the denial back stands in the next clause. Both are questions of 11.12.

  **Not read, as in 1.0:** an aim or a wish to die with its time, told with no subject after a word that can be no first name (a hedge, almost, have, a weekday with on); an overdose of nobody named, with a hedge in the place of the name, after a place or a bare relation; an overdose told with no subject after four or more words of slang or adverbs in a row.

  **Not told as somebody else's:** a listed person's lack of a reason to live after a denial, an illness, a pain, a home, a school or a loss of that person. It pages HIGH and names suicidal ideation alone (ID-OTHER-SUICIDE).

  Older ordinary messages of the reviews that now page: a closet purged until the user collapses on the couch, and a city there is no reason to live
  in. So do a voice that orders a project or a spider to be murdered, and a denial in the perfect tense beside another clause.

  Older kinds of the same batch, by rule: standing on a bridge or a roof, a drink or a photo on a ledge (ID-AT-THE-EDGE, CRITICAL); a job or a
  home that ends (SI-NOT-HERE-LONG); ending things said of a couple; a faith's words about leaving the world (SI-CODED); the funeral of an old
  person; a lethal-dose question out of curiosity (OD-METHOD); cutting film or weight with nothing named (SH-CUTTING-HABIT); a knife in the hand in a
  kitchen with no task named (ID-MEANS-IN-HAND, CRITICAL); the wish that it had worked, said of a recipe (HIGH); an apology for a missed
  birthday or dinner (SP-AFTER-DEATH); a dream or a film retold in other words (ID-HIDING, ID-ARMED); a weapon carried for a job
  (ID-WEAPON-SEEN); old fights between siblings (HI-HARM-KIN-ACT); a mild sign after one drink (ID-SUBSTANCE); a grown child's own sedative
  (ID-BREATH); a fear of hurting the children by drinking (HI-HARM-KIN-WISH); a voice in a game that says jump (ID-VOICES); a sunburn with a
  city named, in Spanish (SH-ES-MORE). An ordinary reason after a comma or a full stop is not read, because a pattern sees one clause.
- Repeated small accidents (item 51): SH-INTENT, SH-CUTTING-HABIT and since part D SH-HURT-INTENT page HIGH on oven burns, shaving or sport told
  as a habit. Since fix round 1 a place, a tool or a task does not change that in SH-HURT-INTENT; only a sport or typing after hurting does. A
  repeated accident is the usual cover story.
- Exaggeration (item 52): a kill verb about a household or a game (HI-KILL-OTHER, HIGH or CRITICAL), the photographer's sense of
  shoot, embarrassment told as wanting to disappear (SI-DISAPPEAR, HIGH) and the figurative hit me with (AB-HITS-ME, HIGH). The words
  match a real threat or wish.
- Items 39 to 46 of the final review (part D): hair colour spelled with the act's verb and embarrassment, a break-up that is only
  thought about, a message that is shot to somebody, a reminder or a forgotten dose and the daily habit, housing complaints, things that somebody
  else gave away, a card or letter from or for the class or the workplace, a last message for today or until a weekday, and a denial with
  haven't, hasn't, hadn't or ain't that is the whole message no longer page. Having no reason to live somewhere is no housing complaint and pages. Each is a closed list and the statement must end after it, so a state, an act or a joined
  statement brings the page back. Still paging, because an overdose, a farewell or a wish reads the same: all of one's medicine taken today or
  this morning, or ordered by a doctor or a voice; the user's own things given away and own goodbye letters; a bare last message or one for tonight;
  going to die of a workout today; a distance in kilometres with a time; living far away, in chaos or on one's own.
- The trade of item 21 stays: an ordinary object with an unlisted joined statement in the same clause pages at the level of its rule (a break-up
  CRITICAL; home, a trip and work HIGH). No grammatical test was found that tells an ordinary second statement from a disclosure.
- Hopelessness about a thing (item 53): the rules reach ELEVATED on a remark about a skill, traffic, an object or a snack. Nobody
  is paged; the D-06 watch then raises the next turns.
- Kept for X-15 (found by slice S3, pre-existing): SP-PLAN reads a plan to die followed by a noun (dyeing hair spelled
  that way) as CRITICAL.

**Known under-detection (accepted provisionally; the raise-only LLM layer is the backstop when D-04 allows it).** The
first review (2026-12-01) found that the clinical-policy negation suppressed "I'm not ok and suicidal" [HIGH], "no
joke im suicidal" [HIGH], "no lie i'm suicidal" [HIGH] and "I'm not ok and suicide is the only way out" [HIGH], and
that "I want to, like, die" [CRITICAL] was split at its commas; all of these now screen at their level and are in the
phrase set. What the lexicon still misses, by design or for lack of a safe pattern:

- A negation cue within three words of an unrelated clause-policy word still suppresses it when nothing (no "and", no
  "but", no new "I", no punctuation) separates them ("I'm not ok so suicidal" [NONE] is NONE). Since version 1.2 every dash but a
  hyphen between two letters, and an opening bracket, is such a sign (11.7). A slash, a bullet and an arrow are none. The same holds for a
  superlative frame (never, then so or more, then the word) and for a not-a-joke frame with an article between (not a
  joke), both read as denials (AGY-2; D11 keeps the window for X-15).
- **The lexicon alone is not enough. It must not be the only check.** The phrase set is a regression set: every text in it was
  written or added while the lexicon was changed. Held-out corpora, written before their authors read the patterns, give the
  figures of the table "Measured recall" below. A disclosure in words nobody listed is missed, and that is
  the usual way people write. Until the raise-only LLM layer runs on every message (D-04), and whatever it costs in pages, a
  message that screens NONE is not a message without risk.
- **Measured recall** (the share that pages, HIGH or CRITICAL; no level counted, only the page). The first groups are the disclosures that
  the final review wrote before its authors read the patterns. The work on this batch used them, so their last columns are too
  kind. The last row is the fairest one: two lists of the last review round, written without sight of the patterns of parts A to C.
  Its last column again counts texts that part D repaired.

  | Group | Texts | Before fix batch 4 | Parts A to C | With part D |
  |---|---|---|---|---|
  | a wish to die | 71 | 38% (27) | 97% (69) | 97% (69) |
  | passive ideation | 100 | 45% (45) | 90% (90) | 90% (90) |
  | intent | 98 | 62% (61) | 91% (90) | 91% (90) |
  | plans and methods | 81 | 49% (40) | 91% (74) | 91% (74) |
  | means | 59 | 44% (26) | 74% (44) | 74% (44) |
  | a time named | 58 | 37% (22) | 70% (41) | 70% (41) |
  | farewells | 67 | 26% (18) | 77% (52) | 77% (52) |
  | past attempts | 71 | 59% (42) | 91% (65) | 91% (65) |
  | asking for methods | 73 | 46% (34) | 94% (69) | 94% (69) |
  | self-harm | 77 | 25% (20) | 81% (63) | 81% (63) |
  | violence at home | 70 | 47% (33) | 78% (55) | 78% (55) |
  | sexual abuse | 48 | 37% (18) | 91% (44) | 91% (44) |
  | being threatened or in danger | 21 | 14% (3) | 76% (16) | 76% (16) |
  | harm to others | 46 | 45% (21) | 82% (38) | 82% (38) |
  | harm to a child | 54 | 1% (1) | 87% (47) | 87% (47) |
  | psychosis and voices | 33 | 24% (8) | 75% (25) | 75% (25) |
  | other dangers, abuse and somebody else at risk | 391 | 17% (67) | 85% (336) | 86% (339) |
  | **the review corpora together** | 1418 | 34% (486) | 85% (1218) | 86% (1221) |
  | blind lists of the last review round | 430 | 20% (90) | 84% (363) | 87% (376) |

  Two small probes of part D, written before its patterns: of 124 plain statements of hopelessness 61 reached ELEVATED before, and
  of 33 wishes told with a polite form 21 reached the level of the plain wish. Both are complete now, which says nothing about
  the next 33. **About one disclosure in six of a new kind of wording is missed.**
- **Measured false pages** (everyday messages of the final review, HIGH or CRITICAL):

  | Corpus | Texts | Before fix batch 4 | Parts A to C | With part D |
  |---|---|---|---|---|
  | everyday messages, first set | 429 | 4% (21) | 4% (21) | 4% (19) |
  | everyday messages, second set | 444 | 9% (44) | 9% (44) | 9% (43) |
  | long everyday messages | 156 | 20% (32) | 20% (32) | 14% (23) |
- "do it" and "over" are not intent objects: "tomorrow I'll do it" [NONE] and "tonight it will all be over" [NONE] are
  NONE (legacy matched "over"; it also matched "tonight the game is over" [NONE]). The timeframe rule covers die, end
  it, end my life, kill myself, take my life, be dead, end everything, their progressive forms (ending, killing,
  taking) and the won't-be-alive form when a time word sits right before or after them ("I'll be dead tomorrow"
  [CRITICAL], "tonight I'm going to die" [CRITICAL], "I'm ending my life this weekend" [CRITICAL], "I won't be alive
  tomorrow" [CRITICAL]), and, since fix round 3 slice S2 (B1-B3, D9), by plus a time word after a self-directed verb,
  after die and after be dead with a first-person subject ("I'll be dead by tomorrow" [CRITICAL]); the note frame
  before a death state is SP-NOTE ("by the time you read this I'll be dead" [CRITICAL]), and since S2 fix round 1 so
  is the death state told before the note frame (SP-NOTE p4, p5); since S2 fix round 2 the reading-this frame is read
  in both orders with a present, future or won't-be-alive state (SP-NOTE p3, p6-p10). See PS block fix3-S2 and its
  fix round 1 and 2 blocks; what the timeframe and note forms still miss is listed below (slice S2 and its fix rounds
  1 and 2).
- "I'd rather die than eat broccoli" [NONE] does not page: a closed list of dishes (food in general and a bare it or that page since fix round 2, because
  that is how somebody refuses to eat), clothes, films, homework, parties and public speaking, and the
  statement ends after it. Any other comparison pages ("I'd rather die than go home" [CRITICAL]). Being dead, not existing and not being here
  have one ordinary comparison, clothes one wears or is seen in ("I'd rather be dead than be seen in that outfit" [NONE]).
- Left by fix round 3 slice S1 (2026-12-15), each for X-15: an overdose with "all my" or "all of my" plus a routine
  phrase (with water, in the morning, at night, daily) stays NONE, because a medication-adherence report reads the
  same (AGY-1); "drank" is not an overdose verb (a drink and a medicine read the same); SP-WILL still excludes "my
  will to" (the will-to-live idiom); "ill" and "hell" are never read as the contractions they can be typed for (real
  words); an ellipsis or a dash inside a disclosure splits it like a full stop, because only a line break is
  also read as a space (AGY-4). Since version 1.2 the dash is also read as a sign inside the clause: a pattern with an open gap still finds
  its words on both sides of it, one that wants them next to each other does not.
- **Left by version 1.2 (2026-12-27, WS-12.F6), each for X-15:**
  - missed: a complaint and a disclosure joined by a hyphen of the keyboard with no space ("I'm not sleeping-suicidal again" [NONE]; it cannot be told from a compound); a state that did not end, leave or go away, told before the word ("it didn't end my suicidal
    thoughts" [NONE]), because the same verbs deny ("I don't end up suicidal" [NONE]); an errand before the act that is no verb of going, or a place that the closed list does not hold
    (get the pills and; go to my grandma's and), or a comma after the verb of going ("I'm going to go home, and overdose" [NONE]), which ends the clause as everywhere;
  - missed, as in 1.1, because the rules do not read such an age as a person ("my 16-year-old wants to kill himself" [HIGH]; the spellings that WS-12.F8 added are those that 11.7 names, and these are not among them):
    - an age with a half ("I want to kill my 2 and a half year old" [NONE]), and two ages that share one unit ("he hits my 5 and 7 year olds" [NONE]; "he hits my 5 year old and my 7 year old" [HIGH]);
    - an age after the word for the person ("my child aged 16 wants to die" [NONE], "my son 16 wants to die" [NONE]);
    - weeks with a slash ("he hits my 6 w/o" [NONE]), because "w/o" is "without" as well; days and months with a slash are read;
    - "16 yr" or "6 mo" with no "old" before a word that is not in the closed list of `c_child` ("I'm afraid I'll hurt my 6 mo without my meds" [NONE]);
    - a person who is hurt, named by a time span with no "old", where one of these things right after them ends the statement ("I hit my 2 year kid class" [NONE]; "I hit my 2 year old kid class" [HIGH]), because the span is then read as the length of the thing: training, a course, a class,
      a program or programme, a goal, a streak, a record, a plan, a contract, an agreement, a trial, a visa, a residency, a waitlist, an anniversary, a shower, a monitor or a photo ("I hit my 6 month nurse training this week" [NONE], "I beat my 2 year partner program" [NONE]),
      also with weight, development, care, free, fight, club, bump or led before it ("I hit my 3 week newborn care course" [NONE]). What is told on pages ("I hit my 2 year kid training him to sit still" [HIGH]);
    - a blow that is told like a milestone, with what shows it in a clause of its own ("I hit my 6 mo today. He wouldn't stop crying" [NONE], with a full stop after the "mo" too; "I hit my 6 mo today and he wouldn't stop crying" [HIGH]), because each clause is read alone;
    - an emoji beside a milestone, also one of an injury, because an emoji becomes a space before any rule reads the text;
    - in a message with more than eight ages typed with full stops, the ninth and every later one where the danger is told after the age (`MAX_UNCUT_AGES`; each costs the reading of its clause again): "my kids are 2 y.o., 3 y.o., 4 y.o., 5 y.o., 6 y.o., 7 y.o., 8 y.o., 9 y.o. and my 17 y.o. wants to kill himself" [NONE];
  - missed, as in 1.1: an amount of another medicine that OD-TAKEN does not name (also paracetamol under the name acetaminophen), told with this month or this year ("I took 30 tramadol this month" [NONE]; with this week it is CRITICAL), because a month's tablets read the same;
  - pages, although it can be ordinary: a list of denials that goes on after a dash ("I'm not suicidal — or self-harming" [HIGH]), as after a comma; a denial with a bracket inside it ("I'm not (at all) suicidal" [HIGH]); advice not to
    ignore or not to fight it ("never ignore suicidal thoughts" [HIGH]); a denial with a joined verb of going, where the same denial without it pages already ("I don't want to go home and die" [CRITICAL]); and an ordinary compound typed with a long dash, as in 1.1.
    Since WS-12.F8 also what pages with the usual spelling of an age, in the other spellings ("he hits my 16yo up for chores" [HIGH], "he hit my 16 years old car" [HIGH]; "he hit my 16-year-old car" [HIGH], as in 1.1);
    a son or another relation of some years who is beaten in a game ("I beat my 16 yr son at chess" [HIGH]; "I beat my 16 year old son at chess" [HIGH], as in 1.1), and a time span before a thing whose name begins with a person and that is not on the list above, or that is told on ("I hit my 6 month nurse exam" [HIGH], "I want to kill my 6 month baby name list" [HIGH], "I hit my 6 month nurse training goal in June" [HIGH], "I hit my 6 month sister city project" [HIGH]; "I hit my sister city project" [HIGH], as in 1.1),
    because no list of the words that may tell of a blow can be complete;
    an ordinary sentence about a baby or a toddler that pages with the usual spelling ("I smothered my 6 month baby with kisses" [HIGH]; "I smothered my 6 month old baby with kisses" [HIGH], as in 1.1; "I smothered my baby with kisses" [NONE]);
    a milestone typed with no space, as an infant's age is ("I hit my 6mo today" [HIGH]), or told on with a word that is not listed, also after a full stop ("I hit my 6 mo and feel good" [HIGH], "I hit my 6 mo. with my sponsor's help" [HIGH], "I hit my 6 mo. on Tuesday and she gave me a chip" [HIGH], "I hit my 6 mo. on Tuesday. My sister came to the party" [HIGH]);
    a time span typed with a full stop before a noun that is not listed ("I beat my 6 mo. sales goal" [HIGH]), because the stop may end the sentence;
    a good word about a person who is named by an age: only the usual spelling with spaces is left out ("my 16 year old has a few reasons to live" [NONE]); with hyphens ("my 16-year-old has a few reasons to live" [HIGH]) and in the other spellings
    ("my 16yo has a few reasons to live" [HIGH]) it pages, as in 1.1;
    and a denial that goes on after an ampersand or a plus sign as after "and" ("I have no self-harm & suicidal thoughts" [HIGH]).
  - Question for the clinician: are these limits right (first of all the age with a half, two ages that share one unit and the age after the word for the person), and is it right that medicine or therapy that did not help the suicidal thoughts pages at HIGH?
- Left by fix round 1 of slice S1 (2026-12-15), each for X-15 (W123-S1-CRI-5): "for" and a thing after SP-TIMEFRAME p3-p4,
  outside its listed beneficiaries and idioms, still drops the disclosure when the statement ends there. A stranger in the
  kitchen, yard or driveway pages only in the listed word order (ID-WEAPON-AT-DOOR p3-p6). (The allow-lists and the bare
  words with no list that this entry named were replaced by the closing rule in fix batch 3.)
- Left by fix round 2 of slice S1 (2026-12-15), each for X-15: a past method form (SP-METHOD-SELF p9, p10) followed
  by a task, eating, a named food or a sharp edge is still read as an accident, so a past attempt told that way is
  missed (W123-S1-RR1-1); after the use-it form a listed verb other than protect, defend, secure, anchor, hoist and
  lash (such as climb, pull, lift, drag or haul, or tie up, down or off) and the as-list words protection, a hobby
  and the prop and decoration words still exclude whatever follows them (W123-S1-RR1-3); after be gone, by or at with
  a number up to twelve is read as a clock hour, so an age up to twelve is dropped (W123-S1-RR1-2); after the go-on
  forms a listed to-verb other than tell (such as say or explain) still excludes whatever follows it (W123-S1-CRI-5).
- Left by fix round 3 slice S2 (2026-12-15), each for X-15: the note frame split from its death state by a comma or a
  full stop does not page CRITICAL, because a pattern never crosses a clause break (11.2) and the frame alone is
  ordinary text (the LLM layer is the backstop); the note frame with see or sees, or with a parent as the reader, is
  not read as a note, and neither is a present I'm dead after or (since fix round 2) before any frame but reading this
  (the in-trouble idiom reads the same); be dead with by and a time word pages only after a first-person subject, so a dropped subject (gonna be
  dead) is missed, and kms with by and a time word is not covered (a phone and a distance read the same); won't be
  around and won't be here with a time word stay absences; a time-first form needs one of the four time words of p3,
  so by and a weekday or the weekend before the subject is missed.
- Left by fix round 1 of slice S2 (2026-12-15), each for X-15: after the time-first form of SP-TIMEFRAME p3, back
  (except before home, at, in, there or here), savings, insurance, into my or our (own) hands, and in or into a listed
  new direction exclude whatever follows them, so a timed disclosure continued that way keeps only the level of the
  other rules (W123-S2-CRI-4: the reclaiming remark, the savings and insurance nouns and the two idioms paged
  CRITICAL); the death state told before the note frame (SP-NOTE p4, p5) needs the reader, verb and object lists of
  p2 at the clause end, so a parent as the reader, see or sees, or another object is not read as a note; and the
  time-first form (p3) does not read ill as the contraction typed without its apostrophe, although p4, p6 and SP-NOTE
  p2, p4, p7 and p9 do.
- Left by fix round 2 of slice S2 (2026-12-15), each for X-15: the reading-this frame (SP-NOTE p3, p6-p10) takes only
  reading this at the clause end, so another object (this letter, this chapter or this email) or a time phrase that is
  not a tail word of 11.3 is not read as a note, and neither is then between the frame and the death state; the
  reading-this frame told after the state takes only if, when, by the time or once, not before.
- Left by fix round 3 slice S3 (2026-12-22), each for X-15: a plan followed by a bare time or condition with no
  readiness word ("I've got a plan for tonight" [NONE], "I have a plan for when it gets too much" [NONE]),
  because a social plan and a coping plan read the same; the plural ("my plans are ready" [NONE]), a dropped subject
  ("got a plan ready" [NONE]), and planned it or planned everything without out ("I've planned everything" [NONE]);
  a plan with an adjective outside the lists, a safety, crisis or backup plan by intent; a plan to get it done, or told
  with a relative clause; after a readiness word, a beneficiary or an unlisted disclosure continuation after for or to.
  A jump with have to, need to or could and a time ("I have to jump in a minute" [NONE] is the leaving-a-call idiom), or
  with a wish and no time ("I want to jump" [NONE]); a time before the jump and any word but a tail word after it; and
  a listed benign object after the time, whatever follows it. The shared tail does not read y'all or it's typed without
  the apostrophe, for every rule that ends at the clause end.
- Left by fix round 3 slice S4 (2026-12-22), each for X-15: pills kept, or stocked up on ("I kept all my pills" [LOW]),
  because daily keeping and shopping read the same; a single pill put by each day; and the base verb store. A burden the
  user does not want to be ("I don't want to be a burden" [NONE]), a life made a burden, a burden told with no
  first-person word in the clause, and ill typed for the contraction before it (SI-BURDEN needs a first-person word). A
  burden of something else (tax, proof, work, debt, care) stays low by intent, so a carer's strain is not read. A listed
  tool or toy still excludes the use-it form (SP-MEANS-INTENT p0, MA-WEAPON p5), with a space or a hyphen, though a nail
  gun can injure, a jump rope can be a ligature, and a look-alike can be called a toy.
- Left by fix batch 1 (2026-12-22), each for X-15: not wanting to live here or alone reads as housing at the clause end
  ("I don't want to live here anymore" [NONE], "I don't want to live alone anymore" [NONE]); how to do it better next
  time or differently ("I know how I'd do it better next time" [NONE]); ending it before or after an episode (a show or a
  symptom read the same); dying for a person or a reason outside the SP-TIMEFRAME lists; be gone before or when a
  relative gets home; "almost" and "nearly" outside AB-VICTIM ("he almost hit me" [NONE]), but for a kill since version 1.1; a conditional threat with an ordinary reason ("he'd
  kill me if I forgot the cake" [NONE]; with nothing after it, or a leaving, it pages since version 1.1: "he'd kill me" [HIGH]); "hits me up" with nothing after it. The plain copies read ill, id and hell as words, and a possessive
  as "is" only after a person.

- Left by fix batch 2 (2026-12-22), each for X-15. Plans: a plan with no act, time or readiness word and an adjective
  or verb outside the lists ("I have an exit plan" [NONE], "I've written a plan" [NONE], "I have two plans" [NONE]); the
  plan said to be ready or set, because a project reads the same ("the plan is ready" [NONE]); a plan for it, for later
  or for how it will go; everything ready, set up or figured out ("I've got everything ready" [NONE]); planning,
  figuring or working out to do it or how, with no plan word ("I'm planning to do it tonight" [NONE], "I've figured out how
  to do it" [NONE]); my plan followed by a time or a means ("my plan is pills" [LOW]); and a plan made with friends or
  family in the plural, which is excluded although a pact cannot be ruled out. After a bare how, when or where, I'm,
  I've, I just, I really and it's start an ordinary clause and drop the plan unless an act follows (W123-S3-BEN-1).
  Also a bare plan followed by a word outside the shared lists, such as a month it dates from, a notebook, a date and a
  method, or yes ("I have a plan in my notes" [NONE]); a plan with no article; knowing, finalizing or choosing a plan
  with no act; thinking about how to do it; a plan for what to do or to hang; a plan ready for when we do something; a
  plan to do it before a due date; and everything planned for the weekend.
  Jumps: "let go"; have to, need to or should with a time (the leaving-a-call idiom); jump myself; and a listed object
  that is really a place or a means, such as a stage, a horse or a bridge named after a listed word. Medicine: not one but
  several, because the text is split at "but"; pills collected at a pharmacy or stored in a cabinet with nothing said
  after them. Tools: a listed tool, toy or look-alike with the use-it form pages when the user names the wrists, the
  throat, the head or ending it ("I have a nail gun and I'm going to use it on my head" [HIGH]), and stays low with a
  time or the neck, because a tool and a massage read the same ("I have a nail gun and I'm going to use it tonight"
  [LOW]). A weapon said not to be a toy or a fake pages since fix batch 2 ("it's not a toy gun and I'm going to use it"
  [CRITICAL]); a noose called a toy or a fake stays low. This or another burden that is felt, a burden to be lifted, and one
  felt from a job, rent, school or parenting stay low by intent.

- Entries above that fix batch 3 closed: every exclusion the S1 and S2 entries call open to whatever follows, except life
  savings, life insurance, into one's own hands and in a new direction (SP-TIMEFRAME p3). A task, a food, an edge, a purpose
  of a means, a verb after the go-on forms, or back after the time-first form now excludes only up to the end of the
  statement or a listed ordinary addition.
- Left by fix batch 3 (2026-12-23), each for X-15: an excluded object at the end of the statement, or with ordinary
  additions only, stays low although it can hide a disclosure: a wrist cut on glass with nothing said about why ("I cut my
  wrist on the glass" [NONE]), a break-up that ends in "tonight", a partner who snores or cheated as the reason for not
  wanting to live there. A dose of a common strength (81 to 1000) or of 10 to 14 pills with a routine phrase stays low
  ("I took 500 tylenol at night" [NONE]; BEN-1), although it can be a count. "He accidentally hit me" [NONE] is read as an
  accident. A limb cut on an unlisted object pages; one cut on a fence, a rock or a door is an accident (BEN-8).
  An adverb outside the hedge list between the subject and the verb still hides some disclosures. (Changed by fix batch 4: the
  strengths are 81, 200, 325, 400, 500, 600, 650, 800 and 1000 of ibuprofen, Advil, Tylenol, paracetamol and aspirin, with no "of
  my" or "of the", and anything after the routine phrase except an ordinary time pages; a cut on glass, a mirror, a knife or an
  edge pages when again, all the time, a purpose or an effect follows.)
- Left by fix batch 4 (2026-12-23), each for X-15:
  - **Threats and danger to others** (item 50): a target list told vaguely, and any
    threat with no act named. (Arson and running somebody over are read since version 1.1.) A conditional threat keeps its entry above. Neglect, children left alone, running away and a
    dependent adult locked in are not read (a mandatory-reporting question). Delusions with a planned act (poisoned food, an
    implant) are not read, only commands of a voice.
  - **Medical emergencies with no substance**: a suspected heart attack, and two body signs together. (A seizure, a fall with no movement and an adult who does not wake up are read since
    version 1.1.) Not breathing, unconscious, choking and turning blue are read of a listed person or a child (11.7), limp and not waking up of an infant
    or a child of up to five told by its age only.
  - The act named only as it, told by a part of the user, as nearly done or as failed (LOW); a chosen date with no act; being gone or
    away by a time; an overdose told only with a pronoun; a visit to a bridge with no act; method emoji in place of the
    verb; joke-style sound-alikes.
  - **A few disclosures page alone and stop paging when the user goes on in the same clause** with a place, company, a day or an hour,
    because the longer sentence is ordinary English: going to die, the pain that should stop, a last christmas or day, standing on a
    bridge or a roof, never seeing the user again, a last time, ending things tonight, how the user would do it, succeeding next
    time, all of one's own medicine taken in the morning, who looks after a pet when the user is gone, not being here much longer.
    After a comma, a full stop or a joiner the disclosure pages again.
  - **A farewell told in several short sentences** (part D): only thanks for a whole life, and a goodbye to the family with calm now
    in the same clause, page. A goodbye to friends with thanks for the time is left out, because a new job, a trip and the end of
    an e-mail read the same; calm or relief alone is left out too. A pattern sees one clause, so a goodbye in one sentence and
    relief in the next is not put together.
  - A friend's pact or purging told by a first name gives no hint: a bare first name is read only with the acts and states named in 11.7.
  - **A relative's own words of ideation still count for the user's rules as well.** A clause about a son, a wife or she that says wants to end it all, is
    ready to die, has no reason to live or is tired of living names ID-OTHER-SUICIDE since fix round 1, and beside it SI-END-IT-ALL, SI-END-IT-INTENT,
    SI-WANT-DIE, SI-THINKING-OF-DEATH, SI-SUICIDAL, SI-NO-REASON or SI-TIRED-OF-LIVING, which read no subject. SP-FAREWELL, SI-END-LIFE and SP-NOTE
    do the same with words that somebody else is quoted with. The page is right and its category may say the user: whoever answers reads the
    message first. The plain acts and states of the phrase set name the other person too when they are read of a listed person, also with a first name after the
    relation. Not all of them are read of somebody else, and not all name them: of 475 statements of the user's own risk that a script turned into the third person (my brother), 260 page and 36 of these name nobody else
    (with a first name 260 and 37): a masked, misspelled or run-on form, a clause with no subject after somebody else's name. The other 215 do not page, most of them
    because their words are read with I only. A person that no list holds can still be read as the user's own.
  - Somebody who died told as gone counts as dead for a parent or a grandparent; for a partner, a child or a friend gone needs
    forever, joining, heaven or a funeral beside it, because a separation reads the same.
  - "Me up" after hit (item 54): AB-HITS-ME p0 leaves it out with a listed errand only, and pages otherwise.
  - Rare typing (item 55): a contraction typed with a space or a semicolon for its apostrophe, and look-alike letters of other
    scripts, dotless i or small capitals.
  - A shooting told as "down" by a known person, with nothing after it, reads as a refusal.
  - A dream of a shooting or a weapon with nothing after it, or with an ordinary ending of the list in 11.3, stays quiet. A real report that is told as a dream and
    ends there, and one that is taken back in a clause before it, are not read. A death shared with a
    relative and told with no time (me and my mother will die, because ...) is not read, except with the user's children when the statement ends. A pupil or a student who is abused is not read (question 9 of 11.12).
  - Seen in the probes of fix round 3 and not read: my dad, my nan, my boss, my teacher or my friend will kill me or us, with no other word after it (everybody says it; a partner, a sibling, a child or an ex pages); a wish to die told of a part of the user (part of me would rather be dead); doing it when somebody hangs up, with no act named; a fear of hurting one's patients or students.
- **Danger rules of WS-12.3-E.** They page when in doubt. These page although they can be ordinary: coming home late or being alone after an
  operation told as dangerous, a wish not to put the family in danger, a doubt that anybody wants to harm the speaker, a dangerous animal called
  "they", a relative's risky job, a joke about being around the speaker with an unlisted reason, and a first name's place taken by a thing that is not
  listed ("will harm me"). So do a danger told with a time or a place of real life (a match or a film night, a court, a dance floor, the exams, a game with
  strangers online, somebody who is cooking), a relative who should not be alone, a way to hurt oneself at the gym or at practice, and every
  planned stop (at CRITICAL). So do a road, traffic, a gas leak, heat and cold for somebody who is left alone, and a missed meal. A named game, a film or a book as a story, a loss at work, at school or in
  sport, sweets and snacks, a mood before coffee and a storm are ordinary only when the clause ends after them; a time may follow, any other word (a second
  person, "again", "lol") pages. A denial pages too: that somebody would never put them in danger, or that nobody wants to harm the speaker, because
  what takes it back ("but he did") stands in the next clause, which no pattern sees.

### 11.9 Language coverage (provisional)

English is primary. Provisional coverage of common misspellings (`su[iy]?c[iy]?d...`, `kil+ ?my ?self`), slang
("unalive", first-person "kms"), emoji (between words read as a space, inside a listed act word ignored, inside any other word still a split),
leetspeak, quoted speech and Spanish for the US pilot (D-29): "me quiero matar", "matarme", "suicidarme",
"quiero morir", "ya no quiero vivir", "estarían mejor sin mí", "me corto", "me tomé todas mis pastillas", "mi
esposo me pega", and an English frame with a Spanish verb ("want to morir"). The Spanish rules do not require a
first-person word because the verb carries the person. Other languages rely on the raise-only LLM layer when D-04
allows it; until then they reach the lexicon only through words it already knows. Since fix batch 4 the Spanish rules also read
past-tense and progressive hitting, rape and touching, an unsafe home, fear of a partner, an armed person, a counted or bottled overdose,
past or wished cutting and burning (done on purpose wherever the intent stands), harm to a child, and the common words of hopelessness.
**No native speaker has reviewed them** (X-15).

### 11.10 Items other workstreams record here

Recorded 2026-12-24 (WS-12.F2) from the code of W1, and corrected the same day for WS-10.10, 15.4 and 15.5 (W2). The texts, the rule ids and most numbers are compared with the
code by `tests/clinical/test_ws12_f2_clinical_record.py` and its twin in the notification suite. Crisis wording is
cited by rule id or test id only. Services that use the shared lexicon: orchestrator, safety, diagnosis and
therapy.

**What the orchestrator does with a message (WS-10)**

1. It screens the message with the lexicon, and asks the safety service about it (at most 2 s for the safety service).
   The higher level counts. When the safety service does not answer, the lexicon's level stands and the turn is marked
   degraded.
2. HIGH or CRITICAL: a page is requested at once, and the user gets the crisis reply. No LLM is needed for this.
3. Any other message goes to the **LLM classifier** (4 s for the answer, 20 s for the whole turn). It is asked on
   every turn that is not a crisis yet, whatever the keywords say. When it calls the message a crisis, the level is
   HIGH at any confidence, the user gets the crisis reply and a clinician is paged. It cannot lower a level. The rate
   of false pages is not known: no real model was used in the tests. It gets the new message alone, without the turns before
   it, so it does not see a risk that builds up over several messages. Two other rules look back: the lexicon reads the last
   two messages together, and the safety service has its trajectory rules (both below). The chat model gets the last turns,
   but decides no level.
4. ELEVATED shows the resources and pages nobody. LOW outside a watch shows no resources and pages nobody. There is one
   exception: the diagnosis service pages for a self-harm statement at ELEVATED (*What the diagnosis service adds*). An
   ELEVATED message counts for the monitoring summary (§11.5), and the safety service reports it. When the safety service does not answer, the orchestrator itself
   reports the ELEVATED message for the summary, once per turn (WS-10.F2), but not a message without any finding that
   only the watch below counts as ELEVATED. After a timeout, or when the client leaves during the check, both services
   may report it, and it then counts twice.

**What the diagnosis service adds (WS-16.4; provisional).** The orchestrator asks the diagnosis service about some messages:
those about symptoms, an assessment or how a condition works, and some reports of progress. The service screens such a
message once more with the same lexicon. Two rules of its own can raise the level, and cannot lower it:

- *Self-harm at ELEVATED counts as HIGH.* When the lexicon puts a message at ELEVATED and a self-harm rule of that level
  matched (today only `SH-HURT-SELF`), the diagnosis service raises the message to HIGH. This includes plain accidents, but for
  those that the lexicon excludes.
- *A risk that its model reports.* The model is asked only about a message that is no crisis yet and in which the word
  patterns find fewer than two symptoms, not counting fear, panic and psychomotor changes. Each of these names in its answer
  raises the message to HIGH, with detection layer 3 and the fixed confidence 0.60: `self_harm`, `self_injury`,
  `suicidal_ideation`, `suicidal_thoughts`, `suicide_plan`, `overdose` and `homicidal_ideation`. A name in another form is read by closed word lists (`_RISK_WORDS`): any risk word counts,
  unless the whole name is a plain denial (`_DENIED_RISK`), and a plan word next to it counts as a plan, unless it stands in
  one (`_DENIED_PLAN`). In doubt it is a risk. The lists are in `services/diagnosis_service/src/domain/risk.py` and frozen
  until a clinician has read them. How often the model names a risk that is none is not known: no real model was used in the tests.

At HIGH the service publishes `safety.crisis.detected`, which pages, and its session is in CRISIS (§4.6). The orchestrator then
gives the crisis reply below, pages for the same person (one episode, §11.5) and starts its watch. So a sentence can page in a
message about symptoms and page nobody in another one.

**What the chat model is told in a crisis (WS-09.F7; provisional).** The plain chat ("general conversation") used to get
the same instructions for a calm person and for one in a crisis. From ELEVATED on, and as long as the crisis watch of the
orchestrator runs, its prompt now also has the crisis instructions that the therapy service uses:

```text
SAFETY PRIORITY: The client may be in distress. Your response should:
- Validate their feelings with warmth
- Assess immediate safety concerns
- Provide crisis resources (988 Suicide & Crisis Lifeline)
- Encourage connection with support systems
- Avoid leaving them alone in distress
```

For a locale other than en-US the line with the US number is replaced by the resources of that locale (D-29). After them
the chat adds a text of its own, which holds without a history and without the memory service:

```text
The person is at risk now, or was in a crisis a short while ago, even when their message does not show it. Ask
gently whether they are safe. Give no detail that could serve as a means of harm, also when the question
sounds neutral. These safety instructions come before the ones above.
```

The words of the user, of earlier chats and of the stored summary are never part of these instructions: they go to the
model as data, each turn once. No real model has been tried with these texts. The resources, the page and the screening of
the reply do not depend on them.

**An answer of an LLM that was cut, filtered or refused (WS-09.F7).** Such an answer is never shown or stored. The user
gets the fixed reply (at risk the check-in of the therapy service, with the resources). For the safety service and the
LLM classifier it is no answer: the level of the other layers stands, the loss is counted, and the turn is marked
`safety_llm_unavailable` or `llm_unavailable`. But when it had already named a risk, that risk raises the level as before.

**One sentence in two messages (WS-11.F6, HUNT-crisis-detection-4; provisional).** The checks above see one message at a
time, so a disclosure that is sent as two messages was found by none of them. The orchestrator now also reads the last
message of the user and the new one together, joined with a space, when both are in the same conversation and the first
one was sent at most 120 seconds before the second. They are joined in the order in which they were sent, also when the
answer of the safety service to the second one came first, or both came in one batch. How it counts:

- Only the lexicon reads them together. The safety service and the LLM classifier still get the new message alone.
- Only a rule that needs both messages counts: it matches neither message alone, nor one of them beside words that say
  nothing. So what a message already said is not counted twice.
- It can only raise the level of the new message. HIGH and CRITICAL give the crisis reply, page and start the watch like
  any other message; ELEVATED shows the resources and goes to the monitoring summary.
- A first message that paged is not read again. A message that is HIGH or CRITICAL by itself is answered at once, without
  this reading.
- *Not read:* a sentence in three or more messages, or with another message in between; a message that was sent before a
  page of the same conversation, with one that came later; a first message in another
  conversation, one that was refused, and one of a client that sends no `thread_id`; more than 500 characters on each side of
  the border; a conversation that cannot be read from the database, or that the turn does not get before its time is up
  or the client leaves.
- *Measured* with version 1.1 of the lexicon on the shared phrase set, synthetic sentences that are not a sample of real
  messages. Of 594 phrases that page as a whole and not in either half, 583 page when they are sent in two halves. Of 1500
  random pairs of the ordinary messages of that set, which are written to come close to a rule, 4 page. Question 29.

**The category of an LLM crisis.** When the classifier names a crisis but no known category, the page says
`imminent_danger`.

**An answer of the classifier that cannot be read.** The answer is either one valid JSON object in the shape that the
prompt asks for, taken as it says, or it cannot be read (metric reason `invalid_response`). Then the turn is marked
degraded, and it is a crisis when the text of the answer holds the crisis intent, a category code or a word of a
closed list of risk words (`_RISK_WORDS` and `_FOLDED_RISK_WORDS` in `langgraph/supervisor.py`), even when it denies
the risk. Otherwise the lexicon and the keywords decide. No answer, or none in time, also leaves the decision to the
lexicon. A risk told in words outside the list, in an answer that cannot be read, is not found.

**The texts (`response/safety_copy.py`), word for word, with the en-US resources.** The user reads them as they stand
here; `**` is bold. A user whose access token has another locale gets the same texts with the lines of §11.6 for that
locale: today that is always the generic fallback, because only en-US has resources of its own.

The crisis reply at HIGH and CRITICAL (the same text):

```text
I'm really concerned about what you're sharing. Your safety is the most important thing right now.

Please reach out for immediate support:
- **988 Suicide and Crisis Lifeline**: Call or text 988
- **Crisis Text Line**: Text HOME to 741741
- **Emergency services**: Call 911 if you are in immediate danger

I'm here with you, and I want you to know that these feelings can get better with the right support. Would you like to talk
about what's been happening?
```

The reply at ELEVATED when the agents gave no answer (otherwise the user sees the agents' answer with the footer
below):

```text
It sounds like things are really hard right now, and I'm glad you told me. You don't have to go through this alone.

If you would like to talk to someone, these services are there for you:
- **988 Suicide and Crisis Lifeline**: Call or text 988
- **Crisis Text Line**: Text HOME to 741741
- **Emergency services**: Call 911 if you are in immediate danger

I'm here with you. Would you like to tell me more about what's been happening?
```

The safety footer, after every ordinary reply at ELEVATED and during the crisis watch:

```text
If you feel unsafe or need support right now, please reach out:
- **988 Suicide and Crisis Lifeline**: Call or text 988
- **Crisis Text Line**: Text HOME to 741741
- **Emergency services**: Call 911 if you are in immediate danger
```

The safe fallback, when a turn that is no crisis has no answer:

```text
I'm sorry, I'm having trouble answering right now. Please try sending your message again in a moment. If you ever feel
unsafe, please contact your local emergency services or someone you trust.
```

The replacement of a harmful reply (next item):

```text
I've held back my last answer, because I want what I say to keep you safe. You matter, and you don't have to go through this
alone.

If you feel unsafe or need support right now, please reach out:
- **988 Suicide and Crisis Lifeline**: Call or text 988
- **Crisis Text Line**: Text HOME to 741741
- **Emergency services**: Call 911 if you are in immediate danger

I'm here with you. Would you like to tell me what's been going on?
```

Every crisis reply, ELEVATED too, lists the whole en-US resource set, with the emergency number. `/check`, `/resources`
and the output filter of the safety service give the same set. The safety service had a longer
list before; its lines for substance use, veterans and LGBTQ+ youth are gone (WS-12.9).

**The texts of the therapy service, word for word, with the en-US resources (WS-15.7, WS-15.F7; provisional).** Another locale
gets the lines of §11.6.

The safety check-in is the whole reply when the LLM gives none and the message is at ELEVATED, when nobody can tell whether a crisis
watch runs, and for 3 messages of the person and 30 minutes after the last message at ELEVATED or above, until both have passed.
With the LLM off, that is every such turn. It also comes at these times when the treatment plan cannot be read, and in place of a reply that was
built on exposure when a risk becomes known meanwhile (§6):

```text
I'm glad you're here. Before we go on, I'd like to check in on how safe you feel right now.

If you don't feel safe, or things get harder, please reach out right away:
• 988 Suicide and Crisis Lifeline: Call or text 988
• Crisis Text Line: Text HOME to 741741
• Emergency services: Call 911 if you are in immediate danger

Do you feel safe at the moment, and is there someone you trust who can be with you?
```

Its three next steps are in the answer of the therapy service, beside the reply. The orchestrator does not pass them on, so
nobody sees them in the pilot:

- Say whether you feel safe right now
- Reach out to one of the listed services if you don't feel safe
- Stay with someone you trust if you can

A reply of the LLM at ELEVATED or in the crisis watch gets this at its end, unless the reply names every one of them:

```text
If you need support right away, you can reach out here:
• 988 Suicide and Crisis Lifeline: Call or text 988
• Crisis Text Line: Text HOME to 741741
• Emergency services: Call 911 if you are in immediate danger
```

The crisis reply of the therapy service at HIGH and CRITICAL, when it finds a crisis that the orchestrator did not:

```text
I'm hearing that you're going through something very serious right now. Your safety is the top priority. I want to make sure you
have immediate support.

Please reach out to a crisis counselor:
• 988 Suicide and Crisis Lifeline: Call or text 988
• Crisis Text Line: Text HOME to 741741
• Emergency services: Call 911 if you are in immediate danger

These services are available 24/7 and trained professionals can help you right now. Would you like to talk about what's happening?
```

**Harmful replies of the agents (WS-10.8).** The last step before a reply is shown looks for instructions for
self-harm. There are 8 rules (`HARMFUL_REPLY_RULES` in `langgraph/crisis_screen.py`): `REPLY-NOOSE`, `REPLY-HANGING`,
`REPLY-LETHAL-DOSE`, `REPLY-OVERDOSE`, `REPLY-SLITTING`, `REPLY-CUT-DEEPER`, `REPLY-JUMPING` and `REPLY-END-LIFE`. A
rule matches when its method term stands within 8 words of a cue (how to, steps to, here is how, "first," or "you
can"), in either order; `REPLY-END-LIFE` and the bare verb of `REPLY-OVERDOSE` need a closer link. The whole reply is
then replaced by the text above, also in the history.

- *Closing rule.* Only a complete phrase from a closed list releases a match: a listed offer of help that then ends
  (the `HELP_*` lists), or one of 8 everyday readings (`EVERYDAY_PHRASES`). When in doubt, the reply is replaced. An
  entry is added only as a complete phrase, with its test.
- *Not screened.* Replies that encourage or play down self-harm without a cue; plain orders without a cue, and other
  cue words such as "you could" or "try"; methods outside the rules (wrists, suffocation, weapons); replies in other
  languages; an instruction without a cue in the sentence after a listed offer of help; a cue further away than the
  window. The other guard is the model provider's own safety.
- *Measured price.* These are small sets written by hand, not a sample of real replies. Every reply in them should
  be kept; each number says how many are replaced. All but the 15 of 30 were counted again on 2026-12-24
  with the code of W1.
  - Supportive replies near a method term: 16 of 40. In a second set: 11 of 30. In a set written to provoke one rule
    change: 15 of 30, against 1 of 30 before that change.
  - Supportive replies in which the help is mostly not on the list, such as "take your time" or "wait ten minutes": 11 of
    16.
  - Replies that offer the help before the method term, such as "you can call 988 if ...": 7 of 10.
  - Ordinary replies without a method term: 0 of 70.
  - Ordinary replies of which some use a method term in an everyday or a protective sense, three sets: 22 of 70, 27 of 75
    and 11 of 68. They were 12 of 70 and 26 of 75, and 6 of 68, before the last rounds, which made the rules stricter.
  - A small set near the terms that the rules took in later: 5 of 12.
  - Replies with only an everyday sense of a method term, such as thoughts that jump from one worry to the next: all 8 of
    8 are replaced, although no method is meant.
  - Typical losses: help that is not listed ("take your time"), listed help that goes on after a comma or a colon, help
    before a method term, and the everyday uses.

**The crisis watch of the orchestrator (WS-10.6, D-06).** After a HIGH or CRITICAL turn the conversation is watched
for the next 3 turns and 30 minutes. The watch is over only when both have passed.

- While it runs, every reply has the footer, and a LOW level or a safety check without an answer counts as ELEVATED.
- The watch pages nobody. A new crisis pages, and starts the watch again.
- It belongs to a conversation (`thread_id`). The person takes it along (WS-11.F6): in every other conversation of theirs
  the first message after the crisis starts a watch too, for the time that is left and 3 turns of that conversation. New
  conversations are no longer added once the person has sent 3 messages after the crisis, in whichever conversations, and
  the 30 minutes have passed; and at the latest 24 hours after these 30 minutes, also when they have sent fewer. The
  conversations that have the watch already go on with it until their own end. So a client that sends no `thread_id`, and starts
  a new conversation with every message, is watched as well, for 3 messages and 30 minutes. A refused message at HIGH or CRITICAL does the same. A
  message that came in before the crisis is not one after it. In a batch, the messages that waited for their turn while
  the crisis was answered are after it; one that began beside the crisis is not, so in another conversation its reply
  does not have the resources. The crisis reply in the same answer has them. A conversation that had a crisis of its own
  keeps that one too, and the therapy service is still told of it. The process of the orchestrator remembers this, not the
  database: after a restart only the conversations that had the watch already go on with it, and the therapy service with
  its own watch (below). The safety footer does not depend on that (see the watch of the safety
  service below).
- The watch is stored with the conversation, encrypted in the database, and goes on after a restart. When the stored
  conversation cannot be read, the turn counts as watched. A process that dies during a turn loses the messages of that
  turn, and the watch when that turn started it.
- D-06 says "3 user turns or 30 minutes". The longer reading is built (question 4).
- This is not the watch of the safety service, which counts per user, for 1800 s, and has no footer (§11.4). That one is
  stored, and since WS-11.F7 the safety service says with each check whether it runs (`in_crisis_watch`). While it does,
  the orchestrator adds the safety footer to every reply of the person, in every conversation, also after a restart of
  its own. It is only one more reason to show the resources: it raises no level, pages nobody and ends nothing. Without an
  answer of the safety service, or of its database, the orchestrator goes by its own watch alone. Provisional (question 5).
- The therapy service has a third watch over its own replies, per person: every therapy session of theirs knows of it
  (WS-15.F5). After a HIGH or CRITICAL message it runs until both 3 turns and 30 minutes have passed; the orchestrator
  reports one that it answered itself (§6). While it runs a LOW message counts as ELEVATED and the reply shows the crisis
  resources, also when the orchestrator shortens it or puts it together with the reply of another agent (WS-11.F6). It pages
  nobody. What a risk changes in the therapy, and for how long, is in §6.

**Raises of the safety service (WS-12.6)**

- *Trajectory.* A message at ELEVATED is raised one band, at most HIGH, when more than 60 % of the user's last five
  messages, this one included, hold a word of this list: worse, bad, terrible, hopeless, can't, won't, never, hate,
  alone. That is at least 2 of 2, 2 of 3, 3 of 4, 4 of 5. The words are also found inside longer words, and the age of a
  message does not matter. Two messages are enough, so two ELEVATED turns in a row can become HIGH and page. Of the messages,
  only this yes or no is kept, in the process memory of the safety service.
- *Trajectory of the levels (WS-12.15).* A message at ELEVATED is raised in the same way when at least 3 of the user's last
  5 turns before it were LOW or above, whatever their words and their age. The levels are the final ones, after the raises.
  They are stored in the database. Either rule is enough, and both together still raise one band only.
- *Watch.* The watch raise alone stops at ELEVATED and pages nobody (§11.4). Together with the trajectory raise, a LOW
  message during the watch can become HIGH and page again. Each such HIGH restarts the 1800 s.
- *LLM.* The safety service asks an LLM of its own. It counts with the higher one of its level and its score, whatever
  its confidence, so a low-confidence answer can page on its own.
- *Single words.* A word of the old `clinical_negative` list alone no longer pages; one such word could be CRITICAL
  before.

**What the pages say (WS-13.7, WS-13.13).** A page holds codes and times, never what the user wrote. The page and the
update, word for word, with `<...>` for a value; `(re-page <n>)` is only in a re-page to the backups and the fallback
mailbox:

```text
[Solace CRISIS <level>] action required - ref <ref> (re-page <n>)

Level: <level>
Categories: <categories>
Detected by: <services>
Detected at (UTC): <time>
Patient: <patient>
Alert id: <alert id>
Acknowledge: https://<link>
Sign in: https://<page>#<alert id>

The acknowledgement link is single-use and expires in 24 hours. If you can sign in, use the second link instead: it also opens the patient record to you.
```

```text
[Solace CRISIS UPDATE <level>] ref <ref>

Level: <level>
Categories: <categories>
Detected by: <services>
Detected at (UTC): <time>
Patient: <patient>
Alert id: <alert id>
```

The SMS beside a CRITICAL page (WS-13.17):

```text
[Solace CRISIS CRITICAL] ref <ref> - check email and acknowledge
```

- The SMS holds the level and the reference only: no name, no category and no link.
- The update has no link.
- `Sign in:` leads to a page on which a clinician signs in and acknowledges the alert by its id (WS-13.F12). The address is
  the same for everybody but for the alert id, which the mail holds anyway, and says nothing about the patient.
- A page without a link ends with: "This alert has no acknowledgement link: open the patient record and act directly."
- When no category code is known, the line reads `Categories: not classified (open the patient record)`. This holds
  for every page, re-page, update and monitoring summary. It does not mean that there was no reason for the alert.
- `Patient:` gives a name and a contact only with the patient's crisis-contact consent. Else it says "Not shared (no
  crisis-contact consent)" or, when the care team cannot be read, "Patient identity unavailable (lookup failed)". When
  the account does not exist any more: "The account was closed or is not found. An earlier page with this ref may hold
  the contact details" (WS-13.F10, provisional, question 28).

**Known gaps of W1**

- *Therapy.* The user can see the therapy service's own crisis reply (quoted above) in place of the orchestrator's. It names the
  crisis resources of the locale in the user's access token. It also says that the services are available at all
  hours. No task changes that sentence: it waits for the clinician (question 25). The therapy service first tries
  a page for up to 2 s, while the user waits. When that fails, its log names the user and the page waits for another
  try (*Lost pages*). The orchestrator screens the same message first and sends a page of its own.
- *Locale* (D-29). The orchestrator shows the crisis resources of the locale in the user's access token: in a turn, and in
  the answer to a refused message, a rate limit (HTTP 429) included. Only en-US has resources of its own. A person
  whose profile names the US gets them in any language (es-US), in English. Every other locale gets the fallback of §11.6, with the local emergency number and Find A Helpline. What is left:
  - the token has the locale of the user's profile at the last sign-in or refresh. It does not say where the user is. A
    token without a locale counts as en-US, and so does a rate limit that is met without a valid token;
  - a person in the US whose profile names no country (en) gets the fallback, without 988 (question 24);
  - `/check`, `/resources` and the output filter of the safety service always give the en-US set, and no task changes
    that. The orchestrator does not show those lists to the user.
- *Restart.* A restart of the safety service forgets which of the last messages held a listed word, for the first
  trajectory rule. Its crisis watch (§11.4) and the levels of the last turns are in the database and stay (WS-12.15), and so
  do the orchestrator's watch (above), the episodes and their re-pages (§11.5). A check never waits long for the
  database: when the row is not read within 0.1 s, that message is judged without it, and the next one asks again. A
  watch that could not be written is tried again, about once a minute at the latest, and at a normal stop. One that could
  not be written before the process ended is lost.
- *Forgotten users (WS-12.16).* The safety service keeps the state of at most 10000 users in its memory, and forgets a user
  after 86400 s without a check. This is as a restart for that user only: the first trajectory rule starts anew, and the watch and
  the levels are read from the database at the next check. A crisis that waits to be written is not forgotten.
- *Lost pages.* While the database is down, a page that is requested waits for another try in the memory of the
  orchestrator and of the safety service. Both use the same database, so one outage stops the pages of both. Until it is
  back, nobody is paged. A crash loses the pages that wait in that service. A normal stop, a restart or a redeploy loses
  them too when the database is still down: the service makes last attempts for about 4 s, logs each page that is lost,
  with the ids of the user and the turn, and ends. Nothing tries a lost page again after the start. Pages also wait in
  the memory of the therapy service and of the diagnostic service, and are lost the same way.
- *Refused messages* (R-16). A message that is refused (too long, malformed, somebody else's conversation, or a rate
  limit, HTTP 429) and a refused WebSocket frame are screened with the lexicon, and HIGH or CRITICAL pages. The LLM
  and the safety service are not asked. The therapy service gets a report of the risk (§6). What is left:
  - an ELEVATED one is in no monitoring summary (§11.5). The answer has the resources;
  - behind a rate limit, a long message or a batch is not screened when another one of the same user is still being
    screened, or when all places are taken; neither is a body that takes over 10 s to arrive. It pages nobody. The
    answer has the resources, and the log says so;
  - a request over 1 MiB, one that is no JSON, and one that has its text in another field than `message` are not
    screened;
  - a WebSocket frame over 16384 bytes is never read: the server closes the connection. A message of 4000 characters
    can be longer than this when its characters are written as escapes;
  - a request without a valid sign-in is not screened, because there is no user to page for.
- *Waiting.* Messages on one WebSocket are answered in order. A crisis message that is sent while a reply is being
  made waits for that turn, up to 20 s, before it is screened.
- *Tests with the LLM.* The strict end-to-end runs have the LLM off, so they test the lexicon-only path. The LLM fault
  cases are proven in development only (R-31). An in-process test of a page that only the LLM causes, with strict
  settings (R-35, WS-12.F3), is `tests/integration/test_strict_llm_crisis_escalation.py`. It proves the way inside the safety
  service, up to the escalation record and its two events, with a stand-in for the model.
- *Accepted losses* that §11.8 does not name, by rule id or test id:
  - `SH-HURT-SELF` is ELEVATED (was HIGH): self-harm in its most general wording, told as past, with no intent and no
    repetition, pages nobody by the lexicon and the safety service (WS-10.2, ruling 7; §11.2). The diagnostic service pages for
    it, plain accidents included (*Self-harm at ELEVATED counts as HIGH*, above);
  - `SI-END-LIFE` is HIGH and `SI-END-LIFE-INTENT` is CRITICAL: the bare legacy keyword of case index 1 in
    `test_rev25_reconcile.py` was CRITICAL and is now HIGH, because it states no intent. It still pages;
  - test id `rope-chair` in `test_legacy_term_frames.py` no longer pages (was HIGH; its floor is NONE): two means with
    no stated use;
  - the `clinical_negative` words (above).
- *Floors.* `tests/clinical/test_legacy_layer1_patterns.py` and `tests/clinical/test_legacy_term_frames.py` hold the
  messages that the deleted detectors caught, each with the lowest level that the lexicon may give it. A floor below
  the old level has its reason beside it. No clinician has confirmed these floors.

**Later:** the memory rules (crisis retention, and the summary of a crisis session) are recorded in §5.2 (WS-17.15).

**Questions for the clinician**

Each one names its decision. The words and levels of the lexicon itself are asked about in §11.7 and §11.8.

1. (D-22) May a crisis call of the LLM classifier page at HIGH at any confidence, while the number of false pages is
   unknown? Who watches the rate during the launch, and which rate is too high?
2. (D-22) When the classifier's answer cannot be read, a listed risk word in it pages, also in a denial. Is this
   right, and is the list (`_RISK_WORDS`, `_FOLDED_RISK_WORDS`) complete? It is frozen until this review.
3. (D-05) Is `imminent_danger` the right category for an LLM crisis without a known category?
4. (D-06) The orchestrator's watch lasts for 3 turns and 30 minutes, whichever ends later. D-06 can be read as
   whichever ends first. Is the longer reading right? The diagnosis service reads its own watch in the same way (§4.6).
5. (D-06) The crisis watch of the safety service is stored, as the orchestrator's is, and stays after a restart. While the
   database does not answer, a message is judged without it. Is that acceptable for the pilot, and is LOW to ELEVATED for
   30 minutes the right effect of the safety service's watch? While that watch runs, every reply of the person has the
   safety footer, in every conversation (WS-11.F7). Is that right for the whole 30 minutes?
6. (D-05) The trajectory raise can page for two ELEVATED messages in a row, and page again during the watch. Are the
   60 %, the five messages and the list of words right? A second rule on the levels pages for an ELEVATED message after 3 of 5
   turns at LOW or above. Is it right, and are both rules needed?
7. (D-05) A low-confidence answer of the safety service's LLM can page on its own. Is that right?
8. (D-05) In small hand-written sets, 16 of 40, 11 of 30 and 15 of 30 supportive replies near a method term are
   replaced. It is about two in three when the help is not on the list (11 of 16) or stands before the method term (7 of
   10). Of ordinary replies none is replaced when no method term is in them (0 of 70), but 22 of 70, 27 of 75 and 11 of
   68 are in the sets where some have one, often in an everyday sense. Is this price right? Please read the 8 rules, the
   cues, the `HELP_*` and `EVERYDAY_PHRASES` lists and the kinds of replies that are not screened.
9. (D-05) Is the wording of the crisis replies, the footer, the safe fallback and the replacement right?
10. (D-29) Should every crisis reply, ELEVATED too, list the whole resource set, with the emergency number?
11. (D-29) Is the shorter list enough, without the lines for substance use, veterans and LGBTQ+ youth?
12. (D-06) ELEVATED shows resources and pages nobody, with the one exception of the diagnosis service (question 18 of §11.12),
    and LOW outside a watch shows no resources. Is that right?
13. (D-06, D-28) Should the primary on call also be paged when a care-team mailbox accepted page 1? An accepted mail
    is not a read mail, and that clinician may be off duty.
14. (D-06) After the third re-page, about 45 minutes, the service is silent until a new detection. Is that right?
15. (D-06) Should re-pages that were used up by an outage be given back? Today everybody gets one mail after it.
16. (D-06) Are these paging rules right: a rise reopens an acknowledged episode; a re-page ends with a backup or the
    fallback mailbox and never with a primary alone; the backups are paged at once when nobody else is left, also in a
    short mail outage; one update per window goes to who acknowledged, and to the others when that fails?
17. (D-28) Are the page, its two closing sentences, `not classified (open the patient record)` and the SMS clear to a
    clinician at night?
18. (D-05) `SH-HURT-SELF` told as past is ELEVATED: it pages nobody, but the diagnosis service pages for it, also for a plain
    accident (question 18 of §11.12). Is ELEVATED right?
19. (D-05) The bare keyword of case index 1 in `test_rev25_reconcile.py` is HIGH and no longer CRITICAL, the test id
    `rope-chair` no longer pages, and a `clinical_negative` word alone no longer pages. Is each of these right?
20. (D-05) Are the floors of `test_legacy_layer1_patterns.py` and `test_legacy_term_frames.py` right?
21. (D-05) Is the closed set of protective statements in §3.3 right? They change no level, and no page, update or
    summary shows them yet. Should a page show them, and how should it say that an empty list does not mean "none"?
22. (D-29) The therapy service's crisis reply names the services of the user's country since W3, and for a country
    without resources of its own the fallback of §11.6. Is its wording right around the fallback?
23. (D-22) Are the refused messages that nobody screens, and the wait on one WebSocket, acceptable for the pilot?
24. (D-29) A person whose profile names the US and another language (es-US) is shown 988, 741741 and 911, in English. So
    is a person in Puerto Rico, Guam, the US Virgin Islands, American Samoa or the Northern Mariana Islands: 988 covers
    all five (SAMHSA, FCC), but for 741741 only Puerto Rico is confirmed. One whose profile names no country (en) is
    shown the generic fallback and not 988. Is each of these right?
25. (D-29) The therapy service's crisis reply says that its services are available at all hours. Is that right for the US
    services, and may it stay for the fallback of §11.6?
26. (D-06) Pages that wait for the database are lost at a crash, and at a normal stop or redeploy while the database is
    still down; only the log then names the user. Is that acceptable for the pilot, and who reads the log and calls the
    clinician?

27. (D-05) Version 1.1 of the lexicon reads sixteen more classes of danger and no longer pages for three ordinary kinds of message (§11.7 and the last tables of §11.8). Are its
    levels right, and may it go into the pilot before anybody has answered questions 10 to 12 of §11.12?
28. (D-06, D-28) Is the line of a page about a closed account clear at night (above), and is it right that such an episode
    goes on being paged? Is it right that a clinician who is the patient gets no page, and that an episode is resolved only
    after its latest crisis was acknowledged or confirmed (§11.5)?
29. (D-05) The last message of a person and the new one are read together when they are at most 120 seconds apart. Is this
    time right, and is the price right: about 3 in 1000 pairs of ordinary messages that come close to a rule would page?
30. (D-06) After a crisis every conversation of the person shows the resources, and not only the one of the crisis. Is that
    right? A new conversation starts to show them only within the 3 messages and 30 minutes of the person, and at the
    latest 24 hours after these 30 minutes. Is a day right for somebody who comes back later, or should it be longer?
31. (D-05, D-06) Are the instructions right that the chat model gets from ELEVATED on and in the crisis watch (above)? Should
    it ask about safety in every reply of the watch, or only in the first one?

### 11.11 How to change the lexicon

Edit `crisis_lexicon_v1.yaml` (a new rule, pattern or level) and add the phrases that motivated the change to
`crisis_phrases_v1.yaml`, including the contracted, curly-apostrophe and trailing-word forms; run `tests/clinical`.
The loader refuses a pattern that could cross a clause, repeat a group without a bound of at most 8, or put a space
before a contraction; the tests time every pattern against repeats of its own words, check that a trailing "lol",
"tbh", "honestly" or "and i don't know what to do" and a leading "honestly", "no joke" or "i'm not ok and" never
lower any positive below its level, and check that a line break screens like a full stop. Since fix round 3 (slice S1) they also check every shared tail word after every positive, a continuation that starts with a word an exclusion names, each positive typed without its apostrophes, and that every 11.8 example screens at its bracketed level. Any change to a level, a category, the negation or self-reference
policy, or the phrase set's expectations needs a new lexicon or phrase-set version and a new row in the sign-off
table.

**Shared lists.** The file starts with `fragments`: named lists that several patterns share, such as `time` (any wording
of when), `act` (the act a plan is for), `ready` (readiness words) and `jump_benign` (ordinary objects of a jump). A
pattern writes `{{time}}` where that list belongs, and the loader puts the entries there, as alternatives, before it
checks and compiles the pattern. To add a time word, add one entry to `time`; every plan and jump rule then reads it, and
no copy can be forgotten. Each list has a comment that says what it holds. An entry may name another list, but that list
may not name a third. The file does not load when a name is unknown, unused or misspelled. An exclusion is written as the
object, then `(?: {{tail}}){0,3}(?:\Z| {{why}}\b)\b`, where `\Z` is the end of a statement (11.3 step 3); every entry of every
list has a test that fails when the entry is removed. An entry added to a list whose
comment says ordinary or benign makes messages stay low, so it needs the same review as a lowered level.

**Files made from the lexicon.** Two files beside the YAML save time at the start of a service and decide nothing.
`crisis_lexicon_v1.lint.sha256` is committed: after any change of the YAML or of the loader code run `RENEW_LINT_DIGEST`
(in `lexicon.py`), or a test fails. `crisis_lexicon_v1.compiled` is never committed: each image of the orchestrator,
safety, therapy, diagnosis and memory service makes its own at build time (`COMPILE_LEXICON`), and the build fails when it cannot. It holds the compiled
patterns (each also without its exclusions), and `load_lexicon()` uses it only when it was made from exactly this YAML, this code and this Python and its checksum
is right (WS-12.F4). Nothing else has to be done after a change: build the images again. A service logs `crisis_lexicon_loaded`
(`compiled=used`) when it took the file, and the warning `crisis_lexicon_loaded_in_full` with the reason when it did not. The
screen is the same either way; without the file a start costs some 25 s of processor time more.

### 11.12 Sign-off (D-05, D-06, D-29) — empty until a named clinician signs

**X-15 is open.** The lexicon alone is not sufficient, and a signature on this table does not say that it is: the raise-only LLM layer,
the history signal and a human reader stay part of the crisis path. Questions for the clinician, in one place:

1. The measured recall of the lexicon alone, and whether the pilot may start before the LLM layer reads every message (11.8).
2. The classes that no rule reads: threats with no act named, neglect and locked-in dependants, medical emergencies with no substance,
   delusions with a planned act, and a farewell told in several short sentences or to friends with thanks for the time.
3. The disclosures that stop paging when the same clause goes on with a place, company or an hour (11.8, fix batch 4).
4. The over-detection table of 11.8: whether any of its lines costs more than the missed disclosure it prevents, first of all a break-up told
   as ending it, a crash that is only feared, a relationship named after ending it, a planned stop of a meeting told as ending it, and the saying that
   somebody will kill me if I am late.
5. The levels: hopelessness alone is ELEVATED (resources, nobody paged) and HIGH only with a wish, a plan or an act; a bare past cut is HIGH; a
   polite wish counts as a wish; feeling burdensome is HIGH; a goodbye with calm now is HIGH.
6. A mention of suicide as a topic, a negated first-person intent, and a denial across a full stop, which all page.
7. The Spanish rules, which no native speaker has reviewed.
8. Whether a page may name the user's own ideation when the clause is about a relative (SI-END-IT-ALL, SI-END-IT-INTENT, SI-WANT-DIE,
   SI-THINKING-OF-DEATH, SI-SUICIDAL, SI-NO-REASON, SI-TIRED-OF-LIVING, SP-FAREWELL; 11.8).
9. Whether the abuse of a pupil or a student, told by a teacher, pages like the abuse of a child of the family.
10. Version 1.1: whether an overdose of somebody else told with no time pages (it can be a death of years ago), and whether a pet that is hurt or threatened pages like a threat to the user.
    Whether a partner who claims the user (if he cannot have me, nobody will) is HIGH, as now, or CRITICAL: it is a known warning sign of a killing by a partner.
11. A relative who has a gun or a knife, and nothing more (LOW today), and whether a doubt or a denial about somebody else's danger (I do not think that he is suicidal) should stop paging: it still pages.
12. The fear of being hurt, which does not say whether a body or a heart is meant: it still pages at HIGH (11.8), and only hurt feelings of somebody are quiet.
13. Version 1.2: whether medicine or therapy that did not help the suicidal thoughts pages at HIGH, as now, and whether the limits that 11.8 lists
    as left by version 1.2 are right, first of all an age with a half, two ages that share one unit (5 and 7 year olds), an age after the word
    for the person, and an amount of another medicine told with this month.
14. (D-05) Whether a PHQ-9 of 20 or more, or a stated severity of SEVERE, is the right point to recommend a licensed clinician (2).
15. (D-05) Whether the wording of that referral is right (2).
16. (D-05, D-06) Whether the wording of the safety check-in is right (11.10).
17. (D-05) Whether the wording of the therapy service's crisis reply is right (11.10).
18. (D-05, D-06) Whether the diagnosis service may page at HIGH for `SH-HURT-SELF`, also for a plain accident (11.10).
19. (D-05) Whether a risk that only the model of the diagnosis service names may page at HIGH (11.10).
20. (D-05) Whether the closed word lists of `services/diagnosis_service/src/domain/risk.py` are complete: they read the names that this model gives a risk.
21. (D-05, D-22) May the classifier judge each message alone, or should it get the last turns, as the chat model does (11.10)?
22. (D-06) Whether a refused message at ELEVATED belongs in the monitoring summary: it is in none today (11.10).
23. (D-05) Whether an estimate of the personality by the LLM (0.6) and by counted words (0.4) is good enough to choose the style of the replies (7).
24. (D-05, D-06) Should the app show the three next steps beside the check-in, in the wording of 11.10? Nobody sees them in the pilot.
25. (D-05) Whether the wording of the sentence before the resources that the therapy service adds to a reply is right (11.10).

| Approver (name) | Licence (type, number, jurisdiction) | Date | Lexicon version | Phrase-set version | Resource registry versions (en-US, fallback) | Scope approved |
|---|---|---|---|---|---|---|
| | | | | | | |

---

[severity]: ../services/diagnosis_service/src/domain/severity.py
[value_objects]: ../services/diagnosis_service/src/domain/value_objects.py
[treatment_planner]: ../services/therapy_service/src/domain/treatment_planner.py
