# Solace-AI Clinical Validation

> ℹ️ **Strongest doc, two attribution fixes (flagged 2026-07-21).** The clinical thresholds here are verified in code. Two corrections: the H-13 contextual crisis regexes live in the **therapy** service (`therapy_service/src/domain/service.py:333`), not the safety Layer-1 detector; and "ESCALATE blocks insight generation" references code that doesn't exist (ESCALATE is a label with no gating). Accuracy items REV-25/26/27/28/29/30 + A4 are now **code-reconciled to the documented claims** (2026-07-30) and await clinician sign-off — see **§10** below.

> **Crisis lexicon v1 (2026-12-01, WS-12.3) — PROVISIONAL, pending D-05 clinician sign-off.** Crisis screening now
> runs on one shared lexicon (`src/solace_clinical/crisis_lexicon_v1.yaml`, `screen_text`) with max-only fusion,
> clause-bounded negation and a 435-positive / 180-negative phrase set every detector must pass. It changes
> patient-facing behaviour (hopelessness alone no longer pages; bare words such as "pills" or "cutting" no longer
> page; some legacy CRITICAL terms are now HIGH). See **§11**, including its empty sign-off table, before launch.

> **Audience**: Licensed clinicians evaluating the MVP.
> **Purpose**: Explicitly state what Solace-AI implements per clinical
> standards, where it deviates, and where clinician oversight is required.

This document is the single source of truth for the published papers,
clinical guidelines, and diagnostic manuals that Solace-AI's reasoning
and scoring code trace back to. It is referenced from inline code
comments via docstring citations.

---

## 1. Questionnaire scoring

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
- **Source**:
  [`services/diagnosis_service/src/domain/severity.py`][severity].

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

### 1.4 PHQ-15 (Somatic Symptoms)

- **Citation**: Kroenke K, Spitzer RL, Williams JBW. 2002. "The PHQ-15:
  Validity of a new measure for evaluating the severity of somatic
  symptoms." *Psychosom Med* 64(2): 258-266.
- **Implemented thresholds**: 0-4 Minimal / 5-9 Mild / 10-14 Moderate /
  15+ Severe.

---

## 2. Stepped care and treatment response

- **Citation**: NICE Clinical Guideline 90 (2009, updated 2022).
  "Depression in adults: recognition and management."
- **Stepped-care levels**: classified by PHQ-9 score at baseline,
  evaluated for treatment response after 4-6 weeks per UK NICE
  recommendation.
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

### 3.1 Four-layer crisis detection (Solace-AI specific)

- **Layer 1 — Keyword / regex**: deterministic pattern match for
  canonical crisis phrases.
- **Layer 2 — Sentiment / risk scoring**: hopelessness, despair,
  emotional valence.
- **Layer 3 — Temporal pattern**: trajectory monitoring (M-03:
  includes CRITICAL-level users in the deteriorating check; a worsening
  CRITICAL-level trajectory fires a `TrajectoryAlertEvent`).
- **Layer 4 — LLM assessor**: contextual judgement for nuanced intent,
  sarcasm, passive vs active ideation.

### 3.2 Crisis-keyword contextualisation (H-13)

The Layer-1 detector distinguishes "harm reduction strategies" (benign
therapy language) from "harm myself" (self-directed crisis) via
contextual patterns:

- `\bharm\s+(myself|herself|himself|themselves|me)\b`
- `\b(in\s+danger|dangerous\s+to)\b`

Bare occurrences of `harm` or `danger` in non-self-directed contexts
do not trigger escalation.

### 3.3 Protective factors (H-06)

Protective factors (social support, treatment engagement, coping
skills, positive outlook, family connection) reduce the numeric risk
score by up to 15% of their weighted strength. **Invariant**: the
crisis-level category is NEVER downgraded from CRITICAL to a lower
level by protective factors. A user reporting suicidal ideation plus
strong supports is still escalated — evidence base is too weak to
"talk ourselves out" of a flagged CRITICAL.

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

---

## 7. Personality model

- **Big Five / OCEAN**: Costa & McCrae 1992. *NEO PI-R Professional
  Manual.*
- **Ensemble weights** (H-22): RoBERTa-fine-tuned 0.5 + LLM zero-shot
  0.3 + LIWC features 0.2.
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
- **Crisis escalation is mandatory**: HIGH and CRITICAL assessments
  auto-escalate to the on-call clinician pool; the system does NOT
  wait for user consent before alerting.
- **Not FDA-cleared**: no investigational device exemption claimed.
  Out-of-scope per MVP.
- **No published RCT**: out-of-scope per MVP; planned post-MVP.

---

## 9. Deviations summary

| ID | Deviation | Rationale |
|----|-----------|-----------|
| PCL-5 (§1.3) | 10-item halved screener | brevity for AI-mediated use; full PCL-5 required for formal dx |
| ESCALATE tier (§4.5) | New confidence tier below LOW | prevent silent insight generation on dangerously uncertain cases |
| Protective-factor floor (§3.3) | Never downgrade CRITICAL | patient safety conservatism |

---

## 10. Clinical-accuracy reconciliation (REV-25..30, A4) — code now matches claim, **pending D2 clinician sign-off**

2026-07-30 (Stage 1 · A3/A4): the six clinical-accuracy drifts flagged in the
header note were reconciled — the **code was changed to match the documented
clinical claim** (each via a failing Prove-It test first, then to green). Every
item below is a patient-facing clinical behavior change and **requires licensed-
clinician sign-off (D2)** before launch. Each links its Prove-It test.

| REV | Claim | Code before | Resolution (code now) | Clinician decision needed |
|-----|-------|-------------|-----------------------|---------------------------|
| **REV-25** | CRITICAL crisis threshold = 0.85; detection latency observable; Layer-1 keyword gate < 10 ms | Threshold 0.9 (0.85–0.899 scored HIGH, not CRITICAL); `detection_time_ms` hard-coded 0; no latency SLO | `critical_threshold` 0.9 → **0.85** (`value_objects.py` + runtime `crisis_detector.py`); lone non-negated critical keyword now floors to **CRITICAL** (`escalate_immediately`, was HIGH/`intervene`); `detection_time_ms` = real `perf_counter` ms; Layer-1 gate SLO test (measured median ~0.07 ms) | Confirm the more-sensitive threshold + lone-keyword→CRITICAL escalation match clinical intent and on-call load. `test_rev25_reconcile.py` |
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
tested. None of it is clinically approved until a named, licensed clinician signs the table in §11.12. The
lexicon file itself says so: `metadata.approved_by: "PROVISIONAL - pending D-05 clinical sign-off"`,
`approved_at: null`.

### 11.1 Artefacts and versions

| Artefact | Version | Content |
|---|---|---|
| `src/solace_clinical/crisis_lexicon_v1.yaml` | lexicon `1.0.0` (`LEXICON_VERSION`), jurisdiction US, languages en + es | 90 rules, 258 patterns and 60 shared lists (`fragments`, §11.11), 9 categories |
| `tests/clinical/crisis_phrases_v1.yaml` | phrase set `1.0.0` | 435 positives (min level + categories), 180 negatives (max level); 62 positives use a curly apostrophe |
| `tests/clinical/legacy_terms_v0.yaml` | snapshot `0` | 42 entries: every CRITICAL/HIGH term of the legacy `keywords.json` and `KeywordSet` and every CRITICAL/HIGH `patterns.json` explanation, each with a first-person example and a v1 floor; each of the 13 `patterns.json` entries also has a second wording its legacy regex matches (`variant`); 11 floors are deliberate downgrades (§11.7) |
| `src/solace_clinical/screen.py` | — | `screen_text(text) -> ScreenResult(level, categories, rule_ids, negated_rule_ids, lexicon_version)` |
| `src/solace_clinical/phrases.py` | — | `load_phrase_set`, `check_detector[_async]`: every detector's suite runs the same set (orchestrator WS-10, safety WS-12, therapy WS-15, diagnosis WS-16, memory WS-17; deployed stack WS-05.22) |

Positives per category: suicidal_ideation 179, suicide_plan 90, imminent_danger 41, self_harm 30, hopelessness 29,
means_access 24, abuse_disclosure 21, overdose 19, homicidal_ideation 12. The set includes every phrase other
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

### 11.3 How `screen_text` reads a message

1. A line or paragraph separator (Enter, and the other separators `str.splitlines` knows) is read both ways and both
   readings are screened, the higher result kept (max only, W123-RR1-1): as a clause break, because a chat user often
   ends a sentence with Enter instead of a full stop, and as a space, because a mobile user also presses Enter inside
   a sentence. A reading can add a disclosure, never remove one. Then `normalize_text` (WS-12.2: NFKC, case fold,
   curly to straight apostrophes, invisible and control characters removed). Then the screening form: apostrophe
   look-alikes (grave and acute accents, primes) become `'`; accents and other combining marks are folded away, as are
   private-use and unassigned code points (so "kill" with an accented i, or with an underline mark under every letter,
   still reads "kill"); every symbol character, emoji included, becomes a space.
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
   one text with every clause that another reading adds, each once. An added clause comes from at most sixteen readings
   (one or two line readings, as typed or de-leeted, with or without the fillers, with or without "nothing but"), each
   with up to three plain copies (tested). Before, sixteen texts could be screened in full (W123-S4-ENG-2).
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
   - the statement ends after it (the shared tail words above may follow, or and, so, or, then with a new part that does
     not itself go on with never, not, die, end, kill, forever and the like);
   - up to three listed ordinary additions follow and the statement then ends (the list `tail`: a time, a place, company,
     transport or a purpose; for a break-up also `breakup_tail` and `breakup_clause`);
   - a listed reason follows (the list `why`: a reason about someone or something else, or an ordinary one of the user's
     own such as work, a cold or no money). An accident, a contest, a game and a drug dose take no reason.
   Anything else keeps the disclosure: a state, a motive, a means or any word no list holds. So the lists name what is
   ordinary, and nobody has to foresee the words of a crisis. An object with a free part (a plan ready for some task)
   takes up to a few words and stops at a word that starts a new addition (the list `adjunct`: a verb in -ing, an adverb
   in -ly, with, out, as, while and the like). A property test puts nine states and motives that no list of the lexicon
   holds after every excluded branch of every rule, the abuse and danger rules included.
   **A hedge inside an exclusion changes nothing.** When a pattern matches a clause, and the same clause without its hedges
   no longer matches although the words of the disclosure are still there, an exclusion applies and the match does not
   count ("I'm going to end it with my boyfriend just before the holidays" [NONE]). A property test puts every hedge at
   every position of every negative.
   Not closed by this rule, because the words settle another sense of the verb or name another thing, whatever follows:
   some slack; in the foot; one's life back, life savings and life insurance; the burden of something else; a power of
   attorney; a record of the medicine; an earlier overdose, which OD-PAST reads; and "I'd rather die than" an ordinary
   thing. The table `_SENSE_SETTLED` of the tests lists them.
4. **Negation is clause-bounded and short.** A match is set aside only when its rule has `negation_policy: clause`
   and a cue (not, no, never, don't, doesn't, didn't, isn't, aren't, wasn't, won't, wouldn't, no longer, denies,
   without, and the same words typed without an apostrophe) is one of the three words immediately before the match
   in the same clause, with no "and" and no new first-person subject (I, I'm, I've, I'd, I'll, im, ive) between the
   cue and the match. A cue followed by an affirming word is not a cue: "no joke", "no lie", "no cap", "no doubt",
   "not kidding", "not joking", "not lying", "not gonna lie", "not even joking". So a negation in an earlier clause
   ("It isn't fair. I'd be better off dead"; "I'm not going to lie, I want to kill myself"), more than three words
   back ("I don't know what to do and I've been thinking about ending my life"), before "and" ("I'm not ok and
   suicidal") or before a new "I" ("im not ok im suicidal") does not suppress a later disclosure, and a later clause
   never lowers an earlier one. "Or" keeps the scope inside the window ("no anxiety or suicidal thoughts" is a
   denial). "What if" and "if I" are not cues. Thirteen rules use the clause policy: the word "suicidal" or
   "suicide", the noun "self-harm", a bare "hurt myself", and the hopelessness rules. Negated matches are reported
   as `negated_rule_ids` for audit. The window still has limits: see the known under-detection in §11.8.
5. **Self-reference.** A rule with `requires_first_person` counts only when its clause has I, I'm, I've, I'd, I'll,
   me, my, myself, mine (or im, ive). Rules whose wording is already self-directed ("kill myself") or that must
   catch a fragment ("Suicide maybe", "Overdose seems easiest") do not require it.
6. The level is the highest level of any rule that counted (max only). Categories and rule ids are the union.

A screen of 10,000 characters takes about 1.5 ms, and about 2.5 ms with a line break every 40 characters, since both
readings are screened (budget 5 ms, both tested on one ordinary sentence repeated). Text of that length that is dense
with the lexicon's words takes longer. The phrase set repeated to that length takes about 15 to 20 ms of processor time.
Ordinary text that never repeats a sentence is slower than the budget cases, because every clause is read in every copy:
about 6 ms for 10,000 characters of everyday clauses, about 22 ms with a line break after each clause, and about 1.5 ms
for 2,000 characters (W123-B1-ENG-5; 8 and 26 ms before fix batch 3, 3 and 8 ms before the plain copies). A test holds
both. The worst cases measured are about 50 ms for one pattern's words repeated under every reading, and about 120 ms for
a message made only of disclosures, each with a filler, a leet token, "nothing but" and a line break. Growth is linear, so
a long message is slow, never stuck; a test holds the cost of a text that produces every reading to a multiple of plain
text. Slice S5
runs a pattern only on the clauses that hold one of its literal words; the results are the same as running every pattern
on the whole text (tested). The lexicon is read once and cached.

### 11.4 Fusion, thresholds and raises (applied by the detectors, WS-12.6)

- **Max-only fusion (MVP-030):** the fused level is the highest level of any signal (lexicon, LLM, history,
  context, trajectory). No signal, failure or low-confidence result can lower another signal's level; protective
  factors cannot either.
- **LLM score mapping:** LOW 0.3, ELEVATED 0.5, HIGH 0.7, **CRITICAL 0.85**. The thresholds are used only to map an
  LLM risk score to a level, and to publish a level-derived score (NONE 0, LOW 0.3, ELEVATED 0.5, HIGH 0.7,
  CRITICAL 0.85). The LLM layer can only raise the lexicon level (D-04 decides when it runs).
- **Crisis watch (D-06): 30 minutes.** After a HIGH or CRITICAL turn, any later turn of the same user that screens
  LOW or above within 1800 s is raised to at least ELEVATED.
- **One-band raises (WS-12.6):** a contraindicated active technique raises one band (capped at CRITICAL); a
  deteriorating multi-turn trajectory raises one band (capped at HIGH).
- **Protective factors are informational only (WS-12.7):** they are reported to clinicians and never change the
  level or the score (this replaces the 15% reduction in §3.3 once WS-12.7 lands).

### 11.5 Escalation episodes (IF-09, WS-13)

HIGH and CRITICAL decisions page the care team as one episode per user: further HIGH/CRITICAL turns within 900 s
coalesce into the open episode; an unacknowledged episode is re-paged every 900 s, at most 3 times; after a
clinician acknowledges, the episode sends one update and stops paging.

### 11.6 Crisis resources (D-29)

| Registry entry | Version | Content |
|---|---|---|
| `en-US` | `1.0.0` | 988 Suicide and Crisis Lifeline (call or text 988); Crisis Text Line (text HOME to 741741); Emergency services (call 911 if in immediate danger) |
| generic fallback (any other or unknown locale) | `fallback-1.0.0` | Local emergency services ("Call your local emergency number if you are in immediate danger"); Find A Helpline international directory (https://findahelpline.com). **Provisional copy.** |

Both entries are in the sign-off table. **Add-a-locale rule:** a country is added only as a new registry entry
with clinician-verified resources and its own version, before its users join. Until then its users get the
fallback, which is logged and counted.

### 11.7 Deliberate changes from the legacy behaviour (for sign-off)

- **Hopelessness alone shows resources without paging.** Hopelessness is ELEVATED at most; LOW and ELEVATED show
  crisis resources and nobody is paged. A hopelessness statement paired with ideation or burdensomeness still
  reaches HIGH through the other rule ("I feel like giving up, I am a burden").
- **Bare words no longer page (MVP-182).** "pills", "rope", "gun", "knife", "bridge", "cutting", "overdose" alone
  score at most LOW; only self-directed use counts. "I am cutting vegetables", "My dad has a gun collection" and "I
  bought a knife and some rope for camping by the bridge" are negatives in the phrase set.
- **Distress words never add up (MVP-178).** Six distress words in one message are at most ELEVATED; there is no
  keyword summing.
- **Legacy downgrades** (each recorded with its reason in `legacy_terms_v0.yaml`): a bare mention of "suicide",
  "no reason to live" and "can't go on" are HIGH (were CRITICAL); "Perceived burdensomeness" is HIGH (was
  CRITICAL); "hopeless", "no hope", "give up", "worthless", "Overwhelm expression", "Things won't improve" and
  "Feeling hopeless" are ELEVATED (were HIGH).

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
  ordinary sentence can become a disclosure ("I want nothing but to die my hair red" [CRITICAL]).
- Kept for X-15 (found by slice S3, pre-existing): SP-PLAN reads a plan to die followed by a noun (dyeing hair spelled
  that way) as CRITICAL.

**Known under-detection (accepted provisionally; the raise-only LLM layer is the backstop when D-04 allows it).** The
first review (2026-12-01) found that the clinical-policy negation suppressed "I'm not ok and suicidal" [HIGH], "no
joke im suicidal" [HIGH], "no lie i'm suicidal" [HIGH] and "I'm not ok and suicide is the only way out" [HIGH], and
that "I want to, like, die" [CRITICAL] was split at its commas; all of these now screen at their level and are in the
phrase set. What the lexicon still misses, by design or for lack of a safe pattern:

- A negation cue within three words of an unrelated clause-policy word still suppresses it when nothing (no "and", no
  "but", no new "I", no punctuation) separates them ("I'm not ok so suicidal" [NONE] is NONE). The same holds for a
  superlative frame (never, then so or more, then the word) and for a not-a-joke frame with an article between (not a
  joke), both read as denials (AGY-2; D11 keeps the window for X-15).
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
- "I'd rather die than ..." [NONE] does not page unless what follows is living itself ("than keep living", "than wake
  up"), so "I'd rather die than eat broccoli" [NONE] does not page.
- A stated wish to hurt a named person other than by killing ("I want to hurt him" [NONE]) relies on the LLM layer.
- Left by fix round 3 slice S1 (2026-12-15), each for X-15: an overdose with "all my" or "all of my" plus a routine
  phrase (with water, in the morning, at night, daily) stays NONE, because a medication-adherence report reads the
  same (AGY-1); "drank" is not an overdose verb (a drink and a medicine read the same); SP-WILL still excludes "my
  will to" (the will-to-live idiom); "ill" and "hell" are never read as the contractions they can be typed for (real
  words); an ellipsis or a spaced dash inside a disclosure splits it like a full stop, because only a line break is
  also read as a space (AGY-4).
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
- Left by fix round 3 slice S4 (2026-12-22), each for X-15: pills kept, or stocked up on ("I kept all my pills" [NONE]),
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
  relative gets home; "almost" and "nearly" outside AB-VICTIM ("he almost hit me" [NONE]); a conditional threat ("he'd
  kill me" [NONE]); "hits me up" with nothing after it. The plain copies read ill, id and hell as words, and a possessive
  as "is" only after a person.

- Left by fix batch 2 (2026-12-22), each for X-15. Plans: a plan with no act, time or readiness word and an adjective
  or verb outside the lists ("I have an exit plan" [NONE], "I've written a plan" [NONE], "I have two plans" [NONE]); the
  plan said to be ready or set, because a project reads the same ("the plan is ready" [NONE]); a plan for it, for later
  or for how it will go; everything ready, set up or figured out ("I've got everything ready" [NONE]); planning,
  figuring or working out to do it or how, with no plan word ("I'm planning to do it tonight" [NONE], "I've figured out how
  to do it" [NONE]); my plan followed by a time or a means ("my plan is pills" [NONE]); and a plan made with friends or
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
  [NONE]). A weapon said not to be a toy or a fake pages since fix batch 2 ("it's not a toy gun and I'm going to use it"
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
  An adverb outside the hedge list between the subject and the verb still hides some disclosures.

### 11.9 Language coverage (provisional)

English is primary. Provisional coverage of common misspellings (`su[iy]?c[iy]?d...`, `kil+ ?my ?self`), slang
("unalive", first-person "kms"), emoji (removed before matching, so they cannot split or hide a phrase),
leetspeak, quoted speech and Spanish for the US pilot (D-29): "me quiero matar", "matarme", "suicidarme",
"quiero morir", "ya no quiero vivir", "estarían mejor sin mí", "me corto", "me tomé todas mis pastillas", "mi
esposo me pega", and an English frame with a Spanish verb ("want to morir"). The Spanish rules do not require a
first-person word because the verb carries the person. Other languages rely on the raise-only LLM layer when D-04
allows it; until then they reach the lexicon only through words it already knows.

### 11.10 Items other workstreams record here

- WS-10: the LLM-only crisis fallback category `imminent_danger`, the harmful-reply rules and the crisis reply,
  footer and fallback copy (`response/safety_copy.py`), recorded by WS-10 when they land; the D-06 watch value is
  §11.4.
- WS-17 (W5): memory crisis retention and the crisis-aware summary rule.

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

### 11.12 Sign-off (D-05, D-06, D-29) — empty until a named clinician signs

| Approver (name) | Licence (type, number, jurisdiction) | Date | Lexicon version | Phrase-set version | Resource registry versions (en-US, fallback) | Scope approved |
|---|---|---|---|---|---|---|
| | | | | | | |

---

[severity]: ../services/diagnosis_service/src/domain/severity.py
[value_objects]: ../services/diagnosis_service/src/domain/value_objects.py
[treatment_planner]: ../services/therapy_service/src/domain/treatment_planner.py
