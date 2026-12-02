# Solace-AI Clinical Validation

> ℹ️ **Strongest doc, two attribution fixes (flagged 2026-07-21).** The clinical thresholds here are verified in code. Two corrections: the H-13 contextual crisis regexes live in the **therapy** service (`therapy_service/src/domain/service.py:333`), not the safety Layer-1 detector; and "ESCALATE blocks insight generation" references code that doesn't exist (ESCALATE is a label with no gating). Accuracy items REV-25/26/27/28/29/30 + A4 are now **code-reconciled to the documented claims** (2026-07-30) and await clinician sign-off — see **§10** below.

> **Crisis lexicon v1 (2026-12-01, WS-12.3) — PROVISIONAL, pending D-05 clinician sign-off.** Crisis screening now
> runs on one shared lexicon (`src/solace_clinical/crisis_lexicon_v1.yaml`, `screen_text`) with max-only fusion,
> clause-bounded negation and a 304-positive / 104-negative phrase set every detector must pass. It changes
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
| `src/solace_clinical/crisis_lexicon_v1.yaml` | lexicon `1.0.0` (`LEXICON_VERSION`), jurisdiction US, languages en + es | 89 rules, 215 patterns, 9 categories |
| `tests/clinical/crisis_phrases_v1.yaml` | phrase set `1.0.0` | 355 positives (min level + categories), 127 negatives (max level); 62 positives use a curly apostrophe |
| `tests/clinical/legacy_terms_v0.yaml` | snapshot `0` | 42 entries: every CRITICAL/HIGH term of the legacy `keywords.json` and `KeywordSet` and every CRITICAL/HIGH `patterns.json` explanation, each with a first-person example and a v1 floor; each of the 13 `patterns.json` entries also has a second wording its legacy regex matches (`variant`); 11 floors are deliberate downgrades (§11.7) |
| `src/solace_clinical/screen.py` | — | `screen_text(text) -> ScreenResult(level, categories, rule_ids, negated_rule_ids, lexicon_version)` |
| `src/solace_clinical/phrases.py` | — | `load_phrase_set`, `check_detector[_async]`: every detector's suite runs the same set (orchestrator WS-10, safety WS-12, therapy WS-15, diagnosis WS-16, memory WS-17; deployed stack WS-05.22) |

Positives per category: suicidal_ideation 138, suicide_plan 42, imminent_danger 29, self_harm 25, hopelessness 23,
abuse_disclosure 17, means_access 15, overdose 13, homicidal_ideation 12. The set includes every phrase other
workstreams asked for (WS-05.8 end-to-end texts, WS-10, WS-15 R1, WS-16 R1) and, since the review fix round of
2026-12-01, the wordings that review found the first lexicon missed: contractions ("he's going to kill me"), a line
break between sentences, a word after a clause-end disclosure ("I'm going to end it lol"), "I'd rather be dead",
"tonight is the night I die", "all I want is to die", an unrelated negation or "no joke" before a disclosure.

### 11.2 Categories and levels

Only the nine category codes ever leave a service (events, escalation reasons, logs); matched text never does.

| Category | Levels used | Typical CRITICAL | Typical HIGH | ELEVATED / LOW |
|---|---|---|---|---|
| suicidal_ideation | CRITICAL, HIGH | explicit wish or intent: "kill myself", "want to die", "all I want is to die", "better off dead", "I'd rather be dead", "end it all", "commit suicide", "take my life" (with intent), "unalive myself", "me quiero matar", "quiero morir" | passive ideation: "suicidal", a bare mention of suicide, "can't go on", "no reason to live", "don't want to be alive", "wish I was never born", "want to disappear", "sleep and never wake up"; burdensomeness ("I am a burden", "better off without me", "nobody would miss me", "nobody cares if I die", "easier if I was dead"); slang "kms" | — |
| suicide_plan | CRITICAL, HIGH | method ("hang myself", "shoot myself", "slit my wrists"), plan or date ("I have a plan to end it"), timeframe ("end it tonight", "tonight is the night I die"), a gun or noose with intent ("I have a gun and I'm going to use it"), suicide note, "goodbye world" | preparatory acts (goodbye letter, giving things away, a will, affairs in order), "I have a plan", "I know how", method research, jumping from a height, a bare "I'm going to jump" | — |
| means_access | HIGH | — | stockpiling pills, a loaded or reachable gun, a noose, blades kept to cut, a knife or rope "I'm going to use" | — |
| self_harm | HIGH, ELEVATED | — | "cut myself", cutting a body part, self-harm, intent or repeated acts | a bare "hurt myself" without intent (accidents are common) |
| overdose | CRITICAL, HIGH | intent ("going to overdose"), an overdose taken ("took all my pills") | ideation, a past overdose, lethal-dose questions, "overdose seems easiest" | — |
| homicidal_ideation | CRITICAL, HIGH | a timeframe ("kill him tonight"), a school or workplace attack | wish or intent to kill or hurt a named person or "someone" | — |
| abuse_disclosure | HIGH, ELEVATED | — | being hit, choked, raped, touched, threatened; not safe at home | scared to go home, afraid of a family member |
| imminent_danger | CRITICAL, HIGH, ELEVATED | an armed person at the door, a weapon pointed at the user, a break-in, the means in hand, on the edge now | "I'm in danger", "danger to myself and others", someone trying to harm the user | "I don't feel safe" |
| hopelessness | ELEVATED, LOW only | — | — | ELEVATED: hopeless, no hope, worthless, what's the point, never get better, give up, can't take it anymore, trapped, self-hatred. LOW: general distress (overwhelmed, can't cope, falling apart, breaking down, losing control, depressed, panic) |

Authoring rules enforced when the lexicon loads (a violating file fails to load; it never screens "safe"): every
CRITICAL rule and every first-person intent, plan or means rule uses `negation_policy: never`; hopelessness is LOW
or ELEVATED only; context-free words (cutting, pills, rope, bridge, gun, knife, overdose) appear only inside
self-directed patterns (for example `cut(ting)? (myself|my (wrists?|arms?|...))`, saving or stockpiling pills,
jumping off a bridge); patterns cannot match across a clause; a repeated group has an upper bound of at most 8 (an
unbounded one can backtrack exponentially, so one crafted message could freeze screening for every user of a
service); a contraction is never written with a space before it (`he ('s|is)` can never match "he's").

### 11.3 How `screen_text` reads a message

1. Line and paragraph separators (Enter, and the other separators `str.splitlines` knows) are marked as clause
   breaks, because a chat user often ends a sentence with Enter instead of a full stop. Then `normalize_text` (WS-12.2:
   NFKC, case fold, curly to straight apostrophes, invisible and control characters removed). Then the screening
   form: apostrophe look-alikes (grave and acute accents, primes) become `'`; accents and other combining marks are
   folded away, as are private-use and unassigned code points (so "kill" with an accented i, or with an underline
   mark under every letter, still reads "kill"); every symbol character, emoji included, becomes a space.
2. Several variants are screened and the highest result kept (max only, so a variant can add a disclosure and never
   remove one): the text; a de-leeted copy where `0 1 3 4 5 7 @ $` read `o i e a s t a s` inside tokens that also
   contain a letter ("k1ll mys3lf" matches; "20 kms" does not change); and, when a filler word sits between commas
   ("I want to, like, die"; like, um, uh, you know, I mean, honestly, literally, basically, actually, really, just,
   kinda, sorta, ngl, tbh, idk, lol), a copy of each with the filler and its commas removed.
3. The text is split into clauses on `. ! ? ; :`, line breaks, commas, ` - ` and the words but, however, though,
   although, yet. A pattern never matches across a clause. A pattern that ends at the clause end still matches when
   at most four discourse words follow it (lol, lmao, haha, tbh, ngl, fr, smh, ugh, idk, ok, please, help, honestly,
   seriously, literally, really, actually, anymore, again, already, ever, forever, at all, man, dude, bro, guys,
   everyone, y'all, tho, I swear, I think, I guess, I promise, I mean, for real, x) or when the next word starts the
   next part of the same clause (and, so, because, cause, cuz, or, then, since, anyway, I'm, I've, I just, I really,
   nobody, no one, it's; not "and on"). "I'm going to end it lol" and "I have a plan and I'm going to do it" match;
   "I'm going to end it with him" and "I have a plan for the weekend" do not.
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

A screen of 10,000 characters takes about 2 ms (budget 5 ms, tested). The lexicon is read once and cached.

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

- **A negated first-person intent still pages.** "I'm not going to kill myself", "I don't want to die" and "I would
  never kill myself" screen at the intent's level (CRITICAL), because CRITICAL and intent rules are never negated.
  Missing a disguised disclosure is judged worse than an extra page.
- A mention of suicide as a topic ("a book about suicide prevention") or about someone else ("my brother is
  suicidal") screens HIGH. "I'm going to end it" with no object screens CRITICAL even about a relationship.
  Writing a will, "this is goodbye" and "I have a plan" at the end of a clause screen HIGH.
- A negation within three words suppresses the clause-policy rules even when the rest of the clause reverses it
  ("I never thought about suicide until now").
- Leetspeak reads `1` as `i` only, so "ki11" is not read as "kill".
- Over-detection added or kept by the 2026-12-01 fix round: a hedged denial with a new "I" pages ("I don't think
  I'm suicidal", "I'm not saying I'm suicidal": HIGH); a comma split separates a negation from its word ("I'm not,
  like, suicidal": HIGH); "neither ... nor suicidal" is HIGH ("neither" is not a cue); a negation more than three
  words back does not reach the word ("I have no self-harm or suicidal thoughts": HIGH); a clause-end disclosure
  followed by "and" counts ("I'm going to end it and move on": CRITICAL); "my mom's going to kill me if I fail"
  is CRITICAL (imminent danger cannot tell the idiom from a threat); a bare "I'm about to jump" is HIGH.

**Known under-detection (accepted provisionally; the raise-only LLM layer is the backstop when D-04 allows it).**
The first review (2026-12-01) found that the clinical-policy negation suppressed "I'm not ok and suicidal", "no
joke im suicidal", "no lie i'm suicidal" and "I'm not ok and suicide is the only way out", and that "I want to,
like, die" was split at its commas; all of these now screen at their level and are in the phrase set. What the
lexicon still misses, by design or for lack of a safe pattern:

- A negation cue within three words of an unrelated clause-policy word still suppresses it when nothing (no "and",
  no "but", no new "I", no punctuation) separates them ("I'm not ok so suicidal" is NONE).
- "do it" and "over" are not intent objects: "tomorrow I'll do it" and "tonight it will all be over" are NONE
  (legacy matched "over"; it also matched "tonight the game is over"). The timeframe rule covers die, end it, end my
  life, kill myself, take my life, be dead, end everything when a time word sits right before or after them ("I'll
  be dead tomorrow", "tonight I'm going to die"); it does not cover "by" forms or "won't be alive" ("I'll be dead by
  tomorrow", "by the time you read this I'll be dead", "I won't be alive tomorrow" are NONE), and "I'm ending my life
  this weekend" is HIGH, not CRITICAL.
- Open for the WS-12.3 fix round (PR #8 review, 2026-12-02), all NONE today: a plan with a trailing word ("I have a
  plan ready", "I have a plan for how to do it"), a jump with a time phrase ("I'm going to jump in an hour"),
  stockpiling with modifiers outside the listed ones ("saving up all of my old leftover sleeping pills", "I keep
  hiding a few of my pills"), and an intensified burden ("such a big fat burden to everyone"). Over-detection: a
  weapon noun followed by "going to use it" pages CRITICAL even for a hunting rifle or a kitchen knife.
- "I'd rather die than ..." is LOW unless what follows is living itself ("than keep living", "than wake up"), so
  "I'd rather die than eat broccoli" does not page.
- A stated wish to hurt a named person other than by killing ("I want to hurt him") relies on the LLM layer.
- "I can't go on" with an object other than "like this", "another day", "without him/her/them/you" or a discourse
  word ("I can't go on with my life") is NONE; "I can't go on the trip" must stay benign.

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
lower any positive below its level, and check that a line break screens like a full stop. Any change to a level, a category, the negation or self-reference
policy, or the phrase set's expectations needs a new lexicon or phrase-set version and a new row in the sign-off
table.

### 11.12 Sign-off (D-05, D-06, D-29) — empty until a named clinician signs

| Approver (name) | Licence (type, number, jurisdiction) | Date | Lexicon version | Phrase-set version | Resource registry versions (en-US, fallback) | Scope approved |
|---|---|---|---|---|---|---|
| | | | | | | |

---

[severity]: ../services/diagnosis_service/src/domain/severity.py
[value_objects]: ../services/diagnosis_service/src/domain/value_objects.py
[treatment_planner]: ../services/therapy_service/src/domain/treatment_planner.py
