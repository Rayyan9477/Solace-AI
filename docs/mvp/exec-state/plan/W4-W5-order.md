# W4 and W5 order (2026-12-24)

Written by the W4 and W5 scheduler from the eight scout sections in this folder, the briefs, the held patches, the running worktrees and the code of `wt/w3final` (`86d3ed2`), at 18:00 UTC. Read a task's section before you dispatch it. Where this file and a section differ, this file wins; a recorded Ruling in `ledger/progress.md` wins over both. A proposed ruling counts only once the controller ledgers it. I read code and ran no test. My corrections in the sections are marked `[integrator]`.

Words used here: "build" means implement and review in a worktree, on top of held patches. "Land" means commit to the branch. "Base" is `w3final` for every task here unless its row says otherwise.

**The machine decides the date, not the longest chain.** Four cores; the 5-minute load was 34 at 17:50 UTC, and the ledger allows a new lane only under about 15. The ledger shows 11 tasks held in the last six hours (1.8 an hour) and about 2.9 an hour yesterday. W1 to W3 still have about 46 tasks open (1 + 22 + 18, and five small new ones), which is 16 to 26 hours, so their target of 25 December 19:00 UTC has little or no reserve. **Until W3 closes, a W4 or W5 lane takes only a place that no W1 to W3 task can use.** Then W4 and W5 need 56 tasks and two new ones: 20 to 32 hours at the same rates, without the two wave barriers and without anything that waits for AWS.

## 1. Lanes

"+" means one run (section 6). At most 10 lanes run at once; twelve are listed because several are short.

| Lane | Order | Containers |
|---|---|---|
| 1 Backups | 03.9+03.16, 03.13, 03.10, 03.17 part B | yes |
| 2 Keys and tokens | 03.14 in one worktree; 07.10, then 08.19 in a second; joined for one strict run | 03.14, the strict run |
| 3 Alerts and logs | 04.12, 04.13 (after 03.13), 04.14 | yes, full stack |
| 4 User service | [08.14], 08.16+08.17 with 05.18a, 08.18+08.20, 08.F1 | yes |
| 5 MFA in the services | 07.11 (a), 07.11 (b), 14.21, 13.16, 07.9 | 07.11 (b) only |
| 6 Safety | 08.15+12.14, 12.13, 12.15, 12.16 | slots, 12.15 |
| 7 Notification | 13.17, 13.18, 13.F4 (after 13.16) | 13.F4 |
| 8 Diagnosis | [16.7 to 16.14], 16.16+16.17 beside them, 16.15, 16.18, 16.19 with 16.20 beside it, 16.21+16.22 | 16.19 |
| 9 Therapy, second worktree | [15.9, 15.10, 15.F1], 15.17, 15.19+15.21, 15.18, 15.20 | 15.18, 15.20 |
| 10 Memory, personality, analytics | three short chains: 17.15, 17.16; [18.15 running], 18.16, 18.17; [18.18 running], 18.19 | 17.15, 17.16 |
| 11 Build gates | 03.17 part A, 01.10 (after 12.13), 01.13, 01.11 last | 03.17, 01.10 |
| 12 End-to-end and gate | 05.17, 05.18 written at once behind it and landed last in W4, 03.15, 05.19 | yes, full stack |

Short runs for any free place: 03.12, 03.11, 06.13, 03.18+01.12, the build half of 05.19.

**Priority when a place is free:** (1) any W1 to W3 task; (2) 03.9+03.16 and 08.15+12.14, because lanes 1, 3, 4, 6 and 12 wait for them; (3) 08.16+08.17, lanes 8 and 9; (4) lanes 2 and 3; (5) runs without containers.

**Limits:** at most four lanes with containers, four pytest processes, one full stack.

**Files that several lanes edit.** `land.sh` refuses a file that moved, so the second to land rebases, runs that file's suite again, and the reviewer reads the merged hunks:

- `docker-compose*.yml`, `tests/deploy/conftest.py`: 03.9, 03.13, 03.14, 03.17, 04.12 to 04.14, 03.15.
- `deploy/env/env-contract.yaml` and `.env.example`: 03.9, 03.14, 03.15, 03.16, 12.13, 16.15, 16.21, 17.16, 18.16. Merge the contract by hand and generate the example again with `render_env_example`; never merge the example.
- `docs/CLINICAL-VALIDATION.md`: WS-12.3 step 2 (open now) first, then 17.15, 15.17, 16.19, 12.15, 13.17, one at a time. Sentences are pinned in `test_ws12_f2_clinical_record.py` in two places; run both.
- `src/solace_testing/e2e.py`: [05.11, 05.15, 05.16a, 05.16], 03.14 (one pattern), 05.18a, 05.17, 05.18, 04.14.
- `requirements*.lock`: 12.13, then 01.10. Never both at once.
- user-service `test_mvp_107_runtime_adoption.py`: 07.10, 08.17, 08.18, 08.19.

**Full-stack runs, one at a time.** Share them:

1. 03.9+03.16 with 03.17 part A and 03.12: dev and strict boot, one WebSocket held for more than 40 s.
2. 03.14 with 07.10 and 08.19: strict, one login, one chat turn, one page to a provisioned clinician; dev still signs user tokens with HS256.
3. 08.16+08.17 with 05.18a, 07.11 (b), 13.16 and 14.21: dev, provision, enroll, log in with a code, acknowledge a page; then the crisis suites.
4. 05.17: the strict drill; on the same stack the RED of 05.18.
5. 03.13 with 04.12, 04.13 and 04.14: dev and strict, a restart of a hung service, one crisis turn with a page.
6. The W4 barrier: all of `tests/e2e` in dev, then strict, with the drill repeated on 03.10, 03.13 and 03.14.
7. The W5 barrier is the rehearsal of 05.19. Do not run the suites a second time for it.

**Hold.** W4 and W5 patches are held until the W3 barrier tree is recorded, as before. Proposed ruling: a W4 or W5 patch may be built on held W1 to W3 patches, and W5 need not wait for the W4 barrier; its report names the stack. Cost if wrong: one rebase per lane.

## 2. What each task waits for

"-" means nothing open. "Land" lists what must also be in before landing.

| Task | W2 or W3, to build | W4 or W5, to build | Extra before landing |
|---|---|---|---|
| 01.10 | - | 03.17 (a), 12.13 (locks) | first real image scan in CI |
| 01.11 | - (code half) | - | all other code; measured last |
| 01.12, 03.18 | - | - | - |
| 01.13 | - | 01.10 (files) | 03.11, for the CI job |
| 03.9, 03.16 | - (03.7 and 03.8 held) | - | real Alpine image once, in CI |
| 03.10 | - | 03.9 | - |
| 03.11 | - (03.20 held) | - | `DEPLOY.md` shared with 03.9 |
| 03.12 | - | - | - |
| 03.13 | - | 03.9, 03.16 | - |
| 03.14 | - (03.8 held); 05.11 shares `e2e.py` | - | - |
| 03.15 (names) | - | 03.9, 03.13, 03.14 (files) | - |
| 03.15 (docs) | 11.21, 15.23 (text on locales) | 03.10 to 03.17, 04.12 to 04.14 | - |
| 03.17 | - | (a): none; (b): 03.9, 03.16 | - |
| 04.12 | - (04.11, 09.12, 14.18 held) | - | 03.9+03.16 |
| 04.13 | - | 04.12 | 03.13, for the restart test |
| 04.14 | - | 04.13 | - |
| 05.17 | 05.15, 05.16a | 03.9, 03.16 | - |
| 05.18 | 05.15, 05.16a | 05.17 | all of W4 |
| 05.19 | - (build half) | - | everything |
| 06.13 | - | - | - |
| 07.9 | 16.12, 18.8, 15.11 | 07.11 (a) for the second check | 13.16, 14.21 |
| 07.10 | - (07.5 landed) | - | 03.14 |
| 07.11 (a) | - (07.8 held) | - | - |
| 07.11 (b) | 15.15, 16.14 and 18.8 share files or cases | 18.18 (analytics) | 08.16+08.17 |
| 08.15 | - | - | - |
| 08.16, 08.17 | 08.14; 14.F3 shares `main.py`, `erasure.py`, `service.py` | 08.15 | 05.18a in the same landing |
| 08.18, 08.20 | 08.14 | 08.15; 08.17 (files) | - |
| 08.19 | 08.14 (shares `api_auth.py`) | 07.10 | 03.14 |
| 12.13 | - (12.12 held) | - | - |
| 12.14 | - | - | - |
| 12.15 | - (12.12, 14.13, 05.14 held) | 12.14, 12.13 (files) | - |
| 12.16 | - | 12.15 | - |
| 13.16 | - (13.15 held) | 07.11 (a) | 08.16+08.17 |
| 13.17 | - (13.14, 13.15 held) | - | - |
| 13.18 | - | 13.17 (files) | - |
| 14.21 | - (14.16 held) | 07.11 (a) | 08.16+08.17 |
| 15.17 | 15.9; 15.10 and 15.F1 (file) | - | - |
| 15.19, 15.21 | 15.9, 15.10, 15.F1, 11.9 | 15.17 (file) | - |
| 15.18 | 15.9, 15.14 | 15.21 (file) | - |
| 15.20 | 15.9, 15.13, 15.16 | 15.18 (file) | - |
| 16.15 | 16.7, 16.8, 16.9, 16.10 | - | 16.13, 16.14 (file) |
| 16.16, 16.17 | 16.10 | - | - |
| 16.18 | 16.10 | 16.15, 16.17 | - |
| 16.19 | 16.8 | 16.15, 16.18 | - |
| 16.20 | 16.10 | 16.18 | - |
| 16.21 | 16.8, 16.9, 16.13, 16.14 | 16.19 (file) | - |
| 16.22 | - (16.14 shares `evidence.py`) | - | - |
| 17.15 | - (17.11 to 17.14 held) | - | 11.12, only for effect in the stack |
| 17.16 | - | 17.15 | - |
| 18.15 | running | - | 18.8 shares `service.py` |
| 18.16, 18.17 | 18.8 shares `service.py` | 18.15; then 18.16 | - |
| 18.18 | running | - | - |
| 18.19 | - | 18.18 | - |

**Edges to add to `schedule_dag.json`:** 03.14 to 07.10; 03.16 to 05.17; 03.9 to 03.13; 12.13 to 01.10; 16.15 to 16.18; 16.18 to 16.20; 07.11, 13.16, 14.21, 16.12, 18.8 and 15.11 to 07.9; 08.17 to 13.16 and 14.21 (landing only).

**Edges to drop (lane order only):** 07.10 to 03.14; 03.10 to 03.11 and 03.13; 03.13 to 03.14 and 03.16; 03.14 to 03.17; 03.17 to 03.18; 05.16 to 05.17; 07.11 to 08.16; 08.18 to 08.19; 08.19 to 08.20; 13.16 to 13.17; 15.17 to 15.18; 16.14 to 16.16, 16.15 to 16.16, 16.19 to 16.20, 16.20 to 16.21, 16.21 to 16.22. Keep the file locks.

## 3. The longest chain

Counted with a small script from the tables above, running tasks included.

- **By the plan's edges, W4 and W5 alone: 8 tasks, 9 with the release gate:** 16.15, 16.16, 16.17, 16.18, 16.19, 16.20, 16.21, 16.22, 05.19.
- **By the checked waits: 7 tasks in 6 runs.** Two chains are equally long: 16.16, 16.17, 16.18, 16.19, 16.21, 01.11, 05.19, and 03.9, 03.16, 03.13, 04.13, 04.14, 03.15, 05.19.
- **From today, with the open W2 and W3 tasks: 16 tasks in 14 runs,** all therapy: 15.9, 15.10, 15.F1, 15.11, 15.14, 15.16, 15.13, 15.15, 15.23, 15.17, 15.19, 15.21, 15.18, 15.20, 01.11, 05.19. **After the changes below: 11 tasks, 10 runs** (diagnosis has the most tasks, therapy the most runs).

**What shortens it, in order of effect**

1. **A second therapy worktree** from 15.F1 on: 15.17 and 15.19+15.21 beside 15.11 to 15.16. Saves four runs.
2. **The permission check of therapy `GET /status` goes to 15.11,** not to 15.15+15.23. Otherwise 07.9 waits for the end of the therapy chain.
3. **16.16+16.17 beside 16.8 to 16.14,** as soon as the review of 16.10 closes.
4. **03.13 before 03.10.** The restart service (04.13) waits for 03.13, and nothing waits for 03.10.
5. **03.14 out of the backup lane.** It needs only 03.8, and 07.10 and 08.19 need it.
6. **Split 07.11.** The shared function changes nothing by itself and may land at once; 13.16 and 14.21 can then be built early.
7. **05.18a,** the enrolment in the test harness, as its own commit. In 05.18 it would come too late: after 08.16 no clinician could log in to any crisis test.
8. **05.18 without manifest entries.** Eight tasks need not edit the manifest and repeat a strict run.
9. **01.11 and 05.19 split** into code now and measurement at the end.

## 4. What can start now

**Free:** no open W2 or W3 dependency, and no file of an unfinished W2 or W3 task (checked against the running worktrees and the file lists of the open tasks). All start on `w3final`.

- Without containers: **07.11 (a)**, **07.10**, **12.13**, **03.11**, **06.13**, **03.18+01.12**, the build half of **05.19**, the script halves of **01.13** and **01.11**. After 07.11 (a): 13.16 and 14.21.
- With containers: **03.9+03.16**, **08.15+12.14**, **03.12**, **03.17 part A**, **04.12**. After these: 03.13, 03.10, 12.15, 12.16.

**Free except for one file, which is edited last:** 17.15 and 13.17 (`CLINICAL-VALIDATION.md`, open in WS-12.3 step 2), 03.14 (one pattern in `e2e.py`, open in 05.11).

**Already running:** 18.15 and 18.18. Then 18.19 is free; 18.16 shares `domain/service.py` with 18.8.

**Not free, although a section suggests it:** 16.16+16.17 (16.10 is built but not held); 07.11 (b); 16.22 (`evidence.py` is in the lane of 16.14); 08.16 (08.14 and 14.F3 run).

**First choice when the load allows:** 08.15+12.14, then 03.9+03.16. While containers are taken: 07.11 (a), 07.10, 12.13.

## 5. Contradictions, checked and resolved

1. **Does 03.14 land with 07.10 and 08.19, or before them?** Backup section: before; identity section: all three in one push, and each named the other as a wait. Checked `auth.py:634-640` and `identity_wiring.py`: with RS256 on and the legacy flag off, HS256 service tokens are still accepted, and user-service signs RS256 as soon as it has its key. Resolved: 03.14 may land alone; 07.10 lands after or with it; 08.19 after 07.10.
2. **Name and level of the alert on fallback resources.** The alert section called it `CrisisResourcesFallback` on the crisis route; the plan (R-12-11) and the test of 03.15 want `CrisisResourcesLocaleFallback`, severity warning. Resolved: the plan. There is one mailbox for both routes, so nothing is lost.
3. **Who makes the test harness enroll a clinician?** The alert section put it in 05.18, the identity section in 08.16. Checked: `provision_clinician` ends with `_login`, which expects a token. Resolved: commit 05.18a in the lane of 08.16+08.17.
4. **04.12: "can start now" or "only after 03.9"?** The fragment declares the volume itself and the rule tests use made-up series. Resolved: build now, land after 03.9+03.16.
5. **Order of 03.10 and 03.13.** The plan and the backup section put 03.10 first. 03.13 only needs the backup services to exist. Resolved: 03.13 first.
6. **Compose half of the nightly audit check (CR-13)** was placed in 03.14, in 03.9 and nowhere. Resolved: 03.13, which decides what a read-only container may write; the host timer is 03.11.
7. **Hardening of alertmanager:** each section left it to the other. Resolved: 04.13.
8. **Two tasks compile the locks** (12.13 drops flashtext, 01.10 raises cryptography). Resolved: 12.13 first.
9. **Partner of slot 014.** The safety section joined 12.14 with 12.15. Resolved: with 08.15, because databases are then recreated once, and 12.15 (crisis and privacy) keeps an undivided review.
10. **"No task from 16.7 to 16.14 edits `symptom_extractor.py`."** The brief of 16.14 lists it. Checked in `ws1610`: its edit is already there. Resolved: 16.14 leaves the file alone.
11. **Does 12.13 wait for therapy's technique filter (R-12-8, 15.17)?** Checked: therapy imports nothing from the safety engine, and nothing calls it. Resolved: no.
12. **Is 07.11 one task?** It "can be built now" and "waits for 15.15 and 16.14". Both hold for a part each. Resolved: split, see section 3.
13. **`BackupStale` in dev.** 05.17 loads the backup fragment in strict only, but the alert rules load in both. The alert stays on in every dev stack. Accepted, and written into the runbook.
14. **"Memory turns wait for 11.12, todo."** It is running.
15. **Model of 16.20:** plan Sonnet, section Opus. Resolved: Opus, because it reads a crisis that the LLM reports. 16.22 joins the run of 16.21 and needs no Haiku lane.

**Crisis handling: no contradiction.** Every section keeps the screen and the page ahead of MFA, consent, limits and saves. Three rulings add protection to the briefs and need the controller's line in the ledger: 12.15 keeps the old rise rule beside the new one; 13.17 does not count an SMS as a delivered page; 16.21 never evicts a session whose crisis is not stored.

## 6. Runs to merge

One lane run, one implementer, **one commit and one report per task, and every task keeps its own review lens at the stricter level of the pair.**

| Run | Shared | Note |
|---|---|---|
| 03.9+03.16 | the backup image and scripts | |
| 08.15+12.14 | `tests/migrations`, one recreation of all databases | both are table definitions under row security; Opus |
| 08.16+08.17, with 05.18a | `mfa.py`, `api_auth.py` | must land together, or no staff member can sign in |
| 08.18+08.20 | `api_auth.py`, the password rules | both security-critical, two reviews |
| 15.19+15.21 | therapy `service.py`, `session_manager.py`, `homework.py` | no containers |
| 16.16+16.17 | `symptom_extractor.py` | |
| 16.21+16.22 | the suite only | 16.22 adds labels |
| 03.18+01.12 | one check | 03.18 is already delivered by WS-03.F3 |

The 58 tasks become 50 runs; two of them are running, and 08.F1 and 13.F4 are added.

**Same worktree one after the other, landed separately:** 07.10 then 08.19; 13.17 then 13.18; 04.12, 04.13, 04.14; 18.18 then 18.19.

**Do not merge,** although the files match: 07.10 with anything (it checks every request's token); 12.15 with anything; 03.9 with 03.10 (what is backed up, and who can open it); 17.15 with 17.16 (what is kept of a crisis, and what decays); 18.16 with 18.17; 15.20 with anything (its saved risk level must survive two writers); 16.19 with 16.20; 07.11 (b) with 13.16 or 14.21; 04.13 with anything (it holds the Docker socket).

## 7. Owner questions

None blocks a task. Each open choice has an option that the plan recommends.

**To tell the owner, no answer needed now**

- **Clinicians and admins need an authenticator app from W4 on,** and enroll at their first login. Without a phone and without recovery codes an operator must reset it (08.F1). The link in a crisis mail works without any of this.
- When 03.14 lands, everybody who is signed in must sign in again.
- The pilot pages by mail. SMS needs a Twilio account under a BAA and the phone numbers of X-05. Add it to `OPEN-ITEMS.md`; nothing waits for it.
- For the escrow of X-07: at least one more key holder who is not the person holding the host key.
- 12.13 deletes about 20 unused files of the old detection engine. The approved plan names them, the two old word lists move to `tests/clinical/legacy_v0`, and git keeps the rest.

**Built and tested now, and what waits**

| Task | Waits for |
|---|---|
| 03.9, 05.19 | X-01: one real upload to S3 and a restore from it; the gate run on the AWS host |
| 03.11 | X-01 and the domain: publish the policies, create the stack, DNS, the alarm address |
| 03.10, 03.14 | X-07: the real key holders and signing keys |
| 08.18 | X-03: real mail |
| 13.17 | Twilio and X-05 |
| 16.15 to 16.21, 15.17 | X-08: a check with the real model; X-04 for the clinical sign-off after the launch |
| 03.9, 01.10, 01.13 | not AWS: the CI run (the Alpine host, the scan data and the rule tool are probably refused in this VM) |

## 8. Work no task owns

**New small tasks, proposed**

- **WS-08.F1, lost second factor (Opus, Docker), after 08.17, before the pilot.** `scripts/reset_mfa.py` for the operator and a route for new recovery codes. Without it a clinician who loses a phone is locked out for good.
- **WS-13.F4, level with acknowledge-by-id (Opus, Docker), after 13.16.** A clinician can confirm a level that rose after they opened the list. It also deletes expired link tokens (hand-off 832).
- **05.18a,** see section 5.

**Already named elsewhere, still without a brief:** WS-12.F4 (start-up time of the word list, before the instance is chosen; the restart service of 04.13 makes it more urgent, because a slow start counts as unhealthy), WS-12.F5, WS-15.F1 (therapy watch window; an older task has the same number, so give it a new one, and add it to the tracker), WS-14.F4, WS-09.F4.

**Given to a task here** (the sections say so): log alerts for lost crisis records (04.14); the fallback alert (04.12); alertmanager (04.13); erasure of factors and reset tokens (08.17, 08.18); admin erasure routes without MFA in four services (07.11 b); the clinical record of the diagnosis rules (16.19) and of memory retention (17.15); four missing contract rows (16.15, 16.21, 17.16, 18.16); therapy `/status` (15.11); the dead `trigger_escalation` calls (11.13).

**Still without an owner, before real users**

- A watcher outside the host for Prometheus, Alertmanager and the mail relay. If the host is down, no alert is sent. It is a line in the checklist of 05.19.
- After a restore to an earlier point, deleted accounts come back until somebody repeats the deletions. Only a runbook step.
- Nobody is told when the monthly restore drill is skipped.

**Known limits of the pilot, for 03.15 to write down**

- The orchestrator never ends a therapy or memory session. So no session records, plan counters or durable numbers are produced; memory summarises at the next start.
- A new therapy session starts without risk, so the exposure filter forgets the last session. The model can also name such work itself.
- The stepped-care referral and `requires_clinical_review` reach no person.
- No service publishes `session.message.received`, so analytics counts no messages.
- `POST /differential` does not screen its text; nothing calls it.

**For the controller**

- After 08.15+12.14 land, recreate every database at head; the schema check cannot see an amended slot.
- Tell the builders of 15.11, 11.13 and 16.14 what this file gives them or takes from them; all three are not started.
- Take third-party images from `mirror.gcr.io` by digest while Docker Hub refuses this VM. If a new image (node-exporter, socket-proxy, autoheal, loki, alloy, weaviate 1.27) is not there, the container half of 04.12 to 04.14 and 03.17 waits.
- Tick as done after a look at the code: hand-offs 850, 857, 862 (WS-13.F3) and 989, 992, 993, 995 (`triple_stored`). 990, 991 and 994 stay open.
