# W3 order, together with the rest of W2 (2026-12-23)

Written by the W2 and W3 scheduler from the seven scout sections in this folder, the briefs, the held patches and the running worktrees, against `fd6aed9`. Read a task's section before you dispatch it. Where this file and a section differ, this file wins; a recorded Ruling in `ledger/progress.md` wins over both. A proposed ruling counts only once the controller ledgers it. I read code and ran no test. My corrections in the sections are marked `[integrator]`.

Words used here: "build" means implement and review in a worktree, on top of held patches. "Land" means commit to the branch. Many waits hold only the landing.

**What decides the date is the machine, not the longest chain.** This VM has 4 cores; the 5-minute load was 24 at 11:10 UTC with W1 and early W2 lanes running, and the ledger allows a new lane only under about 15. So ten lanes are the limit on paper, and today not one more may start. From 02:00 to 11:14 UTC 26 tasks were finished, about 2.8 an hour. Left to build: 21 in W1 (6 of them follow-up tasks), 74 in W2, 64 in W3. At that rate this is about 56 hours, and the target of 25 December 19:00 UTC is 56 hours away. With the merged runs of section 6, and the three small new tasks of section 8 included, it is about 52 hours. Neither number includes the three wave barriers, so there is hardly any reserve. W3 tasks may also be larger than the ones measured. Merging runs and keeping lanes full helps more than any reordering.

## 1. Lanes

Tasks inside a lane run in the order shown. "+" means one run (section 6). A task in brackets belongs to W2 or W1 and is shown because the lane continues from it.

| Lane | Order | Containers |
|---|---|---|
| 1 Audit | 09.9 and 09.10 side by side, 09.11, 09.12+09.16, 04.10 (after 03.7, 04.8, 07.5) | yes |
| 2 Events | [06.F1], 06.11, 14.13 (after 09.11), 06.12, 05.14 (after 05.10) | yes |
| 3 Secrets and stack | [04.8], 03.7+05.13, 05.16a, 03.8, 04.11, 05.12, 05.15+05.16 | yes, full stack |
| 4 Orchestrator edge | [11.2, 11.3, 10.10, 11.7, 11.8, 11.12, 11.14], 11.16+11.17+11.19, 11.18, 11.20, 11.21 | 11.18 only |
| 5 Identity | [08.1, 08.2, 08.3, 08.4, 08.5, 08.6], 08.8, 08.13+08.21, 08.14 | 08.13, 08.14 |
| 6 Google sign-in | [08.7], 08.9, 08.10+08.11, 08.12 | 08.12 |
| 7 Accounts | [14.11]+14.14, [14.10, 14.12], 14.15, 14.16, 14.17, 14.18+14.20, 14.F3; 14.19+14.22 in any gap after 08.7 | yes |
| 8 Therapy | [15.4 to 15.11], 15.14, 15.16, 15.13, 15.15+15.23 | 15.14, 15.13 |
| 9 Diagnosis | [16.F2, 16.3 to 16.10], 16.13 and 16.14 (whichever is free first), [16.12] when 11.10 is in | 16.13 |
| 10 Memory | [17.4 to 17.9], 17.10+17.13, 17.12, 17.11, 17.14 | 17.10 to 17.12 |

Short runs that take any free place: 07.8+07.12, 09.13 then 09.14, 09.17, 03.20, 18.13+18.14, 18.12 then 18.F1, 12.12, 13.14, 13.15, 09.15 (last).

**Order of priority when a place is free:** (1) a ready W1 task; (2) 09.11, 06.11, 14.13, because seven service tasks wait for them; (3) lanes 4, 8 and 9, the longest; (4) lanes 5 to 7; (5) short runs.

**Lanes 5, 6 and 7 share `main.py`, `api.py`, `api_auth.py`, `identity_testkit.py` and the two `test_ws14_f2_column_updates` files.** Splitting them is what shortens the longest chain, but `land.sh` refuses a file that moved since the lane started. So the second lane to land rebases in its worktree, runs the user-service suite again, and the reviewer reads the merged hunks. The same holds for `docker-compose.yml` and `env-contract.yaml` (03.7, 03.8, 14.17, 14.19), `src/solace_testing/e2e.py` (05.F2, 05.11, 08.7, 05.13, 05.16a, 05.12, 05.15) and `tests/contracts/expected_failures.yaml` (each task edits only its own entry).

**Limits:** at most four lanes with containers, four pytest processes, one full stack.

**Full-stack runs, one at a time.** Share them:

1. 03.7+05.13: dev and strict, with one crisis page to a provisioned clinician.
2. 05.16a: all of `tests/e2e` in dev.
3. 04.10 with 04.11: strict and dev. If 03.8 is in, start strict from files that `render` wrote.
4. 05.15+05.16: one strict red run, and the 05.16 file in dev.
5. 14.16 with 08.14 and 05.12: one dev boot smoke.
6. The W3 barrier: all of `tests/e2e` in dev, then strict.

**Early W3 work is held** as W2 work is: saved as a patch, landed after the W2 barrier tree is recorded. Proposed ruling: a W3 patch may be built on top of held W1 and W2 patches; its report names the stack - cost if wrong: one rebase per lane.

## 2. What each W3 task waits for

"Build" is what must be built (landed, or held in the same stack). "Land" lists what must also have landed first. Unfinished W1 tasks are included.

| Task | W1 | W2, to build | W3, to build | Extra before landing |
|---|---|---|---|---|
| 03.7+05.13 | - | 04.8 | - | 05.F2, 05.11 and 08.7 share `e2e.py` |
| 03.8 | - | - | 03.7 | - |
| 03.20 | - | - | - | - |
| 04.10 | 07.5 | 04.8 | 09.11 | 03.7, or eight services answer `/ready` 503 in dev |
| 04.11 | - | - | 03.7, 03.8 | 05.13, 04.10 |
| 05.12 | - | - | app: none; overlay: 05.13 | 05.11 (same file) |
| 05.14 | - | 05.10 | 06.11 | - |
| 05.15 | - | 05.11 | 05.13 | green only when all of phase B is in |
| 05.16a | - | 08.7 | 05.13 | - |
| 05.16 | - | 08.7 | 05.12, 05.13 | green: 14.17, 08.9 to 08.13, 11.16, 11.20 |
| 06.11 | 06.F1 (06.F2 shares files) | - | - | - |
| 06.12 | - | - | 06.11 | - |
| 07.8 | 07.5 | - | - | - |
| 07.12 | 07.5 | - | 07.8 (files) | - |
| 08.8 | - | 08.2, 08.3, 08.4, 08.6, 08.7 | - | 14.16 |
| 08.9 | - | 08.3 | - | - |
| 08.10 | - | 08.4, 08.7 | 08.9 | - |
| 08.11 | - | 08.4 | 08.10 | - |
| 08.12 | - | 08.3, 08.4, 08.7 | 08.10, 08.11 | 14.10 before a stack run |
| 08.13 | - | 08.4, 08.5, 08.6, 14.12 | 08.12, 14.17 | - |
| 08.14 | - | 09.7 (built), 08.6 | 09.11, 08.8, 08.12, 08.13 | 04.8, 04.10 |
| 08.21 | - | 08.7 | 08.12 | - |
| 09.9, 09.10, 09.13 | - | - | - | - |
| 09.11 | - | - | 09.9, 09.10 | - |
| 09.12, 09.16 | - | - | 09.11 | - |
| 09.14 | 11.4 (built) | 04.9 | 09.13 | - |
| 09.15 | - | 04.8, 10.10, 14.10, 15.8, 16.8, 16.9, 17.5, 18.4 | codec half of 12.12 | - |
| 09.17 | - | 09.7, 09.8 (both built) | - | - |
| 11.16 | 11.5, 07.5 | 11.7, 11.12 | - | - |
| 11.17 | 11.5 | 11.12 | 11.16 | - |
| 11.18 | - | 11.7, 10.10 | 11.17, 14.13 | - |
| 11.19 | - | 11.7, 10.10 | - | 11.15 (its document) |
| 11.20 | 11.4 (built), 11.5 | 11.7, 11.12, 11.14 | - | 14.17, 08.13, 05.16a |
| 11.21 | 10.5 (built), 11.3 | 11.9 | 07.12, 11.20 (files) | - |
| 12.12 | 12.9, 12.10 | 04.8 | erasure half: 14.13 | - |
| 13.14 | 13.12 | - | store half: none; wiring: 14.13, 09.17 | - |
| 13.15 | 13.12 | - | 09.11 | 04.10 |
| 14.13 | - | - | 06.11, 09.11 | - |
| 14.14 | - | 14.11 | - | 17.3 (`RLS_DEFERRED`) |
| 14.15 | - | 14.10 | - | - |
| 14.16 | - | - | 14.14, 14.15, 06.11 | - |
| 14.17 | - | 14.12 | 14.16 | - |
| 14.18 | - | - | 09.12, 14.16, 14.17 | 04.10 |
| 14.19 | - | - (14.10 shares `service.py`) | - | 03.7 shares compose |
| 14.20 | - | - | 07.8, 09.12 | - |
| 14.22 | - | 08.7 | - | - |
| 15.13 | - | 15.8, 15.9, 15.10, 15.11 | registration only: 14.13 | - |
| 15.14 | - | 15.9, 15.11, 11.9 | - | - |
| 15.15 | - | 15.11 | audit half: 09.11 | 04.10 for real rows |
| 15.16 | - | 04.8, 15.6, 15.9 | - | - |
| 15.23 | - | 15.6, 15.7, 15.11 | 07.12 | - |
| 16.13 | - | 16.7, 16.8, 16.9 | registration only: 14.13 | - |
| 16.14 | - | 16.7, 16.8 (16.12 shares `api.py`) | 07.8, 09.11 | 04.10 for real rows |
| 17.10 | - | 17.6 (17.7, 17.9 share the file) | - | - |
| 17.11 | - | 17.3, 17.5 | registration only: 14.13 | - |
| 17.12 | - | 17.4, 17.7 | 07.8 | - |
| 17.13 | - | 17.4, 17.5 | - | - |
| 17.14 | - | - | 09.12, 17.12 | - |
| 18.12 | - | 18.3, 18.4, 18.5, 18.6, 18.8 | registration only: 14.13 | - |
| 18.13 | - | 18.9, 18.10 | dead-letter half: 06.11 | - |
| 18.14 | - | 18.10 | - | - |

**Edges to add to `schedule_dag.json`:** 04.10 after 09.11; 04.11 after 05.13; 05.14 after 06.11; 06.11 after 06.F1; 07.8 after 07.5; 09.14 after 11.4 and 04.9; 09.17 after 09.7 and 09.8; 13.14 after 09.17; 12.12, 13.14, 15.13, 16.13, 17.11 and 18.12 after 14.13; 15.15 and 16.14 after 09.11; 16.14 and 17.12 after 07.8; 17.14 after 09.12; 15.23 after 07.12; 11.20 after 05.16a.

**Edges to drop (lane order only):** 03.7 to 03.20, 03.20 to 03.8, 05.12 to 05.13, 09.9 to 09.10, 14.13 to 14.16, 14.18 to 14.20, 14.19 to 14.22, 08.8 to 08.9, 08.13 to 08.21, 11.21 to 15.23, and the chains inside 11.16 to 11.21, 15.13 to 15.16, 16.13 to 16.14, 17.10 to 17.14 and 18.13 to 18.14 where the table shows no wait.

## 3. The longest chain

I put the waits above, and the lane orders, into a small script and counted tasks. Tasks already built count zero.

- **As the lanes are written today: 28 tasks, then the final strict run.** It runs through the user service, because both plans keep it in one lane: 12.3, 12.7, 12.9, 12.10, 12.11, 05.F2, 08.7, 14.10, 14.12, 08.4, 08.5, 08.6, 14.15, 14.19, 14.22, 14.16, 08.8, 14.17, 14.18, 14.20, 08.9, 08.10, 08.11, 08.12, 08.21, 08.13, 11.20, 11.21.
- **After the changes below: 13 tasks, then the final strict run.** Diagnosis is then the longest: 12.3, 16.F2, 16.3, 16.4, 16.5, 16.6, 16.7, 16.8, 16.9, 16.10, 16.12, 16.13, 16.14. Therapy has 12, the orchestrator 11, the user lanes 9 each or fewer.

One task after another in the same lane took about 50 minutes each today (ten intervals, 14 to 107 minutes). So 13 tasks are about 11 hours of work, far less than the 52 hours at the start of this file. That is why capacity decides.

**What shortens it, in order of effect**

1. **Three worktrees for the user service** (lanes 5, 6, 7) instead of one. Real waits between them are few: 08.10 needs 08.4; 08.13 needs 08.12 and 14.17; 08.8 needs 14.16 only to land.
2. **Build 08.7 before 05.F2.** Only its edit of `make_user` conflicts, and only when it lands. 14.10 then follows 08.1 and 04.8, not 08.7; 08.7 still lands first.
3. **Do not hold 14.16 for 05.14**, nor 14.13 for 05.14. Only one contract test needs it.
4. **Build 11.20 before 08.13 and 14.17.** It reads a claim that 07.2 already carries. It lands after them and after 05.16a.
5. **Two orchestrator lanes after 11.8:** the edge (11.12, 11.14, then W3) and the agents (11.11, 11.9, 11.10, 11.13, 11.15). W3 work on the WebSocket need not wait for 11.15; the document lines follow when 11.15 is in.
6. **16.11 with 16.5.** It edits only an integration test and proves what 16.5 builds. 16.12 goes in when 11.10 is there and holds nobody.
7. **Split the seven erasure tasks** (11.18, 12.12, 13.14, 15.13, 16.13, 17.11, 18.12): the stores first, the registration of a few lines when 14.13 is in.
8. **The audit chain does not touch W1 or W2 files at all** (09.9, 09.10, 09.11, 09.12, 09.16). Start it early and 14.13 is ready before the service lanes need it.

## 4. What can start now

No open W1 or W2 dependency, and no file of an unfinished W1 or W2 task (checked against the briefs, the readiness notes, the held patches and the running worktrees):

- **09.9**: `audit.py`, `test_audit.py`.
- **09.10**: migration slot 011 (Docker).
- **09.13**: `phi_protection.py`, `runtime/logging.py`, two pinned test files.
- **03.20**: AWS policy, template and DEPLOY.md; no AWS call.
- **First half of 05.12**: the stub sign-in provider and its unit test.
- **First half of 14.13**: `gdpr/erasure.py` logs and returns the error type instead of the text, with its pinned test.
- **After those, still without W1 or W2:** 09.11 (after 09.9 and 09.10), then 09.12+09.16.

Can also start now, but on held patches: **09.17** (on 09.7 and 09.8).

Free as soon as a running task ends: 06.11 (06.F1), 07.8+07.12 (07.5), 03.7+05.13 (04.8).

**Not free, although a section suggested it:** 14.19 has no dependency, but it edits `domain/service.py`, which 08.3, 08.7 and 14.10 change in W2. Put it beside 14.22.

**First choice when the load allows: 09.10, 09.9, then 09.11.** Every erasure and audit task waits for them. 09.9, 09.13 and 03.20 need no containers.

## 5. Contradictions, checked and resolved

1. **Who adds consents to `make_user`?** The harness section gave it to 05.16, the orchestrator section to 11.20. Checked: `make_user` records none, and `POST /users/me/consent` works today for the three existing types. Resolved: a commit of its own, 05.16a, after 08.7 and 05.13. 11.20 does not touch `e2e.py`.
2. **Two rows for one account deletion.** Accounts wanted only the service's row, identity wanted both. Both briefs ask for a row, and 08.14's test replaces `delete_user` with a stub. Resolved: both stay, with different `action` texts and the same `erasure_request_id`.
3. **Client IP on consent records (R-9)** was taken by 08.11 and 14.17, with the same test file. Resolved: 08.11 only, because its helper also serves login and Google sign-in.
4. **Failed revocation after a consent change.** 14.17 answers `SESSION_REVOCATION_FAILED`, 08.13 wanted `IDENTITY_BACKEND_UNAVAILABLE`. Resolved: 14.17's code, one code for one failure.
5. **Who sets the user context for the consent read?** Both sections. It is essential: without it nobody could chat. Resolved: 14.17 sets it, and 08.13 keeps the Postgres proof at login.
6. **Contract check of `user.erasure.completed`.** One central test, or one per service? The plan says per service, and the guard of 05.10 reads the producer's own suite. Resolved: per service. 15.13 and 16.13 lacked it; added.
7. **Late consumer group.** Checked: the runtime registers the event plane's tasks once, before a service subscribes, so `/live` never sees the erasure consumer; `/ready` does. Three sections copied the fix, four left it out, and so did 14.16. Resolved: one helper `watch_late_consumer` in 14.13, used by all eight.
8. **Audit in `audit.py` for staging.** Both 09.9 and 04.10 listed it. Resolved: 09.9.
9. **Does the audit slow a request?** Accounts said that it adds up to 0.35 s to each profile read. Checked in FastAPI 0.133: code after `yield` runs after the response was sent. Corrected.
10. **Waiting at most 1 s for an audit row** was designed three times (13.15, 15.15, 16.14). Resolved: one helper `bounded` in 09.11.
11. **Who may delete a user's data in a service?** 07.8 said "self or admin", 16.14 "only the user". Checked in the briefs: diagnosis excludes admins, therapy and memory allow them. Resolved: each follows its brief; no service lets an assigned clinician delete.
12. **15.23 before or after 11.21?** Each section wanted to be first. Checked: therapy ignores unknown body fields. Resolved: no order.
13. **"The user's tokens are already revoked" (11.18).** Wrong: 08.8 revokes after the deletion has committed the event. A REST turn can still start for a moment. The repeated erasure (section 8) covers it.
14. **When does the second erasure run?** Proposals said 24 hours, or after the token lifetime, in 14.13 or 14.16. D-24 sets 24 hours as the maximum. Resolved: 1 hour and 23 hours, in a task of its own, so that 14.16 on the long chain stays small. 14.14 creates the column now.
15. **`AUDIT_HMAC_RETIRED_KEYS_JSON`**: 04.10 or 03.7? Resolved: 03.7, which rewrites every secret row and lands first.
16. **Start of the audit verifier**: named by the audit section, missing in 14.18's file list. Added.

No contradiction was found about crisis handling: every section keeps the screen and the page ahead of refusal, erasure and audit.

## 6. Runs to merge

One lane run, one implementer, **one commit and one report per task, and every task keeps its own review lens and findings at the stricter level of the pair.** What is saved is the worktree, the regression run and the landing.

| Run | Shared files | Note |
|---|---|---|
| 03.7+05.13 | compose secrets, generator | required: they cannot land apart |
| 05.15+05.16 | `e2e.py`, E2E manifest | one strict red run |
| 09.12+09.16 | `audit_runtime.py` | |
| 07.8+07.12 | `middleware.py` | 07.12 is safety-critical: keep a crisis lens |
| 08.10+08.11 | `oauth.py`, `api_auth.py` | 08.11 is two lines and two tests |
| 08.13+08.21 | the token call sites | one helper for both claims; Opus for both; keep a crisis lens for the locale |
| 11.16+11.17+11.19 | the WebSocket handler | three commits; the reviewer reads the handler as a whole |
| 14.11+14.14 | slot 012 | one migration run, and databases are recreated once less |
| 14.18+14.20 | user-service `api.py` | |
| 14.19+14.22 | the profile request model | after 08.7 |
| 15.15+15.23 | therapy `api.py` | last in the lane; keep a crisis lens |
| 17.10+17.13 | `service.py`, `main.py`, `hybrid_search.py` | |
| 18.13+18.14 | analytics | |

This saves 14 runs. In W2, 16.11 joins 16.5.

**Same worktree one after the other, but landed separately,** because others wait for the first: 06.11 then 06.12; 09.13 then 09.14.

**Do not merge,** although the files match: 09.11 with anything (seven services wait for it, and it needs an undivided review); 15.13 with 15.16 (a marker against races and an encryption envelope in the same functions; a reviewer must see each alone); 14.16 with 14.17; 08.8 with 08.13; 11.20 with 11.21; 12.12 with anything.

## 7. Owner questions

None. Each open choice has an option that the plan recommends.

**To tell the owner, no answer needed now**

- 03.7 changes one of their standing rules: "dev must boot with the compose defaults" becomes "after one run of the generator". A plan task (MVP-349) forbids a working secret in the repository. The controller ledgers it and updates CLAUDE.md.
- 11.20 pages clinicians for a crisis message from a user who has not given consent. The plan takes this reading of D-23 and asks for a ledger Ruling; I found none. Ledger it and add it to the legal review X-06, together with the crisis rows that outlive an erasure (06.11).
- Later, from them: the public keys for the secrets files (X-07), the AWS host (X-01), and a Google OAuth client for a real Google sign-in. Everything is built and tested without them.
- For the mobile app: the Google redirect must be an https app link, and the app must send a locale with a region (`en-US`), or a US user sees no US crisis numbers.

**Waits for AWS:** in 03.8 the real secrets files and the render on the host; in 03.20 attaching the policy, the stack, the model ids and mail. In 09.16 the host timer and the alert wait for W4. The proof that strict starts from `/run/secrets` on the real host needs one line in the W3 exit note.

## 8. Work no task owns

**New small tasks, proposed**

- **WS-14.F3, repeated erasure (Opus, Docker), after 14.14 and 14.16.** A turn that is still running, a late event or a page that was queued can store the user's id again after `user.deleted`. A background task in user-service publishes the same request again 1 hour and 23 hours after the first, with a new event id and the same `erasure_request_id`, counted in `erasure_requests.repeat_count` in the same transaction. The tracker keeps the first completion. Every deleter is safe to run twice. Without it, memory and the crisis tables can keep a deleted user's data for good.
- **WS-18.F1, access audit for personality, after 09.12 and 18.12.** Its spec says audited, and no task writes a row. Five routes.
- **WS-05.F3, the W3 twin of WS-05.F2:** remove the W3 entries from the E2E manifest on the final strict run, and add one case with a turn that runs during an account deletion.

**Given to a task here** (the sections say so): the consent helper (05.16a), the audit verifier (14.18), analytics dead letters (18.13), the error text in `erasure.py` and the late-consumer helper (14.13), the audit helper (09.11), the TLS files on the strict host (03.8), the retired audit keys (03.7).

**Still without an owner, before real users**

- One turn per thread across processes. Pin one worker per service in a deploy test; erasure relies on it too, because only one process of a service gets the event.
- Redis keeps a user's last 20 messages in clear for up to 4 hours (memory). 17.11 erases them but does not encrypt them.
- No alert when an erasure stays open for more than 24 hours, and no runbook page for its status or for a parked `user.deleted` dead letter.
- `error=str(e)` in orchestrator, personality, user-service and the shared packages. 09.13 weakens the effect.
- Nobody learns that a clinician deleted their own account and left the on-call roster.
- `docker compose exec` has no secrets after 03.7 unless it goes through the entrypoint. WS-03.16, WS-04.12 and the nightly verify must use it.

**For the controller**

- Tell the builder of 18.3 (W2, not started) to revoke UPDATE and DELETE on the tombstone table.
- After 09.10 and 14.14 land, recreate every database at head; the schema check cannot see an amended slot.
- When 11.9 lands, check that it stores the plan id from therapy's response (15.14 needs it), and that a user who was just erased ends as degraded with the crisis reply intact.
- When 11.3 lands, check that it built the hook that screens rate-limited REST messages; otherwise 11.17 must.
- CLAUDE.md still names AWS Secrets Manager; D-07 chose SOPS.

**Later waves:** old `orchestrator_threads` rows and expired acknowledgement links are never purged; erasure stores for MFA and reset tokens (08.17, 08.18); retired names in the env contract (03.15); env rows for the two WebSocket limits; therapy has no clinician route; an address registered first by a stranger blocks Google sign-in until 08.18; 03.13 must not drop `DAC_OVERRIDE` from the three data stores.
