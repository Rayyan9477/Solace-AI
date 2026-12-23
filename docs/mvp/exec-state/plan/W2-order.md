# W2 order, shared files and open points (2026-12-23)

**Update 2026-12-23:** the owner accepted the provisional crisis values and decided D13 (ledger). Gate R-33 is open for building; the gated tasks wait only for their code dependencies.

Written by the W2 scheduler from the eight scout sections in this folder, the briefs, the held patches and the running lanes, against `35ab2e2`.
Read a task's section before you dispatch it. Where this file and a section differ, this file wins; a recorded Ruling in `ledger/progress.md` wins over both.
A proposed ruling is only a proposal until the controller ledgers it. "Gate R-33" is the clinical gate of section 6, question 1.
I read code and ran no test. My corrections in the sections are marked `[integrator]`.

76 of the 77 W2 tasks are open (WS-15.22 is done).

## 1. Lanes

One worktree per lane. Tasks inside a lane run in the order shown; "after" names what a task needs from another lane.

| Lane | Order |
|---|---|
| 1 Platform, then graph | 09.7, 09.8, 04.8, 04.9, 10.16, 05.10, 05.11, 10.11, 10.13, 10.14, 10.15. Free fillers, any time: 09.6, 02.8 then 02.9, 10.12 |
| 2 Orchestrator edge | 11.6, 10.9, 10.10 (after 04.8), 11.7, 11.8, 11.11, 11.12, 11.14, 11.9 (after 15.5), 11.10 (after 16.7), 11.13, 11.15 (after 05.10, 08.7, 04.9) |
| 3 Analytics, then personality | 18.9, 18.10, 18.11, 18.3, 18.4 (after 04.8), 18.5, 18.6, 18.7, 18.8 (contract half after 11.11 and 05.10) |
| 4 User | 14.11, 08.1, 08.2 (after 04.9), 08.3, 08.7, 14.10 (after 04.8), 14.12, 08.4 (after WS-07.5), 08.5, 08.6 |
| 5 Memory | 17.4, 17.8, 17.3, 17.5 (after 04.8), 17.6, 17.7 (gate), 17.9, 17.18 (after 05.10), 17.17 (after 05.10 and 11.12) |
| 6 Therapy | 15.12, 15.3, 15.8 (after 09.7), then the gate: 15.4, 15.5, 15.6, 15.7, 15.9, 15.10 (after 05.10 and 09.6; live path after 17.4), 15.11 (after 11.9) |
| 7 Diagnosis | 16.2, then the gate: 16.3, 16.4, 16.5, 16.6, 16.7, 16.8 (after 04.8), 16.9, 16.10, 16.11, 16.12 (after 11.10) |

- **Critical path:** 09.7, 09.8, 04.8, 10.10, 11.7, 11.8, 11.9, 11.10, 11.13, 11.15. Six tasks wait directly for 04.8: 10.10, 14.10, 16.8, 16.9, 17.5, 18.4. So in lane 1, 04.8 goes before any filler.
- **While the gate is shut,** 23 tasks wait: 15.4 to 15.7, 15.9 to 15.11, 16.3 to 16.12, 17.7, 17.9, and through them 11.9, 11.10, 11.13, 11.15. The other 53 can run. Lanes 6 and 7 are then nearly empty: give their places to the graph half of lane 1 and to personality.
- **Limits.** CLAUDE.md allows at most 6 implementers at once, so with 7 lanes one must be in review, or the controller ledgers a change. Also: four lanes with containers, four pytest processes, one full stack.
- **Full stack, one at a time:** 04.8 (boot in dev and strict), 05.11, 10.10, 11.7 (the Postgres-outage crisis test again, R-17), 08.7, 14.10, 11.13.

Files that two lanes share:

- `tests/contracts/expected_failures.yaml`: 05.10 creates it. After that 11.9 to 11.12 move their entry to the next hop, and 11.15, 14.12, 15.5, 15.11, 16.12, 17.17, 17.18 and 18.8 remove theirs. Each edits only its own entry; land one at a time. Land 10.16 before 05.10, then that pair needs no provider entry once 12.10 is in.
- `test_mvp_018_turn_scoped_state.py`: 10.15, then 11.10.
- `src/solace_testing/e2e.py`: WS-05.F2 (W1), then 05.11 and 08.7, never both at once. `tests/e2e/expected_failures.yaml`: 05.F2, 05.11, 11.13.
- `docs/api/`: 08.7 creates `auth.md`; 08.4 to 08.6 extend it; 11.15 adds `orchestrator.md`.
- `runtime/bootstrap.py`, `production_guards.py`, `tests/bootstrap`: 04.8 and WS-07.5 (W1), one after the other. `docker-compose.yml`: WS-03.F3, then 04.8.
- `tests/realinfra/accounts-roster-consent-erasure/test_ws14_f2_column_updates_pg.py`: 08.1, 08.2, 08.3, 14.10, 08.4 (all lane 4).
- Freeze the 09.7 signatures before 15.8, 04.8 or any other user of the codec starts: `get_phi_codec(*, strict=None)`, `reset_phi_codec()`, `encrypt` / `decrypt(value, *, field, owner_id)`, errors that are not `ValueError`.

`schedule_dag.json` and `pick_ready.py` miss these. Add them before you dispatch from them:

- 04.8 after 09.7 and 09.8; 08.2 after 04.9; 11.9 after 15.5; 11.10 after 16.5, 16.6, 16.7 and WS-16.F2; 11.15 after 11.13 and 04.9; 05.11 after WS-05.F2; gate R-33.
- Mutex: 11.8 and 11.13 on `diagnosis_agent.py`, `personality_agent.py`, `assessment_agent.py`; 11.8 to 11.11 and 11.13 on `test_agents.py`; the two manifests above.

## 2. First task of each lane, and what it waits for in W1

| Lane | First task | Waits for in W1 | Next W1 wait in the lane |
|---|---|---|---|
| 1 | 09.7 | nothing | 04.8: WS-03.F3 (compose), and not beside WS-07.5. 04.9: WS-11.4 (`http.py`). 10.16: 10.4. 05.10: 10.3, 11.2, 12.8. 10.11: 10.5, 10.7, 10.8. 10.14: 10.7. 10.15: 10.8. 05.11: the W1 crisis path on the stack, then WS-05.F2 |
| 2 | 11.6 | nothing | 10.10: 10.5, 10.6, 11.3. 11.7: 11.3, 11.4, 11.5. 11.8: 11.2, 10.7. 11.9: 10.2. 11.10: 16.F2 |
| 3 | 18.9 | nothing | 18.8: 11.2 |
| 4 | 14.11 | nothing | 08.7: 13.12 and WS-05.F2. 08.4: WS-07.5 (D13) |
| 5 | 17.4 | nothing | 17.7: WS-12.3 closed and the gate |
| 6 | 15.12 | nothing | 15.4: WS-12.3 closed and the gate. 15.5: WS-06.F1 |
| 7 | 16.2 | nothing | 16.3: WS-12.3 closed, WS-16.F2 and the gate. 16.6: the reading that 10.6 lands with |

Two reminders. WS-10.2 to 10.5 are held patches until 11.3 and 11.5 follow, so everything in the graph half waits for that one landing. WS-12.3 still has its last part open, and the W1 stack waits for it.

## 3. Tasks that could start before W1 closes

Files of the unfinished W1 tasks (briefs, `W1-readiness.md`, held patches, running worktrees):

- 12.3, 12.6 to 12.11: `src/solace_clinical/`, `tests/clinical/`, `services/safety_service/`, `docs/CLINICAL-VALIDATION.md`, safety files in `tests/integration` and `tests/realinfra/safety-detection-lexicon`.
- 10.2 to 10.8, 11.2 to 11.5: orchestrator `src/langgraph/`, `src/events.py`, `src/response/`, `src/api.py`, `src/main.py`, `src/websocket.py`, `src/infrastructure/clients.py`, all agents except `emotion_agent.py` and `chat_agent.py`, their tests, four files in `tests/integration`, `tests/build/test_import_roots.py`, and `src/solace_infrastructure/runtime/http.py`.
- 11.3 (its ruling on refused messages): `src/solace_security/rate_limit.py`. 07.5: `auth.py` and `middleware.py` in `src/solace_security`, `runtime/bootstrap.py`, one `tests/bootstrap` case.
- 13.9 to 13.13: `services/notification-service/`, `docs/runbooks/`.
- 03.F3: `docker-compose.yml`, `docs/runbooks/alerting.md`. 06.F1, 06.F2: `src/solace_events/` (`postgres_stores.py`, `publisher.py`, `reaper.py`, `service_plane.py`) and tests.
- 05.22, 05.F2: `tests/e2e/`, `src/solace_testing/e2e.py`. 16.F2: diagnosis `symptom_extractor.py` and tests.

**Free at once (16):** 09.7, 09.6, 02.8, 10.12, 08.1, 15.12, 17.4, 17.8, 18.9, and the seven slots 14.11, 11.6, 10.9, 17.3, 15.3, 16.2, 18.3.
**Free after one of those (5):** 09.8 (after 09.7), 02.9 (after 02.8), 15.8 (after 15.3 and 09.7), 18.10, then 18.11 (after 18.9).

Three cautions: 02.8 and 02.9 change code that every service uses, so re-run the W1 suites on the merge; 10.12 changes emotion scores that the held graph tests also exercise, so re-run it on the W1 stack; 18.9 needs 18.11 before any stack that keeps its data.

**Free soon after,** once two running W1 tasks land:

- After WS-03.F3 and 09.8: 04.8, if WS-07.5 is not running. Then 17.5, 17.6, 18.4, 18.5, 18.6, 18.7. None of these files is in the W1 list. (14.10 is not here: it goes after 08.7, which waits for 13.12.)
- After WS-11.4: 04.9. Then 08.2, 08.3.

**Not free, although a section said so:** 04.9 (`http.py` is being changed by WS-11.4).

Proposed ruling: build and review these early in their own worktrees, keep them as saved patches, and land them after the W1 barrier tree is recorded - the barrier compares suite counts and reviews the W1 diff, and 17.4, 17.3 and the slots change what the W1 stack does - cost if wrong: one rebase per lane. The owner asked for W1 first, then W2, so an early lane must never take a place that a ready W1 task needs.

## 4. Contradictions, checked and resolved

1. **Turn id.** therapy.md took `request.state.turn_id`; diagnosis.md took the raw header, because the middleware replaces 1.5 % of plain UUIDs. Resolved: the state value first, then the header, then a new UUID, in both services. WS-11.4 makes `mint_id` public in `runtime/http.py`, and 11.4 and 11.5 are to mint with it (check at their landing), so the middleware no longer replaces an orchestrator id.
2. **`asyncio.wait_for` around the crisis publish.** therapy.md forbids it in 15.5 and says 16.5 has the same defect; diagnosis.md kept it. Checked: both briefs use it, and `pending/WS-10.3.patch` explains why it hangs. diagnosis.md now has the task-and-abandon shape.
3. **14.11 and 14.10 back to back?** user.md said yes, because the unique email index is gone in between. slots.md adds a partial unique index on `lower(email)` where `email_hash IS NULL`. Checked: `save_with_preferences` catches any `UniqueViolationError` and `save` matches "unique". Resolved: 14.11 first, other tasks may land in between, but only with that extra index.
4. **08.7 or 14.10 first?** Not stated. `make_user` in the E2E harness finds the row by plain email, which 14.10 encrypts. Resolved: 08.7 first.
5. **Slot order as a dependency.** Three sections treat it as real (10.10 waiting for 14.11 and 11.6; 15.8 for 17.3; 16.8 for 15.3 through 16.2). Checked: every slot file 012 to 021 exists and is linked, and the bodies touch different tables. Resolved: lane order only.
6. **04.9 "can start now".** WS-11.4's worktree changes the same file. Resolved: after 11.4.
7. **Which task sets the 6 s diagnosis limit?** orchestrator-agents.md said 16.5. The assertion is in the 16.3 brief. Resolved: 16.3; tick `handoffs.md:223` there.
8. **Edge order.** orchestrator-agents.md had 11.9 and 11.10 before 11.12 and 11.14. Only `api.py` links them, and 11.9 and 11.10 wait for the gate. Resolved: 11.11, 11.12, 11.14 first.
9. **409 from therapy.** therapy.md listed it as unowned; the 11.9 section already restarts on 409. Closed.
10. **Dev without an encryption key.** Several sections describe fallbacks (memory only, plaintext in dev Redis), and 14.10 could not register anyone. Resolved: 04.8 gives compose dev defaults and adds the salt to `FORBIDDEN_VALUES`. The fallbacks stay for runs without compose.
11. **Strict codec.** `get_phi_codec()` without an argument reads only the bare `ENVIRONMENT`. Services after 04.8 get the strict singleton, but `provision_clinician.py` (14.10) has no runtime, and 15.8 may run before 04.8. Both sections now pass `strict=`.
12. **Contract manifest.** platform.md says every provider check removes its own entry; the file lists of 14.12 and 16.12 lacked the manifest. Added. 16.5 rewrites the file that holds diagnosis's producer check; the check must survive.
13. **`outcome_measures.subscale_scores`.** slots.md hands its encryption to 15.8; therapy.md did not have it. Added.
14. **Gate R-33.** therapy.md and diagnosis.md name it; the memory section did not, although D15 names "the WS-17 crisis consumers". Added for 17.7 and 17.9. diagnosis.md said the owner had accepted D15; I found no ledger line for that and changed the text.
15. **`verify_email_via_sql`.** Both WS-05.F2 and 08.7 were to remove it. Resolved: 05.F2 removes it; 08.7 changes where the user id comes from.

## 5. Migration slots

Chain order: 012 (14.11), 016 (11.6), 017 (10.9), 018 (17.3), 019 (15.3), 020 (16.2), 021 (18.3). Build in parallel, land one at a time in any order, and run all of `tests/migrations` after each.
The master plan (line 25) says one slot at a time in one lane. That rule was made for one shared tree, so ledger the change.

| Slot | Task | What it needs |
|---|---|---|
| 012 | 14.11 | Keep the W1 body. Also create `uq_users_email_plaintext`. No cast in the downgrade, so Postgres refuses a value that is too long |
| 016 | 11.6 | Named index, check and policy. Longer ids are refused in 11.7, after the crisis screen |
| 017 | 10.9 | The 10 library strings copied exactly (3.1.1), in order; 6 to 8 are concurrent, 9 is not. Test that the three indexes are valid. No service writes there before 10.10 and 11.7 |
| 018 | 17.3 | The same commit removes three entries from `RLS_DEFERRED` in `test_chain_real_pg.py`; no other task edits that file. Imports the codec lazily |
| 019 | 15.3 | `encryption_key_id` without a default. 15.8 changes the key to `id` |
| 020 | 16.2 | No cast in the downgrade: the brief's `left(code, 20)` would destroy ciphertext. 16.8 always writes `requires_clinical_review` |
| 021 | 18.3 | Keep the old non-unique index. `SCHEMA_HEAD` does not change |

- Real dependencies (02.3, 14.4, 05.2, 01.2) are all done. The seven need Docker, at most four at once.
- 17.3 and 18.3 copy `cpm_default` from the accounts conftest; the version in their briefs closes the session's pool.
- **After each landing, every database already at head 021 must be recreated** (`docker compose down -v`). The schema-head check cannot see an amended slot.

## 6. Owner questions

1. **Clinical gate (E7, D15, R-33, X-15).** No clinician is named, and W2's crisis tasks (23 with their followers, section 1) wait until the clinical packet is submitted and the owner accepts the provisional lexicon and crisis values as built, in their own words. May they be built on this branch on the provisional values before that? The ledger has the entry acceptance of the defaults (2026-11-24) but none for the values as built. "Keep going until W1 is finished" does not answer this. Without an answer the other 53 tasks go on, and W1 itself stays open on E7.
2. **Token revocation when Redis is down (D13).** May the shared check in the other services let a token through, with a metric and an alert? The plan recommends yes, because refusing would also stop crisis chat. It holds WS-07.5, and with it 08.4, 08.5 and 08.6. Without an answer, build the undisputed half of 07.5 (session revocation, blacklist builder, strict refusal), and those three can go on.

For the controller to rule, not the owner:

- **W2 exit criterion `degraded=[]` in strict** cannot be met: the strict stack has the LLM off. Proposed: strict may show `llm_unavailable` and nothing else, and the exit note says that `degraded=[]` is proven in dev only. The same for "all four agents on every turn": prove them over the five turns.
- **D15's list at W2 entry.** 11.7, 11.14, 10.13, 10.14 and 10.15 also read crisis levels, but only through the W1 screen and only to be more careful. D15 does not name them. Proposed: not behind the gate.

## 7. Work no task owns

**Needed before a W2 task**

- WS-16.F2 has no brief and no tracker row. Before 11.2 and 16.3. It must flag only at HIGH or CRITICAL, keep `psychotic_features` and use the shared category codes.
- WS-05.F2, 12.F2 and 12.F3 exist only in the next-steps plan. 05.11 and 08.7 need 05.F2; the clinical packet is 12.F2.
- Retry of a failed crisis publish in therapy and diagnosis. `CrisisPublishRetrier` is only in the orchestrator (held WS-10.3). Proposed: a small WS-06 task that moves it to `src/solace_events`, before 15.5 and 16.5. Until then a direct caller's page is lost.
- Third-person self-harm and danger forms that therapy's old regex caught screen NONE (`test_false_positive_crisis.py` lines 30, 35, 40; `test_sprint4_regression.py` lines 157, 161). WS-12.3 must take them before it closes, or a ruling goes to X-15. Before 15.4 deletes the old test.
- `role: system` in `conversation_history` is accepted by therapy and diagnosis, and after 09.6 a leading one reaches the model as a system message. Proposed: 15.5 and 16.3, which already edit the two `schemas.py`.

**Give to a W2 task**

- The Postgres-outage crisis E2E after thread ownership (R-17): the close of 11.7.
- One test of the sum of all time limits inside a 20 s turn: 11.8.
- Two dead clients (`BaseServiceClient`, `MemoryServiceClient`): 11.13.
- `/differential` takes symptoms from the caller and never raises risk: 16.5, or a ruling that the pilot does not use it.
- `str(e)` in `api_auth.py`: 08.2. In `event_bridge.py` and `domain/consent.py` of the user service: still open.
- `docs/API-HANDOFF.md:31` (register): 11.15.
- One real-stack case from orchestrator through diagnosis and the outbox to the pager: 05.11 or the W2 barrier.
- Clean-up of the W2 entries in `tests/e2e/expected_failures.yaml` when the journeys turn green: a W2 twin of WS-05.F2. 11.13 removes only one entry.

**New owner needed**

- One turn per thread across processes (`handoffs.md:120`). With shared checkpoints, two workers can overwrite each other's turn and the crisis watch. Until someone owns it, pin one worker in a deploy test.
- The orchestrator never ends a therapy session, so there is no summary, and `active_treatment` stays set for up to 30 days and keeps changing the routing.
- Old `orchestrator_threads` rows are never deleted (proposed: 11.18).
- Redis keeps a user's last 20 messages as clear text for up to 4 hours (memory tier 2). Before real data.
- Rotation runbook for the PHI key (D-07): new key and id, old pair to the retired map, the search salt never changes.
- Compose stop grace: 60 s was sized for six shutdown steps; 10.5 and 10.10 add five (proposed: 11.3 or WS-03).
- Notification template `account_exists`; until it exists the notice from 08.7 is only logged.

**Later waves**

- WS-15.13 and WS-16.13: a turn still running on another worker can write a session back after an erasure.
- WS-14.15: `delete_user` on a retry leaves preferences or assignments (`handoffs.md:285`).
- WS-15.15: exception text in therapy logs outside `api.py`.
- WS-03.15: retired names `THERAPY_CONTEXT_MEMORY_SERVICE_URL`, `MEMORY_DB_*`, `MEMORY_REDIS_*`, `MEMORY_KAFKA_BOOTSTRAP_SERVERS`, `CONSUMER_KAFKA_*`, the two Fernet names; the note at `env-contract.yaml:411`.
- WS-13.10's rollout note: analytics also changes its consumer group and reads the whole history on first boot.
- `ContraindicationDatabase` and `PostgresAuditStore` open their own pools outside the connection budget. Unused today; whoever wires them must use the default pool.
- From 17.5 to WS-17.12 (W3), staff who open another user's memory get empty reads and 503 on writes. It fails closed; record it as a known gap.
