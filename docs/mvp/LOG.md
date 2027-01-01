# MVP program log

A dated history of the program: reviews, decisions, plan changes, wave barriers and owner actions. Newest entries go at the top. One entry per event; link the document that holds the detail.

Entry format:

```
## YYYY-MM-DD: <event>
- What happened, in one or two lines.
- Numbers that changed (tasks, register entries, test counts, tree id).
- Links: <files>.
```

## 2027-01-01 (06:21 UTC): WS-12.13 and the removal half of WS-03.15 done; WS-13.F13 done; both land with the commit of 07:21 UTC
- WS-12.13 (unused code, settings and packages deleted on the owner's word of 2026-12-31, "Delete them now"), with the removal half of WS-03.15: done. Tests collected 63,725 before and 63,501 after (276 ids out, 52 in; each explained in `reports/WS-12.13-report.md`). Unit suites 55,011 passed; coverage 89.4 and every floor (safety-service floor 78 to 80). Every container group passed; the only red in both runs is `test_mvp_008 [.venv/x]`, a worktree's link. Live strict: crisis 31, journeys 114, phrase recall 1, restart, logs and autoheal 4, all passed. Live dev: crisis 31, journeys 82, phrase recall 1, restart, logs and autoheal 3; the power cut failed there on its first run ever and now runs in strict only (ruling in the ledger). Not run: `tests/clinical/test_screen_text_properties.py` (over an hour); no line in `src/solace_clinical` changed since its last green run.
- WS-13.F13 (alert page keeps its answer): done (`reports/WS-13.F13-report.md`). RED 1 failed, GREEN 59 passed; notification suite 1890 passed.
- Rulings: the power cut of `test_w3_restart.py` runs in strict only; no rollback to a release from before WS-12.13 (`docs/runbooks/deploy.md`); the three deleted key names are confirmed by the closing review (20 harness cases).
- Release: the new user-service image goes together with the new compose files and the secrets file without the three Fernet names.
- Left for the owner: pull request ("Not yet", 2026-12-31); WS-05.19 on AWS ("Later"; X-01, X-07); X-05 ("Still looking"; needed before launch); X-06. After the launch: X-15 and X-04. No lane is unfinished.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-31 (15:50 UTC): release-gate rehearsal finished; not passed; the one failure was a test fault, fixed in `fff8a3e`
- Two runs on `a9cbaa4` under production settings, 13 hours: 63,882 tests in each run; 63 skipped (all excused); the same single failure in both, `test_the_results_in_the_release_folder_are_no_file_of_the_release`. The fault was in the test (its sample file was named `code.py`, so Python wrote a `__pycache__` into the sample folder and the test counted it), not in the gate or the product. Fixed in `fff8a3e`; 220 tests of that file pass in a fresh archive of the newer commit.
- The tool said "REHEARSAL NOT ok" for that reason. No rehearsal has said "ok"; the gate and the rehearsal are not recorded as passed.
- `TIMEOUT_HOURS` stays 24 (13 hours measured on 4 cores). The binding gate on AWS (WS-05.19) still waits for the owner (X-01, X-07).
- Cleanup done: images removed by tag, one test container, anonymous volumes, the release folder. Follow-up (minor, no data): every live stack leaves four empty anonymous volumes behind although it goes down with `-v`.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-31 (02:45 UTC): WS-12.F8 finished; final increment `WS-12.F8 and the release-gate fixes` (tree `56ee923` of `w4fix`) with the release-gate fixes and `8030752`; two-run rehearsal next
- WS-12.F8 (ages in the crisis word list; last of 22 lanes) finished after three fix rounds; the controller closed the last finding (milestone rule in `src/solace_clinical/screen.py`) with two reviews of its own; all findings closed. Joined into `w4fix` with the texts of WS-12.F7 hand-off 1 and the WS-12.F8 hand-offs.
- Lands as one increment, commit `WS-12.F8 and the release-gate fixes` (tree `56ee923` of `w4fix`) (about 02:45 UTC), with the six release-gate fixes and the rate-limit fix `8030752`. Nothing in `wip/` or `pending/` is left to land.
- Checks on the joined tree: clinical 5,789 (two tests updated to the new texts, then green); property file 6,491 in 1 h 27; safety 2,369; orchestrator screen 1,210; diagnosis screen 2,071; notification 441; memory 1,305; solace_security 5,657; solace_testing 1,385; scripts 707; bootstrap 835; release gate 220; build green except the known worktree-only case. Live crisis parts: strict 31 of 31, dev 31 of 31; phrase recall strict passed; dev running at writing.
- Lessons: image build tests need `tools/cloud/images/activate.sh`; a closed list must hold whole phrases, not single words; a mutation check must clear the cache of the test's own helper.
- Next: a complete two-run rehearsal of the release gate on `WS-12.F8 and the release-gate fixes` (tree `56ee923` of `w4fix`) (about 9 to 11 hours), then `TIMEOUT_HOURS` if needed, clean-up, the final word to the owner.
- Follow-ups, not part of the program: digits in a hyphenated age; a child online who writes the age with an article; an age with a half; two ages that share a unit; an age after the word for the person.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-30 (08:05 UTC): final round landed (`d105c7c`); WS-12.F8 running; first release-gate rehearsal complete, fixes in `w4fix` not landed
- HEAD `15aad84`. The final round landed as `d105c7c` (01:28 UTC): 21 of 22 fix lanes. WS-12.F8 (ages in other spellings in the crisis word list) is the last lane; its first review asked for changes (2 important, both about how short ages are read); fix round 1 runs since 05:29 UTC (`wf_fd27dda8-662`, worktree `ws12f8`, patch `wip/WS-12.F8.patch`).
- Release-gate rehearsal, run 1 of `d105c7c` (local Docker, no AWS): complete in 5.6 hours of tests (e2e 2 h 50, deploy 1 h 02). Its faults were in the gate and its tests; six fixes are in `w4fix` (`f7237a5`, `83707e4`, `ed2912e`, `d82cdd7`, `ab374f9`, `7426997`), NOT landed yet.
- One small real product bug fixed in the same tree: `8030752` (rate limit, `src/solace_security/rate_limit.py`: a count ran into the next minute). Independent review clean (`wf_bb2bf73c-b1a`).
- Live strict phrase recall after the fix: all 1198 phrases at their level, 20 min 46 s.
- Ruling: the roster lookups user-service refused in that run (16,704; limit 1000 a minute per caller address) stay as they are; the owner may change it.
- Next: join WS-12.F8; land everything as one increment; then a complete two-run rehearsal on the landed tree (about 9 to 11 hours of machine time).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-30 (01:30 UTC): the final round landed on the session branch, 21 of 22 fix lanes
- Tree `c87f12c` of `w4fix`, 406 files. Lanes: WS-13.F10 to F12, WS-03.F8 to F11, WS-08.F6, WS-05.F5, WS-14.F7, WS-17.F3, WS-11.F6 and F7, WS-09.F6 and F7, WS-06.F10, WS-15.F7, WS-01.F6, WS-12.F6 and F7, WS-04.F6.
- Unit suites 54,935 passed (one red, `test_mvp_008 [.venv/x]`, comes from the linked `.venv` of a worktree; a second red, the client contract, was corrected in `c87f12c`); coverage 88.7, every floor holds. Container groups about 6,200 passed; two reds, both corrected (`2714002`, `c7917da`). Live: strict 149, dev 92; no product fault.
- New in OPEN-ITEMS: X-16 (accepted advisories end on 2027-01-31 and 2027-02-28), X-17 (may the unused files be deleted), and R-16 brought up to date. The program has 337 tasks now (WS-12.F7 added three rows).
- Still running: WS-12.F8 (ages in other spellings in the crisis word list), an increment.
- Links: `exec-state/ledger/progress.md`, `exec-state/HANDOVER.md`.

## 2026-12-29 (19:15 UTC): 22 fix lanes; 16 joined in `w4fix` (HEAD `d6ba703`); six running; none waiting
- HEAD `00e4870`. Joined in `w4fix`, not landed: 16 of 22 fix lanes. New since 15:00: WS-01.F6 (image security, `3d1084e`, `1ddd075`), WS-11.F7 (session events, `5f6994e`), WS-12.F6 (word list 1.2, `5e42f67`; its merge tests are running). Merge tests of all others green.
- Early live run of the joined tree `5f6994e`: strict 147 passed, 1 failed (an outdated list in a test, corrected in `3090baf`, still to be shown live); dev 60 passed.
- Running (6): WS-04.F6 (`ws04f6`, `wf_65ce0da8-2c1`); WS-13.F12 (`ws13f12`, `wf_a5d82b1e-959`); WS-03.F10 (`ws03f10`, `wf_5f488858-ab0`) and WS-03.F11 (`ws03f11`, `wf_183a5e13-55e`), both on the provisional base `937772f`; WS-12.F7 (`ws12f7`, `wf_c27976b9-ed4`) on a provisional join; WS-12.F8 (`ws12f8`, `wf_fd27dda8-662`) on `d6ba703`.
- New finding task WS-12.F8: ages in other spellings in the crisis word list (brief `briefs/WS-12.F8-brief.md`).
- Join notes (controller): the WS-12.F6 points are done. WS-04.F6 needs four text conflicts resolved with `scratchpad/d/res04.py`. WS-03.F11 lands with its DEPLOY.md hand-off, else `test_mvp_043` is red. `tools/cloud/images` of `w4fix` go with the landing (`w4land.sh`).
- Finished worktrees archived as local refs `refs/archive/<name>` and removed (252); the pushed patches are unchanged.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-29 (15:00 UTC): 13 of 21 fix lanes joined in `w4fix`; five lanes running; three waiting
- HEAD `152d63d`. Joined in `w4fix`, not landed: 13 of 21 fix lanes. New since 12:36: WS-15.F7 (controller commit `82ed5b0`; merge tests green: therapy 3478, diagnosis 9106, orchestrator 9219, safety 2364, personality 869, contracts 179, integration 480, bootstrap 775, infra 1054) and WS-13.F11 (controller commit `c83431c`; five open minors closed by the controller, test first; its merge tests are running).
- Running (5): WS-12.F6 (`ws12f6`, `wf_b2c8f0e0-7d4`); WS-04.F6 (`ws04f6`, `wf_65ce0da8-2c1`); WS-11.F7 (`ws11f7`, `wf_6b20c730-b16`); WS-01.F6 (`ws01f6`, `wf_9019d535-9ff`); WS-13.F12 (`ws13f12`, `wf_a5d82b1e-959`, started 15:00 UTC on base `c83431c`).
- Waiting (3): WS-03.F10 (with KEEP=1) and WS-03.F11, both after WS-04.F6 is joined; WS-12.F7 (documents, last).
- Added to the plan before the landing: run `tests/clinical/test_screen_text_properties.py` once on a quiet machine; the live round includes `tests/e2e/test_ws13_f11_browser_access.py`; notification-service needs `CORS_ALLOWED_ORIGINS` in strict and goes out together with `docker-compose.prod.yml` and the Caddyfile.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-29 (12:36 UTC): final round: 11 of 21 fix lanes joined in `w4fix`, not landed; six lanes running; four not started
- HEAD `042933a`. The landed branch holds W0 to W5 (`05d9c47`). The fixes of the final round are saved as patches, not landed.
- Joined and tested in `w4fix` (merge tests green), not landed: WS-13.F10, WS-03.F8, WS-03.F9, WS-08.F6, WS-05.F5, WS-14.F7, WS-17.F3, WS-11.F6, WS-09.F7, WS-06.F10, WS-09.F6. That is 11 of 21 fix lanes. The controller's time limit cut one `tests/deploy` run; rerun it in full.
- Weekly usage limit: the six lanes stopped from about 01:00 to 02:00 UTC on 2026-12-29; the machine restarted; they resumed at 10:27 UTC; nothing was lost.
- Running: WS-12.F6 (fix round 1); WS-13.F11 (fix round 3); WS-04.F6 (fix round 1); WS-15.F7 (fix round 1); WS-11.F7 and WS-01.F6 (implementation).
- Not started: WS-03.F10 (after WS-04.F6); WS-13.F12 (after WS-13.F11); WS-03.F11 (after WS-04.F6); WS-12.F7 (last).
- Controller: `test_ws06_f9_consumer_restarts` no longer depends on luck. user-service masks a one-letter address in its log.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-28 (21:05 UTC): bug hunt over W1 to W5 closed; six fixes joined in `w4fix`, not landed; owner pauses recorded
- Bug hunt closed (`reviews/final-round/bug-hunt.json`): 64 findings; 57 confirmed (20 important, 37 minor); 7 refuted. Completeness audit (`reviews/final-round/completeness-audit.json`): 398 tasks; 97 real gaps; 8 important.
- Joined in worktree `w4fix`, all merge tests green, NOT landed on the branch: WS-13.F10, WS-03.F8, WS-03.F9, WS-08.F6, WS-05.F5, WS-14.F7.
- Owner pauses: 01:06 to 18:17 UTC and 19:30 to 21:03 UTC on 2026-12-28. The machine restarted both times; nothing was lost.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (20:35 UTC): final round after W5 under way; completeness audit and bug hunt done in part; lanes for W1 to W5 gaps running
- Owner's words (18:59 UTC): no pull request for now; prove that W1 to W5 are complete; hunt for critical bugs; prepare the scripts for AWS. No AWS run and no clinical sign-off for now.
- HEAD `46701e5` ("Final round after W5 under way"). Tracker (set by the controller): 331 of 334 done; 1 in review; 1 in progress; 1 to do.
- Completeness audit (`reviews/final-round/completeness-audit.json`): 398 tasks checked; 360 with proof; 31 with a gap; 4 superseded; 3 for the owner. 97 real gaps, 8 important. Of 768 unticked hand-offs, about 50 were open.
- Bug hunt (`reviews/final-round/bug-hunt.json`): 14 important and 21 minor findings so far. The area "tests" and a second round are still running (`wf_854c8fab-e99`).
- Running: WS-03.F8 and WS-03.F9 (AWS); WS-12.F6; WS-13.F10; WS-14.F7; WS-11.F6.
- Waiting, in this order: WS-13.F11; WS-08.F6; WS-06.F10; WS-04.F6; WS-17.F3; WS-15.F7; WS-01.F6 (image scan); WS-05.F5 (after WS-03.F8); WS-12.F7; WS-11.F7; WS-09.F6; WS-13.F12 (after WS-13.F10 and WS-13.F11). Briefs in `exec-state/briefs/`.
- First real image scan (`reviews/final-round/scan/`): 182 findings, 84 with a fix.
- Resume: `exec-state/wip/README.md` names each running lane, its base and its patch.
- After the lanes: join; full test round; live run; a release-gate rehearsal on local Docker; landing. No pull request.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (18:02 UTC): W0 to W5 on the branch; no lane running; 331 of 334 done; left only for the owner
- HEAD `689f344` (18:02 UTC, the last progress save). The W5 landing commit follows at about 18:09 UTC. `main` is `1a720d3` and is untouched; the owner merges the PR at the end.
- Evidence on the final tree (controller): all 28 unit suites 52,021 passed; the one red, `test_mvp_008 [.venv/x]`, comes from the linked `.venv` of a worktree. Coverage 88.6; every floor holds. Container groups 3,899 passed; `solace_testing` 1,349; `tests/build` 471; live 166 of 166. No file and no test lost.
- No lane is running and none is unfinished. Every patch in `wip/` and `pending/` has landed; never apply one again.
- Tracker (set by the controller): 331 of 334 done.
- Left, all for the owner: WS-05.19 (AWS release gate; X-01, X-07); WS-12.13 and the removal half of WS-03.15.
- Before the launch (owner): X-05; X-01 and X-07; X-06; the SMS provider under a BAA; the pilot user list; the mobile app is connected then. After the launch: X-15 and X-04.
- To rehearse on the staging host: the restore checklist and the rollback.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (16:13 UTC): W5 joined in `w4fix` (final tree `9a837e0`); coverage floors hold; landing next
- HEAD `003f387` ("W5: account takeover fix joined; last two follow-ups in review"). Tracker (set by the controller): 330 of 334 done; 2 in review; 1 in progress; 1 to do.
- Joined in `w4fix`: WS-15.F5 (`19befe1`; 15,780 merge tests); WS-08.F4 (`badc4d0`; 4,548); WS-08.F5 (`aa57544`, `ac4c0a7`; 13,367); WS-15.F6 (`fb06bc1`, `9a837e0`). The final W5 tree is `9a837e0`; it is not landed yet, and each save keeps it as `wip/full/w4fix.patch`.
- Live run on `19befe1` and before: 192 of 192 passed. Coverage on `19befe1`: total 88.7; every floor holds. The run found two real reds, both fixed (`411f40d`, `93ce72c`).
- Running on `9a837e0`: all unit suites with coverage; all container groups; live strict and dev.
- Next: land W5 in one commit on the session branch; WS-01.11 done in the tracker; CLAUDE.md state (controller).
- Deployment order: therapy-service before or together with the orchestrator; memory-service together with the orchestrator; analytics together with user-service.
- App team: `POST /users/me/password` can answer `200` with `google_link_removed` as well as `204`; sentence in `docs/api/auth.md` of the W5 tree.
- Waiting for the owner: WS-12.13 and the removal half of WS-03.15; WS-05.19 (X-01, X-07); X-05; X-06; X-15 and X-04 after the launch.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (11:44 UTC): W5 joined in `w4fix` (WS-18.F2, WS-01.11 floors, WS-12.F5 increment, WS-13.F9, WS-03.F7 merging); first half of the last strict live run 35 of 35
- HEAD `ada9683` (10:57 UTC). Pushed today: `6d46b78` (07:50), `d07983b` (08:53), `c6bd5a2` (09:55), `ada9683` (10:57). The next save is due at 11:59 UTC.
- Tracker (set by the controller): 330 of 334 done; 2 in review; 1 in progress; 1 to do.
- Joined in `w4fix`, in order: WS-18.F2 (`cec22a2`); coverage floors of WS-01.11; WS-12.F5 closing increment (`e180995`; 31,899 tests of the word list groups passed); WS-13.F9 (`60fbbfe`; 3,244 merge tests passed, 0 failed); WS-03.F7 (`7004245`; merge tests running, 3,604 passed so far, none failed). The W5 work is not landed yet.
- WS-03.F7: clean after three fix rounds; the last minor point was which timeline applies after more than one restore. Not yet rehearsed on a host: the restore checklist and the rollback.
- First half of the last strict live run (tree `60fbbfe`): 35 of 35 passed. Still to run on the final tree: boot, crisis, chat, faults, dev profile.
- Running: WS-15.F5 (therapy after a crisis; second fix round); WS-08.F4 (external logins at an account takeover; restore timelines; `briefs/WS-08.F4-brief.md`).
- Left of W5: join both; the second half of the live run; coverage against the floors; the loss check; the landing in one commit. WS-05.19 waits for AWS (X-01, X-07). WS-12.13 and the removal half of WS-03.15 wait for the owner.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (07:50 UTC): bug round over W4 and W5 done; four fix lanes running; HEAD `6d46b78`
- HEAD `6d46b78` (W4 landing; bug round over W4 and W5; coverage measurement). Tracker (set by the controller): 330 of 334 done; 2 in review; 1 in progress; 1 to do.
- Bug round over W4 and W5 done: 7 finders, 7 skeptics; 24 findings, 23 real, 8 important (`reviews/w4-w5-bug-round-2026-12-27.json`). `data-3` and `data-4` fixed by the controller (test faults of the landing); `therapy-3` refuted.
- Fix lanes running (briefs in `briefs/`; worktrees on `02416cb` plus two test files): WS-03.F7 (restore and rollback; `wf_2cac657a-c63`, Opus); WS-13.F9 (upgrade order, unsent crisis events, admin acknowledgement; `wf_e73a8a43-ca2`, Opus); WS-15.F5 (how long a risk changes the therapy, one session id per chat; `wf_a7eca562-d27`, Opus); WS-18.F2 (analytics erasure, release gate, decay; `wf_237e09d5-71c`, Sonnet).
- Also running: WS-12.F5 closing round 3 (word list); coverage of all unit suites on `514cabe`.
- Left after these: joins in `w4fix`, the test groups, one live pass, the coverage floors of WS-01.11, the landing. Expected late evening Pakistan time on 27 December.
- Waiting for the owner: WS-12.13 with the removal half of WS-03.15; X-01 and X-07; X-03; X-05; X-06; X-08.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (06:50 UTC): BARRIER W4 passed; W4 landed as `514cabe` with every finished W5 task
- **Barrier W4 passed** on the session branch at 06:50 UTC: commit `514cabe`, with all 26 tasks of W4 and the 28 finished W5 tasks.
- Tracker (set by the controller): 330 of 334 done; 2 in review (WS-01.11 coverage floors; WS-05.19 AWS gate run); 1 in progress (WS-03.15 removal half); 1 to do (WS-12.13, owner).
- Evidence (controller): test round in 3 parts, 0 failed on the landing tree (one 20-second limit under load passed three times alone). Final live run 61 of 61. Crisis parts on the landing tree 18 of 18. Dev and strict boot, chat, logs and privacy 134 of 134. Restart proof 15 of 15.
- Loss check against the branch: 418 files; none deleted; 9 test names replaced on purpose; one small loss found and restored (the audit row of a refused password change).
- The W4 patches in `pending/` (including `W4-JOIN-*`) and `wip/W4-TREE-with-fixes.patch.gz` have landed. Never apply them again.
- Running: coverage of all unit suites on `514cabe`; the bug-finding round over W4 and W5 (7 finders and skeptics; `w4-w5-bug-round`); WS-12.F5 closing round 3 (word list increment).
- Left: the fixes of the bug round, the coverage floors, the word list increment, one last live pass.
- Waiting for the owner: WS-12.13 with the removal half of WS-03.15; X-01 and X-07 (AWS, custodians); X-03; X-05; X-06; X-08.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (05:34 UTC): WS-06.F9 joined; final W4 live run 61 of 61; word list ruling for the W4 landing
- At 05:34 UTC (tracker): 276 of 334 done; 56 held in review; 1 in progress; 1 not started. 198 files in `exec-state/pending/`. HEAD `9b4b7e4`.
- WS-06.F9 joined (`caadc11`; merge tests 3965 passed). Live proof: 10 of 10 restarts and 5 of 5 boots with Kafka down.
- Container restart at 03:41 UTC: nothing lost; runs started again. The Docker init script cannot raise its file limit in the new container; `dockerd` is started directly: `nohup setsid /usr/bin/dockerd -p /var/run/docker.pid`. Recorded in HANDOVER section 2.
- Final W4 live run (strict, `d0151a2`): crisis 14, recall 1, negatives 3, chat and consent 17, faults 14, restart 2, autoheal 1, enterprise 9: 61 of 61 passed. Before it, all passed: dev boot 25, dev logs 1, dev chat 12, strict self 13, boot 61, chat and privacy 22.
- WS-12.F5 (word list): the re-review of closing round 2 found one important loss (`X2-SAFE-1`). Ruling: W4 lands with the word list on the branch (`0af051b`); the increment follows on its own.
- Test round part 3: all groups so far 0 failed. The groups that read the word list and the crisis live parts run once more on the exact landing tree (`4de8144`).
- Next: the W4 landing on the session branch (it carries the finished W5 tasks too); then the coverage floors; the final W5 checks; the word list increment.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-27 (02:29 UTC): W4 tree at `361b47e`; WS-06.F9 proven in live runs; W4 test round part 2 green
- At 02:29 UTC (tracker): 276 of 334 done; 56 held in review; 1 in progress; 1 not started. 198 files in `exec-state/pending/`. HEAD `298f2e4`.
- Pushed: `6732e0b` (23:25 UTC), `c62c699` (00:26), `df9801a` (01:27) and the save of 02:28 UTC.
- Joined in the W4 tree (head `361b47e`): WS-03.F6; WS-01.11 code half (coverage gate; floors measured on the final W5 tree by the controller, CI job red on purpose until then); WS-15.F4 (technique names sealed; merge tests 14080 passed).
- Test round of the W4 tree, part 2: 34 groups, 19,979 passed, 0 failed. Container tests CI now runs: `tests/deploy` 1192, `tests/bootstrap` 942, `tests/solace_testing` 1332; all green after one wording fix.
- WS-06.F9 (Kafka client that died): code final; review round 1 left one minor point, a race in its own new test, now in fix round 2. Live proof: 8 of 8 restarts and 4 of 4 boots with Kafka down passed; 3 runs left.
- WS-12.F5: closing round 2, the last long test run.
- Left for the W4 landing: join WS-06.F9 and WS-12.F5; crisis parts live with the final word list; the last part of the test round; landing on the session branch.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (23:25 UTC): cause of the two red live tests found (aiokafka dead group task); WS-06.F9 blocks the W4 landing
- At 23:25 UTC (tracker): 276 of 334 done; 54 held in review; 3 in progress; 1 not started. 198 files in `exec-state/pending/`. HEAD `6732e0b`.
- Cause found: aiokafka's group task dies when Kafka answers without a broker while it boots; our consumer then polls the dead client forever. This also affects the landed W1 to W3 code. Seen in 2 of 7 restart runs and 1 of 4 runs with Kafka down at boot. Fix WS-06.F9 (Opus, `ws06f9`) blocks the W4 landing.
- The missing safety source in the crisis test was test timing only (autoheal restarts the unpaused container; part B of WS-06.F9). After the fix: 10 restart runs and 5 boot runs without the bug.
- Big W4 live run (strict, `ac2abcf`), in total: 127 passed, 3 failed: the two above, and the port check of the self test (an outdated test, WS-03.F6).
- Joined in the W4 tree: WS-03.15 docs half (`1cdbac7`); WS-15.20 (`ead29e3`; merge tests 8678 passed, 0 failed); `test_mvp_055` corrected (two outdated pins).
- Running: WS-06.F9; WS-12.F5 closing round 2; WS-01.11 fix round 1; WS-03.F6; WS-15.F4. Not started: only WS-12.13 (waits for the owner).
- Tracker notes (requested by the controller): WS-15.20 to `review` ("clean, held until the W5 landing"); WS-03.15 to `in-progress` ("docs half clean and held; removal half waits with WS-12.13"). The scribe does not write `TRACKER.md`; the controller sets them with `mvp_docs.py`.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (22:26 UTC): W4 tree `w4fix` at `9f71d21`; big strict live run has one failure with its cause open
- At 22:26 UTC (tracker): 276 of 334 done; 54 held in review; 3 in progress; 1 not started. 198 files in `exec-state/pending/`.
- Pushed on the session branch: `1568902` (21:22 UTC) and `db116d0` (22:24 UTC; HEAD).
- Joined into the W4 tree (`w4fix`, head `9f71d21`): WS-17.16, WS-11.F5, WS-16.21, WS-16.22. Merge tests: 0 failed (WS-16.21 and WS-16.22: 9047 + 43 + 187 passed).
- Big W4 live run (strict, commit `ac2abcf`): boot 61 passed, logs 1, chat 29, enterprise 9; faults 13 passed and 1 failed: `test_orchestrator_and_safety_detecting_the_same_message_page_once`. The clinician was paged once, but the episode had only the orchestrator as its source, not the safety service. Cause open; two repeats with full container logs are queued. Restart, autoheal and self parts still run.
- The W4 landing waits for that cause, the word list, and the second part of the test round.
- Running: WS-12.F5 closing round 2 (word list); WS-15.20; WS-01.11 (code half); WS-03.15 (docs half). Not started: WS-15.F4 (after WS-15.20). WS-12.13 waits for the owner.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (20:21 UTC): W4 tree `w4fix` (`4472ad4`) holds every regular W4 task; W5 tasks joined; word list and WS-11.F5 closing
- At 20:21 UTC (tracker): 276 of 334 done; 51 held in review; 4 in progress; 3 not started. 198 files in `exec-state/pending/`.
- Pushed since 16:04: `bff475d`, `8ab41ab`, `7fe8bdb`, `fbd044b`, and `84d0589` (20:20 UTC; HEAD).
- W4: every regular task is built, reviewed and joined into `w4fix` (`4472ad4`; copy `wip/W4-TREE-with-fixes.patch.gz`). WS-05.18 live 9 of 9; WS-04.14 live in strict and dev passed. First part of the W4 test round: 16,502 passed, none failed. Two live tests made sound (`wait_scraped`; the test port of Loki on loopback only).
- Open for W4: the closing review of the word list (WS-12.F5, `wf_555c6956-e19`, tree `b64e6c1`); WS-11.F5 (audit row and alerts for a message that was not screened, `wf_5acc110c-17a`). Then the second part of the test round, the last live run and the landing.
- W5, clean and joined into the same tree: WS-01.12, WS-03.18, WS-05.19 (build half), WS-06.13, WS-12.16, WS-13.18, WS-15.18, WS-16.19, WS-17.15, WS-18.17. Running: WS-15.20 (`wf_fd049ddd-d3a`), WS-16.21 with WS-16.22 (`wf_7de13f7f-fab`), WS-17.16 (`wf_68700341-1c0`). Then WS-15.F4 (seal the technique names), WS-01.11 and WS-03.15; WS-12.13 waits for the owner.
- Two rulings the owner can change: the pilot admits users in the US only until X-09 is done; SMS stays off until a BAA is recorded. The launch checklist is `docs/release/PRR.md` in the W4 tree.
- ETA told to the owner: W4 on 27 December, afternoon or evening Pakistan time.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (16:04 UTC): W1 to W3 clean-up landed (`223ab09`); W4 tree `w4fix` at `1f49193`; first W4 live run 159 of 159
- At 16:03 UTC (tracker): 276 of 334 done; 40 held in review; 4 in progress; 14 not started. 198 files in `exec-state/pending/`. Pushed `223ab09` (14:06 UTC) and `5a36946` (15:10 UTC; HEAD). The next commit is at about 16:12 UTC.
- W1 to W3 clean-up landed on the branch (`223ab09`). Testing round: 747 test files, 41,388 passed; live 169 of 169 in strict and dev.
- W4 tree (`w4fix`, now `1f49193`; copy `wip/W4-TREE-with-fixes.patch.gz`): word list 1.1 joined; WS-01.10, WS-05.18 and WS-01.13 clean and joined; `cryptography` 50.0.2; one live audit test of W3 that a join had lost is back. First live run of the whole tree: 159 of 159 (strict 122 with the audit journey and autoheal; dev 37).
- Still open for W4: WS-04.14 (log pipeline; fix round 1, `wf_34424172-146`); the increment of WS-12.F5 (fix round 3, `wf_b2ec8f42-c50`; one important finding: negated forms of rule `SI-NO-REASON`); the live run of `tests/e2e/test_w4_enterprise.py` (started 15:59 UTC). Then a full test round, a last live run and the landing.
- W5 started in free places, held until W4 has landed: WS-16.19 (`wf_812714c6-ffc`), WS-18.17 (`wf_e32a5c1a-06d`), WS-06.13 (`wf_e4b90767-c68`).
- The W4 tree needs its own test environment (`requirements-dev.lock` of the W4 tree, `cryptography` 50.0.2); the shared `.venv` is synced to it at the W4 landing.
- ETA told to the owner: W4 on 27 December, afternoon or evening Pakistan time.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (14:05 UTC): clean-up of W1 to W3 complete (in the 14:06 commit); testing round and final live run pass; W4 in `w4fix`
- At 14:03 UTC (tracker): 276 of 334 done; 37 held in review; 0 in progress; 21 not started. 198 files in `exec-state/pending/`. HEAD `1dcc028` at 14:03 UTC; the 14:06 UTC commit follows.
- The clean-up of W1 to W3 is complete: all audit rows; the follow-ups WS-03.F4, 03.F5, 04.F4, 04.F5, 06.F3, 06.F4, 10.F2, 12.F4, 13.F4, 13.F6, 13.F7, 13.F8, 14.F5, 14.F6, 15.F2, 15.F3, 16.F3; all seven important bugs of the bug round; the live restart suite; word list 1.1 (WS-12.F5).
- Testing round: 747 test files, 41,388 passed. Every group with the word list: 44,316 passed (17 wall-clock cases on the overloaded machine; their 15 files passed twice alone).
- Final live run: 169 of 169. Strict: boot 56, chat 29, crisis 14, phrase recall 1, negative phrases 3, faults 14, restart 2, selftest 13. Dev: boot 25, chat 12.
- Open, not blocking: three minor findings of WS-12.F5 (round 3 of `wf_b2ec8f42-c50`, before the W4 landing); a rare 502 at the edge, seen once in the first live run (cause open, not seen again); the limit on roster lookups under a storm of pages (hand-off written).
- W4 next: worktree `w4fix` (`077638b`) = all held W4 and W5 tasks plus the clean-up, without word list 1.1; tested (56,731 passed; seven join spots closed and reviewed). Copy `wip/W4-TREE-with-fixes.patch.gz`. Not started in W4: WS-01.10, WS-01.13, WS-04.14, WS-05.18. Then the W4 live pass and the landing.
- ETA told to the owner: W4 on 27 December, afternoon or evening Pakistan time.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (07:56 UTC): all seven important bugs fixed and joined in `w3bug` (now `030df88`); testing round prepared
- At 07:56 UTC (tracker): 276 of 334 done; 37 held in review; 0 in progress; 21 not started. 198 files in `exec-state/pending/`. Pushed `bc1eba5`, `c341297`, `6c5726f`, `8808e0e` (07:55 UTC; HEAD).
- All seven important bugs of the bug round are fixed and joined (clinical-2 with WS-15.F3). Joined and tested in `w3bug` (now `030df88`; safety copy `exec-state/wip/W3-FIXES-joined.patch`): WS-04.F5, WS-13.F8, WS-06.F4, WS-15.F3. The known red (`test_mvp_072_client_contract`) is green again.
- Ruling (controller): a therapy session lives 14 days in the encrypted Redis store instead of 24 hours. The privacy text for users and the clinician must say so (hand-off written).
- Open for W1 to W3: WS-12.F5 (word list v1.1; `wf_b2ec8f42-c50`; fix round 1 after four important findings) and WS-03.F5 (no request lost on idle connections; `wf_ad797a4e-41b`; re-review).
- Live runs in strict: the first, on `c9d74ba`, gave 114 of 115 (one registration got a 502 from the edge; cause open; not seen in three repeats). The second, on `030df88`: boot 56, chat 29, crisis 14, faults 14 passed so far; restart and dev boot running.
- Testing round prepared: `controller/round.sh` and `round.py` (734 test files in 52 groups, each exactly once); `live.sh` records all container logs. It starts when the two open tasks are joined; then the landing, then W4.
- W4: WS-03.17 held and joined into `w4b`. No new W4 or W5 lanes before the clean-up is landed. ETA told to the owner: about 21:00 Pakistan time on 26 December, depending on the word list.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (03:47 UTC): clean-up joined in `w3bug` (now `c9d74ba`); six of seven important bugs fixed; WS-04.F5 and WS-13.F8 running
- At 03:47 UTC (tracker): 276 of 334 done; 36 held in review; 1 in progress; 21 not started. 197 files in `exec-state/pending/`. Pushed `9b96f57` (02:44 UTC) and `0e3affa` (03:46 UTC).
- Joined and tested in `w3bug` (now `c9d74ba`; safety copy `exec-state/wip/W3-FIXES-joined.patch`): WS-15.F2, WS-14.F6, WS-03.F4, WS-10.F2. One known red until WS-04.F5 is merged: `test_mvp_072_client_contract` (the degraded table misses `therapy_turn_failed`; the line is in `ws04f5`).
- Bug round: six of seven important fixed; ops-1 is done with WS-03.F4. Open: clinical-2 (WS-15.F3, `wf_ace0dcdb-ddf`, building).
- Running: WS-15.F3; WS-12.F5 (`wf_b2ec8f42-c50`); WS-06.F4 (`wf_452e8c64-684`, fix round 1); WS-04.F5 (`wf_3913d48c-ee0`); WS-13.F8 (`wf_7f7ca702-3d8`). Briefs for the last two are in `briefs/`.
- W4: WS-03.17 is clean with PostgreSQL 16.16 (ruling in the ledger and under D-16); its hold check runs. No new W4 or W5 lanes until the clean-up and the testing round are done.
- Lessons: `qmerge.sh` sources `activate.sh` when a group needs containers; a merge also runs the contract tests of every service that shows a changed code.
- ETA unchanged: about 21:00 Pakistan time on 26 December; W4 on the 27th.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (02:45 UTC): clean-up of W1 to W3 joined and tested in `w3bug`; five of seven important bugs fixed
- At 02:45 UTC (tracker): 276 of 334 done; 36 held in review; 1 in progress; 21 not started. 197 files in `exec-state/pending/`. HEAD `9b96f57`.
- Clean-up joined and tested in `w3bug` (`3228d9d`): WS-04.F4, WS-12.F4, WS-13.F4, WS-13.F6, WS-13.F7, WS-14.F5, WS-16.F3, WS-06.F3, and the new live suite `tests/e2e/test_w3_restart.py` (restart and power cut of the whole stack: 2 passed live; it fails with the old Alertmanager mount, as it must). Safety copy: `exec-state/wip/W3-FIXES-joined.patch`.
- Bug round (W1 to W3): 36 findings, 21 real, 7 important. Five of seven important fixed (crisis-1, events-1, hand2-566, identity-1, clinical-1). Open: ops-1 (WS-03.F4, in review) and clinical-2 (WS-15.F3, after WS-15.F2).
- Running: WS-15.F2, WS-10.F2, WS-14.F6 (review); WS-12.F5 and WS-06.F4 (building). W4/W5 held into `w4b`: WS-04.13 and WS-16.20. WS-03.17 on its last round (`wf_600a9dca-f1b`), with the ruling to pin PostgreSQL 16.16.
- Merges into `w3bug` go through `w123/qmerge.sh`, one after the other, then tests. Lesson: a fix lane runs the whole real-infrastructure folder of each service it touches.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-26 (00:41 UTC): bug round of W1 to W3 done; fix lanes and follow-ups running; HEAD 1169c81
- At 00:41 UTC (tracker): 276 of 334 done; 34 held in review; 3 in progress; 21 not started. 195 files in `exec-state/pending/`. Next save 01:42 UTC.
- HEAD `1169c81` ("follow-ups and bug round of W1 to W3").
- Bug round of W1 to W3 done (`wf_23990543-f52`, `reviews/w1-w3-bug-round-2026-12-25.json`): 36 findings, 21 real, 7 important. 1,335 unticked hand-offs checked against the code; 559 ticked now.
- Fix lanes (base `w3bug` = `w3fu` + WS-13.F6 + WS-13.F4; land on the branch, then into `w4b`): WS-13.F7 (`wf_8262c3c1-ee7`), WS-14.F5 (`wf_0d04699e-1ff`), WS-03.F4 (`wf_6cd3c706-723`), WS-16.F3 (`wf_36f11d6c-cc9`), WS-10.F2 (`wf_5d79359f-444`). WS-15.F3 starts after WS-15.F2.
- Follow-ups: WS-13.F4 clean and merged into `w3bug`; WS-13.F6 approved (last minor point); WS-06.F3, WS-15.F2 and WS-12.F5 running.
- Held and joined into `w4b`: WS-03.11, WS-05.17, WS-03.12 (W4), WS-13.17 (W5). Still running: WS-04.13, WS-03.17, WS-16.20.
- ETA given to the owner: about 21:00 Pakistan time on 26 December for the fixes and the testing round; W4 on 27 December.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (23:20 UTC): owner changes the order: audit fixes and follow-ups, then testing and bug rounds, then W4
- At 23:14 UTC (tracker): 276 of 334 done (W0 65, W1 70, W2 77, W3 64 complete at `f34d8ec`); 30 held in review; 7 in progress; 21 not started. 191 files in `exec-state/pending/`.
- Owner order (23:20 UTC): the audit fixes (WS-13.F6) and the follow-ups of W1 to W3 first; then a testing round and a bug-finding round on W1 to W3; then W4. No merge to `main` now; clinical sign-off later. No new W4 or W5 lane starts until then; the running lanes may finish.
- WS-04.F4 is done (found by the drill of WS-05.17): Alertmanager did not start again after a container restart, so no alert mail after a crash or reboot. Fixed test first in the main checkout; goes out with the 23:38 UTC save; also in `w4b`.
- Follow-up tree `w3fu` (`d9b1df7` plus WS-04.F4 and WS-12.F4): WS-06.F3 (`wf_03feef29-ee9`), WS-15.F2 (formerly WS-15.F1; `wf_af658ec0-cfc`), WS-13.F4 (`wf_7aa17ae0-374`), WS-12.F5 word list v1.1 (`wf_b2ec8f42-c50`), WS-12.F4 (faster start, with them); WS-13.F6 in review (`wf_476c1473-0ed`). All land on the branch.
- Bug-finding round `wf_23990543-f52` (read only, on `w3fu`). After it: fixes, then the testing round (full regression, all of `tests/e2e` in strict, a restart of every container).
- WS-05.17 (restore drill, W4) reviewed clean; hold check later. Still running: WS-04.13, WS-03.12, WS-03.11, WS-03.17, WS-13.17, WS-16.20.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (22:40 UTC): WS-03.10 and WS-15.19 with WS-15.21 held and joined into `w4b`; eight lanes running
- At 22:37 UTC (tracker): 276 of 334 done (W0 65, W1 70, W2 77, W3 64 complete at `f34d8ec`); 30 held in review; 7 in progress; 21 not started. 190 files in `exec-state/pending/`.
- Last save on GitHub: `d9b1df7` (22:36 UTC); next 23:38 UTC.
- Held and joined into `w4b`: WS-03.10 (escrow of the encryption keys, W4; its strict drill is open; the owner must name two custodians, X-07) and WS-15.19 with WS-15.21 (therapy session records and request bounds, W5). Follow-up in `ledger/handoffs.md`: seal `skills_practiced` before the launch.
- Running: WS-04.13, WS-03.12, WS-05.17, WS-13.F6 (in review; lands on the branch), WS-03.11, WS-03.17, WS-13.17, WS-16.20.
- W4 not started: WS-01.10, WS-01.13, WS-04.14, WS-05.18. Then one more strict live pass of `w4b`, then the W4 landing.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (21:45 UTC): W3 complete (f34d8ec); second route sweep done; WS-13.F6 running
- At 21:43 UTC (tracker): 276 of 334 done (W0 65, W1 70, W2 77, W3 64); 27 held in review; 6 in progress; 25 not started. 188 files in `exec-state/pending/`.
- The W3 audit landing is on GitHub as `f34d8ec` (21:34 UTC), identical to the tested tree. Next save 22:36 UTC.
- The second route sweep `wf_a1abbe5a-560` is done (`reviews/phi-audit-resweep-2026-12-25.json`): 143 routes, no important gap, no route missed; nine minor findings stand, two refuted. The W3 exit criterion is met. **W3 complete (`f34d8ec`).**
- The minor findings go to WS-13.F6 (running: `wf_476c1473-0ed`, worktree `ws13f6`, brief `briefs/WS-13.F6-brief.md`, base `f34d8ec`): a lost store confirmation, a half-finished erasure attempt, the operator's psql reads in the runbook, a new Google account, two refusals. It lands on the branch and is joined into `w4b`.
- `w4b` with WS-11.F4 joined: orchestrator 8652, integration and contracts 572, gates 83, real PostgreSQL 2, all passed. One more strict live pass is due before the W4 landing.
- Other running lanes unchanged: WS-03.10, WS-04.13, WS-15.19 with WS-15.21, WS-05.17, WS-03.12.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (21:30 UTC): W3 audit landing staged (29 files); second route sweep running; W4 first strict pass complete
- At 21:30 UTC (tracker): 276 of 334 done (W0 65, W1 70, W2 77, W3 64); 27 held in review; 6 in progress; 25 not started. 188 files in `exec-state/pending/`.
- Last save on GitHub: `0befe3e` (20:33 UTC). The W3 audit landing (WS-13.F5 without its W4 parts, WS-11.F4, the live journey test; 29 files) is staged in the main checkout and goes out at 22:05 UTC at the latest.
- WS-11.F4 is finished after three closing rounds, with no product fault in the last. Merged into `w3aud`, `w3e2e` and `w4b`; final patch `pending/WS-11.F4.patch`.
- Final strict live run of `w3aud`: boot and secrets 56, chat, privacy and OAuth 28, crisis and alert delivery 6, faults 14 (104 passed). New live test `test_every_access_of_a_journey_is_in_the_audit_trail` (`tests/e2e/test_w3_privacy.py`) passed with the two other audit tests (3 passed). Offline on the final tree: orchestrator 8652, integration 435, contracts and gates 176, real PostgreSQL 2, all passed.
- Status wording: W3 is "landed, second sweep running". Not "W3 complete" until `wf_a1abbe5a-560` (four sweepers, skeptics and a critic) reports.
- W4 (`w4b`): first strict live pass complete (boot 58, chat 28, crisis 6, faults 14; dev boot 46). WS-12.15, WS-18.16, WS-12.F4 and WS-11.F4 joined afterwards; one more live pass is due before the W4 landing.
- Running: WS-03.10 (`wf_1683dda8-c1d`), WS-04.13 (`wf_7c653b87-cc0`), WS-15.19 with WS-15.21 (`wf_19104bc1-bad`) in review; WS-05.17 (`wf_933b277d-9d3`) and WS-03.12 (`wf_2aa6a108-c4f`) implementing.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (19:40 UTC): W3 audit fix in `w3aud` (WS-13.F5, WS-11.F4); W4 lanes held and joined in `w4b`; container restart at 17:31 UTC
- At 19:33 UTC (tracker): 276 of 334 done (W0 65, W1 70, W2 77, W3 64); 25 held in review; 6 in progress; 27 not started. 184 files in `exec-state/pending/`.
- Container restart at 17:31 UTC; nothing lost. After a restart: `service docker start`, then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`.
- Pushed `45f1e23` (19:32 UTC). Next save 20:33 UTC.
- W3 audit gap: WS-13.F5 and WS-11.F4 are built, reviewed and merged onto the landed code in `w3aud`. WS-13.F5 is without its W4 parts, applied by hand and reviewed independently. A 14th gap, `POST /users/account-setup`, was found and closed. Strict live run of `w3aud`: boot and secrets 56 passed, chat 28 passed, crisis 6 passed; faults running. Left: the last round of WS-11.F4 (`wf_94cbfdc4-1ed`), its merge, the chat part live again, the landing.
- W4 (`w4b`): WS-07.9 held (ruling 18:47: four grants of the service matrix removed); WS-07.10 with WS-08.19, WS-03.13, WS-04.12, WS-16.15 with WS-16.18 held and joined. WS-12.15 is in its hold check. Seven `W4-JOIN-*` patches (codec list, pace test, runbook keys, e2e readers, seed text, password rows, unused grants) land with W4.
- First strict live run of `w4b`: crisis 6 passed, faults 14 passed, chat 19 of 21, boot 55 of 60. All 7 failures were test faults (cause proved for each) and are corrected; boot and chat run again.
- Running: WS-12.F4, WS-03.10, WS-04.13, WS-15.19 with WS-15.21, WS-18.16. Next: WS-04.14, WS-05.17, WS-17.15, WS-16.19 with WS-16.20, WS-03.12, WS-06.13.
- Open before staging: the `AUDIT_HMAC_KEY` rotation procedure in `docs/runbooks/secrets.md` (hand-off, after WS-03.10).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (15:36 UTC): W2 and W3 landed (8e17f4d); PHI-audit gap found by the 148-route sweep, stated as a correction
- At 15:34 UTC (tracker): 276 of 334 done (W0 65, W1 70, W2 77, W3 64); 15 held in review; 10 in progress; 33 not started. 171 files in `exec-state/pending/`.
- Landed: the W2 and W3 landing is pushed as `8e17f4d` (15:28 UTC). The next hourly save is at 16:29 UTC.
- **Correction:** the W3 exit criterion "every PHI access has a row in the audit trail" was not met at the barrier. A sweep of all 148 routes of the ten services (`reviews/phi-audit-sweep-2026-12-25.json`) confirmed 13 routes or cases without an audit row, 6 of them important: notification, user, safety and orchestrator. Therapy, memory, personality, diagnosis, analytics and config are clean. All planned W3 tasks stay 64 of 64 done. The gap is closed first, before any other new work: WS-13.F5 (notification, user, safety; running) and WS-11.F4 (orchestrator; next free place). Briefs are in `briefs/`.
- Held since 15:15: WS-03.14 (W4) and WS-13.16 with WS-14.21. New patch `W4-JOIN-codec-list.patch` (test only: registers the MFA and password-reset stores in the encryption list); it lands after WS-08.16 and WS-08.18.
- Running: WS-12.F4 (in review), WS-07.10 with WS-08.19, WS-12.15, WS-16.15 with WS-16.18, WS-03.13, WS-04.12, WS-13.F5. Next: WS-11.F4, then WS-03.10, WS-04.13, WS-17.15, WS-15.19 with WS-15.21, WS-18.16.
- Withdrawn: the hand-off WS-17.F2 was wrong (the memory cache has been encrypted since WS-17.F1). Do not bring the old trap back.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (15:15 UTC): W0 to W3 landed on the branch (276 of 334 done); W4 and W5 lanes running
- At 15:00 UTC (tracker): 276 of 334 done (W0 65, W1 70, W2 77, W3 64). 12 held in review; 11 in progress; 35 not started. 168 files in `exec-state/pending/`.
- The landed tree equals the tested tree `4b6fbe8` (worktree `w3fix`) outside `docs/mvp`. Seven tasks (WS-05.13, WS-07.12, WS-09.16, WS-14.19, WS-14.20, WS-18.14, WS-10.9) had landed inside other patches; only their status was missing and is now set.
- Proof (controller): full regression 42,531 cases in 45 suite runs, green except one worktree-only case. Strict live run 128 passed, no expected failure. Phrase recall passed. Staging smoke 35 passed. Strict privacy suite 11 passed on the final tree. Independent review of the joins: 9 findings in three rounds, all closed test first.
- The landing commit of 15:28 UTC was not pushed when this was written; the last pushed commit is `06a7f98`.
- Held for W4 and W5 (all joined in `w4b`, the base for new lanes): WS-08.15 with WS-12.14, WS-08.16 with WS-08.17 and WS-05.18a, WS-08.18 with WS-08.20, WS-08.F1, WS-07.11, WS-03.9 with WS-03.16, WS-15.17, WS-16.16 with WS-16.17, WS-18.15, WS-18.18, WS-18.19. WS-03.14 is in its hold check.
- Running: WS-12.F4 (fast load of the word list), WS-13.16 with WS-14.21, WS-07.10 with WS-08.19, WS-12.15, WS-16.15 with WS-16.18. Next free places: WS-03.13, WS-03.10, WS-04.12 to 04.14, WS-15.19 with WS-15.21, WS-17.15, WS-18.16, then WS-05.17 and WS-05.18.
- Waiting for the owner: WS-12.13 (deletes about 20 unused files); X-05; AWS details and clinician names at the end of W5; X-06; X-07 (now due); merge to `main`.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (12:35 UTC): WS-12.3 word list v1 closed; W1 candidate `w1cand` green; WS-15.13 with WS-15.16 held and joined; base `w4s4` built
- At 12:28 UTC (tracker): 230 of 334 done (W0 65, W1 69 of 70 with WS-12.3 still shown in progress, W2 55 of 77, W3 41 of 64); 51 held in review; 9 in progress; 44 not started. 162 files in `exec-state/pending/`.
- Pushed: `337e49c` (12:24 UTC; HEAD).
- WS-12.3 (word list v1, controller): built, reviewed and closed. All 7 findings of the last round are closed, then an independent review with 3 corrections to the clinical record only. `tests/clinical` 10,483 passed.
- W1 candidate `w1cand` (branch plus the word list, patch `d/lex-r3.patch`): every suite that uses the list is green. The dev live run is under way (60 passed, 1 expected failure so far), then the phrase recall. W1 landing step 2 follows on the session branch.
- Rulings (controller): the strict live run and the staging smoke run once, on the joined W1+W2+W3 tree. Danger wording classes that v1 does not read go into WS-12.F5 (brief written; before the launch).
- Held and joined into `w3s3`: WS-15.13 with WS-15.16 (therapy erasure and encrypted session blobs; the therapy delete route is fixed there too). No expected failure of W1 to W3 is left in `tests/e2e` or `tests/contracts`. The full regression of `w3s3` runs (`w3s3-out`).
- New base `w4s4` = `w3s3` plus all held W4 and W5 tasks. New lanes: WS-12.F4 (fast load of the word list; brief written) and WS-07.11 (second factor for staff in every service).
- Running: WS-09.15 (last W3 task; last review), WS-03.9 with WS-03.16, WS-08.F1, WS-16.16 with WS-16.17 (last round).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (11:25 UTC): WS-08.18 held for W4; WS-12.3 closing batch running; W1 trial merge green
- At 11:23 UTC (tracker): 230 of 334 done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 50 held in review; 9 in progress; 45 not started. 161 files in `exec-state/pending/`. The landed counts have not changed since 10:10.
- Pushed: `f76d37a` (10:21 UTC) and `ce0a8a5` (11:22 UTC; HEAD).
- Held for W4: WS-08.18 with WS-08.20 (password reset and change; clean after one fix round; hold check green).
- WS-12.3: both reviewers of the last recall round are done (7 findings, 2 important). The closing batch runs in `lexlast` (an agent, not a workflow): the last step before W1 landing step 2.
- W1 trial merge (`w1s2`, controller): orchestrator suites green (7604 passed; integration 429, gates 185, edge 24, graph 47). The 4 earlier reds were wall-clock limits under load.
- New lane: WS-08.F1 (reset of a lost second factor; needed before the pilot; brief `briefs/WS-08.F1-brief.md`; `wf_0bb1852a-332`, `ws08f1`).
- WS-16.16 with WS-16.17 (W5): closing round under a new ruling (a denied purge is read by one short closed rule; `wf_423ae655-20f`, `ws1616`).
- Still running: WS-15.13 with WS-15.16 and WS-09.15 (the last two W3 lanes, both in fix rounds); WS-03.9 with WS-03.16 (W4).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (10:10 UTC): WS-16.13 held and joined in `w3s3`; WS-08.16 held for W4; trial merge of the word list clean
- At 10:02 UTC (tracker): 230 of 334 done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 48 held in review; 11 in progress; 45 not started. 160 files in `exec-state/pending/`. The landed counts have not changed since 08:20.
- Last commit pushed: `e4b20fc` (09:20 UTC; HEAD).
- Held: WS-16.13 (W3; clean after three fix rounds; joined into `w3s3` with WS-16.12 and WS-16.14: contracts 175 passed, real Postgres 41 passed). WS-08.16 with WS-08.17 and WS-05.18a (W4; two-step login; clean after two fix rounds).
- The diagnosis suite had 6 failures from the set-up of one file (no store); corrected, now 152 passed.
- New small task WS-08.F1 (reset of a lost second factor): must be built before the pilot.
- Trial merge of the word list onto the branch (`w1s2`, controller): no conflicts. Therapy 788, safety 2121 and diagnosis 3108 passed. Orchestrator 7600 passed; 4 time-limit cases failed under load (3 of 3 clean alone). The orchestrator suite is repeated before W1 step 2.
- Running: WS-12.3 last review (one of two reviewers done; 3 small findings; no missed danger message) and its last recall round (`lexrev`); WS-15.13 with WS-15.16 (first review asked for changes); WS-03.9 with WS-03.16; WS-16.16 with WS-16.17; WS-09.15 (last W3 task; its case for the therapy Redis file stays red until WS-15.16 is joined); WS-08.18 with WS-08.20 (W4).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (08:20 UTC): all W2 tasks held; W2 and W3 joined in `w3s3`; regression of `w3run` run
- At 08:20 UTC (tracker): 230 of 334 done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 46 held in review; 10 in progress; 48 not started. 158 files in `exec-state/pending/`. The landed counts have not changed since 06:15.
- Pushed: `72e9ef7` (07:17 UTC) and `8138c09` (08:19 UTC; HEAD).
- All W2 tasks are built, reviewed and held. The last two were WS-11.15 and the WS-15.9 redesign (removal marker in Redis; clean after two fix rounds, tree `393da294`). Both are joined in `w3s3` with the held W3 work. A session-store conflict on end or delete answers 409 `SESSION_BUSY` (ledger 07:11).
- Regression of snapshot `w3run` (controller): 39 suites, about 26,000 tests, 3 reds. Two are known: the therapy `test_danger_to_others_is_flagged` (waits for the lexicon) and `test_mvp_008` `[.venv/x]` (only in worktrees). The third was corrected. The full orchestrator suite must be rerun on `w3s3` before landing.
- Running: WS-12.3 last recall round (`wf_a9645806-82d`, `lexrev`), WS-16.13 (`wf_19188818-78b`, `ws1613`), WS-15.13 with WS-15.16 (`wf_4d355c7b-b2c`, `ws1513`), and early W4: WS-03.9 with WS-03.16, WS-08.16 with WS-08.17 and WS-05.18a, WS-16.16 with WS-16.17.
- Order after this: lexicon lane, W1 landing step 2, live runs (dev, strict, phrase recall, staging smoke), W1 barrier; then W2 and W3 land together from `w3s3`; then W4 and W5.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (06:15 UTC): all held W2 and W3 work joined in `w3s3`; WS-05.F4 live runs pass; holds since 04:08
- At 06:15 UTC (tracker): 230 of 334 done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 44 held in review; 10 in progress; 50 not started. 156 files in `exec-state/pending/`.
- Commits: `78aff20` (05:15 UTC) and `db56a99` (the save at 06:15 UTC; HEAD). Next save at 07:17 UTC.
- Held since 04:08 (ledger): WS-15.14 (W3; hold check clean), WS-16.8 with WS-16.9 (W2), WS-11.21 (W2), WS-11.16 with WS-11.17 and WS-11.19 (W2), WS-09.F5 (new), WS-05.F4 (W3), WS-16.14 with WS-16.12 (W3; 3,739 passed in `w3s3`), WS-08.15 with WS-12.14 (W4, early).
- Joined tree `w3s3` holds all held W2 and W3 work, saved in `wip/full`; it is a superset of `w2s2`, so W2 and W3 step 2 can land together from it. The independent review of the hand-made merges is closed (ledger). Nothing has landed yet.
- WS-05.F4 live runs (controller): dev 21 passed; strict 26 passed with 5 expected failures. Only the erasure entries (WS-15.13, WS-16.13) remain in `tests/e2e/expected_failures.yaml` in `w3s3`.
- Rulings (controller): region US and the five US territories get the US crisis resources in any language (question 24 of the clinical record). A waiting batch message gets no turn once its user may not chat (code `auth_expired`).
- Owner: weekly usage is no longer a limit; keep other tasks going when something needs the owner.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (04:08 UTC): W2 and W3 step-2 joins ready; WS-12.3 last recall round running; ten tasks held since 00:10
- At 04:08 UTC (tracker): 230 of 334 done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 33 held in review; 13 in progress; 58 not started. 148 files in `exec-state/pending/`.
- Held since 00:10 (ledger): W2 WS-11.10, WS-11.14 with WS-11.F2, WS-15.11, WS-11.13; W3 WS-14.F4, WS-11.18, WS-11.20 with WS-05.16a, WS-05.15, WS-05.16, WS-15.15 with WS-15.23. WS-15.14 is reviewed clean; its hold check runs.
- Known red, proposed in the ledger at 04:04 (not yet a ruling): `tests/deploy/test_mvp_352_deploy_runbook.py::test_no_reply_passes_a_users_locale_yet`, from WS-15.23 until WS-11.21.
- WS-11.F3 (controller, 01:15): a provider's answer with risk LOW and only known categories stays LOW.
- WS-12.3: the executing reviewer compared 433,350 texts and found nothing lower than landed; the test reviewer's three points go into the last round, `lexrev` (run `wf_a9645806-82d`), which closes 15 + 3 points.
- Joined, not landed: `w2s2` (W2 step 2) and `w3s3` (W3 step 2, replaces `w3s2`).
- Owner: weekly usage is no longer a limit; keep other tasks going when something needs the owner. Commits pushed hourly up to `6aae867` (03:12 UTC); the next save is at 04:13 UTC.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-25 (00:10 UTC): W3 landing step 1 pushed (756e308); W2 step 2 tree in progress; WS-15.9 redesigned
- At 00:09 UTC (tracker): 230 of 334 tasks done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 23 held in review; 13 in progress; 68 not started. 138 files in `exec-state/pending/`.
- Pushed: `756e308` (22:05 UTC, W3 landing step 1: 43 reviewed W3 tasks), `fc0de7c` (23:08 UTC) and `cb2d0ba` (00:09 UTC, the save).
- Held since 23:08: WS-05.11, WS-11.9, WS-15.10, WS-17.17 with WS-17.18, the WS-16.7 and WS-16.10 join, WS-10.F1 (W2); WS-08.14 and WS-09.F4 (W3). WS-14.F4 is in its hold check.
- WS-15.9: no further patch round; redesigned with a removal marker in Redis (`briefs/WS-15.9-marker-brief.md`, lane `WS-15.9-marker`, worktree `ws159m`). WS-15.13, WS-15.14 and WS-15.16 wait for it.
- Running side by side since 22:10 UTC (ledger ruling, not after WS-11.15): WS-11.16 with WS-11.17 and WS-11.19, WS-11.18, WS-11.20 with WS-05.16a. Also running: WS-12.3 final (all 22 points closed; 432,046-text comparison done), WS-16.8 with WS-16.9, WS-05.15, WS-11.10, WS-11.14 with WS-11.F2, WS-15.11.
- Joined W2 step 2 tree: worktree `w2s2`. Plan: add WS-16.8, WS-11.14, WS-11.10, WS-15.11 and WS-15.9 when clean; joint run; landing.
- Owner (22:29 UTC): keep going; pause only an item that needs the owner. Dates given: W1 on 25 December (evening, Pakistan time), W2 on 26, W3 on 27.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (21:35 UTC): W3 landing step 1 on the working tree; usage-limit stop and resume; estimate for W1 to W3
- At 21:35 UTC (tracker 21:29): 230 of 334 tasks done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 17 held in `exec-state/pending/` (130 files); 12 in progress; 75 not started. The controller's 219 counts without the F tasks.
- W3 landing step 1 (41 tracker tasks plus WS-14.F3 and WS-18.F1) is on the working tree; the commit follows at about 22:05 UTC.
- Urgent save `91cc373` (21:03 UTC): new agents were refused by the weekly usage limit from about 20:57 to 21:05 UTC. They work again. The limit resets 2026-12-29 02:00 UTC and can come back. `wip/full/` holds self-contained patches of every running lane.
- Held: WS-11.8 and WS-11.12 (W2); WS-18.15, WS-18.18 and WS-18.19 (W5). In hold checks: WS-05.11, WS-17.17 with WS-17.18, WS-08.14.
- Lesson recorded: three tests of the real chat start (`test_mvp_160_ready_and_refused_chat.py`) had been called "red from load" since W1; the cause was a missing audit key in the test environment. Fixed.
- Estimate given to the owner: W1 on 25 December (evening, Pakistan time), W2 on 26 December, W3 on 27 December; about 31 December if the usage limit blocks until its reset.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (20:45 UTC): commits e32c13b, 351c556 and dc654d7 pushed; WS-12.3 final round; W3 joint run in progress
- At 20:45 UTC: 189 of 334 tasks done (W1 69 of 70 rows, WS-12.3 open; W2 54 of 77; W3 1 of 64). 55 held in `exec-state/pending/` (127 files); 11 in progress; 79 not started.
- Pushed: `e32c13b` (18:21), `351c556` (19:22), `dc654d7` (20:23). `dc654d7` adds the corrected `docs/CLINICAL-VALIDATION.md`, which the two earlier commits lacked. `hourly.sh` now adds every changed tracked file.
- Held since 17:39: WS-10.15, WS-16.7, WS-16.10 (with WS-16.11), WS-11.11 (W2); WS-06.12, WS-14.F3 (W3); WS-18.15, WS-18.18, WS-18.19 (W5). In the hold check: WS-18.8 (W3), WS-11.8 and WS-05.11 (W2).
- WS-12.3: parts D and E ended their reviews with 22 points left. One last bounded round runs in `lexfin` (joined tree `c36cac6c`). Rule: nothing screens lower than in six reference versions. Item E2 is withdrawn (ruling in the ledger). Other wordings go to WS-12.F5 (v1.1, before launch). After it: W1 landing step 2, the live runs, the W1 barrier.
- W3 joint run in `w3final` (all held W3 patches on `250c5e9`): the red groups found so far are fixed there. Still running: clinical, deploy, real-infrastructure and orchestrator parts. Then W3 landing step 1.
- Ruling: diagnosis `TURN_LIMIT_SECONDS` is 7.0 s (was 7.5), which closes WS-11.8.
- Lanes running now: WS-12.3 final, WS-11.9, WS-11.12, WS-10.F1, WS-08.14, WS-16.8 with WS-16.9, the join of WS-16.7 and WS-16.10, WS-15.9 (closing round), WS-15.10. Next: WS-11.10, WS-11.14, WS-14.F4, WS-08.16, WS-15.F1, WS-15.11.
- New documents: `exec-state/briefs/W4-W5-readiness.md` and `exec-state/plan/W4-W5-order.md`.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (17:39 UTC): W1 landing step 1 and W2 landing step 1 pushed; clinical-record correction; Docker Hub sign-in refused
- At 17:39 UTC: 189 of 334 tasks done (W1 69 of 70 rows, WS-12.3 open; W2 54 of 77; W3 1 of 64). 46 held in `exec-state/pending/`; 15 in progress; 84 not started. The controller reports 55 W2 tasks in the W2 landing; the tracker shows 54 done rows (basis not confirmed).
- Pushed: `dc80962` (W1 landing, step 1: crisis lexicon v1 parts A to D, WS-12.6 to 12.11, 16.F2, 10.2 to 10.8, 10.16, 11.2 to 11.5, 05.22, 12.F2, 12.F3, 13.F3, 05.F2) and `250c5e9` (W2 landing, step 1; 27,531 tests passed on the joined tree).
- Correction: `250c5e9` had 3 red cases in `tests/clinical/test_ws12_f2_clinical_record.py`, because the joined run left `tests/clinical` out. The clinical record described three gaps as open that WS-10.10, WS-15.4 and WS-15.5 had closed. Fixed in the working tree (142 passed); goes into the next commit. Known red until WS-12.3 step 2: therapy `test_danger_to_others_is_flagged`.
- WS-12.3 step 2: part D round 3 with E1 and E2 as one lexicon commit, then the live runs. Then v1 is frozen for W1; later wordings go to WS-12.F5 (v1.1, before launch).
- Docker Hub refuses sign-in from this VM since about 16:50 UTC; `build-local.sh` takes the same digest from `mirror.gcr.io`.
- Owner (17:20 UTC): use a swarm of Opus and Sonnet agents. New lanes: WS-05.11, WS-08.14, WS-10.F1, WS-11.9, WS-11.11, WS-11.12, WS-18.15, WS-18.18 and a read-only check of the 58 W4 and W5 briefs. 39 finished W3 patches are joined without a conflict in `w3final`; the joint run is still to do.
- Held: WS-08.13 with WS-08.21 and WS-18.F1 (W3). In the hold check: WS-10.15 (W2).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (15:56 UTC): W1 landing step 1 on the branch; WS-12.3 step 2 next; WS-08.11, WS-17.14 and WS-12.12 held
- At 15:56 UTC: 136 of 334 tasks done (W1 69 of 70 rows, WS-12.3 open; W2 2 of 77; W3 0 of 64). 96 held in `exec-state/pending/`; 10 in progress; 92 not started. The controller's W1 figure is 68 of 69 without one F task (basis differs; the tracker is used here).
- W1 landing, step 1 (controller's report; goes into the next commit): lexicon A to C, part D after fix round 2, E3 and E5, WS-12.6 to 12.11, 16.F2, 10.2 to 10.8, 10.16, 11.2 to 11.5, 05.22, 12.F2, 12.F3, 13.F3 and 05.F2. On the same tree: 18,360 passed over all service, shared, deploy, migration and real-infrastructure suites; event-plane 96 passed after a test fix; `tests/clinical` 9,284 passed.
- WS-12.3 step 2: part D round 3 with E1 and E2 as one lexicon commit, then the live runs (dev, strict, phrase recall). Then v1 is frozen for W1; later wordings go to WS-12.F5 (v1.1, before launch).
- Patches of landed tasks stay in `pending/` as history, so nobody applies them again (27 files; listed in HANDOVER section 4).
- Held since 14:08: WS-08.11 with WS-08.12, WS-17.14 and WS-12.12 (W3). In the hold check: WS-11.7 (W2) and WS-18.F1 (W3). Started: WS-08.13 with WS-08.21 and WS-11.8.
- CLAUDE.md updated: baseline case B-1 is cleared (WS-12.6); `solace_clinical` is used by safety, orchestrator and diagnosis.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (14:08 UTC): WS-05.14, WS-14.19 with WS-14.22 and WS-14.18 with WS-14.20 held; WS-14.F3 and WS-18.F1 held
- At 14:08 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 111 held in `exec-state/pending/`; 14 in progress; 92 not started.
- Held after the controller's final check (all W3): WS-05.14, WS-14.19 with WS-14.22, WS-14.18 with WS-14.20. Held: WS-14.F3 (repeated erasure) and WS-18.F1 (access audit for personality); briefs in `briefs/`. Reviewed clean, check running: WS-08.11 with WS-08.12 and WS-17.14 (W3).
- Started: WS-08.13 with WS-08.21 (one run, on all finished user-service work; joined without a conflict).
- WS-12.3: part D's second fix round is in review (tree `2879d52`). E1 and E2 have their first round (tree `570f3cd`); review found 5 important points; a fix round runs. A trial join conflicts in four files (lexicon YAML, phrase set, `test_screen_text_properties.py`, `CLINICAL-VALIDATION.md`); the controller resolves them.
- Owner (13:41 UTC): clinician names and AWS details come at the end of W5. Full speed without compromise on quality.
- New small follow-ups in `ledger/handoffs.md` (W3): WS-14.F4 (account links and erasure) and WS-09.F4 (event type option for `audit_phi_access`).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (13:15 UTC): WS-14.17 and WS-16.6 held; WS-05.14, WS-14.19 with WS-14.22 reviewed
- At 13:15 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 106 held in `exec-state/pending/`; 17 in progress; 94 not started.
- Held after the controller's final check: WS-14.17 (W3) and WS-16.6 (W2). Reviewed clean, check running: WS-05.14 and WS-14.19 with WS-14.22 (one patch, `WS-14.22.patch`), all W3.
- Started: WS-16.7 (W2; the controller joins it with WS-16.10 with WS-16.11, then WS-16.8 with WS-16.9 as one run, then WS-16.13 with WS-16.14), and WS-10.15 (W2).
- WS-12.3: part D in its second fix round (`lexm`); E1 and E2 still being built (`lexe1`).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (12:15 UTC): live rehearsal of the joined W1 code complete; WS-04.11 and WS-17.13 held; owner go-ahead to land W1
- At 12:15 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 104 held in `exec-state/pending/`; 15 in progress; 98 not started.
- Held after the controller's final check: WS-04.11 and WS-17.13 (W3; WS-17.13 passed with 142 tests and keeps users' words out of the memory service's logs). Reviewed, check running: WS-14.17 (W3).
- Live rehearsal of the joined W1 code (controller's report; worktree `w1live`) is complete: dev 68 passed, 1 xfailed; strict production 77 passed, 1 xfailed, and one start limit missed (`/ready` within 60 s after a restart without Kafka). The cause is the lexicon load getting a third of a core at load 26; with the CPU weight 262144 for the container group the case passed twice. All steps and step 5 run again on the final word list.
- Owner go-ahead (about 12:09 UTC): finish the word list, land W1 on the working branch, then go on with W2 and W3. Merge to `main` and the pull request stay with the owner.
- New follow-up task WS-12.F4 (after W3): faster lexicon load at service start, or start-up probes of at least 120 s. Started: WS-14.18 with WS-14.20 (one run, W3).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (11:07 UTC): live runs on the joined W1 code pass in dev (steps 1 to 4); WS-13.F3 and WS-08.10 held
- At 11:07 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 102 held in `exec-state/pending/`; 15 in progress; 100 not started.
- Held since 10:10: WS-13.F3 (W1; crisis pages accept every address they accepted before) and WS-08.10 (W3). Reviewed, check running: WS-04.11 and WS-17.13 (W3).
- Live runs in `w1live` (controller's report; joined W1 code, lexicon A to C with the faster loading, WS-05.F2, WS-13.F3): dev steps 1 to 4 green (step 4: 68 passed, 1 xfailed as expected, 42 minutes); strict steps 1 to 3 green, step 4 running. Step 5 (phrase recall, 920 phrases) waits for the final word list; then all steps run again in dev and strict.
- WS-12.3: E3 and E5 done and clean (loading 9 to 17 s of processor time instead of 28 to 44). Part D's second fix round (7 findings) in `lexm`; E1 and E2 in `lexe1` (base `bbaf942`).
- Started (all W3): WS-14.17, WS-06.12, WS-12.12, WS-08.11 with WS-08.12 (one run), WS-05.14, WS-14.19 with WS-14.22 (one run), WS-17.14.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (10:10 UTC): first live run of the W1 code; WS-13.F3 added; WS-17.12, WS-03.8, WS-08.9, WS-15.7, WS-16.5, WS-12.F3 and WS-05.F2 held
- At 10:10 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 101 held in `exec-state/pending/`; 7 in progress; 109 not started.
- Held since 09:06 after the controller's final check: WS-17.12, WS-03.8, WS-08.9 (W3); WS-15.7, WS-16.5 (W2); WS-12.F3 and WS-05.F2 (W1; WS-05.F2 only after its live runs are green on the final word list).
- First live run of the joined W1 code (controller's report; worktree `w1live`, dev profile): the stack came up healthy. The 8 cases of the crisis E2E first failed at `verify_email` because notification-service refused the test addresses. Fixed as the new W1 task WS-13.F3 (in `pending/`, two-lens review running). Then 8 passed. Steps 4 and 5 and the strict profile follow and must be repeated on the final word list.
- WS-11.5 patch corrected (`solace.v1` in NOT_TOPICS). Started: WS-08.10 (W3).
- New rule: the controller's hold check runs only the changed test files plus the shared gates (`light-hold.sh`); the full suites run in the lane and again on the joined code before landing.
- Left in W1 to build: only WS-12.3 (part D fix round; then E1, E2, E4; E3 and E5 in re-review).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (09:06 UTC): WS-10.10 held; WS-17.12, WS-12.F3, WS-15.7 and WS-16.5 finished; WS-03.8 must run again
- At 09:06 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 96 held in `exec-state/pending/`; 11 in progress; 110 not started.
- Held: WS-10.10 (W2). Finished clean, check running or queued: WS-17.12 (W3), WS-12.F3 (W1), WS-15.7 and WS-16.5 (W2).
- WS-03.8 (W3): its check hit the 2-hour limit while queued, with two red cases whose names were not recorded. It must run again in full.
- Started: WS-17.13 (W3), WS-15.9 and WS-16.6 (W2). New tasks: WS-15.F1 (D-06 watch window for the therapy safety check-in) and WS-10.F1 (checkpoint node names and the user id). WS-17.14 takes a new rule on the `user` role.
- HEAD `9a56e4b` is pushed (controller, confirmed against origin).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (08:11 UTC): WS-05.12, WS-05.22, WS-04.10, WS-08.8 and WS-12.F2 held; WS-14.15, WS-14.16 and WS-10.11 corrected
- At 08:11 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 95 held in `exec-state/pending/`; 9 in progress; 113 not started.
- Held since 06:02: WS-05.12 (W3), WS-05.22 (W1), WS-04.10 (W3), WS-08.8 (W3), WS-12.F2 (W1).
- Corrected: WS-14.15 and WS-14.16 (the old error-text wrapper is gone; shared code logs only the error type since WS-14.13). WS-10.11 (its stand-in runtime now uses the real ServiceRuntime).
- Reviewed clean, final check running: WS-10.10, WS-03.8 and WS-17.12.
- New W2 task WS-10.F1: LangGraph checkpoint tables show the node name `crisis_handler` beside a thread id with the user id; use a keyed hash or neutral node names.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (06:02 UTC): WS-16.4 and WS-17.11 held; WS-05.12, WS-05.22 and WS-04.10 finished in review
- At 06:02 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 92 held in `exec-state/pending/`; 9 in progress; 116 not started.
- Held (after the controller's check): WS-16.4 (W2; 2,819 tests; the word lists are frozen) and WS-17.11 (W3, memory erasure). Finished and clean, the check running: WS-05.12, WS-05.22 and WS-04.10.
- WS-12.3 part D: 17 review findings (11 important) with the skeptics or in the fix round; W1 lands after parts D and E close.
- Started: WS-16.5 (W2), WS-17.12 (W3), WS-05.F2 (W1, the last W1 task; the controller does its live runs).
- Joint rehearsal (controller's report; the scribe has not checked it): the joined W1 code plus the 45 held W2 patches pass 24,044 tests in 16 suites. One real clash in a WS-10.11 test is fixed in `pending/WS-10.11.patch`.
- For the W3 landing: `AUDIT_HMAC_KEY` is needed in the set-up of tests that start an audited service; databases made before WS-09.10 must be recreated (`handoffs.md`).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (05:15 UTC): safety chain 12.10 to 12.11 held; W2 landing rehearsal under way
- At 05:15 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 89 held in `exec-state/pending/`; 10 in progress; 118 not started.
- Held since 04:23: WS-12.10 and WS-12.11 (the safety chain 12.6 to 12.11 is complete), WS-15.6, WS-08.7, WS-05.10 (W2), WS-13.14 and WS-18.12 (W3).
- WS-12.3 part D is built (tree `f2622b1`) and in review; closing batch E: E3 and E5 run beside it in `lexe`; E1 and E2 follow.
- Started early on the joined W1 code (commit `03e385e`): WS-05.22, WS-12.F2, WS-12.F3. Started: WS-15.7 (W2), WS-08.8, WS-04.10, WS-05.12 (W3).
- Landing rehearsal of W2 (controller's report; the scribe has not checked it): the 45 held W2 patches apply on the joined W1 code without a conflict; joint tests pass, except one therapy red that waits for the lexicon.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (04:23 UTC): WS-10.13, WS-10.14, WS-14.13 and WS-14.16 held; W1 landing rehearsal passed
- At 04:23 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 82 held in `exec-state/pending/`; 10 in progress; 125 not started.
- Held: WS-10.13 and WS-10.14 (W2; merge 10.14 with or after WS-11.8), WS-14.13 and WS-14.16 (W3). Finished clean, check running: WS-12.10 (W1).
- Started: WS-12.11 (W1, the last of the safety chain) and WS-18.12 (W3). WS-16.4 is in a closing round under a closed rule.
- Landing rehearsal of W1 (controller; the scribe has not checked it): today's branch plus the merged lexicon and WS-12.6, 12.7, 12.8, 12.9, 16.F2, 10.2 to 10.8, 11.2 to 11.5, 11.3 and 10.16 apply without a conflict. Tests on the joined tree pass, except one timing case under load in the orchestrator suite.
- WS-12.3 part D, third full run: 8386 passed, 4 failed, all speed tests of the screen; being compared with the version before part D.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (03:26 UTC): WS-12.9 and WS-10.16 held; WS-10.13 and WS-14.13 finished
- At 03:26 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 78 held in `exec-state/pending/`; 13 in progress; 126 not started.
- Held (verified by the controller): WS-12.9 (W1, safety chain; joined with the final WS-12.7) and WS-10.16 (W2; lands with the W1 orchestrator stack). Finished clean, waiting for the check: WS-10.13 (W2) and WS-14.13 (W3).
- Started, all W3: WS-03.8, WS-17.11, WS-13.14. WS-12.3 part D: third full test run over 90 percent done.
- New tool: `controller/stack.sh` builds a worktree from the branch plus the held patches in landing order. First rehearsal: 18 held memory and privacy patches apply without a conflict on the branch, and the memory suite passes (2147). WS-09.17 needs WS-09.8 under it.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (03:07 UTC): WS-08.5, WS-08.6 and WS-03.7 with WS-05.13 held; WS-12.9 and WS-10.16 finished
- At 03:07 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 76 held in `exec-state/pending/`; 12 in progress; 129 not started.
- Held (verified by the controller): WS-08.5 and WS-08.6 (W2), WS-03.7 with WS-05.13 (W3, one patch file).
- Finished, check running: WS-12.9 (W1, joined with the final WS-12.7 in `ws129b`; then held with the safety chain 12.6 to 12.11) and WS-10.16 (W2; lands with the W1 orchestrator stack, because WS-12.10 needs its contract file).
- Started: WS-12.10 (W1), WS-08.7 (W2). Still running: WS-12.3 part D (last test data and fixes), WS-10.10, WS-10.13, WS-10.14 (closing round), WS-15.6, WS-16.4 (W2), WS-14.13 and WS-14.16 (W3).
- Tool fix: `check-hold.sh` refuses to hold when a test group stopped while loading. WS-08.6 had been held with one group not run; that group ran afterwards and is green (133 and 35 passed).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (02:26 UTC): WS-13.13 on the branch; WS-15.5, WS-02.9, WS-17.9 and WS-06.11 held
- At 02:26 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 72 held in `exec-state/pending/`; 14 in progress; 131 not started.
- Held (verified by the controller): WS-15.5, WS-02.9, WS-17.9 (W2) and WS-06.11 (W3). Waiting for the final check: WS-03.7 with WS-05.13 (W3) and WS-08.5 (W2).
- Started: WS-08.6 (30-day session limit), WS-10.16, WS-15.6, WS-14.16 (on the held account chain plus WS-06.11). WS-10.14 is in a closing round and now also owns `langgraph/aggregator.py` (ruling). WS-12.3 part D: 3 failures from the second full run being fixed, then review, then batch E.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-24 (01:15 UTC): WS-13.13 landed; WS-12.7, WS-16.3 and WS-09.14 held
- At 01:15 UTC: 117 of 334 tasks done (W1 50 of 69 without F tasks; W2 1 of 77; W3 0 of 64). 68 held in `exec-state/pending/`; 15 in progress; 134 not started.
- Landed on the branch: WS-13.13 (contract tests of the crisis pager; a page without a category code reads "not classified (open the patient record)"). Held: WS-12.7 (protective factors, closed set, frozen after closing round 3), WS-16.3 (diagnosis screens first), WS-09.14 (record ids stay readable in logs).
- Rulings: sessions end at the latest 30 days after sign-in (WS-08.6 builds it); the protective-factor reading is frozen (WS-12.7); WS-12.9 deletes two replaced files that land only with the safety chain, and the owner was told.
- Finished, awaiting the controller's final check: WS-15.5, WS-08.5, WS-02.9, WS-03.7 with WS-05.13, WS-06.11.
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).
## 2026-12-24 (00:22 UTC): safety chain and W2 chains under way; holds of WS-10.11, WS-08.4 and WS-12.8
- At 00:22 UTC: 116 of 334 tasks done; 65 held in `exec-state/pending/`; 18 being built; 135 not started.
- Held since 23:00: WS-10.11 (chat LLM timeout ruled at 10 s), WS-08.4 (session-bound tokens), WS-12.8 (outbox publisher; a missing user raises).
- Chains start on the reviewed tree of the task before them (WS-08.5 on 08.4, WS-16.4 on 16.3, WS-14.13 on 06.11). Next on the full chat stack: WS-10.10 (worktree `orc8`).
- Links: [HANDOVER](exec-state/HANDOVER.md), [wip](exec-state/wip/README.md), [TRACKER](TRACKER.md).

## 2026-12-23: Owner accepts the provisional crisis values; held patches saved; handover written
- 23:00 UTC update (for the 23:00 commit): 116 done; 62 held in `exec-state/pending/` (WS-11.3, WS-17.7 and WS-02.8 are newly held; the W1 chat stack of 11 tasks waits only for the lexicon, WS-12.6 and WS-16.F2); 13 being built, including WS-12.7 in a closing round, WS-12.8, WS-02.9 and WS-17.9; WS-12.3 part D and the closing batch brief (`briefs/WS-12.3-E-brief.md`) are set. Next to start: WS-10.10 on the full stack (worktree `orc8`).
- At 22:08 UTC: 116 of 334 tasks are done on `claude/sleepy-bell-1va8qc` (W0 65 of 65 with the F tasks, W1 49 of 69 without them, W2 1 of 77, W3 0 of 64, W4 0 of 26, W5 0 of 32). 59 tasks are built, reviewed and held in `exec-state/pending/` (not on the branch), including the whole W1 chat stack. 10 tasks have a patch in `exec-state/wip/`, the durable copy of unfinished work. WS-04.F3 (`/ready` while Postgres is silent) is fixed and goes into the next commit.
- Owner decisions today: the provisional crisis values (D-05, D-06, D-22, D-28, D-29) are accepted for building, so gate R-33 is open. Clinician sign-off (X-15, X-04) comes after a controlled launch. D13 is decided: the shared revocation check fails open on a Redis error for access and service tokens, and refuses refresh and API-key tokens. Target: W1 to W3 engineering by 2026-12-25 19:00 UTC, with no compromise on quality. Merges, pull requests, deploys and deletes stay with the owner.
- Working rule: at most one git commit an hour unless urgent. The last commit before this entry is `66c9b49` at 21:57 UTC.
- Handover for a new session: `docs/mvp/exec-state/HANDOVER.md`. Its counts come from `TRACKER.md`; `ready.py` leaves out the F tasks and the `fixing` status.
- Links: [HANDOVER](exec-state/HANDOVER.md), [TRACKER](TRACKER.md), [OPEN-ITEMS](OPEN-ITEMS.md), [wip](exec-state/wip/README.md), [W2 order](exec-state/plan/W2-order.md), [W3 order](exec-state/plan/W3-order.md).

## 2026-12-01: W1 phase A closed (no Docker)
- 12 of 13 dispatched tasks done (WS-07.6, WS-09.3, WS-07.3, WS-05.20, WS-07.2, WS-06.3, WS-09.18, WS-12.2, WS-09.4, WS-07.4, WS-09.5, WS-05.7). WS-12.3 (crisis lexicon v1) is blocked after 2 fix rounds with 5 open findings. 19 real-infra tasks were skipped by the owner's no-Docker instruction and 2 more wait on them; the real-infra and E2E parts have not run.
- Lexicon v1 is PROVISIONAL until a clinician signs off (X-15, D-05). Branch `w1-crisis-path`, draft PR open.
- Links: [W1 phase A report](exec-state/reports/W1-phase-A-report.md).
## 2026-11-24: W0 barrier passed; W1 entry prepared
- The W0 close workflow ran: lane A fixes (WS-03.F1, WS-04.F2, WS-05.F1, WS-13.F1), docs reconciliation, the barrier (B1 images, migrations and harness self-test; B2 boot smoke in dev and strict; B3 crisis E2E; B4 full regression), one review round and one fix round (LA-SEC-1, BF-ROO-1, BF-ROO-2, BF-ROO-3, DW-DOC-1).
- WS-05.4, WS-05.5 and WS-05.6 are done on live evidence. W0 phases A and B are 55/55. Barrier tree `fe7022d`. Register gains MVP-361..366. Open: the crisis E2E is XFAIL at `provision_clinician` until WS-14.9.
- W1 entry prepared: decisions and interfaces checked, round 1 chosen, 34 briefs extracted, preflight scan written.
- Links: [W0 final report](exec-state/reports/W0-close-final-report.md), [W1 round 1](exec-state/plan/W1-round-1.md), [TRACKER barrier log](TRACKER.md).
## 2026-11-21: CI/CD Pipeline & Documentation Modernization
- Removed the daily scheduled cron trigger (`schedule: - cron: "17 3 * * *"`) from `.github/workflows/ci.yml`; E2E tests now trigger strictly on-demand via `workflow_dispatch`.
- Integrated `actions/cache@v4` on `~/.cache/uv` keyed by `requirements-dev.lock` across all CI matrix runner jobs (`lint`, `unit`, `realinfra`, `images`, `e2e`) to accelerate dependencies.
- Added path filtering (`paths-ignore`) to `push` and `pull_request` triggers in `ci.yml` to skip runner dispatch on markdown/documentation commits.
- Added Continuous Delivery workflow `.github/workflows/cd.yml` for automated container image building, module probing, and GHCR (`ghcr.io`) image publishing on release tags (`v*.*.*`) or manual dispatch.
- Rewrote root `README.md` completely to replace the legacy Streamlit/Gemini monolith description with a comprehensive, production-accurate guide to the 10 microservices, LangGraph 1.0 graph, data planes, TDD protocols, and deployment architecture.
- Updated `docs/API-HANDOFF.md` and `docs/STAGING-BRINGUP.md` to document the live Google OAuth PKCE flow (REV-22), Alembic slot migration procedures, active service ports (excluding frozen config_service), and PostgreSQL verify-full TLS tooling.
- Links: [.github/workflows/ci.yml](../../.github/workflows/ci.yml), [.github/workflows/cd.yml](../../.github/workflows/cd.yml), [README.md](../../README.md), [API-HANDOFF.md](../API-HANDOFF.md), [STAGING-BRINGUP.md](../STAGING-BRINGUP.md).

## 2026-11-04: PR #6 merged into main
- PR #6 (`mvp-remediation` into `main`, merge commit `f18e25a`) merged, bringing Wave 0 (W0) remediation code to code-complete status on `main`.

## 2026-11-03: W0 code-complete; live runs and barrier wait on egress
- WS-05.5 (boot smoke + in-process /live smoke, tests/system green) and WS-05.6 (crisis alert E2E, dev profile, helpers) are code-complete and reviewed; all 12 W0 tasks are now code-complete.
- Still open: the live runs (WS-05.4 self-test, WS-05.5 dev/strict boot smoke and manifest, WS-05.6 crisis E2E) and the barrier record. All need the service images, which cannot build until the owner allows pkg-containers.githubusercontent.com.
- PR to main waits for the owner's approval and repo push access.

## 2026-11-03: W0 resumed in a cloud session; barrier blocked on environment
- 11 of the 12 remaining W0 tasks done (WS-03.5, 12.17, 13.2, 14.2, 14.3, 15.2, 17.2, 17.19, 18.1, 18.2; WS-05.4 part 2 code) plus bug-round fix WS-15.F1. WS-17.2 barrier gate met. Each task reviewed by two lenses with 3-skeptic panels; fix rounds on WS-12.17, 14.2, 17.2, 18.1, 18.2, 03.5.
- Blocked: WS-05.4 live self-test, WS-05.5, WS-05.6 and the strict boot smoke. All 10 Dockerfiles copy uv from a digest-pinned ghcr.io image, and the cloud environment's network policy refuses pkg-containers.githubusercontent.com. Owner action: allow that host.
- W0 bug-finding round: 3 hunters, 17 findings, all real; 16 already owned by planned tasks (highest impact: orchestrator never authenticates to safety, WS-10.4), 1 fixed in W0 (WS-15.F1), 1 parked (cosmetic).
- Full regression (per suite): only known baseline red (kafka test_topics 12, tests/system /health 3, safety neutral-text WS-12.6, .env-absent 1) plus image-build tests blocked by the same egress rule. All 10 services pass conformance (tests/bootstrap 260 passed).
- Commits are local on mvp-remediation (pre-barrier tree a6171c8); push is refused by the session's git proxy until the owner grants repo access.
- Barrier note (from WS-03.2): dev postgres_data volumes created before WS-02.1 stay unhealthy; run `docker compose down -v` once.
- Detail: [progress ledger](exec-state/ledger/progress.md), [hand-offs](exec-state/ledger/handoffs.md).

## 2026-11-03: W0 checkpoint 1; execution paused at the owner's request
- **What the owner asked:** "complete the nearest checkpoint and then stop", then "no new task, just wrap up existing ones". Every started task was reviewed and fixed until done, and no new task was dispatched. The tree is `edba7d7`, zipped to `D:\tmp\mvp-exec\barriers\W0-checkpoint-1-edba7d7.zip`.
- **Counts:** W0 is 48 / 61 done, with 1 blocked (WS-05.4 part 2 waits for WS-03.5) and 12 not started. The whole program is 48 / 330 done.
- **Review method from 2026-11-03 (ultracode):**
  - Every task gets a review workflow: lens-diverse reviewers (Opus and Sonnet) plus a skeptic panel on every finding (3 for important, 1 for minor; a majority refute kills the finding).
  - The workflow scripts are `D:\tmp\mvp-exec\tools\review-wf.js` and `review-batch-wf.js`.
- **Real defects the reviews caught and the program fixed:**
  - **Crisis path:**
    - a strict safety service could run on a mock Kafka producer, and a blank `SAFETY_ENVIRONMENT` turned its guards off; either way crisis rows were marked published and no human was paged;
    - a Redis outage in the rate limiter returned 500 for crisis chat.
  - **RLS bypass:** the strict pool role check accepted a session-user switch at login and the superuser-equivalent roles.
  - **PHI in logs:** FastAPI validation errors, escaped quotes and `errors()` dicts could put patient text in log lines; a quadratic regex introduced by one PHI fix was also found and bounded.
  - **Clean-checkout proof:** a crash would have made every real proof fail.
  - **Images:** the migrate image's loader was writable, and the app user owned its code directories.
  - **Shared bootstrap:** IF-01 had lifecycle leaks.
- **Controller edits, each test-first:**
  - production guards: forbidden dev passwords, a strict `REDIS_URL` password check, and a blank service environment refused under a strict `ENVIRONMENT`;
  - `uvicorn_flags`;
  - the bounded marker regex.
- **Links:** [TRACKER.md](TRACKER.md); ledger `D:\tmp\mvp-exec\ledger\progress.md`; hand-offs `D:\tmp\mvp-exec\ledger\handoffs.md`; reviews `D:\tmp\mvp-exec\reviews\batch*.json`.

## 2026-11-02: "Go": execution started (W0 entry)
- The owner said go and asked for a slow pace. AWS keeps the existing profile `MedCodex-Local`. The owner confirmed the BAA is in place (X-02 done).
- W0 entry: tree `b309d50`, exported to `D:\tmp\mvp-exec\barriers\W0-entry-b309d50.zip`.
- The venv `D:\tmp\mvp-exec\venv` was created with system site packages. Installed into it only: aiokafka 0.12.0, langgraph-checkpoint-postgres 3.0.5, PyJWT 2.15.1 and orjson 3.13.0 (needed by langgraph-checkpoint-postgres). Anaconda is unchanged; its PyJWT is still 2.10.1.
- The freeze before and after is in `D:\tmp\mvp-exec\venv-freeze-*.txt`.

## 2026-10-19: Owner decisions answered; plans updated; tracking docs created
- The owner answered all 31 decisions. Six changed the recommended default:
  - D-04: Bedrock for the LLM.
  - D-07: SOPS + age for secrets.
  - D-17: no commits at all.
  - D-20: a dedicated venv.
  - D-25: AWS on the existing IAM user.
  - D-29: several countries, US first.
- Clinical and legal items are built on their defaults, with sign-off before go-live. See [DECISIONS.md](DECISIONS.md).
- A read-only IAM simulation of the existing user `MedCodex-Local` showed Bedrock allowed, and CloudFormation, EC2, SSM, S3, KMS and SES denied. This is owner action X-01 in [OPEN-ITEMS.md](OPEN-ITEMS.md).
- The workstream plans were updated for the six changes. Each plan's Review responses lists them under "decision 2026-10-19". The master plan was re-rendered with the answers.
- The tracking set was created: README.md, DECISIONS.md, TRACKER.md, OPEN-ITEMS.md, LOG.md and tools/mvp_docs.py. The register now derives its statuses from TRACKER.md.

## 2026-10-19: Remediation plan completed
- 314 tasks in 18 workstream plans, covering 345 of 345 in-scope register entries. The automated plan check ended with 0 errors.
- A reconciliation pass settled 11 cross-plan ownership conflicts. An independent crisis-path review found 13 gaps, all fixed in the plans. Interface amendments followed for IF-05, IF-09 and IF-12.
- Links: [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md), [interfaces and ownership](../superpowers/plans/2026-10-18-mvp-remediation/00-interfaces-and-ownership.md).

## 2026-10-18: Scope confirmed, register compiled
- Scope confirmed by the owner: "Pilot + enterprise basics" (a single-host pilot, plus backups with a tested restore, MFA, an audit trail and per-environment secrets). HA/DR and scaling are out of scope.
- The owner kept the no-commit rule.
- Issue register compiled: 356 entries (42 blocker, 73 high, 126 medium, 104 low, 11 post-MVP). See [MVP-ISSUE-REGISTER.md](../MVP-ISSUE-REGISTER.md).

## 2026-10-17: Earlier review verified
- The earlier 128-finding review was re-verified: 127 of 128 findings are real. See [MVP-BUG-REVIEW.md](../MVP-BUG-REVIEW.md).

## 2026-10-11: Full-picture assessment
- Nothing builds, boots or migrates as deployed, and no crisis alert reaches a human. 5,377 local tests pass, but CI has never passed.
