# Unfinished lanes, saved 2026-12-26 05:50 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| W4 and W5 base (landed W1 to W3 + every held patch) | - | - | w4b | the base for new lanes; W4 lands from it | W4.patch (0 bytes) | 273ccad | none |
| WS-12.F4 (fast load of the word list, W4) | w03m8hbcj | wf_75d56fd3-b25 | ws12f4 | held; joined into w4b | WS-12.F4.patch (0 bytes) | b9f4198 | WS-12.F4 |
| WS-07.10 with WS-08.19 (RS256 only, W4) | wmxz3yg3f | wf_80e6cd3f-1b5 | ws0710 | held; joined into w4b; strict live run started | WS-07.10.patch (0 bytes) | 34c56e8 | WS-07.10 |
| WS-12.15 (durable risk history, W5) | wzcxx2lng | wf_0e0e31e3-d8c | ws1215 | held; joined into w4b | WS-12.15.patch (0 bytes) | 34c56e8 | WS-12.15 |
| WS-16.15 with WS-16.18 (phases and differential, W5) | wcprcn0wo | wf_79ad3876-777 | ws1615 | held; joined into w4b | WS-16.15.patch (0 bytes) | 34c56e8 | WS-16.15 |
| WS-03.14 (signing keys, W4) | wc5bjdvl0 | wf_a7b8e692-c5d | ws0314 | held; joined into w4b | WS-03.14.patch (5054 bytes) | b96f22e | WS-03.14 |
| WS-03.13 (container hardening, W4) | wg4phq17l | wf_8aa0feee-677 | ws0313 | held; joined into w4b | WS-03.13.patch (0 bytes) | 34c56e8 | WS-03.13 |
| WS-13.16 with WS-14.21 (second factor on staff routes, W4) | wgcu5vnkn | wf_3cb2adc4-1a6 | ws1316 | held; joined into w4b | WS-13.16.patch (0 bytes) | 34c56e8 | WS-13.16 |
| WS-13.F5 (audit rows in notification, user, safety; W3 rest) | w2cnme0lo | wf_55434e18-f17 | ws13f5 | held; joined into w4b; lands with WS-11.F4 | WS-13.F5.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, WS-13.F5 |
| WS-11.F4 (chat audit rows, W3) | wx96rl2xm | wf_94cbfdc4-1ed | ws11f4 | done; in w3aud, w3e2e and w4b | WS-11.F4.patch (0 bytes) | 777ebfc | none |
| W3 audit landing | pushed f34d8ec | wf_a1abbe5a-560 (second sweep, done) | w3e2e | W3 complete; minor gaps in WS-13.F6 | W3.patch (0 bytes) | 928c8fc | none |
| WS-04.12 (operator alerts, W4) | wdiqm2s28 | wf_fa5d3bcf-f57 | ws0412 | held; joined into w4b | WS-04.12.patch (0 bytes) | 34c56e8 | WS-04.12 |
| WS-03.10 (key escrow, W4) | wypdt36lr | wf_1683dda8-c1d | ws0310 | held; joined into w4b; strict drill open | WS-03.10.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot, WS-03.10 |
| WS-07.9 (permission checks on service routes, W4) | wjic98ily | wf_dda0f8b3-34a | ws0709 | held; joined into w4b | WS-07.9.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot, WS-04.12, WS-07.9 |
| WS-04.13 (restart of hung services, W4) | wpyt60l85 | wf_7c653b87-cc0 | ws0413 | held; joined into w4b; live runs in dev and strict open | WS-04.13.patch (0 bytes) | e66663e | WS-04.13 |
| WS-15.19+15.21 (therapy records, W5) | wim75kii0 | wf_19104bc1-bad | ws1519 | held; joined into w4b | WS-15.19+15.21.patch (0 bytes) | e66663e | WS-15.19 |
| WS-18.16 (bounded profile cache, W5) | wiuaq8mw7 | wf_65415443-874 | ws1816 | held; joined into w4b | WS-18.16.patch (0 bytes) | e66663e | WS-18.16 |
| WS-05.17 (backup restore drill, W4) | wl3pcgz6p | wf_933b277d-9d3 | ws0517 | held; joined into w4b; repeat the drill with 03.10 | WS-05.17.patch (0 bytes) | f79f88a | WS-05.17 |
| WS-03.12 (limits at the edge, W4) | wkh33hmfw | wf_2aa6a108-c4f | ws0312 | held; joined into w4b; live: chat turn, batch of 10, WebSocket over 40 s | WS-03.12.patch (0 bytes) | f79f88a | WS-03.12 |
| WS-13.F6 (last small audit gaps) | wgl6icvtl | wf_476c1473-0ed | ws13f6 | clean; in w3bug; then branch and w4b | WS-13.F6.patch (205877 bytes) | a5bf19d | none |
| WS-03.11 (AWS host template, W4) | wjo2560nm | wf_bd1eb03b-1ee | ws0311 | held; joined into w4b | WS-03.11.patch (0 bytes) | 20c2a42 | WS-03.11 |
| WS-03.17 (pinned images, W4) | whdh26fqe | wf_600a9dca-f1b | ws0317 | held; joined into w4b (5230d4c) with the images of WS-04.13 pinned | WS-03.17.patch (1597 bytes) | 4ab0894 | WS-03.17 |
| WS-13.17 (crisis SMS, off by default, W5) | w72iitbgl | wf_7fe7f3dc-d90 | ws1317 | held; joined into w4b | WS-13.17.patch (0 bytes) | e7cb744 | WS-13.17 |
| WS-16.20 (robust reading of LLM symptoms, W5) | wbv47l75u | wf_21b4b8e0-207 | ws1620 | held; joined into w4b | WS-16.20.patch (0 bytes) | e7cb744 | WS-16.20 |
