# Unfinished lanes, saved 2026-12-25 20:33 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| W4 and W5 base (landed W1 to W3 + every held patch) | - | - | w4b | the base for new lanes; W4 lands from it | W4.patch (0 bytes) | f79f88a | none |
| WS-12.F4 (fast load of the word list, W4) | w03m8hbcj | wf_75d56fd3-b25 | ws12f4 | held; joined into w4b | WS-12.F4.patch (0 bytes) | b9f4198 | WS-12.F4 |
| WS-07.10 with WS-08.19 (RS256 only, W4) | wmxz3yg3f | wf_80e6cd3f-1b5 | ws0710 | held; joined into w4b; strict live run started | WS-07.10.patch (0 bytes) | 34c56e8 | WS-07.10 |
| WS-12.15 (durable risk history, W5) | wzcxx2lng | wf_0e0e31e3-d8c | ws1215 | held; joined into w4b | WS-12.15.patch (0 bytes) | 34c56e8 | WS-12.15 |
| WS-16.15 with WS-16.18 (phases and differential, W5) | wcprcn0wo | wf_79ad3876-777 | ws1615 | held; joined into w4b | WS-16.15.patch (0 bytes) | 34c56e8 | WS-16.15 |
| WS-03.14 (signing keys, W4) | wc5bjdvl0 | wf_a7b8e692-c5d | ws0314 | held; joined into w4b | WS-03.14.patch (5054 bytes) | b96f22e | WS-03.14 |
| WS-03.13 (container hardening, W4) | wg4phq17l | wf_8aa0feee-677 | ws0313 | held; joined into w4b | WS-03.13.patch (0 bytes) | 34c56e8 | WS-03.13 |
| WS-13.16 with WS-14.21 (second factor on staff routes, W4) | wgcu5vnkn | wf_3cb2adc4-1a6 | ws1316 | held; joined into w4b | WS-13.16.patch (0 bytes) | 34c56e8 | WS-13.16 |
| WS-13.F5 (audit rows in notification, user, safety; W3 rest) | w2cnme0lo | wf_55434e18-f17 | ws13f5 | held; joined into w4b; lands with WS-11.F4 | WS-13.F5.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, WS-13.F5 |
| WS-11.F4 (audit rows in chat; W3 rest) | wx96rl2xm | wf_94cbfdc4-1ed | ws11f4 | held; one more round (row for every shown crisis object), then into w3aud | WS-11.F4.patch (86262 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot, WS-11.F4 |
| W3 audit landing tree | b5flivchc (strict live run, queued) | - | w3aud | live run, then the audit journey live (worktree w3e2e), then land both on the branch | W3.patch (0 bytes) | 7177ee6 | none |
| WS-04.12 (operator alerts, W4) | wdiqm2s28 | wf_fa5d3bcf-f57 | ws0412 | held; joined into w4b | WS-04.12.patch (0 bytes) | 34c56e8 | WS-04.12 |
| WS-03.10 (key escrow, W4) | wypdt36lr | wf_1683dda8-c1d | ws0310 | hold, W4; then the strict drill | WS-03.10.patch (170792 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot |
| WS-07.9 (permission checks on service routes, W4) | wjic98ily | wf_dda0f8b3-34a | ws0709 | held; joined into w4b | WS-07.9.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot, WS-04.12, WS-07.9 |
| WS-04.13 (restart of a hung service behind a restricted socket, W4) | wpyt60l85 | wf_7c653b87-cc0 | ws0413 | hold, W4; then the fault suite live | WS-04.13.patch (56713 bytes) | e66663e | none |
| WS-15.19 with WS-15.21 (therapy session records, W5) | wim75kii0 | wf_19104bc1-bad | ws1519 | hold, W5 | WS-15.19.patch (39098 bytes) | e66663e | none |
| WS-18.16 (bounded profile cache, W5) | wiuaq8mw7 | wf_65415443-874 | ws1816 | held; joined into w4b | WS-18.16.patch (0 bytes) | e66663e | WS-18.16 |
| WS-05.17 (backup restore drill, W4) | wl3pcgz6p | wf_933b277d-9d3 | ws0517 | hold, W4 | WS-05.17.patch (71374 bytes) | f79f88a | none |
| WS-03.12 (limits at the edge, W4) | wkh33hmfw | wf_2aa6a108-c4f | ws0312 | hold, W4; then a live WebSocket held over 40 s | WS-03.12.patch (16442 bytes) | f79f88a | none |
