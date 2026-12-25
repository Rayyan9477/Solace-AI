# Unfinished lanes, saved 2026-12-25 19:32 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| W4 and W5 base (landed W1 to W3 + every held patch) | - | - | w4b | the base for new lanes; W4 lands from it | W4.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot, WS-04.12, WS-16.15, WS-13.F5, WS-07.10, WS-03.13, W4 join,  the shared secret revokes no token, W4 join,  the live secrets test names the readers that the stack does not start, W4 join,  the seed text of the live runs gives a personality profile, W4 join,  the rows of an unconfirmed password change,  reset and account setup, WS-07.9, W4 join,  four service permissions that nobody uses are gone, W4 join,  the tests of the four grants |
| WS-12.F4 (fast load of the word list, W4) | w03m8hbcj | wf_75d56fd3-b25 | ws12f4 | hold, W4 | WS-12.F4.patch (98057 bytes) | b9f4198 | none |
| WS-07.10 with WS-08.19 (RS256 only, W4) | wmxz3yg3f | wf_80e6cd3f-1b5 | ws0710 | held; joined into w4b; strict live run started | WS-07.10.patch (0 bytes) | 34c56e8 | WS-07.10 |
| WS-12.15 (durable risk history, W5) | wzcxx2lng | wf_0e0e31e3-d8c | ws1215 | reviewed clean; hold check next, W5 | WS-12.15.patch (145381 bytes) | 34c56e8 | none |
| WS-16.15 with WS-16.18 (phases and differential, W5) | wcprcn0wo | wf_79ad3876-777 | ws1615 | held; joined into w4b | WS-16.15.patch (0 bytes) | 34c56e8 | WS-16.15 |
| WS-03.14 (signing keys, W4) | wc5bjdvl0 | wf_a7b8e692-c5d | ws0314 | held; joined into w4b | WS-03.14.patch (5054 bytes) | b96f22e | WS-03.14 |
| WS-03.13 (container hardening, W4) | wg4phq17l | wf_8aa0feee-677 | ws0313 | held; joined into w4b | WS-03.13.patch (0 bytes) | 34c56e8 | WS-03.13 |
| WS-13.16 with WS-14.21 (second factor on staff routes, W4) | wgcu5vnkn | wf_3cb2adc4-1a6 | ws1316 | held; joined into w4b | WS-13.16.patch (0 bytes) | 34c56e8 | WS-13.16 |
| WS-13.F5 (audit rows in notification, user, safety; W3 rest) | w2cnme0lo | wf_55434e18-f17 | ws13f5 | held; joined into w4b; lands with WS-11.F4 | WS-13.F5.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, WS-13.F5 |
| WS-11.F4 (audit rows in chat; W3 rest) | wx96rl2xm | wf_94cbfdc4-1ed | ws11f4 | held; one more round (row for every shown crisis object), then into w3aud | WS-11.F4.patch (78204 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot, WS-11.F4 |
| W3 audit landing tree | bp8c1i2mo (strict live run) | - | w3aud | live run; then the last round of WS-11.F4, its chat part again, then land | W3.patch (0 bytes) | 75fed36 | none |
| WS-04.12 (operator alerts, W4) | wdiqm2s28 | wf_fa5d3bcf-f57 | ws0412 | held; joined into w4b | WS-04.12.patch (0 bytes) | 34c56e8 | WS-04.12 |
| WS-03.10 (key escrow, W4) | wypdt36lr | wf_1683dda8-c1d | ws0310 | hold, W4; then the strict drill | WS-03.10.patch (167116 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot |
| WS-07.9 (permission checks on service routes, W4) | wjic98ily | wf_dda0f8b3-34a | ws0709 | held; joined into w4b | WS-07.9.patch (0 bytes) | 34c56e8 | WS-13.16, W4 join,  the codec list names the MFA and password-reset stores, W4 join,  the pace test does not mistake a pause of the machine for a fast slot, WS-04.12, WS-07.9 |
