# Unfinished lanes, saved 2026-12-24 20:23 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 part D, fix round 2 | w41q9yxbi | wf_befaa9fb-242 | lexm | join with lexe1, renew the digest, land W1 | WS-12.3-D.patch (2666314 bytes) | 7a9fb1c | none |
| WS-12.3-E items E1 and E2 (E3 and E5 are in its base) | w543tf5zm | wf_27b75192-a45 | lexe1 | join with part D | WS-12.3-E.patch (199182 bytes) | 3c6899d | part D after round 1,  joined with E3 and E5 |
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| WS-15.9 closing round (built by w7stagnfi) | wp786rkws | wf_6b273a75-75f | ws159 | hold, W2; next WS-15.F1 | WS-15.9.patch (176115 bytes) | ec8053c | none |
| WS-11.8 | wa9k7rfbo | wf_234dbd82-ec9 | ws118 | hold, W2; next WS-11.9 | WS-11.8.patch (176802 bytes) | 35bff74 | none |
| WS-08.14 | w35ztul5j | wf_dae8a1bf-f0f | ws0814 | hold, W3; next WS-08.16 | WS-08.14.patch (145544 bytes) | fb7fc54 | none |
| WS-05.11 | wuizbtc03 | wf_c8f16dac-051 | ws0511 | hold, W2; may hold stack.lock | WS-05.11.patch (73336 bytes) | 250c5e9 | none |
| WS-10.F1 | w8p6pw254 | wf_08f98fa9-b6c | ws10f1 | hold, W2; then W2 landing step 2 | WS-10.F1.patch (130466 bytes) | 7857efd | none |
| WS-11.9 | wsvqk19yq | wf_95a959f9-4e2 | ws119 | join with ws118, ws1111 and ws1112, hold W2; next WS-11.10 (needs 16.7) | WS-11.9.patch (75220 bytes) | 545fabc | none |
| WS-11.12 | w6wdmv5k5 | wf_848c6f96-c0b | ws1112 | join, hold W2; next WS-11.14, then 11.16 with 11.17 | WS-11.12.patch (49589 bytes) | 545fabc | none |
| WS-18.15 (W5) | wj4q33f7o (finished, being verified for its hold) | wf_5fe3c3b5-6fe | ws1815 | hold until W3 closes; next WS-18.16 | WS-18.15.patch (62185 bytes) | 86d3ed2 | none |
| W3 join (39 patches), full joint run still to do | - | - | w3final | w2final.sh w3final when the load allows, then land W3 step 1 | W3.patch (0 bytes) | 9c3a790 | none |
| WS-16.8 and WS-16.9 (one run) | waf0twmk4 | wf_02ce1aad-c81 | ws168 | hold, W2; join with ws1610; next WS-16.13 with 16.14 | WS-16.8.patch (164639 bytes) | 6e93dec | none |
| WS-18.8 | wljgvlk1j (finished, being verified for its hold) | wf_eac8acbd-d01 | ws188 | hold, W2 (built on the W3 join: lands with W3) | WS-18.8.patch (42309 bytes) | b8a61b9 | none |
| WS-18.19 (W5) | w7pj0xgn6 (finished, being verified for its hold) | wf_5f6dd59b-6be | ws1819 | hold until W3 closes | WS-18.19.patch (51370 bytes) | 32049b8 | none |
| WS-15.10 | wewj3ohl3 | wf_482a1cea-8a9 | ws1510 | join with the closing round of 15.9, hold W2; next WS-15.11 | WS-15.10.patch (65429 bytes) | d99f813 | none |
| Join of WS-16.7 and WS-16.10 (three points) | wrfiaxzev | wf_91a408e6-a74 | w2join | hold as WS-16.7-16.10-join, W2; then merge 16.8 with 16.9 | Join.patch (25113 bytes) | d680d80 | none |
