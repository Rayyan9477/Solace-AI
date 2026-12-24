# Unfinished lanes, saved 2026-12-24 18:21 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 part D, fix round 2 | w41q9yxbi | wf_befaa9fb-242 | lexm | join with lexe1, renew the digest, land W1 | WS-12.3-D.patch (2656074 bytes) | 7a9fb1c | none |
| WS-12.3-E items E1 and E2 (E3 and E5 are in its base) | w543tf5zm | wf_27b75192-a45 | lexe1 | join with part D | WS-12.3-E.patch (197436 bytes) | 3c6899d | part D after round 1,  joined with E3 and E5 |
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| WS-15.9 | w7stagnfi | wf_d815c098-a6d | ws159 | hold, W2; next WS-15.10, WS-15.F1 | WS-15.9.patch (151541 bytes) | ec8053c | none |
| WS-06.12 | wwlmq2cgo | wf_4a28bf68-986 | ws0612 | hold, W3; next WS-05.14 | WS-06.12.patch (77896 bytes) | 9ce0277 | none |
| WS-16.7 | wer4ip90o | wf_a265fe65-4d7 | ws167 | hold, W2; join with ws1610, then WS-16.8 with 16.9 | WS-16.7.patch (140975 bytes) | 979db6c | faster lexicon |
| WS-16.10 and WS-16.11 (one run) | w5by8pu31 | wf_28958674-48a | ws1610 | hold, W2; join with ws167 | WS-16.10.patch (99519 bytes) | 979db6c | faster lexicon |
| WS-14.F3 | wifihqvoo | wf_2a75f8da-fbc | ws14f3 | hold, W3 | WS-14.F3.patch (75568 bytes) | 3dd08a8 | faster lexicon |
| WS-11.8 | wa9k7rfbo | wf_234dbd82-ec9 | ws118 | hold, W2; next WS-11.9 | WS-11.8.patch (170691 bytes) | 35bff74 | none |
| WS-08.14 | w35ztul5j | wf_dae8a1bf-f0f | ws0814 | hold, W3; next WS-08.16 | WS-08.14.patch (92073 bytes) | fb7fc54 | none |
| WS-05.11 | wuizbtc03 | wf_c8f16dac-051 | ws0511 | hold, W2; may hold stack.lock | WS-05.11.patch (58208 bytes) | 250c5e9 | none |
| WS-10.F1 | w8p6pw254 | wf_08f98fa9-b6c | ws10f1 | hold, W2; then W2 landing step 2 | WS-10.F1.patch (112321 bytes) | 7857efd | none |
| WS-11.9 | wsvqk19yq | wf_95a959f9-4e2 | ws119 | join with ws118, ws1111 and ws1112, hold W2; next WS-11.10 (needs 16.7) | WS-11.9.patch (67682 bytes) | 545fabc | none |
| WS-11.11 | wh1uw4xn6 | wf_ab47e1f2-fee | ws1111 | join, hold W2; next WS-18.8 | WS-11.11.patch (31712 bytes) | 545fabc | none |
| WS-11.12 | w6wdmv5k5 | wf_848c6f96-c0b | ws1112 | join, hold W2; next WS-11.14, then 11.16 with 11.17 | WS-11.12.patch (38871 bytes) | 545fabc | none |
| WS-18.15 (W5) | wj4q33f7o | wf_5fe3c3b5-6fe | ws1815 | hold until W3 closes; next WS-18.16 | WS-18.15.patch (26641 bytes) | 86d3ed2 | none |
| WS-18.18 (W5) | wjjnpops7 | wf_975ff536-442 | ws1818 | hold until W3 closes; next WS-18.19 | WS-18.18.patch (34243 bytes) | 86d3ed2 | none |
| W3 join (39 patches), full joint run still to do | - | - | w3final | w2final.sh w3final when the load allows, then land W3 step 1 | W3.patch (0 bytes) | 86d3ed2 | none |
