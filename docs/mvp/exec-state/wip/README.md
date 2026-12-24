# Unfinished lanes, saved 2026-12-24 21:02 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 final lane (D and E joined, 22 points) | wc5leu8bd | wf_153f162a-e5e | lexfin | land W1 step 2, then the live runs on w1final | WS-12.3-D.patch (109160 bytes) | b0f56ab | none |
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| WS-15.9 closing round (built by w7stagnfi) | wp786rkws | wf_6b273a75-75f | ws159 | hold, W2; next WS-15.F1 | WS-15.9.patch (187081 bytes) | ec8053c | none |
| WS-11.8 | wa9k7rfbo (finished, being verified for its hold) | - | ws118 | hold, W2 | WS-11.8.patch (0 bytes) | 35bff74 | WS-11.8 |
| WS-08.14 | w35ztul5j | wf_dae8a1bf-f0f | ws0814 | hold, W3; next WS-08.16 | WS-08.14.patch (145870 bytes) | fb7fc54 | none |
| WS-05.11 | wuizbtc03 (finished, being verified for its hold) | - | ws0511 | hold, W2 | WS-05.11.patch (73336 bytes) | 250c5e9 | none |
| WS-10.F1 | w8p6pw254 | wf_08f98fa9-b6c | ws10f1 | hold, W2; then W2 landing step 2 | WS-10.F1.patch (130466 bytes) | 7857efd | none |
| WS-11.9 | wsvqk19yq | wf_95a959f9-4e2 | ws119 | join with ws118, ws1111 and ws1112, hold W2; next WS-11.10 (needs 16.7) | WS-11.9.patch (87343 bytes) | 545fabc | none |
| WS-11.12 | w6wdmv5k5 (finished, being verified for its hold) | - | ws1112 | hold, W2; then 11.16 with 11.17 | WS-11.12.patch (52706 bytes) | 545fabc | none |
| W3 join (39 patches), full joint run still to do | - | - | w3final | w2final.sh w3final when the load allows, then land W3 step 1 | W3.patch (0 bytes) | 3e72a54 | 1111c, 188 |
| WS-16.8 and WS-16.9 (one run) | waf0twmk4 | wf_02ce1aad-c81 | ws168 | hold, W2; join with ws1610; next WS-16.13 with 16.14 | WS-16.8.patch (176284 bytes) | 6e93dec | none |
| WS-15.10 | wewj3ohl3 | wf_482a1cea-8a9 | ws1510 | join with the closing round of 15.9, hold W2; next WS-15.11 | WS-15.10.patch (72277 bytes) | d99f813 | none |
| Join of WS-16.7 and WS-16.10 (three points) | wrfiaxzev | wf_91a408e6-a74 | w2join | hold as WS-16.7-16.10-join, W2; then merge 16.8 with 16.9 | Join.patch (30801 bytes) | d680d80 | none |
| WS-05.15 | wtnd3upnp | wf_c3ecb031-33a | ws0515 | hold, W3; next WS-05.16 | WS-05.15.patch (58670 bytes) | 3e72a54 | 0511, 18.8 with the contract files of 11.11,  and the current ledgers |
| WS-11.14 with WS-11.F2 (crisis budget from arrival) | w2aakivhc | wf_06d33ea5-2ea | ws1114 | join after 11.12, hold W2 | WS-11.14.patch (27082 bytes) | 4d472b2 | none |
| WS-17.17 and WS-17.18 (one run) | wm07nev7a | wf_22be5525-dbf | ws1717 | hold, W2 | WS-17.17.patch (8494 bytes) | 4d472b2 | none |
