# Unfinished lanes, saved 2026-12-24 23:08 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 final lane (D and E joined, 22 points) | w06la9785 | wf_dd8e2e45-283 | lexfin | land W1 step 2, then the live runs on w1final | WS-12.3-D.patch (258482 bytes) | b0f56ab | none |
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| WS-15.9 closing round (built by w7stagnfi) | wp786rkws | wf_6b273a75-75f | ws159 | hold, W2; next WS-15.F1 | WS-15.9.patch (197720 bytes) | ec8053c | none |
| WS-16.8 and WS-16.9 (one run) | waf0twmk4 | wf_02ce1aad-c81 | ws168 | hold, W2; join with ws1610; next WS-16.13 with 16.14 | WS-16.8.patch (217280 bytes) | 6e93dec | none |
| WS-05.15 | w1qanj3hd | wf_df1af9d8-a1c | ws0515 | hold, W3; next WS-05.16 | WS-05.15.patch (131580 bytes) | 3e72a54 | 0511, 18.8 with the contract files of 11.11,  and the current ledgers |
| WS-11.14 with WS-11.F2 (crisis budget from arrival) | w0kxzx7lr | wf_04867585-38a | ws1114 | join after 11.12, hold W2 | WS-11.14.patch (77643 bytes) | 4d472b2 | none |
| WS-14.F4 | wwf5z1cui | wf_78cefc54-100 | ws14f4 | hold, W3 step 2 (after 08.14) | WS-14.F4.patch (98054 bytes) | 6b732bd | none |
| WS-09.F4 | wdom51ixx | wf_69fd150f-382 | ws09f4 | hold, W3 step 2 | WS-09.F4.patch (40378 bytes) | 4e9b3ac | none |
| W2 step 2 join | - | - | w2s2 | more patches (10.F1, 15.9, 15.10, 16.8, 11.10, 11.14), then a joint run and the landing | W2.patch (0 bytes) | 7b657ef | none |
| WS-11.10 | wwwybscpv | wf_6478b165-aee | ws1110 | hold, W2; next 16.12, 11.13, 11.15 | WS-11.10.patch (106431 bytes) | 86ca355 | WS-17.17 with 17.18 |
| WS-15.11 | wl5y5b5es | wf_3d84adee-4be | ws1511 | hold, W2 | WS-15.11.patch (32595 bytes) | cc25710 | none |
| WS-11.16 with WS-11.17 and WS-11.19 (one run) | wb3478nh9 | wf_dd831602-ba9 | ws1116 | join, hold W3; wire close_user into 11.18 | WS-11.16.patch (129094 bytes) | 7b657ef | none |
| WS-11.18 | w8kn1ea06 | wf_6ac6f4ee-cb0 | ws1118 | join, hold W3 | WS-11.18.patch (40284 bytes) | 7b657ef | none |
| WS-11.20 with 05.16a | wbto8bg8l | wf_a6d530bc-cbe | ws1120 | join, hold W3; then WS-11.21 | WS-11.20.patch (41957 bytes) | 7b657ef | none |
