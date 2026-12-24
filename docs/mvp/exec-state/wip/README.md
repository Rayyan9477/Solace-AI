# Unfinished lanes, saved 2026-12-24 11:16 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 part D, fix round 2 | w41q9yxbi | wf_befaa9fb-242 | lexm | join with lexe1, renew the digest, land W1 | WS-12.3-D.patch (2550850 bytes) | 7a9fb1c | none |
| WS-12.3-E items E1 and E2 (E3 and E5 are in its base) | w543tf5zm | wf_27b75192-a45 | lexe1 | join with part D | WS-12.3-E.patch (116320 bytes) | 3c6899d | part D after round 1,  joined with E3 and E5 |
| WS-05.F2 | wld9x33su (finished, unit part being verified; live runs in worktree w1live) | wf_f4080582-e97 | ws05f2 | land last in W1, after the live runs | WS-05.F2.patch (0 bytes) | 0cc2ae8 | lexicon-merged, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-16.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-11.4, WS-11.5, WS-10.7, WS-11.2, WS-10.8, WS-11.3, WS-10.16, WS-12.10, WS-12.11, WS-05.22, WS-05.F2 |
| WS-11.7 | wrm125b87 | wf_efa4c3ec-7a6 | ws117 | hold, W2 | WS-11.7.patch (366161 bytes) |  | none |
| WS-04.11 | wsj2t6ud9 (finished, being verified for its hold) | wf_049d18bf-779 | ws0411 | hold, W3 | WS-04.11.patch (194916 bytes) | 8c7533e | WS-09.7, WS-09.8, WS-04.8, WS-03.7, WS-09.9, WS-09.10, WS-09.11, WS-09.12, WS-09.17, WS-06.11, WS-14.13, WS-03.20, WS-03.8, WS-04.10 |
| WS-17.13 | wn8lb1cjf (finished, closing fix by the controller, to be held) | wf_579109c0-088 | ws1713 | hold, W3; next WS-17.14 | WS-17.13.patch (56244 bytes) | a55c9a5 | none |
| WS-15.9 | w7stagnfi | wf_d815c098-a6d | ws159 | hold, W2; next WS-15.10, WS-15.F1 | WS-15.9.patch (102755 bytes) | ec8053c | none |
| WS-16.6 | wzs7ad02c | wf_2b5eaedd-d73 | ws166 | hold, W2; next WS-16.7 | WS-16.6.patch (70273 bytes) | 1ed6664 | none |
| WS-05.F2 live checklist: dev 1-4 green, strict 1-4 running | background shell | - | w1live | then all steps again on the final word list | WS-05.F2.patch (0 bytes) | 00f06be | none |
| WS-14.17 | wws1hq5z7 | wf_880087c4-b33 | ws1417 | hold, W3; next WS-14.18 | WS-14.17.patch (82920 bytes) | 9ce0277 | none |
| WS-06.12 | wwlmq2cgo | wf_4a28bf68-986 | ws0612 | hold, W3; next WS-05.14 | WS-06.12.patch (50475 bytes) | 9ce0277 | none |
| WS-12.12 | wyvrt90qi | wf_acedf298-0b1 | ws1212 | hold, W3 | WS-12.12.patch (100113 bytes) | 9ce0277 | WS-09.17 |
| WS-08.11 and WS-08.12 (one run) | wjll2e2yj | wf_f847b577-b11 | ws0811 | hold, W3; next WS-08.13 after WS-14.17 | WS-08.11.patch (116615 bytes) | 0bd7fea | none |
| WS-05.14 | widbgjm82 | wf_1d33fd85-bf1 | ws0514 | hold, W3 | WS-05.14.patch (46498 bytes) | 9ce0277 | WS-05.10, WS-09.17, WS-13.14, WS-18.12, WS-17.10, WS-07.8, WS-17.11 |
| WS-14.19 and WS-14.22 (one run) | wk50kce5d | wf_558316de-e89 | ws1419 | hold, W3 | WS-14.19.patch (22607 bytes) | 9ce0277 | none |
| WS-17.14 | wujoz3brt | wf_76af34c7-d66 | ws1714 | hold, W3 (last memory task but 17.17, 17.18) | WS-17.14.patch (31954 bytes) | 169a3e9 | WS-09.12 |
