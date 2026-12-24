# Unfinished lanes, saved 2026-12-24 14:23 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 part D, fix round 2 | w41q9yxbi | wf_befaa9fb-242 | lexm | join with lexe1, renew the digest, land W1 | WS-12.3-D.patch (2591893 bytes) | 7a9fb1c | none |
| WS-12.3-E items E1 and E2 (E3 and E5 are in its base) | w543tf5zm | wf_27b75192-a45 | lexe1 | join with part D | WS-12.3-E.patch (168866 bytes) | 3c6899d | part D after round 1,  joined with E3 and E5 |
| WS-05.F2 | wld9x33su (finished, unit part being verified; live runs in worktree w1live) | wf_f4080582-e97 | ws05f2 | land last in W1, after the live runs | WS-05.F2.patch (0 bytes) | 0cc2ae8 | lexicon-merged, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-16.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-11.4, WS-11.5, WS-10.7, WS-11.2, WS-10.8, WS-11.3, WS-10.16, WS-12.10, WS-12.11, WS-05.22, WS-05.F2 |
| WS-11.7 | wrm125b87 | wf_efa4c3ec-7a6 | ws117 | hold, W2 | WS-11.7.patch (371083 bytes) |  | none |
| WS-15.9 | w7stagnfi | wf_d815c098-a6d | ws159 | hold, W2; next WS-15.10, WS-15.F1 | WS-15.9.patch (125405 bytes) | ec8053c | none |
| WS-05.F2 live checklist: rehearsal complete in dev and strict | - | - | w1live | all steps again on the final word list, with few lanes running, container weight 262144 | WS-05.F2.patch (0 bytes) | 00f06be | none |
| WS-06.12 | wwlmq2cgo | wf_4a28bf68-986 | ws0612 | hold, W3; next WS-05.14 | WS-06.12.patch (70933 bytes) | 9ce0277 | none |
| WS-12.12 | wyvrt90qi | wf_acedf298-0b1 | ws1212 | hold, W3 | WS-12.12.patch (118221 bytes) | 9ce0277 | WS-09.17 |
| WS-17.14 | wujoz3brt (finished, being verified for its hold) | wf_76af34c7-d66 | ws1714 | hold, W3 (last memory task but 17.17, 17.18) | WS-17.14.patch (52824 bytes) | 169a3e9 | WS-09.12 |
| WS-16.7 | wer4ip90o | wf_a265fe65-4d7 | ws167 | hold, W2; join with ws1610, then WS-16.8 with 16.9 | WS-16.7.patch (109152 bytes) | 979db6c | faster lexicon |
| WS-16.10 and WS-16.11 (one run) | w5by8pu31 | wf_28958674-48a | ws1610 | hold, W2; join with ws167 | WS-16.10.patch (72237 bytes) | 979db6c | faster lexicon |
| WS-10.15 | w3e0x5ynh | wf_1f2cd555-bff | ws1015 | hold, W2; next WS-10.F1 | WS-10.15.patch (90971 bytes) |  | none |
| WS-14.F3 | wifihqvoo | wf_2a75f8da-fbc | ws14f3 | hold, W3 | WS-14.F3.patch (50511 bytes) | 3dd08a8 | faster lexicon |
| WS-18.F1 | wy23zwdvu | wf_9430d613-89a | ws18f1 | hold, W3 | WS-18.F1.patch (43468 bytes) | e5b4e2d | WS-09.12, WS-07.8, faster lexicon, WS-03.7 and WS-04.10, WS-09.17,  18.12 and 18.13 |
| WS-08.13 and WS-08.21 (one run) | w1trfnegj | wf_848f5a57-723 | ws0813 | hold, W3; next WS-08.14 | WS-08.13.patch (53417 bytes) | e5b4e2d | WS-09.12, WS-07.8, faster lexicon, WS-03.7 and WS-04.10, WS-14.18, WS-08.10, p0812, WS-14.22 |
