# Unfinished lanes, saved 2026-12-24 15:59 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 part D, fix round 2 | w41q9yxbi | wf_befaa9fb-242 | lexm | join with lexe1, renew the digest, land W1 | WS-12.3-D.patch (2628065 bytes) | 7a9fb1c | none |
| WS-12.3-E items E1 and E2 (E3 and E5 are in its base) | w543tf5zm | wf_27b75192-a45 | lexe1 | join with part D | WS-12.3-E.patch (174090 bytes) | 3c6899d | part D after round 1,  joined with E3 and E5 |
| WS-05.F2 | wld9x33su (finished, unit part being verified; live runs in worktree w1live) | wf_f4080582-e97 | ws05f2 | land last in W1, after the live runs | WS-05.F2.patch (0 bytes) | 0cc2ae8 | lexicon-merged, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-16.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-11.4, WS-11.5, WS-10.7, WS-11.2, WS-10.8, WS-11.3, WS-10.16, WS-12.10, WS-12.11, WS-05.22, WS-05.F2 |
| WS-11.7 | wrm125b87 (finished, being verified for its hold) | wf_efa4c3ec-7a6 | ws117 | hold, W2 | WS-11.7.patch (371083 bytes) |  | none |
| WS-15.9 | w7stagnfi | wf_d815c098-a6d | ws159 | hold, W2; next WS-15.10, WS-15.F1 | WS-15.9.patch (129754 bytes) | ec8053c | none |
| WS-05.F2 live checklist: rehearsal complete in dev and strict | - | - | w1live | all steps again on the final word list, with few lanes running, container weight 262144 | WS-05.F2.patch (0 bytes) | 00f06be | none |
| WS-06.12 | wwlmq2cgo | wf_4a28bf68-986 | ws0612 | hold, W3; next WS-05.14 | WS-06.12.patch (72421 bytes) | 9ce0277 | none |
| WS-16.7 | wer4ip90o | wf_a265fe65-4d7 | ws167 | hold, W2; join with ws1610, then WS-16.8 with 16.9 | WS-16.7.patch (127336 bytes) | 979db6c | faster lexicon |
| WS-16.10 and WS-16.11 (one run) | w5by8pu31 | wf_28958674-48a | ws1610 | hold, W2; join with ws167 | WS-16.10.patch (92040 bytes) | 979db6c | faster lexicon |
| WS-10.15 | w3e0x5ynh | wf_1f2cd555-bff | ws1015 | hold, W2; next WS-10.F1 | WS-10.15.patch (98644 bytes) |  | none |
| WS-14.F3 | wifihqvoo | wf_2a75f8da-fbc | ws14f3 | hold, W3 | WS-14.F3.patch (72311 bytes) | 3dd08a8 | faster lexicon |
| WS-18.F1 | wy23zwdvu (finished, being verified for its hold) | wf_9430d613-89a | ws18f1 | hold, W3 | WS-18.F1.patch (46132 bytes) | e5b4e2d | WS-09.12, WS-07.8, faster lexicon, WS-03.7 and WS-04.10, WS-09.17,  18.12 and 18.13 |
| WS-08.13 and WS-08.21 (one run) | w1trfnegj | wf_848f5a57-723 | ws0813 | hold, W3; next WS-08.14 | WS-08.13.patch (101658 bytes) | e5b4e2d | WS-09.12, WS-07.8, faster lexicon, WS-03.7 and WS-04.10, WS-14.18, WS-08.10, p0812, WS-14.22 |
| WS-11.8 | wa9k7rfbo | wf_234dbd82-ec9 | ws118 | hold, W2; next WS-11.9 | WS-11.8.patch (166014 bytes) | 35bff74 | none |
