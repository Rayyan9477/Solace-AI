# Unfinished lanes, saved 2026-12-24 10:15 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 parts A+B+C merged, part D | w41q9yxbi | wf_befaa9fb-242 | lexm | W1, land on the branch | WS-12.3-D.patch (2550850 bytes) | 7a9fb1c | none |
| WS-12.3-E items E3 and E5 | wry42ps7i | wf_31ec9e5c-243 | lexe | W1 critical; join with part D and items E1, E2 | WS-12.3-E.patch (72664 bytes) | 7a9fb1c | WS-12.3-D as reviewed |
| WS-05.F2 | wld9x33su (finished, unit part being verified; live runs in worktree w1live) | wf_f4080582-e97 | ws05f2 | land last in W1, after the live runs | WS-05.F2.patch (0 bytes) | 0cc2ae8 | lexicon-merged, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-16.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-11.4, WS-11.5, WS-10.7, WS-11.2, WS-10.8, WS-11.3, WS-10.16, WS-12.10, WS-12.11, WS-05.22, WS-05.F2 |
| WS-11.7 | wrm125b87 | wf_efa4c3ec-7a6 | ws117 | hold, W2 | WS-11.7.patch (342689 bytes) |  | none |
| WS-04.11 | (see run id) | wf_049d18bf-779 | ws0411 | hold, W3 | WS-04.11.patch (192856 bytes) | 8c7533e | WS-09.7, WS-09.8, WS-04.8, WS-03.7, WS-09.9, WS-09.10, WS-09.11, WS-09.12, WS-09.17, WS-06.11, WS-14.13, WS-03.20, WS-03.8, WS-04.10 |
| WS-17.13 | wn8lb1cjf | wf_579109c0-088 | ws1713 | hold, W3; next WS-17.14 | WS-17.13.patch (51499 bytes) | a55c9a5 | none |
| WS-15.9 | w7stagnfi | wf_d815c098-a6d | ws159 | hold, W2; next WS-15.10, WS-15.F1 | WS-15.9.patch (75837 bytes) | ec8053c | none |
| WS-16.6 | wzs7ad02c | wf_2b5eaedd-d73 | ws166 | hold, W2; next WS-16.7 | WS-16.6.patch (55774 bytes) | 1ed6664 | none |
| WS-08.10 | wdj4k21q4 | wf_c4bd0b1e-13f | ws0810 | hold, W3; next WS-08.11 | WS-08.10.patch (139717 bytes) | 9ce0277 | none |
| WS-05.F2 live checklist (dev steps 2-4) | background shell | - | w1live | then step 5, then strict | WS-05.F2.patch (0 bytes) | 4733d44 | none |
