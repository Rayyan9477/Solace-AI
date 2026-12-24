# Unfinished lanes, saved 2026-12-24 09:14 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 parts A+B+C merged, part D | w41q9yxbi | wf_befaa9fb-242 | lexm | W1, land on the branch | WS-12.3-D.patch (2543419 bytes) | 7a9fb1c | none |
| WS-03.8 | wvsi57n5n (finished; its check hit the 2 h limit while queued, start check-hold.sh again when the queue is empty) | wf_0b4dfc53-c8f | ws038 | hold, W3 | WS-03.8.patch (191425 bytes) | f5f6ae4 | WS-09.7, WS-09.8, WS-04.8, WS-03.7, WS-03.20 |
| WS-15.7 | wk4y7bzp4 (finished, being verified for its hold) | wf_49409fa0-1bc | ws157 | hold, W2 | WS-15.7.patch (63691 bytes) | 02a4fcd | merged lexicon, WS-15.12, WS-15.3, WS-09.7, WS-09.8, WS-04.8, WS-15.8, WS-15.4, WS-15.5, WS-15.6 |
| WS-12.F3 | w7ibl757m (finished, being verified for its hold) | wf_2b4bfdc7-2ad | ws12f3 | land with W1 | WS-12.F3.patch (135221 bytes) | 0cc2ae8 | lexicon-merged, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-16.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-11.4, WS-11.5, WS-10.7, WS-11.2, WS-10.8, WS-11.3, WS-10.16, WS-12.10, WS-12.11 |
| WS-12.3-E items E3 and E5 | wry42ps7i | wf_31ec9e5c-243 | lexe | W1 critical; join with part D and items E1, E2 | WS-12.3-E.patch (72117 bytes) | 7a9fb1c | WS-12.3-D as reviewed |
| WS-16.5 | wmd6grctb (finished, being verified for its hold) | wf_9501a8fe-f48 | ws165 | hold, W2 | WS-16.5.patch (308535 bytes) |  | none |
| WS-05.F2 | wld9x33su | wf_f4080582-e97 | ws05f2 | land last in W1, after the live runs | WS-05.F2.patch (163507 bytes) | 0cc2ae8 | lexicon-merged, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-16.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-11.4, WS-11.5, WS-10.7, WS-11.2, WS-10.8, WS-11.3, WS-10.16, WS-12.10, WS-12.11, WS-05.22 |
| WS-08.9 | wt8nb9eo2 (finished, being verified for its hold) | wf_51b4b206-7d3 | ws089 | hold, W3 | WS-08.9.patch (256739 bytes) |  | none |
| WS-11.7 | wrm125b87 | wf_efa4c3ec-7a6 | ws117 | hold, W2 | WS-11.7.patch (339931 bytes) |  | none |
| WS-04.11 | (see run id) | wf_049d18bf-779 | ws0411 | hold, W3 | WS-04.11.patch (183536 bytes) | 8c7533e | WS-09.7, WS-09.8, WS-04.8, WS-03.7, WS-09.9, WS-09.10, WS-09.11, WS-09.12, WS-09.17, WS-06.11, WS-14.13, WS-03.20, WS-03.8, WS-04.10 |
| WS-17.12 | w9zy33dyp (finished, being verified for its hold) | wf_7034c3c1-3f1 | ws1712 | hold, W3 | WS-17.12.patch (243512 bytes) | 04504e8 | WS-09.7, WS-09.8, WS-04.8, WS-17.4, WS-17.8, WS-17.3, WS-17.5, WS-17.6, WS-17.F1, lexicon-merged, WS-17.7, WS-17.9, WS-17.10, WS-09.9, WS-09.10, WS-09.11, WS-06.11, WS-14.13, WS-17.11, WS-07.8 |
| WS-17.13 | wn8lb1cjf | wf_579109c0-088 | ws1713 | hold, W3; next WS-17.14 | WS-17.13.patch (38321 bytes) | a55c9a5 | none |
| WS-15.9 | w7stagnfi | wf_d815c098-a6d | ws159 | hold, W2; next WS-15.10, WS-15.F1 | WS-15.9.patch (68432 bytes) | ec8053c | none |
| WS-16.6 | wzs7ad02c | wf_2b5eaedd-d73 | ws166 | hold, W2; next WS-16.7 | WS-16.6.patch (24598 bytes) | 1ed6664 | none |
| WS-08.10 | wdj4k21q4 | wf_c4bd0b1e-13f | ws0810 | hold, W3; next WS-08.11 | WS-08.10.patch (46655 bytes) | 9ce0277 | none |
