# Unfinished lanes, saved 2026-12-25 12:24 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| W2 step 2 join | - | - | w2s2 | more patches (10.F1, 15.9, 15.10, 16.8, 11.10, 11.14), then a joint run and the landing | W2.patch (0 bytes) | f76631e | none |
| W3 step 2 join | - | - | w3s3 | more patches (11.16, 11.21, 15.14, 15.15, 05.16 ...), then a joint run and the landing | W3.patch (0 bytes) | 2efa20a | WS-16.13, WS-16.13 join,  a store for the service of test_mvp_091, import order, keep the import style of test_mvp_091, WS-15.13 with 15.16, the therapy delete route asks for the owner, the two erasure entries of the E2E manifest are done, WS-12.3 final word list, no entry of W1 to W3 is left in the E2E manifest; the harness holds that, word list record after the review |
| WS-03.9 with WS-03.16 (W4, early) | wanktig6n | wf_179dae72-921 | ws0309 | hold, W4 | WS-03.9.patch (286249 bytes) | 43062e5 | none |
| WS-16.13 | held | - | w3s3 | joined | WS-16.13.patch (0 bytes) | 2efa20a | WS-16.13, WS-16.13 join,  a store for the service of test_mvp_091, import order, keep the import style of test_mvp_091, WS-15.13 with 15.16, the therapy delete route asks for the owner, the two erasure entries of the E2E manifest are done, WS-12.3 final word list, no entry of W1 to W3 is left in the E2E manifest; the harness holds that, word list record after the review |
| WS-08.16 with WS-08.17 and 05.18a; WS-08.18 with 08.20 | held | - | ws0818 | hold, W4 | WS-08.16.patch (0 bytes) | b4118b5 | WS-08.18 |
| WS-16.16 with WS-16.17 (W5, early; closing round) | last round, see workflow list | - | ws1616 | hold, W4 | WS-16.16.patch (219010 bytes) | f187b3e | none |
| WS-15.13 with WS-15.16 (one run) | wsowtuwjj | wf_4d355c7b-b2c | ws1513 | join, hold W3 | WS-15.13.patch (0 bytes) | 2efa20a | WS-15.13 |
| WS-09.15 (codec adoption lock) | w10i98zgv | wf_320750fd-2df | ws0915 | join into w3s3 (after 15.16), hold, W3 step 2 | WS-09.15.patch (41625 bytes) | c48e4a0 | none |
| WS-08.F1 (lost second factor, W4, early) | wp6wsejdw | wf_0bb1852a-332 | ws08f1 | hold, W4 (after 08.18) | WS-08.F1.patch (156211 bytes) | 4a8e652 | none |
| WS-12.3 closing batch (SAFE-1..3) | agent a2ea402560c6d316b | - | lexlast | W1 step 2 (base = w1s2 merged) | WS-12.3-D.patch (37095 bytes) | 75298f0 | none |
