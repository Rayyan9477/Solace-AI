# Unfinished lanes, saved 2026-12-25 06:15 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 last recall round (LEXREV-1 to 15) | wjmwzktzb | wf_a9645806-82d | lexrev | land W1 step 2, then the live runs on w1final | WS-12.3-D.patch (220388 bytes) | 8d9a5a0 | none |
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| WS-15.9 redesign (removal marker in Redis) | wn8di0kcl | wf_823d12d8-217 | ws159m | join, hold W2; then WS-15.13, 15.14, 15.16 | WS-15.9.patch (239890 bytes) | ae518e1 | none |
| W2 step 2 join | - | - | w2s2 | more patches (10.F1, 15.9, 15.10, 16.8, 11.10, 11.14), then a joint run and the landing | W2.patch (0 bytes) | f76631e | none |
| W3 step 2 join | - | - | w3s3 | more patches (11.16, 11.21, 15.14, 15.15, 05.16 ...), then a joint run and the landing | W3.patch (0 bytes) | f187b3e | none |
| WS-03.9 with WS-03.16 (W4, early) | wanktig6n | wf_179dae72-921 | ws0309 | hold, W4 | WS-03.9.patch (227418 bytes) | 43062e5 | none |
| WS-16.13 | wbbhj42hf | wf_19188818-78b | ws1613 | join into w3s3, hold W3 | WS-16.13.patch (133859 bytes) | 124fb48 | none |
| WS-11.15 | wly23cwfk | wf_dd2ed6c0-40d | ws1115 | join (W2), hold | WS-11.15.patch (87074 bytes) | 5d00e16 | none |
| WS-08.16 with WS-08.17 and 05.18a (W4, early) | w2x4rpikq | wf_98e4c730-94c | ws0816 | hold, W4 (on 08.15) | WS-08.16.patch (0 bytes) | f16e26d | none |
| WS-16.16 with WS-16.17 (W4, early) | wznjwqigp | wf_e8d9bcd1-1a4 | ws1616 | hold, W4 | WS-16.16.patch (0 bytes) | f187b3e | none |
