# Unfinished lanes, saved 2026-12-25 15:28 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| W4 and W5 base (landed W1 to W3 + every held patch) | - | - | w4b | the base for new lanes; W4 lands from it | W4.patch (0 bytes) | 34c56e8 | none |
| WS-12.F4 (fast load of the word list, W4) | w03m8hbcj | wf_75d56fd3-b25 | ws12f4 | hold, W4 | WS-12.F4.patch (73731 bytes) | b9f4198 | none |
| WS-07.10 with WS-08.19 (RS256 only, W4) | wmxz3yg3f | wf_80e6cd3f-1b5 | ws0710 | hold, W4; then the strict live run | WS-07.10.patch (111532 bytes) | 34c56e8 | none |
| WS-12.15 (durable risk history, W5) | wzcxx2lng | wf_0e0e31e3-d8c | ws1215 | hold, W5 | WS-12.15.patch (106728 bytes) | 34c56e8 | none |
| WS-16.15 with WS-16.18 (phases and differential, W5) | wcprcn0wo | wf_79ad3876-777 | ws1615 | hold, W5 | WS-16.15.patch (87847 bytes) | 34c56e8 | none |
| WS-03.14 (signing keys, W4) | wc5bjdvl0 | wf_a7b8e692-c5d | ws0314 | held; joined into w4b | WS-03.14.patch (5054 bytes) | b96f22e | WS-03.14 |
| WS-03.13 (container hardening, W4) | wg4phq17l | wf_8aa0feee-677 | ws0313 | hold, W4; then dev and strict live run | WS-03.13.patch (30918 bytes) | 34c56e8 | none |
| WS-13.16 with WS-14.21 (second factor on staff routes, W4) | wgcu5vnkn | wf_3cb2adc4-1a6 | ws1316 | reviewed clean; in its hold check | WS-13.16.patch (36883 bytes) | 34c56e8 | none |
| Sweep: PHI routes without an audit row (read-only) | wa6j637ct | wf_4001fd7c-831 | ws1316 | its findings become WS-13.F5 | Sweep:.patch (36883 bytes) | 34c56e8 | none |
