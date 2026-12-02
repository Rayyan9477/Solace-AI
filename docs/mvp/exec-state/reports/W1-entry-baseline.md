# W1 entry baseline

Run on 2026-12-01 on branch `w1-crisis-path` at `370a3c2` (main `a2da82a` plus the W1 prep commit), with Docker 29.7.2 up.

Commands: `scripts/ci/run_suites.py --tier unit`, then `--tier realinfra --require-realinfra`. Each suite runs in its own process, one at a time. The interpreter is `D:/tmp/mvp-exec/venv`. Raw logs are in `D:/tmp/mvp-exec/w1-baseline/`.

## Result

- **Unit:** the only failures are the 12 known `tests/solace_infrastructure/kafka/test_topics.py` cases (mock-mode tests that dial `localhost:9092`).
- **Real infra:** all green. This includes the 4 TLS cases in `tests/migrations`.
- **Advisories:** the 2 `tests/build/test_mvp_359` cases in CLAUDE.md's "Known baseline red" now pass; the W0 close bumped the dnspython and OpenTelemetry pins. That line in CLAUDE.md is stale.
- **Not yet created:** `tests/contracts` and `tests/clinical`. W1 creates them (WS-05.7, WS-12.3), so they report nothing yet.

Any failure outside the 12 kafka cases, seen after a W1 change, is a regression.

## Per suite

| Suite | Unit | Real infra |
|---|---|---|
| tests/test_syntax_and_imports.py | 55 passed | |
| tests/alignment | 16 passed | |
| tests/solace_common | 170 passed | |
| tests/solace_events | 243 passed | |
| tests/solace_security | 351 passed | |
| tests/solace_infrastructure | 936 passed, **12 failed** (kafka test_topics, known) | |
| tests/solace_testing | 266 passed | |
| tests/integration | 236 passed | |
| tests/security | 10 passed | |
| tests/migrations | 71 passed, 1 skipped (68 real-infra deselected) | 68 passed |
| tests/scripts | 22 passed, 1 skipped | |
| tests/system | 6 passed | |
| tests/config_service | 231 passed | |
| tests/bootstrap | 310 passed | |
| tests/build | 273 passed, 1 xfailed | 18 passed, 1 skipped |
| tests/deploy | 125 passed | |
| tests/contracts | not created yet (WS-05.7) | |
| tests/clinical | not created yet (WS-12.3) | |
| tests/realinfra | | 37 passed |
| infrastructure/api_gateway/tests | 64 passed | |
| services/analytics-service/tests | 198 passed | |
| services/diagnosis_service/tests | 312 passed | |
| services/memory_service/tests | 504 passed | |
| services/notification-service/tests | 168 passed, 7 skipped | |
| services/orchestrator_service/tests | 320 passed, 1 xfailed | |
| services/personality_service/tests | 377 passed | |
| services/safety_service/tests | 508 passed, 1 xpassed | |
| services/therapy_service/tests | 526 passed, 1 xfailed | |
| services/user-service/tests | 378 passed | |

The suite order comes from `run_suites.py --list-json`. The per-suite counts follow the order of the summaries in the log, with the 2 missing suites accounted for.
