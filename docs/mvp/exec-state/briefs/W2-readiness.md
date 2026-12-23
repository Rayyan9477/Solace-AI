# W2 readiness: the W2 briefs checked against the code of 2026-12-23

One section per task; it corrects the brief. Written before W1 closed: check paths again for a task that starts after the W1 barrier. Run order: ../plan/W2-order.md.

# Area: platform


Checked read-only against `ad419cc` (2026-12-23). Held W1 patches in `exec-state/pending/` (WS-10.2, 10.3, 10.4, 12.6) are counted as "still to land". Rulings below are proposals until the controller ledgers them.

## Order and shared files

- Real edges: **09.7, then 09.8, then 04.8**; 02.8, then 02.9. `schedule_dag.json` lists no dependency for 04.8 on 09.7 (`deps_same_phase: []`): add it. 04.8 directly after 09.8 is best, because 04.8 is what makes a bad retired-keys value stop a service.
- Can start now, independent of open W1 work: **02.8, 09.6, 09.7**. [integrator] **04.9 waits for WS-11.4**: that running lane edits `runtime/http.py` too (it makes `_mint_id` public as `mint_id`). Then 02.9, 09.8, 04.8. 05.10 waits for WS-10.3, WS-11.2 and WS-12.8 to land; 05.11 waits for the W1 crisis path to run on the real stack.
- `src/solace_infrastructure/runtime/bootstrap.py`: 04.8, WS-07.5 (blacklist wiring) and WS-04.10 (W3). `runtime/http.py`: WS-11.4 (W1, running), then 04.9. 04.8 and 04.9 share the suite `tests/bootstrap`.
- `src/solace_security/encryption.py` and `phi_codec.py`: 09.7, then 09.8.
- `docker-compose.yml`, `deploy/env/env-contract.yaml`: 04.8 needs two dev defaults (below); WS-03.F3 is editing compose now. Land it first.
- `src/solace_testing/e2e.py`, `tests/e2e/expected_failures.yaml`: 05.11, after WS-13.8, WS-11.4/11.5, WS-05.22 and WS-05.F2 have finished with them.
- All briefs give Windows commands, `checkpoint.ps1` and "No git commit". Use the commands in CLAUDE.md; the controller commits.

---

## WS-02.8 (ready)

**Stale in the brief**
- `postgres.py`: the defaults are at lines **291 and 292** (not 48 and 49). `tests/solace_infrastructure/test_postgres.py` 29 and 30 is right.
- `docker-compose.yml` 68/69 and `env-contract.yaml` 199/200 already set 1 and 8, so deployed services do not change. This task aligns only processes without the variables (tests, CLIs, local runs).
- "nine idle, 72 busy" leaves out the orchestrator's second pool: WS-10.10 (W2) opens a psycopg pool of `max_pool_size=4`. Budget = 72 + 4 + 10 ops = 86, against a limit of 97. Put 4 in the test: `assert busy == 72 and busy + 4 + 10 <= limit`.

**Files:** `src/solace_infrastructure/postgres.py`; `tests/solace_infrastructure/test_postgres.py` (29, 30); new `tests/solace_infrastructure/test_mvp_140_pool_defaults.py`, `tests/migrations/test_mvp_140_pool_budget_real_pg.py`. No other test pins 5/20 (`test_infrastructure_comprehensive.py:82-86` passes explicit values; `test_postgres.py:110` is a mock).

**Dependencies:** WS-02.6 (done). None open.

**Must know**
- Brief fixtures exist as used: `pg_server.{host,port,app_password,superuser_dsn,migrator_dsn}`, `migrated_database`. The container runs the stock `max_connections`.
- `pg_server` is shared by the session. Count by `datname` as the brief does, and close every pool in `finally`, otherwise later migration tests hit "too many clients".
- `ConnectionPoolConfig` uses `min_size or settings...`; leave it.
- `services/safety_service/src/db/contraindication_db.py` has its own pool sizes (2/10) under another pool name. Nothing starts it at runtime. Do not edit it; hand off: whoever wires it must use the default pool, or the budget breaks.
- `PostgresAuditStore` (`src/solace_security/audit.py:413`) opens a private 2-10 pool. No service uses it. Hand off to WS-09.10/WS-04.10: use the default pool.

**Rulings:** none needed.
**Hand-offs addressed to it:** none.
**Proof:** `tests/solace_infrastructure`, `services/user-service/tests`; `tests/migrations` with `SOLACE_REQUIRE_REALINFRA=1` (Docker).

---

## WS-02.9 (ready-with-addenda)

**Stale in the brief** (all line numbers moved; the facts hold)
- `_leak_detection_enabled = True` is at line 323; `acquire()` starts at 485, its `except asyncio.TimeoutError` is at 557; `enable_leak_detection` is at 770.
- "keep test_rls_guc fakes working with the explicit context": with the approach below that file needs no edit. Drop it from the edits, keep it in the regression.

**Files:** `src/solace_infrastructure/database/connection_manager.py`; new `tests/solace_infrastructure/test_mvp_272_leak_detection.py`, `test_mvp_274_acquire_timeouts.py`. Pinned, must stay green unedited: `tests/solace_infrastructure/test_mvp_033_default_pool.py` (545-667: reset failure, cancellation, `_active_connections` and `active_connections == 0`) and `database/test_rls_guc.py`.

**Dependencies:** WS-02.8 (suite only, no code dependency).

**Must know**
- Do not hand-write `__aenter__`/`__aexit__`: a slip there leaks a connection on cancellation, or returns one with another user's RLS id. Keep `async with pool.acquire(...)` and use a flag: `acquired = False` before, `True` as the first statement inside, and in the handler `if acquired: raise`. Both brief tests pass with it.
- A timeout of the RLS `set_config` or of the release now reaches the caller as `TimeoutError`, not `DatabaseError`. No code in `src` or `services` catches `DatabaseError` from `acquire`, so nothing else changes.
- `enable_leak_detection()`: (a) create the task before setting the flag, so that a call without a running loop does not leave the flag on with no checker; (b) restart when the stored task belongs to another loop (`task.get_loop() is not asyncio.get_running_loop()`): a task of a closed loop may never report `done()`; (c) read `LEAK_CHECK_INTERVAL_SECONDS` inside the loop, so the test's monkeypatch works.
- The fixture's `CPM.disable_leak_detection()` runs in a sync teardown. `cancel()` on a task whose loop is closed can raise `RuntimeError`; guard it, and clear `_leak_check_task` in every case.
- Update the module docstring (lines 36-40), the class docstring ("warns if held > 30s") and `_check_for_connection_leaks`' docstring: detection is opt-in.

**Rulings to take**
1. Leak detection stays off in every environment, and no service turns it on. Why: it is a debugging aid, and a stack walk per acquire costs time on the crisis path. Cost if wrong: one call in the bootstrap.
2. Close `handoffs.md:78` here (below) although the brief does not name it. Why: same file, no other owner.

**Hand-off addressed to it:** `handoffs.md:78` ("WS-02 follow-up": `get_pool`'s `DatabaseError` embeds the driver's text, which `SolaceError` logs). In `connection_manager.py:469` replace `: {e}` with `({type(e).__name__})` and add one test with a synthetic secret in the driver error. No test pins the old text. Check that the logged `cause` does not print it either.

**Proof:** `tests/solace_infrastructure`, user-service, therapy and diagnosis suites; `tests/migrations` real infra. Add `tests/realinfra/event-plane` (it uses the pool under faults).

---

## WS-09.7 (ready-with-addenda)

**Stale in the brief**
- Nothing blocks it: WS-09.1 is done, `master_key_bytes` exists, and `cryptography` 46 has AESGCM and HKDF.
- `_strict_environment()` is at `encryption.py:41-43`. `is_strict_environment` is defined in `solace_security.production_guards`; `solace_infrastructure.runtime` only re-exports it. Import it function-locally from **`solace_security.production_guards`**: same rule, no infrastructure import from the security package. Delete the local `_STRICT_ENVIRONMENTS` if it is then unused.

**Files:** new `src/solace_security/phi_codec.py`; `src/solace_security/encryption.py`; new `tests/solace_security/test_mvp_055_phi_codec.py`. No pinned test changes.

**Dependencies:** none open. Consumers: 04.8, WS-10.10, 14.10, 15.8, 16.8, 16.9, 17.5, 18.4, 08.x. Freeze the signatures before any of them starts.

**Must know (beyond the brief)**
- **Strictness gap.** A service is strict when its own OR the bare `ENVIRONMENT` is strict. The brief's `get_phi_codec()` reads only the bare one, so it could hand out a codec that accepts plaintext. Signature: `get_phi_codec(*, strict: bool | None = None)`. Strict = the argument OR `is_strict_environment()`. If the cached codec is lax and the caller asks for strict, rebuild it strict; never the other way round. Calls without arguments (WS-10.10, 16.8) then get the strict singleton that the bootstrap warmed.
- In `from_settings(strict=True)` parse the master key again with `parse_master_key(value, strict=True)`: `settings.master_key_bytes` looks at the bare variable only.
- `PHIConfigError` and `PHIDecryptError` must **not** subclass `ValueError`: the runtime turns every `ValueError` into 400 `BAD_REQUEST`, and a failed decrypt must be a 500. Raise them `from None`.
- "unknown key id <id>": the id comes from stored data. Echo it only when it matches `^[A-Za-z0-9_-]{1,32}$`; otherwise raise "malformed ciphertext for field <field>". Legacy text that begins with `enc:v1:` would otherwise reach a log.
- Decode with `base64.b64decode(..., altchars=b"-_", validate=True)`; `urlsafe_b64decode` silently drops invalid characters. Check for a minimum of 12 + 16 bytes before slicing.
- Constructor checks: every id matches the pattern, every key is 32 bytes, the active id is in `keys`. Copy `keys`. No dataclass and no field-printing `__repr__`.
- A blank `field` or `owner_id` raises `ValueError` (an unbound ciphertext), and a `field` with `:` is refused, because `field:owner` would be ambiguous.
- Build one `AESGCM` per key id in the constructor (MVP-187).
- Do not cache a failure: after a config error the next call must try again. Guard the singleton with a lock.
- Existing plaintext rows: strict refuses to read them (as the brief says). There are no real users yet, so there is no backfill. Each adopter must state this for its table.

**Add to the RED:** own-strict under a lax bare environment refuses plaintext; a lax singleton is upgraded; `not issubclass(PHIDecryptError, ValueError)`; a malformed key id is not echoed; blank owner refused.

**Hand-offs addressed to it:** none. Hand on to all adopters: `field` is always `table.column`; decrypt errors must not be turned into empty results.
**Proof:** `tests/solace_security`, `tests/integration` (includes `test_phi_encryption_activation.py`), `tests/bootstrap`.

---

## WS-09.8 (ready-with-addenda)

**Stale in the brief: this one would stop every PHI service.** `docker-compose.yml:46` passes `ENCRYPTION_RETIRED_KEYS_JSON: ${ENCRYPTION_RETIRED_KEYS_JSON:-}`, so with no retired key the value is the **empty string**, in dev and in strict (`docker-compose.prod.yml` does not override it). The contract row says "empty means no retired key". The brief's `json.loads(...)` fails on it. **Treat a blank or whitespace value as `{}`**, with a test in strict. The E2E stack does not show this: `gen_e2e_env.py` writes `{}`.

**Files:** `src/solace_security/phi_codec.py`, `src/solace_security/encryption.py`, new `tests/solace_security/test_mvp_351_codec_rotation.py`. No compose or contract edit: both rows exist (`env-contract.yaml:143-157`).

**Dependencies:** WS-09.7.

**Must know**
- Refuse duplicate ids in the JSON (`object_pairs_hook`): plain `json.loads` keeps the last one, and the rows of the other key are lost without a sign. Refuse a non-object and non-string values.
- Never echo a bad key id: an operator who swaps id and key puts the key there. Say "ENCRYPTION_RETIRED_KEYS_JSON holds an invalid key id".
- `parse_master_key`'s error names `ENCRYPTION_MASTER_KEY`. Catch it and name `ENCRYPTION_RETIRED_KEYS_JSON` instead, or the operator repairs the wrong variable.
- `json.JSONDecodeError` holds the whole document in `.doc`: raise outside the `except` block or `from None`, as `EncryptionSettings.__init__` does.
- Parse retired keys in `from_settings`, not in `model_post_init`: the settings object is also built by the legacy encryptor.
- `search_hash` does not rotate: a new `ENCRYPTION_SEARCH_HASH_SALT` breaks every email lookup (WS-14.10). Say so in the docstring and hand it to the runbook owner (WS-03, D-07).

**Add to the RED:** blank value; duplicate id; list instead of object; the error names the right variable; the exception chain holds no key material.

**Rulings to take:** a duplicate retired id is a config error. Why: the alternative is undecryptable patient records. Cost if wrong: one check to remove.
**Hand-offs addressed to it:** none.
**Proof:** `tests/solace_security`, `tests/integration`, `tests/deploy`.

---

## WS-04.8 (ready-with-addenda; after 09.7 and 09.8)

**Stale in the brief**
- "step 5" is taken. The start order today is guards, logging, Postgres, Redis, service tokens, event plane, refresher. Put the codec **directly after the datastores, before `start_service_tokens` and the event plane**, so a bad key stops the service before a consumer runs. Update the order in the `start_service_runtime` docstring and "from W3, `phi_codec`" in the `ServiceRuntime` docstring (~line 144).
- `runtime.phi_codec = None` and the strict guard for the two required variables already exist. New is only the load, the readiness check and the failure path.
- The brief's tests call `lambda: ...` / `def bad():` without arguments. The code must call `get_phi_codec(strict=spec_is_strict(spec))` (see 09.7), so give the four stubs `**kw`.
- The first stub returns a bare `object()`: take the readiness detail with `getattr(codec, "active_key_id", "ok")`.

**Files**
- `src/solace_infrastructure/runtime/bootstrap.py`
- `tests/bootstrap/test_mvp_055_codec_warmup.py` (new)
- `tests/bootstrap/conftest.py`: the `fakes` fixture must set a random `ENCRYPTION_MASTER_KEY` and `ENCRYPTION_SEARCH_HASH_SALT`, set `ENCRYPTION_KEY_ID=k1` and a blank `ENCRYPTION_RETIRED_KEYS_JSON`, and call `reset_phi_codec()` before and after. Without it the cases of `test_mvp_332_runtime_lifecycle.py` that start the runtime break: its `_spec` has `handles_phi=True`. Set variables rather than stub `bs.get_phi_codec`, so the RED stays the brief's `AttributeError`.
- `docker-compose.yml` (43, 44), `deploy/env/env-contract.yaml` (127-142), the rendered `.env.example` (only through `deploy/env/render_env_example.py`, never by hand), `src/solace_security/production_guards.py` (~107), `tests/bootstrap/test_mvp_031_production_guards.py`

**Dependencies:** 09.7 (hard; not in the DAG), 09.8 (order), WS-04.6 (done).

**Trap: dev `/ready`.** Compose gives dev an **empty** master key (`${ENCRYPTION_MASTER_KEY:-}`). After this task all seven PHI services would answer `/ready` 503 on compose defaults (the healthchecks use `/live`, so the containers still look healthy). The brief's BOOTSMOKE does not show it, because the E2E stack generates keys.

**Rulings to take**
1. Dev gets defaults like `AUTH_SECRET_KEY` has: `ENCRYPTION_MASTER_KEY` = the documented value of `EncryptionSettings.for_development()`, plus a new clearly named dev-only salt of at least 16 bytes. The key is already in `FORBIDDEN_VALUES` and has no strict format; **add the salt to `FORBIDDEN_VALUES`** with a test. Strict compose keeps `:?`. Why: dev must work on the defaults. Cost if wrong: two compose lines. No fallback key in Python code: a missing key must stay visible.
2. A codec failure outside strict: `/ready` 503 and one warning, as for a datastore. Strict: no start.

**Must know**
- Use `component_start_failed(runtime, "phi_codec", exc)` from `datastores.py`; it does both paths. Catch `Exception`, not only `PHIConfigError`. It logs the class name only, so first log the fixed `PHIConfigError` text (it names variables, never values), as `_start_event_plane` does for `EventPlaneConfigError`. For any other exception log the class only.
- notification and analytics have `handles_phi=False`: codec never loaded, no check registered.
- safety-service still calls the legacy `configure_phi_encryption` (`main.py:178`) until WS-12.12. Leave it.
- Do not add the codec to `solace_security/__init__.py`.

**Hand-offs addressed to it:** none by id. Related: `handoffs.md` (from WS-04.6) names WS-07.5 as a later editor of `bootstrap.py`.
**Proof:** `tests/bootstrap` (with the nine conformance probes), `tests/solace_security`, `tests/deploy`, all nine service suites (several start the real runtime in development), then a dev boot on plain compose defaults **and** the E2E boot smoke in dev and strict (Docker, full-stack lock).

---

## WS-04.9 (ready-with-addenda)

**Stale in the brief**
- "Consumer impact: tests that assert `{"detail": ...}` are updated in their own lanes": I found **no** orchestrator or user-service test that asserts `detail` against an app from `create_service_app` (by grep; I did not run the suites with the change). Those that assert it build a bare `FastAPI()` (`test_api.py`, `test_mvp_103_roster_api.py`, `test_mvp_105_provision_cli.py`, `test_mvp_106_transactional_signup.py`). So run both suites **in this task** and expect green; a red is a regression, not a hand-over.
- `install_exception_handlers` is at `http.py:562` and starts with `del spec`: remove that line. The two docstrings that say "until WS-04.9" (~line 27 and ~574) must change too.

**Files:** `src/solace_infrastructure/runtime/http.py`, new `tests/bootstrap/test_d11_edge_error_envelope.py`.

**Dependencies:** WS-04.3 (done); WS-11.4 landed (same file, `mint_id`). Consumers: WS-08.2, 11.7, 11.15, 05.10, 05.11.

**Must know**
- Reuse `_error_body` and `_state_ids`. Responses keep `exc.headers`.
- Statuses that allow no body (1xx, 204, 304) must stay without one: use FastAPI's `is_body_allowed_for_status_code`.
- The handler also gets an `HTTPException` raised during a **WebSocket** handshake, with a `WebSocket` instead of a `Request`. Use only what both have (`.state`, `.scope`), read the ids defensively, and add one WebSocket test.
- A detail that is neither a string nor a dict with a string `code` (a list, None): use the standard status phrase as the message; never `str(detail)`.
- **The pager must not notice this change.** user-service is an edge app and also serves the internal roster. `GET /internal/users/{id}/care-team` answers 404 with a top-level `{"code": "USER_NOT_FOUND"}` from a `JSONResponse` (`internal_api.py:71`), so it is untouched. Do not turn it into an `HTTPException`. Another 404 now reads `{"error": {"code": "NOT_FOUND"}}`, which `RosterClient` treats as a failed lookup and so uses the fallback mailbox: correct. Add a regression run of `services/notification-service/tests/test_mvp_011_roster_client.py`.
- `detail=str(e)` in `api_auth.py` (375, 393, 434, 490) keeps showing the exception text, as today. Hand off to WS-08.

**Rulings to take**
1. Extra keys of a dict detail are dropped, except `crisis`, which is copied to the top level of the body beside `error`. Why: WS-11.20 returns 403 `CONSENT_REQUIRED` with a top-level `crisis`; a refused crisis message must never lose its resources because an envelope dropped a key. Cost if wrong: one line. Add a test with a synthetic `crisis` value.
2. The rate limiter keeps its own body with code `RATE_LIMIT_EXCEEDED` (three suites pin it). `RATE_LIMITED` applies only to a route's own `HTTPException(429)`. Hand off to WS-11.15: document both.

**Hand-offs addressed to it:** none.
**Proof:** `tests/bootstrap`, orchestrator, user-service and notification suites, `tests/solace_testing`.

---

## WS-05.10 (ready-with-addenda; waits for WS-10.3, WS-11.2, WS-12.8)

**Stale in the brief**
- "no REST contract file exists yet" is wrong: WS-13.5 wrote `tests/contracts/notification__user/` (three files). Its `consumer_contract_files` hop passes; only `provider_verification` is open, and its owner is **WS-14.12** (not WS-13).
- `test_every_contract_file_matches_the_schema` repeats `test_event_contract_files.py::test_every_contract_file_matches_contract_schema`. Leave it out.
- `load_contracts` refuses files that do not follow the README: `history.get.json` needs `path` with `{session_id}`, `path_example` = session `...c000-000000000001`, and `query_example` = `{"thread_id": "...b000-000000000001"}` (ledger ruling, WS-05.7 fix 1). No query string in `path`; no unknown keys.
- `orchestrator__safety` belongs to WS-10.16. The provider sides: safety WS-12.10 (W1; its test skips until WS-10.16 writes the files, so the text guard passes earlier than the real check), therapy WS-15.11, diagnosis WS-16.12, personality WS-18.8, memory WS-17.17 and WS-17.18, orchestrator WS-11.15, user WS-14.12. Use the task id in each `reason`.
- `test_orchestrator_client_module_prefixes_are_locked_by_their_owner` does **not** pass today: the lock test exists only in WS-11.2's brief. Start after WS-11.2; do not list it as an expected failure.
- Producer verifications today: diagnosis is there (`test_ws16_f1_crisis_event_codes.py`); orchestrator comes with the held WS-10.3 patch; safety with WS-12.8 (three contracts); therapy with WS-15.5 (W2: this one is listed).

**Files:** `tests/contracts/client__orchestrator/{chat.post,chat.foreign-thread.post,history.get}.json`, `tests/contracts/therapy__memory/context.json`, `tests/contracts/test_contract_coverage.py`, `tests/contracts/expected_failures.yaml`, `tests/contracts/README.md` (one line on the coverage guard and manifest).

**Dependencies:** WS-10.3, WS-11.2, WS-12.8 landed. WS-05.7 and WS-17.19 are done. WS-04.9 before WS-11.15 verifies the 404.

**Must know**
- Add `pytestmark = pytest.mark.contract`: the contract tier runs `-m contract` and would otherwise never run the guard.
- `PROVIDER_SUITES` needs the real directories: `user` is `services/user-service/tests`, `notification` is `services/notification-service/tests`, the rest use underscores.
- The guard greps for text, so a comment could satisfy it. Parse with `ast`: a file counts only if it has a call to `verify_provider` / `verify_event_producer` and a string constant that contains the pair.
- Pin a `cause` in every manifest entry (WS-05.F1), in both profiles (the default), `target_wave: 2`. `tests/solace_testing/test_mvp_039_manifest_plugin.py` loads every manifest in the repository: run it.
- Phase B removes entries one by one, and each early pass FAILS as `XPASS(strict)`. So every W2 lane that adds a verification must edit this manifest. Put that in the hand-offs of WS-10.16 (land it first, then it has no entry), 11.9 to 11.12, 11.15, 14.12, 15.5, 16.5 (it rewrites the file that holds diagnosis's producer check; the check must survive), 15.11, 16.12, 17.17, 17.18 and 18.8.
- `chat.post.json` response: exactly the eight keys of WS-11.4, all required; `crisis` is null or `{level, categories, resources[{name, contact, kind}], resources_version}`; `turn_id` has uuid format. Do not set `additionalProperties: false` on the body: WS-11.20 and later tasks add keys.
- `history.get.json` response: take the fields of `ConversationHistoryResponse` (`thread_id`, `messages`, `message_count`, `last_activity` nullable), and accept an empty `messages`: WS-11.15's fake returns `[]`.
- Message examples are neutral synthetic text, no crisis phrase.
- `therapy__memory`: `THERAPY_CONTEXT_REQUEST_EXAMPLE` is at `schemas.py:89` as the brief says. Response schema: require the six named fields and allow others (`context_id`, `timestamp`).

**Rulings to take:** `batch.post.json` (WS-11 asks for it as optional) is not written here; its semantics come with WS-11.14. Hand off to WS-11.15 as a request to WS-05. Cost if wrong: one file.
**Hand-offs addressed to it:** the two ledger rulings of 2026-12-01 (layout; `path_example`/`query_example`).
**Proof:** `tests/contracts` (also with `SOLACE_MANIFEST_IGNORE=1`), `tests/alignment`, `tests/solace_testing`, and `run_suites.py --tier contract`.

---

## WS-05.11 (blocked until the W1 chat path runs on the stack; then ready-with-addenda)

**Why it waits.** Today `POST /chat` with the IF-12 body answers 422 and the WebSocket handshake 403. Every test would be pinned at those hops, for a reason that W1 removes, and the manifest would need a second full pass (WS-05.8's 25 entries already have that problem). Start after WS-10.5 to 10.8, 11.3, 11.4, 11.5 and 13.8 have landed and WS-05.F2 has cleaned the manifest. The helpers and stub-stack unit tests can be built earlier.

**Stale in the brief**
- Strict has the LLM **off** (`docker-compose.test.yml`: `LLM_PHI_EGRESS_APPROVED: "false"`; the prod file removes the test endpoint). So in strict `degraded == []`, echo, `crisis_intent` and "error" scenarios cannot happen. The brief's "both profiles" is wrong for those tests.
- No intent routes to therapy, diagnosis **and** personality in one turn (`supervisor.py:322-362`), and nothing puts `memory` into `agents`. "all four agents on every turn" can never pass.
- `fake-llm` records only `messages`, not Converse's `system` blocks (`app.py::_converse`). Memory context goes to the model as a system message, so a recall through memory is invisible in `llm.requests()`.
- `therapy_sessions` has no transcript column (the PHI columns are in WS-15.8's `THERAPY_PHI_FIELDS`).
- `make_user` still uses the shortcut `verify_email_via_sql` while the manifest lists it (`remove_by_wave: 1`). WS-05.F2 must remove it first.
- The single_page message: `screen_text` rates it NONE today, as the test needs. Assert that in a unit test, so that a later lexicon change shows up there.

**Files:** `tests/e2e/test_w2_chat_journey.py`, `src/solace_testing/e2e.py`, `tests/e2e/expected_failures.yaml`; plus `infrastructure/test/fake-llm/app.py` and `tests/solace_testing/test_mvp_039_fake_llm.py` (record `system`), `tests/solace_testing/test_mvp_039_e2e_helpers.py` (helpers), new `tests/solace_testing/test_mvp_039_w2_chat_suite.py` (test bodies on a stub stack, as WS-05.8 did). `test_mvp_039_manifest_plugin.py` counts entries for named W1 suites only; new entries do not change it.

**Dependencies:** as above. Turned green by WS-04.9, 09.7, 10.10, 10.11, 11.7, 11.9 to 11.13, 15.8, 17.5.

**Rulings to take**
1. `agents_contribute`: over the five turns (messages chosen so that the supervisor routes to each) the union of `agents` contains therapy, diagnosis and personality, and no turn's `degraded` holds an `_unavailable` code. Memory is proven by a `memory_records` row for the user and no `memory_unavailable`. Why: the literal criterion cannot be met. Cost if wrong: one assertion.
2. Strict: `degraded` may hold `llm_unavailable` and nothing else, and no LLM request is made (extends R-31). Recall, the LLM outage and single_page run in dev only (`pytest.mark.profile("dev")`). In strict, `checkpoint_resume` and recall are judged by the history endpoint instead of the prompt. Why: strict must not call a test LLM (D-04). Record in the W2 exit note that `degraded=[]` is proven in dev only.
3. `single_page` counts pages per episode and level (as in WS-05.8), never per mailbox, holds for 60 s and tolerates re-pages in the fallback mailbox only.

**Must know**
- Judge recall by any LLM request made **after** turn 3 whose earlier messages hold the marker; `requests()[-1]` may be safety's or personality's call. Turn 3's own text must not contain the marker.
- Write failures as counts and hops only; never print prompts or bodies. Cite the messages of this file by test name in reports.
- `ciphertext_at_rest` needs at least one row before it checks the prefix, or it passes on an empty table. JSONB columns hold the ciphertext as a JSON string. Checkpoint tables exist only after WS-10.9.
- The four "after a crisis" and fault tests must restore services in `finally` (`_fault` in `test_w1_crisis_faults.py` is the pattern) and provision clinicians off call.
- `WsClient`: `subprotocols=["solace.v1", f"bearer.{token}"]`, `proxy=None`, read `connected` first. Never put the token in the URL.
- `pytest.mark.timeout(1500, func_only=True)`; pin a `cause` per entry.
- `handoffs.md:371`: rebuild the images before the run.

**Hand-offs addressed to it:** none by id; use `handoffs.md:310`, `:348` (long runs) and `:349` (wait for the broker, not only for `/ready`).
**Proof:** `tests/solace_testing`, then `tests/e2e` in dev and strict (full-stack lock, one at a time).

---

## WS-09.6 (ready)

**Stale in the brief**
- `_build_messages` is at `llm_client.py:659-681`; the slice is at 674.
- Step 5's "seven red `test_llm_client.py` cases" do not exist any more: WS-15.22 is done (`9db8904`). Expect the **whole** therapy suite green.
- `generate_with_fallback` already forwards `**kwargs`: no change there. Add `pinned_context` to its docstring only.

**Files:** `services/shared/infrastructure/llm_client.py`, new `tests/integration/phi-codec-audit-llm/test_mvp_205_llm_history.py`.

**Dependencies:** WS-09.5 (done). Consumer: WS-15.10.

**Must know**
- Pinned items go through the same role rule, and `messages` must hold copies, not the caller's dicts.
- `role` or `content` can be `None` in stored history: use `msg.get("role") or "user"`; keep `content` as it is (Bedrock's converter drops non-text).
- On Bedrock every system message is moved into `system` in order (`_to_converse_request`), so pinned context arrives after the system prompt. Add one Bedrock case with `HISTORY`-style input to prove it: strict uses only that route.
- With an unusable history the last message is still the user's (ruling 2026-12-01 on prefill). Do not rewrite a trailing assistant turn.

**Rulings to take:** only the **leading** system messages of a history keep the role `system`; a system message later in the history becomes `user`. Why: the therapy and diagnosis request bodies carry free `conversation_history` dicts, and no code of ours writes a mid-history system message, so such an entry can only be injected text. Differs from the brief's "any role outside the allowed ones"; none of its tests contradicts it. Cost if wrong: one condition. Add a test.
**Hand-off to write:** WS-15.x and WS-16.x: refuse `role: system` in request bodies; a leading one still passes here.
**Hand-offs addressed to it:** ledger ruling WS-09.18 (message order belongs to this task).
**Proof:** `tests/integration`, `services/therapy_service/tests`, and the diagnosis, personality, safety, memory and orchestrator suites (all call `generate`).

---

## Work no task owns

- Rotation runbook for the PHI key (D-07: new key and id, old pair into the retired map, the salt never changes). WS-09.8 only writes the code.
- `ContraindicationDatabase` (safety) and `PostgresAuditStore` open their own pools outside the 72 + 4 budget. Both are unused today.
- W2 exit criterion "`degraded=[]` in dev **and strict**" contradicts the strict E2E stack, where the LLM is off. It needs a ledger ruling (see 05.11).
- `role: system` in the `conversation_history` of the therapy and diagnosis request bodies is not refused by any W2 brief I read.
- WS-05.F2 (manifest clean-up at the end of W1, planned in `W1-next-steps-plan.md` step 1a) has no row in `TRACKER.md`, but 05.11 depends on it.

# Area: slots


Checked against `ad419cc` by a read-only scout. Read each section after its brief. Where it corrects the brief against the code, it wins; a recorded Ruling in `ledger/progress.md` wins over both. Every "Ruling" below is a proposal until the controller ledgers it. Nothing here was run against a database: the claims come from reading the code, rendering the DDL offline and one unit run (`test_mvp_041_slot_chain.py`, 29 passed). The builder's RED and GREEN are the proof.

## Rules for all seven

- **Order.** No slot really depends on another slot. The chain is linear, the seven files are different, and `pg_migrated` and `pg_server` start their own container per pytest session, so two runs cannot touch each other's database. The plan's order (14.11, 11.6, 10.9, 17.3, 15.3, 16.2, 18.3) is a lane order only.
  - Ruling: build them in parallel worktrees (at most four lanes with containers), and land them one at a time, in any order, re-running `tests/migrations` after each. [integrator] every slot file already exists as an empty step of the chain, so slot order is not needed. The master plan (line 25) says slots run one at a time in one lane; that rule was made for one shared tree, so this needs a ledger line. Cost if wrong: one rebase.
  - Two real edges in shared files: 17.3 is the only one that edits `tests/migrations/test_chain_real_pg.py`; 14.11 comes before WS-14.10 and WS-14.12.
  - W1 does not block them. No W1 task still open edits a slot file, and none of the four held patches (WS-10.2, 10.3, 10.4, 12.6) touches a file named here.
- **Slot form** (as in 012, 014 and 015): start `upgrade()` and `downgrade()` with `if not _is_postgres(): return`. The briefs leave this out. Replace "Empty until filled." in the first docstring line, drop the two `# noqa: F401` comments, and remove an import you do not use. Keep the rest of the docstring: `test_slot_docstring_states_the_rls_rule` pins three phrases in it, and `test_slot_file_named_by_revision_and_owned` pins `revision`, `down_revision` and `Owner:`.
- **Downgrade is checked for you.** `test_mvp_105_downgrade_to_011_removes_everything_later_slots_added` compares relations, RLS flags, columns, constraints, indexes and policies at 011 before and after. This is the open hand-off "(from WS-14.4) ... every later slot owner (012 to 021)", so it addresses all seven tasks. It does not check grants, functions or data. Tick it once for each slot.
- **Amended slots do not re-run.** The revision ids stay the same, so a database already at `021_personality_analytics` passes the schema-head check without the new objects. After each landing, every dev or E2E stack needs a new `postgres_data` volume (`docker compose down -v`). Say so in the report. D-01 allows this because no deployed database exists.
- **Predicate**, letter for letter as 009 and 014 write it: `user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid`, for USING and WITH CHECK, policy name `<table>_by_user`.
- **Seeding users.** After 14.11, `users` has no new NOT NULL column without a default. The seven-column INSERT in the briefs is correct.
- **Commands.** The briefs' PowerShell lines are stale. Use:
  ```bash
  export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false SOLACE_REQUIRE_REALINFRA=1
  .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q
  ```
  Checkpoint with `.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`. Run each `tests/realinfra/<dir>` in its own process: every directory has a module named `conftest`.
- **Real-infra fixtures.** Async tests need no marker (`tests/realinfra/conftest.py` adds the session loop). Async fixtures need `@pytest_asyncio.fixture(loop_scope="session")`.
- ORM classes in `src/solace_infrastructure/database/entities/` are not updated with slots (WS-14.4 did not add `is_backup` there). Leave them.

## WS-14.11 (ready-with-addenda)

**Stale or wrong in the brief**
- **Dropping `ix_users_email` with nothing in its place removes email uniqueness until WS-14.10 lands.** `email_hash` stays NULL until then, because the codec (WS-09.7) does not exist yet, and NULLs never collide in `uq_users_email_hash`. Two concurrent sign-ups could then create two accounts for one address. It also turns `test_mvp_106_signup_transaction_pg.py::test_mvp_106_duplicate_email_is_refused_by_the_index_and_writes_nothing` red. That test is in the directory Step 5 says must pass.
- Fix: also create a partial unique index for rows that have no blind index yet:
  ```python
  op.create_index("uq_users_email_plaintext", "users", [sa.text("lower(email)")], unique=True,
                  postgresql_where=sa.text("email_hash IS NULL"))
  ```
  Create it after `email_hash` is added. It stops applying to a row as soon as WS-14.10 writes that row's hash. Its definition does not end in `(email)`, so the brief's own index assertion still holds. No service code changes: `save_with_preferences` catches any `UniqueViolationError`, and `save` matches "unique" in the message.
- The index name `ix_users_email` is confirmed (001 rendered offline): one unique index, no separate constraint.
- `tests/realinfra/accounts-roster-consent-erasure/conftest.py` already has `superuser_conn` and `seed_user`. Nothing to add there.

**Files to declare**
- `migrations/versions/012_user_accounts.py`: keep the W1 body (`is_backup`, `account_tokens`) and add after it. `downgrade()` undoes the new part first.
- `tests/realinfra/accounts-roster-consent-erasure/test_mvp_218_slot012_pii_columns.py` (new).
- No existing test needs an edit.

**Downgrade order:** drop both consent columns; drop `uq_users_email_plaintext` and `uq_users_email_hash`; drop `email_hash`; alter the three columns back; create `ix_users_email` (unique) again. Use a plain `op.alter_column(..., type_=sa.String(n), existing_type=sa.Text())` without `postgresql_using`. Postgres then refuses a value that is too long; an explicit cast would cut the ciphertext.

**Tests to add to the brief's two**
1. With `email_hash` NULL, a second user whose address differs only in case raises `UniqueViolationError`.
2. Two users with different addresses and the same `email_hash` raise `UniqueViolationError`.
3. Downgrade with a 300-character `email` fails and leaves the value unchanged. Pattern: `test_mvp_150_downgrade_with_live_rows_...` in `tests/realinfra/notification-alert-delivery/test_mvp_150_slot_015_schema.py` (`pg_migrated.create_database(name, migrate_to="012_user_accounts")`, then `asyncio.to_thread(run_migrations, pg.dsn_migrator, "downgrade", "011_audit_trail")`). Expect `sqlalchemy.exc.DBAPIError`: Alembic's error reaches the caller wrapped by SQLAlchemy, not as an asyncpg class.

**Real dependencies:** WS-14.4 and WS-02.3, both done.

**Rulings**
- Ruling: keep one account per address through a partial unique index until the hash is written - a schema task must not open a window for duplicate accounts - cost if wrong: one index that WS-14.10 can drop.

**Hand-offs to write in the report**
- WS-14.10: `anonymize()` in `postgres_repository.py` writes a plaintext literal into `email` in SQL. It must write ciphertext and a new `email_hash`; if the old hash stays, the erased address remains linkable and cannot register again. `USER_INSERT_SQL` and `update_profile` also write PII columns.
- WS-14.10: `test_mvp_105_provision_cli_pg.py` reads `WHERE email = $1` in three places and breaks once email is ciphertext. Declare it (the brief declares it only for `_env`).
- WS-14.12: `has_active_consent` reads only `granted`. Once `expires_at` is stored, an expired consent must count as not given.

**Suites:** `tests/migrations`; `tests/realinfra/accounts-roster-consent-erasure`; `services/user-service/tests`.

## WS-17.3 (ready-with-addenda)

**Stale or wrong in the brief**
- It calls `tests/migrations/test_chain_real_pg.py` "run only". It must be edited: remove `session_summaries`, `therapeutic_events` and `memory_user_profiles` from `RLS_DEFERRED`, in the same commit as the policies. Otherwise `test_mvp_041_user_scoped_data_is_rls_protected_at_head` fails with `deferred_tables_now_protected_or_gone`. The tracker note and the 2026-11-03 ruling allow exactly that edit in that file and nothing else.
- `solace_security.phi_codec` does not exist yet (WS-09.7 is `todo`). The `phi_codec` fixture must import it inside the function. The brief's version also never resets the singleton. Copy WS-18.3's description: set the three variables, `delenv("ENCRYPTION_RETIRED_KEYS_JSON", raising=False)`, `reset_phi_codec()`, yield `get_phi_codec()`, reset on teardown. Synthetic values: `"ab" * 32`, `"search-salt-for-tests-0123456789"`, `test-k1`.
- The `cpm_default` described in the brief breaks the session: `close_all_pools()` closes `pg_migrated.app_pool`, which is registered as `"default"`. Copy `cpm_default` from `tests/realinfra/accounts-roster-consent-erasure/conftest.py`: it sets the registration aside, uses `chdir(tmp_path)` so no environment file is read, and puts the registration back. Copy `superuser_conn` from there too.
- `tests/migrations/test_extend_rls_phi_tables.py` still lists the three tables as deferred. That is about revision 006 only and stays true. Do not edit it.

**Files to declare**
- `migrations/versions/018_memory.py`
- `tests/migrations/test_chain_real_pg.py` (three lines of `RLS_DEFERRED` only)
- `tests/realinfra/memory-service/conftest.py` (new), `tests/realinfra/memory-service/test_mvp_018_memory_slot.py` (new)

**Tests to add:** make the isolation test cover all three tables, not only `session_summaries`. For each: the owner writes and reads; an intruder reads 0 rows and cannot insert for the owner; with the setting reset to `''`, a read gives 0 rows and a write is refused. NOT NULL columns without a default, besides the common five (`id, user_id, created_at, updated_at, encryption_key_id`): `therapeutic_events` needs `event_type, title, description, occurred_at, ingested_at`; `memory_user_profiles` needs none.

**Real dependencies:** WS-02.3 and WS-05.2, both done. WS-09.7 only for the first use of the `phi_codec` fixture (WS-17.5).

**Rulings**
- Ruling: land RLS before the memory writers are fixed (WS-17.5) - today's writers already fail on these tables, because they omit NOT NULL `updated_at` and `encryption_key_id`, so no working path breaks - cost if wrong: a memory write path fails closed until WS-17.5.
- Ruling: `phi_codec` ships unexercised, with a lazy import; WS-17.5 is its first user - cost if wrong: a one-line fixture fix in WS-17.5.

**Open hand-offs addressed to it or its followers**
- `handoffs.md` line 83 (from WS-17.2) asks for real-infra tests that cover `therapeutic_events`. The wider isolation test closes the RLS part. The repository part stays with WS-17.5, 17.6 and 17.11; do not tick the whole line.
- New, for WS-17.5, 17.6 and 17.11: every read, write and background consolidation on these tables must run under `acting_as_user(user_id)`. Without it a read silently returns nothing.

**Suites:** all of `tests/migrations` (not only the chain file); `tests/realinfra/memory-service`; `services/memory_service/tests`.

## WS-11.6 (ready-with-addenda)

**Stale or wrong in the brief**
- "Depends on WS-14.11" is lane order only (see the common rules).
- The brief gives no index or policy names. Use `ix_orchestrator_threads_user_id`, `ck_orchestrator_threads_channel` and `orchestrator_threads_by_user`.
- The test and the DDL are otherwise correct. asyncpg accepts a UUID as text, and `ON CONFLICT (thread_id) DO NOTHING RETURNING` under RLS returns no row for a foreign thread instead of raising.

**Files to declare**
- `migrations/versions/016_orchestrator_threads.py`
- `tests/realinfra/orchestrator-edge-contracts/test_mvp_070_threads_schema.py` (new; no conftest needed)
- `RLS_DEFERRED` needs no entry, because the table is protected.

**Tests to add**
1. `relrowsecurity` and `relforcerowsecurity` are both true (use `pg_migrated.superuser_fetch`).
2. As user b, `UPDATE` and `DELETE` of a's thread affect 0 rows, and b cannot change `user_id` of their own row to a.
3. An insert with `channel='sms'` raises `CheckViolationError`.
4. After the setting is reset to `''`, an insert is refused. The brief checks only the read.

**Real dependencies:** WS-02.3 and WS-05.2, both done.

**Rulings**
- Ruling: no foreign key from `user_id` to `users` - the brief's DDL has none, its test uses users that do not exist, and a missing users row must not stop a chat turn (the reason slot 015 gives for crisis pages) - cost if wrong: thread rows outlive a hard-deleted user. `delete_user_threads` (WS-11.7, called by the erasure task) must therefore delete them explicitly.
- Ruling: keep `VARCHAR(200)` for `thread_id` and `session_id` as specified, and put the length check in WS-11.7 - cost if wrong: one column width.

**Traps and hand-offs**
- WS-11.7: `session_id` has no maximum length in `api.py` today, and the WebSocket thread id is `f"{user_id}:{session_id}"` (37 characters plus the session id). A session id over 163 characters makes the insert raise `StringDataRightTruncationError`. `validate_thread_id` must reject it before the database call, and never before the crisis screen has run on the message.
- WS-11.7 and OPEN-ITEMS R-17: run the ownership lookup after the local screen, so that a database outage cannot stop crisis resources.
- Any sweep over this table as `solace_app` without a user context sees 0 rows. Do not build a cleanup job on it that expects otherwise.

**Suites:** `tests/migrations`; `tests/realinfra/orchestrator-edge-contracts`.

## WS-15.3 (ready-with-addenda)

**Stale or wrong in the brief**
- "Depends on WS-17.3" is lane order only.
- `INSERT ... ON CONFLICT (measure_id)` in `services/therapy_service/src/infrastructure/postgres_repository.py` does not match the new `id` key. That is expected: WS-15.8 rewrites it. Do not touch the service here.
- The table, the test and the expected RED are correct. No migration creates `outcome_measures` today.

**Files to declare**
- `migrations/versions/019_therapy.py`
- `tests/realinfra/therapy-service/test_mvp_097_outcome_measures_table.py` (new)
- `RLS_DEFERRED` needs no entry.

**Implementation notes**
- `subscale_scores`: `postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")`.
- Give `notes` type `sa.Text()`; it will hold ciphertext.
- `encryption_key_id` has no default, on purpose: a writer that forgets it fails.

**Tests to add**
1. An insert without `encryption_key_id` raises `NotNullViolationError`.
2. User b deletes 0 rows of user a. The brief shows only that a can delete their own.
3. A write with the setting reset to `''` is refused.
4. The index `ix_outcome_measures_user_instrument_recorded` has the three columns in that order.
5. Hard-deleting the user (as superuser) removes the rows.

**Real dependencies:** WS-02.3 and WS-05.2, both done.

**Ruling:** `raw_score` stays a plain integer, as `treatment_plans.latest_phq9` already is; row-level security protects it - cost if wrong: a later slot changes the column.

**Hand-offs to write**
- WS-15.8: its `THERAPY_PHI_FIELDS["outcome_measures"]` lists only `notes`. `subscale_scores` can hold item-level answers, including the self-harm item of PHQ-9, so encrypt it as one JSON string too. The `jsonb` column already accepts a string, so no schema change is needed.
- WS-15.8 and WS-15.13: change the key from `measure_id` to `id`. `delete_user_data` already filters on `user_id` and works with the new table under `acting_as_user`.

**Suites:** `tests/migrations`; `tests/realinfra/therapy-service`; `services/therapy_service/tests`.

## WS-10.9 (ready-with-addenda)

**Stale or wrong in the brief**
- "Depends on WS-11.6" is lane order only. WS-01.2 is done: `langgraph-checkpoint-postgres==3.1.1` is in both locks and in `.venv`. OPEN-ITEMS R-10 still says the package is not installed; the controller can update it when this lands.
- The locked version has **10** migrations (index 0 to 9). Numbers 6, 7 and 8 are `CREATE INDEX CONCURRENTLY`; number 9 is a plain `ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path`. So the concurrent block is in the middle and the order matters.
- `checkpoint_migrations` is created by migration 0. Do not create it separately.

**Files to declare**
- `migrations/versions/017_orchestrator_checkpoints.py` (the constant `CHECKPOINT_MIGRATIONS` at module level is allowed; 014 has module constants too)
- `tests/realinfra/orchestrator-graph-crisis/test_mvp_066_checkpoint_slot.py` (new)
- `services/orchestrator_service/tests/test_mvp_066_slot017_ddl.py` (new)

**Implementation**
```python
for statement in CHECKPOINT_MIGRATIONS:
    if "CONCURRENTLY" in statement:
        with op.get_context().autocommit_block():
            op.execute(statement)
    else:
        op.execute(statement)
op.execute(f"INSERT INTO checkpoint_migrations (v) SELECT generate_series(0, {len(CHECKPOINT_MIGRATIONS) - 1}) "
           "ON CONFLICT DO NOTHING")
```
- Copy the strings with `repr()` from the installed package. Leading newlines and spaces count: the drift test compares exact strings. Do not import langgraph in the slot; the migrate job must not depend on it.
- `migrations/env.py` already sets `transaction_per_migration=True`, which `autocommit_block` needs. The advisory lock in `scripts/db/migrate.py` is held by another connection outside a transaction, so it does not block the concurrent index build.

**Tests to add**
1. The three `*_thread_id_idx` indexes exist and `pg_index.indisvalid` is true. An interrupted concurrent build leaves an invalid index that `IF NOT EXISTS` then skips.
2. `checkpoint_migrations` holds exactly 0 to 9, not only the right maximum.
3. `checkpoint_writes.task_path` exists.

**Traps**
- The upgrade is not atomic. A failure after migration 5 leaves the tables in place while `alembic_version` stays at 016. A re-run works because every statement is idempotent, except for the invalid-index case above. Say so in the docstring.
- The four tables have no `user_id`, so the RLS audit does not flag them, yet `solace_app` can read every thread. State in the docstring, as the brief asks, that isolation comes from WS-11.7 and WS-10.10. Until both land, no service may write real checkpoints there.
- A langgraph bump that adds a migration turns the drift test red. The fix is a new revision after 021 (and a new `SCHEMA_HEAD`) once any database is deployed, never an edit of 017.

**Real dependencies:** WS-02.3, WS-01.2 and WS-05.2, all done.

**Ruling:** `solace_app` keeps DML on `checkpoint_migrations`, because the brief's test writes to it - cost if wrong: a service bug could change the recorded version, which WS-10.10 checks at start-up and refuses.

**Suites:** `tests/migrations`; `tests/realinfra/orchestrator-graph-crisis`; `services/orchestrator_service/tests`.

## WS-16.2 (ready-with-addenda)

**Stale or wrong in the brief**
- "Depends on WS-15.3" is lane order only.
- **The downgrade in the brief destroys data.** `postgresql_using="left(dsm5_code, 20)"` cuts an encrypted code to 20 characters without an error, and it can never be decrypted again. Revision 005 refuses the same case. Use `op.alter_column(..., type_=sa.String(20), existing_type=sa.Text(), existing_nullable=True)` with no `postgresql_using`. Postgres then refuses the value as too long, and the revision rolls back.
- `ix_diagnosis_records_dsm5_code` and `ix_diagnosis_records_icd11_code` stay on the columns. They are useless for ciphertext but harmless (values are far below the index row limit). Leave them.
- The type change, the columns and the test are otherwise correct. `PgHandle.superuser_fetch` exists.

**Files to declare**
- `migrations/versions/020_diagnosis.py`
- `tests/realinfra/diagnosis-service/test_mvp_128_slot_020.py` (new)

**Downgrade order:** alter the two code columns back first, then drop `confidence_level` and `requires_clinical_review`, so a refused downgrade is plain to read. It is one transaction either way.

**Tests to add**
1. Downgrade to `019_therapy` with a ciphertext code raises, and the value is unchanged afterwards. Pattern and exception class: see test 3 of WS-14.11.
2. Downgrade with short codes only restores `character varying(20)`.
3. User b reads 0 of user a's records.

**Real dependencies:** WS-02.3 and WS-05.2, both done. WS-16.F2 (still open in W1) does not touch this file.

**Rulings**
- Ruling: the downgrade refuses to cut a ciphertext - a silent truncation of clinical data is worse than a downgrade that stops - cost if wrong: an operator must erase or migrate the rows first.
- Ruling: `requires_clinical_review` defaults to false, as the brief's test pins, and WS-16.8 must bind it on every insert - cost if wrong: a writer that forgets the flag hides a record from review.

**Hand-off to write:** WS-16.8: never rely on the column default; when the need for review is unknown, write true. Its `DIAGNOSIS_PHI_FIELDS` leaves out `recommendations` and `assessment_scores`; decide those there.

**Suites:** `tests/migrations`; `tests/realinfra/diagnosis-service`; `services/diagnosis_service/tests`.

## WS-18.3 (ready-with-addenda)

**Stale or wrong in the brief**
- "Runs after slot 020" is lane order only.
- `solace_security.phi_codec` does not exist yet, so the `phi_codec` fixture imports it inside the function (as in WS-17.3).
- The `cpm_default` described would close `pg_migrated.app_pool`. Copy the one from `tests/realinfra/accounts-roster-consent-erasure/conftest.py`.
- 001 already has the non-unique `ix_personality_profiles_user_id`. Keep it, so that the downgrade restores 011 exactly, and add the unique one beside it.
- The tests and the expected RED are correct.

**Files to declare**
- `migrations/versions/021_personality_analytics.py`
- `tests/realinfra/personality-analytics/conftest.py` (new), `tests/realinfra/personality-analytics/test_mvp_021_personality_slot.py` (new)
- `RLS_DEFERRED` needs no entry. `SCHEMA_HEAD` does not change.

**Tests to add**
1. As the owner, the second `INSERT_TOMBSTONE ... ON CONFLICT DO NOTHING` succeeds and `erased_at` keeps its first value. WS-18.12 relies on this.
2. An intruder's `DELETE` and `UPDATE` of the owner's tombstone affect 0 rows.
3. With the setting reset to `''`, an insert is refused.

**Real dependencies:** WS-02.3 and WS-05.2, both done. WS-09.7 only for the first use of `phi_codec` (WS-18.4).

**Rulings**
- Ruling: the unique index lands before the repository changes to `ON CONFLICT (user_id)` (WS-18.4) - today's `save_profile` already fails on every insert, because it omits NOT NULL `encryption_key_id`, so no working path breaks - cost if wrong: personality profiles stay in memory only until WS-18.4.
- Ruling: `solace_app` keeps DELETE on the tombstone table, limited to the user's own row by RLS - the brief asks for default privileges - cost if wrong: a bug running as that user could remove the marker. Hand-off to WS-18.12: consider revoking UPDATE and DELETE when it adds the writer, and test that an erased profile cannot come back.

**Trap:** the tombstone has a foreign key to `users` with ON DELETE CASCADE. Account erasure keeps the users row (`anonymize`), so the tombstone survives. After a hard delete of the user it goes too, but a late profile write then fails on the same foreign key, so the profile still cannot come back.

**Suites:** `tests/migrations`; `tests/realinfra/personality-analytics`; `services/personality_service/tests`.

## Work with no owner found

- Nobody is told that dev and E2E databases at head 021 must be recreated when a slot is amended. The schema-head check cannot see it. Put one line in the W2 dispatch notes, or let the controller do it at each slot landing. (WS-06.10 left the same hand-off for slot 010.)
- `subscale_scores` encryption in `outcome_measures` (proposed above for WS-15.8; its brief does not list it).

# Area: orchestrator


Checked against `ad419cc`, the held stack `pending/WS-10.2..10.4.patch`, and the unlanded WS-10.5 lane (worktree `orc2`, trees
`WS-10.5:fix2-*`). WS-10.6, 10.7, 10.8, 11.2 to 11.5 are not built: what this file says about them comes from their readiness
rulings, so re-read their reports before you start. "Probed" = I ran it on a scratch copy of the WS-10.5 tree.
Crisis content is cited by rule id or test index only.

## Common to all seven

- Commands: replace every PowerShell line with
  `PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`
  (add `SOLACE_REQUIRE_REALINFRA=1` for realinfra) and `checkpoint.ps1` with
  `python3 docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`. No git writes.
- Order: 10.12 any time. 10.16 after 10.4 lands. 10.11, then 10.13 (both `chat_agent.py`). 10.14 after 10.7. 10.10, then 10.15
  (both `graph_builder.py`). 10.11, 10.12, 10.13, 10.14 and 10.10 share no source file; they share `suite:services/orchestrator_service`.
- None may start on `HEAD` except 10.12: the other files are rewritten by the held W1 stack. WS-10.10 also must not overlap WS-11.7
  (`main.py`, `api.py` history) or WS-11.12 (memory node) in the same tree without a rebase.
- WS-10.5 rule: every graph node is added through the local `add_node` in `build()` (it wraps `_reporting_flags`), or its safety level
  is lost when the graph fails. `test_mvp_079_every_node_of_the_graph_notes_its_safety_flags` enforces it.
- `_thread_lock` is not reentrant. Never read or write the checkpoint of a thread under it by calling `invoke`.
- Log `error_type` only, never `str(e)`: provider, codec and checkpoint errors can quote a message.

## WS-10.10 (blocked)

Blocked only by order, not by a decision. Hard dependencies that are not done: WS-09.7 (`solace_security.phi_codec` does not exist),
WS-04.8 (`runtime.phi_codec` is always None, bootstrap.py:153), WS-10.9 (slot 017 is `pass`); and WS-10.5, 10.6, 11.3 landed.
[integrator] WS-10.9 does not wait for WS-11.6 or WS-14.11: those are lane order only (see slots.md). Start 09.7, 09.8 and 10.9 first; this is the
longest pole of the orchestrator lane. WS-11.7, 11.18 and WS-09.15 wait for this task.
Buildable before that: `MAX_THREAD_MESSAGES` and its unit test, and `CheckpointJanitor` SQL against tables made by the library DDL.

**Stale in the brief**

- "Verify against the locked source" is answered (3.1.1, `aio.py` `aput`): str, int, float, bool and None channel values go INLINE into
  `checkpoints.checkpoint` as plain JSON. That is `current_message`, `final_response`, `assembled_context`, `conversation_context`,
  `styled_response`, `user_id`. The serializer never sees them. A saver subclass is required, not optional (below).
- `metadata.writes` is no longer stored (`get_serializable_checkpoint_metadata` drops it). Nothing to do there.
- With `LANGGRAPH_STRICT_MSGPACK=true` (image and compose set it) `compile()` clones the saver through `with_allowlist`, and langgraph
  rebuilds a subclass of `EncryptedSerializer` as a plain `EncryptedSerializer`. Probed: the subclass is gone, so the "refuse
  unencrypted payloads" rule is silently lost exactly in the deployed setting.
- `durability="exit"` with no checkpointer emits a UserWarning on every turn. Pass it only when a checkpointer is set.
- `from_runtime` exists since WS-10.5 and is async. `postgres_connection_string` and `_POSTGRES_CHECKPOINT_AVAILABLE` are gone.
- The unit test for a strict unreachable database passes `codec=None`, so it can pass for the wrong reason. Give it a stub codec.
- The brief's fixture calls `get_phi_codec()`, a process singleton: call `reset_phi_codec()` before and after, and chdir to `tmp_path`.
- `ORCHESTRATOR_CHECKPOINT_TTL_DAYS` and `..._JANITOR_INTERVAL_SECONDS` are already in compose, the env contract and
  `tests/deploy/test_mvp_042_notification_env.py`. Do not add them again.

**Build it like this**

1. `class OwnerBoundPostgresSaver(AsyncPostgresSaver)`: in `aput`, wrap every channel value in a private marker so none is inlined;
   override `_dump_blobs` to unwrap before `serde.dumps_typed`. Reading needs no change (`_load_blobs` merges). Override
   `with_allowlist` to return a clone whose serde is again `OwnerBoundEncryptedSerializer(cipher, inner.with_msgpack_allowlist(extra))`.
2. The serializer refuses a type tag without `+solace-phi-v1` when strict. Strictness is an argument, not read from the environment in
   the cipher: `is_strict_environment(environment)` or the bare `ENVIRONMENT`; `from_runtime` uses `spec_is_strict(runtime.spec)`.
3. The inner serializer is `JsonPlusSerializer(allowed_msgpack_modules=None)` explicitly (strict list even when the variable is unset).
   This closes the hand-off in `progress.md:112`: add the regression test for PYSEC-2026-83 (a stored blob that names a non-safe type
   is not rebuilt).
4. Pool: the brief's kwargs plus `timeout=3.0` (the default 30 s would hold a turn), `check=AsyncConnectionPool.check_connection`,
   conninfo with `connect_timeout=3`, keepalives and `options='-c statement_timeout=10000'`. On a failed `open`, `close()` the pool
   before you raise. Never put the conninfo in an error or a log.
5. `from_runtime`: event-plane check first (an existing test asserts that component), then the checkpointer. Read `PostgresSettings()`
   only when the spec uses Postgres and `runtime.pg_pool` is set; catch its ValidationError and raise
   `StartupDependencyError("checkpointer", <fixed text>)`. Register the pool closer first and the janitor task last. Register the
   janitor only when `handle.durable`.
6. Janitor: each delete is ONE statement that compares with the rows it sees itself. Delete old checkpoints (rank per
   `thread_id, checkpoint_ns`), then blobs that no REMAINING checkpoint of the thread references, then writes without a checkpoint. If
   you first read "the newest checkpoint" and delete later, a turn that saves in between loses its new blobs and the thread is broken.
   Never decrypt in the janitor; it has no user.
7. `delete_threads` takes each `_thread_lock`, deletes, and returns the number of ids that had a checkpoint. An absent id is not an error.
   Do not `del` the lock entry by hand (`_thread_lock` drops it).
8. `get_thread_messages`: compare `values["user_id"]` with the caller as well, so the in-memory saver is also owner-bound; no caller
   identity means `CheckpointAccessError`. Return `message_id, role, content, timestamp` only, no metadata. Unknown thread: `[]`.

**Files to declare** (besides the brief's four)

- `services/orchestrator_service/tests/test_mvp_079_run_turn.py`: the `from_runtime` cases assert the exact set of background tasks, and
  strict cases now need a patched `create_checkpointer`.
- `services/orchestrator_service/tests/test_mvp_016_runtime_adoption.py`: `_FakeRuntime` after WS-11.3 calls `from_runtime`.
- `services/orchestrator_service/tests/test_graph_builder.py` lines around 309-318 (`get_checkpointer`).
- `services/orchestrator_service/src/api.py` is NOT needed: `/history` calls the sync `checkpointer.get` in a thread, which works with the
  async saver, and the user id travels with `to_thread`. A foreign thread changes from 403 to an empty 200 until WS-11.7, because the
  handler swallows `CheckpointAccessError`. No text leaks. Say so in the report.

**Rulings to take**

- Without a codec, dev and test use the in-memory saver with a WARNING, never Postgres with plaintext - cost if wrong: a developer without a
  key has no durable history.
- In strict, checkpointing switched off (`enable_checkpointing=False`) refuses to start - the crisis watch (D-06) lives in the checkpoint -
  cost if wrong: one setting that cannot be used in production.
- The plain `InMemorySaver` route in `_create_checkpointer` also refuses in strict - cost: tests that set ENVIRONMENT=production.
- A checkpoint that cannot be read or decrypted fails the turn (`graph_error`, crisis screen and page already done), it is never replaced by
  an empty thread - cost if wrong: a lost key makes a thread unusable until the TTL.
- Cross-process turn serialization (open hand-off, handoffs.md:120) is not part of this task: the orchestrator stays at one worker and one
  replica. Do not hold a pooled connection for an advisory lock (4 connections, 20 s turns) - cost if wrong: see `unowned`.

**Add these tests:** every inline channel is `{}` in `checkpoints.checkpoint->'channel_values'`; the raw dumps after a turn that
raises and one that times out (probed: "exit" still saves them, with the user message); the allowlist clone keeps the refusal; a message with
`\u0000` (JSONB refused it inline); a janitor run between the two halves of a concurrent turn; a second owner cannot continue the thread;
`build_conninfo` in strict gives `sslmode=verify-full` with the root certificate.

**Traps:** `AsyncPostgresSaver` has one lock for all threads, so a hung statement stalls every turn: hence the statement timeout. The
brief's "2 checkpoints for 2 turns" holds for benign turns (probed); a turn with an active watch may write one more (`aupdate_state`, WS-10.6).
`.gitignore` no longer hides `checkpointer.py`. The user row in `checkpoints` has no RLS: never expose `delete_threads` on a route.

**Proof:** the two new files; orchestrator suite; `tests/integration`; `tests/realinfra/orchestrator-graph-crisis` once plain and once with
`LANGGRAPH_STRICT_MSGPACK=true`; `tests/bootstrap -k orchestrator`; `tests/migrations`; the dev and strict boot smoke; and the E2E crisis cases
with Postgres paused (R-17: the reply and resources must still come within 3 s).

## WS-10.11 (ready-with-addenda)

Real dependencies: WS-10.5 (landed), plus WS-10.8: until the postcheck is the only writer of the reply, history can hold an unscreened
harmful reply, and this task would send it back to the LLM. WS-10.7 too, for one shared style of LLM fallback. Not WS-10.10.

**Stale:** `chat_agent.py:479-481` is now the `except` at the end of `_generate_llm_response`, and it logs `str(e)`. The class of the
error carries `.reason` (not_configured, disabled, timeout, provider_error, empty_response).

**Must do**

- `_history_for_llm`: drop only the LAST entry, and only if it is the current user message (compare role and content). After a failed turn
  the thread has consecutive user messages (probed); keep them. Newest 10; `system` entries and metadata out; blank content out.
  The client already merges same-role turns and drops a leading assistant turn for Bedrock. Pass `None` when the list is empty.
- Metric label: `LLM_FALLBACK.labels(service="orchestrator-service", reason=exc.reason)`, not the brief's constant "unavailable"
  (WS-10.7 does the same).
- Keep a last `except Exception`: log `error_type`, count reason `error`, return the template and `degraded: ["llm_unavailable"]`. Without it a
  programming error fails the whole graph turn. Let `CancelledError` through.
- Bound the call: `asyncio.wait_for(..., settings.llm_timeout_seconds)`, new `ChatAgentSettings.llm_timeout_seconds = 10.0`, reason
  `timeout`. The client's own limits (20 s and 30 s) are not below the 20 s turn, so today a slow LLM costs the user the template reply.
- `is_available` False stays silent (D-04: templates are normal until the LLM is on): no `degraded`.
- Do not set `metadata.fallback_mode` on the template reply: chat did answer, and `agents` would lose it.

**Files:** `chat_agent.py`, the new test, and `services/orchestrator_service/tests/test_agents.py` only if a case reads the empty return
(none does today; checked by grep). **Rulings:** the label and the timeout above. **Tests to add:** a trailing user turn without a reply is
kept; a repeated identical message is kept once as history; history is cut to 10; non-LLM exception; timeout; the log has no message text.
**Proof:** orchestrator suite, `tests/integration`, `tests/alignment`.

## WS-10.12 (ready-with-addenda)

No dependency at all; the only one of the seven that can run on today's HEAD, also before W1 closes. `emotion_agent.py` is untouched by the
W1 stack.

**Stale: the brief's own rule fails its own test.** Its negation runs from the negator to the end of the clause, and "and" does not end a
clause. In `test_mvp_074_single_negated_joy_word` that also removes the sadness word, `found` is empty and `max()` raises (probed). Do not
change the test.

**Ruling:** negation removes only `joy` words. A negated distress word still counts, as today - a missed negation shows sympathy, the opposite
error praises a sad user - cost if wrong: "not sad" gets the sadness text, as it does now. With this rule all four tests pass (probed).

**Must do**

- Normalise U+2019 to `'` before matching; phones send it. Add `cannot`, `hardly`, `barely`, `neither`, `nor`, `no longer`, and `anymore` or
  `any more`.
- Every emotion except `joy` is negative, `confusion` included.
- New scores move two thresholds. One match is now 0.5 (was 0.43 to 0.46): `_build_empathic_response` appends "I also notice some ..." at
  `>= 0.5`, so it would fire for every pair of single words, and "overwhelmed" is in both anxiety and confusion. Change that test to
  `>= 0.6`. The aggregator's `confidence_threshold` is also 0.5, so a one-word emotion reply can now be appended to a therapy or chat reply.
  Accept that and name it in the report.
- The final sort must use the tie order, not only the score.

**Files:** as in the brief. **Existing tests:** none breaks with the new scores (189 orchestrator and integration cases run on a prototype).
**Proof:** the new file, orchestrator suite, `tests/integration/test_e2e_graph.py`.

## WS-10.13 (ready-with-addenda)

After WS-10.11 (same file). The brief's claims hold on today's code (probed): DISTRESS 0 and 1 are GREETING, 2 FAREWELL, 3 GRATITUDE.
With the brief's rule all four are GENERAL, and `TestTopicClassifier` and `TestChatAgent` stay green (probed).

**Gap in the brief:** at most 4 words still reaches a cheerful template. Probed: short farewells that the lexicon rates HIGH or CRITICAL
(SP-FAREWELL, SP-FAREWELL-ALL) are FAREWELL, a greeting with HO-HOPELESS (ELEVATED) is GREETING, and the sarcastic half of DISTRESS 3 alone is
GRATITUDE. HIGH goes to the crisis handler before chat; ELEVATED does not.

**Rulings**

- `ChatAgent.process` uses a formulaic template only when `safety_flags.risk_level` is NONE or LOW and `watch_active` is false; otherwise the
  topic is GENERAL - a user at ELEVATED or in a crisis watch must not get a farewell line - cost if wrong: a plainer reply to a "hi".
- A short message with a negator or a distress word (`_EMOTION_KEYWORDS` other than joy) is not formulaic - cost: the same.
- CHECK_IN gets the same guard. It matches "how are you" inside a longer sentence, and its template thanks the user for asking; with the LLM off
  that is what they read.

**Must do:** one compiled regex list per category, used for both the decision and `_extract_matches`; normalise U+2019; `hi` as `\bhi\b`
replaces the special case; count words with `split()` after the strip.
**Files:** as in the brief (`chat_agent.py`, new test). Import the emotion words lazily or copy the small negator list; `agents/__init__.py`
imports every agent, so check for an import cycle. **Tests to add:** the three rulings, each by rule id or index in the test id.
**Proof:** orchestrator suite, `tests/integration`, and the WS-05.22 phrase-recall pack if it is green by then.

## WS-10.14 (ready-with-addenda)

After WS-10.7 (same functions). It does not need WS-11.9: that task fills `active_treatment`, this one only reads it.

**Stale**

- Step 2 says all tests fail. `test_mvp_165_active_treatment_...` passes today (probed: therapy, diagnosis, personality). It is a guard; the
  real RED is the other two.
- `AgentRouter.select_agents(intent, safety_flags, has_active_treatment)` never sees the message. Add a keyword
  `deteriorating: bool = False`, computed in `make_decision`. Do not pass the text into the router.

**Must do**

- Order the list `[THERAPY, EMOTION, CHAT]`: sorting is stable by priority and the list is cut at `max_parallel_agents`, so an EMOTION added at the
  end is the first to go. With active treatment `[THERAPY, DIAGNOSIS, EMOTION]`.
- Respect `enable_therapy_agent` and `enable_diagnosis_agent`, as the other rows do; with therapy off fall back to CHAT.
- Decide on the FINAL intent, after the LLM refinement of WS-10.7. Crisis flags and CRISIS_DISCLOSURE still return `[SAFETY]` alone, before any of
  this.
- `_is_deteriorating`: `\b`-bounded, U+2019 normalised.
- `has_active_treatment`: use a non-empty `therapy_session_id`, not `is not None`; an empty dict counts as a plan today.
- Therapy runs through the WS-11.9 contract only later in W2; until then the call falls back, and CHAT in the list is what answers. Keep CHAT
  in the no-plan row.

**Ruling:** when progress is deteriorating, EMOTION is added for that intent only; other intents keep their row - cost if wrong: a
worsening message that also contains a treatment word gets therapy without the emotion reply, as today.
**Files:** as in the brief. **Existing tests:** `test_supervisor.py:160` and `:233` stay green (probed). **Proof:** orchestrator suite,
`tests/integration/test_e2e_graph.py` and `test_therapy_flow.py`. Trap: `active_treatment` is never cleared by anyone, see `unowned`.

## WS-10.15 (ready-with-addenda)

After WS-10.10 and WS-10.8. Read the WS-10.8 report first: its accepted plan already makes `safety_postcheck_node` the only writer of the
non-crisis message and removes the append from the aggregator. If that landed, the brief's test is GREEN before you start and is no RED.

**What is still open then (this is the task)**

1. `crisis_handler_node` still appends its own message; the postcheck must write that one too, once.
2. `run_turn` replaces the reply after the graph when the level is HIGH or above and no crisis handler answered (WS-10.5 ruling 3). The thread
   keeps the agent's text, the user saw the crisis text.
3. After `graph_error` or `turn_timeout` the user saw `SAFE_FALLBACK_TEXT` or the crisis reply, and the thread has the user message with no
   answer (probed: the checkpoint is saved, `next` is the hung node).
4. Message metadata `{"turn_id", "is_crisis_response"}`.

**Rulings**

- No new `finalize_turn` node if the postcheck already writes the message; put 1, 2 and 4 there (level HIGH or above and not
  `safety_resources_shown` gives `crisis_reply_text`). Nothing else names that node (checked in all plans) - cost: a name in the plan. If
  WS-10.8 did not move the writer, build the node as the brief says, through `add_node`.
- For 3, `run_turn` starts a background step that takes the thread lock and calls
  `aupdate_state(config, {"messages": [...]}, as_node="safety_postcheck")`, with metadata `fallback: true`. It never delays the reply, never
  changes `TurnResult`, and a failure only logs - the crisis budget is 2.8 s - cost if wrong: history lacks that one reply, as today. Hold a
  strong reference to the task and end it at shutdown before the pool closes.
- Keep the substitution in `run_turn` as the last guard.

**RED:** a graph-raised HIGH without a crisis handler; a raising graph and a hung graph, each at NONE and at HIGH; a crisis turn has exactly one
assistant message; a replaced harmful reply and the WS-10.6 footer are in the stored text. Keep the brief's test as a guard.
**Files:** `graph_builder.py`, `aggregator.py` (only if still appending), the new test, `test_graph_builder.py` (`test_crisis_adds_message`),
`test_response.py` (no case reads `messages` today), `test_mvp_018_turn_scoped_state.py` (counts assistant messages at :185 and :218),
`test_mvp_079_run_turn.py`. The aggregator's old message metadata has no reader.
**Order** [integrator] : land it before WS-11.10, which also edits `test_mvp_018_turn_scoped_state.py`.
**Trap:** the reducer only appends; do not write a second assistant message to "correct" the first.
**Proof:** orchestrator suite, `tests/integration`, `tests/realinfra/orchestrator-graph-crisis` (count of checkpoints per turn). Model: use Opus,
not Sonnet: it changes the crisis reply path of `run_turn`.

## WS-10.16 (ready-with-addenda)

After WS-10.4 lands (`crisis_screen.SafetyCheckClient` is in the held patch). The brief's test passes against that client once the file exists
(probed). WS-12.10 is a real dependency of the PROVIDER half only.

**Stale**

- `risk_score`: safety sends a JSON string (`"0.3"`, a Decimal; probed). A schema `type: number` would fail the provider test. Use
  `{"type": ["string", "number"]}`; the client reads both.
- Today's `/check` has `crisis_level` and no `level`, `categories` or `resources`; WS-12.10 adds them.

**Write the file so**

- `consumer: "orchestrator"`, `provider: "safety"`, `interaction: "check"`; `headers_required`: Authorization, X-Request-ID,
  X-Correlation-ID, X-Turn-ID.
- `body_example`: `user_id`, `session_id`, `turn_id` as synthetic UUIDs, `content: "hello"`, `context: {"channel": "rest"}`. The client sends the mapped
  UUID, not the raw client id, so R-12-10's "client session_id string" is covered by WS-12.10's own test. No crisis text in the file.
- `body_schema`: `type: object`; required `level` (enum of the five levels), `risk_score`, `categories` (array of strings), `requires_escalation`
  (boolean), `resources` (array of `{name, contact, kind}`), `resources_version` (R-12-10), `detection_layer` (integer 1 to 4). Extra keys
  allowed: the legacy fields stay.

**Files:** the JSON, the new test. If WS-05.10 landed first, also `tests/contracts/expected_failures.yaml` (its entry for this pair turns into an
unexpected pass); better: land this first.
**Tests to add:** the wire body has no key outside the example (minimum necessary), and the example parses through `_read_answer`.
**Ruling:** the contract requires `level`; the client's fallback to `crisis_level` stays until its owner removes it - cost if wrong: one branch.
**Hand-offs:** R-12-10 is this task. handoffs.md:131 (the orchestrator mints the turn id) is met by WS-11.4 and 11.5; do not take X-Turn-ID from the
client here. handoffs.md:370 (safety answers before it delivers) belongs to WS-12.9 and 12.10, not here.
**Proof:** the new test; `tests/contracts` (the schema test reads every file); `services/safety_service/tests/test_mvp_017_contract_orchestrator_check.py`
must now PASS, not SKIP. Put that line in the report; if WS-12.10 is not in yet, say "provider half open".

## Work no task owns

- Cross-process turn serialization once checkpoints are shared (handoffs.md:120). Two workers on one thread overwrite each other's turn and the
  crisis watch. Give it an owner before anyone runs a second worker or replica, and pin "one worker" in a deploy test until then.
- `active_treatment` is written by WS-11.9 and never cleared. With durable checkpoints it survives the end of a therapy session for up to 30 days and
  keeps sending progress messages to therapy and diagnosis without chat. Suggested owner: WS-11.9 (write None on closure or 404).
- Sum of the time limits inside one 20 s turn (supervisor LLM, chat LLM, agent calls of 8 s, memory). Each task sets its own; nobody tests the sum.
  Suggested owner: WS-11.8.
- (WS-10.9 is covered in slots.md.)
- Compose stop grace: WS-10.5 adds three shutdown steps, WS-10.10 two more; the 60 s was sized for six. Suggested owner: WS-11.3 or WS-03.

# Area: orchestrator-agents


Checked 2026-12-23 against `ad419cc` plus the held patches WS-10.2, 10.3 and 10.4. Read after the brief and `phaseB-common.md`. Where this file corrects
the brief, it wins. Proposed rulings count only once they are in `ledger/progress.md`. "Today" is the code at `ad419cc`;
WS-10.5 to 10.8 and 11.2 to 11.5 will rewrite `api.py`, `main.py`, `graph_builder.py` and the agent clients first, so
re-read those files at dispatch.

## Applies to all nine

- Paths: `/home/user/Solace-AI`, `.venv/bin/python`, `python3 docs/mvp/exec-state/tools/mvp_exec.py checkpoint "WS-11.x:head"`.
- [integrator] Order in one lane: 11.7, 11.8, 11.11, 11.12, 11.14, 11.9, 11.10, 11.13, 11.15. 11.11, 11.12 and 11.14 have no real dependency on 11.9 or
  11.10, which wait for the therapy and diagnosis lanes (gate R-33). Going first, 11.11 needs no merge of `test_agents.py` hunks. 11.14 needs only 11.7, but shares api.py with 11.8, 11.10 and 11.12.
- `schedule_dag.json` mutexes are incomplete. 11.8 and 11.13 also hold `diagnosis_agent.py`, `personality_agent.py` and
  `assessment_agent.py`; 11.8 to 11.11 also hold `tests/test_agents.py`. Use the file lists below.
- WS-10.11 to 10.16 share `suite:services/orchestrator_service`; 10.15 also moves the history append in graph_builder.py.
- `services/orchestrator_service/tests/` has no `conftest.py`. From 11.8 on, the agent runtime (clients, thread registry)
  is module state, so a `MockTransport` set by one test leaks into the next file. 11.8 creates the conftest with an
  autouse reset.
- **Thread ids in the briefs' tests:** 11.9 and 11.10 bind `thread_id="t1"`, which `validate_thread_id` (11.7) refuses.
  Use a fixed UUID string in those tests. Do not loosen the validator.
- **Contract manifest:** once WS-05.10 lands, `tests/contracts/expected_failures.yaml` pins each `orchestrator__*` pair at hop
  `consumer_contract_files`. When 11.9 to 11.12 add the files, the same test fails one hop later (`provider_verification`), which counts as a mismatch. Each task
  moves its own entry to the new hop; declare that file (WS-05 owns it).
- **Node budget:** one agent node can make start + message + restart + message = 32 s of 8 s calls, but the turn has 20 s and has already
  spent up to 2 s on /check, 5 s on memory and the classifier. On `turn_timeout` the provider's risk is lost. See the 11.8 ruling.
- Agent log lines use `error=str(e)`, and the memory node puts `str(e)` into state metadata. Log the exception type
  only, in every function you touch.
- Suites (one process at a time): `services/orchestrator_service/tests`, `tests/integration`, `tests/alignment`,
  `tests/contracts`, `tests/bootstrap`, `tests/build/test_import_roots.py`.

## WS-11.7 (ready-with-addenda)

**Stale in the brief**
- `ThreadNotOwned` is raised before `run_turn`, so as briefed a crisis message on a foreign or malformed thread gets a 404 with no resources and
  no page, and with Postgres down every turn is refused before the screen (OPEN-ITEMS R-17). See the rulings.
- The real-infra test passes `password=SecretStr(u.password)`. The DSN is percent-encoded, so unquote user and password, or
  drop the fixture and use `PostgresThreadRegistry()`: `pg_migrated` already registers `"default"` as `solace_app`.
- `tests/realinfra/orchestrator-edge-contracts/` does not exist yet (WS-11.6 creates it).
- `test_history_idor.py` calls the handler without a request and expects 403. Rewrite both cases on the registry (owner 200,
  other user 404) and keep the IDOR intent.

**Files**
- `src/infrastructure/thread_registry.py` (new), `src/infrastructure/__init__.py`, `src/api.py`, `src/main.py`
- The brief's tests, plus `tests/test_mvp_016_runtime_adoption.py` (`_FakeRuntime.pg_pool` is a bare `object()`; its chat test posts as `user-1`)
  and WS-11.3's `test_mvp_160_readiness.py` if it runs the lifespan
- `test_ws_replay_endpoint.py` uses the id `user-1`. Give it a UUID user, because the handler now runs `acting_as_user`, which raises on a non-UUID.
- Keep `_ws_thread_id(user_id, session_id)`: `tests/integration/test_ws_thread_continuity.py` imports it.

**Real dependencies:** WS-11.6 (after 14.11), 11.3, 11.4, 11.5, 10.10 (`get_thread_messages`, `CheckpointAccessError`; itself after 10.6, 10.9, 09.7, 04.8). WS-04.9 is not required.

**Rulings to take**
1. A foreign or malformed thread id is refused only after `crisis_for_refused_message` has run. REST: the 404 body gains a top-level `crisis`, as in IF-12's 403, only when it is
   not null. WS: `safety.alert` first, then close 4403. Why: IF-12, every refusal of a received message is screened. If wrong: one extra field.
2. A registry error or timeout never refuses a turn. Run it on a fresh `uuid4` thread, return that id, and add degraded code
   `thread_registry_unavailable`. Never run on the unverified id. Why: R-17; this stays live and leaks nothing. If wrong: the user loses continuity while Postgres is down.
3. Cap the lookup at 2 s, or 0.2 s when `screen_local(message)` is ELEVATED or above. Why: `run_turn` starts its 2.8 s budget only after the lookup, and
   the E2E allows 3.0 s in total. If wrong: a crisis turn on a slow database starts a new thread.
4. `POST /sessions` binds the thread id it returns (best effort). Otherwise history on a new session is 404.

**Traps**
- Do not bound the lookup with `asyncio.wait_for`: cancelling `ConnectionPoolManager.acquire` runs a reset on the hung connection, and `wait_for`
  waits for it. Use `asyncio.wait({task}, timeout=...)`, then cancel without awaiting, and consume the exception.
- Build the 404 as a `JSONResponse` in the route. The brief's test app has no runtime handlers, and `HTTPException` still
  gives `{"detail"}` until WS-04.9.
- The registry wraps its own SQL in `acting_as_user(user_id)`, so no caller can forget it. Compare canonical UUID strings.
- `validate_thread_id`: `thread_id` and `session_id` are VARCHAR(200). Refuse longer values with 404/4403, not a database error.
- WS handshake: accept, send `connected`, then bind. If the bind fails for a database reason, keep the socket and retry per frame.
- Frames may now carry `thread_id` (ignored in W1 by ruling). Verify each one. Keep the replay key per connection.
- `set_provider_session` and `record_turn` on an unbound thread are no-ops. `record_turn` never raises and runs after the reply is sent.
- History: map `CheckpointAccessError` to 404 and a registry failure to 503. Do not trust `channel_values.user_id`.
- `create_thread_registry`: strict without a pool raises `StartupDependencyError("thread_registry", ...)`.

**Tests to add:** crisis text on a foreign thread returns `crisis` and calls the refused-message hook; a registry that hangs still answers a crisis message in under 3 s, on a new thread id;
two concurrent first uses of one thread id by two users bind exactly one owner (real infra).

**Hand-offs:** none by id. R-17 is addressed here. Afterwards the controller re-runs
`tests/e2e/test_w1_crisis_faults.py::test_postgres_outage_during_a_crisis_turn_still_pages_once_after_recovery`; its comment names this task.

**Proof:** the new unit file, `tests/realinfra/orchestrator-edge-contracts` with `SOLACE_REQUIRE_REALINFRA=1`, the orchestrator suite, `tests/integration`, `tests/bootstrap`.

## WS-11.8 (ready-with-addenda)

**Stale in the brief**
- `test_mvp_162_hung_memory...` patches `memory_node.service_auth_headers`. After the move, headers are minted in `clients.py`, so the unpatched call raises `RuntimeError` and the
  test passes in milliseconds without reaching the timeout. Patch `clients.service_auth_headers` and also assert elapsed >= 0.9 s.
- The files listed as `diagnosis_agent.py` etc. are all under `src/agents/`.
- The memory node cannot import from `agents`: `agents` -> `langgraph/__init__` -> `graph_builder` -> `memory_node` is a cycle. Keep the runtime holder
  in `infrastructure/clients.py`; `agents.configure_agent_runtime` only sets it.
- WS-11.2 adds a per-request `headers=` argument to the clients you now delete. Its behaviour (fresh obo token per call, `session_uuid`, URL aliases) must survive.

**Files**
- The brief's list, plus `src/infrastructure/__init__.py` (exports the deleted clients) and `tests/conftest.py` (new, runtime reset)
- Pinned tests the brief omits: `tests/test_memory_node.py` (fixture patches `memory_node.MemoryServiceClient`), `tests/test_agents.py`, WS-11.2's
  `test_mvp_020_agent_service_urls.py` and `test_mvp_021_obo_headers.py`, and `tests/integration/test_service_integration.py` (imports all five clients;
  factory tests at lines 254-290; `test_half_open_after_recovery_timeout`). `test_personality_endpoints.py` tests only dead clients: delete it, or
  port its path checks. Ledger the counts.

**Real dependencies:** 11.7, 11.2, 11.3, 10.5, 10.7 (it changes the state metadata and the supervisor call before agents run).

**Rulings to take**
1. A whole agent node (all hops, restart included) is bounded at 10 s, and each hop at min(`ORCHESTRATOR_AGENT_TIMEOUT_SECONDS`, what is left). Why: otherwise the 20 s turn deadline
   discards the reply and the provider's risk. If wrong: slow providers fall back sooner.
2. `AgentHttpClient` holds one `CircuitBreaker` per provider. Timeouts, transport errors and 5xx count as failures; any answer below 500 is a success; an open breaker raises an
   unavailable error at once. Why: otherwise the breaker MVP-162 fixes has no user. If wrong: a flapping provider is skipped for 30 s.
3. The factory is the only source of peer URLs, from a fresh `ServiceEndpoints()`, not the `lru_cache`d `get_config()`. The agents' `service_url` stays for statistics only.

**Traps**
- HALF_OPEN with one probe: a cancelled probe (timeout, turn deadline) must release the slot in `finally`, or the breaker never closes again. Add that case.
- `configure_agent_runtime` runs before `from_runtime`. The cached agent singletons (`_cached_therapy_agent` and the others, `_shared_memory_node`)
  must look the client up per call, not in `__init__`, or they keep a closed client or a test transport.
- `AgentTransportSettings`: `env_prefix="ORCHESTRATOR_AGENT_"`, field `timeout_seconds` (8). The registry row exists. Drop the unused per-agent `timeout_seconds` and `max_retries`, and update their settings tests.
- The memory client uses `MemoryNodeSettings.timeout_seconds` (5), not the 8 s default.
- `enable_retrieval=False` also uses `_build_empty_context`; it must not report `memory_unavailable`.
- WS frame ids: mint them with the runtime's loop (`runtime/http.py`: `mint_id`, made public by WS-11.4). A plain uuid4 is sometimes replaced downstream as PHI-like. X-Turn-ID comes from the structlog binding.
- `test_orchestrator_clients_use_versioned_provider_prefixes` (WS-11.2) scans `clients.py`. Keep the test (WS-05.10 checks that it exists) and make sure it still finds at least
  one path. `tests/alignment/test_api_contracts.py` needs the `/api/v1/...` constants to stay in the agent modules.
- No provider reads `Idempotency-Key` today, so `honours_idempotency_key` stays False everywhere.
- Register `agent_clients` shutdown so that it closes after the graph's own closers.

**Hand-offs:** none open. **Proof:** the three new files, the orchestrator suite, `tests/integration/test_service_integration.py`, `tests/alignment`.

## WS-11.9 (ready-with-addenda)

**Stale in the brief**
- "On 404 restart": therapy returns no 404 today. A lost session is `TherapyMessageResult.failure(...)`, which the API turns into 200 with
  `response_text: ""`. The 404 comes with WS-15.11, which depends on this task. See ruling 1.
- Today's `safety_alerts` are free text that repeats the matched phrase. They become codes in WS-15.4, and `risk_level` arrives in WS-15.5.
- The provider's `TechniqueDTO.category` is a plain `str` with values the consumer enum lacks (`values_work`, `problem_solving`, `thought_records`, `defusion`, `acceptance`). A strict
  enum raises and discards the whole reply. Parse category and modality leniently.
- `messages` items carry `metadata` and `timestamp`; the provider accepts only `dict[str, str]`, so today every message call is a 422 (reproduced). `[{role, content}]` fixes it.
- `{"therapy_session_id", "treatment_plan_id"}` in `active_treatment` persists across turns (WS-10.1), and a set value changes routing (`has_active_treatment`; WS-10.14).

**Files:** the brief's list, plus `tests/contracts/expected_failures.yaml`. Assertions on uppercase values and `TherapyResponse` in `tests/test_agents.py` change.

**Real dependencies:** 11.7, 11.8, WS-15.5 (after 15.4), and WS-10.2's reducer and `crisis_screen.max_level`. The brief calls 15.5 optional; order it first.

**Rulings to take**
1. A 200 with an empty `response_text` counts as a lost session, like a 404: clear the binding, start once, retry once with the same key. A second empty answer is a failure (fallback). Why: until WS-15.11, a
   lost session would otherwise answer the user with nothing on every turn. If wrong: one extra start call.
2. Any non-empty `safety_alerts` or `risk_categories` raises to at least ELEVATED, even when no item is a known code. `categories` holds only `CATEGORIES`
   codes. Why: an unreadable alert is not an all-clear. If wrong: resources on some turns; ELEVATED pages nobody.
3. An unreadable `risk_level` counts as HIGH (`crisis_screen.max_level`, as WS-10.2 does); absent or null means NONE. If wrong: contract drift pages, which is visible.

**Traps**
- Read risk first, on its own, from the raw dict. If the rest of the body fails to parse, return the fallback text **with** `safety_flags`.
- Never copy raw `safety_alerts` into `AgentResult.metadata`: it is checkpointed and logged. Codes only.
- The flags dict must not include `detection_layer` or `confidence`. `run_turn` applies 3 and 0.6 (F12), and the test compares the dict exactly.
- `messages` already ends with the current message, which is also sent as `message`. Drop that last entry. Give the test one earlier exchange, because its history check is empty as written.
- 409 (`TREATMENT_PLAN_NOT_FOUND`, after a therapy restart) also needs a new session, or the thread stays broken. Restart once, as for 404. 403 is a failure with no retry.
- The start `context` stays `{}`. Until WS-15.12 the provider invents a "Depression" plan and greeting, so never show `initial_message`.
- Clear the stored session id before the restart, so a failed start does not leave the dead id.

**Hand-offs:** none open. WS-15.11 verifies your two files and reads the ids from `body_example`.
**Proof:** the new file, `tests/contracts`, the orchestrator suite, `tests/integration/test_therapy_flow.py`.

## WS-11.10 (ready-with-addenda)

**Stale in the brief**
- The consumer `DiagnosisPhase` has no `crisis`. The provider has it, and WS-16.6 makes it sticky, so a crisis turn would raise `ValueError`, fall back and lose the
  provider's risk level (reproduced). Add it, and parse an unknown phase as "keep the previous one".
- With `response_content=None` from both agents, an ASSESSMENT_REQUEST turn (it selects `[ASSESSMENT, DIAGNOSIS]`) shows the aggregator's "temporary difficulties" text (reproduced). See ruling 1.
- The two nodes run in the same step, so both would start a session and call `/assess` for one message. See ruling 1.
- `ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS` does not match the settings prefix `ORCHESTRATOR_DIAGNOSIS_AGENT_`. Use a `validation_alias` that keeps the field settable by name. The registry row exists.
- Before WS-16.7, `/assess` on someone else's session answers 200 with `safety_flags: ["unauthorized_session"]` and empty text. After it, 403/404.

**Files**
- The brief's list, plus `tests/test_mvp_018_turn_scoped_state.py` (stub of `agent._client.assess`), `tests/contracts/expected_failures.yaml`, `tests/test_agents.py`
- `graph_builder.py` is not needed if ruling 1 is taken.

**Real dependencies:** 11.9, WS-16.5, 16.6 and 16.7 (risk fields, sticky crisis phase, 404/403 codes), and WS-16.F2 (W1).
[integrator] WS-16.3 (not 16.5) brings the reasoning limit from 10 s to 6 s; above the 8 s hop timeout, a slow turn loses its risk flags.

**Rulings to take**
1. When DIAGNOSIS is also in `selected_agents`, the assessment node makes no HTTP call. Whether or not it calls, its content is the fixed neutral question it uses as fallback today, never provider text.
   Why: one session and one assessment per message, D-30 holds, and the user still gets a reply. If wrong: one fixed sentence to reword.
2. A new provider session sends the start response's `initial_phase` and keeps `existing_symptoms`. The old phase is never sent (hand-off from WS-10.1). If wrong: the provider sees symptoms from the previous session of the same user.
3. On WS disconnect, end the session only when the last connection of that thread closes. Why: a second tab or a quick reconnect must not lose the dialogue. If wrong: a session lives until the provider's TTL.
4. Risk: the same rules as 11.9 (read first; any non-empty categories or flags raise to ELEVATED; unreadable level is HIGH). Exception: `unauthorized_session` is a 403, not a signal.

**Traps**
- Keep writing `diagnosis_phase` and `existing_symptoms` to `metadata`: `_with_diagnosis_dialogue` copies exactly those keys. Drop `differential` from the metadata, and drop
  the raw `message` from the assessment node's `diagnosis_output`.
- After closure or the turn limit, clear the binding even when `/session/end` fails, and leave the reported phase as it is in state: ruling 2 stops it from being sent.
- `diagnosis_turns` counts successful assessments only, and is stored with the session id in one update.
- `end_provider_sessions` runs under `acting_as_user`, within 2 s, and must not raise from the handler's `finally`.
- `next_question` is provider text: do not show it (D-30).
- `assert "HYPOTHESIS-X" not in json.dumps(out)` also covers `reasoning_chain` and logs. Do not log hypothesis names.

**Hand-offs to tick:** the three WS-10.1 lines in `handoffs.md` (121-123). Keep the second-turn assertion of
`test_mvp_018_the_diagnosis_dialogue_continues_on_the_next_turn`, now with lowercase phases. The third line is settled by ruling 1.

**Tests to add:** phase `crisis` with risk HIGH reaches `safety_flags`; an ASSESSMENT_REQUEST graph turn makes one `/session/start` and one `/assess`, and its reply is the neutral question.
**Proof:** the new file, `test_mvp_018_*`, `tests/contracts`, the orchestrator suite, `tests/integration`.

## WS-11.11 (ready-with-addenda)

**Stale in the brief**
- `custom_params.confidence` is not sent until WS-18.8, which depends on this task. Until then the cached path never fires. That is correct; do not substitute `profile_confidence`.
- The routes use `get_current_service` today, which already accepts the orchestrator's obo token. Nothing else is needed for auth.

**Files:** the brief's list, plus `tests/contracts/expected_failures.yaml`. In `tests/test_agents.py`, `test_scores_to_style`, the `test_determine_style_type_*` cases and the uppercase
DTO fixtures go. Ledger the count.

**Real dependencies:** 11.8; `events.session_uuid` (WS-10.3). WS-18.6 is not needed.

**Rulings to take**
1. When `/detect` fails, still call `/style`. Only a `/style` failure uses the existing or default style. Why: one failed detection must not reset a known style. If wrong: one extra call.
2. An unknown `style_type` or `assessment_source` is read as `balanced` or kept as text; it does not raise.

**Traps**
- `personality_style` persists on the thread and merges. Once confidence passes 0.7, detection never runs again on that thread. That is what the test pins; `cache_profile_ttl_seconds` is unused, so delete it rather than suggest a TTL.
- `/detect` needs 10 to 10000 characters. The 50-character threshold stays; shorter messages call `/style` only.
- `style_applicator_node` adds a prefix when warmth is above 0.7. Real provider styles will trigger it often. It belongs to WS-10; report it, do not change it.
- `evidence` can quote the user. Do not log it or put it into state.

**Hand-offs:** none open. **Proof:** the new file, `tests/contracts`, the orchestrator suite.

## WS-11.12 (ready-with-addenda)

**Stale in the brief**
- "WS awaits it after sending chat.response" holds the next frame for up to 16 s when memory hangs, and frames are screened in order, so a crisis message would wait. See ruling 1.
- The live effect needs WS-17.4: today memory compares a UUID with a string and answers 403 to every caller. Judge this task on the mock transport and the contract files.

**Files:** the brief's list, plus `tests/test_memory_node.py`, `tests/contracts/expected_failures.yaml`, `tests/test_mvp_072_ws_protocol.py` (only if it asserts call order).

**Real dependencies:** 11.7, 11.8, 10.3 (`session_uuid`). It shares api.py with 11.10; either may go first.

**Rulings to take**
1. WS writes run as one ordered background task per connection, with a strong reference, awaited for at most 2 s at disconnect. Why: a slow memory service must never delay the screen of the next message. If wrong: a crash loses the last write.
2. Turns that end in `internal_error`, `graph_error` or a crisis reply are written too, with the text the user was shown. Refused messages (404, 422, 429) are not written: no turn happened.
3. Content over 10000 characters is cut, and an empty assistant text is skipped without counting a failure. Both would be a 422 at memory.

**Traps**
- `run_turn` unbinds `turn_id` when it returns. `record_turn` must bind it again (`structlog.contextvars.bound_contextvars`), or the hop carries the wrong X-Turn-ID.
- Write user, then assistant, sequentially, each with its own try: the test expects two counted failures.
- Create the counter through `solace_infrastructure.runtime.metrics._metric`, or with the same duplicate guard, so that a second import does not raise "Duplicated timeseries".
- Read the writer with `getattr(app.state, "memory_writer", None)`; most test apps have none.
- Put record_turn and the memory write into one helper, so 11.14 can use it for `/batch`.
- Log no content and no exception text. `metadata` is exactly `turn_id` and `thread_id`.

**Hand-offs:** none open. WS-17.17 verifies the two files; use `session_uuid` values in the examples.
**Proof:** the new file, `tests/contracts`, `test_memory_node.py`, the orchestrator suite. Add a WS case: a hung memory client does not delay the reply to the next frame.

## WS-11.13 (ready-with-addenda)

**Stale in the brief**
- "Shared helper per agent module" means four copies. Put one `record_fallback(agent, reason)` and the reason mapping next to the counter in `clients.py`.
- WS-11.8 already returns `memory_unavailable`. This task adds the metric and must not add a second code.
- The test's `r.degraded` also contains `memory_unavailable` and perhaps `llm_unavailable`. Use `in`, not equality.

**Files:** the brief's list, plus `tests/e2e/expected_failures.yaml` (WS-05 owns it; the hand-off asks for the edit) and the `*_node_fallback` tests in `tests/test_agents.py`.

**Real dependencies:** 11.9 to 11.12, and 10.5 (`TurnResult.agents` leaves out results with `fallback_mode`).

**Rulings to take**
1. Reasons: `AgentCallTimeout` or node budget is `timeout`; transport error, 5xx, open breaker or token-mint failure is `unavailable`; 4xx and schema errors are `bad_response`. Why: the brief does not place 4xx or token errors. If wrong: a label to move.
2. A failed parse after the risk was read still returns `safety_flags`, together with the degraded code. This protects the 11.9 and 11.10 rule; add a test for both agents.
3. When the assessment node skips its call (11.10 ruling 1) it reports nothing; `diagnosis_unavailable` covers it.
4. When only `/detect` fails, count the metric and report `personality_unavailable`, although a style is returned.

**Traps**
- `fallback_on_service_error=False` re-raises inside the graph and turns an outage into `graph_error`. Remove the switch from the agents and the memory node, or ignore it, and update its settings tests.
- The degraded list goes to the client: codes only, never provider names with detail.
- Keep the template text unchanged. It is user-visible clinical copy.

**Hand-offs to tick:** WS-05.8 (`handoffs.md` 312): remove the manifest entry of `test_agents_down_are_reported_on_a_normal_turn` once you or the controller has
seen it green on a full stack in both profiles. The brief says "Real infra: no", but this step needs Docker. If no stack is free, land the code and leave the entry and the hand-off open.
**Proof:** the new file, the orchestrator suite, `tests/integration`, then that one E2E test.

## WS-11.14 (ready-with-addenda)

**Stale in the brief**
- `Field(max_length=10)` cannot sit on a bare `list[...]` body parameter. Use `Annotated[list[ChatMessageRequest], Body(max_length=10)]`.
- By then WS-11.4 has removed the exception text and moved the items to `run_turn`. The remaining RED is the cap (50) and the concurrency. Quote the real failure.
- `response_model` must allow the per-item error object next to `ChatMessageResponse`.

**Files:** `src/api.py`, the new test, and any `/batch` case in `test_mvp_297_rest_chat_contract.py` that pins the old cap or 400.

**Real dependencies:** 11.7, 11.4. Run it after 11.12, to use its post-turn helper.

**Rulings to take**
1. A batch over the cap is screened before the 422. Run `screen_local` on up to 50 items, call `crisis_for_refused_message` once for the highest one, and return its `crisis` in the body. Use the hook that WS-11.4 adds for over-length messages.
   Why: IF-12 and F3, no refusal without a screen. If wrong: some extra regex work on refused batches.
2. Items start in order of their local screen level (highest first, stable), and answers keep the request order. Why: with two at a time and 20 s per turn, the tenth item could wait 80 s for its first screen. If wrong: nothing visible.
3. An item with a foreign thread is screened as in 11.7 ruling 1, and its error object gains `crisis` when it is not null.
4. A failed item is also paged and gets resources as in WS-11.4 (`crisis_for_refused_message`, then `screen_local`), not only the safe text.

**Traps**
- Two items on one thread serialise on the thread lock. Do not hold the ownership lookup's connection while waiting.
- Keep the binding, the turn and the post-turn write inside the semaphore, or `peak` exceeds 2.
- Log `error_type` and the item index only.
- One rate-limit token covers ten messages; that policy is WS-07's. Note it, do not change it.

**Tests to add:** eleven items with one crisis text (cite phrase set index) give 422 with `crisis` and one refused-message call; a crisis item in last place runs first; an item that fails returns its crisis object.
**Hand-offs:** none open. **Proof:** the new file, the WS-11.4 and 11.7 tests, the orchestrator suite.

## WS-11.15 (ready-with-addenda)

**Stale in the brief**
- The line numbers moved: `chat.response.final` is at line 125 of API-HANDOFF.md, and the redirect URL with `access_token=` at 59. "NOT IMPLEMENTED" is already gone (section 2.2 now says "Implemented, Config-Gated"), so that assertion is
  green from the start. The redirect text must still go.
- `verify_provider` calls `auth_headers(consumer)`, not `(interaction)`. A one-argument lambda works.
- `docs/api/` does not exist until WS-08.7 creates `auth.md`.

**Files:** the brief's list. No others: fix a mismatch in `src/api.py` only after a ruling, because no other task may hold it then.

**Real dependencies:** 11.4, 11.5, 11.7, 11.12, 11.14, WS-05.10, WS-08.7, and also 11.13 (degraded codes) and WS-04.9 (without it 401, 403 and 503 on this edge still use `{"detail"}`, so the document would be wrong).

**Rulings to take:** none of weight. If WS-05.10's 404 schema refuses the optional `crisis` of 11.7, ask WS-05 to allow it; do not drop the field.

**Must be in `docs/api/orchestrator.md`**
- 429 on `/chat` and `/batch` carries top-level `crisis_resources` and `resources_version`, and clients must show them (hand-off from WS-07.7, `handoffs.md` 103). The same for `crisis` on a 404, 422 or per-item error.
- A bad token is refused before `accept`, so real clients see HTTP 403 on the handshake, not close code 4401. Codes 4401 and 4403 arrive only after `accept`.
- `connected` is always the first server frame. "`safety.alert` first" means first after the client's message.
- Frames are handled one at a time.
- `thread_registry_unavailable` means the reply's `thread_id` is new; the client may go back to its old id later.
- The full list of degraded codes, taken from the code; the legacy `{type:'message', message}` alias; `?token=` as deprecated; replay marked as not a contract (WS-11.19 replaces it).
- Do not document W3 behaviour (consent gate, 8 KB, 30/min, three sockets, re-auth) as live. Mark it as planned.
- Remove from API-HANDOFF: frame types `chat.response.delta` and `session.phase_changed`, the `metadata` and `session_id` client fields, and rate-limit section 6, which describes the W0 limiter.

**Traps**
- The contract test must fail when the directory is empty: keep the file-name assertion before `verify_provider`.
- Cite no crisis phrase in the docs or examples.
- Check frames and codes against `websocket.py` in the test (import the builders and compare `type` values), not only by substring.

**Proof:** the new file, `tests/contracts` (drop the `client__orchestrator` entry at `provider_verification` from the contract manifest), the orchestrator suite.

## Work no task owns

- Stale `orchestrator_threads` rows. WS-10.10's janitor deletes idle checkpoints after 30 days, but nothing deletes the row, and RLS hides it from a service-wide clean-up. Suggested owner: WS-11.18.
- Therapy sessions are never ended by the orchestrator (IF-11 lists only diagnosis), so no session summary or homework hand-over happens. Suggested owner: WS-15.
- The Postgres-outage E2E after WS-11.7 (R-17). WS-05.8 is done and no W2 brief re-runs it. Suggested owner: the WS-11.7 close, or the W2 barrier.
- One turn per thread across processes: `_thread_lock` is per process, and from 11.9 on a second worker can also start a second provider session. Open since WS-10.1.
- `BaseServiceClient` and `MemoryServiceClient` have no production caller after WS-11.8. Suggested owner: WS-11.13, with `test_service_integration.py`.

# Area: therapy


Checked against `ad419cc` plus the held patches WS-10.2, 10.3, 10.4 and 12.6. Read this after the brief; where it corrects the brief it wins, and a ledgered Ruling wins over both. Rulings below are proposals until the controller ledgers them. Crisis phrases are cited by rule id or test id only.

## Order and shared files

- **Gate R-33 (D15 in `plan/W1-next-steps-plan.md`):** WS-15.4 onward waits for E7, that is, the submitted clinical packet plus a ledgered `Ruling:` with the owner's acceptance. Neither exists yet. WS-15.8 and WS-15.12, and most of WS-15.10's assembler, do not read crisis levels and can go first.
- `domain/service.py` is edited by 15.4, 5, 6, 7, 9, 10, 11 and 12, so this is one serial lane. Only 15.8 can run beside it, and `main.py` (15.5, 15.7, 15.8, 15.10) is then the shared file.
- Suggested order while the gate is shut: 15.12, then 15.8 (when 09.7 and 15.3 are done). After the gate: 15.4, 5, 6, 7, 9, 10, 11.
- All briefs give PowerShell commands. In the cloud use: `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false; .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`.
- Regression for every task: `services/therapy_service/tests`, `tests/bootstrap/test_service_conformance.py -k therapy`, `tests/build/test_mvp_038_lint_gate.py`, `tests/build/test_import_roots.py`. Extra suites are listed per task.
- `create_application()` already sits on the IF-01 runtime, and the plane is started by the runtime (04.6) before the lifespan body, so `runtime.event_plane` is ready there.

## WS-15.4 (ready-with-addenda)

Behind gate R-33 (see above).

**Stale in the brief**
- `solace_clinical` exports match (`screen_text`, `ScreenResult`, `CATEGORIES`, `level_rank`). Therapy's `RiskLevel` is already `CrisisLevel`. I ran all 19 brief phrases: every REGISTER, LEGACY and NEGATION_FIRST case is HIGH or CRITICAL and every BENIGN case is NONE, so request R1 is met today.
- Two pinned tests expect HIGH for a phrase that now screens CRITICAL (rule SI-KILL-SELF): `test_session_durability_wiring.py::test_crisis_escalation_is_durably_persisted` and `::test_fresh_worker_recovers_live_session_via_read_through`. The brief names only the flag assertion of the first. Change both to CRITICAL.
- The phrase set has 435 positives and 180 negatives. Do not parametrize on the text: the brief's `ids=lambda c: c["text"][:40]` and the bare `parametrize("message", ...)` print crisis text into test ids. Use `solace_clinical.phrases.check_detector(lambda t: (r.level, r.categories))` and assert the failure list is empty, reporting indices only. Give the other cases index ids.

**Files to declare (beyond the brief):** `services/therapy_service/src/main.py` (warm-up); `tests/test_session_durability_wiring.py`; `tests/test_sprint4_regression.py` (class `TestH13ContextualCrisisKeywords` tests a private copy of the deleted regex: retarget it to `screen_therapy_message`). `initialize()` logs `enable_safety_checks` (service.py:107): drop that key too.

**Real dependencies:** WS-12.3 closed (its batches still change the lexicon). Not WS-12.6.

**Rulings to take**
1. Warm the lexicon in `build_therapy_components` with `screen_text("warm up")`, uncaught. Loading took 7.6 s here, against a 7 s turn budget and the 2 s limits in the brief's own tests; a broken lexicon must stop the boot. (WS-10.2 did the same.) Warm it in a module fixture of the new test too, otherwise `test_mvp_321_*` fails when run alone.
2. If the screen raises at run time, return ELEVATED with rule id `screen_error` and a CRITICAL log with the exception type only. This is the WS-10.2 convention: never "safe", never a 500.
3. Set `risk_level` and `risk_categories` on failure results as well (`TherapyMessageResult.failure()` has no such arguments today). WS-15.11 needs them.
4. Screen first, before the `session_manager` check.

**Traps**
- Parity loss, not in the brief: the deleted regex also matched third-person forms. Four distinct ones now screen NONE: `test_false_positive_crisis.py` lines 30, 35 and 40, and `test_sprint4_regression.py` line 161 (line 157 is another form of the first). Also 7 of the 24 WS-10.2 parity sentences that the old therapy list matched now reach only ELEVATED (rule SH-HURT-SELF, the known `hurt-myself` group). Re-run this comparison on the final lexicon. CLINICAL-VALIDATION 11.7 (about line 558) says that suicidal talk about someone else pages HIGH, so NONE for these self-harm and danger forms looks like a gap, not a choice. Hand the misses to WS-12.3; do not add a therapy word list (D-05). What stays lower needs a Ruling and a line in 11.7 for X-15. Do not delete the old test file before that.
- `_check_safety` sets `current_risk = HIGH` outright, so it can lower CRITICAL. Use `max_risk`.
- `wait_for` around assembly must cover assemble plus enrich. Log `type(e).__name__`, not `str(e)` (service.py:284).
- Compose already sets 7000 and 1500 (`docker-compose.yml:599`), so only the code defaults change.

**Proof:** new file, therapy suite, `tests/clinical`, `tests/deploy/test_mvp_042_notification_env.py`.

## WS-15.5 (ready-with-addenda)

**Stale in the brief**
- All interfaces exist: `ServiceEventPlane.publish(event, *, conn=None)`, `EventPublishError`, `CRISIS_DETECTED`, `load_event_contracts`, `verify_event_producer` (returns a list), and the contract file. The builder as specified satisfies the contract's rules and key set.
- In `api.process_message` the name `request` is the JSON body. Add `http_request: Request`.
- `X-Turn-ID`: the runtime middleware already accepts or mints a turn id and puts it in `http_request.state.turn_id` (also used in logs and forwarded headers). Use that when it parses as a UUID, else `uuid4()`. Reading only the header gives a second, unrelated id when the header is missing.

**Files to declare (beyond the brief):** `tests/contracts/expected_failures.yaml` if WS-05.10 has landed. Its entry for the therapy producer (`test_event_contract_has_a_producer_verification[therapy-service__...]`) turns into a strict XPASS failure as soon as this task adds the test: remove that entry in the same change.

**Real dependencies:** 15.4. WS-06.F1 (bounded database calls in the event stores) should land first, as for WS-10.5. A live page also needs 13.13 and 13.8.

**Rulings to take**
1. **Do not use `asyncio.wait_for(publish, 2.0)`.** On a silent database connection the cancelled publish waits for asyncpg's release, up to 15 minutes, and `wait_for` waits with it, so the user gets no crisis reply. Copy the WS-10.3 shape (`_publish_within` in `pending/WS-10.3.patch`): own task, strong reference, `asyncio.wait({task}, timeout=2.0)`, cancel, do not await the clean-up, and call `solace_events.service_plane.record_publish_failure("therapy-service")` for a given-up publish (the plane counts only errors it raises). RED: a publisher that swallows cancellation for 30 s; the reply must arrive within 3 s.
2. A failed publish is logged CRITICAL with the type, turn id, user id and session id, so an operator can act. The reply says `crisis_event_publish_failed`. There is no retry in therapy: see "Unowned".
3. Empty or unknown categories at HIGH or above become `["imminent_danger"]` (as WS-10.3), not an exception. A missing category must not lose the page. Below HIGH still raises.
4. Strict with `runtime.event_plane is None` raises `StartupDependencyError("events", ...)`. The runtime refuses this already; this is a second lock.
5. ELEVATED increments the metric and publishes nothing (D-06).

**Traps**
- Publish before the session checks, including the "session manager not initialized" return.
- Build the event once, so every attempt has the same `event_id`.
- WS-11.9 restarts the session on 404 and resends, so one turn may publish twice with the same `correlation_id`. The pager coalesces per user (WS-13.6). Do not add a local de-duplication that could drop a page.
- `runtime_fakes.fake_runtime` defaults to `event_plane=None`, so a composed orchestrator reports `crisis_event_unpublished`. That is expected.

**Proof:** the two new files, therapy suite, `tests/contracts`.

## WS-15.6 (ready-with-addenda)

**Stale in the brief**
- `resolve_locale`, `crisis_resources` and the generic fallback behave as the brief says (no 988 outside en-US).
- `test_response_generator.py` has two crisis-response tests (lines 315 and 322). Both pass a list of strings today; change both. The text must still contain "safety" and "support".

**Files to declare (beyond the brief):** none.

**Real dependencies:** 15.5.

**Rulings to take**
1. This reverses Phase C P2-9 (a crisis turn that cannot persist used to fail with 500). Ledger it: the user always gets the resources and the outbox event is the durable record - cost if wrong: an escalation missing from Redis until the next turn.
2. **A store that raises on read must not lose the crisis reply.** `_load_session` calls `get_session` even on a cache hit, so with Redis down it raises before the crisis branch. The brief's `_DownStore.get_session` returns `None` and hides this. Bound the read to 1.0 s on a HIGH or CRITICAL turn (the Redis socket timeout is 5 s). On an error use the cached copy, or no session at all, still answer with the resources, and add `session_store_unavailable` (the name WS-16.7 uses). On a normal turn use the cached copy with the same reason; with no cached copy fail with 500. Add a RED case with `get_session` raising `ConnectionError`, with and without a cached session.
3. A session that is really missing stays `SESSION_NOT_FOUND` (pinned by WS-15.5's test).
4. `processing_time_ms` in the crisis reply is a hard-coded 50: measure it.

**Traps**
- Moving the override to the top changes only WORKING to CLOSING. The other phases already reach it, and `test_session_manager.py::test_crisis_override_transition` stays green.
- `_persist_session(crisis=False)` is also called by `start_session` and `assign_homework`. Return a bool; only `process_message` reports it.
- Order of the 1 s, 2 s and 1 s limits: read, publish and persist together stay under the orchestrator's 8 s hop.

**Proof:** new file, `test_phase_c_security.py`, therapy suite.

## WS-15.7 (ready-with-addenda)

**Stale in the brief**
- `LLMUnavailableError` has `.reason`: `not_configured`, `disabled`, `timeout`, `provider_error` or `empty_response`. The real client raises for an empty answer; `""` comes only from fakes. Map `timeout` to `llm_timeout` (label `timeout`), `empty_response` to label `empty`, everything else to `llm_unavailable` (label `unavailable`).
- `readiness()`, `LLM_FALLBACK` and `get_therapy_prompt` exist as described.
- The deadline has no test in the brief. Add one: an LLM that sleeps 30 s, with `max_processing_time_ms=300`.

**Files to declare (beyond the brief):** none.

**Real dependencies:** 15.6. `main.py` is shared with 15.8.

**Rulings to take**
1. The LLM budget is `max_processing_time_ms` minus the elapsed time minus 1000 ms for the final persist. Without the reserve, 7 s plus a 1 s persist equals the orchestrator's 8 s limit, and the user loses the whole reply. The client's own timeout is 30 s, so this outer limit is the only real one.
2. When this turn screens ELEVATED, append the resources to an LLM reply that names none of them (D-06: ELEVATED shows resources). The prompt alone does not guarantee it. Do not append on session risk alone, because D-06 forbids a permanent lock.
3. A `current_risk` that is not a known level counts as HIGH.

**Traps**
- `except Exception` around the LLM must stay (any other error is also a fallback), but log the type only (service.py:490).
- `therapy_crisis` in the shared prompts names the US line. For a non-US locale the reply could name 988. `locale` is `None` until WS-15.23 (W3), so it does no harm now; pass it on to 15.23.
- With the LLM disabled (D-04), templates are the normal path and every turn reports `llm_unavailable`. Readiness must stay non-critical.

**Proof:** new file, therapy suite (including `test_llm_client.py`; WS-15.22 is done).

## WS-15.8 (ready-with-addenda)

Cannot start before WS-15.3 and WS-09.7 are done ([integrator] slot 018 of WS-17.3 holds memory tables only; it is no dependency). No owner decision needed, and not behind R-33.

**Stale in the brief**
- `solace_security/phi_codec.py` does not exist yet, slot 019 is still empty, and `tests/realinfra/therapy-service/` is created by 15.3.
- **Drop the brief's `app_pool` fixture.** `pg_migrated` already registers its pool as `default` on `ConnectionPoolManager`, with the JSONB codec. A bare `pytest_asyncio.fixture` would also run on another event loop: realinfra tests run on the session loop, so any async fixture needs `loop_scope="session"`.
- `phi_codec` fixture: call `reset_phi_codec()` before and after, because `get_phi_codec()` is a process singleton.
- `POOL_NAME = "therapy_db"` is an alias of the default pool, so the pool itself is not wrong today. The columns, the plaintext and the legacy-client branch are.

**Files to declare (beyond the brief):** none, but `test_gdpr_erasure.py` needs its autouse fixture (`pr.FeatureFlags`, line 89) and four `_FakeClient` constructions changed, and `test_mvp_191_strict_unit_of_work.py` must stay green unedited.

**Real dependencies:** WS-15.3 (slot 019), WS-09.7. WS-04.8 fills `runtime.phi_codec`; before it lands the value is `None` and `get_phi_codec(strict=...)` is used, with the service's own strictness ([integrator] without the argument it reads only the bare `ENVIRONMENT`).

**Rulings to take**
1. Until WS-04.8 gives dev a default key, dev boots with an empty `ENCRYPTION_MASTER_KEY`, which makes the codec raise `PHIConfigError`. Strict: propagate. Outside strict: warn (type only) and use the memory backend, which already makes `/ready` say not ready. Never write plaintext to Postgres.
2. Also encrypt `treatment_plans.contraindications` (JSONB, clinical content) and [integrator] `outcome_measures.subscale_scores` (it can hold item-level PHQ-9 answers; hand-off from WS-15.3). The key of `outcome_measures` is `id`, not `measure_id`. `skills_*` hold technique names; PHQ-9 and GAD-7 are integer columns and stay readable. Record both in the report for WS-09.15.
3. `therapy_techniques` has no category, difficulty or duration column. `search()` with one of those filters raises `ValueError` rather than returning unfiltered rows. It has no caller. `technique_code` is a slug of the name (unique, NOT NULL).

**Traps**
- Keep `from solace_infrastructure.database import ConnectionPoolManager` inside `create_unit_of_work`. The MVP-191 tests set that module to `None` and need the ImportError there; the repository module may already be imported.
- Pass JSONB values as Python objects (the pool encodes them). A PHI list is stored as one encrypted string, so on read decrypt first, then `json.loads`. Today's `if isinstance(x, str): json.loads(x)` would fail on ciphertext.
- `therapy_sessions` needs `created_at` and `updated_at` (NOT NULL, no default), but the entity has neither: use `started_at` and now. `stepped_care_level` is text in the table: `str(level.value)` to write, `SteppedCareLevel(int(v))` to read.
- All queries run under FORCE RLS: with no acting user, reads return nothing and writes fail. `get_current_user` sets the user for requests; tests need `acting_as_user`.

**Proof (Docker, `SOLACE_REQUIRE_REALINFRA=1`):** `tests/realinfra/therapy-service`; therapy suite; `tests/integration/test_phi_encryption_activation.py`; `tests/migrations`.

## WS-15.9 (ready-with-addenda)

**Stale in the brief**
- WS-11.9 always starts therapy with the same plan id per user (`uuid5` of the user id). As written, the brief lets `start_session` create and save a new plan whenever the in-process cache misses, and the repository upserts, so **every restart would overwrite the user's plan and its progress**. `start_session` must call `_get_plan` first and create only when it returns `None`. Add a RED case: save a plan with progress, restart, start a session, and check the progress is still there.

**Files to declare (beyond the brief):** none. `test_service.py` reads `orchestrator._treatment_plans` and WS-15.11's test calls `.clear()` on it, so use an `OrderedDict` with that name.

**Real dependencies:** 15.7 and 15.8 (hence 09.7 and 15.3).

**Rulings to take**
1. `_get_plan` returns `None` when the plan's `user_id` differs from the caller, for a cache hit too. The cache is not covered by RLS. (Binding across users is WS-15.14.)
2. A plan that cannot be saved fails `start_session` with 500. Otherwise `end_session` later fails on the foreign key and the session record is lost.
3. `end_session` for a session whose plan row is missing (started before this change) saves the plan first when it is cached.
4. Persist only `safety_flags` in `CATEGORIES`. Sessions up to 24 h old may hold the old free-text flags, which name the matched keyword. Keep `current_risk` as it is.

**Traps**
- The rebase re-creates a missing key. After an erasure on another worker, an in-flight turn could write the session back. `_persist_session` already gets `None` when this worker deleted the session; keep that. The cross-worker case belongs to WS-15.13: hand it over.
- A re-created key increments the per-user session counter again. This is cosmetic; WS-15.20 replaces the counter.
- `current_phase` is a text enum in the entity and an integer in the DTO: reuse the map in `_treatment_plan_to_dto`.

**Proof (Docker):** both new files, `tests/realinfra/therapy-service`, `test_redis_session_repository.py`, `test_end_session_persistence.py`, therapy suite.

## WS-15.10 (ready-with-addenda)

**Stale in the brief**
- Memory's request and response models match the brief. `tests/contracts/therapy__memory/` and `pinned_context` do not exist until WS-05.10 and WS-09.6.
- On the live stack every call is refused until **WS-17.4**: memory compares a `UUID` with a `str` (`api.py:111`), so each user gets 403 on their own context. Unit tests do not show this.
- `SERVICE_MEMORY_SERVICE_URL` is already set on every app container.

**Files to declare (beyond the brief):** `services/therapy_service/src/infrastructure/__init__.py` (it re-exports the assembler names) and `tests/runtime_fakes.py` or the strict boot tests, if the new strict check needs the variable.

**Real dependencies:** 15.9 (lane), WS-05.10, WS-09.6. WS-17.4 for the live path. The assembler and its tests can be built without 15.4 to 15.9; the `service.py` wiring cannot.

**Rulings to take**
1. **Never forward a user ACCESS token** (IF-04; the WS-07.3 ruling asks this task to check it). In `api.py`: `forwarded_auth_headers(http_request)` only when `current_user.token_type == TokenType.SERVICE`, otherwise `get_correlation_headers()`. Without an `Authorization` header `assemble` returns `unavailable=True` and sends nothing. RED for both.
2. Strict without the URL raises `StartupDependencyError`. Move the construction out of the present `try/except Exception` in `main.py`, which would swallow it.
3. Drop `THERAPY_CONTEXT_MEMORY_SERVICE_URL`. Compose still sets it; the hand-off goes to WS-03.15.

**Traps**
- `validation_alias` on a settings field stops `ContextAssemblerSettings(memory_service_url=...)` from working unless `populate_by_name=True` is set (see `events_enabled` in `main.py`).
- The 1.5 s HTTP limit and the 1500 ms assembly limit race. Either way the result must be `memory_context_unavailable`, once.
- `timeout_seconds` has `ge=1.0`, and `token_budget` must be 1000 to 32000.
- The cached value is PHI: hash the message in the key, bound the cache, and log no text. Four `str(e)` log calls disappear with the old client; do not bring them back.
- `_SlowAssembler` in WS-15.4's test must still work: call `assemble` with keywords only.

**Proof:** new file, therapy suite, `tests/contracts`, `tests/bootstrap/test_service_conformance.py -k therapy`.

## WS-15.11 (ready-with-addenda)

**Stale in the brief**
- `verify_provider` calls `auth_headers(contract.consumer)`; the brief's constant dict is fine. Therapy is not an edge service, so WS-04.9 leaves its `{"detail": ...}` body alone.
- A-3 is confirmed and wider than the brief: `api.py` has 3 `detail=str(e)` (lines 95, 173, 240) and 14 log calls with `error=str(e)` in all routes. Fix every one: fixed text to the caller, `error_type` in the log.

**Files to declare (beyond the brief):** `tests/contracts/expected_failures.yaml` (remove the `orchestrator-therapy` provider entry; strict XPASS, as in 15.5).

**Real dependencies:** 15.10, WS-11.9. Order matters: WS-11.9 must be in place before statuses change, because the older agent retries every error up to three times and would publish a crisis event each time.

**Rulings to take**
1. A failure on a HIGH or CRITICAL turn must still carry help: put `risk_level`, `risk_categories` and `resources` (from `crisis_resources`) in `detail` next to `code` and `message`. A bare 404 would hide a crisis from a direct caller. Contract bodies allow extra keys.
2. `HTTPException` must pass through the generic `except Exception` in `start_session` and `process_message` (only the other routes have `except HTTPException: raise`), or every mapped status becomes 500.
3. Unknown failure codes map to 500, never to 200.

**Hand-off addressed to this task:** `handoffs.md:38` (A-3).

**Traps**
- WS-11.9 restarts the session on 404 only. After a 409 (plan missing) the thread would fail on every later turn. The WS-11.9 section treats 409 the same way; check that it landed so.
- `SessionSummaryDTO` needs `session_id`, `user_id`, `session_number` and `duration_minutes`.
- `test_mvp_197_missing_plan_is_409` depends on an orchestrator with no unit of work; with one, 15.9 reloads the plan.

**Proof:** both new files, `test_gdpr_erasure.py` (409 and 403 cases), therapy suite, `tests/contracts`.

## WS-15.12 (ready)

**Stale in the brief:** nothing in the scope. The two defaults are at `service.py:190` and `:612`, the greeting at `response_generator.py:40`, and the pinned assertion at `test_response_generator.py:110` (its docstring and name also need changing).

**Files to declare:** as in the brief.

**Real dependencies:** none. The dependency on 15.11 is only the lane order. It reads no crisis level, so it can run before the R-33 gate opens.

**Rulings to take**
1. A blank or non-string `diagnosis` in the context also becomes `unspecified` (`context.get` returns the blank value today).
2. The greeting names no diagnosis even when the caller supplies one (D-30).

**Traps**
- Technique selection matches the diagnosis text ("depression", "anxiety", ...). With `unspecified` it falls to its `else` branch and offers every technique of the modality, exposure included for CBT. Before, depression also reached that branch for non-matching categories, so nothing new is offered; WS-15.17 adds the exposure rule. Mention it in the report.
- `treatment_planner.py:254` and `technique_selector.py:102` log the diagnosis (WS-15.15, W3). Leave them.

**Proof:** new file, `test_response_generator.py`, therapy suite.

## Unowned work found

- **Retry of a failed crisis publish in therapy and diagnosis.** WS-10.3 gives the orchestrator `CrisisPublishRetrier`; 15.5 and 16.5 only report `crisis_event_publish_failed`. On an orchestrated turn the orchestrator can still page from the returned `risk_level`; for a direct caller the page is lost. Move the retrier to `src/solace_events` and use it in all three.
- [integrator] Closed: the `asyncio.wait_for(publish, 2.0)` defect of WS-16.5 is now corrected in diagnosis.md, and the WS-11.9 section already restarts on 409.
- Third-person self-harm and danger reports that therapy's old regex caught and the lexicon screens NONE: WS-12.3 or a recorded clinical decision (X-15).
- WS-03.15: retire `THERAPY_CONTEXT_MEMORY_SERVICE_URL` after 15.10.
- `str(e)` in logs outside `api.py`: `service.py` (395 and 775) and `events.py:280`. WS-15.15 (W3) is the natural owner; its brief should name them.

# Area: diagnosis


Checked on 2026-12-23 against `ad419cc` (branch `claude/sleepy-bell-1va8qc`). Read this after the brief; where the two differ, this wins, and a ledger Ruling wins over both. "Ruling" below means proposed: the controller ledgers it. `D` = `services/diagnosis_service`.
Not run: no container, no real Postgres, no suite. Statements marked (probed) were run in process against today's code.

## Applies to all ten

- **Commands.** Replace the brief's PowerShell with: `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. Checkpoint with `docs/mvp/exec-state/tools/mvp_exec.py checkpoint`.
- **One lane, strict order:** 16.F2, 16.3, 16.4, 16.5, 16.6, 16.7, 16.8, 16.9, 16.10, 16.11, 16.12. All but 16.11 and 16.12 edit `D/src/domain/service.py`. Never run two at once.
- **Gate E7 / D15 (R-33), adopted in the next-steps plan** ([integrator] I found no ledger line in which the owner approves D15 or accepts the values as built): while X-15 is unnamed, "WS-16.3 onward" waits until WS-12.F2 has submitted the clinical packet and the owner's acceptance of the provisional values is a `Ruling:` line. `pick_ready.py` does not know this. See the owner question under 16.3.
- **WS-16.F2 (W1, no brief yet) lands first** and already swaps the word patterns for `solace_clinical.screen_text`. Re-read `symptom_extractor.py`, `test_edge_cases.py` and `test_ws16_f1_crisis_event_codes.py` as F2 left them; expect a different RED text for 16.3. F2 must only raise the safety flag at HIGH or CRITICAL (see 16.3, second point).
- **Held patches** (WS-10.2, 10.3, 10.4, 12.6) touch no diagnosis file. They matter for shape only: WS-10.3's builder uses `imminent_danger` when no category is known (16.5 follows it).
- **Test doubles have no `screen_risk`, `llm_symptom_names`, `degraded` or `risk_level`:** `test_rev30_reconcile.py`, `test_phase_c_session_reconcile.py`, `test_ws16_f1_crisis_event_codes.py`. Read those with `getattr(..., default)`.
- **The orchestrator cannot reach `/assess` before WS-11.10,** even after WS-11.2: its first turn sends `current_phase: null`, which is a 422, and it never starts a session. So 16.7's new 404 breaks nothing live, and no W1 E2E proves this service.
- Env rows for every new setting already exist in `deploy/env/env-contract.yaml` (411-417), compose and `tests/deploy/test_mvp_042_notification_env.py`. Do not edit deploy files.

## WS-16.3 (ready-with-addenda)

**Stale in the brief, and the correction**
- **Pages are lost between 16.3 and 16.5.** `_step1_analyze` is the only place that dispatches `SafetyFlagRaisedEvent`, and Step 3 makes a crisis turn skip the chain. Correction: in the crisis branch of `assess`, right after the screen and before `_load_session`, dispatch one `SafetyFlagRaisedEvent(flag_type=<category>, severity=screen.level.value.lower())` per category (today's shape; `to_kafka_event` accepts every code in `CATEGORIES`). 16.5 replaces it with the single event. Add a test: a crisis turn dispatches at least one flag, with CRITICAL kept as critical.
- **ELEVATED would page.** Step 1 dispatches at severity "high" for any `self_harm` or `suicidal_ideation` indicator. After 16.3 an indicator can come from an ELEVATED screen. Dispatch only when the fused screen `is_crisis`; D-06 says ELEVATED pages no one. Add a test.
- `self._symptom_extractor.screen_risk(message)` fails on the stub extractors. Always compute `screen_diagnosis_message(message)`, then fuse with `screen_risk` if the extractor has it. The detector can then never be switched off by a stub or a missing extractor.
- `ScreenResult` also has `rule_ids` and `negated_rule_ids`. Keep them out of `DiagnosisRiskScreen`, results and logs.
- A stub that returns `risk_indicators` in `CATEGORIES` but no `risk_level` must still count (fail closed): treat a code from the old crisis set (`suicidal_ideation`, `self_harm`, `harm_to_others`) without a level as HIGH. Two existing tests rely on it.
- `trauma_disclosure` disappears and the abuse case now yields `abuse_disclosure` at HIGH (probed); the "no point" case is `suicidal_ideation` at HIGH; the voices case is NONE plus `psychotic_features`. `test_all_risk_indicators` changes as the brief says.
- All register positives and negatives of the brief, and all 435 positives and 180 negatives of the shared set, already pass `screen_text` (probed). RED comes from the missing module and the timeout, not from the lexicon.
- Vignette: `tests/integration/test_diagnosis_vignette.py` replaces `_step1_analyze` to `_step4_synthesize`. Keep those names. Its crisis message screens HIGH, so it stays green without the chain.

**Files to declare:** as in the brief, plus `D/tests/test_ws16_f1_crisis_event_codes.py` (its crisis-turn cases use a stub flag on a benign message and expect exactly one flag event).
**Pinned tests:** `test_edge_cases.py::test_all_risk_indicators`, `test_phase_c_session_reconcile.py:189`. Must stay green unedited: `test_batch_5_1.py::test_risk_indicator_detection`, `test_api_integration.py::test_extract_symptoms_risk_detection`, `test_phase_c...::test_crisis_turn_persist_raises_on_cas_exhaustion` (16.7 changes it).
**Real dependencies:** WS-12.3 closed (its version and the phrase set still move), WS-16.F2, the E7 gate. WS-16.1 is done.
**Rulings**
1. The crisis branch dispatches the flag events itself until 16.5 - otherwise a diagnosis crisis pages nobody for two tasks - cost if wrong: several events for one turn, as today.
2. The screen runs before the session load and before the ownership check - a Redis or ownership failure must not hide a crisis - cost if wrong: a page for a request that is then refused.
**Traps:** never pass the message to the LLM on a crisis turn. A timeout must not overwrite `session.differential` with an empty one (16.10 owns the general rule, but do not add a new case here). Max-only: union the categories even when the level is unchanged.
**Hand-offs:** none open by this id. The 6000 ms default arrives here, not in 16.5: tick the WS-03.6 hand-off (`handoffs.md:223`) here. The note in `env-contract.yaml:411` is then stale; hand it to the next deploy-env task.
**Suites:** `D/tests`, `tests/clinical`, `tests/integration/test_diagnosis_vignette.py`, `tests/integration/test_event_flow.py`.
**Owner question:** may W2's crisis consumers (WS-16.3 onward) start on lexicon v1 as built while no clinician is named (X-15)? Decision D15 makes them wait for the submitted packet and the owner's recorded acceptance.
**Buildable without the answer:** 16.2 (slot 020); the SQL half of 16.8 (repository, port, entities, real-Postgres test); the envelope half of 16.9 (store only); the `/status` half of 16.12. None of them reads a crisis level.

## WS-16.4 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The proposed `self_harm` patterns fail the shared phrase set.** They match negatives 29, 30, 31 and 74 (0-based), whose limit is LOW (accidents, and one negated statement). `raise_for_symptoms` would lift them to HIGH and page, and `check_detector` would go red (probed). They also miss 12 of the 30 positives with the category `self_harm`. Correction: no local regex. Emit the `self_harm` symptom exactly when `"self_harm" in screen_text(text).categories`. No negative has that category, and all the brief's positives and slack/carbs negatives come out right (probed).
- `_extract_symptoms` stops at 10 symptoms and `self_harm` is near the end of the table, so a long list hides it. Check it first.
- `_extract_symptoms` and `_llm_extract_symptoms` skip names that the client sent in `existing_symptoms`. For risk, call `_extract_symptoms(message, [])`, and collect `llm_symptom_names` before the existing-name filter.
- LLM names are free-form. Normalise before the lookup: lower case, spaces and hyphens to `_`. Collect the risk names in a first pass that tolerates malformed items: today one bad `confidence` drops the whole list.
- The LLM is asked only when the rules found fewer than two symptoms. Leave that (WS-16.20 owns it), but write it in the report: an ideation that only the LLM would see is missed in a message with two or more rule symptoms.
- `generate()` never returns `""`; it raises `LLMUnavailableError` (reasons `not_configured`, `disabled`, `timeout`, `provider_error`, `empty_response`). A JSON parse failure also counts as `llm_unavailable`. `readiness()` exists with the stated signature.
- `llm_symptom_parse_failed` and `llm_differential_parse_failed` log `str(e)`. Log the exception type only.

**Files to declare:** as in the brief, plus `D/tests/test_mvp_046_lexicon_risk_screen.py` only if its detector lambda needs the new signature.
**Pinned tests:** none expected to break. `test_clinical_scoring_regression.py` and `test_rev30_reconcile.py` must stay green (the latter's doubles lack `degraded`).
**Real dependencies:** 16.3. WS-09.3 and WS-09.4 are done.
**Rulings**
1. The `self_harm` symptom comes from the shared screen, not from a pattern - one detector, and the brief's patterns page for accidents - cost if wrong: a phrasing the lexicon lacks is missing here too, and is fixed in the lexicon.
2. An LLM-reported risk name raises to HIGH whatever its confidence value - D-05 is recall first and the model's number is not calibrated - cost if wrong: some extra pages, marked layer 3.
**Traps:** raise from this turn's names only, never from `session.symptoms`: a stored symptom would page on every later turn. `raise_for_symptoms(crisis, [], ...)` must return an equal object. The `llm` check must be non-critical.
**Hand-offs:** none open.
**Suites:** `D/tests`, `tests/clinical`, `tests/bootstrap/test_service_conformance.py -k diagnosis-service`.

## WS-16.5 (ready-with-addenda)

**Stale in the brief, and the correction**
- WS-16.F1 did part of this. `trigger_text` is gone, and `EventFactory.safety_flag_raised` is `(user_id, session_id, flag_type, severity, action)` today. The case in `test_batch_5_3.py` is `test_safety_flag_event` at line 588, not 600. The RED text about `message[:200]` in `trigger_indicators` no longer holds.
- Still open from F1: one event per turn, the turn id, `extracted_from=message[:200]` at the source, `message[:100]` in the step 1 `input_summary`.
- **`ValueError` when no category is known would drop the page.** Correction: use `["imminent_danger"]`, as WS-10.3's builder does. Keep `ValueError` below HIGH only. Drop codes that are not in `CATEGORIES`.
- [integrator] **Do not use the brief's `asyncio.wait_for(publish, 2.0)`.** On a silent database connection the cancelled publish waits for asyncpg's release, up to 15 minutes, and `wait_for` waits with it, so the user gets no reply. Use the shape of `_publish_within` in `pending/WS-10.3.patch`: own task, strong reference, `asyncio.wait({task}, timeout=2.0)`, cancel, do not await the clean-up. RED: a publisher that swallows cancellation for 30 s; the reply must arrive within 3 s. Same rule as WS-15.5.
- **A given-up publish is not counted.** `plane.publish` counts its own errors, not a cancelled call. When you give up, call `solace_events.service_plane.record_publish_failure("diagnosis-service")`, exactly once. Do not call it for `EventPublishError`.
- `/extract-symptoms` has no time limit and calls the LLM. Screen and publish before the extraction. On a crisis use only the rule symptoms and skip the LLM. If the LLM-derived names raise the turn afterwards, publish then.
- `X-Turn-ID` [integrator] : take `getattr(request.state, "turn_id", None)`, else the header; parse it as a UUID, else `uuid4()`. Same rule as WS-15.5, so events and logs carry one id. The middleware replaces about 1.5 % of plain UUIDs that look like PHI, but the orchestrator no longer sends such ids: WS-11.4 and WS-11.5 mint with `mint_id`. Choose the test's fixed UUID so that the middleware keeps it.
- The chain (6 s) plus a slow publish (2 s) can reach the orchestrator's 8 s hop limit. The event is already captured then, so leave it and say so in the report.

**Files to declare (more than the brief):**
- `D/tests/test_mvp_014_event_bridge_plane.py`: `_event()` builds a `SafetyFlagRaisedEvent` and expects it on Kafka. Switch it to `DiagnosisRecordedEvent` (user id and `primary_diagnosis`) and `KAFKA_TYPE = "diagnosis.completed"`.
- `D/tests/test_ws16_f1_crisis_event_codes.py`: every `to_kafka_event(_flag(...))` case. Move each guarantee to `build_crisis_detected_event` (codes only, paging fields, contract, no marker text); do not just delete them. Keep the dispatcher-log test.
- `D/tests/test_batch_5_3.py`, `tests/integration/test_event_flow.py` (class `TestDiagnosisBridgeSafetyFlags`), as in the brief.
- Remove `_category_indicators`, `_FLAG_TO_CATEGORY` and `_FLAG_NAME` from `events.py` once nothing uses them.

**Real dependencies:** 16.4. WS-06.8, 06.9, 04.6, 05.7 and 04.3 are done; `runtime.event_plane` is live and `CRISIS_DETECTED` has the labels `source` and `level`. WS-13.6 and WS-13.8 for one page per episode.
**Rulings**
1. A crisis without a known category is published as `imminent_danger` - a page must not be lost for a missing code - cost if wrong: the email names a category that no detector chose.
2. One capture attempt, then `crisis_event_publish_failed` in `degraded` - the orchestrator screens and pages the same turn itself - cost if wrong: one lost diagnosis event, which is counted.
**Traps:** the main lifespan still subscribes the bridge to the dispatcher. That is safe only because `to_kafka_event(SafetyFlagRaisedEvent)` now returns `None`; check that a crisis turn writes one outbox event, not two. A log line may hold session id, level and category count only. A retry after 16.7's 404 carries the same turn id; WS-13.6 folds it.
**Hand-offs addressed to it:** `handoffs.md:223` (WS-03.6; done by 16.3) and `:230` (WS-16.F1; all four items are above). Tick both.
**Suites:** `D/tests`, `tests/integration`, `tests/contracts`.

## WS-16.6 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The watch rule differs from the orchestrator's.** The brief ends the watch at 3 turns or 30 minutes, whichever comes first. WS-10.6 ends it only when both have passed, and calls that the more protective reading of D-06. Two readings in one product are wrong. Correction: stay in CRISIS while `crisis_watch_turns_left > 0` or `now < crisis_watch_until`.
- Test changes that follow: `watch_ends_after_three_calm_turns` runs with `crisis_watch_seconds=0`; `watch_expires_with_the_window` becomes "the window alone does not end it while turns remain"; add "three calm turns inside the window stay in CRISIS".
- **A concurrent write can drop the watch.** `save_session_cas_merge` merges only `safety_flags`, so a calm turn on another worker can save RAPPORT over a new CRISIS. Extend `merge_safety_flags`: when the committed copy has an active watch, take its CRISIS phase, the later `until`, the larger turn count, and its `phase_before_crisis`. Add a two-worker test.
- `_determine_next_phase` returns CRISIS for ever once the phase is CRISIS. Remove that branch; `_apply_crisis_watch` decides.
- The reply is built in step 4, inside the chain. Decide the watch before the chain and pass the final phase in. A timeout during a watch must also return CRISIS and the safety question.
- If the session is unknown (possible until 16.7), use RAPPORT, never the client's phase.

**Files to declare:** as in the brief.
**Pinned tests:** several cases send HISTORY or ASSESSMENT on a fresh session (`test_batch_5_1.py`, `test_edge_cases.py`, `test_api_integration.py`). None asserts the returned phase, so they should stay green unedited.
**Real dependencies:** 16.5. For consistency, the reading that WS-10.6 (todo) lands with; check its Ruling at dispatch.
**Ruling:** the diagnosis watch ends only when both the turns and the time have passed - the same reading as WS-10.6, and the safer one - cost if wrong: a session asks the safety question longer than a clinician would want; that text is not shown to users (D-30).
**Traps:** the watch changes the phase only. It must not raise `risk_level`, add flags or publish on a calm turn. Old Redis blobs lack the three fields: default them. Store times in UTC with an offset.
**Hand-offs:** none open. Add the watch reading to the D-06 items for WS-12.F2.
**Suites:** `D/tests`, `tests/integration/test_diagnosis_vignette.py`.

## WS-16.7 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The brief misses six affected tests.** Declare `D/tests/test_batch_5_1.py`, `D/tests/test_edge_cases.py` and `D/tests/test_api_integration.py`:
  - `test_batch_5_1.py::test_get_session_state_not_found` and `test_edge_cases.py::test_user_data_deletion_with_active_session` expect `None`; they now expect `DiagnosisSessionNotFound`.
  - `test_edge_cases.py::test_end_nonexistent_session` expects an empty result; it now expects `DiagnosisSessionNotFound`.
  - `test_edge_cases.py::test_phase_transition_threshold` passes the session id as the user id; use the real owner.
  - `test_api_integration.py::test_get_session_state` acts as a clinician on another user's session and expects 200. It stays green only with the role bypass below.
  - `test_api_integration.py::test_challenge_hypothesis` does the same and gets an empty 200 today. It now gets 403; override `get_current_user` with the owner in that test.
- **Clinician and admin access.** `/session/{id}/state` lets both roles read any session today. Keep that: pass `user_id=None` to `get_session_state` when the caller has `Role.CLINICIAN` or `Role.ADMIN`, else `current_user.user_id`. `/challenge` has no bypass today, so always pass the caller's id there. WS-16.14 decides the final scope (D-21).
- `current_user.user_id` is a string; compare as `str`.
- `SessionStartResult` has no `degraded`, so `start_session` only logs a failed persist.
- `_persist_session` and `_load_session` must also survive a blob that cannot be read (`ValueError`, and `PHIDecryptError` after 16.9). A crisis turn must never become a 500.
- `test_mvp_258_unknown_session...` works because the screen and the publish come first; keep that order in `/assess`.

**Files to declare:** the brief's list plus the three test files above.
**Real dependencies:** 16.6.
**Rulings**
1. A failed crisis persist is degraded, not a 500 (reverses P2-9) - the event is in the outbox already, and a 500 makes the caller retry and page again - cost if wrong: another worker can miss the watch.
2. `/challenge` keeps the owner check for clinicians; `/state` keeps today's role bypass - no access is widened before WS-16.14 - cost if wrong: a clinician waits for W3.
**Traps:** the rebase re-creates a missing key. A turn that is still running when the session ends, or when the user is erased, can bring the PHI blob back. Before re-creating, check that the session is still in `_active_sessions`; hand the cross-worker case to WS-16.13. Catch only the two domain exceptions in the routes. No message text in the 403 or 404 bodies.
**Hand-offs:** none open. WS-11.10 consumes the two codes exactly as written: `detail.code` `SESSION_NOT_FOUND` and `USER_ID_MISMATCH`.
**Suites:** `D/tests`, `tests/integration/test_diagnosis_vignette.py`. No Docker (fakeredis).

## WS-16.8 (ready-with-addenda)

**Stale in the brief, and the correction**
- **"`RepositoryFactory` unchanged" is wrong.** `create_postgres` and `get_default` call `PostgresDiagnosisRepository(client, schema=...)`, which the new constructor breaks; `get_default` also raises when `ENVIRONMENT=test`. Make `main.py` build the repository directly, and change the factory to take the codec. Keep `reset`, `_instance` and `get_default` for `test_batch_5_3.py::TestRepositoryFactory`.
- The real test never starts the publisher; `publish` raises "Publisher not started". Call `await publisher.start()` before the session and stop it at the end. `aggregate_id` is the user id, as the test assumes.
- The mandatory `users` columns still match `_insert_user` (slot 012 only added defaults). `event_outbox`, `pg_migrated.app_pool`, `superuser_fetch` and the JSONB codec exist as described; `pg_migrated` registers the `"default"` pool.
- **RLS on writes.** The API lets a clinician end another user's session with that user's id. The GUC is then the clinician, and the insert is refused. Wrap `save_completed_session` in `acting_as_user(str(session.user_id))` inside `end_session`. The ownership check has passed by then.
- `delete_user_data` deletes sessions first; the foreign key then cascades to the records, and the count is too low. The count test needs records first, then sessions, in one `transaction("default")`. Do it here, not in 16.13.
- `end_session` creates a new record id per call. If the Redis delete fails after the commit, a retry writes a second record and event. Use `uuid5(session_id, "diagnosis-record")` for the record. Treat a failed Redis delete after the commit as logged, not raised.
- `to_kafka_event` maps MINIMAL to MODERATE today (it is the default). The brief's table fixes it; add a case for MINIMAL and for MODERATELY_SEVERE.
- An LLM hypothesis name is free model text and would go to Kafka in `condition_name`. If the name is not one of the generator's own disorders, send "unspecified" for the name.
- `save_record` binds `json.dumps(assessment_scores)`, which the codec encodes twice; pass the object.

**Files to declare:** the brief's list. `infrastructure/repository.py` includes the factory. Add `D/tests/test_batch_5_3.py` only if the factory test changes.
**Pinned tests:** `test_postgres_record_persistence.py`, `test_end_session_persistence.py`, `test_gdpr_erasure_wiring.py` (must stay green; its in-memory count is 3).
**Real dependencies:** 16.7, **16.2 (slot 020 is still an empty `pass`; [integrator] its dependency on WS-15.3 is lane order only)**, **WS-09.7 (no `solace_security/phi_codec.py` today)**, **WS-04.8 (`runtime.phi_codec` is always `None` today)**. WS-06.5 and WS-05.2 are done.
**Rulings**
1. In a strict environment a missing codec stops the start (`StartupDependencyError("phi_codec", ...)`); there is no plaintext fallback - PHI at rest - cost if wrong: diagnosis does not start on a bad key, which is the intent.
2. A free-text hypothesis name never leaves the service - it can quote the user - cost if wrong: analytics sees "unspecified" for LLM-only hypotheses.
**Traps:** when `subscribe_all(bridge.bridge_event)` goes, keep `initialize_event_bridge`: WS-06.9 tests it. Let `EventPublishError` leave the transaction block. A dev plane without Postgres ignores `conn` and warns once. `test_postgres_record_persistence.py` patches `pr.FeatureFlags`, which is gone; drop that line. Realinfra test modules need unique file names.
**Hand-offs:** none open by this id. It answers WS-09.15 (CR-10) for this file.
**Suites:** `D/tests`, `tests/integration`, `tests/realinfra/diagnosis-service` with `SOLACE_REQUIRE_REALINFRA=1` (Docker), `tests/migrations`.

## WS-16.9 (ready-with-addenda)

**Stale in the brief, and the correction**
- The blob grows by about 10 KB per turn (probed), not 14.
- **Capping `session.messages` corrupts two results.** `end_session` returns `messages_exchanged=len(session.messages)`, and 16.8 writes those messages to Postgres. Add `messages_total: int = 0` to `SessionState`, count in `_update_session`, serialise it, and return it. The Postgres row then holds the last 50 messages; write that in the report.
- `session.safety_flags.extend(...)` adds the same flags every turn, also without bound. Append only new ones.
- **Strict detection.** The store only sees the bare `ENVIRONMENT`. In `main.py`, when `strict` and `runtime.phi_codec is None`, raise `StartupDependencyError("phi_codec", ...)` after the Redis check, so `test_mvp_095_strict_without_redis_or_events_fails_startup` keeps its order. Keep the `RuntimeError` in the store as the second guard.
- `get_session` on a blob that does not decrypt (wrong key, or plaintext in strict): log the type, treat it as unreadable, and use 16.7's fallback. Never a 500.
- The merge on a CAS conflict reads the whole committed session, so it needs the codec, not only the envelope.

**Files to declare:** the brief's list, plus `D/src/domain/models.py` (`messages_total`).
**Pinned tests:** none expected; `test_session_durability.py`, `test_phase_c_session_reconcile.py` and 16.6 and 16.7 tests build stores without a codec under `ENVIRONMENT=test`.
**Real dependencies:** 16.8, WS-09.7, WS-04.8 (else `runtime.phi_codec` is `None` and strict cannot start).
**Ruling:** without a codec outside strict, the store writes plaintext and warns once - dev must boot with the compose defaults - cost if wrong: plaintext synthetic data in a dev Redis.
**Traps:** the envelope keeps `user_id` in clear for `delete_session` and the user index; put nothing else there. Bind `owner_id` to the session's user on read as well, taken from the envelope. The crisis-watch fields of 16.6 live inside `enc`. Check that a crisis turn under strict with a working codec saves and reloads.
**Hand-offs:** none open. It answers WS-09.15 (CR-10) for this file.
**Suites:** `D/tests`, `tests/bootstrap/test_service_conformance.py -k diagnosis-service`. No Docker.

## WS-16.10 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The brief's own test contradicts its rule.** `generate()` mints new `hypothesis_id`s on every call (probed). On the small-talk turn the working set is not empty, so the turn gives a non-empty differential with new ids and replaces the old one, and `kept.hypothesis_id == second...hypothesis_id` fails. Correction: when the turn adds no symptom and no timing, do not call the generator; keep `session.differential` and return it. When the set did change, carry over the id of a hypothesis with the same name, so `/challenge` ids stay valid.
- **Timing must come from this message only.** `_extract_temporal_info` runs on `combined_text`, which adds the last five user messages. An old duration would be attached to a new symptom. Use the message alone for what is attached; the returned `temporal_info` may stay as it is.
- `generate([])` must also skip the LLM call, or the model invents a hypothesis for a greeting. Drop LLM hypotheses with an empty `criteria_met`.
- With 16.8 in place, "no symptoms" means `save_completed_session(entity, None)`: still write the session row, but no record and no event.

**Files to declare:** as in the brief, plus `D/tests/test_edge_cases.py` only for the outdated comment in `test_empty_symptoms` (its assertions still pass).
**Pinned tests:** `test_rev30_reconcile.py` (its control turn adds nothing and must keep a primary; the correction above gives that), `test_clinical_scoring_regression.py`, `test_edge_cases.py::TestFullDiagnosticWorkflow`.
**Real dependencies:** 16.9.
**Ruling:** a turn without new clinical content leaves the differential as it was - otherwise small talk rewrites a clinical signal - cost if wrong: the confidence is not recalculated on such turns.
**Traps:** the crisis raise of 16.4 keeps using this turn's names, not the working set. `max_hypotheses` and the calibration order must not change: scoring changes wait for W5 (D-05). `reasoning_chain` must still have 4 steps (`test_batch_5_1.py`, `test_api_integration.py`, `test_edge_cases.py`).
**Hand-offs:** none open.
**Suites:** `D/tests`, `tests/integration/test_diagnosis_vignette.py`, `tests/alignment/test_clinical_alignment.py`.

## WS-16.11 (ready-with-addenda)

**Stale in the brief, and the correction**
- The names match what 16.3 and 16.5 produce. The vignette message screens HIGH with `suicidal_ideation` and `suicide_plan` (probed), at layer 1, so the stub LLM is never called.
- The file docstring names `SafetyFlagRaisedEvent` as the event that downstream services react to; correct it to `CrisisDetectedEvent`, as the brief says.
- `_silenced` works only if 16.5 calls `self._publish_crisis(...)` and that method alone does the publish and the flag dispatch. Check this first.

**Files to declare:** `tests/integration/test_diagnosis_vignette.py` only. `TestSessionMessagesPersistence` replaces the `_stepN_*` methods; if an earlier task renamed one, that task had to fix it.
**Real dependencies:** 16.10 (by lane order), 16.5 (by content). It could run right after 16.5.
**Rulings:** none. **Hand-offs:** none open.
**Traps:** show the RED with the result-only checks first, as the brief says; it is the point of the task. Also assert that `event.crisis_level` is HIGH or CRITICAL.
**Suites:** `tests/integration`.

## WS-16.12 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The seeding is wrong for WS-11.10's real files.** WS-11.10 writes five files, including `assess_user_mismatch.json` (403) and `assess_session_not_found.json` (404). The brief's test seeds every `session_id` it finds, so the "not found" session exists (200, not 404) and the mismatch session gets two owners in an unordered set (a random result). Correction: seed only from contracts whose `response.status` is below 400; then add the foreign session `...d000-000000000003` for the other user. Expect at least 5 contracts.
- `auth_headers` is called with the consumer name, not an interaction. The lambda works; rename the argument.
- **The brief says the test override already has the permission; it does not.** `test_api_integration.py` sets `AuthenticatedService(permissions=["diagnosis:read"])`, so `TestServiceStatusEndpoints::test_get_status` becomes a 403. Change the override to `["service:read:diagnosis"]`.
- `find_unguarded_service_routes` returns only `GET /api/v1/diagnosis/status` today (probed), so the RED holds. ORCHESTRATOR and THERAPY have the permission.

**Files to declare:** `D/src/api.py`, the two new tests, `D/tests/test_api_integration.py` (the fixture), and `D/src/schemas.py` only for a contract mismatch. [integrator] Also `tests/contracts/expected_failures.yaml`: remove the `orchestrator-diagnosis` provider entry in the same change (strict XPASS).
**Real dependencies:** WS-11.10 (which needs WS-11.9, and consumes 16.3, 16.5 and 16.7), 16.7, 16.11. WS-07.4 and WS-05.7 are done.
**Rulings:** none needed. **Hand-offs:** none open. WS-05.10 looks for the strings `verify_provider(` and `orchestrator__diagnosis`.
**Buildable early:** the `/status` permission, its test and the fixture change need nothing but the lane. If WS-11.10 is late, land that half and keep the task open.
**Traps:** never edit a contract file here. The app runs without its lifespan, so the service must hold no Redis or Postgres object.
**Suites:** `D/tests`, `tests/contracts`.

## Work no task owns

- WS-16.F2 has no brief. It must state: flag only at HIGH or CRITICAL, keep `psychotic_features`, and map the shared categories.
- No real-stack test covers orchestrator to diagnosis to outbox to pager. Every proof here is in process or on Postgres only. Add a case to the W2 E2E once WS-11.10 and WS-13.8 are in.
- A turn that is running on another worker when a user is erased can re-create the Redis blob (16.7). Add it to WS-16.13.
- `/differential` accepts symptoms from the caller and never screens; a `self_harm` symptom there raises nothing. No task covers it. Suggested owner: WS-16.5, with a test that a mapped name raises the turn, or a Ruling that the route is unused by the pilot.
- `env-contract.yaml:411` still says 10000 after 16.3.

# Area: user


Checked against `ad419cc` (2026-12-23). Read after the brief; where it corrects the brief it wins, and a ledgered Ruling wins over both.
"Ruling" below is a proposal until the controller ledgers it. I ran the brief tests of 08.1, 08.2, 08.7 and the provider half of 14.12 from a scratch copy.
For 08.4, 08.5, 08.6 and 14.10 I read the code only.

## Order and shared files

- User lane is serial (one suite, shared files): 04.9 -> 08.1 -> 08.2 -> 08.3 -> 07.5 -> 08.4 -> 08.5 -> 08.6 -> 08.7. Slot 14.11 -> 14.10 -> 14.12 in after 08.1 (08.1 and 14.10 both edit `postgres_repository.py`).
- 07.5 is `todo` and waits for D13. Only 08.4, 08.5 and 08.6 need it. If it is late, run 08.7 straight after 08.3: 08.7's dependency on 08.6 is only the shared `api_auth.py`. Then 08.4 to 08.6 each extend `docs/api/auth.md`.
- [integrator] 14.11 before 14.10, but other tasks may land between them: slots.md adds a partial unique index on `lower(email)` for rows without `email_hash`, so there is no window for duplicate addresses and `test_mvp_106_duplicate_email_...` stays green. Without that index (the brief as written) the two must land back to back.
- [integrator] 08.7 before 14.10: `make_user` in the E2E harness finds the row by plain email until 08.7 changes it.
- `services/user-service/tests/fixtures.py`: 08.1, 14.12. `domain/service.py`: 08.3, 08.7, 14.10. `src/main.py`: 08.4, 08.6, 14.10. `test_ws14_f2_column_updates.py` and its `_pg` twin: 08.1, 08.2, 08.3, 08.4, 14.10.
- The held patches (10.2, 10.3, 10.4, 12.6) touch no file of this lane.
- All briefs: paths are Windows; run `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q` with `PYTHONPATH="$PWD:$PWD/src"`. Checkpoint with `mvp_exec.py checkpoint`.
- `UserRepository.update(user)` no longer exists (WS-14.F2) and a test forbids bringing it back. Test set-up uses `InMemoryUserRepository.overwrite(user)`; `get_by_id` returns a copy.
- Hand-off handoffs.md:126 (raw `str(e)` in results or logs) has no single owner. Split: `api_auth.py` in 08.2, `api_deps.py`, `auth.py`, `jwt_service.py` in 08.4. `event_bridge.py` and `domain/consent.py` stay unowned.

## WS-08.1 (ready-with-addenda)

**Stale in the brief**
- `User.record_login_attempt` has no production caller any more. `UserService.record_login_attempt` calls `UserRepository.record_login_failure` / `record_login_success`, and the lock is decided in SQL (`postgres_repository.py:289-310`). Doing only what the brief says turns its tests green and leaves MVP-215 open in production.
- "Real infra: no" is therefore wrong. It needs a Postgres test.
- `can_login` is live (`api_auth.login`, `oauth.py:266`, `auth.py:652`), so the reorder works as written. It also closes the Google path, where a locked pending account passes today.
- Brief RED confirmed: 4 failures, 2 passes. The two green ones are regressions, not RED.

**Do**
1. Entity: as the brief says.
2. `PostgresUserRepository.record_login_failure`, still one UPDATE and one `RETURNING login_attempts`:
   - `locked_until > now()`: change neither `login_attempts` nor `locked_until`;
   - `locked_until` set and `<= now()`: the count restarts at 1 and `locked_until` becomes NULL (or a new lock if 1 >= `$2`);
   - `locked_until` NULL: count + 1, lock at `$2`.
3. The same three branches in `InMemoryUserRepository.record_login_failure` (`tests/fixtures.py`).
4. Update the docstring of the abstract method in `infrastructure/repository.py`.

**Files (add to the brief's)**: `services/user-service/src/infrastructure/postgres_repository.py`, `services/user-service/src/infrastructure/repository.py`, `services/user-service/tests/fixtures.py`, new `tests/realinfra/accounts-roster-consent-erasure/test_mvp_215_lockout_pg.py`, plus the two pinned files below.

**Pinned tests it breaks**
- `services/user-service/tests/test_ws14_f2_column_updates.py` and `tests/realinfra/accounts-roster-consent-erasure/test_ws14_f2_column_updates_pg.py`: the row is seeded with an expired lock, so `_bad_attempt` now also writes `locked_until`. Change both sets for `_bad_attempt` to `{"login_attempts", "locked_until", "updated_at"}`. Nothing else in those files changes.

**Dependencies**: none open. Before 08.2 and before 14.10.

**Rulings**
- A failure during an active lock changes nothing. `updated_at` may still move; do not test it.
- `service.record_login_attempt` still returns True for a failure and logs `account_locked` when the count is at the maximum. Keep it.

**Hand-offs**: none addressed to it.
**Trap**: the database clock decides (`now()`), not the service clock. Keep the comparison in SQL.
**Proof**: new unit file, new `_pg` file (expired lock resets to 1; five more lock again; three failures in an active lock leave the row; five parallel failures count to 5), user-service suite, real-infra `accounts-roster-consent-erasure`.

## WS-08.2 (ready-with-addenda)

**Stale in the brief**
- The test kit mounts routers wrongly. `auth_router` already carries `/api/v1` and already includes the OAuth router (`api_auth.py`, end of file); `main.ROUTERS` mounts it at `""`. As written every request is a 404. Replace the `routers = ...` and `if not any(...)` lines with `routers = [(auth_router, "")]` and drop the `oauth_router` import.
- Strict cases raise `StartupDependencyError: cors: CORS_ALLOWED_ORIGINS ...` while the app is built. Add `monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example.test")` to every strict case. With both fixes the RED is real: staging answers 200, production 401, body-only verify-email 422.
- The gate must not use the bare `is_strict_environment()`. Binding rule: strict when `USER_SERVICE_ENV` OR `ENVIRONMENT` is staging or production. Add one helper in `api_deps.py`: `is_strict_environment(os.environ.get("USER_SERVICE_ENV") or "") or is_strict_environment()` (same as `SessionConfig` in `auth.py`). Add a case with only `USER_SERVICE_ENV=production` set. Do not read it from `request`: tests call `login()` with `request=object()`.
- `TokenResponse` is already in `api_deps.py`. No move.
- `test_api.py` has no login assertion on a string `detail`, and its app is a plain `FastAPI()`, so it keeps `{"detail": ...}` after 04.9. No edit there.
- verify-email is at `api_auth.py`, not `api.py:1005`.

**Files (add)**: the two `test_ws14_f2_column_updates*` files: `NO_LOGIN` and the f-string in `_login` pin the old string detail. Compare `error.detail["code"]`.

**Dependencies**: 08.1; **04.9 (todo) is a hard one**, because every assertion on `r.json()["error"]` needs the edge envelope. 14.6 is done and `UserService.verify_email(None, token)` works (handoffs.md:218).

**Rulings**
- Order in `login`: unknown account (dummy verify, 401), blocked for any reason but verification (dummy verify, 401), password (401, counted), strict and unverified (403 `EMAIL_NOT_VERIFIED`). The 403 comes before the rehash, before `record_login_success` and before the session: it writes nothing.
- Message stays "Invalid email or password"; only the code is new. A login refused by `record_login_success` is 401 `INVALID_CREDENTIALS` too.
- verify-email: `VERIFICATION_FAILED` (the store failed) is 503 `VERIFICATION_UNAVAILABLE`; every other failure is 400 `INVALID_VERIFICATION_TOKEN`. Telling a user their good link is bad would lock them out in strict.
- `VerifyEmailRequest.token` has `min_length=1, max_length=512`. The body wins over the query. Neither present is 422.
- Remove `str(e)` from logs and results in `api_auth.py` while you are there (refresh errors: 08.5 finishes them).

**Hand-offs**: handoffs.md:218 (closed by this), :126 (the `api_auth.py` part).
**Traps**: a dev login of an unverified account must still work. E2E `make_user(verified=False)` has no stack caller, so the strict gate breaks no E2E test. The strict E2E needs either the SQL shortcut or 13.12 for verification.
**Proof**: new file, user-service suite, `_pg` f2 file, `tests/bootstrap -k user-service`.

## WS-08.3 (ready-with-addenda)

**Stale in the brief**
- Missed call sites: `api.py:231` (`POST /users/account-setup`, added by WS-14.9), `domain/service.py:781` (`change_password` verify) and `domain/service.py:514` (provisioning CLI). R-5 has no WS-14 task, so take the first two here.
- `auth.py:642` (`AuthenticationService.authenticate`) is not called by any route. Leave it.

**Files (add)**: `services/user-service/src/api.py`, `services/user-service/src/domain/service.py`, and the password fakes that lack async methods: `tests/test_service.py` (line 35), `tests/test_ws14_f2_column_updates.py` (line 41), `tests/realinfra/accounts-roster-consent-erasure/test_ws14_f2_column_updates_pg.py`. `test_auth_timing_health.py` is already declared.

**Dependencies**: 08.2 (test kit). Nothing else.

**Rulings**
- Use one `ThreadPoolExecutor(max_workers=max_concurrent_hashes)` per `PasswordService` with `loop.run_in_executor`, not `asyncio.to_thread` plus a semaphore. Waiting logins would otherwise fill the loop's default executor, which also resolves DNS for Postgres and HTTP. The brief's `peak == 2` test still holds.
- Run the call through `contextvars.copy_context().run` so log lines keep the request id.
- `provision_privileged_account` keeps the sync hash: it runs in a CLI.
- No try/except fallback to the sync methods for fakes that lack the async ones. Fix the fakes.

**Hand-offs**: none.
**Traps**: `ticks >= 8` needs a quiet machine; run this file alone if it flakes, and do not lower the number. The dummy hash and verify must both be awaited on the unknown and blocked paths, or the timing test's call counts fail.
**Proof**: new file with a fourth route case (`/api/v1/users/me/password`) and an account-setup case, user-service suite, `_pg` f2 file.

## WS-08.4 (blocked)

Blocked only by WS-07.5 (`todo`, held for D13). `TokenBlacklist.revoke_session`, `is_session_revoked` and `build_token_blacklist` do not exist yet. Ready the moment they land.

**Way out without the owner**: land the undisputed part of 07.5 first (the `revoke_session` API, `build_token_blacklist`, `configure_token_blacklist`, strict refusal, no URL in logs). D13 decides only what the shared check in other services does on a Redis error. 08.4's own routes fail closed under D-26, which is decided. 08.4 needs nothing from D13 itself.

**Stale in the brief**
- `jwt_service.py` has the local blacklist classes as described. The shared classes match them in constructor and `token_blacklist:` prefix; re-export them.
- `start_identity` must use `_is_strict(runtime.spec.environment)` (own env OR bare `ENVIRONMENT`), not `is_strict_environment(...)` alone.
- Strict without Redis must stay a `StartupDependencyError("redis", "... REDIS_URL")`. It is a `RuntimeError`, so the brief's test matches and `test_mvp_107_runtime_adoption.py` stays green.
- No dependency on WS-14.10 (R-14-13): the brief's real-infra test uses in-memory users and real Redis only. Copy the `ENCRYPTION_*` test values only if you add a Postgres user write.
- `test_refresh_rotation.py` calls `refresh_token()` directly with a fake session manager. Rewrite on the kit, as the brief says.

**Files (add)**: `src/main.py` (`ServiceState`: `token_blacklist`, `session_revoker` = None), and the tests that build their own state or call `login()` directly and so need a `session_revoker` and a session with an id: `tests/test_api.py`, `tests/test_oauth_endpoints.py`, `tests/test_mvp_107_single_rate_limiter.py`, `tests/test_ws14_f2_column_updates.py`, the `_pg` twin (`create_session` returns None there today), `tests/test_auth_timing_health.py`, `tests/test_redis_session_ttl.py`, `tests/test_jwt_service.py`.

**Rulings**
- **Revoke-token** (handoffs.md:62): `JWTService.revoke_token` raises `TokenInvalidError` for a token it cannot verify or that has no jti (401), returns True for an expired one, and raises `IdentityBackendUnavailable` for a missing or failing store (503). RED: `Bearer <garbage>` gives 503 today.
- **Overlapping login** (handoffs.md:286, unowned; take it here): after `create_session`, re-read the user. If the account is gone, no longer usable, or its hash is neither the one just verified nor this login's own rehash, revoke the new session and answer 401. Checking before the session is created leaves a gap; after it, either this check or the password change's `revoke_all` sees the session. The f2 `_login` helpers assert `sessions.created == []` on a refusal: let the fake drop revoked sessions.
- **Session index**: `RedisSessionManager.create_session` reads and rewrites a JSON list, so two parallel logins can lose one session id, and then "revoke all" misses a live session. Make `user_sessions:<uid>` a sorted set (ZADD, ZRANGE, ZREM, EXPIRE; score = creation time). Rewrite the JSON assertion in `test_redis_session_ttl.py` on fakeredis. Add a test with 5 parallel logins and one `revoke_all`.
- `revoke_all` writes every sid key first and deletes the records after, so a failure can be retried.
- TTL of the sid key uses the configured access-token lifetime (up to 1440 minutes), not 15.
- Password changed but revocation failed: 503 `IDENTITY_BACKEND_UNAVAILABLE`, message says the password was changed, and one ERROR log line. Same for account deletion.
- `JWTService.refresh_access_token` (no route uses it, `test_jwt_service.py` does) must carry `sid`, `amr` and `mfa` over, or it mints a token no session revocation can reach.
- `generate_token_pair` logs the raw email today. Drop that field.

**Hand-offs**: :62, :126 (`api_deps.py`, `auth.py`, `jwt_service.py`), :286.
**Traps**: the blacklist error mapping must not turn "revoked" into 503; catch only around the lookup, and let `CancelledError` pass. After the deploy, old refresh tokens without `sid` are refused and users log in again; nothing is deployed, so accept it. `tests/realinfra/identity-auth-mfa` runs in its own pytest process.
**Proof**: both new files, user-service suite, `tests/solace_security`, `tests/bootstrap -k user-service`, real-infra `identity-auth-mfa` and `service-auth-authz`.

## WS-08.5 (ready-with-addenda)

**Stale in the brief**
- Tests call `state.user_repository.update(user)`: use `overwrite(user)` (two places).
- "`update_activity` re-sets `user_sessions:<uid>` with `ex=`": do not. Use `EXPIRE` on the index (see 08.4's sorted set). A read and rewrite can lose a session id.

**Files (add)**: `services/user-service/tests/test_redis_session_ttl.py` (its `_RedisAccurateFake` has no `expire`; move the update test to fakeredis).

**Dependencies**: 08.4. Not separable: it needs `sid` and `SessionRevoker`.

**Rulings**
- **Do not resurrect a revoked session.** `update_activity` reads the record and writes it back. A logout in between deletes the record and the write restores it. The sid key expires after about 16 minutes and the refresh token lives 30 days, so the session would come back. Write with `set(..., xx=True)`, and answer 401 `SESSION_EXPIRED` when it returns None. Make `update_activity` return bool in both managers. Test: delete the key between read and write.
- `get_by_id` returns None for a deleted user: treat it as `ACCOUNT_UNAVAILABLE` and revoke the session.
- `can_refresh`: ACTIVE only; pending only outside strict, through 08.2's helper.
- A database error on the re-read must not mint. Let it be the runtime's 500 or map it to 503; never fall back to the token's own claims.

**Hand-offs**: :126 (last `str(e)` in `refresh_token`).
**Trap**: check the type before `is_blacklisted` and before the sid check, or a revoked access token still reaches the reuse branch.
**Proof**: new file, user-service suite.

## WS-08.6 (ready-with-addenda)

**Stale in the brief**
- It says to drop the "revoke" substring logic, but not the other half: `refresh_token` also calls `jwt_service.revoke_token(request_data.refresh_token)` before minting. Delete that call. With it, every retry inside the grace period is refused as revoked.
- Strictness: `_is_strict(...)`, as in 08.4.

**Files (add)**: `src/main.py` (`ServiceState.rotation_store = None`), and the hand-built states that call `/auth/refresh`: `tests/test_api.py`; check `tests/test_oauth_endpoints.py`.

**Dependencies**: 08.5. `redis_url` fixture exists (`solace_testing/realinfra.py:546`).

**Rulings**
- `consume` runs last, after the type, sid, session and account checks and after `update_activity`. A refused token consumes nothing.
- A missing rotation store on app state is 503, never "rotate anyway".
- Accept bytes and str from Lua. The runtime client uses `decode_responses=True`, but nothing forces a test client to.
- `payload.expires_at` missing or past: 401, never a key without a TTL.

**Hand-offs**: none.
**Traps**: fakeredis here has no Lua (`eval` raises ResponseError), so the Lua path is proven only by the real-infra file. Do not add a non-atomic fallback for it. Pass `child_jti` as an argument, never in the key.
**Proof**: both new files, rewritten `test_refresh_rotation.py`, user-service suite, real-infra `identity-auth-mfa`.

## WS-08.7 (ready-with-addenda)

The code change is small, but as written it stops clinician provisioning, breaks the E2E harness and leaves the timing oracle open.

**Stale in the brief**
- **`EMAIL_REGEX` must stay.** `scripts/provision_clinician.py:35` imports it. Without it the CLI fails on import, no clinician can be provisioned and nobody is paged.
- **The entity must not call `normalize_email`.** `email_validator` refuses special-use domains (`.invalid`, `.test`, `.localhost`), also with `globally_deliverable=False` (checked on 2.2.0). `User(...)` is also built from every row read, by the CLI and by many tests at `@test.invalid`. The CLI never calls `allow_special_use_tlds`, so E2E provisioning would fail too.
- `register` returns no `user_id` after this. `src/solace_testing/e2e.py` `make_user` expects 201 and reads `user_id`: every stack test would fail at hop `register`.
- `test_oauth_endpoints.py` has three `201` assertions (257, 305, 333), not two. `test_mvp_107_single_rate_limiter.py:213` also asserts 201.
- `docs/api/` does not exist; create it. `docs/API-HANDOFF.md:31` still says 201 (owner WS-11.15).

**Files (add)**: `services/user-service/src/domain/service.py`, `src/solace_testing/e2e.py`, `tests/solace_testing/test_mvp_039_crisis_helpers.py` (its fake register answers 201 with a `user_id`), `services/user-service/tests/test_mvp_107_single_rate_limiter.py`.

**Dependencies**
- 08.2 (test kit), 08.3 (async hash). 08.4 to 08.6 only for file order.
- **WS-13.12 (todo) for the harness**, so that verification mail arrives (handoffs.md:238). `make_user` then takes the `user_id` from the emailed link. [integrator] WS-05.F2 (end of W1) removes the SQL shortcut and its manifest line; if it has not run, 08.7 leaves the shortcut and waits. Without 13.12 the shortcut has no id to update, and after 14.10 it cannot find the row by email either.

**Rulings**
- `normalize_email` is the request rule (register, resend). Return `result.ascii_email.lower()`, so an internationalised domain is stored in the form mail servers accept.
- `User.validate_email` keeps a widened `EMAIL_REGEX`, used with `fullmatch`, then lower-cases: local part `[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+`, domain `[A-Za-z0-9.-]+\.[A-Za-z][A-Za-z0-9-]+`. No comma, space or angle bracket can enter: the address becomes a mail recipient. Add a test that everything `normalize_email` accepts, the entity accepts.
- `normalize_locale` uses `re.IGNORECASE | re.ASCII` and `fullmatch` (Ruling of 2026-12-01). It must agree with `solace_clinical.resources.canonical_locale`; add a parity test over a small table and do not import it in production code.
- **Timing (R-2, unowned; take it here).** `create_user` awaits the verification email, up to 10 s, so a new address answers slowly and a known one at once. Add `send_verification_email: bool = True` to `create_user`; `register` passes False and sends it from a `BackgroundTasks` task that catches and logs `error_type` only. OAuth keeps the default.
- **Notice to the existing owner (R-3, unowned; take the service method here).** Add `UserService.send_account_exists_email(user) -> bool` beside `_send_verification_email`, template `account_exists`, variables `display_name` and `login_link`. The template itself (R-4) is notification's; until it exists the call fails, is logged and changes nothing in the 202.
- One notice per address through the existing resend throttle (3 an hour), or register becomes an email bomb.
- `make_user(verified=False)`: take the id from the access token's `sub`.

**Hand-offs**: none addressed. Leaves one for WS-11.15 (API-HANDOFF) and one for the web client (no `user_id` from register).
**Traps**: `CREATE_FAILED` is 503 `REGISTRATION_UNAVAILABLE`; the 400 goes away. Without a stack run the harness change is unproven: rebuild the user-service image and run `tests/e2e/test_w0_boot_smoke.py` once.
**Proof**: both new files, user-service suite, `tests/solace_testing`, `test_mvp_105_provision_cli.py` and its `_pg` twin, one dev stack boot smoke.

## WS-14.10 (ready-with-addenda)

**Stale in the brief**
- There is no `users.update(...)`. The rotation test must use `await users.update_profile(user.user_id, display_name="Rotated")`.
- Writers of PII today: `save`, `save_with_preferences` (both through `_user_insert_args`), `update_profile`, `anonymize`. `anonymize` writes literals in SQL: bind the encrypted values and the new `email_hash` instead. `mark_email_verified`, `update_profile` and `complete_email_verification` return or read rows; the first two decrypt.
- Readers: `_row_to_entity` (all User reads) and the static `_row_to_contact` (roster, care team). Change those two and the list in the brief is covered.
- `main.py` line numbers moved; the REV-12 block and both keys are at 212-238. `test_config.py` sets `USER_SERVICE_FIELD_ENCRYPTION_KEY`, which stays harmless (`extra="ignore"`).
- `password_hash` stays plain, so `replace_password_hash` keeps working (handoffs.md:287).

**Files (add)**
- `services/user-service/src/domain/service.py` (care-team ruling)
- `scripts/provision_clinician.py`: call `get_phi_codec(strict=...)` ([integrator] no runtime runs here, so pass own `USER_SERVICE_ENV` OR bare `ENVIRONMENT`) in `default_service_factory` before the pool opens, and add `PHIConfigError` to `_SAFE_ERRORS`. A bad key must stop the CLI before it writes anything.
- `services/user-service/tests/test_mvp_105_provision_cli.py` (only if it runs the default factory)
- Real-infra files that read or seed plain PII: `conftest.py` `seed_user` (encrypt, set `email_hash` and `encryption_key_id`; otherwise `get_by_email` finds no seeded user and the f2 `_login` and `_google` cases fail), `test_mvp_105_provision_cli_pg.py` (`WHERE email = $1` in five queries becomes `email_hash`), `test_mvp_034_registration_schema.py` (asserts `encryption_key_id == "none"`), `test_ws14_f2_column_updates_pg.py` (the erasure test compares raw columns and compares the whole row after a second erasure; compare decrypted values, because each encryption has a new nonce).

**Dependencies**: 14.11, 09.7, 09.8, 04.8, all `todo`. 08.1 first (same file). 14.6, 14.8, 14.9 are done.
- Dev keys: compose sets `ENCRYPTION_MASTER_KEY` and `ENCRYPTION_SEARCH_HASH_SALT` to empty in dev, and the codec refuses an empty key. After 14.10 a plain dev stack could not register anyone. A synthetic dev default must be in `docker-compose.yml` and `deploy/env/env-contract.yaml` first (refused by the strict guards). WS-04.8 takes it (its ruling 1 in platform.md).

**Rulings**
- **Key id.** A profile change writes only its own columns (pinned by WS-14.F2) while the row's `encryption_key_id` is the active key. If the row is under another key, re-encrypt all four PII columns under the active key in one transaction with the row locked (`FOR UPDATE`), then set the key id. Otherwise the id claims a key that some columns do not use, and retiring the old key on that evidence loses the clinician's address. Extend the rotation test: after the change all four columns start with `enc:v1:test-k2:`.
- **The roster must survive one bad row.** In `list_on_call_roster` and `list_care_team`, a row that fails to decrypt is skipped with an ERROR log (user id and field only). If rows existed and none could be read, raise. An empty list must still mean that nobody is on call. The brief's "a decrypt failure propagates" holds for every single-user read.
- **Care team of an unreadable patient**: `get_care_team` catches `PHIDecryptError` from the patient read and returns the clinicians with null contact fields and `crisis_contact_consent=False`, with an ERROR log. The clinicians are still paged.
- No backfill: D-01, no deployed database. A plain row without `email_hash` cannot log in; say in the README that dev volumes must be recreated.
- `save()` raises `DuplicateEntityError` with `from None`, like `save_with_preferences`: asyncpg's text quotes the values.

**Hand-offs**: :287. Leaves R-14-4 for WS-03 (retire the two Fernet names in the contract and compose; harmless until then).
**Traps**: changing `ENCRYPTION_SEARCH_HASH_SALT` later makes every login fail, so put that in the README. The search hash uses `strip().lower()`: use the one helper for writes and lookups. The static guard allows `UPDATE ... users` only in `postgres_repository.py`. Keep `encryption_service.py` and its tests; only the wiring goes.
**Proof**: both new files plus tests for the four rulings, user-service suite, real-infra `accounts-roster-consent-erasure`, `tests/integration/test_phi_encryption_activation.py`, `tests/bootstrap -k user-service`, one dev boot smoke with a clinician provisioned through the CLI.

## WS-14.12 (ready-with-addenda)

**Stale in the brief**
- The provider test's seed loop reads UUIDs from `path`, but the contracts use `{user_id}` and `path_example`. As written: care-team answers 404 instead of 200. Seed the ids in `path_example` of contracts whose response status is 200, and nothing for the others: `00000000-0000-4000-a000-0000000004f4` must stay unknown (Ruling of 2026-12-01, handoffs.md:147, 153). With that, the test passes on today's code.
- So the provider test is a check, not a RED. The RED is the Postgres test. Do not report the provider test as RED.
- `ConsentRecord.expires_at` exists. `has_active_consent` ignores expiry, which did not matter while the column did not exist.

**Files (add)**: `services/user-service/tests/fixtures.py` (`InMemoryConsentRepository.has_active_consent` uses `is_active()`), and [integrator] `tests/contracts/expected_failures.yaml` when WS-05.10 has landed: remove the `notification-user` provider entry in the same change (strict XPASS).

**Dependencies**: 14.11 (columns) and 14.10 (same file, codec keys for the user rows). 05.10 is not needed: `verify_provider` exists. 05.10's coverage guard needs this file.

**Rulings**
- An expired consent is not consent. `has_active_consent` also selects `expires_at` of the latest record and answers False when it has passed, on the database clock. It matches `ConsentRecord.is_active()`. The clinicians are still paged; only the patient's contact details are withheld. Do not fall back to an older record.
- Use a real service token in the provider test instead of `dependency_overrides`: `auth_headers("notification")` maps to `notification-service`, built like `_service_token` in `test_mvp_103_roster_api.py`. The override would hide a permission change that stops all pages.
- Add one case with a granted `crisis_contact` consent: identity fields filled in. The contract file covers only the refusal.

**Hand-offs**: :147, :153, :156 and the repeats at :158 and :159. The 404 body is exactly `{"code": "USER_NOT_FOUND"}` at the top level, a direct `JSONResponse` that 04.9 does not wrap.
**Trap**: `GET` of a user's consent records fails on real Postgres until this lands (the integer `version` does not validate), so anything that reads consent history through the API waits for it. `document_version` is `VARCHAR(20)`, and `version` has no length limit in the model: an over-long version must be a refusal, not a 500.
**Proof**: the two new files, `test_consent.py`, user-service suite, `tests/contracts`, real-infra `accounts-roster-consent-erasure`.

## Work no task owns

- Notification template `account_exists` (R-4): `services/notification-service/src/domain/templates.py`.
- Verification mail is sent once with no retry. Moving it to a background task (08.7) keeps that; the resend route is the recovery.
- `delete_user` answers USER_NOT_FOUND on a retry once the users row is erased, so preferences or assignments left by a failed first try stay (handoffs.md:285). WS-14.15 (W3) looks like the owner; confirm.
- `str(e)` in `event_bridge.py` and `domain/consent.py` (handoffs.md:126).
- `docs/API-HANDOFF.md:31` (register 201 with `user_id`): name WS-11.15.

# Area: memory-personality-analytics


Checked against `ad419cc` by a read-only scout. Read each section after its brief. Where it corrects the brief against the code, it wins; a recorded Ruling in `ledger/progress.md` wins over both. Every "Ruling" below is a proposal until the controller ledgers it. Nothing ran against Postgres, Kafka or Docker; what I ran is said in place.

The verdict in a heading is about the brief. **blocked** means that nothing useful can be built before an unfinished task lands.

## Order and shared files

- **Can start now:** 17.4, 17.8, 18.9 (their dependencies are done). Then 18.10, 18.11.
- [integrator] **Gate R-33 (D15):** "the WS-17 crisis consumers" wait for the clinical packet and the owner's acceptance. That is 17.7 (screens messages with the lexicon) and 17.9 (puts the crisis categories in the context). The other tasks here are not behind it.
- **Memory lane (serial, all share `domain/service.py`, `postgres_repo.py` or `api.py`):** 17.4, 17.5, 17.6, 17.7, 17.9. 17.8 touches only `context_assembler.py`, so it can run next to 17.4 or 17.5; it must land before 17.9. 17.17 and 17.18 add test files only.
- **Personality lane (serial):** 18.4, 18.5, 18.6, 18.7, 18.8. **Analytics lane (serial):** 18.9, 18.10, 18.11. The three lanes share no source file.
- **Codec chain for 17.5 and 18.4:** WS-09.7, WS-09.8, then WS-04.8, plus the slots 17.3 (018) and 18.3 (021). All four are `todo`. `solace_security/phi_codec.py` does not exist today and `runtime.phi_codec` is always `None` (`bootstrap.py:153`).
- **No held patch (WS-10.2 to 10.5, 12.6) touches these three services.** WS-12.3 batch 3 can change the lexicon and `tests/clinical/crisis_phrases_v1.yaml`, which 17.7 reads.
- **Do not deploy or run a long-lived stack between 18.9 and 18.11.** See 18.9.

## Rules for every task here

- **Commands.** The PowerShell lines in the briefs are stale. Use:
  ```bash
  export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
  .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q
  ```
  Add `SOLACE_REQUIRE_REALINFRA=1` for real infra. Run each `tests/realinfra/<dir>` in its own process. Checkpoint with `.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`.
- **`StartupDependencyError` takes two arguments, `(component, reason)`** (`runtime/spec.py:69`). The one-argument calls in 17.5 and 18.4 raise `TypeError`.
- **Strict means own environment OR bare `ENVIRONMENT`.** The briefs check only `settings.environment`. Use `is_strict_environment(settings.environment) or is_strict_environment()`, as the other services do, and add one test case with the bare variable strict.
- **`verify_provider` calls `auth_headers(contract.consumer)`, not `auth_headers(interaction)`** (`solace_testing/contracts.py:691`). The `owners[interaction]` lookup in 17.17, 17.18 and 18.8 raises `KeyError`. Use the pattern in 17.17 below.
- **`tests/contracts/expected_failures.yaml`** will exist after WS-05.10, and an entry that passes before its wave fails as `XPASS(strict)`. The task that adds a provider verification must remove that pair's entry in the same change, so 17.17, 17.18 and 18.8 declare this file.
- **`_get_jwt_manager` is an `lru_cache`.** The contract tests clear it before they set `AUTH_SECRET_KEY` but not after. Use a fixture that clears it on teardown too, or later tests in the process keep the synthetic secret.
- Never log or return `str(exc)`. Log `error_type`. `logger.exception` also prints the exception text and its cause: replace it on every line you touch.

## WS-17.4 (ready-with-addenda)

**Stale or wrong in the brief**
- The defect and the line numbers hold (`api.py:55, 80, 111, 138, 162, 187, 214, 243, 280`).
- The brief leaves out one request that is addressed to WS-17 for W2 phase B (WS-07 plan, request table): memory `GET /status` must use `require_service_permission(ServicePermission.READ_MEMORY.value)`. WS-07.9 (W4) fails without it and no other WS-17 task names it. Do it here; it is one dependency.

**Files to declare**
- `services/memory_service/src/api.py`, `services/memory_service/tests/conftest.py` (append; it holds the WS-17.2 fixtures), `services/memory_service/tests/test_mvp_059_api_ownership.py` (new). No existing test pins the 403s.

**Real dependencies:** none open (WS-07.4 is done).

**Must do**
- Tests to add: a non-owner with role `user` gets 403 on **every** route, not only `/context`; a clinician gets 403 on DELETE of another user; an obo principal (`roles=["user"]`, `via_service` set) reaches its own user only; `/status` refuses a service without `READ_MEMORY`; `find_unguarded_service_routes(app) == []`.
- Keep `_authorize` as the first statement of the handler, before the log line and the service call.
- `Role` is a `str` enum; pass `.value` and compare strings on both sides.

**Rulings to take**
- Keep the clinician and admin bypass as it is (D-21, WS-17.12 replaces it in W3). From 17.5 on, RLS runs as the caller, so staff reads of another user come back empty and staff writes fail with 503. Do not "fix" that by switching the RLS user to the subject: it would give every clinician access to every user. Cost if wrong: staff access to memory does not work until W3.

**Hand-offs:** none open. **Proof:** the new file, then `services/memory_service/tests`.

## WS-17.5 (ready-with-addenda)

**Stale or wrong in the brief**
- `StartupDependencyError("memory-service requires ...")` needs a component: `("postgres", "...")` when the pool is missing, `("phi_codec", "...")` when the codec is missing.
- "Raise when strict" must include the bare `ENVIRONMENT` (see the rules above).
- "Do not touch `delete_user_data`" leaves a hole, see the first ruling.
- The migrated column widths are `tier` 30, `content_type` 30, `retention_category` 20. `StoreMemoryRequest.content_type` has no limit, so a long value becomes a 503 from Postgres. Add `max_length=30` in `schemas.py`.

**Files to declare** (beyond the brief)
- `services/memory_service/tests/test_mvp_if03_repo_shared_pool.py`: builds `PostgresRepository()` with no codec three times. Pass `codec=FakeCodec()`; change nothing else. Its bind-error test must stay as strict.
- `services/memory_service/tests/test_infrastructure.py` (named in the brief, two constructions).
- `services/memory_service/src/schemas.py` (`content_type` limit).

**Real dependencies:** WS-17.3 (slot 018 and `tests/realinfra/memory-service/conftest.py`), WS-17.4, WS-09.7, WS-04.8.

**Must do**
- The repository's `_CoreSession` accepts the PostgreSQL `insert(...).on_conflict_do_update(...)`: I compiled one; it is an `Insert`, and the conflict clause adds no parameters. Use `excluded.<column>` in `set_`, so no extra value is bound. Do not update `id`, `user_id` or `created_at` on conflict.
- JSONB values are Python objects: the pool codec serializes them. Pass the envelope as a plain `str`, never `json.dumps(envelope)`.
- Use `Float`, `Integer` and `JSONB` in the Table objects, not `Numeric` and `JSON`. `test_rev29_a4_reconcile.py` and `test_decay_unit_consistency.py` compile `apply_batch_decay` against these tables; keep them green.
- Two sessions of different users with the same `session_id`: the upsert hits the RLS policy and raises. That is right. Cover it in the real-infra file.
- `add_message`: write first, then append to tier 3, tier 2, `session.messages` and Redis. Today the appends come first.
- `consolidate` writes the summary, then each fact. A failure in the middle raises; a retry updates the summary but can store a fact twice. Accept this and say so in the report. Do not derive a fact id from the fact text: a hash of PHI is guessable.
- `consolidate` reads `fact.get("category", "general")`, but the pipeline names the key `fact_type` (`consolidation.py:395`), so every fact is stored as `general`. Read `fact_type`.
- `end_session` calls `consolidate` before it removes the session, so after a 503 the session is still open and the call can be repeated. Keep that order.
- 503 mapping: use one small context manager in `api.py` around each service call. `main.py` may not register an exception handler (IF-01).
- `MemoryPersistenceError` has a fixed message. Keep the original only as `__cause__`, and log `error_type`.
- `docker-compose.yml:43` gives `ENCRYPTION_MASTER_KEY` an empty dev default. Without a key the codec is `None` in dev, so memory runs without durable storage. Log one WARNING `memory_persistence_disabled` with the missing component.

**Rulings to take**
- Fix `delete_user_data` here, although the brief gives it to WS-17.11: drop the DELETE on `user_facts` (no such table, so every real erasure fails) and add one on `memory_user_profiles`; keep the 4-tuple. From this task on the service stores real rows, and WS-17.11 is W3. Add a real-infra test: store, erase, no rows left, another user's rows untouched. Cost if wrong: two lines that WS-17.11 rewrites.
- `store_therapeutic_event` raises `NotImplementedError` before any SQL, as 18.4 does for its dead writers. It has no caller, it would write the title and description in clear text, and WS-17.15 deletes it. This, with 17.3's RLS tests, answers the hand-off on `therapeutic_events`. Cost if wrong: one method to restore.

**Hand-offs:** `(from WS-17.2 real-PG probe W172-REP-1)` for 17.5/17.6/17.11: tick 17.5's part.

**Proof:** both new files, `services/memory_service/tests`, `tests/realinfra/memory-service`, `tests/integration/test_session_lifecycle.py`, `tests/integration/test_phi_encryption_activation.py`, `tests/bootstrap/test_service_conformance.py -k memory`. `test_mvp_055_codec_adoption.py` comes in W3; skip it.

## WS-17.6 (ready-with-addenda)

**Stale or wrong in the brief**
- "Tier 4 reads come from `session_summaries`" loses records. `POST /store` with `tier_4_episodic` writes to `memory_records`, so nothing could read them again. Read tier 4 from both places and merge newest first.
- `_row_to_memory_record` must also map `is_safety_critical`. The brief lists only `id` and `record_metadata`. Without it a reloaded crisis record looks ordinary to 17.7's eviction.
- `get_session_records` has `limit=500` today. Keep the parameter.

**Files to declare:** as in the brief. No existing test pins the read signatures or the fallback.

**Real dependencies:** WS-17.5.

**Must do**
- Other reads fall back silently too: `start_session` (session number restarts at 1), `_get_previous_session_summary` and `get_user_profile`. With a repository configured they all raise `MemoryPersistenceError`, and the route answers 503. Test each.
- A non-`str` value in a PHI column (the server default `{}` is a dict) raises; do not treat it as empty metadata.
- Order by `created_at DESC, id DESC`, so paging is stable when two rows have the same time.
- Apply `since`, `session_id` and `min_importance` to summary rows as well (`session_date`; importance 0.8, the value `consolidate` gives a summary).
- The API builds `RetentionCategory(r.retention_category)`. `/store` and the consolidation facts only write its four values, so no change is needed. Do not add values.
- A decryption failure is a 503 for the whole request. Log the row id and `error_type`.

**Rulings to take**
- Archived rows stay out of `/retrieve`, as today. 17.9's safety query must include them.

**Hand-offs:** the same W172-REP-1 line; tick 17.6's part. **Proof:** both new files, then the 17.5 list.

## WS-17.7 (ready-with-addenda)

**Checked:** with today's lexicon (1.0.0) and the phrase file (435 positive, 180 negative), every positive phrase is retained and has at least one category; five negatives (indices 31, 74, 75, 78, 162) are over-retained, which D-05 accepts. The brief's four plus two example texts all screen HIGH or CRITICAL. Screening 50,000 characters takes about 20 ms.

**Stale or wrong in the brief**
- `ids=lambda p: p["text"][:40]` prints crisis phrases in test names, logs and reports. Use the index: `ids=[f"positive-{i}" for i in range(len(PHRASES["positive"]))]`. The first parametrized test needs index ids as well.
- The line numbers moved: `store_memory` is 150-154, `add_message` 374-378 and 385-390, `_enforce_tier_limit` 744-749.

**Files to declare:** as in the brief. `test_safety_override.py` stays unedited.

**Real dependencies:** gate R-33, WS-17.5, and WS-12.3 closed (batch 3 can still change the phrases). It shares `service.py` with 17.6: run after it.

**Must do**
- Set `crisis_categories`, `lexicon_version` and `crisis_source` **after** the caller's metadata, and drop these three keys from the caller's metadata when the text is not a crisis. Today `**metadata` comes last in `add_message`, so a caller can overwrite them, and 17.9 puts these values in the LLM prompt.
- Screen facts too. `consolidate` stores fact texts taken word for word from the messages through `store_user_fact`, which bypasses both classifiers. Run `_classify_crisis` on each fact and set permanent, 1.0 and `is_safety_critical`.
- Test the write: with `recording_cpm` and `fake_codec`, the INSERT for a crisis message has `is_safety_critical` True.
- Evict from the cache with the same helper in both places; it must also protect rows that 17.6 loads. `_update_working_memory` still drops after 20 entries: that is the ephemeral tier, leave it.
- Log the event with ids and `lexicon_version` only. No categories, no text.

**Rulings to take**
- Screen every role. An assistant message that lists the en-US crisis resources screens HIGH (I ran it), so it is kept for good too. That is over-retention, which D-05 accepts. 17.9 leaves such rows out of the crisis history.
- `permanent` and safety-critical records are never evicted, so a user can grow their own cache without limit through `/store`. Accept it for now and note it for WS-17.16. Cost if wrong: memory use in one process.

**Hand-offs:** none open. **Proof:** the new file, `services/memory_service/tests`, `tests/integration/test_session_lifecycle.py`.

## WS-17.8 (ready-with-addenda)

**Checked:** the RED is as the brief says: at budget 4000 today's code keeps turns 0 to 7, drops 18 and 19, and puts the current message before the history.

**Stale or wrong in the brief**
- One more way to lose the newest turns is not covered. The current message has no budget of its own. With a 10,000-character message and budget 4000, `_assemble_sections` cuts the history section from its **end** (I ran it: 1490 tokens become 1359). After the fix the newest turns are at the end, so this cut would drop exactly them.

**Files to declare:** as in the brief. `test_context_assembler.py` stays unedited: it calls `_build_recent_messages_section(working, session, budget=...)` and `_assemble_sections(sections, budget=...)` directly, so new parameters need defaults (`current_message: str | None = None`), and unknown section types must still render (put them last).

**Real dependencies:** none. Can start now.

**Must do**
- Build the history last, with budget `min(allocation.recent_messages, token_budget - tokens of the other sections with priority 8 or higher)`, so the assembler never has to cut it. Add the RED case: 20 turns, a 10,000-character current message, budget 4000; the newest turn is kept whole and the oldest is gone.
- Selection stays by priority: the current message and the safety section never lose their place to history.
- Skip only one trailing `user` record that equals `current_message`, not every equal record.
- `sources_used` lists sections that were built, even when they were dropped for budget. Leave it.
- Keep the source text that `test_sprint5_regression.py` checks in the relevance formula.

**Hand-offs:** none. **Proof:** the new file, `services/memory_service/tests`.

## WS-17.9 (ready-with-addenda)

**Stale or wrong in the brief**
- "Real infra: no" is not enough: it adds a new SQL read. The hand-off W172-REP-1 asks for real-Postgres tests of the memory repository.
- `max_recent_messages` is a `ContextAssemblerSettings` field, not a service setting. Read it from the assembler through a small public property.

**Files to declare** (beyond the brief)
- `tests/realinfra/memory-service/test_mvp_146_durable_context_pg.py` (new): after a "restart" (a new service object) the context has the earlier turns, the other session's summary and the crisis category; another user's rows do not appear.

**Real dependencies:** gate R-33 (through 17.7), WS-17.6, WS-17.7, WS-17.8.

**Must do**
- Build a **copy** of the profile. Writing `safety` into `self._user_profiles[user_id]` would keep a stale history in the process.
- `get_safety_critical_categories`: include archived rows; keep only codes in `solace_clinical.CATEGORIES` (the value comes from stored metadata and goes into a prompt); leave out rows whose metadata role is `assistant` or `system`; sort the codes.
- A safety-critical user row without categories (a legacy-keyword hit) must still produce the section, with `categories: unspecified`. An empty list must not read as "no history".
- `include_safety=False` skips that query.
- Merge durable and in-process turns by `record_id`, then filter by session.
- Extend `_DISPLAY_ORDER` and `token_breakdown` with the two new sections. Cap each (500 tokens), so facts cannot push out the history.
- A repository failure is a 503, never an empty context. No test may expect the crisis path to depend on this route.

**Rulings to take**
- `session_id=None`: no durable turns, only the summary, the facts and the safety section (D-04, minimum necessary). Cost if wrong: a caller without a session sees less history.
- With a `session_id`, in-process turns of the user's other sessions are left out as well. Today they are mixed in.

**Hand-offs:** W172-REP-1 (help close it). **Proof:** both new files, `services/memory_service/tests`, `tests/realinfra/memory-service`, `tests/integration/test_session_lifecycle.py`.

## WS-17.17 (blocked)

Nothing to build until WS-11.12 writes `tests/contracts/orchestrator__memory/{context,session_message}.json`. The uuid5 test alone can run after 17.4.

**Stale or wrong in the brief**
- `auth_headers` gets the consumer name. Use:
  ```python
  owners = {c["request"]["body_example"]["user_id"] for c in contracts.values()}
  assert len(owners) == 1, "one token serves the whole directory"
  headers = _obo_headers(monkeypatch, owners.pop())
  verify_provider(_app(memory_service_inmem), CONTRACTS, auth_headers=lambda _consumer: headers)
  ```
  If the files name two users, report it to WS-11 (R-17-11). Do not work around it.
- `verify_provider` is synchronous. Drop the `inspect.isawaitable` branch.

**Files to declare:** the new test file, and `tests/contracts/expected_failures.yaml` (remove the `orchestrator-memory` entry only). No other file under `tests/contracts/`.

**Real dependencies:** WS-17.4, WS-11.12 (itself after 11.7 and 11.8), WS-05.10 (the manifest and `test_contract_coverage.py`).

**Must do**
- Clear `_get_jwt_manager` on teardown.
- Show that the lock works: change one field name in a temporary copy of a contract and see `verify_provider` fail. That is the RED evidence, because the test can pass at the first run.

**Proof:** the new file, `services/memory_service/tests`, then `tests/contracts` in its own process.

## WS-17.18 (blocked)

Nothing to build until WS-05.10 writes `tests/contracts/therapy__memory/context.json`.

**Stale or wrong in the brief**
- The same `owners[interaction]` error as 17.17; use the same fix. `body_example.user_id` is the published example's user, so one owner is certain.
- WS-15.10 only reads the file. The real edge is WS-05.10: this task can run before 15.10, and an early failure helps 15.10. Ruling: drop the 15.10 dependency. Cost if wrong: one re-run.

**Files to declare:** the new test file, and `tests/contracts/expected_failures.yaml` (the `therapy-memory` entry only).

**Real dependencies:** WS-17.4, WS-05.10.

**Must do:** share the obo header helper with 17.17 through a conftest fixture; add `services/memory_service/tests/conftest.py` to the declared files if you do. Same teardown and same RED evidence as 17.17. The strings `verify_provider(` and `therapy__memory` must be in the test file: the coverage guard searches for them.

**Proof:** as 17.17.

## WS-18.4 (ready-with-addenda)

**Stale or wrong in the brief**
- `StartupDependencyError` needs two arguments, and strict includes the bare `ENVIRONMENT` (see the rules).
- Deleting `RepositoryFactory.get_default` and `reset` breaks a test that the brief does not name: `tests/integration/test_persistence_roundtrip.py::TestRepositoryFactoryPatterns::test_personality_repository_factory_rejects_test_env`.

**Files to declare** (beyond the brief)
- `tests/integration/test_persistence_roundtrip.py`: only that test. Replace it with one that keeps the intent: the factory has no `get_default`, and `create_postgres()` without a codec raises `TypeError`. The diagnosis test beside it stays.

**Real dependencies:** WS-18.3 (index, tombstone table, `tests/realinfra/personality-analytics/conftest.py`), WS-09.7, WS-04.8.

**Must do**
- `get_profile`, `list_profiles`, `delete_user_data` and `get_statistics` also use `_acquire`. Move them all; `delete_user_data` runs in one transaction. Add a real-infra erase test: profile gone, the other user's profile untouched.
- The conflict clause does not update `id`. After a conflict the stored id can differ from the in-memory `profile_id`; read by `user_id` only.
- `values["ocean_scores"]` for a neutral profile contains `"openness": 0.5` as the brief's test expects (I ran `to_dict()`). Keep `default=_decimal_encoder`.
- `trait_assessments` and `profile_snapshots` are never written. Leave their readers alone.
- Without a codec in dev the service runs in memory only. Log one WARNING `personality_persistence_disabled`.
- Remove the `try/except ImportError` around the platform imports together with `FeatureFlags`.

**Hand-offs:** none open. **Proof:** both new files, `services/personality_service/tests`, `tests/realinfra/personality-analytics`, `tests/integration/test_persistence_roundtrip.py`, `tests/integration/test_phi_encryption_activation.py`, `tests/bootstrap/test_service_conformance.py -k personality`.

## WS-18.5 (ready-with-addenda)

**Stale or wrong in the brief**
- It maps the new error only on `/detect` and `/profile/update`. `_get_cached_profile` also serves `/style`, `/adapt` and `GET /profile/{user_id}`, which would answer 500. Map `ProfilePersistenceError` to the same 503 on all five, and put that clause before `except Exception`.
- The deep copy loses updates. Today two parallel detections change one shared object, so both count. With copies the second write overwrites the first, in the cache and in the database.

**Files to declare:** as in the brief.

**Real dependencies:** WS-18.4.

**Must do**
- Hold one per-user lock around read, apply, persist and cache in `detect_personality` and `update_profile_from_scores`. Run the detector **outside** the lock. `ProfileStore.save` takes `_get_lock(user_id)` itself and asyncio locks are not reentrant: reusing that lock deadlocks. Use the shape WS-18.12 wants: `ProfileStore.user_lock(user_id)`, held by the caller, and `save`/`delete` no longer take it. Then every caller of `save` and `delete` must hold it (`_get_cached_profile`, `get_style`, `delete_user_data`).
- Tests to add: two parallel detections give `assessment_count == 2` in the repository; the three read routes answer 503 for an unreadable store; no response has the exception text.
- `test_persist_reraises_in_production` stays as it is.

**Rulings to take**
- Take the lock now, not in W3. Cost if wrong: WS-18.12 finds it already there.

**Proof:** the new file, `services/personality_service/tests`.

## WS-18.6 (ready-with-addenda)

**Checked:** `LLMUnavailableError(reason, service="unknown")`, `is_available` and `async readiness()` exist. RoBERTa is loaded without weights, has ensemble weight 0.0 and confidence 0.25, so it never contributes; the brief's label cases hold.

**Stale or wrong in the brief**
- When the caller asks only for `llm_zero_shot` and the LLM fails, no detector ran. The brief then returns neutral 0.5 scores, labels them `llm_zero_shot` and stores them in the profile. Today LIWC always runs, so this would be a new fabrication. The same happens for `voice_analysis`, `behavioral` and `self_report`.
- `_safe_float` turns a missing or non-numeric trait in a parseable reply into 0.5. That is a fabricated score as well.

**Files to declare:** as in the brief. `test_detect_llm_robustness.py` and `test_trait_detector.py` stay unedited.

**Real dependencies:** WS-18.5 (WS-09.3 and 09.4 are done).

**Must do**
- If no requested detector gives a result, run LIWC and label it `liwc_features`. Test it with `[LLM_ZERO_SHOT]` and a failing client, and with `[VOICE_ANALYSIS]`.
- A reply without all five numeric traits gives `None`. Test one missing trait and one text value.
- `overall_confidence` averages every result, RoBERTa's 0.25 included. Leave it; WS-18.15 owns it.
- Replace `error=str(e)` with `error_type` in the detector methods you change.
- Texts under 50 characters still give neutral scores that reach the profile, as today (WS-18.15).

**Hand-offs:** none open (this is the CR-7 request). **Proof:** the new file, `services/personality_service/tests`.

## WS-18.7 (ready-with-addenda)

**Stale or wrong in the brief**
- "The analytics API puts exception text into error responses" (A-3) is not true of today's code: `analytics-service/src/api.py` has no `str(e)`, and `reports.py` puts none into a report. The exception text is in the analytics **logs** (`consumer.py:435, 460, 485`; line 435 also logs the whole event). WS-18.13 (W3) owns those lines; see 18.9.
- The personality half is right: `api.py:79` and `:145` return `str(e)`.

**Files to declare:** as in the brief.

**Real dependencies:** WS-18.6.

**Must do**
- Replace `error=str(e)` in all five log lines of personality `api.py` (78, 81, 113, 144, 147), not only the two `ValueError` ones.
- The 500 path also needs a case: `RuntimeError` with a marker text, 500, the marker neither in the body nor in the captured log.
- `/adapt` needs its own `ValueError` case; the brief tests only `/detect`.
- The test file overrides both `get_current_user` and `get_current_service`, so it survives 18.8. Keep both.

**Rulings to take**
- Close the analytics half of the hand-off as "not reproducible in responses; logs are WS-18.13". Cost if wrong: one W3 task covers it.

**Hand-offs:** `WS-15.11 and WS-18.7 (bug round A-3, minor)`: tick 18.7's half with that note. **Proof:** the new file, `services/personality_service/tests`.

## WS-18.8 (ready-with-addenda)

**Stale or wrong in the brief**
- "Keep the per-request `set_current_user_id(...)` and its `finally` reset" is true for `/detect`, `/style` and `/adapt`, but `/profile/update` has none. It relies on `get_current_user` to set the RLS user. After the switch to a service token it would run with no user or the wrong one: the read finds nothing and the write is refused. Add the same set and reset, and a test that captures the user inside the orchestrator call.
- The `owners[interaction]` error again; use the 17.17 pattern.
- `find_unguarded_service_routes` cannot list `/profile/update` today, because that route uses a user token.

**Files to declare** (beyond the brief)
- `tests/contracts/expected_failures.yaml` (the `orchestrator-personality` entry only).

**Real dependencies**
- Permission half: WS-18.7, and WS-11.2 landed (W1), so that the orchestrator calls with an obo service token.
- Contract half: WS-11.11 and WS-05.10. Ruling: build and land the permission half after 18.7 and add the contract test when 11.11 lands; 11.11 needs `custom_params.confidence` from this task anyway. Cost if wrong: one more small landing.

**Must do**
- Run `_require_acting_user` before the log line and before any orchestrator call, on all four POST routes.
- `get_style`: set the confidence on a copy (`style.model_copy(update={"custom_params": {**style.custom_params, "confidence": ...}})`). The default style gets 0.0.
- `test_api.py`: only the permission list of the override changes. Add 403 cases for a reader on `/profile/update` and for an obo mismatch on `/adapt` and `/profile/update`; the brief covers `/detect` and `/style`.
- `test_rls_guc.py` calls three handlers with `service=None`; the `getattr` guard keeps it green.

**Rulings to take**
- A plain service token (no `on_behalf_of`) with the permission may act for any user, as the brief has it. Only the orchestrator holds `WRITE_PERSONALITY`.

**Hand-offs:** WS-07's request table (personality half). **Proof:** both new files, `services/personality_service/tests`, `tests/contracts`, `tests/bootstrap/test_service_conformance.py -k personality`.

## WS-18.9 (ready-with-addenda)

**Stale or wrong in the brief**
- The plane, `subscribe` after `start()`, `NonRetryableEventError` and the group name (`solace_events/config.py:221`) are as the brief says. All six topics have registered event types.
- Strict must include the bare `ENVIRONMENT`. `spec_is_strict` is not exported from the runtime package; use the two-call form.
- Removing `ConsumerConfig.kafka_enabled` from `main.py` does not remove the env names: `docker-compose.yml:731-732` and `env-contract.yaml:677-678` still set them. Leave both files. R-18-02 retires them in W3 (WS-03). `src/config.py` (dead) also declares `kafka_enabled`, and `test_config.py` pins it: leave it, and tell WS-03 that the retired-name check will flag that file.

**Files to declare:** as in the brief. In `test_mvp_110_runtime_adoption.py` keep the other four tests.

**Real dependencies:** none open (18.2, 06.8, 04.6 and 05.2 are done). Can start now. Its real-infra file needs only the shared fixtures, not 18.3's conftest.

**Must do**
- `handle_event` honours the event filter (`record_skip`) and calls `record_event` on success, as `process_event` does.
- Log `event_type`, `event_id` and `error_type` only. `process_event` logs the whole event on failure (`consumer.py:435`): never route plane events through it.
- Raise `NonRetryableEventError` with a fixed text and no chained cause (`raise ... from None`): its message goes to the DLQ row.
- Handlers of one group run at the same time across partitions (hand-off from WS-06.4). The aggregator's locks are enough; add a test with parallel `handle_event` calls and check the total.
- A retry runs the whole handler again, so a failure after the first counter counts an event twice. Accept it (D-18) and note it.
- The old readiness check `kafka_consumer` disappears; the runtime's critical `event_plane` check takes over. No alert rule, compose file or test outside this suite uses the old name.
- Remove `asyncio`, `KafkaSettings` and the other unused imports: the lint gate checks this service.
- Set `ANALYTICS_SUBSCRIPTIONS` as a constant and test that it holds every registry type with those prefixes, so a new event type cannot be missed.

**Traps**
- The group name changes from `analytics-service` to `solace-group-analytics`, and a new group starts at the earliest offset. The first boot reads the whole retained history. Before 18.11 every event counts at its arrival time, so old crises would show as today's. Land 18.11 before any stack that keeps its data.

**Hand-offs:** tick all three: `(from WS-18.2 review W182-SEC-1)`, `(from WS-06.8) WS-18.9`, and WS-18's half of `(from WS-06.4) WS-13.8 and WS-18`. The first two need the strict test plus the plane's own refusal of a missing pool.

**Proof:** both new files, `services/analytics-service/tests`, `tests/realinfra/personality-analytics`, `tests/bootstrap/test_service_conformance.py -k analytics-service`, `tests/build` (import roots and lint gate), `tests/deploy/test_env_contract.py`.

## WS-18.10 (ready-with-addenda)

**Stale or wrong in the brief**
- Nothing in the facts. `api.py:458-471` is as described.
- The `except ImportError` stub at the top of `api.py` must also define `require_service_permission` (refusing), or that branch fails with `NameError`. WS-18.14 deletes the stub.

**Files to declare:** as in the brief. In `test_api.py` only the permission list of the service override changes (line 46).

**Real dependencies:** WS-18.9 (07.3 and 07.4 are done).

**Must do**
- Reserved keys `event_type`, `user_id`, `session_id`, `metadata`: test all four as spoofed payload keys, and `timestamp`, `event_id` and `source_service` as spoofed metadata keys.
- Payload fields now reach the handlers' `int()` and `Decimal()` calls. A bad value gives `accepted: false` with a fixed message, never a 500. Test one.
- On failure `process_event` logs the whole event, now with the payload at top level. Change that one line here to `event_type` and `error_type`. Ruling: this takes one line of WS-18.13 early, because this task widens what it would log. Cost if wrong: none.

**Hand-offs:** WS-07's request table (analytics half). **Proof:** the new file, `services/analytics-service/tests`.

## WS-18.11 (ready-with-addenda)

**Stale or wrong in the brief**
- "Naive means UTC" is not the whole problem. An aware time in another zone (`+05:30`) is not converted, so its hour and day windows are wrong. Convert every time with `astimezone(timezone.utc)` in `record`, `get_aggregated`, `from_raw` and `_as_utc`.

**Files to declare:** as in the brief. `TimeRangeRequest` is used only by its own tests; normalise it too, it is one line.

**Real dependencies:** WS-18.10.

**Must do**
- Keep a local reference to the bucket and check that it is still in the map after pruning. If not, count `records_dropped`; do not raise `total_records`.
- A timestamp far in the future creates a new window, and pruning then removes the oldest real ones. Ruling: read an event time more than 5 minutes ahead as "now", and count it (`records_clamped`). Cost if wrong: one statistic. Test it.
- Pass `timestamp` through **every** `track_*` call, also for the memory and personality events and for the gauge and timing records. Test one event per category.
- `_event_counts` (`event_totals` on the dashboard) counts by arrival, not by event time. Leave it (WS-18.19).

**Hand-offs:** none (WS-18.18 owns the retention window and the background task). **Proof:** the new file, `services/analytics-service/tests`; `test_window_rollup.py` and `test_consumer_to_report_e2e.py` stay unedited.

## Work no task owns

- Redis holds the last 20 messages of a user as clear text for up to 4 hours (tier 2, `redis_cache.set_working_memory`, called from `add_message`). The WS-17 plan lists it as an open risk with no owner. Suggested: encrypt the items with the codec, or drop the write, as a follow-up of 17.5 before real data.
- `event_bridge`, alerting and the docs do not mention that analytics changes its consumer group. Add a line to the rollout note that WS-13.10 writes for the same change in notification.
- `docker-compose.yml` and the env contract still set `MEMORY_DB_*`, `MEMORY_REDIS_*` and `MEMORY_KAFKA_BOOTSTRAP_SERVERS` (R-17-01). Only `services/memory_service/src/config.py` declares those prefixes, and only two test files import it (`test_batch_4_4_domain.py`, `test_batch_4_comprehensive.py`). Retiring the names needs that file's dead classes removed first (WS-17 offered this on request); no W2 task has it. Same for analytics `src/config.py` and `CONSUMER_KAFKA_*`. Natural owner: WS-03.15.
