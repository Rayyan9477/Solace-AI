# Pending hand-offs

Tick rule (set 2026-11-24): `[x]` means the work is done or the condition is met, with the evidence on the line. An item that is only routed to a future task stays `[ ]` and names its owner task. Owner tasks carry the item as a "From the W0 review" or "From the W0 bug round" note in their plan text, so `extract-brief` hands it to the implementer.

## Done or met

- [x] WS-03.3 (from WS-03.2): in strict, REDIS_URL is empty unless REDIS_PASSWORD is set -> make REDIS_PASSWORD required in strict and replace both REDIS_URL lines; REDIS_PASSWORD is registered secret / format urlsafe24, so WS-03.3's registry rows must match. (Done in WS-03.3.)
- [x] WS-03.3 (from WS-03.2, controller ruling): app images are unqualified `solace/<name>:dev`; set `pull_policy: build` on every service that has a `build:`. (Done in WS-03.3; audit 2026-11-07 checked the compose lines.)
- [x] WS-01.F4 (from WS-03.2): `.gitattributes` with `*.sh text eol=lf` plus a tests/build case. (Done in WS-01.F4.)
- [x] (in LOG.md 2026-11-03) Barrier note (from WS-03.2): dev postgres_data volumes created before WS-02.1 stay unhealthy -> run `docker compose down -v` once.
- [x] (dispatched) WS-05.4 part 2: live stack self-test + XFAIL manifest after WS-03.5 and WS-03.2.
- [x] W0 barrier (done in WS-01.9 fix3, 25/25; rerun at the barrier anyway): WS-01.9 full 10-image clean-checkout proof + realinfra gate test.
- [x] (resolved by WS-02.6 review: assert_startup enforces consistency; defence-in-depth only) WS-04 follow-up (from WS-02.6): one strictness source.
- [x] (met: WS-14.2, 13.2, 18.2) Phase-B adoptions (from WS-03.2 review SPE-2/OPS-1): user-service, notification-service and analytics-service serve /live via the IF-01 runtime.
- [x] (in phaseB-common.md) Phase-B adoptions (from WS-04.F1): use the canonical lifespan form `async with service_runtime(app, SPEC) as runtime:`.
- [x] WS-14.1 (dispatched) (from WS-05.4, ruling): user-service setting USER_EMAIL_ALLOW_SPECIAL_USE_TLDS.
- [x] (dispatched) WS-05.4 part 2: overlay adds USER_EMAIL_ALLOW_SPECIAL_USE_TLDS=invalid on user-service (+ OVERLAY_ALLOWED_KEYS).
- [x] W0 barrier gate (from WS-17.1 review): WS-17.2 memory PostgresRepository on the default pool. (Met: the 2026-11-07 audit found no private engine or pool in any service src.)
- [x] WS-03.5 (from WS-11.1): strict compose sets CORS_ALLOWED_ORIGINS on orchestrator and user-service. (Met: audit 2026-11-07 checked docker-compose.prod.yml; WS-04.F2 tightened the origin rules.)
- [x] (dispatched) WS-14.3 (from WS-14.2 fix1): revoke-token catches TokenInvalidError locally in api_auth. (Met: audit checked api_auth.py:369.)
- [x] (met by WS-03.F1, commit 0efe9af, 2026-11-24) W0 review W035-SEC-1 / owner question: Caddy routed /ready and /health publicly. Ruling: never routed on api. and auth. (404); /live stays routed; external monitors use /live.
- [x] (met by WS-03.F1) Edge never-routed list matched exact paths only (review SEC-1); prefix entries and a control-character 400 landed, real-Caddy probe green.
- [x] (met by WS-03.F1) A non-strict ENVIRONMENT with the strict overlay (review SEC-2); the overlay mounts strict-environment-${ENVIRONMENT}, defined only for staging and production.
- [x] (met by WS-04.F2, commit e715074) Strict CORS accepted http and localhost origins (review SEC-3); SEC-4 non-audit half: three strict-only guards now treat staging as strict.
- [x] (met by WS-05.F1, commit a30b6e2) CI e2e job without --require-realinfra (review CR-4) and manifest entries that could not pin a cause (CR-3, with the 8 crisis entries pinned to the observed cause).
- [x] (met by WS-13.F1, commit ba7debb) Strict crisis-consumer guard not exercised through the real lifespan (review CR-1); also covers the allow path that WS-13.2 lost (audit section 1).
- [x] (met: WS-15.F1, 36faa8e) W0 bug round C-1: therapy strict accepted THERAPY_KAFKA_USE_MOCK. WS-06.8's strict fail-loud rule subsumes the guard later.
- [x] (ruled 2026-11-24, no task: config-service is not deployed in the MVP, D-19) W0 bug round A-4: config_service/src/main.py copies error['msg'] into 422 bodies and logs error=str(exc). Reopen only if D-19 lifts; risk R-23 in OPEN-ITEMS.md.

## Open, with the owning task

### W0 bug-round findings (restored 2026-11-24)

The hunter and skeptic outputs of 2026-11-03 were not saved. The ledger kept only one-line summaries (2026-11-03T14:24 and T14:28), so the descriptions below are rebuilt from those lines and from each owner task's scope. Each owner re-confirms the failure with a RED test. Each item is also a note in the owner task's plan text.

- [ ] WS-09.13 (bug round A-1, minor): validation input reaches logs through four shapes: a top-level `errors()` dict spread, `value_error` `msg` or `ctx` strings, a model repr holding error dicts, and `str(ValidationError)` of `hide_input_in_errors` models. Add all four to the RED (from WS-04.F1 fix2 review WS04F1F2-PHI-2).
- [ ] WS-09.13 (bug round A-2): platform-level scrub of asyncpg error text (IntegrityError detail, server-side DataError) in the runtime log chain, not per repository. Ruling: W3 is soon enough because only synthetic data exists before W3.
- [ ] WS-15.11 and WS-18.7 (bug round A-3, minor): therapy and analytics API handlers put exception text into error responses or logs. Fixed messages, no `str(exc)`.
- [ ] WS-12.6 (bug round B-1): `check_safety('Just a normal message')` flagged unsafe on the cloud VM (test_events::test_no_events_emitted_without_publisher). The 2026-11-07 audit could not reproduce it locally (safety 508 passed): reproduce on a clean checkout first and close with evidence if it is environment-only.
- [ ] WS-12.8 (bug round B-2): a failed escalation save is swallowed, so the API answers 201 with an id that was never stored.
- [ ] WS-12.8 (bug round B-3): `SafetyEventPublisher` drops its queue on shutdown; `KafkaEventBridge.handle` swallows an outbox save failure. Check that WS-12.9 covers the shutdown drain.
- [ ] WS-06.3 and WS-13.8 (bug round B-4): a crisis event whose handler failed must not be recorded as processed; retry in place, then durable DLQ; RISK_ALERT failures visible.
- [ ] WS-06.4 (bug round B-5): one failing or uncommittable message must not stall the partition or stop the consume loop; RED on the crisis topic with a poison message first.
- [ ] WS-10.4 (bug round B-6, highest impact, schedule first in W1): the orchestrator `SafetyServiceClient` never authenticates to safety (always 401) and the keyword fallback can lower flags; owner told to prioritise.
- [ ] WS-06.8 (bug round C-1 follow-on): the plane's strict fail-loud rule must keep the WS-15.F1 tests green.
- [ ] WS-07.7 (bug round C-2): in strict, user-service's limiter keys on the socket peer (hops 0), so all anonymous users behind Caddy share one bucket; `TRUSTED_PROXY_HOPS` is set in compose but nothing reads it (see also the WS-03.5 entry below).
- [ ] WS-12.11 (bug round C-3, minor): a safety endpoint without a service permission; enumerate routes in the RED.
- [ ] WS-09.11 and WS-04.10 (bug round C-4): the audit logger is wired nowhere and no strict check requires its key.
- [ ] WS-03.6 and WS-13.7 (bug round C-5): notification delivery settings (SMTP TLS mode, sender, fallback mailbox) are not in the env contract and strict does not check them.
- [ ] WS-11.3 (bug round C-6): the orchestrator reports ready while the graph or a required peer is unusable.
- [ ] WS-18.18 (bug round C-7): analytics background work outlives the lifespan, and the retention window is cut short.
- Parked with a ruling and no task: bug round C-8 (static `/` banners and channel booleans; no PHI or security impact).

### W1 review hand-offs

- [ ] WS-13.6 and WS-13.8 (from the WS-06.3 review, W063-CRI-1; binding acceptance checks): since WS-06.3 the consumer bounds each handler attempt at `handler_timeout_seconds` (30 s default), cancels an attempt that outlasts it and re-runs every handler from the start, up to 5 attempts. Today's notification crisis handler fans out with `asyncio.gather` (each channel 30 s timeout x 3 retries, about 126 s, plus up to 10 s on-call lookup), so one hung channel makes the others page up to 5 times, the event is dead-lettered as FAILED and `_handle_dead_letter` logs a false `clinician_alerted=False`. (1) The crisis handler's worst case must stay under the consumer's `handler_timeout_seconds` (WS-13.6 "one bounded attempt per recipient"; a test pins it). (2) A re-run for the same `event_id` must not resend a channel or recipient that already delivered (WS-13.6 episode coalescing; a test pins it). Until WS-13.6 lands, WS-13.8 passes `handler_timeout_seconds` (new `create_consumer` argument from WS-06.3 fix1) above the legacy channel budget, or does not move the consumer before WS-13.6.
- [ ] WS-13.8 (from the WS-06.3 review, W063-CRI-2): for a schema-invalid crisis message the dead-letter callback gets `event=None`, so notification's `_handle_dead_letter` logs `event_type=NoneType` at ERROR, never CRITICAL. The consumer log `event_dead_lettered` now carries the declared type (WS-06.3 fix1) and the DLQ row always did; the RISK_ALERT visibility work must treat a dead letter on `solace.safety` with `event=None` as CRITICAL.
- [ ] WS-06.4 (from the WS-06.3 review, W063-SPE-1): `AIOKafkaConsumerAdapter.start` no longer sets `value_deserializer` (landed in WS-06.3 fix1, unit-tested with a stand-in aiokafka module). WS-06.4's expected RED cause "AIOKafkaConsumerAdapter deserializes inside getmany" no longer holds; its RED rests on the rest of its scope (per-partition workers, seek-back, commit recovery, `max_records`), and its real-Kafka test still proves the raw-bytes path.

### Owners assigned to items that had none (2026-11-24, from the 2026-11-07 audit)

- [ ] WS-08.4 (was "WS-14 owner", from WS-14.2 fix1): revoke-token answers a well-formed `Bearer <garbage>` with 503 instead of 401 (pre-existing). WS-08.4 owns the 503 mapping in `api_deps.py`.
- [x] WS-14.5 (was "WS-14 owner", from the WS-14.1 review SPE-1): `update_preferences` existence check runs as the caller, not under `acting_as_user`; an RLS and authz defect.
- [ ] WS-06.8, with WS-06.9 (was "WS-06 follow-up", from the WS-12.1 and WS-15.1 reviews): `KafkaEventBridge.start()` leaks the producer on partial start, `stop()` is a no-op when `_started` is False, the poller is not a runtime task. The plane is the composition root, so it owns the fix.
- [ ] WS-13.8 (from lane A, CR-2): notification `/ready` says the crisis consumer runs while it polls nothing; readiness must reflect poll progress (last successful poll age) via WS-06.8's `plane.readiness()`. WS-04.7 CrisisConsumerStalled stays the backstop.
- [ ] WS-04.10 (from lane A, SEC-4 audit half): `src/solace_security/audit.py:80-81` uses a plain-hash fallback in production when `AUDIT_HMAC_KEY` is unset; make the key a required strict secret and refuse the fallback in staging too.
- [ ] WS-03.15 (from lane A): `docs/STAGING-BRINGUP.md:116` still curls `/health` on direct ports; external monitors use `/live` because `/ready` and `/health` are 404 at the edge; document the strict `ENVIRONMENT` rule and the https-only CORS rule.
- [ ] WS-05.8 (from lane A, CR-3): when WS-14.9 lands the provisioning CLI, move the 8 crisis entries out of `tests/e2e/expected_failures.yaml` (they pin `No module named scripts\.provision_clinician`).
- [ ] WS-01 lock owner (D-16, from lane A): `tests/build/test_mvp_359` fails 2 cases on new advisories GHSA-vvf4-9x63-8xvv (dnspython 2.9.0) and GHSA-mf5v-w3w3-f6cg (opentelemetry-api 1.45.1) in `requirements.lock` and `requirements-dev.lock`; each needs a bump or an accepted-advisory entry. Feed drift, not caused by W0. Do before the W0 barrier regression is called green.

### Earlier hand-offs, still open

- [ ] W4 backup task (WS-03 backup sidecar, from WS-03.2): the strict hostssl-only pg_hba has no replication rule; the backup sidecar task must add a hostssl replication rule for its role.
- [ ] WS-03.15 (from WS-03.2): staging docs are stale vs the new data plane (migrate job, solace_app, Kafka required in dev).
- [ ] CI (WS-01.8 owner, from WS-05.4): POSIX 0700/0600 e2e secrets dir may be unreadable by non-root container users on Linux CI - choose a group-readable mode or chown in the CI job.
- [ ] WS-02 follow-up (from WS-02.6): scripts/db/migrate.py builds its own URL instead of get_dsn(), so it misses the strict host/password refusals.
- [ ] MVP-273 owners (from WS-02.6): per-service config.py files still interpolate raw passwords into DSNs.
- [ ] WS-02 follow-up (from WS-02.6): get_pool DatabaseError embeds the driver error text, which SolaceError logs on construction - check for value leakage.
- [x] WS-14.5 (from WS-14.1 review SPE-2): user_saved_postgres debug log passes email=user.email; CREATE_FAILED / user_creation_failed carry raw asyncpg text.
- [ ] W1 decision (D-26; WS-07/WS-14, from WS-11.1 fix1): RateLimitMiddleware fails open on Redis errors for every service incl. user-service login routes - decide whether auth routes fail closed.
- [ ] WS-03.15 (from WS-15.2): deploy/env/env-contract.yaml still lists THERAPY_DB_* / THERAPY_REDIS_* rows; nothing reads them - drop the rows.
- [ ] WS-18.9 (from WS-18.2 review W182-SEC-1): analytics DLQ wiring swallows get_pool failure and DLQ handler failure with no strict check - the replacement must fail closed in strict.
- [ ] WS-17.5/17.6/17.11 (from WS-17.2 real-PG probe W172-REP-1): real-infra tests must cover therapeutic_events too; session_summaries, therapeutic_events and memory_user_profiles have no RLS at head (migration 006 deferral); also the memory repository has only mocked tests, no real-Postgres test is committed (audit 2026-11-07).
- [ ] WS-03.15 (from WS-14.2): USER_DB_* and USER_REDIS_* are dead after WS-14.2 but still set in docker-compose.yml, deploy/env/env-contract.yaml and .github/workflows/ci.yml - drop them.
- [ ] WS-14.7 / WS-04.6 (from WS-14.2 review W142-SPE-1/SPE-2): user-service RateLimitMiddleware sits outside CORS and RequestContextMiddleware; _register_rate_limiting opens a second Redis client with no closer - install_rate_limiting must sit inside CORS and use runtime.redis.
- [ ] WS-07.7 (W1, from WS-03.5 security review): in strict, user-service's limiter keys on the socket peer (hops 0); TRUSTED_PROXY_HOPS is set in compose but nothing reads it.
- [ ] WS-05.8 / W1 barrier (from WS-05.6 review profile ruling): widen tests/e2e/test_crisis_alert_e2e.py to profile('dev','strict') with observed strict hops so the production-like profile gates the crisis path.
- [ ] (from WS-06.5) Interfaces for WS-06.4, WS-06.6 and WS-06.8: EventPublisher.publish(event, topic=None, *, conn=None) -> UUID; EventPublisher._publish_via_outbox(event, topic, conn=None); save(record, *, conn=None) on OutboxStore, PostgresOutboxStore and InMemoryOutboxStore. No public name was removed or renamed.
- [ ] (from WS-06.5) publish now raises EventPublishError for every outbox store failure, with the store error as __cause__. The message holds the event id, event type and error type only.
- [ ] (from WS-06.5) WS-12, WS-14 and WS-06.8: callers of publish(conn=) must open the transaction and let EventPublishError leave the 'async with conn.transaction()' block. If the failure is a client-side encoding error, Postgres has not aborted the transaction, so swallowing it would commit the domain row without its event.
- [ ] (from WS-06.5) All callers: do not log EventPublishError with a traceback, because the chained cause can quote the start of the payload (PHI).
- [ ] (from WS-06.5) publish_batch takes no conn: it publishes concurrently, which a single asyncpg connection does not allow.
- [ ] (from WS-06.5) WS-06.6: the WS-06.1 guard test requires the only INSERT INTO event_outbox to stay inside PostgresOutboxStore.save, so do not move that SQL to a helper.
- [ ] (from WS-06.5) WS-12, WS-14, WS-06.8: publish(conn=) now refuses a connection without an open transaction. Use ConnectionPoolManager.transaction(), or acquire() plus conn.transaction(), publish inside the block, and let EventPublishError leave the block.
- [ ] (from WS-06.5) WS-06.4, WS-06.6, WS-06.8, WS-12, WS-14: any test fake passed as conn needs is_in_transaction(). No signature or public name changed in this round.
- [ ] (from WS-07.7) WS-04.6: call install_rate_limiting(app, spec) between adding RequestBodyLimitMiddleware and RequestContextMiddleware. It keeps itself inside CORS and uses app.state.runtime.redis, but it does not correct its position relative to the request context.
- [ ] (from WS-07.7) WS-14.7: delete user-service's _register_rate_limiting; only then does login answer 503 on a Redis outage.
- [ ] (from WS-07.7) WS-04.7: add an alert rule on solace_rate_limit_backend_errors_total{service} (D-26).
- [ ] (from WS-07.7) WS-05.21 / env contract: RATE_LIMIT_OVERRIDES_JSON has no row in deploy/env/env-contract.yaml. Unknown route names or limits below 1 stop the boot.
- [ ] (from WS-07.7) WS-11.3: when the orchestrator adopts install_rate_limiting, drop the old event name rate_limiter_backend_error and ORCHESTRATOR_TRUSTED_PROXY_HOPS, and update test_mvp_016_runtime_adoption.py.
- [ ] (from WS-07.7) WS-11.3 or WS-11.17 (REST half of crisis-review F3): add a hook in RateLimitMiddleware for refused /chat and /batch requests that calls crisis_for_refused_message, so HIGH and CRITICAL page.
- [ ] (from WS-07.7) WS-04.6: do not let install_rate_limiting go live on the orchestrator before that hook exists.
- [ ] (from WS-07.7) WS-11 and docs/API-HANDOFF.md: a 429 on /chat and /batch carries top-level crisis_resources and resources_version; clients must show them.
- [ ] (from WS-07.7) WS-11.21 / WS-07.12: the 429 serves the en-US resources until the access token carries the loc claim.
- [ ] (from WS-01.F5) Controller: when no lane is running pytest, run `uv pip sync --python .venv/bin/python --require-hashes requirements-dev.lock` from /home/user/Solace-AI. A dry run changes exactly filelock and orjson.
- [ ] (from WS-01.F5) WS-01 lock owner: bump orjson and delete its three accepted entries as soon as a fixed release appears, or renew them by 2027-01-31.
- [ ] (from WS-01.F5) WS-03 (compose/env owners): keep LangSmith tracing off in every environment while PYSEC-2026-4406 is open; it would make the orjson dumps() path live and send prompts to a third party.
- [ ] (from WS-01.F5) WS-13.F2 (aiosmtplib 5): recompile both locks with the header command plus --no-annotate and --custom-compile-command "<header command>", writing onto the existing lock files so that every other pin is kept.
- [ ] (from WS-14.4) WS-14.6/14.8/14.9: the table does not enforce single use or expiry. Consume with one UPDATE that requires token_hash, purpose, used_at IS NULL and expires_at > now(), RETURNING user_id. Store only the hash.
- [ ] (from WS-14.4) WS-14 erasure / WS-12.12: the cascade fires only on a hard delete of the users row. A soft delete or pseudonymization must delete account_tokens rows explicitly.
- [ ] (from WS-14.4) WS-14 consumers: users.is_backup exists only in the database; no entity or repository maps it yet.
- [ ] (from WS-14.4) WS-12.4, WS-13.3, WS-12.F1 and every later slot owner (012 to 021): test_mvp_105_downgrade_to_011_removes_everything_later_slots_added now fails if your downgrade() leaves behind or loses any relation, RLS flag, column, constraint, index or policy. It does not check grants, functions, triggers or data, so test those in your own task.
- [ ] (from WS-03.F2) services/user-service/src/main.py:423 has a literal reload=True on host 0.0.0.0 under the __main__ guard (direct runs only). Other services use settings.debug or an environment check. Not edited because it is not a declared file; its owner should align it.
- [ ] (from WS-13.F2) Controller: sync the shared .venv when no lane is running pytest.
- [ ] (from WS-13.F2) WS-13.7: require TLS in strict environments (set start_tls or use_tls explicitly) and fix the use_tls=True / port 587 default.
- [ ] (from WS-13.F2) WS-13.7: docker-compose.test.yml sets EMAIL_SMTP_TLS_MODE, but EmailSettings has no such field yet.
- [ ] (from WS-10.1) WS-10.5: screen and publish the crisis before taking the thread lock, and count the lock wait in the run_turn deadline.
- [ ] (from WS-10.1) WS-10.5: add locale to TURN_SCOPED_CHANNELS and create_initial_state; test_mvp_018_every_state_channel_is_classified fails if a new state key is left unclassified.
- [ ] (from WS-10.1) WS-10.6: build_turn_input drops crisis_watch, active_treatment and personality_style even when the state sets them. create_initial_state does not set crisis_watch, so 'key present' can mean 'write it' (None included). _thread_lock is not reentrant.
- [ ] (from WS-10.1) Controller: assign an owner for cross-process turn serialization (sticky routing or a Postgres advisory lock) before the orchestrator runs with more than one worker or replica.
- [ ] (from WS-10.1) WS-11.10: keep writing diagnosis_phase and existing_symptoms to metadata; the graph carries them to the next turn, last write wins. When a new provider session starts (closure, turn limit or 404), do not send the old session's phase, because the channel still holds it. ThreadBinding has no phase or symptom field.
- [ ] (from WS-10.1) WS-11.10: its planned tests never check the phase sent on a second turn. Update the stub in test_mvp_018_the_diagnosis_dialogue_continues_on_the_next_turn to the new client and DTOs, and keep its second-turn assertion.
- [ ] (from WS-10.1) WS-11.10: only the diagnosis_agent node is wrapped. If assessment_agent must share the dialogue, wrap it too and add a reducer, because both nodes can run in one step.
- [ ] (from WS-14.5) Close both WS-14.5 lines in ledger/handoffs.md: SPE-1 (update_preferences under acting_as_user) and SPE-2 (user_saved_postgres email log and raw asyncpg text).
- [ ] (from WS-14.5) WS-12 / WS-14 erasure: src/solace_infrastructure/gdpr/erasure.py logs str(exc) and stores it in the report; use the error type only.
- [ ] (from WS-14.5) WS-08 (identity) and WS-14 (consent): api_auth.py, api_deps.py line 148, auth.py, jwt_service.py, event_bridge.py and domain/consent.py still put str(e) in results or logs.
- [ ] (from WS-14.5) WS-14.6, WS-14.8, WS-14.9: any new UserRepository implementation must provide save_with_preferences, and the api.py error detail is now {code, message}.
- [ ] (from WS-14.5) WS-14.16: publish user.created through the outbox, inside the signup transaction.
- [ ] (from WS-12.4) WS-12.9 (patient safety): ON CONFLICT DO NOTHING plus publishing only when a row was created would drop a second /check for the same turn at a HIGHER level, although IF-09 says a rise always escalates. WS-12.9 must raise the stored row and publish on a rise.
- [ ] (from WS-12.4) WS-12.9: use exactly ON CONFLICT (correlation_id) WHERE source = 'auto' AND correlation_id IS NOT NULL, and write source='manual' explicitly for manual escalations.
- [ ] (from WS-12.4) WS-12.10 / WS-10: the unique key is the turn id alone, not (user, turn). A replayed or client-chosen X-Turn-ID would suppress a later crisis decision, possibly another user's. The orchestrator must mint the turn id.
- [ ] (from WS-12.4) WS-12.F1: put the RLS policies after these blocks in upgrade() and before them in downgrade().
- [ ] (from WS-13.3) WS-13.4: set first_detected_at on insert from the event's detection time, carry it in CrisisEpisode, and never overwrite it in save().
- [ ] (from WS-13.3) WS-13.4: refuse kind='crisis_page' without both page_seq and recipient_hash, because NULLs get no duplicate protection. Hashes must be exactly 64 characters: char(64) pads shorter values with blanks.
- [ ] (from WS-13.3) WS-13.6: print 'Detected at' from first_detected_at. When it is NULL, say the time shown is when the alert was opened. Do not base re-paging on it.
- [ ] (from WS-13.3) WS-07.8: crisis_alerts.max_level has no default; pass max_level and status explicitly.
- [ ] (from WS-13.3) Erasure owner (WS-12.12 or WS-13, to be assigned): pseudonymize crisis_alerts.user_id and notifications.subject_user_id, and delete the user's risk_alert_windows row.
- [ ] (from WS-13.3) Unassigned: purge expired crisis_alert_ack_tokens rows.
- [ ] (from WS-13.3) WS-12.F1: re-run tests/migrations and tests/realinfra/notification-alert-delivery after the slot 014 edit.
- [ ] (from WS-12.18) WS-01: flashtext in requirements.in, services/safety_service/requirements.txt and both locks is unused by default now; drop it with WS-12.13 or earlier (the opt-in test that loads real flashtext and the parity cases need it until then).
- [ ] (from WS-12.18) WS-12.13 (W5): delete test_mvp_086_ml_extras_parity.py together with the three modules.
- [ ] (from WS-12.18) WS-03.6: the contract row for SAFETY_ML_EXTRAS_ENABLED (default false, development only). The code does not refuse 'true' in a strict environment.
- [ ] (from WS-12.18) WS-01 or the environment owner: the shared venv has aiosmtplib 3.0.2 while the lock has 5.1.3.
- [ ] (from WS-12.18) WS-12.6: the max-only fusion must remove the dilution, which also affects plain text without underscores on both engines. Test it with a lone 0.85 or 0.90 pattern plus one LOW, ELEVATED or HIGH keyword; the level must not drop.
- [ ] (from WS-12.18) WS-12.6 removes the keyword_detector parameter of CrisisDetector, so it must delete test_mvp_086_crisis_level_is_never_lower_than_with_flashtext in the same change.
- [ ] (from WS-13.5) WS-14.8: answer an unknown care-team user with the top-level body {"code": "USER_NOT_FOUND"} (e.g. JSONResponse). HTTPException(detail={"code": ...}) yields {"detail": {...}}, which the client accepts but the contract file does not.
- [ ] (from WS-13.5) WS-14.12: seed care-team user 00000000-0000-4000-a000-000000000001; never seed 00000000-0000-4000-a000-0000000004f4 (the unknown user). verify_provider calls auth_headers("notification"), so map it to notification-service.
- [ ] (from WS-13.5) WS-13.6: skip clinicians whose email is None, and count a tier with no address as no clinician recipient.
- [ ] (from WS-13.5) WS-13.8: pass lambda: service_auth_headers("user-service") as RosterClient headers and call AlertSettings().validate_for(SPEC.environment) in the lifespan. Strict deployments then need NOTIFICATION_FALLBACK_ONCALL_EMAIL, NOTIFICATION_ACK_BASE_URL and SERVICE_USER_SERVICE_URL.
- [ ] (from WS-13.5) No new hand-offs; those in the first report (WS-13.6, WS-13.8, WS-14.8, WS-14.12) stand.
- [ ] (from WS-13.5) No new hand-offs. The ones in the report for WS-14.8, WS-14.12, WS-13.6 and WS-13.8 still stand.
- [ ] (from WS-14.8) 1. Controller: patch services/user-service/tests/test_mvp_106_transactional_signup.py. Add `from solace_security import middleware as security_middleware`, and after the existing get_current_user override add `app.dependency_overrides[security_middleware.get_current_user] = lambda: security_middleware.AuthenticatedUser(user_id=str(uid), token_type="access", roles=["admin"])`. A scratch copy of the file with this patch passes (24 passed).
- [ ] (from WS-14.8) 2. WS-13.5 and WS-14.12: the care-team 404 for an unknown or deleted user is exactly {"code": "USER_NOT_FOUND"} at the top level, not under detail. Do not seed the user id used by the care-team-unknown-user contract. A user token gets 401 (the IF-08 text says 403); a service without service:read:oncall gets 403.
- [ ] (from WS-14.8) 3. WS-13.5: phone_e164 is users.phone_number as stored, and nothing in this service checks that it is E.164. One bad number must not make the client reject the whole roster.
- [ ] (from WS-14.8) 4. WS-14.9: write the flags with set_on_call_flags(user_id, on_call=, backup=); it does not check the role, so the caller must. Validate the phone as E.164, and write lower-case role and status and an xx-XX locale, because the users column defaults (USER, PENDING_VERIFICATION, en) are rejected by the User entity.
- [ ] (from WS-14.8) WS-13.5 and WS-14.12: the unknown-patient 404 body is unchanged, exactly {"code": "USER_NOT_FOUND"} at the top level.
- [ ] (from WS-14.8) WS-14.9: assign_patient and set_on_call_status now refuse a clinician who is not ACTIVE, so create the account ACTIVE first, as its brief does. set_on_call_flags checks neither role nor status.
- [ ] (from WS-14.8) The earlier hand-offs to WS-13.5, WS-14.12 and WS-14.9 in the report still stand.
- [ ] (from WS-14.8) The hand-offs to WS-13.5, WS-14.12 and WS-14.9 in the report's earlier sections are unchanged. The unknown-patient body is exactly {"code": "USER_NOT_FOUND"} at the top level.
- [ ] (from WS-06.4) WS-06.8: read consumer.metrics.last_poll_at (datetime or None) and use await consumer.add_topics(topics) on a started consumer. From reading its source, aiokafka's getmany returns no messages while the broker is unreachable, so poll age alone does not reveal a dead broker.
- [ ] (from WS-06.4) WS-06.8 and WS-13.8: call consumer.stop() before cancelling the loop task. SafetyEventConsumer.stop() in notification cancels first today, so a page in hand is abandoned and redelivered instead of finished.
- [ ] (from WS-06.4) WS-13.8 and WS-18: handlers of one consumer now run concurrently across partitions, so any shared handler state must allow that. Order within a partition is kept.
- [ ] (from WS-06.4) WS-06.13: the OffsetTracker pruning now concerns a class the consumer no longer uses; prune it or retire it there.
- [ ] (from WS-06.4) Integrator: WS-06.6 runs in another worktree and shares suites. After landing both, re-run tests/solace_events, tests/realinfra/event-plane, and the notification and analytics suites.
- [ ] (from WS-13.4) WS-13.6: set first_detected_at from the event's detection time on OPEN; insert() stores it and save() never changes it.
- [ ] (from WS-13.4) WS-13.6: for a rise on an acknowledged episode, and for the exhausted re-page case, decide_episode sets status='open', repage_count=0 and pages_requested+1 in one save(). Without the extra page, save() ignores status and repage_count.
- [ ] (from WS-13.4) WS-13.6: claim() shares a record but is not a lock; the in-process guard per (alert_id, page_seq) is still needed.
- [ ] (from WS-13.4) WS-13.6: call pending_pages with a high limit and order by last try in the pager.
- [ ] (from WS-13.4) WS-13.6 / WS-13.8 / WS-13.10: inside transaction() call only the tx methods, get and the listings; the others wait for the row or lock the transaction holds.
- [ ] (from WS-13.4) WS-13.8: pass assessment_count=window.assessment_count to mark_risk_sent, or assessments recorded during the send are dropped from the digest.
- [ ] (from WS-13.4) WS-13.9: peek_ack_token(raw, *, now) exists on the Protocol and both stores. Consider sending the level shown with the confirm form and refusing a POST when it has risen since.
- [ ] (from WS-13.4) Unassigned: purge expired crisis_alert_ack_tokens rows.
- [ ] (from WS-13.4) WS-13.6: a decision that requests a page must set last_event_at = now (the plan already says so for ESCALATE); an older event time would make the new page due for re-paging too early. last_paged_at is the re-page clock, not proof of a delivery.
- [ ] (from WS-13.4) WS-13.7: EmailChannel returns the relay's free-text reply to DATA as DeliveryResult.message_id. Return a clean id (letters, digits, _ and -) instead, and never log that reply.
- [ ] (from WS-06.6) WS-06.7 and WS-06.8, store interfaces (OutboxStore, PostgresOutboxStore, InMemoryOutboxStore): OutboxRecord.claim_token: UUID | None; get_pending(limit=100, stale_after_seconds=120.0, *, claim_token=None); mark_published(id, *, claim_token=None) -> bool; reset_to_pending(id, next_retry_at=None, *, claim_token=None) -> bool; mark_failed(id, error, *, claim_token=None) -> bool; increment_retry(id, *, claim_token=None) -> int | None. Transitions act only on PUBLISHING rows. InMemoryOutboxStore.get_pending now returns copies.
- [ ] (from WS-06.6) WS-06.7 and WS-06.8, publisher interfaces: OutboxPoller(publisher, poll_interval_ms=100, batch_size=100, error_backoff_max_seconds=30.0, stop_timeout_seconds=10.0). flush_outbox keeps its signature, stops at the first failed send and raises on an outbox-store failure. Constants: DEFAULT_CLAIM_STALE_SECONDS=120.0, DEFAULT_RETRY_MAX_SECONDS=30.0, new CLAIM_RELEASE_TIMEOUT_SECONDS=10.0 and POLL_ERROR_LOG_INTERVAL_SECONDS=60.0. Private: EventPublisher._release_claims, _record_send_failure, _releases; _route_to_dlq is unchanged.
- [ ] (from WS-06.6) WS-06.8 and log users: new events outbox_claim_release_failed, outbox_send_failed_claim_lost, outbox_poller_flush_cancelled_on_stop. 'Outbox poll error' now carries error_type, consecutive_failures, suppressed and retry_in_seconds, and no longer carries error.
- [ ] (from WS-06.6) WS-06.8: pass stop_timeout_seconds under 5 s from the bridges, or call publisher.stop() in a finally, because the runtime cuts a shutdown step at 5 s plus 1 s grace.
- [ ] (from WS-06.6) WS-06.7: records now reach the DLQ after about 3 minutes of immediate send failures, so the reaper is the only recovery for longer outages. Also handle FAILED outbox rows whose DLQ write failed.
- [ ] (from WS-06.6) WS-06.7 and WS-06.8, interfaces added: EventPublisher.last_flush_send_failed: bool; claim_order(record) -> tuple[int, datetime] and SEND_FAILURE_BACKOFF_MAX_SECONDS = 0.5 in publisher.py; _route_to_dlq now returns bool (whether the DLQ holds the event). Store and poller signatures are unchanged from round 0.
- [ ] (from WS-06.6) Log fields: outbox_publish_failed_permanently has error_type instead of error; outbox_publish_failed_will_retry gains error_type. In DLQ rows written by the outbox, error_message equals error_type.
- [ ] (from WS-06.6) WS-06.7: if the DLQ save succeeds and mark_failed then fails, the row is sent again and can get a second DLQ row for the same event_id (as before this task). WS-06.6 and WS-06.7 must reach main together, because an outage longer than about 3 minutes parks events in the DLQ.
- [ ] (from WS-06.6) WS-06.10 or the migration owner: ix_event_outbox_claimable (source_service, created_at) no longer gives the claim order, so Postgres sorts the claimable rows on each poll. An index on (source_service, retry_count, created_at) would fix it.
- [ ] (from WS-06.6) WS-06.8: hand-off 2 of round 0 still stands (stop_timeout_seconds 10 against the 5 s runtime shutdown step).
- [ ] (from WS-06.6) WS-06.7 and WS-06.8: claim_order(record) in publisher.py now returns a datetime (the time the row became due) instead of tuple[int, datetime]. A released, unsent row keeps its past next_retry_at instead of NULL. No other signature changed this round; the full interface list is in the report.
- [ ] (from WS-06.6) WS-06.10 or the migration owner: ix_event_outbox_claimable (source_service, created_at) does not give the claim order. An index on (source_service, COALESCE(next_retry_at, created_at)) would.
- [ ] (from WS-06.6) WS-06.7 and WS-06.8, interface added: get_pending(limit=100, stale_after_seconds=120.0, *, claim_token=None, exclude_topics=(), only_topics=None) on OutboxStore, PostgresOutboxStore and InMemoryOutboxStore. flush_outbox passes both keywords, so any other store must accept them. only_topics=[] claims nothing; None means every topic.
- [ ] (from WS-06.6) WS-06.7 and WS-06.8, behaviour: flush_outbox(batch_size=100) -> int is unchanged, but can claim up to three times, and last_flush_send_failed can be True for a flush that also published rows. OutboxPoller always passes its full batch_size.
- [ ] (from WS-06.6) WS-06.7 and WS-06.8: the interfaces and hand-offs of the earlier rounds stand. They include claim tokens on every transition, a stop_timeout_seconds under 5 s from the bridges, and WS-06.6 and WS-06.7 reaching main together.
- [ ] (from WS-06.6) WS-06.10 or the migration owner: an index on (source_service, COALESCE(next_retry_at, created_at)) would match the claim order.
- [ ] WS-06.7 (controller ruling 2026-12-23): in publisher.py _retry_failing_topic, give a failing topic one never-sent row (retry_count 0, oldest first) and one due retry per flush. RED: at one failing row per second for 600 s in solace.safety, a new deliverable crisis row of that topic is sent within seconds (340 s today); see 'Fix round 3, Concern' in the WS-06.6 report.
- [ ] (from WS-13.7) WS-03.6: set EMAIL_SMTP_TLS_MODE in compose (none for the dev mail catcher, starttls in strict). A blank or unknown value is refused at start-up in every environment, so do not pass a blank through. Require EMAIL_SMTP_HOST and EMAIL_FROM_EMAIL in strict. EMAIL_USE_TLS is now unread.
- [ ] (from WS-13.7) WS-13.6: deliver_one makes one attempt and returns within timeout_seconds + 0.5 s, also with a relay that hangs at connect, EHLO, MAIL or DATA. error_message is a class name, ChannelNotConfigured or ChannelUnavailable.
- [ ] (from WS-13.7) WS-13.8: delete the consumers.py shim and its three test functions, cap the patient_line length, and prove STARTTLS with a certificate on mailpit.
- [ ] (from WS-13.7) WS-13.8 / WS-13.13: retire or rewrite ESCALATION_ALERT so that the raw escalation_reason no longer reaches email.
- [ ] (from WS-13.7) handoffs.md lines 49 (WS-13.7 half), 115 and 116 can be ticked.
- [ ] (from WS-13.7) WS-13.8: the plan text says 'none reported' whenever there are no codes. The new pager should keep the difference between nothing sent ('none reported') and indicators withheld ('not classified (open the patient record)').
- [ ] (from WS-13.7) WS-13.8: pass ack_url as a full http(s) URL. CRISIS_ALERT shows the single-use/24 hours sentence only for a URL. Delete the consumer shim and its legacy render tests; there are now more than the three the report first named.
- [ ] (from WS-13.7) X-15 clinician review: include the wording of the two new page sentences.
- [ ] (from WS-13.7) WS-13.6: the Categories line needs a third value, 'not classified (open the patient record)', in CRISIS_ALERT and CRISIS_UPDATE. CrisisSignal must carry whether indicators were dropped, including a free-text or unparsable escalation_reason. When only the stored episode is at hand and it has no codes, print 'not classified (open the patient record)', never 'none reported'.
- [ ] (from WS-13.7) WS-13.13: the Categories parser must exclude 'not classified (open the patient record)' as well as 'none reported'. Otherwise codes <= set(CATEGORIES) fails for every HIGH or CRITICAL contract example whose indicators are all withheld.
- [ ] (from WS-13.7) Bookkeeper: update the plan's contract line (WS-13.6, Produces, 'Email content per recipient') and the WS-13.6 and WS-13.13 briefs together.
- [ ] (from WS-13.7) WS-13.8: risk_alert_windows stores codes only, so a RISK_ALERT digest window without codes must not say 'none reported'.
- [ ] (from WS-13.7) WS-13.6 (was wrongly addressed to WS-13.8): cap the patient_line length where it is built.
- [ ] (from WS-13.7) WS-13.8 (was wrongly addressed to WS-13.13 / WS-13.8): remove or rewrite the ESCALATION_ALERT template. This needs an addendum, because WS-13.8 does not declare templates.py.
- [ ] (from WS-12.5) WS-12.6: detect must let an unreliable LLM result raise the level; today's guard only skips it. Do not copy clinical_summary into RiskFactor.evidence, which /check returns, because a long model reply can quote the user.
- [ ] (from WS-12.5) WS-12.6: a reliable but lower LLM score still lowers the detector score by averaging. No client is wired today, so max-only fusion must land in the same change as the client.
- [ ] (from WS-12.5) WS-03 (R-12-6): LLM_ASSESSOR_TIMEOUT_SECONDS is not in docker-compose.yml or deploy/env/env-contract.yaml on this branch, although the readiness note says it is. The code default of 1.5 applies.
- [ ] (from WS-12.5) WS-01: no code in services or src imports langchain_anthropic or langchain_core directly any more. Check langchain-anthropic and langchain-core for removal from services/safety_service/requirements.txt and the locks (LangGraph may still need langchain-core).
- [ ] (from WS-12.5) WS-12.6: detect must let an unreliable LLM result raise the level. Replies rescued by this fix always arrive with reliable=False and confidence 0.
- [ ] (from WS-14.6) WS-03 (R-14-3, never landed; blocks any strict boot): add USER_SERVICE_FRONTEND_URL to deploy/env/env-contract.yaml (user-service, not secret, required_in_strict true, dev default http://localhost:3000), docker-compose.yml and docker-compose.prod.yml. Retire USER_SERVICE_NOTIFICATION_SERVICE_URL; until then it is read only when SERVICE_NOTIFICATION_SERVICE_URL is unset.
- [ ] (from WS-14.6) WS-05 (R-14-6): set USER_SERVICE_FRONTEND_URL=http://app.e2e.invalid in docker-compose.test.yml for both profiles. The strict E2E stack cannot start user-service without it. make_user already parses this link format.
- [x] (from WS-14.6; landed in 9c2ccce) WS-13.7: the link holds an ampersand (?user_id=...&token=...). Render the plain-text email part without autoescape, or it becomes &amp;token= and the copied link is broken. Keep autoescape on for the HTML part.
- [ ] (from WS-14.6) WS-13.12: POST /api/v1/notifications/email must accept a plain (not on-behalf-of) service token from user-service, which holds service:write:notification. That route also logs to=request.to_email, an address in the logs.
- [ ] (from WS-14.6) WS-04.6: when the runtime initialises service auth, delete _start_service_auth from user-service main.py, because a second initialize_service_auth replaces the process singleton. Keep the check that mints a token at startup: ServiceTokenManager reads the key lazily.
- [ ] (from WS-14.6) WS-14.9: use issue(user_id, 'account_setup', timedelta(hours=72)) and consume(token, 'account_setup').
- [ ] (from WS-14.6) WS-14 erasure task: register account_tokens with delete_for_user. The rows outlive a soft delete today; verify_email already refuses them.
- [ ] (from WS-14.6) WS-08: UserService.verify_email(None, token) is ready for the {token} body.
