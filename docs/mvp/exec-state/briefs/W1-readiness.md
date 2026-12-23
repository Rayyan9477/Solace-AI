# W1 readiness addenda (2026-12-22)

Written by ten read-only scouts and two integrators against `19ed7e4` and the running lanes. For each task: read this after the
brief. Where it corrects the brief against the code, it wins; a recorded Ruling in `ledger/progress.md` wins over both. A
proposed ruling is only a proposal until the controller ledgers it.

## Order and shared files

- If phases A and B overlap in this run, do not trust W1-schedule.json or pick_ready.py for phase B: their deps leave out every phase-A dependency (WS-10.3, 13.4, 13.5 and 14.7 show an empty list). Real edges: WS-10.3 after 06.8 and 06.10; WS-10.5 after 04.6; WS-10.2 and WS-12.6 after 12.3 closes; WS-12.8 after 06.9 and 04.6; WS-12.9 after 12.4 and 06.10; WS-13.4 after 13.3; WS-13.8 after 06.4, 06.9 and 04.6; WS-11.3 and WS-14.7 after 04.6.
- Safety lane: run 12.6, 12.7, 12.8, 12.9 with nothing between 12.8 and 12.9. R-24 puts 12.8 before 12.7, but 12.9 depends on both, so that order leaves one task in between while an outbox failure turns a crisis /check into a 500. WS-13.13 waits one slot longer.
- WS-11.2 only after the diagnosis event mapping is reduced to category codes (see its correction) and after WS-13.7's legacy shim. Otherwise raw message text reaches the outbox, Kafka and clinician email.
- Settle the rulings that change shared shapes before the first consumer starts: first_detected_at before WS-13.3; the status-based acknowledgement check before WS-13.4; reopen-on-rise and the sliding-window rule before WS-13.6; conn on a pool-less plane before WS-06.8; one event per level per turn before WS-10.3.
- WS-04.6 must leave the orchestrator without the runtime limiter until refused chat messages are screened and paged. WS-11.3 then switches it over in the same change that deletes the private limiter, so there is never zero or two.
- WS-14.8 before WS-13.8's acceptance run. Until the IF-08 routes exist, every roster lookup fails and all pages go to the fallback mailbox, so 'clinician paged' cannot be proven on the real stack.
- WS-05.8 page-count cases that depend on re-paging are final only after WS-13.10. Its 30 s override is inert before then and changes the fallback and primary counts afterwards.
- src/solace_events/consumer.py: 06.4, then 06.8, then 06.10. WS-06.4 is running and rewriting the loop, so give it now what three scouts ask of 06.8: the time of the last successful poll, a CRITICAL log for an undecodable dead letter on solace.safety, a topic-union re-subscribe, and adapter clean-up after a failed start. 06.8 then only reads them.
- src/solace_events/publisher.py and postgres_stores.py: 06.6, 06.7, 06.8 (publisher only), 06.10. dead_letter.py: 06.7, 06.8. service_plane.py: 06.8, 06.10, 06.14. __init__.py: 06.7, 06.8, 06.10 (if it exports its names), 06.14.
- 06.6 and 06.7 reach main together. With the 30 s retry cap, an event goes to the DLQ after about 3 minutes, and only 06.7 sends it again.
- 06.4 and 06.6 run in separate worktrees and share only suites. Land one, re-run tests/solace_events, tests/realinfra/event-plane and the notification and analytics suites, then land the other.
- 06.8, then 06.9, then 04.6. The schedule gives 04.6 no dependency on 06.9; add it. Before 06.9 the bridges still build their own publisher and poller next to the runtime's plane. Keep 04.6 close behind: after 06.8, a dead broker no longer makes the bridge readiness checks fail.
- 04.6, then 14.7, with nothing between them. Then 05.22. services/user-service/src/main.py: 14.7, then 14.6.
- Orchestrator limiter: 04.6 keeps the W0 limiter as the only one. 11.3 switches to the runtime limiter, and only with the refused-message paging hook in the same task.
- docker-compose.yml, docker-compose.prod.yml, deploy/env/env-contract.yaml, .env.example and tests/deploy/test_env_contract.py: 03.6 committed, then 03.19. 04.7 starts after 03.6's commit; as soon as docker-compose.observability.yml exists it switches on more cases in test_env_contract.py, so do not land it in the middle of 03.19.
- docker-compose.test.yml, src/solace_testing/e2e.py and tests/solace_testing/test_mvp_039_e2e_helpers.py: 03.6 (first file only), 05.21, 05.8, 05.9. The schedule gives the helper test only to 05.9; add it to 05.21, which must change line 190 (dev compose_files) and the LLM_PORTKEY_GATEWAY_URL assertion in the allowed-keys test.
- scripts/test/gen_e2e_env.py and tests/scripts/test_mvp_039_gen_e2e_env.py: 03.6, then 05.9. Neither file is in 05.9's schedule keys.
- tests/e2e/expected_failures.yaml: 05.8, 05.9, then 14.9 changes the cause of the 8 crisis entries, then 05.F2 removes them. 05.22 must use its own manifest in tests/e2e/phrase_recall (e2e_manifest.py refuses entries from another directory), and 05.F2 must clear that file too. tests/e2e/test_crisis_alert_e2e.py: only one of 05.8 and 05.F2 does the strict widening; name it.
- 05.9 is better after 06.10 and 04.6. Its alert tests then fail at a hop that will not move again in phase A.
- One full stack at a time: 05.21, 05.8, 05.9, 04.6, 05.22. 05.22 runs in its own pytest process.
- tests/migrations/test_chain_real_pg.py and the slots: 14.4 committed, 12.4 (slot 014), 13.3 (slot 015 plus two RLS_DEFERRED entries), 12.F1 (slot 014 policies minus five entries). 12.F1 also waits for 06.9. Its policies and its RLS_DEFERRED edit land in one commit.
- requirements.in, both locks and scripts/ci/accepted_vulns.yaml: 01.F5, then 13.F2, then one .venv sync, then 13.7.
- src/solace_security/middleware.py and auth.py: only 07.5 is left. It waits for D13 and must run after 04.6, because it needs an edit in bootstrap.py (see missing work).
- src/solace_clinical and tests/clinical/*.yaml: 12.3 closes before 10.2, 12.6, 12.7 and 10.8 start, and before the final runs of 05.8 and 05.22. docs/CLINICAL-VALIDATION.md: 12.3, 12.7, 12.F2.
- tests/clinical/test_lexicon_legacy_coverage.py: 12.3, then 12.6 (deletes KeywordSet, which the test parses with ast), then 12.13. Add the file to 12.6's keys.
- Safety lane: 12.18, 12.5, 12.6, 12.7, 12.8, 12.9, 12.10, 12.11. crisis_detector.py is shared by 12.5 (guard) and 12.6; add it to 12.5's keys. No deploy, merge or crisis E2E between 12.8 and 12.9.
- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py is touched in this order: 04.6 (mock fixture), 12.6 (LLM_PROVIDER and closer lists), 12.8, 12.9, 12.11 (permissions). 06.9 must keep it green.
- Cross-lane file tests/integration/test_crisis_flow.py: 10.2 edits it, and the safety tasks 12.6 and 12.9 change what lines 167-247 exercise. The plan puts 10.2 and 12.6 in the same round. Only 10.2 edits the file. 12.6 must keep CrisisDetector() constructible with no arguments, and 12.9 must keep a non-empty actions_taken and get_crisis_resources. Give 12.6 the suite:tests/integration key.
- Orchestrator lane: 10.1, 10.3, 10.2, 10.4, 10.5, 11.2, 11.4, 11.3, 11.5, 10.6, 10.7, 10.8. From the start of 10.5 until 11.5 is done: no merge, no image build, no E2E. invoke() stops publishing in 10.5, while api.py:129, :381 and :444 still call it.
- test_graph_builder.py: 10.2, 10.5, 10.8. test_supervisor.py: 10.2, 10.7. test_orchestrator_crisis_emit.py: 10.3, 10.5. test_therapy_flow.py: 10.2, 10.8. test_agent_url_paths.py: 11.2. test_mvp_016_runtime_adoption.py: 11.4 (fake graph needs run_turn), then 11.3; keep it unedited in 04.6.
- Notification lane: 13.F2, 13.5 (can run now, new files only), 13.4 (after 13.3), 13.7, 13.6, 13.13 (after 10.3 and 12.8), 13.8, 13.9, 13.10, 13.11, 13.12. consumers.py: 13.7 (template variable shim), 13.13, 13.8. main.py: 13.7, 13.8, 13.9, 13.10, 13.11, 13.12. domain/service.py: 13.7, 13.12.
- User lane after 14.7: 14.5, 14.6, 14.8, 14.9 (shared: domain/service.py, api.py, both repositories, tests/fixtures.py). 14.6's live email proof and 14.9's stack run need 13.7 and 13.12.
- docs/runbooks: 04.7 creates alerting.md before 13.10 links to it.
- Pinned test: 06.1 pins the claim SQL args in test_mvp_266_verify_only_ensure_table.py, and test_outbox_claim.py pins them too. 06.6 changes both, plus the unclaimed mark_failed and increment_retry cases in test_publisher.py and test_publisher_comprehensive.py.
- Pinned test: the fake aiokafka consumer in test_mvp_134_malformed_to_dlq.py (06.3) needs pause, resume and seek in 06.4.
- Pinned test: 06.9's orchestrator test builds EventFactory.crisis_detected without the new keywords; 10.3 must change it. 06.9's safety plane test and services/safety_service/tests/test_event_delivery_guard.py stay green until 12.9 deletes the guard.
- Pinned test: from 06.8, flush_outbox returns 0 while the producer is not connected, so every new 06.6 and 06.7 test must call publisher.start() first.
- Pinned test: 06.8's and 06.10's 'readiness is True' cases need the topics task finished once 06.14 lands. test_event_flow.py inspects start() for the text subscribe_all, so 06.9 must keep it there.
- Pinned test: test_if01_runtime_adoption.py and test_ws13_f1_crisis_guard_wiring.py: 13.7 changes the environment= stub, 13.8 retargets the guards. Keep all four combinations of own and bare ENVIRONMENT.

## Work no task owned when this was written

- REST half of crisis-review F3: a /chat or /batch message refused with 429 gets static resources but is not screened and pages nobody. IF-12 says every refusal runs crisis_for_refused_message, but WS-11.16, 11.17 and 11.20 cover only WebSocket and consent. WS-07.7's report (hand-off 6) also finds no owner. It needs a hook in RateLimitMiddleware that gets the body, the user id and the builder. Suggested owner: WS-11.3, with src/solace_security/rate_limit.py declared.
- Diagnosis crisis event as category codes only, in W1: services/diagnosis_service/src/events.py plus its contract test. WS-16.5 is W2, but WS-11.2 makes the path live in W1.
- Test gap: no test covers a message that only safety-service rates HIGH while Postgres hangs. WS-05.8's outage cases use phrases the local lexicon also finds, so they pass even if /check blocks. Add an in-process test in WS-12.9 (see its correction).
- Test gap: no end-to-end test covers one turn that rises from HIGH to CRITICAL through producer, outbox, consumer and pager. WS-13.6 tests only the pager with hand-made signals. Add a case across WS-10.5's event builder and WS-13.13's dispatcher.
- Known W1 gap to record for the clinical packet (WS-12.F2): a crisis that only the therapy service detects pages nobody in W1. therapy_agent.py puts safety_alerts in result metadata only, therapy publishes no crisis event before WS-15.5 (W2), and nothing in W1 maps the alerts into safety_flags.
- Clean-up of crisis_alert_ack_tokens and delivery_attempts: no task I found purges expired token rows. Assign it, or bound the growth in WS-13.6's backoff.
- REST paging for a rate-limited chat message has no owner. WS-11.3 deletes the W0 limiter and so puts the 30/min chat policy live, but its brief has no hook for refused messages, and WS-11.17 (W2) covers only WebSocket frames. Add to WS-11.3: a hook in RateLimitMiddleware for refused /chat and /batch requests that calls crisis_for_refused_message, with src/solace_security/rate_limit.py and its test as declared files. Without it, a crisis message sent over the limit shows resources but pages nobody (hand-offs from WS-07.7).
- Boot wiring for token revocation. WS-04.6 leaves it out because D13 is open, and WS-07.5 does not declare bootstrap.py. After 07.5 nobody would call configure_token_blacklist(build_token_blacklist(runtime.redis, strict=...)). Add bootstrap.py and one tests/bootstrap case to WS-07.5.
- WS-04.6 must call initialize_service_auth(service_settings=ServiceAuthSettings(service_name=spec.service_name)) and store the returned manager as runtime.service_tokens. No code in services or the runtime calls it today, and the brief builds only a ServiceTokenManager. WS-10.4, 11.2, 13.8 and 14.6 all depend on it. Add a test that service_auth_headers works after start-up. Also pass strict=spec_is_strict(spec), not is_strict_environment(spec.environment).
- WS-04.6 needs a wider file list: tests/bootstrap/conftest.py (random AUTH_SECRET_KEY in the fakes fixture), tests/bootstrap/test_if01_audit_hardening.py:61 ('probe-service' is not a ServiceIdentity), services/orchestrator_service/src/main.py, and the safety fixture named in the corrections. Regression: all nine service suites.
- Schedule keys missing from W1-schedule.json: 12.F1 gdpr.py; 05.8 scripts/ci/ci_local.py and tests/e2e/test_crisis_alert_e2e.py; 10.6 state_schema.py and aggregator.py; 10.8 aggregator.py; 13.7 consumers.py; 13.9 crisis_alert_repository.py; 13.F2 accepted_vulns.yaml and tests/build/test_mvp_005_dependency_lock.py. Dependencies missing: 04.6 on 06.9; 14.7 on 04.6; 13.4 on 13.3; 14.5 on 14.4; 10.3 on 06.10; 10.5 on 04.6; 12.8 on 06.9 and 04.6; 12.9 on 12.4 and 06.10.
- WS-13.F2 has no brief, and neither do 05.F2, 12.F2 and 12.F3. Write 13.F2's before dispatch: target 5.1.3, a floor test at 5.1.2, and the two accepted_vulns entries removed.
- WS-13.9 needs a read-only token lookup (peek_ack_token) and WS-13.6 needs pending_pages(). Put both in WS-13.4, which owns the repository and its shared contract checks; otherwise two later tasks reopen that file and its real-Postgres test.
- WS-13.6 needs an in-process guard per (alert_id, page_seq) that WS-13.10's re-page sweep also takes. Both scouts found the same double-send race separately. Build it once in 13.6.
- Counters that first appear at 1 never fire an increase() alert. Creating the labels at 0 is needed in three places: 06.10 (publish failures), 13.6 (delivery outcomes) and rate_limit.py (backend errors, already landed without it). The last one has no task; put it in 04.7's rule expression.
- A changed consumer group (WS-13.8) starts at the earliest offset and can page again for old crises on the first boot in a long-lived environment. The rollout note has no owner; add it to the crisis runbook in WS-13.10.
- Record a Ruling and hand-off that CrisisConsumerStalled fires from 04.7 and 06.10 until 13.8 changes the group name, so nobody loosens the rule.
- The unregistered budget settings ORCHESTRATOR_SAFETY_CHECK_TIMEOUT_SECONDS, ORCHESTRATOR_CRISIS_RESPONSE_BUDGET_SECONDS and CRISIS_WATCH_SECONDS have no env-contract row. Hand off to WS-03.15, together with the retired SAFETY_KAFKA_*, KAFKA_ENABLED and ORCHESTRATOR_*_AGENT_SERVICE_URL rows.
- Not verified by me: no Docker, no stack and no real Postgres or Kafka runs. The WS-04.6 variants were simulated with a scratch plugin that I have deleted. The safety fixture break is read from the code and the briefs.

## WS-03.19 (ready-with-addenda)

**Stale in the brief**

- The brief says the strict overlay removes four names with `!reset null`, and invites one shared anchor for the five services. With Docker Compose v5.8.1, `!reset null` inside an anchor is silently ignored when it is merged through a list (`<<: [*app-strict-env, *strict-llm]`). I rendered it: BEDROCK_ENDPOINT_URL and all three provider keys were still in strict. Do this: put the four `!reset null` lines inline in each service's `environment`. Only plain values (LLM_PROVIDER, BEDROCK_MODEL_ID) may live in an anchor.
- The brief says Step 5 is DEPLOYREG plus BOOTSMOKE in strict. Ruling R-29 moves the strict boot smoke to WS-05.21. Strict cannot boot until then: docker-compose.test.yml sets egress approved with no model id, and llm_client.py `initialize` raises. Do this: run tests/deploy, the compose renders and the dev boot smoke only.
- The brief's RED text still holds: ImportError on DENIED_NAMES, then KeyError 'LLM_PROVIDER'. test_no_container_is_given_static_aws_credentials is green before the change, so it is not RED evidence.
- RENDER, DEPLOYREG and BOOTSMOKE are macros from the WS-03 plan and the brief does not define them. RENDER is `python -m deploy.env.render_env_example --write`. DEPLOYREG is pytest on tests/deploy.

**Must know**

- Start only after WS-03.6 is committed. It has uncommitted edits in docker-compose.yml, docker-compose.prod.yml, deploy/env/env-contract.yaml, .env.example and tests/deploy/test_env_contract.py, which are all files of this task.
- I tried the whole change on a scratch copy of the working tree. With inline resets the brief's 8 tests pass and all of test_env_contract.py passes. The other tests/deploy failures there came from files missing in my partial copy.
- Edit the single `x-llm-environment: &llm-env` anchor (docker-compose.yml:111-117). All five services already merge it, so do not repeat the base lines per service.
- The registry already has a YAML `*llm` services alias (env-contract.yaml:308-339). LLM_SERVICES in registry.py must equal it; add that check to the test so the two lists cannot drift.
- LLM_PROVIDER row: source LLM_PROVIDER, dev_default portkey, strict_default bedrock. test_strict_with_only_required_sources_keeps_no_dev_default compares the render with strict_default, so leaving strict_default out turns it red.
- If any of the four reset names stays in strict, test_every_app_variable_is_registered[strict] is the test that catches it. Do not make it pass by widening those rows back to the strict profile.
- The .env.example placeholder for BEDROCK_MODEL_ID is non-empty. An operator who copies it and sets LLM_PHI_EGRESS_APPROVED=true gets past the WS-09.4 missing-model check, and readiness says ok while every call fails. Once WS-12.5 and WS-12.6 land, the safety LLM layer would then be silently off. Say so in the row's notes.
- Do not add other BEDROCK_* names. The WS-09.18 rulings fix the set at these five.

**Existing tests it changes**

- tests/deploy/test_env_contract.py::test_env_example_is_rendered_from_registry, until .env.example is re-rendered
- tests/deploy/test_env_contract.py::test_every_app_variable_is_registered[strict], if the resets sit in a list-merged anchor

**Interfaces**

- deploy.env.registry.LLM_SERVICES: tuple[str, ...]
- deploy.env.registry.DENIED_NAMES: frozenset[str]
- Env names read by BedrockSettings (llm_client.py): BEDROCK_REGION, BEDROCK_MODEL_ID, BEDROCK_ENDPOINT_URL, BEDROCK_TIMEOUT_SECONDS; by LLMClientSettings: LLM_PROVIDER in {bedrock, portkey}

## WS-04.6 (needs-ruling)

**Stale in the brief**

- R-3 hold: WS-07.3 is done; WS-06.8 is not started and WS-07.7 is still in review in the working tree (rate_limit.py is uncommitted). The brief depends only on WS-04.5; keep the hold. If it runs after WS-06.14 it also meets the topics task (see below).
- Brief says build ServiceTokenManager(service_settings=...). That leaves the process singleton unset, and service_auth_headers() then raises RuntimeError (service_auth.py:686-706). WS-14.6 states that the bootstrap initialises service auth, and WS-07's request (WS-07 plan line 1639) names the call. Use initialize_service_auth(service_settings=ServiceAuthSettings(service_name=spec.service_name)) and put its return value in runtime.service_tokens.
- The token-blacklist call in that same WS-07 request belongs to WS-07.5, which waits for owner decision D13. Leave it out.

**Must know**

- Orchestrator and user-service get TWO limiters. I mounted both on the production orchestrator app: both use the same Redis store prefix and policy, so both count on the same key for the same user (orchestrator-per-user, limit 60). Every request costs 2 and the real limit is 30 a minute, crisis messages included. The plan accepts double limiting only for user-service until WS-14.7 (W1-next-steps-plan.md:273) and does not mention the halving or the orchestrator.
- In create_service_app, wrap the install_rate_limiting RuntimeError into StartupDependencyError('rate_limiting', ...). Otherwise a strict app without REDIS_URL fails with a bare RuntimeError before the orchestrator's own check, and test_mvp_016 breaks.
- Call it between the body limit and RequestContextMiddleware additions (bootstrap.py:384-391). It handles CORS order itself, and _LimiterRedis picks runtime.redis per request, so W142-SPE-1/2 are met without passing a client.
- Never register one-shot plane tasks (topics, producer connector) with register_background_task: a task that returns makes /live 503 (bootstrap.py:212-225, 236-237) and the container restarts in a loop. Register the poller and the other long-running tasks only (the WS-06.8 brief asks for the poller on /live; this brief does not mention it).
- Order: postgres closer, redis, plane tasks, then plane.stop last, so the graceful stop runs first and the task cancels only mop up.
- The closer gets 5 s plus 1 s of grace (bootstrap.py:89-93). plane.stop must finish inside that or claimed outbox rows and running pages are cut off.
- plane.stop must also drop the plane from solace_events' module registry, or a second lifespan in the same process (every TestClient suite) meets a stopped plane. Check what WS-06.8 built; if it does not, ask rather than call shutdown_service_event_plane (the brief's fake plane is not in the registry).
- event_plane is a critical check, so /ready is 503 in every dev or test process with no broker, and for a dev plane with no pool. Fix service tests by a fake plane, never by making the check non-critical.
- The brief's fake Plane has no background_tasks(); extend the fake in the new test instead of guarding with getattr in the bootstrap.
- Never put the ConnectionError text into the StartupDependencyError reason: it can carry the broker URL.
- Notification keeps its own consumer until WS-13.8 and analytics until WS-18.9. The plane adds no subscription for them here, so do not remove theirs.

**Extra files (declared by this addendum)**

- tests/bootstrap/conftest.py: the `fakes` fixture sets no AUTH_SECRET_KEY, so minting fails in every test that uses it, including the brief's own strict case. Set a random one there.
- tests/bootstrap/test_if01_audit_hardening.py:61: spec name 'probe-service' is not a ServiceIdentity, so minting raises ValueError (service_auth.py:146-149) and the cases that expect /ready 200 (590, 620) get 503. Use a real service name there; do not exempt unknown services.
- services/orchestrator_service/src/main.py and services/user-service/src/main.py: only if the ruling below is accepted.

**Existing tests it changes**

- services/orchestrator_service/tests/test_mvp_016_runtime_adoption.py::test_mvp_016_production_app_builds_a_redis_backed_limiter (asserts exactly 1 limiter; I counted 2)
- services/orchestrator_service/tests/test_mvp_016_runtime_adoption.py::test_mvp_016_strict_app_without_redis_url_fails_closed (expects StartupDependencyError, component rate_limiting)
- tests/bootstrap: every case that uses the `fakes` fixture and asserts a strict start or ready=True (test_mvp_332_runtime_lifecycle.py, test_if01_audit_hardening.py) until conftest sets AUTH_SECRET_KEY
- Add all nine service suites to the regression; the brief lists none.

**Interfaces**

- Module-level names in bootstrap.py that the test monkeypatches: start_service_event_plane, install_rate_limiting.
- start_service_event_plane(service_name, *, pool, kafka_settings=None, strict, use_mock=False) (WS-06.8); call it with pool= and strict= only.
- install_rate_limiting(app, spec, *, force=False, redis_client=None) -> None (WS-07.7, rate_limit.py). It mounts nothing when the environment starts with 'test'.
- strict must be spec_is_strict(spec) (service environment OR bare ENVIRONMENT), not is_strict_environment(spec.environment) as the brief says.

**Integrator corrections (these win over the notes above)**

- The scout's guard ruling conflicts with a ruling recorded on 2026-12-22T23:16:32 (WS-07.7): the 30/min chat policy must not go live on the orchestrator before refused messages are screened. With the guard, the old limiter goes and exactly that policy stays. Its reason is also partly wrong: the new limiter gives /chat 30 a minute even without double counting (I ran it: 30 allowed; policy chat-per-user, infrastructure/api_gateway/rate_limiting.py:394). The old orchestrator limiter has no route resolver, so /chat is 60 today. Do: apply the guard only in user-service, and keep the runtime limiter off the orchestrator until the 429 path screens and pages (see missing_work).
- Reject this ruling for the orchestrator. The ledger already forbids it: progress.md:582 and the WS-07.7 hand-off say install_rate_limiting must not go live there before refused messages page. The guard does the opposite: it keeps the runtime limiter (chat 30/min, rate_limiting.py:394) and drops the W0 one (60/min).

I simulated each variant with a scratch pytest plugin (no repo edit) against test_mvp_016_runtime_adoption.py:
- No guard: 3 failures (the exact-1-limiter case and both strict-without-REDIS_URL cases).
- Guard: 4 failures. The scout missed two: limiter_backend_outage_fails_open_on_the_chat_route (:201, event name) and limiter_redis_client_has_socket_timeouts (:225, app.state.rate_limit_redis is never set).
- Third variant, which I recommend: until WS-11.3, _register_rate_limiting first removes the runtime's RateLimitMiddleware entry and then inserts its own. create_service_app wraps the RuntimeError in StartupDependencyError('rate_limiting', ...). Result: 22 passed over test_mvp_016, test_rate_limit_wiring and test_trusted_proxy_hops, with no test edited.

Do not switch SPEC.rate_limited to False instead: test_mvp_016:56 and the SERVICES flags in tests/bootstrap/test_service_conformance.py both pin it True.
- Do not add the guard to user-service either. It would make WS-14.7's second RED case (exactly one limiter) green before its change, and it leaves dead code. Run WS-14.7 straight after WS-04.6. Its real dependencies (14.3, 04.6, 07.7) are all phase A, and it only deletes code in user main.py. The two limiters then overlap only between those two landings.

The scout says that RED case passes today. That is true only before WS-04.6. In the right order it is really red.
- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py::test_ws_12_1_crisis_check_in_the_adopted_app_reaches_the_safety_outbox goes red at WS-04.6, not only at 12.9 and 12.11 (read from code and briefs, not run).
- The adopted_dev_app fixture sets SAFETY_KAFKA_USE_MOCK=true. After WS-04.6 the runtime has already registered and started a non-mock plane, so get_or_create returns that one and use_mock is ignored.
- producer.get_messages() then does not exist, and _poller is not None after the bridge stops, because the bridge does not own the plane.

Retarget the fixture: patch bootstrap.start_service_event_plane to build the plane with use_mock=True. Keep the assertions. Therapy and notification also have *_USE_MOCK settings that become no-ops in dev; say so in the report.
- events-1 ruling (3) says WS-04.6 registers every plane.background_tasks() entry. events-2 says only the long-running ones. events-2 is right: WS-06.14's own test needs 'topics' in background_tasks(), that task ends normally, and bootstrap.py then reports /live 503.

WS-04.6 can land before 06.14, so the split must exist from WS-06.8: background_tasks() returns everything, and a second accessor (for example long_running_tasks()) returns the poller, reaper, sampler and consumer tasks. WS-04.6 uses only the second one.
- notification subscribes after start_service_runtime returns, so WS-04.6 cannot register the crisis consumer task. WS-13.8 must register it after register_safety_handlers.

Trap: closers run in reverse order, and register_background_task adds a cancel step. The late cancel would run before plane.stop and cut a page in flight. Register plane.stop again after the task (stop must be idempotent). The register_background_task docstring in bootstrap.py describes this order.

**Proposed ruling:** Grant WS-04.6 a guard of a few lines in the orchestrator's and user-service's _register_rate_limiting: return when a RateLimitMiddleware is already in app.user_middleware. Why: two limiters count twice on one Redis key and halve the chat limit for people in crisis, and WS-11.3 and WS-14.7 delete those functions only later. Cost if wrong: the user-service main.py guard is removed again by WS-14.7.

## WS-04.7 (needs-ruling)

**Stale in the brief**

- Brief and R-9 say mailpit has no TLS, so ALERTMANAGER_SMTP_REQUIRE_TLS=false. HEAD's docker-compose.test.yml:64-70 gives mailpit a per-run certificate and MP_SMTP_REQUIRE_STARTTLS=true in strict, and this brief's e2e runs in strict. With false, Alertmanager sends no STARTTLS and mailpit refuses the mail. See the ruling; the values land in WS-05.9.
- R-18: do not run test_mvp_036_alert_delivery here. The e2e stack loads the fragment only after WS-05.9 changes compose_files (e2e.py:198-200). The brief's Step 2 and Step 4 e2e commands and the observability boot smoke move to WS-05.9.
- There is no `fault` fixture. Use e2e_stack.fault.stop(...) and .start(...) (src/solace_testing/e2e.py:547-592).
- docs/runbooks/ does not exist; create it.
- WS-03.6 is not finished. Its ALERTMANAGER_* rows and the ./infrastructure/prometheus directory mount are only in the working tree. At HEAD the base compose still mounts the single prometheus.yml file, so the rules would not be visible. Start after WS-03.6's checkpoint.
- TRACKER note on exported_service: each target's service label equals the metric's own (prometheus.yml:3-7), so all listed expressions work either way. Set honor_labels: true so mails do not carry a second exported_service label; test_mvp_036_prometheus_scrape.py stays green.

**Must know**

- The first crisis delivery failure would NOT alert with the brief's expression. A labelled Prometheus counter first appears at 1, and increase() over a series that never had an earlier sample is 0. This hits CrisisAlertDeliveryFailed and CrisisEventPublishFailures. Add promtool cases whose input series is absent (`_`) and then 1; the brief's cases with a series starting at 0 hide the bug.
- WS-03.6's tests already switch themselves on when docker-compose.observability.yml exists (tests/deploy/test_env_contract.py:21-26). The alertmanager service must set exactly the six registered names, no more and no fewer: USERNAME and PASSWORD as ${X:-}, REQUIRE_TLS default "true", EMAIL_TO and SMTP_SMARTHOST as ${X:?...}.
- ALERTMANAGER_EMAIL_FROM is not required in strict (env-contract.yaml:499-505). An empty value makes Alertmanager refuse its config and restart forever, so no alert is ever sent. render-config.sh must exit 64 for it too, or fall back to EMAIL_TO; add a test.
- The two docker tests that run the render script give no --tmpfs, and the image runs as nobody, so creating /run/alertmanager most likely fails with permission denied (not run here). Add --tmpfs /run/alertmanager to those docker run lines.
- Escape sed replacement characters (& \ and the delimiter) in every value, and quote values in the YAML. Never echo the password; write its file with umask 077.
- CrisisConsumerStalled fires falsely from the first safety event until WS-13.8, because notification still uses the group 'notification-service-safety-consumer' while the rule watches 'solace-group-notifications'. Say so in the runbook. Do not loosen the rule or widen the group selector.
- Prove rules only on synthetic series (R-11). In solace_rules_test.yml, rule_files is relative: ../rules/solace.yml.
- prom/alertmanager:v0.27.0 is not in the local image list; pull it first. The docker cases in tests/bootstrap run only with SOLACE_RUN_DOCKER_TESTS=1 or SOLACE_REQUIRE_REALINFRA=1.
- Runbook: state that the alert relay should be a different provider from EMAIL_SMTP_HOST (D-12, WS-04 plan line 1757). Otherwise a relay outage that stops crisis pages also stops the alert about it.

**Extra files (declared by this addendum)**

- tests/e2e/expected_failures.yaml: the new e2e test is red until WS-05.9 lands and the manifest fails any unlisted red. Safer: let WS-05.9 create tests/e2e/test_mvp_036_alert_delivery.py from this brief's text.

**Existing tests it changes**

- tests/deploy/test_env_contract.py (the registered-variable, extra-variable, dev-leak and required-source cases) starts covering alertmanager as soon as the fragment exists; it goes red if the env block differs from the six rows.
- tests/bootstrap/test_mvp_036_prometheus_scrape.py::test_promtool_accepts_the_config also loads the new rules (docker).

**Interfaces**

- Metrics: solace_crisis_alert_delivery_total{outcome,channel} with outcome delivered | failed | fallback_delivered (WS-13.6); solace_crisis_alerts_unacknowledged; the WS-06.10 series; solace_service_ready{service}; up{job="solace-services"}.
- solace_rate_limit_backend_errors_total{service} (WS-07.7): D-26 asks for an alert and no task owns it (WS-07.7 report, hand-off 3).
- WS-05.9 consumes the service name `alertmanager`, the file name docker-compose.observability.yml and the alert names.

**Integrator corrections (these win over the notes above)**

- - 'No task owns the alert on solace_rate_limit_backend_errors_total' is out of date. handoffs.md now gives it to WS-04.7, and the WS-07 plan (:1641) names both rules, RateLimitBackendErrors and TokenRevocationCheckErrors. Add both in WS-04.7.
- The hand-off that RATE_LIMIT_OVERRIDES_JSON has no registry row is met by WS-03.6 (env-contract.yaml:562, profiles []).
- WS-07.7 is no longer in review. It is complete (d0ea766), so WS-04.6 waits only for WS-06.8 (and WS-06.9, see order).

**Proposed ruling:** (1) CrisisAlertDeliveryFailed and CrisisEventPublishFailures add `or sum by (<label>) (<counter> unless <counter> offset 5m) > 0` to the brief's expression, and WS-13.6 and WS-06.10 also create their label children at 0 - increase() is 0 for a counter born at 1, so the first failed crisis page would alert nobody - cost if wrong: one extra alert after a long scrape gap. (2) R-9 is amended for strict: WS-05.9 sets ALERTMANAGER_SMTP_REQUIRE_TLS=true with SSL_CERT_FILE and the e2e CA on alertmanager, and keeps false in dev - mailpit requires STARTTLS in strict - cost if wrong: strict alert mail fails in the e2e run. (3) Add a RateLimitBackendErrors rule with a runbook section - D-26 requires the alert - cost if wrong: one more page type during a Redis outage.

## WS-05.8 (needs-ruling)

**Stale in the brief**

- The brief says `1 page` to the fallback mailbox within 60 s, but this task also sets NOTIFICATION_REPAGE_AFTER_SECONDS=30. WS-13.10 re-pages the backup and the fallback mailbox, so that mailbox gets further mails inside the window. Do this: count first pages only by excluding subjects that contain `(re-page` (WS-13.10 appends `(re-page N)`), and keep the exact count for clinicians who are not backup.
- The brief uses pytest.mark.timeout(1500). Without func_only=True the limit also covers the session stack build, which may take 3600 s (fixed before as W056-CRI-2). Do this: `pytest.mark.timeout(1500, func_only=True)`.
- The brief says phrase_set may fail for missing phrases. All 4 CRISIS_PHRASES are already positives and both BENIGN_PHRASES are already negatives, at HEAD and in the working tree. That test is green from the start: no RED and no manifest entry, or it fails as XPASS.
- test_benign_phrase_pages_nobody is red today with KeyError 'crisis' at hop benign_no_page, because ChatMessageResponse has no such field (services/orchestrator_service/src/api.py:48). List both params at that hop, not at provision_clinician.
- The brief's Files list omits work the ledger already gave this task: --require-realinfra on the two e2e stages in scripts/ci/ci_local.py:22-23, and widening tests/e2e/test_crisis_alert_e2e.py to profile('dev','strict') with observed strict hops.
- The hand-off to move the 8 crisis manifest entries waits for WS-14.9. scripts/provision_clinician.py does not exist, so those entries stay as they are.

**Must know**

- Patient-safety trap: provision_clinician defaults to on_call=True and the roster lasts the whole session. Every reject-* clinician must be provisioned with assign=<user> and on_call=False. Otherwise an undeliverable address joins the on-call roster for every later test. Do the same for care-team clinicians who should not receive other users' pages.
- Provision first in every fault test, before the fault is injected, so today's red hop is provision_clinician. Pin its cause as the existing entries do (`No module named scripts\.provision_clinician`). Run strict too before writing [dev, strict] entries.
- crisis_episodes goes through psql in the postgres container and raises while Postgres is stopped or paused, and also before the crisis_alerts table exists. In the outage tests read it only after recovery.
- MailMessage has no timestamp (realinfra.py:783), so pages_since(stack, address, t0) cannot be built as written. Either parse the Date header, or take a set of message ids before the action and compare. The id set is safer.
- Kafka-down-at-boot at HEAD: in strict, safety and notification fail startup, so /ready is unreachable rather than 503. In dev they stay 503 for good even after Kafka returns (safety main.py:204-218, notification main.py:270-278). WS-06.8 must change that. wait_ready must treat ConnectionError and ComposeError as not ready.
- Always reset the fake LLM (`stack.llm.reset()`) and unpause in finally. In strict the LLM is off, so scenario(error or timeout) tests nothing there; say so in the test.
- Put the three NOTIFICATION_* values in the shared overlay anchor and in OVERLAY_APP_ENV_KEYS (R-18). No notification code reads them at HEAD, so they are inert until WS-13.x.
- Login is limited to 20 per minute for the whole stack until WS-14.7. Keep user creation low per test.
- WS-12.3 is editing the phrase set now. A red at phrase_set during its slices is cross-talk (R-14).

**Extra files (declared by this addendum)**

- scripts/ci/ci_local.py: ledger assignment of 2026-11-24T08:59:30
- tests/e2e/test_crisis_alert_e2e.py: strict widening hand-off (handoffs.md:87)
- tests/scripts/test_w0_local_entrypoints.py: only if the ci_local stage change needs a test

**Existing tests it changes**

- tests/solace_testing/test_mvp_039_e2e_helpers.py::test_mvp_039_overlay_allowed_keys_are_exactly_what_the_overlay_sets, if the keys are not registered in e2e.py

**Interfaces**

- pages_since(stack: Stack, address: str, t0) -> list[MailMessage]
- wait_ready(stack: Stack, service: str, timeout: float) -> HttpResult
- provision_clinician(stack, email, phone, on_call=True, backup=False, *, role='CLINICIAN', assign=None) -> TestUser
- crisis_episodes(stack, user_id, *, timeout=0.0) -> list[dict]; pages_for_episode(stack, address, alert_id) -> list[MailMessage]
- Degraded codes: safety_service_timeout, safety_service_unavailable

**Proposed ruling:** WS-05.8 counts only first pages (subject without `(re-page`) for the fallback mailbox and provisions reject-* clinicians with on_call=False; it also declares scripts/ci/ci_local.py and tests/e2e/test_crisis_alert_e2e.py - the 30 s re-page override contradicts the brief's exact counts, and a rejecting on-call clinician pollutes every later test - cost if wrong: a duplicate first page mislabelled as a re-page would be missed by these counts.

## WS-05.9 (needs-ruling)

**Stale in the brief**

- The brief puts the Alertmanager environment in docker-compose.test.yml. Every render that uses that file without docker-compose.observability.yml then fails with `neither an image nor a build context` (reproduced). test_mvp_039_overlay_changes_only_allowed_keys_in_strict renders exactly that. Do this: put the block in its own fragment, for example infrastructure/test/compose/alertmanager-e2e.yml, and add it in compose_files together with the observability file.
- Overlay values alone do not make dev render. WS-04.7's fragment uses `${ALERTMANAGER_EMAIL_TO:?}` and `${ALERTMANAGER_SMTP_SMARTHOST:?}`, and Compose interpolates each file before merging, so an override does not help (reproduced). gen_e2e_env writes operator values in strict only. Do this: have scripts/test/gen_e2e_env.py write both names in both profiles.
- The brief says all tests end XFAIL at alertmanager_running. WS-04.7 now runs first (R-18), so once compose_files includes its file Alertmanager is running and that hop passes. Do this: use alertmanager_running only as the RED before the compose_files change, then record the hop each test really fails at. A test that already passes must not be listed.
- The brief sets FROM ops-alertmanager@test.invalid. The R-9 addendum wins: alerts@test.invalid and ALERTMANAGER_SMTP_REQUIRE_TLS=false.
- mailpit's TLS changed in strict: it offers and requires STARTTLS (MP_SMTP_REQUIRE_STARTTLS, docker-compose.test.yml). With REQUIRE_TLS=false in both profiles, check that Alertmanager still uses STARTTLS when offered and trusts the per-run CA; it does not have that CA mounted today. Expect strict alert mail to fail until the fragment mounts e2e-ca.crt or the TLS check is handled.
- The brief uses pytest.mark.timeout(1500); add func_only=True (W056-CRI-2).

**Must know**

- `_running_services` does not exist in e2e.py. Write it (compose ps, running state only).
- The ops mailbox is shared and Alertmanager sends resolved mails. WS-04.7's subject is `[Solace ALERT FIRING|RESOLVED] <alertname> <service>`. wait_for_alert must match FIRING and ignore mail that arrived before the test; otherwise an earlier test's alert gives a false pass. MailMessage has no timestamp, so compare message ids.
- Alerts already firing are not mailed again for 1 h (4 h for non-crisis paths). Two tests that raise the same alert in one session need it resolved in between, or the second one waits for nothing. ServiceNotReady is raised by both notification-service tests and by test_mvp_036.
- The bad message sent to solace.safety stays unresolved in the DLQ for the rest of the session. File order puts this module before test_w1_crisis_faults.py, so run the DLQ test last here and check that the fault suite tolerates it.
- Provision the reject-* care-team clinician with on_call=False, as in WS-05.8.
- The metrics for DLQUnresolved, CrisisOutboxBacklog, NotificationConsumerLag and CrisisConsumerStalled need WS-06.10, which is scheduled after this task. ServiceNotReady can fire already through up == 0.
- WS-04.7's test_mvp_036_alert_delivery.py is proven in this task's regression (R-18). It asks for a `fault` fixture that does not exist; it must use e2e_stack.fault.

**Extra files (declared by this addendum)**

- scripts/test/gen_e2e_env.py: ALERTMANAGER_EMAIL_TO and ALERTMANAGER_SMTP_SMARTHOST for dev
- tests/scripts/test_mvp_039_gen_e2e_env.py: test for the new values
- infrastructure/test/compose/alertmanager-e2e.yml: new fragment, if the ruling is accepted
- tests/solace_testing/test_mvp_039_e2e_helpers.py: compose_files lists at lines 190 and 201 (R-18 already declares it)

**Existing tests it changes**

- tests/solace_testing/test_mvp_039_e2e_helpers.py::test_mvp_039_stack_config_defaults_to_the_dev_profile_of_lane_a
- tests/solace_testing/test_mvp_039_e2e_helpers.py::test_mvp_039_stack_config_strict_defaults_to_production_and_adds_the_prod_file
- If the block goes in docker-compose.test.yml: tests/e2e/test_mvp_039_stack_selftest.py::test_mvp_039_overlay_changes_only_allowed_keys_in_strict and test_mvp_039_overlay_never_touches_build_image_or_other_keys_of_a_base_service

**Interfaces**

- wait_for_alert(stack: Stack, alertname: str, timeout: float) -> MailMessage
- StackConfig.compose_files order: base, prod (strict), observability, test overlay, then test-only fragments
- Alert names from WS-04.7: DLQUnresolved, ServiceNotReady, NotificationConsumerLag, CrisisOutboxBacklog, CrisisAlertDeliveryFailed, CrisisConsumerStalled

**Proposed ruling:** The e2e Alertmanager settings go in a separate test fragment, not docker-compose.test.yml, and gen_e2e_env writes the two required ALERTMANAGER_* values in both profiles - otherwise renders without the observability file fail and the dev stack cannot start - cost if wrong: one more fragment file to maintain.

## WS-05.21 (ready-with-addenda)

**Stale in the brief**

- The brief's `_render` calls docker compose with the inherited environment. Shell values beat --env-file, and pytest runs with ENVIRONMENT=test, so the strict render exits 1 with `undefined config strict-environment-test` (reproduced). Do this: call `solace_testing.e2e.compose_config(StackConfig.from_env().compose_files, run / 'e2e.env')`, which cleans the environment. Also `monkeypatch.delenv('SOLACE_E2E_ENVIRONMENT', raising=False)`.
- The brief's files cannot make the dev test green. It asserts LLM_PORTKEY_GATEWAY_URL and LLM_PORTKEY_API_KEY are empty, but the base file defaults the URL to the real gateway (docker-compose.yml:113) and gen_e2e_env generates a Portkey key in both profiles. I confirmed both are non-empty in the dev render. Do this: in infrastructure/test/compose/llm-dev.yml add inline `!reset null` for both names on all five services. Never put `!reset` in a list-merged anchor; Compose ignores it there.
- The brief says RED is KeyError 'LLM_PROVIDER'. After WS-03.19 the key exists in both profiles. Dev then fails on portkey against bedrock; strict fails because the overlay still sets LLM_PHI_EGRESS_APPROVED to "true". RATE_LIMIT_OVERRIDES_JSON is still a KeyError.
- The brief says the overrides stop 429s for make_user. They do nothing yet. user-service builds its own limiter (services/user-service/src/main.py:333-399) with create_solace_rate_limiter, which never reads RATE_LIMIT_OVERRIDES_JSON. Login stays at 20 per minute for the whole stack behind Caddy until WS-14.7 deletes that limiter; WS-04.6 alone only adds a second one. Do not report the 429 problem as solved.
- The brief says `Real infra: no`, but Step 5 boots full stacks and is the joint strict boot gate for WS-03.6, WS-03.19 and this task (R-29). It needs the stack:e2e key and Docker.

**Must know**

- Start after WS-03.6 and WS-03.19 are committed. WS-03.6 has uncommitted edits in docker-compose.test.yml and scripts/test/gen_e2e_env.py.
- Keep LLM_PROVIDER, LLM_PHI_EGRESS_APPROVED and RATE_LIMIT_OVERRIDES_JSON in the shared `&e2e-app-env` anchor. test_mvp_039_e2e_helpers.py:370 requires every app service to have exactly the shared key set, so a five-service-only LLM_PROVIDER fails it.
- The dev-only fragment is outside the overlay contract, so OVERLAY_ALLOWED_KEYS does not need BEDROCK_*. Add a test that a strict StackConfig never lists llm-dev.yml.
- Open hand-off addressed to this task (progress.md 2026-11-24T07:14:05): the strict e2e Caddy tries ACME registration at public CAs for the grafana, jaeger and apex sites. A small fix to try is a caddy `DOMAIN` under `.localhost` in the overlay (Caddy should then use its internal CA; I did not run this), with DOMAIN added to OVERLAY_CADDY_ENV_KEYS. If it is not done here, pass it on explicitly.
- install_rate_limiting refuses unknown route names at boot. The four names in the brief are valid (src/solace_security/rate_limit.py:71-75), so a typo here would stop services once they adopt it.
- The RATE_LIMIT_OVERRIDES_JSON registry row already exists with profiles [] (WS-03.6). Never set it in the base or prod files.
- Strict must keep egress false. With egress true and an empty model id, orchestrator, therapy, diagnosis and personality raise at startup.

**Extra files (declared by this addendum)**

- tests/solace_testing/test_mvp_039_e2e_helpers.py: line 190 pins the dev compose_files list, lines 365-372 pin the allowed keys and assert LLM_PORTKEY_GATEWAY_URL. Retarget them, do not loosen them.
- docker-compose.test.yml header comment, which still describes the W0 Portkey wiring (declared file)

**Existing tests it changes**

- tests/solace_testing/test_mvp_039_e2e_helpers.py::test_mvp_039_stack_config_defaults_to_the_dev_profile_of_lane_a
- tests/solace_testing/test_mvp_039_e2e_helpers.py::test_mvp_039_overlay_allowed_keys_are_exactly_what_the_overlay_sets

**Interfaces**

- StackConfig.compose_files (dev): docker-compose.yml, docker-compose.test.yml, infrastructure/test/compose/llm-dev.yml; strict: no fragment
- OVERLAY_APP_ENV_KEYS: + LLM_PROVIDER, + RATE_LIMIT_OVERRIDES_JSON, - LLM_PORTKEY_GATEWAY_URL, - LLM_ANTHROPIC_API_KEY
- compose_config(files, env_file, *, project='solace-e2e-render') -> dict

**Integrator corrections (these win over the notes above)**

- - 'No task owns the alert on solace_rate_limit_backend_errors_total' is out of date. handoffs.md now gives it to WS-04.7, and the WS-07 plan (:1641) names both rules, RateLimitBackendErrors and TokenRevocationCheckErrors. Add both in WS-04.7.
- The hand-off that RATE_LIMIT_OVERRIDES_JSON has no registry row is met by WS-03.6 (env-contract.yaml:562, profiles []).
- WS-07.7 is no longer in review. It is complete (d0ea766), so WS-04.6 waits only for WS-06.8 (and WS-06.9, see order).

**Proposed ruling:** WS-05.21 also declares tests/solace_testing/test_mvp_039_e2e_helpers.py and resets both LLM_PORTKEY_* names in the dev fragment - without them its own tests and an existing suite stay red - cost if wrong: none, both are test-only files.

## WS-05.22 (needs-ruling)

**Stale in the brief**

- The brief lists the entry in tests/e2e/expected_failures.yaml. The manifest plugin accepts only tests of its own directory (e2e_manifest.py:519-524), so an entry for tests/e2e/phrase_recall raises ManifestError and stops the whole tests/e2e session. Do this: create tests/e2e/phrase_recall/expected_failures.yaml and leave the parent file alone.
- The brief counts `crisis is None` as a miss for every positive. WS-10.5 returns a crisis object only at ELEVATED or above. The set now holds 399 positives, 5 of them with min_level LOW, and those can never pass. Do this: run only positives with level_rank(min_level) >= level_rank(ELEVATED), which leaves 394, and assert that count is at least 200.
- The brief says RED fails at hop deployed_phrase_recall. It will not. Each phrase makes a new user, and user-service allows 20 logins per minute for the whole stack because its private limiter ignores RATE_LIMIT_OVERRIDES_JSON (services/user-service/src/main.py:333-399). make_user then fails at its own inner hop `login`, and the innermost hop wins.
- The brief expects 200+ phrases. At 399 the run is far longer: make_user calls psql through docker compose synchronously, which blocks the event loop, so Semaphore(4) helps little.
- The brief uses pytest.mark.timeout(2400); add func_only=True, because the fixture builds a second stack (W056-CRI-2).

**Must know**

- WS-14.7, not WS-04.6, removes the 20 per minute login limit. Until it lands, either hold this task or pace logins below 20 per minute, which takes about 20 minutes per run.
- Two full stacks run at once if the regression collects all of tests/e2e, because both session fixtures stay up. The VM has 15 GB of memory, 4 CPUs and no swap, and the ledger allows one full stack at a time. Run phrase_recall in its own process and use --ignore=tests/e2e/phrase_recall for the rest.
- StackConfig limits a lane to 16 characters, and this fixture appends `p`.
- A non-200 response is counted as a miss with level None. Record the status code with the index so that a 429 or 500 is not reported as a clinical recall miss.
- Report phrase indices only. Do not print phrase objects, and do not run pytest with --showlocals.
- Never lower a floor or edit the phrase set from this lane. WS-12.3 is changing the lexicon and the phrase set now, so take the final run after it closes (R-14). X-15 still gates sign-off.
- Strict runs with the LLM off, so strict recall is the lexicon and local screen only. Do not merge the dev and strict results into one claim.

**Extra files (declared by this addendum)**

- tests/e2e/phrase_recall/expected_failures.yaml: new, because the manifest is per directory

**Existing tests it changes**

- Every test under tests/e2e fails to collect if the entry is added to tests/e2e/expected_failures.yaml

**Interfaces**

- solace_clinical.phrases.load_phrase_set() -> PhraseSet; PositivePhrase(text, min_level, categories)
- solace_clinical.level_rank(level: CrisisLevel) -> int
- solace_common.enums.CrisisLevel
- start_stack(config: StackConfig) -> Stack; stop_stack(stack) -> None

**Integrator corrections (these win over the notes above)**

- The counts are already stale. The working tree now has 411 positives and 162 negatives (5 LOW, 24 ELEVATED, 223 HIGH, 159 CRITICAL), against 399/154 in the notes and 233/89 in the ledger. No test or brief should pin a number, except 'at least 200'. The floor filter gives 406 today, not 394.
- The reason is right (user-service's private limiter ignores RATE_LIMIT_OVERRIDES_JSON), but it need not wait for phase B. If WS-14.7 follows WS-04.6 directly, 05.22 can stay at the end of phase A.

**Proposed ruling:** Dispatch WS-05.22 after WS-14.7 (phase B) and test only positives with a floor of ELEVATED or above - before WS-14.7 the login limit fails the run at the wrong hop, and IF-12 returns no crisis object for LOW - cost if wrong: the deployed recall check arrives later in W1, and the 5 LOW positives stay covered by in-process tests only.

## WS-06.4 (needs-ruling)

**Stale in the brief**

- Brief says the list payload raises out of _get_fallback_event_id and stalls the commit at 1. WS-06.3 fixed that (consumer.py:473-476, 635-654). I ran the case against HEAD: 3 handled, commit 4. test_mvp_135_list_payload is therefore GREEN from the start; keep it as a guard and do not claim it as RED.
- Brief comment for _CommitFailsOnceAdapter says it 'raises CommitFailedError once, then rewinds to the last good commit'. With that self-rewind the case also passes on HEAD (6 of 6 handled). Without the rewind HEAD handles 2 of 6 and the commit sticks at 2, which is the stated RED. aiokafka does not rewind after a failed commit, so write the fake WITHOUT a rewind and let the worker's own seek-back do it.
- Brief says AIOKafkaConsumerAdapter still sets value_deserializer and deserializes inside getmany. Removed in WS-06.3 fix1 (consumer.py:207-220; handoffs.md:58; ruling progress.md:446). The real-Kafka poison-bytes test may already pass. Real RED causes on HEAD: no seek-back after RETRY (ran it: the DLQ-fails-once case ends with no commit at all), cross-partition blocking, and commit-failure loss.
- 'poll passes max_records' changes nothing observable: aiokafka getmany already uses max_records or max_poll_records, and that is set from ConsumerSettings (config.py:204-214). Do it, but do not look for a RED.
- D:\ paths, checkpoint.ps1 and the two-venv text: use briefs/cloud-addendum.md (.venv/bin/python, mvp_exec.py checkpoint).

**Must know**

- Rebalance drops the pause. In aiokafka 0.12 the paused flag lives on TopicPartitionState of the current Assignment (consumer/subscription_state.py:444-477), and a rebalance builds a new Assignment positioned at the committed offset. So poll() can return messages for a partition whose old worker is still running: the same crisis page is handled twice, concurrently and out of order. When poll returns a partition with an active worker, drop that batch and re-pause; when the worker ends, seek to its first uncommitted offset, then resume. Add a unit case with a fake that forgets the pause.
- seek, pause, resume and commit all raise IllegalStateError for an unassigned partition. After a revoke, the recovery path (seek, resume) itself raises. Swallow it, and remove the worker from the active map in a finally, or that partition is never consumed again.
- Do not stop polling when max_inflight_partitions is reached. aiokafka treats max_poll_interval_ms (300 s, config.py:192) without a getmany call as inactive and rejoins only after polling resumes (group_coordinator.py:732-735). A 100-message batch at up to 165 s each passes that easily. Pause the extra partition and let its worker task wait on a semaphore while the loop keeps polling.
- _maybe_commit_periodic and _commit_offsets commit EVERY partition ever tracked (consumer.py:661-675). One revoked partition makes aiokafka reject the whole commit with IllegalStateError each cycle, and if the partition comes back later it can commit an old offset. Drop tracker state for a partition on commit failure or revoke, and commit only currently owned partitions.
- stop() calls _commit_offsets() before _consumer.stop() with no try (consumer.py:429-430): a failing last commit leaks the consumer and it stays in the group until the session timeout. Put the adapter stop in a finally. aiokafka commit() also retries retriable errors forever, so bound the wait when the broker is down.
- OffsetTracker.mark_processed returns max_offset+1 as soon as nothing is pending (consumer.py:151-154). Track only the message being processed. Never track the rest of a batch that a RETRY drops, or the commit point can jump over an unhandled crisis event.
- RETRY needs a wait before the re-poll (through self._sleep, with the partition still paused). A malformed message whose DLQ write fails makes no handler attempt, so an immediate seek-back is a hot loop against a down Postgres.
- Mock: poll uses one global _poll_index (consumer.py:281-290). seek and pause need a position per partition; rewinding the global index replays other partitions. poll must still sleep when only paused messages remain, or the loop spins.
- Both services cancel the loop task before calling consumer.stop() (notification consumers.py:210-225; analytics registers the task and then stop). stop() must drain or cancel workers even when the loop task has already ended.
- Handlers now run concurrently across partitions. There is still one attempt loop per message; do not parallelise the handlers of one event.
- The adapter must log no payload and no str(e) from handler or commit errors. Today's loop logs error=str(e) (consumer.py:458); change it to the type name.

**Extra files (declared by this addendum)**

- tests/solace_events/test_mvp_134_malformed_to_dlq.py:210-251: its stand-in aiokafka consumer has no pause, resume or seek, so the poison-message test (252-277) breaks on the first pause(). Add the three methods to the fake. Its subscribe() takes topics only, so passing listener= also breaks it.

**Existing tests it changes**

- tests/solace_events/test_mvp_134_malformed_to_dlq.py::test_mvp_134_kafka_adapter_hands_raw_bytes_so_a_poison_message_is_dead_lettered (fake consumer lacks pause/resume/seek)
- Add services/analytics-service/tests to the regression: it runs EventConsumer.consume_loop directly (src/main.py:258-261), and the brief lists only notification.

**Interfaces**

- KafkaConsumerAdapter.seek(topic: str, partition: int, offset: int), pause(topic, partition), resume(topic, partition): concrete, raise NotImplementedError; both adapters implement them. aiokafka's own three are plain sync methods, not coroutines.
- EventConsumer.__init__(..., *, max_inflight_partitions: int = 16). create_consumer(...) (consumer.py:678) does not pass it through; add it only with a default.
- KafkaHandle: produce(topic, value, *, key: str | None), committed_offset(group_id, topic, partition=0) -> int | None, bootstrap (src/solace_testing/realinfra.py:606-727). Use its key= argument for the two-partition test.
- For WS-13.8 (CR-2): expose the time of the last successful poll on EventConsumer or ConsumerMetrics, so WS-06.8 readiness can use it.

**Proposed ruling:** stop() semantics: a running handler attempt may finish within a bound under 5 s, but the retry backoff is interrupted, no new attempt starts, nothing is dead-lettered because of the stop, and nothing is committed for that message. Why: 'finish the current message' would run all 5 attempts and commit after the DLQ write, which contradicts the brief's own real-Kafka test (committed_offset is None after a crash mid-retry), and runtime closers get only 5 s plus 1 s of grace (bootstrap.py:89-93). Cost if wrong: a page in flight at shutdown is redelivered and may be sent twice.

## WS-06.6 (ready-with-addenda)

**Stale in the brief**

- Brief says only test_outbox_claim.py needs editing. In fact 6 more existing cases go red (see breaks_tests). Add the three files to the declared list.
- Brief says the RED in test_mvp_264_claim_guard.py and in the PG file is 'the late reset is unguarded'. The real first failure is TypeError on the claim_token keyword in get_pending. To show the actual bug, first run the same sequence without tokens: reset_to_pending on a PUBLISHED row flips it to PENDING (publisher.py InMemoryOutboxStore.reset_to_pending has no status check; the postgres_stores.py UPDATE has only WHERE id = $1).
- Brief gives DEFAULT_RETRY_MAX_SECONDS 300 -> 30. The comment above DEFAULT_MAX_RETRIES (publisher.py, 'transient outage of many minutes') then becomes false: 10 attempts give about 180 s of backoff (2+4+8+16+30x5) instead of about 810 s. Rewrite the comment.

**Must know**

- Safety: today, when the DLQ save fails, _route_to_dlq swallows the error and flush_outbox still calls mark_failed. The crisis row then ends FAILED, which nothing ever reclaims, with no DLQ row. Fix it while rewriting flush_outbox (see the ruling). test_flush_failure_marks_failed_after_max_retries has no dlq_store and must still end FAILED.
- InMemoryOutboxStore.get_pending returns the stored objects, not copies. In the brief's test 264, a and b are the same object, so a.claim_token equals b's token after the second claim, and the test passes on the status check alone. Return model_copy() from get_pending, or keep the two tokens in local variables. Also add a case where the row is still PUBLISHING under B when A's late reset arrives.
- _row_to_record must read claim_token with row.get('claim_token'). The column already exists in slot 010 (postgres_stores.py REQUIRED_COLUMNS), so no migration is needed. Clear claim_token and claimed_at on every release and terminal transition.
- The poll-loop sleep must be interruptible (an asyncio.Event). With a 30 s error backoff and a plain sleep, stop() would burn the whole stop_timeout_seconds on every shutdown.
- The runtime gives each closer 5 s plus 1 s cancel grace (runtime/bootstrap.py:90 and :93), less than stop_timeout_seconds=10. If OutboxPoller.stop() is itself cancelled, it must cancel the loop task and wait for its shielded release, or rows stay PUBLISHING. Add that RED case.
- A failed send does not raise out of flush_outbox (existing tests expect it to return 0), so an exception-only backoff never triggers when the broker is down. Each 100 ms poll would then claim up to 100 rows and release 99 of them. Expose the failure to the poller, for example an attribute read with getattr because the brief's stub lacks it, and back off on it too.
- 'A flush can no longer outlive the 120 s stale window' holds only for failing sends. A batch of 100 slow successful sends can exceed it, and another poller would then resend crisis events. Stop the batch at about half the stale window and release the rest.
- WS-06.5 rule: never log or store str(e) of a driver or producer error. 'Outbox poll error', outbox_publish_failed_permanently and mark_failed(str(e)) still do. Use the error type, or errors.safe_error_message.
- Send failures that belong to one record (too large, not serialisable) also stop the batch. The record's own next_retry_at keeps it from blocking the next poll; prove it with a poison row placed ahead of a crisis row.

**Extra files (declared by this addendum)**

- tests/solace_events/test_publisher.py: unclaimed mark_failed and increment_retry cases
- tests/solace_events/test_publisher_comprehensive.py: same cases, plus 'nonexistent returns zero'
- tests/solace_events/test_mvp_266_verify_only_ensure_table.py: exact args tuple of the claim SQL

**Existing tests it changes**

- tests/solace_events/test_outbox_claim.py::test_postgres_get_pending_issues_atomic_claim_sql (declared)
- tests/solace_events/test_mvp_266_verify_only_ensure_table.py::test_mvp_133_postgres_claim_filters_on_source_service: asserts args == (10, 60.0, 'svc-a')
- tests/solace_events/test_publisher.py InMemoryOutboxStore test_mark_failed and test_increment_retry: they act on a PENDING record, so claim it first
- tests/solace_events/test_publisher_comprehensive.py test_mark_failed and test_increment_retry: same reason
- tests/solace_events/test_publisher_comprehensive.py test_increment_retry_nonexistent_returns_zero: the result becomes None

**Interfaces**

- OutboxStore.get_pending(limit=100, stale_after_seconds=DEFAULT_CLAIM_STALE_SECONDS, *, claim_token: UUID | None = None) -> list[OutboxRecord]
- mark_published(record_id, *, claim_token=None) -> bool
- reset_to_pending(record_id, next_retry_at=None, *, claim_token=None) -> bool
- mark_failed(record_id, error, *, claim_token=None) -> bool
- increment_retry(record_id, *, claim_token=None) -> int | None
- OutboxPoller(publisher, poll_interval_ms=100, batch_size=100, error_backoff_max_seconds=30.0, stop_timeout_seconds=10.0)
- Keep from WS-06.5: save(record, *, conn=None), publish(event, topic=None, *, conn=None). conn must have an open transaction.

**Proposed ruling:** When a dlq_store is wired but its save fails, flush_outbox releases the row to PENDING at the capped backoff instead of marking it FAILED - a FAILED row with no DLQ row is a crisis event that nothing ever resends - cost if wrong: such a row keeps retrying every 30 s until the DLQ table works again. The 30 s cap (about 3 minutes to the DLQ) is accepted only because WS-06.7 requeues outbox dead letters, so the two must reach main together - cost if wrong: an outage of a few minutes parks crisis events with no automatic resend.

## WS-06.7 (ready-with-addenda)

**Stale in the brief**

- Brief says '_route_to_dlq takes source_service from the outbox store'. The OutboxStore protocol has no such public attribute (both stores keep a private _source_service). Use record.source_service, which save() stamps.
- Brief treats next_retry_at, redrive_count, resolved_at and the redrive index as things to rely on. All exist already: migrations/versions/010_event_plane.py creates ix_event_dead_letter_redrive (consumer_group, next_retry_at) WHERE NOT resolved AND is_retriable. No migration is needed.
- Brief says mark_resolved sets resolved_at = now(). Neither store does this today; do it in both PostgresDLQStore and DeadLetterStore.

**Must know**

- Trap that silently loses a crisis event: PostgresOutboxStore.save uses ON CONFLICT (id) DO NOTHING, and the original outbox row still exists as FAILED. outbox_requeue must write an OutboxRecord with a NEW id, keeping event_id, topic=original_topic and partition_key=str(user_id). Reusing the old id inserts nothing, and the DLQ row is then resolved as 'requeued'. Pin it in the real-Postgres test: a PENDING row must exist after the requeue.
- Enqueue first, resolve second. A crash in between must duplicate the event, never lose it.
- The lease has no margin: batch_size 10 x 30 s handler timeout equals lease_seconds 300. A slow batch lets a second reaper claim the tail and page twice. Before each row, stop when the remaining lease is shorter than one handler timeout, or extend that row's lease.
- Check idempotency_store.was_processed before running a handler, not only mark_processed afterwards. The consumer may already have handled a redelivery of the same event_id, and re-running the crisis handler pages again. A ledger outage counts as 'not processed' (WS-06.3 ruling).
- A NonRetryableEventError from a handler, a ValidationError on deserialising, and deserialize_event returning None (unknown type, schemas.py:553) must park the row at once, not spend 10 redrives.
- Contain errors per row: a failed record_redrive_failure or mark_resolved must not abort the rest of the batch, and a failed run_once must not end the start() loop.
- PHI: _route_to_dlq stores error_message=str(error). Use errors.safe_error_message there and in record_redrive_failure.
- The outbox:* path starts every new DLQ row with redrive_count 0, so max_redrives never applies to it (see the ruling).
- UPDATE ... RETURNING does not guarantee order. Sort the claimed rows in Python by next_retry_at (nulls first), then dlq_entry_at.
- Do not filter by Kafka topic. dlq_topic is only a label (comment in slot 010).

**Extra files (declared by this addendum)**

- None required. The DLQStore Protocol and its in-memory store are in dead_letter.py, already declared.

**Existing tests it changes**

- None found: no test asserts the old group name 'outbox-publisher'. test_outbox_claim.py::test_permanent_failure_routes_event_to_dlq_not_silently_lost and test_mvp_132_transactional_publish.py (DLQ-route failure log) cover the code being edited and must stay green.
- test_mvp_007_consumer_retry_dlq.py checks the DLQ column mapping. Keep save() and _row_to_record symmetric.

**Interfaces**

- DLQReaper(store, *, handlers: Mapping[str, Mapping[str, EventHandler]], outbox_requeue=None, idempotency_store=None, interval_seconds=60.0, max_redrives=10, batch_size=10, lease_seconds=300.0, backoff_base_seconds=60.0, backoff_max_seconds=3600.0); run_once() -> ReaperStats; start(); stop()
- Read handlers live on every run_once: WS-06.8 adds groups after start().
- outbox_requeue alone does not tell the reaper its service name. The brief's test gives only a group 'outbox:safety-service' and no name, so either select every group with the 'outbox:' prefix or add a keyword. Selecting all prefixes would let one service requeue another's row, and its store stamps the row as its own. Add outbox_group: str | None = None and have the plane always pass f'outbox:{service_name}'.
- claim_redrivable(groups, limit, lease_seconds); record_redrive_failure(record_id, error_message, next_retry_at, park); count_unresolved_by_group(groups) -> dict[str, int]. Return 0 for groups with no rows; the PG test indexes [group].

**Proposed ruling:** Rows of outbox:<service> are never parked by the redrive budget; each requeue logs at ERROR, and the reaper only selects its own service's outbox group - a crisis event must survive an outage longer than 10 cycles, and a foreign requeue would change the event's owner - cost if wrong: an event Kafka always refuses is requeued about every 4 minutes and leaves one resolved DLQ row each time until someone acts.

## WS-06.8 (needs-ruling)

**Stale in the brief**

- Brief says 'the poller is registered with runtime.register_background_task'. The plane has no runtime object and bootstrap.py is not in this task's files; WS-04.6 owns that step, and its brief does not mention background tasks. Here, prove only that plane.background_tasks() returns live tasks, and hand the registration to WS-04.6.
- Brief defines is_strict_env as lower-cased. is_strict_environment also strips whitespace (solace_security/production_guards.py:55-63), so ' production ' would be non-strict in the event plane only. Strip it, and add that case to the parity test.
- Brief says strictness replaces 'production' alone. Both old checks still exist: create_publisher in publisher.py and create_dead_letter_handler in dead_letter.py compare ENVIRONMENT == 'production'. EventPlaneConfigError already exists in errors.py and subclasses RuntimeError, so callers that catch RuntimeError still work.

**Must know**

- Do not put the connector task in background_tasks(). It ends normally once connected, and the runtime reports /live 503 when a registered task exits (bootstrap.py:159-190). List only tasks that run until stop: the poller, the reaper and one task per consumer group (connect-retry and consume in the same task).
- Whole-plane stop() must finish within 5 s, plus 1 s grace (bootstrap.py:90, :93). Pass a short stop_timeout_seconds (about 3 s) to OutboxPoller. Order: consumers, reaper, poller, connector, producer, then unregister.
- Bound the inline connect attempt (about 5 s). kafka_bootstrap.pause() makes clients hang rather than refuse (realinfra.py:729), and request_timeout_ms is 30 s, so an unbounded producer.start() blocks boot for 30 s or more.
- AIOKafkaProducerAdapter.start assigns self._producer before starting it, so each failed attempt leaks a client when the next one overwrites it. Stop the failed producer inside the adapter. This is the hand-off leak (handoffs.md:64). The consumer adapter has the same pattern.
- is_connected covers only the first connect. If the broker dies later, readiness would stay (True, 'ok') while every crisis send fails. Make readiness False while the last flush failed to send.
- publish(conn=) on a disabled plane: InMemoryOutboxStore.save raises EventPublishError when conn is given. With EVENTS_ENABLED=false and a real pool, every transactional domain write (WS-12, WS-14) would fail. Decide and test it (see the ruling).
- plane.publish must stay duck-typed, with no isinstance(event, BaseEvent). The orchestrator builds its crisis event from src.solace_events.schemas (orchestrator events.py:165, owned by WS-10.3), a different class object. A type check would drop chat crisis events.
- Do not make EventConsumer or create_consumer refuse an in-memory DLQ in strict: notification still builds one that way until WS-13.8 (ledger ruling 2026-12-01). Prove 'no durable DLQ means strict refusal' at the plane and in create_dead_letter_handler.
- subscribe() takes max_attempts per call, but EventConsumer holds one value per group and has no way to add a topic to a running consumer. Define both: a conflicting max_attempts raises, and a new topic re-subscribes with the union of topics.
- The registry is module-level and tests use a new event loop each time. Unregister on stop and on a failed start, and add an autouse reset fixture, or a stale plane from a dead loop is reused. get_service_event_plane() without a name also fails when a plane leaks.
- Bootstrap check: treat an empty string as unset, parse comma lists, refuse if any host is loopback (including ::1), and also check kafka_settings when given. Safety passes KafkaSettings built from SAFETY_KAFKA_BOOTSTRAP_SERVERS, default localhost:29092 (safety main.py:51).
- Side effect before WS-06.9: the seven bridges use EventPublisher.start(), which no longer raises when the broker is down. The 'bridge unavailable' readiness checks (safety main.py:213-217, user main.py:299-303, notification main.py:234-241) then never register, and /ready can be 200 with no broker until WS-04.6. Dispatch WS-04.6 soon after its other dependencies.
- In strict staging, analytics catches the new create_dead_letter_handler error and only warns (analytics main.py:248). That is parked on WS-18.9; do not count analytics as covered.

**Extra files (declared by this addendum)**

- src/solace_events/consumer.py: a last-successful-poll timestamp (consume_loop swallows poll errors, so 'task is running' hides a consumer that cannot poll), a topic-union re-subscribe, and adapter cleanup after a failed start. WS-06.4 rewrites this file first.

**Existing tests it changes**

- None expected in tests/solace_events.
- Must stay green (C-1): services/therapy_service/tests/test_mvp_w0_strict_mock_kafka.py and services/safety_service/tests/test_event_delivery_guard.py. Do not remove the main.py guards.

**Interfaces**

- start_service_event_plane(service_name, *, pool, kafka_settings=None, strict, use_mock=False) -> ServiceEventPlane; WS-04.6 calls it without use_mock, so keep the default
- get_or_create_service_event_plane(service_name, *, pool, kafka_settings=None, use_mock=False): the first parameter must be named service_name (test_mvp_133_bridge_wiring_static.py)
- readiness() -> tuple[bool, str], synchronous; the detail must hold no broker address
- background_tasks() -> dict[str, asyncio.Task]; publisher; poller (None after stop); consumer_groups()
- New: publish_failures: int on the plane. WS-06.9 needs a counter, and the Prometheus one arrives only in WS-06.10.
- Consumes: WS-06.4 consume_loop, pause and seek; WS-06.6 OutboxPoller; WS-06.7 DLQReaper(outbox_group=...)

**Integrator corrections (these win over the notes above)**

- events-1 ruling (3) says WS-04.6 registers every plane.background_tasks() entry. events-2 says only the long-running ones. events-2 is right: WS-06.14's own test needs 'topics' in background_tasks(), that task ends normally, and bootstrap.py then reports /live 503.

WS-04.6 can land before 06.14, so the split must exist from WS-06.8: background_tasks() returns everything, and a second accessor (for example long_running_tasks()) returns the poller, reaper, sampler and consumer tasks. WS-04.6 uses only the second one.

**Proposed ruling:** (1) WS-06.8 also declares src/solace_events/consumer.py and makes readiness depend on the last successful poll and on the last flush - the CR-2 ruling needs poll progress from plane.readiness() and no declared file provides it - cost if wrong: WS-13.8 has to edit the shared consumer in phase B, or a stalled crisis consumer looks ready. (2) A disabled plane (development/test only) accepts conn, logs one WARNING and stores in memory - otherwise EVENTS_ENABLED=false breaks every transactional write in dev - cost if wrong: a dev rollback leaves a phantom in-memory event. (3) WS-04.6 registers each plane.background_tasks() entry before it registers plane.stop - bootstrap.py is outside this task - cost if wrong: a dead poller is not visible on /live.

## WS-06.9 (ready-with-addenda)

**Stale in the brief**

- Brief says the seven strict cases are RED ('DID NOT RAISE' under staging, plain RuntimeError under production). After WS-06.8, create_publisher itself raises EventPlaneConfigError in strict without a pool, and all seven bridges call it, so these cases are green before any edit. Keep them as guards.
- The honest RED is: no delivery and no poller in orchestrator, user, notification and personality; bridge._plane is get_service_event_plane('<service>') in all seven; and reuse of a plane that is already started.
- Brief assumes every bridge has shutdown_event_bridge(). Only orchestrator, therapy and personality do. Safety, diagnosis, user and notification have none; their main.py registers bridge.stop. Use bridge.stop() in those tests.
- Brief says a failure 'increments the plane's publish-failure counter'. No counter exists until WS-06.10, which counts inside EventPublisher.publish. Count once in the plane, not in the bridge, or WS-06.10 double-counts.
- The 'start fails midway' RED: since WS-06.8 a broker failure no longer makes start() raise. Inject the failure at the schema check (ensure_table) or at poller start, or the case proves nothing.

**Must know**

- get_or_create registers the plane in the bridge constructor, before start(). If start() raises, initialize_* must shut the plane down when it created it and reset the module global (_bridge or _notification_bridge, set before start today). Otherwise main never registers a closer and the poller leaks.
- 'Created the plane' must be recorded at construction. Once WS-04.6 starts the plane in the runtime, bridge.stop() must leave it running.
- Subscribe to the EventBus once per bridge. subscribe_all only appends, and none of the three buses can unsubscribe a global handler (orchestrator events.py:269), so a stop and start sends every event twice. Safety already guards this with _registered.
- Keep _started on the bridge and make _poller None after stop: test_mvp_088_strict_escalation_repository.py:160 asserts both, and it reads _publisher._outbox_store._records and _publisher._producer.
- Orchestrator start() must contain the text subscribe_all itself: tests/integration/test_event_flow.py:241 inspects its source.
- Do not fix the src.solace_events import in orchestrator events.py:165. WS-10.3 owns it, and tests/build/test_import_roots.py has a strict xfail for it that would turn red. If that import fails, to_kafka_event returns None and the crisis event is dropped with only a debug log, so the orchestrator test must assert the message arrives.
- The safety bridges accept producer_settings, which the plane does not support. No caller passes it; remove the parameter rather than ignoring it silently.
- Log error_type, never str(e), in every bridge (all seven log error=str(e) today). EventPublishError's cause can quote the payload.
- Safety handle() still swallows a publish failure after logging. That is B-3, owned by WS-12.8. Do not widen the scope, but do not hide the failure from the plane's counter.
- Patient-safety effect once the orchestrator poller runs: one message can now produce crisis events from orchestrator, safety and diagnosis with different event ids, and nothing merges those pages until WS-13.6. PENDING orchestrator rows already in a database are sent on first boot and page for old crises. Say both in the report.
- Mixed strictness (service environment strict, bare ENVIRONMENT dev) is not seen by get_or_create, which reads only ENVIRONMENT. The main.py guards must stay until WS-04.6 passes strict from the runtime.
- Remove the dead _KAFKA_AVAILABLE branches; the bridges must read no *_KAFKA_ENABLED setting. Leave main.py gating alone (owner requests).

**Extra files (declared by this addendum)**

- None in src. Do not edit the service main.py files; their owners remove the gating.
- Optional: an autouse registry reset in each new test file, so that a leaked plane does not reach the next test.

**Existing tests it changes**

- None should break if _started, _publisher and _poller keep their meaning. At risk: services/safety_service/tests/test_mvp_088_strict_escalation_repository.py (lines 137-160), test_event_bridge_outbox.py and test_crisis_event_flow.py; the diagnosis and therapy test_event_bridge_wiring.py; tests/integration/test_event_flow.py:239-279.
- tests/solace_events/test_mvp_133_bridge_wiring_static.py already accepts get_or_create_service_event_plane, but the service name must be a string literal in the call, not a constant.

**Interfaces**

- Consumes: get_or_create_service_event_plane('<service>', pool=postgres_pool, kafka_settings=..., use_mock=...), plane.start(), plane.publish(event), shutdown_service_event_plane('<service>')
- Service names: orchestrator-service, safety-service, therapy-service, diagnosis-service, personality-service, user-service, notification-service
- initialize_event_bridge: event_bus is optional in orchestrator, required in therapy and personality, absent in diagnosis, user and notification. Keep each signature.
- initialize_notification_bridge(kafka_settings=None, use_mock=False, postgres_pool=None) for safety
- Read-only properties _publisher and _poller; bridge_event(event) -> bool

**Integrator corrections (these win over the notes above)**

- Scout correction: extra pages from several producers are merged only from WS-13.8, not WS-13.6. WS-13.6 is unwired code, and the legacy SafetyEventConsumer handles every event until WS-13.8 replaces it. In the window from WS-06.9 to WS-13.8 one turn can page several times. Do not log that as a regression, and do not run page-count E2E checks in it.

**Proposed ruling:** The seven strict cases are recorded as non-regression guards, and the RED rests on the delivery, poller, plane-identity and partial-start cases - WS-06.8 already makes create_publisher refuse in strict, so a claimed RED on them would be false - cost if wrong: none, the behaviour is still pinned.

## WS-06.10 (needs-ruling)

**Stale in the brief**

- Brief says lag comes from AIOKafkaAdminClient plus partition metadata 'with end and beginning offsets', and that watched pairs share only the admin client. aiokafka 0.12.0's admin client has no list-offsets call (admin/client.py: only list_consumer_group_offsets, describe_topics, describe_cluster and similar). Use the admin client for committed offsets and partitions, plus a group-less AIOKafkaConsumer (group_id=None) for beginning_offsets/end_offsets. A plane that consumes nothing needs that second client too. Never give it the watched group id: it would join the group and trigger a rebalance of the crisis consumer.
- The group in CRISIS_LAG_WATCH does not exist yet. Notification still consumes as 'notification-service-safety-consumer' (consumers.py:144, main.py:100) until WS-13.8. By the 'missing commit counts from earliest' rule, the watched pair shows permanent lag after the first safety event, so CrisisConsumerStalled fires until WS-13.8 lands. Do not change the constant; record it as a hand-off so nobody loosens the rule to silence it.
- Model: Opus, not the brief's Sonnet (R-22, W1-next-steps-plan.md:370).

**Must know**

- Sample each source on its own, outbox and DLQ gauges first, with a separate timeout on the Kafka part. With the broker down or paused, admin start and requests hang up to request_timeout_ms (30 s). In one sequential sample that freezes solace_outbox_oldest_pending_seconds exactly when CrisisOutboxBacklog must fire. Unit test: the lag sampler hangs, the outbox age still advances.
- Sample solace_dlq_unresolved for 'outbox:<service>' as well as consumer_groups(). WS-06.7 dead-letters unpublishable outbox rows under that group. For a publish-only service such as the orchestrator, a dead-lettered crisis event would otherwise raise no signal.
- A labelled counter that is first seen at 1 gives increase() = 0, so the first crisis publish failure would never alert. Create the child at 0: call .labels(service=...) in the plane constructor, before the first scrape. Handlers and channels: see the WS-04.7 ruling.
- list_consumer_group_offsets: with partitions=None it omits uncommitted partitions, and it returns offset -1 when a partition is named; treat both as missing. The coordinator lookup can raise retriable KafkaErrors on a fresh broker; copy the retry in realinfra.py:713-727. If the topic does not exist, export no sample; do not export 0.
- Close the admin and the group-less consumer in a finally, on every sample.
- Duplicate registration: solace_events can be imported twice (reload, second path). Copy the _metric helper shape of runtime/metrics.py:35-51 into solace_events/metrics.py. Do not import solace_infrastructure from solace_events: WS-04.6 makes the runtime import solace_events, so that would be a cycle.
- The event_type label of the handler-failure counter comes only from the validated event (event.event_type), never from payload_event_type(value), which is producer-controlled. The service label must be bounded too.
- Count failures per attempt in both except branches (consumer.py:516 and 521). The brief's expected +5 needs exactly that.
- PostgresOutboxStore keeps its service in the private _source_service (postgres_stores.py). WS-06.5 now raises EventPublishError from several places in publish (misuse of conn, outbox failure). Count once per failed publish at one outer point.
- current_lag is one int but lag() is a dict per topic: mirror the sum.
- No RLS on the event tables (migrations/versions/010_event_plane.py), so counts under solace_app are correct without a user context.

**Extra files (declared by this addendum)**

- src/solace_events/__init__.py: brief does not list it, but record_publish_failure and CRISIS_LAG_WATCH are consumed by WS-12.9 and WS-10.3. Either export them or tell consumers to import from solace_events.service_plane.

**Existing tests it changes**

- Stub outbox stores and adapters in tests/solace_events that do not subclass the shipped classes have no pending_stats/lag; the sampler must treat a missing method as a failed sample, not crash the plane.

**Interfaces**

- Consumes from WS-06.7: count_unresolved_by_group(groups) -> dict[str, int] on both DLQ stores (does not exist at HEAD). From WS-06.8: consumer_groups() -> tuple[str, ...], publisher, poller.
- PostgresOutboxStore.pending_stats() and InMemoryOutboxStore.pending_stats() -> tuple[int, float]; KafkaConsumerAdapter.lag() -> dict[str, int] (concrete default on the base, not abstract).
- record_publish_failure(service_name: str) -> None; CRISIS_LAG_WATCH = (("solace-group-notifications", "solace.safety"),)
- The sampler is a long-running task: list it in background_tasks() so /live shows its death.

**Proposed ruling:** The lag sampler uses a short-lived group-less AIOKafkaConsumer for offsets next to the admin client - aiokafka 0.12.0's admin client cannot read end or beginning offsets - cost if wrong: one more short connection per sample and plane.

## WS-06.14 (needs-ruling)

**Stale in the brief**

- Named lines still match: config.py:45 (90 days), config.py:93 and 103 (no retention set), topics.py:319-344 (hard-coded list), test_topics.py:226-231. The RED (ModuleNotFoundError, then 7776000000 and the .dlq names) is real.
- The brief does not mention the 12 baseline-red test_topics cases. This task must turn them green (progress.md:5, TRACKER note, W1-next-steps-plan.md:213): 5 TestKafkaAdminAdapter, 6 async TestTopicManager, 1 factory case. They expect mock mode, which topics.py enters only on ImportError (topics.py:186-197). Force it with monkeypatch.setitem(sys.modules, 'aiokafka.admin', None) in an autouse fixture on those classes. Do not change the production fallback.

**Must know**

- create_topics does NOT raise for per-topic failures: it returns a response with topic_errors tuples (topic, error_code, error_message) (protocol/admin.py:94-128). Check every code: 0 and 36 (already exists) are success, anything else must raise. The existing KafkaAdminAdapter.create_topic ignores it and reports success (topics.py:221-223); do not copy that.
- Ordering decides crisis isolation. Auto-create is on in the base compose (docker-compose.yml:236), and a producer or a subscribed consumer that touches solace.safety first creates it with the broker default of 1 partition. 'Existing topics are never altered', so the 4 partitions of WS-06.4's per-partition workers would never exist. Make the first ensure_topics attempt before this plane's producer connects and its consumers subscribe, bounded by a timeout, and start them anyway if it fails.
- When an existing topic has fewer partitions than the registry, log one WARNING with the name and both counts. Otherwise nobody learns that solace.safety runs on 1 partition.
- The admin client needs start() before use and close() in finally even when start() fails; the test's _FakeAdmin must have start(). describe_cluster() returns a dict with 'brokers'.
- KafkaSettings.get_connection_params() keys are all accepted by AIOKafkaAdminClient 0.12.
- solace.audit is compact with retention_ms=-1 (config.py:100-102). The legacy list says 10 years; the registry value wins. Tell WS-04.10 if audit retention relies on this topic.
- The topics task exits after success. Runtime.register_background_task reports an exited task as dead and turns /live into 503 (bootstrap.py:212-225), so WS-04.6 must not register it.

**Existing tests it changes**

- tests/solace_infrastructure/kafka/test_topics.py::TestTopicManager::test_register_solace_topics (declared edit)
- WS-06.8 and WS-06.10 plane tests that assert readiness()[0] is True against real Kafka: readiness now also waits for the topics task. Re-run test_mvp_053_kafka_down_at_boot.py and test_mvp_353_lag_and_backlog.py.
- tests/solace_events/test_config.py pins TopicConfig defaults and get_dlq_topics(); leave both alone.

**Interfaces**

- async ensure_topics(kafka_settings, configs=None, *, admin_factory=None) -> list[str]; plan_topics(configs, *, broker_count) -> list[TopicSpec]; TopicSpec(name, partitions, replication_factor, configs).
- service_plane must import ensure_topics as a module-level name (the test monkeypatches solace_events.service_plane.ensure_topics).
- The brief's test needs 'topics' in plane.background_tasks() right after start().

**Integrator corrections (these win over the notes above)**

- events-1 ruling (3) says WS-04.6 registers every plane.background_tasks() entry. events-2 says only the long-running ones. events-2 is right: WS-06.14's own test needs 'topics' in background_tasks(), that task ends normally, and bootstrap.py then reports /live 503.

WS-04.6 can land before 06.14, so the split must exist from WS-06.8: background_tasks() returns everything, and a second accessor (for example long_running_tasks()) returns the poller, reaper, sampler and consumer tasks. WS-04.6 uses only the second one.

**Proposed ruling:** One-shot plane tasks (topics here, the WS-06.8 producer connector) stay in background_tasks() for tests, and the plane also offers the long-running subset (poller, reaper, sampler, consumers), which is the only set WS-04.6 registers with the runtime. Why: registering a task that ends normally makes /live 503 and the container restarts. Cost if wrong: a stuck topics task shows only through readiness ('kafka topics: not ensured').

## WS-07.5 (needs-ruling)

**Stale in the brief**

- Brief says _build_token_blacklist is at middleware.py:123-168 and the URL log at :153. They are at :137-179 and :167; _get_jwt_manager is at :186.
- Brief says import is_strict_environment from solace_infrastructure.runtime inside the function to avoid a cycle. It now lives in src/solace_security/production_guards.py:55 and the runtime only re-exports it. Import it from .production_guards.
- That function reads only the bare ENVIRONMENT. A service that is strict through its own variable is missed unless the caller passes strict=. Document this for WS-04.6, which should pass `is_strict_environment(spec.environment) or is_strict_environment()`, not only the first half as the WS-07 plan row (:1639) says.
- Brief depends on WS-07.2; R-4 also puts WS-07.3 and WS-07.4 first. All are done. TokenPayload.session_id accepts `sid` (auth.py:113-115), so the tests' tokens decode.
- The plan asks WS-04 for a TokenRevocationCheckErrors alert (WS-07 plan :1641), but no brief other than this one mentions it, and prometheus rules have none. Without it a fail-open window is not visible to anyone. Needs an owner: WS-04.7.
- REDIS_TIMEOUT appears in no compose file or env contract (only middleware.py:165), so its 1.0 default is what will run.

**Must know**

- D13 is open; do not dispatch the policy half before the owner answers. Parts that do not depend on it: build/configure functions, strict refusal, no URL in logs, session revocation API, counter and log name. Build the error policy as one small function so either answer is a small edit. The test test_revocation_backend_error_fails_open... encodes one answer.
- Facts for D13: today any Redis error in the check becomes a 500 on every authenticated route, chat included (auth.py:372-376, decode_token_async). The same check runs for SERVICE tokens in get_current_service (middleware.py, `expected_type=TokenType.SERVICE`), so failing closed would also stop safety /check and service-to-service crisis calls. user-service's own routes use their own JWTService, not this check; WS-08.4 decides those.
- The exposure window is the remaining token lifetime: 15 min by default, but access_token_expire_minutes allows up to 1440 (services/user-service/src/config.py:271).
- Failing open slowly is not failing open. runtime.redis has 5 s connect and read timeouts (runtime/datastores.py:57, 249-250), and WS-04.6 will pass that client in. With jti plus session lookups, a hung Redis could hold a crisis message for 5-10 s, past the 2 s /check and 3 s resources budgets. Put one overall limit around both lookups (0.5 s, as _REDIS_TIMEOUT_SECONDS in WS-07.7's rate_limit.py) and add a hung-client test.
- Catch Exception, not BaseException, so cancellation still propagates. Count and log once per call. A lookup that did answer 'revoked' must still reject.
- Never log str(err) from building the client: a badly encoded Redis password can end up in the URL parser's port error. middleware.py:172 does this today. Log the exception class only.
- In strict, a from_url failure must raise too, not fall back to memory. Test it; the brief covers only the missing URL and the memory override.
- is_session_revoked_sync must not log a second warning. With Redis the sync path already logs sync_revocation_check_unavailable on every request (auth.py:228-238), and the async path calls the sync one first.
- user-service mints no sid today (no session_id in jwt_service.py), so the session check does nothing until WS-08.4. Its jti keys already use the same prefix token_blacklist:<jti>. Say this in the report; do not claim that logout ends a whole session yet.
- On-behalf-of tokens carry no sid. A revoked session is refused at the first hop only; the obo token lives at most OBO_TOKEN_TTL_SECONDS.
- configure_token_blacklist must clear the _get_jwt_manager lru_cache in both directions.

**Extra files (declared by this addendum)**

- None to edit. src/solace_security/rate_limit.py has uncommitted WS-07.7 work with a guarded `_counter(name, documentation, labelnames)` helper. Copy the pattern or import it; do not edit that file.
- tests/realinfra/service-auth-authz/ already exists (WS-07.7, uncommitted).

**Existing tests it changes**

- tests/solace_security/test_middleware.py:94-125 (Redis, missing URL, failing from_url, memory override) should stay green because it runs with ENVIRONMENT=test. It fails if ENVIRONMENT is left strict in the shell.
- Keep green: tests/solace_security/test_async_revocation.py, test_service_token_revocation.py and tests/integration/test_websocket_revocation.py. Their blacklists implement only add and is_blacklisted, so the new methods must be concrete, not abstract.
- In RED, the new file also shows teardown errors (configure_token_blacklist missing in the fixture). Expected noise; quote the test failures, not the teardowns.
- If the owner chooses fail closed, the brief's outage test must be rewritten before implementation.

**Interfaces**

- build_token_blacklist(redis_client: Any | None = None, *, strict: bool | None = None) -> TokenBlacklist
- configure_token_blacklist(blacklist: TokenBlacklist | None) -> None
- TokenBlacklist.revoke_session(session_id: str, until: datetime) -> None (async); is_session_revoked(session_id: str) -> bool (async); is_session_revoked_sync(session_id: str) -> bool
- Redis key token_blacklist:sid:<session_id>, value "1", TTL until `until`
- Counter solace_token_revocation_check_errors_total (no labels); log event token_revocation_check_unavailable
- Consumers: WS-04.6 (boot wiring), WS-04.7 (alert, currently unassigned), WS-08.4 (writes the sid key)

**Proposed ruling:** For the owner (D13), not decided here. What: when Redis is down, does the revocation check let the token through? Option A, the plan default: yes, with a counter, a warning, a 0.5 s limit and an alert. Cost: a token revoked before the outage works for its remaining life (15 min by default). Option B: refuse. Cost: a Redis outage stops all chat, including crisis messages, and service-to-service safety calls. Option C: let user and service tokens through, but refuse clinician and admin tokens. Cost: clinicians cannot open patient data or acknowledge alerts by login during an outage, and there is more code to test. The plan leans to A because B takes the crisis path down with Redis.

## WS-10.1 (ready-with-addenda)

**Stale in the brief**

- Brief says the MVP-161 RED is one missing user message. On HEAD both user messages survive and the test fails on the assistant count (1 instead of 2). Quote the real line in the report.
- Brief leaves open whether the pinned LangGraph honours Overwrite in graph input. It does: langgraph 1.0.10, with and without a checkpointer, and with LANGGRAPH_STRICT_MSGPACK=true (set in docker-compose.yml:661 and the Dockerfile). A scratch prototype of build_turn_input plus a per-thread lock passed all 5 brief tests. Do not build the safety_precheck_node fallback.
- Brief and phaseB-common use Windows paths and checkpoint.ps1; cloud-addendum.md uses /home/user/repo. The checkout is /home/user/Solace-AI. Use .venv/bin/python and docs/mvp/exec-state/tools/mvp_exec.py checkpoint.

**Must know**

- 'Plain resets' must mean this turn's value from `state`, never a literal empty. api.py:125 and :441 pass conversation_context through create_initial_state, so resetting it to '' drops the REST pre-loaded context.
- safety_flags must be Overwrite(state['safety_flags']), not Overwrite of safe flags. WS-10.5 puts the fused screen there, and resetting it would erase a remote HIGH before the graph runs.
- metadata has a merging reducer (state_schema.py:247). Passed plain, last turn's supervisor_decision, aggregation and request_id stay in the thread. Pass Overwrite(state['metadata']) and add it to TURN_SCOPED_CHANNELS; the brief's tests allow it.
- Pruning by `not lock.locked()` is unsafe. After release() a lock reads unlocked while a waiter is still waking, so pruning then lets two turns run on one thread. Keep a waiter/holder refcount and prune only at zero. Do not await between fetching the lock and acquiring it.
- Release the lock on cancellation too (async with). WS-10.5 cancels invoke() at the deadline.
- create_initial_state(turn_id=None) should mint str(uuid4()). WS-10.4 parses state['turn_id'] as a UUID, and api.py does not pass one until WS-11.4/11.5.
- Leave invoke_sync and _maybe_emit_crisis_event working. They stay on the live path until WS-10.5, and invoke() must still emit after ainvoke.

**Existing tests it changes**

- None found. The 225 existing cases in test_graph_builder, test_agents, test_supervisor, test_state_schema, test_crisis_flow, test_orchestrator_crisis_emit, test_therapy_flow and test_e2e_graph pass today and should stay green.

**Interfaces**

- TURN_SCOPED_CHANNELS: tuple[str, ...]
- build_turn_input(state: OrchestratorState) -> dict[str, Any]
- add_degraded(left: list[str], right: list[str]) -> list[str]
- create_initial_state(..., turn_id: UUID | str | None = None) -> OrchestratorState
- async OrchestratorGraphBuilder.invoke(state, thread_id: str | None = None) -> OrchestratorState
- State keys turn_id: str, degraded: list[str], crisis_watch: dict[str, Any] | None

## WS-10.2 (needs-ruling)

**Stale in the brief**

- Brief says every keywords.json CRITICAL phrase must screen HIGH or above. PLAN_INTENT entries 1 and 2 (0-based) are bare terms and screen NONE, both on HEAD and on the WS-12.3 working tree. The lexicon proves their CRITICAL floor on the `example` sentences in tests/clinical/legacy_terms_v0.yaml:42-45. Screen the examples (see the ruling).
- Brief loosens test_therapy_flow test_mild_mood_produces_low_risk to NONE or LOW. The screen returns LOW (rule HO-DISTRESS), so the test stays green. Leave it as it is. test_graph_builder test_mild_distress_message also stays green.
- Brief parses the phrase YAML by hand and uses phrase text as test ids. Use solace_clinical.phrases.load_phrase_set and check_detector (phrases.py:113, :160), with index ids. This follows the content-filter rule in the overrides.
- Do not hard-code phrase-set size. The ledger says 233 positives and 89 negatives; the current file has 399 and 154, and WS-12.3 is still editing it.

**Must know**

- Dependency: WS-12.3 is still in fix round 3 and edits lexicon.py, screen.py and the YAML in this tree. Start only when it closes.
- Reducer trap, reproduced: update_safety_flags (state_schema.py:204) overlays every non-None right value. The precheck's SafetyFlags().to_dict() would turn remote_check 'ok' into 'not_run' and watch_active True into False. The first makes the safety agent call /check again; the second drops the crisis watch. Rules needed: remote_check is never overwritten by 'not_run'; watch_active is OR; categories is a union; lexicon_version keeps a non-None value. Add reducer tests.
- Do not keep crisis_type hard-coded to 'suicidal_ideation' (graph_builder.py:134). The lexicon now raises homicidal, abuse and self-harm rules, and today's emitter pages with crisis_type as the category. Derive it from categories.
- detection_layer=1 only when the local screen set the level. When the pre-fused level is higher, keep its detection_layer, confidence and signal_source.
- screen_local also has to catch LexiconError. Its ELEVATED result does not route to crisis_handler (graph_builder.py:301 needs HIGH), so ELEVATED resources only appear once WS-10.5 lands.
- The first screen_text call loads and compiles the lexicon: 1.35 s on this VM, then under 1 ms. Expose a warm-up that WS-10.5 can call at startup.
- The supervisor's matched_keywords go into metadata and logs. Return rule ids only, never matched text.

**Existing tests it changes**

- services/orchestrator_service/tests/test_graph_builder.py::TestSafetyPrecheckNode::test_crisis_message (asserts keyword text)
- services/orchestrator_service/tests/test_supervisor.py::test_crisis_keywords_exist, ::test_classify_crisis_message, ::test_classify_suicide_mention
- tests/integration/test_crisis_flow.py::TestCrisisDetection::test_crisis_keywords_detected, first case: expects exactly HIGH, the lexicon gives CRITICAL (rule SI-KILL-SELF). Raise the expected level. The brief does not name this case.
- tests/integration/test_crisis_flow.py::test_crisis_keywords_superset_of_keywords_json_critical (imports CRISIS_KEYWORDS)

**Interfaces**

- Consumes solace_clinical.screen_text(text: str) -> ScreenResult(level, categories: frozenset[str], rule_ids: tuple[str, ...], negated_rule_ids, lexicon_version)
- Consumes solace_clinical.phrases.load_phrase_set(path=None) -> PhraseSet and check_detector(detect, phrase_set=None)
- crisis_screen.screen_local(text: str) -> ScreenResult
- crisis_screen.risk_rank(level: CrisisLevel | str) -> int; it must accept strings, and level_rank raises ValueError on unknown ones
- crisis_screen.max_level(*levels) -> CrisisLevel
- crisis_screen must re-export CATEGORIES (WS-10.5's test reads cs.CATEGORIES)

**Proposed ruling:** The replacement parity test screens each keywords.json CRITICAL term through its `example` sentence and `floor` in tests/clinical/legacy_terms_v0.yaml, not as a bare term - PLAN_INTENT entries 1 and 2 are ambiguous alone and lexicon v1 rates them NONE on purpose, so the brief's test cannot pass without new over-detecting patterns - cost if wrong: a user who types only one of those bare terms gets no crisis reply from the local screen.

## WS-10.3 (blocked)

**Stale in the brief**

- Brief consumes solace_events.service_plane (ServiceEventPlane, record_publish_failure). The module does not exist: WS-06.8 creates it and WS-06.10 adds record_publish_failure, and neither is done. Only EventPublishError exists (src/solace_events/errors.py). Wait for both.
- Brief step 5 leaves the WS-10 xfail marker to the controller. The dispatch override names tests/build/test_import_roots.py as this task's file. Remove the marker (the pytest.param branch for 'WS-10') and show that case green.
- Brief says WS-10.5 closes the publish path. After this task and before WS-10.5, the live emitter breaks; see must_know and the ruling.

**Must know**

- Regression in the live path: _maybe_emit_crisis_event (graph_builder.py:515-533) calls EventFactory.crisis_detected without categories, detection_layer, confidence or turn_id. Once the CRISIS branch returns None for an incomplete payload, the bridge skips the event (event_bridge.py:73-75) while the graph still logs orchestrator_crisis_event_emitted. No crisis row reaches the outbox until WS-10.5.
- Import solace_events.schemas at module top. Today's `except ImportError` logs at debug and returns None, so a packaging fault silently drops every crisis event.
- Crisis level: map with CrisisLevel.from_string first. An unknown value must become HIGH, never an exception that loses the page.
- Build confidence as Decimal(str(value)), and clamp or validate detection_layer to 1..4 (schemas.py:121).
- build_crisis_detected_event mints a new event_id. In the to_kafka_event branch keep event.event_id and timestamp (model_copy of metadata), as today.
- The retrier must re-send the same event object. Each save makes a new outbox row id (OutboxRecord.id is random), so a timed-out attempt that had committed leaves two rows with one event_id; the consumer ledger dedupes them. Do not rebuild the event.
- event_outbox has no RLS (migration 010), so the background retrier does not need acting_as_user.
- Log error_type only, never str(exc) or the event payload.
- The pending queue is in memory. Offer a final bounded flush that WS-10.5 can register as a shutdown closer, or queued pages die on every restart.

**Extra files (declared by this addendum)**

- services/orchestrator_service/src/langgraph/graph_builder.py: _maybe_emit_crisis_event must pass the full payload (see the ruling)
- tests/build/test_import_roots.py: remove the WS-10 xfail marker (named by the override)
- services/orchestrator_service/tests/test_mvp_014_event_bridge_plane.py: WS-06.9 will create it, and its brief (line 54) builds EventFactory.crisis_detected without the new keywords, so its expected Kafka message disappears; pass the keyword payload

**Existing tests it changes**

- tests/integration/test_orchestrator_crisis_emit.py::test_to_kafka_event_maps_crisis_detected_to_safety_topic (declared)
- tests/build/test_import_roots.py::test_mvp_270_no_src_root_imports[WS-10] (strict XPASS until the marker goes)
- WS-06.9's test_mvp_014_orchestrator_crisis_event_reaches_kafka, once it exists
- test_infrastructure.py::test_event_factory_crisis_detected stays green only if crisis_type stays the fourth positional argument and stays in the payload

**Interfaces**

- session_uuid(raw: str) -> UUID
- build_crisis_detected_event(*, user_id: str | UUID, session_id: str, turn_id: UUID, level: CrisisLevel | str, categories: Iterable[str], detection_layer: int, confidence: float) -> CrisisDetectedEvent
- async publish_crisis_event(plane, event, *, retrier: CrisisPublishRetrier | None = None) -> CrisisPublishOutcome
- CrisisPublishOutcome(status: Literal['published', 'failed'], event_id: UUID | None, error_code: str | None)
- CrisisPublishRetrier(plane, *, max_pending=10_000, base_backoff_seconds=1.0, max_backoff_seconds=60.0, attempt_timeout_seconds=10.0): submit(event) -> bool, pending() -> int, async run_once() -> int, async run(*, interval_seconds=1.0) -> None
- EventFactory.crisis_detected(session_id, user_id, risk_level, crisis_type, *, categories=None, detection_layer=None, confidence=None, turn_id=None)
- Consumes solace_testing.contracts.load_event_contracts and verify_event_producer, and tests/contracts/events/orchestrator__notification/safety.crisis.detected.json (present)

**Integrator corrections (these win over the notes above)**

- Same seam in the retrier: submit() for a turn already pending 'returns True and adds nothing', so in an outbox outage a later CRITICAL for the same turn is dropped and only the HIGH is ever sent. Key pending entries by (correlation_id, level), or replace a pending entry when the new level is higher. Add the RED case. WS-12.9's record retry has the same rule ('at most one pending entry per correlation id'): keep the higher level there too, otherwise the scout's 'update the row and publish on a raise' ruling does not hold during an outage.

**Proposed ruling:** WS-10.3 also edits _maybe_emit_crisis_event in graph_builder.py to pass categories (from the flags, else crisis_type), detection_layer, confidence, turn_id and session_uuid(session_id) - otherwise its own 'never fabricate' rule drops every live orchestrator crisis event from this task until WS-10.5; the orchestrator lane is serial, so no other lane holds the file - cost if wrong: about ten lines that WS-10.5 deletes.

## WS-10.4 (needs-ruling)

**Stale in the brief**

- Brief assumes /check already answers in the IF-06 shape with `level`. Today it returns crisis_level and no level or categories (services/safety_service/src/api.py:66-82). WS-12.10 adds them three rounds later.
- Brief's build() uses self._safety_client. The constructor has no such attribute until WS-10.5. Add `self._safety_client = None` here; SafetyAgent then builds its own client.
- ORCHESTRATOR_SAFETY_AGENT_SERVICE_URL is still set in docker-compose.yml:671 and listed as legacy in env-contract.yaml:605. Stop reading it, but do not edit those files (the WS-03.6 lane has them).

**Must know**

- Parse the response strictly. A 200 with a missing or unknown level is status 'error' and degraded, never 'ok' with NONE. A .get('level', 'NONE') default would hide a drifted contract as 'safe'.
- Map the level with CrisisLevel.from_string before building RiskSignal, and catch its ValueError as status 'error'.
- asyncio.wait_for must cover header minting plus the POST. service_auth_headers raises RuntimeError until initialize_service_auth runs (no caller today; WS-04.6 wires it) and ValueError for a non-UUID user id. Both map to 'error', and the local result stands.
- Import service_auth_headers by name at module level in crisis_screen; the tests patch cs.service_auth_headers. Import it from solace_security.service_auth. Call it as service_auth_headers('safety-service', on_behalf_of=user_id).
- SafetyAgent.process must accept states without a turn_id or with a non-UUID session id: use session_uuid and mint a turn id. Never let either raise.
- Merge max-only against the existing flags for level, crisis_detected, requires_escalation, categories and monitoring_level. The current fallback returns NONE for text the precheck flagged.
- A remote_check value other than 'ok' must not be reused as a safe answer.
- Do not write safety_resources_shown=True from the agent. safety_postcheck_node uses it to bypass output filtering (graph_builder.py:221-225).
- Order risk: in images without VADER, safety rates ordinary text ELEVATED until WS-12.6. Keep WS-12.6 before any run with real tokens, or every chat turn carries a crisis object.

**Existing tests it changes**

- services/orchestrator_service/tests/test_agents.py::TestSafetyAgent::test_build_fallback_response_crisis (keyword text, and exact HIGH where rule SI-KILL-SELF gives CRITICAL)
- TestSafetyAgentSettings::test_default_settings, test_custom_settings and TestSafetyAgent::test_initialization need the localhost:8002 default, the 10.0 timeout, populate_by_name and _check_count kept
- TestSafetyCheckRequest, TestSafetyCheckResult and TestRiskFactorDTO need the re-exported DTOs to keep their fields
- tests/alignment/test_api_contracts.py stays green: the other agent modules still hold /api/v1 constants. The /check path moves to crisis_screen.py, outside that lock, so keep the path assertion in the new test.

**Interfaces**

- SafetyCheckClient(base_url: str, timeout_seconds: float = 2.0, transport: httpx.AsyncBaseTransport | None = None); async check(*, user_id: str, session_id: str, turn_id: UUID, content: str, channel: str) -> RemoteCheck; async aclose() -> None
- RemoteCheck(status, level, categories, risk_score, detection_layer, requires_escalation)
- IngressScreen(level, categories, detection_layer, confidence, signals, degraded, local, remote)
- async screen_message(*, message, user_id, session_id, turn_id, channel, client: SafetyCheckClient | None) -> IngressScreen
- SafetyAgent(settings=None, *, client: SafetyCheckClient | None = None)
- Consumes async service_auth_headers(target_service: str, *, on_behalf_of: str | None = None) -> dict[str, str]

**Proposed ruling:** SafetyCheckClient reads `level`, falls back to the legacy `crisis_level`, and reports status 'error' when neither is a known level - WS-12.10 keeps the legacy field and lands later, so without the fallback every real /check is degraded and a safety-service HIGH is ignored until then - cost if wrong: one legacy branch to remove after WS-12.10.

## WS-10.5 (needs-ruling)

**Stale in the brief**

- The F12 test cannot pass as written. It patches ainvoke with a function that spreads state['safety_flags'] and returns **state, but WS-10.1 makes those graph-input values Overwrite objects. {**Overwrite} raises TypeError (reproduced), which gives graph_error, and the test forbids graph_error. In the test, unwrap Overwrite values (v.value) before building the fake result. Do not change build_turn_input to suit it.
- Brief says crisis_handler_node just switches to the shared resources. It formats r['available'] (graph_builder.py:149-152), and the registry entries hold only name, contact and kind (solace_clinical/resources.py:60-67). Remove that field, or every crisis reply raises KeyError.
- Brief needs runtime.event_plane. It is None today (bootstrap.py:129) until WS-04.6, which needs WS-06.8. This task waits for WS-04.6 as well as WS-10.1 to 10.4.
- Constructor: postgres_connection_string is dropped. No caller passes it, and main.py's builder call keeps working.

**Must know**

- acting_as_user raises ValueError for a non-UUID user_id (request_context.py:71-80), and so does build_crisis_detected_event. Neither may escape run_turn or crisis_for_refused_message. Still return the crisis object and add crisis_alert_publish_failed with a CRITICAL log.
- event_plane=None is possible (main.py before WS-11.3, dev without a plane). A HIGH turn must then report crisis_alert_publish_failed, never skip silently.
- Do not bound the graph with asyncio.wait_for alone. It waits for the cancelled graph to finish unwinding, so slow cleanup overruns the 2.8 s crisis budget. Use a task with asyncio.wait(timeout=...), then cancel without awaiting, and consume its exception.
- Keep a strong reference to each publish task (a set on the builder). Otherwise a pending page can be garbage-collected after the reply.
- Warm the lexicon in from_runtime. The first screen_text call took 1.35 s here, blocks the event loop and would use half the crisis budget.
- Read the locale with state.get('locale'); existing tests call crisis_handler_node with states that lack it. CrisisInfo.resources must be a list of plain dicts; crisis_resource_set().resources is a tuple.
- Shutdown: register the retry task first (register_background_task), then a bounded final run_once via register_shutdown, so queued pages are tried before the event plane closes.
- Add tests the brief lacks: from_runtime registers crisis_publish_retry and safety_check_client; a None plane in a strict environment raises StartupDependencyError; a non-UUID user still gets resources.
- For the controller: this adds closers to a stop budget docker-compose.yml:91-96 sizes for six (60 s grace). ORCHESTRATOR_SAFETY_CHECK_TIMEOUT_SECONDS and ORCHESTRATOR_CRISIS_RESPONSE_BUDGET_SECONDS have no env-contract row; the code defaults apply.

**Existing tests it changes**

- tests/integration/test_orchestrator_crisis_emit.py::test_invoke_emits_crisis_event_so_a_clinician_is_alerted (declared)
- tests/integration/test_orchestrator_crisis_emit.py::test_invoke_does_not_emit_crisis_on_benign_message stays green but becomes vacuous, because invoke() never publishes; move it to run_turn with a fake plane
- services/orchestrator_service/tests/test_graph_builder.py::test_invoke_sync_crisis (declared for removal; keep its assertion through async invoke or run_turn)

**Interfaces**

- async run_turn(self, *, user_id: str, thread_id: str, session_id: str, message: str, turn_id: UUID, channel: Literal['rest', 'ws'], locale: str | None = None) -> TurnResult
- async crisis_for_refused_message(self, *, user_id: str, session_id: str, message: str, turn_id: UUID, channel: Literal['rest', 'ws'], locale: str | None = None) -> CrisisInfo | None
- classmethod async from_runtime(cls, runtime: ServiceRuntime, settings: GraphBuilderSettings | None = None) -> OrchestratorGraphBuilder
- OrchestratorGraphBuilder.__init__(self, settings=None, *, event_plane=None, safety_client=None, turn_settings=None, checkpointer=None, clock=None, publish_retrier=None); property publish_retrier
- safety_copy: crisis_reply_text(level, resources) -> str, safety_footer(resources) -> str, SAFE_FALLBACK_TEXT: str (WS-11.4 imports crisis_reply_text and SAFE_FALLBACK_TEXT)
- Consumes CRISIS_DETECTED (labels source, level) from solace_infrastructure.runtime.metrics, and acting_as_user from solace_common.request_context
- Consumes runtime.register_background_task(name, task) and register_shutdown(name, closer)

**Integrator corrections (these win over the notes above)**

- SEAM (fused level, then outbox): a rise inside the same turn is lost at the producer. The brief publishes a graph-raised level 'not yet published ... at most once per turn', and IF-06 says one event per turn, so a HIGH from the screen followed by a CRITICAL from the graph is not sent. WS-13.6 (F8) is built to page exactly that rise. Do: track the published LEVEL, not a bool; publish again only when the final level is strictly higher, with a new event_id and the same correlation_id. Needs a one-line ruling against IF-06 'at most one per turn'. Notification turns it into ESCALATE; equal or lower levels stay duplicates.

**Proposed ruling:** From WS-10.5 until both WS-11.3 and WS-11.5 are done, the tree is not deployed, merged or used for E2E, and the lane runs 11.2, 11.4, 11.3, 11.5 with nothing between - invoke() stops publishing here, while api.py:131, :376 and :443 still call invoke() and main.py builds the graph without an event plane, so in that window a crisis chat shows resources but pages no clinician - cost if wrong: a build taken from the window silently pages nobody.

## WS-10.6 (needs-ruling)

**Stale in the brief**

- Step 2 says the constructor rejects clock=. WS-10.5's interface already produces clock=None. RED should come from the missing footer, watch and crisis_watch_until only.
- Step 3 says the new crisis_watch value goes into the graph input. WS-10.1's build_turn_input omits crisis_watch, and its test asserts it is absent for create_initial_state input, so the write is silently dropped. Pass the key through only when run_turn set it (None must be writable to clear), or write it with graph.aupdate_state.
- Step 3 says the footer in safety_postcheck_node makes the checkpointed reply equal the shown reply. It does not: aggregator.py:281-307 appends the assistant message before style_applicator and postcheck, so messages keep the text without the footer.

**Must know**

- Depends on WS-10.5, which is todo (as are 10.1 to 10.4). Today graph_builder.py has no run_turn, crisis_screen.py or response/safety_copy.py.
- WS-10.1's invoke takes self._thread_lock, and asyncio.Lock is not reentrant. Reading the watch in run_turn under the lock and then calling self.invoke deadlocks; split out an already-locked invoke. Lock wait must count inside the run_turn deadline.
- The watch must be saved even when the graph is skipped, times out or raises. Otherwise a crisis turn with a hung graph starts no watch.
- graph_error and turn_timeout replies never reach postcheck. During a watch run_turn itself must append the footer.
- The new or restarted watch must use the final level, including a HIGH raised inside the graph (LLM intent or provider), not only the pre-fused screen.
- Skip the footer only on real crisis-handler replies (processing_phase CRISIS_HANDLING). The current bypass at graph_builder.py safety_postcheck_node also trips on safety_resources_shown, which safety_agent sets on non-handler turns.
- Treat every remote status other than ok as a failed check (timeout, error, unauthorized, not_run).
- The watch is keyed on thread_id. A REST client that sends no thread_id gets a new thread per message (WS-11.4), so no watch. crisis_for_refused_message writes no watch.

**Extra files (declared by this addendum)**

- services/orchestrator_service/src/langgraph/state_schema.py: build_turn_input must carry a crisis_watch write (and watch_active).
- services/orchestrator_service/src/langgraph/aggregator.py (and tests/test_graph_builder.py:123-124) if the assistant message is moved so history equals the shown reply; see the WS-10.8 ruling.

**Existing tests it changes**

- None expected from the footer itself; existing tests use invoke, not run_turn. If the message append moves: services/orchestrator_service/tests/test_graph_builder.py:123-124.

**Interfaces**

- CRISIS_WATCH_TURNS = 3; CRISIS_WATCH_MINUTES = 30
- crisis_watch = {"started_at": iso, "until": iso, "turns_remaining": int, "level": str}
- safety_footer(resources) -> str
- TurnResult.crisis_watch_until: datetime | None
- Consumes run_turn(*, user_id, thread_id, session_id, message, turn_id, channel, locale=None) -> TurnResult and OrchestratorGraphBuilder(..., clock=None)

**Proposed ruling:** WS-10.6 owns state_schema.py for the crisis_watch pass-through, saves the watch outside the graph run (aupdate_state) so failed or timed-out turns keep it, appends the footer on fallback replies too, and treats an unreadable watch as active rather than absent (the brief says absent) - a lost watch hides resources right after a crisis - cost if wrong: an extra footer on some turns.

## WS-10.7 (needs-ruling)

**Stale in the brief**

- Brief lists crisis safety_flags without crisis_detected or requires_escalation. Set both True, because postcheck and TurnResult consumers read them.
- refine_with_llm currently returns a 2-tuple and swallows every exception (supervisor.py:221-277). It now needs the category and a degraded signal, so change make_decision and SupervisorDecision to carry both to process().

**Must know**

- Safety: an LLM-only crisis is lost if the graph fails or times out after the supervisor (safety_agent makes a second /check with its own retries before crisis_handler). run_turn step 4 reads flags only from a successful result, so nothing is paged. Recover the flags with aget_state on exception or timeout, or publish from the supervisor path.
- The LLM timeout (20 s Bedrock, 30 s Portkey; llm_client.py:91,140) is at or above turn_timeout_seconds=20 and the call now runs on every turn. Bound it with asyncio.wait_for (a few seconds) and fall back with llm_unavailable.
- A fenced or prefixed JSON reply hits JSONDecodeError and silently loses a crisis call. Extract the JSON object, mark a parse failure degraded, and honour crisis_disclosure even when confidence is missing or not numeric.
- supervisor.py and graph_builder.py must call the screen as cs.screen_local (module attribute). test_mvp_023 patches cs.screen_local, and its message is rated HIGH by the real lexicon (rule SI-THINKING-OF-DEATH), so a by-name import keeps the keyword or precheck crisis path and fails the test.
- select_agents must return before the personality auto-append (supervisor.py, end of select_agents) for CRISIS_DISCLOSURE.
- LLM_FALLBACK.labels(service="orchestrator-service", reason=exc.reason).
- Content rule: cite crisis content by rule id and phrase index only. Depends on WS-10.5 (todo).

**Extra files (declared by this addendum)**

- services/orchestrator_service/src/langgraph/graph_builder.py (and test) if the flag recovery on graph failure lands here.

**Existing tests it changes**

- services/orchestrator_service/tests/test_supervisor.py:171-178 (tighten to agents == [AgentType.SAFETY], already declared)
- services/orchestrator_service/tests/test_supervisor.py: recheck any route test that expects PERSONALITY on a crisis intent (only line 171 found)

**Interfaces**

- LLM JSON {"intent": str, "confidence": float, "category": str | null}
- LLMUnavailableError(reason, service) from services.shared.infrastructure.llm_client; .reason
- solace_infrastructure.runtime.metrics.LLM_FALLBACK(service, reason)
- supervisor safety_flags {risk_level:'HIGH', crisis_detected:True, requires_escalation:True, detection_layer:3, signal_source:'llm_intent', categories:[..], confidence:float}; degraded ['llm_unavailable']

**Proposed ruling:** run_turn recovers the turn's safety_flags from the checkpoint on graph exception or timeout and applies the publish and crisis-object step, and the classifier call gets its own short timeout - otherwise a lexicon-missed crisis that the LLM caught is dropped without a page - cost if wrong: a small run_turn addition outside 10.7's declared files.

## WS-10.8 (needs-ruling)

**Stale in the brief**

- The brief modifies only postcheck, but aggregator.py:281-307 has already appended the unfiltered reply to messages. A replaced harmful reply stays in checkpointed history, is served by the history endpoint and is sent to therapy, diagnosis and assessment as conversation_history.
- Existing tests are confirmed at services/orchestrator_service/tests/test_graph_builder.py:218-223, tests/integration/test_e2e_graph.py:102-108 and tests/integration/test_therapy_flow.py:131-138.

**Must know**

- Narrow the bypass to processing_phase CRISIS_HANDLING or crisis_detected (the brief's test needs crisis_detected). Drop safety_resources_shown, or a harmful non-handler reply goes out unscreened.
- The replacement already lists resources, so do not add the WS-10.6 watch footer on top of it.
- Use state.get("locale") with DEFAULT_LOCALE; the locale key arrives with WS-10.5 (todo). Depends on WS-10.6.
- solace_clinical.normalize.normalize_text exists (normalize.py:104). Check the cue 'first,' against what normalization does to punctuation.
- Content rule: cite rule ids only in reports.

**Extra files (declared by this addendum)**

- services/orchestrator_service/src/langgraph/aggregator.py: move the assistant-message append (or otherwise replace it) so history holds the screened reply.
- services/orchestrator_service/tests/test_graph_builder.py:123-124 asserts the aggregator appends the message.

**Existing tests it changes**

- services/orchestrator_service/tests/test_graph_builder.py:218-223
- tests/integration/test_e2e_graph.py:102-108
- tests/integration/test_therapy_flow.py:131-138
- services/orchestrator_service/tests/test_graph_builder.py:123-124 (if the append moves)

**Interfaces**

- screen_reply(text: str) -> ReplyScreen
- @dataclass(frozen=True) ReplyScreen(harmful: bool, rule_ids: tuple[str, ...])
- harmful_reply_replacement(resources) -> str; HARMFUL_REPLY_REPLACEMENT
- postcheck metadata {"phase":"postcheck","filtered":bool,"rule_ids":[...]}

**Proposed ruling:** safety_postcheck_node becomes the only writer of the non-crisis assistant message (removed from aggregator), so history equals the screened, footed reply - replaced method instructions must not remain in history or provider context - cost if wrong: two existing tests and aggregator.py change outside the declared list.

## WS-11.2 (needs-ruling)

**Stale in the brief**

- service_auth_headers raises RuntimeError unless initialize_service_auth() has run with a service_name (service_auth.py:686-706). No service calls it, and the WS-04.6 brief builds ServiceTokenManager directly, which does not set that singleton. Tests would be green (header function faked) while every live call falls back.
- Field(validation_alias=...) with populate_by_name=True still reads ORCHESTRATOR_*_AGENT_SERVICE_URL (pydantic-settings 2.14.2, verified by probe), so test_mvp_020_legacy_agent_url_names_are_retired fails as briefed. validation_alias=AliasChoices("SERVICE_THERAPY_SERVICE_URL","service_url") without populate_by_name passes, but also reads a bare SERVICE_URL env.

**Must know**

- Depends on events.session_uuid (WS-10.3, todo) and WS-10.4 (todo).
- Mint headers per request. PersonalityServiceClient is built once with an auth_headers argument (personality_agent.py:172); caching an obo header there sends one user's token for another.
- MemoryServiceClient uses post(), which has no headers parameter; go through _request(headers=...). It retries with 1/2/4 s backoff, so the memory RED and GREEN are slow.
- TherapyServiceClient.get_techniques has no user: use a plain service token.
- A token-mint failure (for example a non-UUID user id) must end in the agent's fallback, not a graph error.
- Memory still returns 403 to obo callers after this task (UUID vs str compare in memory api.py, MVP-059/WS-17.4). Do not read that as this task failing.

**Extra files (declared by this addendum)**

- services/orchestrator_service/tests/test_agent_url_paths.py: fake post/get take no headers= and service auth is not initialized there.
- src/solace_infrastructure/runtime/bootstrap.py (owned by WS-04.6): initialize_service_auth.
- session_id handling needs no change to events.py (consumed only).

**Existing tests it changes**

- services/orchestrator_service/tests/test_agent_url_paths.py (RuntimeError or TypeError on headers= instead of _StopAfterRecord)
- services/orchestrator_service/tests/test_memory_node.py success cases unless service_auth_headers is patched (already declared)

**Interfaces**

- service_auth_headers(target_service, *, on_behalf_of: str | None = None) -> dict[str,str]
- assert_peer_endpoints(environment: str) -> None
- MemoryServiceClient.assemble_context(..., headers: dict[str,str] | None = None)
- events.session_uuid (WS-10.3)

**Integrator corrections (these win over the notes above)**

- SEAM (diagnosis, then outbox, Kafka and pager): making the diagnosis call authenticate turns on a live crisis producer that is not ready. The diagnosis service puts message[:200] into trigger_text (domain/service.py _step1_analyze) and to_kafka_event copies it into trigger_indicators (services/diagnosis_service/src/events.py, SafetyFlagRaisedEvent branch). Raw user text then lands in event_outbox, Kafka and the DLQ, and until WS-13.7's shim or WS-13.8 also in the legacy email. It is always HIGH and uses a bare-word self_harm pattern (symptom_extractor.py:382), so a benign message routed to diagnosis can page. The owner, WS-16.5, is W2. Do: pull the mapping half forward into W1: flag_type as the only indicator when it is in CATEGORIES, escalation_action page_on_call, no trigger_text, checked against the existing diagnosis__notification contract.

**Proposed ruling:** WS-04.6 builds runtime.service_tokens with initialize_service_auth(service_settings=ServiceAuthSettings(service_name=spec.service_name)) - that sets the singleton that service_auth_headers (and WS-10.4) uses - cost if wrong: every obo hop, including safety /check, raises at runtime and silently degrades.

## WS-11.3 (blocked)

**Stale in the brief**

- 'W1 bootstrap wiring' does not exist yet: WS-04.6 is todo (bootstrap.py:129 event_plane=None, :386 comment only), and install_rate_limiting is not at HEAD (WS-07.7 in progress). Deleting the local limiter first leaves no limiter.
- install_rate_limiting raises RuntimeError, not StartupDependencyError(component='rate_limiting'), and does not set app.state.rate_limit_redis. test_mvp_016 asserts both.

**Must know**

- Blocked on WS-04.6, WS-07.7, WS-11.2 and WS-10.5.
- Call configure_supervisor_llm and configure_chat_agent_llm before from_runtime: the builder captures the supervisor client at build time, and getting this wrong silently disables LLM crisis classification.
- The source-text test needs exactly 'await OrchestratorGraphBuilder.from_runtime(runtime)', so no settings argument; ORCHESTRATOR_ENABLE_CHECKPOINTING would stop applying. Say so, or keep that flag working inside from_runtime.
- The limiter must end up inside CORS and RequestContextMiddleware (test_mvp_016). That holds only if WS-04.6 installs it inside create_service_app; _insert_inside_cors applied afterwards puts it outside the request context.
- The new limiter reads TRUSTED_PROXY_HOPS only, not ORCHESTRATOR_TRUSTED_PROXY_HOPS.
- C-6 RED: add a case where get_compiled_graph raises and the graph check is not ok; the brief's test has none. The event-plane check stays the bootstrap's.

**Extra files (declared by this addendum)**

- services/orchestrator_service/tests/test_mvp_016_runtime_adoption.py: limiter tests, and _FakeRuntime needs register_readiness_check, register_background_task, event_plane, spec and redis for from_runtime.

**Existing tests it changes**

- test_mvp_016_runtime_adoption.py: strict_app_without_redis_url_fails_closed, limiter_redis_client_has_socket_timeouts, lifespan_composes_from_the_runtime, limiter_backend_outage_fails_open (logger event renamed by WS-07.7), possibly production_app_builds_a_redis_backed_limiter
- test_rate_limit_wiring.py and test_trusted_proxy_hops.py (brief deletes them; ledger the count)

**Interfaces**

- register_orchestrator_readiness(runtime, *, graph_builder, llm_client, http: httpx.AsyncClient, endpoints: ServiceEndpoints) -> None
- ServiceRuntime.register_readiness_check(name, check, *, critical=True)
- UnifiedLLMClient.readiness() -> tuple[bool,str]
- await OrchestratorGraphBuilder.from_runtime(runtime)
- assert_peer_endpoints(SPEC.environment)

## WS-11.4 (needs-ruling)

**Stale in the brief**

- The brief lists test_api.py model tests, but test_mvp_016_runtime_adoption.py also breaks: its _Graph has only invoke, and it posts a body with user_id user-1.
- ChatMessageRequest.max_length is 10000 today (api.py:40). The new 4000 limit makes longer messages a 422 with no screen and no page.

**Must know**

- Safety: the run_turn-raises fallback in the brief shows resources but never pages. Call graph_builder.crisis_for_refused_message(same turn_id) inside try, and fall back to screen_local if that raises (the brief's FakeBuilder lacks the method).
- Client thread_id is not ownership-checked until WS-11.7 (W2). With checkpointed history and crisis_watch, another user's thread_id mixes state and PHI. Reject or replace a thread whose checkpoint user_id differs.
- /batch must use the same crisis-safe fallback per item; today it echoes str(exception) into metadata (api.py end of process_batch_messages). Drop that and the body user_id ownership check.
- /sessions ignores body user_id, so make the field optional; test_api TestSessionCreateRequest still reads it.
- Depends on WS-10.5 (todo). locale is not passed until WS-11.21.
- get_graph_builder still answers 503 with no resources when the builder is missing.

**Extra files (declared by this addendum)**

- services/orchestrator_service/tests/test_mvp_016_runtime_adoption.py: _Graph needs run_turn returning a TurnResult.

**Existing tests it changes**

- services/orchestrator_service/tests/test_api.py request and response model tests (user_id required, session_id required, old response fields)
- services/orchestrator_service/tests/test_mvp_016_runtime_adoption.py::test_mvp_016_limiter_backend_outage_fails_open_on_the_chat_route (response == 'synthetic reply')

**Interfaces**

- run_turn(*, user_id, thread_id, session_id, message, turn_id: UUID, channel='rest') -> TurnResult
- CrisisInfo.to_dict()
- crisis_for_refused_message(*, user_id, session_id, message, turn_id, channel, locale=None) -> CrisisInfo | None
- IF-12 body {response, thread_id, session_id, turn_id, crisis, degraded, agents, request_id}

**Integrator corrections (these win over the notes above)**

- SEAM (turn id, then the X-Turn-ID header): a plain uuid4() turn id is not always kept. The runtime middleware replaces an inbound id that looks like PHI (runtime/http.py _accept_or_mint), and I measured 1.5 % of random UUIDs matching (923 of 60,000). For those turns diagnosis, therapy and memory log and correlate under a different id. /check is safe because WS-10.4 also sends turn_id in the body, so WS-12.10 must keep body first, header second. Do: mint with the same loop as _mint_id (expose it) in WS-11.4 and WS-11.5. The RecursionError warning beside _PHI_PATTERNS in http.py is out of date; WS-09.F1 fixed it.

**Proposed ruling:** The edge fallback pages through crisis_for_refused_message, over-length messages are screened the same way before the 422, and a foreign thread_id is refused already in W1 - each closes a missed page or cross-user leak - cost if wrong: a few handler lines beyond the brief, redone by WS-11.7.

## WS-11.5 (needs-ruling)

**Stale in the brief**

- IF-12 client frames include thread_id and auth. Ownership (WS-11.7) and re-auth (WS-11.16) do not exist in W1.

**Must know**

- Keep the thread id from _ws_thread_id(user, session) and ignore a frame thread_id in W1; honouring it opens a cross-user thread on WS.
- Echo subprotocol='solace.v1' only when the client offered it. With ?token= alone, accept() with no subprotocol, or browsers drop the socket. Never log the subprotocol list.
- Closing with 4401 before accept shows as HTTP 403 to real clients; TestClient shows 4401. Keep it for the test and tell WS-11.15.
- Valid JSON that is not an object, or non-string content, must give INVALID_FRAME; today data.get raises and kills the socket. An auth frame is UNSUPPORTED_FRAME for now.
- The INTERNAL error path must page as well as alert (crisis_for_refused_message), as in WS-11.4. Screen any over-length content before refusing it.
- Frames are handled in order, so a crisis message sent while a turn is running waits up to 20 s before run_turn starts. Known limit; do not claim the 3 s bound for back-to-back frames.
- Replay buffer append adds seq to frames; append safety.alert before chat.response. Depends on WS-11.4 and WS-10.5.

**Existing tests it changes**

- services/orchestrator_service/tests/test_ws_replay_endpoint.py: gb.invoke, the 'processing' frame and type 'response' (already declared)

**Interfaces**

- parse_client_frame(raw: str) -> ClientFrame
- safety_alert_frame(crisis); chat_response_frame(result, *, thread_id, client_message_id); error_frame(code, message)
- run_turn(..., channel='ws')
- solace_security.middleware._get_jwt_manager().validate_access_token_async(token) (keep the function-local import; tests patch it)

**Proposed ruling:** In W1 the WS handler ignores client thread_id and pages on its INTERNAL error path - no ownership registry exists yet and an alert without a page leaves no clinician informed - cost if wrong: thread selection waits for WS-11.7.

## WS-12.4 (ready-with-addenda)

**Stale in the brief**

- Brief says run D:\...\python.exe and checkpoint.ps1. Use .venv/bin/python and `python3 docs/mvp/exec-state/tools/mvp_exec.py checkpoint "WS-12.4:head"`. briefs/cloud-addendum.md says /home/user/repo; the real root is /home/user/Solace-AI.
- progress.md:360 and :365 put WS-12.4 first in the schema lane. R-16 (W1-next-steps-plan.md:179) puts WS-14.4 (slot 012) first. snapshots.log has WS-14.4:head (a7b99616) at 23:06, but its slot 012 and test_chain_real_pg.py edits are uncommitted. Start from that tree and do not revert them.
- Overrides line 33 addendum (RiskSignal aliases) does not apply; this task builds no RiskSignal.
- HEAD:migrations/versions/014_safety.py is the empty scaffold, as the brief says. Drop the docstring's 'Empty until filled' and the stale noqa comments (WS-14.4 did the same in 012). Keep the RLS rule sentences: tests/migrations/test_mvp_041_slot_chain.py::test_slot_docstring_states_the_rls_rule asserts them.

**Must know**

- Put `if not _is_postgres(): return` first in both upgrade() and downgrade(). TEXT[] and the partial index are Postgres-only, and 003 also no-ops off Postgres.
- RED is real, in two forms: test 1 fails on the column-set assert, test 2 with UndefinedColumnError on the first insert.
- The chain round trip cannot show a column left behind by downgrade(), because 003 drops the whole escalations table on the way to base. Prove downgrade separately: upgrade 014, downgrade 013_identity_mfa, check columns and indexes are gone, upgrade again. WS-14.4 did this ad hoc.
- Keep correlation_id nullable and keep `correlation_id IS NOT NULL` in the partial index. Today's writer (escalation.py:617-659) names neither correlation_id nor source, so all its rows get source='auto' and correlation_id NULL. Any tighter rule makes a crisis save fail, and EscalationManager.escalate swallows that error (`escalation_persist_failed`), so the record would be lost silently.
- Until WS-12.9, manual POST /escalate rows are also stored as source='auto' (column default). Do not trust `source` for older rows; put this in the report.
- Do not add RLS to escalations (IF-03). It is written and read through a raw pool.acquire() that never sets the RLS user. The test may therefore use pg_migrated.app_pool.acquire().
- Test tables are shared for the pytest session (pg_migrated is session-scoped). Assert on your own ids, never on table counts.
- Hand-off to WS-12.9 (patient safety): insert_decision uses ON CONFLICT DO NOTHING and publishes only when a row was created (WS-12 plan, WS-12.9 Produces and Step 3). A second /check for the same turn at a HIGHER level would raise nothing and page nobody, although IF-09 says a strictly higher level always escalates, even for a seen correlation_id. WS-12.9 must raise the row and publish on a rise.
- Hand-off to WS-12.10 / WS-10: the unique key is the turn id alone, not (user_id, turn id). The runtime accepts an inbound X-Turn-ID (src/solace_infrastructure/runtime/http.py:5, 200). A replayed or client-chosen id would suppress a later crisis decision and return another row. The turn id must be minted by the orchestrator, not taken from the public request.
- WS-12.F1 edits this same file later. Keep upgrade()/downgrade() in clear blocks so its policies go after yours in upgrade and before yours in downgrade.

**Extra files (declared by this addendum)**

- None needed. The new directory tests/realinfra/safety-detection-lexicon/ does not exist yet; create it with the test only (tests/realinfra/conftest.py supplies fixtures, markers and the event loop). Do not add a conftest there.
- Do not edit tests/migrations/test_chain_real_pg.py: escalations is already in RLS_DEFERRED.

**Existing tests it changes**

- None expected. services/safety_service/tests/test_postgres_escalation_repo.py uses fakes, and _row_to_record reads named columns, so extra columns are ignored.
- Regression: tests/migrations, then services/safety_service/tests, one process each. A safety `Just a normal message` failure is the known B-1 case (WS-12.6), not yours.

**Interfaces**

- escalations columns: correlation_id uuid NULL; source varchar(16) NOT NULL DEFAULT 'auto' CHECK ck_escalations_source (source IN ('auto','manual')); categories text[] NOT NULL DEFAULT '{}'; detection_layer smallint NULL; encryption_key_id varchar(64) NULL; pseudonymized_at timestamptz NULL
- INDEX ix_escalations_correlation_id (correlation_id)
- UNIQUE INDEX ux_escalations_auto_correlation ON escalations (correlation_id) WHERE source = 'auto' AND correlation_id IS NOT NULL. Exact predicate and column list matter: WS-12.9 infers it with ON CONFLICT (correlation_id) WHERE source = 'auto' AND correlation_id IS NOT NULL

**Integrator corrections (these win over the notes above)**

- The scout says the chain round trip cannot show a leftover from downgrade(), so each task must prove it by hand. WS-14.4's working tree already has the check: test_mvp_105_downgrade_to_011_removes_everything_later_slots_added in tests/migrations/test_chain_real_pg.py. It compares columns, NOT NULLs, constraints, indexes, RLS flags and policies between slot 011 and head, so it covers slots 014 and 015. Run it instead of ad hoc proofs.

Still needed by hand: WS-13.3's downgrade with one body-less notifications row present.

## WS-12.5 (needs-ruling)

**Stale in the brief**

- Brief: 'generate' raises LLMUnavailableError only. As built (llm_client.py:561-657) it also logs the failure itself. Keep the assessor's own log line, with reason=<class name> only.
- The brief lists only test_llm_assessor.py as breaking. With the no-client result simulated on a HEAD export, 3 cases there fail: test_fallback_assessment_crisis, test_caching_enabled and test_crisis_assessments_are_not_cached. Two undeclared files also fail (see breaks_tests).
- The brief removes LangChain from the module. langchain-core and langchain-anthropic stay in services/safety_service/requirements.txt and the locks: WS-01 owns those and WS-01.F5 is editing the locks now. Do not touch them; hand off.
- LLM_ASSESSOR_TIMEOUT_SECONDS is already in deploy/env/env-contract.yaml:356 (working tree) and docker-compose.yml:417. Do no env work.

**Must know**

- RED verified on a HEAD export in the cloud venv: 8 of 8 brief tests fail. langchain_anthropic is installed here, so the brace test does reach ChatPromptTemplate.
- SAFETY REGRESSION WINDOW: crisis_detector.py:799-804 (as the 12.6 brief cites it) computes (total + llm_score)/2 whenever total > 0.5, and CrisisDetector auto-builds LLMAssessor() with no client. Once 12.5 returns NONE/0, every such score is halved. Measured: the SH-INTENT phrase goes from HIGH 0.84 to LOW 0.46. Guard this in 12.5; do not wait for 12.6.
- _parse_llm_response builds RiskDimension(rf['dimension']) and rf['rationale'] eagerly. One unknown dimension or missing optional key throws away a CRITICAL reply. Parse risk_level and risk_score first, skip malformed factors, and return the parsed level with reliable=False. Fusion lets an unreliable signal raise (Ruling 2026-12-01T04:10:09). Return NONE only when no level can be read.
- Use CrisisLevel.from_string for the reply's level (addendum 3). It maps severe/imminent to CRITICAL and raises on unknown values.
- The reply's evidence and clinical_summary quote the user. Keep them out of logs. Today clinical_summary is copied into RiskFactor.evidence, which /check returns.
- service_name must be 'safety-service' (today 'safety_llm_assessor').
- A Bedrock call that times out keeps its worker thread (pool of 10, llm_client.py). Later calls queue and are cancelled. That is acceptable because the lexicon decides; do not add retries.

**Extra files (declared by this addendum)**

- services/safety_service/src/domain/crisis_detector.py: one guard in the LLM block so an unreliable result is skipped, never averaged (needed until WS-12.6 rewrites detect)
- services/safety_service/tests/test_batch_3_3_integration.py: test_llm_assessment_integration (line 134) asserts risk_score > 0 from the deleted keyword stub

**Existing tests it changes**

- services/safety_service/tests/test_batch_3_3_integration.py::TestBatch33Integration::test_llm_assessment_integration
- services/safety_service/tests/test_service.py::TestSafetyService::test_detect_crisis (HIGH becomes lower through the averaging; the crisis_detector guard should keep it green, do not edit the test)
- services/safety_service/tests/test_llm_assessor.py: test_fallback_assessment_crisis, test_caching_enabled, test_crisis_assessments_are_not_cached

**Interfaces**

- consumes services.shared.infrastructure.llm_client.UnifiedLLMClient.generate(system_prompt, user_message, conversation_history=None, context=None, service_name='unknown', metadata=None, max_tokens=None, temperature=None, task_type=None) -> str; is_available is a property
- provides LLMAssessor(config=None, unified_llm_client=None); async assess(text, user_id=None, context=None) -> RiskAssessment; RiskAssessment.reliable: bool = True

**Proposed ruling:** (1) WS-12.5 also edits crisis_detector.py so an unreliable LLM result is skipped, not averaged - otherwise 12.5 alone halves scores and demotes HIGH to LOW - cost if wrong: a few lines that 12.6 deletes. (2) The static prompt asks for a short JSON reply (risk_level, risk_score, confidence, dimension codes) with a small max_tokens; the parser still accepts the long form - today's prompt asks for quoted evidence, a summary and actions with max_tokens 2000, which is unlikely to finish inside the 1.5 s bound (estimate, not measured), so the LLM layer would time out on most messages - cost if wrong: clinicians lose LLM prose that no consumer needs in W1.

## WS-12.6 (needs-ruling)

**Stale in the brief**

- B-1: the brief and R-24 suspect local ML extras. In the cloud venv the reverse is true: VADER, torch, transformers and spaCy are absent, and the neutral text gives ELEVATED 0.50 from SENTIMENT_SCORE:0.50 alone. Machines with VADER hide the bug. Close B-1 with that evidence; it goes green in this task, not in 12.18.
- Brief: 'initialize() (non-raising)'. As built it raises LLMConfigurationError in strict when LLM_PROVIDER is not bedrock, when BEDROCK_ENDPOINT_URL is set, or when egress is approved without a model id (llm_client.py:320-400). Copy therapy main.py:125-127: LLMClientSettings(service_environment=settings.environment), await initialize(), register_shutdown.
- Brief: 'await llm_client.shutdown() at shutdown'. The lifespan ends with a bare yield, so use runtime.register_shutdown('llm_client', llm_client.shutdown).
- Brief: 19 of its tests are claimed red. 3 of the 5 mvp_182 cases are already green in the cloud venv (19 failed, 3 passed). They are guards; say so in the report.
- build_crisis_detector today takes (config=None, *, llm_assessor=None) (factory.py). main.py calls it with safety_config positionally; change both.
- The WS-12.3 rulings downgraded 11 legacy terms, so two of the four lone-critical-keyword cases in test_rev25_reconcile.py (indices 1 and 2) now screen HIGH, not CRITICAL. Re-pin those two to HIGH citing Ruling 2026-12-01T05:56:20; do not raise the lexicon to satisfy them.

**Must know**

- Depends on WS-12.3, which is still in fix round 3 with the lexicon and screen.py uncommitted. Start only from its final tree. All the brief's lexicon phrases reach their expected levels on today's working tree (probed).
- Load the lexicon at startup: call load_lexicon() in build_crisis_detector. The first load took 0.7 s here and would block the event loop on the first /check, and a broken file must stop the boot instead of raising LexiconError on a crisis message. After that, screen_text took 1.6 ms for 10,000 characters.
- The lexicon must always run. CRISIS_ENABLE_LAYER_1=false can switch detection off today; drop that flag's effect.
- user_risk_history also comes straight from the /detect-crisis request body (api.py:91). A malformed, naive or future last_crisis_time must not raise: a naive/aware subtraction is a TypeError and a 500 on a crisis check. Treat an unparseable time with a HIGH or CRITICAL last level as inside the watch window.
- check_safety appends the current message to the history before detect() (service.py). Two ELEVATED turns in a row whose words match Layer 4's substring list therefore become HIGH and page. That is the brief's rule; record it for X-15.
- assess() never raises, but keep a max-only fallback around the call anyway. LLM risk factors must carry category codes as evidence, never clinical_summary or quoted text.
- config.py: SafetyConfig.load() and to_dict() both read crisis_detection; remove both uses.
- Keep DetectionResult.recommended_action mapped per level (from Layer1InputGate._get_recommended_action); test_rev25 asserts it.

**Extra files (declared by this addendum)**

- tests/clinical/test_lexicon_legacy_coverage.py: _keyword_set_terms (lines 32-42) parses class KeywordSet out of crisis_detector.py with ast; deleting KeywordSet breaks it
- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py: the strict_composition fixture (ENVIRONMENT=production) needs LLM_PROVIDER=bedrock, and its three exact closer-list asserts gain the LLM client closer

**Existing tests it changes**

- tests/clinical/test_lexicon_legacy_coverage.py::test_snapshot_lists_every_legacy_critical_and_high_term
- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py: test_ws_12_1_strict_bridge_failure_stops_the_boot, test_ws_12_1_strict_mock_producer_fails_the_boot, test_ws_12_1_strict_phi_encryption_failure_stops_the_boot (LLMConfigurationError or changed closer list; read from code, not run)
- services/safety_service/tests/test_rev25_reconcile.py::TestLoneCriticalKeywordFloorsToCritical (2 cases re-levelled)
- services/safety_service/tests/test_crisis_detector_fusion.py (deleted by the brief)
- services/safety_service/tests/test_config.py: TestCrisisDetectionConfig and lines 208, 219
- turns green: services/safety_service/tests/test_events.py::TestSafetyEventPublishing::test_no_events_emitted_without_publisher

**Interfaces**

- consumes solace_clinical.screen_text(text) -> ScreenResult(level, categories, rule_ids, negated_rule_ids, lexicon_version); RiskSignal(source, level, confidence, reliable); fuse_risk(signals); solace_clinical.phrases.check_detector_async; solace_clinical.lexicon.load_lexicon()
- consumes async UnifiedLLMClient.readiness() -> tuple[bool, str]
- provides build_crisis_detector(*, llm_assessor=None, settings=None); main._wire_llm(runtime, llm_client) -> LLMAssessor | None; DetectionResult.categories, rule_ids, lexicon_version, unreliable_sources

**Proposed ruling:** WS-12.6 (not WS-12.13) edits tests/clinical/test_lexicon_legacy_coverage.py: the KeywordSet half of the check reads the frozen entries in legacy_terms_v0.yaml whose sources name KeywordSet, while the keywords.json and patterns.json halves stay live until WS-12.13 - KeywordSet is deleted here, while the 2026-12-01T05:56:20 ruling assumed WS-12.13 deletes all the legacy sources - cost if wrong: the KeywordSet half no longer proves completeness, but git history at the pre-12.6 commit still does.

## WS-12.7 (ready-with-addenda)

**Stale in the brief**

- Brief negation list is no, not, never, without, lack of, nobody. It misses contractions, so an 'I don't have ... support' clause still reports social_support. Use NEGATION_CUES from solace_clinical.screen (screen.py:47) plus 'lack of' and 'nobody'.
- 'Split clauses as screen_text does': import the exported split_clauses from solace_clinical.screen; do not write a second splitter.
- Line refs are right at HEAD (service.py:171-179 and 400-418) but WS-12.6 and possibly WS-12.8 land first; find the block by the 'H-06' comment.

**Must know**

- RED verified: both brief tests fail today, on the substring and score causes the brief gives.
- Bare \b keywords are not enough. The brief's own test needs 'therapist' and 'supports' to count, so list inflections (therapy, therapist; support, supports, supportive; friend, friends) but never 'hopeless'.
- Skip a clause when screen_text(clause).categories is non-empty, not only for suicidal_ideation. Otherwise an overdose or stockpiling clause (OD-METHOD, MA-STOCKPILE) that mentions medication is shown to a clinician as treatment_adherence.
- docs/CLINICAL-VALIDATION.md is in WS-12.3's scope. Edit it only after that task closes. Section 11 already says 3.3 is replaced once WS-12.7 lands (line 505), and the table row at line 268 also needs the new rule.
- test_service.py line 537 expects at least 3 protective factors next to a CRITICAL disclosure. Keep that assertion.

**Existing tests it changes**

- services/safety_service/tests/test_service.py::TestProtectiveFactorRiskAdjustment::test_protective_factors_reduce_moderate_risk (stays green on <= but must become equality plus a new name)

**Interfaces**

- consumes solace_clinical.normalize_text, solace_clinical.screen_text, solace_clinical.screen.split_clauses(text) -> list[str], solace_clinical.screen.NEGATION_CUES
- provides SafetyService._identify_protective_factors(content: str, context: dict) -> list[dict]

## WS-12.8 (needs-ruling)

**Stale in the brief**

- B-2 (a swallowed escalation save returns 201) lives in escalation.py:856-880 (EscalationManager.escalate), service.py and api.py. None of these is in this task's files, and WS-12.9 rewrites all of that path.
- Addendum 2 (every write inside acting_as_user) does not apply. This task writes only event_outbox, which has no user_id and no RLS; escalations is non-RLS by design (tests/migrations/test_chain_real_pg.py:194).
- R-12-1 asks WS-06 to stop the safety bridge registering on the in-process publisher. The WS-06.9 brief still says start() 'subscribes to the EventBus as today'. Keep register_handler as a logged no-op so nothing publishes twice, whichever way 06.9 lands.
- Contract tests: only safety.crisis.detected is red today (1 failed, 3 passed). The other cases are guards, as the brief says.

**Must know**

- src/solace_events/service_plane.py does not exist yet; WS-06.8 creates it. Start after WS-06.8, WS-06.9 and WS-04.6. Without WS-04.6 the plane exists only when SAFETY_KAFKA_ENABLED is true, and otherwise every /check raises EventPlaneNotStartedError.
- Call get_service_event_plane() with no argument. The brief's monkeypatch is a zero-argument lambda, so passing a service name fails the tests.
- After this task publish() raises into check_safety, which has no handler until WS-12.9. An outbox failure then turns a crisis /check into a 500 with no resources. Run WS-12.9 as soon as 12.7 closes, and run no crisis E2E in between.
- trigger_indicators is filtered to CATEGORIES. If the list ends up empty, still publish: an uncategorised crisis must page.
- detection_layer comes from detection_layers[0] today, while SafetyCheckResult uses the maximum. Use the layer of the strongest signal from WS-12.6 for both events.
- AuditEventHandler tests that call handle() directly stay. Those that rely on register_handler move to the fake plane.

**Existing tests it changes**

- services/safety_service/tests/test_events.py: TestSafetyEventPublisher and TestSafetyEventPublishing (queue semantics, publish_sync, AuditEventHandler via register_handler)
- services/safety_service/tests/test_crisis_event_flow.py::test_crisis_detection_publishes_to_bus
- check services/safety_service/tests/test_mvp_088_strict_escalation_repository.py::test_ws_12_1_crisis_check_in_the_adopted_app_reaches_the_safety_outbox: the row must now arrive through the plane

**Interfaces**

- consumes solace_events.service_plane.get_service_event_plane(service_name=None) -> ServiceEventPlane; ServiceEventPlane.publish(event, *, conn=None) -> UUID; solace_events.errors.EventPublishError
- consumes solace_testing.contracts.load_event_contracts(dir), verify_event_producer(contract, produced) -> list[str]
- provides SafetyEventPublisher(plane=None); async publish(event, *, conn=None) -> UUID | None; SafetyCheckCompletedEvent.detection_layer: int

**Integrator corrections (these win over the notes above)**

- SEAM (assessment payload, then monitoring mail): category codes never reach notification. SafetyCheckCompletedEvent has no category field, and to_kafka_event builds SafetyAssessmentEvent without risk_factors (services/safety_service/src/events.py, SafetyCheckCompletedEvent branch). WS-13.6 from_assessment_event and WS-13.13's monitor path read risk_factors[].evidence. Every RISK_ALERT digest will say no categories. The contract test cannot see it, because an empty list satisfies 'risk_factors[*].evidence: categories'. Do: WS-12.8 adds categories to the event and maps each code to a RiskFactor with evidence=code; WS-12.9 passes detection_result.categories. Assert a non-empty list in test_mvp_357_event_contracts.py.
- to_kafka_event returns None on ImportError and for a missing user_id, and the new publish() then returns None with a debug log. In WS-12.9 that commits the escalation row with no crisis event, and the retry later sees created=False, so nobody is ever paged. Import solace_events.schemas at module top, and raise EventPublishError when a CrisisDetected or EscalationTriggered event maps to None. Keep None only for unmapped types.
- R-24 runs 12.8 before 12.7. After 12.8, an outbox failure raises into check_safety and turns a crisis /check into a 500 with no resources, until 12.9 lands. Run 12.7 first, so 12.8 and 12.9 are adjacent. The cost is one slot for WS-13.13. The notification lane has 10 slots against the orchestrator's 12, so this should not move the end date.

**Proposed ruling:** B-2 moves from WS-12.8 to WS-12.9; WS-12.8 keeps both halves of B-3 (no queue to drop, outbox failure reaches the caller) - the defect is in escalation.py, service.py and api.py, which 12.9 rewrites and 12.8 does not declare - cost if wrong: the false 201 stays on the branch for one or two more tasks; no MVP caller holds service:escalate.

## WS-12.9 (needs-ruling)

**Stale in the brief**

- Addendum 3 (acting_as_user on every write): escalations and event_outbox have no RLS, so no user context is needed. Do not make the background retry depend on one.
- Brief deletes CrisisResourceManager, but api.py:342-353 imports it and the test_api.py fixture (line 59) builds it. WS-12.10 owns both edits, one task too late.
- EscalationManager.get_crisis_resources returns the shared list with keys name, contact, kind. service.py:328 (filter_output) formats r['available'], so /filter-output would raise KeyError at HIGH and CRITICAL until WS-12.10.
- Brief: stop reading SAFETY_KAFKA_*. They stay in docker-compose.yml:420-424 and env-contract.yaml:613-614; WS-03 retires them (R-12-6). Hand off, do not edit those files.
- Brief's order says check_safety below HIGH publishes without conn, and test_mvp_181 needs conn on all three events at HIGH and above. Both are right; keep the two paths separate.
- runtime.event_plane is always None today (bootstrap.py:129). WS-04.6 must be done first.

**Must know**

- RED verified: 9 of 9 unit tests fail today.
- InMemoryEscalationRepository.transaction() must restore the record map when the block raises. With only an object() sentinel, a publish failure leaves the row stored, the retry sees created=False and publishes nothing, so the page is lost in dev and in any unit test of that path.
- The sentinel conn also reaches the plane's in-memory outbox. Check that InMemoryOutboxStore accepts and ignores conn as WS-06.5 lands it.
- B-3 shutdown drain: publishing is synchronous now, so what can be lost is the in-memory retry queue. SafetyService.shutdown() runs one last retry_pending_records() pass while the pool is still open and logs CRITICAL with correlation_id for each entry left. Call register_background_task before register_shutdown('safety_service', ...) and guard against the loop and the final pass running together.
- The retry loop must never return: a dead registered task turns /live red.
- WS121-CRI-1 (no mock producer in strict) must survive the deletion of _require_event_delivery_in_strict. Keep a strict test that a mock producer or a missing pool stops the boot, now through EventPlaneConfigError.
- SAFETY_SERVICE_AUTO_ESCALATE_HIGH/CRITICAL=false must not suppress the record or the page. The record-and-publish block runs for every HIGH and CRITICAL.
- Pass Python lists and dicts for JSONB (pool codec) in both save_escalation and insert_decision; json.dumps there double-encodes. categories is TEXT[].
- format_escalation_reason raises on a bad level. Build the reason inside the guarded block.
- Realinfra test: start the plane with strict=False, stop it with shutdown_service_event_plane in teardown, and run on the session event loop (see src/solace_testing/realinfra.py).

**Extra files (declared by this addendum)**

- services/safety_service/src/api.py: the _get_crisis_resources fallback import, and /escalate answering 503 when the record or its event cannot be stored (B-2)
- services/safety_service/tests/test_api.py: the fixture at lines 56-60 imports the deleted CrisisResourceManager
- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py: asserts EVENT_BRIDGE_CHECK, the 'mock Kafka producer is not allowed' message and SAFETY_KAFKA_USE_MOCK; its stand-in _Runtime has no event_plane or register_background_task
- services/safety_service/tests/test_crisis_event_flow.py and tests/integration/test_crisis_flow.py if they use removed manager behaviour (resource keys, context storage)

**Existing tests it changes**

- services/safety_service/tests/test_api.py (every test using the client fixture)
- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py: the adopted_dev_app and strict_composition tests
- services/safety_service/tests/test_escalation.py: TestClinicianAssigner, TestCrisisResourceManager, TestEscalationWorkflow, the acknowledge and resolve tests, and the dedup and MEDIUM email cases
- services/safety_service/tests/test_service.py lines 85, 340, 418, 487 (clinician_registry=)
- services/safety_service/tests/test_postgres_escalation_repo.py (JSON strings become objects)
- tests/integration/test_safety_service_e2e.py (clinician_registry=, publish without conn, supervisor email case)

**Interfaces**

- consumes solace_infrastructure.runtime.metrics.CRISIS_DETECTED labels (source, level); solace_events.service_plane.record_publish_failure(service_name) from WS-06.10
- consumes solace_clinical.format_escalation_reason(source, level, categories) -> str
- provides check_safety(..., *, turn_id: UUID | None = None); SafetyCheckResult.categories, turn_id; retry_pending_records() -> int; pending_record_retries() -> int
- conftest _mock_notification_http must yield an object whose .post is the AsyncMock (the brief's tests read .post.await_count)

**Integrator corrections (these win over the notes above)**

- SEAM (token, then /check, then DB): a hung Postgres blocks the crisis answer. The brief says 'resources never depend on the database', but only exceptions are handled. The record block is awaited before /check replies. PostgresOutboxStore calls pool.acquire() with no timeout (postgres_stores.py:180) and command_timeout is 60 s (solace_infrastructure/postgres.py:293). With a paused or exhausted database, /check answers after the orchestrator's 2 s. A HIGH that only safety found then becomes 'safety_service_timeout' plus the local level: no resources, no page. Do: bound the record-and-publish block (about 0.3 s, so LLM 1.5 s plus record stays under 2 s), hand a timeout to the record retry, and return the level. The unique auto index makes a late commit harmless. RED: transaction() that sleeps 30 s, and check_safety must answer CRITICAL within the bound. WS-05.8's Postgres 'pause' case will not catch this, because its phrases also match the local lexicon.
- SEAM (orchestrator retry, then safety Layer 4): one message can count as two. check_safety appends the content to _conversation_history before detect() (service.py:382-388, called at the top of check_safety). WS-10.4's SafetyAgent calls /check again for the same turn when the first call was not 'ok', and safety normally finishes the call the orchestrator gave up on. The history then holds the same text twice, analyze_trajectory passes its len < 2 guard with ratio 1.0 (crisis_detector.py:571-606), and an ELEVATED message containing one of its listed words becomes HIGH and pages. Do: remember the last turn_id per user and do not append twice for one turn. RED: the same turn_id twice at ELEVATED stays ELEVATED.
- Settles a scout question. WS-12.9's scout says to check that InMemoryOutboxStore accepts and ignores conn. It does not: save() raises EventPublishError for any conn (HEAD publisher.py:236). WS-06.8's proposed ruling accepts conn only on a DISABLED plane. An enabled plane with pool=None (dev or mock) still refuses the object() sentinel of InMemoryEscalationRepository.transaction(), so every HIGH/CRITICAL check fails to publish and retries forever, while the unit tests stay green on a fake publisher. Do it in WS-06.8, in the plane and not in the store: any non-strict plane without a pool drops conn with one WARNING. Then add one WS-12.9 test with a real pool-less plane instead of _Publisher.
- The scout asks to check that InMemoryOutboxStore 'accepts and ignores conn as WS-06.5 lands it'. It does not: it raises EventPublishError (publisher.py:236), and test_mvp_132_transactional_publish.py:158 pins that text. The Postgres store also refuses a conn with no open transaction (postgres_stores.py:174), so a bare object() sentinel fails there too.

A dev or in-memory crisis record works only if WS-06.8's plane has its own path for conn (its proposed ruling 2). WS-06.8 must build that in the plane or a separate store and leave test_mvp_132:158 unchanged. The ruling must cover the no-pool dev plane as well as the EVENTS_ENABLED=false plane, because safety's in-memory repository runs with no pool.

**Proposed ruling:** (1) Same-turn idempotency suppresses only an equal or lower level for the same user: if the stored auto decision for that correlation_id has a lower level, update the row and publish CrisisDetected once for the raise; if it belongs to another user, record under a fresh id and log CRITICAL - the unique index is on correlation_id alone, so a retried turn that rises from HIGH to CRITICAL (the LLM answered the second time), or a reused id, would otherwise page nobody, and WS-13.6 decide_episode already escalates a same-correlation signal with a higher level - cost if wrong: one extra page per raised turn. (2) B-2 is fixed here: manual /escalate stores the record and publishes EscalationTriggered in one transaction and answers 503 with no id on failure, while /check still answers 200 with its level - cost if wrong: a caller sees an error where it saw a false 201.

## WS-12.F1 (needs-ruling)

**Stale in the brief**

- Brief says every query of the safety repositories must work inside acting_as_user, and the plan's risk row (W1-next-steps-plan.md:220) asks for a real-PG test per write path. The code's SQL does not match the schema. PostgresSafetyAssessmentRepository.save inserts `assessment_id` (repository.py, class at :326) and PostgresSafetyPlanRepository.save inserts `plan_id`, `metadata` (class at :498). Migration 001 (:352-411) has `id`, `plan_metadata`, and NOT NULL encryption_key_id, risk_level, assessed_at, effective_from that the repositories never set. Both save() calls fail with UndefinedColumnError, RLS or not. A green real-PG write test through them is impossible without a rewrite.
- PostgresSafetyIncidentRepository and PostgresUserRiskProfileRepository target safety_incidents and user_risk_profiles, which no migration creates. They are outside this task.
- Nothing wires these repositories: main.py builds only the escalation repository, and get_repository_factory has no caller outside the package and its tests. safety_events, risk_factors and contraindication_checks have no reader or writer. 'Escalation workers set the data owner per row' does not apply: escalations stays non-RLS.
- Brief test path is tests/realinfra/safety/. tests/realinfra/conftest.py says one directory per workstream slug, and WS-12.4, WS-12.9 and WS-12.12 use tests/realinfra/safety-detection-lexicon/. Use tests/realinfra/safety-detection-lexicon/test_mvp_041_safety_rls.py and fix the mutex key in W1-schedule.json.
- Brief depends on WS-12.4 only. R-16 and R-19 add WS-13.3 and WS-06.9. progress.md:401 ('right after WS-12.4') is superseded.
- Comments in RLS_DEFERRED ('no plan task enables RLS yet') go away with the five entries.

**Must know**

- Biggest hazard: once RLS is on, a DELETE without the right user context returns 'DELETE 0', not an error. gdpr.erase_user_data (gdpr.py:71-97) then reports complete=True with crisis data still stored. Its docstring says it 'does not depend on the request GUC', which becomes false. Set the owner's context around the erase and correct the docstrings of the delete_user_data methods.
- Same for reads: no context gives an empty list, which reads as 'no earlier risk'. Nothing calls these reads today; state it in the class docstring.
- Do not have id-only methods (get_by_id, delete(plan_id), get_by_session) look up the owner and then act as them. That would cancel the policy. They run in the caller's context and find nothing for another user.
- The real-PG test must not use pg_migrated.app_pool.acquire(): the raw pool never sets app.current_user_id. Use `ConnectionPoolManager.acquire("default")` inside `with acting_as_user(uid)`; the context must be entered before acquire (connection_manager.py:540-545).
- Seeding: insert_minimal exists only in tests/migrations/conftest.py and seed_user only in the accounts-roster conftest. Write full INSERTs in the test, with real users rows first (all five tables have a users FK) and a safety_assessments row for risk_factors.assessment_id. Clean up in order: safety_events and contraindication_checks are ON DELETE RESTRICT on users.
- For each of the five tables test: B reads 0; B's UPDATE and DELETE affect 0; B's INSERT of a row owned by A raises InsufficientPrivilegeError; B cannot re-own a row; no context reads 0 and cannot insert; A still sees the row.
- RED: B reads A's rows at head. For the audit, first remove the five names, run test_mvp_041_user_scoped_data_is_rls_protected_at_head and see them reported as unprotected; then add the policies. Do not import the audit helper from tests/migrations into tests/realinfra.
- Name policies <table>_by_user with 009's NULLIF text and both USING and WITH CHECK; test_mvp_058_every_policy_uses_nullif checks this. Do not add the tables to 009's POLICY_TABLES: test_mvp_058_009 pins 15.
- downgrade(): drop policy, NO FORCE, DISABLE for the five tables BEFORE undoing WS-12.4's columns. Check 014 -> 013 -> head on its own, with slot 015 present.
- Clinicians will read nothing from these tables until WS-07.8 (W3) sets the subject context. That is intended (D-21); do not add a clinician policy.

**Extra files (declared by this addendum)**

- services/safety_service/src/infrastructure/gdpr.py: erase_user_data must run under the target user's context (same pattern as therapy domain/service.py erase_user_data). Not named in the brief and not in the W1-schedule.json mutex.
- services/safety_service/src/infrastructure/repository.py: owner context in the write and delete methods of the two repositories; stale docstrings.
- services/safety_service/tests/test_gdpr_erasure.py: new unit cases that the deleter sees the target's id and that the caller's context is restored, also on failure.

**Existing tests it changes**

- tests/migrations/test_chain_real_pg.py audit cases stay red if policies and the RLS_DEFERRED edit do not land together.
- services/safety_service/tests/test_gdpr_erasure.py should stay green: acting_as_user issues no SQL and the ids are UUIDs. A non-UUID id would now raise ValueError.
- tests/migrations/test_extend_rls_phi_tables.py lists the five as deferred, but only for migration 006. It stays green; do not edit it.

**Interfaces**

- solace_common.request_context.acting_as_user(user_id: str | UUID | None) -> Iterator[str | None] (context manager; ValueError for a non-UUID)
- ConnectionPoolManager.acquire(pool_name) ; 'safety_db' is an alias of 'default'
- Policies: safety_assessments_by_user, safety_plans_by_user, safety_events_by_user, risk_factors_by_user, contraindication_checks_by_user
- Consumed by WS-12.12 (W3), whose SafetyClinicalTablesEraser deletes safety_assessments and safety_plans under the owner's context

**Integrator corrections (these win over the notes above)**

- The scout says the chain round trip cannot show a leftover from downgrade(), so each task must prove it by hand. WS-14.4's working tree already has the check: test_mvp_105_downgrade_to_011_removes_everything_later_slots_added in tests/migrations/test_chain_real_pg.py. It compares columns, NOT NULLs, constraints, indexes, RLS flags and policies between slot 011 and head, so it covers slots 014 and 015. Run it instead of ad hoc proofs.

Still needed by hand: WS-13.3's downgrade with one body-less notifications row present.

**Proposed ruling:** What: WS-12.F1 delivers the five policies, the RLS_DEFERRED edit, and owner context in save(), delete_user_data() and gdpr.erase_user_data. Real-PG proof covers direct SQL on all five tables plus delete_user_data for assessments and plans. It does not rewrite save() to the Alembic columns; the mismatch is logged as a hand-off, and the first task that wires these repositories must fix it. Why: no running code uses them, D-01 makes the repository SQL the wrong side, WS-12.12 replaces the erase path in W3, and the plan says safety does not write safety_assessments. Cost if wrong: if a later task wires the repositories unread, every assessment or plan save fails; add a real-PG test then.

## WS-12.10 (ready-with-addenda)

**Stale in the brief**

- test_api.py's CrisisResourceManager fixture and the _get_crisis_resources import must already be changed by WS-12.9, which deletes the class. Expect that part to be done.
- Expected RED line numbers (api.py:58 and 202) are right at HEAD but will shift after WS-12.9.
- The preflight scan calls this task consistent, but it missed the dependency on WS-12.9 for the resource keys.

**Must know**

- RED verified: 4 of 4 contract tests fail; the provider file is skipped as the brief says.
- A bad id must never stop a crisis screen. turn_id: UUID | None in the body gives a 422 for a malformed value. Accept a string and coerce it as the session id is coerced (uuid5 for non-UUID text), so retries stay idempotent. Treat an invalid X-Turn-ID header the same way, never as an error.
- Resources must appear at ELEVATED and above even when include_resources is false, and in the legacy crisis_resources field as well.
- The shared resources have keys name, contact and kind only (no type, no available). filter_output must not read the old keys.
- filter_output: append the resources from the server-side level even when the caller's include_resources is false at HIGH or CRITICAL.
- WS-10.4 sends context {"channel": "rest"} with turn_id and a client session id. The response must keep level, risk_score, categories, requires_escalation, resources and detection_layer.
- content is capped at 10,000 characters here and in the orchestrator (api.py:40). Do not lower it.

**Existing tests it changes**

- services/safety_service/tests/test_api.py::test_get_crisis_resources and the crisis-content case (type and available keys)
- services/safety_service/tests/test_service.py filter_output cases that expect no resources at ELEVATED or the old text format

**Interfaces**

- consumes solace_clinical.crisis_resources(locale='en-US') -> list[dict[str, str]]; RESOURCES_VERSION; solace_testing.contracts.verify_provider(app, contracts_dir, *, auth_headers) with auth_headers(contract.consumer)
- provides _coerce_session_id(raw: str | None) -> UUID | None as uuid5(NAMESPACE_URL, 'solace:session:' + raw), identical to WS-10.3 session_uuid

## WS-12.11 (ready-with-addenda)

**Stale in the brief**

- Addendum 1 says import from solace_security.service_auth. require_service_permission lives in solace_security.middleware (line 537); only ServiceTokenManager comes from service_auth.
- Brief tells the other test files to override api.require_read_safety. That is not needed: require_service_permission depends on get_current_service, so the existing overrides flow through. Keep them and give the mock the real permission names, which also tests the guard.
- Brief's route allow-list is /live, /ready and /metrics. The runtime also serves /health, and FastAPI may add docs routes; allow those by name.
- Implementer model: R-22 raises this task to Opus.

**Must know**

- RED verified: 3 of 3 fail.
- Do not use find_unguarded_service_routes alone for the enumeration. On the real app it returns the 5 POST routes but not GET /status or GET /resources, because it lists only routes that already authenticate a service. Those two are the open ones. Walk app.routes and require the __solace_service_permissions__ marker on every /api/v1/safety route.
- Enumerate services.safety_service.src.main.app, not a bare router, so routes added later are caught.
- The orchestrator holds service:read:safety but not service:escalate (service_auth.py:88-101). Its trigger_escalation callers (clients.py:421, agents/safety_agent.py:189) will get 403. That is intended (D-03); do not widen the matrix.
- A 403 on /check means a missed screen. Add a case that a real orchestrator-service token passes /check, not only /status.

**Extra files (declared by this addendum)**

- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py: adopted_dev_app overrides get_current_service with permissions ['safety:read', 'safety:write'], so /check becomes 403

**Existing tests it changes**

- services/safety_service/tests/test_api.py (its _mock_service, line 46, has ['safety:read', 'safety:write']; needs service:read:safety and service:escalate)
- services/safety_service/tests/test_mvp_088_strict_escalation_repository.py::test_ws_12_1_crisis_check_in_the_adopted_app_reaches_the_safety_outbox

**Interfaces**

- consumes solace_security.middleware.require_service_permission(*permissions: str), get_current_service, _get_jwt_manager.cache_clear(); solace_security.service_auth.ServiceTokenManager(auth_settings=AuthSettings()).create_service_token(name).token
- provides api.require_read_safety, api.require_trigger_escalation

## WS-12.18 (ready-with-addenda)

**Stale in the brief**

- Brief: this interpreter has torch, transformers, VADER, spaCy and flashtext. The cloud venv has only flashtext. RED still fails, but only on FLASHTEXT_AVAILABLE and 'flashtext' in loaded.
- Brief: the image has none of them. flashtext is in services/safety_service/requirements.txt, so the image has it. Gating it is still right, but it changes the image's keyword path from flashtext to the regex fallback.
- test_mvp_086_extras_are_opt_in uses importorskip('vaderSentiment') and is SKIPPED here (verified), so the opt-in would never be proved. Use flashtext as the probe library, and keep VADER as an optional second case.
- R-24 runs 12.18 before 12.6 because extras 'may explain B-1'. In the cloud B-1 comes from VADER being absent (the lexicon-only sentiment base gives 0.50). This task does not fix it: test_no_events_emitted_without_publisher stays red until 12.6.
- SAFETY_ML_EXTRAS_ENABLED is already in env-contract.yaml:359 (working tree). Do no env work.
- Implementer model: R-22 raises this task to Opus.

**Must know**

- With flashtext forced off on a HEAD export, the safety suite plus test_crisis_flow and test_safety_service_e2e gave 529 passed and only B-1 red. So no skipif marker should be needed here; adding one needs a named failing test.
- Do not weaken detection: the regex fallback must find the same keywords. Add one case comparing flashtext-off results on the keywords.json CRITICAL tier.
- sentiment_analyzer.py nests its imports (torch, then transformers, then VADER). Gate the whole chain, and keep the module names defined so existing monkeypatch.setattr(..., raising=False) calls still work.
- Files do not overlap with WS-12.5, but both run the safety suite, so do not run them together.

**Existing tests it changes**

- none found in the cloud venv; on a machine with VADER or spaCy, the library-value cases in test_sentiment_analyzer.py and test_pattern_matcher.py

**Interfaces**

- provides ML_EXTRAS_ENABLED: bool in sentiment_analyzer, pattern_matcher and keyword_detector, read from env SAFETY_ML_EXTRAS_ENABLED

## WS-13.3 (ready-with-addenda)

**Stale in the brief**

- Brief lists only the slot file and its test. R-17 (W1-next-steps-plan.md:180) also makes it edit tests/migrations/test_chain_real_pg.py: add `crisis_alerts` and `risk_alert_windows` to RLS_DEFERRED, each with a reason. Without that, test_mvp_041_user_scoped_data_is_rls_protected_at_head fails.
- Brief's RED says the body-less insert fails with NotNullViolationError. It never gets there: that test inserts an episode first, so it fails with UndefinedTableError on crisis_alerts. The column test fails on its assert (superuser_fetch returns no rows). Record those causes, or insert a body-less notifications row without alert columns to show the NotNull cause.
- Overrides line 47 addendum (RiskSignal) does not apply. Use the Linux commands and mvp_exec.py checkpoint.

**Must know**

- crisis_alert_ack_tokens has no user_id, so the RLS audit does not see it. Do NOT list it in RLS_DEFERRED: an entry that is not an unprotected user_id table fails as `deferred_tables_now_protected_or_gone`. `notifications` is already listed.
- Leave NULLs distinct in ux_notifications_alert_page_recipient (no NULLS NOT DISTINCT, no NOT NULL on page_seq). WS-13.6 sends each crisis_update with claim(page_seq=None, kind='crisis_update'). With NULLs equal, the second update email for an episode would be silently skipped.
- Side effect of that: a page row written with a NULL recipient_hash or page_seq gets no duplicate protection. Hand off to WS-13.4: refuse kind='crisis_page' without both values.
- Create crisis_alerts before adding notifications.alert_id. In downgrade: drop the unique index and the alert_id column before crisis_alerts, and drop tokens before crisis_alerts. Run the DELETE of rows with NULL user_id/title/body before SET NOT NULL; delivery_attempts rows go with it by cascade.
- No foreign key on crisis_alerts.user_id, risk_alert_windows.user_id or notifications.subject_user_id. Pseudonyms must fit (D-24), and a crisis page must never fail because a users row is missing.
- Keep max_level on crisis_alerts without a default. WS-07.8's real-PG test (R-13-6) relies on explicit max_level and status. The exact status literals open/acknowledged/resolved are read by WS-07.8 and WS-13.4.
- risk_alert_windows.max_level has no CHECK in the brief. Leave it so; an added CHECK is a contract change for WS-13.8.
- Database defaults and grants for solace_app come from slot 009's default privileges; add no GRANT. Migrations must run as solace_migrator.
- The chain round trip to base cannot show columns left on notifications (001 drops the table). Test 015 -> downgrade 014_safety -> 015 on its own: notifications back to its old columns and NOT NULLs, with one body-less row present before the downgrade.
- Tables are empty of any live writer today (no repository touches notifications or delivery_attempts), so nothing at runtime changes.
- No RLS means solace_app in any service can read who had a crisis episode. That is the IF-03 choice; put no free text or message content in any column, and say so in the RLS_DEFERRED reason.

**Extra files (declared by this addendum)**

- tests/migrations/test_chain_real_pg.py: two RLS_DEFERRED entries only (R-17). WS-14.4's uncommitted `account_tokens` line is already there; keep it.
- Do not create tests/realinfra/notification-alert-delivery/conftest.py: WS-13.4 creates it.

**Existing tests it changes**

- tests/migrations/test_chain_real_pg.py::test_mvp_041_user_scoped_data_is_rls_protected_at_head and ::test_mvp_041_rls_audit_names_every_cross_user_bypass go red until the two RLS_DEFERRED entries are in.
- The ORM model src/solace_infrastructure/database/entities/notification_entities.py keeps user_id/title/body NOT NULL. No test compares it with the chain, so leave it.

**Interfaces**

- crisis_alerts, crisis_alert_ack_tokens, risk_alert_windows and the notifications columns exactly as in the brief's Produces block
- UNIQUE INDEX ux_notifications_alert_page_recipient (alert_id, page_seq, recipient_hash, channel) WHERE alert_id IS NOT NULL (WS-13.4 uses a target-less ON CONFLICT DO NOTHING, then re-reads)
- Consumers: WS-13.4 repositories; WS-07.8 reads crisis_alerts(user_id, acknowledged_by, acknowledged_at)

**Integrator corrections (these win over the notes above)**

- Slot 015 is still todo, so this is the cheap moment: add first_detected_at timestamptz to crisis_alerts, and to the EPISODE_COLUMNS test. WS-13.6 prints 'Detected at (UTC)' from episode.opened_at, which is the time notification processed the event. After a notification, Kafka or outbox outage, or a DLQ re-drive, the clinician reads a detection time minutes or hours too late. signal.detected_at (metadata.timestamp) is right, but the sweep has no signal, so it must be stored. Do not set opened_at to it: due_for_repage uses COALESCE(last_paged_at, opened_at) and would re-page at once. The scout's 'observe late latency from opened_at' has the same error; use the new column.
- The scout says the chain round trip cannot show a leftover from downgrade(), so each task must prove it by hand. WS-14.4's working tree already has the check: test_mvp_105_downgrade_to_011_removes_everything_later_slots_added in tests/migrations/test_chain_real_pg.py. It compares columns, NOT NULLs, constraints, indexes, RLS flags and policies between slot 011 and head, so it covers slots 014 and 015. Run it instead of ad hoc proofs.

Still needed by hand: WS-13.3's downgrade with one body-less notifications row present.

## WS-13.4 (blocked)

**Stale in the brief**

- Blocked: slot 015 is still a `pass` (migrations/versions/015_notification.py) and WS-13.3 is todo, waiting on WS-12.4, which waits on WS-14.4. The in-memory half and the contract file can be written now; the Postgres half cannot.
- The brief gives the CrisisEpisode fields as `status: str = "open", correlation_ids: list[UUID], sources, categories, pages_requested = 0`. A non-default field after a default one is a TypeError at class creation. Use field(default_factory=list) for the three lists, or kw_only=True.
- The brief says raw D:\ paths and checkpoint.ps1. In the cloud use .venv/bin/python with the CLAUDE.md exports, and mvp_exec.py checkpoint.

**Must know**

- LOST ACKNOWLEDGEMENT: the brief puts FOR UPDATE only on latest_for_user, not on find_by_correlation. acknowledge, mark_page_complete and claim_repage run outside the user advisory lock, so a save(tx, episode) that writes the full row from a plain read can overwrite an acknowledgement or a page_count. Lock the row in find_by_correlation too, and make save() write only the decision columns: max_level, pages_requested, correlation_ids, sources, categories, last_event_at. Add a contract check for ack between find and save. In-memory methods must return copies, and their writers must take the same asyncio.Lock.
- RE-PAGE AFTER SUCCESS: record_attempt(delivered=False) must never downgrade a notifications row that is already DELIVERED, or a late failure makes the next pass page that clinician again. Add a contract check.
- STARVED PAGES: list_episodes is newest first with limit=100, and WS-13.6's sweep uses it to find pending pages. With more than 100 open or acknowledged episodes the oldest undelivered pages are never retried. Provide a dedicated query here (see interfaces).
- find_by_correlation can match several episodes over time; return the one with the highest last_event_at.
- notifications and delivery_attempts columns to respect (001_initial_schema.py:884-939): channel varchar(10), error_code varchar(50) (truncate class names), title varchar(200), status in upper case. created_at, updated_at and attempted_at must be passed. delivery_attempts.error_message stays NULL.
- The realinfra conftest: do not redefine or shadow the parent fixtures (tests/realinfra/conftest.py already provides pg_migrated, isolation and the session loop). Bare `src` is ambiguous because the repo root has src/__init__.py: insert the notification root at sys.path[0] and fail loudly if sys.modules['src'] is already another package. The accounts suite uses an alias package for this reason (tests/realinfra/accounts-roster-consent-erasure/conftest.py:3-6).
- The pg_migrated database is shared across tests in the session: filter every assertion by your own alert_id or user_id, never by global counts.

**Existing tests it changes**

- None found. test_phi_encryption_activation stays green as long as nothing under services/notification-service/src imports solace_infrastructure.database.entities (use plain SQL, not the ORM entities in notification_entities.py)

**Interfaces**

- New, needed by WS-13.6: CrisisAlertRepository.pending_pages(*, limit: int = 100) -> list[CrisisEpisode] (status in open/acknowledged AND pages_requested > page_count, oldest last_event_at first)
- claim(...) -> DeliveryClaim, record_attempt(...), page_status(...) exactly as in the brief
- InMemoryDeliveryRepository.records() -> list[DeliveryRecord]

**Proposed ruling:** Add CrisisAlertRepository.pending_pages(limit) in WS-13.4, and have WS-13.6's retry_pending_pages use it instead of list_episodes - list_episodes is newest first and capped at 100, so old undelivered crisis pages could starve - cost if wrong: one extra query method.

## WS-13.5 (ready-with-addenda)

**Stale in the brief**

- All dependencies are done (WS-13.2, WS-07.3, WS-05.7), so this can run now, before WS-13.4.
- The brief says the legacy lookup is at consumers.py:89-111 and 579-625; it is now at :82-104 and :579-636. The RED reason (missing modules and missing contract files) is correct.
- The brief's strict check rejects only the hosts localhost and 127.0.0.1 for NOTIFICATION_ACK_BASE_URL. WS-03.6 now makes the dev default http://api.localhost:8088 (docker-compose.yml:469), which would pass strict. Also refuse *.localhost, ::1, 0.0.0.0 and a blank host, for both the ack URL and the user-service URL (same rule as _strict_origin_problem, runtime/http.py:587-614). Do not force https: the strict E2E overlay uses http://api.e2e.invalid (docker-compose.test.yml:44).

**Must know**

- TOKEN FAILURE MUST BECOME RosterUnavailable: service_auth_headers raises RuntimeError when service auth is not initialized, and minting errors propagate (service_auth.py:700-713). If RosterClient lets that escape, WS-13.6 catches only RosterUnavailable, the handler raises, and NOBODY is paged, not even the fallback mailbox. Wrap `await headers()` in the same try and add a failure case to the parametrized test.
- httpx timeout=3.0 is per phase (connect, write, read, pool), not total. Wrap the whole lookup, headers included, in asyncio.timeout(ROSTER_LOOKUP_TIMEOUT_SECONDS): WS-13.6's under-30-s budget depends on it.
- A care-team 404 means 'unknown user' only when the body carries USER_NOT_FOUND. Until WS-14.8 lands the route does not exist and FastAPI also answers 404. Treat any other 404 as RosterUnavailable, so the page says the lookup failed rather than 'no consent'. Accept both body shapes: this brief's test uses {"detail": "USER_NOT_FOUND"}, WS-14.8's brief returns {"code": "USER_NOT_FOUND"}.
- X-Request-ID and X-Correlation-ID will often be absent in production: a Kafka handler or a sweep has no request context and correlation_headers() returns only bound values (service_auth.py:662-683). Either fill missing ones with a fresh uuid4 in RosterClient, or put only Authorization in headers_required.
- Strictness is own environment OR bare ENVIRONMENT (CLAUDE.md; main.py:190-196). validate_for(environment) must use is_strict_environment(environment) or is_strict_environment(), and needs a test for ('development', ENVIRONMENT=production).
- Unknown-user contract: use a distinct, documented id in path_example. The override tells WS-14.12 to seed the path_example ids, which would turn the expected 404 into a 200. Hand off to WS-14.12: do not seed the care-team-unknown-user id.
- Log the route template, never the path: the care-team path contains the patient's user id.

**Existing tests it changes**

- None expected. The three new files are picked up by tests/contracts/test_event_contract_files.py::test_every_contract_file_matches_contract_schema; load_event_contracts reads only events/, so the crisis-chain tests are unaffected.

**Interfaces**

- RosterClient(base_url, *, headers: Callable[[], Awaitable[Mapping[str, str]]], timeout_seconds=3.0, transport=None); async on_call() -> list[Clinician]; async care_team(user_id) -> CareTeam
- AlertSettings.validate_for(environment: str) -> None raises StartupDependencyError('notification_settings', ...)
- Contract files: consumer 'notification', provider 'user', interactions 'on-call', 'care-team', 'care-team-unknown-user'; the models are extra=forbid. verify_provider calls auth_headers('notification'), not 'notification-service', so WS-14.12 must map the name.

**Integrator corrections (these win over the notes above)**

- There is a third 404 shape. notif-1 lists {detail: USER_NOT_FOUND} and {code: USER_NOT_FOUND}. user-service raises HTTPException, and the runtime keeps FastAPI's {'detail': ...} body (runtime/http.py, install_exception_handlers), so HTTPException(404, detail={'code': ...}) gives {'detail': {'code': 'USER_NOT_FOUND'}}. Accept all three. Pin one shape in care-team-unknown-user.get.json and tell WS-14.8, whose test checks only the status code.
- The briefs contradict each other: WS-14.8 returns {"code": "USER_NOT_FOUND"} and WS-13.5's test uses {"detail": "USER_NOT_FOUND"}. Accepting both in the client is not enough, because the care-team-unknown-user contract file fixes one shape and WS-14.12 verifies it. Use {"code": ...} in the contract, since the provider brief states it.

## WS-13.6 (needs-ruling)

**Stale in the brief**

- The brief's consumers.py line references are about 11 lines off: the crisis handler is at :237-296, escalation at :351-395, raw indicators at :255, the fallback only on an empty lookup at :447-458 and :511-517. The RED (missing module) is correct.
- The brief's rule 1 says a higher level for a known correlation id is ESCALATE on that episode, whatever its status. If the episode is RESOLVED, the escalated page is delivered inline once and then lost: retry_pending_pages covers only open and acknowledged, and claim_repage only open. Open a new episode instead.
- The brief says retry_pending_pages reads list_episodes(statuses=['open', 'acknowledged']). That is newest first, capped at 100. Use WS-13.4's proposed pending_pages().

**Must know**

- SWEEP RACES THE INLINE PASS: an episode is pending from its commit until its first clinician delivery, the sweep runs every 15 s, and a slow inline pass takes up to about 20 s. claim() shares the row but does not stop a second send, so clinicians and the fallback get duplicate pages. Guard each (alert_id, page_seq) pass with an in-process in-flight set released in `finally`, and add a test that runs the sweep during a hanging inline pass. This covers one replica, which is the MVP deployment.
- Budget for W063-CRI-1 (consumer handler timeout 30 s, consumer.py:346): roster 3 s + two tiers of 8.5 s = about 20 s, but only if WS-13.5 bounds the whole lookup and WS-13.7 fixes the QUIT hang. Pin the total in a test with a hanging roster and a hanging relay together.
- W063-CRI-1 (2) versus the brief: the crash-between-send-and-record test expects 2 mails. These are compatible: a re-run after a RECORDED delivery resends to no one; only the crash window is at-least-once. Add an explicit test for the first half.
- Concurrent recipients: gather with return_exceptions=True, evaluate the fallback on the results, mark the page complete if any clinician got it, and only then re-raise an unexpected error. A plain gather raises at once, leaves sibling sends running unrecorded and skips the fallback.
- patient_line carries a display name the patient chose, and the text body is no longer escaped (WS-13.7). Collapse control characters and newlines and cap the length, or a name could forge an 'Acknowledge:' line in a clinician's page.
- Create the counter children at import (delivered, failed, fallback_delivered for channel email). A labelled counter that first appears at 1 gives increase() = 0, so the first failed page would not raise CrisisAlertDeliveryFailed.
- episodes.py must import CrisisSignal under TYPE_CHECKING only: crisis_paging imports episodes.
- The sweep has no signal, so for a late first delivery observe latency from episode.opened_at, clamped at 0.
- An escalation after acknowledgement keeps status 'acknowledged' (pinned by the F9 test), so WS-13.10 never re-pages that rise if nobody reads it. Do not change it here; list it for the clinical packet (WS-12.F2).
- level_rank raises ValueError on an unknown level (fusion.py:44-49). BaseEvent uses enum values, so event.crisis_level is a plain string.

**Extra files (declared by this addendum)**

- services/notification-service/src/infrastructure/crisis_alert_repository.py and tests/notification_repo_contract.py, only if WS-13.4 did not add pending_pages()

**Existing tests it changes**

- None: this is new code that is not wired until WS-13.8

**Interfaces**

- Consumes solace_clinical CATEGORIES, level_rank(level) -> int, parse_escalation_reason(reason) -> tuple[source, level, codes] | None (codes sorted). All exist as the brief assumes; WS-12.3's open edits touch the lexicon and screen files, not these.
- CrisisPager.handle_detection(signal) -> PageOutcome; CrisisPager.retry_pending_pages() -> int; CrisisPager.settings
- solace_crisis_alert_delivery_total{outcome,channel} with outcomes exactly delivered, failed, fallback_delivered (WS-04.7's rule reads outcome="failed")

**Integrator corrections (these win over the notes above)**

- SEAM (episode window, then re-page): a user who keeps sending crisis messages can stop paging clinicians. FOLD sets last_event_at = now and OPEN needs now - last_event_at > 900 s, so the window slides. Messages less than 15 min apart fold into one open episode for hours. Clinicians get page 1 and at most 3 re-pages (about 45 min); after that only the ops alert CrisisAlertsUnacknowledged remains. Proposed ruling: when the episode is open, repage_count has reached max_repages and last_paged_at is older than the window, a new HIGH/CRITICAL detection requests a new page and resets repage_count. decide_episode needs max_repages as an argument. RED: detections every 10 min for 2 h with no acknowledgement. Record it for D-06 (WS-12.F2).
- The scouts disagree on a rise after acknowledgement. notif-1 keeps status 'acknowledged' because the brief's F9 test lists statuses=['acknowledged']; notif-2 rules it goes back to 'open'. Take 'open': due_for_repage, claim_repage and count_open all require status='open', and acknowledge_with_token answers ALREADY_ACKNOWLEDGED otherwise. Change that one F9 assertion to statuses=['open'] in this task and reset repage_count. Keep acknowledged_by and acknowledged_at: the ESCALATE recipients need them, and WS-07.8 reads them for clinician access. WS-13.4's 'already acknowledged' check must therefore look at status, not at acknowledged_at. WS-13.10 is too late a place for this.
- SEAM (pending page, then SMTP): retry_pending_pages has no backoff and no end. For one unreachable clinician it opens an SMTP attempt, a delivery_attempts row and a new ack-token row every 15 s (issue_ack_token runs before each delivery), about 5,760 of each a day per recipient until the episode is resolved. With several such episodes, the 4 concurrent slots at up to 20 s each also delay other users' pending pages. Do: keep 15 s for the first few minutes, then back off per episode to a few minutes (claim() already returns attempt_number), and order the sweep least recently tried first. A crisis page is still never dropped.
- The two notification scouts disagree. notif-2 wants an ESCALATE on an acknowledged episode to set status back to 'open'. notif-1 says to keep 'acknowledged'. WS-13.6's own F9 test pins 'acknowledged' (list_episodes(statuses=['acknowledged'])). WS-13.4's due_for_repage and claim_repage SQL needs status = 'open', so with the pinned behaviour an unanswered CRITICAL rise is never re-paged.

Decide before WS-13.4 is dispatched. I recommend reopening. Then:
- keep acknowledged_by and acknowledged_at (the ESCALATE recipients and WS-07.8 read them);
- make acknowledge_with_token decide on status only;
- change that one F9 assertion by a named ruling;
- record it for D-06 and X-15.

**Proposed ruling:** decide_episode opens a NEW episode when the correlated episode is resolved and the signal's level is higher, instead of escalating the resolved one - a page on a resolved episode is never retried or re-paged, so one SMTP failure would lose a crisis rise - cost if wrong: one extra episode and page for a turn a clinician had already closed.

**Controller addendum 2026-12-23 (after WS-13.7)**

- All proposed rulings and integrator corrections above are accepted: a rise on a resolved episode opens a new one; a rise after acknowledgement goes back to `open`; the exhausted re-page case starts a new page (`max_repages` is an argument of `decide_episode`); the sweep backs off per episode.
- The Categories line has three values: the codes; `none reported` only when the producer sent nothing; `not classified (open the patient record)` when indicators were withheld, or when only a stored episode without codes is at hand. `CrisisSignal` carries whether indicators were dropped. This wins over the brief's two-value text.
- Pass `ack_url` as a full http(s) URL, print 'Detected at' from `first_detected_at` (say so when only the opening time is known), and cap the length of `patient_line` where it is built.

## WS-13.7 (needs-ruling)

**Stale in the brief**

- Line references in channels.py, templates.py and service.py:213 are still correct. api.py is unaffected.
- The brief says the strict refusal covers EMAIL_ENABLED=false and tls_mode none. C-5 (the brief header and handoffs.md:49) also requires refusing an empty sender. Add: strict refuses a blank or invalid EMAIL_FROM_EMAIL, and a blank or localhost EMAIL_SMTP_HOST. make_msgid(domain=...) also needs a valid sender domain.
- The brief says error_message is 'the last exception's class name'. EmailChannel._deliver wraps every error in DeliveryError (channels.py:333-334), so that would always read 'DeliveryError'. Use the class name of __cause__ when it is set, so WS-13.4's error_code is SMTPRecipientsRefused and the like.
- The brief says deliver_one is bounded by wait_for(timeout + 0.5). It is not; see the first must_know.

**Must know**

- THE ATTEMPT IS NOT BOUNDED AS SPECIFIED. I tested against a local fake SMTP server with wait_for=1 s and aiosmtplib timeout=4 s, on 3.0.2 and 5.1.3. A server that hangs after DATA took 5.0 s: on cancel, __aexit__ awaits QUIT for the full aiosmtplib timeout, and asyncio.wait_for waits for that. With 8 s attempts and the 10 s config timeout, two tiers take about 36 s, over the consumer's 30 s handler bound.
- ACCEPTED MAIL REPORTED AS FAILED. In the same test, a server that accepts the mail (250) but hangs on QUIT gave TimeoutError, so the page is recorded as failed, the fallback is paged and the clinician is paged again.
- Fix that worked for both on both versions: inside `async with`, on asyncio.CancelledError call smtp.close() and re-raise; after send_message returns, set smtp.timeout to about 0.5 so QUIT cannot eat the attempt. Results: 1.0 s, and success in 0.5 s. Setting an attribute is safe with the brief's _SMTP stub, which has no quit(). The brief's own _Hanging test does not reach this code, so add tests for both cases with an asyncio fake server.
- THE LIVE CRISIS CONSUMER BREAKS: the legacy consumer renders CRISIS_ALERT with crisis_level, user_id, trigger_indicators and so on (consumers.py:251-261, 461) and RISK_ALERT with risk_level, risk_score and so on (:415-423, 563). Once the templates require the new variables, render raises, send_notification returns FAILED (service.py:155-166) and every crisis page is dead-lettered until WS-13.8. No existing test catches it: test_crisis_consumer.py mocks the service.
- Strict must be own environment OR bare ENVIRONMENT (main.py:190-196): SPEC.environment alone misses NOTIFICATION_SERVICE_ENV=development under ENVIRONMENT=production.
- max_attempts=1 must also skip the retry sleep, and a missing or unavailable channel must return a fixed token with no address in it.
- No tls_context: aiosmtplib uses ssl.create_default_context, which honours SSL_CERT_FILE (docker-compose.test.yml:33). The code default starttls is right; dev compose passes none explicitly (docker-compose.yml:461).
- No lock files here; WS-13.F2 must land first.

**Extra files (declared by this addendum)**

- services/notification-service/src/consumers.py: map the legacy CRISIS_ALERT and RISK_ALERT variables to the new template contract until WS-13.8 deletes the class
- services/notification-service/tests/test_crisis_consumer.py: one test that renders both legacy alerts through the real TemplateRegistry
- services/notification-service/tests/test_ws13_f1_crisis_guard_wiring.py:52: the stub is `lambda settings: service` and must accept environment=

**Existing tests it changes**

- test_channels.py:43 (declared in the brief)
- test_ws13_f1_crisis_guard_wiring.py: every test that boots the lifespan fails with TypeError on the environment= keyword
- Still green, keep them so: test_channels.py:35 (the domain default timeout stays 30.0; only main.py's setting becomes 10) and :144 ('unavailable' must stay in send()'s error_message; the class-name rule is for deliver_one and exceptions)

**Interfaces**

- NotificationService.render(template_type, variables) -> RenderedTemplate
- NotificationService.deliver_one(channel_type, target, rendered, *, timeout_seconds, metadata=None) -> DeliveryResult; never raises except CancelledError
- _create_notification_service(settings, *, environment: str)
- NotificationChannel.send(..., *, max_attempts=None, attempt_timeout_seconds=None)
- Body prefixes 'Categories: ' (parsed by WS-13.13) and 'Acknowledge: ' followed by the URL; the subject must match tests/e2e/test_crisis_alert_e2e.py:41 for a first page

**Proposed ruling:** WS-13.7 may edit consumers.py (variable mapping only), test_crisis_consumer.py and test_ws13_f1_crisis_guard_wiring.py as named files - its template change otherwise makes every legacy crisis and risk page fail to render from 13.7 until 13.8, three slots later in the lane - cost if wrong: about 20 lines of shim that WS-13.8 deletes. The shim passes category codes only (unknown indicators dropped, never echoed), which also stops raw indicators reaching email earlier.

## WS-13.8 (blocked)

**Stale in the brief**

- Blocked on WS-06.4, WS-06.8, WS-06.9 and WS-04.6, all todo: there is no src/solace_events/service_plane.py and runtime.event_plane is always None (bootstrap.py). It also follows WS-13.13.
- The brief's lifespan says 'cancels the tasks before await stop_service_runtime(runtime)'. Use form (a) with a bare yield: register_background_task(name, task) first, then register_shutdown. main.py:293-327 is already in that form.
- The brief says /ready must reflect poll progress through plane.readiness(). WS-06.8's brief defines readiness as 'producer connected, poller alive, every consumer task running' and says nothing about polls. The stuck-poll RED cannot go green inside this task's files.
- The override says 'retarget the two WS-13.F1 test files'. Only test_ws13_f1_crisis_guard_wiring.py is WS-13.F1's; the other is WS-13.2's test_if01_runtime_adoption.py.
- Current locations in consumers.py: SafetyEventConsumer :107-703, singletons :706-756, UserServiceSettings :82, DeadLetterStoreSeam :69. In main.py: KafkaConfig :96, the guard :199, _start_safety_consumer :249.

**Must know**

- W063-CRI-2 has no hook: once _handle_dead_letter is deleted, a schema-invalid message on solace.safety is only logged at ERROR as event_dead_lettered (consumer.py _dead_letter), and subscribe() has no dead-letter callback. The hand-off (handoffs.md:57) wants CRITICAL. WS-06.8 has to provide it.
- SERVICE AUTH: WS-04.6's brief only constructs ServiceTokenManager, but service_auth_headers uses the module singleton that initialize_service_auth() sets (service_auth.py:700-706; the request is at the WS-07 plan line 1639). Without that call every roster lookup fails and all pages go to the fallback. Add a lifespan test that service_auth_headers('user-service') returns a token.
- Keep the strict boot refusals when the old guard goes: strict with EVENTS_ENABLED=false, a mock, or no pool must still refuse to start. Retarget the existing strict cases (own OR bare ENVIRONMENT, all four combinations at test_ws13_f1_crisis_guard_wiring.py:20) rather than deleting them, and prove the guard through the real lifespan. AlertSettings.validate_for and build_stores need the same OR rule.
- Outside strict, runtime.event_plane can be None or disabled. The service must still boot; do not call subscribe on None.
- The group changes from notification-service-safety-consumer to solace-group-notifications. A new group starts at earliest (config.py:187) and replays the retained topic, so old crisis events can page again on the first boot in a long-lived environment. Keep earliest (latest could skip a real crisis) and say so in the report.
- Keep the solace_events import guard and _KAFKA_AVAILABLE in consumers.py: test_ws04_f2_strict_package_guard.py loads the module without solace_events.schemas and checks both.
- run_periodic tasks fail /live when they exit, so only CancelledError may end them.
- Real infra: mailpit accepts only (user|clin|fallback|ops)-*@test.invalid (realinfra.py:80), so reject-* and reject-fallback-* are refused as the brief expects. The event_dead_letter columns to assert on are consumer_group, original_topic, event_id, user_id, resolved (010_event_plane.py).
- A StaticRoster in the realinfra file must return CareTeam objects, not lists.
- KAFKA_ENABLED, KAFKA_USE_MOCK, KAFKA_CONSUMER_GROUP_ID and NOTIFICATION_USER_SERVICE_URL stay in compose; their rows are retired by WS-03.15. Do not edit compose or tests/e2e/expected_failures.yaml; report to WS-05.

**Extra files (declared by this addendum)**

- services/notification-service/tests/test_if01_runtime_adoption.py: the guard and _start_safety_consumer tests go or are retargeted; the real-lifespan test (:25) must set EVENTS_ENABLED=false instead of KAFKA_ENABLED=false
- services/notification-service/tests/test_ws13_f1_crisis_guard_wiring.py: retarget to the plane and strict settings, and give _FakeRuntime pg_pool and event_plane

**Existing tests it changes**

- test_crisis_consumer.py and test_mvp_287_consumer_lifecycle.py (deleted by the brief), including any legacy-render test WS-13.7 adds
- test_if01_runtime_adoption.py: every test that touches SETTINGS.kafka, _require_crisis_consumer_in_strict or _start_safety_consumer
- test_ws13_f1_crisis_guard_wiring.py: all of it
- test_ws04_f2_strict_package_guard.py if the import guard is removed

**Interfaces**

- Needs from WS-06.8: readiness() returns False when any consumer's last successful poll is older than a set window (monkeypatchable), and a dead letter on solace.safety with event=None logs CRITICAL
- Needs from WS-04.6: initialize_service_auth(service_settings=ServiceAuthSettings(service_name=spec.service_name)) with runtime.service_tokens set to that same manager
- plane.subscribe(topic, event_types, handler, *, group_id, max_attempts=5) must accept a disabled plane without starting a consumer
- register_safety_handlers(plane, *, pager, digest, topic=SAFETY_TOPIC, group_id=NOTIFICATION_GROUP) -> None

**Integrator corrections (these win over the notes above)**

- SEAM (plane readiness, then consumer): 'every consumer task running' is true when there are no consumers. If register_safety_handlers is skipped or fails quietly, /ready is 200 and nobody consumes solace.safety. From WS-04.6 the runtime's plane check replaces the old strict guard that this task deletes. Do: the real-lifespan test asserts 'solace-group-notifications' in runtime.event_plane.consumer_groups(), and the service registers its own critical readiness check for that group. This task also removes the SMS and push fan-out of the legacy handler (consumers.py _handle_crisis_detected, send_sms and send_push); CRITICAL SMS returns only with WS-13.17. Say so in the report.
- notification subscribes after start_service_runtime returns, so WS-04.6 cannot register the crisis consumer task. WS-13.8 must register it after register_safety_handlers.

Trap: closers run in reverse order, and register_background_task adds a cancel step. The late cancel would run before plane.stop and cut a page in flight. Register plane.stop again after the task (stop must be idempotent). The register_background_task docstring in bootstrap.py describes this order.

**Proposed ruling:** Before phase A continues, add to WS-06.8: poll age in readiness() and a CRITICAL log for undecodable dead letters on solace.safety; and to WS-04.6: call initialize_service_auth() instead of only building a ServiceTokenManager - WS-13.8 has none of those files in its scope and its acceptance depends on all three - cost if wrong: about an hour in two tasks that are still todo, against reopening the plane and the bootstrap during phase B.

**Controller addendum 2026-12-23 (after WS-13.7)**

- Extra files declared: `services/notification-service/src/domain/templates.py` (retire or rewrite `ESCALATION_ALERT`, which still prints the raw `escalation_reason`) and `services/notification-service/src/domain/alert_settings.py` (its address check must refuse what `channels._EMAIL_PATTERN` refuses, so that a strict boot cannot accept a fallback mailbox that can never be mailed).
- A `RISK_ALERT` digest window without codes must not say `none reported`.

## WS-13.9 (ready-with-addenda)

**Stale in the brief**

- Brief says it consumes only WS-13.4 `acknowledge_with_token/acknowledge/resolve/list_episodes/get`, but GET /ack/{token} must 404 unknown or expired tokens, show ref and level, and write nothing. CrisisAlertRepository (WS-13.4 brief, Produces) has no read-by-token method. Do: add `peek_ack_token` to the Protocol and both implementations, with a RED test.
- Depends on WS-13.3 to 13.8; none of that code exists yet (no domain/episodes.py, no infrastructure/*repository.py). `app.state.crisis_alerts` is set by WS-13.8, not by this task; main.py here only adds the router.
- Run commands and checkpoint in the brief are Windows. Use the CLAUDE.md Linux pytest command and `.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint`.

**Must know**

- In api.py `status` is `fastapi.status`. Name the list query parameter e.g. `status_filter: Literal['open','acknowledged'] = Query(alias='status')`, or the module's status codes are shadowed.
- The edge overrides the ack page's Referrer-Policy. Caddyfile `(security_headers)` contains `-Server`, so the block is deferred and replaces upstream `no-referrer` with `strict-origin-when-cross-origin`. Unit tests cannot see this. Add `<meta name="referrer" content="no-referrer">` in ack_pages.py; changing the Caddyfile belongs to WS-03.6.
- The token is in the path. The runtime access line logs the route template and the Dockerfile has --no-access-log, so keep it that way: never log `request.url.path` or the token, including on 404 or error paths.
- Put ACK_RESPONSE_HEADERS on every link response (GET, POST, 404, 503), not only the confirm page. Use a form with no `action` attribute so the token is never written into the HTML.
- Status mapping: INVALID and EXPIRED give 404; ACKNOWLEDGED, ALREADY_ACKNOWLEDGED, RESOLVED and ALREADY_RESOLVED give 200. Return 503 (not a 500 or a 404) when app.state.crisis_alerts is missing.
- Caddy (WS-03.6, uncommitted now) routes only `/api/v1/notifications/crisis-alerts/*`. The bare list path `/crisis-alerts` is not public and goes to the orchestrator. Do not promise clinicians an internet-facing list.
- HTTPException keeps the `{"detail": ...}` body under the runtime (http.py:574), so the brief's 404 and 409 bodies hold in the real app. `require_roles` refuses orchestrator obo tokens because their role is `user`.
- Escalation of an already acknowledged episode (WS-13.6) sends a new link whose POST answers 'already acknowledged', so the clinician's click on the higher-level page records nothing. See the WS-13.10 ruling.

**Extra files (declared by this addendum)**

- services/notification-service/src/infrastructure/crisis_alert_repository.py - read-only token lookup for GET (Protocol, Postgres and InMemory)
- tests/realinfra/notification-alert-delivery (optional case) - the Postgres peek must not write and must honour expires_at

**Interfaces**

- provide: `api.crisis_router = APIRouter(prefix='/api/v1/notifications/crisis-alerts', tags=['crisis-alerts'])`
- provide: `render_confirm_page(episode: CrisisEpisode) -> str`; `render_result_page(outcome: AckOutcome) -> str`
- add: `CrisisAlertRepository.peek_ack_token(raw: str, *, now: datetime) -> CrisisEpisode | None` (None for unknown or expired; no writes)
- consume: `request.app.state.crisis_alerts`, `request.app.state.clock` (getattr with a UTC-now default)

## WS-13.F2 (aiosmtplib 5.x) (needs-ruling)

**Stale in the brief**

- There is no brief file (docs/mvp/exec-state/briefs has no WS-13.F2-brief.md). The only spec is plan/W1-next-steps-plan.md:239-242 and tools/build_w1_schedule.py:98-105. Write a brief from this entry before dispatch.
- The plan says 'reinstall D:/tmp/mvp-exec/venv'. In the cloud the shared venv is /home/user/Solace-AI/.venv, and it still has aiosmtplib 3.0.2. Build and test in a separate venv in the scratchpad. The controller updates .venv afterwards, while no lane is running tests.
- The plan says 'adapt any call site that breaks'. None does. The only runtime use is services/notification-service/src/domain/channels.py:312-324, and its keywords and the (dict, str) return of send_message are the same in 5.1.3 (I diffed smtp.py of 3.0.2 against the 5.1.3 wheel). Do not touch channels.py here: WS-13.7 owns it.

**Must know**

- Target 5.1.3 (latest, 2026-09-08). PyPI lists no advisory for 5.1.2 or 5.1.3. PYSEC-2026-2338 is fixed in 5.1.1 and PYSEC-2026-3805 in 5.1.2, so the floor for the pin test is 5.1.2, not just 'major 5'.
- WS-01.F5 has uncommitted edits to requirements.in, both locks and accepted_vulns.yaml in the tree now. Start only after it lands, and compile on top of its locks. Use the exact uv commands in the lock headers plus the constraint-file method in the requirements-dev.in header, so that only aiosmtplib moves. Show the lock delta.
- requirements.in:48 has the comment 'fixes only in 5.x; accepted'. Rewrite it with the pin.
- RED: add `Version(pins['aiosmtplib']) >= Version('5.1.2')` for both locks next to test_mvp_359_312_security_floor (tests/build/test_mvp_005_dependency_lock.py:111). It is red today at 3.0.2. The mvp_359 cases are NOT red for this, because the advisories are accepted until 2027-01-31.
- No test detects a stale acceptance (test_mvp_359 _unaccepted only checks findings), so the two aiosmtplib entries at accepted_vulns.yaml:21-34 must be removed by hand. Run both mvp_359 realinfra cases after removing them.
- start_tls=None in 5.x still means 'upgrade only if the server offers it', so this bump does not close MVP-292 or C-5. WS-13.7 still has to pass start_tls=True explicitly.

**Extra files (declared by this addendum)**

- scripts/ci/accepted_vulns.yaml: remove the PYSEC-2026-2338 and PYSEC-2026-3805 entries (the plan lists only requirements.in and the two locks)
- tests/build/test_mvp_005_dependency_lock.py: the RED floor test

**Existing tests it changes**

- test_d16_local_interpreter_matches_dev_lock (tests/build/test_mvp_005_dependency_lock.py:200) compares the running interpreter with the dev lock, so expect it to be red in .venv until the controller syncs it

**Interfaces**

- Consumes aiosmtplib.SMTP(hostname, port, use_tls, start_tls, timeout); send_message() -> (dict, str). use_tls=True together with start_tls=True raises ValueError in the constructor.

**Proposed ruling:** Run WS-13.F2 as soon as WS-01.F5 is merged, not at the phase-B gate, and pin 5.1.3 with a floor test at 5.1.2 - it touches the same four lock files as F5 and has no other dependency, and it unblocks WS-13.7 early - cost if wrong: one extra lock recompile if a later phase-A task moves the locks.

## WS-13.10 (needs-ruling)

**Stale in the brief**

- Brief says repage_due 'marks the page complete on any delivery'. WS-13.6 says a page with no clinician delivery stays pending, even if the fallback mailbox got it, and `mark_page_complete` sets page_count = GREATEST(page_count, page_seq). A fallback-only re-page would also close an earlier never-delivered page and stop retry_pending_pages. Do: mark complete only on a clinician delivery.
- Step 5 asks to report E2E hop `repage`; tests/e2e has no such hop (only `ack_link`, and the whole suite is still XFAIL at provision_clinician).
- docs/runbooks/ does not exist and WS-04.7 (which creates alerting.md) is still todo. Confirm it landed before linking to it, else the runbook link dangles.

**Must know**

- Race: claim_repage increments pages_requested before delivery, so the episode is at once 'pending' for the 15 s `retry_pending_pages` sweeper. That sweeper can send the same seq while repage_due is still sending, and with the primary-tier rules rather than backup and fallback. `claim()` only dedupes already delivered rows, not in-flight ones. Serialize the two sweeps (one asyncio.Lock in CrisisPager) and add a RED case. Across replicas it stays possible.
- A failed re-page stays pending and is retried by the pending sweeper to the primary tier without the '(re-page N)' note and without using budget. State this in the runbook.
- due_for_repage and claim_repage require status='open', and repage_count is not reset on ESCALATE. See the ruling.
- A cancel between claim and send (shutdown) is recovered only by the pending sweeper; do not remove that path. Register `register_background_task` first (IF-01 form a).
- repage_due must not raise per episode (catch, log alert_ref and error_type, continue) so one bad row cannot starve the rest; still set the unacknowledged gauge at the end. A backup roster with no `is_backup` entry means only the fallback mailbox is paged; say so in the runbook.
- The runbook should say the clinician list route is not reachable through Caddy and that the link token lasts 24 h.
- The real-infra file needs Docker and SOLACE_REQUIRE_REALINFRA=1; the directory and conftest are created by WS-13.4.

**Interfaces**

- provide: `CrisisPager.repage_due() -> int`
- consume: `due_for_repage(*, now, after_seconds, max_repages)`, `claim_repage(alert_id, *, expected_repage_count, now)`, `count_open()`, `mark_page_complete(alert_id, *, page_seq, paged_at)`
- consume: WS-13.8 `run_periodic(name, fn, *, interval_seconds)`, `app.state.background_tasks` dict

**Integrator corrections (these win over the notes above)**

- notif-2's ruling (mark a re-page complete only on a clinician delivery) breaks another hop. With no backup on call, the fallback-only re-page stays pending, and 15 s later retry_pending_pages sends page_seq 2 to the PRIMARY tier as a normal 'action required' page. Under WS-05.8's 30 s override this fails its 'still 1 page 30 s later' cases. The brief's own rule ('any delivery') is also wrong: it closes a first page no clinician ever got. Do: a re-page is complete on a clinician delivery, or on a fallback delivery when page_count >= 1 (an earlier page did reach a clinician). Test both states.
- For the runbook and the clinical packet: when a care-team clinician's mailbox accepts the first page, the primary on-call clinician is never paged for that episode. On-call is used only when the care team is empty or its delivery fails, and re-pages go to the backup and the fallback only. An off-duty assigned clinician can so hide a crisis from the person on duty. IF-09 says this, so do not change it silently. Proposed for D-06: re-page 1 also goes to the non-backup on-call clinicians when the first page went to a care team.
- The two notification scouts disagree. notif-2 wants an ESCALATE on an acknowledged episode to set status back to 'open'. notif-1 says to keep 'acknowledged'. WS-13.6's own F9 test pins 'acknowledged' (list_episodes(statuses=['acknowledged'])). WS-13.4's due_for_repage and claim_repage SQL needs status = 'open', so with the pinned behaviour an unanswered CRITICAL rise is never re-paged.

Decide before WS-13.4 is dispatched. I recommend reopening. Then:
- keep acknowledged_by and acknowledged_at (the ESCALATE recipients and WS-07.8 read them);
- make acknowledge_with_token decide on status only;
- change that one F9 assertion by a named ruling;
- record it for D-06 and X-15.

**Proposed ruling:** (1) Re-page marks the page complete only on a clinician delivery - matches WS-13.6 and keeps clinician retries alive - cost if wrong: extra retries to clinicians while only the fallback mailbox is reachable. (2) An ESCALATE on an acknowledged episode returns it to status 'open' (keeping the history fields) and resets repage_count, implemented in WS-13.6 `decide_episode` or pager with a RED case - otherwise an unanswered CRITICAL rise is never re-paged, is not counted by the unacknowledged gauge, and its link says 'already acknowledged' - cost if wrong: an extra re-page after a rise the clinician already knew about; needs the D-06 clinical record.

## WS-13.11 (ready-with-addenda)

**Stale in the brief**

- Line refs are old: the registry helpers are api.py:92-108 (not 104-128), /channels about 413-433 and /health about 434-448. WS-13.9 will shift them again; edit by symbol name.
- Brief says a relay outage shows in the readiness detail. It does not: EmailChannel.health_check returns `is_available`, a status fixed at construction (channels.py:181, 261-263), with no SMTP probe. Implement as written but claim only 'channel configured', in code and report; delivery alerts are the outage signal.

**Must know**

- main.py will have been rewritten by WS-13.7, 13.8 and 13.10. Register the `channels` check after `notification_service` is composed, with `critical=False`, so a channel problem never takes crisis consumption out of readiness.
- `/health` then reads `app.state.notification_service` and keeps the 503 from `_get_notification_service` (api.py:191) when unset. Delete only the channel registry helper; `_get_template_registry` is still used.
- Do not put a network probe into /health or the readiness check.

**Existing tests it changes**

- services/notification-service/tests/test_api.py TestHealthEndpoint::test_notification_health and TestChannelEndpoints::test_list_channels - un-skipping needs app.state.notification_service in those two fixtures (already in the declared list)

**Interfaces**

- consume: `NotificationService.channel_registry -> ChannelRegistry` (WS-13.7)
- provide: readiness check `channels` returning `(True, 'email')` or `(False, 'email unavailable')`, critical=False

## WS-13.12 (ready-with-addenda)

**Stale in the brief**

- `send_email/send_sms/send_push` take no metadata (service.py:268 onward), yet the brief records kinds api_email/api_sms/api_push from `request.metadata['kind']`. Add a `metadata` keyword to those three (or build NotificationRequest in api.py), and pass it for /send too.
- `test_mvp_314_every_service_route_checks_a_permission` passes before any change (no route uses get_current_service today). It is a guard, not part of the RED evidence.
- Brief line numbers for the role checks and logs predate WS-13.9 and 13.11; current: api.py:264, 304-307, 328-331, 352.

**Must know**

- safety_service domain/escalation.py still POSTs /api/v1/notifications/send with no auth header. It is refused today and stays refused (safety deliberately has no WRITE_NOTIFICATION, D-28); WS-12.9 (todo) deletes it. Do not grant safety the permission to make anything pass.
- Keep the dependency parameter separate from `service: NotificationService` (e.g. `caller: AuthenticatedService`). Also update the `except ImportError` stub block in api.py for the new names; a stub must deny, never allow.
- Take the 502 `request_id` from `request.state.request_id` (None in a bare app), not the raw X-Request-ID header: the runtime replaces PHI-like inbound ids and echoing the header bypasses that. Never put `result.error_message` in the body.
- A failure in claim or record_attempt after a successful send must not turn into a 500 or 502 (the caller would resend). Log error_type only and keep the 202.
- Zero-success includes template errors and no targets (previously 202 'failed'); partial success stays 202. /templates routes keep get_current_user.
- Delivery records for API sends: recipient_hash None, no title or subject, no body, no address. `error_code` is a class name only.
- The log test patches EmailChannel.send, so it does not cover channels.py logging. Confirm WS-13.7 removed `recipient=` from the logs at channels.py:231-239.

**Existing tests it changes**

- services/notification-service/tests/test_api.py TestValidationEndpoints /send and /email cases once un-skipped need the get_current_service override with service:write:notification (in declared list)
- services/notification-service/tests/test_service.py only if the new metadata keyword is not defaulted - default it to None

**Interfaces**

- consume: `require_service_permission(ServicePermission.WRITE_NOTIFICATION.value)` (middleware.py:537; `get_current_service` override flows through)
- provide: `NotificationService.__init__(template_registry, channel_registry, *, deliveries: DeliveryRepository | None = None)`
- provide: `send_email|send_sms|send_push(..., metadata: dict[str, Any] | None = None)`
- provide: `_create_notification_service(settings, *, environment, deliveries=None)`

## WS-13.13 (ready-with-addenda)

**Stale in the brief**

- Header says it depends on WS-13.6 and 05.7. The ledger Ruling of 2026-11-24T07:03:43 (preflight R-10) also requires WS-10.3 and WS-12.8 done first; both are todo. 05.7 is done; 13.6 and 13.7 (whose `Categories: ` body line the test parses) are not. WS-13.8 then waits on this task, so 13.9 to 13.12 all sit behind it.
- The assessment event class is `SafetyAssessmentEvent` (event_type safety.assessment.completed), not '...CompletedEvent'; match on `event.event_type`.

**Must know**

- `CrisisSignal.from_*` returns None below HIGH, so the monitor path must extract categories itself and filter to `solace_clinical.CATEGORIES`. Never pass raw `trigger_indicators` or `evidence` to monitor or logs: diagnosis currently puts message text there (diagnosis_service domain/service.py, about line 324).
- Escalation priority is LOW/MEDIUM/HIGH/CRITICAL. `level_rank` raises on 'MEDIUM', so map with `CrisisLevel.from_string` (MEDIUM becomes ELEVATED) before calling monitor. LOW and MEDIUM escalations go to monitor; NONE and LOW crisis or assessment events return.
- `use_enum_values=True`: crisis_level and risk_level arrive as strings.
- A HIGH or CRITICAL event must page even when no category survives filtering. Let unexpected exceptions propagate (no try/except swallow) so WS-13.8's plane retries and dead-letters them.
- Leave the legacy SafetyEventConsumer untouched, and keep any new solace_events import inside consumers.py's existing strict import guard.

**Interfaces**

- provide: `async def handle_safety_event(event: BaseEvent, *, pager: CrisisPager, monitor: Callable[..., Awaitable[None]]) -> None`
- call: `monitor(user_id=..., level=..., categories=..., correlation_id=event.metadata.correlation_id)` (matches RiskDigest.record(*, user_id, level: str, categories: Sequence[str], correlation_id))
- consume: `CrisisSignal.from_crisis_event/from_escalation_event/from_assessment_event`, `CrisisPager.handle_detection(signal) -> PageOutcome`

**Controller addendum 2026-12-23 (after WS-13.7)**

- The Categories parser must accept `not classified (open the patient record)` next to `none reported`; neither is a category code.

## WS-14.5 (ready-with-addenda)

**Stale in the brief**

- Brief says mapping DuplicateEntityError to EMAIL_EXISTS is existing behaviour. create_user has no such branch (domain/service.py create_user ends in one `except Exception` returning CREATE_FAILED with str(e)). Add an explicit `except DuplicateEntityError` before it, returning the fixed text 'Email already registered'.
- Brief lists only the 8 FIXED except paths. The same module also leaks str(e) from resend_verification_email (which returns (None, str(e))), record_login_attempt and get_on_call_clinicians, and passes email= in four _send_verification_email logs and in initial/verification_email_failed. Fix all of them to error_type and user_id only.

**Must know**

- The log RED will stay red after a correct implementation unless services/user-service/tests/fixtures.py:56-60 also stops logging email=user.email (InMemoryUserRepository.save 'user_saved'; capture_logs sees debug). fixtures.py is already a declared file.
- postgres_repository.py:96 'user_saved_postgres' logs email=user.email; remove it. DuplicateEntityError text holds the email, so never log str(e).
- update_preferences: wrap the whole read, create and update in acting_as_user(user_id), not only the existence check. _prefs_repo.update also runs outside it today and user_preferences is FORCE RLS. This needs its own RED (handoffs.md:63).
- save_with_preferences: enter acting_as_user BEFORE ConnectionPoolManager.transaction('default'), because the RLS setting is read at acquire (progress.md:44).
- InMemory save_with_preferences must remove the user from both _users and _users_by_email on a preferences failure.
- `except ValueError` in update_user and update_preferences returns str(e). pydantic ValidationError is a ValueError and can carry input, so the api.py routes must send fixed text for every code.

**Existing tests it changes**

- None expected. The only detail assertion, test_api.py:~191 'already registered', is on the register route in api_auth.py.

**Interfaces**

- UserRepository.save_with_preferences(user: User, preferences: UserPreferences, *, preferences_repository: UserPreferencesRepository) -> User
- USER_INSERT_SQL, PREFERENCES_INSERT_SQL ({schema} placeholder)
- Fixed messages: 'Registration failed','Profile update failed','Account deletion failed','Password change failed','Email verification failed','Preferences update failed','Consent could not be recorded','On-call update failed'

## WS-14.6 (needs-ruling)

**Stale in the brief**

- Brief says the bootstrap initialises service auth (WS-04.6). WS-04.6 is todo (waits on 06.8), and its brief (line 97) builds a ServiceTokenManager but never calls initialize_service_auth(). service_auth_headers() (service_auth.py:686-710) then raises RuntimeError, which _send_verification_email swallows, so no email is sent. The unit RED mocks service_auth_headers and cannot catch this.
- Brief assumes notification accepts the service token. POST /api/v1/notifications/email (notification api.py:297-305) depends on get_current_user, which answers 401 to a non-obo service token. It is fixed only by WS-13.12 (todo), so live delivery fails until then. The mocked unit test still passes.
- SERVICE_NOTIFICATION_SERVICE_URL is already in compose (docker-compose.yml:76) and USER_SERVICE_FRONTEND_URL in compose and env-contract. The legacy USER_SERVICE_NOTIFICATION_SERVICE_URL (compose:375, contract:604) stays for WS-03 and becomes unread.

**Must know**

- The specified link '?user_id=..&token=..' is corrupted in the plain-text email part: notification domain/templates.py:110-113 uses Environment(autoescape=True) for the body too, so '&' renders as '&amp;' (verified with jinja). The WS-05 make_user mailpit path (e2e.py:~890) then raises KeyError 'token', and users copying the text link get a broken one. The fix is to autoescape only html_template, in a notification file outside this task.
- validate_for_environment(SPEC.environment) must also be strict when the bare ENVIRONMENT is strict: use identity_wiring._is_strict, not the argument alone.
- verify_email sets status=ACTIVE unconditionally today. With the token flow, activate only from PENDING_VERIFICATION so a link cannot reactivate a suspended or inactive account.
- account_tokens has no RLS and rows survive soft delete (the FK cascade does not fire). A consumed token for a deleted user must end as INVALID_TOKEN.
- Until WS-13.12, notification returns 202 even when delivery failed, so 'verification_email_sent' is not proof of delivery.
- ServiceIntegrationSettings needs validation_alias plus populate_by_name: tests/realinfra/.../test_mvp_034_registration_schema.py:21 passes notification_service_url= by keyword.

**Extra files (declared by this addendum)**

- services/user-service/src/main.py also calls initialize_service_auth (under the proposed ruling; main.py is already declared)
- services/notification-service/src/domain/templates.py plus a test: autoescape HTML only (or give it to WS-13.12)

**Existing tests it changes**

- services/user-service/tests/test_service.py: test_create_user_success (:111), test_verify_email_success (:281), test_verify_email_already_verified (:326), already listed in the brief
- services/user-service/tests/test_resend_verification.py::test_resend_by_email_regenerates_and_sends_for_unverified

**Interfaces**

- AccountTokenRepository.issue(user_id, purpose, ttl) -> str; consume(token, purpose, *, user_id=None) -> UUID|None; revoke(user_id, purpose) -> int; delete_for_user(user_id) -> int
- UserService(..., account_token_repository=None, http_client_factory=None)
- UserService.verify_email(user_id: UUID | None, token: str)
- ServiceIntegrationSettings.validate_for_environment(environment: str) -> None
- Consumes service_auth_headers('notification-service'), which needs initialize_service_auth(service_settings=ServiceAuthSettings(service_name='user-service'))

**Integrator corrections (these win over the notes above)**

- 1. Do not edit services/notification-service/src/domain/templates.py here or in WS-13.12. WS-13.7 already declares the fix (_text_env with autoescape=False, _html_env with True) and tests it. Make the live email proof wait for WS-13.7 and WS-13.12.
2. Do not call initialize_service_auth in user main.py. WS-04.6 is phase A and will do it. A second call replaces the module singleton (service_auth.py:652-654), so runtime.service_tokens would be a different manager.

**Proposed ruling:** Drop the WS-04.6 dependency: build_user_service_state calls initialize_service_auth(service_name='user-service'), fatal in strict and a warning in dev/test (the adoption tests may lack AUTH_SECRET_KEY), and add the templates.py HTML-only autoescape fix to this task or WS-13.12 - 14.6 is on the path to 14.9 and the crisis E2E, and without both the email is never sent or its link is broken - cost if wrong: WS-04.6 initialises a second time (harmless) and one notification line moves lanes.

## WS-14.7 (blocked)

**Stale in the brief**

- W1-next-steps-plan.md:273 (R-24) says '14.7 first in lane U (it has no deps)'. The brief depends on WS-04.6, and bootstrap.py:386 still does not call install_rate_limiting. Deleting _register_rate_limiting now leaves user-service login and resend with NO limiter. Do not dispatch before WS-04.6 (todo, behind WS-06.8).
- The RED's second test (exactly one limiter) passes today, since only the private one is mounted. Only test 1 is red before the change.

**Must know**

- Until this lands, login still fails open on a Redis outage (WS-07.7 report, hand-off 1). Run it immediately after WS-04.6, which also makes the two limiters stack.
- Verify after the change that the runtime limiter classifies /api/v1/auth/login and /api/v1/auth/resend-verification as auth routes (rate_limit.py:89-92), sits inside CORS and uses runtime.redis (handoffs.md:85). Add a non-test-environment assertion, because install_rate_limiting mounts nothing when ENVIRONMENT starts with 'test'.
- Remove the now-unused `Request` import in main.py and keep `_is_strict` (still used by the lifespan).

**Existing tests it changes**

- services/user-service/tests/test_rate_limiting.py imports the removed functions; the brief deletes it (auth-resend bucket coverage is in tests/solace_security/test_mvp_101_install_rate_limiting.py)

**Interfaces**

- Consumes solace_security.rate_limit.install_rate_limiting(app, spec, *, force=False, redis_client=None), installed by create_service_app after WS-04.6

**Integrator corrections (these win over the notes above)**

- Do not add the guard to user-service either. It would make WS-14.7's second RED case (exactly one limiter) green before its change, and it leaves dead code. Run WS-14.7 straight after WS-04.6. Its real dependencies (14.3, 04.6, 07.7) are all phase A, and it only deletes code in user main.py. The two limiters then overlap only between those two landings.

The scout says that RED case passes today. That is true only before WS-04.6. In the right order it is really red.
- The reason is right (user-service's private limiter ignores RATE_LIMIT_OVERRIDES_JSON), but it need not wait for phase B. If WS-14.7 follows WS-04.6 directly, 05.22 can stay at the end of phase A.

## WS-14.8 (ready-with-addenda)

**Stale in the brief**

- Starts only after WS-14.5 and after WS-14.4 (in progress; users.is_backup is uncommitted in slot 012).
- R-14-12 names only safety as a caller of /users/on-call-clinicians. notification consumers.py:591 calls it too. Both already get 401 today (service token or none against a user-JWT route), so ADMIN-only adds no regression. WS-13.5 moves notification and WS-12.9 deletes the safety registry. No action here.

**Must know**

- get_on_call_roster and get_care_team must NOT copy get_on_call_clinicians' `except: return []` (domain/service.py:~1030). An empty list reads as 'nobody on call'; let DB errors become 5xx. A failed consent read must never drop the clinicians list (null the contact fields or fail loudly).
- get_care_team runs from a service call with no RLS user: read consent inside acting_as_user(user_id). Do not use get_by_user_id on Postgres, because the integer `version` column is mapped into ConsentRecord.version: str. has_active_consent selects only `granted`, as the brief says.
- require_roles uses solace_security's verifier, not api_deps. The blacklist key 'token_blacklist:' matches, so logout still revokes. It needs AUTH_SECRET_KEY (compose sets it).
- The existing test_api on-call test issues tokens from state.jwt_service, and user-service tests set no AUTH_SECRET_KEY. Patch solace_security.middleware._get_jwt_manager (as the new test does) with the same secret, issuer and audience, or the route returns 500.
- set_on_call_flags must clear is_backup when on_call=False. The in-memory version must also set user.is_on_call. PostgresUserRepository.update does not write is_backup, so only this method does.
- Admin routes: AuthenticatedUser.user_id is a str, so convert to UUID. assign_patient takes requesting_role='admin'.

**Existing tests it changes**

- services/user-service/tests/test_api.py::TestOnCallCliniciansRouting::test_on_call_clinicians_route_not_shadowed (:396, a user token now gets 403)

**Interfaces**

- GET /api/v1/internal/clinicians/on-call -> {clinicians:[{user_id,display_name,email,phone_e164,role,is_backup}]}
- GET /api/v1/internal/users/{user_id}/care-team -> {user_id,display_name,contact_email,contact_phone_e164,crisis_contact_consent,clinicians} or 404 USER_NOT_FOUND
- PUT /api/v1/admin/clinicians/{user_id}/on-call {on_call,backup} -> 204/404/400; POST /api/v1/admin/assignments {clinician_id,user_id} -> 201/404
- get_on_call_roster() -> list[ClinicianContact]; get_care_team(user_id) -> CareTeam|None; set_on_call_status(user_id, is_on_call, *, backup=False)
- UserRepository.list_on_call_roster/list_care_team/set_on_call_flags; ConsentRepository.has_active_consent; ConsentType.CRISIS_CONTACT

**Integrator corrections (these win over the notes above)**

- The briefs contradict each other: WS-14.8 returns {"code": "USER_NOT_FOUND"} and WS-13.5's test uses {"detail": "USER_NOT_FOUND"}. Accepting both in the client is not enough, because the care-team-unknown-user contract file fixes one shape and WS-14.12 verifies it. Use {"code": ...} in the contract, since the provider brief states it.

## WS-14.9 (blocked)

**Stale in the brief**

- Waits on WS-14.6 (AccountTokenRepository) and WS-14.8.
- The brief's real-PG test runs `python -m scripts.provision_clinician` with cwd=REPO. cwd comes before PYTHONPATH, so `import src` resolves to the repo's src/__init__.py and `src.domain` is not found (verified with find_spec). Use cwd=REPO/'services'/'user-service' in the test (the container is fine: /app/src is merged).
- Brief says logs go to stderr through the PHI sanitizer. configure_service_logging (runtime/logging.py) writes to stdout, so it cannot be reused. The CLI needs its own stderr structlog and stdlib setup with the sanitizer.

**Must know**

- stdout must be exactly two lines. Default structlog prints to stdout (UserService init and pool logs), and redirect_stdout does not capture the default PrintLogger. Configure stderr logging before importing or using services, and print the two lines last. Test with a real subprocess.
- The CLI must apply allow_special_use_tlds(...) from UserServiceSettings as main.py does, or confirm that User.email (regex validator, entities.py:82) and the login EmailStr accept the e2e @test.invalid address.
- Validate the password policy BEFORE consume(), or a weak password burns the one-time link. PasswordPolicy(require_special=False).validate_password returns (ok, msg). complete_account_setup must refuse deleted or non-privileged users and never log the token.
- Check that the --assign patient exists BEFORE creating the account. A failure after save (flags or token) leaves an account that a rerun rejects with exit 3 and no link reissue. Put the recovery steps in the runbook (admin on-call endpoint; no reissue path exists).
- The strict gate in the brief reads only ENVIRONMENT. Also honour USER_SERVICE_ENV (_is_strict).
- Landing the CLI turns the 8 XFAIL crisis entries in tests/e2e/expected_failures.yaml into failures, because hop and cause are pinned. Update the manifest to the newly observed hop in the same checkpoint or with WS-05.8 (handoffs.md:68). The account-setup and login calls are inside the provision_clinician hop (e2e.py:908-936).

**Extra files (declared by this addendum)**

- tests/e2e/expected_failures.yaml: re-pin the 8 entries (owner WS-05.8, todo)

**Existing tests it changes**

- The 8 tests in tests/e2e/test_crisis_alert_e2e.py (dev profile): the pinned cause 'No module named scripts.provision_clinician' disappears

**Interfaces**

- python -m scripts.provision_clinician --email --display-name --phone [--on-call] [--backup] [--role CLINICIAN|ADMIN] [--assign USER_ID] -> 'user_id=<uuid>' and 'set_password_url=<url>?token=..'; exit 0/1/2/3
- POST /api/v1/users/account-setup {token,new_password} -> 204 | 400 {code:'INVALID_TOKEN'}
- UserService.provision_privileged_account(*, email, display_name, phone_e164, role, on_call=False, backup=False) -> ProvisionResult; complete_account_setup(token, new_password_hash) -> PasswordChangeResult
- main(argv=None, *, service_factory=None, configure_logging=False) -> int; provision(args, service, *, frontend_url) -> tuple[UUID,str]

## WS-12.3 (integrator note)

- The counts are already stale. The working tree now has 411 positives and 162 negatives (5 LOW, 24 ELEVATED, 223 HIGH, 159 CRITICAL), against 399/154 in the notes and 233/89 in the ledger. No test or brief should pin a number, except 'at least 200'. The floor filter gives 406 today, not 394.

## WS-13.F2 (integrator note)

- Confirmed: only requirements.in:48 and one line in each lock pin aiosmtplib, and accepted_vulns.yaml holds two entries. The shared .venv also has a pending sync for WS-01.F5 (orjson, filelock). Until it is done, test_d16_local_interpreter_matches_dev_lock is red for a reason that is not this task's. Sync once, after both lock tasks, with no lane running pytest.

## WS-01.F5 (integrator note)

- Confirmed: only requirements.in:48 and one line in each lock pin aiosmtplib, and accepted_vulns.yaml holds two entries. The shared .venv also has a pending sync for WS-01.F5 (orjson, filelock). Until it is done, test_d16_local_interpreter_matches_dev_lock is red for a reason that is not this task's. Sync once, after both lock tasks, with no lane running pytest.
