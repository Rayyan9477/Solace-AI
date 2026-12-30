# Contract tests (IF-20, MVP-357)

These files pin what one service sends to another, so a renamed field, a changed enum case, a wrong
status or a free-text value fails in-process, without containers. The framework is
`solace_testing.contracts` (WS-05.7). `contract.schema.json` describes both file kinds, and
`test_event_contract_files.py` holds every file here to it.

## Layout

| Kind | Path | Model |
|---|---|---|
| REST | `tests/contracts/<consumer>__<provider>/<interaction>.json` | `ContractFile` |
| Event | `tests/contracts/events/<producer>__<consumer>/<event_type>.json` | `EventContract` |

The directory names the pair with the short service names (`orchestrator__safety`); a `-service` suffix in
the file's own fields is ignored when the loader checks that the file sits in its pair's directory.

A REST file is `{consumer, provider, interaction, request: {method, path, headers_required, body_example,
path_example, query_example}, response: {status, body_schema}}`. `body_schema` is a JSON Schema (draft
2020-12).

- `path` may hold `{name}` placeholders, and never a query string. Each placeholder needs a value in
  `path_example`, or failing that in `body_example` (for a route that also carries the id in its body). The
  loader refuses a placeholder with no value, and a `path_example` key that names no placeholder.
- `body_example` is the JSON body. Leave it null for a body-less GET or DELETE: the provider check then sends
  no body, and the consumer check reads no body. A route whose body is a JSON array (`/batch`) takes a non-empty
  list of objects: the consumer then sends an array whose items each have every key that all example items have,
  with the JSON type of the first one.
- `query_example` holds the query parameters. The provider check sends them, and the consumer must send every
  key with a non-empty value. Extra query keys are allowed.
- On the consumer side a placeholder matches any one non-empty segment, so the consumer may use its own ids.
  On the provider side the path is filled from `path_example`, so the provider test seeds those synthetic ids.

Example (the IF-08 care-team lookup, WS-13.5):

```json
{"consumer": "notification", "provider": "user", "interaction": "care-team",
 "request": {"method": "GET", "path": "/api/v1/internal/users/{user_id}/care-team",
             "headers_required": ["Authorization"], "body_example": null,
             "path_example": {"user_id": "00000000-0000-4000-a000-000000000001"}},
 "response": {"status": 200, "body_schema": {"type": "object"}}}
```

The orchestrator history read (WS-05.10) puts `session_id` in `path_example` and `thread_id` in
`query_example`. A concrete path with no placeholder also works; the consumer must then send exactly that
path. A provider test that seeds records from the example ids reads them from `path_example`, `query_example`
and `body_example`, not only from the path.

An event file is `{consumer, producer, event_type, example, rules}`. `example` is a real
`BaseEvent.to_dict()` output of the `solace_events.schemas.EVENT_REGISTRY` class for `event_type`, built with
synthetic ids only. `rules` maps a dotted path (`metadata.source_service`, or `risk_factors[*].evidence` to
iterate a list) to one rule:

- `categories`: the value, or every item of a list, is a code in `solace_clinical.CATEGORIES`;
- `uuid`: the value is a UUID string in the canonical hyphenated form (bare hex, braces and `urn:uuid:` are
  refused, though pydantic's UUID type accepts them);
- `equals:<json literal>`: the value equals the literal, JSON type included (`equals:true` rejects `1`);
- `escalation_reason`: the value is `unspecified` or `solace_clinical.parse_escalation_reason` accepts it
  (the IF-06 form `auto|manual:<LEVEL>[:codes]`, crisis-review F10).

## Who writes what

- The consumer workstream writes `tests/contracts/<consumer>__<provider>/`: WS-10 writes
  `orchestrator__safety`, WS-11 the other `orchestrator__*` directories, and WS-13 `notification__user`.
- WS-05 writes `tests/contracts/events/**`, `client__orchestrator/` and, at WS-15's request, `therapy__memory/`.
- A provider never edits a consumer's file to get green: it fixes its code, or it raises the mismatch with the
  file's owner as a ledger Ruling.
- `test_contract_coverage.py` is the coverage guard: it fails a pair with no contract file or no provider check (a real
  call in the provider's suite with the pair's name in a string), and lists the expected pairs. A pair that is still open
  has an entry in `expected_failures.yaml`; the task that closes the hop moves or removes that entry.

## Who verifies what

- Providers call `verify_provider(app, contracts_dir, *, auth_headers)` in their own suites. It is synchronous
  (it runs the real FastAPI app through `httpx.ASGITransport` in a private loop on a worker thread, so it also
  works inside async tests), fills `{name}` placeholders from `path_example` (then `body_example`), sends
  `query_example` as the query string, calls `auth_headers(consumer)` for the request headers, and raises
  `AssertionError` listing every status and JSON-Schema mismatch. A directory
  with no contract file fails. Because the app runs on that private loop, give it in-memory fakes, never
  objects bound to the test's own loop (an asyncpg pool, for example).
- Consumers call `assert_request_matches(contract, request)` on the request they build; `contract` may be the
  raw `json.loads` dict and `request` an `httpx.Request` or a mapping (`method`, `path` or `url`, `params`,
  `headers`, `json`).
- Producers call `verify_event_producer(contract, produced)` on their real event; it returns the list of errors
  (`[]` when the event satisfies the contract).
- Consumers call `await verify_event_consumer(contract, handler)` with their real handler and assert its effects.

Every message names a path, key, header or rule, never the offending value, so a failing contract cannot copy
message text or PHI into a test log.

## The crisis chain (W1)

`events/` pins the IF-06 crisis chain into notification-service: `safety.crisis.detected` from the
orchestrator, safety, therapy and diagnosis services, and `safety.escalation.triggered` and
`safety.assessment.completed` from safety-service. Each crisis contract requires category codes in
`trigger_indicators`, `escalation_action = "page_on_call"`, `requires_human_review = true`, the producer in
`metadata.source_service`, and UUIDs in `metadata.correlation_id` (the turn id) and `user_id`.

## The erasure chain (W3)

`events/` also pins the IF-16 erasure fan-out (D-24): `user.deleted` from user-service into each service that holds data
of a user (`user__<svc>/`), and each service's `user.erasure.completed` back into user-service (`<svc>__user/`). They are
`orchestrator-service`, `safety-service`, `therapy-service`, `diagnosis-service`, `memory-service`,
`personality-service`, `notification-service` and `analytics-service`. The last one has no PHI store (D-18): it holds
only event rows, above all dead letters that name a user (WS-18.F2), so its example has no store but `event_tables`.
The deletion carries the erasure request id in `metadata.correlation_id`. A completion repeats it there and in
`erasure_request_id`, names its service in `service_name` and `metadata.source_service`, names the deletion's
event id in `metadata.causation_id`, and counts per store in `stores`. `solace.users` keeps events for days and
the user id stays in them, so both carry ids and counts only. user-service verifies its event in its own suite,
and each of these services verifies its completion; `expected_failures.yaml` lists the services that do not yet.

No rule names the stores, so a completion test also asserts `set(report.stores) == set(contract.example["stores"])` in
the same file; `test_contract_coverage.py` refuses a check without it. A task that adds, renames or drops an erasure store
edits the example and `ERASURE_STORES` in `test_event_contract_files.py` in the same change.

## Running

```bash
export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
.venv/bin/python -m pytest tests/contracts -o "addopts=" -p no:logging -q
```
