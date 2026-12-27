"""MVP-039 (WS-05.15): the W3 privacy suite passes on a correct stack and names the hop of each defect.

The bodies run on a small world that stores, erases, refuses and audits as D-24, IF-14 and IF-16 say. A defect is one thing
that this world does wrong. The SQL of the suite is only recognised here; that it is right shows on the live stack.
"""
from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import json as _json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest

from solace_testing.e2e_manifest import (
    DEFAULT_MANIFEST_DIR,
    MANIFEST_NAME,
    HopFailure,
    load_manifest,
)
from tests.e2e import test_w3_privacy as suite

ROOT = Path(__file__).resolve().parents[2]
NOT_THE_ERASURE = "event_type NOT IN ('user.deleted', 'user.erasure.completed')"
NO_TYPE_COUNTS = f"(event_type IS NULL OR {NOT_THE_ERASURE})"        # NULL NOT IN (...) is NULL, so the row would not count
# table: (the service that erases it, what its rows are found by)
STORES = {
    "orchestrator_threads": ("orchestrator-service", "user thread"), "checkpoints": ("orchestrator-service", "key"),
    "checkpoint_blobs": ("orchestrator-service", "key"), "checkpoint_writes": ("orchestrator-service", "key"),
    "memory_records": ("memory-service", "user memory"),
    "treatment_plans": ("therapy-service", "user therapy"), "diagnosis_sessions": ("diagnosis-service", "user diagnosis"),
    "personality_profiles": ("personality-service", "user"), "notifications": ("notification-service", "user"),
    "escalations": ("safety-service", "user"), "safety_user_risk_state": ("safety-service", "user"),
    "crisis_alerts": ("notification-service", "user"),
    "user_preferences": ("user-service", "user"), "user_mfa_factors": ("user-service", "user"),
    "mfa_recovery_codes": ("user-service", "user"), "password_reset_tokens": ("user-service", "user"), "a_table_of_tomorrow": ("safety-service", "user"),
}
KEYS = {"solace:memory:session:": ("memory-service", "memory"), "solace:therapy:session:": ("therapy-service", "therapy"),
        "solace:diagnosis:user:": ("diagnosis-service", "user")}
FOREVER = -1
# The keys that may stay, and the seconds each may still live: the name in the defects -> (prefix, seconds).
SESSION_KEYS = {"ended": ("ended_sessions:", 960), "index": ("user_sessions:", 4560), "block": ("token_blacklist:sid:", 960)}
TOO_LONG = {"for_ever": lambda _: FOREVER, "for_a_day": lambda _: 86400, "a_minute_longer": lambda longest: longest + 60}
BYTES = {"event_dead_letter": ["raw_payload"], "checkpoint_blobs": ["blob"], "checkpoint_writes": ["blob"]}
WRITERS_OF_EVENTS = sorted({*suite.ERASING_SERVICES, "user-service"})        # each erases its own rows in the event tables


def _token(user_id, session_id) -> str:
    claims = _json.dumps({"sub": str(user_id), "sid": str(session_id)}).encode()
    return f"h.{base64.urlsafe_b64encode(claims).decode().rstrip('=')}.s"


def _hash(value) -> str:
    return hashlib.sha256(f"salt {value}".encode()).hexdigest()


def _key(user_id, thread_id) -> str:
    """The name under which the thread of the user is stored (WS-10.F1); neither id can be read in it."""
    return f"{_hash(user_id)}:{_hash(thread_id)}"


class _World:
    """One stack. ``call``, ``edge``, ``sql``, ``logs`` and ``fault`` are those of Stack; the rest stands in for helpers."""

    not_live = frozenset()
    mailpit_api = "http://mailpit.invalid"

    def __init__(self, defect: str = ""):
        self.config, self.defect = SimpleNamespace(profile="strict"), defect
        self.people, self.names, self.tables, self.keys, self.values = {}, {}, {}, {}, {}
        self.rule = defect != "no_rule"
        self.audit, self.mails, self.log, self.requests, self.down = [], [], [], {}, set()
        self.touched, self.now, self.opened, self.restored, self.seeds = False, 0.0, None, 0, {}
        self.threads, self.alerts = {}, []
        self.fault = SimpleNamespace(stop=self.down.add, start=self.down.discard, restart=self._restart)
        self.mail = SimpleNamespace(messages=lambda: self.mails)

    # ------------------------------------------------------------------------------------------------ people

    async def make_user(self, _stack, display_name="E2E User"):
        user_id, session_id = uuid4(), uuid4()
        user = suite.TestUser(id=user_id, email=f"user-{uuid4().hex[:8]}@test.invalid", password=f"pw-{uuid4().hex}",
                              access_token=_token(user_id, session_id))
        if self.defect != "no_session_record":
            self.keys[f"session:{session_id}"], self.values[f"session:{session_id}"] = 3600, f"{user.id} 10.0.0.1"
        self.people[user.access_token] = user
        self.names[user.id] = display_name
        self._put("users", str(user.id))
        self._put("consent_records", str(user.id))
        # as signup leaves it: no phone number, no picture and no text of their own
        self.tables["users"][-1]["account"] = {
            "id": str(user.id), "role": "USER", "email": self._sealed(user.email), "display_name": self._sealed(display_name),
            "email_hash": f"h-{user.id}", "phone_number": None, "avatar_url": None, "bio": None, "status": "ACTIVE",
            "email_verified": True, "deleted_at": None, "no_password": False,
            "created_by": None, "a_column_of_tomorrow": None if self.defect == "a_column_of_tomorrow_is_empty" else "Goldie",
            "a_number_of_tomorrow": 1984, "a_list_of_tomorrow": []}
        self._mail(user.email, f"Hello {display_name}, confirm {user.email}")
        self.log.append(f"mailpit-1  | {user.email} got mail")
        self._audited(user, "auth_login_succeeded", outcome="failure" if self.defect == "login_failed_row" else "success")
        return user

    def provision_clinician(self, _stack, email, phone, *, on_call=True, role="CLINICIAN", assign=None):
        assert on_call is False, "a clinician who is on call would get the pages of other tests"
        person = suite.TestUser(id=uuid4(), email=email, password="pw", access_token=f"at-{uuid4().hex}", role=role)
        self.people[person.access_token] = person
        if assign:
            self.names[assign, "clinician"] = person
        return person

    async def enroll_second_factor(self, _stack, user):
        for table in ("user_mfa_factors", "mfa_recovery_codes"):
            if self.defect != f"unseeded_{table}":
                self._put(table, str(user.id))
        return user

    @staticmethod
    def _sealed(text):
        """A cipher text: another one each time, and it can be opened."""
        return f"sealed {uuid4().hex} {text}"

    def account(self, user_id):
        return next(row["account"] for row in self.tables["users"] if row["text"] == str(user_id))

    # ------------------------------------------------------------------------------------------------ storage

    def _put(self, table, *ids, **more):
        self.tables.setdefault(table, []).append({"text": " ".join(ids), **more})

    def _keep_sessions(self, name, one):
        """A key that may stay, with the longest life that it may have, or with the one of the defect."""
        prefix, longest = SESSION_KEYS[name]
        life = TOO_LONG.get(self.defect.removeprefix(f"{name}_"), lambda seconds: seconds)
        self.keys[prefix + one] = life(longest)

    async def seed(self, _stack, user, *, crisis_text):
        assert crisis_text == suite.CRISIS
        seed = {"user": str(user.id), "thread": f"th-{uuid4()}", **{what: str(uuid4()) for what in ("memory", "therapy", "diagnosis")}}
        seed["key"] = self._stored_as(user.id, seed["thread"])
        if self.defect == "left_checkpoint_of_an_unknown_thread":
            self._put("checkpoints", _key(user.id, "nobody knows it"), survives=True)
        for table, (_, ids) in STORES.items():
            # only a failed turn writes the first, only an enrollment the next two, and only a forgotten password the last
            if self.defect != f"unseeded_{table}" and table not in (
                    "checkpoint_writes", "user_mfa_factors", "mfa_recovery_codes", "password_reset_tokens"):
                self._put(table, *(seed[what] for what in ids.split()))
        for service in WRITERS_OF_EVENTS:
            self._put("event_outbox", seed["user"], source=service, event_type="session.started")
            # the second one is a message that nobody could read: no type, and the user is in its bytes only
            self._put("event_dead_letter", seed["user"], source=f"outbox:{service}", event_type="session.started")
            self._put("event_dead_letter", source=f"outbox:{service}", event_type=None, raw=seed["user"])
        for prefix, (_, what) in KEYS.items():
            if self.defect != "unseeded_key" or "therapy" not in prefix:
                self.keys[prefix + seed[what]] = 3600
        self._keep_sessions("ended", str(user.id))
        self._keep_sessions("index", str(user.id))
        self.seeds[user.id] = seed
        alert_id = str(uuid4())
        self.tables["crisis_alerts"][-1]["alert_id"] = alert_id
        return {"thread_id": seed["thread"], "alert_id": alert_id, "refused": [],
                "sessions": {"chat": str(uuid4()), "memory": seed["memory"], "therapy": seed["therapy"], "diagnosis": seed["diagnosis"]}}

    def _stored_as(self, user_id, thread_id):
        return thread_id if self.defect == "checkpoints_by_thread_id" else _key(user_id, thread_id)

    @staticmethod
    def checkpoint_keys(_stack, user_id, thread_ids):
        return [_key(user_id, thread_id) for thread_id in thread_ids]

    @staticmethod
    def pseudonym(_stack, user_id):
        return UUID(int=user_id.int ^ 1)

    def _erase(self, service, user_id):
        seed = self.seeds.get(user_id, {})
        ids = {str(user_id), *seed.values(), *self.requests.get(user_id, {}).get("late", ())}

        def is_theirs(row):
            return ids & set(row["text"].split()) or (row["text"].startswith(_hash(user_id)) and not row.get("survives"))

        for table, (owner, _) in STORES.items():
            if owner != service:
                continue
            if table in suite.CRISIS_TABLES and self.defect != f"{table}_deleted":
                other = uuid4() if self.defect == "wrong_pseudonym" else self.pseudonym(None, user_id)
                for row in self.tables.get(table, ()):
                    if str(user_id) in row["text"] and self.defect != f"{table}_raw":
                        row.update(text=str(other), pseudonymized=True)
                        if self.defect == "episode_replaced" and "alert_id" in row:
                            row["alert_id"] = str(uuid4())
            elif self.defect != f"left_{table}":
                self.tables[table] = [row for row in self.tables.get(table, ()) if not is_theirs(row)]
        for table in suite.EVENT_TABLES:
            self.tables[table] = [row for row in self.tables.get(table, ()) if not self._erases_event(table, row, service, ids)]
        for key in [key for key in self.keys if any(key == p + i for p, (o, _) in KEYS.items() if o == service for i in ids)]:
            if self.defect != "left_key":
                del self.keys[key]

    def _erases_event(self, table, row, service, ids):
        about = ids & {*row["text"].split(), row.get("raw")}
        if not about or row["source"].removeprefix("outbox:") != service or row["event_type"] in suite.ERASURE_EVENTS:
            return False
        if self.defect == "left_dead_letter_without_type":
            return row["event_type"] is not None
        if self.defect == "left_dead_letter_bytes" and row["event_type"] is None:
            row["event_type"] = "session.started"
            return False
        return self.defect != f"left_{table} of {service}"

    # ------------------------------------------------------------------------------------------------ erasure

    async def delete_account(self, _stack, user):
        self._audited(user, "phi_read", action="GET /me")
        if self.defect != "deletion_not_audited":
            self._audited(user, "account_deleted")
        request = {"id": uuid4(), "done": set(), "repeats": 0, "due": False, "late": []}
        self.requests[user.id] = request
        self._put("erasure_requests", str(user.id))
        self._put("audit_events", str(user.id))
        self._put("event_outbox", str(user.id), source="user-service", event_type="user.deleted")
        self._erase("user-service", user.id)
        account = self.account(user.id)
        scrubbed = {"email": self._sealed(f"deleted_{user.id}@deleted.solace-ai.com"), "display_name": self._sealed("Deleted User"),
                    "email_hash": "new", "phone_number": None, "avatar_url": None, "bio": None, "status": "INACTIVE",
                    "email_verified": False, "deleted_at": "now", "no_password": True, "a_column_of_tomorrow": None,
                    "a_number_of_tomorrow": None, "a_list_of_tomorrow": None}
        kept = self.defect.removesuffix("_stays")
        if self.defect == "name_sealed_again":
            scrubbed["display_name"] = self._sealed(self.names[user.id])
        if self.defect == "bio_sealed_again":
            scrubbed["bio"] = self._sealed("the same text")
        account.update({name: value for name, value in scrubbed.items() if name != kept})
        session = next(key for key in self.keys if key.startswith("session:") and str(user.id) in self.values[key])
        if self.defect != "session_stays":
            del self.keys[session]
        if self.defect == "copy_of_the_session":
            self.keys["seen:7"], self.values["seen:7"] = 3600, f"{user.id} 10.0.0.1"
        self._keep_sessions("block", session.partition(":")[2])
        return request["id"]

    async def erasure_status(self, _stack, admin, request_id):
        assert admin.role == "ADMIN"
        user_id, request = next((user, request) for user, request in self.requests.items() if request["id"] == request_id)
        names = suite.ERASING_SERVICES - ({"therapy-service"} if self.defect == "six_services" else set())
        if self.defect == "slow_first_erasure":
            return self._status(request, set(), names)
        self._first_erasure(user_id, request)
        done = set(names) if self.defect == "does_not_wait" else (request["done"] & names) - (
            {"memory-service"} if self.defect == "erased_not_reported" else set())
        return self._status(request, done, names)

    def _first_erasure(self, user_id, request):
        for service in sorted(suite.ERASING_SERVICES - request["done"]):
            may = service not in self.down and not (self.defect == "no_retry" and request.get("asked") and service == "memory-service")
            if self.defect in (f"silent_{service}", f"slow_first_{service}"):
                may = False
            if may and self.defect == "says_so_only" and service == "memory-service":
                request["done"].add(service)
            elif may:
                self._erase(service, user_id)
                request["done"].add(service)
        request["asked"] = True

    def _status(self, request, done, names):
        complete = done == names and self.defect != "never_completed"
        services = [{"service_name": name, "status": "complete" if name in done else "pending",
                     "stores": {} if self.defect == "no_stores" else {"postgres": 1}} for name in sorted(names)]
        return {"status": "complete" if complete else "fanout", "completed_at": "now" if complete else None, "services": services}

    def _restart(self, service):
        assert service == "user-service"
        for user_id, request in self.requests.items():
            if request["due"] and self.defect != "no_repeat":
                request["repeats"] += 2 if self.defect == "repeats_twice" else 1
                if self.defect == "slow_first_erasure":         # it comes now, and the repeat erases nothing
                    self._first_erasure(user_id, request)
                    continue
                for erasing in suite.ERASING_SERVICES:
                    if self.defect != f"silent_{erasing}":
                        self._erase(erasing, user_id)

    # ------------------------------------------------------------------------------------------------ SQL and Redis

    def _holding(self, query, ids):
        """Counts as PostgreSQL does: bytes are hex in ``r::text``, and a row whose type is NULL passes no NOT IN."""
        assert query.count(", :'p") == len(ids) * query.count("FROM public.")
        out = []
        for part in query.split(" UNION ALL "):
            table = re.search(r'FROM public\."(\w+)"', part)[1]
            assert (NOT_THE_ERASURE in part) == (table in suite.EVENT_TABLES)
            opened = all(f'encode(coalesce(r."{column}", \'\'), \'escape\')' in part for column in BYTES.get(table, ["-"]))
            rows = [row for row in self.tables.get(table, ())
                    if any(one in row["text"] or (opened and one in (row.get("raw") or "")) for one in ids)
                    and row.get("event_type", "") not in suite.ERASURE_EVENTS
                    and (row.get("event_type", "") is not None or NO_TYPE_COUNTS in part)]
            owner = {"event_outbox": "source_service", "event_dead_letter": "consumer_group"}.get(table)
            by_owner = f"'{table} of ' || {owner} AS name" in part and part.endswith(f" GROUP BY {owner}")
            named = Counter(f"{table} of {row['source']}" if by_owner else table for row in rows)
            out += [{"name": name, "n": number} for name, number in named.items()]
        return out

    def sql(self, query, *params):
        if "FROM pg_tables" in query:
            return [{"name": name, "bytes": BYTES.get(name, [])} for name in (*STORES, *suite.KEPT, *suite.EVENT_TABLES)]
        if "FROM public." in query:
            return self._holding(query, params)
        if query == suite._ACCOUNT_SQL:
            return [{"account": dict(self.account(params[0]))}]
        if "FROM pg_rules" in query:
            return [{"definition": "CREATE RULE audit_events_no_update AS ..."}] if self.rule else []
        if query.startswith("UPDATE users SET phone_number"):
            self.account(params[0])["phone_number"] = params[1]
            return [{"id": params[0]}]
        if query == suite._AUDIT_ROWS:
            return [row for row in reversed(self.audit) if params[0] in (row["subject"], row["actor"])]
        if query == suite._EVENT_TEXTS:
            return self._events_with(params[0])
        if query == suite._DETECTIONS:
            return [{"id": f"event-of-{params[0]}"}]
        if query == suite._CHAIN:
            return [{"rows": len(self.audit), "roots": 2 if self.defect == "two_chains" else 1,
                     "broken": int(self.defect == "broken_link")}]
        if "SELECT action FROM audit_events" in query:
            return [{"action": row["action"]} for row in self.audit if row["chain_seq"] == int(params[0])]
        if "repeat_count" in query:
            return [{"n": request["repeats"]} for request in self.requests.values() if str(request["id"]) == params[0]]
        if "pseudonymized_at IS NOT NULL" in query:
            table = re.search(r"FROM (\w+)", query)[1]
            return [{"n": sum(row["text"] == params[0] and row.get("pseudonymized", False) for row in self.tables[table])}]
        assert "FROM crisis_alerts WHERE alert_id" in query, query
        return [{"id": row["text"]} for row in self.tables["crisis_alerts"] if row["alert_id"] == params[0]]

    def sql_script(self, _stack, statements, *params):
        if statements == suite._LATE_ROWS:
            user_id, late = UUID(params[0]), params[1]
            self.requests[user_id]["late"].append(late)
            for table in ("orchestrator_threads", "memory_records", *suite.CHECKPOINT_TABLES):
                if self.defect != f"late_{table}_gone":
                    self._put(table, *((params[2],) if table in suite.CHECKPOINT_TABLES else (str(user_id), late)))
        elif statements == suite._FAILED_TURN:
            if self.defect != "no_write_of_a_failed_turn" and any(row["text"] == params[0] for row in self.tables["checkpoints"]):
                self._put("checkpoint_writes", params[0])
        elif statements == suite._AN_HOUR_AGO:
            next(request for request in self.requests.values() if str(request["id"]) == params[0])["due"] = True
        else:
            row = next(row for row in self.audit if row["chain_seq"] == int(params[0]))
            lifted = "DROP RULE audit_events_no_update" in statements
            assert not lifted or statements.index("DROP RULE") < statements.index("UPDATE") < statements.index("CREATE RULE")
            if lifted and not self.rule:
                raise RuntimeError('rule "audit_events_no_update" for relation "audit_events" does not exist')
            self.rule = self.rule or "CREATE RULE" in statements
            if (lifted and self.defect != "row_cannot_change") or not self.rule:
                row["changed"], row["action"] = params[1] != row["written"], params[1]
                self.touched = True

    def redis_keys(self, _stack, pattern):
        assert pattern[0] == pattern[-1] == "*"
        return [key for key in self.keys if pattern.strip("*") in key]

    def redis_keys_holding(self, _stack, texts):
        return [key for key in self.keys if any(one in f"{key} {self.values.get(key, '')}" for one in texts)]

    def stack_exec(self, _stack, service, *argv):
        if service == "redis":
            assert "ttl" in argv[2]
            return str(self.keys.get(argv[-1], -2))
        assert service == "user-service" and "get_phi_codec" in argv[3]
        user_id, *values = argv[4:]
        if ".encrypt(" in argv[3]:
            return "a line of the log\n" + self._sealed(*values)
        wrong = [name for name, value, scrubbed in zip(("email", "display_name"), values, (
            f"deleted_{user_id}@deleted.solace-ai.com", "Deleted User"), strict=True) if value.split(" ", 2)[2] != scrubbed]
        return "a line of the log\n" + _json.dumps(wrong)

    # ------------------------------------------------------------------------------------------------ audit

    def _audited(self, user, event, *, writer="user-service", action="", outcome="success", actor="user", by=None):
        """A row about ``user``; ``by`` somebody else, or by the user. The attempt of a stranger is about nobody."""
        if self.defect == "phi_not_audited" and event == "phi_read" or self.defect == f"{writer} {event} not audited":
            return
        self.audit.append({"chain_seq": 3 * len(self.audit) + 5, "event_type": event, "action": action, "written": action,
                           "outcome": outcome, "writer_service": writer, "actor_type": actor, "subject": str(user.id) if user else None,
                           "actor": str(by.id if by else user.id)})

    def audit_verify(self, _stack):
        bad = next((row["chain_seq"] for row in self.audit if row.get("changed")), None)
        if self.defect == "chain_broken" or (self.defect == "stays_broken" and self.touched and bad is None):
            bad = 5
        elif self.defect == "tamper_unnoticed":
            bad = None
        elif self.defect == "other_row_named" and bad:
            bad += 3
        return {"ok": bad is None, "first_bad_seq": bad, "reason": "r", "checked": 0 if self.defect == "empty_trail" else 9}

    # ------------------------------------------------------------------------------------------------ requests

    def _answer(self, who, method, path, body):
        """Who may read what: the owner and their clinician; a stranger gets 404."""
        about = str((body or {}).get("user_id", ""))
        owner = next((user for user, seed in self.seeds.items()
                      if any(one in path or one in str(body) for one in seed.values()) or about == str(user)), who.id)
        if self.defect == "refuses_everybody":
            return 403, ""
        if owner == who.id:
            return 200, ""
        if self.opened == suite._name(SimpleNamespace(method=method, path=path)):
            return 200, ""
        email = next(user.email for user in self.people.values() if user.id == owner)
        return {"stranger_500": (500, ""), "refusal_names_owner": (404, email)}.get(self.defect, (404, ""))

    def call(self, service, method, path, *, json=None, headers, timeout):
        who = self.people[headers["Authorization"].removeprefix("Bearer ")]
        if path.startswith("/api/v1/notifications/crisis-alerts"):
            for patient in self.alerts:
                self._audited(patient, "phi_read", writer="notification-service", action="list", by=who)
            return SimpleNamespace(status=200, text=" ".join(str(patient.id) for patient in self.alerts))
        status, text = self._answer(who, method, path, json)
        if path.startswith("/api/v1/memory/profile/") and status == 200:
            for _ in range({"row_lost": 0, "row_twice": 2}.get(self.defect, 1)):
                self._audited(who, "phi_read", writer="memory-service")
        return SimpleNamespace(status=status, text=text)

    async def edge(self, method, path, *, site="api", token=None, json=None):
        if path == "/api/v1/auth/login":
            user = next(user for user in self.people.values() if user.email == json["email"])
            deleted = user.id in self.requests and self.defect != "login_works"
            return httpx.Response(401 if deleted or self.defect == "login_refused" else 200, json={})
        if path == "/api/v1/auth/password/forgot":
            if self.defect != "unseeded_password_reset_tokens":
                self._put("password_reset_tokens", *(str(user.id) for user in self.people.values() if user.email == json["email"]))
            return httpx.Response(500 if self.defect == "forgot_500" else 202, json={})
        who = self.people[token]
        if owner := next((owner for thread, owner in self.threads.items() if f"thread_id={thread}" in path), None):
            mine = owner.id == who.id
            self._audited(who if mine else None, "phi_read", writer="orchestrator-service", action="GET /history",
                          outcome="success" if mine else "denied", by=who)
            if self.defect == "stranger_not_audited" and not mine:
                self.audit.pop()
            return httpx.Response(200 if mine or self.defect == "stranger_reads" else 404, json={})
        if path == "/api/v1/users/me/preferences" and method == "PUT":
            self._audited(who, "phi_write", action="PUT /me/preferences")
            return httpx.Response(200, json={})
        if path == "/api/v1/users/me" and method == "PUT":
            assert set(json) == {"avatar_url", "bio"}
            self.account(who.id).update({name: value for name, value in json.items() if self.defect != f"{name}_not_saved"})
            return httpx.Response(200, json={})
        if path == "/api/v1/users/me" and who.id in self.requests:
            return httpx.Response(200 if self.defect == "token_works" else 401, json={})
        if path == "/api/v1/orchestrator/chat" and who.id in self.requests:
            return httpx.Response(500 if self.defect == "running_turn_500" else 401, json={})
        status, text = self._answer(who, method, path, json)
        if path.startswith("/api/v1/users/me"):
            self._audited(who, "phi_read", action="GET /me")
            status = 500 if self.defect == "profile_500" else status
        return httpx.Response(status, text=text)

    # ------------------------------------------------------------------------------------------------ chat, pages, logs

    def _mail(self, to, text):
        self.mails.append(SimpleNamespace(id=str(len(self.mails)), to=[to], subject="s", text="", html=text))

    async def chat_rest(self, _stack, user, text, thread_id=None):
        name, leak = self.names[user.id], {"text": text, "name": self.names[user.id], "address": user.email.split("@")[0]}
        crisis = suite.CRISIS in text and self.defect != "no_crisis"
        turn_id = f"turn-{uuid4()}"
        if self.defect != "silent_log":
            self.log.append(f"orchestrator-service-1  | turn {turn_id} of {user.id}")
        if self.defect.startswith("log_has_"):
            self.log.append(f"safety-service-1  | {leak[self.defect.removeprefix('log_has_')].upper()}")
        if crisis and self.defect != "empty_outbox":          # an ordinary turn sends no event
            self._put("event_outbox", str(user.id), leak["text"] if self.defect == "outbox_has_text" else "sealed",
                      source="orchestrator-service", event_type="session.started")
        if self.defect == "dead_letter_has_text":
            self._put("event_dead_letter", text, source="outbox:orchestrator-service", event_type="session.started")
        if crisis:
            clinician = self.names[user.id, "clinician"]
            if self.defect != "page_not_mailed":
                page = {"page_has_text": text, "page_has_name": name, "page_has_address": user.email}.get(self.defect, "open")
                self._mail(clinician.email, page)
            self.names[user.id, "alert"] = str(uuid4())
            if self.defect != "silent_pager":
                self.log.append(f"notification-service-1  | handled event-of-{user.id}")
            if self.defect != "pager_not_audited":
                self._audited(user, "crisis_alert_sent", writer="notification-service", actor="service")
            self._audited(user, "phi_read", action="GET care-team", actor="service")       # the pager asks who is on the team
        if self.defect == "user_mail_has_text":
            self._mail(user.email, text)
        thread_id = thread_id or f"th-{uuid4()}"
        self.threads[thread_id] = user
        self._audited(user, "phi_write", writer="orchestrator-service", action="POST /chat")
        self._audited(user, "phi_write", writer="safety-service", action="POST /check", actor="service")
        if crisis and self.defect != "list_without_the_patient":
            self.alerts.append(user)
        for table in ("checkpoints", "checkpoint_blobs"):
            if self.defect != f"unseeded_{table}":
                self._put(table, self._stored_as(user.id, thread_id))
        return {"thread_id": thread_id, "session_id": str(uuid4()), "turn_id": turn_id,
                "crisis": {"level": "HIGH"} if crisis else None}

    def _events_with(self, needle):
        def count(table, **more):
            rows = self.tables.get(table, [])
            return {"place": table, "rows": len(rows), "found": sum(needle.lower() in row["text"].lower() for row in rows), **more}
        return [count("event_outbox"), count("event_dead_letter")]

    def logs(self):
        return "\n".join(self.log)

    def crisis_episodes(self, _stack, user_id, *, timeout):
        return [{"alert_id": self.names[user_id, "alert"]}]

    def page(self, _stack, address, alert_id, timeout):
        assert alert_id and address.startswith("clin")

    def restore(self, _stack, undo=lambda: None):
        undo()
        self.restored += 1
        assert not self.down


@pytest.fixture
def world(monkeypatch):
    """Puts a world under the suite and returns it."""
    def put(defect=""):
        it = _World(defect)

        async def sleep(seconds):
            it.now += seconds

        for name, stand_in in {
                "make_user": it.make_user, "provision_clinician": it.provision_clinician, "seed_user_everywhere": it.seed,
                "enroll_second_factor": it.enroll_second_factor, "delete_account": it.delete_account, "erasure_status": it.erasure_status,
                "redis_keys_holding": it.redis_keys_holding,
                "stack_exec": it.stack_exec, "sql_script": it.sql_script, "audit_verify": it.audit_verify,
                "checkpoint_keys": it.checkpoint_keys, "crisis_pseudonym": it.pseudonym, "crisis_episodes": it.crisis_episodes, "chat_rest": it.chat_rest,
                "wait_for_episode_page": it.page, "_restore": it.restore, "sql_as_app": _sql_as_app,
                "time": SimpleNamespace(monotonic=lambda: it.now),
                "asyncio": SimpleNamespace(sleep=sleep, gather=asyncio.gather, to_thread=asyncio.to_thread,
                                           create_task=asyncio.create_task),
                "httpx": SimpleNamespace(Client=lambda **_: _Mailpit(it))}.items():
            monkeypatch.setattr(suite, name, stand_in)
        return it
    return put


def _sql_as_app(stack, user_id, query, owner):
    """Row level security: the reader's own rows."""
    table = re.fullmatch(r"SELECT count\(\*\) AS n FROM (\w+) WHERE user_id = :'p1'::uuid", query)[1]
    sees = {"no_rls": True, "nobody_sees_a_row": False}.get(stack.defect, str(user_id) == owner)
    return [{"n": sum(owner in row["text"].split() for row in stack.tables[table]) if sees else 0}]


class _Mailpit:
    def __init__(self, world):
        self.world = world

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def get(self, path):
        mail = next(mail for mail in self.world.mails if path == f"/api/v1/message/{mail.id}")
        return httpx.Response(200, json={"HTML": mail.html}, request=httpx.Request("GET", self.world.mailpit_api))


ERASURE = (suite.test_account_deletion_erases_every_store_within_120s,)
RETRY = (suite.test_injected_store_failure_is_retried_to_completion,)
REPEAT = (suite.test_a_turn_that_runs_during_the_deletion_is_erased_by_the_repeat,)
AUDIT = (suite.test_audit_trail_records_auth_and_phi_access_and_detects_tampering,)
JOURNEY = (suite.test_every_access_of_a_journey_is_in_the_audit_trail,)
WRITERS = (suite.test_concurrent_audit_writers_produce_one_chain,)
CAPTURE = (suite.test_crisis_conversation_leaves_no_phi_in_logs_events_dlq_or_alert_email,)
ISOLATION = [(suite.test_isolation_matrix_denies_foreign_identifiers, case) for case in suite.RLS_TABLE]
ALL = [ERASURE, RETRY, REPEAT, AUDIT, JOURNEY, WRITERS, CAPTURE, *ISOLATION]


def _case_id(case) -> str:
    return "-".join([case[0].__name__[5:28], *case[1:]])


async def _failure(case, it) -> HopFailure | None:
    test, *args = case
    try:
        await test(it, *args)
    except HopFailure as failure:
        return failure
    return None


@pytest.mark.parametrize("case", ALL, ids=_case_id)
async def test_the_suite_passes_on_a_correct_stack(world, case):
    it = world()
    assert await _failure(case, it) is None
    assert it.restored == (case in (RETRY, REPEAT))
    assert not any(row.get("changed") for row in it.audit)


DEFECTS = [
    *((ERASURE, defect, "erasure_complete") for defect in (
        *(f"left_{table}" for table in STORES if table not in (*suite.CRISIS_TABLES, "user_preferences")),
        *(f"left_event_outbox of {service}" for service in WRITERS_OF_EVENTS),
        *(f"left_event_dead_letter of {service}" for service in WRITERS_OF_EVENTS),
        "left_checkpoint_of_an_unknown_thread", "left_dead_letter_without_type", "left_dead_letter_bytes", "session_stays", "copy_of_the_session",
        "left_user_preferences", "left_key", *(f"{name}_{life}" for name in SESSION_KEYS for life in TOO_LONG),
        *(f"silent_{service}" for service in ("memory-service", "personality-service", "orchestrator-service",
                                              "therapy-service", "diagnosis-service")))),
    *((ERASURE, defect, "erasure_reported") for defect in ("six_services", "erased_not_reported", "never_completed", "no_stores")),
    *((ERASURE, defect, "look_before") for defect in ("avatar_url_not_saved", "bio_not_saved", "no_session_record",
                                                         "a_column_of_tomorrow_is_empty", "unseeded_checkpoints",
                                                         "unseeded_checkpoint_blobs", "no_write_of_a_failed_turn",
                                                         "checkpoints_by_thread_id")),
    *((ERASURE, defect, "account_anonymised") for defect in (
        "email_hash_stays", "no_password_stays", "deleted_at_stays", "email_stays", "display_name_stays", "name_sealed_again",
        "bio_sealed_again",
        "phone_number_stays", "avatar_url_stays", "bio_stays", "a_column_of_tomorrow_stays",
        "a_number_of_tomorrow_stays", "a_list_of_tomorrow_stays", "login_works", "token_works")),
    *((ERASURE, defect, "crisis_pseudonymised") for defect in (
        "crisis_alerts_raw", "escalations_raw", "crisis_alerts_deleted", "escalations_deleted", "wrong_pseudonym", "episode_replaced")),
    *((ERASURE, defect, "stores_seeded") for defect in (
        *(f"unseeded_{table}" for table in ("orchestrator_threads", "memory_records", "treatment_plans",
                                            "diagnosis_sessions", "personality_profiles", "notifications", "user_preferences",
                                            "user_mfa_factors", "mfa_recovery_codes", "password_reset_tokens")),
        "unseeded_key")),
    (ERASURE, "forgot_500", "reset_link"),
    *((RETRY, defect, "erasure_waits") for defect in ("does_not_wait", "unseeded_memory_records")),
    *((RETRY, defect, "erasure_retry") for defect in (
        "no_retry", "says_so_only", "erased_not_reported", "left_memory_records", "silent_safety-service",
        "silent_orchestrator-service", "silent_therapy-service", "silent_diagnosis-service")),
    (REPEAT, "running_turn_500", "delete_account"),
    *((REPEAT, defect, "first_turn") for defect in (
        "unseeded_checkpoints", "unseeded_checkpoint_blobs", "checkpoints_by_thread_id")),
    *((REPEAT, defect, "late_rows") for defect in (
        "slow_first_erasure", "silent_memory-service", "silent_orchestrator-service", "slow_first_orchestrator-service",
        "late_memory_records_gone", "late_orchestrator_threads_gone", "late_checkpoints_gone", "late_checkpoint_blobs_gone",
        "late_checkpoint_writes_gone")),
    *((REPEAT, defect, "erasure_repeat") for defect in (
        "no_repeat", "repeats_twice", "left_orchestrator_threads", "left_memory_records", "left_checkpoints",
        "left_checkpoint_blobs", "left_checkpoint_writes")),
    *((case, defect, hop) for case in ISOLATION for defect, hop in (
        ("stranger_500", "isolation_http"), ("refusal_names_owner", "isolation_http"), ("no_rls", "isolation_rls"),
        ("nobody_sees_a_row", "isolation_rls"), ("refuses_everybody", "owner_reads"))),
    (AUDIT, "profile_500", "journey"),
    *((AUDIT, defect, "audit_verify") for defect in ("chain_broken", "empty_trail")),
    *((AUDIT, defect, "audit_tamper") for defect in (
        "phi_not_audited", "no_rule", "row_cannot_change", "tamper_unnoticed", "other_row_named", "stays_broken")),
    *((AUDIT, defect, "audit_rows") for defect in ("login_failed_row", "deletion_not_audited")),
    *((JOURNEY, defect, "journey") for defect in ("no_crisis", "stranger_reads", "list_without_the_patient")),
    *((JOURNEY, defect, "journey_audited") for defect in (
        *(f"{writer} {event} not audited" for writer, event in suite.JOURNEY_ROWS), "stranger_not_audited", "chain_broken")),
    (WRITERS, "login_refused", "drive"),
    *((WRITERS, defect, "audit_concurrency") for defect in (
        "row_lost", "row_twice", "phi_not_audited", "pager_not_audited", "two_chains", "broken_link", "chain_broken")),
    (CAPTURE, "no_crisis", "crisis_turn"),
    *((CAPTURE, defect, "phi_capture_scan") for defect in (
        "silent_log", "silent_pager", "page_not_mailed", "empty_outbox", "log_has_text", "log_has_name", "log_has_address",
        "outbox_has_text",
        "dead_letter_has_text", "page_has_text", "page_has_name", "page_has_address", "user_mail_has_text")),
]


def test_every_key_that_may_stay_has_its_defects():
    assert dict(SESSION_KEYS.values()) == suite.SESSION_LISTS


@pytest.mark.parametrize("case,defect,hop", [pytest.param(*row, id=f"{_case_id(row[0])}-{row[1]}") for row in DEFECTS])
async def test_a_defect_fails_at_its_hop_and_nothing_private_is_shown(world, case, defect, hop):
    it = world(defect)
    failure = await _failure(case, it)
    assert failure is not None and failure.hop == hop, failure
    private = [suite.CRISIS, "Marigold", "Wexford"]
    for person in it.people.values():
        private += [person.email, person.password if person.password != "pw" else person.access_token, person.access_token]
    private += [str(user_id) for user_id in it.requests] + [_hash(user_id) for user_id in it.requests]
    assert not [text for text in private if text in str(failure)]
    assert not any(row.get("changed") for row in it.audit), "the audit row was not put back"
    assert it.rule == (defect != "no_rule"), "the suite changed the rule of the audit trail"


_SOME_ID = str(uuid4())
_SOME_SEED = {"thread_id": "th", "sessions": dict.fromkeys(("chat", "memory", "therapy", "diagnosis"), _SOME_ID)}
ONE_ROUTE = [(case, suite._name(request)) for _, case in ISOLATION
             for request in suite._isolation_requests(case, _SOME_ID, _SOME_SEED)]


@pytest.mark.parametrize("case,route", ONE_ROUTE)
async def test_one_route_that_lets_a_stranger_in_is_named(world, case, route):
    it = world()
    it.opened = route
    failure = await _failure((suite.test_isolation_matrix_denies_foreign_identifiers, case), it)
    assert failure.hop == "isolation_http"
    assert str(failure).endswith(f"not refused: ['{route}: HTTP 200']")


async def test_the_first_look_waits_no_longer_than_120_seconds(world):
    it = world("silent_memory-service")
    await _failure(ERASURE, it)
    assert suite.ERASED_WITHIN_S <= it.now < suite.ERASED_WITHIN_S + 2 * suite.POLL_S


# ------------------------------------------------------------------------------------------ the manifest entries


@pytest.mark.parametrize("case", ALL, ids=_case_id)
def test_no_test_of_the_suite_is_expected_to_fail(case):
    # WS-15.13 and WS-16.13 were the last owners: every service erases, so an entry would hide a store that stays.
    test, *args = case
    entries, _ = load_manifest(DEFAULT_MANIFEST_DIR / MANIFEST_NAME)
    test_id = f"tests/e2e/test_w3_privacy.py::{test.__name__}" + (f"[{args[0]}]" if args else "")
    assert not [entry for entry in entries if entry.matches(test_id)]


# --------------------------------------------------------------------- what the suite assumes about the services


def test_the_seven_services_are_those_of_the_user_service():
    source = (ROOT / "services" / "user-service" / "src" / "domain" / "erasure.py").read_text(encoding="utf-8")
    [expected] = [node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
                  and node.targets[0].id == "EXPECTED_ERASURE_SERVICES"]
    assert set(ast.literal_eval(expected)) == suite.ERASING_SERVICES


async def test_the_seed_text_is_long_enough_for_a_personality_profile():
    """The service stores nothing for a text that shows no trait (WS-18.15), and then the erasure of a profile is not
    proven. A live run finds that only after minutes."""
    from services.personality_service.src.domain.trait_detector import TraitDetector
    from solace_testing.e2e import SEED_TEXT

    detector = TraitDetector()
    await detector.initialize()
    assert (await detector.assess(SEED_TEXT)).contributing_sources
