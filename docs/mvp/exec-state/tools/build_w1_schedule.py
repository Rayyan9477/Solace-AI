"""Build the W1 dispatch table: schedule_dag.json + TRACKER.md + the W1 rulings as data.

usage: build_w1_schedule.py <repo> <out.json> [--emit-run <run.js>] [--simulate]

The rows carry what the phase workflow (tools/w1-phase-wf.js) and the tests need: phase (A, B, or F for the
barrier prep tasks and the phase-B gate), model, review lens, real-infra flag, mutex keys, deps, the live height
(R-20) and a priority (R-24: higher is picked first, before height). The rules come from
plan/W1-preflight-scan.md (R-1 to R-13) and plan/W1-next-steps-plan.md sections 4 to 6 (R-14 to R-30).
"""
import json
import re
import sys
from pathlib import Path

ROW = re.compile(r"^\| \[(WS-\d\d\.[0-9A-Z]+)\]")
REVIEW_RANK = {"safety-critical": 0, "security-critical": 1, "standard": 2}
MAX_LANES = 6
MAX_RI = 2

# Extra dependencies. Preflight rulings R-3 to R-10 come from plan/W1-preflight-scan.md part 3; the rest from the
# W1 next-steps plan (section 4 rulings, R-30 for the aiosmtplib gate).
EXTRA = {
    "WS-04.6": (["WS-06.8", "WS-07.7", "WS-07.3"], "R-3"),
    "WS-07.2": (["WS-07.3"], "R-4"),
    "WS-07.4": (["WS-07.2"], "R-4"),
    "WS-07.5": (["WS-07.4"], "R-4"),
    "WS-05.21": (["WS-03.19", "WS-09.18", "WS-09.4", "WS-07.7"], "R-5"),
    "WS-05.8": (["WS-05.21"], "R-5"),
    # R-18 (reversed): the alert rules and the alertmanager image (04.7) land before 05.9's overlay block.
    "WS-05.9": (["WS-05.8", "WS-04.7"], "R-5,R-18"),
    "WS-05.22": (["WS-05.9", "WS-12.3"], "R-5"),
    "WS-05.20": (["WS-09.3", "WS-07.3"], "R-7"),
    "WS-13.13": (["WS-10.3", "WS-12.8"], "R-10"),
    # R-16: the schema lane runs 14.4 (slot 012), 12.4 (014), 13.3 (015), then 12.F1 (014 RLS). R-19: 12.F1 also
    # follows 06.9, which rewrites the safety bridge.
    "WS-12.4": (["WS-14.4"], "R-16"),
    "WS-13.3": (["WS-12.4"], "R-16"),
    # R-30: the aiosmtplib major bump is the phase-B gate task WS-13.F2; 13.7 keeps C-5 against 5.x.
    "WS-13.7": (["WS-13.F2"], "R-30"),
}

# R-15: one full stack at a time.
STACK_TASKS = ["WS-05.21", "WS-04.6", "WS-05.8", "WS-05.9", "WS-05.22"]
MUTEX_ADD = {
    # R-17: both slot owners add their tables to RLS_DEFERRED, so both declare the audit file.
    "WS-14.4": (["tests/migrations/test_chain_real_pg.py"], "R-17"),
    "WS-13.3": (["tests/migrations/test_chain_real_pg.py"], "R-17"),
    # R-18: 05.9 updates the alertmanager block in e2e.py and its helper test.
    "WS-05.9": (["tests/solace_testing/test_mvp_039_e2e_helpers.py", "suite:tests/solace_testing"], "R-18"),
    # R-21: the env generator needs a format rule for EMAIL_SMTP_USERNAME and valid examples for the others.
    "WS-03.6": (["scripts/test/gen_e2e_env.py"], "R-21"),
}
# R-15, R-29: caddy, promtool, amtool and the boot checks run in containers, so these need Docker.
REAL_INFRA_ON = {"WS-03.19": "R-29", "WS-05.21": "R-15"}
# R-22: the tracker said Sonnet for these safety- or security-critical tasks.
MODEL_OVERRIDE = {"WS-06.10": "opus", "WS-05.21": "opus", "WS-12.11": "opus", "WS-12.18": "opus"}
# R-24: phase-B pick order. Higher is picked first, before height.
PRIORITY = {
    "WS-12.18": 1,  # before 12.6: the local venv has ML extras that the images lack (B-1)
    "WS-12.8": 1,   # before 12.7: frees WS-13.13 a slot sooner
    "WS-11.3": 1,   # before 10.6 and 10.7, so the live smoke can run after WS-13.12
    "WS-11.5": 1,
    "WS-14.7": 1,   # first in lane U: user-service is rate-limited twice until it lands (W142-SPE-1/2)
}
# WS-12.3 is owned by Step 1 (a standalone sequence); the phase run skips it and learns its end from the refresh.
EXTERNAL = {"WS-12.3": "R-20"}

# R-25: the barrier prep tasks (phase F) and the phase-B gate task. They are not in the tracker yet.
PHASE_F = {
    "WS-05.F2": {
        "title": "The crisis alert E2E runs in dev and strict, with no target_wave 1 entry, no verify_email_via_sql "
                 "shortcut, and the R-31 no-LLM-call assertion in the strict LLM-fault cases",
        "review": "safety-critical", "model": "opus", "real_infra": True,
        "mutex": ["stack:e2e", "suite:tests/e2e", "tests/e2e/expected_failures.yaml",
                  "tests/e2e/test_crisis_alert_e2e.py", "tests/e2e/test_w1_crisis_faults.py"],
        "rule": "R-25,R-31", "barrier_prep": True,
    },
    "WS-12.F2": {
        "title": "The WS-10 and WS-13 clinical items are recorded in CLINICAL-VALIDATION 11.10, the record the "
                 "clinician signs",
        "review": "safety-critical", "model": "opus", "real_infra": False,
        "mutex": ["docs/CLINICAL-VALIDATION.md"],
        "rule": "R-25", "barrier_prep": True, "after": ["WS-12.3"],
    },
    "WS-12.F3": {
        "title": "An in-process strict integration test shows that an LLM crisis signal raises the fused level and "
                 "triggers escalation when LLM_PHI_EGRESS_APPROVED is true and a bedrock_client_factory is injected",
        "review": "safety-critical", "model": "opus", "real_infra": False,
        "mutex": ["suite:tests/integration", "tests/integration/test_strict_llm_crisis_escalation.py"],
        "rule": "R-25,R-35", "barrier_prep": True, "after": ["WS-12.3"],
    },
    "WS-03.F2": {
        "title": "test_p2_15_env_debug_disabled checks the env contract or .env.example instead of reading .env",
        "review": "security-critical", "model": "sonnet", "real_infra": False,
        "mutex": ["suite:tests/security", "tests/security/test_config_secrets_hardening.py"],
        "rule": "R-25,R-32", "barrier_prep": True,
    },
    "WS-13.F2": {
        "title": "aiosmtplib is bumped to the 5.x line that is safe from CR/LF injection, in the lock tooling's "
                 "three files, with the notification suite green (the phase-B gate)",
        "review": "security-critical", "model": "sonnet", "real_infra": False,
        "mutex": ["env:venv-shared", "requirements.in", "requirements-dev.lock", "requirements.lock",
                  "suite:services/notification-service"],
        "rule": "R-25,R-30", "barrier_prep": False, "gate": True, "needs_network": True,
    },
}


def load_tracker(repo):
    rows = {}
    for line in (Path(repo) / "docs/mvp/TRACKER.md").read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if not m:
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        rows[m.group(1)] = {
            "title": c[1], "severity": c[2], "review": c[3], "model": c[4].lower(),
            "deps": [d.strip() for d in c[6].split(",") if d.strip().startswith("WS-")],
            "status": c[8].strip("`"),
        }
    return rows


def _rules(*parts):
    seen = []
    for p in parts:
        for r in str(p).split(","):
            r = r.strip()
            if r and r not in seen:
                seen.append(r)
    return ",".join(seen)


def compute_heights(tasks):
    """R-20: the height of a task is the longest chain of unfinished same-phase tasks that starts at it.

    A finished task has height 0. Dependencies on tasks of another phase do not count."""
    live = {t["id"]: t for t in tasks if t.get("status") != "done"}
    memo = {}

    def height(tid):
        if tid in memo:
            return memo[tid]
        memo[tid] = 1  # guards a cycle; the tests reject cycles separately
        below = [height(d["id"]) for d in live.values()
                 if tid in d["deps"] and d["phase"] == live[tid]["phase"]]
        memo[tid] = 1 + max(below, default=0)
        return memo[tid]

    return {t["id"]: (height(t["id"]) if t["id"] in live else 0) for t in tasks}


def build_tasks(repo, rows=None, status_override=None):
    repo = Path(repo)
    rows = rows if rows is not None else load_tracker(repo)
    dag = json.loads((repo / "docs/mvp/exec-state/plan/schedule_dag.json").read_text(encoding="utf-8"))
    tasks = []
    for tid, d in dag.items():
        if d.get("wave") != 1:
            continue
        r = rows.get(tid, {})
        deps_x, rule_x = EXTRA.get(tid, ([], ""))
        mutex = list(d.get("mutex", []))
        rules = [rule_x]
        if tid in STACK_TASKS:
            mutex.append("stack:e2e")
            rules.append("R-15")
        if tid in MUTEX_ADD:
            mutex += MUTEX_ADD[tid][0]
            rules.append(MUTEX_ADD[tid][1])
        ri = bool(d.get("real_infra")) or tid in REAL_INFRA_ON
        if tid in REAL_INFRA_ON:
            rules.append(REAL_INFRA_ON[tid])
        model = r.get("model", "sonnet")
        if tid in MODEL_OVERRIDE:
            model = MODEL_OVERRIDE[tid]
            rules.append("R-22")
        if tid in PRIORITY:
            rules.append("R-24")
        if tid in EXTERNAL:
            rules.append(EXTERNAL[tid])
        deps = sorted(set(d.get("deps_same_phase", [])) | set(r.get("deps", [])) | set(deps_x))
        tasks.append({
            "id": tid, "phase": d.get("phase") or "B", "title": r.get("title", ""),
            "review": r.get("review", "standard"), "model": model,
            "real_infra": ri, "height": 0, "priority": PRIORITY.get(tid, 0),
            "mutex": sorted(set(mutex)), "deps": deps, "extra_deps_rule": _rules(*rules),
            "external": tid in EXTERNAL, "needs_network": False,
            "status": r.get("status", "todo"),
        })

    # WS-12.F1 was added by a controller Ruling (2026-11-03) after the DAG was built. R-16 puts it last in the
    # schema lane, after 12.4 and 13.3 (slot 015); R-19 adds 06.9, its repository files, and the single safety key.
    if "WS-12.F1" in rows and "WS-12.F1" not in dag:
        r = rows["WS-12.F1"]
        m124 = dag["WS-12.4"]["mutex"]
        tasks.append({
            "id": "WS-12.F1", "phase": "A", "title": r["title"], "review": r["review"], "model": r["model"],
            "real_infra": True, "height": 0, "priority": 0,
            "mutex": sorted(set([k for k in m124 if "migration" in k]) | {
                "migrations/versions/014_safety.py", "tests/migrations/test_chain_real_pg.py",
                "suite:tests/migrations", "suite:services/safety_service",
                "services/safety_service/src/infrastructure/repository.py",
                "tests/realinfra/safety/test_mvp_041_safety_rls.py"}),
            "deps": sorted(set(r["deps"]) | {"WS-12.4", "WS-13.3", "WS-06.9"}),
            "extra_deps_rule": "plan (controller Ruling 2026-11-03),R-16,R-17,R-19",
            "external": False, "needs_network": False, "status": r["status"],
        })

    # R-25: phase F. The prep tasks wait for every phase A and B task (barrier step 0); the gate task waits for
    # phase A only, and phase B refuses to start until it is done.
    ids_a = sorted(t["id"] for t in tasks if t["phase"] == "A")
    ids_b = sorted(t["id"] for t in tasks if t["phase"] == "B")
    for tid, f in PHASE_F.items():
        deps = ids_a if f.get("gate") else ids_a + ids_b
        tasks.append({
            "id": tid, "phase": "F", "title": f["title"], "review": f["review"], "model": f["model"],
            "real_infra": f["real_infra"], "height": 0, "priority": 0,
            "mutex": sorted(f["mutex"]), "deps": sorted(set(deps) | set(f.get("after", []))),
            "extra_deps_rule": f["rule"], "external": False,
            "needs_network": bool(f.get("needs_network")), "status": "todo",
        })

    if status_override:
        for t in tasks:
            if t["id"] in status_override:
                t["status"] = status_override[t["id"]]
    heights = compute_heights(tasks)
    for t in tasks:
        t["height"] = heights[t["id"]]
    tasks.sort(key=lambda t: (t["phase"], -t["priority"], -t["height"], t["id"]))
    return tasks


def simulate(tasks, phase, drain_after=None, max_lanes=MAX_LANES, max_ri=MAX_RI):
    """Replay the continuous scheduler of w1-phase-wf.js on unit task durations.

    Every unfinished task of `phase` is dispatched in priority, height, review order (heights are recomputed over
    the live todo set at every pick, R-20) within the lane, real-infra and mutex limits. A task that Step 1 owns
    (external) is taken as finished at the start. Returns the starts with start and end ticks, the peaks, and
    (with drain_after) the dispatches before and after the end of that task, which are the two sittings."""
    done = {t["id"] for t in tasks if t["status"] == "done"}
    assumed = sorted(t["id"] for t in tasks if t.get("external") and t["id"] not in done)
    done |= set(assumed)
    todo = {t["id"]: dict(t) for t in tasks if t["phase"] == phase and t["id"] not in done}
    all_ids = {t["id"] for t in tasks}
    running = {}  # id -> end tick
    starts, now = [], 0
    peaks = {"max_running": 0, "max_real_infra": 0, "max_stacks": 0}
    while todo or running:
        view = [dict(t, status="done" if t["id"] in done else "todo") for t in tasks]
        h = compute_heights(view)
        keys = {k for i in running for k in todo[i]["mutex"]}
        ri = sum(todo[i]["real_infra"] for i in running)
        ready = [t for t in todo.values() if t["id"] not in running
                 and all(d in done or d not in all_ids for d in t["deps"])]
        ready.sort(key=lambda t: (-t["priority"], -h[t["id"]], REVIEW_RANK.get(t["review"], 3), t["id"]))
        for t in ready:
            if len(running) >= max_lanes:
                break
            if t["real_infra"] and ri >= max_ri:
                continue
            if set(t["mutex"]) & keys:
                continue
            running[t["id"]] = now + 1
            keys |= set(t["mutex"])
            ri += t["real_infra"]
            starts.append({"id": t["id"], "start": now, "end": now + 1, "height": h[t["id"]]})
        if not running:
            break
        peaks["max_running"] = max(peaks["max_running"], len(running))
        peaks["max_real_infra"] = max(peaks["max_real_infra"], sum(todo[i]["real_infra"] for i in running))
        peaks["max_stacks"] = max(peaks["max_stacks"], sum("stack:e2e" in todo[i]["mutex"] for i in running))
        now += 1
        for tid in [i for i, e in running.items() if e <= now]:
            done.add(tid)
            del running[tid]
            del todo[tid]
    out = dict(peaks, starts=starts, assumed_done=assumed, not_run=sorted(todo), ticks=now)
    if drain_after:
        cut = next((s["end"] for s in starts if s["id"] == drain_after), None)
        out["sitting_1"] = [s for s in starts if cut is None or s["start"] < cut]
        out["sitting_2"] = [s for s in starts if cut is not None and s["start"] >= cut]
    return out


def main(argv):
    repo = Path(argv[1])
    out = Path(argv[2])
    rows = load_tracker(repo)
    dag = json.loads((repo / "docs/mvp/exec-state/plan/schedule_dag.json").read_text(encoding="utf-8"))
    tasks = build_tasks(repo, rows)
    out.write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    ph = {}
    for t in tasks:
        ph.setdefault(t["phase"], []).append(t)
    for p, ts in sorted(ph.items()):
        print(p, len(ts), "tasks;", sum(t["status"] == "done" for t in ts), "done;",
              "models", {m: sum(t["model"] == m for t in ts) for m in {t["model"] for t in ts}},
              "review", {m: sum(t["review"] == m for t in ts) for m in {t["review"] for t in ts}},
              "RI", sum(t["real_infra"] for t in ts))
    missing = [t for t in rows if t not in dag and t != "WS-12.F1" and rows[t]["status"] != "done"]
    print("tracker rows not in DAG and not done:", missing[:20])
    ids = {t["id"] for t in tasks}
    for t in tasks:
        bad = [d for d in t["deps"] if d not in ids and rows.get(d, {}).get("status") != "done"]
        if bad:
            print("dep outside W1 and not done:", t["id"], bad)
    print("migrations-key holders:", [t["id"] for t in tasks if any("migration" in k for k in t["mutex"])])
    print("stack:e2e holders:", [t["id"] for t in tasks if "stack:e2e" in t["mutex"]])
    if "--simulate" in argv:
        sim = simulate(tasks, "A", drain_after="WS-06.8")
        print("phase A simulation (unit durations):", sim["ticks"], "ticks; assumed done:", sim["assumed_done"],
              "; peaks", {k: sim[k] for k in ("max_running", "max_real_infra", "max_stacks")})
        for s in sim["starts"]:
            print("  t%-2d %s (h%d)" % (s["start"], s["id"], s["height"]))
        print("  sitting 1:", [s["id"] for s in sim["sitting_1"]])
        print("  sitting 2:", [s["id"] for s in sim["sitting_2"]])
        print("  not run:", sim["not_run"])

    # --emit-run <out.js>: write a launchable copy of tools/w1-phase-wf.js with this schedule embedded.
    if "--emit-run" in argv:
        out_js = Path(argv[argv.index("--emit-run") + 1])
        src = (repo / "docs/mvp/exec-state/tools/w1-phase-wf.js").read_text(encoding="utf-8")
        marker = "/*SCHEDULE*/[]"
        assert src.count(marker) == 1, "schedule marker missing in w1-phase-wf.js"
        out_js.write_text(src.replace(marker, json.dumps(tasks)), encoding="utf-8")
        print("run file:", out_js, len(tasks), "tasks embedded")


if __name__ == "__main__":
    main(sys.argv)
