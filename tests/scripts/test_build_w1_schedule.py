"""build_w1_schedule.py: the data side of the W1 scheduler (plan W1-next-steps 2.1 rows "Scheduler" and "Schedule").

It checks the rulings R-15 to R-21, R-22, R-24, R-25, R-29 and R-30 as data in the built rows, the live height of
R-20, and a phase-A simulation from the current done set. The rows are built from the live TRACKER and
schedule_dag.json, but every status the tests rely on is injected, so a task that completes later does not turn
a test red.
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "docs" / "mvp" / "exec-state" / "tools" / "build_w1_schedule.py"

# The 22 phase-A tasks that are open at the start of plan section 4 (WS-12.3 is owned by Step 1).
REMAINING_A = {
    "WS-06.4", "WS-06.5", "WS-06.6", "WS-06.7", "WS-06.8", "WS-06.9", "WS-06.10", "WS-06.14",
    "WS-03.6", "WS-03.19", "WS-04.6", "WS-04.7", "WS-05.8", "WS-05.9", "WS-05.21", "WS-05.22",
    "WS-07.5", "WS-07.7", "WS-12.4", "WS-13.3", "WS-14.4", "WS-12.F1",
}
# Plan section 4: the order in which the controller dispatches them (D01 to D19).
PLAN_SITTING_1 = ["WS-06.5", "WS-03.6", "WS-06.6", "WS-03.19", "WS-06.4", "WS-07.7", "WS-05.21", "WS-06.7",
                  "WS-05.8", "WS-06.8", "WS-14.4"]
PLAN_SITTING_2 = ["WS-04.7", "WS-06.9", "WS-12.4", "WS-13.3", "WS-05.9", "WS-06.10", "WS-05.22", "WS-06.14",
                  "WS-07.5", "WS-04.6", "WS-12.F1"]


def _load():
    spec = importlib.util.spec_from_file_location("build_w1_schedule", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_w1_schedule"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bws():
    return _load()


@pytest.fixture(scope="module")
def rows(bws):
    return bws.load_tracker(ROOT)


@pytest.fixture(scope="module")
def tasks(bws, rows):
    """The built rows with the plan-section-4 starting point: phase A has only REMAINING_A open."""
    status = {}
    built = bws.build_tasks(ROOT, rows)
    for t in built:
        if t["phase"] == "A":
            status[t["id"]] = "todo" if t["id"] in REMAINING_A else "done"
        else:
            status[t["id"]] = "todo"
    return bws.build_tasks(ROOT, rows, status_override=status)


@pytest.fixture(scope="module")
def by_id(tasks):
    return {t["id"]: t for t in tasks}


# ---------- row contract ----------

def test_every_row_has_the_scheduler_fields(tasks):
    need = {"id", "phase", "title", "review", "model", "real_infra", "height", "mutex", "deps",
            "extra_deps_rule", "status", "priority"}
    for t in tasks:
        assert need <= set(t), (t["id"], need - set(t))
        assert t["phase"] in {"A", "B", "F"}
        assert t["review"] in {"safety-critical", "security-critical", "standard"}
        assert t["model"] in {"opus", "sonnet", "haiku"}
        assert isinstance(t["priority"], int)
        assert isinstance(t["mutex"], list) and isinstance(t["deps"], list)


def test_ids_are_unique_and_every_dep_resolves(tasks, rows):
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    known = set(ids)
    for t in tasks:
        for d in t["deps"]:
            assert d in known or rows.get(d, {}).get("status") == "done", (t["id"], d)


def test_no_dependency_cycle(tasks):
    deps = {t["id"]: set(t["deps"]) for t in tasks}
    state = {}

    def visit(n, trail):
        if state.get(n) == 2 or n not in deps:
            return
        assert state.get(n) != 1, "cycle: " + " > ".join(trail + [n])
        state[n] = 1
        for d in deps[n]:
            visit(d, trail + [n])
        state[n] = 2

    for n in deps:
        visit(n, [])


# ---------- rulings as data ----------

def test_r15_full_stack_tasks_hold_the_stack_key(by_id):
    for tid in ("WS-05.21", "WS-04.6", "WS-05.8", "WS-05.9", "WS-05.22"):
        assert "stack:e2e" in by_id[tid]["mutex"], tid
    for tid in ("WS-03.6", "WS-03.19", "WS-04.7"):
        assert "stack:e2e" not in by_id[tid]["mutex"], tid


def test_r15_r29_container_tasks_stay_real_infra(by_id):
    for tid in ("WS-03.6", "WS-03.19", "WS-04.7", "WS-05.21"):
        assert by_id[tid]["real_infra"] is True, tid


def test_r16_schema_lane_order(by_id):
    assert "WS-14.4" in by_id["WS-12.4"]["deps"]
    assert "WS-12.4" in by_id["WS-13.3"]["deps"]
    assert {"WS-12.4", "WS-13.3", "WS-06.9"} <= set(by_id["WS-12.F1"]["deps"])


def test_r17_rls_deferred_file_is_declared(by_id):
    for tid in ("WS-14.4", "WS-13.3", "WS-12.F1"):
        assert "tests/migrations/test_chain_real_pg.py" in by_id[tid]["mutex"], tid


def test_r18_alert_rules_land_before_the_alertmanager_overlay(by_id):
    t = by_id["WS-05.9"]
    assert {"WS-05.8", "WS-04.7"} <= set(t["deps"])
    assert "src/solace_testing/e2e.py" in t["mutex"]
    assert "tests/solace_testing/test_mvp_039_e2e_helpers.py" in t["mutex"]
    assert "src/solace_testing/e2e.py" in by_id["WS-05.8"]["mutex"]


def test_r19_safety_rls_task_keys(by_id):
    m = by_id["WS-12.F1"]["mutex"]
    assert "suite:services/safety_service" in m
    assert "suite:services/safety_service/tests" not in m
    assert "services/safety_service/src/infrastructure/repository.py" in m
    assert "migrations/versions/014_safety.py" in m
    assert by_id["WS-12.F1"]["phase"] == "A" and by_id["WS-12.F1"]["real_infra"] is True


def test_r21_boot_env_generator_is_declared_by_ws_03_6(by_id):
    assert "scripts/test/gen_e2e_env.py" in by_id["WS-03.6"]["mutex"]


def test_r22_models(by_id):
    for tid in ("WS-06.10", "WS-05.21", "WS-12.11", "WS-12.18"):
        assert by_id[tid]["model"] == "opus", tid
    for tid in ("WS-14.4", "WS-11.3", "WS-13.11"):
        assert by_id[tid]["model"] == "sonnet", tid


def test_r24_pick_order_priorities(by_id):
    p = {tid: t["priority"] for tid, t in by_id.items()}
    assert p["WS-12.18"] > p["WS-12.6"]
    assert p["WS-12.8"] > p["WS-12.7"]
    for first in ("WS-11.3", "WS-11.5"):
        for later in ("WS-10.6", "WS-10.7"):
            assert p[first] > p[later], (first, later)
    for other in ("WS-14.5", "WS-14.6", "WS-14.8", "WS-14.9"):
        assert p["WS-14.7"] > p[other], other
    boosted = {"WS-12.18", "WS-12.8", "WS-11.3", "WS-11.5", "WS-14.7"}
    assert all(v == 0 for tid, v in p.items() if tid not in boosted)


def test_r25_phase_f_tasks(by_id):
    want = {
        "WS-05.F2": ("opus", True, "stack:e2e", "tests/e2e/test_crisis_alert_e2e.py"),
        "WS-12.F2": ("opus", False, "docs/CLINICAL-VALIDATION.md", None),
        "WS-12.F3": ("opus", False, "suite:tests/integration", None),
        "WS-03.F2": ("sonnet", False, "tests/security/test_config_secrets_hardening.py", None),
        "WS-13.F2": ("sonnet", False, "requirements.lock", "requirements-dev.lock"),
    }
    for tid, (model, ri, key, key2) in want.items():
        t = by_id[tid]
        assert t["phase"] == "F", tid
        assert t["model"] == model, tid
        assert t["real_infra"] is ri, tid
        assert key in t["mutex"], (tid, key)
        if key2:
            assert key2 in t["mutex"], (tid, key2)
        assert t["status"] == "todo" and t["title"], tid
        assert "R-25" in t["extra_deps_rule"] or "R-30" in t["extra_deps_rule"], tid
    assert by_id["WS-03.F2"]["review"] == "security-critical"
    assert by_id["WS-13.F2"]["review"] == "security-critical"
    assert by_id["WS-05.F2"]["review"] == "safety-critical"
    assert by_id["WS-12.F3"]["review"] == "safety-critical"
    # F2 and F3 of WS-12 both need the lexicon record, so they follow the WS-12.3 close.
    assert "WS-12.3" in by_id["WS-12.F2"]["deps"] and "WS-12.3" in by_id["WS-12.F3"]["deps"]


def test_r30_aiosmtplib_bump_is_the_phase_b_gate(by_id, tasks):
    gate = by_id["WS-13.F2"]
    phase_a = {t["id"] for t in tasks if t["phase"] == "A"}
    assert phase_a <= set(gate["deps"]), phase_a - set(gate["deps"])
    assert "WS-13.F2" in by_id["WS-13.7"]["deps"]
    assert "R-30" in gate["extra_deps_rule"]


def test_ws_12_3_is_owned_by_step_1(by_id):
    t = by_id["WS-12.3"]
    assert t["external"] is True
    assert "WS-12.3" in by_id["WS-05.22"]["deps"]
    assert all("external" not in by_id[i] or by_id[i]["external"] is False for i in REMAINING_A)


def test_phase_counts_match_the_plan(tasks):
    n = {p: sum(t["phase"] == p for t in tasks) for p in "ABF"}
    assert n["A"] == 35 and n["B"] == 35 and n["F"] == 5
    ri_b = sorted(t["id"] for t in tasks if t["phase"] == "B" and t["real_infra"])
    assert ri_b == ["WS-12.9", "WS-13.10", "WS-13.4", "WS-13.8", "WS-14.5", "WS-14.6", "WS-14.8", "WS-14.9"]


# ---------- R-20: heights over the live todo set ----------

def test_heights_are_recomputed_over_the_todo_set(bws):
    ts = [
        {"id": "a", "phase": "A", "deps": [], "status": "todo"},
        {"id": "b", "phase": "A", "deps": ["a"], "status": "todo"},
        {"id": "c", "phase": "A", "deps": ["b"], "status": "todo"},
        {"id": "d", "phase": "A", "deps": ["a"], "status": "todo"},
        {"id": "x", "phase": "B", "deps": ["c"], "status": "todo"},
    ]
    h = bws.compute_heights(ts)
    assert h == {"a": 3, "b": 2, "c": 1, "d": 1, "x": 1}
    ts[1]["status"] = "done"
    h = bws.compute_heights(ts)
    assert h["a"] == 2 and h["c"] == 1 and h["b"] == 0  # a finished task has no height
    ts[0]["status"] = "done"
    assert bws.compute_heights(ts)["c"] == 1


def test_built_heights_follow_the_live_remaining_set(by_id):
    # 06.5 > 06.6 > 06.7 > 06.8 > 06.9 > 06.10 > 06.14 is the longest chain left in phase A.
    assert by_id["WS-06.5"]["height"] == 7
    assert by_id["WS-06.14"]["height"] == 1
    assert by_id["WS-06.3"]["height"] == 0  # done, so it has no height
    assert by_id["WS-05.21"]["height"] == 4  # 05.21 > 05.8 > 05.9 > 05.22


# ---------- phase-A simulation ----------

def test_simulation_dispatches_every_remaining_task_within_the_caps(bws, tasks):
    sim = bws.simulate(tasks, "A")
    started = [s["id"] for s in sim["starts"]]
    assert set(started) == REMAINING_A
    assert len(started) == len(set(started))
    assert sim["max_running"] <= 6 and sim["max_real_infra"] <= 2 and sim["max_stacks"] <= 1
    assert sim["not_run"] == []


def test_simulation_respects_dependencies_and_mutexes(bws, tasks, by_id):
    sim = bws.simulate(tasks, "A")
    order = {s["id"]: i for i, s in enumerate(sim["starts"])}
    finish = {s["id"]: s["end"] for s in sim["starts"]}
    for s in sim["starts"]:
        for d in by_id[s["id"]]["deps"]:
            if d in finish:
                assert finish[d] <= s["start"], (s["id"], d)
    for a in sim["starts"]:
        for b in sim["starts"]:
            if a["id"] < b["id"] and a["start"] < b["end"] and b["start"] < a["end"]:
                assert not set(by_id[a["id"]]["mutex"]) & set(by_id[b["id"]]["mutex"]), (a["id"], b["id"])
    assert order  # non-empty


def test_simulation_keeps_the_plan_section_4_order_constraints(bws, tasks):
    sim = bws.simulate(tasks, "A")
    first = {s["id"]: i for i, s in enumerate(sim["starts"])}
    # R-16: schema lane 14.4 (012), 12.4 (014), 13.3 (015), then 12.F1.
    assert first["WS-14.4"] < first["WS-12.4"] < first["WS-13.3"] < first["WS-12.F1"]
    assert first["WS-04.7"] < first["WS-05.9"]  # R-18
    assert first["WS-05.21"] < first["WS-05.8"] < first["WS-05.9"] < first["WS-05.22"]  # R-5
    assert first["WS-06.5"] < first["WS-06.6"] < first["WS-06.7"] < first["WS-06.8"] < first["WS-06.9"]
    # R-19: 12.F1 runs after 06.9 as well, and is the last of its lane.
    assert first["WS-06.9"] < first["WS-12.F1"]
    assert first["WS-12.F1"] == max(first[t] for t in ("WS-12.4", "WS-13.3", "WS-14.4", "WS-12.F1"))


def test_simulation_sitting_split_matches_plan_section_4(bws, tasks):
    """Plan section 4 splits the 22 tasks at WS-06.8: 11 before the drain and 11 after.

    The sitting-1 set is everything dispatched before the WS-06.8 drain. The simulation gives every task one tick,
    so it cannot show that WS-06.8 (the longest task) runs while WS-05.8 starts at D08: with two real-infra lanes
    full at the tick where 05.21 ends, 05.8 waits one tick and lands in sitting 2. That is the one known
    difference, pinned here so that any other drift from the plan's rounds turns this test red."""
    sim = bws.simulate(tasks, "A", drain_after="WS-06.8")
    s1 = {s["id"] for s in sim["sitting_1"]}
    s2 = {s["id"] for s in sim["sitting_2"]}
    known = {"WS-05.8"}
    assert set(PLAN_SITTING_1) - s1 == known and s1 - set(PLAN_SITTING_1) == set()
    assert s2 - set(PLAN_SITTING_2) == known and set(PLAN_SITTING_2) - s2 == set()


def test_simulation_from_the_live_tracker_skips_done_and_external(bws, rows):
    live = bws.build_tasks(ROOT, rows)
    sim = bws.simulate(live, "A")
    started = {s["id"] for s in sim["starts"]}
    assert "WS-12.3" not in started
    assert all(t["status"] != "done" for t in live if t["id"] in started)


# ---------- file encoding ----------

def test_tool_source_is_utf8_without_a_bom():
    raw = TOOL.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "build_w1_schedule.py must be UTF-8 without a BOM"
    raw.decode("utf-8")


# ---------- CLI ----------

def test_cli_writes_the_schedule_and_the_run_file(tmp_path):
    out = tmp_path / "sched.json"
    run = tmp_path / "run.js"
    r = subprocess.run([sys.executable, str(TOOL), str(ROOT), str(out), "--emit-run", str(run)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert {t["phase"] for t in data} == {"A", "B", "F"}
    js = run.read_text(encoding="utf-8")
    assert "/*SCHEDULE*/[]" not in js and "WS-13.F2" in js
    assert re.search(r"WS-05\.F2", js)
