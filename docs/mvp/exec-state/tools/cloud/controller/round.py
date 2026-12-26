"""round.py <worktree>: print the groups of the testing round, "<name>\t<R|U>\t<paths>", and stop when a test file is in none or in two."""
import pathlib, sys
W = pathlib.Path(sys.argv[1]); G = []
def files(d): return sorted(str(f.relative_to(W)) for f in (W / d).rglob("test_*.py") if "__pycache__" not in f.parts)
SPLIT = {"orchestrator_service": 3, "user-service": 3, "therapy_service": 2, "diagnosis_service": 2, "safety_service": 2, "memory_service": 2}
for s in sorted(p.name for p in (W / "services").iterdir() if (p / "tests").is_dir()):
    f, n = files(f"services/{s}/tests"), SPLIT.get(s, 1)
    G += [(f"svc-{s}-{i}", "U", f[i::n]) for i in range(n)]
KEEP = {"tests/deploy/test_mvp_348_secrets_store.py", "tests/deploy/test_mvp_352_deploy_runbook.py"}  # one shared image tag
for d in sorted(p.name for p in (W / "tests").iterdir() if p.is_dir() and p.name not in ("e2e", "realinfra", "__pycache__", "logs")):
    f = files(f"tests/{d}")
    if d == "deploy": G += [("deploy-sops", "R", sorted(KEEP)), ("deploy-rest", "R", [x for x in f if x not in KEEP])]
    elif d == "clinical": G += [(f"clinical-{i}", "U", f[i::2]) for i in range(2)]
    elif f: G.append((d, "R" if d in ("migrations", "bootstrap", "scripts") else "U", f))
for d in sorted(p.name for p in (W / "tests/realinfra").iterdir() if p.is_dir() and p.name != "__pycache__"):
    if files(f"tests/realinfra/{d}"): G.append((f"pg-{d}", "R", files(f"tests/realinfra/{d}")))
G.append(("api-gateway", "U", files("infrastructure")))
G.append(("tests-top", "U", sorted(str(x.relative_to(W)) for x in (W / "tests").glob("test_*.py"))))
got = [x for _, _, f in G for x in f]
want = {x for d in ("services", "tests", "src", "scripts", "deploy", "infrastructure") for x in files(d)} - set(files("tests/e2e"))
bad = sorted(want ^ set(got)) + sorted({x for x in got if got.count(x) > 1})
if bad: sys.exit("not covered exactly once: " + ", ".join(bad))
print(f"{len(got)} files in {len(G)} groups; e2e apart: {len(files('tests/e2e'))}", file=sys.stderr)
for n, k, f in G: print(n, k, " ".join(f), sep="\t")
