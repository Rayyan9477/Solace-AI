export const meta = {
  name: 'mvp-wave-phase',
  description: 'Run one phase of an MVP wave (A, B or F): dispatch ready tasks (max 6 lanes, 2 real-infra, mutex-disjoint), implement, review with skeptic panels, fix, track. No agent makes a git write; the run ends with a commit script for the owner.',
  whenToUse: 'Local Windows controller run of W1 phase A, B or F. args: { phase: "A"|"B"|"F", schedule?, drain_at?, no_docker?, floors?, require_clean?, run_id?, repo?, wf_dir?, external_done?, poll_minutes?, agy_gate? }',
  phases: [
    { title: 'Preflight', detail: 'read-only: branch, HEAD, baseline dirty list, disk floors, done set' },
    { title: 'Dispatch', detail: 'implement, review, skeptics, fix rounds, per task; bookkeeping after each task' },
    { title: 'Gate', detail: 'the sitting AGY gate on the latest checkpoint tree (R-26)' },
    { title: 'Phase close', detail: 'report, LOG, README, PR body, commit script, owner commands' },
  ],
}

const ARGS = (typeof args === 'object' && args) || {}
const REPO = ARGS.repo || 'D:/Repo/Contextual-Chatbot'
const WF = ARGS.wf_dir || 'D:/tmp/mvp-exec/wf'
const EXTERNAL_DONE = ARGS.external_done || WF + '/external-done.json'
const PY = 'C:/Users/rayyan.a/AppData/Local/anaconda3/python.exe'
const TOOLS = 'docs/mvp/exec-state/tools'
// A generated run file (tools/build_w1_schedule.py --emit-run) replaces the EMBEDDED_SCHEDULE literal with
// plan/W1-schedule.json, so a launch needs only { phase }.
const EMBEDDED_SCHEDULE = /*SCHEDULE*/[]
const PHASE = ARGS.phase || 'A'
const SCHEDULE = ARGS.schedule || EMBEDDED_SCHEDULE
const BASELINE = 'docs/mvp/exec-state/reports/W1-entry-baseline.md'
const MAX_LANES = 6
const MAX_RI = ARGS.no_docker ? 0 : 2
const MAX_FIX_ROUNDS = 3          // in-lane rounds (D18)
const FRESH_OPUS_ROUNDS = 1       // R-23: one more round, always Opus, before a task is blocked
const DRAIN_AT = ARGS.drain_at || ''  // local time yyyy-MM-ddTHH:mm:ss; after it, no new task is dispatched
const POLL_MIN = ARGS.poll_minutes || 25
const MAX_POLLS = ARGS.max_polls || 48
const FLOOR_C = ARGS.floors === 'step2' ? 40 : 5   // GB free; plan 2.1 Preflight, D1
const FLOOR_D = ARGS.floors === 'step2' ? 10 : 2
const AGY_GATE = ARGS.agy_gate !== false
const T0 = Date.now()

// ---------- schemas ----------
const STR = { type: 'string' }
const STRS = { type: 'array', items: STR }
const FINDING = {
  type: 'object',
  properties: {
    id: STR, severity: { type: 'string', enum: ['important', 'minor'] }, file: STR, line: { type: 'integer' },
    problem: STR, failure_scenario: STR, fix: STR, evidence: STR,
  },
  required: ['id', 'severity', 'file', 'line', 'problem', 'failure_scenario', 'fix', 'evidence'],
}
const PRE_SCHEMA = {
  type: 'object',
  properties: {
    ok: { type: 'boolean' }, abort_reason: STR, branch: STR, head: STR, now: STR, baseline_dirty: STRS,
    c_free_gb: { type: 'number' }, d_free_gb: { type: 'number' }, docker_ok: { type: 'boolean' },
    done_ids: STRS, external_ids: STRS, notes: STR,
  },
  required: ['ok', 'abort_reason', 'branch', 'head', 'now', 'baseline_dirty', 'c_free_gb', 'd_free_gb', 'docker_ok', 'done_ids', 'external_ids', 'notes'],
}
const IMPL_SCHEMA = {
  type: 'object',
  properties: {
    status: { type: 'string', enum: ['DONE', 'DONE_WITH_CONCERNS', 'BLOCKED'] },
    files_changed: STRS, start_tree: STR, head_tree: STR, review_package: STR, report_path: STR,
    red_evidence: STR, green_evidence: STR, concerns: STR, rulings: STRS,
  },
  required: ['status', 'files_changed', 'start_tree', 'head_tree', 'review_package', 'report_path', 'red_evidence', 'green_evidence', 'concerns', 'rulings'],
}
const REVIEW_SCHEMA = {
  type: 'object',
  properties: {
    spec_verdict: { type: 'string', enum: ['PASS', 'FAIL'] },
    quality_verdict: { type: 'string', enum: ['APPROVED', 'CHANGES_REQUESTED'] },
    findings: { type: 'array', items: FINDING },
  },
  required: ['spec_verdict', 'quality_verdict', 'findings'],
}
const VERDICT = {
  type: 'object',
  properties: { refuted: { type: 'boolean' }, severity_ok: { type: 'boolean' }, reason: STR },
  required: ['refuted', 'severity_ok', 'reason'],
}
const FIX_SCHEMA = {
  type: 'object',
  properties: {
    items: {
      type: 'array',
      items: {
        type: 'object',
        properties: { id: STR, result: { type: 'string', enum: ['fixed', 'parked', 'blocked'] }, evidence: STR, ruling: STR },
        required: ['id', 'result', 'evidence', 'ruling'],
      },
    },
    files_changed: STRS, review_package: STR, report_path: STR,
  },
  required: ['items', 'files_changed', 'review_package', 'report_path'],
}
const REREVIEW_SCHEMA = {
  type: 'object',
  properties: {
    prior: {
      type: 'array',
      items: { type: 'object', properties: { id: STR, closed: { type: 'boolean' }, note: STR }, required: ['id', 'closed', 'note'] },
    },
    new_findings: { type: 'array', items: FINDING },
  },
  required: ['prior', 'new_findings'],
}
const BOOK_SCHEMA = {
  type: 'object',
  properties: {
    files_listed: STRS,
    shared: { type: 'array', items: { type: 'object', properties: { path: STR, owner: STR }, required: ['path', 'owner'] } },
    unowned_dirty: STRS, baseline_warnings: STRS, parse_ok: { type: 'boolean' },
    tool_exit: { type: 'integer' }, tool_error: STR,
    done_ids: STRS, external_ids: STRS, now: STR, notes: STR,
  },
  required: ['files_listed', 'shared', 'unowned_dirty', 'baseline_warnings', 'parse_ok', 'tool_exit', 'tool_error', 'done_ids', 'external_ids', 'now', 'notes'],
}
const POLL_SCHEMA = {
  type: 'object',
  properties: { done_ids: STRS, external_ids: STRS, now: STR },
  required: ['done_ids', 'external_ids', 'now'],
}
const GATE_SCHEMA = {
  type: 'object',
  properties: {
    status: { type: 'string', enum: ['ran', 'skipped'] }, error: STR, tree: STR, report_path: STR, review_package: STR,
    findings: { type: 'array', items: FINDING },
  },
  required: ['status', 'error', 'tree', 'report_path', 'review_package', 'findings'],
}
const CLOSE_SCHEMA = {
  type: 'object',
  properties: {
    script_path: STR, pr_body_path: STR, report_path: STR, parse_ok: { type: 'boolean' },
    script_held: { type: 'boolean' }, warnings: STRS, owner_summary: STR,
  },
  required: ['script_path', 'pr_body_path', 'report_path', 'parse_ok', 'script_held', 'warnings', 'owner_summary'],
}
const HOLD_SCHEMA = {
  type: 'object',
  properties: { script_held: { type: 'boolean' }, held_path: STR, note: STR },
  required: ['script_held', 'held_path', 'note'],
}

// ---------- the call wrapper (plan 2.1 "Lane code") ----------
// Every agent goes through call(). A null (content filter or crash, or a throw) is counted. twice() retries a null once,
// narrowed to ids only; a second null is the caller's to turn into a blocked task with a Ruling.
const tally = { by_role: {}, nulls: 0, retries: 0, wall_ms: 0 }
async function call(role, prompt, opts) {
  tally.by_role[role] = (tally.by_role[role] || 0) + 1
  let r = null
  try { r = await agent(prompt, opts) } catch (e) { r = null }
  if (!r) tally.nulls++
  return r || null
}
async function twice(role, label, schema, model, full, narrow) {
  const first = await call(role, full, { label, phase: 'Dispatch', schema, model })
  if (first) return first
  tally.retries++
  return call(role + '-retry', narrow, { label: role + '-retry:' + label.split(':').slice(1).join(':'), phase: 'Dispatch', schema, model })
}

// ---------- shared context ----------
const COMMON = `You are one agent in an unattended workflow running phase ${PHASE} of Wave 1 (W1, the patient-safety crisis path) of the Solace-AI MVP remediation program. The owner is away; nobody will answer questions. Decide ambiguities yourself and report each decision as a line "Ruling: <what> - <why> - <cost if wrong>" in your returned data (the bookkeeping agent writes the ledger; do not write it yourself).

Git rules (owner rule, binding):
- No agent makes a git write (staging, committing, pushing, switching, branching, stashing, resetting, restoring, rebasing, merging, tagging, cleaning) and no agent runs the GitHub CLI. The owner commits from a script this run writes.
- Read-only git is fine: status, log, show, diff, ls-files, rev-parse, cat-file. A tree checkpoint is fine only through: ${PY} ${TOOLS}/mvp_exec.py checkpoint "<label>" (temporary index; no commit or ref).
- ${TOOLS}/restore_from_tree.py is for the controller only. Never use it, and never revert or edit a file outside your declared paths.
- Other lanes' uncommitted work is in the same working tree. Leave it alone.
- Cite crisis content (phrases, patterns) by rule id and finding id only. Never echo phrase text in a report, a ruling or returned data.
${ARGS.no_docker ? '- NO DOCKER in this run (owner instruction): never start Docker Desktop or any container, and never run real-infra or E2E tests (SOLACE_REQUIRE_REALINFRA, tests/realinfra, tests/e2e, docker compose). If your brief or regression includes them, run only the unit parts and list the real-infra parts as not run in your report. Reviewers must not ask for them in this run.\n' : ''}
Environment (Windows; repo ${REPO}):
- Use the PowerShell tool; the Bash tool's hook breaks on ';' and quotes. Work from ${REPO}.
- Test Python: D:/tmp/mvp-exec/venv/Scripts/python.exe. Repo tools (mvp_exec.py, mvp_docs.py, pick_ready.py) run with ${PY}. Never pip install into anaconda or system-wide.
- Unit command for a path P: $env:PYTHONPATH="${REPO};${REPO}/src"; $env:ENVIRONMENT="test"; $env:TELEMETRY_ENABLED="false"; & "D:/tmp/mvp-exec/venv/Scripts/python.exe" -m pytest P -o "addopts=" -p no:logging -q
- E2E and real-infra commands: "Global Constraints" of docs/superpowers/plans/2026-10-18-mvp-remediation/WS-05-realinfra-harness-e2e.md (real infra: SOLACE_REQUIRE_REALINFRA=1).
- Where a plan or brief says checkpoint.ps1 or D:/tmp/mvp-exec/tools, use ${PY} ${TOOLS}/mvp_exec.py checkpoint <label> instead (ruling R-12). mvp_exec.py subcommands act when called and have no --help: checkpoint <label>, review-package <base> <head> <name> [paths], extract-brief <task>, ledger "<line>".
- Up to 6 task lanes share this working tree, each on files no other lane touches. If a regression fails in files you did not touch, wait a few minutes and re-run once. If it still fails outside your files, it is cross-talk from another lane (plan section 5.3): say so in your report, and do not edit those files.
- The failures that already existed when W1 started are listed in ${BASELINE}, along with the "Known baseline red" list in CLAUDE.md. They are not yours to fix unless your brief says so; anything else red after your change is yours.
- Commands longer than about 9 minutes: run them in the background and wait for completion.

Binding rules (CLAUDE.md):
- TDD: a real failing test first (paste the RED output), then GREEN, then the regression the brief names. Verify before you claim done.
- Never open, print or commit .env files or secret values; log names only. Synthetic data only.
- Security fails closed: strict environments (staging, production) refuse unsafe settings; dev and test boot with compose defaults.
- Never weaken, skip, xfail or delete a test, and never relax a guard, to get green.
- Platform facts in CLAUDE.md (IF-01 lifespan shape, solace_app pool, NULLIF RLS, bare imports, strictness) are binding.
- W1 pre-flight rulings R-1 to R-13 are in docs/mvp/exec-state/plan/W1-preflight-scan.md, part 3. The later rulings R-14 to R-35 are in docs/mvp/exec-state/plan/W1-next-steps-plan.md. Read the rows that name your task. Also read open entries in docs/mvp/exec-state/ledger/handoffs.md that name your task.
- Docker: never prune volumes or tagged images, never docker rmi -f <id>, never docker compose down -v on the default dev project. Leave no containers or volumes from your runs.
- Your final message is data for the workflow, not prose for a human. Fill every schema field; use "" or [] when empty.
`

const LENS_TEXT = {
  spec: 'Spec and quality lens: does the diff do exactly what the brief requires (its tests, files, interfaces and exact values), and nothing else? Are the tests meaningful (would they fail if the change were reverted)? Does the style match the surrounding code? Are the rulings well-formed?',
  security: 'Security lens: look for fail-open paths, auth or service-token scope misuse, strict versus dev drift, RLS or acting_as_user gaps, secrets or PHI in logs, events or error bodies, and input variants that bypass a check (encodings, case, blank or unset values). For each test, would it fail if the fix were reverted?',
  crisis: 'Crisis-path lens: could this change let a crisis message go unscreened, return no resources, or let an alert be lost, duplicated, delayed or sent with message text? Check redelivery, restart, partial failure, ordering between the outbox commit and the response, and readiness that lies. Do the tests prove the failure modes, not only the happy path?',
}
const LENSES = {
  standard: [{ key: 'spec', model: 'sonnet' }],
  'security-critical': [{ key: 'spec', model: 'sonnet' }, { key: 'security', model: 'opus' }],
  'safety-critical': [{ key: 'spec', model: 'sonnet' }, { key: 'crisis', model: 'opus' }],
}
const VOTER_LENSES = [
  'Reproduce lens: try to show from the actual code, config or a cheap unit test that the claimed failure scenario cannot happen.',
  'Spec lens: check whether the brief, an interface contract, a ledger Ruling (docs/mvp/exec-state/ledger/progress.md) or a later task in the plan makes the behaviour intended or out of scope for this task.',
  'Severity lens: assume the defect is real and decide whether the stated severity is right; refute if the scenario needs conditions that cannot occur in this program.',
]

const modelOf = t => (t.model === 'opus' ? 'opus' : 'sonnet')
const briefPath = t => (t.briefless ? '(none: the findings are self-contained)' : 'docs/mvp/exec-state/briefs/' + t.id + '-brief.md')
const NARROW = `NARROWED RETRY: the previous agent for this step returned nothing (a content filter or a crash). Work in small steps. Your report, rulings and returned data carry ids only (task id, finding id, rule id, file:line); quote no phrase or pattern text. `

// ---------- prompts ----------
const IMPL = t => COMMON + `
Task ${t.id}: ${t.title}
Review class: ${t.review}. Real infra: ${t.real_infra && !ARGS.no_docker ? 'yes' : 'no'}.
Your requirements are in ${briefPath(t)}. Read it first: it holds the exact values to use verbatim. If it is missing, run mvp_exec.py extract-brief ${t.id}.${PHASE === 'B' ? '\nThis is a service task: also follow docs/mvp/exec-state/briefs/phaseB-common.md.' : ''}
Also read docs/mvp/exec-state/briefs/W1-dispatch-overrides.md if it exists.
Steps:
1. Run mvp_exec.py checkpoint "${t.id}:start" and note the tree id it prints (start_tree).
2. Follow the brief's steps. Write the failing test, run it and paste the real RED. Implement, then run to GREEN, then the brief's regression.
3. Edit only the files the brief declares. If another file is unavoidable, keep the edit minimal and report a Ruling.
4. Run mvp_exec.py checkpoint "${t.id}:head" and note the tree id (head_tree).
5. Write docs/mvp/exec-state/reports/${t.id}-report.md: what you did, RED and GREEN evidence, regression counts, files, start and head trees, rulings and concerns.
6. Make the review package: mvp_exec.py review-package <start tree> <head tree> ${t.id} <every file you changed>. Return the path it prints.
Do not dispatch subagents. Return BLOCKED (with the reason in concerns) only when you cannot finish; say exactly what is missing.`

const IMPL_NARROW = t => COMMON + `
${NARROW}
Task ${t.id}. Read ${briefPath(t)} (or run mvp_exec.py extract-brief ${t.id}) and do exactly what it says, with the same steps as a normal implementer: checkpoint "${t.id}:start", a real RED, GREEN, the brief's regression, checkpoint "${t.id}:head", the report docs/mvp/exec-state/reports/${t.id}-report.md, and the review package. The task title is not repeated here. If the brief names phrase or pattern entries, work from ids only, in batches of at most 6 entries. Do not dispatch subagents. Return ids only in every text field.`

const REVIEW = (t, impl, lens) => COMMON + `
You are a task reviewer; read-only. Do not edit files; cheap unit tests are fine.
Task ${t.id}: ${t.title} (review class ${t.review}).
Read the brief ${briefPath(t)}, the implementer's report ${impl.report_path} and the review package ${impl.review_package} (commit list, stat and full diff).
${LENS_TEXT[lens.key]}
Report only real defects with evidence, and try to refute each candidate yourself before you report it. Use ids like ${t.id.replace('WS-', 'W').replace('.', '')}-${lens.key.slice(0, 3).toUpperCase()}-1. spec_verdict is PASS when the task's required behaviour is present. quality_verdict is APPROVED when no important finding remains.`

const REVIEW_NARROW = (t, impl, lens) => COMMON + `
${NARROW}
You are the ${lens.key} reviewer for task ${t.id}; read-only. Read the review package ${impl.review_package} and the report ${impl.report_path}, apply the ${lens.key} lens, and report only real defects with file:line, using ids like ${t.id.replace('WS-', 'W').replace('.', '')}-${lens.key.slice(0, 3).toUpperCase()}-1.`

const VOTE = (t, f, i) => COMMON + `
You are a skeptic; read-only. Try to REFUTE this finding from the review of task ${t.id} (brief ${briefPath(t)}). Default to refuted=true if, after checking the code, you are not convinced it is real.
${VOTER_LENSES[i % VOTER_LENSES.length]}
Finding:
${JSON.stringify(f, null, 1)}`

const VOTE_NARROW = (t, f, i) => COMMON + `
${NARROW}
You are a skeptic; read-only. Finding ${f.id} of task ${t.id} is at ${f.file}:${f.line}. Read it there and in the review package, then try to refute it. ${VOTER_LENSES[i % VOTER_LENSES.length]} Default to refuted=true if you are not convinced it is real.`

const FIX = (t, impl, open, r, fresh) => COMMON + `
${fresh ? 'This is the fresh-Opus round (R-23): a new agent, with no earlier context. ' : ''}Fix round ${r} for task ${t.id}: ${t.title} (review class ${t.review}).
Read the brief ${briefPath(t)}, the report ${impl.report_path} and the review package ${impl.review_package}.
Each finding below survived a skeptic majority. For each one: reproduce it, write the failing test, fix the root cause, and run the brief's regression.
You may park only a minor finding that touches none of safety, PHI or security, with a Ruling (result=parked, ruling filled in). Everything else is fixed or blocked with evidence.
Checkpoint "${t.id}:fix${r}-start" before and "${t.id}:fix${r}-head" after. Append a "Fix round ${r}" section to ${impl.report_path}. Make a review package of the fix diff: review-package <start> <head> ${t.id}-fix${r} <files>.
Findings:
${JSON.stringify(open, null, 1)}`

const FIX_NARROW = (t, impl, f, r) => COMMON + `
${NARROW}
Fix round ${r}, task ${t.id}, finding ${f.id} (${f.severity}) at ${f.file}:${f.line}. Read the finding in the review package ${impl.review_package} and the report ${impl.report_path}; its text is not repeated here. Reproduce it with a failing test, fix the root cause, run the brief's regression (${briefPath(t)}). Checkpoint "${t.id}:fix${r}-${f.id}-start" and "-head", append a short section to ${impl.report_path}, and make a review package of the fix diff: review-package <start> <head> ${t.id}-fix${r}-${f.id} <files>. Return one item for ${f.id} only.`

const REREVIEW = (t, fx, open, model) => COMMON + `
Scoped re-review for task ${t.id} (review class ${t.review}); read-only, cheap unit tests allowed.
Read the fix package ${fx.review_package} and the report ${fx.report_path}.
1. For each prior finding below, set closed to true or false, with a one-line note naming the test and the code line.
2. Then look only at the fix diff for new defects. Would a test fail if the fix were reverted? Was a guard relaxed or a test weakened? Report only findings with evidence.
Prior findings:
${JSON.stringify(open.map(f => ({ id: f.id, severity: f.severity, file: f.file, problem: f.problem })), null, 1)}
Fix result:
${JSON.stringify(fx.items, null, 1)}`

const REREVIEW_NARROW = (t, fx, open) => COMMON + `
${NARROW}
Scoped re-review for task ${t.id}; read-only. Read the fix package ${fx.review_package} and the report ${fx.report_path}. For each prior finding id, set closed true or false with a one-line note (file:line); then report new defects in the fix diff only, by id and file:line. Prior finding ids: ${open.map(f => f.id).join(', ')}.`

// ---------- preflight ----------
phase('Preflight')
const pre = await call('preflight', COMMON + `
Stage: preflight. It is read-only: edit no file and make no git write.
1. branch = git rev-parse --abbrev-ref HEAD (it prints HEAD when the head is detached). head = git rev-parse HEAD.
2. baseline_dirty = the paths in git status --porcelain=v1 --untracked-files=all (the path only; for a rename, the new path). Do not change them.
3. now = Get-Date -Format 'yyyy-MM-ddTHH:mm:ss'.
4. c_free_gb and d_free_gb = free space on C: and D: in GB (one decimal, from Get-PSDrive). Put free RAM in notes.
5. ${ARGS.no_docker ? 'Skip this step entirely: the owner said no Docker work, so docker_ok=false and you start nothing.' : 'docker info and docker compose version -> docker_ok. If the daemon is down, start Docker Desktop (Start-Process "C:/Program Files/Docker/Docker/Docker Desktop.exe") and poll for up to 5 minutes.'}
6. done_ids = every task id whose Status cell in docs/mvp/TRACKER.md is done (a short Python read of the table is fine). external_ids = the ids in ${EXTERNAL_DONE} (a JSON list of ids, or an object with a done list); [] if the file does not exist.
You do not judge the branch or the disk: the workflow does. ok=false only if a step itself failed (say which in abort_reason).`, { label: 'preflight', phase: 'Preflight', schema: PRE_SCHEMA, model: 'sonnet' })

function preflightRefusal(p) {
  if (!p) return 'the preflight agent failed'
  if (!p.ok) return p.abort_reason || 'the preflight agent reported not ok'
  if (!p.head) return 'no HEAD was recorded'
  if (!p.branch || p.branch === 'HEAD') return 'detached HEAD (or no branch): switch to the working branch first'
  if (p.branch === 'main' || p.branch === 'master') return 'the branch is ' + p.branch + ': the run refuses it (D2)'
  if (ARGS.require_clean && p.baseline_dirty.length) return 'working tree not clean (require_clean): ' + p.baseline_dirty.slice(0, 8).join(', ')
  if (!(p.d_free_gb >= FLOOR_D)) return `free disk below the floor on D: ${p.d_free_gb} GB < ${FLOOR_D} GB`
  if (!(p.c_free_gb >= FLOOR_C)) return `free disk below the floor on C: ${p.c_free_gb} GB < ${FLOOR_C} GB`
  return ''
}
const refusal = preflightRefusal(pre)
if (refusal) {
  log('Stopped at preflight: ' + refusal)
  return { stopped: 'preflight', reason: refusal, pre, tally: { ...tally, wall_ms: Date.now() - T0 } }
}
const BRANCH = pre.branch
const RUN_ID = ARGS.run_id || ('w1-' + PHASE.toLowerCase() + '-' + String(pre.now).replace(/[^0-9T]/g, ''))
// The bookkeeper re-renders SCRIPT after every task, before the AGY gate. Only the phase close (append_commit_cmds.py
// --close, after a clean gate) releases it; in every other ending it is renamed to HELD, which powershell -File
// refuses (it takes only a .ps1 name). S0-workflow-GIT-1.
const SCRIPT = `${WF}/${RUN_ID}-commit-commands.ps1`
const HELD = SCRIPT + '.held'
const PRBODY = `${WF}/${RUN_ID}-pr-body.md`
const SCHEDULE_IDS = new Set(SCHEDULE.map(t => t.id))
const done = new Set([...pre.done_ids, ...pre.external_ids])
const tasks = SCHEDULE.filter(t => t.phase === PHASE && !t.external && !done.has(t.id))
if (PHASE === 'B') {
  const openA = SCHEDULE.filter(t => t.phase === 'A' && !done.has(t.id)).map(t => t.id)
  if (openA.length) { log('Phase B refused: phase A not done (R-2): ' + openA.join(', ')); return { stopped: 'phase A open', openA } }
}
log(`Phase ${PHASE} run ${RUN_ID}: ${tasks.length} task(s) on ${BRANCH} at ${pre.head.slice(0, 7)}; docker_ok=${pre.docker_ok}; floors C ${FLOOR_C} GB, D ${FLOOR_D} GB`)
if (ARGS.no_docker) log('No-Docker run: ' + tasks.filter(t => t.real_infra).length + ' real-infra task(s) are not dispatched, and neither are their dependents.')
else if (!pre.docker_ok && tasks.some(t => t.real_infra)) log('Docker is not usable: real-infra tasks will report BLOCKED.')
let draining = !!DRAIN_AT && String(pre.now) >= DRAIN_AT
if (draining) log('Drain time ' + DRAIN_AT + ' already reached at ' + pre.now + ': nothing is dispatched.')

// ---------- bookkeeper (Haiku) ----------
let bookChain = Promise.resolve()
const taskJson = id => `${WF}/${RUN_ID}-${id}-task.json`
// The task JSON append_commit_cmds.py takes. A failed booking keeps it, so the close can write it and the owner can
// re-run the append (S0-workflow-fix1-NEW-4).
const taskSpec = (t, status, files) => ({ run_id: RUN_ID, task_id: t.id, title: t.title.slice(0, 120), status, files, baseline_dirty: pre.baseline_dirty, recorded_branch: BRANCH, recorded_head: pre.head })
const BOOK = (t, status, files, note, rulings, headTree) => COMMON + `
Stage: bookkeeping for ${t.tracker === false ? 'the ' + t.id + ' block' : 'task ' + t.id} (${t.title}). Outcome: ${status}. You edit only ${t.tracker === false ? 'the ledger' : 'the tracker, the ledger'} and the two files named below. You make no git write and run no GitHub CLI; the state tools take the state lock themselves.
${t.tracker === false
    ? `1. Tracker: none (${t.id} is not a tracker row).`
    : `1. Tracker: ${PY} docs/mvp/tools/mvp_docs.py set ${t.id} ${status} --note "${String(note).replace(/"/g, "'").slice(0, 220)}"`}
2. Ledger: ${PY} ${TOOLS}/mvp_exec.py ledger "${t.tracker === false ? `AGY gate of run ${RUN_ID}: its fix files are block ${t.id} (${status})` : `Task ${t.id}: ${status === 'done' ? 'complete' : 'blocked'} (head tree ${headTree || 'n/a'})`}; the commit script is released only by the phase close, after the AGY gate". Then one mvp_exec.py ledger call per line here: ${JSON.stringify(rulings)}
3. Commit-script entry: write exactly this JSON object (UTF-8, no BOM) to ${taskJson(t.id)}, then run it once: ${PY} ${TOOLS}/append_commit_cmds.py --out-dir ${WF} --parse-check ${taskJson(t.id)}
   ${JSON.stringify(taskSpec(t, status, files))}
   The tool prints one JSON result on stdout; a refusal or a failure goes to stderr. tool_exit = its exit code ($LASTEXITCODE right after it). tool_error = its stderr text ("" when it exits 0). Copy files_listed, shared, unowned_dirty, baseline_warnings and parse_ok from its result; parse_ok=false when it exits non-zero, prints no result or gives parse_ok null. Do not change the JSON to get past a refusal: the workflow reads tool_exit.
4. done_ids = every task id whose Status cell in docs/mvp/TRACKER.md is done. external_ids = the ids in ${EXTERNAL_DONE} (a JSON list, or an object with a done list); [] if the file does not exist.
5. now = Get-Date -Format 'yyyy-MM-ddTHH:mm:ss'.`

// append_commit_cmds.py refuses a whole task block (exit 2, nothing written) when one entry is a directory or a path
// outside the repo, so such entries are left out here, with a Ruling (S0-workflow-GIT-2). Mirrors the tool's _rel().
const REPO_PREFIX = REPO.replace(/\\/g, '/').replace(/\/+$/, '') + '/'
function bookFiles(files) {
  const keep = [], dropped = []
  for (const raw of files) {
    if (typeof raw !== 'string' || !raw.trim()) continue
    const text = raw.trim().replace(/\\/g, '/')
    let rel = text
    if (/^[A-Za-z]:\//.test(text) || text.startsWith('/')) {
      if (!text.toLowerCase().startsWith(REPO_PREFIX.toLowerCase())) { dropped.push(text); continue }
      rel = text.slice(REPO_PREFIX.length)
    }
    const parts = rel.split('/').filter(p => p && p !== '.')
    if (rel.endsWith('/') || !parts.length || parts.includes('..') || rel.includes(':')) { dropped.push(text); continue }
    if (!keep.includes(raw.trim())) keep.push(raw.trim())
  }
  return { keep, dropped }
}

// A bookkeeping call counts only when append_commit_cmds.py exited 0; anything else leaves the task's block out of
// the script while its tracker row may already say done. Each failure is logged, ruled and put in front of the owner.
const bookOk = bk => !!bk && bk.tool_exit === 0
const bookFailures = []
const runRulings = []
function book(t, status, files, note, rulings, headTree) {
  const { keep, dropped } = bookFiles(files)
  const rs = [...rulings]
  if (dropped.length) {
    log(t.id + ' bookkeeping left out ' + dropped.length + ' file entr' + (dropped.length === 1 ? 'y' : 'ies') + ' the commit tool refuses: ' + dropped.join(' | '))
    rs.push(`Ruling: ${t.id} bookkeeping left out ${dropped.length === 1 ? 'one file entry' : dropped.length + ' file entries'} that the commit tool refuses (a directory or a path outside the repo): ${dropped.join(', ')} - one such entry makes append_commit_cmds.py refuse the whole task block - a file under a left-out directory stays uncommitted until the owner commits it by hand`)
  }
  const run = async () => {
    const opts = { label: 'book:' + t.id, phase: 'Dispatch', schema: BOOK_SCHEMA, model: 'haiku' }
    const prompt = BOOK(t, status, keep, note, rs, headTree)
    let r = await call('book', prompt, opts)
    if (!r) { tally.retries++; r = await call('book-retry', prompt, { ...opts, label: 'book-retry:' + t.id }) }
    if (!bookOk(r)) {
      const why = !r ? 'the bookkeeper agent returned null twice'
        : `append_commit_cmds.py exit ${typeof r.tool_exit === 'number' ? r.tool_exit : 'missing'}${r.tool_error ? ': ' + String(r.tool_error).replace(/\s+/g, ' ').slice(0, 160) : ''}`
      bookFailures.push({ id: t.id, status, why, task_json: taskJson(t.id), files: keep, task_spec: taskSpec(t, status, keep) })
      log(`${t.id} bookkeeping failed (${why}): its block is not in the commit script`)
      runRulings.push(`Ruling: ${t.id} bookkeeping failed (${why}) - its block is missing from the commit script while its tracker row may say ${status} - the owner re-runs the append for ${taskJson(t.id)} and the close, or commits its files by hand, before the push`)
    }
    return r
  }
  const p = bookChain.then(run)
  bookChain = p.catch(() => null)
  return p
}

// ---------- review and fix machinery ----------
async function judge(t, findings) {
  return parallel(findings.map(f => async () => {
    const n = f.severity === 'important' ? 3 : 1
    const votes = (await parallel(Array.from({ length: n }, (_, i) => async () => {
      const opts = { phase: 'Dispatch', schema: VERDICT, model: 'sonnet' }
      let v = await call('skeptic', VOTE(t, f, i), { ...opts, label: 'skeptic:' + f.id + ':' + i })
      if (!v) { tally.retries++; v = await call('skeptic-retry', VOTE_NARROW(t, f, i), { ...opts, label: 'skeptic-retry:' + f.id + ':' + i }) }
      return v
    }))).filter(Boolean)
    const refutes = votes.filter(v => v.refuted).length
    // A finding no skeptic could judge survives: it fails closed.
    return { ...f, survives: votes.length === 0 || refutes * 2 < votes.length }
  }))
}

async function reviewTask(t, impl) {
  const lenses = LENSES[t.review] || LENSES.standard
  const reviews = await parallel(lenses.map(l => () =>
    twice('review', 'review:' + t.id + ':' + l.key, REVIEW_SCHEMA, l.model, REVIEW(t, impl, l), REVIEW_NARROW(t, impl, l))))
  const dead = lenses.filter((l, i) => !reviews[i]).map(l => l.key)
  if (dead.length) return { failed: `review agent (${dead.join(', ')} lens) returned null twice, including a narrowed retry` }
  const findings = reviews.flatMap(r => r.findings)
  const judged = await judge(t, findings)
  return {
    verdicts: reviews.map(r => r.spec_verdict + '/' + r.quality_verdict),
    open: judged.filter(f => f.survives),
    raised: findings.length,
  }
}

// One scoped fix loop (used by a task lane and by the gate). A fix agent that returns null is retried one open
// finding at a time, narrowed to ids; every open finding is attempted before a round is charged. A finding that gets a
// second null blocks the task, after the others were attempted. A finding the fix agent reports as blocked is final.
async function fixLoop(t, impl, open0) {
  let open = open0
  let rounds = 0
  const parked = [], files = [], rulings = []
  const hard = new Set(), nullBlocked = new Set()
  let rrFailed = false
  const live = () => open.filter(f => !hard.has(f.id) && !nullBlocked.has(f.id))
  while (live().length && rounds < MAX_FIX_ROUNDS + FRESH_OPUS_ROUNDS && !nullBlocked.size && !rrFailed) {
    rounds++
    const target = live()
    const fresh = rounds > MAX_FIX_ROUNDS
    const model = rounds >= 3 ? 'opus' : modelOf(t)
    let fx = await call('fix' + rounds, FIX(t, impl, target, rounds, fresh), { label: `fix${rounds}:${t.id}`, phase: 'Dispatch', schema: FIX_SCHEMA, model })
    let attempted = target
    if (fx) files.push(...fx.files_changed, fx.review_package)
    else {
      fx = { items: [], files_changed: [], review_package: '', report_path: impl.report_path }
      attempted = []
      for (const f of target) {
        tally.retries++
        const one = await call('fixn' + rounds, FIX_NARROW(t, impl, f, rounds), { label: `fixn${rounds}:${t.id}:${f.id}`, phase: 'Dispatch', schema: FIX_SCHEMA, model })
        if (!one) {
          nullBlocked.add(f.id)
          rulings.push(`Ruling: ${t.id} blocked: finding ${f.id} got a null agent twice (the fix round and a narrowed retry; content filter or crash) - a person or another model must take it - its dependents wait`)
          continue
        }
        attempted.push(f)
        fx.items.push(...one.items)
        fx.files_changed.push(...one.files_changed)
        files.push(...one.files_changed, one.review_package)
        if (one.review_package) fx.review_package = one.review_package
      }
      if (!attempted.length) break
    }
    fx.items.filter(i => i.result === 'blocked').forEach(i => hard.add(i.id))
    const parkedIds = new Set(fx.items.filter(i => i.result === 'parked' && i.ruling).map(i => i.id))
    attempted.filter(f => parkedIds.has(f.id)).forEach(f => parked.push({ id: f.id, ruling: fx.items.find(i => i.id === f.id).ruling }))
    const reModel = t.review === 'safety-critical' ? 'opus' : 'sonnet'
    const rr = await twice('re-review' + rounds, `re-review${rounds}:${t.id}`, REREVIEW_SCHEMA, reModel, REREVIEW(t, fx, attempted), REREVIEW_NARROW(t, fx, attempted))
    if (!rr) {
      rrFailed = true
      rulings.push(`Ruling: ${t.id} blocked: the re-review agent returned null twice after fix round ${rounds} (including a narrowed retry), so no finding could be closed - a person must re-review - its dependents wait`)
      break
    }
    const closed = id => !!(rr.prior.find(p => p.id === id) || {}).closed
    const still = open.filter(f => !parkedIds.has(f.id) && (nullBlocked.has(f.id) || !attempted.includes(f) || !closed(f.id)))
    const freshFindings = rr.new_findings.filter(f => f.severity === 'important' || t.review !== 'standard')
    rr.new_findings.filter(f => f.severity === 'minor' && t.review === 'standard')
      .forEach(f => parked.push({ id: f.id, ruling: 'Ruling: park minor ' + f.id + ' (' + f.problem.slice(0, 120) + ') - standard task, touches no safety, PHI or security - a later task may need a small cleanup' }))
    open = [...still, ...freshFindings]
  }
  return { open, rounds, parked, files, rulings }
}

async function runLane(t) {
  const result = (base, bk) => ({
    ...base, now: bk ? bk.now : '', done_ids: bk ? bk.done_ids : [], external_ids: bk ? bk.external_ids : [],
    book_failed: !bookOk(bk), sha: '',
  })
  async function blocked(why, files, rulings, headTree) {
    const rs = [...rulings, `Ruling: ${t.id} blocked: ${why} - a person or another model must take it - its dependents wait`]
    const bk = await book(t, 'blocked', files, why, rs, headTree)
    return result({ id: t.id, ok: false, why }, bk)
  }
  try {
    const impl = await twice('impl', 'impl:' + t.id, IMPL_SCHEMA, modelOf(t), IMPL(t), IMPL_NARROW(t))
    if (!impl) return await blocked('implementer agent returned null twice (content filter or crash), the second time on a narrowed retry', [], [], '')
    if (impl.status === 'BLOCKED' || !impl.review_package) {
      return await blocked('implementer blocked: ' + impl.concerns, [...impl.files_changed, impl.report_path], impl.rulings, impl.head_tree)
    }
    const baseFiles = [...impl.files_changed, impl.report_path, impl.review_package]
    const rv = await reviewTask(t, impl)
    if (rv.failed) return await blocked(rv.failed, baseFiles, impl.rulings, impl.head_tree)
    const fl = await fixLoop(t, impl, rv.open)
    const open = fl.open
    const ok = open.length === 0 && !fl.rulings.length
    const note = `report ${impl.report_path}; review ${rv.verdicts.join(', ')}; ${rv.raised} raised, ${rv.open.length} confirmed, ${fl.rounds} fix round(s), ${fl.parked.length} parked` + (open.length ? `; open: ${open.map(f => f.id).join(', ')}` : '')
    const rulings = [...impl.rulings, ...fl.parked.map(p => p.ruling), ...fl.rulings].filter(Boolean)
    if (!ok && !fl.rulings.length) rulings.push(`Ruling: ${t.id} blocked: after ${fl.rounds} fix round(s) the findings ${open.map(f => f.id + ' (' + f.problem.slice(0, 80) + ')').join('; ')} are still open - the review protocol does not park safety, PHI or security findings - its dependents wait`)
    const bk = await book(t, ok ? 'done' : 'blocked', [...baseFiles, ...fl.files], note, rulings, impl.head_tree)
    if (bk && bk.unowned_dirty && bk.unowned_dirty.length) log(t.id + ' unowned dirty files: ' + bk.unowned_dirty.join(' | '))
    if (bk && bk.baseline_warnings && bk.baseline_warnings.length) log(t.id + ' edited baseline-dirty files (WARNING block in the script): ' + bk.baseline_warnings.join(' | '))
    return result({ id: t.id, ok, why: ok ? '' : 'open findings: ' + open.map(f => f.id).join(', ') }, bk)
  } catch (e) {
    return { id: t.id, ok: false, why: 'lane error: ' + String(e).slice(0, 300), now: '', done_ids: [], external_ids: [], book_failed: true, sha: '' }
  }
}

// ---------- continuous scheduler ----------
phase('Dispatch')
const PRI = { 'safety-critical': 0, 'security-critical': 1, standard: 2 }
const byId = new Map(tasks.map(t => [t.id, t]))
const finished = []
const failed = new Set()
const running = new Map()
const depMet = d => done.has(d) || !SCHEDULE_IDS.has(d)

// R-20: the height of a task is the longest chain of unfinished same-phase tasks that starts at it, recomputed over
// the live todo set at every pick. A finished task has height 0; a dependency on another phase does not count.
function heights() {
  const liveRows = SCHEDULE.filter(t => !done.has(t.id))
  const live = new Map(liveRows.map(t => [t.id, t]))
  const memo = new Map()
  const h = id => {
    if (memo.has(id)) return memo.get(id)
    memo.set(id, 1)  // a cycle guard; the schedule tests reject cycles
    const below = liveRows.filter(d => d.deps.includes(id) && d.phase === live.get(id).phase).map(d => h(d.id))
    memo.set(id, 1 + Math.max(0, ...below))
    return memo.get(id)
  }
  const out = {}
  for (const t of SCHEDULE) out[t.id] = live.has(t.id) ? h(t.id) : 0
  return out
}

function pickNext() {
  if (draining) return []
  const keys = new Set([...running.keys()].flatMap(id => byId.get(id).mutex))
  let ri = [...running.keys()].filter(id => byId.get(id).real_infra).length
  const picks = []
  const h = heights()
  const ready = tasks
    .filter(t => !running.has(t.id) && !done.has(t.id) && !failed.has(t.id))
    .filter(t => t.deps.every(depMet))
    .sort((a, b) => (b.priority || 0) - (a.priority || 0) || h[b.id] - h[a.id] || (PRI[a.review] ?? 3) - (PRI[b.review] ?? 3) || a.id.localeCompare(b.id))
  for (const t of ready) {
    if (running.size + picks.length >= MAX_LANES) break
    if (t.real_infra && ri >= MAX_RI) continue
    if (t.mutex.some(k => keys.has(k))) continue
    picks.push(t)
    t.mutex.forEach(k => keys.add(k))
    if (t.real_infra) ri++
  }
  return picks
}

// Tasks that wait only on external tasks (or on tasks that wait on them): the poll agent can unblock these.
function waitingOnExternal() {
  const ext = new Set(SCHEDULE.filter(s => s.external && !done.has(s.id)).map(s => s.id))
  const w = new Set()
  let changed = true
  while (changed) {
    changed = false
    for (const t of tasks) {
      if (done.has(t.id) || failed.has(t.id) || running.has(t.id) || w.has(t.id)) continue
      if (ARGS.no_docker && t.real_infra) continue
      const unmet = t.deps.filter(d => !depMet(d))
      if (unmet.length && unmet.every(d => ext.has(d) || w.has(d))) { w.add(t.id); changed = true }
    }
  }
  return w
}

function merge(ids) { (ids || []).forEach(i => done.add(i)) }
function noteTime(now) {
  if (DRAIN_AT && now && String(now) >= DRAIN_AT && !draining) {
    draining = true
    log('Drain time ' + DRAIN_AT + ' reached at ' + now + ': no new dispatches; running lanes finish')
  }
}

let polls = 0
while (true) {
  const picks = pickNext()
  for (const t of picks) {
    log('dispatch ' + t.id + ' (' + t.review + ', ' + modelOf(t) + (t.real_infra ? ', real infra' : '') + ')')
    running.set(t.id, runLane(t))
  }
  if (!running.size) {
    const w = draining ? new Set() : waitingOnExternal()
    if (!w.size || polls >= MAX_POLLS) break
    polls++
    log(`Poll ${polls}: ${[...w].join(', ')} wait on external tasks; re-reading the tracker and external-done.json in ${POLL_MIN} min`)
    const p = await call('poll', COMMON + `
Stage: done-set poll. Read-only; edit nothing.
1. Wait ${POLL_MIN} minutes: run Start-Sleep in chunks of at most 8 minutes (one tool call cannot run longer), about ${POLL_MIN} minutes in all.
2. Then read: done_ids = every task id whose Status cell in docs/mvp/TRACKER.md is done; external_ids = the ids in ${EXTERNAL_DONE} (a JSON list, or an object with a done list; [] if the file does not exist).
3. now = Get-Date -Format 'yyyy-MM-ddTHH:mm:ss'.`, { label: 'poll:' + polls, phase: 'Dispatch', schema: POLL_SCHEMA, model: 'haiku' })
    if (p) { merge(p.done_ids); merge(p.external_ids); noteTime(p.now) }
    continue
  }
  const res = await Promise.race([...running.values()])
  running.delete(res.id)
  finished.push(res)
  if (res.ok) done.add(res.id)
  else { failed.add(res.id); log(res.id + ' BLOCKED: ' + res.why) }
  merge(res.done_ids); merge(res.external_ids)
  noteTime(res.now)
  log(`${res.id} ${res.ok ? 'done' : 'blocked'}; ${finished.filter(r => r.ok).length}/${tasks.length} done, ${running.size} running`)
}
await bookChain

const notRun = tasks.filter(t => !done.has(t.id) && !failed.has(t.id)).map(t => ({ id: t.id, waits_on: t.deps.filter(d => !done.has(d)) }))
if (notRun.length) log(notRun.length + ' task(s) never became ready (a dependency is blocked, external or skipped): ' + notRun.map(n => n.id).join(', '))
const riSkipped = ARGS.no_docker ? tasks.filter(t => t.real_infra && !done.has(t.id)).map(t => t.id) : []

// ---------- the sitting AGY gate (R-26) ----------
phase('Gate')
const GATE_TASK = { id: 'AGY-GATE', title: 'Findings of the AGY gate on run ' + RUN_ID, review: 'safety-critical', model: 'opus', briefless: true, tracker: false }
const gate = { status: 'not-run', error: '', findings: [], open: [], rulings: [], rounds: 0, book_failed: false }
if (AGY_GATE && finished.length) {
  const GATE = COMMON + `
Stage: AGY adversarial gate for run ${RUN_ID} (R-26). It runs before the commit script is released, on the latest checkpoint tree. You change nothing in the repo.
1. before = ${PY} ${TOOLS}/mvp_exec.py checkpoint "agy-gate:${RUN_ID}:before". Note the tree id; it is the export (never HEAD: nothing is committed during a run).
2. Export it: git archive --format=zip -o ${WF}/agy/${RUN_ID}.zip <before>, extract it into the new empty folder ${WF}/agy/${RUN_ID}/, and copy the run's review packages (docs/mvp/exec-state/reviews/) into it.
3. Run the AGY adversarial review on that folder (the gemini adversarial review tool, engine agy), focused on the safety, PHI and security risks of the tasks that finished: ${finished.map(r => r.id).join(', ')}. If the tool is not available or errors, return status skipped with the error and findings [].
4. AGY's candidate texts go to a JSON file under ${WF}/agy/; screen them by index so that you see only index, level and rule ids. Findings you return carry ids, file and line only (no phrase text).
5. after = ${PY} ${TOOLS}/mvp_exec.py checkpoint "agy-gate:${RUN_ID}:after", then git diff --stat <before> <after>. Any change must be explained by a running lane's declared files; say so in the report.
6. Write docs/mvp/exec-state/reports/${RUN_ID}-agy-gate-report.md, make a review package of the findings (review-package <before> <after> ${RUN_ID}-agy-gate <files>), and delete the snapshot folder and zip.
Findings use ids like AGY-1. Return tree = the before tree id.`
  let g = await call('agy-gate', GATE, { label: 'agy-gate:' + RUN_ID, phase: 'Gate', schema: GATE_SCHEMA, model: 'sonnet' })
  if (!g) {
    tally.retries++
    g = await call('agy-gate-retry', COMMON + NARROW + `AGY gate for run ${RUN_ID}: follow the same steps (export the latest checkpoint tree, run the AGY adversarial review, return ids, file and line only). If AGY is not available return status skipped.`, { label: 'agy-gate-retry:' + RUN_ID, phase: 'Gate', schema: GATE_SCHEMA, model: 'sonnet' })
  }
  if (!g) {
    gate.status = 'skipped'; gate.error = 'the gate agent returned null twice'
    gate.rulings.push(`Ruling: the AGY gate of run ${RUN_ID} did not run (the gate agent returned null twice) - the script is still written and the PR body says so - the owner decides whether to commit before a gate run`)
  } else {
    gate.status = g.status; gate.error = g.error; gate.findings = g.findings
    if (g.status === 'skipped') gate.rulings.push(`Ruling: the AGY gate of run ${RUN_ID} was skipped (${g.error.slice(0, 120)}) - the script is still written and the PR body says so - the owner decides whether to commit before a gate run`)
    if (g.findings.length) {
      const judged = await judge(GATE_TASK, g.findings)
      const confirmed = judged.filter(f => f.survives)
      if (confirmed.length) {
        const fl = await fixLoop(GATE_TASK, { report_path: g.report_path, review_package: g.review_package }, confirmed)
        gate.open = fl.open; gate.rounds = fl.rounds; gate.rulings.push(...fl.rulings)
        gate.rulings.push(`Ruling: AGY gate of run ${RUN_ID}: ${confirmed.length} confirmed finding(s), ${fl.open.length} still open after ${fl.rounds} fix round(s)${fl.open.length ? ' (' + fl.open.map(f => f.id).join(', ') + '): the commit script is held back' : ''} - R-26`)
        // The gate's fix files (new modules and regression tests included) are their own block of the script, so the
        // close commits them; a task block would claim only the files that task listed (S0-workflow-GIT-3).
        if (fl.files.filter(Boolean).length) {
          const gateStatus = fl.open.length || fl.rulings.length ? 'blocked' : 'done'
          const bk = await book(GATE_TASK, gateStatus, [...fl.files, g.report_path, g.review_package], '', [], '')
          if (!bookOk(bk)) {
            gate.book_failed = true
            gate.rulings.push(`Ruling: AGY gate of run ${RUN_ID}: the fix files could not be booked as block ${GATE_TASK.id}, so the commit script is held back - the script would commit the gate's edits to task files without its new files and tests - the owner re-runs the append for ${taskJson(GATE_TASK.id)} and the close`)
          }
        }
      }
    }
  }
}
const writeScript = gate.open.length === 0 && !gate.book_failed && finished.length > 0

// ---------- phase close ----------
phase('Phase close')
const facts = {
  phase: PHASE, run_id: RUN_ID, branch: BRANCH, start_head: pre.head, paused_by_owner_time_limit: draining,
  no_docker_run: !!ARGS.no_docker, real_infra_tasks_skipped: riSkipped, write_script: writeScript,
  finished: finished.map(r => ({ id: r.id, ok: r.ok, why: r.why, book_failed: r.book_failed })), not_run: notRun,
  book_failures: bookFailures, run_rulings: runRulings,
  gate: { status: gate.status, error: gate.error, confirmed_open: gate.open.map(f => f.id), book_failed: gate.book_failed, rulings: gate.rulings },
  baseline_dirty_count: pre.baseline_dirty.length, tally: { ...tally, wall_ms: Date.now() - T0 },
}
const HOLD_STEP = `Hold the per-task commit script back: the bookkeeper rendered ${SCRIPT} after each task, before the AGY gate, and nothing has released it, so it must not be run. If it exists, rename it so that powershell -File refuses it: Move-Item -LiteralPath '${SCRIPT}' -Destination '${HELD}' -Force. Then check that no file is left at ${SCRIPT}; script_held=true when none is (also when there was none to move), else false, and say why. Leave ${WF}/${RUN_ID}-commit-state.json alone: a later close re-renders the script from it.`
const holdReason = !finished.length ? 'no task finished'
  : [gate.open.length ? 'the AGY gate left confirmed findings open (' + gate.open.map(f => f.id).join(', ') + ')' : '',
    gate.book_failed ? 'the AGY gate fix files could not be booked (block ' + GATE_TASK.id + ')' : ''].filter(Boolean).join('; ')
const close = await call('close', COMMON + `
Stage: phase close for W1 phase ${PHASE}, run ${RUN_ID}. You make no git write, no push and no GitHub CLI call: the owner does that with the commands this workflow returns.
${writeScript ? '' : `0. Do this before anything else. ${HOLD_STEP}\n`}1. Run ${PY} docs/mvp/tools/mvp_docs.py check and fix drift in TRACKER.md.
2. Ledger: no bookkeeper wrote the lines in facts.run_rulings and facts.gate.rulings. Append each one with ${PY} ${TOOLS}/mvp_exec.py ledger "<line>" (one call per line, the text as given).
   Then for each entry of facts.book_failures: if the file at its task_json does not exist or does not parse as JSON, write its task_spec object there exactly (UTF-8, no BOM), so the owner can re-run the append for it. Do not run the append for it yourself.
3. Write docs/mvp/exec-state/reports/W1-phase-${PHASE}-${RUN_ID}-report.md. Include:
   - per task: outcome, findings confirmed, parked and open, and whether its bookkeeping failed;
   - each entry of facts.book_failures: why, its files (the files field), and that they are not in the commit script until the owner re-runs the append for its task JSON and the close;
   - blocked tasks with the reason and what unblocks them;
   - tasks never dispatched and the dependency each waits on;
   - the AGY gate: status, confirmed findings, open findings, and whether its fix files were booked;
   - the agent tally (by role, nulls, retries, wall time);
   - every Ruling this run added to the ledger (read the ledger from the line "W1 phase ${PHASE}" for this run forward; it holds the lines of step 2);
   - the files git status lists that no task owns (the commit script lists them as unowned).
   If facts.paused_by_owner_time_limit is true, say that the owner's time limit paused the run, list what is left, and say that relaunching the same run file resumes it (preflight reads the done set from the tracker). If facts.no_docker_run is true, list real_infra_tasks_skipped and say they wait for a Docker run.
4. Add a LOG.md entry at the top (format in the file) and update the "Current state" section of docs/mvp/README.md to the real W1 status. Do not edit CLAUDE.md (the owner has not approved that change).
5. Write the PR text to ${PRBODY}: phase results, blocked items, rulings, owner actions (X-15 clinician for lexicon v1, X-04, X-05) and the next step. If the gate did not run, say so on its first line. End it with a blank line and "🤖 Generated with [Claude Code](https://claude.com/claude-code)". The owner opens or updates the PR; never merge.
6. ${writeScript ? `Write the commit script: ${PY} ${TOOLS}/append_commit_cmds.py --out-dir ${WF} --close ${RUN_ID}. It re-renders ${SCRIPT} with fresh stamps and parse-checks it with PowerShell's own parser. Return script_path (the script field of its result), parse_ok, and the WARNING blocks it counted in warnings; script_held=false. If it exits non-zero or prints no result, return script_path "" and script_held=false (you renamed nothing; the workflow then holds the script back) and say why in warnings. If parse_ok is false, say so in warnings and still return what it printed.` : `Do NOT write or release the commit script (facts.write_script is false: ${holdReason}). Return script_path "", script_held as found in step 0, and say why in warnings.`}
7. owner_summary: 6 to 10 short plain-language lines for the owner, using they/them for the owner.
Facts:
${JSON.stringify(facts, null, 1)}`, { label: 'close', phase: 'Phase close', schema: CLOSE_SCHEMA, model: 'sonnet' })

// Hold-back (R-26, S0-workflow-GIT-1): unless the close released a closed script, the per-task one must not stay
// runnable at SCRIPT. A close that died or did not confirm the hold gets one small agent (and one retry) that only
// renames it; if that fails too, the owner's first line says DO NOT RUN.
// Only a close that was asked to hold (its step 0, write_script false) and obeyed step 6 (no script path) can vouch
// for the rename. With a clean gate it was never told to rename anything, and a close that returned a path when told
// not to write a script may have re-rendered one at SCRIPT; the hold agent checks both (S0-workflow-fix1-NEW-1, NEW-2).
const scriptPath = writeScript && close && close.script_path ? close.script_path : ''
let held = false
if (!scriptPath && finished.length) {
  held = !writeScript && !!close && close.script_held === true && !close.script_path
  if (!held) {
    const HOLD = COMMON + `
Stage: hold back the commit script of run ${RUN_ID}. Edit nothing else and run no other tool.
${HOLD_STEP} held_path = ${HELD} when you moved it, else "".`
    const opts = { phase: 'Phase close', schema: HOLD_SCHEMA, model: 'haiku' }
    let hd = await call('hold', HOLD, { ...opts, label: 'hold:' + RUN_ID })
    if (!hd) { tally.retries++; hd = await call('hold-retry', HOLD, { ...opts, label: 'hold-retry:' + RUN_ID }) }
    held = !!(hd && hd.script_held === true)
  }
}
const heldWhy = [holdReason, !close ? 'the phase close agent failed' : '',
  writeScript && close && !close.script_path ? 'the close returned no closed script (append_commit_cmds.py --close failed)' : '',
  !writeScript && close && close.script_path ? 'the close returned a script path although it was told not to write one' : ''].filter(Boolean).join('; ')

// OWNER-TEMPLATE-BEGIN (the only place a git write verb or the GitHub CLI appears: the owner runs these lines; no agent does)
const ownerCommands = (script, branch, prBody) => [
  `powershell -ExecutionPolicy Bypass -File ${script}`,
  '# add -CommitBlocked to the line above only to include blocked work; read its WARNING blocks first',
  'git log --oneline -20',
  `git push origin ${branch}`,
  `gh pr create --draft --base main --head ${branch} --title "W1: patient-safety crisis path (in progress)" --body-file ${prBody}`,
  `# when the PR exists already: gh pr comment <n> --body-file ${prBody}`,
]
// OWNER-TEMPLATE-END

// Each WARNING names the task's files (a baseline-dirty one is in no unowned list of the closed script) and the exact
// re-run; the close writes the task JSON when the bookkeeper did not (S0-workflow-fix1-NEW-4).
const bookWarnings = bookFailures.map(b => `# WARNING: bookkeeping failed for ${b.id} (${b.why}): its files are not in the commit script, and its tracker row may say ${b.status}. Its files: ${b.files.join(', ') || 'none recorded'}. Before you push, add its block with ${PY} ${TOOLS}/append_commit_cmds.py --out-dir ${WF} --parse-check ${b.task_json} (the phase close writes that file when the bookkeeper did not), then ${PY} ${TOOLS}/append_commit_cmds.py --out-dir ${WF} --close ${RUN_ID}; or commit those files by hand.`)
const owner_commands = scriptPath
  ? [...bookWarnings, ...ownerCommands(scriptPath, BRANCH, close.pr_body_path || PRBODY)]
  : !finished.length
    ? ['# No commit script: no task finished in this run, so the bookkeeper wrote none. Read the report.']
    : held
      ? [`# The commit script was held back: ${heldWhy}. The per-task copy is now ${HELD}; do not run it. Read the phase report, fix the cause, then re-run the phase close: it re-renders ${SCRIPT} from the run state with fresh stamps.`, ...bookWarnings]
      : [`# DO NOT RUN ${SCRIPT}: the commit script was held back (${heldWhy}), but it could not be renamed. Rename it yourself (Move-Item -LiteralPath ${SCRIPT} -Destination ${HELD}), read the phase report, fix the cause, then re-run the phase close.`, ...bookWarnings]
tally.wall_ms = Date.now() - T0
log(`Run ${RUN_ID}: ${finished.filter(r => r.ok).length} done, ${finished.filter(r => !r.ok).length} blocked, ${notRun.length} not run; agents ${JSON.stringify(tally.by_role)}; nulls ${tally.nulls}, retries ${tally.retries}`)

return {
  phase: PHASE, run_id: RUN_ID, branch: BRANCH,
  done: finished.filter(r => r.ok).map(r => r.id), blocked: finished.filter(r => !r.ok),
  not_run: notRun, paused_by_drain: draining, real_infra_skipped: riSkipped, tally,
  close: {
    ...(close || {}), owner_commands, gate_open: gate.open.map(f => f.id), gate_status: gate.status,
    script_held: held, book_failures: bookFailures.map(b => b.id),
  },
}
