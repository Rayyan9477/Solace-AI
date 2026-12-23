export const meta = {
  name: 'w1-task-lane',
  description: 'One W1 task: implement with TDD, review with two lenses, skeptic panel, fix rounds, re-review. No git writes.',
  phases: [
    { title: 'Implement' },
    { title: 'Review', detail: 'two or three lenses' },
    { title: 'Verify', detail: 'three skeptics judge every finding' },
    { title: 'Fix', detail: 'at most three rounds, each re-reviewed' },
  ],
}
// args: { task, model, lens, suites: [paths], notes: [lines], paths: [declared], docker: bool }
const A = args
const R = A.root || '/home/user/Solace-AI'  // A.root: the lane's own worktree
const T = A.task
const COMMON = `Repo ${R}${A.root ? ' (a private git worktree of branch claude/sleepy-bell-1va8qc made for this lane: work ONLY here, never in /home/user/Solace-AI; .venv here is a shared link, never change it)' : ', branch claude/sleepy-bell-1va8qc'}. Program: MVP remediation, wave W1. Task: ${T}.
Read in this order: docs/mvp/exec-state/briefs/${T}-brief.md (the requirement), your line in docs/mvp/exec-state/briefs/W1-dispatch-overrides.md, docs/mvp/exec-state/briefs/phaseB-common.md sections 3 and 4, docs/mvp/exec-state/briefs/W1-readiness.md (the section for ${T}, if the file exists; it corrects the brief against today's code), and the rows for ${T} in docs/mvp/exec-state/plan/W1-preflight-scan.md, docs/mvp/exec-state/plan/W1-next-steps-plan.md (sections 4 and 5.3) and docs/mvp/exec-state/ledger/handoffs.md.
This is a Linux cloud session: every Windows path or interpreter in those files means ${R} and .venv/bin/python. Checkpoint with \`.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<label>"\` (prints a tree id).
Controller notes:
${(A.notes || []).map(n => '- ' + n).join('\n') || '- none'}
Rules: NO git writes of any kind (no add, commit, stash, checkout, restore, reset; read-only git is fine). ${A.root ? 'Never touch' : 'Other lanes edit other files in this same working tree: never touch'} or revert anything outside the declared files, and if a failure comes from a file you do not own, wait two minutes, re-run once, then report it as cross-talk. Do not edit TRACKER.md, the ledger, handoffs.md or CLAUDE.md. Never delete code the brief does not name. Never skip, weaken or quarantine a test. Synthetic data only; never open .env files; never print secret values.
Tests: from ${R}, env PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false, \`.venv/bin/python -m pytest <path> -o addopts= -p no:logging -q\`, one pytest process at a time. Real-infrastructure tests need SOLACE_REQUIRE_REALINFRA=1${A.docker ? '; the Docker daemon is running' : ''}. Leave no containers, networks or volumes of yours behind; never stop containers you did not start.
Known reds that are not yours: tests/security test_p2_15_env_debug_disabled, safety test_no_events_emitted_without_publisher, the 2 test_mvp_359 advisory cases.`
const IMPL = { type: 'object', properties: {
  status: { type: 'string', enum: ['DONE', 'DONE_WITH_CONCERNS', 'BLOCKED', 'NEEDS_CONTEXT'] },
  base_tree: { type: 'string' }, head_tree: { type: 'string' }, files: { type: 'array', items: { type: 'string' } },
  red: { type: 'string' }, green: { type: 'string' }, regression: { type: 'string' }, not_verified: { type: 'string' },
  concerns: { type: 'array', items: { type: 'string' } }, handoffs: { type: 'array', items: { type: 'string' } }, rulings: { type: 'array', items: { type: 'string' } } },
  required: ['status', 'base_tree', 'head_tree', 'files', 'red', 'green', 'regression', 'not_verified', 'concerns', 'handoffs', 'rulings'] }
const REVIEW = { type: 'object', properties: {
  verdict: { type: 'string', enum: ['APPROVED', 'CHANGES_REQUESTED'] },
  prior: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, closed: { type: 'boolean' }, note: { type: 'string' } }, required: ['id', 'closed', 'note'] } },
  findings: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, severity: { type: 'string', enum: ['important', 'minor'] }, where: { type: 'string' }, problem: { type: 'string' }, failure_scenario: { type: 'string' }, fix: { type: 'string' }, evidence: { type: 'string' } }, required: ['id', 'severity', 'where', 'problem', 'failure_scenario', 'fix', 'evidence'] } },
  checked: { type: 'string' } }, required: ['verdict', 'prior', 'findings', 'checked'] }
const VOTES = { type: 'object', properties: { votes: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, refuted: { type: 'boolean' }, severity: { type: 'string', enum: ['important', 'minor'] }, reason: { type: 'string' } }, required: ['id', 'refuted', 'severity', 'reason'] } } }, required: ['votes'] }
const tryTwice = async (prompt, opts) => {
  let r = null
  try { r = await agent(prompt, opts) } catch (e) { log(`${opts.label} failed once: ${e.message}`) }
  return r || agent(prompt + '\nSecond attempt after a failed run: first check what the previous run already left in the working tree and in your report file, and continue from there.', { ...opts, label: opts.label + ':retry' })
}
phase('Implement')
const impl = await tryTwice(`${COMMON}

You are the implementer. If the Skill tool is available, load superpowers:test-driven-development before the first test, superpowers:systematic-debugging when a failure surprises you, and superpowers:verification-before-completion before you report${A.skills ? ', and also ' + A.skills.join(', ') : ''}; where a skill and these rules differ (git writes, worktrees, asking the user), these rules win. For a library API you are not sure of, read the installed version's source or its documentation. Checkpoint "${T}:base" first and keep the tree id. Follow the brief's TDD steps in order: write the failing tests, run them and keep the RED output, implement, GREEN, then the regression suites (${(A.suites || []).join(', ')}). Edit only the brief's declared files plus any file the controller notes name. An existing test file that your required change breaks counts as declared when only its setup (fixtures, stubs, overrides) has to follow the new behaviour: adapt it, keep every assertion, and list it in files. When the brief and the code disagree, trust the code, choose the reading that keeps patients safe and fails closed, and record a proposed ruling ("what - why - cost if wrong"). Do not ask questions; if a part truly needs the owner, leave that part out, say so and finish the rest.
Finish with checkpoint "${T}:head" and docs/mvp/exec-state/reports/${T}-report.md (short: files, RED and GREEN output, regression, rulings, hand-offs, what is not verified).`, { label: `impl:${T}`, phase: 'Implement', model: A.model || 'opus', schema: IMPL })
if (!impl || impl.status === 'BLOCKED' || impl.status === 'NEEDS_CONTEXT') return { task: T, impl, outcome: 'blocked' }

const pkg = (base, head) => `The change is the diff between git trees ${base} and ${head}: \`git -C ${R} diff ${base} ${head} -- ${(impl.files || []).join(' ')}\` (other lanes' files are outside this list; also run \`git diff --stat ${base} ${head}\` and flag a path that this task touched without declaring it). Read the surrounding code, not only the diff. Report: docs/mvp/exec-state/reports/${T}-report.md; treat its claims as unproven.`
const LENSES = [
  ['spec', 'sonnet', 'Spec and test lens: every requirement and interface of the brief is met exactly; the tests would fail without the fix (mutate a copy under /tmp to prove it, never the repo); no test was weakened; nothing outside the scope changed; the regression claim holds.'],
  ['critical', 'opus', A.lens || 'Failure lens: concurrency, partial failure, restart, retries, cancellation, resource leaks, strict against dev behaviour, fail closed, PHI or secrets in logs, tenant isolation.'],
]
if (A.third) LENSES.push(['adv', 'opus', A.third])
// A.specialists: [{ key, agentType, model, text }], installed reviewer agents for the task's domain
for (const p of A.specialists || []) LENSES.push([p.key, p.model || 'sonnet', p.text, p.agentType])
const TYPE = { spec: 'agent-skills:test-engineer', critical: A.criticalAgent || 'agent-skills:code-reviewer' }
const SK = [
  'Reproduce lens: show from the code or a cheap test that the scenario cannot happen, or reproduce it.',
  'Spec lens: refute what the brief, an interface contract, a Ruling in docs/mvp/exec-state/ledger/progress.md or a later planned task (docs/mvp/TRACKER.md) already covers.',
  'Severity lens: assume it is real; refute it if it needs conditions that cannot occur in this program; otherwise judge the severity.',
]
const RO = '\nYou are read-only: change nothing in the repo; scratch files go under /tmp/claude-0/s/817651089420/scratchpad/lanes/${T}/. You may run single tests.'
async function reviewRound(base, head, round, open) {
  phase('Review')
  const prior = open.length ? `\nThis is a scoped re-review of fix round ${round}. For each earlier finding say in "prior" whether it is really closed, then look for new defects the fix introduced (never repeat an earlier finding under a new id):\n${JSON.stringify(open)}` : ''
  const lenses = open.length ? LENSES.filter(l => l[0] === 'critical' || open.some(f => f.id.includes(l[0].toUpperCase()))) : LENSES
  const rs = (await parallel(lenses.map(([k, model, text, type]) => () => tryTwice(`${COMMON}${RO}\n\nYou are a reviewer. ${text}\n${pkg(base, head)}${prior}\nTry to refute each candidate yourself first and report only real defects, at most 8. Ids ${T}-R${round}-${k.toUpperCase()}-1 and so on. APPROVED means no important finding remains.`, { label: `review:${T}:${k}:r${round}`, phase: 'Review', model, schema: REVIEW, agentType: type || TYPE[k] || 'general-purpose' })))).filter(Boolean)
  const found = rs.flatMap(r => r.findings)
  const reopened = open.filter(f => rs.some(r => r.prior.some(p => p.id === f.id && !p.closed)))
  if (!found.length) return { lenses: rs.length, survivors: reopened, refuted: [] }
  phase('Verify')
  const vs = (await parallel(SK.map((s, i) => () => agent(`${COMMON}${RO}\n\nYou are a skeptic. Try to REFUTE each finding of this task review; default to refuted=true when you are not convinced after checking the code. ${s}\n${pkg(base, head)}\nOne vote per finding id:\n${JSON.stringify(found)}`, { label: `skeptic:${T}:${i}:r${round}`, phase: 'Verify', model: 'sonnet', schema: VOTES })))).filter(Boolean)
  const judged = found.map(f => { const v = vs.map(x => x.votes.find(y => y.id === f.id)).filter(Boolean); return { ...f, votes: v.map(x => ({ refuted: x.refuted, severity: x.severity, reason: x.reason })), survives: v.length === 0 || v.filter(x => x.refuted).length * 2 < v.length } })
  return { lenses: rs.length, survivors: [...reopened, ...judged.filter(f => f.survives)], refuted: judged.filter(f => !f.survives) }
}
let head = impl.head_tree
let result = await reviewRound(impl.base_tree, head, 0, [])
const expected = LENSES.length
const history = [{ round: 0, lenses: `${result.lenses}/${expected}`, survivors: result.survivors, refuted: result.refuted.map(f => ({ id: f.id, problem: f.problem })) }]
const fixes = []
for (let round = 1; round <= 3 && result.survivors.length; round++) {
  phase('Fix')
  const fix = await tryTwice(`${COMMON}\n\nYou are the implementer of fix round ${round}. Read docs/mvp/exec-state/reports/${T}-report.md, then close every finding below, the defect class and not only the listed case. RED first for each (a test that fails on the current code), then GREEN, then the regression suites (${(A.suites || []).join(', ')}). Edit only the task's declared files (${(impl.files || []).join(', ')}) and a new test file if one is needed. An existing test file that your required change breaks counts as declared when only its setup (fixtures, stubs, overrides) has to follow the new behaviour: adapt it, keep every assertion, and list it in files. If you disagree with a finding, leave it open and say why. Checkpoint "${T}:fix${round}-head" at the end and append a "Fix round ${round}" section to the report.\n${JSON.stringify(result.survivors.map(({ votes, ...f }) => f))}`, { label: `fix:${T}:r${round}`, phase: 'Fix', model: 'opus', schema: IMPL })
  if (!fix) { log(`${T}: fix round ${round} returned nothing`); break }
  fixes.push(fix)
  for (const f of fix.files || []) if (!impl.files.includes(f)) impl.files.push(f)
  const from = head
  head = fix.head_tree
  result = await reviewRound(from, head, round, result.survivors)
  history.push({ round, lenses: `${result.lenses}`, survivors: result.survivors, refuted: result.refuted.map(f => ({ id: f.id, problem: f.problem })) })
}
return { task: T, outcome: result.survivors.some(f => f.severity === 'important') ? 'open-important' : result.survivors.length ? 'open-minor' : 'clean', head_tree: head, impl, fixes, history }
