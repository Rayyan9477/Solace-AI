// Stub harness for w1-phase-wf.js (plan W1-next-steps 2.1 "Verification", items 1 and 3).
//   node docs/mvp/exec-state/tools/test_w1_phase_wf.mjs
// It loads the workflow script as an async function body, gives it stub agent/parallel/log/phase/args, and checks
// what the script asks for and how it schedules. No real agent, git or Docker is involved.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const SRC = readFileSync(new URL('./w1-phase-wf.js', import.meta.url), 'utf8')
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor

// A git write verb, or the GitHub CLI, that an agent could be told to run. Any run of global options may come before
// the verb (-C <dir>, -c k=v, --no-optional-locks, --literal-pathspecs, --git-dir <d>, --work-tree=<d>, ...): the
// project's own Invoke-Git uses that form (S0-workflow-GIT-4). Some listed verbs also have read-only uses (config,
// remote, reflog, branch, stash list): no prompt needs them, so the guard flags every use.
const GIT_VERBS = [
  'add', 'commit', 'commit-tree', 'push', 'pull', 'fetch', 'switch', 'checkout', 'checkout-index', 'branch', 'stash',
  'reset', 'restore', 'rebase', 'merge', 'tag', 'worktree', 'clean', 'cherry-pick', 'revert', 'apply', 'am', 'mv', 'rm',
  'init', 'clone', 'update-ref', 'update-index', 'symbolic-ref\\s+(?:-d|--delete)', 'gc', 'prune', 'config', 'notes',
  'replace', 'submodule', 'remote', 'reflog', 'filter-branch', 'filter-repo', 'sparse-checkout', 'read-tree',
  'write-tree', 'mktree', 'mktag', 'hash-object(?:\\s+-[\\w-]+)*\\s+-w', 'fast-import', 'bisect', 'maintenance',
  'repack', 'pack-refs', 'lfs',
]
// Each option token parses one way only (S0-workflow-fix1-NEW-3): '-{1,2}(?!-)' cannot read '--x' as '-' + '-x', and an
// option argument never starts with '-', so '-c -c' is two bare options. The repeated group then backtracks linearly.
const GIT_OPT = '(?:-[Cc]\\s+(?!-)\\S+|--(?:git-dir|work-tree|namespace|exec-path|config-env)\\s+(?!-)\\S+|-{1,2}(?!-)[\\w-]+(?:=\\S+)?)'
const GIT_WRITE = new RegExp('\\bgit(?:\\s+' + GIT_OPT + ')*\\s+(?:' + GIT_VERBS.join('|') + ')\\b', 'i')
const GH_CLI = /\bgh\b/i

function task(id, o = {}) {
  return {
    id, phase: 'A', title: 'title of ' + id, review: 'standard', model: 'sonnet', real_infra: false, height: 1,
    priority: 0, mutex: [id], deps: [], extra_deps_rule: '', external: false, needs_network: false, status: 'todo', ...o,
  }
}

const OK_PRE = {
  ok: true, abort_reason: '', branch: 'wf-dry', head: 'abcdef1234567890', now: '2026-12-15T09:00:00', baseline_dirty: [],
  c_free_gb: 50, d_free_gb: 20, docker_ok: true, done_ids: [], external_ids: [], notes: '',
}
const impl = id => ({
  status: 'DONE', files_changed: ['f/' + id + '.py'], start_tree: 's' + id, head_tree: 'h' + id, review_package: 'pkg/' + id,
  report_path: 'rep/' + id, red_evidence: 'red', green_evidence: 'green', concerns: '', rulings: [],
})
const finding = (id, extra = {}) => ({
  id, severity: 'important', file: 'f.py', line: 3, problem: 'PROBLEM-TEXT-' + id, failure_scenario: 'scenario', fix: 'fix', evidence: 'ev', ...extra,
})
// A bookkeeper result whose append_commit_cmds.py call exited 0.
const bookOk = (o = {}) => ({
  files_listed: [], shared: [], unowned_dirty: [], baseline_warnings: [], parse_ok: true, tool_exit: 0, tool_error: '',
  done_ids: [], external_ids: [], now: OK_PRE.now, notes: '', ...o,
})
const RID = 'w1-a-20261215T090000'  // the run id the preflight time of OK_PRE gives
const SCRIPT = `D:/tmp/mvp-exec/wf/${RID}-commit-commands.ps1`
const HELD = SCRIPT + '.held'
const factsOf = c => JSON.parse(c.prompt.slice(c.prompt.indexOf('Facts:') + 'Facts:'.length))

// handlers: label-prefix -> (ctx) => value. A handler may return null (an agent that died).
async function runWf({ args, handlers = {}, pre = {} }) {
  const calls = []
  const logs = []
  const state = { done: new Set(), clock: 0, counts: {} }
  const base = {
    preflight: () => ({ ...OK_PRE, ...pre }),
    impl: c => impl(c.id),
    review: () => ({ spec_verdict: 'PASS', quality_verdict: 'APPROVED', findings: [] }),
    skeptic: () => ({ refuted: false, severity_ok: true, reason: '' }),
    book: c => {
      if (c.prompt.includes('Outcome: done')) state.done.add(c.id)
      return bookOk({ done_ids: [...state.done] })
    },
    hold: () => ({ script_held: true, held_path: 'held', note: '' }),
    poll: () => ({ done_ids: [...state.done], external_ids: [], now: OK_PRE.now }),
    'agy-gate': () => ({ status: 'ran', error: '', tree: 'treeX', report_path: 'rep/agy', review_package: 'pkg/agy', findings: [] }),
    close: () => ({ script_path: 'D:/tmp/mvp-exec/wf/run-commit-commands.ps1', pr_body_path: 'D:/tmp/mvp-exec/wf/run-pr-body.md', report_path: 'rep/close', parse_ok: true, warnings: [], owner_summary: 'ok' }),
  }
  const h = { ...base, ...handlers }
  const agent = async (prompt, opts = {}) => {
    const label = opts.label || ''
    const [head, ...rest] = label.split(':')
    // A retry label (x-retry:...) falls back to the handler of x and shares its call count.
    const root = label.replace(/^([\w-]+?)-retry/, '$1')
    const c = { label, head, id: rest[0], rest, prompt, opts, n: (state.counts[root] = (state.counts[root] || 0) + 1), state }
    calls.push(c)
    await new Promise(r => setImmediate(r))
    const fn = h[head] || h[head.replace(/-retry$/, '')]
    if (!fn) throw new Error('no stub for agent label ' + label)
    return fn(c)
  }
  const parallel = fns => Promise.all(fns.map(f => f()))
  const log = m => logs.push(String(m))
  const fn = new AsyncFunction('agent', 'parallel', 'log', 'phase', 'args', SRC.replace('export const meta', 'const meta'))
  const result = await fn(agent, parallel, log, () => {}, args)
  return { result, calls, logs, state }
}

const dispatched = calls => calls.filter(c => c.head === 'impl').map(c => c.id)

const tests = []
const test = (name, f) => tests.push([name, f])

// ---------- 1. no git write verb and no gh outside the owner's template ----------
test('source: no git write verb or gh outside the owner template', () => {
  const m = SRC.match(/\/\/ OWNER-TEMPLATE-BEGIN[\s\S]*?\/\/ OWNER-TEMPLATE-END/)
  assert.ok(m, 'the OWNER-TEMPLATE-BEGIN/END region is missing')
  assert.match(m[0], GIT_WRITE, 'the template region must hold the owner commands (the test would be vacuous otherwise)')
  assert.match(m[0], GH_CLI)
  const rest = SRC.replace(m[0], '')
  assert.equal((rest.match(GIT_WRITE) || [])[0], undefined, 'git write verb outside the template: ' + (rest.match(GIT_WRITE) || [])[0])
  assert.equal((rest.match(GH_CLI) || [])[0], undefined, 'gh outside the template')
})

test('prompts: no agent is asked for a git write verb or gh over a full run (impl, review, fix, gate, close)', async () => {
  const sched = [task('T1', { review: 'safety-critical' })]
  const { calls } = await runWf({
    args: { phase: 'A', schedule: sched },
    handlers: {
      review: c => (c.n === 1 ? { spec_verdict: 'FAIL', quality_verdict: 'CHANGES_REQUESTED', findings: [finding('T1-F1')] } : { spec_verdict: 'PASS', quality_verdict: 'APPROVED', findings: [] }),
      fix1: () => ({ items: [{ id: 'T1-F1', result: 'fixed', evidence: 'e', ruling: '' }], files_changed: ['f.py'], review_package: 'p', report_path: 'r' }),
      're-review1': () => ({ prior: [{ id: 'T1-F1', closed: true, note: 'n' }], new_findings: [] }),
    },
  })
  assert.ok(calls.length > 6)
  const roles = new Set(calls.map(c => c.head))
  for (const r of ['preflight', 'impl', 'review', 'fix1', 'book', 'close']) assert.ok(roles.has(r), 'role not exercised: ' + r)
  for (const c of calls) {
    assert.equal((c.prompt.match(GIT_WRITE) || [])[0], undefined, c.label + ' asks for a git write: ' + (c.prompt.match(GIT_WRITE) || [])[0])
    assert.equal((c.prompt.match(GH_CLI) || [])[0], undefined, c.label + ' mentions gh')
  }
  // The rule itself is stated to every agent.
  for (const c of calls) assert.match(c.prompt, /No agent (makes a git write|runs)/, c.label + ' lacks the no-git rule')
})

// ---------- 2. preflight ----------
for (const [name, pre, want] of [
  ['a detached HEAD', { branch: 'HEAD' }, /detached/i],
  ['an empty branch', { branch: '' }, /detached|branch/i],
  ['main', { branch: 'main' }, /main/i],
  ['low disk on D:', { d_free_gb: 1.5 }, /disk.*D:|D:.*disk/i],
  ['low disk on C:', { c_free_gb: 4 }, /disk.*C:|C:.*disk/i],
  ['an agent that says not ok', { ok: false, abort_reason: 'x broke' }, /x broke/],
]) {
  test('preflight refuses ' + name, async () => {
    const { result, calls } = await runWf({ args: { phase: 'A', schedule: [task('T1')] }, pre })
    assert.equal(result.stopped, 'preflight')
    assert.match(result.reason, want)
    assert.equal(dispatched(calls).length, 0)
  })
}
test('preflight: step-2 floors are 40 GB on C: and 10 GB on D:', async () => {
  const lo = await runWf({ args: { phase: 'A', floors: 'step2', schedule: [task('T1')] }, pre: { c_free_gb: 30 } })
  assert.equal(lo.result.stopped, 'preflight')
  const hi = await runWf({ args: { phase: 'A', floors: 'step2', schedule: [task('T1')] }, pre: { c_free_gb: 41, d_free_gb: 11 } })
  assert.deepEqual(hi.result.done, ['T1'])
})
test('preflight: require_clean refuses a dirty baseline, the default does not', async () => {
  const dirty = ['docs/x.md']
  const a = await runWf({ args: { phase: 'A', schedule: [task('T1')] }, pre: { baseline_dirty: dirty } })
  assert.deepEqual(a.result.done, ['T1'])
  const b = await runWf({ args: { phase: 'A', require_clean: true, schedule: [task('T1')] }, pre: { baseline_dirty: dirty } })
  assert.equal(b.result.stopped, 'preflight')
})
test('preflight prompt is read-only: no fetch, switch, pull', async () => {
  const { calls } = await runWf({ args: { phase: 'A', schedule: [task('T1')] } })
  const p = calls.find(c => c.head === 'preflight').prompt
  assert.match(p, /rev-parse/)
  assert.doesNotMatch(p, /\bfetch\b|\bswitch\b|\bpull\b/i)
})
test('phase B is refused while a phase A task is open (R-2)', async () => {
  const sched = [task('A1'), task('B1', { phase: 'B', deps: ['A1'] })]
  const { result } = await runWf({ args: { phase: 'B', schedule: sched } })
  assert.equal(result.stopped, 'phase A open')
})

// ---------- 3. null agents ----------
test('one null implementer gives a narrowed retry, then the task completes', async () => {
  let seen = 0
  const { result, calls } = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: { impl: c => (++seen === 1 ? null : impl(c.id)), 'impl-retry': c => impl(c.id) },
  })
  assert.deepEqual(result.done, ['T1'])
  const retry = calls.find(c => c.prompt.includes('NARROWED RETRY'))
  assert.ok(retry, 'no narrowed retry prompt')
  assert.match(retry.prompt, /ids only/i)
  assert.equal(result.tally.nulls, 1)
  assert.equal(result.tally.retries, 1)
})
test('two null implementers give blocked with a Ruling', async () => {
  const { result, calls } = await runWf({ args: { phase: 'A', schedule: [task('T1')] }, handlers: { impl: () => null, 'impl-retry': () => null } })
  assert.deepEqual(result.done, [])
  assert.equal(result.blocked[0].id, 'T1')
  const book = calls.find(c => c.head === 'book')
  assert.match(book.prompt, /Outcome: blocked/)
  assert.match(book.prompt, /Ruling: T1 blocked: .*null/i)
  assert.equal(result.tally.nulls, 2)
})
test('a null fix round retries one open finding at a time; a second null blocks with a Ruling after the others are attempted', async () => {
  const f1 = finding('T1-F1', { problem: 'SECRET-PROBLEM-ONE' })
  const f2 = finding('T1-F2', { problem: 'SECRET-PROBLEM-TWO' })
  const { result, calls } = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: {
      review: c => (c.n === 1 ? { spec_verdict: 'FAIL', quality_verdict: 'CHANGES_REQUESTED', findings: [f1, f2] } : { spec_verdict: 'PASS', quality_verdict: 'APPROVED', findings: [] }),
      fix1: () => null,
      fixn1: c => (c.rest[1] === 'T1-F1' ? null : { items: [{ id: 'T1-F2', result: 'fixed', evidence: 'e', ruling: '' }], files_changed: ['g.py'], review_package: 'p', report_path: 'r' }),
      're-review1': () => ({ prior: [{ id: 'T1-F2', closed: true, note: 'n' }], new_findings: [] }),
    },
  })
  const narrowed = calls.filter(c => c.head === 'fixn1')
  assert.deepEqual(narrowed.map(c => c.rest[1]), ['T1-F1', 'T1-F2'], 'one narrowed call per finding, in order, none skipped')
  for (const c of narrowed) {
    assert.match(c.prompt, /NARROWED RETRY/)
    assert.doesNotMatch(c.prompt, /SECRET-PROBLEM/, 'the narrowed prompt must carry ids only')
  }
  assert.deepEqual(result.done, [])
  assert.match(result.blocked[0].why, /T1-F1/)
  const book = calls.find(c => c.head === 'book')
  assert.match(book.prompt, /Ruling: T1 blocked: .*T1-F1.*null/i)
})
test('a null reviewer retries narrowed, then blocks on a second null', async () => {
  const a = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: { review: c => (c.n === 1 ? null : { spec_verdict: 'PASS', quality_verdict: 'APPROVED', findings: [] }) },
  })
  assert.deepEqual(a.result.done, ['T1'])
  const b = await runWf({ args: { phase: 'A', schedule: [task('T1')] }, handlers: { review: () => null } })
  assert.deepEqual(b.result.done, [])
  assert.match(b.result.blocked[0].why, /review/i)
})
test('a finding whose skeptics all die survives (fail closed)', async () => {
  const { result, calls } = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: {
      review: c => (c.n === 1 ? { spec_verdict: 'FAIL', quality_verdict: 'CHANGES_REQUESTED', findings: [finding('T1-F1', { severity: 'minor' })] } : { spec_verdict: 'PASS', quality_verdict: 'APPROVED', findings: [] }),
      skeptic: () => null,
      fix1: () => ({ items: [{ id: 'T1-F1', result: 'fixed', evidence: 'e', ruling: '' }], files_changed: ['f.py'], review_package: 'p', report_path: 'r' }),
      're-review1': () => ({ prior: [{ id: 'T1-F1', closed: true, note: 'n' }], new_findings: [] }),
    },
  })
  assert.ok(calls.some(c => c.head === 'fix1'), 'the finding was dropped instead of fixed')
  assert.deepEqual(result.done, ['T1'])
})

// ---------- 4. drain_at ----------
test('drain_at stops dispatch once a lane reports a time past it', async () => {
  const sched = [task('T1'), task('T2', { deps: ['T1'] }), task('T3', { deps: ['T2'] })]
  const { result, calls } = await runWf({
    args: { phase: 'A', schedule: sched, drain_at: '2026-12-15T12:00:00' },
    handlers: { book: c => { c.state.done.add(c.id); return bookOk({ done_ids: [...c.state.done], now: '2026-12-15T13:00:00' }) } },
  })
  assert.deepEqual(dispatched(calls), ['T1'])
  assert.deepEqual(result.done, ['T1'])
  assert.equal(result.paused_by_drain, true)
  assert.deepEqual(result.not_run.map(n => n.id).sort(), ['T2', 'T3'])
  assert.match(calls.find(c => c.head === 'close').prompt, /paused_by_owner_time_limit": true/)
})
test('drain_at already past at preflight dispatches nothing', async () => {
  const { calls, result } = await runWf({ args: { phase: 'A', schedule: [task('T1')], drain_at: '2026-12-15T08:00:00' } })
  assert.deepEqual(dispatched(calls), [])
  assert.equal(result.paused_by_drain, true)
})
test('a drain that is not reached lets the run finish', async () => {
  const sched = [task('T1'), task('T2', { deps: ['T1'] })]
  const { result } = await runWf({ args: { phase: 'A', schedule: sched, drain_at: '2026-12-15T23:00:00' } })
  assert.deepEqual(result.done, ['T1', 'T2'])
  assert.equal(result.paused_by_drain, false)
})

// ---------- 5. no_docker ----------
test('no_docker skips real-infra tasks and their dependents, and tells every agent', async () => {
  const sched = [task('T1'), task('RI', { real_infra: true }), task('T3', { deps: ['RI'] }), task('T4', { deps: ['T1'] })]
  const { result, calls, logs } = await runWf({ args: { phase: 'A', schedule: sched, no_docker: true } })
  assert.deepEqual(result.done.sort(), ['T1', 'T4'])
  assert.deepEqual(result.not_run.map(n => n.id).sort(), ['RI', 'T3'])
  assert.deepEqual(result.real_infra_skipped, ['RI'])
  for (const c of calls) assert.match(c.prompt, /NO DOCKER/, c.label)
  assert.ok(logs.some(l => /No-Docker/i.test(l)))
  const p = calls.find(c => c.head === 'preflight').prompt
  assert.match(p, /skip.*docker|docker.*skip/i)
})
test('docker on: real-infra runs, at most 2 at once', async () => {
  const sched = ['R1', 'R2', 'R3'].map(i => task(i, { real_infra: true }))
  let running = 0, peak = 0
  const { result } = await runWf({
    args: { phase: 'A', schedule: sched },
    handlers: { impl: async c => { running++; peak = Math.max(peak, running); await new Promise(r => setTimeout(r, 10)); running--; return impl(c.id) } },
  })
  assert.equal(result.done.length, 3)
  assert.equal(peak, 2)
})

// ---------- 6. done-set refresh ----------
test('external-done.json refresh unblocks a waiting task (poll agent)', async () => {
  const sched = [task('EXT', { external: true }), task('T1', { deps: ['EXT'] }), task('T2')]
  let polls = 0
  const { result, calls } = await runWf({
    args: { phase: 'A', schedule: sched, poll_minutes: 25 },
    handlers: { poll: c => ({ done_ids: [...c.state.done], external_ids: ++polls >= 2 ? ['EXT'] : [], now: '2026-12-15T10:00:00' }) },
  })
  assert.deepEqual(result.done.sort(), ['T1', 'T2'])
  assert.equal(polls, 2)
  assert.deepEqual(dispatched(calls).includes('EXT'), false, 'an external task is never dispatched')
  const p = calls.find(c => c.head === 'poll').prompt
  assert.match(p, /external-done\.json/)
  assert.match(p, /25/)
})
test('the bookkeeper done_ids merge unblocks a dependent that waits on a tracker change', async () => {
  const sched = [task('T1'), task('X', { phase: 'B' }), task('T2', { deps: ['X'] })]
  const { result } = await runWf({
    args: { phase: 'A', schedule: sched },
    handlers: { book: c => bookOk({ done_ids: [...c.state.done, 'X'] }) },
  })
  assert.deepEqual(result.done.sort(), ['T1', 'T2'])
})
test('the poll stops at drain_at and reports the waiting tasks', async () => {
  const sched = [task('EXT', { external: true }), task('T1', { deps: ['EXT'] })]
  const { result, calls } = await runWf({
    args: { phase: 'A', schedule: sched, drain_at: '2026-12-15T10:00:00' },
    handlers: { poll: () => ({ done_ids: [], external_ids: [], now: '2026-12-15T10:30:00' }) },
  })
  assert.equal(calls.filter(c => c.head === 'poll').length, 1)
  assert.equal(result.paused_by_drain, true)
  assert.deepEqual(result.not_run.map(n => n.id), ['T1'])
})
test('a blocked (non-external) dependency is never polled for', async () => {
  const sched = [task('T1'), task('T2', { deps: ['T1'] })]
  const { result, calls } = await runWf({ args: { phase: 'A', schedule: sched }, handlers: { impl: () => null, 'impl-retry': () => null } })
  assert.equal(calls.filter(c => c.head === 'poll').length, 0)
  assert.deepEqual(result.not_run.map(n => n.id), ['T2'])
})

// ---------- 7. phase F, priority, heights ----------
test('phase F tasks dispatch through the same loop', async () => {
  const sched = [task('A1'), task('F1', { phase: 'F', deps: ['A1'], model: 'opus', review: 'safety-critical' }), task('F2', { phase: 'F', deps: ['F1'] })]
  const { result, calls } = await runWf({ args: { phase: 'F', schedule: sched }, pre: { done_ids: ['A1'] } })
  assert.deepEqual(result.done, ['F1', 'F2'])
  assert.deepEqual(dispatched(calls), ['F1', 'F2'])
  assert.equal(calls.find(c => c.head === 'impl' && c.id === 'F1').opts.model, 'opus')
})
test('phase F waits for its phase A and B dependencies', async () => {
  const sched = [task('A1'), task('F1', { phase: 'F', deps: ['A1'] })]
  const { result } = await runWf({ args: { phase: 'F', schedule: sched } })
  assert.deepEqual(result.done, [])
  assert.deepEqual(result.not_run.map(n => n.id), ['F1'])
})
test('priority is picked before height (R-24)', async () => {
  const k = ['shared']
  const sched = [task('LOW', { mutex: k, height: 9 }), task('HIGH', { mutex: k, priority: 1 })]
  const { calls } = await runWf({ args: { phase: 'A', schedule: sched } })
  assert.deepEqual(dispatched(calls), ['HIGH', 'LOW'])
})
test('heights are recomputed over the live todo set, not read from the stale field (R-20)', async () => {
  const k = ['shared']
  const sched = [
    task('P', { mutex: k, height: 5 }),
    task('Q', { mutex: k, height: 1 }), task('Q2', { deps: ['Q'], height: 1 }), task('Q3', { deps: ['Q2'], height: 1 }),
  ]
  const { calls } = await runWf({ args: { phase: 'A', schedule: sched } })
  assert.equal(dispatched(calls)[0], 'Q', 'the longest live chain starts first')
})
test('review class breaks a height tie', async () => {
  const k = ['shared']
  const sched = [task('S', { mutex: k }), task('C', { mutex: k, review: 'safety-critical' })]
  const { calls } = await runWf({ args: { phase: 'A', schedule: sched } })
  assert.deepEqual(dispatched(calls), ['C', 'S'])
})
test('mutex-disjoint tasks run together up to 6 lanes; a shared key serialises', async () => {
  const sched = [...'abcdefgh'].map(i => task(i))
  let running = 0, peak = 0
  const { result } = await runWf({
    args: { phase: 'A', schedule: sched },
    handlers: { impl: async c => { running++; peak = Math.max(peak, running); await new Promise(r => setTimeout(r, 10)); running--; return impl(c.id) } },
  })
  assert.equal(result.done.length, 8)
  assert.equal(peak, 6)
})

// ---------- 8. gate and close ----------
test('the close returns owner_commands with the script, the push and the PR commands', async () => {
  const { result } = await runWf({ args: { phase: 'A', branch: 'ignored', schedule: [task('T1')] } })
  const cmds = result.close.owner_commands
  assert.ok(Array.isArray(cmds) && cmds.length >= 4)
  const text = cmds.join('\n')
  assert.match(text, /powershell -ExecutionPolicy Bypass -File D:\/tmp\/mvp-exec\/wf\/run-commit-commands\.ps1/)
  assert.match(text, /-CommitBlocked/)
  assert.match(text, /git push origin wf-dry/)
  assert.match(text, /gh pr create --draft --base main --head wf-dry .*run-pr-body\.md/)
  assert.match(text, /gh pr comment/)
  assert.doesNotMatch(text, /--force|origin main/)
})
test('the AGY gate runs before the close, and its confirmed findings hold the script back until fixed', async () => {
  const order = []
  const { result, calls } = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: {
      'agy-gate': () => (order.push('gate'), { status: 'ran', error: '', tree: 't', report_path: 'rep/agy', review_package: 'pkg/agy', findings: [finding('AGY-1')] }),
      fix1: () => (order.push('gatefix'), { items: [{ id: 'AGY-1', result: 'blocked', evidence: 'cannot', ruling: '' }], files_changed: [], review_package: 'p', report_path: 'r' }),
      're-review1': () => ({ prior: [{ id: 'AGY-1', closed: false, note: 'open' }], new_findings: [] }),
      close: c => (order.push('close'), { script_path: '', pr_body_path: 'pr.md', report_path: 'r', parse_ok: true, warnings: [], owner_summary: 's' }),
    },
  })
  assert.deepEqual(order, ['gate', 'gatefix', 'close'])
  const close = calls.find(c => c.head === 'close')
  assert.match(close.prompt, /write_script": false|WRITE_SCRIPT=false/)
  assert.equal(result.close.gate_open.length, 1)
  assert.ok(!result.close.owner_commands.join('\n').includes('powershell -ExecutionPolicy'), 'no script, so no run command')
})
test('a clean gate lets the close write the script; agy_gate=false skips the gate', async () => {
  const a = await runWf({ args: { phase: 'A', schedule: [task('T1')] } })
  assert.match(a.calls.find(c => c.head === 'close').prompt, /--close/)
  const b = await runWf({ args: { phase: 'A', schedule: [task('T1')], agy_gate: false } })
  assert.equal(b.calls.filter(c => c.head === 'agy-gate').length, 0)
})
test('bookkeeper uses the commit-script tool and the lock-taking tools, and edits nothing else', async () => {
  const { calls } = await runWf({ args: { phase: 'A', schedule: [task('T1')], run_id: 'rid-1' } })
  const p = calls.find(c => c.head === 'book').prompt
  assert.match(p, /append_commit_cmds\.py/)
  assert.match(p, /mvp_docs\.py set T1 done/)
  assert.match(p, /mvp_exec\.py ledger/)
  assert.match(p, /external-done\.json/)
  assert.match(p, /rid-1/)
  assert.match(p, /recorded_head/)
})
test('the dry-run clone path reaches every agent prompt (repo arg)', async () => {
  const { calls } = await runWf({ args: { phase: 'A', schedule: [task('T1')], repo: 'D:/tmp/mvp-exec/wf-dry' } })
  for (const c of calls) {
    assert.match(c.prompt, /D:\/tmp\/mvp-exec\/wf-dry/, c.label)
    assert.doesNotMatch(c.prompt, /D:\/Repo\/Contextual-Chatbot/, c.label)
  }
})
test('the tally counts agents by role, nulls, retries and wall time', async () => {
  const { result } = await runWf({ args: { phase: 'A', schedule: [task('T1')] } })
  assert.ok(result.tally.by_role.impl >= 1)
  assert.ok(result.tally.by_role.book >= 1)
  assert.equal(typeof result.tally.wall_ms, 'number')
})

// ---------- 9. fix round 1 (S0-workflow-GIT-1 to GIT-4) ----------
test('GIT-4: the git-write guard catches global options before the verb and the wider verb set', () => {
  const must = [
    'git commit -m x', 'git revert HEAD', 'git --no-optional-locks commit -m x', 'git --literal-pathspecs add -- f',
    'git --no-optional-locks --literal-pathspecs -C $Repo add -- f', 'git -C D:/r -c core.x=1 commit',
    'git update-index --assume-unchanged f', 'git config user.name x', 'git notes add -m x', 'git replace a b',
    'git submodule update', 'git remote add o u', 'git reflog expire --all', 'git filter-branch x',
    'git sparse-checkout set d', 'git read-tree t', 'git write-tree', 'git checkout-index -a', 'git hash-object -w f',
    'git hash-object --stdin -w', 'git --git-dir D:/r/.git commit', 'git --work-tree=D:/r add f', 'git -P push',
    'Invoke-Git commit', 'git symbolic-ref -d HEAD', 'git -C "D:/r" stash',
  ]
  const mustNot = [
    'git status --porcelain=v1', 'git log --oneline -20', 'git rev-parse --abbrev-ref HEAD', 'git diff --stat a b',
    'git show HEAD', 'git ls-files', 'git cat-file -p x', 'git --no-optional-locks status', 'git hash-object -- f',
    'git archive --format=zip -o x.zip t', 'git -C D:/r diff --cached', 'a digit add', 'git rev-parse HEAD. Then add it',
  ]
  const missed = must.filter(s => !GIT_WRITE.test(s))
  const over = mustNot.filter(s => GIT_WRITE.test(s))
  assert.deepEqual(missed, [], 'missed: ' + missed.join(' | '))
  assert.deepEqual(over, [], 'flagged read-only: ' + over.join(' | '))
})

const gateRun = (handlers = {}, args = {}) => runWf({
  args: { phase: 'A', schedule: [task('T1')], ...args },
  handlers: {
    'agy-gate': () => ({ status: 'ran', error: '', tree: 't', report_path: 'rep/agy', review_package: 'pkg/agy', findings: [finding('AGY-1')] }),
    fix1: () => ({ items: [{ id: 'AGY-1', result: 'blocked', evidence: 'cannot', ruling: '' }], files_changed: [], review_package: 'pkg/agy-fix1', report_path: 'r' }),
    're-review1': () => ({ prior: [{ id: 'AGY-1', closed: false, note: 'open' }], new_findings: [] }),
    ...handlers,
  },
})

test('GIT-1: a gate that leaves findings open makes the close hold the per-task script first (renamed, unrunnable)', async () => {
  const { result, calls } = await gateRun({
    close: () => ({ script_path: '', pr_body_path: 'pr.md', report_path: 'r', parse_ok: true, warnings: [], owner_summary: 's', script_held: true }),
  })
  const p = calls.find(c => c.head === 'close').prompt
  const hold = p.indexOf('Move-Item')
  assert.ok(hold > 0, 'the close prompt does not tell the agent to move the per-task script out of the way')
  assert.ok(p.includes(SCRIPT) && p.includes(HELD), 'the hold step names neither the script nor the held path')
  assert.ok(hold < p.indexOf('mvp_docs.py check'), 'the hold step must come before every other close step')
  assert.match(p, /script_held/)
  assert.equal(calls.filter(c => c.head === 'hold').length, 0, 'the close confirmed the hold; no extra agent')
  const text = result.close.owner_commands.join('\n')
  assert.ok(!text.includes('powershell -ExecutionPolicy'), 'a held script must not be offered to run')
  assert.ok(!/No commit script was written/.test(text), 'the text must not claim that no script exists')
  assert.ok(text.includes(HELD), 'owner_commands must name the held file')
  assert.match(text, /held back/i)
})
test('GIT-1: the bookkeeper ledger line does not name the per-task script as the one the owner commits from', async () => {
  const { calls } = await runWf({ args: { phase: 'A', schedule: [task('T1')] } })
  const p = calls.find(c => c.head === 'book').prompt
  assert.doesNotMatch(p, /owner commits from [^\n]*commit-commands\.ps1/)
  assert.match(p, /phase close[^\n]*AGY gate/)
})
test('GIT-1: a close agent that returns null gets a hold agent; a clean close gets none', async () => {
  const a = await runWf({ args: { phase: 'A', schedule: [task('T1')] }, handlers: { close: () => null } })
  const h = a.calls.find(c => c.head === 'hold')
  assert.ok(h, 'no hold agent after a null close')
  assert.ok(h.prompt.includes('Move-Item') && h.prompt.includes(SCRIPT) && h.prompt.includes(HELD))
  assert.match(h.prompt, /No agent makes a git write/)
  const text = a.result.close.owner_commands.join('\n')
  assert.ok(!text.includes('powershell -ExecutionPolicy') && text.includes(HELD), text)
  const b = await runWf({ args: { phase: 'A', schedule: [task('T1')] } })
  assert.equal(b.calls.filter(c => c.head === 'hold').length, 0)
})
test('GIT-1: an unconfirmed hold gets the hold agent; a dead hold agent leaves a DO NOT RUN line first', async () => {
  const a = await gateRun({ close: () => ({ script_path: '', pr_body_path: 'pr.md', report_path: 'r', parse_ok: true, warnings: [], owner_summary: 's', script_held: false }) })
  assert.equal(a.calls.filter(c => c.head === 'hold').length, 1)
  const b = await gateRun({
    close: () => ({ script_path: '', pr_body_path: 'pr.md', report_path: 'r', parse_ok: true, warnings: [], owner_summary: 's', script_held: false }),
    hold: () => null,
  })
  assert.equal(b.calls.filter(c => /^hold/.test(c.head)).length, 2, 'one retry of the hold agent')
  assert.match(b.result.close.owner_commands[0], /DO NOT RUN/)
  assert.ok(b.result.close.owner_commands[0].includes(SCRIPT))
  assert.ok(!b.result.close.owner_commands.join('\n').includes('powershell -ExecutionPolicy'))
})

test('GIT-2: a bookkeeper whose commit tool exits non-zero is book_failed, logged, ruled and warned', async () => {
  const sched = [task('T1'), task('T2')]
  const { result, calls, logs } = await runWf({
    args: { phase: 'A', schedule: sched },
    handlers: {
      book: c => {
        if (c.prompt.includes('Outcome: done')) c.state.done.add(c.id)
        return c.id === 'T2'
          ? bookOk({ done_ids: [...c.state.done], parse_ok: false, tool_exit: 2, tool_error: 'refused, nothing written: files: tests/ names a directory', notes: 'exit 2' })
          : bookOk({ done_ids: [...c.state.done] })
      },
    },
  })
  assert.deepEqual(result.done.sort(), ['T1', 'T2'], 'the work is done; only its bookkeeping failed')
  const facts = factsOf(calls.find(c => c.head === 'close'))
  assert.equal(facts.finished.find(f => f.id === 'T2').book_failed, true)
  assert.equal(facts.finished.find(f => f.id === 'T1').book_failed, false)
  assert.ok(logs.some(l => l.includes('T2') && /bookkeeping failed/i.test(l) && l.includes('exit 2')), logs.join('\n'))
  assert.ok(facts.run_rulings.some(r => /^Ruling: T2 /.test(r) && r.includes('exit 2')), JSON.stringify(facts.run_rulings))
  const cmds = result.close.owner_commands
  const warn = cmds.findIndex(l => /WARNING/.test(l) && l.includes('T2'))
  const run = cmds.findIndex(l => l.includes('powershell -ExecutionPolicy'))
  assert.ok(warn >= 0 && warn < run, cmds.join('\n'))
  assert.match(calls.find(c => c.head === 'close').prompt, /run_rulings/)
})
test('GIT-2: a bookkeeper that reports no tool_exit, or dies twice, counts as failed', async () => {
  const a = await runWf({ args: { phase: 'A', schedule: [task('T1')] }, handlers: { book: () => { const r = bookOk(); delete r.tool_exit; return r } } })
  assert.equal(factsOf(a.calls.find(c => c.head === 'close')).finished[0].book_failed, true)
  const b = await runWf({ args: { phase: 'A', schedule: [task('T1')] }, handlers: { book: () => null } })
  const fb = factsOf(b.calls.find(c => c.head === 'close'))
  assert.equal(fb.finished[0].book_failed, true)
  assert.ok(fb.run_rulings.some(r => /^Ruling: T1 /.test(r)))
  assert.ok(b.logs.some(l => /T1.*bookkeeping failed/i.test(l)))
})
test('GIT-2: the bookkeeper runs the tool with --parse-check and returns its exit code', async () => {
  const { calls } = await runWf({ args: { phase: 'A', schedule: [task('T1')] } })
  const p = calls.find(c => c.head === 'book').prompt
  assert.match(p, /append_commit_cmds\.py --out-dir \S+ --parse-check /)
  assert.match(p, /tool_exit/)
})
test('GIT-2: directory and out-of-repo entries are left out of the task JSON with a Ruling; repo files stay', async () => {
  const files = ['src/x.py', 'tests/clinical/', 'D:/tmp/scratch/notes.md', 'D:/Repo/Contextual-Chatbot/src/y.py',
    'tests\\unit\\', 'd:/repo/contextual-chatbot/src/z.py', '../outside.py', 'src/../../up.py', '  ', 'C:\\Windows\\x.py']
  const { calls, logs } = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: { impl: c => ({ ...impl(c.id), files_changed: files }) },
  })
  const p = calls.find(c => c.head === 'book').prompt
  const json = JSON.parse(p.match(/^\s*(\{"run_id".*\})\s*$/m)[1])
  assert.deepEqual(json.files, ['src/x.py', 'D:/Repo/Contextual-Chatbot/src/y.py', 'd:/repo/contextual-chatbot/src/z.py', 'rep/T1', 'pkg/T1'])
  const ruling = p.split('\n').join(' ').match(/Ruling: T1 bookkeeping left out[^"]*/)
  assert.ok(ruling, 'no Ruling for the dropped entries')
  for (const d of ['tests/clinical/', 'D:/tmp/scratch/notes.md', 'tests/unit/', '../outside.py', 'src/../../up.py', 'C:/Windows/x.py']) assert.ok(ruling[0].includes(d), 'Ruling lacks ' + d)
  assert.ok(logs.some(l => /T1.*left out/.test(l)))
})

test('GIT-3: the AGY gate fix files are booked as their own block before the close', async () => {
  const order = []
  const { result, calls } = await gateRun({
    fix1: () => (order.push('gatefix'), { items: [{ id: 'AGY-1', result: 'fixed', evidence: 'e', ruling: '' }], files_changed: ['src/x.py', 'src/new_helper.py', 'tests/test_agy1.py'], review_package: 'pkg/agy-fix1', report_path: 'r' }),
    're-review1': () => ({ prior: [{ id: 'AGY-1', closed: true, note: 'n' }], new_findings: [] }),
    book: c => (order.push('book:' + c.id), bookOk()),
    close: () => (order.push('close'), { script_path: SCRIPT, pr_body_path: 'pr.md', report_path: 'r', parse_ok: true, warnings: [], owner_summary: 's', script_held: false }),
  })
  assert.deepEqual(order, ['book:T1', 'gatefix', 'book:AGY-GATE', 'close'])
  const p = calls.find(c => c.head === 'book' && c.id === 'AGY-GATE').prompt
  const json = JSON.parse(p.match(/^\s*(\{"run_id".*\})\s*$/m)[1])
  assert.equal(json.task_id, 'AGY-GATE')
  assert.equal(json.status, 'done')
  for (const f of ['src/x.py', 'src/new_helper.py', 'tests/test_agy1.py']) assert.ok(json.files.includes(f), f)
  assert.doesNotMatch(p, /mvp_docs\.py set/, 'the gate block is not a tracker row')
  assert.ok(result.close.owner_commands.join('\n').includes('powershell -ExecutionPolicy Bypass -File ' + SCRIPT))
})
test('GIT-3: a gate block that cannot be booked holds the script back; an open gate books its block as blocked', async () => {
  const a = await gateRun({
    fix1: () => ({ items: [{ id: 'AGY-1', result: 'fixed', evidence: 'e', ruling: '' }], files_changed: ['src/new_helper.py'], review_package: 'pkg/agy-fix1', report_path: 'r' }),
    're-review1': () => ({ prior: [{ id: 'AGY-1', closed: true, note: 'n' }], new_findings: [] }),
    book: c => (c.id === 'AGY-GATE' ? bookOk({ tool_exit: 1, tool_error: 'failed: state lock timeout' }) : bookOk()),
    close: () => ({ script_path: '', pr_body_path: 'pr.md', report_path: 'r', parse_ok: true, warnings: [], owner_summary: 's', script_held: true }),
  })
  const fa = factsOf(a.calls.find(c => c.head === 'close'))
  assert.equal(fa.write_script, false)
  assert.ok(fa.gate.rulings.some(r => /AGY-GATE/.test(r) && /held back/.test(r)), JSON.stringify(fa.gate.rulings))
  assert.ok(!a.result.close.owner_commands.join('\n').includes('powershell -ExecutionPolicy'))
  const b = await gateRun()
  const pb = b.calls.find(c => c.head === 'book' && c.id === 'AGY-GATE').prompt
  assert.equal(JSON.parse(pb.match(/^\s*(\{"run_id".*\})\s*$/m)[1]).status, 'blocked')
})

// ---------- 10. fix round 2 (S0-workflow-fix1-NEW-1 to NEW-4) ----------
const closeOut = (o = {}) => ({ script_path: '', pr_body_path: 'pr.md', report_path: 'r', parse_ok: true, warnings: [], owner_summary: 's', script_held: false, ...o })

test('NEW-1: with a clean gate, a close that returns no script cannot vouch for a hold it was never asked to do', async () => {
  // append_commit_cmds.py --close failed (exit 1, nothing written), yet the close says script_held=true.
  const a = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: { close: () => closeOut({ parse_ok: false, warnings: ['--close exit 1: state lock timeout'], script_held: true }) },
  })
  const p = a.calls.find(c => c.head === 'close').prompt
  assert.ok(!p.includes('Move-Item'), 'a clean gate: the close is not asked to hold anything')
  assert.match(p, /--close/)
  assert.match(p, /exits non-zero or prints no result, return script_path "" and script_held=false/, 'the failure branch must state script_held=false')
  assert.equal(a.calls.filter(c => c.head === 'hold').length, 1, 'the close never renamed the script, so the hold agent must')
  const text = a.result.close.owner_commands.join('\n')
  assert.ok(!text.includes('powershell -ExecutionPolicy'), text)
  assert.ok(text.includes(HELD), text)
  assert.equal(a.result.close.script_held, true, 'held only because the hold agent confirmed it')
  // The same close, and the hold agent dies twice: nothing confirmed the rename, so DO NOT RUN comes first.
  const b = await runWf({
    args: { phase: 'A', schedule: [task('T1')] },
    handlers: { close: () => closeOut({ parse_ok: false, script_held: true }), hold: () => null },
  })
  assert.match(b.result.close.owner_commands[0], /DO NOT RUN/)
  assert.ok(b.result.close.owner_commands[0].includes(SCRIPT))
  assert.equal(b.result.close.script_held, false)
  assert.ok(!b.result.close.owner_commands.join('\n').includes('.held; do not run it'), 'no claim of a rename that never happened')
})

test('NEW-2: with an open gate, a close that returns a script path anyway is never offered to the owner, and the hold is re-checked', async () => {
  const { result, calls } = await gateRun({ close: () => closeOut({ script_path: SCRIPT, script_held: true }) })
  const facts = factsOf(calls.find(c => c.head === 'close'))
  assert.equal(facts.write_script, false)
  const text = result.close.owner_commands.join('\n')
  assert.ok(!text.includes('powershell -ExecutionPolicy'), 'the R-26 hold-back: no run line while the gate is open\n' + text)
  assert.ok(text.includes(HELD), text)
  assert.match(text, /held back/i)
  // A close that returned a path when told not to write one disobeyed its prompt; its hold claim is checked again.
  assert.equal(calls.filter(c => c.head === 'hold').length, 1)
})

test('NEW-3: the git-write guard is linear in the number of options after git (no catastrophic backtracking)', () => {
  for (const tok of ['--opt', '--x=1', '-c', '-C', '--git-dir', '-c --no-pager']) {
    for (const n of [12, 16, 20, 24, 28, 40]) {
      const s = 'git ' + Array(n).fill(tok).join(' ') + ' status'
      const t0 = performance.now()
      const hit = GIT_WRITE.test(s)
      const ms = performance.now() - t0
      assert.equal(hit, false, 'flagged a read-only line: ' + s.slice(0, 60))
      assert.ok(ms < 50, `${n} x '${tok}' after git took ${ms.toFixed(1)} ms`)
    }
  }
  // Still caught after a long option run.
  assert.ok(GIT_WRITE.test('git ' + Array(40).fill('--opt').join(' ') + ' commit -m x'))
  assert.ok(GIT_WRITE.test('git ' + Array(40).fill('-c k=v').join(' ') + ' push'))
})

test('NEW-4: a bookkeeper that dies twice leaves its files and an actionable re-run in front of the owner', async () => {
  const sched = [task('T1'), task('T2')]
  const handlers = {
    impl: c => ({ ...impl(c.id), files_changed: ['src/' + c.id + '.py', ...(c.id === 'T2' ? ['src/was_dirty.py', 'tests/'] : [])] }),
    book: c => {
      if (c.id === 'T2') return null
      if (c.prompt.includes('Outcome: done')) c.state.done.add(c.id)
      return bookOk({ done_ids: [...c.state.done] })
    },
  }
  const pre = { baseline_dirty: ['src/was_dirty.py', 'docs/other.md'] }
  const { result, calls } = await runWf({ args: { phase: 'A', schedule: sched }, handlers, pre })
  const close = calls.find(c => c.head === 'close')
  const facts = factsOf(close)
  const bf = facts.book_failures.find(b => b.id === 'T2')
  const want = ['src/T2.py', 'src/was_dirty.py', 'rep/T2', 'pkg/T2']
  assert.deepEqual(bf.files, want, 'the failure entry names the files the block would have listed')
  assert.deepEqual(bf.task_spec, {
    run_id: RID, task_id: 'T2', title: 'title of T2', status: 'done', files: want,
    baseline_dirty: pre.baseline_dirty, recorded_branch: 'wf-dry', recorded_head: OK_PRE.head,
  }, 'the failure entry carries the exact task JSON the bookkeeper was given')
  // The close writes the task JSON when the bookkeeper did not, so the owner's re-run has its input.
  assert.match(close.prompt, /facts\.book_failures[^\n]*task_json[^\n]*does not exist[^\n]*task_spec/)
  const warn = result.close.owner_commands.find(l => /WARNING/.test(l) && l.includes('T2'))
  assert.ok(warn, result.close.owner_commands.join('\n'))
  for (const f of ['src/T2.py', 'src/was_dirty.py']) assert.ok(warn.includes(f), 'the WARNING lacks ' + f + ': ' + warn)
  assert.match(warn, new RegExp('append_commit_cmds\\.py --out-dir \\S+ --parse-check \\S+' + RID + '-T2-task\\.json'))
  assert.match(warn, new RegExp('append_commit_cmds\\.py --out-dir \\S+ --close ' + RID))
  // With the close dead too, the held line stays first and the WARNING still reaches the owner.
  const b = await runWf({ args: { phase: 'A', schedule: sched }, handlers: { ...handlers, close: () => null }, pre })
  assert.ok(b.result.close.owner_commands[0].includes(HELD), b.result.close.owner_commands[0])
  const warnB = b.result.close.owner_commands.find(l => /WARNING/.test(l) && l.includes('T2'))
  assert.ok(warnB && warnB.includes('src/was_dirty.py'), b.result.close.owner_commands.join('\n'))
})

// ---------- runner ----------
let failed = 0
for (const [name, f] of tests) {
  try {
    await f()
    console.log('ok   ' + name)
  } catch (e) {
    failed++
    console.log('FAIL ' + name + '\n     ' + String(e && e.message || e).split('\n').slice(0, 4).join('\n     '))
  }
}
console.log(`\n${tests.length - failed}/${tests.length} passed`)
process.exit(failed ? 1 : 0)
