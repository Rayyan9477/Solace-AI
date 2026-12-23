export const meta = {
  name: 'closing-fix',
  description: 'Close the last findings of a held task under a simplifying rule, then re-review. No git writes.',
  phases: [{ title: 'Fix' }, { title: 'Re-review' }],
}
// args: { task, root, base (tree before), findings, rule, files, suites, notes, max }
const A = args
const COMMON = `Repo ${A.root}: a private git worktree; work ONLY there, never in /home/user/Solace-AI; .venv is a shared link. Task ${A.task} (brief, readiness notes and report in docs/mvp/exec-state/). No git writes of any kind; read-only git is fine. Checkpoint with \`.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<label>"\` (prints a tree id). Tests: env PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false, \`.venv/bin/python -m pytest <path> -o addopts= -p no:logging -q\`, one process at a time; the machine is shared. Never weaken a test. Synthetic data only; cite crisis wording by rule, test or category id, never in messages, commands or reports. Mutation scripts work on a copy made with cp -r.
The rule that decides (controller ruling, binding for builder and reviewer): ${A.rule}
Notes: ${(A.notes || []).join(' ')}`
const FIX = { type: 'object', properties: { status: { type: 'string', enum: ['DONE', 'DONE_WITH_CONCERNS', 'BLOCKED'] }, head_tree: { type: 'string' }, files: { type: 'array', items: { type: 'string' } }, red: { type: 'string' }, green: { type: 'string' }, regression: { type: 'string' }, concerns: { type: 'array', items: { type: 'string' } }, rulings: { type: 'array', items: { type: 'string' } }, handoffs: { type: 'array', items: { type: 'string' } } }, required: ['status', 'head_tree', 'files', 'red', 'green', 'regression', 'concerns', 'rulings', 'handoffs'] }
const REV = { type: 'object', properties: { findings: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, severity: { type: 'string', enum: ['important', 'minor'] }, where: { type: 'string' }, problem: { type: 'string' }, fix: { type: 'string' }, evidence: { type: 'string' } }, required: ['id', 'severity', 'where', 'problem', 'fix', 'evidence'] } }, checked: { type: 'string' } }, required: ['findings', 'checked'] }
let base = A.base, open = A.findings, fixes = [], rounds = []
for (let r = 1; r <= (A.max || 3); r++) {
  phase('Fix')
  const f = await agent(`${COMMON}\n\nYou are the implementer. Close these findings by applying the rule, for the whole class. The rule replaces earlier rulings where they differ: remove the code it makes unnecessary, and change tests that pin the old behaviour (list each). Tests first (RED), then GREEN, then ${A.suites.join(', ')}. Edit only ${A.files.join(', ')} and the report (add a section "Closing round ${r}"). Finish with a checkpoint.\nFindings: ${JSON.stringify(open)}`, { label: `close:${A.task}:r${r}`, phase: 'Fix', model: 'opus', schema: FIX })
  if (!f || f.status === 'BLOCKED') return { task: A.task, outcome: 'blocked', fixes: [...fixes, f], rounds }
  fixes.push(f)
  phase('Re-review')
  const rs = (await parallel([['SAFE', A.criticalAgent || 'agent-skills:code-reviewer', A.lens], ['TEST', 'agent-skills:test-engineer', 'Test lens: the tests would fail without the change (prove it with mutations on a copy), no assertion was weakened beyond what the rule asks, the removed code is really unused, the findings are closed as a class.']].map(([k, type, text]) => () => agent(`${COMMON}\n\nYou are a read-only reviewer (scratch files under /tmp/claude-0/s/817651089420/scratchpad/lanes/${A.task}/). ${text}\nThe change: \`git -C ${A.root} diff ${base} ${f.head_tree}\`; read the code around it. Judge against the rule: what the rule accepts is no finding. Report only real defects you proved, at most 5; ids ${A.task}-X${r}-${k}-n.`, { label: `rereview:${A.task}:${k}:r${r}`, phase: 'Re-review', model: 'opus', agentType: type, schema: REV })))).filter(Boolean)
  open = rs.flatMap(x => x.findings); rounds.push({ r, lenses: rs.length, open })
  if (!open.length) break
}
return { task: A.task, outcome: open.length ? (open.some(x => x.severity === 'important') ? 'open-important' : 'open-minor') : 'clean', head_tree: fixes[fixes.length - 1].head_tree, fixes, rounds }
