"""record.py <task> <workflow task id> <tests line>: ledger completion, rulings and hand-offs of a lane, tracker row."""
import json, subprocess, sys
T, tid, tests = sys.argv[1:4]
CLOSED = sys.argv[4] if len(sys.argv) > 4 else ''   # how the controller closed what the lane left open
raw = open(f'/tmp/claude-0/-home-user-Solace-AI/e17a704b-7b3a-5b71-9eb5-4f7ef7fb2ebd/tasks/{tid}.output').read()
d = json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0]; d = d.get('result', d)
if isinstance(d, str): d = json.loads(d)
py, tool = '.venv/bin/python', 'docs/mvp/exec-state/tools/mvp_exec.py'
run = lambda *a: subprocess.run([py, *a], check=True, stdout=subprocess.DEVNULL)
one = lambda s: ' '.join(s.split())
last = d['fixes'][-1] if d['fixes'] else d['impl']
for part in [d['impl'], *d['fixes']]:
    for r in part['rulings']: run(tool, 'ledger', f'Ruling: {T} {one(r)}')
    for h in part['handoffs']:
        if not h.startswith(('Controller','No new')) and 'still stand' not in h and 'are unchanged' not in h: run(tool, 'handoff', f'(from {T}) {one(h)}')
rounds = len(d['fixes']); surv = [] if CLOSED else d['history'][-1]['survivors']
for f in surv: run(tool, 'handoff', f"(open minor from {T}, {f['id']}) {one(f['where'])}: {one(f['problem'])}")
run(tool, 'ledger', f"Task {T}: complete ({d['head_tree'][:7]}; {rounds} fix round(s), outcome {'clean; ' + CLOSED if CLOSED else d['outcome']}; {tests})")
if subprocess.run([py, 'docs/mvp/tools/mvp_docs.py', 'set', T, 'done', '--note', f"tree {d['head_tree'][:7]}; {rounds} fix round(s); {tests}"], capture_output=True).returncode: print('no tracker row for', T)
print(T, d['outcome'], 'open:', [f['id'] for f in surv])
for h in d['history']: print(h['round'], h['lenses'], 'survivors', len(h['survivors']), 'refuted', len(h['refuted']))
print('NOT VERIFIED:', last['not_verified'])
