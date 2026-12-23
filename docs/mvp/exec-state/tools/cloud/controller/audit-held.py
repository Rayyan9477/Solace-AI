import re,subprocess,glob,os
W='/tmp/claude-0/s/817651089420/scratchpad/wt'
def g(*a,cwd='/home/user/Solace-AI'):
    r=subprocess.run(['git',*a],cwd=cwd,capture_output=True,text=True); return r.stdout.strip()
commits={}
for d in sorted(os.listdir(W)):
    if not os.path.exists(f'{W}/{d}/.git'): continue
    for l in g('log','--format=%H|%s','-25',cwd=f'{W}/{d}').split('\n'):
        h,s=l.split('|',1) if '|' in l else ('','')
        m=re.match(r'local stack(?: base)?: (WS-[\w.\-]+) ',s)
        if m: commits.setdefault(m[1],[]).append((d,h))
trk=open('docs/mvp/TRACKER.md').read(); led=open('docs/mvp/exec-state/ledger/progress.md').read()
n=0
for p in sorted(glob.glob('docs/mvp/exec-state/pending/*.patch')):
    t=os.path.basename(p)[:-6]; n+=1
    m=re.findall('Task '+re.escape(t)+r': (?:complete|built, held) \(([0-9a-f]{7,40})',led)
    files={x for x in re.findall(r'^diff --git a/(\S+) b/',open(p).read(),re.M)}
    if not m or t not in commits: print('??',t,'tree' if not m else 'no commit',len(files)); continue
    T=m[-1]; d,h=commits[t][0]
    want=set(g('diff','--name-only',h+'~1',T).split('\n')); want={f for f in want if f and not f.startswith('docs/mvp/')}
    miss=sorted(want-files)
    if miss: print('MISSING',t,T,d,miss)
print(n,'patches checked')
