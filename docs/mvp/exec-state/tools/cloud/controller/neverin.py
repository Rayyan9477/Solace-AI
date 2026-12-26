"""neverin.py <new tree-ish> <worktree of the target> [base]: lines of the landed tree that the target never held in any commit."""
import subprocess, sys
new, wt, base = sys.argv[1], sys.argv[2], sys.argv[3]
def git(*a): return subprocess.run(['git','-C',wt,*a],capture_output=True).stdout.decode('utf-8','replace')
files=[l.split('\t') for l in git('diff','--name-status','--no-renames','HEAD',new,'--','.',':!docs/mvp',':!CLAUDE.md').splitlines()]
total=0
for st,f in files:
    if st=='D': continue            # only in the target
    want=git('show',f'{new}:{f}').splitlines()
    have=set(git('show',f'HEAD:{f}').splitlines()) if st=='M' else set()
    miss=[(i+1,l) for i,l in enumerate(want) if l.strip() and l not in have]
    if not miss: continue
    ever=set(git('show',f'{base}:{f}').splitlines())
    for l in git('log','-p','-m','--first-parent','--no-renames','--format=',f'{base}..HEAD','--',f).splitlines():
        if l[:1] in '+-' and l[:3] not in ('+++','---'): ever.add(l[1:])
    lost=[x for x in miss if x[1] not in ever]
    if lost:
        total+=len(lost); print(f"## {st} {f}: {len(lost)} never there (of {len(miss)} that differ)")
        for i,l in lost[:int(sys.argv[4]) if len(sys.argv)>4 else 6]: print(f"   {i}: {l.strip()[:150]}")
print('TOTAL',total)
