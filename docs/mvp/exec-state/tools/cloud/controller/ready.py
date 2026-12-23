import re,glob
st={}
for l in open('docs/mvp/TRACKER.md'):
    m=re.search(r'WS-\d+\.\d+',l)
    if not m or not l.startswith('|'): continue
    s=re.search(r'\b(todo|done|review|in-progress|blocked|deferred)\b',l[m.end():])
    c=[x.strip(' `*') for x in l.split('|')]
    s=next((x for x in c if x in('todo','done','review','in-progress','blocked','deferred')),None)
    if s: st.setdefault(m[0],s)
from collections import Counter; print(Counter(st.values()),len(st))
dep={};w={};held=st
for f in glob.glob('docs/superpowers/plans/2026-10-18-mvp-remediation/*.md'):
    for sec in re.split(r'(?=^### Task )',open(f).read(),flags=re.M):
        m=re.match(r'### Task (WS-\d+\.\d+): (.*)',sec)
        if not m: continue
        d=re.search(r'\*\*Depends on:\*\*(.*)',sec); x=re.search(r'\*\*Wave:\*\*\s*(\d)',sec)
        dep[m[1]]=re.findall(r'WS-\d+\.\d+',d[1]) if d else []; w[m[1]]=(int(x[1]) if x else 9,m[2][:85])
c=Counter((w[t][0],st.get(t)) for t in dep); print({k:c[k] for k in sorted(c,key=str)})
for t in sorted(dep,key=lambda t:(w[t][0],t)):
    if st.get(t)!='todo' or w[t][0]>3: continue
    miss=[d for d in dep[t] if st.get(d) not in('done','review')]
    if len(miss)<=1: print('W%d'%w[t][0],t,'READY' if not miss else 'waits '+','.join(f'{d}({st.get(d)})' for d in miss),'-',w[t][1])
