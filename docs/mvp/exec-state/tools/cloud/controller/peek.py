import json,sys,glob,os
d=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 14
f=max(glob.glob(d+'/agent-*.jsonl'),key=os.path.getmtime); L=[json.loads(l) for l in open(f)]
print(os.path.basename(f),L[0].get('timestamp','')[11:19],'->',L[-1].get('timestamp','')[11:19])
for r in L[-n:]:
    m=r.get('message') or {}
    for c in (m.get('content') if isinstance(m.get('content'),list) else []):
        t=r['timestamp'][11:19]
        if c.get('type')=='tool_use': print(t,c['name'],str(c['input'].get('command') or c['input'].get('file_path') or c['input'])[:260].replace('\n',' ; '))
        elif c.get('type')=='tool_result':
            x=c.get('content'); x=x if isinstance(x,str) else ' '.join(y.get('text','') for y in x if isinstance(y,dict)); print(t,'  OUT',x[-220:].replace('\n',' | '))
