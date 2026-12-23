import json,sys
raw=open(f'/tmp/claude-0/-home-user-Solace-AI/e17a704b-7b3a-5b71-9eb5-4f7ef7fb2ebd/tasks/{sys.argv[1]}.output').read()
d=json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0]; d=d.get('result',d)
if isinstance(d,str): d=json.loads(d)
print(d['task'],d['outcome'],d.get('head_tree'),'files:',' '.join(sorted({f.split('Solace-AI/')[-1].split('/wt/')[-1] for p in [d['impl'],*d.get('fixes',[])] for f in p['files']})))
for h in d.get('history',[]):
    print('--round',h['round'],h['lenses'])
    for f in h['survivors']: print('  SURV',f['id'],f['severity'],f['where'][:120],'|',f['problem'][:600])
    for f in h['refuted']: print('  refuted',f['id'],f['problem'][:250])
for k in('concerns','handoffs','rulings'):
    for i,p in enumerate([d['impl'],*d.get('fixes',[])]):
        for x in p[k]: print(k,i,x)
