"""mkfinal.py <lane id>...: brief of a lane of the final round from its findings (lanes/hunt/real.json, lanes/audit/real.json)."""
import json,sys
P='/tmp/claude-0/s/817651089420/scratchpad/'; B='/home/user/Solace-AI/docs/mvp/exec-state/briefs/'
F={f['id']:f for f in json.load(open(P+'lanes/hunt/real.json'))}; F.update({g['id']:g for g in json.load(open(P+'lanes/audit/real.json'))})
L=json.load(open(P+'d/lanes-final.json'))
HEAD='''This task comes from the final round over W1 to W5 (2026-12-27): a critical bug hunt over the whole system and a completeness audit of every task and hand-off. Each point below was confirmed by a skeptic who looked at the code (`docs/mvp/exec-state/reviews/final-round/`). The base is the landed W5 tree 05d9c47.

Rules for all points: reproduce each one first (a real RED), fix the cause and not the symptom, look for brothers of the same fault in your files, and keep the change small. The suggested fix is a proposal of the finder: a better one is welcome when you say why. The rulings below bind. When a point turns out to be wrong, say so with the proof and leave the code alone. Delete nothing that is only unused (WS-12.13 waits for the owner). Other lanes work on the neighbouring services at the same time: touch only what your points need, and list a change you need elsewhere as a hand-off with its exact text. Crisis content is cited by rule, item or text id only, never by its words. A new or changed crisis value or text is provisional: it goes into `docs/CLINICAL-VALIDATION.md` with a question for the clinician.
'''
for k in sys.argv[1:]:
    l=L[k]; o=[f"# {k}: {l['title']}",'',HEAD,'## Rulings (binding)','']+[f"{i}. {r}" for i,r in enumerate(l['rulings'],1)]+['','## Points','']
    for i in l['ids']:
        f=F[i]; o+=[f"### {i} ({f['severity']})",'',f"**Where:** {f['where'].replace(P+'wt/w4live/','')}",'',f"**Problem:** {f.get('problem') or f.get('missing')}",'',f"**What happens:** {f.get('failure_scenario') or f.get('consequence')}",'',f"**Proof:** {f['evidence']}".replace(P+'wt/w4live/','').replace(P+'wt/w4rnd/',''),'',f"**Suggested fix:** {f['fix']}",'',f"**The skeptic:** {f.get('skeptic') or f.get('why')}",'']
    o+=['## Suites','']+[f"- `{s}`" for s in l['suites']]
    open(B+k+'-brief.md','w').write('\n'.join(o)+'\n'); print(k,len(l['ids']),len('\n'.join(o)))
