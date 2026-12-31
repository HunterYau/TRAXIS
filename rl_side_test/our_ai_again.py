"""Added after the result was known, not used for the verdict: how much does rounding on the graphics card move the average? Plays our adaptive AI once more on the 260 scans. Its first lines compare with a wrong selection of saved rows; the right comparison with saved_scans() is stored in results/our_AI_played_again.json."""
import numpy as np, torch, json
from rl_side_test import safe
import rl_side_test.compare as C
from rl_side_test.compare import *
from rl_side_test.world import World
from reconstruction_ai.large.store import Pool, Store
from reconstruction_ai.large.core import OPT
old=np.load(safe.COPIES/'pictures/p05_adaptive.npz')
R=[r for f in ('adaptive_and_lists_scans',) for z in [C.read_json(safe.COPIES/f'results/{f}.json')] for r in (z['rows'] if isinstance(z,dict) else z) if r['method']==C.OURS and r['condition']=='all small' and r.get('senders','all')=='all']
saved={(r['plate'],r['repeat']):np.mean(r['score']) for r in R}; print(len(saved))
with C.guard('rounding check, our AI again') as g:
    w=World(g); V=w.u.pool('adaptive_checking'); out=[]
    for d in range(C.DRAWS):
        b=C.ad.Bench(w.u.link,V,range(52),case='real life',draw=d,differences=w.small); rows=[r for j in (0,26) for r in C.ad.run(b,range(j,j+26),w.ours,C.STEPS,'all',d,g,'again')]; out+=[dict(plate=r['plate'],repeat=d,score=[float(v) for v in r['score']],recordings=[int(o) for o in r['recordings']]) for r in rows]
    new={(r['plate'],r['repeat']):np.mean(r['score']) for r in out}; D=np.array([new[k]-saved[k] for k in saved]); print('saved',np.mean(list(saved.values())),'again',np.mean(list(new.values())),'difference',D.mean(),'scans that changed',(abs(D)>1e-4).sum(),'typical change of one scan',D.std())
    ids=sorted({k[0] for k in saved})
    for v,names in C.RL.items():
        q=np.array([np.mean([np.mean(r['score']) for n in names for e in range(C.DRAWS) for r in C.read_json(safe.RESULTS/f'scans/{n}-{e}.json') if r['plate']==p])-np.mean([new[p,e] for e in range(C.DRAWS)]) for p in ids]); k=np.random.default_rng(1).integers(0,52,(4000,52)); m=q[k].mean(1); print(v,'lead against the repeated scans',q.mean().round(4),np.percentile(m,(2.5,97.5)).round(4))
    (safe.RESULTS/'our_AI_played_again.json').write_text(json.dumps(dict(why='added after the result was known: how much does rounding on the graphics card move the average? Not used for the verdict',saved=float(np.mean(list(saved.values()))),again=float(np.mean(list(new.values()))),rows=out)))
    S=Store(str(C.places(C.load_settings(safe.COPIES/'settings.json'))['dataset']).rstrip('/')+'-real'); Q=Pool(S,range(len(S)),len(S)); at=[i for i,k in enumerate(Q.ids) if k.endswith('P05')]
    b=C.ad.Bench(w.u.link,Q,at,case='real life',draw=4,differences=w.small); s=C.ad.Scans(b,[0])
    for k in range(30):
        v=w.ours.scores(s.view())[1][0].float(); free=torch.ones(280,dtype=torch.bool,device=v.device); free[s.history[0]]=False; t=v.masked_fill(~free,-1e9).topk(2)
        if float(t[0][0]-t[0][1])<2e-5 or k in (3,18,28): print('recording',k+1,[(OPT.name(int(i)),round(float(x),7)) for x,i in zip(*t)])
        s.acquire([old['path'][4][k]])
