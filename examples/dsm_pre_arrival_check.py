"""Where does signal before the first possible arrival come from? first order only (no walls) against the full signals; and the direct simulation of S1."""
import numpy as np, json
from examples import dsm_dataset_plate as dp, dsm_label_test as lt, dsm_pilot as pi
B=dp.Bench(); n=np.linalg.norm
class Zero:
    def apply(s,c): return np.zeros_like(c)
def first(D):
    P={f'D{i+1}':q for i,q in enumerate(D)}; S={}; fit={}; ck=dp.pl.Clock()
    for s,q in P.items(): T,nT=dp.table(q['diameter'],q['depth']); S[s]=dict(pos=np.array([q['x'],q['y']])/1e3,a=q['diameter']/2e3,T=T,nT=nT)
    No=int(max(v['nT'].max() for v in S.values()))+1
    for s,q in P.items(): fit.update({(s,*k):v for k,v in B.fits((q['x'],q['y']),ck,No).items()})
    R=B.runs['P1']; r=dp.pl.plate(S,fit,R['volt'],R['ids'],B.healthy.dt,lambda *a:Zero(),B.CW,B.mat,healthy=B.healthy); return {(dp.ALL[c],x,f):y[dp.KEEP-1::dp.KEEP].astype(float) for (c,x,f),y in r['signals'].items()}
def fr(Y,D,t,Wn=None): return {k:n(y[t<dp.arrival(D,k[0],k[1])-10e-6])/(Wn[k] if Wn else n(y[t<=dp.T_END])) for k,y in Y.items()}
for name,D in (('S1',lt.TRUE['S1']),('A3',pi.PLATES['A3']),('B',lt.TRUE['B'])):
    if name=='A3': f=np.load(dp.OUT/'pilot/A3.npz'); Y={(a,r,fc):f['y'][i,j].astype(float) for i,(a,r) in enumerate(zip(f['transmitter'].tolist(),f['receiver'].tolist())) for j,fc in enumerate(f['burst_hz'].tolist())}; t=f['t']
    else: Y,_=lt.load(name); t=(np.arange(len(next(iter(Y.values()))))+1)*dp.KEEP*B.healthy.dt
    W={k:n(y[t<=dp.T_END]) for k,y in Y.items()}; F=first(D); a=fr(Y,D,t); b=fr(F,D,t,W); med=np.median(list(W.values())); top=sorted(a,key=a.get)[-6:][::-1]
    print(name,'worst',[(k[0]+k[1],int(k[2]/1e3),'full %.2e first order alone %.2e size/median %.2f arrival %.0f us'%(a[k],b[k],W[k]/med,dp.arrival(D,k[0],k[1])*1e6)) for k in top[:4]],'correlation full/first %.4f'%np.corrcoef(list(a.values()),[b[k] for k in a])[0,1],'max |full-first| %.1e'%max(abs(a[k]-b[k]) for k in a),flush=True)
    if name=='S1':
        G,dt=lt.direct('S1','P1'); td=(np.arange(len(next(iter(G.values()))))+1)*dt; print('direct S1 against generator, P1 pairs, 100 kHz:',{m:('%.1e'%(n(G[(m,1e5)][td<dp.arrival(D,'P1',m)-10e-6])/n(G[(m,1e5)][td<=dp.T_END])),'%.1e'%a[('P1',m,1e5)]) for m in ('P3','P5','P7')})
        k=top[0]; y=Y[k]; T=dp.arrival(D,k[0],k[1]); print(k,'cumulative fraction before arrival minus x us:',{x:'%.1e'%(n(y[t<T-x*1e-6])/W[k]) for x in (0,10,20,30,40,60,80,100)})
