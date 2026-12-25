"""Diagnosis only (no verdict): 1. the 'locate' image on direct simulations; 2. do labels ever place an echo before its S0 travel time?"""
import json,numpy as np
from scipy.signal import hilbert
from examples import dsm_pilot as p, dsm_dataset_plate as dp, dsm_sim30_cmp as sc, dsm_holdout4_cmp as hc
P=lambda m:np.array(dp.s6.PZT8[m],float); g=np.arange(60.,440.1,2.5); X=np.stack(np.meshgrid(g,g,indexing='ij'),-1); H=dp.Bench().healthy.dt
def image(Y,t,C):
    w=np.cos(np.pi/2*np.clip((t-dp.T_END)/(t[-1]-dp.T_END),0,1))**2; I=0
    for (a,r),y in Y.items():
        e=np.abs(hilbert(y*w,N=4*len(t)))[:len(t)]; e/=e[t<=dp.T_END].max(); I=I+np.interp((np.linalg.norm(X-P(a),axis=-1)+np.linalg.norm(X-P(r),axis=-1))/3.13e6+25e-6,t,e)/len(Y)
    q=X[np.unravel_index(I.argmax(),I.shape)]; return dict(pairs=len(Y),peak=q.tolist(),off_mm=[round(float(np.hypot(*(q-c))),1) for c in np.array(C,float)])
out={}
z=np.load(sc.SIG); Y={('P1',str(k).split('|')[0]):y[53::54].astype(float) for k,y in zip(z['keys'],z['y']) if float(str(k).split('|')[1])==2e5}; n=len(next(iter(Y.values()))); out['METHOD (not direct) Z']=image(Y,(np.arange(n)+1)*54*H,[(82.5,182.5)])
for v,C in (('S1',[(100,60)]),('S2',[(170,300)]),('S1S3',[(100,60),(145,85)])):
    try:
        d=hc.direct(v); d=d if isinstance(d,dict) else next(x for x in d if isinstance(x,dict)); Y={('P1',m):y[53::54] for (m,fc),y in d.items() if fc==2e5}; n=len(next(iter(Y.values()))); out['direct '+v]=image(Y,(np.arange(n)+1)*54*H,C)
    except Exception as x: out['direct '+v]=repr(x)[:200]
for k,v in out.items(): print(k,v,flush=True)
