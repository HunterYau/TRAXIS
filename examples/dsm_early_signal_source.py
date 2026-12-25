"""S1, P7 -> all: source of the early blip. Variants: incident fit / receive fit cleaned before the S0 arrival at the recess; wall parts and order ranges."""
import sys,numpy as np
from examples import dsm_dataset_plate as dp, dsm_label_test as lt, dsm_rw_assemble as ra, dsm_stage6 as s6
B=dp.Bench(); n=np.linalg.norm; D=lt.TRUE['S1']; q=D[0]; T,nT=dp.table(40,2.); S={'D1':dict(pos=np.array([.1,.06]),a=.02,T=T,nT=nT)}; No=int(nT.max())+1; tx='P7'
F0={('D1',*k):v for k,v in B.fits((100.,60.),dp.pl.Clock(),No).items() if k[1] or k[0]==tx}; W0=dp.wm.WallM.load(dp.wall_path(B.store,(100.,60.),(100.,60.),B.limits)); R=B.runs['P1']; per=ra.period_of(dp.pf.GRID)
from scipy.fft import irfft,rfft
P0=ra.Pi(B.mat.f,per); tt=np.arange(P0.N)*per/P0.N
def causal(x,m):
    t0=max(np.hypot(*(np.array(s6.PZT8[m])-(100.,60.)))-20-3.5,0)/5.4e6-10e-6; w=((tt>=t0-10e-6)&(tt<=1.0e-3)).astype(float); r=(tt>=t0-10e-6)&(tt<t0); w[r]=np.sin(np.pi/2*(tt[r]-t0+10e-6)/10e-6)**2; P=ra.Pi(B.mat.f,per); P.w=w; y=P(x); return y.astype(np.complex64)
def frac_early(x,m):
    y=causal(x,m); o=[]
    for k in range(0,No,6): o.append('%d:%.0e'%(k,n((x-y)[:,:,k:k+6])/max(n(x[:,:,k:k+6]),1e-300)))
    return o
print('part of the incident coefficients of P7 before arrival, by order',frac_early(F0[('D1',tx,False)],tx)); print('receive P5',frac_early(F0[('D1','P5',True)],'P5'),flush=True)
class Part:
    def __init__(s,f): s.f=f
    def apply(s,c): return s.f(c)
def cut(lo,hi): 
    def f(c): d=c.copy(); d[:,:,:lo]=0; d[:,:,hi:]=0; return W0.apply(d)
    return f
def types(k): X=dp.wm.WallM({p:(M if (p[0]==1)==(k==1) else 0*M) for p,M in W0.B.items()},W0.Nin,W0.Nout); return X.apply
def run(lab,F=F0,w=W0.apply):
    r=dp.pl.plate(S,F,R['volt'],R['ids'],B.healthy.dt,lambda *a:Part(w),B.CW,B.mat,cols=(tx,),healthy=B.healthy,jmax=1)['signals']; t=(np.arange(97575)+1)*B.healthy.dt; o={}
    for rx,f in (('P5',1e5),('P5',3e5),('P3',1e5),('P1',1e5)): y=r[(0,rx,f)]; o[f'{rx} {f/1e3:g}']='%.1e'%(n(y[t<dp.arrival(D,tx,rx)-1e-5])/N[(rx,f)]) if N else 0
    if N is None: globals()['N']={(rx,f):n(r[(0,rx,f)][t<=4e-4]) for _,rx,f in r}; return run(lab,F,w)
    print(lab,o,flush=True)
N=None; run('as built'); G={k:causal(v,k[1]) for k,v in F0.items()}
0 and run('incident fit causal',{k:(G[k] if not k[2] else v) for k,v in F0.items()}); 0 and run('receive fits causal',{k:(G[k] if k[2] else v) for k,v in F0.items()})
run('wall: in-plane types only',w=types(0)); run('wall: A0 only',w=types(1))
for a,b in ((0,6),(6,12),(12,18),(18,36)): run(f'wall input orders {a}-{b-1}',w=cut(a,b))
