"""S1, P7 only: which bounce holds the early signal, and when is it?"""
import numpy as np
from examples import dsm_dataset_plate as dp, dsm_label_test as lt, dsm_full_method as fm
B=dp.Bench(); n=np.linalg.norm; D=lt.TRUE['S1']; q=D[0]; T,nT=dp.table(40,2.); S={'D1':dict(pos=np.array([.1,.06]),a=.02,T=T,nT=nT)}; No=int(nT.max())+1
fit={('D1',*k):v for k,v in B.fits((q['x'],q['y']),dp.pl.Clock(),No).items() if k[1] or k[0]=='P7'}; W=dp.wm.WallM.load(dp.wall_path(B.store,(100.,60.),(100.,60.),B.limits)); R=B.runs['P1']
def run(J,win=None):
    old=dict(fm.WIN); fm.WIN.update(win or {})
    try: r=dp.pl.plate(S,fit,R['volt'],R['ids'],B.healthy.dt,lambda *a:W,B.CW,B.mat,cols=('P7',),healthy=B.healthy,jmax=J)
    finally: fm.WIN.clear(); fm.WIN.update(old)
    return {(r_,f):y.astype(float) for (_,r_,f),y in r['signals'].items()}
Y={J:run(J) for J in (1,2,3,4)}; t=(np.arange(len(Y[1][('P5',1e5)]))+1)*B.healthy.dt
for rx,f in (('P5',1e5),('P3',1e5),('P5',3e5)):
    A=dp.arrival(D,'P7',rx); tot=Y[4][(rx,f)]; w=n(tot[t<=4e-4]); print(rx,f,'arrival %.0f us'%(A*1e6)); p=None
    for J in Y:
        y=Y[J][(rx,f)]-(Y[J-1][(rx,f)] if J>1 else 0); lab=f'bounce {J}' if J>1 else 'first order + bounce 1'
        print('  ',lab,'before arrival %.1e'%(n(y[t<A-1e-5])/w),'by 20 us slices',{int(a):'%.0e'%(n(y[(t>=a*1e-6)&(t<(a+20)*1e-6)])/w) for a in range(0,int(A*1e6)-10,20)},'| 400-450 us: %.2f'%(n(y[t>4e-4])/w))
for lab,win in (('window start -20',dict(neg=20e-6)),('start -80',dict(neg=80e-6)),('end 520',dict(t0=520e-6)),('end 360',dict(t0=360e-6))):
    y=run(4,win); print(lab,{f'{rx} {f/1e3:g}':'before arrival %.1e, change of signal %.1e'%(n(y[(rx,f)][t<dp.arrival(D,'P7',rx)-1e-5])/n(Y[4][(rx,f)][t<=4e-4]),n((y[(rx,f)]-Y[4][(rx,f)])[t<=4e-4])/n(Y[4][(rx,f)][t<=4e-4])) for rx,f in (('P5',1e5),('P3',1e5),('P5',3e5))},flush=True)
