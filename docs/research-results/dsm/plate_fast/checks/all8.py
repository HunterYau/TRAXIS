import numpy as np
from examples import dsm_plate_run as pr, dsm_plate_fast as pf, dsm_stage6 as s6, dsm_assemble as da, dsm_later_bounces as lb, dsm_rw_e as re, dsm_rw_walls as rw, dsm_fast_signals as fs, dsm_rw_assemble as ra, dsm_causal_band5 as c5
from examples.dsm_holdout4_cmp import n_table, table_full
ALL=pr.ALL; mat=pf.Material(); F=mat.f; z=np.load('outputs/dsm/plate_fast/plateB_fits.npz'); fit={(m,c):z[f'{m}_{int(c)}'].astype(complex) for m in ALL for c in (False,True)}; T=table_full('S1'); nT=np.array([n_table(x) for x in T]); runs={s:s6.run(f'healthy_{s}_map') for s in ('P1','P2')}; dt=runs['P1']['dt']; CW=pr.cw_table(F,dt); n=np.linalg.norm
b=np.stack([da.scatter(T,fit[(m,False)]).sum(1) for m in ALL],1); w,Nt=pf.mask(mat.k,.02,nT); ws=re.WallSet(F); Ms=[ws.M[rw.fkey(f)] for f in F]
ref=np.stack([w[:,:,None,:]*lb.apply_M(Ms,w[:,:,None,:]*b[:,i]) for i in range(8)],1); fast,W=pr.wall_part(mat,np.array([.3,.15]),.02,nT,b,160,1e-3,T); print(W.count,{k:round(v,1) for k,v in W.t.items()})
R=c5.R_window(F); S={}
for lab,a in (('ref',ref),('fast',fast)):
    b1=np.einsum('bnij,bcnfj->bcnfi',T,a)
    for c,m in enumerate(ALL):
        s,j=s6.source_of(m); inv={x:next(y for y in ALL if np.allclose(s6.g_apply(j,s6.PZT8[y]),s6.PZT8[x])) for x in ALL}; vh={x:runs[s]['volt'][:,runs[s]['ids'].index(inv[x])] for x in ALL if x!=m}
        X={x:R*da.pair(CW,b1[:,c],fit[(x,True)].sum(1)) for x in ALL}; Y0={x:R*da.pairs_split(CW,da.scatter(T,fit[(m,False)]),fit[(x,True)]) for x in ALL}
        for q,D in ((lab,X),('main',Y0)):
            if q=='main' and lab=='fast': continue
            for k,v in fs.series(F,{x:D[x] for x in ALL if x!=m},D[m],vh,dt,ra.period_of(pf.GRID)).items(): S[(q,m)+tuple(k)]=v
t=(np.arange(len(next(iter(S.values()))))+1)*dt; Q=t<=400e-6; E={}
for (q,m,x,fc),v in S.items():
    if q=='fast': tot=S[('main',m,x,fc)]+S[('ref',m,x,fc)]; E[(m,x,fc)]=n((v-S[('ref',m,x,fc)])[Q])/n(tot[Q])
print('fast v reference, all 8 transmitters: rows',len(E),'worst',round(max(E.values()),5),max(E,key=E.get),'median',round(float(np.median(list(E.values()))),5),'over 5e-3:',sum(v>5e-3 for v in E.values()),'by burst',{fc/1e3:sum(v>5e-3 for k,v in E.items() if k[2]==fc) for fc in sorted({k[2] for k in E})})
print('per transmitter worst',{m:round(max(v for k,v in E.items() if k[0]==m),5) for m in ALL})
for q in ('main','ref','fast'):
    e=[n((S[(q,a,c,fc)]-S[(q,c,a,fc)])[Q])/n((S[('main',a,c,fc)]+S[('ref',a,c,fc)])[Q]) for (q_,a,c,fc) in S if q_=='ref' and a<c]; print('reciprocity 0-400 us, part',q,'over total: worst',round(max(e),5),'median',round(float(np.median(e)),5))
