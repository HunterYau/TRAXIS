import numpy as np, os
from examples import dsm_plate_run as pr, dsm_plate_fast as pf, dsm_fits_fast as ff, dsm_stage6 as s6, dsm_assemble as da, dsm_rw_assemble as ra, dsm_later_bounces as lb
from examples.dsm_holdout4_cmp import n_table, table_full
C='outputs/dsm/plate_fast/plateB_fits.npz'; ALL=pr.ALL; mat=pf.Material(); F=mat.f; runs={s:s6.run(f'healthy_{s}_map') for s in ('P1','P2')}
if os.path.exists(C): z=np.load(C); fit={(m,c):z[f'{m}_{int(c)}'] for m in ALL for c in (False,True)}
else: fit=pr.fits(ff.Plain(),runs,(300,150),{m:(False,True) for m in ALL},[]); np.savez(C,**{f'{m}_{int(c)}':x.astype(np.complex64) for (m,c),x in fit.items()})
T=table_full('S1'); nT=np.array([n_table(x) for x in T]); CW=pr.cw_table(F,runs['P1']['dt']); sc=lambda x: np.einsum('bnij,bnfj->bnfi',T,x); n=np.linalg.norm; r=lambda a,b: n(a-b)/n(a)
# ratio V / Q (drive conversion) per transmitter: should be one spectrum per transducer
Y={}
for m in ALL:
    v,q=fit[(m,False)].sum(1),fit[(m,True)].sum(1); v,q=v[:,:6],q[:,:6]; d=np.einsum('bnfi,bnfi->b',np.conj(q),v)/np.einsum('bnfi,bnfi->b',np.conj(q),q).real; Y[m]=d; print(m,'V = Y(f) Q misfit',round(float(n(v-q*d[:,None,None,None])/n(v)),4),'|Y| vs P1',round(float(n(d-Y['P1'])/n(Y['P1'])),5))
one=lambda a,b,cs: da.pairs_split(CW,da.scatter(T,fit[(a,cs)]),fit[(b,True)])
for cs in (True,False): e=[r(one(a,b,cs),one(b,a,cs)) for a in ALL for b in ALL if a<b]; print('single scattering, source',('voltage','charge')[cs],'worst',round(max(e),5),'median',round(float(np.median(e)),5))
inc=np.stack([fit[(m,True)].sum(1) for m in ALL],1); b=np.einsum('bnij,bcnfj->bcnfi',T,inc); aw,W=pr.wall_part(mat,np.array([.3,.15]),.02,nT,b,80,1e-3,T); b1=np.einsum('bnij,bcnfj->bcnfi',T,aw); P={(a,c):da.pair(CW,b1[:,i],fit[(c,True)].sum(1)) for i,a in enumerate(ALL) for c in ALL}
e={(a,c):r(P[(a,c)],P[(c,a)]) for a in ALL for c in ALL if a<c}; print('wall bounce, charge both sides: worst',max(e.items(),key=lambda x:x[1]),'median',float(np.median(list(e.values()))))
# P2 old fits
i2=ra.inputs(pf.GRID,'P2'); w,_=pf.mask(mat.k,.02,nT); w=np.sqrt(w); s=lambda x: sc(x*w[:,:,None,:]); print('P2 V fit v old fit, through table',r(s(i2['inc'].sum(1)),s(fit[('P2',False)].sum(1))),{m:round(float(r(s(g.sum(1)),s(fit[(m,True)].sum(1)))),6) for m,g in i2['G'].items()})
