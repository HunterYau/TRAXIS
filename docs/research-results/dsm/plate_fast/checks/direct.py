# every bin computed directly (no interpolation, no pruning); snap=1 cuts the run ends back to the reference's angle grid
import numpy as np, sys
from examples import dsm_plate_fast as pf
from traxis import dsm_walls_fast as wf, dsm_pencil as pen, dsm_walls3 as dw3
case,snap,part,of=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); c=pf.case_inputs(case); mat=pf.Material(); w,Nt=pf.mask(c['K'],c['a'],c['nT']); sel=np.arange(part,807,of)
W=pf.Wall(mat,c['pos'],c['pos'],Nt,Nt,sel=sel,conv=False); F=mat.f; W.ch=wf.Converting(W.co,.5,.5,[mat.k[q] for q in (0,403,806)],pf.TAU_MAX); W.ch.prune([mat.k[q] for q in (134,403,672)],[mat.table(q) for q in (134,403,672)],[(Nt[q],Nt[q]) for q in (134,403,672)],1e-3); W.No=Nt.max(0); W.Ni=Nt.max(0); W.conv={}
base=wf.intervals; paths=W.co.paths; wp=dw3.WallPaths3(c['pos'],c['pos'],.5,.5,2.2,20,split_switches=True,corner_parts=('ray',)); G={}
def snapped(g,k,*a,**kw):
    iv=base(g,k,*a,**kw); lv=wf.live_ends(g,iv); A,B=iv['a'].copy(),iv['b'].copy()
    for r in np.flatnonzero(iv['ok']):
        key=(int(g['path'][r]),g['sx'][r],g['sy'][r])
        if key not in G:
            al=pen.grid(wp,paths[key[0]][1],paths[key[0]][2],k,nmin=5000); al=np.asarray(al).real; m=(np.cos(al)*key[1]>=-1e-12)&(np.sin(al)*key[2]>=-1e-12); G[key]=np.sort(np.arctan2(np.abs(np.sin(al[m])),np.abs(np.cos(al[m]))))
        x=G[key]; ia,ib=np.searchsorted(x,A[r]-1e-12),np.searchsorted(x,B[r]+1e-12)-1
        if ib-ia<8: iv['ok'][r]=False; continue
        A[r]=A[r] if lv['swa'][r] else x[ia]; B[r]=B[r] if lv['swb'][r] else x[ib]
    iv['a'],iv['b']=A,B; return iv
for q in sel:
    G.clear(); wf.intervals=snapped if snap else base; k=mat.k[q]; M={}
    for key,C in W.ch.coarse(k,mat.table(q),Nt[q],Nt[q]).items(): M[key[:2]]=M.get(key[:2],0)+C.sum(0)[None]
    wf.intervals=base; W.conv[int(q)]={key:pf._pad(m,W.No[key[1]],W.Ni[key[0]])[0] for key,m in M.items()}
a=(W.apply(c['b0']*w[:,None,:,None,:])*w[:,None,:,None,:])[sel]; np.savez(f'outputs/dsm/plate_fast/direct_{case}_{snap+1 if snap else 0}_{part}of{of}.npz',sel=sel,a=a)
