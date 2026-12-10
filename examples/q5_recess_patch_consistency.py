"""Step 1: constant-strain patch test on the production recess meshes, warped vs flat floor interface. python -m examples.q5_recess_patch_consistency"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, cupy as cp, json
import examples.q5_recess_patch as Q
from traxis.recess_slab import build_mesh, HostOperator
def resid(m):
    op=HostOperator(m, Q.material(), power_iterations=2); P=m.points; ns=len(P)
    A=np.array([[1.,.3,-.2],[.5,-1.,.7],[.1,.4,.9]])*1e-6; u=(P@A.T).T.ravel(); y=cp.empty(3*ns); op.apply(cp.asarray(u),y); y=cp.asnumpy(y).reshape(3,ns)
    lo=np.array([0,m.y0,0]); hi=np.array([m.Lx,m.Ly,m.thickness]); inner=np.all((P>lo+1e-9)&(P<hi-1e-9),axis=1)
    f=np.linalg.norm(y,axis=0); k=np.argmax(np.where(inner,f,0)); r=np.linalg.norm(P[k,:2]-Q.C)
    # typical boundary nodal force: median over top-surface nodes
    top=abs(P[:,2]-m.thickness)<1e-12
    return float(f[inner].max()/np.median(f[top])), float(r), float(P[k,2])
out={}
for name in ('Q5-2.5','Q5-2.0','Q4-2.0'):
    p,h,PP,ni,no=Q.MESHES[name]
    for label,depth in (('warped (production)',Q.DEPTH),('no warp: interface flat at T/2',Q.T/2)):
        m=build_mesh(Q.LX,Q.LY,h,Q.T,p,recess=dict(c=tuple(Q.C),R=Q.R,depth=depth,P=PP,n_in=ni,n_out=no))
        out[f'{name} | {label}']=resid(m); print(name,label,'max interior residual / median top-surface nodal force = %.2e at r=%.1f mm z=%.2f mm'%(out[f'{name} | {label}'][0],out[f'{name} | {label}'][1]*1e3,out[f'{name} | {label}'][2]*1e3),flush=True)
json.dump(out,open('docs/research-results/q5-recess-patch/patch_test.json','w'),indent=1)
