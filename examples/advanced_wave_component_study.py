"""Exact Q2 thickness integration, SAFE and support tests; no full plates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.linalg import eigh,solve,block_diag
from scipy.signal import hilbert
from traxis.pzt_component_research import body
from traxis.spectral_partial import TensorReference
from traxis.spectral_extruded_quadrature import ExtrudedTensorReference
from traxis.directional_spectral_research import response
from traxis.wave_activation_research import AlgebraicSupport,activation_envelope
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material
from traxis.local_time import split_lf2_step
from examples.gll_mass_temporal_remedies import analytic_trace


def exact_component(root,out):
    tick=time.perf_counter();c=body(root);reference=TensorReference(c.mesh,c.material)
    new=ExtrudedTensorReference(reference);n=c.n;Ke=np.empty_like(c.Kshort);B=np.empty((3*n,n));D=np.empty((n,n));Ms=np.empty((n,n))
    for j in range(3*n):
        x=np.zeros(3*n);x[j]=1.;Ke[:,j]=new.mechanical(x)[0]
    for j in range(n):
        x=np.zeros(n);x[j]=1.;B[:,j],D[:,j]=new.electrical(x);Ms[:,j]=new.mass(x)
    interior=c.inside;b=c.boundary;i=c.interior
    di=D[np.ix_(interior,interior)];psi=np.zeros(n);psi[c.psi==1]=1.
    psi[interior]=-solve(di,D[interior]@psi,assume_a='pos')
    C=float(psi@D@psi);g=B@psi
    K=Ke+B[:,interior]@solve(di,B[:,interior].T,assume_a='pos')+np.outer(g,g)/C;M=block_diag(Ms,Ms,Ms)
    K=(K+K.T)/2;M=(M+M.T)/2
    rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
    errors=dict(elastic=rel(Ke,c.assembly.stiffness.toarray()),coupling=rel(B,c.assembly.coupling.toarray()),
        dielectric=rel(D,c.assembly.dielectric.toarray()),mass=rel(M,c.M),open_stiffness=rel(K,c.Kopen),
        port=rel(g,c.g),capacitance=abs(C/c.C-1),symmetry=rel(K,K.T))
    oldlam,oldV=eigh(c.Kopen[np.ix_(i,i)],c.M[np.ix_(i,i)])
    lam,V=eigh(K[np.ix_(i,i)],M[np.ix_(i,i)])
    errors['fixed_interface_resonances']=rel(np.sqrt(lam),np.sqrt(oldlam))
    errors['largest_body_eigenvalue']=abs(eigh(K,M,eigvals_only=True)[-1]/eigh(c.Kopen,c.M,eigvals_only=True)[-1]-1)
    rows=[];waveforms={}
    for f in range(50000,300001,50000):
        for mode in ('S0','A0'):
            profile=fundamental_profile(f,.001,mode,Material());motion=profile.fields(np.array([.0005]))[0][:,0]
            ub=(1e-9*motion[:,None]*np.exp(1j*profile.wavenumber_rad_m*c.mesh.points_m[c.lower,0])).ravel()
            v=[];cancel=[]
            for stiffness,mass,port,cap in [(c.Kopen,c.M,c.g,c.C),(K,M,g,C)]:
                dynamic=stiffness-(2*np.pi*f)**2*mass;u=np.empty(3*n,complex);u[b]=ub
                u[i]=solve(dynamic[np.ix_(i,i)],-dynamic[np.ix_(i,b)]@ub,assume_a='sym')
                v.append(port@u/cap);contrib=port*u;cancel.append(1-abs(contrib.sum())/abs(contrib).sum())
            t=np.linspace(0,8/f,4097)
            old,_=analytic_trace(oldlam,oldV,c.Kopen[np.ix_(i,b)],c.M[np.ix_(i,b)],ub[:,None],c.g[i],c.g[b],c.C,f,t)
            current,_=analytic_trace(lam,V,K[np.ix_(i,b)],M[np.ix_(i,b)],ub[:,None],g[i],g[b],C,f,t)
            a,z=current[:,0],old[:,0]
            rows.append(dict(frequency_hz=f,mode=mode,voltage_error_percent=float(100*abs(v[1]-v[0])/abs(v[0])),
                phase_difference_deg=float(np.angle(v[1]/v[0],deg=True)),raw_l2_error_percent=100*rel(a,z),
                envelope_l2_error_percent=100*rel(abs(hilbert(a)),abs(hilbert(z))),pearson=float(np.corrcoef(a,z)[0,1]),
                cancellation_fraction_difference=float(abs(cancel[1]-cancel[0])),capacitance_f=C))
            waveforms[f'{mode}_{f}_t']=t;waveforms[f'{mode}_{f}_reference']=z;waveforms[f'{mode}_{f}_optimized']=a
    result=dict(dofs=3*n,equivalence=errors,rows=rows,report=new.report,component_seconds=time.perf_counter()-tick,
        scope='One-ring/eight-sided isolated Q2 PZT; exact continuous component pulse solution',full_plate_simulations=0)
    (out/'exact-component.json').write_text(json.dumps(result,indent=2));np.savez_compressed(out/'exact-waveforms.npz',**waveforms)
    if max(errors.values())>1e-10 or max(r['raw_l2_error_percent'] for r in rows)>1e-5:raise ArithmeticError(result)
    print('exact matrices',errors,'worst waveform %',max(r['raw_l2_error_percent'] for r in rows),flush=True)


def lazy_study(out):
    # 129-node spring chain, free ends, a defect stiffness and one dense
    # consistent mass patch. Boundary reflections remain in the reference.
    n=129;inc=sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)).toarray()
    springs=np.ones(n-1);springs[80]=.35;K=inc.T@(springs[:,None]*inc);M=np.eye(n)
    patch=np.arange(60,66);M[np.ix_(patch,patch)]+=np.full((6,6),.05)
    A=solve(M,K,assume_a='pos');planner=AlgebraicSupport(K!=0,[patch])
    fine=np.ones(n,bool);load=np.zeros(n);load[20]=1.;old=np.zeros(n);u=old.copy();pold=old.copy();pu=u.copy()
    s=np.zeros(n,bool);sp=s.copy();rows=[];traces=[];worst=0.;full_step=None
    for step in range(400):
        sn=planner.split_step(sp,s,load!=0,fine,2);active=np.flatnonzero(sn)
        ref=split_lf2_step(old,u,.4,2,lambda x:A@x,lambda x:A@x,fine,load,lambda t:np.sin(t)*np.exp(-.03*t*t),step*.4)
        def active_action(x):
            y=np.zeros(n);y[active]=A[active]@x;return y
        value=split_lf2_step(pold,pu,.4,2,active_action,active_action,fine,load,lambda t:np.sin(t)*np.exp(-.03*t*t),step*.4)
        worst=max(worst,float(np.linalg.norm(ref-value)/max(np.linalg.norm(ref),1e-300)))
        rows.append(dict(step=step+1,active_dofs=len(active),fraction=len(active)/n))
        traces.append([float(ref[110]),float(value[110])])
        if len(active)==n and full_step is None:full_step=step+1
        old,u=u,ref;pold,pu=pu,value;sp,s=s,sn
    result=dict(rows=rows,maximum_state_relative_error=worst,receiver_trace_relative_error=float(np.linalg.norm(np.diff(np.asarray(traces),axis=1))/np.linalg.norm(np.asarray(traces)[:,0])),
        steps_until_all_active=full_step,operator_row_fraction_saved=float(1-np.mean([r['fraction'] for r in rows])),
        qualification='Tiny heterogeneous spring chain, not a 3D plate performance test',full_plate_simulations=0)
    # Counting-only projections, not instantiated production grids.
    result['long_record_envelopes']=[dict(assumed_coarse_steps_until_all_active=d,
        **activation_envelope(d,35000)) for d in (100,200,400)]
    (out/'activation.json').write_text(json.dumps(result,indent=2))
    if worst>1e-11:raise ArithmeticError('Activation lost a dependency')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    exact_component(Path(__file__).resolve().parents[1],args.output)
    rows=[response(order,f,mode) for order in (2,3,4,5,8) for f in range(50000,300001,50000) for mode in ('S0','A0')]
    (args.output/'directional-safe.json').write_text(json.dumps(dict(rows=rows,full_plate_simulations=0),indent=2))
    lazy_study(args.output)
    print('SAFE and exact support checks finished',flush=True)


if __name__=='__main__':main()
