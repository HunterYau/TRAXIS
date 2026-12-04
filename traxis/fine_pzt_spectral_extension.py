"""Checkpointed spectral windows tighten ONLY component verification bounds.

No production mode reduction, time integration, physical mesh or parameters
are changed. Inertia counts certify that windows leave no spectral gaps.
Vectors are disk-backed FP64 to bound working RAM; no modes are quantized.
"""
import gc,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigsh
from .defect_extruded_optimization import solve_real_factor
from .fine_pzt_qualification import streamed_ldlt


def extend_spectrum(verifier,target,checkpoint,*,block=256,capacity=2304,advances=(.35,.1,.02,.45,.25,.05)):
    v=verifier;tick=time.perf_counter();path=Path(checkpoint)
    if not len(v.lam)<target<=min(capacity-2,v.n-2) or block<32:
        raise ValueError('Bounded component extension beyond initial spectrum required')
    meta=path.with_suffix('.json');vector_path=path.with_suffix('.vectors.npy');value_path=path.with_suffix('.values.npy')
    if meta.exists():
        data=json.loads(meta.read_bytes())
        if data['fingerprint']!=v.fingerprint:raise ValueError('Spectral checkpoint matrices differ')
        if data.get('operator_family','open_circuit')!=getattr(v,'operator_family','open_circuit'):
            raise ValueError('Spectral checkpoint electrode loading differs')
        store=np.load(vector_path,mmap_mode='r+');v.lam=np.load(value_path);v.v=store[:,:len(v.lam)]
        v.floor=data['floor'];steps=data['steps']
        print('Resumed checked spectral windows',len(v.lam),'modes',flush=True)
    else:
        store=np.lib.format.open_memmap(vector_path,mode='w+',dtype=np.float64,shape=(v.n,capacity),fortran_order=True)
        store[:,:len(v.lam)]=v.v;store.flush();v.v=store[:,:len(v.lam)];steps=[]
    kop=LinearOperator((v.n,v.n),matvec=v.stiffness,matmat=v.stiffness,dtype=float)
    while len(v.lam)<target:
        old=len(v.lam);gap=float(np.median(np.diff(v.lam[-32:])))
        accepted=False
        # Additional overlapping shifts avoid poorly conditioned inverse
        # factors near eigenvalue clusters. Each attempt still needs the
        # same residual, orthogonality and independent inertia checks.
        for advance in advances:
            shift=float(v.lam[-1]+block*advance*gap);mark=time.perf_counter();factor=v.factor_at(shift)
            def solve(rhs):
                one=rhs.ndim==1
                if one:rhs=rhs[:,None]
                padded=np.vstack([rhs/v.scale[:,None],np.zeros((len(v.model.inside)+1,rhs.shape[1]))])
                result=solve_real_factor(factor,padded)[:v.n]/v.scale[:,None]
                return result[:,0] if one else result
            inverse=LinearOperator((v.n,v.n),matvec=solve,matmat=solve,dtype=float)
            values,x=eigsh(kop,M=v.m,k=block,sigma=shift,OPinv=inverse,which='LM',tol=2e-11,ncv=min(v.n,2*block+16))
            order=np.argsort(values);values=values[order];x=x[:,order]
            del inverse,factor;gc.collect()
            new=values>v.lam[-1]*(1+5e-8);values=values[new];x=x[:,new]
            gaps=np.diff(values)/values[:-1];cuts=np.flatnonzero(gaps>1e-6)
            if not len(cuts):continue
            last=int(cuts[-1]);floor=float((values[last]+values[last+1])/2)
            values=values[:last+1];x=x[:,:last+1]
            if old+len(values)>capacity:raise MemoryError('Spectral checkpoint capacity exceeded')
            inertia=v.factor_at(floor);err,d=streamed_ldlt(inertia)
            count=int(np.sum(d<0))-len(v.model.inside)-1
            del inertia;gc.collect()
            if err>2e-9:
                print('Window inertia factor insufficiently symmetric; reject and retry another shift',err,flush=True)
                del x,values;gc.collect();continue
            if count!=old+len(values):
                print('Window would omit spectrum; retry closer',count,old+len(values),flush=True);continue
            residual_num=residual_den=orth2=0.
            # Reorthogonalization must not silently modify eigenvalues: reject
            # failed eigenpairs rather than presenting mixed vectors as modes.
            for start in range(0,len(values),16):
                y=x[:,start:start+16];my=v.m@y;ky=v.stiffness(y)
                residual_num+=np.linalg.norm(ky-my*values[None,start:start+16])**2
                residual_den+=np.linalg.norm(ky)**2
                orth2+=np.linalg.norm(v.v.T@my)**2
                own=x.T@my;own[start:start+y.shape[1]]-=np.eye(y.shape[1]);orth2+=np.linalg.norm(own)**2
            residual=float(np.sqrt(residual_num/residual_den));orth=float(np.sqrt(orth2/len(values)))
            if max(residual,orth)>2e-7:raise ArithmeticError(('Extended eigenpairs failed',residual,orth))
            if max(residual,orth,err)>1e-9:
                print('Window usable under retained gate but too imprecise for tightened certificate; retry shift',residual,orth,err,flush=True)
                del x,values;gc.collect();continue
            store[:,old:old+len(values)]=x;store.flush();v.lam=np.r_[v.lam,values];v.v=store[:,:len(v.lam)];v.floor=floor
            steps.append(dict(shift_s2=shift,added=len(values),retained=len(v.lam),floor_hz=np.sqrt(floor)/(2*np.pi),
                inertia=count,ldlt_error=err,eigen_residual=residual,mass_orthogonality=orth,seconds=time.perf_counter()-mark))
            np.save(value_path,v.lam);meta.write_text(json.dumps(dict(fingerprint=v.fingerprint,
                operator_family=getattr(v,'operator_family','open_circuit'),floor=v.floor,steps=steps),indent=2)+'\n')
            print('Checked spectral window',len(v.lam),'modes; floor',np.sqrt(floor)/(2*np.pi),'Hz',flush=True)
            del x,values;gc.collect();accepted=True;break
        if not accepted:raise ArithmeticError('Could not certify a gap-free spectral extension')
    v.refresh_tail()
    v.report=dict(v.report,modes_retained=len(v.lam),modes_computed=len(v.lam),tail_floor_hz=np.sqrt(v.floor)/(2*np.pi),
        numerical_inertia=len(v.lam),spectral_windows=steps,extension_s=time.perf_counter()-tick,disk_backed_FP64_vectors=True)
    return v


def trusted_verification_prefix(verifier,tolerance=1e-9):
    """Bound imprecise verification modes, without discarding physical modes.

    Completed windows/vectors are preserved on disk. A smaller explicit
    verification prefix is eligible only with an independent inertia count;
    every later mode is included in the refreshed remainder estimate.
    """
    v=verifier;steps=v.report.get('spectral_windows',[])
    if not steps:return v
    first=steps[0]['retained']-steps[0]['added'];count=first;trusted=[]
    for step in steps:
        if max(step['eigen_residual'],step['mass_orthogonality'],step['ldlt_error'])>tolerance:break
        count=step['retained'];trusted.append(step)
    if count==len(v.lam):return v
    original_count=len(v.lam)
    if count>=len(v.lam):raise ArithmeticError('Missing bracketing verification eigenvalue')
    floor=float((v.lam[count-1]+v.lam[count])/2)
    factor=v.factor_at(floor);error,d=streamed_ldlt(factor)
    inertia=int(np.sum(d<0))-len(v.model.inside)-1
    del factor;gc.collect()
    if inertia!=count or error>2e-9:raise ArithmeticError('Trusted-prefix inertia failed')
    v.lam=v.lam[:count];v.v=v.v[:,:count];v.floor=floor;v.refresh_tail()
    v.report=dict(v.report,modes_retained=count,numerical_inertia=count,tail_floor_hz=np.sqrt(floor)/(2*np.pi),
        selected_verification_quality=tolerance,explicit_windows=trusted,
        computed_verification_modes=original_count,imprecise_verification_modes_bounded_in_tail=original_count-count,
        prefix_ldlt_relative_error=error,physical_model_changed=False)
    print('Trusted verification prefix',count,'modes; remaining computed modes included in tail bounds',flush=True)
    return v
