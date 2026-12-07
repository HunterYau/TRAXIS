"""Separate cached complete-element certificate. No time-step modification.

Rounded keys only select a candidate reference, NEVER prove equivalence.
Actual Jacobian perturbations bound every reused element energy/mass pair.
"""
import hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import eigh


def signature(plate):
    h=hashlib.sha256(Path(__file__).read_bytes())
    for p in ('spectral_piezoelectric.py','recess_hex.py','defect_mass_orthogonal_lts.py','fine_pzt_stability.py','defect_component_optimized.py','tensor_hex.py','piezoelectric.py'):
        h.update(Path(__file__).with_name(p).read_bytes())
    for a in (plate.host_mesh.points_m,plate.host_mesh.hexahedra,plate.body_mesh.points_m,plate.body_mesh.hexahedra,*plate.pzt_material.stress_charge,
              np.array([plate.host_material.young_pa,plate.host_material.poisson,plate.host_material.density_kg_m3,plate.pzt_material.density_kg_m3,plate.host_tensor.quadrature])):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def bound(plate,cache):
    from .recess_hex import lagrange_values
    from .defect_component_optimized import isotropic_tensor
    from .spectral_piezoelectric import element_matrices
    from .fine_pzt_stability import reference_gradient_limit
    tick=time.perf_counter();key=signature(plate);path=Path(cache)/f'{key}.json';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        data=json.loads(path.read_bytes());payload=data['report']
        if hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()!=data['sha256']:raise ValueError('Stability cache checksum')
        return dict(payload,cache_reused=True,cache_read_s=time.perf_counter()-tick)
    q=plate.host_tensor.quadrature;x,_=np.polynomial.legendre.leggauss(q);n,d=lagrange_values(2,x)
    grad=np.stack([np.einsum('ai,bj,ck->abcijk',d,n,n),np.einsum('ai,bj,ck->abcijk',n,d,n),np.einsum('ai,bj,ck->abcijk',n,n,d)],axis=3).reshape(-1,3,27)
    c,e,eps=plate.pzt_material.stress_charge;maximum=0.;unique=0;inflation=0.;residual=0.;buckets={};count=0
    for op,C,rho in ((plate.host_tensor,isotropic_tensor(plate.host_material),plate.host_material.density_kg_m3),(plate.body_tensor,c+e.T@np.linalg.solve(eps,e),plate.pzt_material.density_kg_m3)):
        mat=SimpleNamespace(stress_charge=(C,np.zeros((3,6)),np.zeros((3,3))),density_kg_m3=rho)
        for ids in op.mesh.hexahedra:
            xyz=op.mesh.points_m[ids];relative=xyz-xyz[0];scale=max(np.ptp(relative,axis=0).max(),1e-30)
            bucket=(rho,C.tobytes(),np.round(relative/scale,10).tobytes(),round(float(scale),12))
            if bucket not in buckets:
                K,ms,*_=element_matrices(relative,mat,2,q);M=sparse.block_diag([ms]*3).toarray()
                vals,v=eigh((K+K.T)/2,M,subset_by_index=(80,80));lam=float(vals[0])
                r=float(np.linalg.norm(K@v-M@v*lam)/np.linalg.norm(K@v))
                if not np.isfinite(lam) or lam<=0 or r>1e-10:raise ArithmeticError('Element eigenvalue/residual failed')
                J=np.einsum('qai,ij->qaj',grad,relative);det=np.linalg.det(J);s=np.linalg.svd(J,compute_uv=False)[...,-1]
                if det.min()<=0:raise ArithmeticError('Inverted element')
                gamma=2*np.linalg.eigvalsh(C)[-1]/rho*reference_gradient_limit(q)*det.max()/det.min()/s.min()**2
                buckets[bucket]=(relative,lam*(1+1e-10),s.min(),gamma);unique+=1;residual=max(residual,r)
            ref,lam,smin,gamma=buckets[bucket];delta=np.einsum('qai,ij->qaj',grad,relative-ref)
            eta=float(np.linalg.norm(delta,axis=(1,2)).max()/smin)
            if eta>=.01:raise ArithmeticError('Shape-cache perturbation too large; no unchecked reuse')
            factor=((1+eta)/(1-eta))**3
            upper=factor*(np.sqrt(lam)+np.sqrt(gamma)*eta/(1-eta))**2
            maximum=max(maximum,upper);inflation=max(inflation,upper/lam-1);count+=1
            if count%10000==0:print('Stability elements',count,'unique pencils',unique,flush=True)
    result=dict(lambda_upper_s2=maximum,safe_lts2_coarse_cutoff_s=2/np.sqrt(maximum),uniform_dt_cutoff_s=2/np.sqrt(maximum),
        threshold=4.,method='Complete 81-DOF cD/consistent-mass pencils + checked geometry perturbation enclosure',
        unique_element_pencils=unique,elements_checked=count,maximum_local_eigen_residual=residual,maximum_reuse_inflation=inflation,
        preprocessing_s=time.perf_counter()-tick,cache_reused=False,numerical_padding_relative=1e-10,
        scope='Sufficient numerical certificate, not maximal assembled cutoff or interval arithmetic',automatic_halving=False)
    path.write_text(json.dumps(dict(report=result,sha256=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()),indent=2)+'\n')
    return result


def accept(H,certificate,temporal_receipt):
    if not np.isfinite(H) or H<=0:raise ValueError('Positive finite time step required')
    from .defect_run_integrity import positive_spectrum,temporal_step
    positive_spectrum(certificate);reference_H=temporal_step(temporal_receipt,H)
    score=H*H*certificate['lambda_upper_s2']
    if score>=4:raise ArithmeticError(f'STABILITY FAILED: H^2 lambda upper={score:.12g} >= theoretical cutoff 4; no propagation, no automatic halving')
    if not temporal_receipt.get('qualified'):raise ArithmeticError('Temporal accuracy receipt not qualified; no propagation')
    if abs(reference_H-H)>H*1e-12:raise ArithmeticError('Temporal receipt covers a different time step')
    return dict(accepted=True,score=score,threshold=4.,H_s=H,step_changed=False,temporal=temporal_receipt)
