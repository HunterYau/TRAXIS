"""Adopt a prior numeric basis ONLY after fresh independent K/M/g checks.

The cache-key repair adds missing density/electrode/quadrature dependencies.
Old numeric artifacts and their results stay untouched. Exact byte copying
preserves the already-verified subspace, so simulations need not be repeated.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from traxis.fine_pzt_reduction_research import basis_cache_key,SparseMassLiftBasis
from traxis.defect_extruded_optimization import SeparatedDielectric


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);args=p.parse_args()
    old,new=args.old.resolve(),args.new.resolve()
    if not old.is_relative_to(ROOT/'outputs') or not new.is_relative_to(ROOT/'outputs') or old==new:raise ValueError('Distinct project caches required')
    if new.with_suffix('.json').exists():raise ValueError('New adopted-cache destination already exists')
    model=fixture('intact');meta=json.loads(old.with_suffix('.json').read_bytes());blob=old.with_suffix('.npz').read_bytes()
    if hashlib.sha256(blob).hexdigest()!=meta['npz_sha256']:raise ValueError('Old basis checksum mismatch')
    free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1]);allowed=np.flatnonzero(np.asarray(abs(model.t[:,free]).sum(axis=1)).ravel()>1e-14)
    with np.load(old.with_suffix('.npz'),allow_pickle=False) as z:
        t=sparse.csr_matrix((z['tdata'],z['tindices'],z['tindptr']),shape=tuple(z['tshape']));kr=z['k'];gr=z['g'];surface=z['surface'];nr=int(z['nr'])
    if t.shape[0]!=len(allowed):raise ValueError('Basis constraints/mesh changed')
    c,e,eps=model.pzt_material.stress_charge;a=model.body_tensor.assemble(c,e,eps,model.pzt_material.density_kg_m3)
    ke=a.stiffness[allowed][:,allowed];bi=a.coupling[allowed][:,model.inside];mass=a.mass[allowed][:,allowed]
    electric=SeparatedDielectric(model.body_tensor,eps);g=np.asarray(a.coupling@model.psi)[allowed]
    x=np.random.default_rng(177).normal(size=(t.shape[1],4));u=t@x
    expected_k=t.T@(ke@u+bi@electric.solve(bi.T@u));expected_m=t.T@(mass@u)
    mr=sparse.block_diag([sparse.csr_matrix(surface),sparse.eye(nr)],format='csr')
    checks=dict(stiffness=error(kr@x,expected_k),mass=error(mr@x,expected_m),electrode=error(gr,t.T@g))
    if max(checks.values())>2e-10:raise ArithmeticError(('Old cache cannot be adopted',checks))
    options={k:meta['report'][k] for k in ('degree','modes','shifts','tolerance','full_static')}
    meta['previous_fingerprint']=meta['fingerprint'];meta['fingerprint']=basis_cache_key(model,allowed,options)
    meta['adoption_checks']=checks;meta['adopted_from']=str(old);meta['numeric_npz_unchanged']=True
    new.parent.mkdir(parents=True,exist_ok=True);new.with_suffix('.npz').write_bytes(blob);save(new.with_suffix('.json'),meta)
    loaded=SparseMassLiftBasis(model,degree=options['degree'],modes=options['modes'],shifts=options['shifts'],tolerance=options['tolerance'],full_static=options['full_static'],cache=new)
    if not loaded.report['cache_reused']:raise ArithmeticError('Adopted key did not reuse verified basis')
    print('cache dependencies repaired; verified identical numeric basis',checks,flush=True)


if __name__=='__main__':main()
