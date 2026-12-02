"""Verify local port forces/voltages using SAVED frozen fine contact fields."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error
from traxis.fine_pzt_reduction_research import SparseMassLiftBasis
from traxis.defect_extruded_optimization import SeparatedDielectric


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--degree',type=int,default=6)
    p.add_argument('--full-static',action='store_true');p.add_argument('--basis-cache',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();cache=args.basis_cache.resolve()
    if not out.is_relative_to(ROOT/'outputs') or not cache.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    out.mkdir(parents=True,exist_ok=True);allrows=[]
    for geom in ('intact','recessed'):
        model=fixture(geom);basis=SparseMassLiftBasis(model,degree=args.degree,full_static=args.full_static,cache=cache)
        c,e,eps=model.pzt_material.stress_charge;a=model.body_tensor.assemble(c,e,eps,model.pzt_material.density_kg_m3)
        k=a.stiffness[basis.allowed][:,basis.allowed];mass=a.mass[basis.allowed][:,basis.allowed]
        bi=a.coupling[basis.allowed][:,model.inside];electric=SeparatedDielectric(model.body_tensor,eps)
        g=np.asarray(a.coupling@model.psi)[basis.allowed];nb=basis.nb;nr=basis.nr
        reduced_mass=sparse.block_diag([sparse.csr_matrix(basis.surface_mass),sparse.eye(nr)]).toarray()
        folder=ROOT/'outputs/defect-resolution-transfer/run-001'/('candidates' if geom=='intact' else 'defect-candidates')/'defect-floor2p5um-deep16-angular4'
        rows=[]
        for f in FREQUENCIES:
            w=2*np.pi*f;dynamic=basis.open_k-w*w*reduced_mass;factor=cho_factor(dynamic[nb:,nb:])
            with np.load(folder/f'{f}.npz',allow_pickle=False) as data:
                for mode in ('S0','A0'):
                    reference=np.asarray(model.t@data[mode+'_mechanical_displacement_m'])[basis.allowed]
                    ub=reference[basis.b];q=np.r_[ub,-cho_solve(factor,dynamic[nb:,:nb]@ub)]
                    u=basis.t@q;vr=g@reference/model.cap;v=g@u/model.cap
                    def force(x):return k@x+bi@electric.solve(bi.T@x)+g*(g@x)/model.cap-w*w*(mass@x)
                    ref_force=force(reference)[basis.b];new_force=force(u)[basis.b]
                    row=dict(geometry=geom,frequency_hz=f,mode=mode,voltage_v=v,reference_voltage_v=vr,
                        voltage_error_percent=100*abs(v-vr)/abs(vr),physical_contact_force_error_percent=100*error(new_force,ref_force),
                        displacement_error_percent=100*error(u,reference),charge_contribution_error_percent=100*error(g*u,g*reference),
                        reference_input='saved frozen fine contact displacements; not used to construct basis')
                    rows.append(row);print('fine local port',geom,f//1000,mode,row['voltage_error_percent'],row['physical_contact_force_error_percent'],'%',flush=True)
        allrows.extend(rows);save(out/f'{geom}.json',dict(basis=basis.report,results=rows))
    delta=[]
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            a=next(r for r in allrows if r['geometry']=='intact' and r['frequency_hz']==f and r['mode']==mode)
            b=next(r for r in allrows if r['geometry']=='recessed' and r['frequency_hz']==f and r['mode']==mode)
            ref=b['reference_voltage_v']-a['reference_voltage_v'];new=b['voltage_v']-a['voltage_v']
            delta.append(dict(frequency_hz=f,mode=mode,error_percent=100*abs(new-ref)/abs(ref)))
    save(out/'local-port.json',dict(results=allrows,defect_voltage=delta,scope='Local PZT solves on frozen contact fields, not a coupled host rerun',full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
