"""One consistent-mass solve demonstrates nonlocal tile dependencies."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save
from traxis.fine_pzt_reduction_research import ProjectedExactComponent


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    model=fixture('intact',True);reference=ProjectedExactComponent(model);cols=reference.columns[0]
    projection=reference.r[:,cols].tocsc();physical=projection.indices
    candidates=np.flatnonzero(physical<model.nh);xyz=model.xyz[physical[candidates]]
    source=int(candidates[np.argmin(np.linalg.norm(xyz-np.array([.0004,.0003,.003175]),axis=1))])
    matrix=(projection.T@model.m@projection).tocsc();rhs=np.zeros(len(cols));rhs[source]=1.
    answer=reference.mass[0].solve(rhs);neighbors=matrix[:,source].indices
    outside=np.ones(len(cols),bool);outside[neighbors]=False
    threshold=1e-12*np.max(abs(answer));g=np.asarray(projection.T@model.g);truncated=answer.copy();truncated[outside]=0.
    n=80433
    save(out/'support.json',dict(scalar_dofs=len(cols),direct_mass_column_support=len(neighbors),
        inverse_support_above_report_threshold=int(np.sum(abs(answer)>threshold)),
        outside_direct_support_norm_fraction=float(np.linalg.norm(answer[outside])/np.linalg.norm(answer)),
        diagnostic_neighbor_only_charge_error_percent=float(100*abs(g@(truncated-answer))/max(abs(g@answer),1e-300)),
        report_threshold_relative_to_max=1e-12,production_truncation_selected=False,
        dense_two_state_map_bytes=4*n*n*8,scope='One tiny component algebra solve, no time integration',full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
