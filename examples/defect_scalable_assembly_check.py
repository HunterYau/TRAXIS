"""Assembly-only Q2 component above the original adapter's size limits."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from traxis.config import Material
from traxis.defect_component_optimized import isotropic_tensor
from traxis.defect_scalable_assembly import ScalableExtrudedOperators
from traxis.defect_extruded_optimization import ExtrudedOperators,sparse_bytes
from examples.defect_optimization_check import save


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve()
    if not out.is_relative_to(root/'outputs'):raise ValueError('Project output required')
    if psutil.virtual_memory().available<4.5*2**30:raise MemoryError('Assembly-only plan needs 4.5 GiB free; no precision/resolution reduction')
    shape=np.array([101,21,21]);axes=[np.linspace(0,L,int(n)) for L,n in zip((.006,.006,.003175),shape)]
    xyz=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    ijk=np.indices(tuple((shape-1)//2)).reshape(3,-1).T;local=np.indices((3,3,3)).reshape(3,-1).T
    cells=((2*ijk[:,0,None]+local[None,:,0])*shape[1]+2*ijk[:,1,None]+local[None,:,1])*shape[2]+2*ijk[:,2,None]+local[None,:,2]
    mesh=SimpleNamespace(points_m=xyz,hexahedra=cells,geometry_points_m=xyz,geometry_elements=cells,order=2,geometry_order=2)
    try:ExtrudedOperators(mesh)
    except MemoryError:reference_rejects=True
    else:raise ArithmeticError('Expected old size guard was not exercised')
    started=time.perf_counter();op=ScalableExtrudedOperators(mesh);discovery=time.perf_counter()-started
    started=time.perf_counter();model=op.assemble(isotropic_tensor(Material()),np.zeros((3,6)),np.zeros((3,3)),2700.);assembly=time.perf_counter()-started
    n=len(xyz);ones=np.ones(3*n);total_mass=float(ones@model.mass@ones)/3;expected=.006*.006*.003175*2700.
    rigid=np.r_[np.ones(n),np.zeros(2*n)];residual=np.linalg.norm(model.stiffness@rigid)/max(np.linalg.norm(model.stiffness.data)*np.linalg.norm(rigid),1e-300)
    record=dict(nodes=n,elements=len(cells),mechanical_dofs=3*n,old_adapter_rejects_unchanged=reference_rejects,
        discovery_s=discovery,assembly_s=assembly,sparse_bytes=sum(sparse_bytes(x) for x in (model.stiffness,model.mass)),
        total_mass_kg=total_mass,analytic_mass_relative_error=abs(total_mass-expected)/expected,rigid_translation_residual=residual,
        peak_process_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),operator=op.report,
        time_steps=0,full_plate_transients=0,runpod_operations=0)
    if max(record['analytic_mass_relative_error'],residual)>1e-10:raise ArithmeticError(record)
    save(out/'summary.json',record);print(record,flush=True)


if __name__=='__main__':main()
