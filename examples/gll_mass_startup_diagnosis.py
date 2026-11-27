"""Initial acceleration/voltage curvature on existing small bonded supports."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from traxis.config import Plate,Material
from traxis.gpu_tensor import make_layout
from traxis.local_aluminum import LocalMesh,LocalAttachment
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from traxis.spectral_partial import component
from traxis.spectral_mass_remedies import family,constrained_matrix
from traxis.tensor_hex import line_rule

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--host-cells',type=int,default=4)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    root=Path(__file__).resolve().parents[1];mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    layout=make_layout(Plate(.08,.04,.001),(8,4,1),5,max_dofs=100000,max_device_mib=512)
    mesh=LocalMesh(layout,Material(),[(.02,.02),(.06,.02)],cells_per_patch_axis=args.host_cells)
    geo=DiskGeometry((.02,.02),.005,.0005,'top',1);host=np.tile(mesh.diagonal,3);rows=[]
    for rings in (6,8):
        start=time.perf_counter();d=component(geo,mat,rings=rings,sectors=64,layers=1)
        at=LocalAttachment(d,mesh,geo,first_dof=len(host),electrical='voltage')
        choices,diagnostics=family(d);baseline=None;case=[]
        reference_mass=constrained_matrix(at,host,choices['consistent'])
        for name,choice in choices.items():
            M=constrained_matrix(at,host,choice);lu=splu(M,permc_spec='MMD_AT_PLUS_A')
            f=(-at.coupling)[at.positions];acceleration=lu.solve(f)
            probe=at.coupling[at.positions]/at.total_capacitance_f
            curvature=float(np.sum(probe*acceleration))
            flat=np.empty(len(at.indices));flat[at.positions]=acceleration
            body=at.pull(flat).reshape(3,d.n);grid=choice.grid
            contribution=d.g.reshape(3,d.n)*body/at.total_capacitance_f
            plane=contribution[:,grid].sum(axis=(0,1))
            V=np.polynomial.legendre.legvander(np.array([-1.,0.,1.]),2)
            modal=np.einsum('mz,ciz->cim',np.linalg.inv(V),body[:,grid])
            modal_q=[float(np.sum(d.g.reshape(3,d.n)[:,grid]*modal[:,:,m,None]*V[:,m][None,None,:])/at.total_capacitance_f) for m in range(3)]
            if baseline is None:baseline=curvature
            residual=float(np.linalg.norm(M@acceleration-f)/np.linalg.norm(f))
            entry=dict(rings=rings,variant=name,voltage_curvature_per_unit_drive=curvature,
                relative_curvature_error_percent=100*abs(curvature/baseline-1),mass_solve_residual=residual,
                thickness_plane_curvature_contributions=plane.tolist(),thickness_legendre_curvature_contributions=modal_q,
                thickness_legendre_acceleration_norms=np.linalg.norm(modal,axis=(0,1)).tolist(),
                curvature_reconstruction_relative=float(abs(plane.sum()-curvature)/abs(curvature)),
                scalar_mass_relative_difference=float(np.linalg.norm((M-reference_mass).data)/np.linalg.norm(reference_mass.data)))
            if residual>1e-10:raise ArithmeticError(entry)
            case.append(entry);print(rings,name,entry['relative_curvature_error_percent'],flush=True)
        rows.append(dict(rings=rings,diagnostics=diagnostics,rows=case,seconds=time.perf_counter()-start))
    m=line_rule(2)[3];g=np.diag(line_rule(2)[1]);ratios=eigh(m,g,eigvals_only=True)
    result=dict(cases=rows,host_cells_target=args.host_cells,host_scalar_nodes=mesh.n,line_q2=dict(consistent=m.tolist(),gll=g.tolist(),consistent_over_gll_eigenvalues=ratios.tolist()),
        interpretation='g^T M^-1(-g)/C: collocated mechanical-equivalent voltage, NOT imposed actuator terminal voltage',
        frequency_dependence='Initial sin(omega*t) response is omega*t^3/6 times curvature; relative mass error is frequency independent in this limit',
        full_plate_simulations=0)
    filename='startup.json' if args.host_cells==4 else f'startup-host{args.host_cells}.json'
    (args.output/filename).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
