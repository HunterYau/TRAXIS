"""Independent moment/quadrature and 1D thickness-rod checks; no propagation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from traxis.tensor_hex import line_rule
from traxis.spectral_piezoelectric import disk_mesh,basis
from traxis.spectral_mass_research import gll_element_diagonal
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1];mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    nodes,w,_,M,K,_=line_rule(2);D=np.diag(w);v=np.array([1.,-2.,1.])
    moments=[dict(power=k,exact=0. if k%2 else 2/(k+1),gll=float(w@nodes**k)) for k in range(7)]
    result=dict(moments=moments,rank_one_identity_error=float(np.linalg.norm(D-M-np.outer(v,v)/15)),
        mass_generalized_eigenvalues=eigh(M,D,eigvals_only=True).tolist(),rod={},quadrature=[])
    thickness=.0005;rho=mat.density_kg_m3;c,e,eps=mat.stress_charge
    for port,modulus in [('short_c33',c[2,2]),('open_1d_c33',c[2,2]+e[2,2]**2/eps[2,2])]:
        stiffness=2/thickness*modulus*K
        fc=np.sqrt(np.maximum(eigh(stiffness,rho*thickness/2*M,eigvals_only=True),0))/(2*np.pi)
        fg=np.sqrt(np.maximum(eigh(stiffness,rho*thickness/2*D,eigvals_only=True),0))/(2*np.pi)
        result['rod'][port]=dict(consistent_frequencies_hz=fc.tolist(),gll_frequencies_hz=fg.tolist(),
            qualification='1D longitudinal homogeneous rod illustration, not measured 3D PZT resonances')
    for rings in (6,8):
        mesh=disk_mesh(DiskGeometry((.02,.02),.005,.0005,'top',1),side_cells=16,radial_cells=rings,layers=1)
        indices=np.unique(np.r_[0,100,255,256,len(mesh.hexahedra)//2,len(mesh.hexahedra)-1])
        local_gll=gll_element_diagonal(mesh,rho)
        for element in indices:
            xyz=mesh.points_m[mesh.hexahedra[element]];masses={}
            for order in (3,4,6,8):
                N,G,weights=basis(2,order);det=np.linalg.det(G@xyz)
                masses[order]=rho*N.T@((weights*det)[:,None]*N)
            ref=masses[8];diag=local_gll[element]
            result['quadrature'].append(dict(rings=rings,element=int(element),
                gl3_vs_gl8=float(np.linalg.norm(masses[3]-ref)/np.linalg.norm(ref)),
                gl4_vs_gl8=float(np.linalg.norm(masses[4]-ref)/np.linalg.norm(ref)),
                gl6_vs_gl8=float(np.linalg.norm(masses[6]-ref)/np.linalg.norm(ref)),
                gll_vs_gl8=float(np.linalg.norm(np.diag(diag)-ref)/np.linalg.norm(ref)),
                exact_row_sum_vs_gll=float(np.linalg.norm(ref.sum(axis=1)-diag)/np.linalg.norm(diag))))
    result['full_plate_simulations']=0;args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(rank_one_error=result['rank_one_identity_error'],max_gl3_error=max(r['gl3_vs_gl8'] for r in result['quadrature']),
        max_row_sum_error=max(r['exact_row_sum_vs_gll'] for r in result['quadrature']),rod=result['rod'])))
if __name__=='__main__':main()
