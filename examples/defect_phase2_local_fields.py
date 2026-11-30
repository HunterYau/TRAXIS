"""Postprocess saved local deformation and interference; no new solves."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from traxis.defect_accuracy import integration_rule,tensor_basis
from traxis.recess_hex import evaluate_geometry
from examples.defect_physics_phase2 import host,MAT
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT/'outputs/defect-physics-phase2')
    args=parser.parse_args();root=args.root.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    out=root/'local-fields';out.mkdir(exist_ok=False);rows=[]
    for p,folder,prefix in ((2,'run-001','defect'),(3,'order-001','q3-defect'),(4,'order-001','q4-defect')):
        h=host(order=p);mesh=h.mesh;ns=len(mesh.points_m);ref,weights=integration_rule(p,8);shape,dn=tensor_basis(p,ref)
        lam,mu=MAT.lame
        for f in FREQUENCIES:
            for mode in ('S0','A0','SH0','voltage'):
                data=np.load(root/folder/f'{prefix}-{f}-{mode}.npz');u=data['displacement_m'][:3*ns].reshape(3,ns)
                volume=0.;elastic=0.;kinetic=0.;stress_squared=0.;strain_squared=np.zeros(6);average=np.zeros(6,complex)
                positions=[];strains=[];stresses=[]
                for e,ids in enumerate(mesh.element_nodes):
                    if mesh.cell_faces[e]>4:continue
                    xyz,jac=evaluate_geometry(mesh,int(e),ref);measure=weights*np.linalg.det(jac)
                    grad=np.einsum('qri,qrn->qin',np.linalg.inv(jac),dn)
                    gradient=np.einsum('cn,qjn->qcj',u[:,ids],grad);strain=(gradient+gradient.swapaxes(1,2))/2
                    stress=2*mu*strain+lam*np.trace(strain,axis1=1,axis2=2)[:,None,None]*np.eye(3)
                    eng=np.stack([strain[:,0,0],strain[:,1,1],strain[:,2,2],2*strain[:,1,2],2*strain[:,0,2],2*strain[:,0,1]],axis=1)
                    displacement=shape@u[:,ids].T
                    volume+=measure.sum();elastic+=.25*np.real(np.einsum('q,qij,qij->',measure,strain.conj(),stress))
                    kinetic+=.25*MAT.density_kg_m3*(2*np.pi*f)**2*np.sum(measure[:,None]*abs(displacement)**2)
                    stress_squared+=np.sum(measure[:,None,None]*abs(stress)**2)
                    strain_squared+=np.sum(measure[:,None]*abs(eng)**2,axis=0);average+=measure@eng
                    positions.append(xyz);strains.append(eng);stresses.append(stress)
                rows.append(dict(order=p,frequency_hz=f,excitation=mode,remaining_ligament_volume_m3=float(volume),
                    mean_elastic_energy_j=float(elastic),mean_kinetic_energy_j=float(kinetic),
                    local_stress_rms_pa=float(np.sqrt(stress_squared/volume)),
                    strain_component_rms=np.sqrt(strain_squared/volume),mean_complex_strain=average/volume,
                    strain_coherence_fraction=abs(average)/np.sqrt(np.maximum(volume*strain_squared,1e-300))))
                if p==4 and f in (150000,300000) and mode in ('S0','A0'):
                    np.savez_compressed(out/f'q4-{f}-{mode}.npz',xyz_m=positions,strain=strains,stress_pa=stresses)
        print('Local fields postprocessed: Q'+str(p),flush=True)
    save(out/'local-deformation.json',dict(records=rows,voigt_order=['xx','yy','zz','yz','xz','xy'],
        note='Exact element-set remaining ligament. Sharp-corner stress maxima are not used. No resonance inferred solely from six amplitudes.'))


if __name__=='__main__':main()
