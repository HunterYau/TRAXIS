"""Compare actual saved nodal/mortar receiver traces in the 16-mm fixture."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.defect_bond_research import curved_component
from traxis.defect_contact_research import contact_integrals,affine_surface_batch
from traxis.defect_electrical_fields import fields
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import CENTERS
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def main():
    root=ROOT/'outputs/defect-interface-mechanism';old=ROOT/'outputs/defect-contact-resolution/run-001'
    c=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json')),sectors=8)
    n=len(c.mesh.points_m);nf=len(c.free);rows=[]
    for study,cases,ports in [('receiver-mortar-001',['q3-receiver-2','q3-receiver-4'],[1]),('q2-mortar-001',['q2-both-4','q2-both-6'],[0,1])]:
        for case in cases:
            for state in ('intact','defect'):
                data=np.load(old/f'{case}-{state}'/'host-mapping.npz');xyz=data['expanded_points_m'];elements=data['element_nodes'];p=int(case[1])
                ns=len(data['free_points_m']);projection=sparse.csr_matrix((data['p_data'],data['p_indices'],data['p_indptr']),shape=tuple(data['p_shape']))
                faces=[]
                for e,ids in enumerate(elements):
                    if np.max(abs(xyz[ids.reshape((p+1,)*3)[:,:,-1],2]-.003175))<1e-12:faces.append(('top',e,2,1))
                mesh=SimpleNamespace(order=p,geometry_order=p,points_m=xyz,element_nodes=elements,
                    geometry_points_m=xyz,geometry_elements=elements,boundary_faces=faces)
                for port in ports:
                    integral=contact_integrals(mesh,c,np.asarray(CENTERS[port]),quadrature=8,subdivisions=4)
                    nodal=affine_surface_batch(mesh,c.mesh.points_m[c.lower,:2]+CENTERS[port])@projection
                    mortar=integral['projection']@projection
                    for f in FREQUENCIES:
                        for method,contact in [('nodal',nodal),('mortar',mortar)]:
                            if method=='nodal':
                                z=np.load(old/f'{case}-{state}'/f'{f}.npz');u=z['joint_displacement_m'];v=z['voltage_v'][port]
                            else:
                                z=np.load(root/study/f'receiver-{case.split("-")[-1]}-{state}'/f'{f}.npz');u=z['displacement_m'];v=z['voltage_v'][port]
                            host=u[:3*ns].reshape(3,ns).T
                            bu=np.zeros((3,n),complex);bu[:,c.lower]=(contact@host).T
                            bu[:,c.free]=u[3*ns+port*3*nf:3*ns+(port+1)*3*nf].reshape(3,nf)
                            master=integral['master_values']@(projection@host)
                            gap=integral['slave_values']@bu[:,c.lower].T-master;w=integral['weights_m2'][:,None]
                            absolute=float(np.sqrt(np.sum(w*abs(gap)**2)));norm=float(np.sqrt(np.sum(w*abs(master)**2)))
                            e=fields(c,bu.ravel(),v)
                            rows.append(dict(configuration=case,state=state,method=method,frequency_hz=f,port=port,
                                voltage_v=v,gap_relative_percent=100*absolute/max(norm,1e-30),
                                gap_rms_m=absolute/np.sqrt(integral['area_m2']),max_gap_m=float(abs(gap).max()),
                                cancellation_fraction=e['quadrature_cancellation_fraction'],
                                generated_charge_by_strain_c=e['generated_charge_by_strain_c'],generated_charge_c=e['generated_charge_c'],
                                charge_reconstruction_relative=e['strain_charge_reconstruction_relative']))
    save(root/'original-fixture-interface-fields.json',dict(records=rows,
        note='All fields reconstructed from existing nodal and new mortar solutions; source and receiver geometry/material/electronics identical. No new propagation solve.'))
    print('Saved',len(rows),'original-fixture trace/charge records')


if __name__=='__main__':main()
