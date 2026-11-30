"""Diagnose stored coupon traces and independent strain-charge integrals."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
import numpy as np
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches,segmented_contact
from traxis.spectral_piezoelectric import basis
from traxis.piezoelectric import PiezoMaterial,read_profile
from examples.defect_interface_mechanism import make_meshes
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def charge_fields(mesh,u,material,quadrature=8):
    """Independent volume integral with exact unit-electrode psi=z/thickness.

    Homogeneous diagonal permittivity and insulated lateral walls imply this
    exact electrostatic influence field. No field smoothing or node averaging.
    """
    shape,ref,w=basis(mesh.order,quadrature);_,e,eps=material.stress_charge
    u=np.asarray(u).reshape(3,-1);by=np.zeros(6,complex);unsigned=0.;strain_squared=0.;volume=0.
    rim=0j;lower_layer=0j
    for ids in mesh.element_nodes:
        jac=ref@mesh.points_m[ids];det=np.linalg.det(jac);grad=np.linalg.inv(jac)@ref
        gradient=np.einsum('cn,qjn->qcj',u[:,ids],grad)
        strain=np.c_[gradient[:,0,0],gradient[:,1,1],gradient[:,2,2],
            gradient[:,1,2]+gradient[:,2,1],gradient[:,0,2]+gradient[:,2,0],gradient[:,0,1]+gradient[:,1,0]]
        weight=w*det;contribution=strain*(e[2]/(mesh.zknots[-1]-mesh.zknots[0]))*weight[:,None]
        by+=contribution.sum(axis=0);unsigned+=float(abs(contribution.sum(axis=1)).sum())
        xyz=shape@mesh.points_m[ids];point_charge=contribution.sum(axis=1)
        rim+=point_charge[np.linalg.norm(xyz[:,:2],axis=1)>.00064].sum()
        lower_layer+=point_charge[xyz[:,2]<mesh.zknots[0]+.25*(mesh.zknots[-1]-mesh.zknots[0])].sum()
        strain_squared+=float(np.sum(weight[:,None]*abs(strain)**2*np.array([1,1,1,.5,.5,.5])))
        volume+=float(weight.sum())
    generated=by.sum();thickness=mesh.zknots[-1]-mesh.zknots[0];cap=eps[2,2]*volume/thickness**2
    return dict(generated_charge_by_strain_c=by,generated_charge_c=generated,unsigned_quadrature_charge_c=unsigned,
        cancellation_fraction=float(1-abs(generated)/unsigned) if unsigned>1e-30 else None,
        strain_volume_l2=float(np.sqrt(strain_squared)),clamped_capacitance_f=float(cap),
        predicted_voltage_v=generated/cap,rim_quadrature_charge_c=rim,lower_quarter_quadrature_charge_c=lower_layer,
        region_note='Diagnostic Gauss-point bins, not separately certified charge integrals')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();root=args.input.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,c=base_patches(pm)
    rows=[]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder/'configuration.json').exists():continue
        case=json.loads((folder/'configuration.json').read_text());order=case.get('order',2)
        host,body=make_meshes(case,patches,count)
        integral=segmented_contact(host,body,patches,count,8)
        for f in FREQUENCIES:
            path=folder/f'{f}.json'
            if not path.exists():continue
            records=json.loads(path.read_text())['results'];arrays=np.load(folder/f'{f}.npz')
            for result in records:
                mode=result['mode'];hu=arrays[f'{mode}_host_displacement_m'].reshape(3,-1).T
                bu=arrays[f'{mode}_pzt_displacement_m'];trace=integral['slave']@bu.reshape(3,-1)[:,integral['bottom']].T
                master=integral['master']@hu;gap=trace-master;weights=integral['weight'][:,None]
                absolute=float(np.sqrt(np.sum(weights*abs(gap)**2)));norm=float(np.sqrt(np.sum(weights*abs(master)**2)))
                record=dict(configuration=case['name'],frequency_hz=f,mode=mode,
                    surface_gap_relative_percent=100*absolute/max(norm,1e-30),surface_gap_weighted_l2_m2=absolute,
                    weak_gap_norm=float(np.linalg.norm(integral['slave'].T@(weights*gap))),
                    max_point_gap_m=float(abs(gap).max()))
                record['field_scope']='x-even voltage component; no complete-wave charge cancellation reported' if case.get('quarter_voltage') else 'complete incident-field response'
                if mode in ('S0','A0') and not case.get('quarter_voltage'):
                    fields=charge_fields(body,bu,pm)
                    v=complex(result['voltage_v']['real'],result['voltage_v']['imag'])
                    record.update(fields,charge_voltage_identity_relative=float(abs(fields['predicted_voltage_v']-v)/max(abs(v),1e-12)))
                rows.append(record)
    save(root/'interface-fields.json',dict(records=rows,
        note='Saved solutions only. Gap measured at segmented surface Gauss points, including between constraint nodes; charge independently integrated from physical PZT strains. No additional mechanical solve.'))
    print('Recorded',len(rows),'saved-field diagnostics')


if __name__=='__main__':main()
