"""Exact dynamic port on frozen fine PZT contact recordings, no plate solve."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error,timing
from traxis.fine_pzt_reduction_research import SparseMassLiftBasis
from traxis.dynamic_pzt_port_research import DynamicPZTPort,prepare_dynamic_body
from traxis.circular_port_research import fourier_port_screen
from traxis.defect_extruded_optimization import SeparatedDielectric


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--basis-cache',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True);model=fixture('intact');indices=SparseMassLiftBasis(model,full_static=True,cache=args.basis_cache)
    from examples.defect_resolution_transfer import configurations,meshes,FLOOR
    from traxis.pzt_contact_coupon_research import base_patches
    from traxis.defect_component_transfer_research import coupled_maps
    patches,count,_=base_patches(model.pzt_material);rh,rb=meshes(configurations()['defect-floor2p5um-deep16-angular4'],patches,count,FLOOR)
    rt=coupled_maps(rh,rb)[1];operators=prepare_dynamic_body(model,indices);records=[]
    electric=SeparatedDielectric(model.body_tensor,model.pzt_material.stress_charge[2])
    for f in FREQUENCIES:
        port=DynamicPZTPort(model,indices,f,operators);columns=[];rows=[];contact_fields={}
        for geometry,mapping,group in (('intact',model.t,'candidates'),('recessed',rt,'defect-candidates')):
            folder=ROOT/'outputs/defect-resolution-transfer/run-001'/group/'defect-floor2p5um-deep16-angular4'
            with np.load(folder/f'{f}.npz',allow_pickle=False) as saved:
                for mode in ('S0','A0'):
                    body=np.asarray(mapping@saved[mode+'_mechanical_displacement_m'])[indices.allowed]
                    boundary=body[indices.b];columns.append(boundary);contact_fields[geometry+'-'+mode]=boundary
                    value=port.voltage@boundary;expected=operators.g@body/model.cap
                    inside=port.response[:port.ni]@boundary
                    force=(operators.k@body+operators.bi@electric.solve(operators.bi.T@body)+operators.g*expected-(2*np.pi*f)**2*(operators.mass@body))[indices.b]
                    rows.append(dict(geometry=geometry,mode=mode,voltage_error_percent=100*abs(value-expected)/abs(expected),
                        physical_contact_force_error_percent=100*error(port.impedance@boundary,force),
                        internal_field_error_percent=100*error(inside,body[indices.i])))
        boundary=np.column_stack(columns)
        # Verify the FULL mechanical/electrical port, including prescribed
        # voltage loading, rather than only open-circuit receiver voltages.
        nb=indices.nb;nr=indices.nr;kr=indices.k.copy()
        kr[:nb,:nb]-=(2*np.pi*f)**2*indices.surface_mass
        kr[nb:,nb:]-=(2*np.pi*f)**2*np.eye(nr)
        cf=cho_factor(kr[nb:,nb:]);response=cho_solve(cf,np.c_[kr[nb:,:nb],indices.g[nb:]])
        mixed=np.empty_like(port.mixed);mixed[:-1,:-1]=kr[:nb,:nb]-kr[:nb,nb:]@response[:,:nb]
        mixed[:-1,-1]=indices.g[:nb]-kr[:nb,nb:]@response[:,-1];mixed[-1,:-1]=mixed[:-1,-1]
        mixed[-1,-1]=-model.cap-indices.g[nb:]@response[:,-1]
        scale=1/np.sqrt(np.maximum(abs(port.mixed.diagonal()),1e-300))
        mixed_error=error(scale[:,None]*mixed*scale[None,:],scale[:,None]*port.mixed*scale[None,:])
        electrical_error=abs(mixed[-1,-1]-port.mixed[-1,-1])/abs(port.mixed[-1,-1])
        direct=timing(lambda:port.direct_force_voltage(boundary),repeats=3);fast=timing(lambda:port.apply(boundary),repeats=10)
        fourier=fourier_port_screen(model,indices,port,contact_fields)
        np.savez_compressed(out/f'port-{f}.npz',impedance=port.impedance,voltage=port.voltage,mixed=port.mixed)
        records.append(dict(port.report,rows=rows,fourier=fourier,cms_mixed_port_scaled_relative_error=mixed_error,
            cms_driven_charge_per_voltage_relative_error=electrical_error,rhs_count=boundary.shape[1],direct_rhs_s=direct['median_s'],port_rhs_s=fast['median_s'],
            local_after_setup_speedup=direct['median_s']/fast['median_s'],
            break_even_rhs_groups=port.report['setup_s']/max(direct['median_s']-fast['median_s'],1e-300)))
        save(out/f'{f}.json',records[-1]);print('exact dynamic port',f,port.report['setup_s'],max(r['voltage_error_percent'] for r in rows),flush=True)
        del port
    save(out/'dynamic-port.json',dict(records=records,reused_frequency_independent_setup_s=operators.setup_s,scope='Frozen local PZT, exact frequency-dependent contact-to-force/voltage map; no transient replacement',full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
