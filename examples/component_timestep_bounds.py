"""Element/isolated-PZT bounds only; never construct a production plate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy.linalg import eigvalsh
from traxis.config import Material
from traxis.tensor_hex import element_matrices
from traxis.spectral_partial import component
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from traxis.lts_configuration_research import assemble_rayleigh_bound,dense_element_upper

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    root=Path(__file__).resolve().parents[1];material=Material();host=[]
    for dx,dy in [(.004,.004),(.00075,.00075),(.012/18,.012/18)]:
        tick=time.perf_counter();K,_,mass=element_matrices(5,np.diag([dx/2,dy/2,.001/2]),material,'gll')
        s=1/np.sqrt(np.tile(mass,3));A=K*s[:,None]*s[None,:]
        row=float(np.max(np.sum(abs(A),axis=1)));sharp=float(eigvalsh(A,subset_by_index=[len(A)-1,len(A)-1])[0])
        enclosed=dense_element_upper(A)
        host.append(dict(dx_m=dx,dy_m=dy,dz_m=.001,order=5,row_upper_s2=row,dense_largest_eigenvalue_s2=sharp,
            row_dt_s=2/np.sqrt(row),sharp_element_dt_s=2/np.sqrt(sharp),enclosure=enclosed,seconds=time.perf_counter()-tick))
    pztmaterial=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'));cases=[]
    for rings,oldh in [(6,4.9e-9),(8,4.7e-9)]:
        tick=time.perf_counter();d=component(DiskGeometry((.5,.5),.005,.0005,'top',1),pztmaterial,rings=rings,sectors=64,layers=1)
        uh=max(r['row_upper_s2'] for r in host);up=d.body_eigenvalue_bound
        add=2/np.sqrt(uh*(1+1e-8)+up);maximum=assemble_rayleigh_bound([uh*(1+1e-8),up])
        sharpmax=assemble_rayleigh_bound([max(r['enclosure']['upper_s2'] for r in host),up])
        cases.append(dict(rings=rings,pzt_element_upper_s2=up,pzt_bound_dt_s=2/np.sqrt(up),
            previous_additive_dt_s=add,new_maximum_bound=maximum,ordinary_bound_step_ratio=maximum['ordinary_lf_dt_s']/add,
            current_fine_dt_s=oldh,current_coarse_dt_s=2*oldh,
            sharper_element_maximum=sharpmax,sharper_0p8_candidate_h_s=.8*sharpmax['ordinary_lf_dt_s'],
            retained_0p8_margin_candidate_h_s=.8*maximum['ordinary_lf_dt_s'],
            note='Nominal element shapes and PZT only. Actual production transition shapes and LTS operator still need verification.',seconds=time.perf_counter()-tick))
        print('bounds',rings,add,maximum['ordinary_lf_dt_s'],flush=True)
    # Exact pole/phase formula for an isolated low-frequency oscillator.
    dispersion=[]
    for f in range(50000,300001,50000):
        for dt in (9.4e-9,18.8e-9,37.6e-9,75.2e-9):
            x=2*np.pi*f*dt
            ratio=2*np.arcsin(x/2)/x
            dispersion.append(dict(frequency_hz=f,ordinary_lf_dt_s=dt,frequency_error_percent=100*(ratio-1),
                phase_accumulation_deg_over_350us=360*f*350e-6*(ratio-1),qualification='scalar leapfrog illustration, not LTS/coupled phase prediction'))
    args.output.write_text(json.dumps(dict(host_elements=host,pzt_cases=cases,dispersion=dispersion,full_plate_simulations=0),indent=2))
if __name__=='__main__':main()
