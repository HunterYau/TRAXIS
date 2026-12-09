"""Rejected-overfit investigation: amplitude-modulated spreading on downstream data.

Each fitted wave is multiplied by a free complex Legendre polynomial of degree
0/1/2 in position. Warm starts are the qualified degree-0 global solution.
Lower residual is NOT accepted as improvement unless k(f) remains physically
identifiable: we count monotonicity violations of the fitted S0/A0 branches and
their second-difference roughness. Read-only archive access; no propagation.
"""
import argparse,json
from pathlib import Path
import numpy as np,h5py
import traxis.modal_adaptive as MA
from traxis.modal_adaptive import Origin
from traxis.modal_nearfield import exclusion_margin

BASE=MA.branch_basis


def modulated(degree):
    def basis(x,k,origins,center):
        E=BASE(x,k,origins,center);xi=(np.asarray(x)-center)/(np.ptp(x)/2);out=[]
        for c in range(3):
            cols=[]
            for j in range(E[c].shape[1]):cols+=[E[c][:,j]*np.polynomial.legendre.Legendre.basis(d)(xi) for d in range(degree+1)]
            out.append(np.column_stack(cols))
        return out
    return basis


def roughness(f,k):
    k=np.asarray(k);d=np.diff(k);return dict(monotonicity_violations=int(np.sum(d<=0)),second_difference_rms_rad_m=float(np.sqrt(np.mean(np.diff(k,2)**2))) if len(k)>2 else None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh output required')
    a.output.mkdir(parents=True);origins=[Origin('cylindrical',.25,1),Origin('cylindrical',.35,-1)];rows=[]
    for mesh in ('coarse','fine'):
        with h5py.File(a.run/'runs'/mesh/'reconstructed-fields.h5','r') as h:
            xyz=h['coordinates_m'][:];t=h['time_s'][:];line=np.flatnonzero((abs(xyz[:,1]-.25)<1e-12)&(abs(xyz[:,2]-.003175)<1e-12))
            for fc in (150000,200000,250000,300000):
                L=exclusion_margin(np.linspace(.5,1.5,11)*fc,epsilon=np.e**-1)['worst']['decay_length_m']
                ids=line[(xyz[line,0]>=.265+2*L)&(xyz[line,0]<=.3465-2*L)];ids=ids[np.argsort(xyz[ids,0])];x=xyz[ids,0];u=h[str(fc)]['displacement_m'][:,ids,:]
                win=MA.quiet_gap_window(t,MA.aperture_energy(t,u),taper_s=2/fc);w=MA.end_taper_window(t,win['end_s'],2/fc)
                U=np.fft.rfft(u*w[:,None,None],axis=0);f=np.fft.rfftfreq(len(t),t[1]-t[0]);bins=np.flatnonzero((f>=.8*fc)&(f<=1.2*fc))[::2]
                starts={}
                for j in bins:
                    MA.branch_basis=BASE;r=MA.fit_branches(x,U[j],float(f[j]),origins,cross_validate=False)
                    if len(r['k_rad_m'])==2:starts[j]=r['k_rad_m']
                for degree in (0,1,2):
                    MA.branch_basis=modulated(degree) if degree else BASE;fs=[];kS=[];kA=[];res=[]
                    for j,s in starts.items():
                        best=MA._varpro(x,U[j],[s],origins,2400.)[0][0];fs.append(float(f[j]));kS.append(float(best['k'][0]));kA.append(float(best['k'][1]));res.append(best['residual'])
                    MA.branch_basis=BASE
                    rows.append(dict(mesh=mesh,frequency_hz=fc,amplitude_degree=degree,bins=len(fs),median_residual=float(np.median(res)),S0=roughness(fs,kS),A0=roughness(fs,kA),frequencies_hz=fs,k_S0=kS,k_A0=kA))
                    print(mesh,fc,degree,round(rows[-1]['median_residual'],3),rows[-1]['S0'],rows[-1]['A0'],flush=True)
    (a.output/'overfit-investigation.json').write_text(json.dumps(dict(scope=__doc__,rows=rows,new_plate_steps=0,RunPod_operations=0),indent=1)+'\n')

if __name__=='__main__':main()
