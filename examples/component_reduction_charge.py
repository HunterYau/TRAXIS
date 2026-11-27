"""Independent small-component electrical equilibrium and charge check."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse
import json
from pathlib import Path
import numpy as np
import psutil
from scipy.linalg import solve
from scipy.sparse.linalg import splu
from traxis.config import Material
from traxis.lamb_profiles import fundamental_profile
from traxis.pzt_component_research import body, CraigBampton


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if psutil.virtual_memory().available<2*2**30:
        raise MemoryError('Need 2 GiB component headroom')
    c=body(Path(__file__).resolve().parents[1],rings=2,sides=16)
    model=CraigBampton(c,24,inertia_degree=8,mass_attachment=True)
    D=c.assembly.dielectric
    B=c.assembly.coupling
    lu=splu(D[c.inside][:,c.inside].tocsc())
    upper=np.flatnonzero(abs(c.mesh.points_m[:,2]-c.mesh.points_m[:,2].max())<1e-14)
    rows=[]
    for f in range(50000,300001,50000):
        for mode in ('S0','A0'):
            wave=fundamental_profile(f,.001,mode,Material())
            motion=wave.fields(np.array([.0005]))[0][:,0]
            ub=(1e-9*motion[:,None]*np.exp(1j*wave.wavenumber_rad_m*c.mesh.points_m[c.lower,0])).ravel()
            A=c.Kopen-(2*np.pi*f)**2*c.M
            u=np.empty(len(A),complex)
            u[c.boundary]=ub
            u[c.interior]=solve(A[np.ix_(c.interior,c.interior)],-A[np.ix_(c.interior,c.boundary)]@ub,assume_a='sym')
            q,voltage,_=model.harmonic(f,ub)
            reduced_u=model.T@q
            responses=[]
            for displacement in (u,reduced_u):
                contributions=c.g*displacement
                net=contributions.sum()
                v=net/c.C
                phi=c.psi.astype(complex)*v
                rhs=np.asarray(B[:,c.inside].T@displacement)
                phi[c.inside]+=lu.solve(rhs.real)+1j*lu.solve(rhs.imag)
                residual=D@phi-B.T@displacement
                scale=max(np.linalg.norm(B.T@displacement),1e-300)
                responses.append(dict(net_charge_real_c=float(net.real),net_charge_imag_c=float(net.imag),
                    contribution_absolute_sum_c=float(abs(contributions).sum()),
                    nodal_cancellation_fraction=float(1-abs(net)/abs(contributions).sum()),
                    interior_electrical_residual_relative=float(np.linalg.norm(residual[c.inside])/scale),
                    electrode_open_charge_relative=float(abs(residual[upper].sum())/scale),
                    voltage_real_v=float(v.real),voltage_imag_v=float(v.imag)))
            rows.append(dict(frequency_hz=f,mode=mode,reference=responses[0],reduced=responses[1],
                reconstructed_charge_relative_error=float(abs(c.g@reduced_u-c.g@u)/abs(c.g@u)),
                reduced_voltage_reconstruction_relative=float(abs(voltage-c.g@reduced_u/c.C)/abs(voltage))))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(rows=rows,full_plate_simulations=0,
        qualification='Nodal algebraic g_i*u_i contributions, not a quadrature-local physical charge decomposition'),indent=2))


if __name__=='__main__':main()
