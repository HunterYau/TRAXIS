"""Geometric Fourier/radial port screen on the ORIGINAL discrete PZT.

This is not a polar replacement mesh. Cross-harmonic blocks of the actual
condensed operator are retained and measured; they must not be set to zero
just because the physical footprint is circular.
"""
import numpy as np
from scipy.linalg import svd,cholesky,solve_triangular


def circular_trace_basis(model,indices,radial_degree=4,angular_order=4):
    n=len(model.body.points_m);physical=indices.allowed[indices.b];xy=model.body.points_m[physical%n,:2]
    axis=physical//n;r=np.linalg.norm(xy,axis=1);a=r.max();theta=np.arctan2(xy[:,1],xy[:,0]);t=r/a
    columns=[];orders=[]
    for m in range(angular_order+1):
        for j in range(radial_degree+1):
            # Coupled polar branches enforce Cartesian regularity at r=0:
            # (ur,utheta) ~ (r^(n-1) cos(n theta),-r^(n-1) sin(n theta))
            # or (r^(n+1) cos(n theta),r^(n+1) sin(n theta)).
            for power,sign in ([(2*m-1,-1),(2*m+1,1)] if m else [(1,1)]):
                radial=t**(power+2*j);normal=radial*np.cos(2*m*theta);tangent=sign*radial*np.sin(2*m*theta)
                columns.append(np.where(axis==0,np.cos(theta)*normal-np.sin(theta)*tangent,
                    np.where(axis==1,np.sin(theta)*normal+np.cos(theta)*tangent,0.)));orders.append(m)
            columns.append(np.where(axis==2,t**(2*j+2*m)*np.cos(2*m*theta),0.));orders.append(m)
    f=np.column_stack(columns);return f,np.array(orders)


def fourier_port_screen(model,indices,port,contact_fields):
    f,orders=circular_trace_basis(model,indices);w=indices.surface_mass
    # Independent whitening/orthogonalization within each harmonic group.
    pieces=[];labels=[];chol=cholesky(w,lower=True)
    for m in np.unique(orders):
        block=f[:,orders==m];u,s,_=svd(chol.T@block,full_matrices=False);rank=int(np.sum(s>s[0]*1e-11))
        q=solve_triangular(chol.T,u[:,:rank],lower=False);pieces.append(q);labels.extend([int(m)]*q.shape[1])
    f=np.column_stack(pieces);labels=np.array(labels);a=f.T@port.impedance@f;mass=f.T@w@f
    scale=1/np.sqrt(abs(a.diagonal()));scaled=scale[:,None]*a*scale[None,:]
    off=labels[:,None]!=labels[None,:]
    off_stiffness=float(np.linalg.norm(np.where(off,scaled,0.))/np.linalg.norm(scaled))
    off_mass=float(np.linalg.norm(np.where(off,mass,0.))/np.linalg.norm(mass))
    u,s,vh=svd(chol.T@f,full_matrices=False);rank=int(np.sum(s>s[0]*1e-11));q=solve_triangular(chol.T,u[:,:rank],lower=False)
    rows=[]
    for name,ub in contact_fields.items():
        fit=q@(q.T@w@ub);v=port.voltage@fit;vr=port.voltage@ub;force=port.impedance@ub
        rows.append(dict(mode=name,contact_mass_norm_error_percent=float(100*np.sqrt(((ub-fit).conj()@w@(ub-fit)).real/(ub.conj()@w@ub).real)),
            voltage_error_percent=float(100*abs(v-vr)/abs(vr)),
            physical_contact_force_error_percent=float(100*np.linalg.norm(port.impedance@(fit-ub))/np.linalg.norm(force))))
    return dict(physical_ports=len(w),geometric_basis_rank=rank,angular_orders=list(range(5)),radial_degree=4,
        cross_harmonic_energy_scaled_stiffness_relative=off_stiffness,cross_harmonic_mass_relative=off_mass,results=rows,
        production_fourier_decoupling_selected=False,scope='Nodal Fourier/radial trace restriction and discrete cross-harmonic screen; not a cylindrical defect solver')
