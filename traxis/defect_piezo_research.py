"""Small frequency-domain coupled PZT/recess reference, separate from production.

Full 3D Q2 electromechanics, exact interior-potential condensation, consistent
host/body mass and work-adjoint perfect surface ties. No LTS changes or fitting.
Convention exp(+i omega t); ideal voltage source and parallel RC receiver loads.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .defect_accuracy import surface_interpolation
from .spectral_piezoelectric import disk_mesh,assemble,element_matrices


@dataclass
class ResearchPiezo:
    mesh: object
    stiffness: np.ndarray
    scalar_mass: object
    g: np.ndarray
    capacitance_f: float
    psi: np.ndarray
    element_g: np.ndarray
    lower: np.ndarray
    free: np.ndarray
    material: object


def make_component(geometry,material,*,rings=1,sectors=8,layers=1,quadrature=6):
    if geometry.surface!='top' or geometry.poling_sign!=1 or geometry.in_plane_angle_rad!=0:
        raise ValueError('Reference currently requires +z poling, top mounting, zero material-axis rotation')
    if sectors%4 or sectors<4:
        raise ValueError('Sector count must be a positive multiple of four')
    mesh=disk_mesh(geometry,side_cells=sectors//4,radial_cells=rings,layers=layers,order=2)
    n=len(mesh.points_m)
    if n>500:
        raise MemoryError('Dense electrostatic reference restricted to 500 scalar PZT nodes')
    a=assemble(mesh,material,quadrature_order=quadrature,max_workspace_mib=256)
    z=mesh.points_m[:,2]; lower=np.flatnonzero(abs(z-z.min())<1e-14); upper=np.flatnonzero(abs(z-z.max())<1e-14)
    inside=np.setdiff1d(np.arange(n),np.r_[lower,upper]); di=a.dielectric[inside][:,inside].tocsc(); factor=splu(di)
    psi=np.zeros(n); psi[upper]=1.; psi[inside]=-factor.solve(a.dielectric[inside]@psi)
    cap=float(psi@a.dielectric@psi); bi=a.coupling[:,inside].toarray()
    k=a.stiffness.toarray()+bi@factor.solve(bi.T)
    g=np.asarray(a.coupling@psi); eg=[]
    for ids in mesh.hexahedra:
        b=element_matrices(mesh.points_m[ids],material,2,quadrature)[2]
        eg.append(b@psi[ids])
    if cap<=0 or not np.isfinite(k).all():
        raise ArithmeticError('Invalid condensed electromechanical component')
    return ResearchPiezo(mesh,k,a.mass[:n,:n].tocsr(),g,cap,psi,np.asarray(eg),lower,
        np.setdiff1d(np.arange(n),lower),material)


def charge_diagnostics(component,displacement):
    """Strain/element charge partition; free electrode charge is C*V-g^T*u.

    The nodal partition g_i*u_i is intentionally NOT a physical cancellation
    measure: changing the rigid displacement origin can alter its unsigned sum.
    """
    n=len(component.mesh.points_m); u=np.asarray(displacement).reshape(3,n)
    contributions=np.array([np.concatenate([u[c,ids] for c in range(3)])@g
        for ids,g in zip(component.mesh.hexahedra,component.element_g)])
    net=component.g@u.ravel(); unsigned=float(np.sum(abs(contributions)))
    return dict(net_generated_charge_c=complex(net),element_charge_c=contributions,
        absolute_element_charge_sum_c=unsigned,
        element_cancellation_fraction=float(1-abs(net)/unsigned) if unsigned>0 else None,
        charge_reconstruction_absolute_error_c=float(abs(contributions.sum()-net)),
        charge_reconstruction_relative_error=float(abs(contributions.sum()-net)/max(unsigned,1e-300)))


class CoupledDefectReference:
    def __init__(self,host,component,centers_xy_m,*,surface='top',max_dofs=7000):
        if surface!='top':
            raise ValueError('Audit supports top-mounted +z-poled PZTs only; other orientations need explicit rotation')
        self.host,self.component=host,component
        self.centers=np.asarray(centers_xy_m,dtype=float)
        if self.centers.ndim!=2 or self.centers.shape[1]!=2 or not len(self.centers) or not np.isfinite(self.centers).all():
            raise ValueError('Finite physical centers are required')
        radius=np.max(np.linalg.norm(component.mesh.points_m[:,:2],axis=1))
        for i in range(len(self.centers)):
            if np.any(np.linalg.norm(self.centers[i+1:]-self.centers[i],axis=1)<2*radius):
                raise ValueError('Overlapping physical transducer bodies are not supported')
        ns=len(host.mesh.points_m); n=len(component.mesh.points_m); nf=len(component.free)
        self.ndof=3*ns+len(self.centers)*3*nf
        if self.ndof>min(max_dofs,7000):
            raise MemoryError('Coupled audit limited to 7000 mechanical DOFs')
        self.maps=[]; self.contact_maps=[]; self.interface_checks=[]
        k=sparse.block_diag([host.stiffness,sparse.csr_matrix((self.ndof-3*ns,)*2)],format='csr')
        m=sparse.block_diag([host.mass,sparse.csr_matrix((self.ndof-3*ns,)*2)],format='csr')
        body_mass=sparse.block_diag([component.scalar_mass]*3,format='csr')
        columns=[]
        for j,center in enumerate(self.centers):
            xy=component.mesh.points_m[component.lower,:2]+center
            contact=surface_interpolation(host.mesh,xy,surface)
            self.contact_maps.append(contact)
            rr=[];cc=[];vv=[]
            for c in range(3):
                coo=contact.tocoo();rr.extend(component.lower[coo.row]+c*n);cc.extend(coo.col+c*ns);vv.extend(coo.data)
                rr.extend(component.free+c*n);cc.extend(3*ns+j*3*nf+c*nf+np.arange(nf));vv.extend(np.ones(nf))
            t=sparse.coo_matrix((vv,(rr,cc)),shape=(3*n,self.ndof)).tocsr();self.maps.append(t)
            k=k+t.T@sparse.csr_matrix(component.stiffness)@t; m=m+t.T@body_mass@t
            columns.append(t.T@component.g)
            target=np.c_[xy,np.full(len(xy),host.mesh.plate.thickness_m)]
            rng=np.random.default_rng(21); u=rng.normal(size=ns);force=rng.normal(size=len(xy))
            self.interface_checks.append(dict(constant_error=float(np.max(abs(contact@np.ones(ns)-1))),
                affine_error_m=float(np.max(abs(contact@host.mesh.points_m-target))),
                work_relative_error=float(abs((contact@u)@force-u@(contact.T@force))/max(np.linalg.norm(u)*np.linalg.norm(force),1e-300)),
                force_resultant_error=float(abs(np.sum(contact.T@force)-np.sum(force))),
                first_moment_error=float(np.linalg.norm(host.mesh.points_m.T@(contact.T@force)-target.T@force))))
        self.k,self.m=k.tocsr(),m.tocsr(); self.g=np.stack(columns,axis=1)
        self.cap=np.full(len(columns),component.capacitance_f)

    def solve(self,frequency_hz,*,driven=None,loads=None,mechanical_rhs=None,prescribed=None,mass_damping_s1=0.):
        """Finite SMALL domain; harmonic boundaries reflect scattered waves.

        Lossless defaults. Optional damping is explicitly declared, not fitted.
        prescribed={DOF: complex displacement}; driven={port: volts};
        loads={port:(resistance_ohm_or_None,input_capacitance_f)}.
        """
        if frequency_hz<=0 or not math.isfinite(frequency_hz) or mass_damping_s1<0 or not math.isfinite(mass_damping_s1):
            raise ValueError('Finite positive frequency and nonnegative damping required')
        w=2*math.pi*frequency_hz; count=len(self.cap); driven={} if driven is None else dict(driven)
        if any(type(j) is not int or not 0<=j<count for j in driven):
            raise ValueError('Unknown electrode port')
        if not all(np.isfinite(v) for v in driven.values()):
            raise ValueError('Electrode voltages must be finite')
        loads={} if loads is None else loads; unknown=np.array([j for j in range(count) if j not in driven],dtype=int)
        if any(type(j) is not int or j not in unknown for j in loads):
            raise ValueError('Loads must name an undriven physical receiver port')
        rhs=np.zeros(self.ndof,complex) if mechanical_rhs is None else np.asarray(mechanical_rhs,dtype=complex).copy()
        if rhs.shape!=(self.ndof,) or not np.isfinite(rhs).all():
            raise ValueError('Mechanical RHS has wrong shape or nonfinite values')
        for j,v in driven.items():
            rhs-=self.g[:,j]*v
        a=(self.k+(-w*w+1j*w*mass_damping_s1)*self.m).astype(complex)
        diagonal=[]
        for j in unknown:
            resistance,capacitance=loads.get(j,(None,0.))
            if capacitance<0 or not math.isfinite(capacitance) or (resistance is not None and (resistance<=0 or not math.isfinite(resistance))):
                raise ValueError('Loads require positive R or None, and finite nonnegative capacitance')
            conductance=0. if resistance is None else 1/resistance
            diagonal.append(-(self.cap[j]+capacitance)+1j*conductance/w)
        # Electrode units are scaled symmetrically to avoid poor SI conditioning.
        scale=math.sqrt(float(np.median(self.k.diagonal()[self.k.diagonal()>0]))/float(np.median(self.cap)))
        ge=sparse.csc_matrix(self.g[:,unknown]*scale)
        matrix=sparse.bmat([[a,ge],[ge.T,sparse.diags(np.asarray(diagonal)*scale**2)]],format='csc') if len(unknown) else a.tocsc()
        b=np.r_[rhs,np.zeros(len(unknown),complex)]
        fixed=np.array(sorted((prescribed or {}).keys()),int);values=np.array([(prescribed or {})[i] for i in fixed],complex)
        if np.any(fixed<0) or np.any(fixed>=self.ndof) or not np.isfinite(values).all():
            raise ValueError('Invalid prescribed displacement')
        free=np.setdiff1d(np.arange(matrix.shape[0]),fixed); x=np.zeros(matrix.shape[0],complex);x[fixed]=values
        reduced=matrix[free][:,free]; target=b[free]-matrix[free][:,fixed]@values
        factor=splu(reduced,permc_spec='COLAMD');x[free]=factor.solve(target)
        voltage=np.zeros(count,complex)
        for j,v in driven.items():voltage[j]=v
        voltage[unknown]=scale*x[self.ndof:]
        u=x[:self.ndof]; residual=np.linalg.norm(reduced@x[free]-target)/max(np.linalg.norm(target),1e-300)
        return dict(displacement=u,voltage_v=voltage,generated_charge_c=self.g.T@u,
            free_electrode_charge_c=self.cap*voltage-self.g.T@u,
            residual=float(residual),stored_elastic_energy_j=float(np.vdot(u,self.k@u).real/4),
            kinetic_energy_j=float(w*w*np.vdot(u,self.m@u).real/4),
            factor_storage_bytes=int(sum(z.data.nbytes+z.indices.nbytes+z.indptr.nbytes for z in (factor.L,factor.U))))
