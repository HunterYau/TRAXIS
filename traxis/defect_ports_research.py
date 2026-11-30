"""Small 3D wave/finite-element port reference; no production/LTS changes.

Exact outgoing boundary of a DISCRETE semi-infinite uniform axial cell chain.
All cross-section modes, including evanescent modes, enter ordered QZ. The
transverse direction is periodic, so this is a periodic-defect array benchmark,
not an isolated defect in an unbounded plate. exp(+i omega t), FP64/complex128.
"""
from types import SimpleNamespace
import math
import numpy as np
from scipy import sparse
from scipy.linalg import solve,ordqz,eig
from scipy.sparse.linalg import splu
from .tensor_hex import line_rule
from .defect_accuracy import elastic_element,research_lamb_profile


def structured_cell(y_edges,z_edges,length_m,order=2):
    """One axial Qp cell, periodic in y; full consistent mechanics."""
    if order not in (2,3,4) or length_m<=0:
        raise ValueError('Component reference permits Q2/Q3/Q4 positive-length cells')
    y_edges,z_edges=np.asarray(y_edges),np.asarray(z_edges)
    if min(len(y_edges),len(z_edges))<2 or np.any(np.diff(y_edges)<=0) or np.any(np.diff(z_edges)<=0):
        raise ValueError('Ordered cross-section partitions required')
    p=order;g=(line_rule(p)[0]+1)/2
    axes=[g*length_m]
    for edges in (y_edges,z_edges):
        axes.append(np.r_[np.concatenate([a+(b-a)*g[:-1] for a,b in zip(edges[:-1],edges[1:])]),edges[-1]])
    points=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    shape=tuple(map(len,axes));elements=[]
    for j in range(len(y_edges)-1):
        for k in range(len(z_edges)-1):
            ii,jj,kk=np.meshgrid(np.arange(p+1),j*p+np.arange(p+1),k*p+np.arange(p+1),indexing='ij')
            elements.append(np.ravel_multi_index((ii,jj,kk),shape).ravel())
    elements=np.asarray(elements)
    mesh=SimpleNamespace(order=p,geometry_order=p,points_m=points,element_nodes=elements,
        geometry_points_m=points,geometry_elements=elements)
    ny,nz=shape[1:];nreduced=(p+1)*(ny-1)*nz
    ii,jj,kk=np.indices(shape);ids=((ii*(ny-1)+jj%(ny-1))*nz+kk).ravel()
    periodic=sparse.coo_matrix((np.ones(len(ids)),(np.arange(len(ids)),ids)),shape=(len(ids),nreduced)).tocsr()
    return mesh,periodic,axes


class WaveguideCell:
    def __init__(self,y_edges,z_edges,length_m,material,*,order=2,quadrature=8):
        self.mesh,periodic,self.axes=structured_cell(y_edges,z_edges,length_m,order)
        self.length_m,self.material,self.order=length_m,material,order
        ns=len(self.mesh.points_m);n=periodic.shape[1];nface=n//(order+1)
        if 3*n>2400:raise MemoryError('Waveguide reference limited to 2400 cell DOFs')
        k=np.zeros((3*ns,3*ns));m=np.zeros_like(k)
        for e,ids in enumerate(self.mesh.element_nodes):
            ke,me,_=elastic_element(self.mesh,e,material,quadrature)
            vd=np.concatenate([ids+c*ns for c in range(3)])
            k[np.ix_(vd,vd)]+=ke;m[np.ix_(vd,vd)]+=np.kron(np.eye(3),me)
        q=sparse.block_diag([periodic]*3,format='csr')
        self.k=np.asarray(q.T@(k@q));self.m=np.asarray(q.T@(m@q))
        left=np.concatenate([np.arange(nface)+c*n for c in range(3)])
        right=np.concatenate([order*nface+np.arange(nface)+c*n for c in range(3)])
        self.ends=np.r_[left,right];self.inside=np.setdiff1d(np.arange(3*n),self.ends)
        self.nface=3*nface
        self.yz=np.stack(np.meshgrid(self.axes[1][:-1],self.axes[2],indexing='ij'),axis=-1).reshape(-1,2)
        # Sum over all axial DOFs: exact cross-section mass when constant in x.
        embed=np.zeros((3*n,3*nface))
        for c in range(3):
            for i in range(order+1):embed[c*n+i*nface:c*n+(i+1)*nface,c*nface:(c+1)*nface]=np.eye(nface)
        self.cross_mass=embed.T@self.m@embed/length_m
        self._ports={}

    def condensed(self,frequency_hz,absorption=1e-8):
        if frequency_hz<=0 or not 0<absorption<.01:raise ValueError('Positive frequency and small limiting absorption required')
        w=2*np.pi*frequency_hz*(1-1j*absorption);d=self.k-w*w*self.m;b=self.ends;i=self.inside
        return d[np.ix_(b,b)]-d[np.ix_(b,i)]@solve(d[np.ix_(i,i)],d[np.ix_(i,b)],assume_a='sym')

    def ports(self,frequency_hz,absorption=1e-8):
        key=(float(frequency_hz),float(absorption))
        if key in self._ports:return self._ports[key]
        s=self.condensed(frequency_hz,absorption);n=self.nface
        result=OutgoingPort(s,self,frequency_hz),OutgoingPort(s[np.ix_(np.r_[np.arange(n,2*n),np.arange(n)],np.r_[np.arange(n,2*n),np.arange(n)])],self,frequency_hz,direction=-1)
        self._ports[key]=result
        return result


class OutgoingPort:
    def __init__(self,s,cell,frequency_hz,direction=1):
        n=len(s)//2;ll,lr,rl,rr=s[:n,:n],s[:n,n:],s[n:,:n],s[n:,n:]
        zero=np.zeros((n,n));eye=np.eye(n)
        # Normalize the polynomial's physical stiffness units before adding
        # dimensionless identity blocks. This is exact row equilibration.
        scale=float(np.linalg.norm(s,ord=np.inf))
        aa=np.block([[-(ll+rr)/scale,-rl/scale],[eye,zero]])
        bb=np.block([[lr/scale,zero],[zero,eye]])
        _,_,alpha,beta,_,z=ordqz(aa,bb,sort='iuc',output='complex',check_finite=True)
        stable=abs(alpha)<abs(beta)
        if stable.sum()!=n or not stable[:n].all():
            raise ArithmeticError('Outgoing invariant subspace has the wrong dimension')
        self.subspace_condition=float(np.linalg.cond(z[n:,:n]))
        if self.subspace_condition>1e12:raise ArithmeticError('Ill-conditioned outgoing subspace')
        self.f=solve(z[n:,:n].T,z[:n,:n].T).T
        self.z=ll+lr@self.f;self.cell,self.frequency_hz=cell,frequency_hz
        self.direction=direction
        self.s=s
        recurrence=rl+(ll+rr)@self.f+lr@self.f@self.f
        self.recurrence_relative=float(np.linalg.norm(recurrence)/max(np.linalg.norm(s),1e-300))
        self.symmetry_relative=float(np.linalg.norm(self.z-self.z.T)/np.linalg.norm(self.z))
        self.flux=(self.z-self.z.conj().T)/(2j)
        self.minimum_flux_eigenvalue=float(np.linalg.eigvalsh(self.flux).min())
        if self.recurrence_relative>1e-7 or self.symmetry_relative>1e-7:
            raise ArithmeticError('Outgoing impedance fails polynomial or reciprocity identity')
        self.multipliers,self.modes=eig(self.f)

    def power(self,u):
        return float(np.pi*self.frequency_hz*np.vdot(u,self.flux@u).real)

    def fundamental(self,mode):
        yz=self.cell.yz;f=self.frequency_hz;mat=self.cell.material
        if mode=='SH0':
            profile=np.zeros((3,len(yz)),complex);profile[1]=1.;k=2*np.pi*f/mat.bulk_speeds_m_s[1]
        else:
            p=research_lamb_profile(f,self.cell.axes[2][-1],mode,mat)
            profile=p.fields(yz[:,1]-self.cell.axes[2][-1]/2)[0].conj();k=p.wavenumber_rad_m
            if self.direction<0:profile=profile.conj()
        target=profile.ravel();mass=self.cell.cross_mass
        candidates=np.flatnonzero(abs(abs(self.multipliers)-1)<1e-3)
        overlaps=[]
        for j in candidates:
            u=self.modes[:,j]
            overlaps.append(abs(np.vdot(target,mass@u))**2/float(np.vdot(target,mass@target).real*np.vdot(u,mass@u).real))
        if not overlaps:raise ArithmeticError('No propagating mode candidates')
        index=int(candidates[np.argmax(overlaps)]);u=self.modes[:,index];lam=self.multipliers[index]
        # Fix phase and amplitude by the analytic overlap, never by receiver data.
        u=u*np.exp(-1j*np.angle(np.vdot(target,mass@u)));u*=1e-9/np.max(abs(u))
        n=len(u);incoming_force=self.s[n:,n:]@u+self.s[n:,:n]@u/lam
        pin=float(-np.pi*f*np.imag(np.vdot(u,incoming_force)))
        if max(overlaps)<.8 or pin<=0:
            raise ArithmeticError('Fundamental mode identification/positive incident power failed')
        return dict(mode=mode,index=index,trace=u,multiplier=lam,force=incoming_force,power_w=pin,
            overlap=float(max(overlaps)),k_rad_m=float(-np.angle(lam)/self.cell.length_m),
            analytical_k_rad_m=k,wavenumber_relative_percent=float(100*abs(-np.angle(lam)/self.cell.length_m-k)/k))

    def decompose(self,trace):
        """Complete discrete boundary expansion; no propagating-mode truncation."""
        coefficients=solve(self.modes,trace)
        reconstructed=self.modes@coefficients
        wave_k=1j*np.log(self.multipliers.astype(complex))/self.cell.length_m
        individual=np.array([self.power(self.modes[:,j]*coefficients[j]) for j in range(len(coefficients))])
        propagating=abs(abs(self.multipliers)-1)<1e-3
        return dict(coefficients=coefficients,multipliers=self.multipliers,k_rad_m=wave_k,
            propagating=propagating,individual_power_w=individual,
            total_power_w=self.power(trace),summed_propagating_power_w=float(individual[propagating].sum()),
            reconstruction_relative=float(np.linalg.norm(reconstructed-trace)/max(np.linalg.norm(trace),1e-300)),
            evanescent_boundary_norm=float(np.linalg.norm(self.modes[:,~propagating]@coefficients[~propagating])),
            total_boundary_norm=float(np.linalg.norm(trace)))


def periodic_mechanics(model):
    """Exact y-periodic constraint, preserving every physical PZT body."""
    mesh=model.host.mesh;ns=len(mesh.points_m);width=mesh.plate.height_m
    points=mesh.points_m;lookup={};ids=[]
    for x,y,z in points:
        key=tuple(np.round([x,0. if abs(y-width)<1e-12 else y,z],13))
        if key not in lookup:lookup[key]=len(lookup)
        ids.append(lookup[key])
    scalar=sparse.coo_matrix((np.ones(ns),(np.arange(ns),ids)),shape=(ns,len(lookup))).tocsr()
    host=sparse.block_diag([scalar]*3,format='csr');extra=model.ndof-3*ns
    q=sparse.block_diag([host,sparse.eye(extra)],format='csr')
    return q,scalar


class OpenCoupledPatch:
    def __init__(self,model,cell):
        self.model,self.cell=model,cell;self.q,scalar=periodic_mechanics(model)
        self.k=(self.q.T@model.k@self.q).tocsc();self.m=(self.q.T@model.m@self.q).tocsc();self.g=self.q.T@model.g
        mesh=model.host.mesh;ns=len(mesh.points_m);nr=scalar.shape[1];self.boundary=[]
        for x in (0.,mesh.plate.width_m):
            dofs=[]
            for c in range(3):
                for y,z in cell.yz:
                    dist=np.linalg.norm(mesh.points_m-[x,y,z],axis=1);i=int(dist.argmin())
                    if dist[i]>1e-12:raise ValueError('Port and patch cross-section discretizations differ')
                    dofs.append(scalar.indices[scalar.indptr[i]]+c*nr)
            self.boundary.append(np.asarray(dofs))

    def solve(self,frequency_hz,*,incident=None,incident_side='left',driven=None,loads=None,absorption=1e-8):
        """incident='S0'/'A0'/'SH0' enters from the left; or 1-V PZT drive."""
        if not np.isfinite(frequency_hz) or frequency_hz<=0:raise ValueError('Finite positive frequency required')
        driven={} if driven is None else dict(driven);loads={} if loads is None else dict(loads)
        count=len(self.model.cap)
        if any(type(j) is not int or not 0<=j<count or not np.isfinite(v) for j,v in driven.items()):
            raise ValueError('Invalid driven electrode')
        if any(type(j) is not int or not 0<=j<count or j in driven for j in loads):raise ValueError('Invalid receiver electrode')
        for resistance,capacitance in loads.values():
            if not np.isfinite(capacitance) or capacitance<0 or (resistance is not None and (not np.isfinite(resistance) or resistance<=0)):
                raise ValueError('Passive RC values required')
        right,left=self.cell.ports(frequency_hz,absorption);w=2*np.pi*frequency_hz;n=self.k.shape[0]
        rows=[];cols=[];data=[]
        for ids,port in zip(self.boundary,(left,right)):
            rows.extend(np.repeat(ids,len(ids)));cols.extend(np.tile(ids,len(ids)));data.extend(port.z.ravel())
        boundary=sparse.coo_matrix((data,(rows,cols)),shape=(n,n)).tocsc()
        dynamic=(self.k-w*w*self.m+boundary).tocsc();rhs=np.zeros(n,complex);inc=None
        if incident_side not in ('left','right'):raise ValueError('Incident side must be left or right')
        side=0 if incident_side=='left' else 1;outgoing=(left,right)
        if incident:
            inc=(right if side==0 else left).fundamental(incident)
            rhs[self.boundary[side]]+=outgoing[side].z@inc['trace']-inc['force']
        unknown=[j for j in range(count) if j not in driven]
        for j,v in driven.items():rhs-=self.g[:,j]*v
        scale=math.sqrt(float(np.median(self.k.diagonal()))/float(np.median(self.model.cap))) if count else 1.
        diagonal=[]
        for j in unknown:
            r,c=loads.get(j,(None,0.));diagonal.append(-self.model.cap[j]-c+(0 if r is None else 1j/(w*r)))
        ge=sparse.csc_matrix(self.g[:,unknown]*scale)
        matrix=sparse.bmat([[dynamic,ge],[ge.T,sparse.diags(np.asarray(diagonal)*scale**2)]],format='csc') if unknown else dynamic
        b=np.r_[rhs,np.zeros(len(unknown),complex)];factor=splu(matrix);solution=factor.solve(b)
        u=solution[:n];voltage=np.zeros(count,complex);voltage[unknown]=solution[n:]*scale
        for j,v in driven.items():voltage[j]=v
        reflected=u[self.boundary[side]]-(inc['trace'] if inc is not None else 0.)
        transmitted=u[self.boundary[1-side]];pl,pr=outgoing[side].power(reflected),outgoing[1-side].power(transmitted)
        power_input=inc['power_w'] if inc is not None else 0.
        charge=self.model.cap*voltage-self.g.T@u
        source_power=float(.5*np.real(np.sum(np.conj(voltage[list(driven)])*1j*w*charge[list(driven)])))
        load_power=sum(.5*abs(voltage[j])**2/r for j,(r,c) in loads.items() if r is not None)
        denominator=max(power_input+source_power,1e-30)
        return dict(displacement=self.q@u,periodic_displacement=u,voltage_v=voltage,free_electrode_charge_c=charge,
            incident_mode=inc,power_incident_w=power_input,power_source_w=source_power,power_load_w=float(load_power),
            power_reflected_w=pl,power_transmitted_w=pr,
            reflected_fraction=pl/power_input if inc is not None else None,
            transmitted_fraction=pr/power_input if inc is not None else None,
            power_balance_relative=float(abs(power_input+source_power-pl-pr-load_power)/denominator),
            reflected=outgoing[side].decompose(reflected),transmitted=outgoing[1-side].decompose(transmitted),
            residual=float(np.linalg.norm(matrix@solution-b)/max(np.linalg.norm(b),1e-300)),
            port_reports=[dict(recurrence_relative=p.recurrence_relative,symmetry_relative=p.symmetry_relative,
                minimum_flux_eigenvalue=p.minimum_flux_eigenvalue,subspace_condition=p.subspace_condition) for p in (left,right)])
