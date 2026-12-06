"""Opt-in multi-transducer defective-plate electromechanical operator.

The original mapped Q2/Gauss forms, consistent mass, full interior potentials,
interface interpolation and electrode equations are retained. Every physical
PZT contributes mechanical stiffness/inertia, including undriven receivers.
No plate is constructed by importing this module. Existing runners/defaults
are untouched; full-domain time certification is a separate requirement.
"""
import time
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .defect_extruded_optimization import ExtrudedOperators,SeparatedDielectric,ConsistentRegionMass,solve_real_factor
from .defect_component_optimized import isotropic_tensor
from .defect_mass_leaf_research import LeafCondensedMass
from .grouped_component_mass_research import group_leaf_inverses
from .local_time import polyphase_reconstruct,lf2_step


class UnifiedDefectivePlate:
    def __init__(self,host_mesh,body_mesh,host_material,pzt_material,centers_xy_m,*,fixed=(),contacts=None,driven_ports=(),quadrature=6,max_dofs=104000,allow_unqualified_contact=False):
        tick=time.perf_counter();centers=np.asarray(centers_xy_m,dtype=float)
        if centers.ndim!=2 or centers.shape[1]!=2 or not 1<=len(centers)<=16 or not np.isfinite(centers).all():raise ValueError('One to sixteen finite transducer centers required')
        nh=len(host_mesh.points_m);nb=len(body_mesh.points_m);z=body_mesh.points_m[:,2]
        radius=np.linalg.norm(body_mesh.points_m[:,:2],axis=1).max()
        if any(np.any(np.linalg.norm(centers[j+1:]-center,axis=1)<2*radius-1e-13) for j,center in enumerate(centers)):
            raise ValueError('Overlapping transducer bodies are not supported')
        lower=np.flatnonzero(abs(z-z.min())<1e-14);free=np.setdiff1d(np.arange(nb),lower);nf=len(free)
        n=3*nh+len(centers)*3*nf
        if n>max_dofs:raise MemoryError('Explicit coupled assembly DOF budget exceeded')
        self.host_mesh=host_mesh;self.body_mesh=body_mesh;self.host_material=host_material;self.pzt_material=pzt_material
        host=ExtrudedOperators(host_mesh,quadrature=quadrature);body=ExtrudedOperators(body_mesh,quadrature=quadrature)
        hmap=sparse.hstack([sparse.eye(3*nh),sparse.csr_matrix((3*nh,n-3*nh))],format='csr');maps=[];checks=[]
        from .defect_accuracy import surface_interpolation
        for j,center in enumerate(centers):
            contact=surface_interpolation(host_mesh,body_mesh.points_m[lower,:2]+center,'top') if contacts is None else sparse.csr_matrix(contacts[j])
            if contact.shape!=(len(lower),nh):raise ValueError('Contact trace shape does not match physical meshes')
            constant=float(np.max(abs(contact@np.ones(nh)-1.)))
            target=body_mesh.points_m[lower,:2]+center;affine=float(np.max(abs(contact@host_mesh.points_m[:,:2]-target)))
            if constant>2e-11 or affine>2e-11:raise ValueError('Contact fails constant/affine trace checks')
            shared=bool(np.all(np.diff(contact.indptr)==1) and np.max(abs(contact.data-1.))<2e-12)
            if contacts is None and not shared and not allow_unqualified_contact:
                raise ValueError('Non-nested automatic contact is an unqualified reference: supply verified maps or explicitly enable component-only comparison')
            rr=[];cc=[];vv=[];coo=contact.tocoo()
            for axis in range(3):
                rr.extend(lower[coo.row]+axis*nb);cc.extend(coo.col+axis*nh);vv.extend(coo.data)
                rr.extend(free+axis*nb);cc.extend(3*nh+j*3*nf+axis*nf+np.arange(nf));vv.extend(np.ones(nf))
            maps.append(sparse.coo_matrix((vv,(rr,cc)),shape=(3*nb,n)).tocsr())
            checks.append(dict(constant_error=constant,affine_error_m=affine,work_conservation='Exact transpose of the same contact map',
                shared_nodal_trace=shared,interface_accuracy_qualified=shared,provided_map=contacts is not None))
        components=np.r_[np.repeat(np.arange(3),nh),np.tile(np.repeat(np.arange(3),nf),len(centers))]
        fixed=np.asarray(fixed,dtype=int)
        if np.any(fixed<0) or np.any(fixed>=n):raise ValueError('Invalid explicitly prescribed mechanical coordinates')
        keep=np.setdiff1d(np.arange(n),fixed);self.free=keep;self.physical_dofs=n
        self._initialize(host,body,hmap[:,keep],[t[:,keep] for t in maps],components[keep],host_material,pzt_material,driven_ports)
        self.report.update(assembly_s=time.perf_counter()-tick,contact_checks=checks,physical_transducers=len(maps),
            production_defaults_changed=False,full_plate_qualified=False,complete_pzt_mechanical_backreaction=True)

    @classmethod
    def from_component(cls,model,*,driven_ports=()):
        """Use existing frozen contact/constraints verbatim, without remapping."""
        out=cls.__new__(cls);fixed=model.boundary_indices()[-1];keep=np.setdiff1d(np.arange(model.nd),fixed)
        out.free=keep;out.physical_dofs=model.nd;out.host_mesh=model.host;out.body_mesh=model.body
        out.host_material=model.host_material;out.pzt_material=model.pzt_material
        out._initialize(model.host_tensor,model.body_tensor,model.hmap[:,keep],[model.t[:,keep]],model.components[keep],
                        model.host_material,model.pzt_material,driven_ports)
        out.report.update(source='Original frozen component maps and constraints, unchanged',physical_transducers=1,full_plate_qualified=False)
        return out

    def _initialize(self,host,body,hmap,maps,components,hm,pm,driven_ports,*,mass_factory=None,group_factory=None):
        tick=time.perf_counter();self.host_tensor=host;self.body_tensor=body;self.hmap=hmap;self.maps=maps;self.components=components;self.n=hmap.shape[1]
        c,e,eps=pm.stress_charge
        if any(np.iscomplexobj(a) for a in (c,e,eps)):raise ValueError('The exact lossless reference requires real material tensors; loss models must use their retained implementation')
        ha=host.assemble(isotropic_tensor(hm),np.zeros((3,6)),np.zeros((3,3)),hm.density_kg_m3)
        pa=body.assemble(c,e,eps,pm.density_kg_m3);nb=body.n;z=body.mesh.points_m[:,2]
        bottom=np.flatnonzero(abs(z-z.min())<1e-14);top=np.flatnonzero(abs(z-z.max())<1e-14)
        self.inside=np.setdiff1d(np.arange(nb),np.r_[bottom,top]);di=pa.dielectric[self.inside][:,self.inside].tocsc()
        self.local_dielectric_factor=splu(di)
        psi=np.zeros(nb);psi[top]=1.;psi[self.inside]=-self.local_dielectric_factor.solve(pa.dielectric[self.inside]@psi)
        self.psi=psi;self.cap=np.full(len(maps),float(psi@pa.dielectric@psi))
        if not np.isfinite(self.cap).all() or np.any(self.cap<=0):raise ArithmeticError('Non-positive physical electrode capacitance')
        self.k=(hmap.T@ha.stiffness@hmap).tocsr();self.m=(hmap.T@ha.mass@hmap).tocsr()
        bs=[];gs=[]
        for t in maps:
            self.k+=t.T@pa.stiffness@t;self.m+=t.T@pa.mass@t
            bs.append(t.T@pa.coupling[:,self.inside]);gs.append(t.T@(pa.coupling@psi))
        self.bi=sparse.hstack(bs,format='csr');self.di=sparse.block_diag([di]*len(maps),format='csc');self.g=sparse.csc_matrix(np.column_stack(gs))
        eligible=len(body.regions)==1 and not np.any(eps[:2,2]) and not np.any(eps[2,:2])
        self.electrical=SeparatedDielectric(body,eps) if eligible else None
        if self.electrical is not None and not np.array_equal(self.electrical.inside,self.inside):raise ArithmeticError('Electrical grouping ordering differs')
        self.driven=tuple(sorted(set(driven_ports)))
        if any(type(j) is not int or not 0<=j<len(maps) for j in self.driven):raise ValueError('Invalid driven port')
        self.receivers=np.setdiff1d(np.arange(len(maps)),self.driven);self.columns=[];self.mass=[]
        for axis in range(3):
            cols=np.flatnonzero(components==axis);self.columns.append(cols)
            inputs=[(host,hm.density_kg_m3,hmap[axis*host.n:(axis+1)*host.n][:,cols])]
            inputs.extend((body,pm.density_kg_m3,t[axis*nb:(axis+1)*nb][:,cols]) for t in maps)
            filtered=[]
            for op,rho,mapping in inputs:
                valid=np.asarray(abs(mapping).sum(axis=1)).ravel()>1e-14;regions=[]
                for region in op.regions:
                    keep=valid[region.grid].all(axis=1)
                    if np.any(valid[region.grid].any(axis=1)!=keep):raise ValueError('Exact regional mass requires column-aligned constraints')
                    if keep.any():regions.append(SimpleNamespace(grid=region.grid[keep],nx=int(keep.sum()),line=region.line,
                        planar=tuple(tuple(a[keep][:,keep] for a in row) for row in region.planar)))
                filtered.append((SimpleNamespace(n=op.n,regions=regions),rho,mapping))
            self.mass.append(LeafCondensedMass(ConsistentRegionMass(filtered,len(cols))) if mass_factory is None else mass_factory(filtered,len(cols)))
        self.grouped_mass=(group_factory or group_leaf_inverses)(self.mass,self.columns,self.n);self.device=None
        self.report=dict(mechanical_dofs=self.n,electrical_ports=len(maps),full_electrical_interior_dofs=self.bi.shape[1],
            preprocessing_s=time.perf_counter()-tick,full_consistent_mass=True,quadrature=host.quadrature,
            sparse_pzt=True,electrical_batching='Identical PZT factors, one RHS per physical body',exact_leaf_mass=True,
            cartesian_mass_batching=True,fp64=True,driven_ports=self.driven,receiver_ports=self.receivers.tolist())
        self.report['electrical_backend']='exact separated' if self.electrical is not None else 'exact full sparse interior LU'

    def electric_solve(self,b):
        b=np.asarray(b);one=b.ndim==1
        if one:b=b[:,None]
        ne=len(self.inside);count=len(self.maps);nrhs=b.shape[1]
        packed=b.reshape(count,ne,nrhs).transpose(1,0,2).reshape(ne,count*nrhs)
        solved=self.electrical.solve(packed) if self.electrical is not None else solve_real_factor(self.local_dielectric_factor,packed)
        result=solved.reshape(ne,count,nrhs).transpose(1,0,2).reshape(ne*count,nrhs)
        return result[:,0] if one else result

    def stiffness(self,x):
        y=self.k@x+self.bi@self.electric_solve(self.bi.T@x);g=self.g[:,self.receivers]
        v=np.asarray(g.T@x)
        if x.ndim==1:v=v/self.cap[self.receivers]
        else:v=v/self.cap[self.receivers,None]
        return y+g@v

    def action(self,x):return self.grouped_mass.solve(self.stiffness(x))

    def drive_force(self,volts):
        volts=np.asarray(volts,dtype=float)
        if volts.shape!=(len(self.maps),) or not np.isfinite(volts).all():raise ValueError('All physical electrode drive values required')
        if np.any(volts[self.receivers]!=0):raise ValueError('Receiver electrode cannot be silently prescribed')
        return -np.asarray(self.g@volts)

    def voltage(self,u,drive=None):
        v=np.asarray(self.g.T@u)/self.cap
        if self.driven:
            if drive is None:raise ValueError('Actual driven voltages required')
            v[list(self.driven)]=np.asarray(drive)[list(self.driven)]
        return v

    def harmonic(self,frequency,driven=None,mechanical_force=None):
        driven={} if driven is None else dict(driven);nr=len(self.maps);unknown=np.setdiff1d(np.arange(nr),list(driven))
        if frequency<=0 or not np.isfinite(frequency) or any(type(j) is not int or not 0<=j<nr for j in driven):raise ValueError('Invalid harmonic port specification')
        force=np.zeros(self.n,complex) if mechanical_force is None else np.asarray(mechanical_force,dtype=complex).copy()
        if force.shape!=(self.n,) or not np.isfinite(force).all() or not all(np.isfinite(z) for z in driven.values()):raise ValueError('Finite drive/force required')
        for j,v in driven.items():force-=self.g[:,j].toarray()[:,0]*v
        sm=1/np.sqrt(self.k.diagonal());se=1/np.sqrt(self.di.diagonal());sv=1/np.sqrt(self.cap[unknown]);S=sparse.diags(sm)
        b=S@self.bi@sparse.diags(se);g=S@self.g[:,unknown]@sparse.diags(sv)
        a=sparse.bmat([[S@(self.k-(2*np.pi*frequency)**2*self.m)@S,b,g],
            [b.T,-sparse.diags(se)@self.di@sparse.diags(se),sparse.csc_matrix((len(se),len(sv)))],
            [g.T,sparse.csc_matrix((len(sv),len(se))),-sparse.eye(len(sv))]],format='csc')
        rhs=np.r_[sm*force,np.zeros(len(se)+len(sv))];tick=time.perf_counter();fac=splu(a,permc_spec='MMD_AT_PLUS_A')
        sol=solve_real_factor(fac,rhs);res=float(np.linalg.norm(a@sol-rhs)/max(np.linalg.norm(rhs),1e-300))
        if res>1e-9:raise ArithmeticError('Original balanced port residual threshold failed')
        u=sm*sol[:self.n];v=np.zeros(nr,complex)
        for j,value in driven.items():v[j]=value
        v[unknown]=sv*sol[self.n+len(se):]
        return dict(displacement=u,voltage_v=v,free_electrode_charge_c=self.cap*v-self.g.T@u,residual=res,solve_s=time.perf_counter()-tick)

    def device_operator(self,*,native=True):
        if self.device is not None and self.device.closed:self.device=None
        if self.device is not None and self.device.native!=native:raise ValueError('Close the existing GPU owner before switching native/fallback backend')
        if self.device is None:
            from .gpu_defect_plate_unified import DeviceUnifiedDefectivePlate
            self.device=DeviceUnifiedDefectivePlate(self,native=native)
        return self.device

    broadband_reconstruct=staticmethod(polyphase_reconstruct)

    def component_trace(self,source,dt,steps):
        """Complete physical multi-PZT voltages; original global-fine LF2 only."""
        if self.n>1800 or not 1<=steps<=10000:raise ValueError('Small coupled regression only; no plate time launch')
        from scipy.linalg import eigvalsh
        k=self.stiffness(np.eye(self.n));values=eigvalsh((k+k.T)/2,self.m.toarray())
        if values[0]<-1e-9*values[-1] or dt<=0 or dt*dt*values[-1]>=4:raise ArithmeticError('Component LF2 stability failed')
        old=np.zeros(self.n);u=old.copy();result=np.zeros((steps+1,len(self.maps)));fine=np.ones(self.n,bool)
        drives=np.asarray([source(j*dt) for j in range(steps+1)])
        if drives.shape!=(steps+1,len(self.maps)) or np.iscomplexobj(drives) or not np.isfinite(drives).all() or np.any(drives[:,self.receivers]!=0):
            raise ValueError('Real finite prescribed signals for driven electrodes only are required')
        result[0]=self.voltage(u,drives[0])
        # Same recurrence, with a vector-valued physical electrode source.
        drive=np.column_stack([self.grouped_mass.solve(self.drive_force(np.eye(len(self.maps))[j])) if j in self.driven else np.zeros(self.n) for j in range(len(self.maps))])
        for j in range(steps):
            v=drives[j];force=drive@v
            new=lf2_step(old,u,dt,1,self.action,lambda x:self.action(x*fine),fine,force,lambda _:1.,j*dt)
            old,u=u,new;result[j+1]=self.voltage(u,drives[j+1])
        return result

    def close(self):
        if self.device is not None:self.device.close();self.device=None
