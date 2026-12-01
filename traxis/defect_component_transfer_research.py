"""Sparse port-equation audit of the existing coupled-defect formulation.

Separate SMALL harmonic reference only. Existing solvers, LTS and settings are
untouched. Ksc = KE + Bi Di^-1 Bi.T is represented by an exact sparse augmented
system, without constructing a dense condensed mechanical stiffness.
"""
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .pzt_contact_coupon_research import host_assembly,trace_values,mesh_from_patches
from .spectral_piezoelectric import assemble
from .defect_accuracy import research_lamb_profile,tensor_basis


def five_angular_mesh(patches,subdivisions,zknots,*,grading):
    """Independent Q2 continuation of the same atlas, limited to h<=5.

    The old mesher's h<=4 limit is preserved. This reference-only constructor
    permits the next angular convergence control with identical geometry.
    """
    if subdivisions not in (1,2,3,4,5):raise ValueError('Bounded angular reference only')
    z=np.asarray(zknots,float)
    if len(z)>8 or np.any(np.diff(z)<=0) or np.max(abs(patches))>.0030000001:raise ValueError('Bounded Q2 slab required')
    points=[];atlas=[];elements=[];planar={};cuts={};lookup={};nodes=np.array([-1.,0.,1.])
    for p,xy in enumerate(patches):
        if xy[:,:,0].max()<1e-13 or xy[:,:,1].max()<1e-13:continue
        if xy.min()<-1e-13:raise ValueError('A mirror plane must be a whole parent face')
        uc=np.asarray(grading['disk' if p<12 else 'outside']) if p>=4 else np.linspace(-1,1,subdivisions+1)
        vc=np.linspace(-1,1,subdivisions+1);cuts[p]=(uc,vc)
        controls=np.repeat(xy[:,:,None,:],3,axis=2).reshape(27,2)
        for i in range(len(uc)-1):
            for j in range(len(vc)-1):
                u=(uc[i]+uc[i+1])/2+nodes*(uc[i+1]-uc[i])/2
                v=(vc[j]+vc[j+1])/2+nodes*(vc[j+1]-vc[j])/2
                aa,bb=np.meshgrid(u,v,indexing='ij');shape=tensor_basis(2,np.c_[aa.ravel(),bb.ravel(),np.zeros(9)])[0]
                positions=(shape@controls).reshape(3,3,2)
                for k,(lo,hi) in enumerate(zip(z[:-1],z[1:])):
                    ids=[]
                    for a in range(3):
                        for b in range(3):
                            for c in range(3):
                                xyz=(*positions[a,b],(lo+hi)/2+nodes[c]*(hi-lo)/2);key=tuple(np.round(xyz,14))
                                if key not in lookup:lookup[key]=len(points);points.append(xyz);atlas.append((p,u[a],v[b]))
                                ids.append(lookup[key])
                    elements.append(ids)
                    if k==len(z)-2:planar[p,i,j]=len(elements)-1
    if 3*len(points)>36000 or len(elements)>1200:raise MemoryError('Q2 reference slab exceeds its allocation budget')
    points=np.array(points);elements=np.array(elements)
    return SimpleNamespace(points_m=points,geometry_points_m=points,element_nodes=elements,geometry_elements=elements,hexahedra=elements,
        order=2,geometry_order=2,atlas=np.array(atlas),planar=planar,patch_cuts=cuts,subdivisions=subdivisions,zknots=z,
        patch_count=len(patches),grading=grading,half_y=True,quarter_voltage=True)


def stacked_contact_mesh(patches,subdivisions,zknots,*,grading):
    """Bounded 6-mm reference: join unchanged Q2 meshes in the z direction.

    A real FP64 factorization makes bounded <=104k-DOF components feasible locally.
    Each slab uses the existing mesher within its original allocation limits.
    Full element ordering is restored to patch/i/j/z for exact existing atlas
    operations. Neither geometry, interpolation nor quadrature is approximated.
    """
    z=np.asarray(zknots,float)
    if len(z)-1>28 or np.max(abs(patches))>.0030000001 or z[0]!=0 or z[-1]>.0031750001:
        raise ValueError('Stacking is restricted to the bounded 6-mm component and <=28 layers')
    slabs=[five_angular_mesh(patches,subdivisions,z[i:min(i+6,len(z)-1)+1],grading=grading) if subdivisions==5 else
        mesh_from_patches(patches,subdivisions,z[i:min(i+6,len(z)-1)+1],grading=grading,
        half_y=True,quarter_voltage=True,max_vector_dofs=36000) for i in range(0,len(z)-1,6)]
    points=[];atlas=[];lookup={};maps=[]
    for mesh in slabs:
        mapping=[]
        for xyz,reference in zip(mesh.points_m,mesh.atlas):
            key=tuple(np.round(xyz,14))
            if key not in lookup:lookup[key]=len(points);points.append(xyz);atlas.append(reference)
            mapping.append(lookup[key])
        maps.append(np.array(mapping))
    elements=[];planar={}
    for key in slabs[0].planar:
        for mesh,mapping in zip(slabs,maps):
            nz=len(mesh.zknots)-1
            for k in range(nz):elements.append(mapping[mesh.element_nodes[mesh.planar[key]-(nz-1-k)]])
        planar[key]=len(elements)-1
    if 3*len(points)>94000 or len(elements)>3600:raise MemoryError('Stacked component exceeds 94k host DOFs / 3600 elements')
    result=SimpleNamespace(**vars(slabs[0]));result.points_m=np.array(points);result.geometry_points_m=result.points_m
    result.element_nodes=np.array(elements);result.geometry_elements=result.element_nodes;result.hexahedra=result.element_nodes
    result.atlas=np.array(atlas);result.planar=planar;result.zknots=z;result.stacked_component=True
    return result


def streamed_host_assembly(mesh,material,quadrature=6,batch_elements=192):
    """Exact sum of unchanged component element assemblies, bounded COO memory.

    Each batch uses the original strain-matrix/consistent-mass assembler and
    its memory guards. Only accumulation order differs. No lumping or dropped
    entries. This is restricted to the same small physical coupon.
    """
    if not getattr(mesh,'stacked_component',False) or not 1<=batch_elements<=256:raise ValueError('Bounded stacked component only')
    n=3*len(mesh.points_m);k=sparse.csr_matrix((n,n));m=sparse.csr_matrix((n,n));volume=0.
    for start in range(0,len(mesh.element_nodes),batch_elements):
        part=SimpleNamespace(**vars(mesh));ids=mesh.element_nodes[start:start+batch_elements]
        part.element_nodes=ids;part.geometry_elements=ids;part.hexahedra=ids
        result=host_assembly(part,material,quadrature)
        k=k+result.k;m=m+result.m;volume+=result.volume_m3
    return SimpleNamespace(k=k,m=m,volume_m3=volume)


def recessed_host(mesh,depth_m=0.):
    """Conforming backside recess on the existing r=0.8-mm disk partition.

    The circular wall and floor are exposed natural traction-free boundaries.
    Depth must coincide with an existing plane: paired intact/defect meshes
    otherwise have identical physical geometry, fields and quadrature.
    """
    if not np.isfinite(depth_m) or not 0<=depth_m<mesh.zknots[-1]:raise ValueError('Invalid recess depth')
    if min(abs(mesh.zknots-depth_m))>1e-13:raise ValueError('Defect floor must be an existing physical mesh plane')
    removed=[];nz=len(mesh.zknots)-1
    if depth_m:
        for (patch,i,j),top in mesh.planar.items():
            if patch>=12:continue
            for k in range(nz):
                if mesh.zknots[k+1]<=depth_m+1e-13:removed.append(top-(nz-1-k))
    active=np.setdiff1d(np.arange(len(mesh.element_nodes)),removed)
    used=np.unique(mesh.element_nodes[active]);node_map=np.full(len(mesh.points_m),-1,int);node_map[used]=np.arange(len(used))
    element_map=np.full(len(mesh.element_nodes),-1,int);element_map[active]=np.arange(len(active))
    points=mesh.points_m[used];elements=node_map[mesh.element_nodes[active]]
    result=SimpleNamespace(**vars(mesh));result.points_m=points;result.geometry_points_m=points
    result.element_nodes=elements;result.geometry_elements=elements;result.hexahedra=elements
    result.atlas=mesh.atlas[used];result.planar={k:int(element_map[e]) for k,e in mesh.planar.items()}
    result.defect_depth_m=float(depth_m);result.defect_radius_m=.0008
    result.plate=SimpleNamespace(thickness_m=float(mesh.zknots[-1]))
    result.boundary_faces=[('top',e,2,1) for e in result.planar.values()]
    return result


def _nested(first,second):
    """Every knot of first occurs in second, with the same patch geometry."""
    return all(all(np.all(np.min(abs(a[:,None]-b[None,:]),axis=1)<1e-13)
                   for a,b in zip(first.patch_cuts[p],second.patch_cuts[p])) for p in second.patch_cuts if p<12)


def coupled_maps(host,body,method='nested'):
    if method not in ('nested','legacy_nodal'):raise ValueError('Unknown separate coupling choice')
    if host.order!=body.order or host.order!=2:raise ValueError('This audit retains the Q2 formulation')
    if host.half_y!=body.half_y or host.quarter_voltage!=body.quarter_voltage:raise ValueError('Symmetry must match')
    nh,nb=len(host.points_m),len(body.points_m)
    lower=np.flatnonzero(abs(body.points_m[:,2]-body.zknots[0])<1e-14)
    free=np.setdiff1d(np.arange(nb),lower)
    host_master=method=='legacy_nodal' or _nested(host,body)
    if not host_master and not _nested(body,host):
        raise ValueError('Non-nested traces need a separately verified mortar/Nitsche formulation')
    if host_master:
        contact=trace_values(host,body.atlas[lower]);nf=len(free);nd=3*nh+3*nf
        coo=contact.tocoo();rr=[];cc=[];vv=[]
        for c in range(3):
            rr.extend(lower[coo.row]+c*nb);cc.extend(coo.col+c*nh);vv.extend(coo.data)
            rr.extend(free+c*nb);cc.extend(3*nh+c*nf+np.arange(nf));vv.extend(np.ones(nf))
        t=sparse.coo_matrix((vv,(rr,cc)),shape=(3*nb,nd)).tocsr()
        h=sparse.hstack([sparse.eye(3*nh),sparse.csr_matrix((3*nh,3*nf))],format='csr')
        xyz=np.vstack([np.tile(host.points_m,(3,1)),np.tile(body.points_m[free],(3,1))])
        components=np.r_[np.repeat(np.arange(3),nh),np.repeat(np.arange(3),nf)]
        orientation='PZT trace follows aluminum; original map formula'
    else:
        nn=host.order+1
        removed=np.unique(np.concatenate([host.element_nodes[e].reshape(nn,nn,nn)[:,:,-1].ravel()
            for (patch,i,j),e in host.planar.items() if patch<12]))
        keep=np.setdiff1d(np.arange(nh),removed);nk=len(keep);nd=3*nk+3*nb
        upper=np.flatnonzero(abs(body.points_m[:,2]-body.zknots[-1])<1e-14)
        lookup={tuple(np.round(body.points_m[i,:2],14)):i for i in lower}
        bottom_columns=[lookup[tuple(np.round(body.points_m[i,:2],14))] for i in upper]
        move=sparse.coo_matrix((np.ones(len(upper)),(upper,bottom_columns)),shape=(nb,nb)).tocsr()
        contact=(trace_values(body,host.atlas[removed])@move).tocoo();rr=[];cc=[];vv=[]
        for c in range(3):
            rr.extend(keep+c*nh);cc.extend(c*nk+np.arange(nk));vv.extend(np.ones(nk))
            rr.extend(removed[contact.row]+c*nh);cc.extend(3*nk+c*nb+contact.col);vv.extend(contact.data)
        h=sparse.coo_matrix((vv,(rr,cc)),shape=(3*nh,nd)).tocsr()
        t=sparse.hstack([sparse.csr_matrix((3*nb,3*nk)),sparse.eye(3*nb)],format='csr')
        xyz=np.vstack([np.tile(host.points_m[keep],(3,1)),np.tile(body.points_m,(3,1))])
        components=np.r_[np.repeat(np.arange(3),nk),np.repeat(np.arange(3),nb)]
        orientation='Aluminum trace follows PZT; exact nested continuous trace'
    return h,t,xyz,components,dict(method=method,orientation=orientation,mechanical_dofs=nd,
        pointwise_continuity_expected=method=='nested',host_trace_is_coarser=host_master)


class SparsePortDefectComponent:
    """Existing condensed port equations lifted to sparse interior potentials.

    phi = psi*V + eta_inside, Di*psi_inside = -Di,top*1.
    Eliminating eta gives exactly the original Ksc, g, C equations. This
    representation is an audit implementation, not a new LTS integrator.
    """
    def __init__(self,host,body,host_material,pzt_material,*,method='nested',quadrature=6):
        self.host,self.body,self.host_material=host,body,host_material
        c,e,eps=pzt_material.stress_charge
        for axis,enabled in ((0,host.quarter_voltage),(1,host.half_y)):
            if not enabled:continue
            polar=np.eye(3);polar[axis,axis]=-1
            signs=np.array([1,1,1,1,-1,-1]) if axis==0 else np.array([1,1,1,-1,1,-1])
            strain=np.diag(signs)
            if any(np.linalg.norm(a-b)>1e-12*np.linalg.norm(a) for a,b in ((c,strain@c@strain),(e,polar@e@strain),(eps,polar@eps@polar))):
                raise ValueError('Material tensors do not preserve the requested mechanical/electrical mirror symmetry')
        self.hmap,self.t,self.xyz,self.components,self.coupling=coupled_maps(host,body,method)
        self.nd=self.t.shape[1];self.nh=len(host.points_m);nb=len(body.points_m)
        limit=104000 if getattr(host,'stacked_component',False) else 46000
        if self.nd>limit:raise MemoryError('Separate component reference exceeds its bounded DOF budget')
        h=streamed_host_assembly(host,host_material,quadrature) if getattr(host,'streamed_component',False) else host_assembly(host,host_material,quadrature)
        a=assemble(body,pzt_material,quadrature_order=quadrature,max_workspace_mib=512)
        z=body.points_m[:,2];lower=np.flatnonzero(abs(z-z.min())<1e-14);upper=np.flatnonzero(abs(z-z.max())<1e-14)
        inside=np.setdiff1d(np.arange(nb),np.r_[lower,upper]);di=a.dielectric[inside][:,inside].tocsc();factor=splu(di)
        psi=np.zeros(nb);psi[upper]=1.;psi[inside]=-factor.solve(a.dielectric[inside]@psi)
        self.psi,self.inside,self.di=psi,inside,di
        self.cap=float(psi@a.dielectric@psi);self.g=np.asarray(self.t.T@(a.coupling@psi))
        self.bi=(self.t.T@a.coupling[:,inside]).tocsc()
        self.k=(self.hmap.T@h.k@self.hmap+self.t.T@a.stiffness@self.t).tocsr()
        self.m=(self.hmap.T@h.m@self.hmap+self.t.T@a.mass@self.t).tocsr()
        if any(np.iscomplexobj(op.data) and np.any(op.data.imag!=0) for op in (self.k,self.m,self.bi,self.di)) or np.any(np.imag(self.g)!=0):
            raise ValueError('Real factor reuse is valid only for the real lossless component operators used in this audit')
        median=float(np.median(self.k.diagonal()[self.k.diagonal()>0]))
        self.scale_v=np.sqrt(median/self.cap);self.scale_i=np.sqrt(median/np.median(di.diagonal()))
        harmonic_residual=np.linalg.norm(a.dielectric[inside]@psi)/max(sparse.linalg.norm(di)*np.linalg.norm(psi),1e-30)
        if harmonic_residual>1e-12:raise ArithmeticError('Electrostatic port change of basis failed')
        self.report=dict(**self.coupling,host_nodes=self.nh,pzt_nodes=nb,electrical_inside_dofs=len(inside),
            capacitance_f=self.cap,host_volume_m3=h.volume_m3,pzt_volume_m3=a.volume_m3,quadrature=quadrature,
            electrical_basis='exact existing port + sparse interior fluctuations',full_consistent_mass=True,
            electrostatic_basis_residual=float(harmonic_residual),dense_condensed_stiffness_constructed=False,
            defect_depth_m=getattr(host,'defect_depth_m',0.),defect_radius_m=getattr(host,'defect_radius_m',None),
            exact_y_symmetry=host.half_y,exact_x_even_voltage_projection=host.quarter_voltage)
        self.report['factorization']='FP64 real matrix; real/imaginary RHS solved independently, complex128 fields'
        self.report['host_assembly']='exact streamed original element blocks' if getattr(host,'streamed_component',False) else 'original component assembly'
        self.report['material_mirror_symmetry_verified']=True

    def boundary_indices(self,parity='even'):
        if parity not in ('even','odd') or (parity=='odd' and not self.host.quarter_voltage):
            raise ValueError('Odd reconstruction requires the symmetric quarter component')
        edge=np.flatnonzero(np.any(abs(abs(self.host.points_m[:,:2])-.003)<1e-12,axis=1))
        physical=np.concatenate([edge+c*self.nh for c in range(3)])
        emap=self.hmap[physical].tocsr()
        if np.any(np.diff(emap.indptr)!=1) or np.max(abs(emap.data-1))>1e-12:raise ArithmeticError('Exterior nodes must be independent')
        exterior=emap.indices;fixed=list(exterior)
        symmetry=np.zeros(self.nd,bool)
        for axis,enabled in ((1,self.host.half_y),(0,self.host.quarter_voltage)):
            if not enabled:continue
            restricted=(1,2) if axis==0 and parity=='odd' else (axis,)
            mask=np.isin(self.components,restricted)&(abs(self.xyz[:,axis])<1e-13);symmetry|=mask
            for mesh,mapping in ((self.host,self.hmap),(self.body,self.t)):
                plane=np.flatnonzero(abs(mesh.points_m[:,axis])<1e-13)
                rows=np.concatenate([plane+c*len(mesh.points_m) for c in restricted])
                invalid=mapping[rows][:,~mask]
                if invalid.nnz and np.max(abs(invalid.data))>1e-11:raise ArithmeticError('Coupling violates exact mirror constraint')
        additional=np.setdiff1d(np.flatnonzero(symmetry),exterior);fixed=np.r_[exterior,additional]
        return edge,exterior,additional,fixed

    def saved_field_residual(self,frequency_hz,u,phi,voltage):
        """Verify cached raw-potential solutions satisfy existing port equations.

        No mechanical solve. Exterior reaction equations are excluded; mirror
        DOFs are excluded by the same exact constraint treatment as solve().
        """
        eta=np.asarray(phi)[self.inside]-self.psi[self.inside]*voltage
        _,_,_,fixed=self.boundary_indices();free=np.setdiff1d(np.arange(self.nd),fixed)
        terms=[self.k@u,-(2*np.pi*frequency_hz)**2*(self.m@u),self.g*voltage,self.bi@eta]
        residual=sum(terms)[free];normal=sum(np.linalg.norm(t[free]) for t in terms)
        inside_terms=[self.bi.T@u,self.di@eta]
        return dict(mechanical_relative=float(np.linalg.norm(residual)/max(normal,1e-30)),
            port_relative=float(abs(self.g@u-self.cap*voltage)/max(abs(self.g@u)+abs(self.cap*voltage),1e-30)),
            electrical_inside_relative=float(np.linalg.norm(inside_terms[0]-inside_terms[1])/max(sum(np.linalg.norm(t) for t in inside_terms),1e-30)))

    def solve(self,frequency_hz,modes=('S0','A0'),*,parity='even'):
        if frequency_hz<=0 or not np.isfinite(frequency_hz):raise ValueError('Finite positive frequency required')
        w=2*np.pi*frequency_hz;s,r=self.scale_v,self.scale_i;ni=len(self.inside)
        matrix=sparse.bmat([[self.k-w*w*self.m,sparse.csc_matrix(self.g[:,None]*s),self.bi*r],
            [sparse.csc_matrix(self.g[None,:]*s),sparse.csc_matrix([[-self.cap*s*s]]),sparse.csc_matrix((1,ni))],
            [self.bi.T*r,sparse.csc_matrix((ni,1)),-self.di*r*r]],format='csc',dtype=float)
        edge,exterior,additional,fixed=self.boundary_indices(parity)
        if parity=='odd':
            # Connected electrode has zero voltage in the x-odd electric
            # subproblem. Interior potentials vanish on the mirror plane;
            # local quarter electrode reactions cancel across the full disk.
            electric_plane=np.flatnonzero(abs(self.body.points_m[self.inside,0])<1e-13)
            fixed=np.r_[fixed,self.nd,self.nd+1+electric_plane]
        free=np.setdiff1d(np.arange(matrix.shape[0]),fixed)
        reduced=matrix[free][:,free];lu=splu(reduced,permc_spec='MMD_AT_PLUS_A');results={}
        for mode in modes:
            if mode not in ('S0','A0'):raise ValueError('This targeted voltage audit uses S0/A0')
            xyz=self.host.points_m[edge];p=research_lamb_profile(frequency_hz,self.host.zknots[-1],mode,self.host_material)
            field=p.fields(xyz[:,2]-self.host.zknots[-1]/2)[0];phase=p.wavenumber_rad_m*xyz[:,0]
            if self.host.quarter_voltage:
                field=field.copy()
                if parity=='even':field[0]*=1j*np.sin(phase);field[2]*=np.cos(phase)
                else:field[0]*=np.cos(phase);field[2]*=1j*np.sin(phase)
                field[1]=0.
            else:field=field*np.exp(1j*phase)[None]
            prescribed=np.r_[(1e-9*field).ravel(),np.zeros(len(fixed)-len(exterior),complex)]
            rhs=-matrix[free][:,fixed]@prescribed;x=np.zeros(matrix.shape[0],complex);x[fixed]=prescribed
            x[free]=lu.solve(rhs.real)+1j*lu.solve(rhs.imag)
            u=x[:self.nd];voltage=x[self.nd]*s;eta=x[self.nd+1:]*r
            phi=self.psi.astype(complex)*voltage;phi[self.inside]+=eta
            residual=float(np.linalg.norm(reduced@x[free]-rhs)/max(np.linalg.norm(rhs),1e-30))
            if not np.isfinite(residual) or residual>1e-9:raise ArithmeticError('Unchanged component residual criterion failed')
            results[mode]=dict(voltage_v=complex(voltage),port_charge_c=complex(self.cap*voltage-self.g@u),
                residual=residual,host_displacement_m=self.hmap@u,pzt_displacement_m=self.t@u,
                full_potential_v=phi,interior_fluctuation_v=eta,mechanical_displacement_m=u,
                factor_storage_estimate_bytes=int(lu.nnz*20+2*(len(free)+1)*4),
                parity=parity,field_scope=f'x-{parity} component; combine both parities for complete fields' if self.host.quarter_voltage else 'complete field')
        return results
