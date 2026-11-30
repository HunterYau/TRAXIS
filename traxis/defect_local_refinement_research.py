"""Local Cartesian contact enrichment inside a curved defect reference.

Whole exterior parent columns are replaced. Hanging side traces interpolate
the ORIGINAL coarse face polynomials; K and full consistent M use P.T/P.
The curved defect and every unselected element are retained exactly. This is
a SMALL frequency-domain reference, not a production or LTS implementation.
"""
from types import SimpleNamespace
import math
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from .local_aluminum import Block
from .tensor_hex import element_matrices
from .defect_accuracy import tensor_basis,elastic_element
from .defect_contact_research import affine_surface_batch
from .recess_hex import evaluate_geometry


def _coarse_weights(mesh,parents,boxes,point):
    for e,(lo,hi) in zip(parents,boxes):
        if np.all(point>=lo-1e-12) and np.all(point<=hi+1e-12):
            ref=np.clip(2*(point-lo)/(hi-lo)-1,-1,1)
            values=tensor_basis(mesh.order,ref[None])[0][0];keep=abs(values)>1e-13
            return mesh.element_nodes[e][keep],values[keep]
    raise ValueError('Local constraint point has no selected coarse parent')


class LocalContactHost:
    def __init__(self,base,material,bounds_xy,centers,*,width_m=.0024,cells_per_width=4,quadrature=10,max_joint_dofs=12000,preflight=False):
        import psutil
        if psutil.virtual_memory().available<3*2**30:raise MemoryError('3 GiB available RAM required for component assembly')
        if cells_per_width not in (1,2,4,6,8) or width_m<=0:raise ValueError('Bounded positive local refinement required')
        mesh=base.mesh;p=mesh.order;g=mesh.geometry_order
        if p not in (2,3) or g>p:raise ValueError('Local component supports Q2/Q3 with geometry degree <= field degree')
        bounds=np.asarray(bounds_xy,dtype=float)
        if bounds.shape!=(4,) or not np.isfinite(bounds).all():raise ValueError('Bounds are xmin,ymin,xmax,ymax')
        lo2,hi2=bounds[:2],bounds[2:]
        if np.any(hi2<=lo2):raise ValueError('Invalid local bounds')
        centers=np.asarray(centers,dtype=float)
        if centers.ndim!=2 or centers.shape[1]!=2 or not len(centers):raise ValueError('Fine-region centers required')
        if np.any(centers-width_m/2<lo2-1e-12) or np.any(centers+width_m/2>hi2+1e-12):
            raise ValueError('Fine intervals must lie within whole-parent replacement region')
        parents=[];boxes=[]
        for e,ids in enumerate(mesh.element_nodes):
            xyz=mesh.points_m[ids];lo=xyz.min(axis=0);hi=xyz.max(axis=0);middle=(lo+hi)/2
            if np.all(middle[:2]>lo2+1e-12) and np.all(middle[:2]<hi2-1e-12):
                if mesh.cell_faces[e]<9 or np.any(lo[:2]<lo2-1e-12) or np.any(hi[:2]>hi2+1e-12):
                    raise ValueError('Only complete exterior Cartesian parent columns may be replaced')
                center,jac=evaluate_geometry(mesh,int(e),np.array([[0.,0.,0.]]))
                if np.max(abs(jac[0]-np.diag((hi-lo)/2)))>1e-12:
                    raise ValueError('Selected parent is not aligned affine Cartesian geometry')
                if np.max(abs(center[0]-middle))>1e-12:raise ValueError('Parent map is not affine')
                parents.append(e);boxes.append((lo,hi))
        if not parents:raise ValueError('No parent columns selected')
        expected_volume=np.prod(hi2-lo2)*mesh.plate.thickness_m
        covered=sum(np.prod(hi-lo) for lo,hi in boxes)
        if abs(covered/expected_volume-1)>1e-10:raise ValueError('Replacement does not cover one complete rectangular block')
        # Include old face cuts so no fine trace crosses a coarse polynomial kink.
        knots=[];target=width_m/cells_per_width
        for axis in range(2):
            cuts=np.unique(np.r_[lo2[axis],hi2[axis],
                [b[0][axis] for b in boxes],[b[1][axis] for b in boxes],
                centers[:,axis]-width_m/2,centers[:,axis]+width_m/2])
            pieces=[]
            for left,right in zip(cuts[:-1],cuts[1:]):
                middle=(left+right)/2
                inside=any(c-width_m/2-1e-12<=middle<=c+width_m/2+1e-12 for c in centers[:,axis])
                count=max(1,int(math.ceil((right-left)/target-1e-10))) if inside else 1
                pieces.extend(np.linspace(left,right,count+1)[:-1])
            knots.append(np.r_[pieces,cuts[-1]])
        knots.append(np.unique(np.r_[[b[0][2] for b in boxes],[b[1][2] for b in boxes]]))
        block=Block(knots,p);geometry_block=Block(knots,g)
        points=mesh.points_m
        removed=(np.all(points[:,:2]>lo2+1e-12,axis=1)&np.all(points[:,:2]<hi2-1e-12,axis=1))
        keep=np.flatnonzero(~removed);old_to_new=np.full(len(points),-1,int);old_to_new[keep]=np.arange(len(keep))
        free=list(points[keep]);expanded=list(points[keep]);lookup={tuple(np.round(v,13)):i for i,v in enumerate(expanded)}
        rows=[{i:1.} for i in range(len(keep))];fine_ids=[];coarse_rows=[{int(i):1.} for i in keep]
        for point in block.points():
            key=tuple(np.round(point,13))
            if key in lookup:fine_ids.append(lookup[key]);continue
            index=len(expanded);lookup[key]=index;expanded.append(point);fine_ids.append(index)
            boundary=bool(np.any(abs(point[:2]-lo2)<1e-12)|np.any(abs(point[:2]-hi2)<1e-12))
            ids,w=_coarse_weights(mesh,parents,boxes,point)
            if boundary:
                mapped=old_to_new[ids]
                if np.any(mapped<0):raise ArithmeticError('Hanging constraint references eliminated coarse node')
                rows.append(dict(zip(mapped,w)))
            else:
                rows.append({len(free):1.});free.append(point);coarse_rows.append(dict(zip(ids,w)))
        self.n=len(free)
        if self.n*3>max_joint_dofs or len(expanded)*3>12000:
            raise MemoryError(f'Contact component allocation exceeds 12k DOFs: free={self.n*3}, expanded={len(expanded)*3}')
        ne=len(mesh.element_nodes)-len(parents)+len(block.elements);nl=(p+1)**3
        estimated_assembly_bytes=ne*10*nl*nl*24+64*2**20
        if estimated_assembly_bytes>512*2**20:raise MemoryError('Local component exceeds 512 MiB assembly forecast')
        self.screen=dict(order=p,host_vector_dofs=3*self.n,expanded_vector_dofs=3*len(expanded),
            elements=ne,assembly_estimate_bytes=estimated_assembly_bytes,
            working_ram_estimate_bytes=6*estimated_assembly_bytes+256*2**20,measured_peak=False)
        if preflight:self.report=self.screen;return
        def csr(records,ncolumns):
            rr=[];cc=[];vv=[]
            for i,row in enumerate(records):
                rr.extend([i]*len(row));cc.extend(row);vv.extend(row.values())
            return sparse.coo_matrix((vv,(rr,cc)),shape=(len(records),ncolumns)).tocsr()
        self.prolongation=csr(rows,self.n);self.coarse_embedding=csr(coarse_rows,len(points))
        xyz=np.asarray(expanded);free=np.asarray(free)
        affine_error=float(np.max(abs(self.prolongation@free-xyz)))
        if affine_error>1e-12:raise ArithmeticError('Hanging constraints do not reproduce affine displacement')
        active=np.setdiff1d(np.arange(len(mesh.element_nodes)),parents);old_element_to_new={int(e):i for i,e in enumerate(active)}
        old_elements=old_to_new[mesh.element_nodes[active]]
        if np.any(old_elements<0):raise ArithmeticError('An unchanged element references a removed scalar node')
        fine_ids=np.asarray(fine_ids);fine_elements=fine_ids[block.elements]
        elements=np.vstack([old_elements,fine_elements])
        geometry=np.vstack([mesh.geometry_points_m,geometry_block.points()])
        gelements=np.vstack([mesh.geometry_elements[active],geometry_block.elements+len(mesh.geometry_points_m)])
        boundary_faces=[(name,old_element_to_new[e],axis,side) for name,e,axis,side in mesh.boundary_faces if e in old_element_to_new]
        for j,ids in enumerate(fine_elements):
            tensor=xyz[ids].reshape((p+1,p+1,p+1,3));e=len(active)+j
            for axis in range(3):
                for side in (0,1):
                    face=np.take(tensor,0 if side==0 else -1,axis=axis)
                    name=None
                    if axis==2 and np.max(abs(face[...,2]))<1e-12:name='bottom'
                    if axis==2 and np.max(abs(face[...,2]-mesh.plate.thickness_m))<1e-12:name='top'
                    if axis<2 and (np.max(abs(face[...,axis]))<1e-12 or np.max(abs(face[...,axis]-(mesh.plate.width_m if axis==0 else mesh.plate.height_m)))<1e-12):name='edge'
                    if name:boundary_faces.append((name,e,axis,side))
        self.expanded_mesh=SimpleNamespace(order=p,geometry_order=g,points_m=xyz,element_nodes=elements,
            geometry_points_m=geometry,geometry_elements=gelements,boundary_faces=boundary_faces,
            plate=mesh.plate,recess=mesh.recess,defective=mesh.defective)
        kr=[];kc=[];kv=[];mr=[];mc=[];mv=[];ne=len(elements);ns=len(xyz);volume=0.;cache={};pairs={}
        for i,ids in enumerate(elements):
            if i<len(active):ke,me,report=elastic_element(mesh,int(active[i]),material,quadrature);vol=report['volume_m3']
            else:
                j=i-len(active);inv=block.inverse[j];widths=2/inv;key=tuple(widths)
                if key not in cache:
                    k,m,_=element_matrices(p,np.diag(widths/2),material,'exact');cache[key]=(k,m)
                ke,me=cache[key];vol=np.prod(widths)
            vd=np.concatenate([ids+c*ns for c in range(3)])
            pairs[id(ke)]=(ke,me)
            kr.append(np.repeat(vd,len(vd)));kc.append(np.tile(vd,len(vd)));kv.append(ke.ravel())
            mr.append(np.repeat(ids,len(ids)));mc.append(np.tile(ids,len(ids)));mv.append(me.ravel());volume+=vol
        def matrix(r,c,v,n):return sparse.coo_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(n,n)).tocsr()
        full_k=matrix(kr,kc,kv,3*ns);full_m=sparse.block_diag([matrix(mr,mc,mv,ns)]*3,format='csr')
        q=sparse.block_diag([self.prolongation]*3,format='csr')
        self.stiffness=(q.T@full_k@q).tocsr();self.mass=(q.T@full_m@q).tocsr()
        self.mesh=SimpleNamespace(points_m=free,plate=mesh.plate,order=p,geometry_order=g)
        # This is an exact nested-space check, not a comparison to experiment.
        embedding=sparse.block_diag([self.coarse_embedding]*3,format='csr')
        ke=sparse.linalg.norm(embedding.T@self.stiffness@embedding-base.stiffness)/sparse.linalg.norm(base.stiffness)
        me=sparse.linalg.norm(embedding.T@self.mass@embedding-base.mass)/sparse.linalg.norm(base.mass)
        if max(ke,me)>1e-10:raise ArithmeticError('Local enrichment changed the embedded coarse variational problem')
        self.report=dict(order=p,geometry_order=g,vector_dofs=3*self.n,expanded_vector_dofs=3*ns,elements=ne,
            replaced_parent_elements=len(parents),fine_elements=len(fine_elements),bounds_xy_m=bounds.tolist(),
            requested_patch_width_m=width_m,cells_per_width=cells_per_width,target_spacing_m=target,
            actual_cells=[len(k)-1 for k in knots],volume_m3=float(volume),affine_reproduction_error_m=affine_error,
            embedded_coarse_stiffness_relative=float(ke),embedded_coarse_mass_relative=float(me),
            mass='fully consistent, exact transpose hanging projection; no mass lumping',
            unchanged_curved_defect=True,unchanged_outside_replacement=True)
        self.base=base
        self._spectral_pairs=list(pairs.values())
        self.old_keep=keep;self.old_to_new=old_to_new;self.selected_parents=parents;self.parent_boxes=boxes

    def element_spectral_bound(self,material,quadrature=10):
        """Rayleigh assembly bound from numerical element eigenvalues, not LTS.

        Congruence constraints preserve the elementwise Rayleigh inequality.
        No global plate solve or eigenvalue iteration is performed.
        """
        upper=0.
        for k,m in self._spectral_pairs:
            mass=np.kron(np.eye(3),m);last=len(k)-1
            value=float(eigh((k+k.T)/2,mass,eigvals_only=True,subset_by_index=[last,last])[0])
            upper=max(upper,value)
        return dict(element_eigenvalue_max_s2=upper,rayleigh_upper_with_roundoff_margin_s2=upper*(1+1e-10),
            sufficient_uniform_central_difference_dt_s=2/np.sqrt(upper*(1+1e-10)),
            rigorously_interval_enclosed=False,lts_stability_certified=False)

    def sample_surface(self,xy):
        return affine_surface_batch(self.expanded_mesh,xy)@self.prolongation

    def expand(self,u):
        value=np.asarray(u).reshape(3,self.n)
        return (self.prolongation@value.T).T.ravel()


def couple_local(host,component,centers):
    """Same original PZT Ksc/M/g/C, with the constrained host trace map."""
    centers=np.asarray(centers);ns=host.n;n=len(component.mesh.points_m);nf=len(component.free)
    ndof=3*ns+3*nf*len(centers)
    if ndof>13000:raise MemoryError(f'Joint local reference exceeds its separate 13k-DOF budget ({ndof})')
    k=sparse.block_diag([host.stiffness,sparse.csr_matrix((ndof-3*ns,)*2)],format='csr')
    m=sparse.block_diag([host.mass,sparse.csr_matrix((ndof-3*ns,)*2)],format='csr');bm=sparse.block_diag([component.scalar_mass]*3,format='csr')
    maps=[];contacts=[];g=[]
    for j,center in enumerate(centers):
        contact=host.sample_surface(component.mesh.points_m[component.lower,:2]+center);coo=contact.tocoo();rr=[];cc=[];vv=[]
        for c in range(3):
            rr.extend(component.lower[coo.row]+c*n);cc.extend(coo.col+c*ns);vv.extend(coo.data)
            rr.extend(component.free+c*n);cc.extend(3*ns+j*3*nf+c*nf+np.arange(nf));vv.extend(np.ones(nf))
        t=sparse.coo_matrix((vv,(rr,cc)),shape=(3*n,ndof)).tocsr();maps.append(t);contacts.append(contact)
        k+=t.T@sparse.csr_matrix(component.stiffness)@t;m+=t.T@bm@t;g.append(t.T@component.g)
    return SimpleNamespace(host=host,component=component,k=k.tocsr(),m=m.tocsr(),g=np.stack(g,axis=1),
        cap=np.full(len(centers),component.capacitance_f),centers=centers,ndof=ndof,maps=maps,contact_maps=contacts)
