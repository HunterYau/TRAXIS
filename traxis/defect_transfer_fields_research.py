"""Common-physical-point field/charge diagnostics for small curved coupons.

No solve or production operator changes. Strains use engineering shear; the
Frobenius norm therefore weights shear by one half. Quadrature partitions the
union of BOTH meshes, so an element boundary is never integrated across.
"""
import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from .defect_accuracy import tensor_basis


def quadrature_batches(first,second,q=4,batch_cells=6,patches=None):
    if not 3<=q<=8:raise ValueError('Bounded diagnostic quadrature required')
    rule,w=leggauss(q);r=np.array(list(itertools.product(rule,repeat=3)))
    weights=np.prod(np.array(list(itertools.product(w,repeat=3))),axis=1)
    buffer=[]
    common=sorted(set(first.patch_cuts)&set(second.patch_cuts)) if patches is None else patches
    for patch in common:
        uc,vc=[np.unique(np.r_[a,b]) for a,b in zip(first.patch_cuts[patch],second.patch_cuts[patch])]
        z=np.unique(np.r_[first.zknots,second.zknots]);floor=max(getattr(first,'defect_depth_m',0.),getattr(second,'defect_depth_m',0.)) if patch<12 else 0.
        z=z[z>=floor-1e-14]
        for i,j,k in itertools.product(range(len(uc)-1),range(len(vc)-1),range(len(z)-1)):
            lo=np.array([uc[i],vc[j],z[k]]);hi=np.array([uc[i+1],vc[j+1],z[k+1]])
            if np.min(hi-lo)<1e-14:continue
            points=(lo+hi)/2+r*(hi-lo)/2
            buffer.append((np.c_[np.full(len(r),patch),points],weights*np.prod((hi-lo)/2)))
            if len(buffer)==batch_cells:
                yield np.concatenate([a for a,b in buffer]),np.concatenate([b for a,b in buffer]);buffer=[]
    if buffer:yield np.concatenate([a for a,b in buffer]),np.concatenate([b for a,b in buffer])


def sample_strains(mesh,displacements,atlas):
    """Multiple nodal fields -> strains and physical Jacobian dV/(du dv dz)."""
    n=len(atlas);ids=np.empty((n,27),int);ref=np.empty((n,3));cell_scale=np.empty(n)
    for patch in np.unique(atlas[:,0]).astype(int):
        take=np.flatnonzero(atlas[:,0]==patch);uvz=atlas[take,1:];uc,vc=mesh.patch_cuts[patch]
        cuts=(uc,vc,mesh.zknots);ij=[np.clip(np.searchsorted(c,uvz[:,a],side='right')-1,0,len(c)-2) for a,c in enumerate(cuts)]
        lo=np.stack([c[i] for c,i in zip(cuts,ij)],axis=1);hi=np.stack([c[i+1] for c,i in zip(cuts,ij)],axis=1)
        elements=np.array([mesh.planar[patch,int(i),int(j)] for i,j in zip(ij[0],ij[1])])-(len(mesh.zknots)-2-ij[2])
        if np.any(elements<0):raise ValueError('Diagnostic attempted to sample removed material')
        ids[take]=mesh.element_nodes[elements];ref[take]=2*(uvz-lo)/(hi-lo)-1;cell_scale[take]=np.prod((hi-lo)/2,axis=1)
    _,dn=tensor_basis(mesh.order,ref);jac=np.einsum('pan,pnb->pab',dn,mesh.points_m[ids])
    gradient=np.linalg.solve(jac,dn);det=np.linalg.det(jac)
    if np.any(det<=0):raise ArithmeticError('Nonpositive component Jacobian')
    u=np.asarray(displacements).reshape(-1,3,len(mesh.points_m))
    du=np.einsum('fcpn,pdn->fpcd',u[:,:,ids],gradient,optimize=True)
    strain=np.stack([du[:,:,0,0],du[:,:,1,1],du[:,:,2,2],du[:,:,1,2]+du[:,:,2,1],du[:,:,0,2]+du[:,:,2,0],du[:,:,0,1]+du[:,:,1,0]],axis=-1)
    return strain,det/cell_scale


def compare_fields(first,second,u_first,u_second,*,piezo_charge_vector=None,q=4,patches=None):
    """Relative strain norm and independent signed/unsigned charge integrals.

    Fields are ordered [case0-even,case0-odd,case1-even,case1-odd,...]. The odd
    component has zero NET full electrode charge but is essential to the full
    unsigned-charge/cancellation diagnostic and complete displacement field.
    """
    if len(u_first)!=len(u_second) or len(u_first)%2:raise ValueError('Paired even/odd fields required')
    nf=len(u_first);error=np.zeros((nf,6));norm=np.zeros((nf,6));volume=0.
    charges=[np.zeros((nf,6),complex),np.zeros((nf,6),complex)];unsigned=[np.zeros(nf//2),np.zeros(nf//2)]
    for atlas,rw in quadrature_batches(first,second,q,patches=patches):
        a,j=sample_strains(first,u_first,atlas);b,jb=sample_strains(second,u_second,atlas)
        if not np.allclose(j,jb,rtol=1e-9,atol=1e-25):raise ArithmeticError('Comparison changed physical geometry')
        w=rw*j;volume+=float(w.sum())
        error+=np.einsum('fpc,p->fc',abs(a-b)**2,w);norm+=np.einsum('fpc,p->fc',abs(b)**2,w)
        if piezo_charge_vector is not None:
            for ix,field in enumerate((a,b)):
                charges[ix]+=np.einsum('fpc,p,c->fc',field,w,piezo_charge_vector)
                density=field@piezo_charge_vector
                # Four quarter copies: odd changes sign on x reflection.
                unsigned[ix]+=2*np.einsum('fp,p->f',abs(density[0::2]+density[1::2])+abs(density[0::2]-density[1::2]),w)
    weights=np.array([1,1,1,.5,.5,.5]);total_error=(error.reshape(-1,2,6)*weights).sum(axis=(1,2));total_norm=(norm.reshape(-1,2,6)*weights).sum(axis=(1,2))
    relative=100*np.sqrt(total_error/np.maximum(total_norm,1e-300))
    result=dict(strain_relative_percent=relative,component_squared_difference=error,component_squared_reference=norm,quarter_volume_m3=volume,quadrature=q)
    if piezo_charge_vector is not None:
        result['charge']=[]
        for signed,absolute in zip(charges,unsigned):
            contributions=4*signed[0::2];net=contributions.sum(axis=1)
            result['charge'].append(dict(signed_contributions_c=contributions,net_mechanical_charge_c=net,
                unsigned_charge_c=absolute,cancellation=1-abs(net)/np.maximum(absolute,1e-300)))
    return result
