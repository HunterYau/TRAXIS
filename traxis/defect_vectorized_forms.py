"""Bounded element batching of the original Q2 Gauss planar integrals."""
from functools import lru_cache
import numpy as np
from scipy import sparse
from .defect_scalable_assembly import ScalableExtrudedOperators


@lru_cache(maxsize=10)
def reference(quadrature):
    from .recess_hex import lagrange_values
    x,w=np.polynomial.legendre.leggauss(quadrature);n,d=lagrange_values(2,x)
    shape=np.einsum('ai,bj->abij',n,n).reshape(-1,9)
    ref=np.stack([np.einsum('ai,bj->abij',d,n).reshape(-1,9),np.einsum('ai,bj->abij',n,d).reshape(-1,9)],axis=1)
    weights=np.outer(w,w).ravel()
    for a in (shape,ref,weights):a.flags.writeable=False
    return shape,ref,weights


def planar_forms(xy,cells,quadrature,batch=256):
    shape,ref,weights=reference(quadrature);size=(len(xy),len(xy));out=[[sparse.csr_matrix(size) for _ in range(3)] for _ in range(3)]
    for start in range(0,len(cells),batch):
        ids=cells[start:start+batch];jac=ref[None]@xy[ids][:,None]
        det=np.linalg.det(jac)
        if np.any(det<=0) or np.max(np.linalg.cond(jac))>1e6:raise ValueError('Invalid extruded planar geometry')
        grad=np.linalg.inv(jac)@ref[None];terms=(grad[:,:,0],grad[:,:,1],np.broadcast_to(shape,(len(ids),*shape.shape)))
        rows=np.repeat(ids,9,axis=1).ravel();cols=np.tile(ids,(1,9)).ravel();measure=(det*weights)[:,:,None]
        for a in range(3):
            for b in range(a,3):
                values=terms[a].transpose(0,2,1)@(measure*terms[b])
                out[a][b]+=sparse.coo_matrix((values.ravel(),(rows,cols)),shape=size).tocsr()
    for a in range(3):
        for b in range(a+1,3):out[b][a]=out[a][b].T.tocsr()
    return out


class VectorizedExtrudedOperators(ScalableExtrudedOperators):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,planar_builder=planar_forms,**kwargs)
        self.report['planar_backend']='FP64 batched original Gauss quadrature'
