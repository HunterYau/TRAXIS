"""Separate exact-extrusion FP64 geometry storage for Q2 tensor operators."""
import numpy as np
from traxis.gpu_spectral_partial import DeviceTensor,KERNEL


def compress_geometry(tensor,tolerance=2e-12):
    inv=tensor.inverse;weight=tensor.weight;ne=len(inv);_,wz=np.polynomial.legendre.leggauss(6)
    planar=inv[:,:,:,0,:2,:2].copy();zz=inv[:,0,0,0,2,2].copy()
    reconstructed=np.zeros_like(inv);reconstructed[...,:2,:2]=planar[:,:,:,None,:,:];reconstructed[...,2,2]=zz[:,None,None,None]
    ew=float(np.linalg.norm(reconstructed-inv)/np.linalg.norm(inv))
    planar_weight=weight[:,:,:,0]/wz[0];wre=planar_weight[:,:,:,None]*wz[None,None,None,:]
    em=float(np.linalg.norm(wre-weight)/np.linalg.norm(weight))
    if max(ew,em)>tolerance:raise ValueError('Geometry is not the verified affine-thickness extrusion')
    packed=np.column_stack([planar.reshape(ne,-1),zz])
    return packed,planar_weight,wz,dict(inverse_relative_reconstruction=ew,weight_relative_reconstruction=em,
        original_geometry_bytes=inv.nbytes+weight.nbytes,compact_geometry_bytes=packed.nbytes+planar_weight.nbytes+wz.nbytes,
        approximation=False,precision='float64')


class CompactDeviceTensor(DeviceTensor):
    def __init__(self,tensor):
        import cupy as cp
        packed,weight,wz,self.report=compress_geometry(tensor)
        self.cp=cp;self.n=tensor.n;self.ne=len(tensor.mesh.hexahedra)
        self.ids=cp.asarray(tensor.mesh.hexahedra,dtype=cp.int32);self.N=cp.asarray(tensor.N,order='C');self.G=cp.asarray(tensor.G,order='C')
        self.packed_inverse=cp.asarray(packed,order='C');self.weight=cp.asarray(weight,order='C');self.zw=cp.asarray(wz)
        # An old GroupTensor assumes nine entries at every 3D point. Do not
        # expose a compressed array under that ABI: an unsupported old kernel
        # must reject this Python sentinel instead of reading past the buffer.
        self.inverse=object()
        self.report['requires_compact_group_kernel']=True
        self.C,self.E,self.eps=[cp.asarray(v,order='C') for v in tensor.material.stress_charge];self.density=tensor.material.density_kg_m3
        old='const double* J=inv+(e*NQ+t)*9;'
        if old not in KERNEL:raise RuntimeError('Reference tensor source changed')
        code=KERNEL.replace('double density) {','double density,const double* zw) {')
        code=code.replace(old,'const double* v=inv+e*(4*Q*Q+1)+4*(t/Q);'
            'double J[9]={v[0],v[1],0.,v[2],v[3],0.,0.,0.,inv[e*(4*Q*Q+1)+4*Q*Q]};')
        code=code.replace('w[e*NQ+t]','(w[e*Q*Q+t/Q]*zw[t%Q])')
        self.raw_kernel=cp.RawKernel(code,'apply',options=('--std=c++11','--fmad=false'))
        # Reuse the unchanged reference validation and argument layout.
        self.kernel=lambda grid,block,args:self.raw_kernel(grid,block,(*args[:3],self.packed_inverse,*args[4:],self.zw))
    def bytes(self):
        return sum(v.nbytes for v in (self.ids,self.N,self.G,self.packed_inverse,self.weight,self.zw,self.C,self.E,self.eps))
