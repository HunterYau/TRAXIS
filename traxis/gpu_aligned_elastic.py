"""Separate exact aligned tensor elasticity, storing six symmetric stresses."""
import numpy as np
from traxis.gpu_spectral_solver_optimized import MappedHost

KERNEL=r'''
extern "C" __global__ void aligned(const double* D,const double* WD,const double* w,const double* inv,
 const double* det,const double* x,double* out,const int* ids,const int* map,const int* selected,
 int nx,int ny,int nz,int order,long long ns,int ne,double lam,double mu){
 int b=blockIdx.x,t=threadIdx.x;if(b>=ne)return;int e=INDEXED?b:selected[b];int q=order+1,n=q*q*q;
 int i=t/(q*q),j=(t/q)%q,k=t%q;long long node=0;
 __shared__ double u[3*LOCAL_NODES],stress[6*LOCAL_NODES];
 if(t<n){
  if(INDEXED)node=ids[(long long)e*n+t];
  else{int ex=e/(ny*nz),ey=(e/nz)%ny,ez=e%nz;
   node=map[((long long)(ex*order+i)*(ny*order+1)+ey*order+j)*(nz*order+1)+ez*order+k];}
  for(int c=0;c<3;++c)u[c*n+t]=x[node+c*ns];}
 __syncthreads();const double* J=inv+(INDEXED?e*9:0);double ix=J[0],iy=J[4],iz=J[8];
 if(t<n){double g[9];
  for(int c=0;c<3;++c){double dx=0.,dy=0.,dz=0.;for(int l=0;l<q;++l){
   dx+=D[i*q+l]*u[c*n+(l*q+j)*q+k];dy+=D[j*q+l]*u[c*n+(i*q+l)*q+k];dz+=D[k*q+l]*u[c*n+(i*q+j)*q+l];}
   g[3*c]=dx*ix;g[3*c+1]=dy*iy;g[3*c+2]=dz*iz;}
  double trace=g[0]+g[4]+g[8];
  stress[t]=2*mu*g[0]+lam*trace;stress[n+t]=2*mu*g[4]+lam*trace;stress[2*n+t]=2*mu*g[8]+lam*trace;
  stress[3*n+t]=mu*(g[5]+g[7]);stress[4*n+t]=mu*(g[2]+g[6]);stress[5*n+t]=mu*(g[1]+g[3]);}
 __syncthreads();
 if(t<n){int s[9]={0,5,4,5,1,3,4,3,2};double volume=det[INDEXED?e:0];
  for(int c=0;c<3;++c){double dx=0.,dy=0.,dz=0.;
   for(int l=0;l<q;++l){dx+=WD[l*q+i]*stress[s[3*c]*n+(l*q+j)*q+k];
    dy+=WD[l*q+j]*stress[s[3*c+1]*n+(i*q+l)*q+k];dz+=WD[l*q+k]*stress[s[3*c+2]*n+(i*q+j)*q+l];}
   double value=volume*(w[j]*w[k]*ix*dx+w[i]*w[k]*iy*dy+w[i]*w[j]*iz*dz);
   atomicAdd(out+node+c*ns,value);}}
}
'''


class AlignedBlock:
    """Same constraint pull/push and blocks as existing DeviceBlock."""
    def __init__(self,reference,fma=True):
        self.__dict__.update(reference.__dict__);cp=self.cp
        # Existing Block geometry is axis-aligned; check source CPU geometry.
        if np.asarray(self.block.inverse).shape!=(len(self.block.elements),3):raise ValueError('Aligned block geometry required')
        self.weighted=self.derivative*self.weights[:,None];self.dummy=cp.zeros(1,dtype=cp.int32)
        self.kernel=cp.RawKernel(KERNEL,'aligned',options=('--std=c++11',f'--fmad={str(bool(fma)).lower()}',
            f'-DLOCAL_NODES={(self.block.order+1)**3}','-DINDEXED=1'))
    def apply(self,x):
        if x.dtype!=np.dtype('float64') or not x.flags.c_contiguous:raise TypeError('Contiguous FP64 input required')
        self.csr(((3*self.n+255)//256,),(256,),(*self.t,x[self.ids],self.input,np.int32(self.n),np.int32(self.q)))
        self.output.fill(0.);b=self.block
        self.kernel((len(b.elements),),(128 if (b.order+1)**3<=128 else 256,),
            (self.derivative,self.weighted,self.weights,self.inverse,self.det,self.input,self.output,self.indices,self.dummy,self.dummy,
             np.int32(1),np.int32(1),np.int32(1),np.int32(b.order),np.int64(b.n),np.int32(len(b.elements)),np.float64(self.lam),np.float64(self.mu)))
        self.csr(((3*self.q+255)//256,),(256,),(*self.tt,self.output,self.result,np.int32(self.q),np.int32(self.n)))
        return self.result


class AlignedTensor:
    """Standalone uniform component adapter, preserving natural boundaries."""
    def __init__(self,base,fma=True):
        self.base=base;self.cp=base.cp;cp=self.cp
        J=base.layout.jacobian
        if not np.allclose(J,np.diag(np.diag(J)),rtol=0,atol=1e-14*np.max(abs(J))):raise ValueError('Aligned geometry required')
        self.weighted=base.derivative*base.weights[:,None];self.det=cp.asarray([base.determinant])
        self.map=cp.arange(base.ns,dtype=cp.int32);self.selected=cp.arange(base.ne,dtype=cp.int32);self.dummy=cp.zeros(1,dtype=cp.int32)
        self.kernel=cp.RawKernel(KERNEL,'aligned',options=('--std=c++11',f'--fmad={str(bool(fma)).lower()}',f'-DLOCAL_NODES={(base.layout.order+1)**3}','-DINDEXED=0'))
    def apply(self,x,out):
        if x.dtype!=np.dtype('float64') or out.dtype!=x.dtype or x.size!=3*self.base.ns or out.size!=x.size:
            raise ValueError('Matching FP64 aligned buffers required')
        if not x.flags.c_contiguous or not out.flags.c_contiguous:raise ValueError('Contiguous aligned buffers required')
        if max(x.data.ptr,out.data.ptr)<min(x.data.ptr+x.nbytes,out.data.ptr+out.nbytes):raise ValueError('Distinct input/output required')
        b=self.base;nx,ny,nz=b.layout.cells;out.fill(0.)
        self.kernel((b.ne,),(b.screen['kernel_threads'],),(b.derivative,self.weighted,b.weights,b.inverse,self.det,x,out,
            self.dummy,self.map,self.selected,np.int32(nx),np.int32(ny),np.int32(nz),np.int32(b.layout.order),
            np.int64(b.ns),np.int32(b.ne),np.float64(b.lam),np.float64(b.mu)))


class AlignedMappedHost(MappedHost):
    def __init__(self,reference,fma=True):
        J=reference.base.layout.jacobian
        if not np.allclose(J,np.diag(np.diag(J)),rtol=0,atol=1e-14*np.max(abs(J))) or np.any(np.diag(J)<=0):raise ValueError('Aligned reference geometry required')
        super().__init__(reference);cp=self.cp;b=self.base
        self.blocks=[AlignedBlock(block,fma=fma) for block in self.blocks]
        self.weighted=b.derivative*b.weights[:,None];self.det=cp.asarray([b.determinant]);self.dummy=cp.zeros(1,dtype=cp.int32)
        self.kernel=cp.RawKernel(KERNEL,'aligned',options=('--std=c++11',f'--fmad={str(bool(fma)).lower()}',f'-DLOCAL_NODES={(b.layout.order+1)**3}','-DINDEXED=0'))
        self.report=dict(method='aligned six-stress exact tensor',element_shared_arrays=9,previous_element_shared_arrays=12,precision='float64')
        self.report['additional_device_bytes']=self.extra_gpu_bytes+self.weighted.nbytes+self.det.nbytes+self.dummy.nbytes+sum(b.weighted.nbytes+b.dummy.nbytes for b in self.blocks)
    def launch(self,x,out,local=False):
        b=self.base;selected=self.selected if local else self.full
        if selected is None:raise RuntimeError('Select fine elements first')
        out.fill(0.);nx,ny,nz=b.layout.cells
        if len(selected):self.kernel((len(selected),),(b.screen['kernel_threads'],),
            (b.derivative,self.weighted,b.weights,b.inverse,self.det,x,out,self.dummy,self.map,selected,
             np.int32(nx),np.int32(ny),np.int32(nz),np.int32(b.layout.order),np.int64(self.ns),np.int32(len(selected)),np.float64(b.lam),np.float64(b.mu)))
        for block in self.blocks:out[block.ids]+=block.apply(x)


class AlignedBlocksHost(MappedHost):
    """Keep the faster original parent kernel; specialize refined blocks only."""
    def __init__(self,reference):
        super().__init__(reference);self.blocks=[AlignedBlock(block) for block in self.blocks]
        self.report=dict(method='exact six-stress refined blocks; original mapped parent',precision='float64',fma=True)


class NodeMappedHost(AlignedMappedHost):
    """Full structured node operator + exact replaced-cell corrections.

    Selected local actions keep the cheaper exact element path; output rows
    outside the fine input support must never be projected away.
    """
    def __init__(self,reference):
        from traxis.gpu_structured_elastic import NodeElasticity
        super().__init__(reference)
        self.node=NodeElasticity(self.base.layout,self.mesh.material,mapping=self.mesh.old_to_new,output_scalar_dofs=self.mesh.n)
        self.negative=[AlignedBlock(block) for sign,block in reference.blocks if sign<0]
        self.report=dict(method='node-centered full action, exact element local action',**self.node.report)
    def launch(self,x,out,local=False):
        if local:return super().launch(x,out,local=True)
        self.node.apply(x,out)
        for block in self.negative:out[block.ids]-=block.apply(x)
        for block in self.blocks:out[block.ids]+=block.apply(x)


def build_system(*args,host_backend='aligned',**kwargs):
    from traxis.gpu_extruded_pzt import build_system as reference_build
    if host_backend not in ('aligned','blocks','node','node_jump'):raise ValueError('Explicit research host backend required')
    system=reference_build(*args,**kwargs)
    try:
        storage=system.stiffness.storage;host=storage.base
        system.reference_advanced_host=host
        factory={'aligned':AlignedMappedHost,'blocks':AlignedBlocksHost,'node':NodeMappedHost,'node_jump':NodeMappedHost}[host_backend]
        storage.base=factory(host.reference)
        if host_backend=='node_jump':
            from traxis.gpu_jump_elastic import JumpElasticity
            storage.base.node=JumpElasticity(storage.base.base.layout,storage.base.mesh.material,
                mapping=storage.base.mesh.old_to_new,output_scalar_dofs=storage.base.mesh.n)
            storage.base.report=dict(storage.base.node.report,method='exact node/jump full, aligned element local')
        system.screen['structured_host_research']=storage.base.report
        return system
    except BaseException:
        system.close();raise
