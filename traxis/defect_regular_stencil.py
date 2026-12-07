"""Exact auxiliary-rectangle elasticity plus retained physical patch corrections.

Separate from every existing operator. Q2/Gauss line forms include weak free
boundary terms; this is not a strong-form Navier stencil. Physical curved
defect/PZT blocks are copied from the unchanged assembled reference stiffness.
"""
import time
import numpy as np
from scipy import sparse
from .defect_extruded_optimization import _line_forms,sparse_bytes

def lame(material):
    E=material.young_pa;v=material.poisson
    return E*v/((1+v)*(1-2*v)),E/(2*(1+v))

class RectangularElastic:
    def __init__(self,axes,material,quadrature=6):
        self.axes=axes;self.shape=tuple(map(len,axes));self.n=int(np.prod(self.shape));self.forms=[_line_forms(x,quadrature) for x in axes];self.lam,self.mu=lame(material)
    def entries(self,rows,cols):
        r=np.array(np.unravel_index(rows,self.shape)).T;c=np.array(np.unravel_index(cols,self.shape)).T
        f=[[a[np.ix_(r[:,j],c[:,j])] for a in self.forms[j]] for j in range(3)];blocks=[]
        for i in range(3):
            line=[]
            for j in range(3):
                if i==j:
                    value=sum(((self.lam+2*self.mu if i==k else self.mu)*f[k][3]*f[(k+1)%3][0]*f[(k+2)%3][0] for k in range(3)),np.zeros((len(rows),len(cols))))
                else:
                    k=3-i-j;value=(self.lam*f[i][2]*f[j][1]+self.mu*f[i][1]*f[j][2])*f[k][0]
                line.append(sparse.csr_matrix(value))
            blocks.append(line)
        return sparse.bmat(blocks,format='csr')
    def action(self,x):
        if np.asarray(x).shape!=(self.n,3):raise ValueError('Scalar C-grid with Cartesian columns required')
        u=np.asarray(x).reshape(*self.shape,3)
        # In-memory component fields are scalar C-grid, Cartesian last.
        out=np.zeros_like(u)
        def term(a,forms):
            for axis,F in enumerate(forms):
                moved=np.moveaxis(a,axis,0);shape=moved.shape
                a=np.moveaxis((sparse.csr_matrix(F)@moved.reshape(shape[0],-1)).reshape(shape),0,axis)
            return a
        for i in range(3):
            for j in range(3):
                if i==j:
                    for k in range(3):
                        f=[self.forms[a][3 if a==k else 0] for a in range(3)];out[...,i]+=(self.lam+2*self.mu if i==k else self.mu)*term(u[...,j],f)
                else:
                    for a,b,coef in ((2,1,self.lam),(1,2,self.mu)):
                        f=[self.forms[k][a if k==i else b if k==j else 0] for k in range(3)];out[...,i]+=coef*term(u[...,j],f)
        return out.reshape(self.n,3)

def line_stencils(forms):
    n=len(forms[0]);ids=np.full((n,5),-1,np.int32);values=np.zeros((4,n,5))
    for i in range(n):
        support=np.flatnonzero(np.any(np.array(forms)[:,i,:]!=0,axis=0))
        if len(support)>5:raise ValueError('Not the exact Q2 line support')
        ids[i,:len(support)]=support;values[:,i,:len(support)]=np.array(forms)[:,i,support]
    return ids,values

def patch_corrections(plate,reference,rectangle):
    tick=time.perf_counter();parts=[]
    for part in reference.parts:
        scalar=np.r_[part.boundary,part.inside];nb=len(part.boundary);n=len(scalar);ids=np.concatenate([c[scalar] for c in plate.columns]);A=plate.k[ids][:,ids].tocsr()
        start=sum(len(p.boundary) for p in reference.parts[:len(parts)]);b0=reference.boundary_background[start:start+nb]
        baseline=rectangle.entries(b0,b0).tocoo();rows=(baseline.row//nb)*n+baseline.row%nb;cols=(baseline.col//nb)*n+baseline.col%nb;A-=sparse.coo_matrix((baseline.data,(rows,cols)),shape=A.shape).tocsr();A.eliminate_zeros();A.sort_indices()
        if A.nnz>np.iinfo(np.int32).max:raise MemoryError('Patch CSR index range')
        parts.append(dict(ids=ids,matrix=A,nb=nb,ni=len(part.inside)))
    return parts,dict(patch_stiffness_bytes=sum(sparse_bytes(p['matrix']) for p in parts),patch_stiffness_nnz=sum(p['matrix'].nnz for p in parts),setup_s=time.perf_counter()-tick,physical_stiffness_unchanged=True,full_global_GPU_CSR=False)

def verify_cpu_split(plate,reference,rectangle,parts):
    """Global algebraic check on the actual assembled layout; zero steps."""
    b=np.random.default_rng(805).normal(size=plate.n);pad=np.zeros((rectangle.n,3));out=np.zeros(plate.n)
    for k,c in enumerate(plate.columns):pad[reference.exterior_background,k]=b[c[reference.exterior]]
    y=rectangle.action(pad)
    for k,c in enumerate(plate.columns):out[c[reference.exterior]]=y[reference.exterior_background,k]
    for p in parts:out[p['ids']]+=p['matrix']@b[p['ids']]
    want=plate.k@b;error=float(np.linalg.norm(out-want)/np.linalg.norm(want))
    if error>2e-11:raise ArithmeticError('Actual layout structured stiffness failed global algebraic verification')
    return dict(global_mechanical_relative_error=error,FP64=True,component_or_plate_steps=0)

CODE=r'''
__device__ void sample(int row,int q,int n,int ny,int nz,const int* i0,const int* i1,const int* i2,const double* a0,const double* a1,const double* a2,const double* u,double lam,double mu,double* r){
 int ix=row/(ny*nz),iy=(row/nz)%ny,iz=row%nz,s0=q/25,s1=(q/5)%5,s2=q%5;
 int x=i0[ix*5+s0],y=i1[iy*5+s1],z=i2[iz*5+s2];if(x<0||y<0||z<0)return;
 double f[3][4];int pos[3]={ix*5+s0,iy*5+s1,iz*5+s2};const double* arrays[3]={a0,a1,a2};int sizes[3]={n/(ny*nz),ny,nz};
 for(int j=0;j<3;j++)for(int k=0;k<4;k++)f[j][k]=arrays[j][k*sizes[j]*5+pos[j]];
 long long at=((long long)x*ny+y)*nz+z;double v[3]={u[at],u[at+n],u[at+2*(long long)n]};
 double base=mu*(f[0][3]*f[1][0]*f[2][0]+f[0][0]*f[1][3]*f[2][0]+f[0][0]*f[1][0]*f[2][3]);
 for(int i=0;i<3;i++){
  int j=(i+1)%3,k=(i+2)%3;
  r[i]+=(base+(lam+mu)*f[i][3]*f[j][0]*f[k][0])*v[i];
  r[i]+=(lam*f[i][2]*f[j][1]+mu*f[i][1]*f[j][2])*f[k][0]*v[j];
  r[i]+=(lam*f[i][2]*f[k][1]+mu*f[i][1]*f[k][2])*f[j][0]*v[k];
 }}
extern "C" __global__ void stencil_thread(const long long* bg,const long long* ids,const int* i0,const int* i1,const int* i2,const double* a0,const double* a1,const double* a2,const double* u,double* y,int ne,int n,int ny,int nz,double lam,double mu){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=ne)return;double r[3]={0.,0.,0.};
 for(int q=0;q<125;q++)sample(bg[t],q,n,ny,nz,i0,i1,i2,a0,a1,a2,u,lam,mu,r);
 for(int k=0;k<3;k++)y[ids[t+(long long)k*ne]]=r[k];}
extern "C" __global__ void stencil_warp(const long long* bg,const long long* ids,const int* i0,const int* i1,const int* i2,const double* a0,const double* a1,const double* a2,const double* u,double* y,int ne,int n,int ny,int nz,double lam,double mu){
 int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(t>=ne)return;double r[3]={0.,0.,0.};
 for(int q=lane;q<125;q+=32)sample(bg[t],q,n,ny,nz,i0,i1,i2,a0,a1,a2,u,lam,mu,r);
 for(int d=16;d;d/=2)for(int k=0;k<3;k++)r[k]+=__shfl_down_sync(0xffffffff,r[k],d);
 if(lane==0)for(int k=0;k<3;k++)y[ids[t+(long long)k*ne]]=r[k];}
extern "C" __global__ void embed(const long long* bg,const long long* ids,const double* x,double* y,int ne,int n){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<ne*3)y[bg[t%ne]+(long long)(t/ne)*n]=x[ids[t]];}
extern "C" __global__ void gather(const long long* ids,const double* x,double* y,int n){int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n)y[t]=x[ids[t]];}
extern "C" __global__ void add(const long long* ids,const double* x,double* y,int n){int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n)y[ids[t]]+=x[t];}
'''

SUM_CODE=r'''
extern "C" __global__ void contract_z(const int* ids,const double* a,const double* x,scratch_t* out,int n,int nz){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n)return;int z=t%nz;double v[12]={0.};
 for(int q=0;q<5;q++){int at=ids[z*5+q];if(at<0)continue;long long j=t-z+at;
  for(int k=0;k<4;k++){double c=a[k*nz*5+z*5+q];for(int i=0;i<3;i++)v[k*3+i]+=c*x[j+(long long)i*n];}}
 for(int k=0;k<12;k++)out[t+(long long)k*n]=v[k];}
extern "C" __global__ void contract_y(const int* ids,const double* a,const scratch_t* x,scratch_t* out,int n,int ny,int nz,double lam,double mu){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n)return;int y=(t/nz)%ny;double r[12]={0.};
 for(int q=0;q<5;q++){int at=ids[y*5+q];if(at<0)continue;long long j=t+(at-y)*nz;
  double m=a[y*5+q],c=a[ny*5+y*5+q],ct=a[2*ny*5+y*5+q],s=a[3*ny*5+y*5+q];
  double u0=x[j],u1=x[j+n],u2=x[j+2*(long long)n],c0=x[j+3*(long long)n],c1=x[j+4*(long long)n],c2=x[j+5*(long long)n],ct0=x[j+6*(long long)n],ct1=x[j+7*(long long)n],ct2=x[j+8*(long long)n],s0=x[j+9*(long long)n],s1=x[j+10*(long long)n],s2=x[j+11*(long long)n];
  r[0]+=mu*(s*u0+m*s0);r[1]+=mu*ct*u1+mu*m*ct2;r[2]+=lam*c*u1+lam*m*c2;r[3]+=(lam+2*mu)*m*u0;
  r[4]+=(lam+2*mu)*s*u1+mu*m*s1+lam*ct*c2+mu*c*ct2;r[5]+=lam*ct*u0;r[6]+=mu*c*u0;r[7]+=mu*m*u1;
  r[8]+=mu*s*u2+(lam+2*mu)*m*s2+lam*c*ct1+mu*ct*c1;r[9]+=lam*m*ct0;r[10]+=mu*m*c0;r[11]+=mu*m*u2;
 }
 for(int k=0;k<12;k++)out[t+(long long)k*n]=r[k];}
extern "C" __global__ void contract_x(const long long* bg,const long long* physical,const int* ids,const double* a,const scratch_t* x,double* out,int ne,int n,int nx,int ny,int nz){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=ne)return;int row=bg[t],ix=row/(ny*nz);double r[3]={0.};
 for(int q=0;q<5;q++){int at=ids[ix*5+q];if(at<0)continue;long long j=row+(at-ix)*ny*nz;
  for(int i=0;i<3;i++)for(int k=0;k<4;k++)r[i]+=a[k*nx*5+ix*5+q]*x[j+(long long)(i*4+k)*n];}
 for(int i=0;i<3;i++)out[physical[t+(long long)i*ne]]=r[i];}
'''

class ExteriorStencilGPU:
    def __init__(self,rectangle,background_ids,physical_ids,*,variant='thread'):
        import cupy as cp
        self.cp=cp;self.rectangle=rectangle;self.variant=variant;order=np.argsort(background_ids);self.bg=cp.asarray(np.asarray(background_ids)[order],dtype=cp.int64);self.ids=cp.asarray(np.asarray(physical_ids)[:,order].ravel(),dtype=cp.int64);self.ne=len(order);self.n=rectangle.n
        if variant not in ('thread','warp','sumfactor','sumfactor32'):raise ValueError('Explicit stencil execution variant required')
        self.lines=[tuple(cp.asarray(v) for v in line_stencils(f)) for f in rectangle.forms];self.u=cp.empty((self.n,3),dtype=cp.float64,order='F');module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.embed=module.get_function('embed');self.gather=module.get_function('gather');self.add=module.get_function('add');self.closed=False
        if variant.startswith('sumfactor'):
            dtype=cp.float32 if variant=='sumfactor32' else cp.float64;self.work=[cp.empty((self.n,12),dtype=dtype,order='F') for _ in range(2)];prefix='typedef float scratch_t;\n' if dtype==cp.float32 else 'typedef double scratch_t;\n';mod=cp.RawModule(code=prefix+SUM_CODE,options=('--std=c++11','--fmad=false'));self.contract=[mod.get_function('contract_'+axis) for axis in ('z','y','x')]
        else:self.kernel=module.get_function('stencil_'+variant)
    def apply(self,x,y):
        self.u.fill(0.);self.embed(((self.ne*3+255)//256,),(256,),(self.bg,self.ids,x,self.u,np.int32(self.ne),np.int32(self.n)))
        if self.variant.startswith('sumfactor'):
            n=np.int32(self.n);nx,ny,nz=map(np.int32,self.rectangle.shape);grid=((self.n+255)//256,)
            self.contract[0](grid,(256,),(*self.lines[2],self.u,self.work[0],n,nz))
            self.contract[1](grid,(256,),(*self.lines[1],self.work[0],self.work[1],n,ny,nz,np.float64(self.rectangle.lam),np.float64(self.rectangle.mu)))
            self.contract[2](((self.ne+255)//256,),(256,),(self.bg,self.ids,*self.lines[0],self.work[1],y,np.int32(self.ne),n,nx,ny,nz));return
        ids=[a[0] for a in self.lines];values=[a[1] for a in self.lines];threads=1 if self.variant=='thread' else 32
        self.kernel(((self.ne*threads+255)//256,),(256,),(self.bg,self.ids,*ids,*values,self.u,y,np.int32(self.ne),np.int32(self.n),np.int32(self.rectangle.shape[1]),np.int32(self.rectangle.shape[2]),np.float64(self.rectangle.lam),np.float64(self.rectangle.mu)))
    def bytes(self):return self.u.nbytes+self.ids.nbytes+self.bg.nbytes+sum(a.nbytes+b.nbytes for a,b in self.lines)+sum(a.nbytes for a in getattr(self,'work',[]))

def mechanical_device_forecast(shape,exterior_count,patches,variant):
    """Actual persistent array upper bound, including sum-factor scratch."""
    n=int(np.prod(shape));size=24*n+32*exterior_count+180*sum(shape)
    if variant.startswith('sumfactor'):size+=24*n*(4 if variant=='sumfactor32' else 8)
    for p in patches:
        A=p['matrix'];rows=len(p['ids'])
        size+=24*rows+12*A.nnz+4*(rows+1)
    return int(size)


class RegularDefectMechanical:
    def __init__(self,plate,reference,*,variant='thread',budget_bytes=None):
        import cupy as cp
        from .defect_accelerated_gpu import SparseAction
        tick=time.perf_counter();self.cp=cp;self.n=plate.n;self.closed=False;self.parts=[];self.rectangle=RectangularElastic(reference.background.axes,plate.host_material,plate.host_tensor.quadrature)
        parts,report=patch_corrections(plate,reference,self.rectangle);forecast=mechanical_device_forecast(self.rectangle.shape,len(reference.exterior),parts,variant)
        if forecast>min(.65*cp.cuda.runtime.memGetInfo()[0],budget_bytes or float('inf')):raise MemoryError('Exact structured stiffness exceeds actual GPU headroom')
        # Independent patches have disjoint coordinates, so one block-diagonal
        # correction saves launches without introducing atomics or constraints.
        combined_ids=np.concatenate([p['ids'] for p in parts])
        if len(np.unique(combined_ids))!=len(combined_ids):raise ValueError('Patch correction coordinates overlap')
        parts=[dict(ids=combined_ids,matrix=sparse.block_diag([p['matrix'] for p in parts],format='csr'))]
        self.background=ExteriorStencilGPU(self.rectangle,reference.exterior_background,np.array([c[reference.exterior] for c in plate.columns]),variant=variant)
        for p in parts:
            self.parts.append(dict(ids=cp.asarray(p['ids'],dtype=cp.int64),op=SparseAction(p['matrix']),u=cp.empty((len(p['ids']),1),dtype=cp.float64,order='F'),v=cp.empty((len(p['ids']),1),dtype=cp.float64,order='F')))
        self.report=dict(report,variant=variant,exact_regular_tensor_stencil=True,full_3D_patch_physics=True,device_array_forecast_bytes=forecast,stored_bytes=self.bytes(),setup_s=time.perf_counter()-tick)
    def apply(self,x,y):
        y.fill(0.);self.background.apply(x,y)
        for p in self.parts:
            n=p['ids'].size;self.background.gather(((n+255)//256,),(256,),(p['ids'],x,p['u'],np.int32(n)));p['op'].apply(p['u'],p['v']);self.background.add(((n+255)//256,),(256,),(p['ids'],p['v'],y,np.int32(n)))
    def bytes(self):return self.background.bytes()+sum(p['op'].bytes+sum(p[k].nbytes for k in ('ids','u','v')) for p in self.parts)
    def bind_stream(self,s):pass
    def close(self):
        if not self.closed:
            for p in self.parts:p['op'].close()
            self.closed=True
