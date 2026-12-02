"""Fine *component* continuous voltage verifier with explicit modal-tail bounds.

No time marching, plate construction, interpolation of measured responses or
training data. Exact static inverse moments retain the omitted modes' forced
response; the natural-response remainder is bounded separately. Bounds are
numerical certificates conditional on checked sparse LDL inertia, eigenpair
residuals and FP64 static solves, not interval arithmetic certificates.
"""
import time
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, eigsh, LinearOperator
from .defect_workload_research import prescribed_profile
from .defect_extruded_optimization import solve_real_factor


def hann_rational(lam, frequency):
    """Sum a_j nu_j/(lambda-nu_j^2), avoiding cancelling cubic moments."""
    w=2*np.pi*frequency;d=w/5
    return -.5*w*d*d*(3*lam+w*w-d*d)/((lam-w*w)*(lam-(w+d)**2)*(lam-(w-d)**2))


def transient_tail_l2_bound(natural_amplitude,carrier_amplitude,floor,frequency,recording=350e-6):
    """Positive disjoint-window bound, using oscillatory single-mode norms.

    On-window sin has squared norm <=T/2+1/(4*omega_min). Off-window
    sin(w(t+T))-sin(wt) has amplitude <=2 and arbitrary phase, with squared
    norm <=4*(D/2+1/(2*omega_min)). Carrier sinusoids have 4/5/6 complete
    cycles, hence EXACT squared norm T/2. Combine disjoint windows by RSS,
    not by adding their norms. No unknown modal phases are fitted.
    """
    T=5/frequency;D=recording-T;omega=np.sqrt(floor)
    if min(floor,frequency)>0 and D>0 and min(natural_amplitude,carrier_amplitude)>=0:
        on=natural_amplitude*np.sqrt(T/2+1/(4*omega))+carrier_amplitude*np.sqrt(T/2)
        off=2*natural_amplitude*np.sqrt(D/2+1/(2*omega))
        return float(np.hypot(on,off))
    raise ValueError('Positive frequency/floor, nonnegative tails and nonzero ringdown required')


class FineTransientReference:
    def __init__(self,model,projection,*,modes=96,moments=8):
        tick=time.perf_counter();self.model=model;self.p=projection.tocsc();self.n=self.p.shape[1]
        # This is intentionally NOT a shortened plate simulation entry point.
        if np.ptp(model.host.points_m[:,:2],axis=0).max()>.0060000001 or self.n>50000:
            raise ValueError('Verifier restricted to the frozen 6-mm component')
        if not 16<=modes<=512 or not 3<=moments<=12:raise ValueError('Bounded component spectrum/moments required')
        self.m=(self.p.T@model.m@self.p).tocsc();self.ke=(self.p.T@model.k@self.p).tocsc()
        self.bi=(self.p.T@model.bi).tocsc();self.g=np.asarray(self.p.T@model.g);self.c=self.g/model.cap
        self.di=splu(model.di);self.mass=splu(self.m,permc_spec='MMD_AT_PLUS_A');self.moments=moments
        self.scale=np.sqrt(np.maximum(abs(self.ke.diagonal()),1e-100))
        self.esi=1/np.sqrt(model.di.diagonal());self.vsi=1/np.sqrt(model.cap)
        self.b=sparse.diags(1/self.scale)@self.bi@sparse.diags(self.esi)
        self.dg=sparse.csc_matrix((self.g/self.scale*self.vsi)[:,None])
        self.ed=sparse.diags(self.esi)@model.di@sparse.diags(self.esi)
        self.factor=self.factor_at(0.)
        kop=LinearOperator((self.n,self.n),matvec=self.stiffness,matmat=self.stiffness,dtype=float)
        inv=LinearOperator((self.n,self.n),matvec=self.solve,matmat=self.solve,dtype=float)
        val,v=eigsh(kop,M=self.m,k=modes,sigma=0.,OPinv=inv,tol=2e-11,ncv=min(self.n,2*modes+16))
        order=np.argsort(val);val=val[order];v=v[:,order]
        residual=np.linalg.norm(self.stiffness(v)-(self.m@v)*val[None,:])/np.linalg.norm(self.stiffness(v))
        ortho=np.linalg.norm(v.T@(self.m@v)-np.eye(modes))/np.sqrt(modes)
        if val.min()<=0 or max(residual,ortho)>2e-7:raise ArithmeticError(('Fine component eigenpairs failed',residual,ortho))
        gaps=np.diff(val)/val[:-1];choices=np.flatnonzero(gaps>1e-6)
        if not len(choices):raise ArithmeticError('No separated eigenvalue for tail inertia')
        index=int(choices[-1]);self.floor=float((val[index]+val[index+1])/2)
        inertia_factor=self.factor_at(self.floor)
        diagonal=inertia_factor.U.diagonal()
        if not np.array_equal(inertia_factor.perm_r,inertia_factor.perm_c):raise ArithmeticError('Inertia requires symmetric permutations')
        ldlt_error=sparse.linalg.norm(inertia_factor.U-sparse.diags(diagonal)@inertia_factor.L.T)/sparse.linalg.norm(inertia_factor.U)
        negative=int(np.sum(diagonal<0))-len(model.inside)-1
        if ldlt_error>2e-9 or negative!=index+1:raise ArithmeticError(('Numerical LDL inertia failed',negative,index+1,ldlt_error))
        del inertia_factor
        self.lam=val[:index+1];self.v=v[:,:index+1];self.obs=self.v.T@self.c
        self.compliance=float(self.c@self.solve(self.c));low=np.sum(self.obs**2/self.lam)
        self.ctail=np.sqrt(max(0.,self.compliance-low)+2e-11*(abs(self.compliance)+abs(low)))
        c0=solve_real_factor(self.mass,self.c)-self.v@self.obs
        self.c_tail_norms=self.inverse_tail_norms(c0)
        self.report=dict(mechanical_dofs=self.n,modes_computed=modes,modes_retained=index+1,
            tail_floor_hz=np.sqrt(self.floor)/(2*np.pi),numerical_inertia=negative,ldlt_relative_error=ldlt_error,
            eigen_residual=residual,mass_orthogonality=ortho,static_moments=moments,
            preprocessing_s=time.perf_counter()-tick,input_spatial_discretization_preserved=True,time_marching=False,
            reference='Original full consistent mass/electrical equations; exact voltage symmetry where eligible',
            certificate_scope='Numerically checked inertia/eigenpairs/static solves, not interval arithmetic')

    def factor_at(self,shift):
        n=self.n;ne=len(self.model.inside);s=sparse.diags(1/self.scale)
        mechanical=s@(self.ke-shift*self.m)@s
        a=sparse.bmat([[mechanical,self.b,self.dg],[self.b.T,-self.ed,sparse.csc_matrix((ne,1))],
                      [self.dg.T,sparse.csc_matrix((1,ne)),sparse.csc_matrix([[-1.]])]],format='csc')
        return splu(a,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True,'Equil':False})

    def solve(self,rhs):
        rhs=np.asarray(rhs);one=rhs.ndim==1
        if one:rhs=rhs[:,None]
        padded=np.vstack([rhs/self.scale[:,None],np.zeros((len(self.model.inside)+1,rhs.shape[1]))])
        out=solve_real_factor(self.factor,padded)[:self.n]/self.scale[:,None]
        return out[:,0] if one else out

    def stiffness(self,x):
        y=self.ke@x+self.bi@solve_real_factor(self.di,self.bi.T@x)
        return y+self.g*(self.g@x)/self.model.cap if x.ndim==1 else y+self.g[:,None]*(self.g@x)[None,:]/self.model.cap

    def deflate(self,r):
        for _ in range(2):r=r-self.v@(self.v.T@(self.m@r))
        return r

    def inverse_tail_norms(self,x):
        sequence=[self.deflate(x)]
        for _ in range(3):sequence.append(self.deflate(self.solve(self.m@sequence[-1])))
        norms={}
        for j in range(6):
            a=j//2;b=(j+1)//2
            value=float(np.vdot(sequence[a],self.m@sequence[b]).real)
            if value < -1e-12*abs(np.vdot(sequence[a],self.m@sequence[a])):raise ArithmeticError('Negative inverse energy moment')
            norms[j/2]=np.sqrt(max(0.,value))*(1+2e-8)
        return norms

    def coefficients(self,frequency,mode,recording=350e-6):
        tick=time.perf_counter();model=self.model;lift=prescribed_profile(model,frequency,mode)
        ku=model.k@lift+model.bi@solve_real_factor(self.di,model.bi.T@lift)+model.g*(model.g@lift)/model.cap
        b2=solve_real_factor(self.mass,-self.p.T@(model.m@lift))
        force=-self.p.T@ku-self.stiffness(b2)
        hi=self.v.T@force;ci=self.obs;lam=self.lam
        h_tail_norms=self.inverse_tail_norms(solve_real_factor(self.mass,force)-self.v@hi)
        # Deflate before accumulating inverse moments: subtracting two large
        # scalar moments becomes inaccurate at high moment order.
        r=self.solve(force-self.m@(self.v@hi));moments=[];tail_norms={}
        for j in range(self.moments):
            for _ in range(2):r-=self.v@(self.v.T@(self.m@r))
            moments.append(self.c@r)
            if j<2:
                total=float(np.vdot(r,self.m@r).real)
                tail_norms[j+1]=np.sqrt(max(0.,total))*(1+2e-8)
            r=self.solve(self.m@r)
        w=2*np.pi*frequency;d=w/5;nu=np.array([w,w+d,w-d]);a=np.array([.5,-.25,-.25]);rat=nu**2/self.floor
        if rat.max()>=1:raise ArithmeticError('Tail floor must exceed complete Hann carrier band')
        carrier=[];carrier_bound=[];direct=model.g@lift/model.cap+self.c@b2
        for n,weight,ratio in zip(nu,a,rat):
            exact_low=np.sum(ci*hi/(lam-n*n));tail=0j
            for j,moment in enumerate(moments):tail+=(n*n)**j*moment
            carrier.append(weight*(direct+exact_low+tail))
            cb=min(self.ctail*tail_norms[m]*self.floor**(m-.5)*ratio**self.moments/(1-ratio) for m in (1,2))
            carrier_bound.append(abs(weight)*cb)
        common=.5*w*d*d*(3+(w*w-d*d)/self.floor)/np.prod(1-rat)
        natural_bound=min(self.ctail*tail_norms[1]*common/self.floor,self.ctail*tail_norms[2]*common,
            *(self.c_tail_norms[a]*h_tail_norms[2.5-a]*common for a in self.c_tail_norms))
        natural=-ci*hi/np.sqrt(lam)*hann_rational(lam,frequency)
        duration=5/frequency
        bound=transient_tail_l2_bound(natural_bound,sum(carrier_bound),self.floor,frequency,recording)
        coeff=SimpleNamespace(omega=np.r_[np.sqrt(lam),nu],sine=np.r_[natural,carrier],cosine=np.zeros(len(lam)+3,complex),
            natural_omega=np.sqrt(lam),natural_sine=natural,duration_s=duration)
        return coeff,dict(absolute_voltage_l2_tail_bound=float(bound),natural_amplitude_tail_bound_v=float(natural_bound),
            carrier_amplitude_remainder_bound_v=float(sum(carrier_bound)),coefficient_s=time.perf_counter()-tick,
            temporal_discretization_error=0.,recording_s=recording,modal_tail_included=True)
