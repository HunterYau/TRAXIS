"""Separate fourth-order uniform filter and factorized smooth forcing.

Homogeneous filters reuse the existing fourth/Chebyshev polynomial. The
forcing factors (I-H² p(H²A) A)b and (s+H²s''/12) match s-A s terms through
H^4; their difference from the unfactorized formula is O(H^6) per update.
This is an independently derived fourth-order forcing variant, NOT a new
physical excitation or a claimed published regional LTS theorem.
One kernel suffices for broadband; actual electrode voltage remains s.
"""
import numpy as np
from numpy.polynomial import Polynomial
from .fourth_lts_research import cheb4_coefficients
from .defect_accelerated_gpu import EquivalentUniformLF2


def coefficients(method='fourth',stages=3,nu=.05):
    if method=='fourth':return (1/12,)
    if method=='cheb4':return cheb4_coefficients(stages,nu)
    raise ValueError('Explicit fourth/cheb4 method required')


def scalar_cutoff(method='fourth',stages=3,nu=.05):
    c=coefficients(method,stages,nu);b=Polynomial([0.,1.]+[-v for v in c]);roots=np.r_[b.roots(),(b-4).roots()]
    positive=[float(z.real) for z in roots if abs(z.imag)<1e-8 and z.real>1e-7]
    limit=min(positive)
    # Monomial evaluation near the high-stage end root loses digits. Retain
    # an explicit numerical root allowance, not a time-step halving policy.
    if method=='cheb4':limit*=1-1e-9
    # Do not jump across an unstable gap to a later polynomial lobe.
    x=np.linspace(limit/10000,limit*(1-1e-8),4096);values=b(x)
    if values.min()<=0 or values.max()>4+1e-10:raise ArithmeticError('Disconnected/invalid scalar filter interval')
    return limit


def accepted_step(H,certificate,receipt,*,method='fourth',stages=3,nu=.05):
    if H<=0 or not np.isfinite(H):raise ValueError('Positive finite step required')
    from .defect_run_integrity import positive_spectrum,temporal_step
    positive_spectrum(certificate);reference_H=temporal_step(receipt,H)
    # Corrected block inverse error allowance, separate from physical bound.
    inflation=1+2e-12;threshold=scalar_cutoff(method,stages,nu);score=H*H*certificate['lambda_upper_s2']*inflation
    if score>=threshold:raise ArithmeticError(f'STABILITY FAILED: filter score {score} >= connected theoretical cutoff {threshold}; no propagation or automatic halving')
    if not receipt.get('qualified') or receipt['method']!=method or 'H_s' not in receipt or abs(reference_H-H)>H*1e-12:raise ArithmeticError('Matching component temporal receipt required')
    if method=='cheb4' and (receipt.get('stages',stages)!=stages or receipt.get('nu',nu)!=nu):raise ArithmeticError('Temporal receipt covers a different Chebyshev polynomial')
    return dict(accepted=True,H_s=H,score=score,threshold=threshold,method=method,stages=stages,step_changed=False,automatic_halving=False,mass_solve_allowance_relative=2e-12,full_layout_temporal_qualified=False)


def burst_sources(config,N,H):
    """Return actual source and numerical fourth-order forcing source, both V."""
    t=np.arange(N+1)*H;actual={};corrected={}
    for f in config['frequencies_hz']:
        T=5/f;nu=2*np.pi*f*np.array([1.,1.2,.8]);a=np.array([.5,-.25,-.25]);basis=np.sin(t[:,None]*nu[None,:]);active=t<=T+H*1e-10
        s=basis@a;v=basis@(a*(1-H*H*nu*nu/12));s[~active]=0.;v[~active]=0.;s[0]=v[0]=0.
        # Restore exact endpoints when the common grid deliberately aligns.
        end=int(round(T/H))
        if end<=N and abs(end*H-T)<H*1e-8:s[end]=v[end]=0.
        actual[f]=s;corrected[f]=v
    return actual,corrected


CODE=r'''
extern "C" __global__ void fourth_step(double* old,double* u,const double* au,const double* correction,
 const double* drive,const double* sample,double H2,double H4,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double previous=u[i];u[i]=((previous+previous-old[i])-H2*au[i])+H4*correction[i]+H2*drive[i]*sample[0];old[i]=previous;}}
extern "C" __global__ void fourth_out(const double* old,const double* u,const double* au,const double* correction,
 const double* drive,const double* sample,double* out,double H2,double H4,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=((u[i]+u[i]-old[i])-H2*au[i])+H4*correction[i]+H2*drive[i]*sample[0];}
'''


class PolynomialUniform(EquivalentUniformLF2):
    def __init__(self,plate,partition,force,H,*,method='fourth',stages=3,nu=.05,**kwargs):
        super().__init__(plate,partition,force,**kwargs);self.H=H;self.method=method;self.coeff=coefficients(method,stages,nu);cp=self.cp
        self.second=cp.empty_like(self.drive);self.v=cp.empty_like(self.drive);self.temp=cp.empty_like(self.drive)
        self.axpy=cp.ElementwiseKernel('float64 x,float64 y,float64 a,float64 b','float64 z','z=a*x+b*y;','defect_filter_axpy64')
        # Only setup actions: apply the same filter to the mechanical load.
        self.owner.apply(self.drive,self.second);cp.multiply(self.second,self.coeff[-1],out=self.v)
        for c in self.coeff[-2::-1]:self.owner.apply(self.v,self.temp);self.axpy(self.temp,self.second,H*H,c,self.v)
        self.axpy(self.drive,self.v,1.,-H*H,self.drive)
        self.update_polynomial=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false')).get_function('fourth_step')
        self.out_polynomial=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false')).get_function('fourth_out')
        import hashlib
        from pathlib import Path
        self.time_fingerprint=hashlib.sha256(Path(__file__).read_bytes()+repr((method,stages,nu,H)).encode()).hexdigest()
    def _forces(self,u,H):
        self.owner.apply(u,self.acceleration);self.owner.apply(self.acceleration,self.second);self.cp.multiply(self.second,self.coeff[-1],out=self.v)
        for c in self.coeff[-2::-1]:self.owner.apply(self.v,self.temp);self.axpy(self.temp,self.second,H*H,c,self.v)
    def apply(self,old,u,out,H,ratio,samples):
        if H!=self.H or ratio!=1:raise ValueError('Fixed polynomial uniform step required')
        self._forces(u,H);self.out_polynomial(((self.n+255)//256,),(256,),(old,u,self.acceleration,self.v,self.drive,samples,out,np.float64(H*H),np.float64(H**4),np.int32(self.n)))
    def advance(self,old,u,H,samples):
        if H!=self.H:raise ValueError('Filter load must match fixed time step')
        self._forces(u,H)
        self.update_polynomial(((self.n+255)//256,),(256,),(old,u,self.acceleration,self.v,self.drive,samples,np.float64(H*H),np.float64(H**4),np.int32(self.n)))


def reconstructed_fields(directory,physical,corrected,amplitudes,caps,driven,interval):
    """Reuse actual recorder/postprocessor; correct ONLY direct electrode term."""
    from .defect_scientific_post import reconstruct_probes
    from scipy.signal import resample_poly
    import h5py,json
    from pathlib import Path
    path=reconstruct_probes(directory,corrected,1,amplitudes,caps,driven,interval)
    metadata=json.loads((Path(directory)/'phase-0/science/probe-metadata.json').read_bytes());H=metadata['H_s'];down=max(1,round(interval/H))
    with h5py.File(path,'r+') as output:
        output.attrs['complete']=False
        for f in corrected:
            for port in driven:
                direct=caps[port]*amplitudes[port]*(physical[f]-corrected[f]);correction=resample_poly(direct,1,down) if down>1 else direct
                q=output[str(f)]['electrode_charge_c'];q[:,port]=q[:,port]+correction[:len(q)]
        output.attrs['time_integration']='Fourth-order polynomial, factorized O(H^6) forcing; direct charge uses actual electrode voltage'
        output.attrs['fourth_direct_charge_corrected']=True
        output.attrs['complete']=True
    return path


from .defect_accelerated_recording import AcceleratedScientificExecution


class PolynomialScientificExecution(AcceleratedScientificExecution):
    def __init__(self,plate,partition,H,source,amplitudes,stability,*,method='fourth',stages=3,nu=.05,temporal_receipt,features=None,**kwargs):
        decision=accepted_step(H,stability,temporal_receipt,method=method,stages=stages,nu=nu)
        operator=PolynomialUniform(plate,partition,plate.drive_force(amplitudes),H,method=method,stages=stages,nu=nu,
            native=kwargs.get('native',True),budget_bytes=kwargs.get('budget_bytes'),**(features or {}))
        # Compatibility field for the unchanged recorder constructor's step
        # guard. The original LF2 certificate stays nested and untouched.
        translated=dict(stability,physical_reference_certificate=stability,integrator_decision=decision,
            safe_lts2_coarse_cutoff_s=np.sqrt(decision['threshold']/(stability['lambda_upper_s2']*(1+2e-12))),
            executor_guard_is_polynomial_not_LF2=True)
        try:super().__init__(plate,partition,H,source,amplitudes,translated,features=features,prepared_operator=operator,**kwargs)
        except BaseException:operator.close();raise


from .defect_method_qualification import DiscreteBurst


class FactorizedBurst(DiscreteBurst):
    """All-mode closed solution of the actual one-kernel forcing variant."""
    def coefficients(self,f,mode):
        from .defect_workload_research import prescribed_profile
        from types import SimpleNamespace
        m=self.modal;model=m.model;H=self.H;T=5/f
        if not self.stable:raise ArithmeticError('Unstable filter')
        if abs(T/H-round(T/H))>1e-6:raise ValueError('Aligned source endpoints required')
        lift=prescribed_profile(model,f,mode);bi=model.bi.T@lift
        ku=model.k@lift+model.bi@(m.di.solve(bi.real)+1j*m.di.solve(bi.imag))+model.g*(model.g@lift)/model.cap
        f0=m.modes.T@(-m.p.T@ku);f2=m.modes.T@(-m.p.T@(model.m@lift))
        force=f0-m.omega**2*f2;direct=model.g@lift/model.cap+m.observation@f2
        nu=2*np.pi*f*np.array([1.,1.2,.8]);amp=np.array([.5,-.25,-.25])
        rhs=H*H*(1-H*H*self.curvature*m.omega**2)[:,None]*(1-H*H*nu**2/12)[None,:]*force[:,None]*amp
        weight=rhs/(self.b[:,None]-4*np.sin(nu*H/2)**2)
        natural=-weight@np.sin(nu*H)/np.sin(self.theta);obs=m.observation;natural*=obs
        carrier=(obs[:,None]*weight).sum(axis=0)+direct*amp
        qN=natural*np.sin(self.w*T);qprev=natural*np.sin(self.w*(T-H))+(obs[:,None]*weight)@np.sin(nu*(T-H))
        off=(qN*np.cos(self.theta)-qprev)/np.sin(self.theta)
        return SimpleNamespace(omega=np.r_[self.w,nu],sine=np.r_[natural,carrier],cosine=np.zeros(len(natural)+3,complex),duration_s=T,off_omega=self.w,off_sine=off,off_cosine=qN)
