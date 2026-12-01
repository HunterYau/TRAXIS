"""Small-model, all-mode continuous-time voltage reference (not production MOR).

Five-cycle Hann-sine boundary motion is a sum of three sinusoids. Every
mechanical eigenmode is retained. Continuous voltage L2 integrals are
evaluated analytically in streamed blocks, so sampling/time-step error cannot
mask spatial-restriction errors. Dense eigensystems are strictly bounded.
"""
from types import SimpleNamespace
import time
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from .defect_workload_research import prescribed_profile


def harmonic_gram(omega_a,omega_b,duration):
    a=np.asarray(omega_a)[:,None];b=np.asarray(omega_b)[None,:];plus=(a+b)*duration;minus=(a-b)*duration
    ss=.5*duration*(np.sinc(minus/np.pi)-np.sinc(plus/np.pi))
    cc=.5*duration*(np.sinc(minus/np.pi)+np.sinc(plus/np.pi))
    sc=.25*duration*(plus*np.sinc(plus/(2*np.pi))**2+minus*np.sinc(minus/(2*np.pi))**2)
    return ss,cc,sc


def norm_squared(omega,sine,cosine,duration,batch=96):
    omega=np.asarray(omega);sine=np.asarray(sine);cosine=np.asarray(cosine);total=0.;absolute=0.
    for start in range(0,len(omega),batch):
        ids=slice(start,start+batch);ss,cc,sc=harmonic_gram(omega[ids],omega,duration)
        # Cross term is computed in one orientation and doubled after summing.
        terms=(np.vdot(sine[ids],ss@sine),np.vdot(cosine[ids],cc@cosine),2*np.vdot(sine[ids],sc@cosine))
        total+=sum(z.real for z in terms)
        absolute+=float(abs(sine[ids])@(abs(ss)@abs(sine))+abs(cosine[ids])@(abs(cc)@abs(cosine))+2*abs(sine[ids])@(abs(sc)@abs(cosine)))
    tolerance=(32+2*len(omega))*np.finfo(float).eps*max(absolute,1e-300)
    if total < -tolerance:raise ArithmeticError('Negative continuous norm beyond roundoff')
    return max(float(total),0.),float(tolerance)


class ModalCoupon:
    def __init__(self,model,projection):
        tick=time.perf_counter();n=projection.shape[1]
        if not 1<=n<=1600:raise MemoryError('All-mode analytic verifier restricted to <=1600 free DOFs')
        self.model=model;self.p=projection
        di=splu(model.di);bi=projection.T@model.bi
        kg=projection.T@model.k@projection;g=np.asarray(projection.T@model.g)
        k=kg.toarray()+bi@di.solve(bi.T.toarray())+np.outer(g,g)/model.cap
        mass=(projection.T@model.m@projection).toarray()
        asym=np.linalg.norm(k-k.T)/np.linalg.norm(k)
        if asym>1e-11:raise ArithmeticError('Small reference stiffness must be symmetric')
        values,modes=eigh((k+k.T)/2,mass)
        if values[0]<=0:raise ArithmeticError('Clamped small coupon must have no rigid modes')
        self.omega=np.sqrt(values);self.modes=modes;self.observation=modes.T@g/model.cap
        # Avoid a full dense physical stiffness. Electrical Schur remains exact.
        self.di=di;self.report=dict(free_dofs=n,retained_all_modes=True,preprocessing_s=time.perf_counter()-tick,
            ordinary_cfl_s=2/self.omega[-1],mass_orthogonality_relative=float(np.linalg.norm(modes.T@mass@modes-np.eye(n))/np.sqrt(n)))

    def coefficients(self,frequency,mode):
        m=self.model;lift=prescribed_profile(m,frequency,mode);w=2*np.pi*frequency
        ku=m.k@lift+m.bi@(self.di.solve((m.bi.T@lift).real)+1j*self.di.solve((m.bi.T@lift).imag))+m.g*(m.g@lift)/m.cap
        f0=self.modes.T@(-self.p.T@ku);f2=self.modes.T@(-self.p.T@(m.m@lift))
        return hann_coefficients(self.omega,self.observation,f0,f2,m.g@lift/m.cap,frequency)


def hann_coefficients(omega,observation,f0,f2,direct,frequency):
    omega=np.asarray(omega);duration=5/frequency;w=2*np.pi*frequency
    nu=np.array([w,w+2*np.pi/duration,w-2*np.pi/duration]);amplitude=np.array([.5,-.25,-.25]);den=omega[:,None]**2-nu[None,:]**2
    if np.min(abs(den)/np.maximum(omega[:,None]**2,nu[None,:]**2))<1e-8:
        raise ArithmeticError('Near-exact carrier resonance requires a separate stable resonant expression')
    weight=np.asarray(observation)[:,None]*(np.asarray(f0)[:,None]-nu[None,:]**2*np.asarray(f2)[:,None])*amplitude[None,:]/den
    natural=-np.sum(weight*nu[None,:]/omega[:,None],axis=1);carrier=weight.sum(axis=0)+direct*amplitude
    return SimpleNamespace(omega=np.r_[omega,nu],sine=np.r_[natural,carrier],cosine=np.zeros(len(natural)+3,complex),
        natural_omega=omega,natural_sine=natural,duration_s=duration)


def compare_voltage(reference,candidate,recording=350e-6):
    T=reference.duration_s
    if T!=candidate.duration_s or T>=recording:raise ValueError('Matching source with nonzero ringdown required')
    def energy(record):
        on,t1=norm_squared(record.omega,record.sine,record.cosine,T)
        w=record.natural_omega;b=record.natural_sine
        off,t2=norm_squared(w,b*(np.cos(w*T)-1),b*np.sin(w*T),recording-T)
        return on+off,t1+t2
    denominator,noise=energy(reference)
    combined=SimpleNamespace(omega=np.r_[reference.omega,candidate.omega],sine=np.r_[-reference.sine,candidate.sine],
        cosine=np.r_[-reference.cosine,candidate.cosine],natural_omega=np.r_[reference.natural_omega,candidate.natural_omega],
        natural_sine=np.r_[-reference.natural_sine,candidate.natural_sine])
    numerator,roundoff=energy(combined)
    return dict(raw_complex_voltage_l2_error_percent=100*np.sqrt(numerator/max(denominator,1e-300)),
        roundoff_adjusted_error_percent=100*np.sqrt((numerator+roundoff)/max(denominator,1e-300)),
        squared_error_roundoff_floor_percent=100*np.sqrt(roundoff/max(denominator,1e-300)),recording_s=recording,
        continuous_integral=True,all_eigenmodes_retained=True)
