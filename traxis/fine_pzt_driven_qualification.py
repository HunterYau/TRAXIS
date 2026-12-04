"""Fine-component prescribed-electrode charge verification, no time marching.

Mechanical short-circuit Ksc and the ORIGINAL capacitance are used. The
direct C*V term is not allowed to hide error in mechanical charge g.T*u.
"""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .fine_pzt_qualification import BoundedFineTransient
from .defect_extruded_optimization import solve_real_factor
from .defect_fine_transient_reference import hann_rational,transient_tail_l2_bound


class FineDrivenCharge(BoundedFineTransient):
    operator_family='prescribed_voltage'
    def stiffness(self,x):
        return self.ke@x+self.bi@solve_real_factor(self.di,self.bi.T@x)

    def factor_at(self,shift):
        ne=len(self.model.inside);s=sparse.diags(1/self.scale)
        mechanical=s@(self.ke-shift*self.m)@s
        # The decoupled -1 block preserves the inertia bookkeeping while
        # removing open-electrode mechanical feedback for prescribed voltage.
        a=sparse.bmat([[mechanical,self.b,sparse.csc_matrix((self.n,1))],
            [self.b.T,-self.ed,sparse.csc_matrix((ne,1))],
            [sparse.csc_matrix((1,self.n)),sparse.csc_matrix((1,ne)),sparse.csc_matrix([[-1.]])]],format='csc')
        return splu(a,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True,'Equil':False})

    def refresh_tail(self):
        self.c=self.g.copy()  # mechanical charge, not voltage or normalized C
        super().refresh_tail()
        if hasattr(self,'_drive_data'):del self._drive_data

    def charge_coefficients(self,frequency,recording=350e-6):
        tick=time.perf_counter();ci=self.obs;lam=self.lam
        # Same physical electrode load at all carrier frequencies: these
        # static inverse moments are mathematically identical, so reuse them.
        if not hasattr(self,'_drive_data'):
            force=-self.g;hi=self.v.T@force
            h_tail=self.inverse_tail_norms(solve_real_factor(self.mass,force)-self.v@hi)
            r=self.solve(force-self.m@(self.v@hi));moments=[];tail_norms={}
            for j in range(self.moments):
                r=self.deflate(r);moments.append(self.c@r)
                if j<2:tail_norms[j+1]=np.sqrt(max(0.,float(np.vdot(r,self.m@r).real)))*(1+2e-8)
                r=self.solve(self.m@r)
            self._drive_data=(hi,h_tail,moments,tail_norms)
        hi,h_tail,moments,tail_norms=self._drive_data
        w=2*np.pi*frequency;d=w/5;nu=np.array([w,w+d,w-d]);amp=np.array([.5,-.25,-.25]);rat=nu**2/self.floor
        if rat.max()>=1:raise ArithmeticError('Carrier exceeds certified tail floor')
        carrier=[];carrier_bounds=[]
        for n,a,ratio in zip(nu,amp,rat):
            tail=sum((n*n)**j*m for j,m in enumerate(moments))
            carrier.append(a*(np.sum(ci*hi/(lam-n*n))+tail))
            cb=min(self.ctail*tail_norms[m]*self.floor**(m-.5)*ratio**self.moments/(1-ratio) for m in (1,2))
            carrier_bounds.append(abs(a)*cb)
        common=.5*w*d*d*(3+(w*w-d*d)/self.floor)/np.prod(1-rat)
        nb=min(self.ctail*tail_norms[1]*common/self.floor,self.ctail*tail_norms[2]*common,
               *(self.c_tail_norms[a]*h_tail[2.5-a]*common for a in self.c_tail_norms))
        natural=-ci*hi/np.sqrt(lam)*hann_rational(lam,frequency)
        bound=transient_tail_l2_bound(nb,sum(carrier_bounds),self.floor,frequency,recording)
        mechanical=SimpleNamespace(omega=np.r_[np.sqrt(lam),nu],sine=np.r_[natural,carrier],
            cosine=np.zeros(len(lam)+3),natural_omega=np.sqrt(lam),natural_sine=natural,duration_s=5/frequency)
        # Q_top = C*V - g.T*u. Both its pieces are independently retained.
        full=SimpleNamespace(**vars(mechanical));full.sine=-mechanical.sine.copy();full.sine[-3:]+=self.model.cap*amp
        full.natural_sine=-mechanical.natural_sine.copy()
        report=dict(absolute_charge_l2_tail_bound=float(bound),natural_amplitude_tail_bound_c=float(nb),
            carrier_remainder_bound_c=float(sum(carrier_bounds)),coefficient_s=time.perf_counter()-tick,
            recording_s=recording,units='Coulomb at unit prescribed electrode voltage',capacitance_f=self.model.cap,
            temporal_discretization_error=0.,modal_tail_included=True)
        return dict(mechanical_charge=mechanical,full_electrode_charge=full),report
