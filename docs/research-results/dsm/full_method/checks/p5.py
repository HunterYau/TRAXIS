import json, numpy as np
from scipy.signal import hilbert, find_peaks
from examples import dsm_final_holdout as fh, dsm_holdout4_cmp as hc, dsm_full_method as fm, dsm_plate_fast as pf, dsm_stage6_second_hits as sh, dsm_rw_assemble as ra
D,dt=hc.direct('S1'); y=fh.method('S1'); mat=pf.Material(); P={k:np.array(v,float)/1e3 for k,v in sh.PZT8.items()}; S=np.array(fm.POS['S1']); d=lambda a,b: float(np.linalg.norm(a-b)); cg=lambda f: float(np.interp(f,mat.f,mat.cg))
loops={'S1-P1-S1':2*d(S,P['P1']),'S1-corner(0,0)-S1':2*d(S,np.zeros(2)),'S1-P2-S1':2*d(S,P['P2']),'S1-P8-S1':2*d(S,P['P8'])}; print('gap rim S1 to PZT P1 edge mm',1e3*(d(S,P['P1'])-.02-ra.R_PZT)); print('extra path mm',{k:round(v*1e3) for k,v in loops.items()}); out={}
for m in ('P5',):
    L=d(P['P1'],S)+d(S,P[m])
    for fc in (100e3,150e3,200e3,250e3,300e3):
        x=D[(m,fc)]; n=len(x); t=(np.arange(n)+1)*dt*1e6; e=np.abs(hilbert(x-y[(m,fc)][:n])); E=np.abs(hilbert(x)); W=(t<=400)&(t>60); c=cg(fc); t0=L/c*1e6
        # filter + burst delay: from the first strong envelope peak of the method single-scattering near the A0 time
        pk,_=find_peaks(E*W,height=.3*(E*W).max(),distance=int(8e-6/dt)); lag=min((t[p]-t0 for p in pk if t[p]-t0>-5),default=np.nan)
        q,_=find_peaks(e*W,height=.5*(e*W).max(),distance=int(10e-6/dt)); r=[(round(float(t[p]),0),round((t[p]-t0-lag)*1e-6*c*1e3),round(float(e[p]/(E*W).max()),4)) for p in q]
        out[f'{m}_{fc/1e3:g}']=r; print(m,int(fc/1e3),'A0 direct',round(t0),'delay',round(float(lag),1),'expected us',{k:round(t0+lag+v/c*1e6) for k,v in loops.items()},'residual peaks (us, extra mm, of signal peak)',r)
fm.jdump('C2_P5_residual.json',dict(loops_mm={k:v*1e3 for k,v in loops.items()},peaks=out))
