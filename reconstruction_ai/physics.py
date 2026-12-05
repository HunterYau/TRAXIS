"""Acquired-only residual-envelope DAS and correlation/ellipse RAPID features.

These are localization indices, never depth labels or probabilities. Isotropic
single-mode straight-path assumptions must be explicitly justified in metadata.
"""
import numpy as np
from scipy.signal import hilbert
import torch


def physics_maps(observation, metadata, size, mode="both", missing="error"):
    if mode not in ("das","rapid","both") or missing not in ("error","mask"):
        raise ValueError("invalid physics mode/policy")
    x=observation["signals"].detach().cpu().numpy()
    context=observation["context"].detach().cpu().numpy()
    mask=observation["observed"].detach().cpu().numpy()
    if x.shape[0] != 1:
        raise ValueError("generate each specimen's physics features before batching")
    result=np.zeros((4,size,size),np.float64)
    counts={"das":0,"rapid":0}
    problems=[]
    meta=metadata or {}
    def fail(reason):
        if missing=="error": raise ValueError(reason)
        problems.append(reason)
    if meta.get("path_model") != "isotropic_single_mode" or not meta.get("assumption_source"):
        fail("explicit isotropic_single_mode justification required for physics maps")
        return torch.tensor(result,dtype=torch.float32)[None],{"valid_records":counts,"missing":problems}
    yy,xx=np.meshgrid((np.arange(size)+.5)/size,(np.arange(size)+.5)/size,indexing="ij")
    for j in np.flatnonzero(mask[0]):
        raw,residual=x[0,j].astype(np.float64)
        c=context[0,j].astype(np.float64)
        if not np.isfinite(raw).all() or not np.isfinite(residual).all() or not np.isfinite(c).all():
            raise ValueError("nonfinite acquired physics inputs")
        if c[-1] != 1 or meta.get("baseline_matched") is not True:
            fail("physics maps require an explicitly matched healthy baseline")
            continue
        w,h=c[7:9]
        tx,rx=c[:2]*[w,h],c[2:4]*[w,h]
        dtx=np.hypot(xx*w-tx[0],yy*h-tx[1])
        drx=np.hypot(xx*w-rx[0],yy*h-rx[1])
        dt,t0,freq=c[5]*1e-6,c[6]*1e-3,c[4]*1e6
        if min(w,h,dt,freq)<=0 or np.any(c[:4]<0) or np.any(c[:4]>1):
            raise ValueError("invalid physical coordinates, dimensions, sampling or frequency")
        if mode in ("das","both"):
            velocities=meta.get("group_velocity_m_s",{})
            matches=[float(v) for k,v in velocities.items() if np.isclose(float(k),freq,rtol=1e-6,atol=.01)]
            delay=meta.get("packet_delay_s")
            if (len(matches)!=1 or not np.isfinite(matches[0]) or matches[0]<=0
                    or delay is None or not np.isfinite(delay) or not meta.get("velocity_source") or not meta.get("wave_mode")):
                fail("DAS requires mode, calibrated per-frequency group velocity/source and packet_delay_s")
            else:
                positions=((dtx+drx)/matches[0]+float(delay)-t0)/dt
                valid=(positions>=0)&(positions<=raw.size-1)
                envelope=np.abs(hilbert(residual))
                result[0]+=np.where(valid,np.interp(positions,np.arange(raw.size),envelope),0)
                result[1]+=valid
                counts["das"]+=1
        if mode in ("rapid","both"):
            beta=meta.get("rapid_beta")
            window=meta.get("correlation_window_s")
            if beta is None or not np.isfinite(beta) or beta<=1 or window is None or len(window)!=2 or not np.isfinite(window).all() or window[0]>=window[1]:
                fail("RAPID requires rapid_beta > 1 and an explicit correlation_window_s")
                continue
            time=t0+np.arange(raw.size)*dt
            selected=(time>=window[0])&(time<=window[1])
            a,b=raw[selected],(raw-residual)[selected]
            if len(a)<3:
                fail("RAPID correlation window has fewer than three acquired samples")
                continue
            a,b=a-a.mean(),b-b.mean()
            norm=np.linalg.norm(a)*np.linalg.norm(b)
            if norm<=np.finfo(float).tiny:
                fail("RAPID correlation undefined for constant acquired/baseline signal")
                continue
            di=1-np.clip(np.dot(a,b)/norm,-1,1)
            distance=np.linalg.norm(tx-rx)
            if distance<=0: raise ValueError("RAPID requires distinct sensor positions")
            ratio=(dtx+drx)/distance
            weight=np.clip((beta-ratio)/(beta-1),0,1)
            result[2]+=di*weight
            result[3]+=weight
            counts["rapid"]+=1
    # Mean evidence uses the same available subset at each pixel. Coverage is
    # returned independently: zero evidence is not mistaken for full coverage.
    result[0]=np.divide(result[0],result[1],out=np.zeros_like(result[0]),where=result[1]>0)
    if counts["rapid"]: result[2]/=counts["rapid"]
    for index,key in ((1,"das"),(3,"rapid")):
        if counts[key]: result[index]/=counts[key]
    return torch.tensor(result,dtype=torch.float32)[None],{"valid_records":counts,"missing":problems}


def attach_physics(observation,sample,config):
    if config.physics_mode=="none": return observation,{"enabled":False}
    maps,status=physics_maps(observation,sample.get("physics"),config.output_size,config.physics_mode,config.physics_missing)
    return {**observation,"physics_maps":maps},{"enabled":True,**status}
