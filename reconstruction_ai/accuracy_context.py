"""Reviewed physical compatibility and explicit missing-value conditioning."""
import numpy as np
import torch

from .physics import packet_delay

OBSERVABLES=("voltage_v","displacement_m","velocity_m_s","strain","arbitrary")
DOMAINS=("simulation","experimental","surrogate","fixture")


def compatibility_signature(samples):
    return {"groups":sorted({s["compatibility"]["group"] for s in samples}),
            "observables":sorted({s["observable"] for s in samples}),
            "components":sorted({s.get("observable_component","") for s in samples})}


def validate_accuracy_samples(samples,stage):
    groups=set();observables=set();components=set()
    for s in samples:
        review=s.get("compatibility",{})
        if review.get("reviewed") is not True or not review.get("group") or not review.get("source"):
            raise ValueError("accuracy model requires reviewed physical compatibility group/source on every specimen")
        if s.get("domain_type") not in DOMAINS:raise ValueError("accuracy model requires explicit domain_type")
        if not s.get("material") or s["observable"] not in OBSERVABLES:raise ValueError("explicit material/observable required")
        if s["observable"] in ("strain","displacement_m","velocity_m_s") and not s.get("observable_component"):
            raise ValueError("mechanical observable must identify its physical component")
        groups.add(review["group"]);observables.add(s["observable"])
        components.add(s.get("observable_component",""))
    if len(groups)!=1 or len(observables)!=1 or len(components)!=1:
        raise ValueError("one accuracy training stage must have one reviewed compatibility group and observable")


def attach_accuracy_context(observation,sample,config):
    if config.architecture!="accuracy":return observation
    props=sample.get("material_properties",{})
    if any(props.get(key) is not None for key in ("density_kg_m3","young_modulus_pa","poisson_ratio")) and not props.get("source"):
        raise ValueError("declared material constants require a provenance source")
    values=[];known=[]
    for key,scale,bounds in (("density_kg_m3",8000.,(0,30000)),("young_modulus_pa",2e11,(0,1e13)),("poisson_ratio",.5,(-1,.5))):
        value=props.get(key)
        if value is None:values.append(0.);known.append(0.)
        else:
            if not np.isfinite(value) or not bounds[0]<value<bounds[1]:raise ValueError("invalid declared material property")
            values.append(float(value)/scale);known.append(1.)
    if sample.get("domain_type") not in DOMAINS:raise ValueError("explicit domain_type required")
    physical=values+known+[float(sample["observable"]==x) for x in OBSERVABLES]+[float(sample["domain_type"]==x) for x in DOMAINS]
    c=observation["context"]
    velocity=torch.zeros(c.shape[:2]);phase=velocity.clone();delay=velocity.clone();valid=torch.zeros_like(velocity,dtype=torch.bool)
    if config.accuracy_version>=2:delay=delay.double()
    # A guidance-off control disables both map inputs and the travel prior.
    # Metadata may remain in the manifest without silently enabling physics.
    meta=sample.get("physics",{}) if config.physics_mode!="none" and config.accuracy_travel_time else {}
    for i in range(c.shape[1]):
        if not observation["observed"][0,i]:continue
        f=float(c[0,i,4])*1e6
        matches=[float(v) for k,v in meta.get("group_velocity_m_s",{}).items() if np.isclose(float(k),f,rtol=1e-6,atol=.01)]
        tau=packet_delay(meta,f)
        if (meta.get("path_model")=="isotropic_single_mode" and meta.get("velocity_source") and meta.get("wave_mode")
                and meta.get("assumption_source") and len(matches)==1 and matches[0]>0 and np.isfinite(matches[0]) and tau is not None and np.isfinite(tau)):
            velocity[0,i]=matches[0];delay[0,i]=tau;valid[0,i]=True
        phases=[float(v) for k,v in meta.get("phase_velocity_m_s",{}).items() if np.isclose(float(k),f,rtol=1e-6,atol=.01)]
        coherent=(not config.accuracy_version) or (meta.get("phase_coherent") is True and bool(meta.get("phase_reference_source")))
        if coherent and valid[0,i] and meta.get("phase_velocity_source") and len(phases)==1 and np.isfinite(phases[0]) and phases[0]>0:phase[0,i]=phases[0]
    return {**observation,"physical_context":torch.tensor([physical],dtype=torch.float32),
            "group_velocity_m_s":velocity,"phase_velocity_m_s":phase,"packet_delay_s":delay,"velocity_valid":valid}
