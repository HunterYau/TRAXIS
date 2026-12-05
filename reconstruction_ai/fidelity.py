"""Declare compatible genuine-damage domains; never equate observables."""


def validate_domains(samples,domains):
    if not domains: return
    selected=[s for s in samples if s["domain"] in domains]
    if {s["domain"] for s in selected} != set(domains):
        raise ValueError("requested fidelity/domain is absent")
    cohorts=set()
    observables=set()
    for s in selected:
        meta=s.get("fidelity",{})
        if s["damage_kind"]!="material_loss" or not meta.get("compatibility_group") or not meta.get("source") or not meta.get("level"):
            raise ValueError("multi-fidelity supervision requires genuine loss and audited fidelity/compatibility metadata")
        cohorts.add(meta["compatibility_group"])
        observables.add(s["observable"])
    if len(cohorts)!=1 or len(observables)!=1:
        raise ValueError("joint/full-model transfer requires one audited compatibility group and physical observable")


def group_strata(samples,balance_domains=False):
    strata={}
    for s in samples:
        task="depth" if "depth_mm" in s.get("labels",{}) else "footprint" if "footprint" in s.get("labels",{}) else "location"
        key=f"{s['domain']}:{task}" if balance_domains else task
        strata.setdefault(key,{}).setdefault(s["group_id"],[]).append(s)
    return strata
