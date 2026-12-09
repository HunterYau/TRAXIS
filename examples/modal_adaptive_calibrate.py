"""Ground-truth calibration of the E1 timing floor, with held-out coverage check.

floor(fc) = 95th percentile of |E1 - unbanded direct truth| (carrier periods)
over ALL calibration scenarios (including undetectable converted mergers and
weak-mode leakage). Reported half-width u = max(sensitivity half-width,
floor/fc). Coverage is then measured on independently seeded, independently
perturbed held-out cases. Synthetic calibration does not bound real-plate
model error beyond what the scenarios represent.
"""
import argparse,json,collections
from pathlib import Path
import numpy as np


def stats(cases,floors=None):
    out=dict(cases=len(cases),failed=[dict(frequency_hz=c['frequency_hz'],scenario=c['scenario'],status=c.get('status')) for c in cases if 'modes' not in c])
    C=[c for c in cases if 'modes' in c];present=missed=absent=false=0;errors=collections.defaultdict(list);cover=[0,0];cover_sens=[0,0];per=collections.defaultdict(lambda:[0,0]);cost=[]
    for c in C:
        cost.append(c['elapsed_s'])
        for m,v in c['modes'].items():
            if not v['present']:absent+=1;false+=bool(v['identified']);continue
            present+=1
            if not v['identified']:missed+=1;continue
            for k,e in v['errors_s'].items():
                if e is not None:errors[k].append(e*c['frequency_hz'])
            e=v['errors_s']['E1_envelope_peak_s']
            if e is None or v['halfwidth_s'] is None:continue
            cover_sens[0]+=abs(e)<=v['halfwidth_s'];cover_sens[1]+=1
            if floors:
                u=max(v['halfwidth_s'],floors[str(c['frequency_hz'])]/c['frequency_hz']);ok=abs(e)<=u;cover[0]+=ok;cover[1]+=1;per[c['scenario']][0]+=ok;per[c['scenario']][1]+=1
    out.update(present_modes=present,missed=missed,absent_modes=absent,false_detections=false,
        false_detection_95_upper_bound=float(1-.05**(1/absent)) if absent and not false else None,
        estimator_error_periods={k:dict(n=len(v),median_abs=float(np.median(np.abs(v))),bias=float(np.mean(v)),p95_abs=float(np.percentile(np.abs(v),95))) for k,v in errors.items()},
        coverage_sensitivity_only=cover_sens,coverage_with_floor=cover if floors else None,coverage_by_scenario={k:v for k,v in per.items()} if floors else None,median_case_cost_s=float(np.median(cost)))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--heldout',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cal=json.loads((a.calibration/'benchmark.json').read_bytes());held=json.loads((a.heldout/'benchmark.json').read_bytes())
    if set(cal['seeds'])&set(held['seeds']):raise ValueError('Held-out seeds overlap calibration seeds')
    per=collections.defaultdict(list)
    for c in cal['cases']:
        if 'modes' not in c:continue
        for v in c['modes'].values():
            e=v['errors_s']['E1_envelope_peak_s']
            if v['identified'] and e is not None:per[c['frequency_hz']].append(abs(e)*c['frequency_hz'])
    floors={str(f):float(np.percentile(v,95)) for f,v in sorted(per.items())}
    report=dict(scope=__doc__,floors_periods=floors,floors_s={f:v/float(f) for f,v in floors.items()},calibration_seeds=cal['seeds'],heldout_seeds=held['seeds'],
        calibration=stats(cal['cases'],floors),heldout=stats(held['cases'],floors))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=1)+'\n')
    h=report['heldout'];print('floors (periods)',{k:round(v,4) for k,v in floors.items()});print('held-out coverage with floor',h['coverage_with_floor'],'sensitivity-only',h['coverage_sensitivity_only'],'false',h['false_detections'],'/',h['absent_modes'],'missed',h['missed'],'/',h['present_modes'])
    for k,v in h['coverage_by_scenario'].items():print('  ',k,v)
    for k,v in h['estimator_error_periods'].items():print('  ',k,{q:round(w,4) if isinstance(w,float) else w for q,w in v.items()})

if __name__=='__main__':main()
