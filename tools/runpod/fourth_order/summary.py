"""Collect bounded study results, keeping timing projections clearly labeled."""
import csv,json
from pathlib import Path


def collect(root):
    root=Path(root);rows=[];cases=[];unreadable=[]
    for name in ('component/component.json','matched/matched.json','cheb4/cheb4.json','cheb4-extended/cheb4.json','cheb4-boundary/cheb4.json'):
        path=root/name
        if not path.exists():continue
        try:data=json.loads(path.read_text())
        except (ValueError,OSError) as exc:
            unreadable.append(dict(file=name,error=type(exc).__name__));continue
        for key in ('rows','boundary_rows'):
            rows.extend(dict(source=name,record_kind=key,**r) for r in data.get(key,[]))
        cases.extend(dict(source=name,**r) for r in data.get('cases',[]))
    out=root/'summary';out.mkdir(exist_ok=True)
    def table(name,values):
        if not values:return
        fields=list(dict.fromkeys(k for row in values for k in row))
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(values)
    table('all-frequency-results.csv',rows);table('all-candidates-including-rejections.csv',cases)
    costs=root/'gpu/gpu-cost.json';rank=[]
    try:timings=json.loads(costs.read_text())['results'] if costs.exists() else {}
    except (ValueError,OSError,KeyError):timings={};unreadable.append(dict(file='gpu/gpu-cost.json',error='incomplete timing file'))
    if timings:
        available=[];first_rejection={}
        for r in cases:
            if r['source'] not in ('matched/matched.json','cheb4/cheb4.json','cheb4-extended/cheb4.json'):continue
            if r['method']=='cheb4':
                if r['nu']!=.05:continue
                key=f"cheb4-s{r['stages']}"
            else:key=f"{r['method']}-p{r['ratio']}"
            if key not in timings:continue
            if not r['stable']:first_rejection[key]=min(first_rejection.get(key,float('inf')),r['H_ns'])
            else:available.append(dict(r,cost_key=key,projected_gpu_ms_per_simulated_us=timings[key]['median_ms']/(r['H_ns']*.001)))
        for limit in (1.,.1,.01,.001):
            for family in ('lf2','me4','cheb4'):
                accepted=[r for r in available if r['method']==family and r['H_ns']<first_rejection.get(r['cost_key'],float('inf')) and r['worst_raw_error_percent']<=limit]
                best=min(accepted,key=lambda r:r['projected_gpu_ms_per_simulated_us']) if accepted else None
                rank.append(dict(target_percent=limit,family=family,best_tested=best))
    (out/'matched-accuracy.json').write_text(json.dumps(dict(rows=rank,qualification='Component accuracy combined with independent regional GPU snapshot cost. Not measured full-plate runtime.'),indent=2)+'\n')
    lines=['Fourth-order RunPod component research results','No full-plate simulation was run.','GPU step timings are measured; ms/simulated-us is a conditional projection.','']
    for r in rank:
        b=r['best_tested'];lines.append(f"Target {r['target_percent']}% | {r['family']} | "+('No tested accepted case' if b is None else f"{b['label']} | raw {b['worst_raw_error_percent']:.8g}% | projected {b['projected_gpu_ms_per_simulated_us']:.6g} ms/us"))
    for name in ('gpu/gpu-cost.json','gpu/gpu-initialization.json','checks/checks.json','tests.json'):
        if (root/name).exists():lines.append('Detailed record: '+name)
    if unreadable:lines.append('Incomplete/unreadable artifacts retained: '+json.dumps(unreadable))
    (out/'incomplete-artifacts.json').write_text(json.dumps(unreadable,indent=2)+'\n')
    (root/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return dict(frequency_records=len(rows),candidate_records=len(cases),ranked_comparisons=len(rank))
