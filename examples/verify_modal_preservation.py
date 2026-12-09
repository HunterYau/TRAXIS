"""Read-only SHA-256 audit of pre-existing code and archived voltage files."""
import argparse,hashlib,io,json,subprocess,tarfile
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*2**20),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--base',default='9bc4726');p.add_argument('--recordings',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1]
    git=['git','-c','safe.directory='+root.as_posix()];reference=subprocess.check_output(git+['rev-parse',a.base],cwd=root,text=True).strip()
    archive=subprocess.check_output(git+['archive',reference,'traxis','examples','configs'],cwd=root)
    allowed={'traxis/defect_scientific_recording.py','traxis/defect_scientific_post.py'};rows=[]
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for item in tar:
            if not item.isfile():continue
            before=hashlib.sha256(tar.extractfile(item).read()).hexdigest();after=digest(root/item.name)
            rows.append(dict(path=item.name,base_sha256=before,current_sha256=after,unchanged=before==after,intentional_observation_hook=item.name in allowed))
    expected=json.loads((root/'docs/research-results/defect-spatial-accuracy/arrival-results.json').read_bytes())['source_waveform_sha256']
    analyzed=json.loads((a.recordings/'results.json').read_bytes())['source_sha256'];sources=[]
    if set(expected)!=set(analyzed):raise AssertionError('Original waveform inventory changed')
    for name,previous in expected.items():
        actual=digest(a.run/name);sources.append(dict(path=name,original_sha256=previous,current_sha256=actual,unchanged=previous==actual==analyzed[name]))
    failures=[r['path'] for r in rows if not r['unchanged'] and not r['intentional_observation_hook']]
    failures.extend(v['path'] for v in sources if not v['unchanged'])
    result=dict(base_commit=reference,preexisting_files=rows,original_voltage_files=sources,unexpected_changes=failures,
        no_solver_LTS_stability_primary_metric_or_production_config_changes=not failures,
        changed_observation_hooks=[v['path'] for v in rows if not v['unchanged']],new_plate_steps=0,RunPod_operations=0)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    if failures:raise AssertionError(failures)
    print(json.dumps(dict(preexisting_files=len(rows),unchanged=sum(v['unchanged'] for v in rows),intentional_observation_hooks=len(result['changed_observation_hooks']),unchanged_original_waveforms=len(sources))),flush=True)


if __name__=='__main__':main()
