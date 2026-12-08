import copy,json,tempfile,unittest,shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from traxis.defect_run_integrity import checkpoint_data,stamp_cases,validate_cases


class DeepAuditTests(unittest.TestCase):
    def test_nonfinite_or_nonpositive_stability_bounds_are_rejected(self):
        from traxis.defect_accelerated_time import accepted_step
        from traxis.defect_launch_stability import accept
        for value in (float('nan'),float('inf'),-1.,0.):
            for fn in (accepted_step,accept):
                with self.assertRaises(ArithmeticError):fn(1.,dict(lambda_upper_s2=value),dict(qualified=True,method='fourth',H_s=1.))
        for value in (float('nan'),float('inf'),-1.,0.):
            for fn in (accepted_step,accept):
                with self.assertRaises(ArithmeticError):fn(1.,dict(lambda_upper_s2=1.),dict(qualified=True,method='fourth',H_s=value))
    def test_finite_cutoffs_and_no_halving_remain_unchanged(self):
        from traxis.defect_accelerated_time import accepted_step
        from traxis.defect_targeted_gpu import stability_decision
        H=np.sqrt(12)*(1-1e-9);receipt=dict(qualified=True,method='fourth',H_s=H)
        for result in (accepted_step(H,dict(lambda_upper_s2=1.),receipt),stability_decision(H,dict(lambda_upper_s2=1.),receipt,inverse_error=1e-12)):
            self.assertTrue(result['accepted']);self.assertFalse(result['automatic_halving']);self.assertEqual(result['H_s'],H)
    def checkpoint(self):
        return dict(u=np.ones((2,1)),old=np.ones((2,1)),trace=np.zeros((4,2)),completed=np.array(2),elapsed_s=np.array(1.),fingerprint=np.array('test'))
    def check(self,data):return checkpoint_data(data,fingerprint='test',n=2,steps=3,ports=2)
    def test_invalid_checkpoint_metadata_buffers_and_nonfinite_values(self):
        data=self.checkpoint();self.check(data)
        for value in (-1,4,1.5,True):
            bad=copy.deepcopy(data);bad['completed']=np.array(value)
            with self.assertRaises(ValueError):self.check(bad)
        for key in ('u','old','trace'):
            bad=copy.deepcopy(data);bad[key].flat[0]=np.nan
            with self.assertRaises(ArithmeticError):self.check(bad)
        for key,value in [('elapsed_s',np.array(np.nan)),('elapsed_s',np.array(-1.)),('fingerprint',np.array('other')),('u',np.ones((2,))),('trace',np.zeros((4,2),dtype='f4'))]:
            bad=copy.deepcopy(data);bad[key]=value
            with self.assertRaises(ValueError):self.check(bad)
    def test_bad_checkpoint_never_replaces_last_valid_checkpoint(self):
        from traxis.defect_fullplate_runtime import ExactPlateExecution
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'checkpoint.npz'
            obj=SimpleNamespace(stream=SimpleNamespace(synchronize=lambda:None),cp=SimpleNamespace(asnumpy=lambda x:x),u=np.ones((2,1)),old=np.ones((2,1)),trace=np.zeros((4,2)),fingerprint='test',completed=2,steps=3,plate=SimpleNamespace(n=2,maps=[1,2]))
            ExactPlateExecution._save(obj,path,1.);before=path.read_bytes();obj.u[0,0]=np.nan
            with self.assertRaises(ArithmeticError):ExactPlateExecution._save(obj,path,2.)
            self.assertEqual(path.read_bytes(),before)
    def test_journal_index_cannot_hide_missing_actual_virtual_source(self):
        from traxis.defect_scientific_recording import JournalH5,validate_journal
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'record.h5';w=JournalH5(path,4);w.put(1,np.arange(20.).reshape(5,4)+1);w.close();self.assertEqual(validate_journal(path),(6,4))
            index=path.parent/'linear-kernel-blocks/index.json';data=json.loads(index.read_bytes());original=path.parent/data['entries'][0]['file'];replacement=original.with_name('replacement.h5');shutil.copyfile(original,replacement)
            data['entries'][0]['file']=replacement.relative_to(path.parent).as_posix();index.write_text(json.dumps(data));original.rename(original.with_suffix('.preserved'))
            with self.assertRaises(ValueError):validate_journal(path)
    def test_journal_clipped_resume_source_and_empty_view_are_valid(self):
        import h5py
        from traxis.defect_scientific_recording import JournalH5,validate_journal
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'record.h5';w=JournalH5(path,2);w.flush();self.assertEqual(validate_journal(path),(1,2));w.put(1,np.ones((7,2)));w.close()
            w=JournalH5(path,2,completed=3);w.close();self.assertEqual(validate_journal(path),(4,2))
            with h5py.File(path) as f:np.testing.assert_array_equal(f['linear_kernels'][1:],np.ones((3,2)))
    def test_failed_writer_is_closed_without_a_dangling_thread(self):
        from traxis.defect_scientific_recording import JournalH5
        with tempfile.TemporaryDirectory() as d:
            w=JournalH5(Path(d)/'record.h5',2);w.error=OSError('injected disk error')
            with self.assertRaises(RuntimeError):w.close()
            self.assertTrue(w.closed);self.assertFalse(w.thread.is_alive());w.close()
            with self.assertRaises(RuntimeError):w.put(1,np.ones((1,2)))
    def test_exact_case_order_count_and_receipts(self):
        cfg=dict(meshes=[dict(id='coarse'),dict(id='fine')]);state=stamp_cases(dict(cases=[dict(mesh='coarse',n=1),dict(mesh='fine',n=2)]))
        validate_cases(cfg,state)
        for rows in ([],state['cases'][:1],state['cases'][::-1],state['cases']+[state['cases'][0]]):
            with self.assertRaises(ValueError):validate_cases(cfg,stamp_cases(dict(cases=rows)))
        bad=copy.deepcopy(state);bad['cases'][0]['n']=8
        with self.assertRaises(ValueError):validate_cases(cfg,bad)
        validate_cases(cfg,stamp_cases(dict(cases=state['cases'][:1])),complete=False)
    def test_mechanical_forecast_includes_all_sumfactor_scratch(self):
        from traxis.defect_regular_stencil import mechanical_device_forecast
        shape=(457,409,7);n=int(np.prod(shape));old=mechanical_device_forecast(shape,n,[],'thread');new=mechanical_device_forecast(shape,n,[],'sumfactor')
        self.assertEqual(new-old,n*24*8)
        self.assertEqual(mechanical_device_forecast(shape,n,[],'sumfactor32')-old,n*24*4)
    def test_bad_prepared_schedule_is_rejected_before_execution(self):
        from examples import defect_vram_study as study
        from examples.defect_h100_study import ROOT,sha
        from examples.defect_regional_study import validate
        cfg=json.loads((ROOT/'configs/research/defect-h100-vram-two-mesh.json').read_bytes());validate(cfg)
        state=stamp_cases(dict(config=cfg,cases=[dict(mesh='coarse',vram_cache_preflight=True)],manifest={},profile_sha256=sha(ROOT/cfg['material_profile']),temporal_sha256=sha(ROOT/cfg['temporal_receipt'])))
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'prepared.json').write_text(json.dumps(state))
            with patch('sys.argv',['study','--execute-full-plate','--output',d]),patch.object(study.regional,'execute') as execute:
                with self.assertRaises(ValueError):study.main()
                execute.assert_not_called()
    def test_postprocessing_cannot_start_propagation(self):
        from examples import defect_vram_study as study
        from examples.defect_h100_study import ROOT,sha
        from examples.defect_regional_study import validate
        cfg=json.loads((ROOT/'configs/research/defect-h100-vram-two-mesh.json').read_bytes());validate(cfg)
        N,H=study.regional.grid(cfg)
        state=stamp_cases(dict(config=cfg,N=N,H_s=H,cases=[dict(mesh=m['id'],vram_cache_preflight=True) for m in cfg['meshes']],manifest={},profile_sha256=sha(ROOT/cfg['material_profile']),temporal_sha256=sha(ROOT/cfg['temporal_receipt'])))
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'prepared.json').write_text(json.dumps(state))
            with patch('sys.argv',['study','--postprocess','--output',d]),patch.object(study.regional,'execute') as execute,patch.object(study.previous,'reconstruct') as reconstruct,patch.object(study,'postprocess') as post:
                study.main();execute.assert_not_called();reconstruct.assert_called_once();post.assert_called_once()

    def test_nested_numpy_metrics_keep_json_numeric_types(self):
        from examples.defect_h100_study import save
        value=np.float64(np.pi)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'summary.json';save(path,dict(comparisons=[dict(thresholds={'1.0':dict(passed=np.bool_(False))},count=np.int64(58800),error=value,small=np.float32(.125))]))
            row=json.loads(path.read_bytes())['comparisons'][0]
            self.assertIs(row['thresholds']['1.0']['passed'],False)
            self.assertIs(type(row['count']),int);self.assertEqual(row['count'],58800)
            self.assertEqual(row['error'].hex(),float(value).hex());self.assertEqual(row['small'],.125)

    def test_nonfinite_json_metrics_cannot_replace_existing_report(self):
        from examples.defect_h100_study import save
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'summary.json';save(path,dict(passed=False));before=path.read_bytes()
            for value in (np.float32(np.nan),np.float64(np.inf),float('-inf')):
                with self.assertRaises(ValueError):save(path,dict(value=value))
                self.assertEqual(path.read_bytes(),before)

    def test_unknown_json_values_are_not_silently_stringified(self):
        from examples.defect_h100_study import save
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TypeError):save(Path(d)/'summary.json',dict(unknown=object()))

    def test_prepared_time_grid_cannot_override_configured_step(self):
        from examples import defect_vram_study as study
        from examples.defect_h100_study import ROOT
        cfg=json.loads((ROOT/'configs/research/defect-h100-vram-two-mesh.json').read_bytes());study.regional.validate(cfg);N,H=study.regional.grid(cfg)
        for count,step in ((N+1,H),(N,float('nan')),(N,H*2)):
            state=stamp_cases(dict(config=cfg,N=count,H_s=step,cases=[dict(mesh=m['id'],vram_cache_preflight=True) for m in cfg['meshes']]))
            with tempfile.TemporaryDirectory() as d:
                (Path(d)/'prepared.json').write_text(json.dumps(state))
                with patch('sys.argv',['study','--execute-full-plate','--output',d]),patch.object(study.regional,'execute') as execute:
                    with self.assertRaises(ValueError):study.main()
                    execute.assert_not_called()

if __name__=='__main__':unittest.main()
