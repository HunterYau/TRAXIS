import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
TOOLS=ROOT/'tools/runpod/fourth_order'
sys.path.insert(0,str(TOOLS))
import preflight as pf
import study as queue
import prepare as package
from summary import collect


class PreparationTests(unittest.TestCase):
    def test_target_budget_and_scope(self):
        p=pf.plan();self.assertEqual(p['maximum_host_requirement_bytes'],251_000_000_000)
        self.assertEqual(p['maximum_vram_requirement_bytes'],80_000_000_000)
        self.assertFalse(p['full_plate_execution_enabled']);self.assertFalse(p['pod_lifecycle_actions'])
        self.assertLess(p['device_workspace_budget_bytes'],80_000_000_000)

    def test_actual_allocation_limits(self):
        p=pf.plan();self.assertEqual(pf.capacity(p,70*2**30,80*2**30,200*2**30)['estimated_gpu_peak_bytes'],2**30)
        with self.assertRaises(MemoryError):pf.capacity(p,2**30,80*2**30,200*2**30)
        with self.assertRaises(MemoryError):pf.capacity(p,70*2**30,80*2**30,2**30)

    def test_commands_use_linux_adapter_and_no_remote_calls(self):
        p=pf.plan();self.assertEqual(len(p['queue']),8)
        for t in p['queue']:
            c=queue.command(t,Path('outputs/simulation-runs/example'))
            self.assertIn('entry.py',c[2]);self.assertNotIn('ssh',c);self.assertNotIn('runpodctl',c)
            self.assertIn('--output',c)
        self.assertIn('--initialization-only',queue.command(p['queue'][1],Path('output')))

    def test_receipt_hash_resume_and_containment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'tasks/one';folder.mkdir(parents=True);out=root/'result.json';out.write_text('{}')
            queue.save(folder/'completed.json',dict(signature='abc',files={'../../result.json':queue.sha(out)}))
            self.assertTrue(queue.completed(folder,'abc'));self.assertFalse(queue.completed(folder,'other'))
            out.write_text('changed');self.assertFalse(queue.completed(folder,'abc'))
            queue.save(folder/'completed.json',dict(signature='abc',files={'../../../outside':'no'}))
            with self.assertRaises(ValueError):queue.completed(folder,'abc')

    def test_package_exclusions(self):
        for name in ('outputs/old.npz','.git/config','.ssh/id_ed25519','.venv/a.py','tools/.env','configs/private.pem','tools/.aws/credentials'):
            self.assertFalse(package.allowed(name),name)
        for name in ('traxis/fourth_lts_research.py','tools/runpod/fourth_order/run.sh','configs/fourth-order-runpod.json'):
            self.assertTrue(package.allowed(name),name)

    def test_summary_retains_rejected_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'component';folder.mkdir()
            (folder/'component.json').write_text(json.dumps(dict(cases=[dict(label='rejected',stable=False)],rows=[],boundary_rows=[])))
            result=collect(root);self.assertEqual(result['candidate_records'],1)
            self.assertIn('rejected',(root/'summary/all-candidates-including-rejections.csv').read_text())
            self.assertIn('No full-plate simulation',(root/'RESULTS.txt').read_text())

    def test_partial_output_does_not_hide_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'component';folder.mkdir();(folder/'component.json').write_text('{')
            collect(root)
            self.assertIn('component/component.json',(root/'summary/incomplete-artifacts.json').read_text())

if __name__=='__main__':unittest.main()
