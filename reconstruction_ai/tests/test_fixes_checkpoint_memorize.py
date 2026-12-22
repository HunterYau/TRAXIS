import json
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np
import psutil
import torch

from reconstruction_ai import train as training
from reconstruction_ai.active_learning import uncertainty_from_pool
from reconstruction_ai.aggregate import aggregate
from reconstruction_ai.data import Dataset
from reconstruction_ai.evaluate import evaluate_run,plot_learning
from reconstruction_ai.fixtures import make_fixture
from reconstruction_ai.memorize import compare_outline,evaluate_memorized,outline_pair
from reconstruction_ai.model import ModelConfig
from reconstruction_ai.pipeline import InputPipeline
from reconstruction_ai.runtime import PlannedMemoryLimit
from reconstruction_ai.train import TrainConfig,load_checkpoint,train

REAL_LOSS=training.forward_loss


class Fixture(unittest.TestCase):
    ids=("fixture-1","fixture-2")

    def config(self,**kw):
        return TrainConfig(**{**dict(mode="memorization",memorize_samples=self.ids,max_steps=3,max_seconds=300,max_rss_mib=4096,min_free_ram_mib=512,patience=99,
                                     center_loss="gaussian_focal",footprint_loss="unbalanced",separation_training=False),**kw})

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]/"runs/test-tmp";root.mkdir(parents=True,exist_ok=True)
        cls.tmp=tempfile.TemporaryDirectory(dir=root);cls.root=Path(cls.tmp.name);cls.manifest=make_fixture(cls.root/"fixture",size=32)
        spec=json.loads(cls.manifest.read_text())
        for s in spec["samples"]:
            s["domain_type"]="fixture";s["compatibility"]={"reviewed":True,"group":"fixture","source":"software check only"}
        spec["samples"][1]["records"][4]["valid"]=False
        cls.manifest.write_text(json.dumps(spec))
        cls.baseline=ModelConfig(output_size=16,width=4,embedding=16,heads=2,dropout=.1)
        cls.accuracy=ModelConfig(architecture="accuracy",accuracy_version=2,output_size=32,accuracy_width=8,accuracy_embedding=32,heads=2,roi_count=0,dropout=.1)
        cls.tc=TrainConfig(max_steps=4,accumulation_steps=2,min_measurements=2,max_measurements=5,max_seconds=300,max_rss_mib=4096,min_free_ram_mib=512,
                           center_loss="gaussian_focal",separation_training=False,lr_step_size=2,validation_interval=2)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def interrupted(self,call,kind,name,cfg,tc,**kwargs):
        """Trip the REAL guard right after the chosen forward pass (1-based)."""
        state={"calls":0,"tripped":False}
        def loss(*args,**kw):
            result=REAL_LOSS(*args,**kw);state["calls"]+=1
            state["tripped"]|=state["calls"]==call;return result
        clock=SimpleNamespace(perf_counter=lambda:time.perf_counter()+(1e6 if state["tripped"] and kind=="time" else 0))
        usage=lambda:SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=1e15 if state["tripped"] and kind=="memory" else 1e8))
        fake=SimpleNamespace(Process=usage,virtual_memory=psutil.virtual_memory)
        with patch.object(training,"forward_loss",loss),patch.object(training,"time",clock),patch.object(training,"psutil",fake):
            return train(self.manifest,self.root/name,cfg,tc,**kwargs)

    def same(self,a,b):
        _,a=load_checkpoint(a,allow_diagnostic=True);_,b=load_checkpoint(b,allow_diagnostic=True);self.assertEqual(a["step"],b["step"])
        def compare(x,y,path=""):
            if isinstance(x,torch.Tensor):self.assertTrue(torch.equal(x,y),path)
            elif isinstance(x,dict):
                self.assertEqual(set(x),set(y),path)
                for k in x:compare(x[k],y[k],f"{path}/{k}")
            elif isinstance(x,(list,tuple)):
                self.assertEqual(len(x),len(y),path)
                for i,(p,q) in enumerate(zip(x,y)):compare(p,q,f"{path}/{i}")
            elif not path.endswith(("elapsed_s","rss_mib")):self.assertEqual(x,y,path)
        for key in ("model","optimizer","torch_rng","subset_rng","runtime_v2","history"):compare(a[key],b[key],key)


class PlannedLimitTests(Fixture):
    # Updates use two forward passes; validation (one plate) follows updates 2
    # and 4, so passes are: 1-2, 3-4, [5 val], 6-7, 8-9, [10 val].
    def check(self,name,cfg,tc,call,kind,step,pending):
        full=self.root/(name+"-full");train(self.manifest,full,cfg,tc)
        _,summary=self.interrupted(call,kind,name+"-cut",cfg,tc);saved=self.root/(name+"-cut/last.pt");_,meta=load_checkpoint(saved)
        self.assertEqual((summary["stop_reason"],meta["step"],len(meta["history"])),(f"planned_{kind}_limit",step,step-pending))
        self.assertEqual((summary["pending_check"],"pending_row" in meta["runtime_v2"]),(pending,pending));self.assertIn("bound exceeded",summary["limit_message"])
        # Budgets are operational and may change on resume; nothing else may.
        train(self.manifest,self.root/(name+"-resumed"),cfg,replace(tc,max_seconds=600,prefetch_mib=2048.),resume=saved)
        self.same(full/"last.pt",self.root/(name+"-resumed/last.pt"))
        rows=(self.root/(name+"-resumed")/"history.jsonl").read_text().splitlines();self.assertEqual([json.loads(r)["step"] for r in rows],[1,2,3,4])

    def test_time_limit_halfway_through_an_update(self):self.check("half",self.baseline,self.tc,6,"time",2,False)

    def test_memory_limit_with_accuracy_model_and_workers(self):
        self.check("accuracy",self.accuracy,replace(self.tc,data_workers=2),8,"memory",3,False)

    def test_ssl_mask_randomness_is_rewound(self):
        self.check("ssl",self.baseline,replace(self.tc,stage="ssl",data_workers=1),3,"time",1,False)

    def test_limit_before_the_check_after_an_update(self):
        # Two validation passes here, so the last training pass of updates 2 and
        # 4 is pass 4 and pass 10; the next guard is inside validation.
        for call,step in ((4,2),(10,4)):
            with self.subTest(step=step):self.check(f"pending-{step}",self.baseline,replace(self.tc,validation_budgets=(2,"full")),call,"time",step,True)

    def test_limit_before_any_update_saves_nothing(self):
        with self.assertRaises(TimeoutError):self.interrupted(1,"time","nothing",self.baseline,self.tc)
        self.assertFalse((self.root/"nothing/last.pt").exists())

    def test_real_out_of_memory_never_saves(self):
        for i,error in enumerate((MemoryError("real"),torch.OutOfMemoryError("real"))):
            calls=[]
            def loss(*args,**kw):
                calls.append(1)
                if len(calls)==4:raise error
                return REAL_LOSS(*args,**kw)
            with patch.object(training,"forward_loss",loss),self.assertRaises(type(error)):train(self.manifest,self.root/f"oom-{i}",self.baseline,self.tc)
            self.assertFalse((self.root/f"oom-{i}/last.pt").exists());self.assertFalse((self.root/f"oom-{i}/summary.json").exists())

    def test_staging_bound_is_a_planned_limit(self):
        data=Dataset(self.manifest);tc=replace(self.tc,prefetch_mib=.001)
        with self.assertRaises(PlannedMemoryLimit):InputPipeline(data,data.fit_scales(),self.baseline,tc).prepare({"sample":data.samples[1],"indices":[0,1],"transform":"r0"})


class MemorizationTests(Fixture):
    def test_every_record_of_both_plates_on_every_update_and_nothing_else(self):
        seen=[];observe=Dataset.observe
        def watch(data,s,indices,scale):seen.append((s["id"],tuple(int(i) for i in indices)));return observe(data,s,indices,scale)
        run=self.root/"all-records"
        with patch.object(Dataset,"observe",watch):_,summary=train(self.manifest,run,self.baseline,self.config())
        _,meta=load_checkpoint(run/"last.pt",allow_diagnostic=True)
        expected={"fixture-1":[0,1,2,3,5],"fixture-2":[0,1,2,3,4,5]}
        self.assertEqual({k for k,_ in seen},set(expected))
        self.assertTrue(all(sorted(indices)==expected[k] for k,indices in seen))
        for row in meta["history"]:
            self.assertEqual({m["sample_id"]:sorted(m["indices"]) for m in row["microbatches"]},expected)
            self.assertAlmostEqual(row["training_loss"],np.mean([m["training_loss"] for m in row["microbatches"]]),places=6)
            self.assertEqual(set(row["validation_budget_losses"]),{"full"})
        self.assertEqual(meta["provenance"]["diagnostic"],"memorization");self.assertIn("memorization diagnostic",summary["accuracy_claim"])
        self.assertEqual(meta["provenance"]["validation_groups"],meta["provenance"]["training_groups"]);self.assertEqual(summary["specimen_exposures_this_segment"],6)

    def test_checkpoint_is_refused_by_every_normal_route(self):
        run=self.root/"refused";train(self.manifest,run,self.baseline,self.config(max_steps=1));path=run/"last.pt"
        ordinary=replace(self.tc,max_steps=1,accumulation_steps=1,mode="debug")
        for action in (lambda:load_checkpoint(path),lambda:evaluate_run(self.manifest,[path],self.root/"no-eval",budgets=["full"]),
                       lambda:uncertainty_from_pool([path],self.manifest,["fixture-1"]),
                       lambda:train(self.manifest,self.root/"no-encoder",self.baseline,ordinary,path),
                       lambda:train(self.manifest,self.root/"no-model",self.baseline,ordinary,init_model=path),
                       lambda:train(self.manifest,self.root/"no-resume",self.baseline,ordinary,resume=path)):
            with self.assertRaisesRegex(ValueError,"diagnostic memorization"):action()

    def test_labeled_check_scores_only_its_own_plates(self):
        run=self.root/"checked";train(self.manifest,run,self.accuracy,self.config(max_steps=1,footprint_loss="balanced"));plot_learning(run)
        result=evaluate_memorized(self.manifest,run/"last.pt",self.root/"check")
        self.assertEqual([r["sample_id"] for r in result["plates"]],list(self.ids));self.assertEqual([r["records_used"] for r in result["plates"]],[5,6])
        self.assertIn("MEMORIZATION",result["label"]);self.assertIn("defects",result["plates"][0]["metrics"])
        self.assertTrue((self.root/"check/memorized-1.png").exists());self.assertFalse((self.root/"check/metrics.jsonl").exists())
        with self.assertRaises(FileNotFoundError):aggregate([("memorized",self.root/"check")],self.root/"no-aggregate")
        train(self.manifest,self.root/"normal",self.baseline,replace(self.tc,max_steps=1,accumulation_steps=1))
        with self.assertRaisesRegex(ValueError,"only checkpoints from memorization"):evaluate_memorized(self.manifest,self.root/"normal/last.pt",self.root/"wrong-kind")
        changed=self.manifest.with_name("changed.json");changed.write_text(self.manifest.read_text()+" ")
        with self.assertRaisesRegex(ValueError,"exact manifest"):evaluate_memorized(changed,run/"last.pt",self.root/"wrong-data")

    def test_outline_option_comparison_is_matched_and_reports_requested_results(self):
        base=json.loads((Path(__file__).parents[1]/"configs/accuracy-target.json").read_text())
        paths=outline_pair(base,["plate-a","plate-b"],1000,self.root/"pair");off,on=[json.loads(p.read_text()) for p in paths]
        self.assertEqual((off["training"].pop("footprint_loss"),on["training"].pop("footprint_loss")),("balanced","unbalanced"));self.assertEqual(off,on)
        self.assertEqual((off["model"]["roi_count"],off["model"]["physics_mode"],off["training"]["max_steps"]),(0,"none",1000))
        checks=[]
        for name,loss,steps in (("off","balanced",2),("on","unbalanced",2),("longer","unbalanced",3)):
            run=self.root/("pair-"+name);train(self.manifest,run,self.accuracy,self.config(max_steps=steps,footprint_loss=loss))
            evaluate_memorized(self.manifest,run/"last.pt",self.root/(name+"-check"),write_plots=False);checks.append(self.root/(name+"-check/memorization-results.json"))
        table=compare_outline(checks[0],checks[1],self.root/"outline");self.assertEqual([(r["outline_option"],r["plate"]) for r in table],[(o,p) for o in ("off","on") for p in self.ids])
        self.assertLessEqual({"diameter_abs_error_mm","dice","misses","too_shallow_defects","false_alarms"},set(table[0]));self.assertTrue((self.root/"outline/outline-comparison.csv").exists())
        plates=json.loads(checks[0].read_text())["plates"];self.assertEqual([len(p["center_scores"]["highest_inside_each_true_defect"]) for p in plates],[1,2])
        with self.assertRaisesRegex(ValueError,"off first"):compare_outline(checks[1],checks[0],self.root/"swapped")
        with self.assertRaisesRegex(ValueError,"fair comparison"):compare_outline(checks[0],checks[2],self.root/"unfair")

    def test_split_and_configuration_protection(self):
        for ids in (("fixture-1","fixture-4"),("fixture-1","fixture-6"),("fixture-1","missing")):   # validation, test, unknown
            with self.assertRaisesRegex(ValueError,"training split"):train(self.manifest,self.root/"bad-ids",self.baseline,self.config(memorize_samples=ids))
        for bad in (dict(memorize_samples=()),dict(memorize_samples=("a",)),dict(memorize_samples=("a","a")),dict(symmetry=("r90",)),dict(target_groups=1),
                    dict(accumulation_steps=2),dict(specimen_batch_size=2),dict(validation_budgets=(5,)),dict(stage="ssl"),dict(mode="debug")):
            with self.assertRaises(ValueError):self.config(**bad)

    def test_gpu_learning_configs_are_ready_and_keep_the_outline_option_off(self):
        for name,steps in (("accuracy",1000),("baseline",3000)):
            spec=json.loads((Path(__file__).parents[1]/f"configs/learning-test-gpu-{name}.json").read_text());cfg=ModelConfig(**spec["model"]);tc=TrainConfig(**spec["training"])
            self.assertEqual((tc.mode,tc.device,tc.max_steps,tc.amp,tc.cpu_threads),("memorization","cuda",steps,False,1));self.assertEqual((cfg.physics_mode,cfg.roi_count if name=="accuracy" else 0),("none",0))
            self.assertLessEqual(tc.max_rss_mib,2400);self.assertGreaterEqual(tc.min_free_ram_mib,3072);self.assertGreaterEqual(tc.min_free_cuda_mib,1024)
            self.assertEqual(tc.footprint_loss,"unbalanced" if name=="baseline" else "balanced");self.assertGreaterEqual(tc.patience,tc.max_steps)
            # Placeholder ids must fail clearly until two real plates are chosen.
            with patch.object(training,"configure_runtime"),self.assertRaisesRegex(ValueError,"training split"):train(self.manifest,self.root/("placeholder-"+name),cfg,tc)

    def test_strict_mode_is_refused_on_gpu_before_training(self):
        from reconstruction_ai.runtime import configure_runtime
        with patch("torch.cuda.is_available",return_value=True),self.assertRaisesRegex(ValueError,"strict CUDA"):configure_runtime(self.config(device="cuda"),self.baseline)

    def test_loss_falls_and_planned_limit_resume_is_exact(self):
        tc=self.config(max_steps=30,lr=.01,validation_interval=10);full=self.root/"learn";train(self.manifest,full,self.baseline,tc)
        losses=[json.loads(r)["training_loss"] for r in (full/"history.jsonl").read_text().splitlines()]
        self.assertLess(np.mean(losses[-5:]),.7*np.mean(losses[:3]))
        _,summary=self.interrupted(25,"time","learn-cut",self.baseline,tc);self.assertEqual(summary["stop_reason"],"planned_time_limit")
        train(self.manifest,self.root/"learn-resumed",self.baseline,tc,resume=self.root/"learn-cut/last.pt");self.same(full/"last.pt",self.root/"learn-resumed/last.pt")


@unittest.skipUnless(torch.cuda.is_available(),"GPU save/resume needs the separate CUDA environment")
class CudaResumeTests(Fixture):
    # Two passes per update, two in each check after updates 2 and 4: pass 8
    # ends update 3, so the interrupted run must save update 3.
    def interrupted_and_resumed(self,name,cfg,**kw):
        tc=self.config(max_steps=4,validation_interval=2,device="cuda",max_rss_mib=2400,min_free_ram_mib=2048,**kw)
        train(self.manifest,self.root/(name+"-full"),cfg,tc);_,summary=self.interrupted(8,"time",name+"-cut",cfg,tc)
        self.assertEqual((summary["stop_reason"],summary["updates"]),("planned_time_limit",3))
        train(self.manifest,self.root/(name+"-resumed"),cfg,tc,resume=self.root/(name+"-cut/last.pt"))
        return self.root/(name+"-full/last.pt"),self.root/(name+"-resumed/last.pt")

    def compare(self,name,cfg,limit,**kw):
        """Everything restored must match exactly. Weights only closely: some
        GPU operations in both models have no exactly repeatable version."""
        (_,x),(_,y)=[load_checkpoint(p,allow_diagnostic=True) for p in self.interrupted_and_resumed(name,cfg,determinism="warn",**kw)]
        self.assertEqual((x["step"],x["subset_rng"],[r["step"] for r in x["history"]]),(y["step"],y["subset_rng"],[r["step"] for r in y["history"]]))
        self.assertTrue(torch.equal(x["torch_rng"],y["torch_rng"]));self.assertTrue(all(torch.equal(p,q) for p,q in zip(x["runtime_v2"]["cuda_rng"],y["runtime_v2"]["cuda_rng"])))
        difference=max(float((x["model"][k].double()-y["model"][k].double()).abs().max()) for k in x["model"]);print(f"{name}: largest weight difference after resume {difference:.3g}")
        self.assertLess(difference,limit)

    def test_baseline_resume_on_gpu(self):self.compare("gpu-baseline",self.baseline,1e-4)

    def test_accuracy_resume_on_gpu(self):self.compare("gpu-accuracy",self.accuracy,1e-4,footprint_loss="balanced")

    def test_gpu_checkpoint_loads_and_scores_on_cpu(self):
        run=self.root/"gpu-to-cpu";train(self.manifest,run,self.baseline,self.config(max_steps=1,device="cuda",determinism="warn",min_free_ram_mib=2048))
        self.assertEqual(len(evaluate_memorized(self.manifest,run/"last.pt",self.root/"gpu-to-cpu-check",write_plots=False)["plates"]),2)


if __name__=="__main__":unittest.main()
