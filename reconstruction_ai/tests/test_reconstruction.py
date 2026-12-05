import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from reconstruction_ai.data import Dataset, collate, get_scale
from reconstruction_ai.fixtures import make_fixture
from reconstruction_ai.metrics import errors, evaluate, instances, match_instances, overlap
from reconstruction_ai.model import ModelConfig, Reconstructor, masked_loss
from reconstruction_ai.train import TrainConfig, load_checkpoint, train
from reconstruction_ai.uncertainty import fit_conformal, intervals, predict


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        test_root=Path(__file__).resolve().parents[1]/"runs/test-tmp"
        test_root.mkdir(parents=True,exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=test_root)
        cls.manifest = make_fixture(Path(cls.tmp.name)/"fixture")
        cls.data = Dataset(cls.manifest)
        cls.scales = cls.data.fit_scales()
        cls.cfg = ModelConfig(output_size=16,width=4,embedding=16,heads=2,dropout=0.)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def observation(self, count=5):
        s = self.data.select("train")[2]
        return self.data.observe(s,self.data.indices(s,count,7),get_scale(self.scales,s))

    def test_known_map_errors(self):
        p = np.array([[1.,2.],[3.,4.]])
        g = np.array([[1.,1.],[1.,1.]])
        m = errors(p,g,np.ones((2,2),bool))
        self.assertEqual(m["mae_mm"],1.5)
        self.assertAlmostEqual(m["rmse_mm"],np.sqrt(3.5))
        self.assertEqual(errors(p,g,np.zeros((2,2),bool))["mae_mm"],None)

    def test_known_overlap_and_empty(self):
        a,b = np.array([1,1,0,0]),np.array([1,0,1,0])
        self.assertEqual(overlap(a,b)["dice"],.5)
        self.assertAlmostEqual(overlap(a,b)["iou"],1/3)
        self.assertEqual(overlap([0],[0]),{"dice":1.,"iou":1.})

    def test_instance_association_not_list_order(self):
        mask = np.zeros((8,8),bool)
        mask[1:3,1:3]=True; mask[5:7,5:7]=True
        depth = np.zeros((8,8)); depth[1:3,1:3]=.5; depth[5:7,5:7]=2.
        target = instances(mask,[.008,.008,.003],depth)
        prediction = list(reversed(instances(mask,[.008,.008,.003],depth)))
        out = match_instances(prediction,target)
        self.assertEqual(len(out["matched"]),2)
        self.assertEqual([m["mean_depth_error_mm"] for m in out["matched"]],[0.,0.])
        self.assertAlmostEqual(target[0]["area_mm2"],4.)
        self.assertEqual(target[0]["centroid_mm"],[2.,2.])
        self.assertEqual(match_instances([],target)["missed_defects"],2)
        self.assertEqual(match_instances(prediction,[])["false_positives"],2)

    def test_volume_thickness_and_missed_metrics(self):
        truth = np.array([[1.,0.],[0.,0.]])
        valid = np.ones((2,2),bool)
        out = evaluate({"depth_mm":np.zeros((2,2)),"footprint":np.zeros((2,2))},
                       {"depth_mm":(truth,valid),"footprint":(truth,valid)},[.002,.002,.003])
        self.assertEqual(out["volume_absolute_error_mm3"],1.)
        self.assertEqual(out["material_loss_whole_known"]["mae_mm"],.25)
        self.assertEqual(out["material_loss_defect_known"]["mae_mm"],1.)
        self.assertEqual(out["remaining_thickness_whole_known"]["mae_mm"],.25)
        self.assertEqual(out["instances"]["missed_defects"],1)

    def test_nonzero_instance_dimensions_and_depth(self):
        truth=np.zeros((4,4),bool); truth[0,0]=True
        prediction=np.zeros((4,4),bool); prediction[:2,:2]=True
        p=instances(prediction,[.004,.004,.003],np.ones((4,4))*2)
        g=instances(truth,[.004,.004,.003],np.ones((4,4))*.5)
        m=match_instances(p,g)["matched"][0]
        self.assertAlmostEqual(m["area_error_mm2"],3.)
        self.assertAlmostEqual(m["diameter_error_mm"],2/np.sqrt(np.pi))
        self.assertAlmostEqual(m["localization_error_mm"],np.sqrt(.5))
        self.assertAlmostEqual(m["mean_depth_error_mm"],1.5)

    def test_overlap_unknown_is_not_perfect(self):
        empty=np.zeros((2,2))
        result=evaluate({"depth_mm":empty,"footprint":empty},
                        {"footprint":(empty,np.zeros((2,2),bool))},[.002,.002,.003])
        self.assertIsNone(result["overlap_known"]["dice"])
        with self.assertRaises(ValueError):
            evaluate({"depth_mm":empty,"footprint":empty+np.nan},{},[.002,.002,.003])

    def test_nested_subsets_and_invalid_budget(self):
        s=self.data.samples[0]
        a,b=self.data.indices(s,3,99),self.data.indices(s,5,99)
        np.testing.assert_array_equal(a,b[:3])
        self.assertEqual(len(set(b)),5)
        with self.assertRaises(ValueError): self.data.indices(s,7,99)
        with self.assertRaises(ValueError): self.data.observe(s,[0,0],get_scale(self.scales,s))

    def test_sparse_reader_does_not_open_hidden_record_or_labels(self):
        s=copy.deepcopy(self.data.samples[0]); idx=[0,1]
        # Poison all unacquired paths after manifest audit; observation must not touch them.
        for r in s["records"][2:]:
            r["waveform"]["path"]="hidden-must-not-be-read.npy"
            r["baseline"]["path"]="hidden-baseline.npy"
        s["labels"]={"depth_mm":{"value":{"path":"hidden-label.npy"},"valid":{}}}
        obs=self.data.observe(s,idx,get_scale(self.scales,s))
        self.assertEqual(obs["signals"].shape,(1,2,2,128))

    def test_missing_baseline_and_zero_waveform_are_not_unavailable(self):
        s=copy.deepcopy(self.data.samples[0]); s["records"][0].pop("baseline")
        obs=self.data.observe(s,[0],get_scale(self.scales,s))
        self.assertEqual(float(obs["context"][0,0,-1]),0.)
        self.assertTrue(torch.equal(obs["signals"][0,0,1],torch.zeros(128)))
        self.assertTrue(obs["observed"].all())
        obs["signals"].zero_()
        self.assertTrue(torch.isfinite(Reconstructor(self.cfg)(obs)["depth_mm"]).all())

    def test_padding_permutation_nan_and_full_scan(self):
        model=Reconstructor(self.cfg).eval()
        obs=collate([self.observation(3),self.observation(6)])
        with torch.no_grad(): a=model(obs)["depth_mm"]
        poison={k:v.clone() for k,v in obs.items()}
        poison["signals"][~obs["observed"]]=float("nan")
        poison["context"][~obs["observed"]]=float("nan")
        with torch.no_grad(): b=model(poison)["depth_mm"]
        torch.testing.assert_close(a,b)
        order=torch.tensor([5,2,1,4,3,0])
        perm={k:v[:,order] if k in ("signals","context","observed") else v for k,v in obs.items()}
        with torch.no_grad(): c=model(perm)["depth_mm"]
        torch.testing.assert_close(a,c,atol=1e-6,rtol=1e-5)
        # No observed records still has a finite prior via a null token.
        poison["observed"].zero_(); poison["signals"].fill_(float("nan")); poison["context"].fill_(float("nan"))
        self.assertTrue(torch.isfinite(model(poison)["depth_mm"]).all())

    def test_output_bounds_and_both_aggregators(self):
        for aggregation in ("mean","attention"):
            model=Reconstructor(ModelConfig(output_size=16,width=4,embedding=16,heads=2,aggregation=aggregation))
            out=model(self.observation())
            self.assertEqual(out["depth_mm"].shape,(1,1,16,16))
            self.assertTrue(((out["depth_mm"]>=0)&(out["depth_mm"]<=3.)).all())
            torch.testing.assert_close(out["depth_mm"]+out["remaining_thickness_mm"],torch.full((1,1,16,16),3.))
            self.assertTrue((out["aleatoric_variance_mm2"]>=0).all())

    def test_missing_labels_nan_zero_gradient(self):
        model=Reconstructor(self.cfg)
        pred=model(self.observation())
        value=torch.full((1,1,16,16),float("nan"))
        valid=torch.zeros_like(value,dtype=torch.bool)
        loss,terms=masked_loss(pred,{"depth_mm":(value,valid)},torch.tensor([3.]))
        self.assertEqual(float(loss.detach()),0.)
        self.assertEqual(terms,{})
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in model.parameters()))

    def test_masked_loss_known_gradient_and_no_surrogate_depth(self):
        logits=torch.zeros(1,1,2,2,requires_grad=True)
        depth=torch.ones(1,1,2,2,requires_grad=True)
        pred={"depth_mm":depth,"footprint_logits":logits}
        target=torch.tensor([[[[1.,float("nan")],[float("nan"),float("nan")]]]])
        valid=torch.tensor([[[[True,False],[False,False]]]])
        loss,_=masked_loss(pred,{"footprint":(target,valid)},torch.tensor([3.]))
        self.assertAlmostEqual(float(loss.detach()),np.log(2),places=6)
        loss.backward()
        self.assertAlmostEqual(float(logits.grad[0,0,0,0]),-.5)
        self.assertEqual(torch.count_nonzero(logits.grad),1)
        self.assertEqual(torch.count_nonzero(depth.grad),0)

    def test_domain_units_hash_and_unavailable_checks(self):
        s=copy.deepcopy(self.data.samples[0]); scale=copy.deepcopy(get_scale(self.scales,s))
        scale["observable"]="voltage_v"
        with self.assertRaises(ValueError): self.data.observe(s,[0],scale)
        s["records"][0]["valid"]=False
        with self.assertRaises(ValueError): self.data.observe(s,[0],get_scale(self.scales,s))
        ref=copy.deepcopy(s["records"][0]["waveform"]); ref["sha256"]="0"*64
        with self.assertRaises(ValueError): self.data.read(ref)

    def bad_manifest(self, mutate):
        spec=copy.deepcopy(self.data.spec); mutate(spec)
        path=self.manifest.parent/"invalid-manifest.json"
        path.write_text(json.dumps(spec))
        try:
            with self.assertRaises(ValueError): Dataset(path)
        finally: path.unlink()

    def test_independent_groups_geometry_and_duplicate_recordings(self):
        self.bad_manifest(lambda x:x["samples"][4].update(group_id=x["samples"][0]["group_id"]))
        self.bad_manifest(lambda x:x["samples"][4].update(geometry_id=x["samples"][0]["geometry_id"]))
        self.bad_manifest(lambda x:x["samples"][4]["records"][0].update(waveform=x["samples"][0]["records"][0]["waveform"]))

    def test_surrogate_labels_cannot_be_depth(self):
        self.bad_manifest(lambda x:x["samples"][-1]["labels"].update(depth_mm=x["samples"][0]["labels"]["depth_mm"]))

    def test_scale_train_only(self):
        original=self.data.samples
        self.data.samples=self.data.select("train")
        try: train_scales=self.data.fit_scales()
        finally: self.data.samples=original
        self.assertEqual(self.scales,train_scales)

    def test_conformal_quantile_grouping_clipping_and_holdouts(self):
        cases=[]
        for i in range(9):
            s={"split":"uncertainty_calibration","group_id":str(i)}
            cases.append((s,{"depth_mm":np.zeros((1,1)),"total_variance_mm2":np.ones((1,1))},np.array([[float(i+1)]]),np.ones((1,1),bool)))
        cal=fit_conformal(cases+cases,alpha=.2)
        self.assertEqual(cal["independent_groups"],9)
        self.assertEqual(cal["q"],8.) # ceil((9+1)*.8) = 8
        lo,hi=intervals(cases[0][1],cal,3.)
        self.assertEqual(float(lo[0,0]),0.); self.assertEqual(float(hi[0,0]),3.)
        tiny=fit_conformal(cases[:1],alpha=.1)
        self.assertTrue(tiny["vacuous"])
        cases[0][0]["split"]="test"
        with self.assertRaises(ValueError): fit_conformal(cases)

    def test_ensemble_variance_law(self):
        class Constant(torch.nn.Module):
            def __init__(self,value): super().__init__(); self.value=value
            def forward(self,obs):
                x=torch.full((1,1,1,1),self.value)
                return {"depth_mm":x,"aleatoric_variance_mm2":torch.ones_like(x)*.25,"footprint":x/3,"center":x/3}
        out=predict([Constant(1.),Constant(2.)],{"thickness_mm":torch.tensor([3.])})
        self.assertEqual(float(out["depth_mm"]),1.5)
        self.assertEqual(float(out["epistemic_variance_mm2"]),.25)
        self.assertEqual(float(out["total_variance_mm2"]),.5)

    def test_real_forward_backward_and_checkpoint(self):
        config=TrainConfig(max_steps=1,min_measurements=5,max_measurements=6,max_seconds=60,max_rss_mib=1536)
        run=Path(self.tmp.name)/"one-step"
        model,result=train(self.manifest,run,self.cfg,config)
        self.assertEqual(result["updates"],1)
        model.eval(); loaded,meta=load_checkpoint(run/"last.pt")
        with torch.no_grad():
            torch.testing.assert_close(model(self.observation())["depth_mm"],loaded(self.observation())["depth_mm"],rtol=0,atol=0)
        self.assertIn("optimizer",meta)
        self.assertIn("torch_rng",meta)
        with self.assertRaises(FileExistsError): train(self.manifest,run,self.cfg,config)

    def test_research_rejects_fixtures_and_debug_large_run(self):
        with self.assertRaises(ValueError): TrainConfig(max_steps=9)
        with self.assertRaises(ValueError): train(self.manifest,Path(self.tmp.name)/"forbidden",self.cfg,TrainConfig(mode="research"))

    def test_output_cannot_touch_simulation_directory(self):
        from reconstruction_ai.train import ai_output
        with self.assertRaises(ValueError): ai_output(Path(__file__).resolve().parents[2]/"traxis/protected.json")

    def test_read_only_existing_bank_adapter(self):
        import hashlib
        from reconstruction_ai.adapters import convert_bank
        from reconstruction_ai.audit import sha
        s=self.data.select("train")[2]
        arrays={"time_s":np.arange(128)*1e-6,
                "waveforms":np.stack([self.data.read(r["waveform"]) for r in s["records"]]),
                "baseline":np.stack([self.data.read(r["baseline"]) for r in s["records"]]),
                "sensors_xy_m":np.array(s["sensors_xy_m"]),
                "depth_mm":np.array(self.data.read(s["labels"]["depth_mm"]["value"]))}
        hashes={}
        for k,a in arrays.items():
            h=hashlib.sha256(); h.update(f"{a.dtype.str}:{a.shape}".encode()); h.update(a.tobytes()); hashes[k]=h.hexdigest()
        manifest={"schema_version":1,"metadata":{"specimen_id":"bank-fixture","split":"train",
                  "domain":"fixture-target","observable":"arbitrary","validation_status":"plumbing_only"},
                  "plate":{"width_m":.016,"height_m":.016,"thickness_m":.003},
                  "actions":[{"transmitter":r["tx"],"receiver":r["rx"],"frequency_hz":r["frequency_hz"]} for r in s["records"]],"sha256":hashes}
        source=Path(self.tmp.name)/"source-bank.npz"
        np.savez_compressed(source,manifest=np.array(json.dumps(manifest)),**arrays)
        before=sha(source)
        target=convert_bank(source,Path(self.tmp.name)/"converted",group_id="bank-group",geometry_id="bank-geometry",
                            material="fixture",license_id="project fixture")
        self.assertEqual(sha(source),before)
        converted=Dataset(target)
        labels=converted.labels(converted.samples[0],(16,16))
        np.testing.assert_array_equal(labels["depth_mm"][0].numpy()[0,0],arrays["depth_mm"])

    def test_pretraining_and_same_target_subsets_plan(self):
        from reconstruction_ai.plan import plan
        path=Path(self.tmp.name)/"experiment-plan"
        base=Path(__file__).resolve().parents[1]/"configs/debug.json"
        commands=plan(self.manifest,base,path,sizes=(1,2),seeds=(9,))
        self.assertEqual(len(commands),12)
        self.assertTrue(all(c["status"]=="planned; not executed" for c in commands))

    def test_transfer_ancestors_cannot_use_target_holdouts(self):
        from dataclasses import asdict
        path=Path(self.tmp.name)/"unsafe-ancestor.pt"
        holdout=self.data.select("test")[0]
        model=Reconstructor(self.cfg)
        torch.save({"model_config":asdict(self.cfg),"model":model.state_dict(),
                    "provenance":{"training_groups":["source-train"],"validation_groups":["source-validation"],
                                  "pretraining_groups":[holdout["group_id"]],
                                  "training_geometry_ids":["source-train-geometry"],
                                  "validation_geometry_ids":["source-validation-geometry"]}},path)
        with self.assertRaisesRegex(ValueError,"held-out target specimen"):
            train(self.manifest,Path(self.tmp.name)/"leaky-target",self.cfg,TrainConfig(max_steps=1),path)


if __name__=="__main__": unittest.main()
