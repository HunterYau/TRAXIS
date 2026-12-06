import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from reconstruction_ai.accuracy import PatchPretrainer
from reconstruction_ai.accuracy_context import attach_accuracy_context,validate_accuracy_samples
from reconstruction_ai.accuracy_loss import accuracy_loss
from reconstruction_ai.data import Dataset,get_scale,collate
from reconstruction_ai.fixtures import make_fixture
from reconstruction_ai.metrics import evaluate,boundary_metrics,probability_metrics
from reconstruction_ai.model import ModelConfig,build_model
from reconstruction_ai.physics import attach_physics
from reconstruction_ai.probability_calibration import fit_temperature
from reconstruction_ai.train import train,TrainConfig,load_checkpoint
from reconstruction_ai.uncertainty import predict
from reconstruction_ai.evaluate import evaluate_run
from reconstruction_ai.plan import plan,phase2_plan


class AccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]/"runs/test-tmp";root.mkdir(parents=True,exist_ok=True)
        cls.tmp=tempfile.TemporaryDirectory(dir=root);cls.root=Path(cls.tmp.name)
        cls.manifest=make_fixture(cls.root/"fixture",size=32)
        spec=json.loads(cls.manifest.read_text())
        for s in spec["samples"]:
            s["domain_type"]="fixture"
            s["compatibility"]={"reviewed":True,"group":"random fixture only","source":"software unit fixture, not accepted physics"}
        cls.manifest.write_text(json.dumps(spec));cls.data=Dataset(cls.manifest);cls.scales=cls.data.fit_scales()
        cls.cfg=ModelConfig(architecture="accuracy",output_size=32,accuracy_width=8,accuracy_embedding=32,
                            heads=2,roi_count=1,roi_size=16,accuracy_record_chunk=2,dropout=0.)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def observation(self,count=2):
        s=self.data.samples[2]
        obs=self.data.observe(s,list(range(count)),get_scale(self.scales,s))
        return attach_accuracy_context(obs,s,self.cfg)

    def test_default_capacity_and_multi_token_encoder(self):
        config=ModelConfig(architecture="accuracy",output_size=256)
        model=build_model(config)
        count=sum(p.numel() for p in model.parameters())
        self.assertTrue(2_000_000<=count<=5_000_000,count)
        with torch.no_grad():a,b=model.encoder(torch.randn(1,2,1024))
        self.assertEqual(a.shape,(1,64,128));self.assertEqual(b.shape,(1,64,128))
        self.assertFalse(torch.equal(a[:,0],a[:,1]))

    def test_forward_bounds_heads_and_backward(self):
        model=build_model(self.cfg)
        obs=self.observation();pred=model(obs)
        labels=self.data.labels(self.data.samples[2])
        loss,terms=accuracy_loss(pred,labels,obs["thickness_mm"])
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(float(model.encoder.raw_patch.weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.local_refine[-1].weight.grad.abs().sum()),0.)
        self.assertEqual(pred["conditional_depth_mm"].shape,(1,1,32,32))
        self.assertTrue(((pred["conditional_depth_mm"]>=0)&(pred["conditional_depth_mm"]<=3)).all())
        torch.testing.assert_close(pred["conditional_depth_mm"]+pred["conditional_remaining_thickness_mm"],torch.full_like(pred["depth_mm"],3.))
        self.assertIn("physical_depth",terms);self.assertIn("boundary",terms)

    def test_permutation_padding_empty_and_global_fallback(self):
        config=replace(self.cfg,roi_count=0)
        model=build_model(config).eval()
        obs=collate([self.observation(1),self.observation(3)])
        with torch.no_grad():original=model(obs)
        poison={k:v.clone() for k,v in obs.items()}
        poison["signals"][~obs["observed"]]=float("nan");poison["context"][~obs["observed"]]=float("nan")
        for key in ("signals","context","observed","group_velocity_m_s","phase_velocity_m_s","packet_delay_s","velocity_valid"):
            poison[key]=poison[key][:,[2,0,1]]
        with torch.no_grad():other=model(poison)
        torch.testing.assert_close(original["depth_mm"],other["depth_mm"],atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(original["depth_mm"],original["global_depth_mm"],rtol=0,atol=0)
        obs["observed"].zero_();obs["signals"].fill_(float("nan"));obs["context"].fill_(float("nan"))
        self.assertTrue(torch.isfinite(model(obs)["depth_mm"]).all())

    def test_physical_compatibility_guards_and_missingness(self):
        bad=copy.deepcopy(self.data.samples);bad[0].pop("compatibility")
        with self.assertRaises(ValueError):validate_accuracy_samples(bad,"target")
        physical=self.observation()["physical_context"]
        self.assertTrue(torch.equal(physical[:,:6],torch.zeros(1,6)))
        bad=copy.deepcopy(self.data.samples[:2]);bad[1]["observable"]="voltage_v"
        with self.assertRaises(ValueError):validate_accuracy_samples(bad,"target")

    def test_patch_ssl_decoder_is_length_independent(self):
        model=build_model(self.cfg);ssl=PatchPretrainer(model.encoder,self.cfg)
        size=sum(p.numel() for p in ssl.decoder.parameters())
        loss=ssl(torch.randn(2,2,129),torch.Generator().manual_seed(2));loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertLess(size,10000)
        self.assertEqual(sum(p.numel() for p in ssl.decoder.parameters()),size)

    def test_physical_depth_reporting_not_occupancy_weighted(self):
        footprint=np.zeros((5,5));footprint[2,2]=.6
        physical=np.ones((5,5))*2;expected=physical*footprint
        truth=np.zeros((5,5));truth[2,2]=2
        valid=np.ones((5,5),bool)
        result=evaluate({"footprint":footprint,"depth_mm":expected,"conditional_depth_mm":physical},
                        {"footprint":(truth>0,valid),"depth_mm":(truth,valid)},[.005,.005,.003])
        self.assertEqual(result["instances"]["matched"][0]["mean_depth_error_mm"],0.)
        self.assertEqual(result["physical_depth_defect_known"]["mae_mm"],0.)
        self.assertAlmostEqual(result["material_loss_defect_known"]["mae_mm"],.8)

    def test_known_boundary_and_probability_calibration_metrics(self):
        a=np.zeros((5,5),bool);b=a.copy();a[2,1]=True;b[2,2]=True
        metrics=boundary_metrics(a,b,np.ones_like(a),[.005,.005,.003],tolerance_mm=1.)
        self.assertEqual(metrics["mean_surface_distance_mm"],1.);self.assertEqual(metrics["boundary_f1"],1.)
        self.assertAlmostEqual(probability_metrics(np.array([.2,.8]),np.array([0.,1.]),np.array([True,True]))["brier"],.04)

    def test_temperature_fitting_uses_calibration_groups_only(self):
        case=({"split":"uncertainty_calibration","group_id":"cal-1"},np.array([.99,.01,.9,.1]),np.array([0.,1.,1.,0.]),np.ones(4,bool))
        result=fit_temperature([case]);self.assertLessEqual(result["group_nll_after"],result["group_nll_before"])
        with self.assertRaises(ValueError):fit_temperature([({"split":"test","group_id":"x"},*case[1:])])

    def test_temperature_updates_probability_and_physical_moments_consistently(self):
        model=build_model(self.cfg).eval();obs=self.observation()
        raw=predict([model],obs);calibrated=predict([model],obs,temperatures=[2.])
        torch.testing.assert_close(calibrated["conditional_depth_mm"],raw["conditional_depth_mm"])
        torch.testing.assert_close(calibrated["depth_mm"],calibrated["footprint"]*calibrated["conditional_depth_mm"])
        torch.testing.assert_close(calibrated["total_variance_mm2"],calibrated["aleatoric_variance_mm2"]+calibrated["epistemic_variance_mm2"])

    def test_conditional_ensemble_mixture_known_moments(self):
        class Component(torch.nn.Module):
            def __init__(self,p,d,v):super().__init__();self.p=p;self.d=d;self.v=v
            def forward(self,obs):
                a=lambda x:torch.full((1,1,1,1),float(x))
                return {"footprint":a(self.p),"center":a(0.),"depth_mm":a(self.p*self.d),"conditional_depth_mm":a(self.d),
                        "conditional_variance_mm2":a(self.v),"aleatoric_variance_mm2":a(self.p*(self.v+self.d**2)-(self.p*self.d)**2)}
        result=predict([Component(.2,1.,.25),Component(.8,3.,1.)],{"thickness_mm":torch.tensor([4.])})
        self.assertAlmostEqual(float(result["conditional_depth_mm"]),2.6,places=6)
        self.assertAlmostEqual(float(result["conditional_variance_mm2"]),1.49,places=6)
        torch.testing.assert_close(result["depth_mm"],result["footprint"]*result["conditional_depth_mm"])

    def test_accuracy_ssl_auxiliary_and_transfer_paths(self):
        tc=TrainConfig(max_steps=1,stage="ssl",min_measurements=5,max_measurements=6,max_seconds=60,max_rss_mib=2048,min_free_ram_mib=512)
        source=self.root/"ssl-source";target=self.root/"ssl-target";aux=self.root/"aux"
        train(self.manifest,source,self.cfg,tc)
        train(self.manifest,target,self.cfg,replace(tc,stage="target"),init_encoder=source/"last.pt")
        train(self.manifest,aux,self.cfg,replace(tc,stage="surrogate"))
        _,metadata=load_checkpoint(source/"last.pt")
        self.assertLess(sum(v.numel() for k,v in metadata["runtime_v2"]["optimized"].items() if k.startswith("decoder")),10000)

    def test_accuracy_checkpoint_and_exact_small_resume(self):
        cfg=replace(self.cfg,roi_count=0,dropout=.1)
        tc=TrainConfig(max_steps=2,min_measurements=5,max_measurements=6,validation_budgets=(5,6),max_seconds=60,max_rss_mib=2048,min_free_ram_mib=512)
        full=self.root/"full";part=self.root/"part";resumed=self.root/"resumed"
        train(self.manifest,full,cfg,tc)
        train(self.manifest,part,cfg,tc,stop_after=1)
        train(self.manifest,resumed,cfg,tc,resume=part/"last.pt")
        _,a=load_checkpoint(full/"last.pt");_,b=load_checkpoint(resumed/"last.pt")
        for key in a["model"]:torch.testing.assert_close(a["model"][key],b["model"][key],rtol=0,atol=0)
        self.assertEqual(a["history"][-1]["training_loss"],b["history"][-1]["training_loss"])

    def test_accuracy_physics_travel_prior_and_hidden_measurements(self):
        sample=copy.deepcopy(self.data.samples[2])
        sample["physics"]={"path_model":"isotropic_single_mode","assumption_source":"analytic unit fixture only",
                           "wave_mode":"A0","velocity_source":"analytic fixture","group_velocity_m_s":{"100000":1000.},
                           "phase_velocity_m_s":{"100000":1500.},"phase_velocity_source":"analytic fixture","packet_delay_s":0.,
                           "baseline_matched":True,"rapid_beta":1.2,"correlation_window_s":[0.,.000127]}
        cfg=replace(self.cfg,physics_mode="both",roi_count=0)
        obs=self.data.observe(sample,[0,1],get_scale(self.scales,sample))
        obs,status=attach_physics(obs,sample,cfg);obs=attach_accuracy_context(obs,sample,cfg)
        self.assertTrue(obs["velocity_valid"].all());self.assertTrue((obs["phase_velocity_m_s"]==1500).all())
        disabled=attach_accuracy_context(obs,sample,replace(cfg,physics_mode="none"))
        self.assertFalse(disabled["velocity_valid"].any())
        disabled=attach_accuracy_context(obs,sample,replace(cfg,accuracy_travel_time=False))
        self.assertFalse(disabled["velocity_valid"].any())
        model=build_model(cfg);model(obs)["conditional_depth_mm"].mean().backward()
        self.assertGreater(float(model.attention[0].physical_gain.grad.abs()),0.)
        model.eval();padded=collate([obs,obs])
        padded["observed"][0,1]=False;padded["signals"][0,1]=float("nan")
        # Recompute guidance with the same acquired mask; it cannot contain
        # the now unavailable record. No hidden-channel preprocessing is used.
        masked={k:v[:1].clone() for k,v in padded.items()}
        masked,_=attach_physics(masked,sample,cfg)
        reference=self.data.observe(sample,[0],get_scale(self.scales,sample))
        reference,_=attach_physics(reference,sample,cfg);reference=attach_accuracy_context(reference,sample,cfg)
        with torch.no_grad():torch.testing.assert_close(model(masked)["depth_mm"],model(reference)["depth_mm"],atol=2e-6,rtol=2e-5)

    def test_accuracy_missing_labels_have_zero_gradient(self):
        model=build_model(self.cfg);obs=self.observation();pred=model(obs)
        labels=self.data.labels(self.data.samples[2]);partial={}
        for task,(target,valid) in labels.items():
            target=target.clone();valid=valid.clone();valid[...,16:]=False;target[~valid]=float("nan")
            partial[task]=(target,valid)
        for key in ("conditional_depth_mm","boundary_logits","footprint_logits"):
            pred[key].retain_grad()
        loss,_=accuracy_loss(pred,partial,obs["thickness_mm"]);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        for key in ("conditional_depth_mm","boundary_logits","footprint_logits"):
            self.assertEqual(float(pred[key].grad[...,16:].abs().sum()),0.)

    def test_accuracy_evaluation_probability_and_depth_artifacts(self):
        tc=TrainConfig(max_steps=1,min_measurements=5,max_measurements=6,max_seconds=60,max_rss_mib=2048,min_free_ram_mib=512)
        run=self.root/"eval-source";train(self.manifest,run,self.cfg,tc)
        checkpoint=run/"last.pt";cal=self.root/"probability";depth=self.root/"depth-cal";test=self.root/"probability-test"
        evaluate_run(self.manifest,[checkpoint],cal,split="uncertainty_calibration",budgets=(5,),seeds=(11,),fit_probability=True)
        artifact=cal/"probability-calibration.json"
        rows=evaluate_run(self.manifest,[checkpoint],test,budgets=(5,),seeds=(11,),probability_calibrations=[artifact])
        self.assertIn("physical_depth_defect_known",rows[0]["metrics"])
        with self.assertRaises(ValueError):
            evaluate_run(self.manifest,[checkpoint],self.root/"reuse-cal",split="uncertainty_calibration",budgets=(5,),seeds=(11,),probability_calibrations=[artifact])
        evaluate_run(self.manifest,[checkpoint],depth,split="uncertainty_calibration",budgets=(5,),seeds=(11,))
        metadata=json.loads((depth/"calibration.json").read_text());self.assertIn("conditional",metadata)
        evaluate_run(self.manifest,[checkpoint],self.root/"depth-test",budgets=(5,),seeds=(11,),calibration_path=depth/"calibration.json")

    def test_accuracy_comparison_plan_has_no_ignored_mean_ablation(self):
        base=Path(__file__).resolve().parents[1]/"configs/accuracy-target.json"
        rows=plan(self.manifest,base,self.root/"accuracy-plans",sizes=(2,),seeds=(1,))
        self.assertEqual(len(rows),3);self.assertTrue(all(x["name"].startswith("attention-") for x in rows))
        with self.assertRaises(ValueError):phase2_plan(self.manifest,base,self.root/"invalid-compact-plan",groups=2)


if __name__=="__main__":unittest.main()
