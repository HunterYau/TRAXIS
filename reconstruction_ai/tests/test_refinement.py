import copy
from dataclasses import asdict,replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from reconstruction_ai.accuracy_context import attach_accuracy_context
from reconstruction_ai.accuracy_loss import accuracy_loss,signed_distance_term
from reconstruction_ai.center_metrics import center_metrics
from reconstruction_ai.data import Dataset,get_scale,collate
from reconstruction_ai.fixtures import make_fixture
from reconstruction_ai.information import amplitude_summary,OrderedStatistics
from reconstruction_ai.model import ModelConfig,build_model
from reconstruction_ai.refinement import propose_regions
from reconstruction_ai.runtime import configure_runtime
from reconstruction_ai.train import TrainConfig,train,load_checkpoint,checkpoint
from reconstruction_ai.uncertainty import predict
from reconstruction_ai.evaluate import evaluate_run


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]/"runs/test-tmp";root.mkdir(parents=True,exist_ok=True)
        cls.tmp=tempfile.TemporaryDirectory(dir=root);cls.root=Path(cls.tmp.name)
        cls.manifest=make_fixture(cls.root/"fixture",size=32)
        spec=json.loads(cls.manifest.read_text())
        for s in spec["samples"]:
            s["domain_type"]="fixture";s["compatibility"]={"reviewed":True,"group":"random fixture only","source":"unit fixture, no physical claim"}
        cls.manifest.write_text(json.dumps(spec));cls.data=Dataset(cls.manifest);cls.scales=cls.data.fit_scales()
        cls.cfg=ModelConfig(architecture="accuracy",accuracy_version=1,output_size=32,accuracy_width=8,accuracy_embedding=32,
                            heads=2,roi_count=2,roi_size=16,accuracy_record_chunk=2,roi_min_separation_mm=1.,dropout=0.)
        cls.tc=TrainConfig(max_steps=1,min_measurements=5,max_measurements=6,max_seconds=90,max_rss_mib=2048,min_free_ram_mib=512)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def observation(self,n=2):
        s=self.data.samples[2]
        return attach_accuracy_context(self.data.observe(s,list(range(n)),get_scale(self.scales,s)),s,self.cfg)

    def test_parseval_amplitude_energy_and_peak(self):
        x=torch.zeros(1,2,128);x[0,0,7]=2.;x[0,1,15]=-3.
        features=torch.expm1(amplitude_summary(x)).reshape(1,2,8)
        self.assertAlmostEqual(float(features[0,0,0]),2/128,places=6)
        self.assertAlmostEqual(float(features[0,0,1]),2/np.sqrt(128),places=6)
        self.assertAlmostEqual(float(features[0,1,2]),9.,places=5)
        self.assertAlmostEqual(float(features[0,1,3]),3.,places=5)
        torch.testing.assert_close(features[:,:,4:].sum(-1),x.square().mean(-1))
        doubled=torch.expm1(amplitude_summary(2*x)).reshape(1,2,8)
        torch.testing.assert_close(doubled[:,:,4:],4*features[:,:,4:])

    def test_ordered_pool_preserves_brief_event_signed_peak_and_time(self):
        pool=OrderedStatistics(1)
        with torch.no_grad():
            pool.score.weight.fill_(10.);pool.score.bias.zero_();pool.project.weight.zero_();pool.project.bias.zero_();pool.project.weight[0,2]=1.
        x=torch.zeros(1,65,1,requires_grad=True)
        event=x.clone();event[0,11]=2.;out,times=pool(event,4)
        self.assertGreater(float(out[0,0,0].detach()),2.)
        self.assertAlmostEqual(float(times[0,0].detach()),11.5/65,places=5)
        out.sum().backward();self.assertTrue(torch.isfinite(x.grad).all())
        with torch.no_grad():a,t=pool(torch.randn(1,65,1),64)
        self.assertEqual(a.shape,(1,64,1));self.assertTrue((t[:,1:]>t[:,:-1]).all())

    def test_forward_amplitude_masking_and_gradients(self):
        model=build_model(self.cfg).eval();obs=self.observation()
        pred=model(obs);labels=self.data.labels(self.data.samples[2])
        loss,terms=accuracy_loss(pred,labels,obs["thickness_mm"]);loss.backward()
        for key in ("footprint_boundary","footprint_signed_distance","global_center","global_physical_depth"):
            self.assertIn(key,terms)
        self.assertGreater(float(model.encoder.amplitude_patch.weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.encoder.amplitude_global[-1].weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.encoder.ordered_pool.project.weight.grad.abs().sum()),0.)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        obs=collate([self.observation(1),self.observation(3)])
        with torch.no_grad():a=model(obs)
        obs["signals"][~obs["observed"]]=float("nan");obs["context"][~obs["observed"]]=float("nan")
        with torch.no_grad():b=model(obs)
        torch.testing.assert_close(a["depth_mm"],b["depth_mm"],atol=0,rtol=0)

    def test_signed_distance_direct_gradient_and_unknown_guard(self):
        truth=torch.zeros(1,1,7,7);truth[:,:,3,3]=1.;valid=torch.ones_like(truth,dtype=torch.bool)
        p=torch.full_like(truth,.5,requires_grad=True)
        loss=signed_distance_term(p,truth,valid);loss.backward()
        self.assertLess(float(p.grad[0,0,3,3]),0.);self.assertGreater(float(p.grad[0,0,0,0]),0.)
        valid[:,:,:,4:]=False
        self.assertIsNone(signed_distance_term(p,truth,valid))
        valid.fill_(True);truth[0,0,1,1]=.25
        self.assertIsNone(signed_distance_term(p,truth,valid))

    def test_proposal_nearby_and_weak_center_component_fallback(self):
        center=np.zeros((32,32));foot=np.zeros_like(center)
        center[10,10]=.9;center[10,14]=.8;foot[8:13,8:17]=.9;foot[24:27,24:27]=.9
        proposals=propose_regions(center,foot,[.032,.032],3,.5,2.)
        self.assertEqual(len(proposals),3)
        self.assertTrue(any(x[3]=="footprint-fallback" for x in proposals))
        self.assertIn((10,10),[(x[0],x[1]) for x in proposals]);self.assertIn((10,14),[(x[0],x[1]) for x in proposals])

    def test_direct_boundary_and_global_losses_mask_missing_labels(self):
        model=build_model(self.cfg);obs=self.observation();pred=model(obs);labels=self.data.labels(self.data.samples[2])
        partial={}
        for key,(target,valid) in labels.items():
            target=target.clone();valid=valid.clone();valid[...,16:]=False;target[~valid]=float("nan");partial[key]=(target,valid)
        for key in ("footprint_logits","global_center_logits","global_conditional_depth_mm"):pred[key].retain_grad()
        loss,terms=accuracy_loss(pred,partial,obs["thickness_mm"]);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for key in ("footprint_logits","global_center_logits","global_conditional_depth_mm"):
            self.assertEqual(float(pred[key].grad[...,16:].abs().sum()),0.)

    def test_phase_requires_explicit_coherent_reference(self):
        obs=self.observation();s=copy.deepcopy(self.data.samples[2]);cfg=replace(self.cfg,physics_mode="both")
        s["physics"]={"path_model":"isotropic_single_mode","assumption_source":"fixture","wave_mode":"A0","velocity_source":"fixture",
                      "group_velocity_m_s":{"100000":1000.},"packet_delay_s":0.,"phase_velocity_m_s":{"100000":1500.},"phase_velocity_source":"fixture"}
        a=attach_accuracy_context(obs,s,cfg);self.assertTrue(a["velocity_valid"].all());self.assertTrue((a["phase_velocity_m_s"]==0).all())
        s["physics"].update(phase_coherent=True,phase_reference_source="unit fixture only")
        b=attach_accuracy_context(obs,s,cfg);self.assertTrue((b["phase_velocity_m_s"]==1500).all())

    def test_physics_bias_is_bounded_and_maps_cannot_overflow(self):
        cfg=replace(self.cfg,physics_mode="both",roi_count=0,physics_bias_cap=.25)
        model=build_model(cfg).eval();obs=self.observation()
        obs["group_velocity_m_s"].fill_(1000);obs["phase_velocity_m_s"].fill_(1500);obs["velocity_valid"].fill_(True)
        obs["physics_maps"]=torch.full((1,4,32,32),1e30)
        original=torch.nn.functional.scaled_dot_product_attention;seen=[]
        def capture(*args,**kwargs):
            bias=kwargs["attn_mask"];seen.append(bias[torch.isfinite(bias)].detach())
            return original(*args,**kwargs)
        with patch("torch.nn.functional.scaled_dot_product_attention",side_effect=capture),torch.no_grad():output=model(obs)
        self.assertTrue(torch.isfinite(output["depth_mm"]).all())
        self.assertTrue(all((bias.abs()<=.25).all() for bias in seen))

    def test_accumulation_matches_explicit_mean_objective(self):
        cfg=replace(self.cfg,roi_count=0,physics_dropout=0.)
        tc=replace(self.tc,accumulation_steps=2)
        run=self.root/"mean-objective";trained,_=train(self.manifest,run,cfg,tc)
        _,metadata=load_checkpoint(run/"last.pt")
        torch.manual_seed(tc.seed);reference=build_model(cfg)
        optimizer=torch.optim.AdamW(reference.parameters(),lr=tc.lr,weight_decay=tc.weight_decay)
        cases={s["id"]:s for s in self.data.samples};losses=[]
        for micro in metadata["history"][0]["microbatches"]:
            sample=cases[micro["sample_id"]]
            obs=self.data.observe(sample,micro["indices"],get_scale(metadata["scales"],sample));obs=attach_accuracy_context(obs,sample,cfg)
            loss,_=accuracy_loss(reference(obs),self.data.labels(sample),obs["thickness_mm"]);losses.append(loss)
        torch.stack(losses).mean().backward();torch.nn.utils.clip_grad_norm_(reference.parameters(),1.);optimizer.step()
        for a,b in zip(trained.parameters(),reference.parameters()):torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)

    def test_cpu_bf16_forward_loss_backward_is_finite(self):
        model=build_model(self.cfg);obs=self.observation()
        with torch.autocast(device_type="cpu",dtype=torch.bfloat16):pred=model(obs)
        loss,_=accuracy_loss(pred,self.data.labels(self.data.samples[2]),obs["thickness_mm"]);loss.backward()
        self.assertEqual(pred["depth_mm"].dtype,torch.float32)
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_accumulation_exact_resume_optimizer_scheduler_and_logging(self):
        cfg=replace(self.cfg,dropout=.1,roi_count=1)
        tc=replace(self.tc,max_steps=2,accumulation_steps=2,lr_step_size=1,lr_gamma=.8,validation_budgets=(5,6))
        full=self.root/"acc-full";part=self.root/"acc-part";resumed=self.root/"acc-resumed"
        train(self.manifest,full,cfg,tc);train(self.manifest,part,cfg,tc,stop_after=1);train(self.manifest,resumed,cfg,tc,resume=part/"last.pt")
        _,a=load_checkpoint(full/"last.pt");_,b=load_checkpoint(resumed/"last.pt")
        for key in a["model"]:torch.testing.assert_close(a["model"][key],b["model"][key],atol=0,rtol=0)
        for key,state in a["optimizer"]["state"].items():
            for field,value in state.items():torch.testing.assert_close(value,b["optimizer"]["state"][key][field],atol=0,rtol=0)
        self.assertEqual(a["runtime_v2"]["scheduler"],b["runtime_v2"]["scheduler"])
        for row in a["history"]:
            self.assertEqual(len(row["microbatches"]),2)
            self.assertAlmostEqual(row["training_loss"],sum(x["training_loss"] for x in row["microbatches"])/2)
        self.assertEqual(a["history"][-1]["microbatches"],b["history"][-1]["microbatches"])

    def test_runtime_rejects_unsupported_cuda_strict_and_bf16(self):
        tc=replace(self.tc,mode="research",device="cuda",amp=True,amp_dtype="bfloat16")
        with patch("torch.cuda.is_available",return_value=True),patch("torch.cuda.is_bf16_supported",return_value=True):
            with self.assertRaisesRegex(ValueError,"strict CUDA"):configure_runtime(tc,self.cfg)
        with patch("torch.cuda.is_available",return_value=True),patch("torch.cuda.is_bf16_supported",return_value=False):
            with self.assertRaisesRegex(RuntimeError,"BF16"):configure_runtime(replace(tc,determinism="warn"),self.cfg)
        with self.assertRaises(ValueError):replace(self.tc,max_steps=3,accumulation_steps=3)

    def test_center_known_answer_false_positive_missed_and_partial(self):
        a=np.zeros((9,9));b=a.copy();a[2,3]=1.;a[7,7]=1.;b[2,2]=1.;b[5,1]=1.
        result=center_metrics(a,b,np.ones_like(a,bool),[.009,.009,.003],tolerance_mm=1.)
        self.assertEqual(result["localization_mae_mm"],1.);self.assertEqual(result["false_positives"],1);self.assertEqual(result["missed_centers"],1)
        self.assertFalse(center_metrics(a,b,np.zeros_like(a,bool),[.009,.009,.003])["available"])

    def test_calibrated_global_and_local_moments_stay_coherent(self):
        model=build_model(self.cfg).eval();obs=self.observation()
        maps=predict([model],obs,temperatures=[2.])
        torch.testing.assert_close(maps["global_depth_mm"],maps["global_footprint"]*maps["global_conditional_depth_mm"])
        torch.testing.assert_close(maps["depth_mm"],maps["footprint"]*maps["conditional_depth_mm"])
        with self.assertRaises(ValueError):predict([model],obs,mc_passes=2,temperatures=[2.])

    def test_empty_acquired_set_has_global_fallback_without_invented_roi_geometry(self):
        model=build_model(self.cfg).eval();obs=self.observation()
        obs["observed"].zero_();obs["signals"].fill_(float("nan"));obs["context"].fill_(float("nan"))
        with torch.no_grad():output=model(obs)
        self.assertTrue(torch.isfinite(output["depth_mm"]).all());self.assertEqual(float(output["roi_coverage"].sum()),0.)
        torch.testing.assert_close(output["depth_mm"],output["global_depth_mm"],atol=0,rtol=0)

    def test_old_accuracy_config_without_new_fields_loads_strictly(self):
        legacy=replace(self.cfg,accuracy_version=0);model=build_model(legacy)
        metadata={"model_config":asdict(legacy),"model":model.state_dict()}
        for key in ("accuracy_version","physics_bias_cap","physics_dropout","roi_min_separation_mm"):metadata["model_config"].pop(key)
        path=self.root/"old-accuracy.pt";torch.save(metadata,path);loaded,_=load_checkpoint(path)
        obs=self.observation()
        with torch.no_grad():torch.testing.assert_close(model.eval()(obs)["depth_mm"],loaded(obs)["depth_mm"],atol=0,rtol=0)

    def test_production_config_and_capacity(self):
        root=Path(__file__).resolve().parents[1]
        spec=json.loads((root/"configs/accuracy-h100-pcie.json").read_text())
        cfg=ModelConfig(**spec["model"]);tc=TrainConfig(**spec["training"])
        self.assertEqual(tc.amp_dtype,"bfloat16");self.assertEqual(tc.accumulation_steps,4);self.assertEqual(tc.determinism,"warn")
        model=build_model(cfg);self.assertLess(sum(p.numel() for p in model.parameters()),5_000_000)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA verification unavailable in this CPU-only AI environment")
    def test_cuda_bf16_small_forward_backward(self):
        if not torch.cuda.is_bf16_supported():self.skipTest("selected CUDA device lacks BF16 support")
        old=torch.are_deterministic_algorithms_enabled();warn=torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True,warn_only=True)
            model=build_model(self.cfg).cuda();obs={k:v.cuda() for k,v in self.observation().items()}
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):pred=model(obs)
            labels={k:(a.cuda(),b.cuda()) for k,(a,b) in self.data.labels(self.data.samples[2]).items()}
            loss,_=accuracy_loss(pred,labels,obs["thickness_mm"]);loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        finally:torch.use_deterministic_algorithms(old,warn_only=warn)

    def test_refined_ssl_and_encoder_transfer_and_evaluation(self):
        source=self.root/"new-ssl";target=self.root/"new-transfer";aux=self.root/"new-aux"
        train(self.manifest,source,self.cfg,replace(self.tc,stage="ssl",accumulation_steps=2))
        train(self.manifest,target,self.cfg,self.tc,init_encoder=source/"last.pt")
        train(self.manifest,aux,self.cfg,replace(self.tc,stage="surrogate"))
        rows=evaluate_run(self.manifest,[target/"last.pt"],self.root/"refined-eval",budgets=(5,),seeds=(11,))
        self.assertIn("centers",rows[0]["metrics"]);self.assertIn("refinement_coverage",rows[0]["metrics"])


if __name__=="__main__":unittest.main()
