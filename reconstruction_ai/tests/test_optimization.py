import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from reconstruction_ai.accuracy import PatchPretrainer
from reconstruction_ai.accuracy_context import attach_accuracy_context
from reconstruction_ai.accuracy_loss import accuracy_loss
from reconstruction_ai.adapters import put_array
from reconstruction_ai.audit import sha
from reconstruction_ai.data import Dataset,get_scale,collate
from reconstruction_ai.fixtures import make_fixture
from reconstruction_ai.information import patch_clock,align_spectral
from reconstruction_ai.model import ModelConfig,build_model
from reconstruction_ai.physics import physics_maps,attach_cached_physics
from reconstruction_ai.pipeline import InputPipeline,forward_loss,CUDAPrefetch
from reconstruction_ai.probability_calibration import fit_temperature
from reconstruction_ai.storage import BoundedCache,VerifiedArrays
from reconstruction_ai.targets import prepare_targets
from reconstruction_ai.train import TrainConfig,train,load_checkpoint
from reconstruction_ai.evaluate import evaluate_run,arrays


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]/"runs/test-tmp";root.mkdir(parents=True,exist_ok=True)
        cls.tmp=tempfile.TemporaryDirectory(dir=root);cls.root=Path(cls.tmp.name)
        cls.manifest=make_fixture(cls.root/"fixture",size=32)
        spec=json.loads(cls.manifest.read_text())
        for s in spec["samples"]:
            s["domain_type"]="fixture";s["compatibility"]={"reviewed":True,"group":"fixture","source":"software check only"}
        cls.manifest.write_text(json.dumps(spec));cls.data=Dataset(cls.manifest,cache_mib=4);cls.scales=cls.data.fit_scales()
        cls.cfg=ModelConfig(architecture="accuracy",accuracy_version=2,output_size=32,accuracy_width=8,accuracy_embedding=32,heads=2,
                            roi_count=0,roi_size=16,dropout=0.,accuracy_record_chunk=2)
        cls.tc=TrainConfig(max_steps=1,min_measurements=5,max_measurements=6,max_seconds=90,max_rss_mib=2048,min_free_ram_mib=512,
                           specimen_batch_size=2,data_workers=2,host_cache_mib=4,target_cache_mib=2,physics_cache_mib=2,prefetch_mib=16)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def obs(self,n=2,s=None,cfg=None):
        s=s or self.data.samples[2];return attach_accuracy_context(self.data.observe(s,list(range(n)),get_scale(self.scales,s)),s,cfg or self.cfg)

    def plans(self):
        return [{"sample":s,"indices":[0,1],"transform":"r0"} for s in self.data.samples[1:3]]

    def test_partial_patch_clock_and_physical_spectral_alignment(self):
        centers,widths=patch_clock(129,16,"cpu")
        self.assertAlmostEqual(float(centers[-1]*129),128.)
        self.assertAlmostEqual(float(widths[-1]*129),1.)
        source=torch.arange(6,dtype=torch.float32)[None,None]*32
        aligned=align_spectral(source,32,centers*129)
        torch.testing.assert_close(aligned[0,0],centers*129)
        model=build_model(self.cfg)
        with torch.no_grad():clock=model.encoder.with_clock(torch.randn(1,2,129))
        torch.testing.assert_close(clock[4].sum(1),torch.ones(1))
        torch.testing.assert_close(clock[5].sum(1),torch.ones(1))

    def test_version_two_permutation_and_hidden_nan_clock(self):
        model=build_model(self.cfg).eval();obs=collate([self.obs(1),self.obs(3)])
        with torch.no_grad():expected=model(obs)["depth_mm"]
        for key in ("signals","context","clock_s","observed","group_velocity_m_s","phase_velocity_m_s","packet_delay_s","velocity_valid"):
            obs[key]=obs[key][:,[2,0,1]].clone()
        obs["signals"][~obs["observed"]]=float("nan");obs["context"][~obs["observed"]]=float("nan");obs["clock_s"][~obs["observed"]]=float("nan")
        obs["valid_record_indices"]=obs["observed"].flatten().nonzero().flatten()
        with torch.no_grad():actual=model(obs)["depth_mm"]
        torch.testing.assert_close(expected,actual,atol=2e-6,rtol=2e-5)

    def test_travel_windows_are_independent_of_other_record_origin(self):
        cfg=replace(self.cfg,physics_mode="both");model=build_model(cfg).eval();obs=self.obs(cfg=cfg)
        obs["group_velocity_m_s"].fill_(1000.);obs["velocity_valid"].fill_(True)
        obs["context"][0,1,5]=2.
        obs["clock_s"][0,1,0]=2e-6
        original=torch.nn.functional.scaled_dot_product_attention;biases=[]
        def capture(*a,**kw):biases.append(kw["attn_mask"].detach().clone());return original(*a,**kw)
        point=torch.tensor([[[.5,.5]]]);query=model.query(point)
        with patch("torch.nn.functional.scaled_dot_product_attention",side_effect=capture),torch.no_grad():
            first=model.memory(obs)[0];model.attend(model.attention[0],query,point,first)
            obs["context"][0,1,6]=1000000.
            obs["clock_s"][0,1,1]=1000.
            second=model.memory(obs)[0];model.attend(model.attention[0],query,point,second)
        torch.testing.assert_close(biases[0][...,:8],biases[1][...,:8],atol=0,rtol=0)
        torch.testing.assert_close(first[-2][0,:8],torch.full((8,),16e-6))
        torch.testing.assert_close(first[-2][0,8:16],torch.full((8,),32e-6))
        self.assertAlmostEqual(float(first[3][0,0]),7.5e-6,places=10)

    def test_large_origin_uses_relative_clock_without_float32_cancellation(self):
        model=build_model(self.cfg).eval();obs=self.obs()
        obs["clock_s"][:,:,0]=1e-9;obs["clock_s"][:,:,1]=1000.
        obs["context"][:,:,5]=.001;obs["context"][:,:,6]=1e6
        with torch.no_grad():memory=model.memory(obs)[0]
        self.assertAlmostEqual(float(memory[3][0,0]),7.5e-9,places=14)
        self.assertAlmostEqual(float(memory[-1][0,0]),1000.)

    def test_stage_rejects_incompatible_physical_frequency_bins(self):
        spec=copy.deepcopy(self.data.spec);spec["samples"][0]["dt_s"]=2e-6
        path=self.manifest.parent/"wrong-rate.json";path.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError,"common physical sampling"):
            train(path,self.root/"wrong-rate",self.cfg,self.tc)

    def test_ssl_supervises_pool_weights_and_statistics_projection(self):
        model=build_model(self.cfg);ssl=PatchPretrainer(model.encoder,self.cfg)
        loss=ssl(torch.randn(2,2,4096),torch.Generator().manual_seed(7));loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for parameter in (model.encoder.ordered_pool.score.weight,model.encoder.ordered_pool.project.weight,ssl.pool_decoder.weight):
            self.assertIsNotNone(parameter.grad);self.assertGreater(float(parameter.grad.abs().sum()),0.)

    def test_bounded_array_cache_hash_reuse_and_mutation_detection(self):
        path=self.root/"mutable-check.npy";np.save(path,np.arange(128,dtype=float));digest=sha(path)
        arrays=VerifiedArrays(.01)
        a=arrays.read(path,digest);b=arrays.read(path,digest)
        self.assertIs(a,b);self.assertEqual(arrays.hash_checks,1)
        with self.assertRaises(ValueError):a[0]=4.
        np.save(path,np.arange(128,dtype=float)+1)
        with self.assertRaises(ValueError):arrays.read(path,digest)
        self.assertLessEqual(arrays.cache.bytes,arrays.cache.limit)

    def test_lru_bound_and_oversize_item(self):
        cache=BoundedCache(.001,max_items=2)
        cache.put("a",np.ones(64));cache.put("b",np.ones(64));cache.put("c",np.ones(64))
        self.assertIsNone(cache.get("a"));self.assertLessEqual(cache.bytes,cache.limit)
        cache.put("huge",np.ones(1024));self.assertIsNone(cache.get("huge"))

    def test_prefetch_close_retains_sources_until_copy_stream_completed(self):
        class Stream:
            calls=0
            def synchronize(self):self.calls+=1
        stream=Stream();prefetch=CUDAPrefetch.__new__(CUDAPrefetch)
        prefetch.stream=stream;prefetch.retained=[object()];prefetch.next=object()
        prefetch.close();prefetch.close()
        self.assertEqual(stream.calls,1);self.assertFalse(prefetch.retained);self.assertIsNone(prefetch.next)

    def test_prefetch_initial_copy_failure_closes_own_stream(self):
        class Stream:
            calls=0
            def synchronize(self):self.calls+=1
        stream=Stream()
        with patch("torch.cuda.is_available",return_value=True),patch("torch.cuda.Stream",return_value=stream),patch.object(CUDAPrefetch,"preload",side_effect=RuntimeError("copy fixture failure")):
            with self.assertRaisesRegex(RuntimeError,"copy fixture failure"):CUDAPrefetch(iter([]),1)
        self.assertEqual(stream.calls,1)

    def test_cached_acquired_physics_matches_direct_and_subset(self):
        t=np.arange(256);wave=np.cos(2*np.pi*16*t/256).astype(np.float32)
        signals=torch.tensor(np.stack([2*wave,wave]))[None,None].repeat(1,2,1,1)
        context=torch.tensor([[[0,.5,1,.5,.1,1.,0.,.1,.1,3.,1.],[0,0,1,1,.1,1.,0.,.1,.1,3.,1.]]])
        obs={"signals":signals,"context":context,"observed":torch.ones(1,2,dtype=torch.bool)}
        meta={"path_model":"isotropic_single_mode","assumption_source":"analytic fixture","baseline_matched":True,
              "wave_mode":"A0","velocity_source":"fixture","group_velocity_m_s":{"100000":1000.},"packet_delay_s":0.,"rapid_beta":1.2,"correlation_window_s":[0.,.000255]}
        cfg=replace(self.cfg,physics_mode="both");cache=BoundedCache(4)
        records=[{"tx":0,"rx":j+1,"waveform":{"sha256":str(j)*64}} for j in range(2)]
        expected,_=physics_maps(obs,meta,32,"both")
        result,_=attach_cached_physics(obs,{"physics":meta},records,cfg,cache)
        torch.testing.assert_close(result["physics_maps"],expected,atol=1e-7,rtol=1e-6)
        obs["observed"][0,1]=False;obs["signals"][0,1]=float("nan")
        expected,_=physics_maps(obs,meta,32,"both")
        result,_=attach_cached_physics(obs,{"physics":meta},records,cfg,cache)
        torch.testing.assert_close(result["physics_maps"],expected,atol=1e-7,rtol=1e-6)
        self.assertGreater(cache.hits,0)

    def test_true_batch_mean_loss_and_gradient_equivalence(self):
        pipeline=InputPipeline(self.data,self.scales,self.cfg,self.tc)
        items=[pipeline.prepare(p) for p in self.plans()]
        items[0]["labels"].pop("depth_mm")  # absent supervision is not a zero map
        model=build_model(self.cfg).eval();reference=copy.deepcopy(model)
        value,_,_=forward_loss(pipeline.pack(items),model,None,self.tc,torch.Generator())
        losses=[forward_loss(pipeline.pack([item]),reference,None,self.tc,torch.Generator())[0] for item in items]
        expected=torch.stack(losses).mean()
        torch.testing.assert_close(value,expected,atol=2e-6,rtol=2e-6)
        value.backward();expected.backward()
        for a,b in zip(model.parameters(),reference.parameters()):
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=4e-6,rtol=2e-4)

    def test_batched_roi_matches_individual_specimens(self):
        cfg=replace(self.cfg,roi_count=2,roi_min_separation_mm=1.)
        model=build_model(cfg).eval()
        with torch.no_grad():model.local_refine[-1].weight.normal_(0,.01)
        a=self.obs(1,cfg=cfg);b=self.obs(3,cfg=cfg)
        with torch.no_grad():both=model(collate([a,b]));one=model(a);two=model(b)
        for key in ("depth_mm","conditional_depth_mm","roi_coverage"):
            torch.testing.assert_close(both[key],torch.cat([one[key],two[key]]),atol=3e-6,rtol=3e-5)

    def test_workers_are_ordered_and_heterogeneous_traces_are_not_padded(self):
        pipeline=InputPipeline(self.data,self.scales,self.cfg,self.tc)
        prepared=[pipeline.prepare(p) for p in self.plans()]
        prepared[1]["observation"]["signals"]=torch.randn(1,2,2,192)
        batch=pipeline.pack(prepared)
        self.assertEqual(len(batch["buckets"]),2)
        expected=[p["sample"]["id"] for p in self.plans()]
        loaded=list(pipeline.batches([[p] for p in self.plans()]))
        self.assertEqual([b["metadata"][0]["sample_id"] for b in loaded],expected)
        self.assertGreaterEqual(pipeline.targets.hits,2)

    def test_real_heterogeneous_manifest_and_ssl_buckets(self):
        spec=copy.deepcopy(self.data.spec);sample=spec["samples"][1];sample["n_time"]=192
        rng=np.random.default_rng(771)
        for j,record in enumerate(sample["records"]):
            for key in ("waveform","baseline"):
                record[key]=put_array(self.manifest.parent,f"longer-{j}-{key}",rng.normal(size=192).astype(np.float32))
        path=self.manifest.parent/"heterogeneous.json";path.write_text(json.dumps(spec))
        data=Dataset(path,cache_mib=4);cfg=replace(self.tc,stage="ssl")
        pipeline=InputPipeline(data,data.fit_scales(),self.cfg,cfg)
        plans=[{"sample":s,"indices":[0,1],"transform":"r0"} for s in data.samples[:2]]
        batch=next(iter(pipeline.batches([plans])));self.assertEqual(len(batch["buckets"]),2)
        model=build_model(self.cfg);pretrainer=PatchPretrainer(model.encoder,self.cfg)
        loss,_,records=forward_loss(batch,model,pretrainer,cfg,torch.Generator().manual_seed(1));loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertEqual(len(records),2)

    def test_signed_distance_respects_rectangular_physical_spacing(self):
        value=torch.zeros(1,1,5,5);value[:,:,2,2]=1.
        aux=prepare_targets({"footprint":(value,torch.ones_like(value,dtype=torch.bool))},[.01,.005,.003])
        distance=aux["signed_distance"][0,0]
        self.assertAlmostEqual(float(distance[2,3]/distance[3,2]),2.)

    def test_explicit_math_attention_matches_auto(self):
        model=build_model(self.cfg).eval();other=build_model(replace(self.cfg,attention_backend="math")).eval()
        other.load_state_dict(model.state_dict());obs=self.obs()
        with torch.no_grad():a=model(obs);b=other(obs)
        torch.testing.assert_close(a["depth_mm"],b["depth_mm"],atol=4e-6,rtol=4e-5)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA pipeline/evaluation verification unavailable in the CPU-only environment")
    def test_cuda_pinned_prefetch_and_bf16_batch(self):
        if not torch.cuda.is_bf16_supported():self.skipTest("CUDA device lacks BF16")
        old=torch.are_deterministic_algorithms_enabled();warn=torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True,warn_only=True)
            tc=replace(self.tc,mode="research",device="cuda",async_prefetch=True,amp=True,amp_dtype="bfloat16",determinism="warn")
            pipeline=InputPipeline(self.data,self.scales,self.cfg,tc);model=build_model(self.cfg).cuda()
            for batch in pipeline.batches([self.plans(),self.plans()]):
                loss,_,_=forward_loss(batch,model,None,tc,torch.Generator());loss.backward();self.assertTrue(torch.isfinite(loss))
        finally:torch.use_deterministic_algorithms(old,warn_only=warn)

    def test_periodic_checkpoint_replays_batched_workers_exactly(self):
        cfg=replace(self.cfg,dropout=.1,roi_count=1)
        tc=replace(self.tc,max_steps=2,accumulation_steps=2,checkpoint_interval=1,validation_budgets=(5,6))
        full=self.root/"full";part=self.root/"part";resume=self.root/"resumed"
        train(self.manifest,full,cfg,tc);train(self.manifest,part,cfg,tc,stop_after=1)
        train(self.manifest,resume,cfg,tc,resume=part/"step-000001.pt")
        _,a=load_checkpoint(full/"last.pt");_,b=load_checkpoint(resume/"last.pt")
        for key in a["model"]:torch.testing.assert_close(a["model"][key],b["model"][key],atol=0,rtol=0)
        self.assertEqual(a["history"][-1]["training_loss"],b["history"][-1]["training_loss"])
        self.assertEqual(len(a["history"][-1]["microbatches"][0]["specimens"]),2)
        self.assertTrue((resume/"step-000002.pt").exists())

    def test_prepared_targets_mask_unknown_instances(self):
        obs=self.obs();model=build_model(self.cfg);pred=model(obs)
        labels=self.data.labels(self.data.samples[2]);mask=labels["footprint"][0]
        ids=mask.clone();valid=torch.ones_like(mask,dtype=torch.bool);valid[...,16:]=False;ids[~valid]=float("nan")
        labels["instance_id"]=(ids,valid)
        aux=prepare_targets(labels,[.016,.016,.003])
        loss,_=accuracy_loss(pred,labels,obs["thickness_mm"],aux);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_temperature_balances_budgets_and_evaluation_binds_precision(self):
        known=np.ones(4,bool)
        def case(budget,p):return ({"split":"uncertainty_calibration","group_id":"a","calibration_budget":budget},np.array(p),np.array([0.,1.,0.,1.]),known)
        a=case("5",[.99,.01,.8,.2]);b=case("full",[.2,.8,.3,.7])
        x=fit_temperature([a,b]);y=fit_temperature([a,a,a,b])
        self.assertAlmostEqual(x["temperature"],y["temperature"],places=5)
        run=self.root/"eval-source";train(self.manifest,run,self.cfg,self.tc)
        cal=self.root/"cal";evaluate_run(self.manifest,[run/"last.pt"],cal,split="uncertainty_calibration",budgets=(5,),seeds=(11,),fit_probability=True,write_plots=False)
        artifact=json.loads((cal/"probability-calibration.json").read_text());artifact["inference_settings"]={"device":"cuda","precision":"bfloat16"}
        path=self.root/"wrong-precision.json";path.write_text(json.dumps(artifact))
        with self.assertRaisesRegex(ValueError,"precision/device"):
            evaluate_run(self.manifest,[run/"last.pt"],self.root/"rejected",budgets=(5,),seeds=(11,),probability_calibrations=[path],write_plots=False)

    def test_map_collection_preserves_all_heads(self):
        maps={"first":torch.arange(9).float().reshape(1,1,3,3),"second":torch.full((1,1,3,3),.25)}
        result=arrays(maps)
        for key in maps:np.testing.assert_array_equal(result[key],maps[key][0,0].numpy())

    def test_bf16_version_two_finite_and_empty_mask(self):
        model=build_model(replace(self.cfg,roi_count=1));obs=self.obs()
        with torch.autocast(device_type="cpu",dtype=torch.bfloat16):pred=model(obs)
        loss,_=accuracy_loss(pred,self.data.labels(self.data.samples[2]),obs["thickness_mm"]);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        obs["observed"].zero_();obs["signals"].fill_(float("nan"));obs["context"].fill_(float("nan"))
        with torch.no_grad():output=model(obs)
        self.assertTrue(torch.isfinite(output["depth_mm"]).all())


if __name__=="__main__":unittest.main()
