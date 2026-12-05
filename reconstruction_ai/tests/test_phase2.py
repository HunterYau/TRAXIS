import copy
import importlib.util
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import savemat
import torch

from reconstruction_ai.active_learning import recommend
from reconstruction_ai.adapters import put_array
from reconstruction_ai.augmentation import coordinates,sensor_permutation,spatial,transform_sample
from reconstruction_ai.audit import sha
from reconstruction_ai.data import Dataset,get_scale,collate
from reconstruction_ai.fidelity import validate_domains
from reconstruction_ai.fixtures import make_fixture
from reconstruction_ai.ingest import ArrayReader,convert
from reconstruction_ai.instances import separate
from reconstruction_ai.metrics import evaluate,instances
from reconstruction_ai.model import ModelConfig,Reconstructor
from reconstruction_ai.physics import attach_physics,physics_maps
from reconstruction_ai.train import TrainConfig,load_checkpoint,train
from reconstruction_ai.grids import project_prediction


class Phase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]/"runs/test-tmp"
        root.mkdir(parents=True,exist_ok=True)
        cls.tmp=tempfile.TemporaryDirectory(dir=root)
        cls.root=Path(cls.tmp.name)
        cls.manifest=make_fixture(cls.root/"fixture")
        cls.dataset=Dataset(cls.manifest)
        cls.cfg=ModelConfig(output_size=16,width=4,embedding=16,heads=2,dropout=.1)
        cls.tc=TrainConfig(max_steps=3,min_measurements=5,max_measurements=6,validation_budget=5,
                           max_seconds=60,max_rss_mib=1536,min_free_ram_mib=512,lr_step_size=1,lr_gamma=.8)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def write_spec(self,name,edit):
        spec=copy.deepcopy(self.dataset.spec);edit(spec)
        path=self.manifest.parent/(name+".json");path.write_text(json.dumps(spec))
        return path

    @staticmethod
    def allow_symmetry(spec):
        for s in spec["samples"]:
            s["sensors_xy_m"]=[[0,0],[.016,0],[0,.016],[.016,.016]]
            s["symmetry"]={"allowed":["r90","r180","r270","mx"],"source":"unit fixture invariance only",
                           "isotropic":True,"boundary_invariant":True,"sensor_equivalent":True}

    def physics_input(self):
        t=np.arange(256);wave=np.cos(2*np.pi*16*t/256).astype(np.float32)
        obs={"signals":torch.tensor(np.stack([2*wave,wave]))[None,None],
             "context":torch.tensor([[[0,.5,1,.5,.1,1.,0.,.1,.1,3.,1.]]]),
             "observed":torch.ones(1,1,dtype=torch.bool),"thickness_mm":torch.tensor([3.])}
        meta={"path_model":"isotropic_single_mode","assumption_source":"analytic test only","baseline_matched":True,
              "wave_mode":"A0","velocity_source":"analytic test only","group_velocity_m_s":{"100000":1000.},
              "packet_delay_s":0.,"rapid_beta":1.2,"correlation_window_s":[0.,.000255]}
        return obs,meta

    def test_das_and_rapid_known_answers(self):
        obs,meta=self.physics_input()
        maps,status=physics_maps(obs,meta,3)
        np.testing.assert_allclose(maps[0,0],1.,atol=2e-6)
        np.testing.assert_allclose(maps[0,1],1.)
        np.testing.assert_allclose(maps[0,2],0.,atol=1e-6)
        obs["signals"][0,0,0]/=2
        obs["signals"][0,0,1]*=2 # opposite-phase baseline -> DI=2
        maps,status=physics_maps(obs,meta,3,mode="rapid")
        np.testing.assert_allclose(maps[0,2,1],2.,atol=2e-6)

    def test_physics_hidden_nan_mask_and_missing_metadata(self):
        obs,meta=self.physics_input(); expected,_=physics_maps(obs,meta,8)
        for k in ("signals","context","observed"):
            obs[k]=torch.cat([obs[k],obs[k]],1)
        obs["observed"][0,1]=False;obs["signals"][0,1]=float("nan");obs["context"][0,1]=float("nan")
        actual,_=physics_maps(obs,meta,8)
        torch.testing.assert_close(expected,actual)
        with self.assertRaises(ValueError): physics_maps(obs,{},8)
        maps,status=physics_maps(obs,{},8,missing="mask")
        self.assertEqual(int(torch.count_nonzero(maps)),0);self.assertTrue(status["missing"])
        bad=dict(meta);bad.pop("group_velocity_m_s")
        with self.assertRaises(ValueError):physics_maps(obs,bad,8,mode="das")

    def test_rapid_rejects_constant_and_unmatched_baseline(self):
        obs,meta=self.physics_input();obs["signals"].zero_()
        with self.assertRaises(ValueError):physics_maps(obs,meta,4,mode="rapid")
        obs,meta=self.physics_input();obs["context"][0,0,-1]=0
        with self.assertRaises(ValueError):physics_maps(obs,meta,4)

    def test_symmetry_coordinates_maps_masks_and_action_identity(self):
        spec=copy.deepcopy(self.dataset.spec);self.allow_symmetry(spec);s=spec["samples"][1]
        value=torch.zeros(1,1,8,8);value[0,0,2,1]=1
        for transform in ("r90","r180","r270","mx"):
            xy=coordinates([[1.5/8,2.5/8]],transform)[0]
            transformed=spatial(value,transform)
            y,x=torch.nonzero(transformed[0,0])[0].tolist()
            np.testing.assert_allclose([(x+.5)/8,(y+.5)/8],xy)
            acquired=np.array([True,False,True,False,True,False])
            moved,inverse,mask=transform_sample(s,transform,acquired)
            mapping=sensor_permutation(s,transform)
            for old,new in enumerate(inverse):
                self.assertEqual(moved["records"][new]["tx"],mapping[s["records"][old]["tx"]])
                self.assertEqual(moved["records"][new]["waveform"],s["records"][old]["waveform"])
                self.assertEqual(mask[new],acquired[old])
            self.assertEqual(moved["group_id"],s["group_id"]);self.assertEqual(moved["split"],s["split"])
            self.assertEqual(float(transformed.sum()),1.)

    def test_symmetry_rejects_unverified_layout_and_vector_observables(self):
        s=copy.deepcopy(self.dataset.samples[0])
        with self.assertRaises(ValueError):sensor_permutation(s,"r90")
        spec=copy.deepcopy(self.dataset.spec);self.allow_symmetry(spec);s=spec["samples"][0]
        s["observable"]="strain"
        with self.assertRaises(ValueError):sensor_permutation(s,"mx")
        s["observable"]="arbitrary";s["plate_m"][1]=.02
        with self.assertRaises(ValueError):sensor_permutation(s,"r90")

    def test_architecture_capacity_grids_and_gradients(self):
        s=self.dataset.samples[1]
        obs=self.dataset.observe(s,[0,1],get_scale(self.dataset.fit_scales(),s))
        for grid,size in ((8,128),(16,128),(32,256)):
            cfg=replace(self.cfg,output_size=size,spatial_grid=grid,temporal_bins=16,decoder_blocks=1,task_blocks=1)
            model=Reconstructor(cfg);out=model(obs)
            self.assertEqual(out["depth_mm"].shape,(1,1,size,size))
            out["depth_mm"].mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        with self.assertRaises(ValueError):replace(self.cfg,spatial_grid=32)

    def test_physics_fusion_keeps_waveform_gradient(self):
        obs,meta=self.physics_input();cfg=replace(self.cfg,physics_mode="both")
        obs,status=attach_physics(obs,{"physics":meta},cfg)
        obs["signals"].requires_grad_()
        model=Reconstructor(cfg);model(obs)["depth_mm"].mean().backward()
        self.assertGreater(float(obs["signals"].grad.abs().sum()),0.)
        self.assertTrue(any(p.grad is not None for p in model.physics_encoder.parameters()))

    def test_batched_physics_maps_survive_variable_record_collation(self):
        one,meta=self.physics_input();config=replace(self.cfg,physics_mode="both")
        one,_=attach_physics(one,{"physics":meta},config)
        two={k:(v.repeat(1,2,*([1]*(v.ndim-2))) if k in ("signals","context","observed") else v.clone()) for k,v in one.items()}
        batch=collate([one,two])
        self.assertEqual(batch["physics_maps"].shape,(2,4,16,16))
        self.assertFalse(bool(batch["observed"][0,1]))
        self.assertTrue(torch.isfinite(Reconstructor(config)(batch)["depth_mm"]).all())
        incomplete={k:v for k,v in two.items() if k!="physics_maps"}
        with self.assertRaises(ValueError):collate([one,incomplete])

    def test_common_reference_grid_preserves_targets_and_gradients(self):
        depth=torch.tensor([[[[1.,2.],[3.,4.]]]],requires_grad=True)
        projected=project_prediction({"depth_mm":depth},(4,4))["depth_mm"]
        torch.testing.assert_close(projected[0,0],torch.tensor([[1.,1.,2.,2.],[1.,1.,2.,2.],[3.,3.,4.,4.],[3.,3.,4.,4.]]))
        projected.sum().backward();torch.testing.assert_close(depth.grad,torch.full_like(depth,4.))
        with self.assertRaises(ValueError):project_prediction({"depth_mm":depth},(1,1))

    def test_output_resolution_plan_stays_unexecuted(self):
        from reconstruction_ai.plan import phase2_plan
        rows=phase2_plan(self.manifest,Path(__file__).resolve().parents[1]/"configs/debug.json",self.root/"phase2-plan",1)
        self.assertTrue(any(r["name"]=="output-256" for r in rows))
        self.assertTrue(all(r["executed"] is False for r in rows))
        self.assertTrue(next(r for r in rows if r["name"]=="das")["eligibility_issue"])

    def test_center_separation_partition_and_truth_instances(self):
        mask=np.zeros((16,16),bool);mask[4:12,2:14]=True
        center=np.zeros((16,16));center[8,4]=1;center[8,11]=1
        ids=separate(mask,center,[.016,.016,.003],min_separation_mm=3)
        self.assertEqual(len(np.unique(ids[ids>0])),2)
        np.testing.assert_array_equal(ids>0,mask)
        self.assertEqual(len(instances(mask,[.016,.016,.003])),1)
        out=evaluate({"footprint":mask.astype(float),"depth_mm":np.ones((16,16)),"center":center},
                     {"footprint":(mask.astype(float),np.ones_like(mask)),"instance_id":(ids,np.ones_like(mask))},
                     [.016,.016,.003],instance_mode="center",min_separation_mm=3)
        self.assertEqual(out["instances"]["missed_defects"],0)
        self.assertEqual(out["instances"]["true_defects"],2)

    def test_unseeded_component_never_disappears(self):
        mask=np.zeros((10,10),bool);mask[1:3,1:3]=True;mask[7:9,7:9]=True
        ids=separate(mask,np.zeros_like(mask,float),[.01,.01,.003])
        self.assertEqual(len(np.unique(ids[ids>0])),2)
        np.testing.assert_array_equal(ids>0,mask)

    def assert_resume(self,manifest,config,name):
        full=self.root/(name+"-full");partial=self.root/(name+"-partial");resumed=self.root/(name+"-resumed")
        train(manifest,full,self.cfg,config)
        train(manifest,partial,self.cfg,config,stop_after=1)
        train(manifest,resumed,self.cfg,config,resume=partial/"last.pt")
        _,a=load_checkpoint(full/"last.pt");_,b=load_checkpoint(resumed/"last.pt")
        for k in a["model"]:torch.testing.assert_close(a["model"][k],b["model"][k],rtol=0,atol=0)
        for x,y in zip(a["history"],b["history"]):
            for field in ("training_loss","validation_loss","indices","sample_id","augmentation","learning_rate"):
                self.assertEqual(x[field],y[field])
        self.assertEqual(a["runtime_v2"]["scheduler"],b["runtime_v2"]["scheduler"])
        self.assertEqual(a["runtime_v2"]["stale"],b["runtime_v2"]["stale"])
        self.assertEqual(a["runtime_v2"]["python_rng"],b["runtime_v2"]["python_rng"])
        self.assertEqual(a["runtime_v2"]["numpy_rng"],b["runtime_v2"]["numpy_rng"])
        torch.testing.assert_close(a["runtime_v2"]["mask_rng"],b["runtime_v2"]["mask_rng"],rtol=0,atol=0)
        for key,state in a["optimizer"]["state"].items():
            for field,v in state.items():torch.testing.assert_close(v,b["optimizer"]["state"][key][field],rtol=0,atol=0)
        return a,b

    def test_exact_resume_target_dropout_scheduler_symmetry(self):
        manifest=self.write_spec("symmetric",self.allow_symmetry)
        self.assert_resume(manifest,replace(self.tc,symmetry=("r90","mx"),gradient_diagnostics=True),"target")

    def test_exact_resume_ssl_mask_rng_and_decoder(self):
        a,b=self.assert_resume(self.manifest,replace(self.tc,stage="ssl",max_steps=2),"ssl")
        for k in a["runtime_v2"]["optimized"]:
            torch.testing.assert_close(a["runtime_v2"]["optimized"][k],b["runtime_v2"]["optimized"][k],rtol=0,atol=0)

    def test_resume_refuses_changed_configuration(self):
        folder=self.root/"changed-config-base"
        train(self.manifest,folder,self.cfg,self.tc,stop_after=1)
        with self.assertRaisesRegex(ValueError,"same model"):
            train(self.manifest,self.root/"changed-config-resume",self.cfg,replace(self.tc,lr=.02),resume=folder/"last.pt")

    def test_checkpoint_publication_does_not_leave_partial_final_file(self):
        from unittest.mock import patch
        from reconstruction_ai.train import checkpoint
        path=self.root/"incomplete.pt";model=Reconstructor(self.cfg)
        def interrupted(payload,stream):stream.write(b"interrupted");raise RuntimeError("simulated interrupted AI checkpoint write")
        with patch("reconstruction_ai.train.torch.save",side_effect=interrupted):
            with self.assertRaises(RuntimeError):checkpoint(path,model,None,self.tc,[],{},0,np.random.default_rng(1),[])
        self.assertFalse(path.exists())
        self.assertEqual(list(self.root.glob(".checkpoint-*.tmp")),[])

    def test_source_domain_filter_preserves_magnet_ssl_protocol(self):
        run=self.root/"source-domain-filter"
        train(self.manifest,run,self.cfg,replace(self.tc,max_steps=1,stage="ssl",domains=("fixture-magnet",)))
        _,meta=load_checkpoint(run/"last.pt")
        self.assertTrue(all(s["domain"]=="fixture-magnet" for s in meta["scales"]))

    @staticmethod
    def fidelities(spec):
        for i,s in enumerate(spec["samples"]):
            if s["damage_kind"]!="material_loss":continue
            s["domain"]="low" if i in (0,2,5) else "high"
            s["fidelity"]={"level":s["domain"],"compatibility_group":"fixture-scalar-a","source":"unit fixture only"}
            if i==5:s["split"]="validation"

    def test_multifidelity_joint_balancing_and_full_transfer(self):
        manifest=self.write_spec("fidelities",self.fidelities)
        data=Dataset(manifest);validate_domains(data.samples,("low","high"))
        train(manifest,self.root/"joint",self.cfg,replace(self.tc,max_steps=1,domains=("low","high"),balance_domains=True))
        _,summary=train(manifest,self.root/"low",self.cfg,replace(self.tc,max_steps=1,domains=("low",)))
        train(manifest,self.root/"high",self.cfg,replace(self.tc,max_steps=1,domains=("high",),freeze_encoder_steps=1),init_model=self.root/"low/last.pt")
        _,meta=load_checkpoint(self.root/"joint/last.pt")
        self.assertEqual(len(meta["scales"]),2)
        self.assertTrue(meta["provenance"]["methods"]["balanced_domains"])

    def test_multifidelity_rejects_mixed_observables_and_surrogates(self):
        spec=copy.deepcopy(self.dataset.spec);self.fidelities(spec)
        spec["samples"][1]["observable"]="strain"
        with self.assertRaises(ValueError):validate_domains(spec["samples"],("low","high"))
        spec["samples"][1]["observable"]="arbitrary";spec["samples"][1]["damage_kind"]="surrogate"
        with self.assertRaises(ValueError):validate_domains(spec["samples"],("low","high"))

    def test_safe_numeric_mat_npz_ingestion(self):
        wave=np.arange(2*128,dtype=float).reshape(2,128)
        mat=self.root/"source.mat";savemat(mat,{"wave":wave})
        npz=self.root/"source.npz";np.savez(npz,wave=wave)
        reader=ArrayReader(self.root)
        for path in (mat,npz):
            ref={"source":path.name,"sha256":sha(path),"variable":"wave","index":[1,None]}
            np.testing.assert_array_equal(reader.read(ref),wave[1])
        source_before=sha(mat)
        sample=copy.deepcopy(self.dataset.samples[0]);sample["labels"]={};sample["records"]=sample["records"][:1]
        sample["records"][0]["waveform"]={"source":mat.name,"sha256":source_before,"variable":"wave","index":[0,None]}
        sample["records"][0].pop("baseline")
        sample["metadata_reviewed"]=True;sample["channel_mapping_source"]="unit explicit directed action"
        mapping=self.root/"mapping.json";mapping.write_text(json.dumps({"samples":[sample]}))
        output=convert(mapping,self.root/"ingested")
        data=Dataset(output)
        np.testing.assert_array_equal(data.read(data.samples[0]["records"][0]["waveform"]),wave[0])
        self.assertEqual(sha(mat),source_before)
        with self.assertRaises(ValueError):reader.read({"source":mat.name,"variable":"wave","index":[0,None]})

    @unittest.skipUnless(importlib.util.find_spec("h5py"),"optional h5py is not installed; no shared dependencies changed")
    def test_optional_hdf5_selected_trace_and_memory_bound(self):
        import h5py
        path=self.root/"numeric.h5"
        values=np.arange(256,dtype=float).reshape(2,128)
        with h5py.File(path,"w") as f:f.create_dataset("group/voltage",data=values)
        ref={"source":path.name,"sha256":sha(path),"variable":"group/voltage","index":[1,None]}
        np.testing.assert_array_equal(ArrayReader(self.root).read(ref),values[1])
        with self.assertRaises(MemoryError):ArrayReader(self.root,max_mib=.0001).read(ref)

    def test_phase1_checkpoint_predictions_remain_compatible(self):
        from reconstruction_ai.uncertainty import predict
        root=Path(__file__).resolve().parents[1]/"runs/verification-v3"
        if not (root/"scratch/last.pt").exists():self.skipTest("optional retained Phase 1 runtime checkpoint is unavailable")
        model,meta=load_checkpoint(root/"scratch/last.pt")
        data=Dataset(root/"fixture/manifest.json");s=data.select("test")[0]
        obs=data.observe(s,data.indices(s,5,11),get_scale(meta["scales"],s))
        actual=predict([model],obs)["depth_mm"].numpy()[0,0]
        with np.load(root/"evaluation/case-0000-budget-5-seed-11.npz",allow_pickle=False) as f:
            np.testing.assert_allclose(actual,f["depth_mm"],rtol=1e-6,atol=1e-7)

    def test_evaluation_preserves_completed_rows_when_later_case_fails(self):
        from unittest.mock import patch
        from reconstruction_ai.evaluate import evaluate_run
        from reconstruction_ai.uncertainty import predict
        root=Path(__file__).resolve().parents[1]/"runs/verification-v3"
        checkpoint=root/"scratch/last.pt"
        if not checkpoint.exists():self.skipTest("optional retained Phase 1 checkpoint unavailable")
        manifest=self.write_spec("two-validation-cases",lambda spec:spec["samples"][5].update(split="validation"))
        calls=[0]
        def interrupted(*args,**kwargs):
            calls[0]+=1
            if calls[0]==2:raise RuntimeError("forced AI evaluation failure")
            return predict(*args,**kwargs)
        out=self.root/"partial-evaluation"
        with patch("reconstruction_ai.evaluate.predict",side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError,"forced AI"):
                evaluate_run(manifest,[checkpoint],out,split="validation",budgets=(5,),seeds=(11,))
        self.assertEqual(len((out/"metrics.jsonl").read_text().splitlines()),1)
        self.assertFalse(json.loads((out/"failure.json").read_text())["completed"])
        from reconstruction_ai.aggregate import aggregate
        with self.assertRaisesRegex(ValueError,"incomplete"):
            aggregate([("partial",out)],self.root/"refuse-partial-summary")

    def test_pool_uncertainty_refuses_test_specimens(self):
        from reconstruction_ai.active_learning import uncertainty_from_pool
        from reconstruction_ai.train import checkpoint
        data=Dataset(self.manifest);model=Reconstructor(self.cfg)
        path=self.root/"pool-model.pt"
        checkpoint(path,model,None,self.tc,data.fit_scales(),
                   {"training_groups":[],"validation_groups":[],"training_geometry_ids":[],"validation_geometry_ids":[]},
                   0,np.random.default_rng(1),[])
        with self.assertRaisesRegex(ValueError,"only explicitly unlabeled pool"):
            uncertainty_from_pool([path],self.manifest,[data.select("test")[0]["id"]])
        def edit(spec):
            s=spec["samples"][6];s["split"]="pool";s["labels"]={}
        manifest=self.write_spec("unlabeled-pool",edit)
        identity=Dataset(manifest).select("pool")[0]["id"]
        result=uncertainty_from_pool([path],manifest,[identity])
        self.assertGreaterEqual(result[identity]["mean_std_mm"],0)

    def test_validation_deficiencies_refuse_test_metrics(self):
        from reconstruction_ai.active_learning import validation_deficiencies
        folder=self.root/"validation-diagnostics";folder.mkdir()
        (folder/"provenance.json").write_text(json.dumps({"split":"test"}))
        with self.assertRaises(ValueError):validation_deficiencies(folder,{})

    def test_integrated_physics_training_evaluation_and_reporting(self):
        from reconstruction_ai.evaluate import evaluate_run
        def edit(spec):
            _,meta=self.physics_input()
            meta["correlation_window_s"]=[0.,.000127]
            for s in spec["samples"]:s["physics"]=dict(meta)
        manifest=self.write_spec("physics-training",edit)
        config=replace(self.cfg,physics_mode="both")
        run=self.root/"physics-training"
        train(manifest,run,config,replace(self.tc,max_steps=1))
        rows=evaluate_run(manifest,[run/"last.pt"],self.root/"physics-evaluation",split="validation",budgets=(5,),seeds=(11,))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["physics"]["valid_records"],{"das":5,"rapid":5})
        provenance=json.loads((self.root/"physics-evaluation/provenance.json").read_text())
        self.assertEqual(provenance["model_config"]["physics_mode"],"both")

    def test_active_learning_known_geometry_coverage_and_holdout_exclusion(self):
        def case(i,depth,diameter,split="candidate",n=1):
            return {"id":i,"group_id":i,"split":split,"damage_kind":"material_loss","compatibility_group":"plate-v",
                    "plate_thickness_mm":3.,"plate_width_mm":500.,"minimum_edge_gap_mm":2.,
                    "defects":[{"depth_mm":depth,"diameter_mm":diameter} for _ in range(n)]}
        training=[case("a",.5,20,"train")]
        pool=[case("same",.5,20),case("deep-small",2.,10),case("close-multiple",1.5,30,n=3)]
        result=recommend(training,pool,count=2)
        self.assertFalse(result["launched_simulations"])
        self.assertNotEqual(result["recommendations"][0]["candidate"]["id"],"same")
        self.assertTrue(all(not r["uncertainty_available"] for r in result["all_scores"]))
        training[0]["split"]="test"
        with self.assertRaises(ValueError):recommend(training,pool)


if __name__=="__main__":unittest.main()
