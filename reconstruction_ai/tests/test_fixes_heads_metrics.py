import json
import math
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from reconstruction_ai.accuracy_loss import accuracy_loss
from reconstruction_ai.adapters import put_array
from reconstruction_ai.aggregate import aggregate
from reconstruction_ai.defect_summary import summarize
from reconstruction_ai.evaluate import evaluate_run,separation_status
from reconstruction_ai.fixtures import make_fixture
from reconstruction_ai.metrics import evaluate
from reconstruction_ai.model import ModelConfig,build_model,masked_loss
from reconstruction_ai.objectives import LossOptions,center_focal,initialize_center_bias
from reconstruction_ai.targets import center_heatmap,prepare_targets
from reconstruction_ai.train import TrainConfig,load_checkpoint,train
from reconstruction_ai.verify_fixes import center_optimum,outline_optimum

H=torch.tensor([3.175])


def disc(cy,cx,r,n=40):
    y,x=np.mgrid[:n,:n];return ((y-cy)**2+(x-cx)**2<=r*r)


class CenterTargetTests(unittest.TestCase):
    def test_width_is_physical_and_never_below_one_pixel(self):
        point=np.zeros((50,100));point[20,30]=1;ok=np.ones_like(point,bool)
        heat=center_heatmap(point,ok,[.2,.2,.003],4.)             # dx=2 mm, dy=4 mm
        self.assertEqual(heat[20,30],1.);self.assertEqual((heat==1).sum(),1)
        self.assertAlmostEqual(float(heat[21,30]),math.exp(-.5),places=6)
        self.assertAlmostEqual(float(heat[20,32]),math.exp(-.5),places=6)
        coarse=center_heatmap(point,ok,[1.,1.,.003],4.)           # 10 and 20 mm pixels
        self.assertAlmostEqual(float(coarse[21,30]),math.exp(-.5),places=6)
        self.assertAlmostEqual(float(coarse[20,31]),math.exp(-.5),places=6)

    def test_unknown_pixels_supply_no_center_loss_or_gradient(self):
        value=torch.zeros(1,1,16,16);value[...,4,4]=1;value[...,12,12]=float("nan")
        valid=torch.ones_like(value,dtype=torch.bool);valid[...,10:,10:]=False
        heat=torch.tensor(center_heatmap(value[0,0].numpy(),valid[0,0].numpy(),[.032,.032,.003],4.))[None,None]
        self.assertEqual(int((heat==1).sum()),1)
        logits=torch.zeros_like(value).requires_grad_();loss=center_focal(logits,heat,valid);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertEqual(float(logits.grad[~valid].abs().sum()),0.)
        self.assertLess(float(logits.grad[0,0,4,4]),0.);self.assertGreater(float(logits.grad[0,0,0,15]),0.)
        nothing=center_focal(logits.detach().requires_grad_(),heat,torch.zeros_like(valid));self.assertEqual(float(nothing),0.)

    def test_hand_value_and_healthy_plate(self):
        heat=torch.tensor([[[[1.,.5,0.]]]]);ok=torch.ones_like(heat,dtype=torch.bool);logits=torch.zeros_like(heat)
        self.assertAlmostEqual(float(center_focal(logits,heat,ok)),.25*math.log(2)*(1+.5**4+1),places=6)
        self.assertAlmostEqual(float(center_focal(logits,torch.zeros_like(heat),ok)),3*.25*math.log(2),places=6)
        self.assertTrue(torch.isfinite(center_focal(torch.tensor([[[[-200.,200.,200.]]]]),heat,ok)))

    def test_uncertain_center_no_longer_fills_a_wide_blob(self):
        result=center_optimum(4.)
        self.assertGreater(result["before_region_above_0.5_mm"],25.);self.assertLess(result["after_region_above_0.5_mm"],2.5)

    def test_fresh_center_head_starts_low_without_touching_other_heads(self):
        for cfg,layer,index in ((ModelConfig(output_size=16,width=4,embedding=16,heads=2),lambda m:m.head,3),
                                (ModelConfig(output_size=16,width=4,embedding=16,heads=2,task_blocks=1),lambda m:m.task_adapters[2][-1],0),
                                (ModelConfig(architecture="accuracy",accuracy_version=2,output_size=32,accuracy_width=8,accuracy_embedding=32,heads=2),lambda m:m.head.tasks[2][-1],0)):
            model=build_model(cfg);before={k:v.clone() for k,v in model.state_dict().items()};initialize_center_bias(model)
            self.assertAlmostEqual(float(layer(model).bias[index].detach().sigmoid()),.01,places=5)
            self.assertEqual(sum(int((v!=before[k]).sum()) for k,v in model.state_dict().items()),1)


class ObjectiveTests(unittest.TestCase):
    def labels(self):
        mask=torch.tensor(disc(8,8,3,16).astype(np.float32))[None,None];ok=torch.ones_like(mask,dtype=torch.bool)
        center=torch.zeros_like(mask);center[...,8,8]=1
        return {"footprint":(mask,ok),"depth_mm":(mask*1.5,ok),"center":(center,ok)}

    def prediction(self,seed=0):
        from reconstruction_ai.accuracy import AccuracyReconstructor
        raw=torch.randn(1,8,16,16,generator=torch.Generator().manual_seed(seed)).requires_grad_()
        out=AccuracyReconstructor.outputs(raw,H.reshape(1,1,1,1));return raw,{**out,**{"global_"+k:v for k,v in out.items()}}

    def test_defaults_are_the_original_losses(self):
        labels=self.labels();aux=prepare_targets(labels,[.032,.032,.003175]);_,pred=self.prediction()
        a,ta=masked_loss(pred,labels,H,support=aux["support"]);b,tb=masked_loss(pred,labels,H,support=aux["support"],options=LossOptions(),prepared=aux)
        self.assertEqual(float(a),float(b));self.assertEqual(set(ta),{"footprint","center","depth_mm","beta_nll"});self.assertEqual(set(ta),set(tb))
        logits=pred["footprint_logits"];y,_=labels["footprint"];raw=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none")
        self.assertAlmostEqual(float(ta["footprint"]),float((raw[y>0].mean()+raw[y==0].mean())/2),places=6)

    def test_unbalanced_footprint_is_a_pixel_mean_and_depth_term_leaves_outline_alone(self):
        labels=self.labels();aux=prepare_targets(labels,[.032,.032,.003175]);raw,pred=self.prediction();option=LossOptions(footprint="unbalanced")
        _,terms=masked_loss(pred,labels,H,support=aux["support"],options=option,prepared=aux);y,_=labels["footprint"]
        expected=torch.nn.functional.binary_cross_entropy_with_logits(pred["footprint_logits"],y)
        self.assertAlmostEqual(float(terms["footprint"]),float(expected),places=6)
        gradient,=torch.autograd.grad(terms["physical_depth"],raw)
        self.assertEqual(float(gradient[:,0].abs().sum()),0.);self.assertGreater(float(gradient[:,1:3].abs().sum()),0.)

    def test_unbalanced_footprint_respects_unknown_pixels(self):
        labels=self.labels();mask,ok=labels["footprint"];ok=ok.clone();ok[...,:4,:]=False;mask=mask.clone();mask[...,:4,:]=float("nan")
        depth=labels["depth_mm"][0].clone();depth[...,:4,:]=float("nan")
        raw,pred=self.prediction();loss,_=masked_loss(pred,{"footprint":(mask,ok),"depth_mm":(depth,ok)},H,options=LossOptions(footprint="unbalanced"))
        loss.backward();self.assertTrue(torch.isfinite(raw.grad).all());self.assertEqual(float(raw.grad[...,:4,:].abs().sum()),0.)

    def test_uncertain_size_no_longer_inflates_the_outline(self):
        before,after=outline_optimum("balanced",steps=150),outline_optimum("unbalanced",steps=150)
        self.assertGreater(before["outline_diameter_mm"],after["outline_diameter_mm"]+2.)
        self.assertLess(abs(after["outline_diameter_mm"]-after["median_true_diameter_mm"]),3.)

    def test_accuracy_outline_option_changes_only_the_material_loss_term(self):
        labels=self.labels();aux=prepare_targets(labels,[.032,.032,.003175]);raw,pred=self.prediction();h=float(H)
        off,a=accuracy_loss(pred,labels,H,aux);on,b=accuracy_loss(pred,labels,H,aux,LossOptions(footprint="unbalanced"))
        self.assertEqual(set(a),set(b));changed={k for k in a if float(a[k].detach())!=float(b[k].detach())};self.assertEqual(changed,{"depth_mm","global_depth_mm"})
        plain=torch.nn.functional.smooth_l1_loss(pred["depth_mm"]/h,labels["depth_mm"][0]/h,beta=.05);self.assertAlmostEqual(float(b["depth_mm"].detach()),float(plain.detach()),places=6)
        # Weight 1 for the main map and 0.2 for its global copy; nothing else moved.
        self.assertAlmostEqual(float((on-off).detach()),1.2*float((b["depth_mm"]-a["depth_mm"]).detach()),places=5)
        value,ok=labels["depth_mm"];ok=ok.clone();ok[...,:4,:]=False;value=value.clone();value[...,:4,:]=float("nan")
        loss,_=accuracy_loss(pred,{"depth_mm":(value,ok)},H,options=LossOptions(footprint="unbalanced"));gradient,=torch.autograd.grad(loss,raw)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_accuracy_outline_option_removes_the_extra_width(self):
        off,on=[outline_optimum(k,steps=150)["outline_diameter_mm"] for k in ("accuracy","accuracy-unbalanced")]
        self.assertGreater(off,on+1.);self.assertLess(abs(on-30.),1.)

    def test_separation_switch_removes_loss_and_gradient(self):
        labels=self.labels();ids=torch.zeros(1,1,16,16);ids[...,5:11,5:8]=1;ids[...,5:11,8:11]=2
        labels={"instance_id":(ids,torch.ones_like(ids,dtype=torch.bool)),"center":labels["center"]};aux=prepare_targets(labels,[.032,.032,.003175])
        for enabled in (True,False):
            raw,pred=self.prediction();loss,terms=accuracy_loss(pred,labels,H,aux,LossOptions(separation=enabled));loss.backward()
            self.assertEqual("instance_separation" in terms,enabled);self.assertEqual(float(raw.grad[:,7].abs().sum())>0,enabled)

    def test_invalid_options_are_refused(self):
        for bad in ({"center_loss":"typo"},{"center_sigma_mm":0.},{"footprint_loss":"typo"},{"separation_training":1}):
            with self.assertRaises(ValueError):TrainConfig(**bad)


class DefectMetricTests(unittest.TestCase):
    plate=[.04,.04,.003175]     # 1 mm pixels

    def score(self,found,depth,truth,true_depth,occupancy=1.):
        ok=np.ones(truth.shape,bool)
        prediction={"footprint":np.where(found,occupancy,0.),"conditional_depth_mm":depth,"depth_mm":np.where(found,occupancy,0.)*depth}
        return evaluate(prediction,{"footprint":(truth.astype(np.float32),ok),"depth_mm":(true_depth,ok)},self.plate)

    def test_bias_sign_threshold_and_conditional_depth(self):
        truth=disc(20,20,6);actual=np.where(truth,1.5,0.)
        for predicted,shallow in ((1.2,True),(1.4,False),(1.39,True),(1.8,False)):
            d=self.score(truth,np.full(truth.shape,predicted,np.float32),truth,actual,occupancy=.6)["defects"]
            self.assertAlmostEqual(d["depth_bias_mm"],predicted-1.5,places=5);self.assertEqual(d["underestimated_defects"],int(shallow))
            self.assertAlmostEqual(d["worst_underestimate_defect_mean_mm"],max(0,1.5-predicted),places=5)
        self.assertEqual(d["depth_statistic"],"conditional_physical_depth")

    def test_worst_pixel_differs_from_worst_defect_mean(self):
        truth=disc(20,20,6);actual=np.where(truth,1.5,0.);depth=np.full(truth.shape,1.5);depth[20,20]=.4
        d=self.score(truth,depth,truth,actual)["defects"]
        self.assertAlmostEqual(d["worst_underestimate_pixel_mm"],1.1,places=6);self.assertLess(d["worst_underestimate_defect_mean_mm"],.02)
        self.assertEqual(d["underestimated_defects"],0)

    def test_misses_false_alarms_and_merges_are_separate(self):
        a,b=disc(12,12,5),disc(12,26,5);truth=a|b;actual=np.where(truth,1.,0.);flat=np.ones(truth.shape)
        d=self.score(a|disc(33,33,3),flat,truth,actual)["defects"]
        self.assertEqual((d["misses"],d["false_alarms"],d["merged_predictions"]),(1,1,[]))
        bridge=np.zeros_like(truth);bridge[11:14,12:27]=True
        d=self.score(truth|bridge,flat,truth,actual)["defects"]
        self.assertEqual((d["predicted_defects"],d["misses"],d["false_alarms"]),(1,1,0));self.assertEqual(len(d["merged_predictions"][0]["true_ids"]),2)

    def test_no_match_gives_unavailable_errors_not_zero(self):
        truth=disc(20,20,5);d=self.score(np.zeros_like(truth),np.ones(truth.shape),truth,np.where(truth,1.,0.))["defects"]
        self.assertEqual(d["misses"],1)
        for key in ("depth_abs_error_mm","depth_bias_mm","worst_underestimate_defect_mean_mm","worst_underestimate_pixel_mm","diameter_abs_error_mm","location_error_mm"):self.assertIsNone(d[key])

    def test_summary_groups_plates_and_excludes_healthy_dice(self):
        truth=disc(20,20,6);actual=np.where(truth,1.5,0.);empty=np.zeros_like(truth);rows=[]
        for group,found,depth,true in (("a",truth,1.3,truth),("a",truth,1.1,truth),("b",truth,1.8,truth),("b",empty,1.,truth),("healthy",disc(5,5,2),1.,empty)):
            rows.append({"count":7,"group_id":group,"metrics":self.score(found,np.full(truth.shape,depth),true,np.where(true,actual,0.))})
        row,=summarize(rows)
        self.assertAlmostEqual(row["depth_bias_mm"],(-.3+.3)/2);self.assertAlmostEqual(row["depth_abs_error_mm"],.3)
        self.assertAlmostEqual(row["dice"],(1.+.5)/2);self.assertAlmostEqual(row["misses_per_scan"],.25);self.assertAlmostEqual(row["false_alarms_per_scan"],1/3)
        self.assertEqual((row["plates"],row["misses_in_scans"],row["false_alarms_in_scans"],row["matched_defects_in_scans"]),(3,1,1,3))
        self.assertAlmostEqual(row["worst_underestimate_defect_mean_mm"],.4)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]/"runs/test-tmp";root.mkdir(parents=True,exist_ok=True)
        cls.tmp=tempfile.TemporaryDirectory(dir=root);cls.root=Path(cls.tmp.name);cls.manifest=make_fixture(cls.root/"fixture",size=32)
        spec=json.loads(cls.manifest.read_text())
        for i,s in enumerate(spec["samples"]):
            s["domain_type"]="fixture";s["compatibility"]={"reviewed":True,"group":"fixture","source":"software check only"}
            if s["damage_kind"]=="material_loss":
                from scipy.ndimage import label
                mask=np.load(cls.manifest.parent/s["labels"]["footprint"]["value"]["path"])
                s["labels"]["instance_id"]={"value":put_array(cls.manifest.parent,f"ids-{i}",label(mask)[0].astype(np.float32)),"valid":s["labels"]["footprint"]["valid"]}
        cls.manifest.write_text(json.dumps(spec))
        cls.accuracy=ModelConfig(architecture="accuracy",accuracy_version=2,output_size=32,accuracy_width=8,accuracy_embedding=32,heads=2,roi_count=0,dropout=0.)
        cls.tc=TrainConfig(max_steps=1,min_measurements=5,max_measurements=6,max_seconds=90,max_rss_mib=2048,min_free_ram_mib=512,center_loss="gaussian_focal",separation_training=False)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_both_models_train_evaluate_and_summarize_with_new_settings(self):
        runs=[]
        for name,cfg,tc in (("baseline",ModelConfig(output_size=32,width=4,embedding=16,heads=2),replace(self.tc,footprint_loss="unbalanced")),("accuracy",self.accuracy,self.tc)):
            train(self.manifest,self.root/name,cfg,tc);_,meta=load_checkpoint(self.root/name/"last.pt")
            self.assertEqual(meta["provenance"]["methods"]["objectives"]["center"],"gaussian_focal")
            self.assertTrue(all("instance_separation" not in row["terms"] for row in meta["history"]))
            out=self.root/(name+"-eval");rows=evaluate_run(self.manifest,[self.root/name/"last.pt"],out,budgets=[5,"full"],seeds=[11],write_plots=name=="accuracy")
            self.assertIn("defects",rows[0]["metrics"]);self.assertFalse(json.loads((out/"provenance.json").read_text())["instance_extraction"]["seam_map_used"])
            with np.load(next(out.glob("case-*.npz"))) as saved:self.assertNotIn("separation",saved.files)
            self.assertEqual([r["measurement_count"] for r in json.loads((out/"defect-summary.json").read_text())],[5,6]);runs.append((name,out))
        self.assertTrue((self.root/"accuracy-eval/defect-summary.png").exists())
        aggregate(runs,self.root/"summary");table=json.loads((self.root/"summary/defect-summary.json").read_text())
        self.assertEqual({r["method"] for r in table},{"baseline","accuracy"});self.assertTrue((self.root/"summary/defect-summary.png").exists())

    def test_seam_map_is_used_only_when_it_was_trained(self):
        trained={"train_config":{"separation_training":True},"history":[{"terms":{"instance_separation":.1}}]}
        self.assertTrue(separation_status(trained)[0]);self.assertTrue(separation_status({"train_config":{},"history":[]})[0])
        self.assertFalse(separation_status({**trained,"history":[{"terms":{"center":.1}}]})[0])
        self.assertFalse(separation_status({**trained,"train_config":{"separation_training":False}})[0])

    def test_delivered_configs_opt_in(self):
        root=Path(__file__).parents[1]/"configs"
        for name in ("accuracy-target","accuracy-h100-pcie","accuracy-h100-pilot","future-target"):
            spec=json.loads((root/(name+".json")).read_text());ModelConfig(**spec["model"]);tc=TrainConfig(**spec["training"])
            self.assertEqual((tc.center_loss,tc.center_sigma_mm,tc.separation_training),("gaussian_focal",4.,False))
            # The accuracy model's outline option stays OFF until it is compared.
            self.assertEqual(tc.footprint_loss,"unbalanced" if name=="future-target" else "balanced")


if __name__=="__main__":unittest.main()
