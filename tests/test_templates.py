import json
import unittest
from pathlib import Path
import numpy as np

from ecg_core.templates.cluster import cluster_record,validate_config
from ecg_core.evaluation.template import record_metrics,aggregate_records
from ecg_core.evaluation.template_pilot import select_thresholds,oracle_eval
from ecg_core.evaluation.h4_audit import check_probabilities

CFG=json.loads((Path(__file__).resolve().parents[1]/"configs/m2_templates.json").read_text())


def row(i,split="train",fraction=1.,record="100",label="N"):
    return {"record_id":record,"patient_group":"mitdb:"+record,"lead":"MLII","split":split,
            "source_sample":360+i*360,"source_fs_hz":360,"work_fs_hz":250,
            "source_mask_fraction_in_crop":fraction,"reference_class":label}


def inputs():
    a=np.sin(np.linspace(-3,3,200));b=np.cos(np.linspace(-3,3,200))
    x=np.array([a,a*1.2+0.1,a*.8,b,b*.7,b*1.1,np.zeros(200),a],dtype=np.float32)
    e=np.zeros((len(x),128),dtype=np.float32)
    e[:3,0]=1;e[3:6,1]=1;e[6:,0]=1
    r=[row(i,label="N" if i<3 else "V") for i in range(len(x))]
    r[-1]["source_mask_fraction_in_crop"]=0.95
    return x,e,r


class TemplateTests(unittest.TestCase):
    def test_cluster_and_preserve_all_observations(self):
        x,e,rows=inputs()
        for method,threshold in (("waveform",.98),("embedding",.98)):
            a,t,v=cluster_record(x,e,rows,method,threshold,CFG)
            self.assertEqual(a.tolist(),[0,0,0,1,1,1,2,3])
            self.assertEqual(v.tolist(),[True]*6+[False]*2)
            self.assertEqual(sorted(p for c in t for p in c["member_source_samples"]),
                             [r["source_sample"] for r in rows])
            for c in t:
                self.assertTrue(c["requires_review"])
                self.assertFalse(c["auto_relabel_allowed"])
                self.assertIn(c["representative_source_sample"],c["member_source_samples"])
            self.assertEqual(t[2]["review_status"],"near_flat_core")
            self.assertEqual(t[3]["review_status"],"reference_scope_incomplete")
            self.assertIsNone(t[3]["median_work_waveform_mv"])
    def test_clusters_do_not_use_reference_labels(self):
        x,e,r=inputs()
        a,_,_=cluster_record(x,e,r,"embedding",.95,CFG)
        wrong=[dict(q,reference_class="U",predicted_class="S") for q in r]
        b,_,_=cluster_record(x,e,wrong,"embedding",.95,CFG)
        np.testing.assert_array_equal(a,b)
    def test_cross_record_duplicate_and_limit_rejected(self):
        x,e,r=inputs()
        with self.assertRaises(ValueError):
            cluster_record(x,e,r[:-1]+[row(7,record="101")],"waveform",.90,CFG)
        dup=r.copy();dup[1]=dict(dup[1],source_sample=dup[0]["source_sample"])
        with self.assertRaises(ValueError):
            cluster_record(x,e,dup,"waveform",.90,CFG)
        with self.assertRaises(ValueError):
            cluster_record(x,e,r,"waveform",.90,dict(CFG,max_record_beats=4))
    def test_empty_and_singleton(self):
        x,e,r=inputs()
        a,t,v=cluster_record(x[:0],e[:0],[],"embedding",.90,CFG)
        self.assertEqual((len(a),len(t),len(v)),(0,0,0))
        a,t,v=cluster_record(x[:1],e[:1],r[:1],"waveform",.90,CFG)
        self.assertEqual(t[0]["member_count"],1)
    def test_no_single_link_chaining(self):
        x,_,r=inputs();x=x[:3];r=r[:3]
        e=np.zeros((3,128));theta=np.radians([0,18,36])
        e[:,0]=np.cos(theta);e[:,1]=np.sin(theta)
        assignments,t,_=cluster_record(x,e,r,"embedding",.90,CFG)
        self.assertNotEqual(assignments[0],assignments[2])
        self.assertTrue(all(v["min_pair_similarity"]>=.90-1e-7 for v in t))
    def test_pair_metrics_outliers_and_unmatched(self):
        a=[0,0,1,1,1,2];refs=["N","V","N","N",None,"S"]
        r=record_metrics(a,refs,[True]*6)
        self.assertEqual(r["matched_reference_beats"],5);self.assertEqual(r["unmatched_detections"],1)
        self.assertEqual(r["same_reference_pairs"],3);self.assertEqual(r["same_template_reference_pairs"],2)
        self.assertAlmostEqual(r["reference_pair_precision"],.5)
        self.assertAlmostEqual(r["reference_pair_recall"],1/3)
        self.assertAlmostEqual(r["reference_pair_f1"],.4)
        self.assertEqual(r["mixed_template_members_by_class"]["V"],1)
        self.assertEqual(aggregate_records([r,r])["review_units"],6)
        self.assertIsNone(record_metrics([],[],[])["reference_pair_f1"])
    def test_train_only_selection_and_namespaced_templates(self):
        x,e,r=inputs();y=np.array([0]*3+[2]*5)
        a={"parts":{"train":(x,np.zeros((8,8)),y,r)},"embeddings":{"train":e}}
        selected,candidates=select_thresholds(a,CFG)
        self.assertEqual(set(selected),{"waveform","embedding"})
        for m in selected:self.assertIn(selected[m],CFG["similarity_grid"][m])
        report,templates=oracle_eval(a,"train",CFG,selected)
        self.assertEqual(report["embedding"]["overall"]["input_beats"],8)
        self.assertTrue(all(t["template_id"].startswith("oracle:") for t in templates["embedding"]))
        bad={"parts":{"train":(x,None,y,[dict(z,split="test") for z in r])},"embeddings":{"train":e}}
        with self.assertRaises(ValueError):select_thresholds(bad,CFG)
    def test_detected_evaluation_preserves_misses_and_false_detections(self):
        from unittest.mock import patch
        from ecg_core.evaluation.template_pilot import detected_eval
        x,e,r=inputs();x=x[:3];e=e[:3]
        rows=[row(i,split="validation") for i in range(3)]
        pos=[r["source_sample"] for r in rows]
        signal={"ref":np.array([pos[0],pos[1],pos[2]+100]),"labels":np.array(["N","V","N"]),
                "valid":np.ones(2000,dtype=bool)}
        probs=np.zeros((3,6));probs[:,0]=1
        a={"records":{"100":(signal,{})},"detected":{("xqrs","validation"):{"100":(x,np.zeros((3,8)),rows,probs)}},
           "metrics":{"config":{"training":{"batch_size":128}},
                      "cascade":{"xqrs":{"validation":{"overall":{"location_tp":2,"location_fp":1,"location_fn":1}}}}}}
        with patch("ecg_core.evaluation.template_pilot.infer",return_value=(probs,e)):
            report,templates,fidelity=detected_eval(a,"xqrs","validation",CFG,{"waveform":.90,"embedding":.90},None,None,None,None)
            self.assertEqual(report["embedding"]["location"],{"tp":2,"fp":1,"fn":1})
            self.assertEqual(report["waveform"]["overall"]["unmatched_detections"],1)
            self.assertEqual(fidelity["argmax_differences"],0)
            self.assertTrue(all(t["template_id"].startswith("xqrs:") for t in templates["embedding"]))
        with patch("ecg_core.evaluation.template_pilot.infer",return_value=(np.roll(probs,1,axis=1),e)):
            with self.assertRaisesRegex(ValueError,"differs"):
                detected_eval(a,"xqrs","validation",CFG,{"waveform":.90,"embedding":.90},None,None,None,None)
    def test_h4_audit_prediction_alignment(self):
        _,_,r=inputs();r=r[:2]
        p=[dict(q,predicted_class="N",class_probabilities=[1.,0.,0.,0.,0.,0.]) for q in r]
        active=np.array([True,True,True,False,False,False])
        self.assertEqual(check_probabilities(p,r,active).shape,(2,6))
        with self.assertRaises(ValueError):check_probabilities(p[::-1],r,active)
        bad=[dict(p[0],predicted_class="V"),p[1]]
        with self.assertRaises(ValueError):check_probabilities(bad,r,active)


if __name__=="__main__":unittest.main()
