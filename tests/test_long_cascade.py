import unittest
import json
import numpy as np
from ecg_core.data.beat import rr_features
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.training.long_cascade import (decode_h2_native,crop_features,classify_centers,
                                            score_cascade,coarse_stats,record_patterns,aggregate)

def predrow(p,c):
    v=None if c is None else [float(x==c) for x in BEAT_CLASSES]
    return dict(source_sample=p,class_label=c,class_probabilities=v)

class TestLongCascade(unittest.TestCase):
    def test_rate_aware_rr_and_h2_native(self):
        rr=rr_features([257,514,771],np.ones(1000,dtype=bool),source_fs=257)
        self.assertAlmostEqual(rr[1,0],1.)
        self.assertAlmostEqual(rr[1,1],1.)
        p=np.zeros(750);p[[250,500]]=.9
        self.assertEqual(decode_h2_native(p,.5,200,771),[257,514])
    def test_classification_unavailable_kept(self):
        h4=dict(pre_samples=90,post_samples=110,rr_context_intervals=4)
        def model(x,rr):
            p=np.zeros((len(x),6),dtype=np.float32);p[:,0]=1
            return p
        rows=classify_centers(np.zeros(1000),[0,257,514,1027],1028,257,h4,model)
        self.assertEqual([r["class_label"] for r in rows],[None,"N","N",None])
        self.assertEqual(len(rows),4)
    def test_location_and_class_conservation(self):
        refs={100:"N",200:"S",300:"V",400:"N"}
        rows=[predrow(100,"N"),predrow(200,None),predrow(300,"S"),predrow(500,"V")]
        score,mapping=score_cascade(refs,rows,257,50,np.ones(6,dtype=bool))
        self.assertEqual((score["location"]["tp"],score["location"]["fp"],score["location"]["fn"]),(3,1,1))
        self.assertEqual(sum(score["tp"]),1);self.assertEqual(sum(score["fp"]),2);self.assertEqual(sum(score["fn"]),3)
        self.assertEqual(score["matched_unclassified"],1)
        self.assertEqual(coarse_stats(refs,rows,257)["unavailable_centers"],1)
        self.assertEqual(mapping,{100:100,200:200,300:300})
    def test_pattern_proxy_and_aggregate(self):
        refs={100:"N",200:"V",300:"V",400:"N"};rows=[predrow(p,c) for p,c in refs.items()]
        score,mapping=score_cascade(refs,rows,257,50,np.ones(6,dtype=bool))
        cfg=dict(pattern_rule=dict(source_fs_hz=257,max_adjacent_rr_seconds=3.,min_periodic_anchors=3),
                 pattern_score_gates=[0.,.7])
        pat=record_patterns(refs,rows,mapping,500,cfg)
        self.assertEqual(pat["0.0"]["counts"]["V_PAIR"]["tp"],1)
        v=dict(scores=score,statistics=coarse_stats(refs,rows,257),pattern_counts={t:a["counts"] for t,a in pat.items()})
        out=aggregate([dict(methods={m:v for m in ("xqrs","h2_neural","h3_guarded","oracle")})],np.ones(6,dtype=bool))
        self.assertEqual(out["h3_guarded"]["classification"]["micro_f1"],1)
        self.assertEqual(out["h3_guarded"]["pattern_proxy"]["0.0"]["by_kind"]["V_PAIR"]["tp"],1)
        json.dumps(out,allow_nan=False)
