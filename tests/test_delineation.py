import importlib.util
import unittest

import numpy as np

from ecg_core.data.ludb_training import make_targets, normalized
from ecg_core.evaluation.delineation import decode, evaluate, match, select_threshold


def wave(name, a, p, b):
    return dict(wave=name, onset_sample=a, peak_sample=p, offset_sample=b, end_sample_exclusive=b+1)


def record(*waves, status="complete_triplets"):
    return dict(record_id="synthetic", waves=list(waves), annotation_status=status)


class DelineationTest(unittest.TestCase):
    def test_partial_reference_masks(self):
        r = record(wave("QRS", 20, 23, 25), wave("T", 35, 40, 45), wave("QRS", 60, 62, 64))
        y, m = make_targets(r, 80, 4)
        self.assertEqual(m[0].sum(), 0)
        self.assertEqual(m[3].sum(), 0)
        self.assertTrue((m[1:3, 20:46] == 1).all())
        self.assertTrue((m[:, 46:60] == 0).all())  # T->QRS: P not annotated; unknown gap
        self.assertTrue((m[:, :20] == 0).all())
        self.assertEqual(y[1, 20:26].sum(), 6)
        self.assertEqual(y[4, 20:26].sum(), 6)

    def test_complete_transition(self):
        r = record(wave("P", 2, 4, 6), wave("QRS", 10, 12, 14), wave("T", 20, 24, 28))
        y, m = make_targets(r, 32, 1)
        self.assertTrue((m[0, 2:15] == 1).all())
        self.assertTrue((m[0, 15:] == 0).all())
        self.assertTrue((m[1, 2:29] == 1).all())
        self.assertEqual(y[2].sum(), 9)
        self.assertEqual(y[5].sum(), 3)
        np.testing.assert_array_equal(m[:3], m[3:])

    def test_bad_records(self):
        for r in (record(wave("P", 1, 2, 3), status="requires_review"),
                  record(wave("P", 1, 2, 4), wave("QRS", 4, 5, 6)),
                  record(wave("P", 1, 2, 20))):
            with self.assertRaises(ValueError):
                make_targets(r, 10, 1)

    def test_decode_boundary_and_peak(self):
        prob = np.zeros((6, 40))
        prob[0, 0:6] = 0.8
        prob[3, 2] = 0.9
        prob[2, 34:] = 0.9
        prob[1, 18:20] = 0.9
        p, t = decode(prob, .5, 6)
        self.assertEqual((p["onset_sample"], p["peak_sample"], p["offset_sample"],
                          p["end_sample_exclusive"]), (0, 2, 5, 6))
        self.assertEqual(t["end_sample_exclusive"], 40)
        self.assertFalse(p["auto_confirm_allowed"])

    def test_cardinality_and_unknown_predictions(self):
        refs = [wave("QRS", 20, 22, 25)]
        pred = [wave("QRS", 20, 22, 24), wave("QRS", 21, 22, 25)]
        self.assertEqual(len(match(refs, pred, .5)), 1)
        r = record(*refs, wave("T", 35, 40, 45))
        y, m = make_targets(r, 80, 1)
        prob = y.copy()
        prob[0, 10:16] = .9
        prob[1, 50:56] = .9  # outside scope = unassessed
        prob[1, 28:34] = .9  # inter-wave candidate inside scope = FP
        cfg = dict(source_fs_hz=500, min_candidate_samples=6, match_iou=.5)
        result, details = evaluate([r], [y], [m], [prob], .5, cfg, True)
        self.assertEqual(result["per_class"]["P"]["unassessed_predictions"], 1)
        self.assertIsNone(result["per_class"]["P"]["f1"])
        q = result["per_class"]["QRS"]
        self.assertEqual((q["tp"], q["fp"], q["fn"], q["unassessed_predictions"]), (1, 1, 0, 1))
        self.assertEqual(q["landmark_error_ms"]["onset"]["mae"], 0)
        self.assertEqual(len(details[0]["candidates"]), 5)

    def test_select_validation_and_normalization(self):
        self.assertEqual(select_threshold([dict(threshold=.35, macro_f1=.5),
                         dict(threshold=.5, macro_f1=.5), dict(threshold=.65, macro_f1=.4)]), .5)
        self.assertTrue(np.isfinite(normalized(np.zeros(10))).all())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_model_and_masked_loss(self):
        import torch
        from ecg_core.models.delineation import DelineationNet, masked_loss
        model = DelineationNet()
        logits = model(torch.randn(2, 1, 129))
        self.assertEqual(tuple(logits.shape), (2, 6, 129))
        mask = torch.zeros_like(logits)
        mask[:, 1, 5:40] = 1
        y = torch.zeros_like(logits)
        loss = masked_loss(logits, y, mask, torch.ones(6), .5)
        changed = torch.where(mask.bool(), logits, logits + 20)
        self.assertTrue(torch.allclose(loss, masked_loss(changed, y, mask, torch.ones(6), .5)))
        loss.backward()


if __name__ == "__main__":
    unittest.main()
