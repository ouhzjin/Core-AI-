import unittest

from ecg_core.evaluation.intervals import (associate, evaluate_record, summarize,
                                          reference_intervals, validate_waves)


def w(name, a, b):
    return dict(wave=name, onset_sample=a, peak_sample=(a+b)//2,
                offset_sample=b, end_sample_exclusive=b+1)


def cycle():
    return [w("QRS", 20, 30), w("T", 40, 50), w("P", 70, 80),
            w("QRS", 90, 100), w("T", 110, 120), w("P", 140, 150),
            w("QRS", 160, 170)]


class TestIntervalAssociation(unittest.TestCase):
    def test_geometry_and_boundary(self):
        wave = cycle()
        r = associate(wave, 200, 500)
        self.assertEqual(len(r), 3)
        self.assertEqual(r[0]["measurements"]["PR"]["reason"], "unbounded_inter_qrs_gap")
        self.assertEqual(r[2]["measurements"]["QT"]["reason"], "unbounded_inter_qrs_gap")
        m = r[1]["measurements"]
        self.assertEqual(m["PR"]["value_ms"], 40)
        self.assertEqual(m["QRS"]["value_ms"], 20)
        self.assertEqual(m["QT"]["value_ms"], 60)
        self.assertFalse(r[1]["auto_confirm_allowed"])

    def test_no_reference_scope_leakage(self):
        wave = cycle()
        plain = associate(wave, 200, 500)
        for a in wave:
            a["assessment_scope"] = "unassessed_unknown"
            a["segment_score"] = 0.999
        self.assertEqual(plain, associate(wave, 200, 500))

    def test_multiple_and_wrong_order(self):
        wave = cycle()+[w("P", 60, 65)]
        self.assertEqual(associate(wave, 200, 500)[1]["measurements"]["PR"]["reason"], "multiple_linked_waves")
        wave = cycle()+[w("P", 105, 108)]
        self.assertEqual(associate(wave, 200, 500)[1]["measurements"]["QT"]["reason"], "conflicting_wave_order")

    def test_missing_is_unknown(self):
        wave = [x for x in cycle() if x["wave"] != "P"]
        self.assertTrue(all(x["measurements"]["PR"]["value_ms"] is None
                            for x in associate(wave, 200, 500)))
        result = reference_intervals(wave, 200, 500)
        self.assertTrue(all(x["measurements"]["PR"]["state"] == "unavailable" for x in result))

    def test_overlap_and_edge(self):
        r = associate([w("QRS", 0, 10), w("P", 28, 35), w("QRS", 30, 40), w("QRS", 100, 110),
                       w("QRS", 105, 115)], 200, 500)
        self.assertEqual(r[0]["measurements"]["QRS"]["reason"], "anchor_at_record_edge")
        self.assertEqual(r[1]["measurements"]["QRS"]["reason"], "anchor_overlaps_other_wave")
        self.assertEqual(r[2]["measurements"]["QRS"]["reason"], "anchor_overlaps_qrs")

    def test_evaluation_conservation_and_wrong_link(self):
        ref = cycle()
        pred = [x.copy() for x in ref]
        pred[2] = w("P", 57, 65)  # unique but unrelated P candidate
        result = summarize(evaluate_record(ref, pred, associate(pred, 200, 500), 200, 500, .5))
        self.assertEqual(result["PR"]["reference_available"], 2)
        self.assertEqual(result["PR"]["matched_anchor_wrong_link"], 1)
        self.assertEqual(result["PR"]["correct_link"], 1)
        self.assertEqual(result["PR"]["conditional_mae_ms"], 0)
        self.assertEqual(result["QT"]["correct_link"], 2)
        self.assertEqual(result["QRS"]["correct_link"], 3)

    def test_unknown_reference_and_no_denominator(self):
        ref = [w("QRS", 20, 30), w("QRS", 90, 100), w("QRS", 160, 170)]
        pred = cycle()
        result = summarize(evaluate_record(ref, pred, associate(pred, 200, 500), 200, 500, .5))
        self.assertEqual(result["PR"]["reference_available"], 0)
        self.assertEqual(result["PR"]["emitted_unknown_reference"], 2)
        self.assertIsNone(result["PR"]["reference_correct_coverage"])
        self.assertIsNone(result["PR"]["conditional_mae_ms"])

    def test_bad_coordinates(self):
        a = w("P", 10, 20)
        a["end_sample_exclusive"] = 20
        with self.assertRaises(ValueError):
            validate_waves([a], 200)


if __name__ == "__main__":
    unittest.main()
