import unittest
import numpy as np

from ecg_core.evaluation.uncertainty import (
    temperature_scale, fit_temperature, calibration_report, risk, review_reasons,
    select_threshold, member_review, tile_review,
)


def row(conf=.9, correct=True, agreement=True, available=True, scope=True):
    return dict(confidence=conf, correct=correct, agreement=agreement,
                available=available, in_scope=scope)


class TestUncertainty(unittest.TestCase):
    def test_temperature_active_mass_and_argmax(self):
        p = [[.8,.2,0],[.1,.9,0]]
        q = temperature_scale(p, 3., [True,True,False])
        np.testing.assert_allclose(q.sum(1), 1)
        np.testing.assert_array_equal(q.argmax(1), np.argmax(p,1))
        np.testing.assert_array_equal(q[:,2], 0)
        self.assertLess(q[0,0], .8)

    def test_reject_bad_probabilities(self):
        for p in ([[.4,.4]], [[np.nan,0]], [[1.2,-.2]], [[.2,.8]]):
            with self.assertRaises(ValueError):
                temperature_scale(p, 0 if p == [[.2,.8]] else 1)

    def test_reject_inactive_mass(self):
        with self.assertRaises(ValueError):
            temperature_scale([[.4,.5,.1]], 1, [True,True,False])

    def test_perfect_calibration(self):
        r=calibration_report([[1.,0.],[0.,1.]],[0,1])
        self.assertEqual(r["ece"],0)
        self.assertEqual(r["nll"],0)
        self.assertEqual(r["brier"],0)
        self.assertEqual(r["bins"][-1]["n"],2)

    def test_binary_tie_preserves_declared_decision(self):
        self.assertEqual(calibration_report([[.5,.5]],[1],decisions=np.array([1]))["accuracy"],1.)

    def test_empty_calibration(self):
        self.assertIsNone(calibration_report(np.empty((0,2)),np.empty(0,dtype=int))["nll"])

    def test_temperature_validation_loss(self):
        p=np.array([[.99,.01],[.99,.01],[.02,.98],[.02,.98]])
        y=[0,1,0,1]
        t=fit_temperature(p,y,[.25,4])
        self.assertGreater(t,1)
        self.assertLess(calibration_report(temperature_scale(p,t),y)["nll"],calibration_report(p,y)["nll"])

    def test_fit_requires_support(self):
        with self.assertRaises(ValueError):
            fit_temperature([[.8,.2],[.4,.6]],[0,0],[.25,4])

    def test_risk_denominator_and_missing(self):
        rows=[row(), row(correct=False), row(available=False, conf=None, correct=False),
              row(scope=False), row(agreement=False)]
        r=risk(rows,.8,True)
        self.assertEqual((r["observations"],r["accepted"],r["accepted_errors"],r["masked_observations"]),(4,2,1,1))
        self.assertEqual(r["coverage"],.5)
        self.assertEqual(r["selective_error"],.5)
        self.assertEqual(r["correct_referred"],1)

    def test_no_operating_point(self):
        cfg=dict(thresholds=[.5,.8,.95],min_accepted=2,min_coverage=.2,max_selective_error=.1)
        t,curve=select_threshold([row(correct=False),row(correct=False)],cfg,True)
        self.assertIsNone(t)
        self.assertEqual(len(curve),3)
        self.assertEqual(risk([row()],t,True)["accepted"],0)
        self.assertIn("no_validation_operating_point",review_reasons(row(),t,True))

    def test_select_most_coverage_lower_threshold_tie(self):
        cfg=dict(thresholds=[.5,.7,.9],min_accepted=1,min_coverage=.1,max_selective_error=.1)
        t,_=select_threshold([row(.85),row(.6,correct=False)],cfg,False)
        self.assertEqual(t,.7)
        t,_=select_threshold([row(.99)],cfg,False)
        self.assertEqual(t,.5)

    def test_member_review_includes_missing_and_censoring(self):
        flags=member_review(["a","b","c"],{"a":True,"b":False},True,False)
        self.assertEqual(flags["missing_members"],1)
        self.assertEqual(flags["referred_members"],1)
        self.assertEqual(set(flags["review_reasons"]),{"missing_member_evidence","member_referred","censored_boundary"})
        self.assertTrue(flags["requires_review"])
        self.assertFalse(member_review(["a"],{"a":True},False,False)["auto_confirm_allowed"])

    def test_tile_disagreement_and_unavailable(self):
        tiles=[{"afib_probability":{"a":.6,"b":.4}},
               {"afib_probability":{"a":None,"b":.4}},
               {"afib_probability":{"a":.6,"b":.8}}]
        r=tile_review(tiles,["a","b"],False,False)
        self.assertEqual((r["missing_tiles"],r["disagreement_tiles"]),(1,1))
        self.assertTrue(r["requires_review"])
        self.assertFalse(r["auto_confirm_allowed"])

    def test_tile_bad_score(self):
        with self.assertRaises(ValueError):
            tile_review([{"afib_probability":{"a":2,"b":.4}}],["a","b"],False,False)
