import unittest
import numpy as np

class TestMeasurementQA(unittest.TestCase):
    def test_abrupt_advance_warns_without_altering_measurements(self):
        from measurement_qa import measurement_quality
        t=np.arange(300)/30
        h=np.minimum(t,4.)
        h[180:]+=9.
        original=h.copy()
        q=measurement_quality(t,h)
        self.assertIn("ABRUPT_ADVANCE_REVIEW",q["qa_flags"])
        self.assertEqual(len(q["abrupt_advances"]),1)
        self.assertEqual(q["abrupt_advances"][0]["to_frame"],180)
        self.assertAlmostEqual(q["abrupt_advances"][0]["advance_mm"],9.)
        np.testing.assert_array_equal(h,original)

    def test_early_rapid_rise_and_long_gap_not_abrupt(self):
        from measurement_qa import measurement_quality
        t=np.arange(300)/30
        h=np.ones(300); h[3:]=4.; h[150:180]=np.nan; h[180:]=9.
        q=measurement_quality(t,h)
        self.assertNotIn("ABRUPT_ADVANCE_REVIEW",q["qa_flags"])
        self.assertIn("LONG_MISSING_INTERVAL",q["qa_flags"])

