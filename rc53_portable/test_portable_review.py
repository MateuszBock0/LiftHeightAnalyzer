import unittest
from integrated_review import integrate


def sample_rows():
    return [
        {"frame": 0, "aligned_y": None, "image_y": None, "dy": 0.0, "score": 0.0, "status": "HOLD", "candidates": []},
        {"frame": 1, "aligned_y": 100.0, "image_y": 100.0, "dy": 0.0, "score": 2.0, "status": "CANDIDATE", "candidates": [(100.0, 2.0)]},
        {"frame": 2, "aligned_y": 110.0, "image_y": 110.0, "dy": 0.0, "score": 2.0, "status": "CANDIDATE", "candidates": [(110.0, 2.0), (105.0, 1.0)]},
        {"frame": 3, "aligned_y": 99.0, "image_y": 99.0, "dy": 0.0, "score": 2.0, "status": "CANDIDATE", "candidates": [(99.0, 2.0)]},
    ]


class TestReviewIntegration(unittest.TestCase):
    def test_candidate_acceptance_is_explicit(self):
        result = integrate(sample_rows(), {2: 105.0}, reference=1)
        self.assertEqual(result[2]["final_y"], 105.0)
        self.assertEqual(result[2]["final_status"], "REVIEW_ACCEPTED")

    def test_user_can_keep_hold(self):
        result = integrate(sample_rows(), {2: None}, reference=1)
        self.assertIsNone(result[2]["final_y"])
        self.assertEqual(result[2]["final_status"], "HOLD_USER")

    def test_initial_frame_cannot_be_zeroed(self):
        with self.assertRaises(ValueError):
            integrate(sample_rows(), {0: 12.0}, reference=1)

    def test_non_candidate_is_rejected(self):
        with self.assertRaises(ValueError):
            integrate(sample_rows(), {2: 104.0}, reference=1)

    def test_unflagged_frame_cannot_be_overridden(self):
        with self.assertRaises(ValueError):
            integrate(sample_rows(), {1: 100.0}, reference=1)

    def test_reference_frame_is_not_inferred(self):
        result = integrate(sample_rows(), {1: None}, reference=1)
        self.assertTrue(all(row["relative_px"] is None for row in result))


if __name__ == "__main__":
    unittest.main()
