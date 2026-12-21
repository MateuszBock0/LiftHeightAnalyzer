"""Reference-only ROI selection: synthetic geometry, not experimental data."""
import unittest
import numpy as np
from auto_calibration import select_porous_roi

class PorousROITest(unittest.TestCase):
    def specimen(self):
        image=np.full((960,540,3),170,np.uint8)
        image[:,220:290]=(65,90,160)
        return image

    def test_reflective_edge_is_excluded(self):
        image=self.specimen()
        image[:,220:248]=(170,195,245)
        roi=select_porous_roi(image,248,180,830)
        self.assertEqual(roi,(258,278))
        self.assertTrue(roi[0]>=248 and roi[1]<=290)

    def test_working_strip_is_unchanged(self):
        image=self.specimen()
        self.assertEqual(select_porous_roi(image,248,180,830),(238,258))
        image[:,220:238]=(170,195,245)
        self.assertEqual(select_porous_roi(image,248,180,830),(238,258))

    def test_insufficient_continuous_copper_evidence(self):
        image=np.full((960,540,3),170,np.uint8)
        image[:,249:257]=(65,90,160)
        self.assertEqual(select_porous_roi(image,248,180,830),(238,258))

    def test_disconnected_dark_region_cannot_pull_roi(self):
        image=np.full((960,540,3),170,np.uint8)
        image[:,238:258]=(80,100,170)
        image[:,264:290]=(20,40,100)
        self.assertEqual(select_porous_roi(image,248,180,830),(238,258))
