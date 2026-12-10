import unittest
import numpy as np
from RulerMask import detect_ticks

class RulerMaskTest(unittest.TestCase):
    def test_reflection(self):
        im=np.zeros((180,40),np.uint8)
        for y in range(10,101,10):
            im[y,10 if y%50==0 else 25:36]=255
        for y in range(110,171,10):
            im[y,10:36]=255
        r=detect_ticks(im,5,100,33)
        self.assertEqual([t['y'] for t in r['ticks']],list(range(10,101,10)))
        self.assertFalse(r['mask'][101:].any())
        self.assertGreater(r['ticks'][4]['length_px'],r['ticks'][3]['length_px'])
    def test_missing_zero(self):
        self.assertEqual(detect_ticks(np.zeros((180,40),np.uint8),5,None,33)['status'],'HOLD_ZERO_UNVERIFIED')
    def test_bad_geometry(self):
        self.assertEqual(detect_ticks(np.zeros((180,40),np.uint8),100,5,33)['status'],'HOLD_GEOMETRY')
