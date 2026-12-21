import unittest
import numpy as np
from chromatic_front import ChromaticFront
from detector import Tracker

class TestChromaticFront(unittest.TestCase):
    def make(self):
        return ChromaticFront([(100,80),(900,0)],(110,901),(40,100))
    def test_wetting_edge_with_opposite_brightness_change(self):
        d=self.make()
        p=np.full((960,4,3),100.)
        self.assertEqual(d.candidates(p),[])
        p[760:900,:,0]+=18
        p[760:900,:,2]+=3
        cs=d.candidates(p)
        self.assertTrue(cs)
        best=max(cs,key=lambda c:c.score)
        self.assertLessEqual(abs(best.y-760),3)
    def test_achromatic_change_is_not_wetting(self):
        d=self.make();p=np.full((960,4,3),100.);d.candidates(p)
        p[760:900]+=25
        self.assertEqual(d.candidates(p),[])
    def test_localised_feature_is_rejected(self):
        d=self.make();p=np.full((960,4,3),100.);d.candidates(p)
        p[760:900,0,0]+=50
        self.assertEqual(d.candidates(p),[])
    def test_below_zero_is_not_front(self):
        d=self.make();p=np.full((960,4,3),100.);d.candidates(p)
        p[901:,:,0]+=50
        self.assertEqual(d.candidates(p),[])
    def test_temporal_single_frame_spike(self):
        from detector import Candidate
        t=Tracker(last=10,confirm_jumps=True)
        self.assertIsNone(t.step([Candidate(600,30,20,True)])[0])
        self.assertEqual(t.last,10)
