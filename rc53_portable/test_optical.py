"""Algorithm unit fixtures only; none of these are experimental measurements."""
import unittest
import numpy as np
import cv2
from auto_calibration import calibrate
from detector import Tracker,Candidate
from physical_mode import PhysicalDetector
from ruler_stabilization import RulerStabilizer
from postprocess import validate_rows


def fixture(top):
    image=np.full((960,540,3),170,np.uint8)
    image[:,234:286]=(65,90,160)
    bottom=top+15*49
    for x in (110,322):
        image[top-35:bottom+4,x:x+100]=15
        for k in range(15):
            cv2.line(image,(x,top+49*k),(x+99,top+49*k),(235,235,235),2)
        y5=top+14*49
        for k in range(1,5):
            y=int(round(y5+k*49/5))
            cv2.line(image,(x,y),(x+19,y),(225,225,225),2)
            cv2.line(image,(x+80,y),(x+99,y),(225,225,225),2)
        cv2.line(image,(x,bottom),(x+99,bottom),(180,180,180),1)
        cv2.line(image,(x,bottom+7),(x+99,bottom+7),(255,255,255),3)
    return image,bottom


class OpticalTest(unittest.TestCase):
    def test_shifted_fixture_and_backing(self):
        for top in (118,158):
            image,zero=fixture(top)
            cfg=calibrate(image)
            self.assertEqual(len(cfg["anchors"]),20)
            self.assertAlmostEqual(cfg["anchors"][-1][0],zero,delta=2)
            self.assertLessEqual(cfg["search"][1]-1,cfg["anchors"][-1][0])

    def test_glare_roi_is_recentered_with_calibrated_zero(self):
        image,zero=fixture(118)
        image[:,234:262]=(170,195,245)
        cfg=calibrate(image)
        self.assertGreaterEqual(cfg['roi'][0],262)
        self.assertLessEqual(cfg['roi'][1],286)
        self.assertAlmostEqual(cfg['anchors'][-1][0],zero,delta=2)
        self.assertEqual(cfg['anchors'][-1][1],0)

    def test_inclined_sample_automatic_calibration(self):
        image,zero=fixture(118)
        image[:,234:286]=170
        for y in range(960):
            c=round(260+.035*(y-480))
            image[y,c-22:c+22]=(65,90,160)
        cfg=calibrate(image)
        self.assertIsNotNone(cfg['roi_axis'])
        self.assertAlmostEqual(cfg['roi_axis']['slope'],.035,delta=.003)
        self.assertAlmostEqual(cfg['anchors'][-1][0],zero,delta=2)
        self.assertEqual(cfg['anchors'][-1][1],0)

    def test_missing_rulers(self):
        with self.assertRaises(ValueError):
            calibrate(np.full((960,540,3),130,np.uint8))

    def test_translation(self):
        im,_=fixture(118)
        rng=np.random.default_rng(42)
        # Unique ruler texture so horizontal registration is observable.
        for x in (110,322):
            im[220:520,x+25:x+75]=rng.integers(10,45,(300,50,3),dtype=np.uint8)
        stab=RulerStabilizer([160,372],[(118+49*i,75-5*i) for i in range(16)])
        self.assertEqual(stab.estimate(im)[:2],(0,0))
        shifted=cv2.warpAffine(im,np.float32([[1,0,3],[0,1,-2]]),(540,960))
        self.assertEqual(stab.estimate(shifted)[:2],(3,-2))

    def test_weak_optical_edge_and_below_zero(self):
        d=PhysicalDetector([(200,70),(900,0)],search=(210,901),background=(40,100))
        base=np.full((960,4),120.)
        self.assertEqual(d.candidates(base),[])
        wet=base.copy()
        wet[770:900]-=10
        wet[901:]-=60
        candidates=d.candidates(wet)
        self.assertTrue(any(abs(c.y-770)<=3 and c.optical for c in candidates))
        self.assertTrue(all(c.y<=900 and c.h>=0 for c in candidates))

    def test_upward_spike_is_not_committed(self):
        t=Tracker(last=10,confirm_jumps=True)
        self.assertIsNone(t.step([Candidate(1,40,90,True)])[0])
        self.assertEqual(t.last,10)
        self.assertEqual(t.step([Candidate(2,10.1,10,True)])[0].h,10.1)

    def test_large_advance_with_evidence(self):
        t=Tracker(last=10,confirm_jumps=True)
        for h in (15,15.1):
            self.assertIsNone(t.step([Candidate(1,h,90,True)])[0])
        self.assertEqual(t.step([Candidate(1,15.2,90,True)])[0].h,15.2)

    def test_invalid_export_preserves_original(self):
        raw=[dict(height_mm=h,status="TRACKING",image_y=y,aligned_y=y) for h,y in ((1,900),(.8,902),(1.2,898))]
        rows=validate_rows(raw)
        self.assertIsNone(rows[1]["height_mm"])
        self.assertIsNone(rows[1]["image_y"])
        self.assertEqual(rows[1]["raw_height_mm"],.8)
        self.assertEqual(rows[1]["raw_image_y"],902)
        self.assertEqual(raw[1]["height_mm"],.8)

    def test_retrospective_uses_original_observations(self):
        raw=[dict(height_mm=h,status="TRACKING") for h in (1,5,5,1.1,1.2,1.3,1.4,1.5)]
        result=validate_rows(raw)
        self.assertEqual([r["height_mm"] for r in result if r["height_mm"] is not None],[1,1.1,1.2,1.3,1.4,1.5])
        self.assertIsNone(result[1]["height_mm"])
        self.assertEqual(result[1]["raw_height_mm"],5)

