"""Synthetic geometry and direct sampling tests; no experimental truth asserted."""
import unittest
import numpy as np
from auto_calibration import fit_porous_axis, axis_ruler_intersections
from physical_mode import PhysicalDetector

class InclinedROITest(unittest.TestCase):
    @staticmethod
    def fixture(slope, width=44):
        im=np.full((960,540,3),170,np.uint8)
        for y in range(960):
            c=round(260+slope*(y-480))
            im[y,c-32:c+32]=(170,195,245)
            im[y,c-width//2:c+width//2]=(65,90,160)
        return im

    def test_both_directions(self):
        for slope in (.035,-.04):
            d=fit_porous_axis(self.fixture(slope),260,50,880)
            self.assertIsNotNone(d)
            self.assertAlmostEqual(d['slope'],slope,delta=.003)
            self.assertGreaterEqual(d['bands_used'],20)

    def test_local_reflection_does_not_change_axis(self):
        im=self.fixture(.035);im[420:460,230:300]=(170,195,245)
        axis=fit_porous_axis(im,260,50,880)
        self.assertIsNotNone(axis)
        self.assertAlmostEqual(axis['slope'],.035,delta=.003)

    def test_insufficient_evidence_rejected(self):
        im=np.full((960,540,3),170,np.uint8);im[100:200,240:280]=(65,90,160)
        self.assertIsNone(fit_porous_axis(im,260,50,880))

    def test_intersection_matches_both_lines(self):
        yl=np.array([100,300,900]);yr=yl+6;axis={'slope':.04,'intercept':240}
        y=axis_ruler_intersections(yl,yr,130,390,axis)
        np.testing.assert_allclose(y,yl+(yr-yl)*(.04*y+240-130)/(390-130))
        self.assertTrue(np.all(np.diff(y)>0))

    def test_profile_samples_along_axis_and_translates(self):
        d=PhysicalDetector([(200,70),(900,0)],search=(210,901),roi_axis={'slope':.04,'intercept':240})
        im=np.full((960,540,3),220,np.uint8)
        yy=np.arange(960);dy=2;dx=3
        im[np.clip(yy+dy,0,959)[:,None],d.roi_x+dx]=80
        self.assertTrue(np.all(d.profile(im,dx,dy)==80))
        self.assertNotEqual(d.roi_edges(50,890)[0][0][0],d.roi_edges(50,890)[0][1][0])

    def test_height_guide_follows_measured_ticks(self):
        evidence={'left':[(200,70),(900,0)],'right':[(206,70),(906,0)]}
        d=PhysicalDetector([(203,70),(903,0)],search=(210,904),roi_axis={'slope':.04,'intercept':240},ruler_positions=(130,390),ruler_evidence=evidence)
        (x0,y0),(x1,y1)=d.height_guide(0,903,3,2)
        self.assertEqual((x0,x1),(133,393))
        self.assertAlmostEqual(y1-y0,6,delta=1)

    def test_fixed_profile_backward_compatible(self):
        d=PhysicalDetector([(200,70),(900,0)],roi=(250,270),search=(210,901))
        im=np.random.default_rng(42).integers(0,255,(960,540,3),dtype=np.uint8)
        np.testing.assert_array_equal(d.profile(im),im[:,250:270].reshape(960,4,5,3).mean((2,3)))

    def test_physical_zero_and_no_underside_candidates(self):
        d=PhysicalDetector([(200,70),(900,0)],search=(210,901),roi_axis={'slope':.04,'intercept':240},background=(40,100))
        base=np.full((960,4),120.);d.candidates(base)
        wet=base.copy();wet[770:900]-=15;wet[901:]-=70
        cs=d.candidates(wet)
        self.assertTrue(any(abs(c.y-770)<=3 for c in cs))
        self.assertTrue(all(c.h>=0 and c.y<=900 for c in cs))
