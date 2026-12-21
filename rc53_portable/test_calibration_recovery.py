"""Synthetic fixture regressions for faint engraved terminal marks and paired tilt."""
import unittest
import numpy as np
from auto_calibration import calibrate, paired_rulers_consistent, _minor_track, _coherent_arm
from test_optical import fixture


class CalibrationRecoveryTests(unittest.TestCase):
    def test_dim_terminal_mark_recovered_on_both_rulers(self):
        image,zero=fixture(118)
        for x in (110,322):
            image[zero,x:x+100]=45
        trace={}
        cfg=calibrate(image,diagnostics=trace)
        self.assertAlmostEqual(cfg['anchors'][-1][0],zero,delta=2)
        self.assertEqual(cfg['ruler_evidence']['terminal_modes'],
                         {'left':'local_contrast_recovery','right':'local_contrast_recovery'})

    def test_no_terminal_line_not_extrapolated(self):
        image,zero=fixture(118)
        for x in (110,322): image[zero,x:x+100]=15
        with self.assertRaisesRegex(ValueError,'Ruler sequence'):
            calibrate(image)

    def test_low_contrast_single_minor_tick_can_be_recovered(self):
        g=np.full((960,540),15.)
        major=np.arange(118,805,49)
        y5=major[-1]
        for k in range(6):
            g[round(y5+k*49/5),157:164]=65 if k==4 else (45 if k==5 else 230)
        self.assertIsNone(_minor_track(g,160,major))
        recovered=_minor_track(g,160,major,weak=True)
        self.assertIsNotNone(recovered)
        self.assertAlmostEqual(recovered[0][1][-1],853,delta=1)

    def test_weak_arm_must_have_repeated_spatial_evidence(self):
        ys=np.arange(6)*10.
        self.assertFalse(_coherent_arm([(1,160,ys),(1,161,ys)]))
        self.assertEqual(len(_coherent_arm([(1,x,ys) for x in (160,161,162)])),3)

    def test_coherent_pair_offset_allowed_not_single_bad_tick(self):
        yl=np.array([100+49*k for k in range(15)]+[796+10*k for k in range(5)],float)
        self.assertTrue(paired_rulers_consistent(yl,yl+9,150,370))
        self.assertFalse(paired_rulers_consistent(yl,yl+16,150,370))
        yr=yl.copy();yr[-1]+=9
        self.assertFalse(paired_rulers_consistent(yl,yr,150,370))

    def test_strict_fixture_stays_strict(self):
        image,zero=fixture(118)
        cfg=calibrate(image)
        self.assertEqual(cfg['ruler_evidence']['terminal_modes'],{'left':'strict','right':'strict'})
        self.assertEqual(cfg['ruler_evidence']['pair_mode'],'strict')
