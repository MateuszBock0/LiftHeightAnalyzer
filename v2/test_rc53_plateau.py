import unittest
import numpy as np
import pandas as pd
from RetrospectiveTrajectory import protected_review

class Plateau(unittest.TestCase):
    def test_false_initial_plateau(self):
        rows=[]
        for i in range(120):
            true=i*.02
            old=27-i*.004 if 1<=i<=51 else true
            for j,h in enumerate([old,true]):
                rows.append(dict(frame=i,rank=j,height_mm=h,score=1.0,original_mm=old))
        v,t=protected_review(pd.DataFrame(rows))
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v,np.arange(120)*.02)
    def test_no_candidate_fails_closed(self):
        rows=[dict(frame=i,rank=0,height_mm=h,score=1.,original_mm=h) for i,h in enumerate([0,27,27,1,1.1,1.2,1.3])]
        v,t=protected_review(pd.DataFrame(rows))
        self.assertTrue(np.isnan(v[1:]).all())

    def test_clean_preserved(self):
        h=np.linspace(0,20,2697)
        d=pd.DataFrame(dict(frame=np.arange(len(h)),rank=0,height_mm=h,score=1.,original_mm=h))
        v,t=protected_review(d)
        np.testing.assert_array_equal(v,h)
        self.assertTrue((t=='UNCHANGED').all())

    def test_terminal_missing_preserved(self):
        h=np.array([0.,.1,.2,.3,np.nan])
        d=pd.DataFrame(dict(frame=np.arange(len(h)),rank=0,height_mm=h,score=1.,original_mm=h))
        v,t=protected_review(d)
        np.testing.assert_array_equal(v[:-1],h[:-1])
        self.assertTrue(np.isnan(v[-1]))

    def test_weak_alternative_not_accepted(self):
        rows=[]
        for i,h in enumerate([0,27,27,1,1.1,1.2,1.3]):
            for j,(x,s) in enumerate([(h,1.),(i*.1,.1)]):
                rows.append(dict(frame=i,rank=j,height_mm=x,score=s,original_mm=h))
        v,t=protected_review(pd.DataFrame(rows))
        self.assertTrue(np.isnan(v[1:]).all())

    def test_cumulative_retreat(self):
        h=np.r_[np.linspace(0,5,101),5-np.arange(1,41)*.05]
        d=pd.DataFrame(dict(frame=np.arange(len(h)),rank=0,height_mm=h,score=1.,original_mm=h))
        v,t=protected_review(d)
        finite=v[np.isfinite(v)]
        self.assertTrue(np.all(np.maximum.accumulate(finite)-finite<=.10000001),
                        'Cumulative retreat exceeds 0.10 mm')

    def test_false_high_anchor_with_later_valid_measurements(self):
        # A false high initial plateau followed by individually small drops.
        # The true image candidate remains available in every frame.
        truth=np.arange(141)*.02
        old=truth.copy()
        old[1:]=np.maximum(truth[1:], 7.-np.arange(140)*.05)
        rows=[]
        for i in range(len(truth)):
            for j,h in enumerate([old[i],truth[i]]):
                rows.append(dict(frame=i,rank=j,height_mm=h,score=1.,original_mm=old[i]))
        v,t=protected_review(pd.DataFrame(rows))
        np.testing.assert_allclose(v,truth,atol=1e-8)
        self.assertTrue(np.isfinite(v).all())

class GeometryZero(unittest.TestCase):
    def primitives(self):
        # Execute actual calibration functions without GUI/video dependencies.
        import ast
        from pathlib import Path
        tree=ast.parse(Path(__file__).with_name('LiftHeightAnalyzer.py').read_text(encoding='utf-8-sig'))
        names={'calculate_zero_anchor','select_top_down_major_scale'}
        selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        env={'np':np,'BOTTOM_REFERENCE_INTERVALS':4,'TOP_MAJOR_VALUE':75,'BOTTOM_MAJOR_VALUE':5,'MAJOR_STEP':5}
        exec(compile(ast.Module(body=selected,type_ignores=[]),'calibration','exec'),env)
        return env
    def test_zero_regular_tilted_rulers(self):
        a=self.primitives()
        pairs=[(100+150*i,120+155*i) for i in range(15)]
        z=a['calculate_zero_anchor'](a['select_top_down_major_scale'](pairs))
        self.assertEqual(z,dict(value=0,left_y=2350.,right_y=2445.))
        from CalibrationGuard import validate_zero
        self.assertEqual(validate_zero(z,dict(left_y=2350.,right_y=2445.)), 'ZERO_VERIFIED')
    def test_zero_missing_top_tick_with_extra_bottom_tick(self):
        a=self.primitives()
        # True ticks 70 through 0, but selector assumes 75 through 5.
        pairs=[(250+150*i,275+155*i) for i in range(15)]
        z=a['calculate_zero_anchor'](a['select_top_down_major_scale'](pairs))
        from CalibrationGuard import validate_zero
        self.assertEqual(validate_zero(z), 'HOLD_ZERO_UNVERIFIED')
        self.assertEqual(validate_zero(z,dict(left_y=2350.,right_y=2445.)), 'HOLD_ZERO_MISMATCH')

if __name__=='__main__': unittest.main()
