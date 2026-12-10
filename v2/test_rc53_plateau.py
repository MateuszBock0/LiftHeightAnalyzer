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

if __name__=='__main__': unittest.main()
