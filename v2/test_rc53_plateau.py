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

if __name__=='__main__': unittest.main()
