import unittest
from detector import Tracker,Candidate
from postprocess import validate_rows
class WindowTests(unittest.TestCase):
    def test_bounds(self):
        for delta in (-.751,.751):
            t=Tracker(last=10)
            for _ in range(9):
                self.assertIsNone(t.step([Candidate(1,10+delta,99,True)])[0])
        for delta in (-.75,.75):
            self.assertIsNotNone(Tracker(last=10).step([Candidate(1,10+delta,99,True)])[0])
    def test_monotonic(self):
        r=[dict(height_mm=h,status='TRACKING') for h in (10,10.7,10.1,10.2,10.15,10.3)]
        v=validate_rows(r)
        self.assertIsNone(v[1]['height_mm'])
        self.assertIsNone(v[4]['height_mm'])
        self.assertEqual(r[1]['height_mm'],10.7)
        h=[x['height_mm'] for x in v if x['height_mm'] is not None]
        self.assertEqual(h,sorted(h))
    def test_recovery_upward_only(self):
        t=Tracker(last=3,misses=10)
        for _ in range(3):
            self.assertIsNone(t.step([Candidate(1,2,99,True)])[0])
        for _ in range(2):
            self.assertIsNone(t.step([Candidate(1,5,99,True)])[0])
        self.assertEqual(t.step([Candidate(1,5,99,True)])[0].h,5)
