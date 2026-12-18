import unittest
from detector import Tracker, Candidate
from physical_mode import PhysicalDetector

class PhysicalTests(unittest.TestCase):
    def test_calibration(self):
        d = PhysicalDetector([(600,30),(890,0)])
        self.assertEqual(d.a[-1,1],0)
    def test_missing_zero(self):
        with self.assertRaises(ValueError):
            PhysicalDetector([(600,30),(890,1)])
    def test_hold(self):
        t=Tracker()
        self.assertIsNone(t.step([])[0])
    def test_retreat(self):
        t=Tracker()
        t.step([Candidate(600,10,20,True)])
        self.assertEqual(t.step([Candidate(601,9.5,20,True)])[0].h,9.5)
    def test_false_candidate(self):
        t=Tracker()
        t.step([Candidate(600,10,20,True)])
        self.assertIsNone(t.step([Candidate(700,2,100,True)])[0])
    def test_unarmed(self):
        t=Tracker()
        t.step([Candidate(600,10,20,True)])
        for _ in range(30): t.step([])
        self.assertEqual(t.step([Candidate(700,2,100,True)])[2],10)
