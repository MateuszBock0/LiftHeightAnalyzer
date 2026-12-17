import unittest,tempfile
from pathlib import Path
from automatic_analysis import resolve_calibration,PROFILES

class AutomaticTests(unittest.TestCase):
    def test_unknown_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"unknown.mp4"
            p.write_bytes(b"unknown")
            with self.assertRaises(ValueError): resolve_calibration(p)
    def test_profiles(self):
        from physical_mode import PhysicalDetector
        for anchors in PROFILES.values():
            PhysicalDetector(anchors)
