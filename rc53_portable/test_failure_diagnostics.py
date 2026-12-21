"""Regression fixtures for diagnostics without changing scientific acceptance."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from auto_calibration import calibrate, _minor_track
from automatic_analysis import resolve_calibration
from test_optical import fixture


class FailureDiagnosticsTest(unittest.TestCase):
    def test_valid_calibration_unchanged(self):
        image,_=fixture(118)
        trace={}
        self.assertEqual(calibrate(image),calibrate(image,diagnostics=trace))
        self.assertEqual(trace['stage'],'complete')
        self.assertEqual(trace['tracks']['left']['status'],'PASS')

    def test_missing_major_marks_both_sides_reported(self):
        image,_=fixture(118)
        image[:,110:210]=15
        image[:,322:422]=15
        trace={}
        with self.assertRaisesRegex(ValueError,'Ruler sequence'):
            calibrate(image,diagnostics=trace)
        self.assertEqual(trace['stage'],'ruler_tracks')
        self.assertEqual(trace['failed_sides'],['left','right'])
        self.assertEqual(trace['tracks']['left']['reason'],'INSUFFICIENT_MAJOR_PEAKS')
        self.assertEqual(trace['tracks']['right']['reason'],'INSUFFICIENT_MAJOR_PEAKS')

    def test_terminal_mark_failure_count(self):
        g=np.full((960,540),15.)
        major=np.arange(118,805,49)
        y5=major[-1]
        for k in range(5): g[round(y5+k*49/5),157:164]=230
        stats={}
        self.assertIsNone(_minor_track(g,160,major,stats))
        self.assertEqual(stats['missing_terminal_zero'],1)

    def test_unreadable_video_preserves_error_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); video=root/'broken.mp4'; video.touch()
            with self.assertRaisesRegex(ValueError,'Cannot read calibration frame'):
                resolve_calibration(video,root/'out')
            evidence=json.loads((root/'out/failure_diagnostics/error.json').read_text())
            self.assertEqual(evidence['stage'],'calibration_frame_read')
            self.assertFalse(evidence['measurement_valid'])
            self.assertTrue(evidence['warnings'])

    def test_frame_and_overlay_saved_for_failed_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); video=root/'sample.mp4'; video.touch()
            image=np.full((960,540,3),130,np.uint8)
            with patch('cv2.VideoCapture') as capture:
                cap=capture.return_value
                cap.isOpened.return_value=True
                cap.get.return_value=0
                cap.read.return_value=(True,image)
                with self.assertRaisesRegex(ValueError,'Copper sample'):
                    resolve_calibration(video,root/'out')
            folder=root/'out/failure_diagnostics'
            evidence=json.loads((folder/'error.json').read_text())
            self.assertEqual(evidence['stage'],'copper_strip')
            for name in ('reference_native.jpg','reference_0000.png','calibration_debug.png'):
                self.assertIsNotNone(cv2.imread(str(folder/name)))
