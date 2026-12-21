"""Batch/UI adapter regression; detector tests are separate."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
import zipfile
import numpy as np
from batch_analysis import experiment_groups, average_runs, run_batch_analysis


class BatchTest(unittest.TestCase):
    def test_discovery_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("A","B","_analysis_previous"):
                (root/name).mkdir()
            for name in ("A/ok.mp4","A/IGNORE_me.mp4","B/bad.MP4","_analysis_previous/diagnostic.mp4"):
                (root/name).touch()
            self.assertEqual([p.name for _,files in experiment_groups(root) for p in files],["ok.mp4","bad.MP4"])
            def fake(video,out,progress,export_progress):
                out.mkdir()
                if video.stem=="bad":
                    raise ValueError("fixture failure")
                (out/"results_validated.csv").write_text("frame,height_mm\n0,1\n")
                progress(1); export_progress(1)
                return [{"time_s":0.0,"height_mm":1.0},{"time_s":0.1,"height_mm":None}]
            events=[]
            with patch("batch_analysis.analyse_video",side_effect=fake):
                out=run_batch_analysis(root,progress_callback=events.append)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["failed"],1)
            self.assertTrue((out/"A/A_average.csv").is_file())
            self.assertTrue((out/"all_folder_averages.png").is_file())
            self.assertEqual(events[-1]["stage"],"all_done")
            with zipfile.ZipFile(out.with_suffix(".zip")) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("A/ok/results_validated.csv",z.namelist())
    def test_missing_and_incompatible_timebase(self):
        t=np.array([0.,1.])
        result=average_runs([("A",t,np.array([2.,np.nan])),("B",t,np.array([4.,np.nan]))])
        self.assertEqual(result[1][0],3.)
        self.assertTrue(np.isnan(result[1][1]))
        self.assertEqual(result[3].tolist(),[2,0])
        self.assertIsNone(average_runs([("A",t,t),("B",t*2,t)]))


    def test_complete_case_different_length_and_missing(self):
        a=np.arange(5,dtype=float)
        b=np.arange(3,dtype=float)
        t,m,s,c=average_runs([("A",a,a+10),("B",b,np.array([0.,np.nan,2.]))])
        self.assertEqual(t.tolist(),[0.,1.,2.])
        self.assertEqual(c.tolist(),[2,1,2])
        self.assertEqual(m[[0,2]].tolist(),[5.,7.])
        self.assertTrue(np.isnan(m[1]) and np.isnan(s[1]))

    def test_no_complete_case(self):
        t=np.arange(2,dtype=float)
        _,m,s,c=average_runs([("A",t,np.array([1.,np.nan])),("B",t,np.array([np.nan,2.]))])
        self.assertTrue(np.isnan(m).all() and np.isnan(s).all())
        self.assertEqual(c.tolist(),[1,1])

    def test_failed_member_blocks_group_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"ok.mp4").touch()
            (root/"bad.mp4").touch()
            def fake(video,out,progress,export_progress):
                out.mkdir()
                if video.stem=="bad":
                    raise ValueError("fixture failure")
                return [{"time_s":0.0,"height_mm":1.0}]
            with patch("batch_analysis.analyse_video",side_effect=fake):
                out=run_batch_analysis(root)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["aggregations"][0]["status"],"HOLD_FAILED_RECORDINGS")
            self.assertFalse(any(out.rglob("*_average.csv")))
