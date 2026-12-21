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
            def fake(video,out,progress,export_progress,recovery_progress=None):
                out.mkdir()
                if video.stem=="bad":
                    raise ValueError("fixture failure")
                (out/"results_validated.csv").write_text("frame,height_mm\n0,1\n")
                progress(1); export_progress(1)
                return [{"time_s":0.0,"height_mm":1.0},{"time_s":0.1,"height_mm":None}]
            events=[]; logs=[]
            with patch("batch_analysis.analyse_video",side_effect=fake):
                out=run_batch_analysis(root,progress_callback=events.append,log_callback=logs.append)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["failed"],1)
            self.assertTrue((out/"A/A_average.csv").is_file())
            self.assertTrue((out/"all_folder_averages.png").is_file())
            self.assertEqual(events[-1]["stage"],"all_done")
            self.assertTrue((out/"Figures"/"all_folder_averages.pdf").is_file())
            self.assertTrue((out/"Figures"/"groups"/"A"/"average.png").is_file())
            self.assertTrue((out/"Figures"/"recordings"/"A"/"ok"/"trajectory.svg").is_file())
            self.assertEqual(summary["publication_figures"]["errors"],[])
            self.assertEqual([line.split("]")[0] for line in logs],[f"[{i:04d}" for i in range(1,len(logs)+1)])
            self.assertIn("FINISHED", (out/"analysis.log").read_text(encoding="utf-8"))
            with zipfile.ZipFile(out.with_suffix(".zip")) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("A/ok/results_validated.csv",z.namelist())
                self.assertEqual(z.read("analysis.log"),(out/"analysis.log").read_bytes())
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
            def fake(video,out,progress,export_progress,recovery_progress=None):
                out.mkdir()
                if video.stem=="bad":
                    raise ValueError("fixture failure")
                return [{"time_s":0.0,"height_mm":1.0}]
            with patch("batch_analysis.analyse_video",side_effect=fake):
                out=run_batch_analysis(root)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["aggregations"][0]["status"],"HOLD_FAILED_RECORDINGS")
            self.assertFalse(any(out.rglob("*_average.csv")))
            with zipfile.ZipFile(out.parent/summary["failure_archive"]) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("summary.json",z.namelist())
                self.assertIn("_root_recordings/bad/failure_diagnostics/error.json",z.namelist())
                self.assertFalse(any("/ok/" in name for name in z.namelist()))
                report=json.loads(z.read("_root_recordings/bad/failure_diagnostics/error.json"))
                self.assertEqual(report["error"],"fixture failure")
                self.assertFalse(report["measurement_valid"])

    def test_nested_user_tree_discovers_all_17(self):
        names={"batchII":1,"batchIII/1m":4,"batchIII/20s":4,
               "batchV/T1":2,"batchV/T20":2,"batchV/V1":2,"batchV/V20":2}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rel,n in names.items():
                folder=root/rel;folder.mkdir(parents=True)
                for i in range(n):
                    (folder/f"run_{i}.mp4").touch()
                (folder/"ignore_me.mp4").touch()
                bad=folder/"_analysis_old";bad.mkdir()
                (bad/"diagnostic.mp4").touch()
            found={p.relative_to(root).as_posix():len(v) for p,v in experiment_groups(root)}
            self.assertEqual(found,names)
            self.assertEqual(sum(found.values()),17)
            def fake(video,out,progress,export_progress,recovery_progress=None):
                out.mkdir()
                (out/"results_validated.csv").write_text("frame,height_mm\n0,1\n")
                return [{"time_s":0.0,"height_mm":1.0},{"time_s":0.1,"height_mm":2.0}]
            with patch("batch_analysis.analyse_video",side_effect=fake):
                out=run_batch_analysis(root)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["discovered_recordings"],17)
            self.assertEqual(len(summary["videos"]),17)
            self.assertEqual(len(summary["aggregations"]),7)
            for rel in names:
                self.assertTrue((out/rel/(Path(rel).name+"_average.csv")).is_file())

    def test_nested_group_labels_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rel in ("A","A/run","B/run"):
                p=root/rel;p.mkdir(parents=True,exist_ok=True);(p/"run.mp4").touch()
            def fake(video,out,progress,export_progress,recovery_progress=None):
                out.mkdir()
                return [{"time_s":0.0,"height_mm":1.0}]
            with patch("batch_analysis.analyse_video",side_effect=fake):
                out=run_batch_analysis(root)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual({r["folder"] for r in summary["aggregations"]},{"A","A/run","B/run"})
            self.assertEqual(len({r["output"] for r in summary["videos"]}),3)
            self.assertTrue((out/"A/run_recording").is_dir())

    def test_quality_warning(self):
        from batch_analysis import measurement_quality
        t=np.arange(1000)/60
        h=np.full(1000,np.nan);h[10:20]=2;h[400:700]=3
        q=measurement_quality(t,h)
        self.assertAlmostEqual(q["coverage_fraction"],.31)
        self.assertEqual(q["longest_missing_frames"],380)
        self.assertEqual(q["qa_flags"],["LOW_COVERAGE","LONG_MISSING_INTERVAL"])

