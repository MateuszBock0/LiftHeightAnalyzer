import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from RC52Integration import measure_review

class IntegrationTests(unittest.TestCase):
    def run_case(self, heights):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp); video=work/'sample.mp4'
            def select(idx,s,y,sy,sh,history):
                h=float(s[0])
                return 0,h,'accepted',1.,[(0,h,2.,2.)]
            engine=SimpleNamespace(select=select,plt=plt)
            def measure(video,work,A,annotate):
                rows=[]
                for i,h in enumerate(heights):
                    engine.select(np.array([0]),np.array([h]),np.array([100-i]),None,None,[])
                    rows.append(dict(frame=i,time_s=i/60,height_final_measured_mm=h,front_y_final_measured_px=100-i,status='accepted'))
                with (work/'sample_data.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                return dict(status='COMPLETE_UNVALIDATED')
            engine.measure=measure
            report=measure_review(video,work,None,engine)
            self.assertIs(engine.select,select)
            with (work/'sample_data.csv').open() as f: final=list(csv.DictReader(f))
            with (work/'sample_original_rc51.csv').open() as f: original=list(csv.DictReader(f))
            self.assertEqual([float(r['height_final_measured_mm']) for r in original],heights)
            self.assertTrue((work/'sample_plot.png').exists())
            return report,final
    def test_monotonic_preserved(self):
        report,rows=self.run_case([0.,1.,2.,3.,4.])
        self.assertEqual(report['accepted'],5)
        self.assertEqual([float(r['height_final_measured_mm']) for r in rows],[0.,1.,2.,3.,4.])
    def test_terminal_drop_hold(self):
        report,rows=self.run_case([0.,1.,2.,3.,1.])
        self.assertEqual(rows[-1]['height_final_measured_mm'],'')
        self.assertEqual(rows[-1]['status'],'retrospective_hold')
    def test_geometry_hold(self):
        e=SimpleNamespace(select=lambda *a:None,measure=lambda *a:dict(status='HOLD_GEOMETRY'))
        self.assertEqual(measure_review(None,None,None,e)['status'],'HOLD_GEOMETRY')
