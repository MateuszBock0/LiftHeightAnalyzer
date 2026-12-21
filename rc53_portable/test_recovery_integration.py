"""Integration: exercise default fallback, selected data, and audit exports."""
import csv, hashlib, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from physical_export import analyse
from physical_mode import PhysicalDetector

class FakeDetector:
    def __init__(self, candidate_mode="brightness", **cfg):
        self.mode=candidate_mode
        self.a=np.array([[100,80],[900,0]],float)
        self.roi_axis=None
    def measure(self,img,frame):
        h=frame*.04
        if self.mode=="brightness" and 30<=frame<100:h=None
        return dict(frame=frame,height_mm=h,aligned_y=None if h is None else 900-h*10,
                    image_y=None if h is None else 900-h*10,dx=0,dy=0,status="HOLD" if h is None else "TRACKING",
                    candidates=[],boundary_mm=0,score=0,armed=True,geometry_score=1)

class FakeCapture:
    def __init__(self,*args):self.frame=0
    def get(self,prop):return 30 if prop==cv2.CAP_PROP_FPS else 150
    def read(self):
        if self.frame>=150:return False,None
        self.frame+=1
        return True,np.zeros((8,8,3),np.uint8)
    def release(self):pass

class IntegrationTests(unittest.TestCase):
    def test_selected_branch_and_matching_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);video=p/'source.mp4';video.write_bytes(b'fixture')
            cal=p/'cal.json';cal.write_text(json.dumps({'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest()}))
            out=p/'output';events=[]
            with patch('physical_export.PhysicalDetector',FakeDetector),patch('physical_export.cv2.VideoCapture',FakeCapture),patch('physical_export._diagnostic') as diagnostic:
                rows=analyse(video,cal,out,recovery_progress=events.append)
            qa=json.loads((out/'qa.json').read_text())
            self.assertEqual(qa['recovery']['selected'],'chromatic')
            self.assertEqual(qa['valid_measured'],150)
            self.assertEqual(qa['synthesized_measurements'],0)
            self.assertEqual(events[0],0);self.assertEqual(events[-1],150)
            self.assertEqual(diagnostic.call_args.args[2].mode,'chromatic')
            self.assertEqual(diagnostic.call_args.args[3],rows)
            self.assertEqual((out/'results.csv').read_bytes(),(out/'results_chromatic.csv').read_bytes())
            self.assertEqual((out/'results_validated.csv').read_bytes(),(out/'results_chromatic_validated.csv').read_bytes())
            self.assertTrue((out/'results_brightness_validated.csv').exists())
    def test_chromatic_full_image_path(self):
        d=PhysicalDetector([(100,80),(900,0)],search=(110,901),background=(40,100),candidate_mode='chromatic')
        p=np.full((960,540,3),100,np.uint8)
        self.assertIsNone(d.measure(p,0)['height_mm'])
        p[760:900,:,0]=118;p[760:900,:,2]=103
        r=d.measure(p,1)
        self.assertIsNotNone(r['height_mm'])
        self.assertAlmostEqual(r['height_mm'],14,delta=.4)

if __name__=='__main__':unittest.main()
