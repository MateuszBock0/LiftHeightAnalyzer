import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from RC53Review import review_rows

class ReviewTests(unittest.TestCase):
    def run_review(self,old,truth):
        rows=[dict(frame=i,height_final_measured_mm=h,front_y_final_measured_px=100-i,status='accepted') for i,h in enumerate(old)]
        cs=[[(h,100-i,1.),(v,200-i,1.)] for i,(h,v) in enumerate(zip(old,truth))]
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            out=review_rows(rows,cs,p,'test')
            self.assertTrue((p/'test_original_rc53.csv').exists())
            self.assertTrue((p/'retrospective_candidates.csv').exists())
            return out
    def test_clean(self):
        h=[i*.2 for i in range(20)]
        out=self.run_review(h,h)
        self.assertEqual([r['height_final_measured_mm'] for r in out],h)
    def test_plateau(self):
        truth=[i*.02 for i in range(120)]
        old=[0.]+[27-i*.004 for i in range(1,52)]+truth[52:]
        out=self.run_review(old,truth)
        for i,r in enumerate(out):
            self.assertAlmostEqual(r['height_final_measured_mm'],truth[i])
            self.assertEqual(r['height_original_mm'],old[i])
            if abs(old[i]-truth[i])>0.1:
                self.assertEqual(r['front_y_final_measured_px'],200-i)
    def test_mismatch(self):
        with self.assertRaises(ValueError):
            review_rows([{}],[],Path('.'),'test')
