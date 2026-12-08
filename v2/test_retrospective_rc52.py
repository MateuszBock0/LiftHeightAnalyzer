import unittest
from Retrospective_RC5_2 import audit, review

def rows(values):
    return [dict(height_final_measured_mm='' if h is None else str(h)) for h in values]

class ReviewTests(unittest.TestCase):
    def test_clean(self):
        r=rows([0,1,2,3])
        self.assertEqual(audit(r,.1),[])
        self.assertTrue(all(q['review_status']=='UNCHANGED' for q in review(r,{},.1)))
    def test_drop(self):
        r=rows([0,3.1,1.65,4])
        self.assertEqual(audit(r,.1),[1,2])
        q=review(r,{1:[(2,100,.9)],2:[(3,90,.9)]},.1)
        self.assertEqual([x['height_reprocessed_mm'] for x in q[1:3]],[2,3])
    def test_no_evidence(self):
        q=review(rows([0,3,1,4]),{},.1)
        self.assertEqual([x['review_status'] for x in q[1:3]],['HOLD','HOLD'])
    def test_gap(self):
        q=review(rows([0,1,None,3]),{2:[(2,90,.9)]},.1)
        self.assertEqual(q[2]['height_reprocessed_mm'],2)
    def test_ambiguous(self):
        q=review(rows([0,None,3]),{1:[(1,100,.9),(2,90,.85)]},.1)
        self.assertEqual(q[1]['review_status'],'HOLD')
    def test_conflicting_proposals(self):
        q=review(rows([0,3,1,4]),{1:[(3,90,.9)],2:[(2,100,.9)]},.1)
        self.assertEqual([x['review_status'] for x in q[1:3]],['HOLD','HOLD'])
    def test_end(self):
        self.assertEqual(audit(rows([0,1,3,2]),.1),[2,3])
    def test_small_noise(self):
        self.assertEqual(audit(rows([0,1,.95,2]),.1),[])
    def test_original_preserved(self):
        r=rows([0,3,1,4])
        q=review(r,{},.1)
        self.assertEqual([x['height_original_mm'] for x in q],[x['height_final_measured_mm'] for x in r])
    def test_invalid_tolerance(self):
        with self.assertRaises(ValueError): audit(rows([0]),-1)
if __name__=='__main__': unittest.main()
