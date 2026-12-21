import unittest,numpy as np
from recovery_selection import choose_chromatic
class TestRecoverySelection(unittest.TestCase):
    def test_bad_baseline_and_coherent_recovery(self):
        t=np.arange(300)/30
        b=np.arange(300)*.04
        a=b.copy();a[50:160]=np.nan
        self.assertTrue(choose_chromatic(t,a,b)['use_chromatic'])
    def test_good_baseline_retained(self):
        t=np.arange(300)/30;b=np.arange(300)*.04
        self.assertFalse(choose_chromatic(t,b,b)['use_chromatic'])
    def test_disagreeing_endpoint_needs_review(self):
        t=np.arange(300)/30;b=np.arange(300)*.04;a=b.copy();a[50:160]=np.nan
        self.assertIn('ENDPOINT_DISAGREEMENT',choose_chromatic(t,a,b+2)['reasons'])
    def test_jump_not_selected(self):
        t=np.arange(300)/30;b=np.arange(300)*.04;a=b.copy();a[50:160]=np.nan;b[180:]+=5
        self.assertIn('RECOVERY_HAS_ABRUPT_ADVANCE',choose_chromatic(t,a,b)['reasons'])

    def test_removing_abrupt_prioritised_with_small_coverage_gain(self):
        t=np.arange(300)/30;b=np.arange(300)*.04
        a=b.copy();a[150:200]-=3.;a[80:100]=np.nan
        b[80:93]=np.nan
        result=choose_chromatic(t,a,b)
        self.assertTrue(result['use_chromatic'],result)
        self.assertTrue(result['removes_abrupt_advance'])
        self.assertEqual(result['coverage_gain_required'],0)

    def test_removing_abrupt_does_not_allow_coverage_loss(self):
        t=np.arange(300)/30;b=np.arange(300)*.04
        a=b.copy();a[150:200]-=3.;a[80:100]=np.nan
        b[80:93]=np.nan;b[220:235]=np.nan
        result=choose_chromatic(t,a,b)
        self.assertIn('INSUFFICIENT_COVERAGE_IMPROVEMENT',result['reasons'])
