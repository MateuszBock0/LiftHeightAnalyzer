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
