import unittest
import numpy as np
import cv2
from RulerMotion import estimate_translation

class MotionTest(unittest.TestCase):
    def setUp(self):
        self.ref=np.random.default_rng(42).integers(0,256,(160,180),dtype=np.uint8)
        self.rois=[(25,40,30,70),(115,40,30,70)]
    def test_translation(self):
        frame=cv2.warpAffine(self.ref,np.float32([[1,0,3],[0,1,13]]),(180,160))
        r=estimate_translation(self.ref,frame,self.rois)
        self.assertEqual(r['status'],'TRANSLATION_CONSISTENT')
        self.assertEqual((r['dx'],r['dy']),(3,13))
    def test_stationary(self):
        r=estimate_translation(self.ref,self.ref,self.rois)
        self.assertEqual((r['dx'],r['dy']),(0,0))
    def test_disagreement(self):
        frame=self.ref.copy()
        frame[:,90:]=np.roll(frame[:,90:],8,axis=0)
        self.assertEqual(estimate_translation(self.ref,frame,self.rois)['status'],'HOLD_DISAGREEMENT')
    def test_texture(self):
        im=np.zeros_like(self.ref)
        self.assertEqual(estimate_translation(im,im,self.rois)['status'],'HOLD_TEXTURE')
    def test_search_boundary(self):
        frame=np.roll(self.ref,20,axis=0)
        self.assertEqual(estimate_translation(self.ref,frame,self.rois)['status'],'HOLD_MATCH')

    def test_alignment(self):
        from RulerMotion import align_frame, original_point
        frame=cv2.warpAffine(self.ref,np.float32([[1,0,3],[0,1,13]]),(180,160))
        m=estimate_translation(self.ref,frame,self.rois)
        aligned=align_frame(frame,m)
        np.testing.assert_array_equal(aligned[20:130,20:150],self.ref[20:130,20:150])
        self.assertEqual(original_point(40,50,m),(43,63))
    def test_alignment_hold(self):
        from RulerMotion import align_frame
        with self.assertRaises(ValueError):
            align_frame(self.ref,dict(status='HOLD_MATCH'))
