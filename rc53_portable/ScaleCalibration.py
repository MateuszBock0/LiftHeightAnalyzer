"""Calibration primitive; tick detection must be independently validated."""
import numpy as np

class ScaleCalibration:
    def __init__(self,left_ticks,right_ticks,step_mm=5.0):
        self.left=self._validate(left_ticks)
        self.right=self._validate(right_ticks)
        if len(self.left)!=len(self.right):
            raise ValueError("Unpaired ruler ticks")
        if not np.isfinite(step_mm) or step_mm<=0:
            raise ValueError("Invalid tick interval")
        self.mm=np.arange(len(self.left))*float(step_mm)
    @staticmethod
    def _validate(ticks):
        a=np.asarray(ticks,dtype=float)
        if a.ndim!=1 or len(a)<4 or not np.isfinite(a).all():
            raise ValueError("Insufficient verified ticks")
        d=np.diff(a)
        if np.any(d<=0) or np.max(d)/np.min(d)>1.5:
            raise ValueError("Inconsistent tick spacing")
        return a
    def coordinate(self,y,fraction=0.5):
        if not np.isfinite(y) or not 0<=fraction<=1:
            return None
        grid=(1-fraction)*self.left+fraction*self.right
        if not grid[0]<=y<=grid[-1]:
            return None
        return float(np.interp(y,grid,self.mm))
    def relative_rise(self,y,reference_y,fraction=0.5):
        a=self.coordinate(y,fraction)
        b=self.coordinate(reference_y,fraction)
        return None if a is None or b is None else b-a
