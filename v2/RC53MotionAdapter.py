from RulerMotion import estimate_translation, align_frame, original_point

class MotionAdapter:
    def __init__(self, reference, rois, **options):
        self.reference=reference.copy()
        self.rois=tuple(rois)
        self.options=options
        self.audit=[]
    def prepare(self, frame_index, frame):
        if frame_index!=len(self.audit):
            raise ValueError('Nonsequential frame')
        motion=estimate_translation(self.reference,frame,self.rois,**self.options)
        self.audit.append(dict(frame=frame_index,**motion))
        if motion['status']!='TRANSLATION_CONSISTENT':
            return None
        return align_frame(frame,motion)
    def map_point(self, frame_index,x,y):
        return original_point(x,y,self.audit[frame_index])
