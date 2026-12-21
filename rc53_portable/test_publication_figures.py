import tempfile
import unittest
from pathlib import Path
import numpy as np
from publication_figures import publication_points, publication_plot

class PublicationTests(unittest.TestCase):
    def test_connections_do_not_change_measurement_data(self):
        t=np.arange(10)/10
        h=np.array([1.,2.,np.nan,3.,np.nan,np.nan,np.nan,4.,5.,np.nan])
        before=h.copy()
        x,y,gaps=publication_points(t,h)
        np.testing.assert_array_equal(x,t[np.isfinite(h)])
        np.testing.assert_array_equal(y,h[np.isfinite(h)])
        self.assertEqual(gaps.tolist(),[2])
        np.testing.assert_array_equal(h,before)
    def test_all_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"plots"/"average"
            t=np.arange(10)/10
            h=np.array([1.,2.,np.nan,3.,np.nan,np.nan,np.nan,4.,5.,np.nan])
            publication_plot(path,[("Test",t,h)],spread=np.ones(10))
            for suffix in (".pdf",".png",".svg"):
                self.assertGreater(path.with_suffix(suffix).stat().st_size,100)
