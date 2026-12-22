import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from publication_figures import publication_points, publication_plot

class PublicationTests(unittest.TestCase):
    def test_connections_do_not_change_measurement_data(self):
        t=np.arange(10)/10
        h=np.array([1.,2.,np.nan,3.,np.nan,np.nan,np.nan,4.,5.,np.nan])
        before=h.copy()
        x,y=publication_points(t,h)
        np.testing.assert_array_equal(x,t[np.isfinite(h)])
        np.testing.assert_array_equal(y,h[np.isfinite(h)])
        np.testing.assert_array_equal(h,before)
    def test_all_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"plots"/"average"
            t=np.arange(10)/10
            h=np.array([1.,2.,np.nan,3.,np.nan,np.nan,np.nan,4.,5.,np.nan])
            publication_plot(path,[("Test",t,h)],spread=np.ones(10))
            for suffix in (".pdf",".png",".svg"):
                self.assertGreater(path.with_suffix(suffix).stat().st_size,100)

    def test_solid_lines_no_gap_legend_or_markers(self):
        from matplotlib.figure import Figure
        t=np.arange(10)/10
        h=np.array([1.,2.,np.nan,3.,np.nan,np.nan,np.nan,4.,5.,np.nan])
        def verify(fig,*args,**kwargs):
            ax=fig.axes[0]
            self.assertEqual(len(ax.lines),2)
            for line in ax.lines:
                self.assertEqual(line.get_linestyle(),"-")
                self.assertIn(line.get_marker(),("None","",None))
                np.testing.assert_array_equal(line.get_xdata(),t[np.isfinite(h)])
            self.assertEqual([x.get_text() for x in ax.get_legend().get_texts()],["A","B"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(Figure,"savefig",autospec=True,side_effect=verify) as save:
            publication_plot(Path(tmp)/"test",[("A",t,h),("B",t,h+1)])
            self.assertEqual(save.call_count,3)
