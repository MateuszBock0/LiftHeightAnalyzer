import unittest
import numpy as np
from plot_style import select_plot_points, plot_curves
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

class PlotStyleTests(unittest.TestCase):
    def test_selects_80_original_points_and_endpoints(self):
        t=np.arange(2697,dtype=float)/60
        h=np.arange(2697,dtype=float)
        h[1:20]=np.nan
        x,y=select_plot_points(t,h)
        self.assertEqual(len(x),80)
        np.testing.assert_array_equal(y,h[np.rint(x*60).astype(int)])
        self.assertEqual(x[0],t[0])
        self.assertEqual(x[-1],t[-1])
        self.assertTrue(np.all(np.diff(x)>0))

    def test_short_and_empty(self):
        x,y=select_plot_points([0,1,2],[0,np.nan,2])
        self.assertEqual(x.tolist(),[0,2])
        self.assertEqual(y.tolist(),[0,2])
        self.assertEqual(len(select_plot_points([0],[np.nan])[0]),0)

    def test_rendered_style(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        with TemporaryDirectory() as tmp:
            with patch.object(plt,"close"):
                path=Path(tmp)/"test.png"
                plot_curves(path,[("A",np.arange(100),np.arange(100))])
                ax=plt.gcf().axes[0]
                self.assertEqual(ax.get_xlabel(),"Time, s")
                self.assertEqual(ax.get_ylabel(),"Capillary rise, mm")
                self.assertEqual(ax.get_title(),"")
                self.assertEqual(len(ax.lines[0].get_xdata()),80)
                self.assertEqual(ax.lines[0].get_marker(),"o")
                self.assertTrue(path.is_file())
        plt.close("all")

    def test_long_gap_is_not_connected_and_full_duration_shown(self):
        from plot_style import segmented_plot_points
        t=np.arange(2697)/60
        h=np.full(len(t),np.nan);h[5:50]=2.;h[350:1320]=10.
        x,y=segmented_plot_points(t,h)
        self.assertEqual(np.isfinite(x).sum(),80)
        self.assertEqual(np.isnan(x).sum(),1)
        self.assertTrue(np.isnan(y).sum()==1)
        from matplotlib import pyplot as plt
        with TemporaryDirectory() as tmp:
            with patch.object(plt,"close"):
                plot_curves(Path(tmp)/"test.png",[("A",t,h)])
                ax=plt.gcf().axes[0]
                self.assertAlmostEqual(ax.get_xlim()[1],t[-1])
        plt.close("all")

    def test_sampling_does_not_invent_gap(self):
        from plot_style import segmented_plot_points
        t=np.arange(2697)/60
        h=np.arange(2697,dtype=float)
        x,y=segmented_plot_points(t,h)
        self.assertEqual(len(x),80)
        self.assertTrue(np.isfinite(x).all())

    def test_average_sub_marker_gaps_connected_but_real_long_gap_preserved(self):
        from plot_style import segmented_plot_points
        t=np.arange(2697)/29.97
        h=np.sqrt(t);h[300:315]=np.nan;h[1000:1100]=np.nan
        x,y=segmented_plot_points(t,h,average=True)
        self.assertEqual(np.isfinite(x).sum(),80)
        self.assertEqual(np.isnan(x).sum(),1)
        self.assertEqual(np.isnan(y).sum(),1)
        np.testing.assert_array_equal(y[np.isfinite(y)],h[np.rint(x[np.isfinite(x)]*29.97).astype(int)])
        self.assertEqual(np.isnan(segmented_plot_points(t,h)[0]).sum(),2)

    def test_average_continuous_curve_has_no_artificial_break(self):
        from plot_style import segmented_plot_points
        t=np.arange(2697)/29.97
        x,y=segmented_plot_points(t,np.sqrt(t),average=True)
        self.assertEqual(len(x),80)
        self.assertTrue(np.isfinite(x).all())
