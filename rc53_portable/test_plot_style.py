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
