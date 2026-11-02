import unittest
import numpy as np
from explorer.plots import spike_summary


class SpikeSummaryTests(unittest.TestCase):
    def test_window_edges_and_partial_bin_normalization(self):
        times, rates, activity, _, _ = spike_summary({1: np.array([-1, 0, .2, .9, 1.0])}, [1], 0, 1, .3)
        self.assertEqual(activity.loc[1], 3)
        self.assertAlmostEqual(float((rates[0] * np.array([.3, .3, .3, .1])).sum()), 3)
        self.assertEqual(len(times), 4)

    def test_display_limit_does_not_change_rate(self):
        _, _, activity, shown, _ = spike_summary({1: np.linspace(0, .99, 5000)}, [1], 0, 1)
        self.assertEqual(activity.loc[1], 5000)
        self.assertLessEqual(len(shown), 2000)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            spike_summary({}, [1], 1, 0)
