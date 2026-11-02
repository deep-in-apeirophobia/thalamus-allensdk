from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from explorer import data


class DataBackendTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_synthetic_dataset_is_deterministic_and_explicitly_labeled(self):
        catalog = data.load_catalog(data.Dataset.SYNTHETIC, self.cache_dir)
        first = data.load_session("synthetic", self.cache_dir, 1)
        second = data.load_session("synthetic", self.cache_dir, 1)

        self.assertTrue(catalog.loc[1, "synthetic"])
        self.assertTrue(catalog.loc[1, "cached"])
        pd.testing.assert_frame_equal(data.get_samples("synthetic", first), second.samples)
        np.testing.assert_array_equal(first.spike_times[1001], second.spike_times[1001])
        self.assertTrue(first.samples["synthetic"].all())

    def test_synthetic_helpers_return_consistent_shapes(self):
        session = data.load_session(data.Dataset.SYNTHETIC, self.cache_dir, 1)
        timestamps, traces = data.get_traces("synthetic", session, [1001, 1002])

        self.assertEqual(data.time_bounds("synthetic", session), (0.0, 119.9))
        self.assertEqual(traces.shape, (2, len(timestamps)))
        self.assertEqual(set(data.get_spike_times(session, [1001])), {1001})

    def test_local_visual_coding_catalog_marks_cached_session(self):
        pd.DataFrame(
            {"id": [42, 43], "session_type": ["a", "b"]}
        ).to_csv(self.cache_dir / "sessions.csv", index=False)
        cached = self.cache_dir / "session_42"
        cached.mkdir()
        (cached / "session_42.nwb").touch()

        catalog = data.load_catalog("visual-coding-neuropixels", self.cache_dir)

        self.assertEqual(catalog.index.name, "ecephys_session_id")
        self.assertEqual(catalog["cached"].to_dict(), {42: True, 43: False})

    def test_uncached_session_is_rejected_before_sdk_import(self):
        original_cache = data._cache
        data._cache = lambda *_: self.fail("SDK cache was opened")
        try:
            with self.assertRaisesRegex(FileNotFoundError, "Enable downloads"):
                data.load_session("visual-behavior-neuropixels", self.cache_dir, 123)
        finally:
            data._cache = original_cache

    def test_behavior_units_are_joined_to_peak_channel_anatomy(self):
        class Session:
            def get_units(self):
                return pd.DataFrame(
                    {"peak_channel_id": [9], "firing_rate": [3.0]}, index=[1]
                )

            def get_channels(self):
                return pd.DataFrame({"structure_acronym": ["VISp"]}, index=[9])

        samples = data.get_samples("visual-behavior-neuropixels", Session())

        self.assertEqual(samples.loc[1, "structure_acronym"], "VISp")

    def test_unknown_dataset_has_a_useful_error(self):
        with self.assertRaisesRegex(ValueError, "visual-coding-neuropixels"):
            data.load_catalog("made-up", self.cache_dir)


if __name__ == "__main__":
    unittest.main()
