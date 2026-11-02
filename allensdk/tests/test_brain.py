import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from explorer.brain import (
    CCF_COLUMNS, build_brain_figure, coordinate_availability,
    download_brain_mesh, join_peak_channel_coordinates, load_obj_mesh,
)


class BrainTests(unittest.TestCase):
    def test_peak_channel_join_and_missing_coordinates(self):
        units = pd.DataFrame({"peak_channel_id": [11, 10, 99]}, index=[1, 2, 3])
        channels = pd.DataFrame([[100, 200, 300], [400, 500, 600]], columns=CCF_COLUMNS, index=[10, 11])
        joined = join_peak_channel_coordinates(units, channels)
        self.assertEqual(joined.loc[1, CCF_COLUMNS[0]], 400)
        self.assertEqual(coordinate_availability(joined), (2, 3))
        figure = build_brain_figure(joined, pd.Series([7.0, 2.0], index=[2, 1]))
        np.testing.assert_array_equal(figure.data[0].marker.color, [2.0, 7.0])
        self.assertIn("1 samples omitted", figure.layout.annotations[0].text)

    def test_missing_and_invalid_coordinates_never_become_positions(self):
        for samples in [pd.DataFrame(index=[1]), pd.DataFrame([[-1, 4, 5], [np.inf, 1, 2]], columns=CCF_COLUMNS)]:
            self.assertEqual(coordinate_availability(samples)[0], 0)
            with self.assertRaisesRegex(ValueError, "3D view unavailable"):
                build_brain_figure(samples, pd.Series(1.0, index=samples.index))

    def test_vbn_coordinate_join_fills_nulls_without_suffix_columns(self):
        from explorer.data import Dataset, get_samples

        units = pd.DataFrame({"ecephys_channel_id": [10], CCF_COLUMNS[0]: [np.nan]}, index=[1])
        channels = pd.DataFrame([[100, 200, 300]], columns=CCF_COLUMNS, index=[10])
        session = SimpleNamespace(get_units=lambda: units, get_channels=lambda: channels)
        samples = get_samples(Dataset.VISUAL_BEHAVIOR_NEUROPIXELS, session)
        self.assertEqual(coordinate_availability(samples), (1, 1))
        self.assertEqual(samples.loc[1, CCF_COLUMNS[0]], 100)
        self.assertFalse(any(column.endswith("_channel") for column in samples.columns))

    def test_mesh_polygons_negative_indices_and_bad_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.obj"
            path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4/1 -3/2 -2/3 -1/4\n")
            vertices, faces = load_obj_mesh(path)
            self.assertEqual(vertices.shape, (4, 3))
            np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])
            with patch("explorer.brain.urlopen") as fetch:
                self.assertEqual(download_brain_mesh(path), path)
                fetch.assert_not_called()
            path.write_text("v 0 0 0\nf 1 2 3\n")
            with self.assertRaisesRegex(ValueError, "face indices"):
                load_obj_mesh(path)

    def test_synthetic_view_labels_positions(self):
        samples = pd.DataFrame([[1, 2, 3]], columns=CCF_COLUMNS)
        figure = build_brain_figure(samples, pd.Series([0]), synthetic=True)
        self.assertIn("not anatomical observations", figure.layout.annotations[0].text)

    def test_failed_download_leaves_no_partial_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "root.obj"
            with patch("explorer.brain.urlopen", return_value=io.BytesIO(b"not a mesh")):
                with self.assertRaisesRegex(ValueError, "needs vertices and faces"):
                    download_brain_mesh(path)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
