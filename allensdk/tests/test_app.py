"""Exercise widget reruns through Streamlit's real script runner."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_demo_load_views_and_invalid_window(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        next(button for button in app.button if button.label == "Load experiment").click().run()
        self.assertEqual(len(app.exception), 0)
        for view in ["Population activity", "Spike raster", "3D brain", "Sample summary"]:
            app.radio[0].set_value(view).run()
            self.assertEqual(len(app.exception), 0, view)
            self.assertEqual(len(app.error), 0, view)
        app.number_input[1].set_value(0.0).run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("End time" in item.value for item in app.info))

    def test_empty_catalog_search(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
        next(item for item in app.text_input if item.label == "Filter experiment metadata").set_value("nothing matches this").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("No experiments" in item.value for item in app.info))

    def test_ophys_views_with_fixture(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from explorer import data

        demo = data.load_session(data.Dataset.SYNTHETIC, "", 1)
        recording = SimpleNamespace(
            cell_specimen_table=demo.samples.drop(columns=[c for c in demo.samples if "ccf_coordinate" in c]),
            dff_traces=demo.dff_traces, ophys_timestamps=demo.timestamps,
            stimulus_presentations=demo.stimulus_presentations,
            max_projection=np.arange(100).reshape(10, 10),
        )
        catalog = data.load_catalog(data.Dataset.SYNTHETIC, "")
        with patch("explorer.data.load_catalog", return_value=catalog), patch("explorer.data.load_session", return_value=recording):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
            app.sidebar.selectbox[0].set_value(data.Dataset.VISUAL_BEHAVIOR_OPHYS).run()
            next(button for button in app.button if button.label == "Browse experiments").click().run()
            next(button for button in app.button if button.label == "Load experiment").click().run()
            self.assertEqual(len(app.error), 0)
            for view in ["Calcium traces", "Imaging plane", "3D brain", "Sample summary"]:
                app.radio[0].set_value(view).run()
                self.assertEqual(len(app.exception), 0, view)
                self.assertEqual(len(app.error), 0, view)
