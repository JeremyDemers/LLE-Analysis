import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from core.database_crud import delete_experiment, file_data, retrieve_experiment
from core.lleFunctions import (
    REFERENCE_IMAGE_PATHS,
    cv2_img_add_text,
    data_to_xlsx,
    detect_feature_similarities,
    results_to_df,
)


class CoreFunctionTests(unittest.TestCase):
    def test_empty_results_are_classified_without_crashing(self):
        dataframe, classification, rag_count = results_to_df([])
        self.assertTrue(dataframe.empty)
        self.assertEqual(classification, "bad")
        self.assertEqual(rag_count, 0)

    def test_experiment_id_cannot_escape_report_directory(self):
        with self.assertRaises(ValueError):
            data_to_xlsx([], "../outside")

    def test_text_rendering_uses_a_portable_font(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        rendered = cv2_img_add_text(image, "test", 2, 2)
        self.assertEqual(rendered.shape, image.shape)
        self.assertTrue(np.any(rendered))

    def test_reference_images_are_present_and_match(self):
        self.assertTrue(all(path.is_file() for path in REFERENCE_IMAGE_PATHS))
        image = cv2.imread(str(REFERENCE_IMAGE_PATHS[0]))
        is_vial, match_count = detect_feature_similarities(image)
        self.assertTrue(is_vial)
        self.assertGreater(match_count, 20)


class DatabaseTests(unittest.TestCase):
    def test_experiment_rows_are_replaced_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "test.db"
            with patch.dict(os.environ, {"DATABASE_PATH": str(database)}):
                first = [("EXP-1", "A1", 0.1, 0.2, "2026-01-01")]
                replacement = [("EXP-1", "A2", 0.3, 0.4, "2026-01-02")]
                file_data(first, "EXP-1")
                file_data(replacement, "EXP-1")
                rows = retrieve_experiment("EXP-1")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][2], "A2")
                self.assertEqual(delete_experiment("EXP-1"), 1)
                self.assertEqual(retrieve_experiment("EXP-1"), [])


if __name__ == "__main__":
    unittest.main()
