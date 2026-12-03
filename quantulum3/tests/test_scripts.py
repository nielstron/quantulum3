import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from quantulum3 import model_disambiguation as md
from quantulum3.scripts import train

TOPDIR = os.path.dirname(__file__) or "."


# pylint: disable=no-self-use
class TrainScriptTest(unittest.TestCase):
    train_potion_path = "quantulum3.scripts.train.md.train_potion"

    def setUp(self):
        self.custom_training_data_path = Path(TOPDIR) / "data" / "usage.json"

        with (self.custom_training_data_path).open() as f:
            self.custom_training_data = json.load(f)

    @patch(train_potion_path)
    def test_train_defaults(self, mock_train_potion):
        """Without --store or --output nothing is written"""
        train.main([])
        mock_train_potion.assert_not_called()

    @patch(train_potion_path)
    def test_train_store(self, mock_train_potion):
        train.main(["--store"])
        mock_train_potion.assert_called_once_with(
            md.model_dir("potion", "en_US"), "en_US", usage=None
        )

    @patch(train_potion_path)
    def test_train_output_path(self, mock_train_potion):
        train.main(["-o", "some/path"])
        mock_train_potion.assert_called_once_with("some/path", "en_US", usage=None)

    @patch(train_potion_path)
    def test_train_data(self, mock_train_potion):
        train.main(["-d", str(self.custom_training_data_path), "-o", "some/path"])
        mock_train_potion.assert_called_once_with(
            "some/path", "en_US", usage=self.custom_training_data
        )

    @patch(train_potion_path, side_effect=ImportError)
    @patch("quantulum3.scripts.train._LOGGER.error")
    def test_train_data_missing_deps(self, mock_logger_error, mock_train_potion):
        train.main(["-d", str(self.custom_training_data_path), "-o", "some/path"])

        mock_train_potion.assert_called_once()
        mock_logger_error.assert_called_once()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
