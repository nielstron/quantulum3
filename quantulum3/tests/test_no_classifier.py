#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .. import disambiguate
from .. import model_disambiguation as md
from .test_setup import add_type_equalities, check_quantity_tests, multilang


###############################################################################
class ParsingTest(unittest.TestCase):
    """Test suite for the quantulum3 project."""

    def setUp(self):
        add_type_equalities(self)

    def tearDown(self):
        md.set_backend("auto")

    @multilang
    def test_parse_no_classifier(self, lang="en_US"):
        """Test that parsing works without a disambiguation model (heuristic)"""
        md.set_backend(None)  # disable the model backends
        check_quantity_tests(self, 0.1, lang)

    def test_missing_model_files_fall_back(self):
        """Without packaged model files, "auto" falls back to the heuristic."""
        md.set_backend("auto")
        with TemporaryDirectory() as empty:
            with patch.object(md, "model_dir", lambda name, lang="en_US": Path(empty)):
                md.clear_cache()
                self.assertIsNone(md.get_backend())
                result = disambiguate.disambiguate_unit("C", "0C", lang="en_US")
        md.clear_cache()
        self.assertIn(result, ["centavo", "coulomb", "degree Celsius"])

    def test_missing_custom_model_raises(self):
        """An explicit classifier_path without a model is an error."""
        with TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                disambiguate.disambiguate_unit("C", "0C", classifier_path=Path(empty))


###############################################################################
if __name__ == "__main__":  # pragma: no cover
    unittest.main()
