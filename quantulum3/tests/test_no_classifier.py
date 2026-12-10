#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests.
"""

import os
import subprocess
import sys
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

    def test_ambiguous_unit_is_deterministic(self):
        """Ambiguous input resolves the same way whatever the hash seed (#163)."""
        code = (
            "from quantulum3 import model_disambiguation as md, parser\n"
            "md.set_backend({backend})\n"
            "print(parser.parse('1mw')[0].unit.name)"
        )
        for backend in ("None", "'auto'"):  # heuristic, then the default model
            with self.subTest(backend=backend):
                units = {
                    subprocess.run(
                        [sys.executable, "-c", code.format(backend=backend)],
                        env={**os.environ, "PYTHONHASHSEED": str(seed)},
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout.strip()
                    for seed in range(5)
                }
                self.assertEqual(len(units), 1, units)


###############################################################################
if __name__ == "__main__":  # pragma: no cover
    unittest.main()
