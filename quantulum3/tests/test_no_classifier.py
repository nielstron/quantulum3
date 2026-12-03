#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests.
"""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .. import disambiguate
from .. import model_disambiguation as md
from .. import parser as p
from .test_setup import add_type_equalities, load_quantity_tests, multilang

COLOR1 = "\033[94m%s\033[0m"
COLOR2 = "\033[91m%s\033[0m"
TOPDIR = os.path.dirname(__file__) or "."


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
        all_tests = load_quantity_tests(False, lang)
        # Disable the model backends
        md.set_backend(None)
        for test in sorted(all_tests, key=lambda x: len(x["req"])):
            with self.subTest(input=test["req"]):
                quants = p.parse(test["req"], lang=lang)

                self.assertEqual(
                    len(test["res"]),
                    len(quants),
                    msg="Differing amount of quantities parsed, expected {}, "
                    "got {}: {}, {}".format(
                        len(test["res"]), len(quants), test["res"], quants
                    ),
                )
                for index, quant in enumerate(quants):
                    self.assertEqual(test["res"][index].surface, quant.surface)
                    self.assertEqual(test["res"][index], quant)
                    self.assertEqual(
                        test["res"][index].surface,
                        test["req"][quant.span[0] : quant.span[1]],
                    )

        classifier_tests = load_quantity_tests(True, lang)
        correct = 0
        total = len(classifier_tests)
        error = []
        for test in sorted(classifier_tests, key=lambda x: len(x["req"])):
            quants = p.parse(test["req"], lang)
            if quants == test["res"]:
                correct += 1
            else:
                error.append((test, quants))
        success_rate = correct / total
        print("Non-Classifier success rate at {:.2f}%".format(success_rate * 100))
        self.assertGreaterEqual(
            success_rate,
            0.1,
            "Non-Classifier success rate was at {}%, below 10%.\nFailure "
            "at\n{}".format(
                success_rate * 100,
                "\n".join("{}: {}".format(test[0]["req"], test[1]) for test in error),
            ),
        )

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
