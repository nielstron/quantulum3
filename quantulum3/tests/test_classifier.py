#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests of parsing with the disambiguation model (potion by
default, see quantulum3.model_disambiguation).
"""

from __future__ import division

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .. import load
from .. import model_disambiguation as md
from .. import parser as p
from .test_setup import (
    add_type_equalities,
    get_classifier_path,
    get_entity_paths,
    get_unit_paths,
    load_error_tests,
    load_expand_tests,
    load_quantity_tests,
    multilang,
)

TOPDIR = os.path.dirname(__file__) or "."
TEST_DATA_DIR = Path(TOPDIR) / "data"

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    import torch  # noqa: F401

    HAS_TRAIN_DEPS = True
except ImportError:
    HAS_TRAIN_DEPS = False


###############################################################################
@unittest.skipUnless(
    md.PotionBackend.available(), "potion model or dependencies missing"
)
class ClassifierTest(unittest.TestCase):
    """Parsing with the default disambiguation model."""

    def setUp(self):
        load.clear_caches()
        load.reset_quantities()
        md.set_backend("auto")
        add_type_equalities(self)

    def tearDown(self):
        md.set_backend("auto")

    def _test_parse_classifier(self, lang="en_US", classifier_path=None):
        parse_kwargs = {"lang": lang, "classifier_path": classifier_path}

        all_tests = load_quantity_tests(False, lang=lang)
        for test in sorted(all_tests, key=lambda x: len(x["req"])):
            with self.subTest(input=test["req"]):
                quants = p.parse(test["req"], **parse_kwargs)

                self.assertEqual(
                    len(test["res"]),
                    len(quants),
                    msg="Differing amount of quantities parsed, expected {}, "
                    "got {}: {}, {}".format(
                        len(test["res"]), len(quants), test["res"], quants
                    ),
                )
                for index, quant in enumerate(quants):
                    self.assertEqual(quant, test["res"][index])

        classifier_tests = load_quantity_tests(True, lang)
        correct = 0
        total = len(classifier_tests)
        error = []
        for test in sorted(classifier_tests, key=lambda x: len(x["req"])):
            quants = p.parse(test["req"], **parse_kwargs)
            if quants == test["res"]:
                correct += 1
            else:
                error.append((test, quants))
        success_rate = correct / total
        print("Disambiguation success rate at {:.2f}%".format(success_rate * 100))
        self.assertGreaterEqual(
            success_rate,
            0.8,
            "Disambiguation success rate was at {}%, below 80%.\nFailure at\n{}".format(
                success_rate * 100,
                "\n".join("{}: {}".format(test[0]["req"], test[1]) for test in error),
            ),
        )

    @multilang
    def test_parse_classifier(self, lang="en_US"):
        """Test that parsing works with the default disambiguation model"""
        self._test_parse_classifier(lang=lang)

    def test_parse_classifier_custom_classifier(self):
        """Parsing with a model directory given as classifier_path (the same
        model as the default one) gives the same results and uses that model."""
        lang = "en_US"
        classifier_path = get_classifier_path(lang)
        self.assertTrue(classifier_path.exists(), classifier_path)
        with patch.object(
            md, "get_backend", side_effect=AssertionError("default backend used")
        ):
            self._test_parse_classifier(lang=lang, classifier_path=classifier_path)

    def test_parse_classifier_custom_units(self):
        """Test parsing with custom units. Use the same unit files as the default ones,
        but load them via the custom_units argument, and ensure that the results are the
        same."""

        lang = "en_US"
        load.load_custom_units(get_unit_paths(lang), use_additional_units=False)
        self.assertFalse(load.USE_GENERAL_UNITS)
        self.assertFalse(load.USE_LANGUAGE_UNITS)
        self.assertFalse(load.USE_ADDITIONAL_UNITS)
        self.assertTrue(load.USE_CUSTOM_UNITS)
        self._test_parse_classifier(lang=lang)

    def test_parse_classifier_custom_entities(self):
        """Test parsing with custom entities. Use the same entity files as the default ones,
        but load them via the custom_entities argument, and ensure that the results are the
        same."""

        lang = "en_US"
        load.load_custom_entities(get_entity_paths(lang), use_additional_entities=False)
        self.assertFalse(load.USE_GENERAL_ENTITIES)
        self.assertFalse(load.USE_LANGUAGE_ENTITIES)
        self.assertFalse(load.USE_ADDITIONAL_ENTITIES)
        self.assertTrue(load.USE_CUSTOM_ENTITIES)
        self._test_parse_classifier(lang=lang)

    @multilang
    def test_expand(self, lang="en_US"):
        """Test that parsing and expanding works correctly"""
        all_tests = load_expand_tests(lang=lang)
        for test in all_tests:
            with self.subTest(input=test["req"]):
                result = p.inline_parse_and_expand(test["req"], lang=lang)
                self.assertEqual(result, test["res"])

    @multilang
    def test_errors(self, lang="en_US"):
        """Test that no errors are thrown in edge cases"""
        all_tests = load_error_tests(lang=lang)
        for test in all_tests:
            with self.subTest(input=test):
                # pylint: disable=broad-except
                p.parse(test, lang=lang)


###############################################################################
@unittest.skipUnless(
    HAS_TRAIN_DEPS, "needs quantulum3[train] and the packaged potion model"
)
class TrainingTest(unittest.TestCase):
    """Training the potion disambiguator (quantulum3-training)."""

    def test_training_custom_data(self):
        """Training on custom usage sentences writes a usable model directory"""
        with (TEST_DATA_DIR / "usage.json").open() as f:
            usage = json.load(f)
        with TemporaryDirectory() as tmpdir:
            backend = md.train_potion(tmpdir, usage=usage, epochs=2)
            self.assertIn("knot", backend.labels)
            self.assertTrue((Path(tmpdir) / "model.onnx").exists())
            quants = p.parse(
                "The ship cruised at 20 kt across the bay.", classifier_path=tmpdir
            )
            self.assertEqual(quants[0].unit.name, "knot")
        md.clear_cache()


###############################################################################
class WikipediaTest(unittest.TestCase):
    @multilang(["en_US"])
    def test_wikipedia_pages(self, lang):
        import wikipedia

        wikipedia.set_lang(lang[:2])
        err = []
        units = dict(sorted(load.units(lang).names.items()))
        for unit in units.values():
            try:
                wikipedia.page(unit.uri.replace("_", " "), auto_suggest=False)
            except (
                wikipedia.PageError,
                wikipedia.DisambiguationError,
            ) as e:  # pragma: no cover
                err.append((unit, e))
        if err:  # pragma: no cover
            self.fail("Problematic pages:\n{}".format("\n".join(str(e) for e in err)))


###############################################################################
if __name__ == "__main__":  # pragma: no cover
    unittest.main()
