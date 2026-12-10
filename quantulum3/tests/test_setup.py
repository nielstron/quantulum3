#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests.
"""

import json
import os
import re
import unittest
from pathlib import Path
from typing import Dict, List

from .. import classes as cls
from .. import language, load
from .. import parser as p

TOPDIR = os.path.dirname(__file__) or "."


def get_classifier_path(lang) -> Path:
    """Directory of the packaged (default) potion disambiguation model."""
    return Path(TOPDIR).parent / "_lang" / lang / "potion"


def get_unit_entity_paths(unit_entity: str, lang: str) -> List[Path]:
    """
    Get the paths to the unit or entity files for a given language

    Parameters
    ----------
    unit_entity : str
        "units" or "entities"
    lang : str
        Language code
    """
    # in the order units() and entities() merge them: language specific
    # definitions override the general ones
    paths: List[Path] = [
        Path(TOPDIR).parent / f"{unit_entity}.json",
        Path(TOPDIR).parent / "_lang" / lang / f"{unit_entity}.json",
    ]

    return [path for path in paths if path.exists()]


def get_unit_paths(lang) -> List[Path]:
    return get_unit_entity_paths("units", lang)


def get_entity_paths(lang) -> List[Path]:
    return get_unit_entity_paths("entities", lang)


def multilang(funct_or_langs):
    """
    Wrapper to make a unittest test several languages
    :param funct_or_langs: Function to test all languages or a set of languages
                           to test
    :return:
    """

    # The actual wrapper
    def multilang_(funct):
        def multilang_test(*args, **kwargs):
            print()
            # Allow for someone to call the method with one explicit language
            if "lang" in kwargs:
                langs_ = [kwargs["lang"]]
                kwargs.pop("lang")
            else:
                langs_ = langs

            # Execute the test for all the supplied languages
            for lang in langs_:
                print("lang={}".format(lang))
                funct(*args, lang=lang, **kwargs)

        return multilang_test

    # Decide whether we *are* the wrapper or are to create it
    if callable(funct_or_langs):
        langs = language.LANGUAGES
        return multilang_(funct_or_langs)

    langs = funct_or_langs
    return multilang_


def add_type_equalities(testcase):
    """
    Add handcrafted equality functions for quantulum specific types
    :param testcase:
    :return:
    """

    def quantity_equality_func(first, second, msg=None):
        if first != second:
            if not msg:
                diffs = {"value", "surface", "span", "uncertainty", "parts"}
                for diff in diffs:
                    firstval = getattr(first, diff)
                    secondval = getattr(second, diff)
                    if firstval != secondval:
                        msg = (
                            "Quantities {first} and {second} are differing "
                            'in attribute "{attribute}":'
                            "{firstval} != {secondval}"
                        )
                        msg = msg.format(
                            attribute=diff,
                            firstval=firstval,
                            secondval=secondval,
                            first=first,
                            second=second,
                        )
                        break
            if not msg:
                if first.unit != second.unit:
                    msg = "Quantity units are differing:\n{}\n{}".format(
                        first.unit.__dict__, second.unit.__dict__
                    )
            raise testcase.failureException(msg)

    testcase.addTypeEqualityFunc(cls.Quantity, quantity_equality_func)


###############################################################################
def quantity_from_test(item, req, lang="en_US", start=0):
    """
    The quantity of a result in quantities.json, at the first occurrence of
    its surface in the request `req` from `start`, with its "parts" if it is a
    compound quantity
    """
    if item["unit"] in load.units(lang).names:
        unit = load.units(lang).names[item["unit"]]
    else:
        # a unit not in units.json: give its "entity" (and "dimensions")
        entity = item["entity"]
        if entity == "unknown":
            derived = [
                {
                    "base": load.units(lang).names[i["base"]].entity.name,
                    "power": i["power"],
                }
                for i in item["dimensions"]
            ]
            entity = cls.Entity(name="unknown", dimensions=derived)
        else:
            entity = load.entities(lang).names[entity]
        unit = cls.Unit(
            name=item["unit"],
            dimensions=item.get("dimensions", []),
            entity=entity,
            lang=lang,
        )
    span = re.compile(re.escape(item["surface"])).search(req, start).span()
    return cls.Quantity(
        value=item["value"],
        unit=unit,
        surface=item["surface"],
        span=span,
        uncertainty=item.get("uncertainty"),
        lang=lang,
        parts=item.get("parts")
        and [quantity_from_test(part, req, lang, span[0]) for part in item["parts"]],
    )


def load_quantity_tests(ambiguity=True, lang="en_US"):
    """
    Load all tests from quantities.json.
    """

    path = language.topdir(lang).joinpath(
        "tests", "quantities.ambiguity.json" if ambiguity else "quantities.json"
    )
    with path.open("r", encoding="UTF-8") as testfile:
        tests = json.load(testfile)

    for test in tests:
        test["res"] = [
            quantity_from_test(item, test["req"], lang) for item in test["res"]
        ]

    return tests


###############################################################################
def load_test_json(name, lang="en_US"):
    path = language.topdir(lang).joinpath("tests", name)
    return json.loads(path.read_text(encoding="utf-8"))


def load_expand_tests(lang="en_US") -> List[Dict[str, str]]:
    return load_test_json("expand.json", lang)


def load_error_tests(lang="en_US") -> List[str]:
    return load_test_json("errors.json", lang)


###############################################################################
def check_quantity_tests(testcase, min_success_rate, lang="en_US", **parse_kwargs):
    """
    Parse quantities.json, each exactly as expected (value, unit, surface and
    span), and quantities.ambiguity.json, at least `min_success_rate` of it
    as expected.
    """
    tests = load_quantity_tests(False, lang)
    for test in sorted(tests, key=lambda x: len(x["req"])):
        with testcase.subTest(input=test["req"]):
            quants = p.parse(test["req"], lang=lang, **parse_kwargs)
            testcase.assertEqual(
                len(test["res"]),
                len(quants),
                msg="Differing amount of quantities parsed, expected {}, "
                "got {}: {}, {}".format(
                    len(test["res"]), len(quants), test["res"], quants
                ),
            )
            for expected, quant in zip(test["res"], quants):
                testcase.assertEqual(expected.surface, quant.surface)
                testcase.assertEqual(expected, quant)
                testcase.assertEqual(
                    expected.surface, test["req"][quant.span[0] : quant.span[1]]
                )

    errors = []
    tests = load_quantity_tests(True, lang)
    for test in sorted(tests, key=lambda x: len(x["req"])):
        quants = p.parse(test["req"], lang=lang, **parse_kwargs)
        if quants != test["res"]:
            errors.append((test, quants))
    success_rate = 1 - len(errors) / len(tests)
    print("Ambiguity success rate at {:.2f}%".format(success_rate * 100))
    testcase.assertGreaterEqual(
        success_rate,
        min_success_rate,
        "Ambiguity success rate was at {}%, below {}%.\nFailure at\n{}".format(
            success_rate * 100,
            min_success_rate * 100,
            "\n".join("{}: {}".format(test["req"], quants) for test, quants in errors),
        ),
    )


###############################################################################
class SetupTest(unittest.TestCase):
    """Test suite for the quantulum3 project."""

    def setUp(self):
        add_type_equalities(self)
        load.clear_caches()

    @multilang
    def test_load_tests(self, lang="en_US"):
        """Test that loading tests works"""
        self.assertIsNotNone(load_quantity_tests(True, lang))
        self.assertIsNotNone(load_quantity_tests(False, lang))
        self.assertIsNotNone(load_expand_tests(lang))
        self.assertIsNotNone(load_error_tests(lang))

    # The following two tests test the equality testing setup

    @unittest.expectedFailure
    def test_quantity_comparison_fail_unit(self):
        """Test unequal units (differing only in their entity)"""
        self.assertEqual(
            cls.Quantity(1, cls.Unit(name="water", entity=cls.Entity("water"))),
            cls.Quantity(1, cls.Unit(name="air", entity=cls.Entity("air"))),
        )

    @unittest.expectedFailure
    def test_quantity_comparison_fail_value(self):
        """Test unequal units (differing only in their value)"""
        self.assertEqual(
            cls.Quantity(1, cls.Unit(name="water", entity=cls.Entity("water"))),
            cls.Quantity(2, cls.Unit(name="water", entity=cls.Entity("water"))),
        )

    def test_unsupported_language(self):
        """Test if unknown langugage fails"""
        try:
            p.parse("Urgh wooo ddaa eeee!", lang="xx")
            self.fail("No error was thrown on unsupported language")  # pragma: no cover
        except NotImplementedError:
            pass

    def test_custom_unit(self):
        """Test if custom units work"""
        load.add_custom_unit(name="schlurp", surfaces=["slp"], entity="dimensionless")
        r = p.parse("This extremely sharp tool is precise up to 0.5 slp")
        self.assertEqual(
            r[0].unit.name, "schlurp", "Custom unit was not added correctly"
        )

        load.remove_custom_unit(name="schlurp")
        r = p.parse("This extremely sharp tool is precise up to 0.5 schlurp")
        self.assertNotEqual(
            r[0].unit.name, "schlurp", "Custom unit was not removed correctly"
        )

    def test_custom_subunit(self):
        """A subunit makes compound quantities"""
        load.add_custom_unit(name="mile", subunit=[1760, "yard"])
        try:
            self.assertEqual(
                [(q.value, q.unit.name) for q in p.parse("3 miles 200 yards")],
                [(5480, "yard")],
            )
        finally:
            load.remove_custom_unit(name="mile")
        self.assertEqual(len(p.parse("3 miles 200 yards")), 2)

    def test_custom_entity(self):
        """Test if custom units work"""
        load.add_custom_entity(name="crazy new test entity")
        load.add_custom_unit(
            name="schlurp", surfaces=["slp"], entity="crazy new test entity"
        )
        p.parse("This extremely sharp tool is precise up to 0.5 slp")
        # would throw an error when trying to create the custom unit

        try:
            load.remove_custom_entity(name="crazy new test entity")
            p.parse("This extremely sharp tool is precise up to 0.5 schlurp")
            self.fail("Custom entity was not correctly removed")
        except KeyError:
            pass
        # (its unit would not load in the next tests)
        load.remove_custom_unit(name="schlurp")

    @multilang(["en_US"])
    def test_common_words(self, lang):
        """Test that the build script has run correctly (*might* fail locally)"""
        # Read raw 4 letter file
        words = language.get("load", lang).build_common_words()
        built = language.get("load", lang).COMMON_WORDS
        for length, word_list in built.items():
            self.assertEqual(
                words[length],
                word_list,
                "Build script has not been run since change to critical files",
            )


###############################################################################
if __name__ == "__main__":  # pragma: no cover
    unittest.main()
