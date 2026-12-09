#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from quantulum3 import load, parser
from quantulum3._lang.en_US import load as en_us_load
from quantulum3.load import (
    CustomQuantities,
    Entities,
    Sources,
    Units,
    cached,
    clear_cache,
    entities,
    load_custom_entities,
    load_custom_units,
    units,
)

from .test_setup import multilang

TOPDIR = os.path.dirname(__file__) or "."
TEST_DATA_DIR = Path(TOPDIR) / "data"

CALLS = []


@cached
def _test_function(*args, **kwargs):
    CALLS.append((args, kwargs))
    return args, kwargs


class TestCached(unittest.TestCase):
    def setUp(self) -> None:
        clear_cache()
        CALLS.clear()

    def test_cached_same_args(self):
        result = _test_function(1, 2, 3, a=1, b=2, c=3)
        self.assertEqual(result, _test_function(1, 2, 3, a=1, b=2, c=3))
        self.assertEqual(len(CALLS), 1)

    def test_cached_different_args(self):
        self.assertNotEqual(_test_function(1, a=1), _test_function("a", a="a"))
        self.assertEqual(len(CALLS), 2)

    def test_cached_equal_hashes(self):
        """Arguments with the same hash are still cached apart"""
        self.assertEqual(hash(-1), hash(-2))
        self.assertEqual(_test_function(-1), ((-1,), {}))
        self.assertEqual(_test_function(-2), ((-2,), {}))

    def test_cached_with_path(self):
        _test_function(Path("a"))
        _test_function(Path("a"))
        self.assertEqual(len(CALLS), 1)

    def test_clear_cache(self):
        _test_function()
        clear_cache()
        _test_function()
        self.assertEqual(len(CALLS), 2)


class TestLoaders(unittest.TestCase):
    def setUp(self) -> None:
        load.reset_quantities()

    def tearDown(self) -> None:
        load.reset_quantities()

    @multilang
    def test_load_units(self, lang="en_US"):
        """
        Test that the units can be loaded.
        """
        self.assertIsInstance(units(lang=lang), Units)

    @multilang
    def test_load_entities(self, lang="en_US"):
        """
        Test that the entities can be loaded.
        """
        self.assertIsInstance(entities(lang=lang), Entities)

    def test_load_custom_entities(self):
        """
        Test that the entities can be loaded with a custom path.
        """
        custom_entities = TEST_DATA_DIR / "entities.json"

        load_custom_entities(custom_entities)
        self.assertEqual(
            load.ENTITY_SOURCES,
            Sources(general=False, per_language=False, custom=(custom_entities,)),
        )
        loaded = entities()
        self.assertIsInstance(loaded, Entities)
        self.assertIs(entities(), loaded)  # cached

        load_custom_entities(custom_entities, use_general_entities=True)
        self.assertIsNot(entities(), loaded)  # reloaded

    def test_load_custom_units(self):
        """
        Test that the units can be loaded with a custom path.
        """
        custom_units = TEST_DATA_DIR / "units.json"

        load_custom_units(custom_units)
        self.assertEqual(
            load.UNIT_SOURCES,
            Sources(general=False, per_language=False, custom=(custom_units,)),
        )
        loaded = units()
        self.assertIsInstance(loaded, Units)
        self.assertIs(units(), loaded)  # cached

        load_custom_units(custom_units, use_general_units=True)
        self.assertIsNot(units(), loaded)  # reloaded

    def test_custom_quantities(self):
        """
        Test custom units and entities are loaded via the context manager, and
        the previous ones are restored afterwards.
        """
        custom_units_path = TEST_DATA_DIR / "units.json"
        custom_entities_path = TEST_DATA_DIR / "entities.json"

        with CustomQuantities(custom_units_path, custom_entities_path):
            self.assertIsInstance(units(), Units)
            self.assertIsInstance(entities(), Entities)
            self.assertEqual(
                load.UNIT_SOURCES,
                Sources(general=False, per_language=False, custom=(custom_units_path,)),
            )
            self.assertEqual(
                load.ENTITY_SOURCES,
                Sources(
                    general=False, per_language=False, custom=(custom_entities_path,)
                ),
            )

        self.assertEqual(load.UNIT_SOURCES, Sources())
        self.assertEqual(load.ENTITY_SOURCES, Sources())

    def test_custom_quantities_parse(self):
        """
        Parsing inside and after CustomQuantities uses the units in effect,
        also when parsing ran before (and cached its unit regexes).
        """
        schlurp = {"schlurp": {"entity": "dimensionless", "surfaces": ["schlurp"]}}
        self.assertNotEqual(parser.parse("5 schlurp")[0].unit.name, "schlurp")
        with CustomQuantities(
            [schlurp], use_general_units=True, use_language_units=True
        ):
            self.assertEqual(parser.parse("5 schlurp")[0].unit.name, "schlurp")
        self.assertNotIn("schlurp", units().names)
        self.assertNotEqual(parser.parse("5 schlurp")[0].unit.name, "schlurp")

    def test_reset_quantities_parse(self):
        """reset_quantities brings back the default units for parsing"""
        schlurp = {"schlurp": {"entity": "dimensionless", "surfaces": ["schlurp"]}}
        load_custom_units([schlurp], use_general_units=True)
        self.assertEqual(parser.parse("5 schlurp")[0].unit.name, "schlurp")
        load.reset_quantities()
        self.assertEqual(parser.parse("1 baker's dozen")[0].unit.name, "baker's dozen")


class TestCommonWords(unittest.TestCase):
    def test_missing_common_words_warns(self):
        with TemporaryDirectory() as tmp, patch.object(en_us_load, "TOPDIR", tmp):
            with self.assertWarnsRegex(UserWarning, "common-words.json is missing"):
                words = en_us_load.load_common_words()
        self.assertEqual(words, {})


class TestSharedUnits(unittest.TestCase):
    def test_quantities_do_not_share_cached_units(self):
        first, second = parser.parse("It is 5 km long and 3 kilometres wide.")
        self.assertEqual(first.unit, second.unit)
        self.assertEqual(first.unit.original_dimensions[0]["surface"], "km")
        self.assertEqual(second.unit.original_dimensions[0]["surface"], "kilometres")
        self.assertIsNone(units("en_US").names["kilometre"].original_dimensions)

    def test_absolute_zero_does_not_change_cached_kelvin(self):
        self.assertEqual(
            parser.parse("It cooled to absolute zero.")[0].unit.name, "kelvin"
        )
        self.assertIsNone(units("en_US").names["kelvin"].original_dimensions)


class TestKarat(unittest.TestCase):
    def test_karat_is_gold_purity(self):
        """karat (fineness of gold, 24 karat = pure) is a dimensionless fraction."""
        u = units("en_US")
        self.assertEqual(u.names["karat"].entity.name, "dimensionless")
        self.assertEqual(u.names["karat"].uri, "Fineness#Karat")
        for surface in ("karat", "karats"):
            self.assertEqual({"karat"}, {c.name for c in u.surfaces[surface]})
        # British "9 carat gold" is purity, "a 2 carat diamond" is mass
        for surface in ("carat", "carats"):
            self.assertEqual(
                {"carat", "karat"}, {c.name for c in u.surfaces[surface]}
            )

    def test_karat_symbols_compete(self):
        """14kt, 18K and British 18ct gold: the model picks between the units."""
        u = units("en_US")
        for symbol, others in (
            ("kt", {"kiloton", "knot"}),
            ("K", {"kelvin", "kibibyte"}),
            ("ct", {"carat"}),
        ):
            with self.subTest(symbol=symbol):
                self.assertLessEqual(
                    others | {"karat"}, {c.name for c in u.symbols[symbol]}
                )

    def test_lowercase_k_stays_ambiguous(self):
        """"14k gold" reaches karat only through the lowercase symbols, so "5k"
        is not karat without the model."""
        u = units("en_US")
        self.assertFalse(u.symbols.get("k"))
        self.assertLessEqual(
            {"karat", "kelvin", "kibibyte"}, {c.name for c in u.symbols_lower["k"]}
        )


class TestTonneMultiples(unittest.TestCase):
    def test_tonne_multiples_compete_with_tnt_equivalents(self):
        """kt, Mt, Gt and kilo-/mega-/gigaton(ne) are mass or TNT-equivalent energy."""
        u = units("en_US")
        for prefix, symbol in (("kilo", "kt"), ("mega", "Mt"), ("giga", "Gt")):
            tnt, mass = prefix + "ton", prefix + "tonne"
            with self.subTest(symbol=symbol):
                self.assertEqual(u.names[tnt].entity.name, "energy")
                self.assertEqual(u.names[mass].entity.name, "mass")
                self.assertLessEqual({tnt, mass}, {c.name for c in u.symbols[symbol]})
                for surface in (tnt, mass, tnt + "s", mass + "s"):
                    self.assertEqual(
                        {tnt, mass}, {c.name for c in u.surfaces[surface]}, surface
                    )


###############################################################################
if __name__ == "__main__":  # pragma: no cover
    unittest.main()
