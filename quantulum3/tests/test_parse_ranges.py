#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests.
"""

import unittest

from quantulum3 import parser as p


class RangeParse(unittest.TestCase):
    """Test suite for the functions in the parser module."""

    def test_parse_unit_power(self):
        """The power is cut from the unit text, and only the power"""
        self.assertEqual(p.parse_unit("sq in2", False), ("sq in", 2))
        self.assertEqual(p.parse_unit("in²", True), ("in", -2))
        self.assertEqual(p.parse_unit("cm-3", False), ("cm", -3))

    def test_prime_then_digits(self):
        """A digit after a prime is the next quantity, no power: 6'2" """
        tests = {
            "He was a 6'2\", 230-pound linebacker.": [
                (6, "6'"),
                (2, '2"'),
                (230, "230-pound"),
            ],
            "He is 6′2″ tall": [(6, "6′"), (2, "2″")],
            "I'm 6'3\" and tall": [(6, "6'"), (3, '3"')],
            "at 30°31'3\" east": [(30, "30°"), (31, "31'"), (3, '3"')],
            # the possessive split off by a tokenizer opens no quotation
            # ending at the prime
            "Weddell 's farthest south was 74 ° 15 ' .": [(74, "74 °"), (15, "15 '")],
        }
        for text, expected in tests.items():
            with self.subTest(text=text):
                quantities = p.parse(text)
                self.assertEqual([(q.value, q.surface) for q in quantities], expected)

    def test_split_range(self):
        test_data = {
            "1-2": {"separator": "-", "expected": ["1", "2"]},
            "1 - 2": {"separator": "-", "expected": ["1", "2"]},
            "-1 - 2": {"separator": "-", "expected": ["-1", "2"]},
            "1 - -2": {"separator": "-", "expected": ["1", "-2"]},
            "-1--2": {"separator": "-", "expected": ["-1", "-2"]},
            "1-2-3": {"separator": "-", "expected": ["1", "2", "3"]},
            "-1--2--3": {"separator": "-", "expected": ["-1", "-2", "-3"]},
            "1—2": {"separator": "—", "expected": ["1", "2"]},
            "-1—2": {"separator": "—", "expected": ["-1", "2"]},
            "1—-2": {"separator": "—", "expected": ["1", "-2"]},
        }

        for test, values in test_data.items():
            separator = values["separator"]
            expected = values["expected"]
            values = p.split_range(test, separator)
            self.assertEqual(values, expected)

    def test_between_ranges_keep_the_original_text(self):
        for text in (
            "Between five and six kilograms",
            "BETWEEN 5 kg AND 6 kg",
            "between just under 5 and 6 kg",
            "between approx. 5 and 6 kg",
        ):
            with self.subTest(text=text):
                (quantity,) = p.parse(text)
                self.assertEqual((quantity.value, quantity.uncertainty), (5.5, 0.5))
                self.assertEqual(quantity.unit.name, "kilogram")
                self.assertEqual(quantity.surface, text)
                self.assertEqual(quantity.span, (0, len(text)))

    def test_between_in_another_phrase_does_not_merge_measurements(self):
        for text in (
            "The gaps between shelves were 5 and 6 cm, respectively.",
            "The gaps between shelves are 5 and 6 cm.",
            "The in-between values 5 and 6 cm, respectively, were selected.",
            "The in‑between values 5 and 6 cm, respectively, were selected.",
            "Put a book between them. 5 and 6 cm are the sizes.",
        ):
            with self.subTest(text=text):
                lengths = p.parse(text)
                self.assertEqual([q.unit.name for q in lengths], ["centimetre"] * 2)
                self.assertEqual(
                    [(q.value, q.uncertainty, q.surface) for q in lengths],
                    [(5, None, "5"), (6, None, "6 cm")],
                )
                for quantity in lengths:
                    self.assertEqual(text[slice(*quantity.span)], quantity.surface)

    def test_qualified_ranges_can_be_listed_respectively(self):
        text = (
            "The limits range between about 1 and 2 kg "
            "and between about 3 and 4 kg, respectively."
        )
        first, second = p.parse(text)
        self.assertEqual((first.value, first.uncertainty), (1.5, 0.5))
        self.assertEqual((second.value, second.uncertainty), (3.5, 0.5))

    def test_between_after_opening_punctuation(self):
        for prefix in ("Notes (", "Notes—"):
            with self.subTest(prefix=prefix):
                phrase = "Between 5 and 6 kg"
                (quantity,) = p.parse(prefix + phrase)
                self.assertEqual((quantity.value, quantity.uncertainty), (5.5, 0.5))
                self.assertEqual(quantity.surface, phrase)
                self.assertEqual(quantity.span, (len(prefix), len(prefix + phrase)))
