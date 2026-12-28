#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests.
"""

import unittest

from quantulum3 import model_disambiguation as md
from quantulum3 import parser as p


class RangeParse(unittest.TestCase):
    """Test suite for the functions in the parser module."""

    def test_parse_unit_power(self):
        """The power is cut from the unit text, and only the power"""
        self.assertEqual(p.parse_unit("sq in2", False), ("sq in", 2))
        self.assertEqual(p.parse_unit("in²", True), ("in", -2))
        self.assertEqual(p.parse_unit("cm-3", False), ("cm", -3))

    def test_prime_then_digits(self):
        """
        A digit after a prime is the next part of a compound quantity, no
        power: 6'2" are 74 inches, 30°31'3" 109863 seconds of arc
        """
        tests = {
            "He was a 6'2\", 230-pound linebacker.": [
                (74, "6'2\""),
                (230, "230-pound"),
            ],
            "He is 6′2″ tall": [(74, "6′2″")],
            "I'm 6'3\" and tall": [(75, "6'3\"")],
            "at 30°31'3\" east": [(109863, "30°31'3\"")],
            # the possessive split off by a tokenizer opens no quotation
            # ending at the prime
            "Weddell 's farthest south was 74 ° 15 ' .": [(4455, "74 ° 15 '")],
        }
        for text, expected in tests.items():
            with self.subTest(text=text):
                quantities = p.parse(text)
                self.assertEqual([(q.value, q.surface) for q in quantities], expected)

    def test_in_after_feet(self):
        """
        "in" right after an amount of feet is inches ("6 ft 2 in"), elsewhere
        the word: "0 ″ W in the town" is no watt inch
        """
        quantities = p.parse("He is 6 ft 2 in tall")
        self.assertEqual([(q.value, q.unit.name) for q in quantities], [(74, "inch")])
        # only after a plain number of feet: no "3 cm in"
        quantities = p.parse("The fence is 6 ft 3 cm in height")
        self.assertEqual([q.surface for q in quantities], ["6 ft", "3 cm"])
        quantities = p.parse("It lies at 33 ° 23 ′ 30 ″ N 112 ° 23 ′ 0 ″ W in the town")
        self.assertNotIn(" in", quantities[-1].surface)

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

    def test_spelled_out_one_starts_a_range(self):
        """A bare "one" is no quantity, but the first bound of a range is"""
        for text, expected in (
            (
                "I buy between one and two pounds cheese every week.",
                ("between one and two pounds", 1.5, 0.5, "pound-mass"),
            ),
            ("It takes one to two hours.", ("one to two hours", 1.5, 0.5, "hour")),
        ):
            with self.subTest(text=text):
                (q,) = p.parse(text)
                self.assertEqual(
                    (q.surface, q.value, q.uncertainty, q.unit.name), expected
                )

    def test_bare_one_outside_a_range_stays_dropped(self):
        for text, expected in (
            ("The difference between one and the other is 5 kg.", ["5 kg"]),
            ("I was torn between that one and one called Discourse.", []),
        ):
            with self.subTest(text=text):
                self.assertEqual([q.surface for q in p.parse(text)], expected)

    def test_ranges_are_spoken_between_their_bounds(self):
        for text, expected in (
            ("I buy between one and two kg.", "I buy between one and two kilograms."),
            ("It takes 3 to 4 hours.", "It takes between three and four hours."),
            (
                "It ranges from -5 to 5 °C.",
                "It ranges between minus five and five degrees celsius.",
            ),
            (
                "It is between 0.1 and 0.2 mm thick.",
                "It is between zero point one and zero point two millimetres thick.",
            ),
            (
                "It costs $100 to $200.",
                "It costs between one hundred and two hundred dollars.",
            ),
            (
                "It weighs 5 ± 0.5 kg.",
                "It weighs between four point five and five point five kilograms.",
            ),
            # all the written digits, but none of the float error
            (
                "It is 1234567890123 to 1234567890125 m away.",
                "It is between one trillion, two hundred thirty-four billion, "
                "five hundred sixty-seven million, eight hundred ninety thousand, "
                "one hundred twenty-three and one trillion, two hundred thirty-four "
                "billion, five hundred sixty-seven million, eight hundred ninety "
                "thousand, one hundred twenty-five metres away.",
            ),
            ("From 3 to 4 hours.", "Between three and four hours."),
            ("Between 5 and 6 kg.", "Between five and six kilograms."),
            (
                "It costs $350 to $680.",
                "It costs between three hundred fifty and six hundred eighty dollars.",
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(p.inline_parse_and_expand(text), expected)

    def test_whole_currency_amounts_are_spoken_without_cents(self):
        for text, expected in (
            ("It costs USD 200.", "It costs two hundred dollars."),
            ("It costs $100.00.", "It costs one hundred dollars."),
            ("It costs €5.", "It costs five euro."),
            (
                "It costs $1.1 million.",
                "It costs one million, one hundred thousand dollars.",
            ),
            ("It costs $2.50.", "It costs two dollars, fifty cents."),
        ):
            with self.subTest(text=text):
                self.assertEqual(p.inline_parse_and_expand(text), expected)

    def test_the_scale_of_the_upper_bound_scales_the_lower_one(self):
        for text, expected in (
            ("between 2 and 3 million people", ("between 2 and 3 million", 2.5e6, 5e5)),
            (
                "between two and three million",
                ("between two and three million", 2.5e6, 5e5),
            ),
            ("2 to 3 billion years", ("2 to 3 billion years", 2.5e9, 5e8)),
            ("2-3 million people", ("2-3 million", 2.5e6, 5e5)),
            ("2 - 3 million people", ("2 - 3 million", 2.5e6, 5e5)),
            ("2.5-3.5 thousand km", ("2.5-3.5 thousand km", 3000, 500)),
            ("50-60 thousand km", ("50-60 thousand km", 55000, 5000)),
            ("2,000-3,000 million", ("2,000-3,000 million", 2.5e9, 5e8)),
            ("2,000 to 3,000 million", ("2,000 to 3,000 million", 2.5e9, 5e8)),
            # the language's grouping operators: a space, too
            ("2 000-3 000 million", ("2 000-3 000 million", 2.5e9, 5e8)),
            ("2 000 to 3 000 million", ("2 000 to 3 000 million", 2.5e9, 5e8)),
            ("two to three hundred people", ("two to three hundred", 250, 50)),
            ("$2-3 million", ("$2-3 million", 2.5e6, 5e5)),
            ("between $2 and $3 million", ("between $2 and $3 million", 2.5e6, 5e5)),
            ("$5-10m a year", ("$5-10m a year", 7.5e6, 2.5e6)),
        ):
            with self.subTest(text=text):
                (q,) = p.parse(text)
                self.assertEqual((q.surface, q.value, q.uncertainty), expected)

    def test_a_lower_bound_of_no_scaled_range_keeps_its_value(self):
        for text, expected in (
            ("between 999 and 1 million people", [(500499.5, 499500.5)]),
            ("between two and three and four million", [(2.5, 0.5), (4e6, None)]),
            ("from 500 to 2 thousand km", [(1250, 750)]),
            # no range from a number to itself
            ("one to one hundred days", [(50.5, 49.5)]),
            ("from 1 to 1 million", [(500000.5, 499999.5)]),
            # no range with an em dash
            ("on Jan 10—83 million", [(10, None), (83e6, None)]),
        ):
            with self.subTest(text=text):
                quantities = p.parse(text)
                self.assertEqual(
                    [(q.value, q.uncertainty) for q in quantities], expected
                )

    def test_a_falling_scaled_range_is_read_like_an_unscaled_one(self):
        # a falling dash is no range (a score: "3-1"), a falling "between" is
        self.assertEqual(p.parse("252-201 million years ago"), [])
        (q,) = p.parse("between 745 and 735 million years")
        self.assertEqual((q.value, q.uncertainty), (740e6, 5e6))

    def test_a_suffix_scales_the_uncertainty_like_the_value(self):
        for text, expected in (
            ("2-3k miles", ("2-3k miles", 2500, 500)),
            ("5-10K dollars", ("5-10K dollars", 7500, 2500)),
        ):
            with self.subTest(text=text):
                (q,) = p.parse(text)
                self.assertEqual((q.surface, q.value, q.uncertainty), expected)

    def test_a_grouped_upper_bound_opens_a_spelled_range(self):
        # the upper bound is 1 000, not 1: "between one and one" is no range
        (q,) = p.parse("between one and 1 000 people")
        self.assertEqual((q.value, q.uncertainty), (500.5, 499.5))

    def test_per_cent_and_spaced_per_units(self):
        """
        "per cent", "per mil" and "per mill" parse as their dimensionless
        units after a bare number, without breaking division after a unit,
        currency prefixes, chained rates, reciprocal units or longer words.
        """
        for text, expected in (
            (
                "N2H4 hydrate, (80 per cent)",
                (80, "80 per cent", "percentage", "dimensionless", "Percentage"),
            ),
            (
                "80 Per Cent",
                (80, "80 Per Cent", "percentage", "dimensionless", "Percentage"),
            ),
            (
                "80 per cents",
                (80, "80 per cents", "percentage", "dimensionless", "Percentage"),
            ),
            (
                "80 per mil",
                (80, "80 per mil", "per mille", "dimensionless", "Per_mille"),
            ),
            (
                "80 per mill",
                (80, "80 per mill", "per mille", "dimensionless", "Per_mille"),
            ),
            (
                "80 per myriad",
                (80, "80 per myriad", "basis point", "dimensionless", "Basis_point"),
            ),
            (
                "80 per ten thousand",
                (
                    80,
                    "80 per ten thousand",
                    "basis point",
                    "dimensionless",
                    "Basis_point",
                ),
            ),
            (
                "80 per cent per year",
                (
                    80,
                    "80 per cent per year",
                    "percentage per year",
                    "instance frequency",
                    None,
                ),
            ),
            (
                "5 kWh per cent",
                (5, "5 kWh per cent", "kilowatt hour per cent", "unknown", None),
            ),
            (
                "$5 per cent",
                (5, "$5 per cent", "dollar per cent", "unknown", None),
            ),
            (
                "5 per second",
                (5, "5 per second", "inverse second", "frequency", "Inverse_second"),
            ),
            (
                "5 per second squared",
                (5, "5 per second squared", "per square second", "unknown", None),
            ),
            (
                "5 per mile",
                (5, "5 per mile", "per mile", "unknown", None),
            ),
            (
                "5 per millimetre",
                (5, "5 per millimetre", "per millimetre", "unknown", None),
            ),
            (
                "5 per centimetre",
                (5, "5 per centimetre", "per centimetre", "unknown", None),
            ),
        ):
            with self.subTest(text=text):
                (q,) = p.parse(text)
                self.assertEqual(
                    (q.value, q.surface, q.unit.name, q.unit.entity.name, q.unit.uri),
                    expected,
                )

        # Longer words starting with "cent" stay divided by century
        self.assertEqual(p.parse("seconds per century"), [])
        (q,) = p.parse("100 per century")
        self.assertEqual(
            (q.value, q.surface, q.unit.name), (100, "100 per century", "per century")
        )
        self.assertEqual(
            q.unit.dimensions,
            [{"base": "century", "power": -1, "surface": "century"}],
        )
        (q,) = p.parse("5 seconds per century")
        self.assertEqual((q.value, q.surface), (5, "5 seconds per century"))
        self.assertEqual(
            q.unit.dimensions[-1],
            {"base": "century", "power": -1, "surface": "century"},
        )

    def test_hydrate_parentheses_parse_per_cent(self):
        (quantity,) = p.parse("N2H4 hydrate, (80 per cent)")
        self.assertEqual(str(quantity), "eighty percentages")

    def test_per_ten_thousand_does_not_consume_following_quantity(self):
        quantities = p.parse("80 per ten thousand; three metres")
        self.assertEqual(
            [(q.value, q.unit.name) for q in quantities],
            [(80, "basis point"), (3, "metre")],
        )

    def test_per_ten_thousand_preserves_preceding_units_and_currencies(self):
        for numerator, value, unit_name, entity_name, subject in (
            ("5 kg", 5, "kilogram", "mass", "people"),
            ("$5", 5, "dollar", "currency", "users"),
            ("USD 5", 5, "united states dollar", "currency", "users"),
        ):
            text = f"{numerator} per ten thousand {subject}"
            with self.subTest(text=text):
                quantities = p.parse(text)
                self.assertEqual(len(quantities), 2)
                preceding, denominator = quantities
                self.assertEqual(
                    (preceding.value, preceding.surface), (value, numerator)
                )
                self.assertEqual(
                    (preceding.unit.name, preceding.unit.entity.name),
                    (unit_name, entity_name),
                )
                self.assertEqual(
                    (denominator.value, denominator.surface), (10000, "ten thousand")
                )
                self.assertEqual(denominator.unit.entity.name, "dimensionless")

    def test_spelled_eighty_per_ten_thousand_is_dimensionless(self):
        (quantity,) = p.parse("eighty per ten thousand")
        self.assertEqual(
            (quantity.value, quantity.surface, quantity.unit.name, quantity.unit.entity.name),
            (80, "eighty per ten thousand", "basis point", "dimensionless"),
        )


class CompoundParse(unittest.TestCase):
    """Compound quantities without a model backend, as in CI"""

    def setUp(self):
        md.set_backend(None)

    def tearDown(self):
        md.set_backend("auto")

    def test_spoken_in_parts(self):
        for text, expected in (
            ("He is 6ft2in tall.", "He is six feet two inches tall."),
            ("He is 6'2\" tall.", "He is six feet two inches tall."),
            ("It took 2h 5m.", "It took two hours five minutes."),
            (
                "It took 1h30min-2h15min.",
                "It took between ninety and one hundred thirty-five minutes.",
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(p.inline_parse_and_expand(text), expected)

    def test_spoken_parts_parse_back(self):
        quantity = p.parse("He is 6ft2in tall")[0]
        (spoken,) = p.parse(str(quantity))
        self.assertEqual((spoken.value, spoken.unit), (quantity.value, quantity.unit))
