import unittest

from quantulum3 import load, parser

from ..parser import extract_spellout_values

TEST_CASES = [
    ("one hundred and five", ["105.0"]),
    ("a million", ["1000000.0"]),
    ("a million and one", ["1000001.0"]),
    ("million", ["1000000.0"]),
    ("million and one", ["1000001.0"]),
    ("one hundred million", ["100000000.0"]),
    ("one hundred and five million", ["105000000.0"]),
    ("half", ["0.5"]),
    ("two and a half", ["2.5"]),
    ("minus two and three quarters", ["-2.75"]),
    ("one two quarters", ["1.0", "0.5"]),
    ("one and two halves", ["1.0", "1.0"]),
    ("one point two and one half", ["1.2", "0.5"]),
    ("between one and one half", ["1.0", "0.5"]),
    ("two and a half million", ["2500000.0"]),
    ("twenty six million and seventy two hundred", ["26007200.0"]),
    ("twenty", ["20.0"]),
    ("zero", ["0.0"]),
    ("zero point five", ["0.5"]),
    ("zero point zero million", ["0.0"]),
    ("minus twenty one point zero five", ["-21.05"]),
    ("two point oh five million", ["2050000.0"]),
    ("one point five and two point six", ["1.5", "2.6"]),
    ("ONE POINT FIVE AND TWO POINT SIX", ["1.5", "2.6"]),
    ("One Point Five, Two Point Six", ["1.5", "2.6"]),
    ("at this point five people left", ["5.0"]),
    ("several hundred years", []),
    ("Zero is a small number.", ["0.0", "1.0"]),
    ("a million and a half", ["1000000.5"]),
    ("one and a half million", ["1500000.0"]),
    ("two hundred fifty thousand and twenty two", ["250022.0"]),
    ("ninety nine", ["99.0"]),
    ("two thousand six hundred forty five", ["2645.0"]),
    ("seven million five hundred twenty thousand", ["7520000.0"]),
    ## number splitting
    ("twenty thirty fifty hundred", ["20.0", "30.0", "5000.0"]),
    ("one, two, three", ["1.0", "2.0", "3.0"]),
    ("one, two and three", ["1.0", "2.0", "3.0"]),
    ("one and two and three", ["1.0", "2.0", "3.0"]),
    ("one two and three", ["1.0", "2.0", "3.0"]),
    ("twenty five and thirty six", ["25.0", "36.0"]),
    ("twenty five thirty six one hundred", ["25.0", "36.0", "100.0"]),
    ("hundred and five hundred and six", ["105.0", "106.0"]),  # this is ambiguous..
    ("hundred and five twenty two", ["105.0", "22.0"]),
    ("hundred and five twenty two million", ["105.0", "22000000.0"]),
    ## negatives
    ("minus ten", ["-10.0"]),
    ("minus a million and a half", ["-1000000.5"]),
    ("negative million and a half", ["-1000000.5"]),
    ## negative splitting
    ("minus twenty five and thirty six", ["-25.0", "36.0"]),
    ("twenty five and minus thirty six", ["25.0", "-36.0"]),
    ("negative twenty five and minus thirty six", ["-25.0", "-36.0"]),
]


class ExtractSpellout(unittest.TestCase):
    def test_spoken_mixed_fraction(self):
        for surface in ("one and one half miles", "one and one-half miles"):
            with self.subTest(surface=surface):
                (quantity,) = parser.parse(surface + " east")
                self.assertEqual(quantity.value, 1.5)
                self.assertEqual(quantity.unit.name, "mile")
                self.assertEqual(quantity.surface, surface)
                self.assertEqual(quantity.span, (0, len(surface)))

    def test_spoken_decimal_list(self):
        text = "Measurement values were one point five, two point six, and three point seven volts."
        quantities = parser.parse(text)
        self.assertEqual(
            [(q.value, q.surface, q.span) for q in quantities],
            [
                (1.5, "one point five", (24, 38)),
                (2.6, "two point six", (40, 53)),
                (3.7, "three point seven volts", (59, 82)),
            ],
        )

    def test_spoken_decimal_with_unit(self):
        text = "The jar holds zero point five litres."
        (quantity,) = parser.parse(text)
        self.assertEqual(quantity.value, 0.5)
        self.assertEqual(quantity.unit.name, "litre")
        self.assertEqual(quantity.surface, "zero point five litres")
        self.assertEqual(quantity.span, (14, 36))

    def test_number_words_of_unit_names(self):
        """Number words in the name of a unit after a bare number are the unit"""
        for text, expected in (
            ("80 per ten thousand", [(80, "basis point", "80 per ten thousand")]),
            (
                "eighty per ten thousand people",
                [(80, "basis point", "eighty per ten thousand")],
            ),
            (
                "420 parts per million",
                [(420, "parts-per-million", "420 parts per million")],
            ),
            (
                "Five Parts Per Billion",
                [(5, "parts-per-billion", "Five Parts Per Billion")],
            ),
            (
                "5-10 parts per million",
                [(7.5, "parts-per-million", "5-10 parts per million")],
            ),
            (
                "1.5 million parts per million",
                [(1.5e6, "parts-per-million", "1.5 million parts per million")],
            ),
            (
                "The level is five parts per million",
                [(5, "parts-per-million", "five parts per million")],
            ),
            (
                "It rose to twenty-five parts per million today",
                [(25, "parts-per-million", "twenty-five parts per million")],
            ),
            (
                "It is two and a half parts per million",
                [(2.5, "parts-per-million", "two and a half parts per million")],
            ),
            (
                "The fee is eighty per ten thousand",
                [(80, "basis point", "eighty per ten thousand")],
            ),
            ("2 long hundred", [(2, "long hundred", "2 long hundred")]),
            ("4 groups of twelve", [(4, "dozen", "4 groups of twelve")]),
            (
                "5 parts per million and two metres",
                [
                    (5, "parts-per-million", "5 parts per million"),
                    (2, "metre", "two metres"),
                ],
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    [(q.value, q.unit.name, q.surface) for q in parser.parse(text)],
                    expected,
                )

    def test_number_words_outside_unit_names(self):
        """Other number words stay numbers, also after "per" """
        for text, expected in (
            ("80 per hundred thousand", [80, 1e5]),
            ("80 per ten million", [80, 1e7]),
            ("5 kg per ten thousand people", [5, 1e4]),
            ("5 km2 per ten thousand people", [5, 1e4]),
            ("$5 per ten thousand users", [5, 1e4]),
            ("USD 5 per ten thousand users", [5, 1e4]),
            ("$5 million per ten thousand users", [5e6, 1e4]),
            ("It costs $5 million per ten thousand users", [5e6, 1e4]),
            ("They use five kg per ten thousand people", [5, 1e4]),
            ("3 in ten thousand", [3, 1e4]),
            ("It was five\nparts per million", [5, 1e6]),
            ("per ten thousand people", [1e4]),
            ("ten thousand people", [1e4]),
        ):
            with self.subTest(text=text):
                self.assertEqual([q.value for q in parser.parse(text)], expected)

    def test_number_words_of_custom_units(self):
        """The names come from the unit definitions, also of custom units"""
        load.add_custom_unit(
            name="per cent mille",
            surfaces=["per hundred thousand"],
            entity="dimensionless",
        )
        try:
            (quantity,) = parser.parse("80 per hundred thousand")
            self.assertEqual(
                (quantity.value, quantity.unit.name), (80, "per cent mille")
            )
        finally:
            load.remove_custom_unit("per cent mille")
        self.assertEqual(
            [q.value for q in parser.parse("80 per hundred thousand")], [80, 1e5]
        )

    def test_spellout_values(self, lang="en_US"):
        """Test extraction and conversion of spellout numbers from text"""
        self.assertEqual(lang, "en_US")
        for input, expected in TEST_CASES:
            with self.subTest(input=input):
                output = [v["new_surface"] for v in extract_spellout_values(input)]
                self.assertEqual(output, expected)


###############################################################################
if __name__ == "__main__":  # pragma: no cover
    unittest.main()
