# -*- coding: utf-8 -*-
"""
Tests for the model-based disambiguation backend (potion) and for
passing the quantity position (span) from the parser to it.
"""

import unittest

from .. import load
from .. import model_disambiguation as md
from .. import parser as p


class RecordingBackend(md.Backend):
    """Picks the candidate named `pick` and records what it was given."""

    def __init__(self, pick):
        self.pick = pick
        self.calls = []

    def choose(self, surface, text, candidates, span=None):
        self.calls.append((surface, text, [c.name for c in candidates], span))
        names = [c.name for c in candidates]
        return names.index(self.pick) if self.pick in names else 0


class PrimeTest(unittest.TestCase):
    """
    Primes whose second amount can be inches are feet and inches, minutes and
    seconds or minutes and seconds of arc by the backend: 6'2" tall, a 2'10"
    deficit, a 31' 30" disk
    """

    DEFICIT = "He exited T2 with a 2'10\" deficit"

    def tearDown(self):
        md.set_backend("auto")

    @staticmethod
    def parse(text):
        return [(q.surface, q.value, q.unit.name) for q in p.parse(text)]

    def test_backend_decides(self):
        backend = RecordingBackend("second")
        md.set_backend(backend)
        self.assertEqual(self.parse(self.DEFICIT), [("2'10\"", 130, "second")])
        # the backend chooses the unit of the second amount for the whole pair
        self.assertIn(
            ('"', ["inch", "second", "second of arc"], "2'10\""),
            [(c[0], c[2], c[1][c[3][0] : c[3][1]]) for c in backend.calls],
        )
        md.set_backend(RecordingBackend("inch"))
        self.assertEqual(self.parse(self.DEFICIT), [("2'10\"", 34, "inch")])
        md.set_backend(RecordingBackend("second of arc"))
        self.assertEqual(self.parse(self.DEFICIT), [("2'10\"", 130, "second of arc")])

    def test_without_model_feet_and_inches(self):
        md.set_backend(None)
        self.assertEqual(self.parse(self.DEFICIT), [("2'10\"", 34, "inch")])

    def test_amount_that_cannot_be_inches(self):
        # 20 inches would be more than a foot: no inches to choose
        backend = RecordingBackend("inch")
        md.set_backend(backend)
        self.assertEqual(
            self.parse("He won with 3'20\" in hand"), [("3'20\"", 200, "second")]
        )
        self.assertIn(["second", "second of arc"], [c[2] for c in backend.calls])

    def test_range_bounds_alike(self):
        # 1'15" are seconds, so are the 1'9" of the range
        md.set_backend(None)
        quantity = p.parse("Lap times ranged from 1'9\" to 1'15\"")[0]
        self.assertEqual(
            (quantity.value, quantity.uncertainty, quantity.unit.name),
            (72, 3, "second"),
        )

    def test_part_before_tells_chain(self):
        md.set_backend(None)
        self.assertEqual(
            self.parse("It took 3 days 2' 5\""), [("3 days 2' 5\"", 259325, "second")]
        )
        self.assertEqual(
            self.parse("The rope is 1 yd 2' 3\" long"), [("1 yd 2' 3\"", 63, "inch")]
        )

    def test_after_degrees(self):
        # degrees, minutes and seconds of arc are one angle
        md.set_backend(None)
        for text, surface, value in (
            ("thence South 12 degrees 4' 7\" West", "12 degrees 4' 7\"", 43447),
            ("Latitude 40º 26' 6\" N", "40º 26' 6\"", 145566),
            ("The angle is 51°4'30\"", "51°4'30\"", 183870),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.parse(text), [(surface, value, "second of arc")])


class MinuteSymbolTest(unittest.TestCase):
    """
    "m" is a metre or a minute by the backend ("20m ago"), a minute before
    seconds ("19m 26s"), by the glued symbols of a compound whatever the
    backend ("3m20s", "3m20cm", "2h 5m")
    """

    def tearDown(self):
        md.set_backend("auto")

    def test_backend_decides(self):
        backend = RecordingBackend("minute")
        md.set_backend(backend)
        self.assertEqual(
            PrimeTest.parse("Phone got stolen 20m ago"), [("20m", 20, "minute")]
        )
        self.assertIn(("m", ["metre", "minute"]), [c[:3:2] for c in backend.calls])
        md.set_backend(RecordingBackend("metre"))
        self.assertEqual(PrimeTest.parse("a 12m tunnel"), [("12m", 12, "metre")])

    def test_spaced_minutes_and_seconds(self):
        text = "He finished the stage in 19m 26s"
        md.set_backend(RecordingBackend("minute"))
        self.assertEqual(PrimeTest.parse(text), [("19m 26s", 1166, "second")])
        md.set_backend(RecordingBackend("metre"))
        self.assertEqual(
            PrimeTest.parse(text), [("19m", 19, "metre"), ("26s", 26, "second")]
        )

    def test_glued_symbols_tell_the_unit(self):
        for pick in ("metre", "minute"):
            md.set_backend(RecordingBackend(pick))
            for text, expected in (
                ("It took 3m20s", [("3m20s", 200, "second")]),
                ("A 3m20cm pole", [("3m20cm", 320, "centimetre")]),
                ("It took 2h 5m", [("2h 5m", 125, "minute")]),
            ):
                with self.subTest(pick=pick, text=text):
                    self.assertEqual(PrimeTest.parse(text), expected)

    def test_metre_in_derived_units(self):
        md.set_backend(RecordingBackend("minute"))
        for text, expected in (
            ("The diffusivity is 1.5m2s-1", "square metre per second"),
            ("It weighs 3 kg/m3", "kilogram per cubic metre"),
            ("It dissipates 12 N m per revolution", "newton metre per turn"),
            ("A sheet current of 67 kA/m", "kiloampere per metre"),
            # a word cut from the unit leaves the backend's choice
            ("He waited 5 m and left", "minute"),
            ("It takes 20 m in total", "minute"),
        ):
            with self.subTest(text=text):
                self.assertEqual([q[2] for q in PrimeTest.parse(text)], [expected])


class ChainTest(unittest.TestCase):
    """
    After a quantity of a chain, a symbol of a smaller unit of the chain is
    that unit, whatever the backend chooses: "60 ° 25 ′" are minutes of arc,
    "6ft 8″" inches, "1 hour 30 minutes" minutes of time
    """

    def tearDown(self):
        md.set_backend("auto")

    def test_chain_of_the_quantity_before(self):
        for pick, text, expected in (
            (
                "minute",
                "It sank at 60 ° 25 ′ N",
                [("60 ° 25 ′", 3625, "minute of arc")],
            ),
            ("second", "A 6ft 8″ ceiling", [("6ft 8″", 80, "inch")]),
            (
                "minute of arc",
                "The run took 1 hour 30 minutes",
                [("1 hour 30 minutes", 90, "minute")],
            ),
        ):
            with self.subTest(text=text):
                md.set_backend(RecordingBackend(pick))
                self.assertEqual(PrimeTest.parse(text), expected)


class SpanTest(unittest.TestCase):
    def tearDown(self):
        md.set_backend("auto")
        load.clear_caches()

    def test_parser_passes_quantity_span(self):
        backend = RecordingBackend("minute of arc")
        md.set_backend(backend)
        text = "The meeting starts in 15 minutes and the Moon is 31 minutes across."
        quantities = p.parse(text)
        self.assertEqual(
            [q.unit.name for q in quantities], ["minute of arc", "minute of arc"]
        )
        spans = [call[3] for call in backend.calls if call[0] == "minutes"]
        self.assertEqual(len(spans), 2)
        # each call gets the original text and the span of its own quantity
        self.assertEqual(backend.calls[0][1], text)
        self.assertEqual([text[s:e] for s, e in spans], ["15 minutes", "31 minutes"])

    def test_backend_sees_original_text_and_span(self):
        # spelled-out numbers ("ninety") are mapped back to their original span
        backend = RecordingBackend("minute")
        md.set_backend(backend)
        text = "One orbit takes about ninety minutes, the next one 92 minutes."
        self.assertEqual([q.unit.name for q in p.parse(text)], ["minute", "minute"])
        calls = [c for c in backend.calls if c[0] == "minutes"]
        self.assertTrue(all(call[1] == text for call in calls))
        self.assertEqual(
            [text[s:e] for _, _, _, (s, e) in calls], ["ninety minutes", "92 minutes"]
        )

    def test_entity_gets_span(self):
        # entities are only disambiguated for unnamed unit combinations
        backend = RecordingBackend("concentration")
        md.set_backend(backend)
        quantities = p.parse("The salt content of this brine is 5.5 kg/cm³")
        self.assertEqual(quantities[0].unit.entity.name, "concentration")
        surface, text, names, span = [c for c in backend.calls if c[0] is None][0]
        self.assertEqual(names, ["concentration", "density"])
        self.assertEqual(text[span[0] : span[1]], "5.5 kg/cm³")

    def test_backend_none_uses_classifier(self):
        md.set_backend(None)
        self.assertIsNone(md.get_backend())

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            md.set_backend("llm")


class HelperTest(unittest.TestCase):
    def test_window_keeps_quantity(self):
        text = "x" * 5000 + " 15 minutes " + "y" * 5000
        start = text.index("15 minutes")
        cut, span = md.window(text, (start, start + 10), 700)
        self.assertEqual(cut[span[0] : span[1]], "15 minutes")
        self.assertLessEqual(len(cut), 700)

    def test_window_without_span(self):
        cut, span = md.window("a b c 3 kt", None, 100)
        self.assertEqual((cut, span), ("a b c 3 kt", None))


@unittest.skipUnless(md.PotionBackend.available(), "potion model not built")
class PotionTest(unittest.TestCase):
    def test_disambiguates(self):
        md.set_backend("potion")
        try:
            self.assertEqual(
                p.parse("Boil the eggs for 7 minutes.")[0].unit.name, "minute"
            )
            self.assertEqual(
                p.parse("The ship cruised at 20 kt across the bay.")[0].unit.name,
                "knot",
            )
        finally:
            md.set_backend("auto")

    def test_primes_feet_or_minutes(self):
        md.set_backend("potion")
        tests = {
            "The triathlete exited T2 with a 2'10\" deficit.": (130, "second"),
            "Her split for the first lap was 1'9\", a personal best.": (69, "second"),
            "The lead over the peloton is 1'10\" with 20 km to go.": (70, "second"),
            "A 6' 4\" shooting guard, he led the team in rebounds.": (76, "inch"),
            "He is 5'10\" tall.": (70, "inch"),
        }
        try:
            for text, expected in tests.items():
                with self.subTest(text=text):
                    quantity = p.parse(text)[0]
                    self.assertEqual((quantity.value, quantity.unit.name), expected)
        finally:
            md.set_backend("auto")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
