# -*- coding: utf-8 -*-
"""
Tests for the model-based disambiguation backends (potion, bge) and for
passing the quantity position (span) from the parser to them.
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


class SpanTest(unittest.TestCase):
    def tearDown(self):
        md.set_backend("auto")
        load.clear_caches()

    def test_parser_passes_quantity_span(self):
        backend = RecordingBackend("minute of arc")
        md.set_backend(backend)
        text = "The meeting starts in 15 minutes and the Moon is 31 minutes across."
        quantities = p.parse(text)
        self.assertEqual([q.unit.name for q in quantities], ["minute of arc", "minute of arc"])
        spans = [call[3] for call in backend.calls if call[0] == "minutes"]
        self.assertEqual(len(spans), 2)
        # each call gets the original text and the span of its own quantity
        self.assertEqual(backend.calls[0][1], text)
        self.assertEqual([text[s:e] for s, e in spans], ["15 minutes", "31 minutes"])

    def test_backend_sees_normalized_text(self):
        # the parser substitutes spelled-out numbers ("ninety" -> "90.0");
        # the backends see exactly md.normalize(text), which training uses too
        backend = RecordingBackend("minute")
        md.set_backend(backend)
        text = "One orbit takes about ninety minutes, the next one 92 minutes."
        self.assertEqual([q.unit.name for q in p.parse(text)], ["minute", "minute"])
        calls = [c for c in backend.calls if c[0] == "minutes"]
        norm = md.normalize(text)[0]
        self.assertTrue(all(call[1] == norm for call in calls))
        self.assertEqual([norm[s:e] for _, _, _, (s, e) in calls], ["90.0 minutes", "92 minutes"])

    def test_raw_backend_sees_original_text(self):
        backend = RecordingBackend("minute")
        backend.text_mode = "raw"
        md.set_backend(backend)
        text = "One orbit takes about ninety minutes, the next one 92 minutes."
        p.parse(text)
        calls = [c for c in backend.calls if c[0] == "minutes"]
        self.assertTrue(all(call[1] == text for call in calls))
        self.assertEqual([text[s:e] for _, _, _, (s, e) in calls], ["ninety minutes", "92 minutes"])

    def test_normalize_maps_span(self):
        text = "It took ninety minutes and 3 hours."
        norm, span = md.normalize(text, (8, 22))
        self.assertEqual(norm[span[0] : span[1]], "90.0 minutes")
        norm, span = md.normalize(text, (27, 34))
        self.assertEqual(norm[span[0] : span[1]], "3 hours")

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
    def test_mark(self):
        text = "It takes 15 minutes."
        self.assertEqual(md.mark(text, (9, 19)), "It takes  [unused0] 15 minutes [unused1] .")
        self.assertEqual(md.mark(text, None), text)

    def test_window_keeps_quantity(self):
        text = "x" * 5000 + " 15 minutes " + "y" * 5000
        start = text.index("15 minutes")
        cut, span = md.window(text, (start, start + 10), "minutes", 700)
        self.assertEqual(cut[span[0] : span[1]], "15 minutes")
        self.assertLessEqual(len(cut), 700)

    def test_window_without_span(self):
        cut, span = md.window("a b c 3 kt", None, "kt", 100)
        self.assertEqual((cut, span), ("a b c 3 kt", None))


@unittest.skipUnless(md.PotionBackend.available(), "potion model not built")
class PotionTest(unittest.TestCase):
    def test_disambiguates(self):
        md.set_backend("potion")
        try:
            self.assertEqual(p.parse("Boil the eggs for 7 minutes.")[0].unit.name, "minute")
            self.assertEqual(p.parse("The ship cruised at 20 kt across the bay.")[0].unit.name, "knot")
        finally:
            md.set_backend("auto")


@unittest.skipUnless(md.BgeBackend.available(), "bge model not built")
class BgeTest(unittest.TestCase):
    def test_disambiguates(self):
        md.set_backend("bge")
        try:
            self.assertEqual(p.parse("Boil the eggs for 7 minutes.")[0].unit.name, "minute")
            self.assertEqual(p.parse("The ship cruised at 20 kt across the bay.")[0].unit.name, "knot")
        finally:
            md.set_backend("auto")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
