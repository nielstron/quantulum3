# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` tests that the training and held-out data split C4 and
Reddit by document
"""

import hashlib
import json
import os
import unittest

TOPDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
USAGE = os.path.join(TOPDIR, "quantulum3", "_lang", "en_US", "train", "usage.json")
REAL = os.path.join(TOPDIR, "data", "test", "real_sentences.json")


def side(corpus, doc):
    """
    The side of a C4 document or Reddit post: "test" for a fifth of the
    documents, by the sha1 of "corpus:doc id", else "train"
    """
    digest = hashlib.sha1("{}:{}".format(corpus, doc).encode()).hexdigest()
    return "test" if int(digest, 16) % 5 == 0 else "train"


class DataSplitTest(unittest.TestCase):
    def test_c4_reddit_split_by_document(self):
        """
        Sentences with a "doc" are training data only from train documents and
        held-out data only from test documents, so that no document is in both
        """
        for path, expected in ((USAGE, "train"), (REAL, "test")):
            with open(path, encoding="utf-8") as file:
                entries = [x for x in json.load(file) if "doc" in x]
            self.assertTrue(entries)
            for x in entries:
                corpus = x["source"].rsplit("-", 1)[-1]
                self.assertEqual(side(corpus, x["doc"]), expected, x["text"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
