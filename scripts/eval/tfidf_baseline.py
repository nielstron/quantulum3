# -*- coding: utf-8 -*-
"""
The TF-IDF + SGD disambiguation classifier that quantulum3 used up to 0.10
(removed from the library in favour of the bge/potion backends), kept here
only as the evaluation baseline. Same preprocessing (snowball/Porter2
stemming, English stop words) and parameters as the removed
quantulum3.classifier.train_classifier.

Extra dependencies: `uv run --with scikit-learn --with snowballstemmer ...`
"""

import re
import string

import snowballstemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from quantulum3 import model_disambiguation as md

_STEMMER = snowballstemmer.stemmer("english")
_WORD_DIV = re.compile(r"[%s]" % re.escape(string.punctuation))
_NUMBERS = re.compile(r"[0-9]")


def clean_text(text):
    new_text = _WORD_DIV.sub(" ", text.lower())
    return " ".join(_STEMMER.stemWords([i for i in new_text.split() if not _NUMBERS.search(i)]))


def train(training_set):
    """training_set: list of {"text", "unit"} (quantulum's train/*.json format)."""
    target_names = sorted({ex["unit"] for ex in training_set})
    tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 1), stop_words="english")
    matrix = tfidf.fit_transform([clean_text(ex["text"]) for ex in training_set])
    clf = SGDClassifier(
        loss="log_loss", penalty="l2", tol=1e-3, alpha=0.0001, fit_intercept=True, random_state=0
    ).fit(matrix, [target_names.index(ex["unit"]) for ex in training_set])
    return {"tfidf_model": tfidf, "clf": clf, "target_names": target_names}


class TfidfBackend(md.Backend):
    """TF-IDF + SGD scoring restricted to the candidates (no quantity position)."""

    name = "tfidf"

    def __init__(self, obj):
        self.tfidf, self.clf, self.names = obj["tfidf_model"], obj["clf"], obj["target_names"]

    def choose(self, surface, text, candidates, span=None):
        proba = self.clf.predict_proba(self.tfidf.transform([clean_text(text)]))[0]
        scores = [proba[self.names.index(c.name)] if c.name in self.names else -1 for c in candidates]
        return max(range(len(candidates)), key=lambda i: scores[i])
