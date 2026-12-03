# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` classifier functions.
"""

import re
import string

try:
    import snowballstemmer
except ImportError:
    _STEMMER = None
else:
    # Snowball's "english" stemmer is the Porter2 algorithm
    _STEMMER = snowballstemmer.stemmer("english")

_WORD_DIV = re.compile(r"[%s]" % re.escape(string.punctuation))
_NUMBERS = re.compile(r"[0-9]")


###############################################################################
def clean_text(text):
    """
    Clean text for TFIDF
    """
    if _STEMMER is None:
        raise ImportError("Module snowballstemmer is not installed.")

    new_text = _WORD_DIV.sub(" ", text.lower())

    new_text = _STEMMER.stemWords(
        [i for i in new_text.split() if not _NUMBERS.search(i)]
    )

    new_text = " ".join(new_text)

    return new_text


###############################################################################
def stop_words():
    """
    Return the string, identifying stop word language for TFIDF vectorizer
    :return:
    """
    return "english"
