#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` unit and entity loading functions.
"""

import json
import os
import warnings
from builtins import open
from collections import defaultdict

import inflect

from ... import load
from . import lang

TOPDIR = os.path.dirname(__file__) or "."

PLURALS = inflect.engine()


###############################################################################
def pluralize(singular, count=None):
    return PLURALS.plural(singular, count)


def number_to_words(number):
    try:
        return PLURALS.number_to_words(number)
    except inflect.NumOutOfRangeError:
        return "{:g}".format(number)


###############################################################################
def build_common_words():
    # Read raw 4 letter file
    units_ = load.units(lang)
    path = os.path.join(TOPDIR, "common-units.txt")
    with open(path, "r", encoding="utf-8") as file:
        common_units = {line.strip() for line in file if not line.startswith("#")}
    path = os.path.join(TOPDIR, "common-words.txt")
    words = defaultdict(list)  # Collect words based on length
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.startswith("#"):
                continue
            line = line.rstrip()
            if (
                line not in units_.surfaces_lower
                and line not in units_.symbols
                and line not in common_units
            ):
                words[len(line)].append(line)
            plural = load.pluralize(line)
            if (
                plural not in units_.surfaces_all
                and plural not in units_.symbols
                and plural not in common_units
            ):
                words[len(plural)].append(plural)
    return words


###############################################################################
def load_common_words():
    path = os.path.join(TOPDIR, "common-words.json")
    dumped = {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            dumped = json.load(file)
    except FileNotFoundError:
        # a build artifact (git-ignored); without it common words such as
        # "and" or "pin" are parsed as units
        warnings.warn(
            "{} is missing, so common words are not filtered out of units. "
            "Build it with `python scripts/build.py`.".format(path),
            stacklevel=2,
        )

    words = defaultdict(list)  # Collect words based on length
    for length, word_list in dumped.items():
        words[int(length)] = word_list
    return words


COMMON_WORDS = load_common_words()
