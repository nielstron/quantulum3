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

# inflect gives "-oes" to the words in a consonant and "o" that it does not
# know ("centavoes"); these unit words take "-os", also in compounds ("mexican
# pesos", "statmhos")
O_PLURALS = ("centavo", "peso", "mho")

# unit words whose plural is the singular: "eleven stone", not "eleven stones";
# with a plural "s" they are the plain noun ("three stones" are no unit)
INVARIANT_PLURALS = ("stone",)


###############################################################################
def pluralize(singular, count=None):
    if singular.lower() in INVARIANT_PLURALS:
        return singular
    plural = PLURALS.plural(singular, count)
    if plural.endswith("oes") and singular.lower().endswith(O_PLURALS):
        return plural[:-2] + "s"
    return plural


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
    # a symbol of exact case only ("um") leaves the word ("uM")
    symbols = units_.symbols.keys() - units_.exact_symbols
    words = defaultdict(list)  # Collect words based on length
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.startswith("#"):
                continue
            line = line.rstrip()
            if (
                line not in units_.surfaces_lower
                and line not in symbols
                and line not in common_units
            ):
                words[len(line)].append(line)
            plural = load.pluralize(line)
            if (
                plural not in units_.surfaces_all
                and plural not in symbols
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


def load_all_common_words():
    """
    Every word of common-words.txt, lowercase, also those that are unit symbols
    ("at", "pa"), which build_common_words leaves out.
    """
    path = os.path.join(TOPDIR, "common-words.txt")
    with open(path, "r", encoding="utf-8") as file:
        return {line.strip().lower() for line in file if not line.startswith("#")}


ALL_COMMON_WORDS = load_all_common_words()
