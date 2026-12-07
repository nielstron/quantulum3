#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod: Language specific regexes
"""

UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]

TENS = [
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]

SCALES = ["hundred", "thousand", "million", "billion", "trillion"]

DECIMALS = {
    "half": 0.5,
    "third": 1 / 3,
    "fourth": 0.25,
    "quarter": 0.25,
    "fifth": 0.2,
    "sixth": 1 / 6,
    "seventh": 1 / 7,
    "eighth": 1 / 8,
    "ninth": 1 / 9,
}

MISCNUM = {"&": (1, 0), "and": (1, 0), "a": (1, 1), "an": (1, 1)}

###############################################################################

SUFFIXES = {"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}

MULTIPLICATION_OPERATORS = {" times "}

DIVISION_OPERATORS = {" per ", " a "}

NEGATIVES = {"minus", "negative"}

GROUPING_OPERATORS = {",", " "}
DECIMAL_OPERATORS = {"."}

DIGIT_WORDS = {word: str(digit) for digit, word in enumerate(UNITS[:10])}
DIGIT_WORDS["oh"] = "0"
POINT_FRACTION = r"\bpoint(?:[ \t]+(?:%s)\b)+" % "|".join(DIGIT_WORDS)
NUMBER_WORD = r"(?:\b(?:%s)[ \t]+%s|{numberwords_regex})" % (
    "|".join(UNITS + TENS[2:] + SCALES),
    POINT_FRACTION,
)

# Pattern for extracting word based numbers
TEXT_PATTERN = rf"""            # Pattern for extracting mixed digit-spelled num
    (?:
        {{number_lookbehind}}    # avoid "Area51"
        {{number_pattern_no_groups}}
    )?
    [, ]?{NUMBER_WORD}
    (?:[, -]*{NUMBER_WORD})*
    (?!\s?{{number_pattern_no_groups}}) # Disallow being followed by only a
                                      # number
"""

RANGES = {"to"}  # "and" in "between X and" will be converted to "to".
UNCERTAINTIES = {"plus minus", "plus or minus"}

CONJUNCTIONS = {"and", "or", "but"}

POWERS = {"squared": 2, "cubed": 3}
# Exponents of units are single digits up to 5 ("m2", "s-1", "m^4", "m²"), so
# "R200" or "$5" after a number are no powers
EXPONENTS_REGEX = (
    r"(?:(?:\^?\-?[1-5¹²³⁴⁵](?![0-9{{superscripts}}]))?(?:\ (?:{powers}))?)".format(
        powers="|".join(POWERS.keys())
    )
)
