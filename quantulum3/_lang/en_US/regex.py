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
# Scales right after a currency amount ("$5m", "$2.5bn", "₹3 crore"); the ones
# of two letters or more may also follow a space ("$2.5 bn")
MONEY_SCALES = {
    **SUFFIXES,
    "m": 1e6,
    "mn": 1e6,
    "mln": 1e6,
    "MM": 1e6,
    "Mio": 1e6,
    "million": 1e6,
    "Million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "Bn": 1e9,
    "BN": 1e9,
    "Mrd": 1e9,
    "billion": 1e9,
    "Billion": 1e9,
    "tn": 1e12,
    "trn": 1e12,
    "trillion": 1e12,
    "Trillion": 1e12,
    "lakh": 1e5,
    "lakhs": 1e5,
    "Lakh": 1e5,
    "Lakhs": 1e5,
    "crore": 1e7,
    "crores": 1e7,
    "Crore": 1e7,
    "Crores": 1e7,
    "lakh crore": 1e12,
    "lakh crores": 1e12,
    "Lakh crore": 1e12,
    "Lakh Crore": 1e12,
}
# Scales only glued to the amount: "$5mil" is 5 million, but "R$ 2,5 mil" is
# 2500 in Portuguese, and "$5 mm" may be millimetres
GLUED_MONEY_SCALES = {"mil": 1e6, "bil": 1e9, "mm": 1e6}
# Scales after a bare rand "R", which are no codes ("R2m", "R1.5bn", "R3 bn")
RAND_SCALES = ["m", "mn", "bn", "tn"]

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

POWERS = {"squared": 2, "cubed": 3}
# Exponents of units are single digits up to 5 ("m2", "s-1", "m^4", "m²"), so
# "R200" or "$5" after a number are no powers. Nor is a digit after a prime:
# 6'2" is 6 feet 2 inches, 31'3" 31 minutes 3 seconds of arc
EXPONENTS_REGEX = (
    r"(?:(?:(?<!['′\"″”])\^?\-?[1-5¹²³⁴⁵](?![0-9{{superscripts}}]))?"
    r"(?:\ (?:{powers}))?)".format(powers="|".join(POWERS.keys()))
)

# Units of one compound quantity, written one after the other from the largest
# to the smallest ("6ft2in", "1 hour 30 minutes"), with their symbols and their
# size in the smallest unit of their chain: 6ft2in are 6 * 12 + 2 = 74 inches.
# Glued, the digit after the larger symbol is no exponent (6ft2in are no square
# foot inches). "m" is a minute after an hour or before seconds ("2h5m",
# "3m20s"), a metre after kilometres or before centimetres
COMPOUND_UNITS = [
    [
        ("day", ["d"], 86400),
        ("hour", ["h", "hr", "hrs"], 3600),
        ("minute", ["min", "mins", "m"], 60),
        ("second", ["s", "sec", "secs"], 1),
    ],
    [("yard", ["yd"], 36), ("foot", ["ft"], 12), ("inch", ["in"], 1)],
    [
        ("kilometre", ["km"], 1000000),
        ("metre", ["m"], 1000),
        ("centimetre", ["cm"], 10),
        ("millimetre", ["mm"], 1),
    ],
    [("stone", ["st"], 224), ("pound-mass", ["lb", "lbs"], 16), ("ounce", ["oz"], 1)],
    [("kilogram", ["kg"], 1000), ("gram", ["g"], 1)],
]
