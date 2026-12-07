#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` regex functions.
"""

import re

from . import language, load
from .load import cached


###############################################################################
@cached
def _get_regex(lang="en_US"):
    """
    Get regex module for given language
    :param lang:
    :return:
    """
    return language.get("regex", lang)


###############################################################################
def units(lang="en_US"):
    return _get_regex(lang).UNITS


def tens(lang="en_US"):
    return _get_regex(lang).TENS


def scales(lang="en_US"):
    return _get_regex(lang).SCALES


def decimals(lang="en_US"):
    return _get_regex(lang).DECIMALS


def miscnum(lang="en_US"):
    return _get_regex(lang).MISCNUM


def powers(lang="en_US"):
    return _get_regex(lang).POWERS


def negatives(lang="en_US"):
    return _get_regex(lang).NEGATIVES


def exponents_regex(lang="en_US"):
    return _get_regex(lang).EXPONENTS_REGEX


@cached
def ranges(lang="en_US"):
    ranges_ = {"-"}
    ranges_.update(_get_regex(lang).RANGES)
    return ranges_


@cached
def uncertainties(lang="en_US"):
    uncertainties_ = {r"\+/-", r"±"}
    uncertainties_.update(_get_regex(lang).UNCERTAINTIES)
    return uncertainties_


###############################################################################
@cached
def numberwords(lang="en_US"):
    """
    Convert number words to integers in a given text.
    """

    numwords = {}

    numwords.update(miscnum(lang))

    for word in negatives(lang):
        numwords[word] = (-1, 0)
    for idx, word in enumerate(units(lang)):
        numwords[word] = (1, idx)
    for idx, word in enumerate(tens(lang)):
        numwords[word] = (1, idx * 10)
    for idx, word in enumerate(scales(lang)):
        numwords[word] = (10 ** (idx * 3 or 2), 0)
    for word, factor in decimals(lang).items():
        numwords[word] = (factor, 0)
        numwords[load.pluralize(word, lang=lang)] = (factor, 0)

    return numwords


@cached
def numberwords_regex(lang="en_US"):
    all_numbers = r"|".join(
        r"((?<=\W)|^)%s((?=\W)|$)" % i for i in list(numberwords(lang).keys()) if i
    )
    return all_numbers


###############################################################################
def suffixes(lang="en_US"):
    return _get_regex(lang).SUFFIXES


def unicode_superscript():
    uni_super = {
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁰": "0",
    }
    return uni_super


def unicode_superscript_regex():
    return re.escape("".join(list(unicode_superscript().keys())))


def unicode_fractions():
    uni_frac = {
        "¼": "1/4",
        "½": "1/2",
        "¾": "3/4",
        "⅐": "1/7",
        "⅑": "1/9",
        "⅒": "1/10",
        "⅓": "1/3",
        "⅔": "2/3",
        "⅕": "1/5",
        "⅖": "2/5",
        "⅗": "3/5",
        "⅘": "4/5",
        "⅙": "1/6",
        "⅚": "5/6",
        "⅛": "1/8",
        "⅜": "3/8",
        "⅝": "5/8",
        "⅞": "7/8",
    }
    return uni_frac


def unicode_fractions_regex():
    return re.escape("".join(list(unicode_fractions().keys())))


@cached
def multiplication_operators(lang="en_US"):
    mul = {"*", " ", "·", "x"}
    mul.update(_get_regex(lang).MULTIPLICATION_OPERATORS)
    return mul


@cached
def multiplication_operators_regex(lang="en_US"):
    return r"|".join(r"%s" % re.escape(i) for i in multiplication_operators(lang))


@cached
def division_operators(lang="en_US"):
    div = {"/"}
    div.update(_get_regex(lang).DIVISION_OPERATORS)
    return div


@cached
def grouping_operators(lang="en_US"):
    grouping_ops = {" "}
    grouping_ops.update(_get_regex(lang).GROUPING_OPERATORS)
    return grouping_ops


def grouping_operators_regex(lang="en_US"):
    return "".join(grouping_operators(lang))


@cached
def decimal_operators(lang="en_US"):
    return _get_regex(lang).DECIMAL_OPERATORS


@cached
def decimal_operators_regex(lang="en_US"):
    return "".join(decimal_operators(lang))


@cached
def operators(lang="en_US"):
    ops = set()
    ops.update(multiplication_operators(lang))
    ops.update(division_operators(lang))
    return ops


# Pattern for extracting a digit-based number
NUM_PATTERN = r"""
    (?{number}              # required number
        [+-]?                  #   optional sign
        (\.?\d+|[{unicode_fract}])     #   required digits or unicode fraction
        (?:[{grouping}]\d{{3}})*         #   allowed grouping
        (?{decimals}[{decimal_operators}]\d+)?    #   optional decimals
    )
    (?{scale}               # optional exponent
        (?:{multipliers})?                #   multiplicative operators
        (?{base}(E|e|\d+)\^?)    #   required exponent prefix
        (?{exponent}[+-]?\d+|[{superscript}]) # required exponent, superscript
                                              # or normal
    )?
    (?{fraction}             # optional fraction
        \ \d+/\d+|\ ?[{unicode_fract}]|/\d+
    )?

"""


# Pattern for extracting a digit-based number
def number_pattern():
    return NUM_PATTERN


@cached
def number_pattern_no_groups(lang="en_US"):
    return NUM_PATTERN.format(
        number=":",
        decimals=":",
        scale=":",
        base=":",
        exponent=":",
        fraction=":",
        grouping=grouping_operators_regex(lang),
        multipliers=multiplication_operators_regex(lang),
        superscript=unicode_superscript_regex(),
        unicode_fract=unicode_fractions_regex(),
        decimal_operators=decimal_operators_regex(lang),
    )


@cached
def number_pattern_groups(lang="en_US"):
    return NUM_PATTERN.format(
        number="P<number>",
        decimals="P<decimals>",
        scale="P<scale>",
        base="P<base>",
        exponent="P<exponent>",
        fraction="P<fraction>",
        grouping=grouping_operators_regex(lang),
        multipliers=multiplication_operators_regex(lang),
        superscript=unicode_superscript_regex(),
        unicode_fract=unicode_fractions_regex(),
        decimal_operators=decimal_operators_regex(lang),
    )


@cached
def range_pattern(lang="en_US"):
    num_pattern_no_groups = number_pattern_no_groups(lang)
    return r"""                        # Pattern for a range of numbers

    (?:                                    # First number
        %s
    )
    (?:                                    # Second number
        \ ?(?:(?:-\ )?(?:%s|%s))\ ?  # Group for ranges or uncertainties
    %s)?

    """ % (
        num_pattern_no_groups,
        "|".join(ranges(lang)),
        "|".join(uncertainties(lang)),
        num_pattern_no_groups,
    )


@cached
def text_pattern_reg(lang="en_US"):
    txt_pattern = _get_regex(lang).TEXT_PATTERN.format(
        number_lookbehind=number_lookbehind(lang),
        number_pattern_no_groups=number_pattern_no_groups(lang),
        numberwords_regex=numberwords_regex(lang),
    )
    reg_txt = re.compile(txt_pattern, re.VERBOSE | re.IGNORECASE)
    return reg_txt


###############################################################################
# Currency symbols made of letters that are written before the amount, besides
# currency codes ("USD 100"). The other letter symbols (c, p, d., FS) only
# follow the amount: before it they would turn "C4" or "p5" into money.
# "Fr" is also the German Friday: no date ("Fr 21. Okt", "Fr 12.12.") or
# opening hours ("Mo - Fr 9.00 - 18 Uhr", "Fr. 10-18") after it
FRIDAY = (
    r"(?!\ ?(?:\d{1,2}(?:[.:]\d{2})?\ ?(?:[-–]|bis\b|Uhr\b|h\b)"
    r"|\d{1,2}\.?\ ?(?:Jan|Feb|Mär|Mar|Apr|Ma[iy]|Jun|Jul|Aug|Sep|O[ck]t|Nov|De[zc])"
    r"|\d{1,2}\.(?:0?[1-9]|1[0-2])\.))"
)
LETTER_CURRENCY_PREFIXES = [r"SFr\.?", r"Fr\.?" + FRIDAY]
# A bare "R" and a number is mostly a code (tire size "R15", refrigerant
# "R410", motorbike "R 1200"), so the rand needs an amount shaped like money
RAND_PREFIX = "R"


@cached
def currency_prefixes(lang="en_US"):
    """
    Currency symbols that can be written before the amount, as regexes:
    (signs, letters). Signs ("$", "US$", "€") may be followed by a space,
    letters ("USD", "Fr.") by a space and a money amount. Without the rand.
    """
    symbols = load.units(lang).prefix_symbols
    codes = {unit.currency_code for units in symbols.values() for unit in units}
    signs = [s for s in symbols if not re.search(r"[a-zA-Z0-9+.-]$", s)]
    letters = [re.escape(s) for s in symbols if s in codes] + LETTER_CURRENCY_PREFIXES
    return (
        [re.escape(s) for s in sorted(signs, key=len, reverse=True)],
        sorted(letters, key=len, reverse=True),
    )


@cached
def money_amount_regex(lang="en_US", shaped=False):
    """
    Lookahead for an amount that looks like money: two digits, digit grouping,
    cents or a suffix ("USD 200", "USD 1 500", "USD 2.50", "USD 5k"), but not
    "CHF3", "INR 2.5", a leading zero ("Fr 09") or a time ("Fr 10:00").
    shaped: only thousands with commas, cents or a scale ("R1,500", "R12.50",
    "R1.5 million", which is "R1500000.0" after the spelled-out numbers), not
    codes like "R4.05".
    """
    grouping = grouping_operators_regex(lang)
    decimal = decimal_operators_regex(lang)
    if shaped:
        return (
            r"(?=\d{1,3}(?:[%s]\d{3})+(?!\d)|\d{2,}[%s]\d{2}(?!\d)|\d{4,}[%s]0(?!\d))"
            % (
                grouping.replace(" ", ""),
                decimal,
                decimal,
            )
        )
    return (
        r"(?!0\d|\d{1,2}:\d)(?=\d{2}|\d{1,3}[%s]\d{3}(?!\d)|\d+[%s]\d{2}(?!\d)|\d+(?:[%s]\d+)?(?:%s)(?!\w))"
        % (
            grouping,
            decimal,
            decimal,
            "|".join(suffixes(lang)),
        )
    )


@cached
def currency_prefix_regex(lang="en_US", space=True):
    """
    Regex of a currency symbol written before the amount: a sign ("$100",
    "US$100", "€ 100") or letters followed by a money amount ("USD 100",
    "Fr. 200", "R1,500"). With space=False, only symbols glued to the amount.
    """
    signs, letters = currency_prefixes(lang)
    space = r"\ ?" if space else ""
    # letters not inside a code: "GSX-R1000", "E/R50", "Mo-Fr 10"
    return r"(?:%s)%s|(?<![/.])(?<![a-zA-Z]-)(?-i:(?:%s)%s%s|%s%s%s)" % (
        "|".join(signs),
        space,
        "|".join(letters),
        space,
        money_amount_regex(lang),
        RAND_PREFIX,
        space,
        money_amount_regex(lang, shaped=True),
    )


def _after_symbol(symbols):
    """
    Lookbehinds, one per width, for a position right after one of `symbols`
    (regexes of fixed width) that starts a word
    """
    by_length = {}
    for symbol in symbols:
        by_length.setdefault(len(re.sub(r"\\(.)", r"\1", symbol)), []).append(symbol)
    return [r"(?<=(?<!\w)(?:%s))" % "|".join(group) for group in by_length.values()]


@cached
def number_lookbehind(lang="en_US"):
    """
    Lookbehind for the start of a number: not inside a word ("Area51"), unless
    the word is a currency symbol written before the amount ("R200", "USD100").
    """
    letters = [s for s in currency_prefixes(lang)[1] if s.isalpha()] + [RAND_PREFIX]
    currency = "".join("|(?-i:%s)" % i for i in _after_symbol(letters))
    return r"(?:(?<![a-zA-Z0-9+.-])%s)" % currency


###############################################################################
@cached
def units_regex(lang="en_US"):
    """
    Build a compiled regex object. Groups of the extracted items, with 4
    repetitions, are:

        0: whole surface
        1: prefixed symbol
        2: numerical value
        3: first operator
        4: first unit
        5: second operator
        6: second unit
        7: third operator
        8: third unit
        9: fourth operator
        10: fourth unit

    Example, 'I want $20/h'

        0: $20/h
        1: $
        2: 20
        3: /
        4: h
        5: None
        6: None
        7: None
        8: None
        9: None
        10: None

    """

    units_ = load.units(lang)
    op_keys = sorted(list(operators(lang)), key=len, reverse=True)
    unit_keys = sorted(
        list(units_.surfaces.keys()) + list(units_.symbols.keys()),
        key=len,
        reverse=True,
    )

    exponent = exponents_regex(lang).format(superscripts=unicode_superscript_regex())

    all_ops = "|".join([r"{}".format(re.escape(i)) for i in op_keys])
    all_units = "|".join([r"{}".format(re.escape(i)) for i in unit_keys])
    # An amount with its currency symbol is no unit of the number before it:
    # "5 $5 bills", "$100 and $200" (not "100 a n d $^200")
    all_units = r"(?!(?:%s)[+-]?[.\d])(?:%s)" % (
        currency_prefix_regex(lang, space=False),
        all_units,
    )

    # After a currency prefix, the amount is only divided by units ("$5/h",
    # "R2 per km") or has a suffix ("$3T"); a unit before and after the
    # amount ("$100 a", "R410A", "$ 5 $") is two things
    div_ops = sorted(division_operators(lang), key=len, reverse=True)
    operator = r"(?(prefix)(?:%s)|(?:%s))" % (
        "|".join(re.escape(i) for i in div_ops),
        all_ops,
    )
    suffix = r"(?=(?-i:%s)(?!\w))" % "|".join(re.escape(i) for i in suffixes(lang))
    operators_units = ""
    for i in range(1, 5):
        operators_units += r"""
        (?:(?P<operator%d>%s(?=(%s)%s))?               # Operator + Unit (%d)
           (?P<unit%d>(?(prefix)(?(operator%d)|%s))(?:%s)%s)?)""" % (
            i,
            operator,
            all_units,
            exponent,
            i,
            i,
            i,
            suffix if i == 1 else "(?!)",
            all_units,
            exponent,
        )

    # Without a prefix, a number does not start inside a word ("Area51") or
    # right after a currency sign ("$5m" is no 5 metres)
    no_prefix = "(?<![a-zA-Z0-9+.-])" + "".join(
        "(?!%s)" % i for i in _after_symbol(currency_prefixes(lang)[0])
    )
    # With a prefix, the whole number is the amount: not "$2" of "$2.5bn"
    whole = r"(?!\d|[%s]\d|[%s]\d{3}(?!\d))" % (
        decimal_operators_regex(lang),
        grouping_operators_regex(lang),
    )

    pattern = r"""
        (?<!\w)                                     # "begin" of word
        (?P<prefix>%s)?                           # Currency: $100, USD 100
        (?(prefix)|%s)
        (?P<value>%s)                             # Number
        (?(prefix)%s)
        -?
        %s
        (?!\w)                                      # "end" of word
    """ % (
        currency_prefix_regex(lang),
        no_prefix,
        range_pattern(lang),
        whole,
        operators_units,
    )
    regex = re.compile(pattern, re.VERBOSE | re.IGNORECASE)

    return regex
