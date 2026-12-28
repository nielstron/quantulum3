#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` regex functions.
"""

import re
from collections import defaultdict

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
def compound_pairs(lang="en_US"):
    """
    Unit symbols written glued as a compound quantity, a larger and a smaller
    one of the same chain (load.compound_sizes), and the names of their units:
    ("h", "m") -> ("hour", "minute"). The symbols are the letter symbols of
    the loaded units (primes are handled apart: 6'2"), and in upper case if
    one has two letters or more: ("FT", "IN"), ("H", "MIN"), but no ("H",
    "S"), which is a formula ("2H2S").
    """
    units = load.units(lang)
    chains = defaultdict(list)
    for name, (chain, size) in units.compound_sizes.items():
        chains[chain].append((size, name))
    pairs = {}
    for chain in chains.values():
        symbols = [
            (name, [s for s in units.names[name].symbols if s.isalpha()])
            for _, name in sorted(chain, reverse=True)
        ]
        # the unit of a symbol in upper case: the only unit with it, or the
        # only one writing it in lower case ("MM" are millimetres, not
        # megametres)
        owners, lower = defaultdict(set), defaultdict(set)
        for name, unit_symbols in symbols:
            for symbol in unit_symbols:
                owners[symbol.upper()].add(name)
                if symbol.islower():
                    lower[symbol.upper()].add(name)
        upper = {
            symbol: min(names if len(names) == 1 else lower[symbol])
            for symbol, names in owners.items()
            if len(names) == 1 or len(lower[symbol]) == 1
        }
        for index, (large, large_symbols) in enumerate(symbols):
            for small, small_symbols in symbols[index + 1 :]:
                for large_symbol in large_symbols:
                    for small_symbol in small_symbols:
                        pairs[large_symbol, small_symbol] = (large, small)
                        key = large_symbol.upper(), small_symbol.upper()
                        if len("".join(key)) > 2 and (
                            upper.get(key[0]),
                            upper.get(key[1]),
                        ) == (large, small):
                            pairs[key] = (large, small)
    return pairs


@cached
def prime_symbols(lang="en_US"):
    """
    The symbols of a prime and a double prime, of the units written with ′ and
    with ″: ("'′", "\"″”"), 6'2", 31′ 3″
    """
    units = load.units(lang).names.values()
    return tuple(
        "".join(
            sorted(
                {
                    symbol
                    for unit in units
                    if prime in unit.symbols
                    for symbol in unit.symbols
                    if len(symbol) == 1 and not symbol.isalnum()
                }
            )
        )
        for prime in "′″"
    )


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


def money_scales(lang="en_US"):
    return {**_get_regex(lang).MONEY_SCALES, **_get_regex(lang).GLUED_MONEY_SCALES}


@cached
def money_scale_regex(lang="en_US", rand=False):
    """
    Regex of a scale right after a currency amount: "m" in "$5m", " bn" in
    "$2.5 bn". Only words of two letters or more may follow a space, and not
    the glued-only ones ("$5mil").
    rand: only the scales after a bare "R" ("R2m", "R1.5bn").
    """
    regex = _get_regex(lang)
    glued = regex.RAND_SCALES if rand else money_scales(lang)
    spaced = regex.RAND_SCALES if rand else regex.MONEY_SCALES
    return r"(?-i:(?:%s)|\ (?:%s))(?!\w)" % (
        "|".join(re.escape(s) for s in sorted(glued, key=len, reverse=True)),
        "|".join(
            re.escape(s) for s in sorted(spaced, key=len, reverse=True) if len(s) > 1
        ),
    )


UNICODE_SUPERSCRIPTS = "¹²³⁴⁵⁶⁷⁸⁹⁰"
# str.translate table: superscript digits and signs to digits and signs
SUPERSCRIPT_DIGITS = str.maketrans(UNICODE_SUPERSCRIPTS + "⁺⁻", "1234567890+-")


def unicode_superscript_regex():
    return re.escape(UNICODE_SUPERSCRIPTS)


UNICODE_FRACTIONS = {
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


def unicode_fractions_regex():
    return re.escape("".join(UNICODE_FRACTIONS))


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
def indian_grouping_operators_regex(lang="en_US"):
    return "".join(_get_regex(lang).INDIAN_GROUPING_OPERATORS)


@cached
def digit_groups_regex(lang="en_US", thousands=None):
    """
    Regex of the digit groups of a whole number after its first digits, maybe
    none: in threes ("1,234,567", "1 234 567") or, in India, in twos before
    the last three, after at most two first digits ("12,34,567"). thousands:
    the operators before a group of three, by default the grouping operators.
    """
    indian = indian_grouping_operators_regex(lang)
    return r"(?:(?<!\d{3})(?:[%s]\d{2})+[%s]\d{3}|(?:[%s]\d{3})*)" % (
        indian,
        indian,
        thousands or grouping_operators_regex(lang),
    )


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
        {groups}                         #   allowed grouping
        (?{decimals}[{decimal_operators}]\d+)?    #   optional decimals
    )
    (?{scale}               # optional exponent
        (?:
            (?:                               #   multiplicative operators,
                \ ?(?:{multipliers})\ ?       #   spaced before a power of 10
                (?=10(?:\^|[⁺⁻{superscript}]))  #   ("1.5 x 10^4")
                |(?:{multipliers})
            )?
            (?{base}(E|e|\d+)\^?)    #   required exponent prefix
        |   \^                        #   or a power of the number: 10^4
        )
        (?{exponent}[+-]?\d+|[⁺⁻]?[{superscript}]+) # required exponent,
                                                    # normal or superscript
    )?
    (?{fraction}             # optional fraction
        \ \d+/\d+|\ ?[{unicode_fract}]|/\d+
    )?

"""


def _number_pattern(lang, groups):
    """NUM_PATTERN with named groups (P<number>, ...) or without (:)"""
    names = ("number", "decimals", "scale", "base", "exponent", "fraction")
    return NUM_PATTERN.format(
        **{name: "P<%s>" % name if groups else ":" for name in names},
        groups=digit_groups_regex(lang),
        multipliers=multiplication_operators_regex(lang),
        superscript=unicode_superscript_regex(),
        unicode_fract=unicode_fractions_regex(),
        decimal_operators=decimal_operators_regex(lang),
    )


@cached
def number_pattern_no_groups(lang="en_US"):
    return _number_pattern(lang, groups=False)


@cached
def number_pattern_groups(lang="en_US"):
    return _number_pattern(lang, groups=True)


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
# opening hours ("Mo - Fr 9.00 - 18 Uhr", "Fr. 10-18") or days ("Fr. 9.-So.
# 11. Aug", "Fr. 12.–14. Juni") after it
FRIDAY = (
    r"(?!\ ?(?:\d{1,2}(?:[.:]\d{2})?\ ?(?:[-–]|bis\b|Uhr\b|h\b)"
    r"|\d{1,2}\.?\ ?(?:Jan|Feb|Mär|Mar|Apr|Ma[iy]|Jun|Jul|Aug|Sep|O[ck]t|Nov|De[zc])"
    r"|\d{1,2}\.(?:0?[1-9]|1[0-2])\."
    r"|\d{1,2}\.\ ?[-–]\ ?\d{1,2}\.))"
)
LETTER_CURRENCY_PREFIXES = [r"SFr\.?", r"Fr\.?" + FRIDAY]
# A bare "R" and a number is mostly a code (tire size "R15", refrigerant
# "R410", motorbike "R 1200"), so the rand needs an amount shaped like money
RAND_PREFIX = "R"
# Codes that are no currency before a single digit: "INR 3" (blood test)
SINGLE_DIGIT_EXCLUDED = {"INR"}
# Unit words that may follow a money amount ("USD 5 per kg", "USD 5 min. order")
NOT_UNIT_WORDS = {"per", "gross", "min", "mil", "count", "set", "pack", "piece"}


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
    cents, a scale or a whole amount ("USD 200", "USD 1 500", "USD 2.50",
    "USD 5k", "Fr. 5.-"), but not "CHF3", "INR 2.5", a leading zero ("Fr 09")
    or a time ("Fr 10:00").
    shaped: only thousands with commas, cents or a scale ("R1,500", "R12.50",
    "R1 234.50", "R2m", "R1.5 million", which is "R1500000.0" after the
    spelled-out numbers), not codes like "R4.05".
    """
    grouping = grouping_operators_regex(lang)
    decimal = decimal_operators_regex(lang)
    # Indian grouping: 1,00,000
    indian = r"\d{1,2}(?:[%s]\d{2})+[%s]\d{3}(?!\d)" % (
        (indian_grouping_operators_regex(lang),) * 2
    )
    if shaped:
        return (
            r"(?=\d{1,3}(?:[%s]\d{3})+(?!\d)|%s|\d{2,}[%s]\d{2}(?!\d)"
            r"|\d{1,3}(?:\ \d{3})+[%s]\d{2}(?!\d)|\d{4,}[%s]0(?!\d)"
            r"|\d+(?:[%s]\d+)?%s(?!\ ?[=<>≈]))"
            % (
                grouping.replace(" ", ""),
                indian,
                decimal,
                decimal,
                decimal,
                decimal,
                money_scale_regex(lang, rand=True),
            )
        )
    return (
        r"(?!0\d|\d{1,2}:\d)(?=\d{2}|\d{1,3}[%s]\d{3}(?!\d)|%s|\d+[%s]\d{2}(?!\d)"
        r"|\d+(?:[%s]\d+)?%s|\d+[%s]-(?!\w))"
        % (
            grouping,
            indian,
            decimal,
            decimal,
            money_scale_regex(lang),
            decimal + ",",
        )
    )


@cached
def _unit_words(lang="en_US"):
    """
    Words of non-currency units, of three letters or more or a common short
    unit, that do not follow a money amount ("months", "times", "kg")
    """
    units_ = load.units(lang)
    words = {
        symbol
        for symbol, units in list(units_.surfaces.items())
        + list(units_.symbols.items())
        if len(symbol) >= 3
        and symbol.isalpha()
        and all(unit.entity.name != "currency" for unit in units)
    }
    words = {w.lower() for w in words} - NOT_UNIT_WORDS
    words |= {"yr", "yrs", "hr", "hrs", "mo", "mos", "wk", "wks", "kg", "km", "mg"}
    return sorted(words, key=len, reverse=True)


@cached
def currency_prefix_regex(lang="en_US", space=True):
    """
    Regex of a currency symbol written before the amount: a sign ("$100",
    "US$100", "€ 100") or letters followed by a money amount ("USD 100",
    "Fr. 200", "R1,500"). With space=False, only symbols glued to the amount.
    """
    signs, letters = currency_prefixes(lang)
    # a currency code and a space take any amount ("USD 5"), but glued to a
    # single digit it is a formula or a name ("CHF3", "USD1"), and "INR 3" is
    # mostly the blood test
    codes = [s for s in letters if s.isalpha() and s not in SINGLE_DIGIT_EXCLUDED]
    # One digit and maybe one decimal ("USD 5", "CNY 7.2"), not the unit of the
    # number before ("€60.00 EUR 6 months"), a ratio ("USD 1:1"), a percentage
    # or a number with a unit after it (medical "CHF 6 months", "CAD 1-2 years")
    single = (
        r"|(?<!\d\ )(?:%s)\ (?=\d(?:[.]\d)?(?!\w|[.,:]\d|\ ?%%"
        r"|(?:-\d+)?[\ -](?i:%s)(?!\w)))"
        % ("|".join(codes), "|".join(_unit_words(lang)))
        if space
        else ""
    )
    space = r"\ ?" if space else ""
    # signs not in LaTeX math ("$2m$", "$2x+1$") or hex numbers ("#$3b");
    # letters not inside a code: "GSX-R1000", "E/R50", "Mo-Fr 10"
    return (
        r"(?<!\#)(?:%s)(?!\d[^\s$]*\w\$(?!\d))%s"
        r"|(?<![/.])(?<![a-zA-Z]-)(?-i:(?:%s)%s%s|%s%s%s%s)"
    ) % (
        "|".join(signs),
        space,
        "|".join(letters),
        space,
        money_amount_regex(lang),
        RAND_PREFIX,
        space,
        money_amount_regex(lang, shaped=True),
        single,
    )


def _european_number(name, thousands=False, kind=None):
    """
    Regex of a number in a European format, as group `name`: a decimal comma
    ("39,99", "1.234,56", "1 234,56"), apostrophes ("41'260", "50'312.78")
    or dots ("1.000.000", "7.000") between thousands. One group of thousands
    after a dot ("1.234") is a decimal in English, unless it is "000" or
    `thousands` (the currency is only written with dots between thousands).
    kind "dash": also a whole amount with a dash ("5,-", "1.234,-", "41'260.-"),
    but not the end of a range ("CHF 119-150.-");
    kind "comma": only amounts with a decimal comma ("12,50", "1 234,56").
    """
    if kind == "comma":
        return r"""(?P<{0}>
            [1-9]\d{{0,2}}(?P<{0}_sep>[.'’\ ])\d{{3}}(?:(?P={0}_sep)\d{{3}})*,\d{{1,2}}
            |\d+,\d{{1,2}}
        )(?!\d|[.,'’]\d)""".format(name)
    dash = r"""
        |(?<!-)[1-9]\d{{0,2}}(?P<{0}_dsep>[.'’\ ])\d{{3}}(?:(?P={0}_dsep)\d{{3}})*[.,][-–]
        |(?<!-)\d+[.,][-–]""".format(name)
    return r"""(?P<{0}>
        [1-9]\d{{0,2}}(?P<{0}_sep>[.'’\ ])\d{{3}}(?:(?P={0}_sep)\d{{3}})*,\d{{1,2}}
        |\d+,\d{{1,2}}
        |[1-9]\d{{0,2}}(?:['’]\d{{3}})+(?:\.\d{{1,2}})?
        |[1-9]\d{{0,2}}(?:\.\d{{3}}){{2,}}
        |[1-9]\d{{0,2}}\.{1}{2}
    )(?!\d|[.,'’]\d)""".format(
        name, r"\d{3}" if thousands else "000", dash if kind == "dash" else ""
    )


# Currency words that are no currency after a European amount: "1,5 mil" is
# 1500 in Portuguese and Spanish, "5,5 d." five and a half days
NOT_EUROPEAN_CURRENCIES = {"mil", "mils", "mill", "mills", "d."}
# Currencies whose amounts have dots only between thousands: "R$ 3.300" is
# 3300 reais (fuel prices in euros or dollars have three decimals, "€1.659")
DOT_THOUSANDS_BEFORE = [r"R\$", "(?-i:BRL)"]
DOT_THOUSANDS_AFTER = [r"R\$", "(?-i:BRL)", "reais", "reals?"]
# Words between the two numbers of a range ("€ 40.000 - 50.000")
RANGE_CONNECTIVES = ["-", "–", "—", "to", "and", "bis"]


@cached
def european_amount_regex(lang="en_US"):
    """
    Regex of a number in a European format next to a currency symbol ("€
    39,99", "€ -39,99", "39,99 €", "5,- €", "R$ 1.522,20", "CHF 41'260",
    "7.000 EUR"), as a group whose name ends in "before" (the symbol is before
    it) or "after". The English number pattern reads only a part of them ("€
    39" and 99). Groups "dot_before" and "dot_after" are amounts of currencies
    with dots between thousands only, "rand_before" amounts with a decimal
    comma after a bare "R" (else a code: "R1.000", "GSX-R1.000"). An amount
    with a dash after its symbol ("€ 2500,- € 3000,-") is in a "before" group.
    """
    units_ = load.units(lang)
    signs, letters = currency_prefixes(lang)
    after = {
        symbol
        for symbol, units in list(units_.symbols.items())
        + list(units_.surfaces.items())
        if any(unit.entity.name == "currency" for unit in units)
        and (len(symbol) > 1 or not symbol.isalpha())
    } - NOT_EUROPEAN_CURRENCIES
    return re.compile(
        r"""
        (?<!\w)(?:%s)\ ?[-−]?%s
        |(?<![\w.,'’])%s(?=\ ?(?:%s)(?!\w))
        |(?<!\w)(?:%s)\ ?[-−]?%s
        |(?<!\w)(?-i:%s)\ ?[-−]?%s
        |(?<!\w)(?-i:%s)\ ?%s
        |(?<![\w.,'’])%s(?=\ ?(?:%s)(?!\w))
        """
        % (
            "|".join(DOT_THOUSANDS_BEFORE),
            _european_number("dot_before", thousands=True),
            _european_number("dot_after", thousands=True),
            "|".join(DOT_THOUSANDS_AFTER),
            "|".join(signs),
            _european_number("before", kind="dash"),
            "|".join(letters),
            _european_number("letter_before", kind="dash"),
            RAND_PREFIX,
            _european_number("rand_before", kind="comma"),
            _european_number("after", kind="dash"),
            "|".join(re.escape(s) for s in sorted(after, key=len, reverse=True)),
        ),
        re.VERBOSE | re.IGNORECASE,
    )


@cached
def european_range_regex(lang="en_US", thousands=False, before=False):
    """
    Regex of the other number of a range whose first (before=False) or second
    (before=True) number is a European amount next to its currency symbol:
    "50.000" in "€ 40.000 - 50.000", "10,50" in "10,50 – 12,50 €". As group
    "number"; `thousands` if the amount has dots between thousands.
    """
    connective = r"\s*(?:%s)\s*" % "|".join(RANGE_CONNECTIVES)
    number = _european_number("number", thousands=thousands)
    if before:
        return re.compile(
            r"(?<![\w.,'’])%s%s\Z" % (number, connective), re.VERBOSE | re.IGNORECASE
        )
    return re.compile(connective + number, re.VERBOSE | re.IGNORECASE)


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
def compound_regex(lang="en_US"):
    """
    Regex of the point between two glued parts of a compound quantity (see
    compound_pairs), after a number and the larger unit symbol, before a
    number and the smaller one: "6ft|2in", "1h|30min", "3m|20cm", or in upper
    case ("6FT|2IN"). Not if the smaller unit has an exponent or another unit after
    it: "1.5m2s-1" are square metres per second, "5min30s/km" no compound.
    Only a third part ("1h30m15s") or the next amount of a range
    ("5ft6in-6ft2in") may follow it.
    """
    amount = r"\d*(?:\.\d+)?[^\W\d_]"
    end = r"(?![^\W\d]|[\^/⁺⁻%s]|-\d(?!%s)|\d(?!%s))" % (
        unicode_superscript_regex(),
        amount,
        amount,
    )
    # the smaller symbols after each set of larger ones: ("km", "m") ->
    # ["cm", "mm", ...]
    larger = defaultdict(set)
    for large, small in compound_pairs(lang):
        larger[small].add(large)
    smaller = defaultdict(list)
    for small, larges in larger.items():
        smaller[frozenset(larges)].append(small)
    # first, cheaply: between a letter and a number with a unit; then, in the
    # case of the symbols, a larger and a smaller symbol (lookbehinds of one
    # width each). Without loaded chain units (custom units) no point: (?!)
    # never matches
    return r"(?<=[^\W\d_])(?=\d+(?:\.\d+)?[^\W\d_]+%s)(?-i:%s)" % (
        end,
        "|".join(
            r"(?:%s)(?=\d+(?:\.\d+)?(?:%s)(?![^\W\d]))"
            % (_lookbehind(larges, r"\d%s"), _alternatives(smalls))
            for larges, smalls in smaller.items()
        )
        or "(?!)",
    )


def _alternatives(strings):
    """Regex of any of `strings`, the longest first"""
    return "|".join(re.escape(s) for s in sorted(strings, key=len, reverse=True))


def _lookbehind(strings, pattern="%s"):
    """
    Lookbehind for any of `strings` in `pattern`, one for each length (Python
    lookbehinds have a fixed width)
    """
    widths = defaultdict(list)
    for string in strings:
        widths[len(string)].append(string)
    return "|".join(
        r"(?<=%s)" % (pattern % "(?:%s)" % _alternatives(widths[width]))
        for width in sorted(widths)
    )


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

    # no exponent after the mark of a unit of a compound: 6'2", 51°4'30"
    marks = {
        symbol
        for name in units_.compound_sizes
        for symbol in units_.names[name].symbols
        if len(symbol) == 1 and not symbol.isalnum()
    }
    exponent = exponents_regex(lang).format(
        superscripts=unicode_superscript_regex(),
        marks=re.escape("".join(sorted(marks))),
    )
    # a digit after the larger unit of a compound is the next number: "6ft2in",
    # and a dash the start of a range: before a compound ("30min-1h30min") or,
    # after a part, an amount with a unit ("5ft6in-5ft8in", "1h30min-3h"), no
    # minute^-1 or inch^-5
    compound = compound_regex(lang)
    exponent = r"(?:(?!%s|-\d+(?:\.\d+)?[^\W\d_]+%s)%s%s)?" % (
        compound,
        compound,
        r"(?(part)(?!-\d+(?:\.\d+)?[^\W\d_]))",
        exponent,
    )

    all_ops = "|".join([r"{}".format(re.escape(i)) for i in op_keys])
    # symbols that only match in their case, and not glued to a letter before:
    # "10uF", but no "3 UF" and no p-um-pk-in in "3 pumpkin"
    all_units = "|".join(
        (r"(?-i:(?<![^\W\d_]){})" if i in units_.exact_symbols else r"{}").format(
            re.escape(i)
        )
        for i in unit_keys
    )
    # An amount with its currency symbol is no unit of the number before it:
    # "5 $5 bills", "$100 and $200" (not "100 a n d $^200")
    all_units = r"(?!(?:%s)[+-]?\.?\d)(?:%s)" % (
        currency_prefix_regex(lang, space=False),
        all_units,
    )

    # After a currency prefix, the amount only has a scale ("$3T", "$2.5bn")
    # and is only divided by units ("$5/h", "USD 2 per km"); a unit before and
    # after the amount ("$100 a", "R410A", "$ 5 $") is two things
    div_ops = sorted(division_operators(lang), key=len, reverse=True)
    div_ops_set = set(div_ops)
    # After a bare number, a spaced division operator (" per ") must not split
    # a non-reciprocal unit surface starting with it ("per cent", "per mil",
    # "per mill"), while reciprocal units ("per second") stay division.
    first_op_parts = []
    for op in op_keys:
        escaped = re.escape(op)
        if op in div_ops_set and op.startswith(" ") and op.strip():
            lead = op[1:].lower()
            lead_len = len(lead)
            suffixes = sorted(
                {
                    surface[lead_len:]
                    for surface, surface_units in units_.surfaces_lower.items()
                    if surface.startswith(lead)
                    and surface[lead_len:]
                    and any(
                        all(d["power"] > 0 for d in unit.dimensions)
                        for unit in surface_units
                    )
                }
            )
            if suffixes:
                escaped = r"%s(?!(?:%s)(?!\w))" % (escaped, _alternatives(suffixes))
        first_op_parts.append(escaped)
    first_ops = "|".join(first_op_parts)
    div_ops_regex = "|".join(re.escape(i) for i in div_ops)
    operator = r"(?(prefix)(?:%s)|(?:%s))" % (div_ops_regex, all_ops)
    first_operator = r"(?(prefix)(?:%s)|(?:%s))" % (div_ops_regex, first_ops)
    # nor divided by a spaced amount ("R$ 10 a R$ 20" is a range in Portuguese)
    amount = r"(?(prefix)(?!(?:%s)[+-]?\.?\d))" % currency_prefix_regex(lang)
    # (the operator looks ahead for a unit: its optional exponent would add
    # nothing but a copy of the compound regex)
    operators_units = ""
    for i in range(1, 5):
        operators_units += r"""
        (?:(?P<operator%d>%s(?=%s(%s)))?                 # Operator + Unit (%d)
           (?P<unit%d>(?(prefix)(?(operator%d)|(?!)))(?:%s)%s)?)""" % (
            i,
            first_operator if i == 1 else operator,
            amount,
            all_units,
            i,
            i,
            i,
            all_units,
            exponent,
        )

    # Parentheses often introduce labels ("2 (month/year)", "2 (Y/N)").
    # Only accept an explicit mass symbol per time or amount of substance
    # ("2 (g/day)", "28.9644 (g/mol)"), with unambiguous spellings.
    mass = _alternatives(
        s
        for s in units_.symbols
        if all(u.entity.name == "mass" for u in units_.candidates(s))
    )
    denominator = _alternatives(
        s
        for s in units_.symbols.keys() | units_.surfaces.keys()
        if all(
            u.entity.name in {"time", "amount of substance"}
            for u in units_.candidates(s)
        )
    )

    # Without a prefix, a number does not start inside a word ("Area51") or
    # right after a currency sign ("$5m" is no 5 metres)
    no_prefix = "(?<![a-zA-Z0-9+.-])" + "".join(
        "(?!%s)" % i for i in _after_symbol(currency_prefixes(lang)[0])
    )
    # With a prefix, the whole number is the amount: not "$2" of "$2.5bn"
    whole = r"(?!\d|[%s]\d|(?:[%s]\d{2})*[%s]\d{3}(?!\d))" % (
        decimal_operators_regex(lang),
        indian_grouping_operators_regex(lang),
        grouping_operators_regex(lang),
    )

    pattern = r"""
        (?:(?P<part>%s)                             # second part of a compound
        |(?:%s)(?=\d)                               # after a compound: "6in-6ft"
        |(?<!\w)                                    # "begin" of word
        (?P<prefix>%s)?                           # Currency: $100, USD 100
        (?(prefix)|%s))
        (?P<value>%s)                             # Number
        (?(prefix)%s(?P<money_scale>%s)?)         # Scale: $5m, $2.5 bn
        (?:(?P<ratio>[ ]+\((?=(?-i:%s)/(?-i:%s)\)))|-?)
        %s
        # Only standalone ratios. Don't take the first part of "(g/day)/kg".
        (?(ratio)\)(?=\s*(?:$|[.,;!?])))
        (?:%s|%s)                                   # "end" of word or compound
    """ % (
        compound,
        # the smaller unit of a compound and a dash, not any word: "xenon-135"
        # (first, cheaply: after a letter and a dash)
        r"(?<=[^\W\d_]-)(?:%s)"
        % (
            _lookbehind({small for _, small in compound_pairs(lang)}, r"\d%s-")
            or "(?!)"
        ),
        currency_prefix_regex(lang),
        no_prefix,
        range_pattern(lang),
        whole,
        money_scale_regex(lang),
        mass or "(?!)",
        denominator or "(?!)",
        operators_units,
        compound,
        # without a unit, an amount may be glued to the next word in web text
        # ("€5Add to cart"), and it takes no operator without a unit ("-$5 per
        # share")
        # a degree sign may be followed by a compass direction ("15°E") or the
        # minutes of a coordinate ("51°04′N"), and a foot or minute prime by
        # the inches or seconds (6'2", 31′3″)
        "".join(
            "(?(unit%d)(?:(?!\\w)|(?<=°)(?=(?-i:[NSEW])(?!\\w)|\\d)|(?<=[%s])(?=\\d))|"
            % (i, re.escape(prime_symbols(lang)[0]))
            for i in range(1, 5)
        )
        + r"(?(prefix)(?!\d)|(?!\w))"
        + ")" * 4
        + "".join(
            "(?(prefix)(?(operator%d)(?(unit%d)|(?!))))" % (i, i) for i in range(1, 5)
        ),
    )
    regex = re.compile(pattern, re.VERBOSE | re.IGNORECASE)

    return regex
