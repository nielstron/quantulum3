#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` parser.
"""

import copy
import logging
import math
import re
from fractions import Fraction

from ... import classes as cls
from ... import disambiguate as dis
from ... import load, parser
from ... import regex as reg
from . import lang
from .load import ALL_COMMON_WORDS, COMMON_WORDS
from .regex import DIGIT_WORDS, POINT_FRACTION, SCALES

_LOGGER = logging.getLogger(__name__)
_POINT_TOKEN = rf"(?P<fraction>{POINT_FRACTION})"
# The digit grouping and decimal operators of the language that do not also
# separate words, as the space does: the marks within a number ("1,500.5")
NUMBER_MARKS = "".join(
    re.escape(op)
    for op in sorted(reg.grouping_operators(lang) | set(reg.decimal_operators(lang)))
    if not op.isspace()
)
# A number written in digits: "2,000.5", "2 000", "12,34,567", "3"
WRITTEN_NUMBER = r"\d+%s(?:[%s]\d+)?" % (
    reg.digit_groups_regex(lang),
    reg.decimal_operators_regex(lang),
)
# Not within another number or a word: not "34" of "12,34", "5" of "1.5" or
# "1" of "a1"
NOT_IN_NUMBER = r"(?<![\w%s])" % NUMBER_MARKS
# An amount in digits with the operators in either role: digit groups
# ("1,500", "1 500", "1,00,000", European "1.500"), then decimals ("1,500.50",
# European "1.500,50"), or only decimals (".5")
AMOUNT = r"(?:\d+%s(?:[%s]\d+)?|[%s]\d+)" % (
    reg.digit_groups_regex(
        lang,
        thousands="".join(
            re.escape(op)
            for op in sorted(
                reg.grouping_operators(lang) | set(reg.decimal_operators(lang))
            )
        ),
    ),
    NUMBER_MARKS,
    NUMBER_MARKS,
)
# The grouping operators of a comma list ("1,4,9"): not the space, which also
# separates words
LIST_OPERATORS = "".join(
    re.escape(op) for op in sorted(reg.grouping_operators(lang)) if not op.isspace()
)
# Numbers joined by them without spaces: a list, or one number in digit groups
NUMBER_RUN = re.compile(
    r"(?<!\d)(?<!\d[%s])\d+(?:[%s]\d+)+(?!\d|[%s]\d)" % ((LIST_OPERATORS,) * 3)
)
# A whole number with an ordinal suffix: 1st, 22nd, 101st, 4th, 11th, 112th,
# also with thousands separators (3,000th) and misspelt (203th). Not 11st
# or 4.1st (stone), which only contain "1st".
ORDINAL = r"(?<![\d%s])(?:(?:\d*[02-9])?(?:1st|2nd|3rd)|\d+%sth)\b" % (
    NUMBER_MARKS,
    reg.digit_groups_regex(lang),
)
# The hour of a time of day, also a range of them: 5, 11.30, 1-5, 10 to 11
HOURS = r"\d{1,2}(?:[.:]\d\d)?(?:\s*(?:-|–|to)\s*\d{1,2}(?:[.:]\d\d)?)?"
# Common words that are lowercase symbols of a unit rarely meant after a
# number: "in" is no inch, "my" no megayear, "at" no ampere-turn ("nine at
# halftime")
WORD_NOT_UNIT = {"in": "inch", "my": "megayear", "at": "ampere-turn"}
# A division operator as a whole word: "/", "per" and "a" (not the a of Pa)
DIVISION = "|".join(
    re.escape(op) if op == "/" else r"\b%s\b" % re.escape(op.strip())
    for op in sorted(reg.division_operators(lang))
)
ANGLES = ("degree angle", "minute of arc", "second of arc")


@load.cached
def after_amount_regex(prefix=False):
    """
    Regex of the end of a text that is an amount: a number with an optional
    scale ("$5bn "), a currency sign or code ("25 USD "). With prefix, only an
    amount after its currency symbol (group "symbol") and a space ("$10 ").
    """
    if prefix:
        return re.compile(
            r"(?P<symbol>%s)%s\w{0,3}\s+\Z" % (reg.currency_prefix_regex(lang), AMOUNT),
            re.IGNORECASE,
        )
    signs, letters = reg.currency_prefixes(lang)
    return re.compile(
        r"(?:\d\w{0,3}|%s|(?-i:%s))\s*\Z" % ("|".join(signs), "|".join(letters))
    )


def is_minus(text, position, symbol):
    """
    Whether the character at `position`, before the currency `symbol` of an
    amount, is its minus: not the dash of "$100-$200", "$10 -$20" (an amount
    with the same symbol before), "price--$5--", ":-₹500" or "+/-$5"
    """
    if position < 0 or text[position] not in "-−":
        return False
    if re.match(r"[\w.,)\]/+:\-–—−]", text[max(0, position - 1) : position]):
        return False
    before = after_amount_regex(prefix=True).search(
        text, max(0, position - 40), position
    )
    return not before or before["symbol"].strip() != symbol.strip()


###############################################################################
def clean_surface(surface, span):
    """
    Remove spurious characters from a quantity's surface.
    """

    surface = surface.replace("-", " ")
    no_start = ["and", " "]
    no_end = [" "] + [" {}".format(misc) for misc in reg.miscnum(lang)]

    found = True
    while found:
        found = False
        for word in no_start:
            if surface.lower().startswith(word):
                surface = surface[len(word) :]
                span = (span[0] + len(word), span[1])
                found = True
        for word in no_end:
            if surface.lower().endswith(word):
                surface = surface[: -len(word)]
                span = (span[0], span[1] - len(word))
                found = True

    if not surface:
        return None, None

    split = surface.lower().split()
    if (
        split[0] in reg.miscnum(lang)
        and len(split) > 1
        and split[1] in reg.units(lang) + reg.tens(lang)
    ):
        span = (span[0] + len(surface.split()[0]) + 1, span[1])
        surface = " ".join(surface.split()[1:])

    return surface, span


###############################################################################
_AND_FRACTION = re.compile(r"[\s-]+and[\s-]+\w+[\s-]+(\w+)", re.I)


def starts_proper_fraction(text, end, numerator):
    """Whether the next words are a proper fraction joined by "and"."""
    part = _AND_FRACTION.match(text, end)
    if not part:
        return False
    scale, _ = reg.numberwords(lang).get(part[1].lower(), (1, 0))
    return 0 < numerator * scale < 1


def split_spellout_sequence(text, span, context=""):
    negatives = reg.negatives(lang)
    units = reg.units(lang)
    tens = reg.tens(lang)
    scales = reg.scales(lang)
    start_offset = span[0]
    prev_word_rank = 0
    prev_decimal = False
    prev_scale = 0
    last_number_end = last_span_start = 0
    for word_span in re.finditer(rf"{_POINT_TOKEN}|\w+", text, re.I):
        word = word_span.group(0).lower()
        rank = (
            1
            if word in units
            else 2 if word in tens else 3 + scales.index(word) if word in scales else 0
        )
        # if should start a new seqquence
        # split on:
        #   a minus word (minus ten)
        #   unit -> unit (one two three)
        #   unit -> tens (five twenty)
        #   tens -> tens (twenty thirty)
        #   same scale starts  (hundred and one hundred and two)
        #   a number after a dash after a number (50-60 thousand)
        should_split = False
        if word in negatives:
            should_split = True
        elif word[0].isdigit() and re.search(r"\d\s*-\s*\Z", text[: word_span.start()]):
            should_split = True
        elif prev_word_rank == 1 and rank in [1, 2]:
            # Keep "one and one half" together unless "and" joins range bounds.
            should_split = not (
                rank == 1
                and not prev_decimal
                and starts_proper_fraction(text, last_number_end, units.index(word))
                and not between_prefix(context, span[1] - len(text.lstrip()))
            )
        elif prev_word_rank == 2 and rank == 2:
            should_split = True
        elif rank >= 3 and rank == prev_scale:
            should_split = True
        if should_split and last_number_end > last_span_start:
            yield (
                text[last_span_start:last_number_end],
                (last_span_start + start_offset, last_number_end + start_offset),
            )
            last_span_start = word_span.start()
        # update the state
        if rank >= 3:
            prev_scale = rank
        if word not in ["and", "&"]:
            prev_decimal = word_span.lastgroup == "fraction"
            prev_word_rank = 1 if prev_decimal else rank
            last_number_end = word_span.end()
    # yield the last item
    yield (
        text[last_span_start:],
        (last_span_start + start_offset, len(text) + start_offset),
    )


###############################################################################
@load.cached
def number_word_units_regex():
    """
    Regex of the unit names with a number word after their first word: "per ten
    thousand", "parts per million", or None
    """
    words = set(reg.units(lang) + reg.tens(lang) + reg.scales(lang)) - {""}
    names = [
        name
        for name in load.units(lang).surfaces_lower
        if words.intersection(re.split(r"\W+", name)[1:])
    ]
    if not names:
        return None
    return re.compile(
        r"(?<=\s)(?:%s)(?!\w)"
        % "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)),
        re.IGNORECASE,
    )


def hide_number_word_units(text):
    """
    Blank out the unit names with number words that are the unit of a bare
    number, keeping all positions: "80 per ten thousand", but not "$5 per ten
    thousand" or "5 kg per ten thousand", which are divided by a number
    """
    names = number_word_units_regex()
    if names is None:
        return text
    words = "|".join(
        word
        for word in reg.numberwords(lang)
        if word and word not in {*reg.miscnum(lang), *reg.negatives(lang)}
    )
    spelled = re.compile(
        r"(?:(\d)\s?)?\b(?:%s)(?:[\s-]+(?:%s))*(?=\s\Z)" % (words, words),
        re.IGNORECASE,
    )
    hidden = text
    for name in names.finditer(text):
        start, end = name.span()
        # units_regex reads digits: a spelled number is any number, and a scale
        # belongs to the digit before it ("$5 million")
        before = spelled.sub(
            lambda number: number[1] or "1", text[max(0, start - 40) : start]
        )
        quantity = before + name[0]
        if any(
            item.end() == len(quantity)
            and not item["prefix"]
            and item["unit1"] == name[0]
            for item in reg.units_regex(lang).finditer(quantity)
        ):
            hidden = hidden[:start] + "_" * (end - start) + hidden[end:]
    return hidden


###############################################################################
def extract_spellout_values(text):
    """
    Convert spelled out numbers in a given text to digits.
    """
    values = []
    number_candidates = []
    currency_amount = re.compile(
        r"\s*(?:%s)[+-]?[\d%s]"
        % (
            reg.currency_prefix_regex(lang),
            re.escape(reg.decimal_operators_regex(lang)),
        ),
        re.IGNORECASE,
    )
    # "a" after a scaled amount divides it ("$5m a year", "$5-10m a year")
    scaled_amount = re.compile(
        r"(?:%s)[+-]?%s(?:-%s)?%s\ \Z"
        % (
            reg.currency_prefix_regex(lang),
            AMOUNT,
            AMOUNT,
            reg.money_scale_regex(lang),
        ),
        re.IGNORECASE,
    )
    only_digits = re.compile(reg.number_pattern_no_groups(lang), re.VERBOSE)
    for range in reg.text_pattern_reg(lang).finditer(hide_number_word_units(text)):
        for seq, span in split_spellout_sequence(range.group(0), range.span(), text):
            number_candidates.append((seq, span))

    for seq, span in number_candidates:
        # don't allow "seveal hundred", "couple thousand", "some million years ago"
        # TODO maybe allow "several [scale]", "couple [scale]" and treat as a range?
        if (
            len(
                set(parser.words_before_span(text, span, 3)).intersection(
                    {"several", "couple", "some"}
                )
            )
            > 0
        ):
            continue
        try:
            is_negative = False
            surface, span = clean_surface(seq, span)
            # only digits ("200.00" of "R200.00 and"): keep the written form
            if not surface or only_digits.fullmatch(surface):
                continue
            # A number word before a currency amount counts it ("a $5 hat",
            # "one R200 fine") or is part of its symbol ("A$50")
            if currency_amount.match(text, span[1]):
                continue
            if surface.lower() in ["a", "an"] and scaled_amount.search(
                text, max(0, span[0] - 40), span[0]
            ):
                continue
            curr = result = 0
            first_number = True
            for token in re.finditer(rf"{_POINT_TOKEN}|\S+", surface.lower()):
                word = token[0]
                if token.lastgroup == "fraction":
                    digits = "".join(DIGIT_WORDS[w] for w in word.split()[1:])
                    curr += Fraction("0." + digits)
                    continue
                try:
                    scale, increment = (
                        1,
                        float(
                            re.sub(
                                r"(-$|[%s])" % reg.grouping_operators_regex(lang),
                                "",
                                word,
                            )
                        ),
                    )
                except ValueError:
                    match = re.search(reg.numberwords_regex(), word)
                    scale, increment = reg.numberwords(lang)[match.group(0)]
                if scale < 0:  # negative, must be the first word in the sequence
                    is_negative = True
                    continue
                if first_number and scale > 0 and scale != 1 and increment == 0:
                    # A leading scale or fraction has an implicit one.
                    increment = scale
                    scale = 0
                first_number = False
                # one hundred and five million --> curr 5.0 result 100.0 scale 1M increment 0
                # --> curr: 105, results: 0, scale 1M, increment 0
                if scale > result > 0:
                    curr = curr + result
                    result = 0
                curr = curr * scale + increment
                if scale > 100 or word == "and":
                    result += curr
                    curr = 0
            value = float(result + curr)
            if is_negative:
                value = -value
            values.append(
                {
                    "old_surface": surface,
                    "old_span": span,
                    "new_surface": str(value),
                }
            )
        except (KeyError, AttributeError):
            # just ignore the match if an error occurred
            pass

    return sorted(scale_lower_bounds(text, values), key=lambda x: x["old_span"][0])


###############################################################################
def written_number_value(number):
    """The value of a WRITTEN_NUMBER: 2000.5 for "2,000.5" """
    number = re.sub("[%s]" % reg.grouping_operators_regex(lang), "", number)
    return float(re.sub("[%s]" % reg.decimal_operators_regex(lang), ".", number))


###############################################################################
def scale_lower_bounds(text, values):
    """
    Scale a plain lower bound of a range like the upper bound, which ends with
    scale words: "2-3 million" and "between 2 and 3 million" are 2 to 3 million,
    "two to three hundred" is 200 to 300, "745-735 million" 745 to 735 million.
    Not a lower bound that equals the number of the upper one ("one to one
    hundred" is 1 to 100) or is larger and has more digits ("between 999 and 1
    million").
    """
    scale = "|".join(SCALES)
    trailing_scales = re.compile(
        r"(?:^|\s)((?:%s)(?:\s+(?:%s))*)$" % (scale, scale), re.IGNORECASE
    )
    # The number words of an upper bound after a dash start at the scale
    # ("2-3 million") or after a digit group ("000 million" of "2-3,000
    # million"): the lookbehind for a number leaves out the digits after the dash
    digits = re.compile(r"%s(?P<number>%s)\s+\Z" % (NOT_IN_NUMBER, WRITTEN_NUMBER))
    lower_bound = re.compile(
        r"(?P<number>%s[+-]?%s)?"
        r"\s*(?P<connective>-|\bto|\band)\s*(?:%s)?\Z"
        % (
            NOT_IN_NUMBER,
            WRITTEN_NUMBER,
            "|".join(reg.currency_prefixes(lang)[0]),
        ),
        re.IGNORECASE,
    )
    values = [dict(value) for value in values]
    lower_bounds = []
    for index, value in enumerate(values):
        scales = trailing_scales.search(value["old_surface"])
        if not scales:
            continue
        factor = math.prod(
            reg.numberwords(lang)[w.lower()][0] for w in scales[1].split()
        )
        start, end = value["old_span"]
        upper = float(value["new_surface"])
        if re.fullmatch(
            r"[\d%s%s]*"
            % (reg.grouping_operators_regex(lang), reg.decimal_operators_regex(lang)),
            value["old_surface"][: scales.start(1)].strip(),
        ):
            written = digits.search(text, 0, start + scales.start(1))
            if not written or written.start() > start:
                continue
            start = written.start()
            upper = written_number_value(written["number"]) * factor
        bound = lower_bound.search(text, 0, start)
        if not bound:
            continue
        uses_and = bound["connective"].lower() == "and"
        if bound["number"]:
            if uses_and and not between_prefix(text, bound.start()):
                continue
            lower = written_number_value(bound["number"])
        else:
            # a converted number word: "two" in "two to three hundred"
            previous = values[index - 1] if index else None
            if (
                not previous
                or previous["old_span"][1] != bound.start()
                or re.search(scale, previous["old_surface"], re.IGNORECASE)
            ):
                continue
            if uses_and:
                prefix = between_prefix(text, previous["old_span"][0])
                # Don't count "two and" as a qualifier in
                # "between two and three and four million".
                if not prefix or (
                    index > 1 and values[index - 2]["old_span"][1] > prefix.start()
                ):
                    continue
                # Only share the scale between plain bounds.
                upper_words = value["old_surface"][: scales.start(1)]
                if "and" in previous["old_surface"].lower().split() or re.search(
                    r"\band\b|" + scale, upper_words, re.IGNORECASE
                ):
                    continue
            lower = float(previous["new_surface"])
        number = upper / factor
        if lower == number or (
            lower > number and len(str(int(lower))) != len(str(int(number)))
        ):
            continue
        if bound["number"]:
            lower_bounds.append(
                {
                    "old_surface": bound["number"],
                    "old_span": bound.span("number"),
                    "new_surface": str(lower * factor),
                }
            )
        else:
            previous["new_surface"] = str(lower * factor)
        value.update(
            old_surface=text[start:end], old_span=(start, end), new_surface=str(upper)
        )
    return values + lower_bounds


###############################################################################
def parse_unit(unit, slash):
    """
    Parse surface and power from unit text.
    """

    surface = unit.replace(".", "")
    power = re.findall(r"-?[0-9%s]+" % reg.unicode_superscript_regex(), surface)
    power_written = re.findall(r"\b(%s)\b" % "|".join(reg.powers(lang)), surface)

    if power:
        power = int("".join(power).translate(reg.SUPERSCRIPT_DIGITS))
        new_power = -power if slash else power
        surface = re.sub(
            r"\^?-?[0-9%s]+" % reg.unicode_superscript_regex(), "", surface
        )

    elif power_written:
        exponent = reg.powers(lang)[power_written[0]]
        new_power = -exponent if slash else exponent
        surface = re.sub(r"\b%s\b" % power_written[0], "", surface).strip()

    else:
        new_power = -1 if slash else 1

    return surface, new_power


###############################################################################
def named_angle(dimension):
    """
    The angle unit (ANGLES) the surface of a unit dimension names, if only one:
    "′" a minute of arc (not a foot), "°" a degree (not a temperature)
    """
    units_ = load.units(lang)
    surface = dimension.get("surface", "")
    names = {
        unit.name
        for unit in units_.symbols.get(surface, set())
        | units_.surfaces_lower.get(surface.lower(), set())
        if unit.name in ANGLES
    }
    return names.pop() if len(names) == 1 else None


def chain_unit(before, dimension, value):
    """
    The unit of `dimension` in the chain (load.compound_sizes) of the
    quantity right before it, at most a space apart, smaller than its unit
    and `value` of it less than one of that unit: "25′" after "60°" are
    minutes of arc, "30 minutes" after "1 hour" minutes of time, but "2h
    500m" metres. None if the symbol of that quantity or of `dimension`
    names no one such unit.
    """
    units_ = load.units(lang)
    sizes = units_.compound_sizes

    def chained(surface):
        return {
            unit.name
            for unit in units_.symbols.get(surface, set())
            | units_.surfaces_lower.get(surface.lower(), set())
            if unit.name in sizes
        }

    previous = re.search(r"\d\s?([^\s\d]+)\s?\Z", before)
    large = chained(previous.group(1)) if previous else set()
    if len(large) != 1 or dimension["power"] != 1:
        return None
    large = large.pop()
    small = {
        name
        for name in chained(dimension["surface"])
        if sizes[name][0] == sizes[large][0]
        and sizes[name][1] < sizes[large][1]
        and value * sizes[name][1] < sizes[large][1]
    }
    return small.pop() if len(small) == 1 else None


def is_degree(dimension):
    """
    Whether the surface of a unit dimension may name a degree angle, as "°"
    or "degrees", which also name temperatures.
    """
    units_ = load.units(lang)
    surface = dimension.get("surface", "")
    return any(
        unit.name == "degree angle"
        for unit in units_.symbols.get(surface, set())
        | units_.surfaces_lower.get(surface.lower(), set())
    )


###############################################################################
def is_word_then_common_symbol(before, after):
    """
    Whether unit text `after`, multiplied onto unit text `before`, is a common
    word written after a unit word rather than a unit symbol: "pounds at" is
    pounds and the preposition, not pound ampere-turns. Single letters stay
    symbols ("degrees C").
    """
    units_ = load.units(lang)

    def is_word(text):
        return text in units_.surfaces or text.lower() in units_.surfaces_lower

    def is_symbol(text):
        return text in units_.symbols or text.lower() in units_.symbols_lower

    return (
        len(after) > 1
        and is_word(before)
        and is_symbol(after)
        and not is_word(after)
        and after.lower() in ALL_COMMON_WORDS
    )


###############################################################################
def spells_common_word(dimensions):
    """
    Whether the surfaces of unit dimensions glued together spell a common
    word (common-words.json, with plurals): k, ey and s spell "keys".
    """
    word = "".join(dim.get("surface", "") for dim in dimensions).lower()
    return word in COMMON_WORDS[len(word)]


###############################################################################
# A leading zero pads minutes and seconds, of time and of arc, to two digits:
# 51' 03"
SEXAGESIMAL = 60
# The words of a range with a prime pair: "1'9" to 1'15"", "between 2'10" and
# 3'05""
RANGE_WORDS = r"\s*(?:to|and|[-–—−])\s*"


@load.cached
def prime_pairs():
    """
    The units of prime pairs, a unit written with a prime and one with a double
    prime (regex.prime_symbols) of one chain, and how many of the smaller are
    one of the larger, in the order of the units: feet and inches (6'2"),
    minutes and seconds (3′20″), minutes and seconds of arc (65° 39′ 18″)
    """
    units = load.units(lang)
    sizes = units.compound_sizes
    large_units, small_units = (
        [name for name, unit in units.names.items() if set(unit.symbols) & set(primes)]
        for primes in reg.prime_symbols(lang)
    )
    return [
        (large, small, sizes[large][1] / sizes[small][1])
        for large in large_units
        for small in small_units
        if large in sizes
        and small in sizes
        and sizes[large][0] == sizes[small][0]
        and sizes[large][1] > sizes[small][1]
    ]


def prime_pair_regex():
    """A prime pair, its second amount as group 1: 1'9", 3′05″"""
    return r"\d+\s?[%s]\s?(\d+(?:\.\d+)?)\s?[%s]" % tuple(
        re.escape(primes) for primes in reg.prime_symbols(lang)
    )


def prime_fits(count, value, amount):
    """
    Whether the second amount of a prime pair (its value, and as written) fits
    a pair of `count`: less than one of the larger unit (no 20 inches: 3′20″),
    a leading zero only in minutes and seconds (51' 03")
    """
    return value < count and (count == SEXAGESIMAL or not re.match(r"0\d", amount))


def prime_units(quantity1, last, first, context, classifier_path, previous):
    """
    The units of the prime pair of `last` and `first` (see compound_units),
    None if its second amount fits no pair
    """
    # the part before the pair: of quantity1 or the quantity right before it
    lead = None
    if quantity1.parts:
        lead = quantity1.parts[-2]
    elif previous and re.fullmatch(
        r"\.?[ \xa0]?", context[previous.span[1] : quantity1.span[0]]
    ):
        lead = (previous.parts or [previous])[-1]
    sizes = load.units(lang).compound_sizes
    lead = lead and sizes.get(lead.unit.name)
    pairs = prime_pairs()
    # the chain of the part before: 65° 39′ 18″, 1 h 25' 8", 1 yd 2' 3"
    for large, small, _ in pairs:
        if lead and lead[0] == sizes[large][0]:
            return large, small
    # the pairs its second amount fits, and that of another pair in a range
    # with it: 1'9" to 1'15" are minutes and seconds
    others = (
        re.match(RANGE_WORDS + prime_pair_regex(), context[first.span[1] :]),
        re.search(prime_pair_regex() + RANGE_WORDS + r"\Z", context[: last.span[0]]),
    )
    amounts = [(first.value, first.surface)] + [
        (float(other.group(1)), other.group(1)) for other in others if other
    ]
    pairs = [
        pair
        for pair in pairs
        if all(prime_fits(pair[2], *amount) for amount in amounts)
    ]
    if not pairs:
        return None
    # the model backend tells inches (6'2" tall) from seconds (a 2'10" deficit)
    # and seconds of arc (a 31' 30" disk) by the context, the pair as one
    # quantity; without a model it is the first pair
    names = load.units(lang).names
    unit = len(pairs) > 1 and dis.model_choice(
        first.surface.rstrip()[-1],
        [names[small] for _, small, _ in pairs],
        (context, (last.span[0], first.span[1])),
        lang,
        classifier_path,
    )
    small = unit.name if unit else pairs[0][1]
    return next(pair[:2] for pair in pairs if pair[1] == small)


@load.cached
def larger_words(name):
    """
    Regex of the names and letter symbols of the larger units of the chain of
    unit `name` (load.compound_sizes): "feet", "ft", "yards", ... for "inch"
    """
    units = load.units(lang)
    sizes = units.compound_sizes
    larger = {
        other
        for other in sizes
        if name in sizes
        and sizes[other][0] == sizes[name][0]
        and sizes[other][1] > sizes[name][1]
    }
    words = {
        word
        for table in (units.surfaces, units.symbols)
        for word, word_units in table.items()
        if word[:1].isalpha() and any(unit.name in larger for unit in word_units)
    }
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True)) or "(?!)"


def compound_units(quantity1, quantity2, context, classifier_path=None, previous=None):
    """
    The units of the last part of quantity1 and the first part of quantity2 if
    they are written as one compound quantity, at most a space (and the dot of
    an abbreviation) apart, a larger and a smaller unit of one chain
    (load.compound_sizes): "6ft2in", "1 hour 30 minutes", "6' 2"", "6 ft. 2
    in.". None otherwise.

    Glued unit symbols tell the units (regex.compound_pairs): "3m20s" are
    minutes, "3m20cm" metres, and so does a spaced smaller one less than one
    of the larger unit: "2h 5m" are minutes, "2h 500m" metres.

    Only the last part may have decimals: no 78.7'20". No fraction of the
    smaller unit (a "50 ft 3/4 in" hose), no sign before it (0′-8″).

    Primes are in the chain of a part before (65° 39′ 18″, 1 h 25' 8"), else
    the pair its second amount fits (no inches: 3′20″, 51' 03") that the
    model backend chooses (see prime_units).
    `classifier_path`: see parser.parse; `previous`: the quantity before
    quantity1
    """
    last = (quantity1.parts or [quantity1])[-1]
    first = (quantity2.parts or [quantity2])[0]
    gap = context[quantity1.span[1] : quantity2.span[0]]
    # the dot of an abbreviation ("6 ft. 2 in."), not of a sentence ("300 m. 20
    # cm of snow")
    symbol = re.search(r"[^\W\d_]+\Z", last.surface)
    abbreviations = load.units(lang).abbreviations.get(last.unit.name, [])
    dot = (
        r"\.?"
        if symbol and symbol.group().lower() in {a.lower() for a in abbreviations}
        else ""
    )
    if (
        not re.fullmatch(dot + r"[ \xa0]?", gap)
        or quantity1.uncertainty is not None
        or quantity2.uncertainty is not None
        or last.value != int(last.value)
        or first.surface[:1] in "+-−–—"
        or (
            first.value < 1
            and re.match(r"\d+/\d|[%s]" % reg.unicode_fractions_regex(), first.surface)
        )
    ):
        return None
    # units written with primes, and written as primes, not "6 ft 2 in" (or
    # as curly quotes: 6’2”)
    single, double = reg.prime_symbols(lang)
    if (
        set(last.unit.symbols) & set(single)
        and set(first.unit.symbols) & set(double)
        and not last.surface.rstrip()[-1].isalnum()
        and not first.surface.rstrip()[-1].isalnum()
    ):
        return prime_units(quantity1, last, first, context, classifier_path, previous)
    sizes = load.units(lang).compound_sizes
    large, small = last.unit.name, first.unit.name
    symbols = (
        re.fullmatch(r"[-−]?\d+([^\W\d_]+)", last.surface),
        re.fullmatch(r"\d+(?:\.\d+)?([^\W\d_]+)", first.surface),
    )
    pair = all(symbols) and reg.compound_pairs(lang).get(
        (symbols[0].group(1), symbols[1].group(1))
    )
    # (the units of merged parts stay: no metres after the minutes of
    # "1km3m20s")
    if (
        pair
        and not quantity2.parts
        and (pair[0] == large or not (gap or quantity1.parts))
        and first.value * sizes[pair[1]][1] < sizes[pair[0]][1]
    ):
        large, small = pair
    if (
        large in sizes
        and small in sizes
        and sizes[large][0] == sizes[small][0]
        and sizes[large][1] > sizes[small][1]
    ):
        return large, small
    return None


def merge_compound(quantity1, quantity2, units, context):
    """
    One quantity of the parts of quantity1 and quantity2 (see compound_units),
    in the smallest unit: 6ft2in are 74 inches
    """
    names = load.units(lang).names
    sizes = load.units(lang).compound_sizes
    parts1 = quantity1.parts or [quantity1]
    parts2 = quantity2.parts or [quantity2]
    parts = (
        parts1[:-1]
        + [
            parts1[-1].with_vals(unit=names[units[0]]),
            parts2[0].with_vals(unit=names[units[1]]),
        ]
        + parts2[1:]
    )
    unit = parts[-1].unit
    # the sign of the first amount is the sign of all: -1h30min, −0′45″
    sign = -1 if math.copysign(1, parts[0].value) < 0 else 1
    # exact in the written decimals: 24h51.14min are 1491.14 minutes
    value = sum(
        Fraction(repr(abs(part.value))) * sizes[part.unit.name][1] for part in parts
    )
    span = (quantity1.span[0], quantity2.span[1])
    return cls.Quantity(
        value=float(sign * value / sizes[unit.name][1]),
        unit=unit,
        surface=context[span[0] : span[1]],
        span=span,
        lang=lang,
        parts=parts,
    )


def merge_compounds(quantities, context, classifier_path=None):
    """
    Quantities with each compound quantity merged into one (see
    compound_units): [6 ft] [2 in] -> [74 in], [1 h] [30 min] [15 s] -> [5415 s]
    """
    # glued parts first: "52m30s" of "10km 52m30s" are minutes and seconds
    for glued in (True, False):
        results = []
        for quantity in quantities:
            results.append(quantity)
            # 51' 03" are minutes and seconds only once merged: "3h 51' 03""
            while len(results) > 1 and not (
                glued and results[-2].span[1] != results[-1].span[0]
            ):
                units = compound_units(
                    results[-2],
                    results[-1],
                    context,
                    classifier_path,
                    results[-3] if len(results) > 2 else None,
                )
                if not units:
                    break
                _LOGGER.debug("\tCompound quantity: %s and %s", *units)
                results[-2:] = [
                    merge_compound(results[-2], results[-1], units, context)
                ]
        quantities = results
    results = []
    for quantity in quantities:
        start = quantity.span[0]
        before = results[-1] if results else None
        # A part glued to a word that is no quantity is none: "2oz" of "1st2oz"
        if (
            not quantity.parts
            and start
            and context[start - 1].isalpha()
            and not (before and before.span[1] == start)
        ):
            continue
        # A dash right after a compound quantity is that of a range, no minus:
        # 5'6"-6'2", 5'6"–6'2"
        if (
            before
            and before.parts
            and quantity.parts
            and quantity.span[0] == before.span[1]
            and quantity.surface[:1] in "-−–—"
            and quantity.value < 0
        ):
            parts = quantity.parts
            quantity = quantity.with_vals(
                value=-quantity.value,
                surface=quantity.surface[1:],
                span=(start + 1, quantity.span[1]),
                parts=[parts[0].with_vals(value=-parts[0].value)] + parts[1:],
            )
        results.append(quantity)
    return results


###############################################################################
def cut_surface(surface, span, end):
    """`surface` cut to `surface[:end]`, and `span` shortened as much"""
    cut = surface[:end]
    return cut, (span[0], span[1] - (len(surface) - len(cut)))


###############################################################################
def build_quantity(
    orig_text, text, item, values, unit, surface, span, uncert, classifier_path=None
):
    """
    Build a Quantity object out of extracted information.
    """
    # TODO rerun if change occurred
    # Re parse unit if a change occurred

    units_ = load.units(lang)

    # "kms" are kilometres, but with an exponent glued kilometre seconds:
    # "220 kms-1" is 220 km/s
    dims = unit.original_dimensions or []
    if "/" not in surface and re.search(r"kms\^?[-−‐]?\d", surface, re.IGNORECASE):
        unit.original_dimensions = [
            part
            for dim in dims
            for part in (
                [
                    dict(dim, base="kilometre", power=1, surface=dim["surface"][:2]),
                    dict(dim, base="second", surface=dim["surface"][2]),
                ]
                if dim["surface"].lower() == "kms"
                else [dim]
            )
        ]
        _LOGGER.debug("\tCorrect for kms with an exponent")

    # Extract "absolute " ...
    _absolute = "absolute "
    if (
        unit.name == "dimensionless"
        and _absolute == orig_text[span[0] - len(_absolute) : span[0]]
    ):
        unit = copy.copy(units_.names["kelvin"])
        unit.original_dimensions = unit.dimensions
        surface = _absolute + surface
        span = (span[0] - len(_absolute), span[1])

    # Usually "$3T" does not stand for "dollar tesla"
    # this holds as well for "3k miles"
    # TODO use classifier to decide if 3K is 3 thousand or 3 Kelvin
    if unit.entity.dimensions:
        if (
            len(unit.entity.dimensions) > 1
            and unit.entity.dimensions[0]["base"] == "currency"
            and unit.original_dimensions[1]["surface"] in reg.suffixes(lang).keys()
        ):
            suffix = unit.original_dimensions[1]["surface"]
            # Only apply if at least last value is suffixed by k, M, etc
            if re.search(r"\d{}\b".format(suffix), text):
                values = [value * reg.suffixes(lang)[suffix] for value in values]
                uncert = uncert and uncert * reg.suffixes(lang)[suffix]
                unit.original_dimensions = [
                    unit.original_dimensions[0]
                ] + unit.original_dimensions[2:]

        elif unit.original_dimensions[0]["surface"] in reg.suffixes(lang).keys():
            # k/M etc is only applied if non-symbolic surfaces of other units
            # (because colloquial) or currency units
            symbolic = all(
                dim["surface"] in units_.names[dim["base"]].symbols
                for dim in unit.original_dimensions[1:]
            )
            # nor if it is the first letter of a word: "37 keys", "10 Team"
            if not symbolic and not spells_common_word(unit.original_dimensions):
                suffix = unit.original_dimensions[0]["surface"]
                values = [value * reg.suffixes(lang)[suffix] for value in values]
                uncert = uncert and uncert * reg.suffixes(lang)[suffix]
                unit.original_dimensions = unit.original_dimensions[1:]

    # Usually "1990s" stands for the decade, not the amount of seconds
    elif re.match(r"[1-2]\d\d0s", surface):
        unit.original_dimensions = []
        surface, span = cut_surface(surface, span, -1)
        _LOGGER.debug('\tCorrect for "1990s" pattern')

    # "the 60s", "the '60s", "her early 20s", "the high 50s": decades, ages
    # and temperatures, not seconds
    if re.fullmatch(r"[1-9]0s", surface) and re.search(
        r"(?:['’‘]|\b(?:the|early|mid|late|high|low|upper|lower|my|his|her|their"
        r"|our|your|its)[\s-])$",
        orig_text[: span[0]],
        flags=re.IGNORECASE,
    ):
        unit.original_dimensions = []
        surface, span = cut_surface(surface, span, -1)
        _LOGGER.debug("\tCorrect for decade or age pattern")

    # Usually "1am", "11.30 pm", "10:30 AM", "6 p.m." and "1-5am" stand for
    # the time, not pico- or attometres (or a "p" pint or an "a" year)
    if re.match(
        r"\s*(?:[ap]m|[ap]\.\s?m\b\.?)(?![^\W\d_])",
        text[item.end("value") :],
        flags=re.IGNORECASE,
    ) and (
        re.fullmatch(HOURS, item.group("value").strip())
        or text[max(0, item.start("value") - 1) : item.start("value")] == ":"
    ):
        _LOGGER.debug("\tCorrect for am/pm time pattern")
        return

    # A minus right before the currency symbol: "-$5", "(−€20)", "-$5/month"
    if (
        len(values) == 1
        and item.group("prefix")
        and units_.names[unit.dimensions[0]["base"]].entity.name == "currency"
        and is_minus(orig_text, span[0] - 1, item.group("prefix"))
        and values[0] > 0
    ):
        span = (span[0] - 1, span[1])
        surface = orig_text[span[0]] + surface
        values[0] = -values[0]

    # When it comes to currencies, some users prefer the format ($99.99) instead of -$99.99
    # But not a conversion after an amount ("$5bn (£4bn)", "25 USD (€20)"), an
    # aside with a scale ("Bridge Projects ($2.5B)") or a plus ("(+5,00 €)")
    if (
        len(values) == 1
        and unit.entity.name == "currency"
        and span[0] > 0
        and orig_text[span[0] - 1] == "("
        and orig_text[span[1] : span[1] + 1] == ")"
        and values[0] >= 0
        and not surface.startswith("+")
        and not item.group("money_scale")
        and not after_amount_regex().search(orig_text, 0, span[0] - 1)
    ):
        span = (span[0] - 1, span[1] + 1)
        surface = "({})".format(surface)
        values[0] = -values[0]

    # check if a unit without operators, actually is a common word
    pruned_common_word = unit.original_dimensions
    while pruned_common_word:
        pruned_common_word = False

        # A capital letter of a dotted abbreviation is no unit symbol:
        # "21 U.S.C.", "500 B.C." (but "26 y.o." are years)
        dims = unit.original_dimensions
        letter = dims[-1].get("surface", "") if dims else ""
        cut = re.search(r"(?:(?<=\d)|[\s-]+)%s$" % re.escape(letter), surface)
        if (
            re.fullmatch("[A-Z]", letter)
            and cut
            and re.match(r"\.[A-Z]\.", orig_text[span[1] :])
        ):
            unit.original_dimensions = dims[:-1]
            pruned_common_word = True
            surface, span = cut_surface(surface, span, cut.start())
            _LOGGER.debug("\tCorrect for '%s' of an abbreviation", letter)
            continue

        # Usually "in" and "at" stand for the preposition, not inch and
        # ampere-turn, and "my" for the determiner, not megayear, also after
        # a divided unit ("5 m/s at noon", "10 km/h in town"), but not right
        # after a division ("20 lb per in"), and after a fraction or a larger
        # unit of its chain "in" is inches ("2 1/2 in thick", "6 ft 2 in tall")
        word = re.search(r" (%s)$" % "|".join(WORD_NOT_UNIT), surface)
        if (
            word
            and unit.original_dimensions
            and unit.original_dimensions[-1]["base"] == WORD_NOT_UNIT[word.group(1)]
            # (a division follows a unit: the "a" of "a in" is the number)
            and not re.search(r"\S\s*(?:%s)\s*$" % DIVISION, surface[: word.start()])
            and not (word.group(1) == "in" and "/" in item.group("value"))
            and not (
                re.fullmatch(
                    r"\d+(?:\.\d+)?(?: ?[%s])?" % reg.unicode_fractions_regex(),
                    surface[: word.start()],
                )
                and re.search(
                    r"\d\s*(?:%s)\.?\s\Z" % larger_words(WORD_NOT_UNIT[word.group(1)]),
                    orig_text[: span[0]],
                    re.I,
                )
            )
            and not re.search(
                r" %s(\.|,|\?|!|$)" % word.group(1),
                orig_text[span[0] : min(len(orig_text), span[1] + 1)],
            )
        ):
            unit.original_dimensions = unit.original_dimensions[:-1]
            pruned_common_word = True
            surface, span = cut_surface(surface, span, word.start())
            _LOGGER.debug("\tCorrect for '%s' pattern", word.group(1))
            continue

        # After a quantity of a chain, a symbol of a smaller unit of the
        # chain is that unit: "60° 25′" are 60 degrees 25 minutes of arc, "1
        # hour 30 minutes" 90 minutes of time
        dims = unit.original_dimensions
        chained = len(dims) == 1 and chain_unit(
            orig_text[: span[0]], dims[0], abs(values[0])
        )
        if chained and chained != dims[0]["base"]:
            unit.original_dimensions = [dict(dims[0], base=chained)]
            pruned_common_word = True
            _LOGGER.debug("\tCorrect for the chain of the quantity before")
            continue

        # After an angle, N/S/E/W is a compass direction and "turn" the noun:
        # "52°N" is 52° north (not degree newton), "25′ N" 25 minutes of arc
        # north, so is "a 90 degree turn". They also make the angle one, not a
        # temperature or a foot
        angle = dims[-2]["base"] if len(dims) > 1 else None
        angle = angle if angle in ANGLES else len(dims) > 1 and named_angle(dims[-2])
        if (
            angle
            and dims[-1]["power"] == 1
            and (
                dims[-1]["surface"] in ("N", "S", "E", "W")
                or dims[-1]["base"] == "turn"
            )
        ):
            cut = re.search(r"[\s-]*%ss?$" % re.escape(dims[-1]["surface"]), surface)
            unit.original_dimensions = dims[:-1]
            unit.original_dimensions[-1] = dict(dims[-2], base=angle)
            pruned_common_word = True
            surface, span = cut_surface(surface, span, cut.start())
            _LOGGER.debug("\tCorrect for compass direction or turn after an angle")
            continue

        # So does a compass direction or minutes of arc right after a degree:
        # "13°E", "51° 33′"
        if (
            dims
            and dims[-1]["base"] != "degree angle"
            and is_degree(dims[-1])
            and re.match(
                r"\s*(?:(?-i:[NSEW])(?![^\W\d_])|\d+(?:\.\d+)?\s*[′'])",
                orig_text[span[1] :],
            )
        ):
            unit.original_dimensions = dims[:-1] + [dict(dims[-1], base="degree angle")]
            pruned_common_word = True
            _LOGGER.debug("\tCorrect for a degree before a compass direction")
            continue

        # A unit word whose plural is the singular ("eleven stone") with a
        # plural "s" is the plain noun: "three stones" are no unit
        if unit.original_dimensions:
            word = unit.original_dimensions[-1].get("surface", "")
            plural = re.search(
                r"[-\s]%ss$" % re.escape(word), surface, flags=re.IGNORECASE
            )
            if plural and word and load.pluralize(word, lang=lang) == word:
                unit.original_dimensions = unit.original_dimensions[:-1]
                pruned_common_word = True
                surface, span = cut_surface(surface, span, plural.start())
                _LOGGER.debug("\tCorrect for plural of '%s'", word)
                continue

        powers = [u["power"] for u in unit.original_dimensions]
        for start in range(0, len(unit.original_dimensions)):
            for end in reversed(range(start + 2, len(unit.original_dimensions) + 1)):
                # Try to match a combination of >1 consecutive surfaces with a
                # common 4 letter word, all multiplied or all divided ("2.7 per
                # match", "11 a few")
                if set(powers[start:end]) not in ({1}, {-1}):
                    continue
                combination = "".join(
                    u.get("surface", "") for u in unit.original_dimensions[start:end]
                )
                # Combination has to be at least one letter
                if len(combination) < 1:
                    continue
                # Combination may have any capitalization due to possible common names
                # i.e. PayPal, iPhone, LaTeX
                # Combination has to be inside the surface
                if combination not in surface:
                    continue
                # Combination has to be a common word
                if not spells_common_word(unit.original_dimensions[start:end]):
                    continue
                # Cut the combination from the surface and everything that
                # follows as it is a word, it will be preceded by a space or
                # glued to the number ("4chan"), but not be an ordinal suffix
                match = re.search(r"(?:[-\s]|(?<=\d))%s\b" % combination, surface)
                if not match or (
                    match.group()[0] not in "- \t\n" and re.search(ORDINAL, surface)
                ):
                    continue
                # with the "a" or "per" before a divided word
                cut = re.sub(r"\s+(?:a|an|per)$", "", surface[: match.start()])
                surface, span = cut_surface(surface, span, len(cut))
                unit.original_dimensions = unit.original_dimensions[:start]
                pruned_common_word = True
                _LOGGER.debug(
                    "\tDetected common word '{}' and removed it".format(combination)
                )
                continue

        # A unit word multiplied by a symbol that is a common word: cut the
        # word and everything after it ("2 pounds at the market")
        dims = unit.original_dimensions
        for index in range(1, len(dims)):
            symbol = dims[index].get("surface", "")
            if dims[index]["power"] != 1 or not is_word_then_common_symbol(
                dims[index - 1].get("surface", ""), symbol
            ):
                continue
            match = re.search(r"[-\s]%s\b" % re.escape(symbol), surface)
            if not match:
                continue
            surface, span = cut_surface(surface, span, match.start())
            unit.original_dimensions = dims[:index]
            pruned_common_word = True
            _LOGGER.debug("\tCommon word '%s' after a unit word, removed it", symbol)
            break

    match = parser.is_quote_artifact(text, item.span())
    # only if the quote is still at the end (not cut off as part of a word)
    if match and surface.endswith(('"', "'")):
        quote = surface[-1]
        surface, span = cut_surface(surface, span, -1)
        # the quote is no unit either ("'5 m'" is no metre foot)
        dims = unit.original_dimensions
        if dims and dims[-1]["surface"] == quote:
            unit.original_dimensions = dims[:-1]
        _LOGGER.debug("\tCorrect for quotes")

    # "time" or "times" after another unit is the noun or the multiplication
    # with no unit after it, not a count: "2 hours time", "5 m² times the
    # distance"
    times = re.search(r" times?$", surface)
    if (
        times
        and unit.original_dimensions
        and len(unit.original_dimensions) > 1
        and unit.original_dimensions[-1]["base"] == "count"
    ):
        unit.original_dimensions = unit.original_dimensions[:-1]
        surface, span = cut_surface(surface, span, times.start())
        _LOGGER.debug('\tCorrect for "%s"', times.group().strip())

    # In a unit derived from others (with other units or a power), a symbol
    # that is a time or a length is the length: "N m", "kA/m" and "m2" are
    # metres (minutes are written "min" there)
    dims = unit.original_dimensions or []
    if len(dims) > 1 or any(abs(d["power"]) != 1 for d in dims):
        unit.original_dimensions = [
            dict(d, base=dis.derived_unit_base(d.get("surface", ""), d["base"], lang))
            for d in dims
        ]

    if unit.original_dimensions:
        unit = parser.get_unit_from_dimensions(
            unit.original_dimensions,
            orig_text,
            lang,
            classifier_path,
            context=(orig_text, span),
        )
    else:
        unit = units_.names["dimensionless"]

    # Discard irrelevant txt2float extractions, cardinal numbers, codes etc.
    # A bare "one" is no measurement, unless it opens a range
    if (
        surface.lower() in ["a", "an"]
        or (surface.lower() == "one" and not opens_between_range(text, item))
        or re.search(ORDINAL, surface)
        # codes like 12AB34, but not scientific notation like 1E3 or 2.5E-3
        or re.search(r"\d+(?!E[-+]?\d)[A-Z]+\d+", surface)
        # idioms: "wait a second", "a bit tired", "a real pain", "at a bar"
        or re.search(r"\ba (second|bit|real|bar)\b", surface, re.IGNORECASE)
        # 3D, 4G, 1080p: dimensions, mobile network generations, video modes
        or re.fullmatch(r"\d[DG]|(?:240|360|480|576|720|1080|1440|2160)[pi]", surface)
    ):
        _LOGGER.debug('\tMeaningless quantity ("%s"), discard', surface)
        return

    objs = []
    for value in values:
        obj = cls.Quantity(
            value=value,
            unit=unit,
            surface=surface,
            span=span,
            uncertainty=uncert,
            lang=lang,
        )
        objs.append(obj)

    return objs


###############################################################################
def clean_text(text):
    """
    Clean text before parsing, language specific part
    """

    # Replace genitives
    text = re.sub(r"(?<=\w)(\'s\b|s\')(?!\w)", "  ", text)

    # A closing single quote between the numbers of feet and inches is their
    # prime: 6’2” (same length)
    text = re.sub(
        r"(?<=\d)’(?=\s?\d+(?:\.\d+)?\s?[%s])" % re.escape(reg.prime_symbols(lang)[1]),
        "'",
        text,
    )

    # Currency amounts in European formats, in English with the same length
    # (spans stay): "€ 1.234,56" -> "€ 1 234.56", "CHF 41'260" -> "CHF 41 260",
    # and the other number of a range ("€ 40.000 - 50.000", "10,50 – 12,50 €")
    groups = ["dot_before", "dot_after", "before", "letter_before", "rand_before"]
    for match in reg.european_amount_regex(lang).finditer(text):
        group = next(g for g in groups + ["after"] if match.group(g))
        start, end = match.span(group)
        number = match.group(group)
        # the prefixed amounts read "5.-" themselves ("Fr. 5.-")
        if group != "after" and re.search(r"[-–]\Z", number):
            continue
        text = text[:start] + english_number(number) + text[end:]
        thousands = group.startswith("dot") or bool(re.search(r"\.\d{3}", number))
        if group == "after" or group == "dot_after":
            other = reg.european_range_regex(lang, thousands, before=True).search(
                text, max(0, start - 40), start
            )
        else:
            other = reg.european_range_regex(lang, thousands).match(text, end)
        if other:
            start, end = other.span("number")
            text = text[:start] + english_number(other.group("number")) + text[end:]

    # Numbers joined by commas that are no number in digit groups are a list
    # ("{1,4,9,16}", "rgb(0,128,0)"), unless an amount ("$250,000,00"): their
    # commas become ";" (the same length), so no number is grouped across them.
    # Before a scale word, a comma and one or two digits are decimals ("1,5
    # million"): the comma becomes the decimal point.
    signs, letters = reg.currency_prefixes(lang)
    currency = re.compile(
        r"(?:%s|(?-i:%s))\s?[+-]?\Z" % ("|".join(signs), "|".join(letters))
    )
    grouped = r"\d{1,3}%s" % reg.digit_groups_regex(lang)
    decimal = re.compile(
        r"\d+[%s]\d{1,2}(?=\s+(?:%s)\b)" % (LIST_OPERATORS, "|".join(SCALES)),
        re.IGNORECASE,
    )
    for run in NUMBER_RUN.finditer(text):
        if re.fullmatch(grouped, run[0]) or currency.search(
            text, max(0, run.start() - 12), run.start()
        ):
            continue
        decimals = decimal.match(text, run.start())
        if decimals and decimals.end() == run.end():
            mark = sorted(reg.decimal_operators(lang))[0]
        else:
            mark = ";"
        listed = re.sub("[%s]" % LIST_OPERATORS, mark, run[0])
        text = text[: run.start()] + listed + text[run.end() :]

    return text


def english_number(number):
    """
    A number in a European format ("1.234,56", "41'260", "7.000", "5,-") in
    English, with the same length ("1 234.56", "41 260", "7 000", "5.0")
    """
    whole = re.fullmatch(r"(.*)[.,][-–]", number)
    if whole:
        return re.sub(r"[.'’]", " ", whole[1]) + ".0"
    decimal = re.fullmatch(r"(.*?)([.,])(\d{1,2})", number)
    if decimal and (decimal[2] == "," or re.search("['’]", decimal[1])):
        return re.sub(r"[.'’]", " ", decimal[1]) + "." + decimal[3]
    return re.sub(r"[.'’]", " ", number)


###############################################################################
def name_from_dimensions(dimensions):
    """
    Build the name of a unit from its dimensions.
    Param:
        dimensions: List of dimensions
    """

    name = ""

    for unit in dimensions:
        if unit["power"] < 0:
            name += "per "
        power = abs(unit["power"])
        if power == 1:
            name += unit["base"]
        elif power == 2:
            name += "square " + unit["base"]
        elif power == 3:
            name += "cubic " + unit["base"]
        elif power > 3:
            name += unit["base"] + " to the %g" % power
        name += " "

    name = name.strip()

    return name


###############################################################################
# A short qualifier such as "just under" can introduce the first bound.
# A clause such as "between shelves were" belongs to the preceding text.
_BETWEEN_RANGE_PREFIX = re.compile(
    r"(?<!\w[-\u2010\u2011])\bbetween\s+"
    r"(?:(?!(?:is|are|was|were)\b)(?:[^\W\d_]+|approx\.|ca\.)\s+){0,2}\Z",
    re.IGNORECASE,
)


def between_prefix(context, end):
    """
    The match of "between" and its qualifier that end at end, or None
    """
    # The marker and its optional qualifier occupy at most three words.
    words = context[:end].rsplit(None, 3)
    start = len(words[0]) if len(words) == 4 else 0
    return _BETWEEN_RANGE_PREFIX.search(context, start, end)


def opens_between_range(text, item):
    """
    Whether the amount of item is the first bound of a range with "between",
    such as "one" in "between one and two pounds"
    """
    upper = re.match(r"\s+and\s+(%s)" % WRITTEN_NUMBER, text[item.end("value") :])
    # "one and one" is no range: "between that one and one called"
    return bool(
        upper
        and written_number_value(upper[1]) != 1
        and between_prefix(text, item.start("value"))
    )


@load.cached
def range_regexes():
    """
    Regexes of the text around a dash between two amounts that is no range: an
    amount before the first ("$5 - $10 - $15") or after the second, or an
    equals sign ("$50 - $80 = -$30")
    """
    amount = r"[-–—]\s*(?:%s)?\d" % reg.currency_prefix_regex(lang)
    return (
        re.compile(r"(?:\d\w{0,3}\s*[-–—]|=)\s*\Z"),
        re.compile(r"\s*(?:%s|=)" % amount, re.IGNORECASE),
    )


@load.cached
def range_scales():
    """
    Scales at the end of an amount ("$30 million", "$100K"), and their regex
    """
    scales = {"hundred": 1e2, "thousand": 1e3, **reg.money_scales(lang)}
    return scales, re.compile(
        r"(?<=[\d\s])(%s)\Z"
        % "|".join(re.escape(s) for s in sorted(scales, key=len, reverse=True))
    )


def range_opening(text, quantity):
    """
    The "from " that opens a range at the end of text ("from 3 to 4 hours"),
    which the spoken range replaces: "between three and four hours"
    """
    opening = re.search(r"\bfrom\s+\Z", text, re.IGNORECASE)
    return opening[0] if quantity.uncertainty and opening else ""


def range_bound(quantity1, quantity2):
    """
    The first amount of a range of a currency where only the second one has a
    scale, with that scale: "$20" in "$20-$30 million", "$50" in "$50-$100K"
    """
    scales, scale_regex = range_scales()
    scale = scale_regex.search(quantity2.surface)
    if (
        scale
        and quantity1.unit.entity.name == "currency"
        and quantity1.unit.name == quantity2.unit.name
        and re.search(r"\d\Z", quantity1.surface)
        and quantity1.value * scales[scale[1]] < quantity2.value
    ):
        return quantity1.with_vals(value=quantity1.value * scales[scale[1]])
    return quantity1


def is_ranged(quantity1, quantity2, context):
    """
    returns a new span if it is a range, and None otherwise.
    """
    gap = context[quantity1.span[1] : quantity2.span[0]]
    connective = gap.strip().lower()
    if connective == "to":
        return (quantity1.span[0], quantity2.span[1])
    # A dash between two amounts of one currency, rising: "$100-$200",
    # "€80 – €120", "$7--$10" (a unit after both numbers is a range in the
    # regex). Not in a list of amounts, a formula or the cells of a table
    before, after = range_regexes()
    if (
        connective in ["-", "–", "—", "--"]
        and quantity1.unit.entity.name == "currency"
        and quantity1.unit.name == quantity2.unit.name
        and quantity1.value < quantity2.value
        and "\t" not in gap
        and not re.fullmatch(r"\s*\n\s*\S+\s*\n\s*", gap)
        and not before.search(
            context, max(0, quantity1.span[0] - 40), quantity1.span[0]
        )
        and not after.match(context, quantity2.span[1])
    ):
        return (quantity1.span[0], quantity2.span[1])
    # A dash between compound quantities, rising: "5ft6in-6ft2in",
    # "30min-1h30min"
    if (
        connective in ["-", "–", "—", "−"]
        and (quantity1.parts or quantity2.parts)
        and quantity1.unit.name == quantity2.unit.name
        and quantity1.value < quantity2.value
    ):
        return (quantity1.span[0], quantity2.span[1])
    if connective == "and":
        prefix = between_prefix(context, quantity1.span[0])
        if prefix:
            return (prefix.start(), quantity2.span[1])
    return None


def is_coordinated(quantity1, quantity2, context) -> bool:
    """
    returns a new span if it is a coordination, and None otherwise.
    """
    connective = context[quantity1.span[1] : quantity2.span[0]].strip().lower()
    if connective in ["and", "or", "but"]:
        return (quantity1.span[0], quantity2.span[1])
    return None
