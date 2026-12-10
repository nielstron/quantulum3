#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` parser.
"""

import copy
import logging
import re
from collections import defaultdict
from fractions import Fraction
from typing import List

from . import classes as cls
from . import disambiguate as dis
from . import language, load
from . import regex as reg

_LOGGER = logging.getLogger(__name__)


def _get_parser(lang="en_US"):
    """
    Get parser module for given language
    :param lang:
    :return:
    """
    return language.get("parser", lang)


###############################################################################
def extract_spellout_values(text, lang="en_US"):
    """
    Convert spelled out numbers in a given text to digits.
    """
    return _get_parser(lang).extract_spellout_values(text)


###############################################################################
def substitute_values(text, values):
    """
    Convert spelled out numbers in a given text to digits.
    """

    shift, final_text, shifts = 0, text, defaultdict(int)
    for value in values:
        first = value["old_span"][0] + shift
        second = value["old_span"][1] + shift
        final_text = final_text[0:first] + value["new_surface"] + final_text[second:]
        shift += len(value["new_surface"]) - len(value["old_surface"])
        for char in range(first + 1, len(final_text)):
            shifts[char] = shift

    _LOGGER.debug('Text after numeric conversion: "%s"', final_text)

    return final_text, shifts


###############################################################################
def words_before_span(text, span, k):
    return [w.strip().lower() for w in text[: span[0]].split()[-k:]]


###############################################################################
def is_coordinated(quantity1, quantity2, context, lang="en_US"):
    return _get_parser(lang).is_coordinated(quantity1, quantity2, context)


def is_ranged(quantity1, quantity2, context, lang="en_US"):
    return _get_parser(lang).is_ranged(quantity1, quantity2, context)


def range_opening(text, quantity, lang="en_US"):
    return _get_parser(lang).range_opening(text, quantity)


def range_bound(quantity1, quantity2, lang="en_US"):
    return _get_parser(lang).range_bound(quantity1, quantity2)


###############################################################################
def split_range(value, range_seperator):
    values = value.split(range_seperator)
    values = [v.strip() for v in values]

    if range_seperator in ["-", "–", "—"]:
        # if we have an empty string, this indicates we have a range which is using the
        # same symbol to seperate the range and the negative sign
        # add the negative sign to the front of the next value
        # remove the empty string
        for ii in range(len(values)):
            if values[ii] == "":
                values[ii + 1] = range_seperator + values[ii + 1]
                values[ii] = None

    values = [v for v in values if v is not None]

    return values


###############################################################################
def get_values(item, lang="en_US"):
    """
    Extract value from regex hit. context is the enclosing text on which the regex hit.
    """

    def callback(pattern):
        return " %s" % (reg.UNICODE_FRACTIONS[pattern.group(0)])

    fracs = r"|".join(reg.UNICODE_FRACTIONS)

    value = item.group("value")
    # Remove grouping operators: before three digits ("1,234") or Indian, before
    # twos and a last three ("12,34,567")
    value = re.sub(
        r"(?<=\d)(?:[%s](?=\d{3})|[%s](?=(?:\d{2}[%s])+\d{3}))"
        % (
            reg.grouping_operators_regex(lang),
            reg.indian_grouping_operators_regex(lang),
            reg.indian_grouping_operators_regex(lang),
        ),
        "",
        value,
    )
    # Scientific notation with "x10" and a normal or superscript exponent:
    # "1.5x10^4", "1.5 x 10⁴" and "1.5x10e4" are 1.5e4
    value = re.sub(
        r"(?<=\d)\ ?(?:%s)\ ?(?:e|E|10)\^?([+-]?\d+|[⁺⁻]?[%s]+)"
        % (reg.multiplication_operators_regex(lang), reg.unicode_superscript_regex()),
        lambda match: "e" + match.group(1).translate(reg.SUPERSCRIPT_DIGITS),
        value,
    )
    # calculate other exponents
    value, factors = resolve_exponents(value, lang)
    _LOGGER.debug("After exponent resolution: {}".format(value))

    value = re.sub(fracs, callback, value)

    range_separator = re.findall(
        r"\d+ ?((?:-\ )?(?:%s)) ?\d" % "|".join(reg.ranges(lang)), value
    )

    uncer_separator = re.findall(
        r"\d+ ?(%s) ?\d" % "|".join(reg.uncertainties(lang)), value
    )
    fract_separator = re.findall(r"\d+/\d+", value)

    value = re.sub(" +", " ", value)
    uncertainty = None
    if range_separator:
        # A range just describes an uncertain quantity
        values = split_range(value, range_separator[0])
        values = [
            float(re.sub(r"-$", "", v)) * factors[i] for i, v in enumerate(values)
        ]
        if values[1] < values[0]:
            raise ValueError(
                "Invalid range, with second item being smaller than the first item"
            )
        mean = sum(values) / len(values)
        uncertainty = mean - min(values)
        values = [mean]
    elif uncer_separator:
        values = [float(i) for i in value.split(uncer_separator[0])]
        uncertainty = values[1] * factors[1]
        values = [values[0] * factors[0]]
    elif fract_separator:
        values = value.split()
        try:
            if len(values) > 1:
                values = [float(values[0]) * factors[0] + float(Fraction(values[1]))]
            else:
                values = [float(Fraction(values[0]))]
        except ZeroDivisionError as e:
            raise ValueError("{} is not a number".format(values[0]), e)
    else:
        values = [float(re.sub(r"-$", "", value)) * factors[0]]

    # A scale after a currency amount: "$5m", "$2-3bn"
    if item.group("money_scale"):
        scale = reg.money_scales(lang)[item.group("money_scale").strip()]
        values = [v * scale for v in values]
        uncertainty = None if uncertainty is None else uncertainty * scale

    _LOGGER.debug("\tUncertainty: %s", uncertainty)
    _LOGGER.debug("\tValues: %s", values)

    return uncertainty, values


###############################################################################
def resolve_exponents(value, lang="en_US"):
    """Resolve unusual exponents (like 2^4) and return substituted string and
       factor

    Params:
        value: str, string with only one value
    Returns:
        str, string with basis and exponent removed
        array of float, factors for multiplication

    """
    factors = []
    matches = re.finditer(
        reg.number_pattern_groups(lang), value, re.IGNORECASE | re.VERBOSE
    )
    for item in matches:
        if item.group("scale") and not item.group("base"):
            # a power of the number itself: "10^4", "-2^3" is -(2^3)
            number = item.group("number")
            exp = float(item.group("exponent").translate(reg.SUPERSCRIPT_DIGITS))
            sign = "-" if number.startswith("-") else ""
            value = value.replace(number + item.group("scale"), sign + "1", 1)
            factors.append(abs(float(number)) ** exp)
        elif item.group("base") and item.group("exponent"):
            base = item.group("base")
            exp = item.group("exponent")
            if base in ["e", "E"]:
                # already handled by float
                factors.append(1)
                continue
                # exp = '10'
            # Expect that in a pure decimal base,
            # either ^ or superscript notation is used
            if re.match(r"\d+\^?", base):
                if not (
                    "^" in base
                    or re.match(r"[⁺⁻%s]" % reg.unicode_superscript_regex(), exp)
                ):
                    factors.append(1)
                    continue
            exp = float(exp.translate(reg.SUPERSCRIPT_DIGITS))
            base = float(base.replace("^", ""))
            factor = base**exp
            stripped = str(value).replace(item.group("scale"), "")
            value = stripped
            factors.append(factor)
            _LOGGER.debug(
                "Replaced {} by factor {}".format(item.group("scale"), factor)
            )
        else:
            factors.append(1)
            continue
    return value, factors


###############################################################################
def get_unit_from_dimensions(
    dimensions, text, lang="en_US", classifier_path=None, context=None
):
    """
    Reconcile a unit based on its dimensionality.
    :param context: quantity context for the disambiguation backends, see
        disambiguation_context
    """

    key = load.get_key_from_dimensions(dimensions)

    try:
        # a copy: the cached unit is shared by all quantities with this unit
        unit = copy.copy(load.units(lang).derived[key])
    except KeyError:
        _LOGGER.debug("\tCould not find unit for: %s", key)
        unit = cls.Unit(
            name=name_from_dimensions(dimensions, lang),
            dimensions=dimensions,
            entity=get_entity_from_dimensions(
                dimensions, text, lang, classifier_path, context
            ),
        )

    # Carry on original composition
    unit.original_dimensions = dimensions
    return unit


def name_from_dimensions(dimensions, lang="en_US"):
    """
    Build the name of a unit from its dimensions.
    Param:
        dimensions: List of dimensions
    """
    return _get_parser(lang).name_from_dimensions(dimensions)


###############################################################################
def get_entity_from_dimensions(
    dimensions, text, lang="en_US", classifier_path=None, context=None
):
    """
    Infer the underlying entity of a unit (e.g. "volume" for "m^3") based on
    its dimensionality.
    :param context: quantity context for the disambiguation backends, see
        disambiguation_context
    """

    new_derived = [
        {"base": load.units(lang).names[i["base"]].entity.name, "power": i["power"]}
        for i in dimensions
    ]

    final_derived = sorted(new_derived, key=lambda x: x["base"])
    key = load.get_key_from_dimensions(final_derived)

    candidates = load.entities(lang).derived.get(key, ())
    if len(candidates) > 1:
        # Area is defined as length squared. Fuel consumption only shares
        # those dimensions after expanding volume per length.
        declared = [
            entity
            for entity in candidates
            if tuple(sorted(load.get_key_from_dimensions(entity.dimensions))) == key
        ]
        if len(declared) == 1:
            return declared[0]

    ent = dis.disambiguate_entity(key, text, lang, classifier_path, context=context)
    if ent is None:
        _LOGGER.debug("\tCould not find entity for: %s", key)
        ent = cls.Entity(name="unknown", dimensions=new_derived)

    return ent


###############################################################################
def parse_unit(unit, slash, lang="en_US"):
    """
    Parse surface and power from unit text.
    """
    return _get_parser(lang).parse_unit(unit, slash)


###############################################################################
def disambiguation_context(item, text, end=None, orig_text=None, shifts=None):
    """
    Context of a regex hit for the disambiguation backend: ``(text, span)``
    from the number to `end` (the end of the unit being disambiguated, so not
    trailing words of the match). When `orig_text` and `shifts` (from
    `substitute_values`) are given, the span is mapped back into the raw
    original text.
    """
    span = (item.start(), item.end() if end is None else end)
    if orig_text is not None and shifts is not None:
        start, stop = span[0] - shifts[span[0]], span[1] - shifts[span[1] - 1]
        while start < stop and orig_text[start].isspace():
            start += 1
        while stop > start and orig_text[stop - 1].isspace():
            stop -= 1
        return orig_text, (start, stop)
    return text, span


def is_plural_ending(item, index, lang="en_US"):
    """
    Whether unit group `index` of a regex hit is an "s" glued to the unit
    word before it: the plural ending of a word without that plural among the
    surfaces ("centavos", "5 PESOS"), not seconds (or siemens). After a
    symbol, a glued "s" stays a unit ("5 Js" is joule seconds).
    """
    if index < 2 or item.group("operator%d" % index) is not None:
        return False
    unit, before = item.group("unit%d" % index), item.group("unit%d" % (index - 1))
    return (
        unit is not None
        and unit.lower() == "s"
        and before is not None
        and before.strip().lower() in load.units(lang).surfaces_lower
    )


def is_unit_word(unit_surface, lang="en_US"):
    """
    Whether a unit text is only a unit word ("stone"), not also a symbol.
    """
    units_ = load.units(lang)
    lower = unit_surface.lower()
    return (unit_surface in units_.surfaces or lower in units_.surfaces_lower) and not (
        unit_surface in units_.symbols or lower in units_.symbols_lower
    )


def get_unit(
    item, text, lang="en_US", classifier_path=None, orig_text=None, shifts=None
):
    """
    Extract unit from regex hit.
    :param orig_text, shifts: the original text and the offsets of `text` in
        it (from substitute_values), for the disambiguation backends
    """

    group_units = ["prefix", "unit1", "unit2", "unit3", "unit4"]
    group_operators = ["operator1", "operator2", "operator3", "operator4"]
    # How much of the end is removed because of an "incorrect" regex match
    unit_shortening = 0

    item_units = [item.group(i) for i in group_units if item.group(i)]

    if len(item_units) == 0:
        unit = load.units(lang).names["dimensionless"]
        # An operator without a unit is outside the quantity.
        unit_shortening = item.end() - item.end("value")
    else:
        derived, slash = [], False
        unit_ends = []  # end of each unit in `derived`, for the context span
        multiplication_operator = False
        # units glued together since the last operator: (index, is a word)
        glued = []
        for index in range(0, 5):
            unit = item.group(group_units[index])
            operator_index = None if index < 1 else group_operators[index - 1]
            operator = None if index < 1 else item.group(operator_index)
            if is_plural_ending(item, index, lang):
                continue

            # disallow spaces as operators in units expressed in their symbols
            # Enforce consistency among multiplication and division operators
            # Single exceptions are colloquial number abbreviations (5k miles)
            if operator in reg.multiplication_operators(lang) or (
                operator is None
                and unit
                and not (index == 1 and unit in reg.suffixes(lang))
            ):
                if multiplication_operator != operator and not (
                    index == 1 and str(operator).isspace()
                ):
                    if multiplication_operator is False:
                        multiplication_operator = operator
                    else:
                        # Cut if inconsistent multiplication operator
                        # treat the None operator differently - remove the
                        # whole word of it
                        if operator is None:
                            # For this, use the last consistent operator
                            # (before the current) with a space
                            # which should always be the preceding operator
                            derived.pop()
                            unit_ends.pop()
                            operator_index = group_operators[index - 2]
                        # Remove (original length - new end) characters
                        unit_shortening = item.end() - item.start(operator_index)
                        _LOGGER.debug(
                            "Because operator inconsistency, cut from "
                            "operator: '{}', new surface: {}".format(
                                operator,
                                text[item.start() : item.end() - unit_shortening],
                            )
                        )
                        break

            # Determine whether a negative power has to be applied to following
            # units
            if operator and not slash:
                slash = any(i in operator for i in reg.division_operators(lang))
            # Determine which unit follows
            if unit:
                # the prefix may be spaced from the amount ("$ 100")
                unit_surface, power = parse_unit(unit.strip(), slash, lang)
                # Only symbols are glued into compound units ("kWh"); unit
                # words are separated ("newton metre"). A glued chain with a
                # word is a plain word: "milestone", "keystone" (k-ey-stone)
                word = is_unit_word(unit_surface, lang)
                if index > 1 and operator is None and glued:
                    glued.append((index, word))
                    if any(w for _, w in glued):
                        first = glued[0][0]
                        cut = group_operators[first - 1]
                        if item.group(cut) is None:
                            cut = group_units[first]
                        unit_shortening = item.end() - item.start(cut)
                        del derived[len(derived) - (len(glued) - 1) :]
                        del unit_ends[len(unit_ends) - (len(glued) - 1) :]
                        _LOGGER.debug(
                            "Unit word glued to a unit, cut the word: '{}'".format(
                                text[item.start(group_units[first]) : item.end()]
                            )
                        )
                        break
                elif index > 0:
                    glued = [(index, word)]
                end = item.end(group_units[index])
                if index < 4 and is_plural_ending(item, index + 1, lang):
                    end = item.end(group_units[index + 1])
                context = disambiguation_context(item, text, end, orig_text, shifts)
                base = dis.disambiguate_unit(
                    unit_surface,
                    text,
                    lang,
                    classifier_path,
                    context=context,
                    prefix=index == 0,
                )
                derived += [{"base": base, "power": power, "surface": unit_surface}]
                unit_ends.append(end)

        context = disambiguation_context(
            item, text, unit_ends[-1] if unit_ends else None, orig_text, shifts
        )
        unit = get_unit_from_dimensions(
            derived, text, lang, classifier_path, context=context
        )

    _LOGGER.debug("\tUnit: %s", unit)
    _LOGGER.debug("\tEntity: %s", unit.entity)

    return unit, unit_shortening


###############################################################################
def get_surface(shifts, orig_text, item, text, unit_shortening=0):
    """
    Extract surface from regex hit.
    """

    # handle cut end
    span = (item.start(), item.end() - unit_shortening)
    # extend with as many spaces as are possible (this is to handle cleaned text)
    i = span[1]
    while i < len(text) and text[i] == " ":
        i += 1
    span = (span[0], i)

    _LOGGER.debug('\tInitial span: %s ("%s")', span, text[span[0] : span[1]])

    real_span = (span[0] - shifts[span[0]], span[1] - shifts[span[1] - 1])
    surface = orig_text[real_span[0] : real_span[1]]
    _LOGGER.debug('\tShifted span: %s ("%s")', real_span, surface)

    # dashes and minus signs are "-" in the cleaned text
    while any(surface.endswith(i) for i in [" ", "-", "–", "−"]):
        surface = surface[:-1]
        real_span = (real_span[0], real_span[1] - 1)

    while surface.startswith(" "):
        surface = surface[1:]
        real_span = (real_span[0] + 1, real_span[1])

    _LOGGER.debug('\tFinal span: %s ("%s")', real_span, surface)
    return surface, real_span


###############################################################################
def is_quote_artifact(orig_text, span):
    """
    Distinguish between quotes and units.
    """

    res = False
    # an opening quote follows no letter or digit: the apostrophe in "I'm" and
    # the primes in 6'2" are none, nor does a contraction split off by a
    # tokenizer ("the ship 's list") start one
    cursor = re.finditer(
        r'(?<!\w)["\'](?!(?:s|re|ve|d|ll|m)\b)[^ .,:;?!()*+-].*?["\']', orig_text
    )

    for item in cursor:
        if span[0] <= item.span()[1] <= span[1]:
            res = item
            break

    return res


###############################################################################
def build_quantity(
    orig_text,
    text,
    item,
    values,
    unit,
    surface,
    span,
    uncert,
    lang="en_US",
    classifier_path=None,
):
    """
    Build a Quantity object out of extracted information.
    Takes care of caveats and common errors
    """
    return _get_parser(lang).build_quantity(
        orig_text, text, item, values, unit, surface, span, uncert, classifier_path
    )


###############################################################################
def clean_text(text, lang="en_US"):
    """
    Clean text before parsing.
    """

    # Replace a few nasty unicode characters with their ASCII equivalent
    # (no-break and thin spaces between thousands: "1\u202f234,56 €")
    maps = {"×": "x", "–": "-", "−": "-"}
    maps.update({space: " " for space in "\u00a0\u202f\u2009\u2007"})
    for element in maps:
        text = text.replace(element, maps[element])

    # Language specific cleaning
    text = _get_parser(lang).clean_text(text)

    _LOGGER.debug('Clean text: "%s"', text)

    return text


###############################################################################
def handle_consecutive_quantities(quantities, context, lang="en_US"):
    """
    [45] and/or [50 mg] --> add unit to first [45 mg] [50 mg]
    between [44 mg] and [50 mg] --> range [47+/-3 mg]
    [44 mg] to [50 mg] --> range [47+/-3 mg]
    """
    if len(quantities) < 1:
        return quantities

    results = []
    skip_next = False
    for q1, q2 in zip(quantities, quantities[1:]):
        if skip_next:
            skip_next = False
            continue
        # "$20-$30 million" is 20 to 30 million
        bound = range_bound(q1, q2, lang)
        # a bare number before a compound quantity is in its largest unit:
        # "between 5 and 6 feet 2 inches" from 60 inches
        if q1.unit.name == "dimensionless" and q2.parts:
            sizes = load.units(lang).compound_sizes
            size = sizes[q2.parts[0].unit.name][1] / sizes[q2.unit.name][1]
            bound = bound.with_vals(value=bound.value * size)
        range_span = is_ranged(bound, q2, context, lang)
        if range_span:
            if q1.unit.name == q2.unit.name or q1.unit.name == "dimensionless":
                if (
                    q1.uncertainty is None
                    and q2.uncertainty is None
                    and bound.value != q2.value
                ):
                    a, b = (bound, q2) if q2.value > bound.value else (q2, bound)
                    value = (a.value + b.value) / 2.0
                    uncertainty = b.value - value
                    surface = context[range_span[0] : range_span[1]]
                    # (a range of compound quantities, "5'6" to 6'2"", has
                    # no parts)
                    q1 = q1.with_vals(
                        uncertainty=uncertainty,
                        value=value,
                        unit=q2.unit,
                        span=range_span,
                        surface=surface,
                    )
                    skip_next = True
        elif is_coordinated(q1, q2, context, lang):
            # "2 or 2 hours 30 minutes" are 2 hours
            if q1.unit.name == "dimensionless":
                q1 = q1.with_vals(unit=(q2.parts or [q2])[0].unit)
        results.append(q1)
    if not skip_next:
        results.append(quantities[-1])
    return results


###############################################################################
def parse(
    text, lang="en_US", verbose=False, classifier_path=None
) -> List[cls.Quantity]:
    """
    Extract all quantities from unstructured text.

    Parameters
    ----------
    text : str
        Text to parse.
    lang : str
        Language of the text. Default is "en_US".
    verbose : bool
        If True, print debug information. Default is False.
    classifier_path : str
        Directory of a potion disambiguation model (see
        quantulum3.model_disambiguation). Default is None, which uses the
        packaged model chosen by model_disambiguation.set_backend.

    Returns
    -------
    quantities : List[Quantity]
        List of quantities found in the text.
    """

    log_format = "%(asctime)s --- %(message)s"
    logging.basicConfig(format=log_format)

    if verbose:  # pragma: no cover
        prev_level = logging.root.getEffectiveLevel()
        logging.root.setLevel(logging.DEBUG)
        _LOGGER.debug("Verbose mode")

    orig_text = text
    _LOGGER.debug('Original text: "%s"', orig_text)

    text = clean_text(text, lang)
    values = extract_spellout_values(text, lang)
    text, shifts = substitute_values(text, values)

    quantities = []
    previous_end, previous_part = None, False
    compound_point = re.compile(reg.compound_regex(lang))
    for item in reg.units_regex(lang).finditer(text):
        # A match right after a letter is the second part of a compound
        # quantity ("2in" of "6ft2in"), only one after its first part (not
        # after "A6ft"). One after a letter and a dash is the next amount of a
        # range with a compound quantity, right after it ("6ft2in" of
        # "5ft6in-6ft2in", not "COVID-19") or a compound itself ("1h30min" of
        # "30min-1h30min")
        start = item.start()
        part = start > 0 and text[start - 1].isalpha()
        dashed = (
            start > 1
            and text[start].isdigit()
            and text[start - 1] == "-"
            and text[start - 2].isalpha()
        )
        orphan = (part and start != previous_end) or (
            dashed
            and not (
                start - 1 == previous_end
                and (previous_part or compound_point.match(text, item.end()))
            )
        )
        if orphan:
            # nor are the parts after it: "2in" of "5ft-6ft2in"
            previous_end, previous_part = None, False
            continue
        previous_end, previous_part = item.end(), part
        groups = dict([i for i in item.groupdict().items() if i[1] and i[1].strip()])
        _LOGGER.debug("Quantity found: %s", groups)

        try:
            uncert, values = get_values(item, lang)

            unit, unit_shortening = get_unit(
                item, text, lang, classifier_path, orig_text=orig_text, shifts=shifts
            )
            surface, span = get_surface(shifts, orig_text, item, text, unit_shortening)
            objs = build_quantity(
                orig_text,
                text,
                item,
                values,
                unit,
                surface,
                span,
                uncert,
                lang,
                classifier_path,
            )
            if objs is not None:
                quantities += objs
        except ValueError as err:
            _LOGGER.debug("Could not parse quantity: %s", err)

    if verbose:  # pragma: no cover
        logging.root.setLevel(prev_level)

    quantities = _get_parser(lang).merge_compounds(
        quantities, orig_text, classifier_path
    )
    quantities = handle_consecutive_quantities(quantities, orig_text, lang)
    return quantities


###############################################################################
def inline_parse(text, verbose=False):  # pragma: no cover
    """
    Extract all quantities from unstructured text.
    """

    parsed = parse(text, verbose=verbose)

    shift = 0
    for quantity in parsed:
        index = quantity.span[1] + shift
        to_add = " {" + str(quantity) + "}"
        text = text[0:index] + to_add + text[index:]
        shift += len(to_add)

    return text


###############################################################################
def inline_parse_and_replace(text, lang="en_US", verbose=False):  # pragma: no cover
    """
    Parse text and replace the quantities with their standardised string,
    which is their spoken form: the same as inline_parse_and_expand
    """
    return inline_parse_and_expand(text, lang=lang, verbose=verbose)


###############################################################################
def inline_parse_and_expand(text, lang="en_US", verbose=False):
    """
    Parse text and replace qunatities with speakable version
    """
    parsed = parse(text, lang=lang, verbose=verbose)

    shift = 0
    for quantity in parsed:
        index_start = quantity.span[0] + shift
        index_end = quantity.span[1] + shift
        # a range is spoken "between x and y", also in place of its "from"
        index_start -= len(range_opening(text[:index_start], quantity, lang))
        to_add = quantity.to_spoken()
        # A capitalized word stays capitalized: "Between", "From", "One"
        if re.match(r"[A-Z][a-z]", text[index_start:index_end]):
            to_add = to_add[:1].upper() + to_add[1:]
        # Keep spoken words apart from a word or number written right next
        # to the quantity: 6'2" is "six feet two inches", not "six feettwo".
        # A plural "s" stays attached: the 1920s
        if text[index_start - 1 : index_start].isalnum() and to_add[:1].isalnum():
            to_add = " " + to_add
        if (
            text[index_end : index_end + 1].isalnum()
            and to_add[-1:].isalnum()
            and not re.match(r"s\b", text[index_end:])
        ):
            to_add = to_add + " "
        text = text[0:index_start] + to_add + text[index_end:]
        shift += len(to_add) - (index_end - index_start)

    return text
