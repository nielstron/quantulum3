#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` class to spoken conversion.
"""

import math

from ... import load, parser
from . import lang


###############################################################################
def quantity_to_spoken(quantity):
    """
    Express quantity as a speakable string, with an uncertainty as a range:
    "between one and two kilograms"
    :return: Speakable version of this quantity
    """
    count = quantity.value
    words = load.number_to_words(count)
    if quantity.uncertainty:
        # The written bounds are a few float roundings away from value ±
        # uncertainty (midpoint, difference, sum): at most 4 ulps
        error = 4 * math.ulp(max(abs(count), quantity.uncertainty))
        low, count = (
            shortest_decimal(count + sign * quantity.uncertainty, error)
            for sign in (-1, 1)
        )
        # no "and" within a bound: "between three hundred fifty and four hundred"
        words = "between {} and {}".format(
            *(load.number_to_words(b).replace(" and ", " ") for b in (low, count))
        )
    unit_string = quantity.unit.to_spoken(count)
    return "{}{}{}".format(words, " " if len(unit_string) else "", unit_string)


###############################################################################
def shortest_decimal(number, error):
    """
    The decimal with the fewest significant digits within error of number:
    0.1 for 0.09999999999999999
    """
    # 17 significant digits give number itself
    for digits in range(1, 18):
        decimal = float("%.*g" % (digits, number))
        if abs(decimal - number) <= error:
            return decimal


###############################################################################
def unit_to_spoken(unit, count=1):
    """
    Convert a given unit to the unit in words, correctly inflected.
    :param unit: The unit to be converted
    :param count: The value of the quantity (i.e. 1 for one watt, 2 for two
                  seconds)
    :return: A string with the correctly inflected spoken version of the unit
    """
    if unit.surfaces:
        unit_string = unit.surfaces[0]
        unit_string = load.pluralize(unit_string, count)
    else:
        # derived unit
        # inflect the numerator: "kilograms per metre"
        numerator_dimensions = [i for i in unit.dimensions if i["power"] > 0]
        numerator_string = parser.name_from_dimensions(numerator_dimensions, lang)
        if numerator_string:
            plural_numerator_string = load.pluralize(numerator_string, count)
        else:
            # in case the numerator is empty, its plural is, too
            plural_numerator_string = numerator_string
        unit_string = unit.name.replace(numerator_string, plural_numerator_string)
    return unit_string
