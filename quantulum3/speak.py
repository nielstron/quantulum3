#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` classes.
"""

import num2words

from . import language


###############################################################################
def _get_speak(lang):
    return language.get("speak", lang)


###############################################################################
def quantity_to_spoken(quantity, lang):
    """
    Express quantity as a speakable string
    :return: Speakable version of this quantity
    """
    count = quantity.value
    # a range names the currency once, after both bounds (in the language part)
    if (
        quantity.unit.entity.name == "currency"
        and quantity.unit.currency_code
        and not quantity.uncertainty
    ):
        try:
            spoken = num2words.num2words(
                count, lang=lang, to="currency", currency=quantity.unit.currency_code
            )
        except NotImplementedError:
            pass
        else:
            # num2words names zero cents, too: "five dollars, zero cents"
            return spoken if round(count * 100) % 100 else spoken.rsplit(",", 1)[0]
    return _get_speak(lang).quantity_to_spoken(quantity)


###############################################################################
def unit_to_spoken(unit, count, lang):
    if unit.name == "dimensionless":
        return ""
    else:
        return _get_speak(lang).unit_to_spoken(unit, count)
