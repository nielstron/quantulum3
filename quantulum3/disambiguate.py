# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` disambiguation functions.

Ambiguous units/entities are resolved by the model backend from
:mod:`quantulum3.model_disambiguation` (potion by default; see
`model_disambiguation.set_backend`), and by a word-overlap
heuristic (:mod:`quantulum3.no_classifier`) when no model is available.
"""

from . import load
from . import model_disambiguation as md
from . import no_classifier as no_clf


def _choose(surface, text, candidates, lang, context, classifier_path):
    """
    Pick one of several candidates: with the backend in `classifier_path` (a
    potion model directory) or the configured default backend, else
    with the heuristic. `context` (see parser.disambiguation_context) holds
    the quantity's span in the parser's normalized text and in the raw text;
    the backend gets the form it was trained with.
    """
    candidates = sorted(candidates, key=lambda c: c.name)
    if classifier_path is not None:
        backend = md.load_backend(classifier_path)
    else:
        backend = md.get_backend(lang)
    if backend is not None:
        ctx_text, span = context if context is not None else (text, None)
        return candidates[backend.choose(surface, ctx_text, candidates, span)]
    chosen = no_clf.disambiguate_no_classifier(candidates, text, lang)
    # the heuristic finds no evidence for unseen units: keep a deterministic pick
    return chosen if chosen is not None else candidates[0]


###############################################################################
def disambiguate_unit(
    unit_surface, text, lang="en_US", classifier_path=None, context=None, prefix=False
):
    """
    Resolve ambiguity between units with same names, symbols or abbreviations.
    :param classifier_path: directory of a potion model to use instead
        of the default backend
    :param context: the quantity's position for the model backends, see
        parser.disambiguation_context
    :param prefix: the symbol is written before the amount, so it is a
        currency ("R200" is rand, not roentgen)
    :returns (str) unit name of the resolved unit
    """
    units_ = load.units(lang)
    if prefix:
        candidates = units_.prefix_symbols.get(
            unit_surface
        ) or units_.prefix_symbols_lower.get(unit_surface.lower())
    else:
        candidates = (
            units_.surfaces.get(unit_surface)
            or units_.symbols.get(unit_surface)
            or units_.surfaces_lower.get(unit_surface.lower())
            or units_.symbols_lower.get(unit_surface.lower())
        )
    if not candidates:
        return "unk"
    if len(candidates) == 1:
        return next(iter(candidates)).name
    return _choose(unit_surface, text, candidates, lang, context, classifier_path).name


###############################################################################
def disambiguate_entity(key, text, lang="en_US", classifier_path=None, context=None):
    """
    Resolve ambiguity between entities with same dimensionality.
    :param classifier_path, context: see disambiguate_unit
    :returns the Entity, or None if no entity has this dimensionality
    """
    derived = load.entities(lang).derived.get(key)
    if not derived:
        return None
    if len(derived) == 1:
        return next(iter(derived))
    return _choose(None, text, derived, lang, context, classifier_path)
