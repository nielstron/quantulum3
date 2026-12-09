# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` disambiguation functions.

Ambiguous units/entities are resolved by the model backend from
:mod:`quantulum3.model_disambiguation` (potion by default; see
`model_disambiguation.set_backend`), and by a word-overlap
heuristic (`heuristic_choice`) when no model is available.
"""

from . import load
from . import model_disambiguation as md


def heuristic_choice(candidates, text, lang="en_US"):
    """
    Without a model: the candidate whose training examples share the most
    words with `text`, relative to the length of the examples (in
    characters); the first candidate if none shares a word.
    """
    examples = load.training_set(lang)

    def score(candidate):
        count = total = 0
        for example in examples:
            if example["unit"] == candidate.name:
                total += len(example["text"])
                count += sum(word in text for word in example["text"].split(" "))
        return (count / total if total else 0, count)

    return max(candidates, key=score)


def _choose(surface, text, candidates, lang, context, classifier_path):
    """
    Pick one of the candidates: the only one, or with the backend in
    `classifier_path` (a potion model directory) or the configured default
    backend, else with the heuristic. `context` (see
    parser.disambiguation_context) holds the quantity's span in the parser's
    normalized text and in the raw text; the backend gets the form it was
    trained with.
    """
    if len(candidates) == 1:
        return next(iter(candidates))
    candidates = sorted(candidates, key=lambda c: c.name)
    if classifier_path is not None:
        backend = md.load_backend(classifier_path)
    else:
        backend = md.get_backend(lang)
    if backend is not None:
        ctx_text, span = context if context is not None else (text, None)
        return candidates[backend.choose(surface, ctx_text, candidates, span)]
    return heuristic_choice(candidates, text, lang)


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
    candidates = load.units(lang).candidates(unit_surface, prefix)
    if not candidates:
        return "unk"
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
    return _choose(None, text, derived, lang, context, classifier_path)
