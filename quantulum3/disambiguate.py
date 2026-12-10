# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` disambiguation functions.

Ambiguous units/entities are resolved by the model backend from
:mod:`quantulum3.model_disambiguation` (potion by default; see
`model_disambiguation.set_backend`), and by a word-overlap
heuristic (`heuristic_choice`) when no model is available.
"""

from collections import Counter

from . import load
from . import model_disambiguation as md


@load.cached
def training_words(lang="en_US"):
    """
    Per unit, how often each word occurs in its training examples, and their
    length in characters
    """
    words, lengths = {}, {}
    for example in load.training_set(lang):
        unit = example["unit"]
        words.setdefault(unit, Counter()).update(example["text"].split(" "))
        lengths[unit] = lengths.get(unit, 0) + len(example["text"])
    return words, lengths


def heuristic_choice(candidates, text, lang="en_US"):
    """
    Without a model: the candidate whose training examples share the most
    words with `text`, relative to the length of the examples (in
    characters); the first candidate if none shares a word.
    """
    words, lengths = training_words(lang)

    def score(candidate):
        total = lengths.get(candidate.name, 0)
        count = sum(
            n for word, n in words.get(candidate.name, {}).items() if word in text
        )
        return (count / total if total else 0, count)

    return max(candidates, key=score)


def _backend(lang, classifier_path):
    """The model backend in `classifier_path`, else the default one, or None"""
    if classifier_path is not None:
        return md.load_backend(classifier_path)
    return md.get_backend(lang)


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
    backend = _backend(lang, classifier_path)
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


def derived_unit_base(unit_surface, base, lang="en_US"):
    """
    The unit of a symbol in a unit derived from others (with other units or a
    power): of a symbol that is a time or a length, the length, as times are
    written in full there ("N m", "kA/m" and "m2" are metres; minutes are
    "m/min")
    """
    candidates = load.units(lang).candidates(unit_surface) or ()
    times = {c.name for c in candidates if c.entity.name == "time"}
    others = [c for c in candidates if c.name not in times]
    if base in times and len(others) == 1 and others[0].entity.name == "length":
        return others[0].name
    return base


###############################################################################
def model_choice(surface, candidates, context, lang="en_US", classifier_path=None):
    """
    The one of `candidates` (units) that the model backend (see _choose)
    chooses for a quantity with the unit symbol `surface`, None without a
    model backend.
    :param context: (text, span) of the quantity, see disambiguate_unit
    """
    backend = _backend(lang, classifier_path)
    if backend is None:
        return None
    candidates = sorted(candidates, key=lambda c: c.name)
    text, span = context
    return candidates[backend.choose(surface, text, candidates, span)]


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
