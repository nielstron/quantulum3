#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` unit and entity loading functions.
"""

import functools
import json
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, List, Tuple, Union

from . import classes as c
from . import language

TOPDIR = Path(__file__).parent

###############################################################################
_CACHED_FUNCTIONS = []


def cached(funct):
    """
    Decorator for caching language specific data (units, entities, regexes)
    until the next `clear_cache`.
    """
    funct = functools.cache(funct)
    _CACHED_FUNCTIONS.append(funct)
    return funct


def clear_cache():
    for funct in _CACHED_FUNCTIONS:
        funct.cache_clear()


def clear_caches():
    clear_cache()
    from . import model_disambiguation

    model_disambiguation.clear_cache()


###############################################################################
@dataclass(frozen=True)
class Sources:
    """
    Which unit (or entity) definitions are loaded. They are merged in this
    order, later ones overriding earlier ones:
    - general: quantulum3/units.json (entities.json)
    - per_language: quantulum3/_lang/<lang>/units.json (entities.json)
    - additional: definitions added with add_custom_unit (add_custom_entity)
    - custom: dicts or json files given to load_custom_units
      (load_custom_entities) or CustomQuantities
    """

    general: bool = True
    per_language: bool = True
    additional: bool = True
    custom: Tuple[Union[str, Path, dict], ...] = ()

    def definitions(self, filename, additional, lang):
        definitions = []
        if self.general:
            definitions.append(TOPDIR / filename)
        if self.per_language:
            definitions.append(language.topdir(lang) / filename)
        if self.additional:
            definitions.append(additional)
        definitions.extend(self.custom)
        return definitions


UNIT_SOURCES = Sources()
ENTITY_SOURCES = Sources()
ADDITIONAL_UNITS = defaultdict(dict)
ADDITIONAL_ENTITIES = defaultdict(dict)


def reset_quantities():
    """
    Load the default units and entities again (after load_custom_units or
    load_custom_entities). Definitions added with add_custom_unit or
    add_custom_entity are kept.
    """
    global UNIT_SOURCES, ENTITY_SOURCES
    UNIT_SOURCES, ENTITY_SOURCES = Sources(), Sources()
    clear_cache()


class CustomQuantities:
    def __init__(
        self,
        custom_units: List[Union[str, Path]] = None,
        custom_entities: List[Union[str, Path]] = None,
        use_general_units: bool = False,
        use_language_units: bool = False,
        use_additional_units: bool = True,
        use_general_entities: bool = False,
        use_language_entities: bool = False,
        use_additional_entities: bool = True,
    ):
        """
        Load custom unites and entities into Quantulum via a context manager.

        :param custom_units: list of paths to custom units
        :param custom_entities: list of paths to custom entities
        :param use_general_units: Whether to also load the general units, by default False
        :param use_language_units: Whether to also load the language specific units, by default False
        :param use_additional_units: Whether to also load the additional units, by default True
        """
        self.custom_units = custom_units
        self.custom_entities = custom_entities
        self.use_general_units = use_general_units
        self.use_language_units = use_language_units
        self.use_additional_units = use_additional_units
        self.use_general_entities = use_general_entities
        self.use_language_entities = use_language_entities
        self.use_additional_entities = use_additional_entities

    def __enter__(self):
        self.previous_sources = UNIT_SOURCES, ENTITY_SOURCES

        if self.custom_units:
            load_custom_units(
                self.custom_units,
                use_general_units=self.use_general_units,
                use_language_units=self.use_language_units,
                use_additional_units=self.use_additional_units,
            )

        if self.custom_entities:
            load_custom_entities(
                self.custom_entities,
                use_general_entities=self.use_general_entities,
                use_language_entities=self.use_language_entities,
                use_additional_entities=self.use_additional_entities,
            )

    def __exit__(self, exc_type, exc_value, exc_tb):
        global UNIT_SOURCES, ENTITY_SOURCES
        UNIT_SOURCES, ENTITY_SOURCES = self.previous_sources
        clear_cache()


def reject_duplicate_keys(object_pairs: List[Tuple[str, Any]]):
    """json object_pairs_hook: a name defined twice in one file is an error"""
    keys = [x[0] for x in object_pairs]
    assert len(set(keys)) == len(
        keys
    ), "Dictionary has entries with same name: {}".format(
        [object_pairs[i] for i, k in enumerate(keys) if keys.count(k) > 1]
    )
    return dict(object_pairs)


###############################################################################
@cached
def _get_load(lang="en_US"):
    return language.get("load", lang)


def _load_json_dict(path_or_string: Union[Path, str, dict]):
    """A definitions dict, json file (path ending in .json) or json string"""
    if isinstance(path_or_string, dict):
        return path_or_string
    if isinstance(path_or_string, Path) or path_or_string.endswith(".json"):
        path_or_string = Path(path_or_string).read_text(encoding="utf-8")
    return json.loads(path_or_string, object_pairs_hook=reject_duplicate_keys)


###############################################################################
def to_int_iff_int(value):
    """
    Returns int type number if the value is an integer value
    :param value:
    :return:
    """
    try:
        if int(value) == value:
            return int(value)
    except (TypeError, ValueError):
        pass
    return value


def pluralize(singular, count=None, lang="en_US"):
    # Make spelling integers more natural
    count = to_int_iff_int(count)
    return _get_load(lang).pluralize(singular, count)


def number_to_words(count, lang="en_US"):
    # Make spelling integers more natural
    count = to_int_iff_int(count)
    return _get_load(lang).number_to_words(count)


###############################################################################
# Metric and binary prefixes: their word and size
METRIC_PREFIXES = {
    "Y": ("yotta", Fraction(10) ** 24),
    "Z": ("zetta", Fraction(10) ** 21),
    "E": ("exa", Fraction(10) ** 18),
    "P": ("peta", Fraction(10) ** 15),
    "T": ("tera", Fraction(10) ** 12),
    "G": ("giga", Fraction(10) ** 9),
    "M": ("mega", Fraction(10) ** 6),
    "k": ("kilo", Fraction(10) ** 3),
    "h": ("hecto", Fraction(10) ** 2),
    "da": ("deca", Fraction(10) ** 1),
    "d": ("deci", Fraction(10) ** -1),
    "c": ("centi", Fraction(10) ** -2),
    "m": ("milli", Fraction(10) ** -3),
    "µ": ("micro", Fraction(10) ** -6),
    "n": ("nano", Fraction(10) ** -9),
    "p": ("pico", Fraction(10) ** -12),
    "f": ("femto", Fraction(10) ** -15),
    "a": ("atto", Fraction(10) ** -18),
    "z": ("zepto", Fraction(10) ** -21),
    "y": ("yocto", Fraction(10) ** -24),
    "Ki": ("kibi", Fraction(2) ** 10),
    "Mi": ("mebi", Fraction(2) ** 20),
    "Gi": ("gibi", Fraction(2) ** 30),
    "Ti": ("tebi", Fraction(2) ** 40),
    "Pi": ("pebi", Fraction(2) ** 50),
    "Ei": ("exbi", Fraction(2) ** 60),
    "Zi": ("zebi", Fraction(2) ** 70),
    "Yi": ("yobi", Fraction(2) ** 80),
}


###############################################################################
def get_key_from_dimensions(derived):
    """
    Translate dimensionality into key for DERIVED_UNI and DERIVED_ENT dicts.
    """

    return tuple((i["base"], i["power"]) for i in derived)


###############################################################################
class Entities:
    def __init__(self, entity_dicts: List[Union[Path, str, dict]]):
        """
        Load entities from JSON file.
        """

        # Merge entity dictionarys
        all_entities = defaultdict(dict)
        for ed in entity_dicts:
            for new_name, new_ent in _load_json_dict(ed).items():
                all_entities[new_name].update(new_ent)

        self.names = dict(
            (
                name,
                c.Entity(
                    name=name,
                    dimensions=props.get("dimensions", []),
                    uri=props.get("URI"),
                ),
            )
            for name, props in all_entities.items()
        )

        # Generate derived units
        derived_ent = defaultdict(set)
        for entity in self.names.values():
            if not entity.dimensions:
                continue
            perms = self.get_dimension_permutations(entity.dimensions)
            for perm in perms:
                key = get_key_from_dimensions(perm)
                derived_ent[key].add(entity)

        self.derived = derived_ent

    def __getitem__(self, item):
        return self.names[item]

    def get_dimension_permutations(self, derived):
        """
        Get all possible dimensional definitions for an entity.
        """

        new_derived = defaultdict(int)
        for item in derived:
            new = self.names[item["base"]].dimensions
            if new:
                for new_item in new:
                    new_derived[new_item["base"]] += new_item["power"] * item["power"]
            else:
                new_derived[item["base"]] += item["power"]

        expanded = sorted(
            ({"base": base, "power": power} for base, power in new_derived.items()),
            key=lambda x: x["base"],
        )
        derived = sorted(derived, key=lambda x: x["base"])
        return [expanded] if expanded == derived else [expanded, derived]


@cached
def entities(lang: str = "en_US") -> Entities:
    """
    Cached entity object, loaded from ENTITY_SOURCES

    Parameters
    ----------
    lang : str
        Language code, loads the default and language specific entities.
    """
    return Entities(
        ENTITY_SOURCES.definitions("entities.json", ADDITIONAL_ENTITIES, lang)
    )


###############################################################################
def get_derived_units(names):
    """
    Create dictionary of unit dimensions.
    """

    derived_uni = {}

    for name in names:
        key = get_key_from_dimensions(names[name].dimensions)
        derived_uni[key] = names[name]
        plain_derived = [{"base": name, "power": 1}]
        key = get_key_from_dimensions(plain_derived)
        derived_uni[key] = names[name]
        if not names[name].dimensions:
            names[name].dimensions = plain_derived
        names[name].dimensions = [
            {"base": names[i["base"]].name, "power": i["power"]}
            for i in names[name].dimensions
        ]

    return derived_uni


###############################################################################
def compound_sizes(unit_dict):
    """
    Units of compound quantities ("6ft2in", "1 hour 30 minutes", "1 m 20 cm")
    and their chain and size in the smallest unit of their chain: "foot" ->
    (chain, 12). A chain are the units linked by their "subunit", how many of
    which smaller unit are one of them ("foot": [12, "inch"]), and the units
    of a unit with metric prefixes: a kilometre is 1000 metres, a metre 100
    centimetres.
    """
    # links[a][b]: how many b are one a
    links = defaultdict(dict)
    for name, unit in unit_dict.items():
        if "subunit" in unit:
            count, small = unit["subunit"]
            links[name][small] = Fraction(count)
            links[small][name] = 1 / Fraction(count)
        for word, size in METRIC_PREFIXES.values():
            base = name[len(word) :]
            if (
                name.startswith(word)
                and base in unit_dict
                and unit_dict[base]["entity"] == unit["entity"]
            ):
                links[name][base] = size
                links[base][name] = 1 / size
    sizes, chains = {}, 0
    for start in links:
        if start in sizes:
            continue
        chain, todo = {start: Fraction(1)}, [start]
        while todo:
            name = todo.pop()
            for other, count in links[name].items():
                if other not in chain:
                    chain[other] = chain[name] / count
                    todo.append(other)
                assert chain[other] == chain[name] / count, (name, other)
        smallest = min(chain.values())
        sizes.update({name: (chains, size / smallest) for name, size in chain.items()})
        chains += 1
    return sizes


###############################################################################
class Units:
    def __init__(self, unit_dict_json: List[Union[str, Path, dict]], lang="en_US"):
        """
        Load units from JSON file.

        Parameters
        ----------
        unit_paths : List[Union[str, Path, dict]]
            Paths to unit JSON files.
        lang : str
            Language code, loads the default and language specific units.
        custom_entities : List[Union[Path, str, dict]]
            Paths to custom entity JSON files. If a list is provided, no default language
            or general entities will be loaded.
        """

        # names of all units
        self.names = {}
        self.symbols, self.symbols_lower = defaultdict(set), defaultdict(set)
        # symbols that only match in their case
        self.exact_symbols = set()
        self.surfaces, self.surfaces_lower = defaultdict(set), defaultdict(set)
        self.prefix_symbols, self.prefix_symbols_lower = defaultdict(set), defaultdict(
            set
        )
        self.lang = lang

        unit_dict = defaultdict(dict)
        for ud in unit_dict_json:
            for name, unit in _load_json_dict(ud).items():
                for nname, nunit in self.prefixed_units(name, unit):
                    unit_dict[nname].update(nunit)

        for name, unit in unit_dict.items():
            self.load_unit(name, unit)

        self.derived = get_derived_units(self.names)
        self.compound_sizes = compound_sizes(unit_dict)
        # symbols written with the dot of an abbreviation ("6 ft. 2 in.") and
        # symbols only inside a compound ("m" of "2h5m")
        self.abbreviations = {
            name: unit["abbreviations"]
            for name, unit in unit_dict.items()
            if "abbreviations" in unit
        }
        self.compound_symbols = {
            name: unit["compound_symbols"]
            for name, unit in unit_dict.items()
            if "compound_symbols" in unit
        }

        # surfaces of all units
        self.surfaces_all = self.surfaces.copy()
        self.surfaces_all.update(self.surfaces_lower)

    def __getitem__(self, name):
        return self.names[name]

    def candidates(self, surface, prefix=False):
        """
        The units written as `surface`, exact matches first, or None.
        `prefix`: the symbol is written before the amount, so it is a
        currency ("R200" is rand, not roentgen).
        """
        if prefix:
            return self.prefix_symbols.get(surface) or self.prefix_symbols_lower.get(
                surface.lower()
            )
        return (
            self.surfaces.get(surface)
            or self.symbols.get(surface)
            or self.surfaces_lower.get(surface.lower())
            or self.symbols_lower.get(surface.lower())
        )

    def load_unit(self, name, unit):
        # abbreviations are symbols, too
        unit = dict(
            unit, symbols=unit.get("symbols", []) + unit.get("abbreviations", [])
        )
        obj = c.Unit(
            name=name,
            surfaces=unit.get("surfaces", []),
            entity=entities(self.lang).names[unit["entity"]],
            uri=unit.get("URI"),
            symbols=unit.get("symbols", []),
            dimensions=unit.get("dimensions", []),
            currency_code=unit.get("currency_code"),
            lang=self.lang,
        )

        self.names[name] = obj

        for symbol in unit.get("symbols", []):
            self.symbols[symbol].add(obj)
            # "u" typed for "µ" only in its case: "10uF", but "3 UF" is no
            # microfarad
            if symbol[:1] == "u" and {"µ" + symbol[1:], "μ" + symbol[1:]} & set(
                unit.get("symbols", [])
            ):
                self.exact_symbols.add(symbol)
            else:
                self.symbols_lower[symbol.lower()].add(obj)
            if unit["entity"] == "currency":
                self.prefix_symbols[symbol].add(obj)
                self.prefix_symbols_lower[symbol.lower()].add(obj)

        for surface in unit.get("surfaces", []):
            self.surfaces[surface].add(obj)
            self.surfaces_lower[surface.lower()].add(obj)
            plural = pluralize(surface, lang=self.lang)
            self.surfaces[plural].add(obj)
            self.surfaces_lower[plural.lower()].add(obj)

    @staticmethod
    def prefixed_units(name, unit):
        yield name, unit
        # If SI-prefixes are given, add them
        for prefix in unit.get("prefixes", []):
            assert (
                prefix in METRIC_PREFIXES
            ), "Given prefix '{}' for unit '{}' not supported".format(prefix, name)
            assert (
                len(unit["dimensions"]) <= 1
            ), "Prefixing not supported for multiple dimensions in {}".format(name)

            uri = METRIC_PREFIXES[prefix][0].capitalize() + unit["URI"].lower()
            # we usually do not want the "_(unit)" postfix for prefixed units
            uri = uri.replace("_(unit)", "")

            # "u" is the usual way to type µ: "10uF"
            symbols = ["u", prefix] if prefix == "µ" else [prefix]
            yield METRIC_PREFIXES[prefix][0] + name, {
                "surfaces": [METRIC_PREFIXES[prefix][0] + i for i in unit["surfaces"]],
                "entity": unit["entity"],
                "URI": uri,
                "dimensions": [],
                "symbols": [p + i for i in unit["symbols"] for p in symbols],
            }


@cached
def units(lang: str = "en_US") -> Units:
    """
    Cached unit object, loaded from UNIT_SOURCES

    Parameters
    ----------
    lang : str
        Language code, loads the default and language specific units.
    """
    return Units(UNIT_SOURCES.definitions("units.json", ADDITIONAL_UNITS, lang), lang)


###############################################################################
@cached
def training_set(lang="en_US"):
    training_set_ = []

    path = language.topdir(lang).joinpath("train")
    for file in path.iterdir():
        if file.suffix == ".json":
            with file.open("r", encoding="utf-8") as train_file:
                training_set_ += json.load(train_file)

    return training_set_


###############################################################################
def add_custom_unit(name: str, **kwargs):
    """
    Adds a custom unit to the set of default units
    Note: causes a reload of all units
    :param name: Name of the unit to add, should preferably be unique,
    otherwise will overwrite attributes in existing units
    :param kwargs: properties of the unit as found in units.json, i.e. surfaces=["centimetre"]
    """
    ADDITIONAL_UNITS[name].update(kwargs)
    clear_cache()


def remove_custom_unit(name: str):
    """
    Removes a unit from the set of custom units
    Note: causes a reload of all units
    :param name: Name of the unit to remove. This will not affect units that are loaded per default.
    """
    ADDITIONAL_UNITS.pop(name)
    clear_cache()


def add_custom_entity(name: str, **kwargs):
    """
    Adds a custom entity to the set of default entities
    Note: causes a reload of all entities
    :param name: Name of the entity to add, should preferably be unique,
    otherwise will overwrite attributes in existing entities
    :param kwargs: properties of the entity as found in entities.json, i.e. surfaces=["centimetre"]
    """
    ADDITIONAL_ENTITIES[name].update(kwargs)
    clear_cache()


def remove_custom_entity(name: str):
    """
    Removes a entity from the set of custom entities
    Note: causes a reload of all entities
    :param name: Name of the entity to remove. This will not affect entities that are loaded per default.
    """
    ADDITIONAL_ENTITIES.pop(name)
    clear_cache()


def load_custom_units(
    unit_dict_json: List[Union[str, Path]],
    use_general_units: bool = False,
    use_language_units: bool = False,
    use_additional_units: bool = True,
):
    """
    Load custom units from a dictionary or json file.

    Parameters
    ----------
    unit_dict_json : List[Dict]
        A list of dictionaries or paths to json files containing the units to load.
    use_general_units : bool, optional
        Whether to also load the general units, by default False
    use_language_units : bool, optional
        Whether to also load the language specific units, by default False
    use_additional_units : bool, optional
        Whether to also load the additional units (from the add_custom_unit functions), by default True
    """

    global UNIT_SOURCES
    UNIT_SOURCES = Sources(
        use_general_units,
        use_language_units,
        use_additional_units,
        _as_tuple(unit_dict_json),
    )
    clear_cache()


def load_custom_entities(
    entity_dict_json: List[Union[str, Path]],
    use_general_entities: bool = False,
    use_language_entities: bool = False,
    use_additional_entities: bool = True,
):
    """
    Load custom entities from a dictionary or json file.

    Parameters
    ----------
    entity_dict_json : List[Dict]
        A list of dictionaries or paths to json files containing the entities to load.
    use_general_entities : bool, optional
        Whether to also load the general entities, by default False
    use_language_entities : bool, optional
        Whether to also load the language specific entities, by default False
    use_additional_entities : bool, optional
        Whether to also load the additional entities (from the add_custom_entity functions), by default True
    """

    global ENTITY_SOURCES
    ENTITY_SOURCES = Sources(
        use_general_entities,
        use_language_entities,
        use_additional_entities,
        _as_tuple(entity_dict_json),
    )
    clear_cache()


def _as_tuple(definitions):
    return tuple(definitions) if isinstance(definitions, list) else (definitions,)
