# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` training-data utilities for unit/entity disambiguation.

The TF-IDF classifier that used to live here was replaced by the model
backend in :mod:`quantulum3.model_disambiguation` (potion); what
remains are the helpers to find ambiguous units and to download and clean
the Wikipedia training pages.
"""

import json
import logging
import re

from . import language, load

try:
    import wikipedia
except ImportError:
    wikipedia = None


_LOGGER = logging.getLogger(__name__)


###############################################################################
def ambiguous_units(lang="en_US"):  # pragma: no cover
    """
    Determine ambiguous units
    :return: list ( tuple( key, list (Unit) ) )
    """
    ambiguous = [
        i for i in list(load.units(lang).surfaces_all.items()) if len(i[1]) > 1
    ]
    ambiguous += [i for i in list(load.units(lang).symbols.items()) if len(i[1]) > 1]
    ambiguous += [i for i in list(load.entities(lang).derived.items()) if len(i[1]) > 1]
    return ambiguous


###############################################################################
def download_wiki(store=True, lang="en_US"):  # pragma: no cover
    """
    Download WikiPedia pages of ambiguous units.
    @:param store (bool) store wikipedia data in wiki.json file
    """
    if not wikipedia:
        print("Cannot download wikipedia pages. Install package wikipedia first.")
        return

    wikipedia.set_lang(lang[:2])

    ambiguous = ambiguous_units()
    pages = set([(j.name, j.uri) for i in ambiguous for j in i[1]])

    print()
    objs = []
    for num, page in enumerate(pages):
        obj = {
            "_id": page[1],
            "url": "https://{}.wikipedia.org/wiki/{}".format(lang[:2], page[1]),
            "clean": page[1].replace("_", " "),
        }

        print("---> Downloading %s (%d of %d)" % (obj["clean"], num + 1, len(pages)))

        obj["text"] = wikipedia.page(obj["clean"], auto_suggest=False).content
        obj["unit"] = page[0]
        objs.append(obj)

    objs = clean_wiki_pages(objs, lang)
    path = language.topdir(lang).joinpath("train/wiki.json")
    if store:
        with path.open("w") as wiki_file:
            json.dump(objs, wiki_file, indent=4, sort_keys=True)

    print("\n---> All done.\n")
    return objs


###############################################################################
_DISPLAYSTYLE = "{\\displaystyle"
_BOILERPLATE = re.compile(
    r"^==+\s*(See also|References|External links|Notes|Further reading|Bibliography"
    r"|Sources|Citations|Footnotes|Notes and references)\s*==+\s*$",
    re.M,
)
_HEADING = re.compile(r"^=+.*=+$")


def _strip_displaystyle(text):
    """
    Remove `{\\displaystyle ...}` LaTeX fragments (balanced braces, escaped
    braces \\{ \\} ignored). An unbalanced fragment is removed up to the end
    of its line only, never the rest of the page.
    """
    out, i = [], 0
    while True:
        j = text.find(_DISPLAYSTYLE, i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        depth, k = 0, j
        line_end = text.find("\n", j)
        line_end = len(text) if line_end < 0 else line_end
        while k < line_end:
            if text[k] == "\\" and k + 1 < line_end and text[k + 1] in "{}":
                k += 2
                continue
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
            if depth == 0:
                break
        i = k


def _label_terms(label, lang):
    """
    Words (names and surfaces incl. plurals, e.g. "feet", "minutes of arc")
    and symbols of a unit/entity label.
    """
    units_ = load.units(lang)
    words, symbols = {label.lower()}, set()
    # "volume (lumber)" is also mentioned as "lumber"
    words |= {w.lower() for w in re.findall(r"\((.+?)\)", label)}
    unit = units_.names.get(label)
    if unit is not None:
        words |= {s.lower() for s in unit.surfaces}
        words |= {surf.lower() for surf, us in units_.surfaces.items() if unit in us}
        symbols |= set(unit.symbols)
    return words, symbols


def _count_mentions(text, words, symbols, exclude=()):
    """
    Mentions of `words` (case-insensitive, whole words) and of `symbols`
    after a number ("3 kb", "9'"), so that symbols such as inch's "in" do not
    match ordinary words. Phrases in `exclude` (e.g. a competitor's
    "short ton" when counting "ton") are removed first.
    """
    lower = text.lower()
    for phrase in sorted(exclude, key=len, reverse=True):
        lower = re.sub(r"\b" + re.escape(phrase) + r"\b", " ", lower)
        text = re.sub(r"(?i)\b" + re.escape(phrase) + r"\b", " ", text)
    n = sum(len(re.findall(r"\b" + re.escape(w) + r"\b", lower)) for w in words)
    n += sum(
        len(re.findall(r"\d\s?" + re.escape(s) + r"(?![\w])", text)) for s in symbols
    )
    return n


def clean_wiki_pages(objs, lang="en_US", min_chars=80, min_page_chars=300):
    """
    Clean downloaded Wikipedia pages (see scripts/clean_wiki.py):
    - remove `{\\displaystyle ...}` LaTeX fragments and headings,
    - cut boilerplate sections (See also, References, External links, ...),
    - keep only paragraphs that mention the label itself at least as often as
      any competing unit of the same ambiguous surface, so that each paragraph
      is actually about its label (pages are labelled per page, and several
      labels share one page, e.g. fluidity and kinematic viscosity). Only
      names, surfaces and symbols (after a number) that no competitor shares count,
      except on a page that no competitor uses (e.g. "Second" for second vs.
      second of arc), where the shared name counts too,
    - drop pages with less than `min_page_chars` of text left.
    """
    # competitors: labels sharing an ambiguous surface/symbol/dimension key
    competitors = {}
    for _, cands in ambiguous_units(lang):
        names = {c.name for c in cands}
        for n in names:
            competitors.setdefault(n, set()).update(names - {n})
    terms = {}
    for obj in objs:
        for name in {obj["unit"]} | competitors.get(obj["unit"], set()):
            if name not in terms:
                terms[name] = _label_terms(name, lang)
    page_labels = {}
    for obj in objs:
        page_labels.setdefault(obj["_id"], set()).add(obj["unit"])
    cleaned = []
    for obj in objs:
        label = obj["unit"]
        others = competitors.get(label, set())
        dedicated = not (page_labels[obj["_id"]] & others)
        # terms shared with a competitor do not tell the readings apart
        shared_w = set().union(*[terms[o][0] for o in others]) if others else set()
        shared_s = set().union(*[terms[o][1] for o in others]) if others else set()
        own_w, own_s = terms[label][0] - shared_w, terms[label][1] - shared_s
        if dedicated:
            own_w, own_s = terms[label]
        text = _strip_displaystyle(obj["text"])
        match = _BOILERPLATE.search(text)
        if match:
            text = text[: match.start()]
        kept = []
        for par in (p.strip() for p in text.split("\n")):
            if len(par) < min_chars or _HEADING.match(par):
                continue
            # a competitor's longer name containing one of our words ("short
            # ton" for "ton", "minutes of arc" for "minute") is not our mention
            longer = {
                w
                for o in others
                for w in terms[o][0] - terms[label][0]
                if any(re.search(r"\b" + re.escape(x) + r"\b", w) for x in own_w)
            }
            own = _count_mentions(par, own_w, own_s, exclude=longer)
            rival = max(
                [
                    _count_mentions(
                        par,
                        terms[o][0] - terms[label][0],
                        terms[o][1] - terms[label][1],
                    )
                    for o in others
                ]
                or [0]
            )
            if own > 0 and own >= rival:
                kept.append(re.sub(r"[ \t]+", " ", par))
        if sum(len(p) for p in kept) >= min_page_chars:
            cleaned.append(dict(obj, text="\n".join(kept)))
    return cleaned
