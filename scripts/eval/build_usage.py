#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build quantulum3/_lang/en_US/train/usage.json, the synthetic usage sentences
the potion/bge backends (and TF-IDF) train on, from
- results/synthetic_claude/part_*.json (written by Claude subagents), and
- results/synthetic_sol/*.json (written by Sol 6.2 via codex exec).

Each entry: {"text", "unit", "surface", "quantity", "source"}; "surface" is
null for entity labels (ambiguous by dimensionality, e.g. kg/m³). Sentences are
dropped if the quantity (number + surface) cannot be located, if they are
duplicates, or if they overlap with a test set (challenge set and, if
present, the natural web sentences; token Jaccard > 0.5).

    uv run --with tabulate python scripts/eval/build_usage.py [--sources claude,sol]
"""

import argparse
import collections
import glob
import json
import re
from pathlib import Path

from tabulate import tabulate

from quantulum3 import language

HERE = Path(__file__).parent
RES = HERE / "results"
NUMBER = (
    r"(?:\d[\d,.]*(?:\s?(?:thousand|million|billion|trillion))?"
    r"|\b(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|"
    r"twenty|thirty|forty|fifty|sixty|hundred|thousand|half|a few|several|a dozen)\b)"
)


def tokens(s):
    return set(re.findall(r"\w+", s.lower()))


def locate(text, surface, quantity=None):
    """Exact quantity substring (number + surface) in text, or None."""
    if quantity and quantity in text and surface in quantity:
        return quantity
    tail = r"(?![A-Za-z])" if surface[-1].isalpha() else ""
    m = re.search(NUMBER + r"[\s -]?" + re.escape(surface) + tail, text)
    return m.group(0) if m else None


def load_sources(sources):
    rows = []
    if "claude" in sources:
        for f in sorted(glob.glob(str(RES / "synthetic_claude" / "part_*.json"))):
            for s in json.load(open(f)):
                rows.append(dict(s, source="claude"))
    if "sol" in sources:
        for f in sorted(glob.glob(str(RES / "synthetic_sol" / "*.json"))):
            for s in json.load(open(f)):
                rows.append(dict(s, source="sol"))
    return rows


def test_sentences():
    tests = [x["text"] for x in json.load(open(HERE / "disambiguation_challenge.json"))]
    natural = HERE / "natural_sentences.json"
    if natural.exists():
        tests += [x["text"] for x in json.load(open(natural))]
    return [tokens(t) for t in tests]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="claude,sol")
    ap.add_argument("--out", default=str(language.topdir("en_US").joinpath("train", "usage.json")))
    args = ap.parse_args()
    tests = test_sentences()
    seen, out, stats = set(), [], collections.Counter()
    per = collections.Counter()
    # candidate set of each (gold, surface); a source contributes to a set
    # only if it covers all of the set's labels (one-sided data would bias
    # the classifier, e.g. Claude has no "second" sentences)
    jobs = [j for f in sorted(glob.glob(str(RES / "synthetic_claude" / "jobs_*.json"))) for j in json.load(open(f))]
    set_of = {(j["gold"], s): tuple(j["candidates"]) for j in jobs for s in j["surfaces"]}
    is_entity = {(j["gold"], s): j["is_entity"] for j in jobs for s in j["surfaces"]}
    rows_in = load_sources(args.sources.split(","))
    covered = collections.defaultdict(set)
    for r in rows_in:
        covered[(r["source"], set_of[(r["gold"], r["surface"])])].add(r["gold"])
    for r in rows_in:
        cands = set_of[(r["gold"], r["surface"])]
        r["complete"] = covered[(r["source"], cands)] >= set(cands)
    for s in rows_in:
        if not s["complete"]:
            stats["source misses a label of the candidate set"] += 1
            continue
        if s["text"] in seen:
            stats["duplicate"] += 1
            continue
        seen.add(s["text"])
        q = locate(s["text"], s["surface"], s.get("quantity"))
        if q is None:
            stats["quantity not found"] += 1
            continue
        t = tokens(s["text"])
        if any(len(t & c) / len(t | c) > 0.5 for c in tests):
            stats["overlap with a test set"] += 1
            continue
        stats["kept"] += 1
        per[(s["gold"], s["source"])] += 1
        # entity disambiguation (e.g. kg/m³: density or concentration) gets no
        # surface at inference, so training must not see one either
        entity = is_entity[(s["gold"], s["surface"])]
        out.append({"text": s["text"], "unit": s["gold"], "surface": None if entity else s["surface"],
                    "quantity": q, "source": s["source"]})
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(dict(stats), "->", args.out)
    labels = sorted({g for g, _ in per})
    rows = [{"label": g, "claude": per[(g, "claude")], "sol": per[(g, "sol")]} for g in labels]
    print(tabulate(rows, headers="keys", tablefmt="github"))


if __name__ == "__main__":
    main()
