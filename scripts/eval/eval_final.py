#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Final evaluation of the supported disambiguation backends (potion, bge) against
today's TF-IDF classifier.

    uv run --extra bge --extra train --with tabulate --with snowballstemmer \
        python -u scripts/eval/eval_final.py [--backends ...]

Test sets
- natural: real web sentences, labels agreed by 3 independent annotators and
  sentences verified at their source URL (natural_sentences.json)
- challenge: the 102 hand-written sentences (disambiguation_challenge.json)
- wiki-heldout: every 5th paragraph of the *cleaned* Wikipedia pages; all
  trained backends here are trained without them
- e2e: the repo's parser tests (full parser.parse, quantity position from the
  parser)

Backends (all trained without the held-out Wikipedia paragraphs)
- tfidf-today: TF-IDF + SGD on dev's original training data
- tfidf-new: TF-IDF + SGD on the cleaned Wikipedia + usage sentences
- potion / potion-nospan / potion-claude / potion-sol: potion-base-8M + LR
  (nospan: without the quantity position; -claude / -sol: usage sentences of
  one author only)
- bge-raw (the shipped default) / bge / bge-nospan: fine-tuned bge-small,
  int8 ONNX, built by scripts/build_bge.py --heldout [--normalized-text |
  --no-span] --out results/final/<name> (-raw: trained on and given the text
  as written; bge: the parser's normalized text; potion-raw likewise)
"""

import time  # noqa: I001

_T0 = time.perf_counter()

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

from tabulate import tabulate

from quantulum3 import classifier as clf
from quantulum3 import language, load, parser
from quantulum3 import model_disambiguation as md
from quantulum3.tests.test_setup import load_quantity_tests

sys.path.insert(0, str(Path(__file__).parent))

HERE = Path(__file__).parent
RES = HERE / "results" / "final"
OUT = RES
DEV_COMMIT = "d3ea82c"  # dev before this study: original wiki.json
THREADS = 4
ALL = ["tfidf-today", "tfidf-new", "potion", "potion-raw", "potion-nospan", "potion-claude", "potion-sol",
       "bge", "bge-raw", "bge-nospan"]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


###############################################################################
# data
def unit_candidates(surface):
    units_ = load.units()
    return (
        units_.surfaces.get(surface)
        or units_.symbols.get(surface)
        or units_.surfaces_lower.get(surface.lower())
        or units_.symbols_lower.get(surface.lower())
    )


def candidates_for(item):
    if item.get("key"):
        cands = load.entities().derived.get(tuple(map(tuple, item["key"])))
    else:
        cands = unit_candidates(item["surface"])
    return sorted(cands, key=lambda c: c.name)


def heldout_split(per_label=6):
    """(reduced cleaned wiki pages, held-out paragraphs) from wiki.json."""
    wiki = json.load(language.topdir("en_US").joinpath("train", "wiki.json").open(encoding="utf-8"))
    sets = {}
    for key, cands in clf.ambiguous_units():
        sets.setdefault(tuple(sorted(c.name for c in cands)), key)
    reduced, items = [], []
    for page in wiki:
        paragraphs = md.wiki_paragraphs(page["text"])
        reduced.append(dict(page, text="\n".join(p for i, p in enumerate(paragraphs) if i % 5 != 2)))
        held = [p for i, p in enumerate(paragraphs) if i % 5 == 2][:per_label]
        for names, key in sets.items():
            if page["unit"] not in names:
                continue
            for p in held:
                item = {"set": "wiki-heldout", "text": p[:1500], "gold": page["unit"], "span": None}
                if isinstance(key, str):
                    item["surface"] = key
                else:
                    item["surface"], item["key"] = None, [list(k) for k in key]
                items.append(item)
    return reduced, items


def locate(text, surface):
    sys.path.insert(0, str(HERE))
    from build_usage import locate as loc

    q = loc(text, surface)
    if q is None:
        return None
    pos = text.find(q)
    return (pos, pos + len(q))


def challenge_items():
    items = []
    for x in json.load(open(HERE / "disambiguation_challenge.json")):
        surface = x.get("surface")
        span = locate(x["text"], surface) if surface else None
        items.append({"set": "challenge", "text": x["text"], "surface": surface, "key": x.get("key"), "gold": x["gold"], "span": span})
    return items


def natural_items():
    path = HERE / "natural_sentences.json"
    items = []
    if not path.exists():
        print("natural_sentences.json not built yet; skipping the natural set")
        return items
    for x in json.load(open(path)):
        pos = x["text"].find(x["quantity"])
        span = (pos, pos + len(x["quantity"])) if pos >= 0 else None
        items.append(
            {"set": "natural", "text": x["text"], "surface": x["surface"] if not x.get("key") else None,
             "key": x.get("key"), "gold": x["gold"], "span": span, "set_id": x["set_id"]}
        )
    return items


def paired_items(items, per_set=8):
    """
    Position stress test: join two sentences that use the same ambiguous
    surface with *different* meanings into one text ("A B") and score each
    quantity separately. Without the quantity position both get the same
    context, so at most one of each pair can be right (~50%).
    """
    by_set = {}
    for it in items:
        if it["span"] is None:
            continue
        key = tuple(c.name for c in candidates_for(it))
        by_set.setdefault((key, it["surface"]), []).append(it)
    out = []
    for (_, surface), group in sorted(by_set.items(), key=lambda kv: str(kv[0])):
        golds = sorted({g["gold"] for g in group})
        if len(golds) < 2:
            continue
        first = [g for g in group if g["gold"] == golds[0]]
        second = [g for g in group if g["gold"] != golds[0]]
        for a, b in list(zip(first, second))[:per_set]:
            text = a["text"] + " " + b["text"]
            shift = len(a["text"]) + 1
            for it, span in ((a, a["span"]), (b, (b["span"][0] + shift, b["span"][1] + shift))):
                out.append({"set": "paired", "text": text, "surface": it["surface"], "key": it.get("key"),
                            "gold": it["gold"], "span": span, "set_id": it.get("set_id")})
    return out


###############################################################################
# backends
class NoSpan(md.Backend):
    def __init__(self, backend):
        self.backend = backend
        self.text_mode = backend.text_mode

    def choose(self, surface, text, candidates, span=None):
        return self.backend.choose(surface, text, candidates, None)


def dev_training_set(reduced_cleaned):
    """dev's original training files, minus the held-out paragraphs."""
    orig = json.loads(
        subprocess.check_output(["git", "show", DEV_COMMIT + ":quantulum3/_lang/en_US/train/wiki.json"], cwd=HERE)
    )
    held = set()
    for page in json.load(language.topdir("en_US").joinpath("train", "wiki.json").open(encoding="utf-8")):
        for i, p in enumerate(md.wiki_paragraphs(page["text"])):
            if i % 5 == 2:
                held.add(norm(p))
    wiki = []
    for page in orig:
        kept = [p for p in page["text"].split("\n") if norm(p) not in held]
        wiki.append({"text": "\n".join(kept), "unit": page["unit"]})
    others = [
        ex
        for name in ("train.json", "similars.json")
        for ex in json.load(language.topdir("en_US").joinpath("train", name).open(encoding="utf-8"))
    ]
    return wiki + others


def usage(source=None):
    data = json.load(language.topdir("en_US").joinpath("train", "usage.json").open(encoding="utf-8"))
    return [u for u in data if source is None or u["source"] == source]


def make_backend(name, reduced):
    if name.startswith("tfidf"):
        import tfidf_baseline  # the removed TF-IDF classifier, eval only (needs snowballstemmer)
    if name == "tfidf-today":
        return tfidf_baseline.TfidfBackend(tfidf_baseline.train(dev_training_set(reduced)))
    if name == "tfidf-new":
        ts = [{"text": p["text"], "unit": p["unit"]} for p in reduced]
        for n in ("train.json", "similars.json"):
            ts += json.load(language.topdir("en_US").joinpath("train", n).open(encoding="utf-8"))
        ts += [{"text": u["text"], "unit": u["unit"]} for u in usage()]
        return tfidf_baseline.TfidfBackend(tfidf_baseline.train(ts))
    if name.startswith("potion"):
        from huggingface_hub import snapshot_download

        backend = md.PotionBackend(snapshot_download(md.PotionBackend.HF_MODEL))
        src = {"potion-claude": "claude", "potion-sol": "sol"}.get(name)
        raw = name == "potion-raw"
        examples = md.training_examples(wiki=reduced, usage=usage(src), normalized=not raw)
        backend.text_mode = "raw" if raw else "normalized"
        if name == "potion-nospan":
            examples = [dict(e, span=None) for e in examples]
        else:
            examples = md.pair_augment(examples)
        backend.fit(examples)
        return NoSpan(backend) if name == "potion-nospan" else backend
    if name.startswith("bge"):
        backend = md.BgeBackend(RES / name, threads=THREADS)
        return NoSpan(backend) if name == "bge-nospan" else backend
    raise KeyError(name)


###############################################################################
def run_direct(backend, items, label):
    rows = []
    for n, it in enumerate(items):
        cands = candidates_for(it)
        # the text form the backend was trained on (as parse() passes it)
        if backend.text_mode == "normalized":
            text, span = md.normalize(it["text"], it["span"])
        else:
            text, span = it["text"], it["span"]
        t0 = time.perf_counter()
        idx = backend.choose(it["surface"], text, cands, span)
        dt = (time.perf_counter() - t0) * 1000
        rows.append({k: it.get(k) for k in ("set", "set_id", "surface", "gold", "span")} | {
            "text": it["text"][:300], "pred": cands[idx].name, "candidates": [c.name for c in cands], "ms": dt})
        if (n + 1) % 100 == 0:
            print("  {}: {}/{}".format(label, n + 1, len(items)))
    return rows


def run_e2e(backend):
    md.set_backend(backend)
    out = {}
    try:
        for ambiguity in (True, False):
            tests = load_quantity_tests(ambiguity)
            ok = sum(parser.parse(t["req"]) == t["res"] for t in tests)
            out["e2e-ambiguity" if ambiguity else "e2e-quantities"] = [ok, len(tests)]
    finally:
        md.set_backend("auto")
    return out


def acc(rows):
    p = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    return p, 1.96 * math.sqrt(p * (1 - p) / len(rows))


def summarize(results):
    table = []
    for name, res in results.items():
        row = {"backend": name}
        for s in ("natural", "challenge", "wiki-heldout", "paired"):
            rows = [r for r in res["direct"] if r["set"] == s]
            if rows:
                p, ci = acc(rows)
                row["{} (n={})".format(s, len(rows))] = "{:.1%} ±{:.1%}".format(p, ci)
        for k, (ok, n) in res["e2e"].items():
            row[k] = "{}/{}".format(ok, n)
        ms = sorted(r["ms"] for r in res["direct"])
        row["median ms"] = "{:.2f}".format(statistics.median(ms))
        row["p95 ms"] = "{:.2f}".format(ms[int(0.95 * len(ms))])
        table.append(row)
    return tabulate(table, headers="keys", tablefmt="github")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default=",".join(ALL))
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    names = args.backends.split(",")
    reduced, wiki_items = heldout_split()
    natural, challenge = natural_items(), challenge_items()
    items = natural + challenge + wiki_items + paired_items(natural + challenge)
    print(
        "Final eval of {} on {} items ({} natural, {} challenge, {} wiki held-out) + repo parser tests; "
        "results -> {}".format(names, len(items), sum(i["set"] == "natural" for i in items),
                              sum(i["set"] == "challenge" for i in items), len(wiki_items), RES)
    )
    results = {}
    for i, name in enumerate(names):
        print("[{}/{}] backend {}".format(i + 1, len(names), name))
        t0 = time.perf_counter()
        backend = make_backend(name, reduced)
        print("  built in {:.1f}s".format(time.perf_counter() - t0))
        direct = run_direct(backend, items, name)
        e2e = run_e2e(backend)
        results[name] = {"direct": direct, "e2e": e2e}
        (RES / "{}.json".format(name)).write_text(json.dumps(results[name], indent=1))
        accs = {s: acc([r for r in direct if r["set"] == s])[0] for s in ("natural", "challenge", "wiki-heldout", "paired")
                if any(r["set"] == s for r in direct)}
        print("  done {}: {}, e2e {}".format(name, {k: "{:.1%}".format(v) for k, v in accs.items()}, e2e))
    text = summarize(results)
    print(text)
    (RES / "summary.md").write_text(text + "\n")
    print("final eval done")


if __name__ == "__main__":
    main()
