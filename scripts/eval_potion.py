#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate a potion disambiguation model on the held-out test sets in data/test/:
- natural: real web sentences (data/test/natural_sentences.json), with a
  deterministic 50/50 stratified nat-dev / nat-test split
- challenge: hand-written disambiguation sentences (data/test/disambiguation_challenge.json)
- paired: pairs of conflicting readings of the same surface joined into one text
- real: real web sentences with an ambiguous unit, in their natural mix of
  readings (data/test/real_sentences.json, labelled by two agreeing blind
  LLM passes), unlike the per-reading balanced natural set
- e2e: quantulum3's end-to-end parser tests (quantities + ambiguity)

Example:
    uv run --extra potion python -u scripts/eval_potion.py
    uv run --extra potion python -u scripts/eval_potion.py --model path/to/model_dir
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from quantulum3 import load, parser
from quantulum3 import model_disambiguation as md
from quantulum3.tests.test_setup import load_quantity_tests

ROOT = Path(__file__).resolve().parent.parent
TEST_DATA = ROOT / "data" / "test"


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


def natural_items():
    items = []
    for x in json.load((TEST_DATA / "natural_sentences.json").open(encoding="utf-8")):
        pos = x["text"].find(x["quantity"])
        span = (pos, pos + len(x["quantity"])) if pos >= 0 else None
        items.append(
            {
                "set": "natural",
                "text": x["text"],
                "surface": x["surface"] if not x.get("key") else None,
                "key": x.get("key"),
                "gold": x["gold"],
                "span": span,
                "set_id": x["set_id"],
            }
        )
    return items


def challenge_items():
    items = []
    for x in json.load(
        (TEST_DATA / "disambiguation_challenge.json").open(encoding="utf-8")
    ):
        surface = x.get("surface")
        span = md.locate_quantity(x["text"], surface) if surface else None
        items.append(
            {
                "set": "challenge",
                "text": x["text"],
                "surface": surface,
                "key": x.get("key"),
                "gold": x["gold"],
                "span": span,
            }
        )
    return items


def real_items():
    return [
        {
            "set": "real",
            "text": x["text"],
            "surface": x["surface"],
            "key": None,
            "gold": x["gold"],
            "span": md.locate_quantity(x["text"], x["quantity"]),
        }
        for x in json.load((TEST_DATA / "real_sentences.json").open(encoding="utf-8"))
    ]


def paired_items(items, per_set=8):
    by_set = {}
    for it in items:
        if it["span"] is None:
            continue
        key = tuple(c.name for c in candidates_for(it))
        by_set.setdefault((key, it["surface"]), []).append(it)
    out = []
    for (_, _), group in sorted(by_set.items(), key=lambda kv: str(kv[0])):
        golds = sorted({g["gold"] for g in group})
        if len(golds) < 2:
            continue
        first = [g for g in group if g["gold"] == golds[0]]
        second = [g for g in group if g["gold"] != golds[0]]
        for a, b in list(zip(first, second))[:per_set]:
            text = a["text"] + " " + b["text"]
            shift = len(a["text"]) + 1
            for it, span in (
                (a, a["span"]),
                (b, (b["span"][0] + shift, b["span"][1] + shift)),
            ):
                out.append(
                    {
                        "set": "paired",
                        "text": text,
                        "surface": it["surface"],
                        "key": it.get("key"),
                        "gold": it["gold"],
                        "span": span,
                        "set_id": it.get("set_id"),
                    }
                )
    return out


def acc(rows):
    p = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    return p, 1.96 * math.sqrt(p * (1 - p) / len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default=None,
        help="model directory (default: packaged quantulum3/_lang/en_US/potion)",
    )
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    model_dir = Path(args.model) if args.model else md.model_dir("potion", "en_US")
    backend = md.PotionBackend(model_dir, threads=args.threads)
    natural, challenge = natural_items(), challenge_items()
    items = natural + challenge + paired_items(natural + challenge) + real_items()

    rows = []
    for it in items:
        cands = candidates_for(it)
        t0 = time.perf_counter()
        idx = backend.choose(it["surface"], it["text"], cands, it["span"])
        dt = (time.perf_counter() - t0) * 1000
        rows.append(dict(it, pred=cands[idx].name, ms=dt))

    md.set_backend(backend)
    try:
        e2e = {}
        for amb in (True, False):
            tests = load_quantity_tests(amb)
            ok = sum(parser.parse(t["req"]) == t["res"] for t in tests)
            e2e["e2e-ambiguity" if amb else "e2e-quantities"] = "{}/{}".format(
                ok, len(tests)
            )
    finally:
        md.set_backend("auto")

    print(
        "Model: {} ({:.1f} MB)".format(
            model_dir, (model_dir / "model.onnx").stat().st_size / 1e6
        )
    )
    for s in ("natural", "challenge", "paired", "real"):
        sub = [r for r in rows if r["set"] == s]
        p, ci = acc(sub)
        extra = ""
        if s == "natural":
            counts, dev_r, test_r = {}, [], []
            for r in sub:
                k = (r.get("set_id"), r["gold"])
                i = counts.get(k, 0)
                counts[k] = i + 1
                (dev_r if i % 2 == 0 else test_r).append(r)
            extra = " (dev {:.1%}, test {:.1%})".format(acc(dev_r)[0], acc(test_r)[0])
        print("  {:10s} (n={:3d}): {:.1%} ±{:.1%}{}".format(s, len(sub), p, ci, extra))
    ms = sorted(r["ms"] for r in rows)
    print("  e2e: {}".format(e2e))
    print(
        "  latency: median {:.2f} ms, p95 {:.2f} ms".format(
            statistics.median(ms), ms[int(0.95 * len(ms))]
        )
    )


if __name__ == "__main__":
    main()
