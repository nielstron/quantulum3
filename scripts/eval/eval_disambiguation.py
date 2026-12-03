#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Round 1 of the study (REPORT.md section 4, results/*.json): compare the
TF-IDF classifier with small LLMs and sentence-embedding models on accuracy,
latency and cold start. Legacy: the final evaluation is eval_final.py.

    uv run --all-extras python -u scripts/eval/eval_disambiguation.py \
        --out scripts/eval/results

Eval sets
- challenge: hand-written natural sentences with an ambiguous unit surface
  (scripts/eval/disambiguation_challenge.json), direct disambiguation calls
- wiki-heldout: every 5th paragraph of the Wikipedia training pages is held
  out; trained backends (TF-IDF, embedding+LR) are retrained without them
- e2e-ambiguity / e2e-quantities: the repo's parser tests
  (quantities.ambiguity.json / quantities.json), full `parser.parse` calls
"""

import time  # noqa: I001

_T0 = time.perf_counter()

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from tabulate import tabulate

from quantulum3 import classifier as clf
from quantulum3 import language
from quantulum3 import load
from quantulum3 import model_disambiguation as md

import prototype_backends as pb  # noqa: E402  (scripts/eval is on sys.path when run as a script)
import tfidf_baseline  # noqa: E402
from quantulum3 import parser
from quantulum3.tests.test_setup import load_quantity_tests

HERE = Path(__file__).parent
THREADS = 4

LLMS = {
    "qwen3.5-0.8b": ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf"),
    "qwen3.5-2b": ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf"),
}
EMBEDDERS = {
    "potion-8m": "minishlab/potion-base-8M",
    "bge-small": "BAAI/bge-small-en-v1.5",
}
ALL_BACKENDS = [
    "tfidf",
    "heuristic",
    "potion-8m-lr",
    "bge-small-lr",
    "bge-small-zeroshot",
    "qwen3.5-0.8b",
    "qwen3.5-2b",
]


###############################################################################
# Baselines wrapped in the Backend interface
class HeuristicBackend(pb.Backend):
    """quantulum3's fallback without scikit-learn (word overlap)."""

    name = "heuristic"

    def choose(self, surface, text, candidates):
        from quantulum3.no_classifier import disambiguate_no_classifier

        chosen = disambiguate_no_classifier(candidates, text)
        return list(candidates).index(chosen) if chosen in candidates else 0


###############################################################################
# Eval data
def unit_candidates(surface):
    units_ = load.units()
    return (
        units_.surfaces.get(surface)
        or units_.symbols.get(surface)
        or units_.surfaces_lower.get(surface.lower())
        or units_.symbols_lower.get(surface.lower())
    )


def candidates_for(item):
    if item.get("surface") is not None:
        cands = unit_candidates(item["surface"])
    else:
        cands = load.entities().derived.get(tuple(map(tuple, item["key"])))
    return sorted(cands, key=lambda c: c.name)


def challenge_items():
    items = json.load(open(HERE / "disambiguation_challenge.json"))
    for it in items:
        it["set"] = "challenge"
        names = [c.name for c in candidates_for(it)]
        assert len(names) > 1 and it["gold"] in names, (it, names)
    return items


def heldout_split(per_unit=6):
    """
    Split the Wikipedia pages into training and held-out paragraphs.
    Returns (reduced training set, held-out eval items).
    """
    wiki = json.load(open(language.topdir("en_US").joinpath("train", "wiki.json")))
    others = [
        ex for ex in load.training_set() if ex["text"] not in {w["text"] for w in wiki}
    ]

    # one representative surface/key per distinct candidate set
    sets = {}
    for key, cands in clf.ambiguous_units():
        names = tuple(sorted(c.name for c in cands))
        sets.setdefault(names, key)

    reduced, items = list(others), []
    for page in wiki:
        paragraphs = md.wiki_paragraphs(page["text"])
        keep = [p for i, p in enumerate(paragraphs) if i % 5 != 2]
        held = [p for i, p in enumerate(paragraphs) if i % 5 == 2][:per_unit]
        reduced.append({"text": "\n".join(keep), "unit": page["unit"]})
        for names, key in sets.items():
            if page["unit"] not in names:
                continue
            for p in held:
                item = {"set": "wiki-heldout", "text": p[:1500], "gold": page["unit"]}
                if isinstance(key, str):
                    item["surface"] = key
                else:
                    item["key"] = [list(k) for k in key]
                items.append(item)
    return reduced, items


###############################################################################
# Backends
def synthetic_examples():
    path = HERE / "results" / "synthetic.json"
    return [{"text": s["text"], "unit": s["gold"]} for s in json.load(open(path))]


def make_backend(name, training_set=None, classifier_path=None, tag="full"):
    if name.endswith("+synth"):
        training_set = (training_set or load.training_set()) + synthetic_examples()
        backend = make_backend(name[: -len("+synth")], training_set=training_set)
        backend.name = name
        return backend
    if name == "potion-static":
        from huggingface_hub import snapshot_download

        backend = pb.StaticEmbeddingBackend(snapshot_download("minishlab/potion-base-8M"))
        head = HERE / "results" / "potion-static-head.npz"
        if training_set is None and head.exists() and os.environ.get("QUANTULUM_COLD_START"):
            backend.load(str(head))  # cold start: load the shipped head
            return backend
        backend.fit(training_set or load.training_set())
        if training_set is None:
            backend.save(str(head))
        return backend
    if name.startswith("ft-"):
        return pb.OnnxClassifierBackend(str(HERE / "results" / name), threads=THREADS)
    if name == "tfidf":
        return tfidf_baseline.TfidfBackend(tfidf_baseline.train(training_set or load.training_set()))
    if name == "heuristic":
        return HeuristicBackend()
    if name in LLMS:
        repo, fname = LLMS[name]
        return pb.LlamaCppBackend(repo, fname, n_threads=THREADS)
    for prefix, model in EMBEDDERS.items():
        if name.startswith(prefix + "-"):
            mode = name[len(prefix) + 1 :]
            cache = HERE / "results" / "emb-cache-{}.json".format(prefix)
            return pb.EmbeddingBackend(
                model,
                mode=mode,
                training_set=training_set or load.training_set(),
                threads=THREADS,
                cache_path=str(cache) if mode == "lr" else None,
            )
    raise KeyError(name)


def run_direct(backend, items, label):
    rows = []
    for n, item in enumerate(items):
        cands = candidates_for(item)
        t0 = time.perf_counter()
        idx = backend.choose(item.get("surface"), item["text"], cands)
        dt = time.perf_counter() - t0
        rows.append(
            {
                "set": item["set"],
                "text": item["text"][:200],
                "surface": item.get("surface"),
                "gold": item["gold"],
                "pred": cands[idx].name,
                "candidates": [c.name for c in cands],
                "ms": dt * 1000,
            }
        )
        if (n + 1) % 50 == 0:
            print("  {} {}: {}/{}".format(label, item["set"], n + 1, len(items)))
    return rows


class _SpanIgnoring(md.Backend):
    """Adapter: prototype backends take no quantity position."""

    def __init__(self, backend):
        self.backend = backend

    def choose(self, surface, text, candidates, span=None):
        return self.backend.choose(surface, text, candidates)


def run_e2e(backend_name, backend):
    """Full parser runs on the repo's parser tests."""
    md.set_backend(None if backend_name == "heuristic" else _SpanIgnoring(backend))
    out = {}
    try:
        for ambiguity in (True, False):
            tests = load_quantity_tests(ambiguity)
            ok, fails = 0, []
            for test in tests:
                quants = parser.parse(test["req"])
                if quants == test["res"]:
                    ok += 1
                else:
                    fails.append(
                        {
                            "req": test["req"],
                            "got": [(q.surface, q.unit.name, q.unit.entity.name) for q in quants],
                        }
                    )
            name = "e2e-ambiguity" if ambiguity else "e2e-quantities"
            out[name] = {"correct": ok, "total": len(tests), "fails": fails}
    finally:
        md.set_backend("auto")
    return out


###############################################################################
def cold_start(name):
    """
    Run in a fresh process: import (quantulum3 incl. scikit-learn) + model
    load + first call. For the embedding+LR backends only the embedding model
    is loaded: a shipped version would pickle the tiny LR head
    (n_classes x dim floats) instead of training it at load time.
    """
    t_import = time.perf_counter() - _T0
    t0 = time.perf_counter()
    name = name.replace("+synth", "")  # same model, only trained on more data
    if name.endswith("-lr"):
        name = name[: -len("-lr")] + "-zeroshot"
    backend = make_backend(name)
    t_load = time.perf_counter() - t0
    item = challenge_items()[0]
    t1 = time.perf_counter()
    backend.choose(item["surface"], item["text"], candidates_for(item))
    t_first = time.perf_counter() - t1
    print(json.dumps({"import_s": t_import, "load_s": t_load, "first_call_s": t_first}))


def summarize(results, out):
    table = []
    for name, res in results.items():
        row = {"backend": name}
        for s in ("challenge", "wiki-heldout"):
            rows = [r for r in res["direct"] if r["set"] == s]
            acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
            row[s] = "{:.1%} ({})".format(acc, len(rows))
        for s in ("e2e-ambiguity", "e2e-quantities"):
            e = res["e2e"][s]
            row[s] = "{}/{}".format(e["correct"], e["total"])
        ms = sorted(r["ms"] for r in res["direct"])
        row["median ms"] = "{:.2f}".format(statistics.median(ms))
        row["p95 ms"] = "{:.2f}".format(ms[int(0.95 * len(ms))])
        cs = res.get("cold_start") or {}
        row["import s"] = "{:.2f}".format(cs["import_s"]) if cs else "-"
        row["load s"] = "{:.2f}".format(cs["load_s"]) if cs else "-"
        row["first call s"] = "{:.2f}".format(cs["first_call_s"]) if cs else "-"
        table.append(row)
    text = tabulate(table, headers="keys", tablefmt="github")
    print(text)
    (out / "summary.md").write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default=",".join(ALL_BACKENDS))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--cold-start", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.cold_start:
        return cold_start(args.cold_start)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = args.backends.split(",")
    print(
        "Evaluating {} on challenge, wiki-heldout and e2e sets; {} threads; "
        "results -> {}".format(names, THREADS, out)
    )

    challenge = challenge_items()
    reduced, wiki_items = heldout_split()
    print("challenge items: {}, wiki-heldout items: {}".format(len(challenge), len(wiki_items)))

    results = {}
    for i, name in enumerate(names):
        print("[{}/{}] backend {}".format(i + 1, len(names), name))
        res_path = out / "{}.json".format(name)
        full = make_backend(name)
        direct = run_direct(full, challenge, name)
        if name.split("+")[0] in ("tfidf", "potion-8m-lr", "bge-small-lr", "potion-static"):
            # retrain without the held-out paragraphs
            held_backend = make_backend(name, training_set=reduced)
        else:
            held_backend = full
        direct += run_direct(held_backend, wiki_items, name)
        e2e = run_e2e(name, full)
        del full, held_backend

        proc = subprocess.run(
            [sys.executable, "-u", __file__, "--cold-start", name],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONWARNINGS": "ignore", "QUANTULUM_COLD_START": "1"},
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
        cold = json.loads(lines[-1]) if lines else None
        if cold is None:
            print("cold start failed:", proc.stderr[-2000:])
        results[name] = {"direct": direct, "e2e": e2e, "cold_start": cold}
        res_path.write_text(json.dumps(results[name], indent=1))
        acc = sum(r["pred"] == r["gold"] for r in direct) / len(direct)
        print("  done {}: overall direct accuracy {:.1%}, cold start {}".format(name, acc, cold))

    summarize(results, out)
    print("eval done")


if __name__ == "__main__":
    main()
