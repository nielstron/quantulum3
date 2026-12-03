#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
What does each disambiguation backend cost per `parser.parse()` call?
Runs the repo parser tests + challenge sentences + natural sentences through
the full parser with each backend (run it on an otherwise idle machine), plus
the per-call latency of the disambiguation itself.

Uses the shipped models in quantulum3/_lang/en_US/{potion,bge}
(scripts/build.py, scripts/build_bge.py).

    uv run --extra classifier --extra bge --with tabulate python -u scripts/eval/parse_timing.py
"""

import json
import statistics
import sys
import time
from pathlib import Path

from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).parent))
import eval_final as ev  # noqa: E402

from quantulum3 import language, parser  # noqa: E402
from quantulum3 import model_disambiguation as md  # noqa: E402

REPEATS = 3


def texts():
    out = []
    for fname in ("quantities.ambiguity.json", "quantities.json"):
        path = language.topdir("en_US").joinpath("tests", fname)
        out += [t["req"] for t in json.load(path.open(encoding="utf-8"))]
    out += [t["text"] for t in ev.challenge_items()]
    out += [t["text"] for t in ev.natural_items()]
    return out


def main():
    all_texts = texts()
    items = ev.challenge_items() + ev.natural_items()
    for it in items:  # the parser's preprocessing, done outside the timed call
        it["norm_text"], it["norm_span"] = md.normalize(it["text"], it["span"])
    print("Timing parse() on {} texts x{} and {} direct calls per backend".format(len(all_texts), REPEATS, len(items)))
    rows = []
    reduced, _ = ev.heldout_split()
    options = [
        ("tfidf (dev, removed)", ev.make_backend("tfidf-today", reduced)),
        ("heuristic (no model)", None),
        ("potion", "potion"),
        ("bge (default)", "bge"),
    ]
    for name, choice in options:
        md.set_backend(choice)
        backend = md.get_backend()
        for t in all_texts[:5]:
            parser.parse(t)  # warm up (loads the models lazily)
        t0 = time.perf_counter()
        for _ in range(REPEATS):
            for t in all_texts:
                parser.parse(t)
        per_text = (time.perf_counter() - t0) / REPEATS / len(all_texts) * 1000
        if backend is None:  # the heuristic, as disambiguate.py calls it
            from quantulum3.no_classifier import disambiguate_no_classifier

            def call(it, cands):
                disambiguate_no_classifier(cands, it["text"])
        else:

            def call(it, cands):
                if backend.text_mode == "normalized":
                    backend.choose(it["surface"], it["norm_text"], cands, it["norm_span"])
                else:
                    backend.choose(it["surface"], it["text"], cands, it["span"])

        ms = []
        for it in items:
            cands = ev.candidates_for(it)
            t1 = time.perf_counter()
            call(it, cands)
            ms.append((time.perf_counter() - t1) * 1000)
        rows.append(
            {
                "backend": name,
                "parse() ms/text": "{:.2f}".format(per_text),
                "disambiguation median ms": "{:.2f}".format(statistics.median(ms)),
                "p95 ms": "{:.2f}".format(sorted(ms)[int(0.95 * len(ms))]),
            }
        )
        print(rows[-1])
    md.set_backend("auto")
    text = tabulate(rows, headers="keys", tablefmt="github")
    print(text)
    (ev.RES / "parse_timing.md").write_text(text + "\n")
    print("timing done")


if __name__ == "__main__":
    main()
