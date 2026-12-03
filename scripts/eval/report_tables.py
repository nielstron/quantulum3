#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Combine the per-backend result files into the report's main table."""

import glob
import json
import math
import statistics
from pathlib import Path

from tabulate import tabulate

HERE = Path(__file__).parent
RES = HERE / "results"

# model file size, runtime dependencies beyond quantulum3's core install
# (measured with dep_sizes.py), licence of the model weights
STATIC = {
    "tfidf": ("21 MB (clf.joblib)", "scikit-learn, scipy, joblib, stemming: 121 MB", "MIT (own)"),
    "heuristic": ("-", "-", "-"),
    "potion-8m-lr": ("30 MB", "fastembed (onnxruntime, ...): 146 MB", "MIT"),
    "potion-static": ("30 MB + 65 KB head", "numpy, tokenizers: 46 MB", "MIT"),
    "bge-small-lr": ("64 MB (int8 ONNX)", "fastembed (onnxruntime, ...): 146 MB", "MIT"),
    "bge-small-zeroshot": ("64 MB (int8 ONNX)", "fastembed (onnxruntime, ...): 146 MB", "MIT"),
    "ft-bge-small": ("{ft} (fp32 ONNX)", "onnxruntime, tokenizers: 131 MB", "MIT (base)"),
    "ft-bge-small-int8": ("32 MB (int8 ONNX)", "onnxruntime, tokenizers: 131 MB", "MIT (base)"),
    "qwen3.5-0.8b": ("533 MB (Q4_K_M GGUF)", "llama-cpp-python: 127 MB, built from source", "Apache-2.0"),
    "qwen3.5-2b": ("1.28 GB (Q4_K_M GGUF)", "llama-cpp-python: 127 MB, built from source", "Apache-2.0"),
}

ORDER = [
    "tfidf",
    "heuristic",
    "qwen3.5-0.8b",
    "qwen3.5-2b",
    "bge-small-zeroshot",
    "bge-small-lr",
    "potion-8m-lr",
    "potion-static",
    "tfidf+synth",
    "bge-small-lr+synth",
    "potion-8m-lr+synth",
    "potion-static+synth",
    "ft-bge-small",
    "ft-bge-small-int8",
]


def acc(rows):
    p = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    half = 1.96 * math.sqrt(p * (1 - p) / len(rows))  # normal approx. 95% CI
    return p, half


def main():
    files = {}
    for f in glob.glob(str(RES / "*.json")) + glob.glob(str(RES / "*" / "*.json")):
        name = Path(f).stem
        if name in ORDER:
            files[name] = f  # later (subdirectory) runs win
    ft_size = RES / "ft-bge-small" / "model.onnx"
    table = []
    for name in [n for n in ORDER if n in files]:
        res = json.load(open(files[name]))
        base = name.split("+")[0]
        model, deps, lic = STATIC[base]
        if "{ft}" in model:
            model = model.format(ft="{:.0f} MB".format(ft_size.stat().st_size / 1e6) if ft_size.exists() else "?")
        ch, ch_ci = acc([r for r in res["direct"] if r["set"] == "challenge"])
        wk, wk_ci = acc([r for r in res["direct"] if r["set"] == "wiki-heldout"])
        ms = sorted(r["ms"] for r in res["direct"])
        cs = res.get("cold_start") or {}
        table.append(
            {
                "approach": name,
                "challenge (n=102)": "{:.0%} ±{:.0%}".format(ch, ch_ci),
                "wiki held-out (n=235)": "{:.0%} ±{:.0%}".format(wk, wk_ci),
                "repo ambiguity tests": "{}/{}".format(
                    res["e2e"]["e2e-ambiguity"]["correct"], res["e2e"]["e2e-ambiguity"]["total"]
                ),
                "repo quantity tests": "{}/{}".format(
                    res["e2e"]["e2e-quantities"]["correct"], res["e2e"]["e2e-quantities"]["total"]
                ),
                "median ms/call": "{:.2f}".format(statistics.median(ms)),
                "p95 ms": "{:.2f}".format(ms[int(0.95 * len(ms))]),
                "load + 1st call s": "{:.2f}".format(cs["load_s"] + cs["first_call_s"]) if cs else "-",
                "model size": model,
                "runtime deps": deps,
                "licence": lic,
            }
        )
    print(tabulate(table, headers="keys", tablefmt="github"))


if __name__ == "__main__":
    main()
