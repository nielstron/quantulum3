#!/usr/bin/env python
"""Installed size of each option's runtime dependencies (transitive closure,
excluding what quantulum3's core install already needs)."""
import re
from importlib.metadata import PackageNotFoundError, distribution

from packaging.requirements import Requirement
from tabulate import tabulate


def closure(names):
    seen, todo = {}, list(names)
    while todo:
        n = re.sub(r"[-_.]+", "-", todo.pop()).lower()
        if n in seen:
            continue
        try:
            d = distribution(n)
        except PackageNotFoundError:
            continue
        seen[n] = d
        for r in d.requires or []:
            req = Requirement(r)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            todo.append(req.name)
    return seen


def size(d):
    return sum((f.size or 0) for f in d.files or [])


core = closure(["quantulum3"])
options = {
    "classifier extra (TF-IDF, today)": ["joblib", "numpy", "scikit-learn", "scipy", "stemming"],
    "static embeddings, numpy only (potion)": ["numpy", "tokenizers"],
    "fastembed (bge-small / potion, ONNX)": ["fastembed"],
    "fine-tuned encoder (onnxruntime)": ["onnxruntime", "tokenizers", "numpy"],
    "llama-cpp-python (LLM)": ["llama-cpp-python", "huggingface-hub"],
    "torch + transformers (for comparison)": ["torch", "transformers"],
}
rows = []
for label, pkgs in options.items():
    c = {k: v for k, v in closure(pkgs).items() if k not in core}
    missing = [p for p in pkgs if re.sub(r"[-_.]+", "-", p).lower() not in c and p not in core]
    rows.append({
        "option": label,
        "packages": len(c),
        "installed MB": round(sum(size(d) for d in c.values()) / 1e6, 1),
        "largest": ", ".join("{} {:.0f}".format(k, size(d) / 1e6) for k, d in sorted(c.items(), key=lambda kv: -size(kv[1]))[:3]),
        "not installed": ",".join(missing),
    })
print(tabulate(rows, headers="keys", tablefmt="github"))
