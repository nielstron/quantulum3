#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Clean the Wikipedia training pages (quantulum3/_lang/en_US/train/wiki.json)
with classifier.clean_wiki_pages and print what was kept per page.

    uv run --with tabulate python scripts/clean_wiki.py          # dry run
    uv run --with tabulate python scripts/clean_wiki.py --write  # overwrite wiki.json
"""

import argparse
import json

from tabulate import tabulate

from quantulum3 import classifier, language

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--lang", default="en_US")
    args = ap.parse_args()
    path = language.topdir(args.lang).joinpath("train", "wiki.json")
    objs = json.load(path.open(encoding="utf-8"))
    cleaned = {o["unit"]: o for o in classifier.clean_wiki_pages(objs, args.lang)}
    rows = []
    for o in sorted(objs, key=lambda o: o["unit"]):
        c = cleaned.get(o["unit"])
        rows.append(
            {
                "label": o["unit"],
                "page": o["_id"],
                "chars before": len(o["text"]),
                "chars after": len(c["text"]) if c else 0,
                "paragraphs kept": len(c["text"].split("\n")) if c else 0,
                "kept": "yes" if c else "DROPPED",
            }
        )
    print(tabulate(rows, headers="keys", tablefmt="github"))
    before = sum(len(o["text"]) for o in objs)
    after = sum(len(c["text"]) for c in cleaned.values())
    print(
        "pages {} -> {}, chars {} -> {} ({:.0%})".format(
            len(objs), len(cleaned), before, after, after / before
        )
    )
    if args.write:
        with path.open("w", encoding="utf-8") as f:
            json.dump(list(cleaned.values()), f, indent=4, sort_keys=True)
        print("written", path)
