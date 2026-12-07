#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Recompute the stored result in docs/initial.json: the demo's first example
(its "text") and the quantities found in it, which the page shows while it
loads quantulum3 in the browser. Run it with the release the demo installs,
the latest on PyPI, after changing the text or releasing (--isolated keeps
uv from using the checkout's .venv, which has no model files):

    uv run --isolated --no-project --with "quantulum3[potion]" python scripts/demo_initial.py
"""

import json
from pathlib import Path

from quantulum3 import model_disambiguation as md
from quantulum3 import parser

path = Path(__file__).resolve().parents[1] / "docs" / "initial.json"
initial = json.loads(path.read_text(encoding="utf-8"))
md.set_backend("potion")  # as in the demo; fails if the model is unavailable
# the format of browser_backend.parse (with full=False)
initial["quantities"] = [
    {"span": q.span, "json": json.dumps(q.to_dict(), indent=2, ensure_ascii=False)}
    for q in parser.parse(initial["text"])
]
path.write_text(json.dumps(initial, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("{}: {} quantities".format(path, len(initial["quantities"])))
