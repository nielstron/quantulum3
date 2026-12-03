#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import os
from io import open

from quantulum3 import model_disambiguation as md
from quantulum3._lang.en_US import load

"""
Build script, to be run before pushing changes if certain files are affected
Make sure to run this from the project root folder

Currently this includes:
    - quantulum3/_lang/en_US/common-words.txt
    - quantulum3/_lang/en_US/common-words.json
    - quantulum3/_lang/en_US/potion/ (needs quantulum3[train]): the
      potion-base-8M static embedding model and the logistic-regression head
      of the "potion" disambiguation backend

The default "bge" backend is built separately by scripts/build_bge.py (needs
torch, transformers and onnx).
"""

if __name__ == "__main__":
    # Create ready to parse json dict out of common word list
    words = load.build_common_words()
    build_file = os.path.join(load.TOPDIR, "common-words.json")
    with open(build_file, "w", encoding="utf-8") as file:
        json.dump(words, file, sort_keys=True, separators=(",", ":"))

    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        print("Skipping the potion backend (needs quantulum3[train])")
    else:
        backend = md.train_potion(md.model_dir("potion", "en_US"), "en_US")
        print("Built potion backend ({} labels)".format(len(backend.labels)))
