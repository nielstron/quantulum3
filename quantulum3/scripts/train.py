#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the disambiguator (the "potion" backend's classifier head)"""

import argparse
import json
import logging
import time

from quantulum3 import model_disambiguation as md

_LOGGER = logging.getLogger(__name__)


def main(args=None):
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        "train",
        description="Train the potion unit disambiguator (static embeddings + "
        "logistic regression) on the training data in the quantulum project "
        "folder. The default bge backend is trained with scripts/build_bge.py.",
    )
    parser.add_argument(
        "--store",
        "-s",
        help="store the resulting model in the quantulum3 project folder",
        action="store_true",
    )
    parser.add_argument(
        "--lang",
        "-l",
        help="language in which to train the disambiguator, default 'en_US'",
        type=str,
        default="en_US",
    )
    parser.add_argument(
        "--data",
        "-d",
        help=(
            "path to one or more json files of usage sentences (objects with "
            '"text", "unit", "surface" and "quantity", see '
            "quantulum3/_lang/en_US/train/usage.json) replacing usage.json. "
            "Can be given several times (-d a.json -d b.json)."
        ),
        type=str,
        action="append",
    )
    parser.add_argument(
        "--output",
        "-o",
        help=(
            "directory to store the resulting model in (usable as "
            "classifier_path). If not given, the default location in the "
            "quantulum3 project folder is used"
        ),
        type=str,
        default=None,
    )

    args = parser.parse_args(args)

    usage = None
    if args.data is not None:
        usage = []
        for file in args.data:
            with open(file) as f:
                usage += json.load(f)

    if args.output is not None:
        # override this option if an output folder is given
        args.store = True
    if not args.store:
        _LOGGER.info("Nothing to do: pass --store or --output to write the model")
        return

    output = args.output or md.model_dir("potion", args.lang)
    _LOGGER.info("Start training for language {} into {}".format(args.lang, output))
    start = time.process_time()
    try:
        md.train_potion(output, args.lang, usage=usage)
    except ImportError:
        _LOGGER.error(
            "Could not train the disambiguator. Make sure you have the "
            "required dependencies installed: 'pip install quantulum3[train]'"
        )
    else:
        end = time.process_time()
        _LOGGER.info("Done in {} s".format(end - start))


if __name__ == "__main__":
    main()
