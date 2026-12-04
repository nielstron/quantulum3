#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fine-tune and export the int8 ONNX Potion+Attention disambiguation model
(quantulum3/_lang/<lang>/potion/) from a pretrained checkpoint (built by
scripts/pretrain_potion.py) or from scratch.

Example:
    uv run --extra train python -u scripts/train_potion.py \\
        --init work/web/web2-wide.pt
"""

import argparse
from pathlib import Path

from quantulum3 import model_disambiguation as md


def main():
    ap = argparse.ArgumentParser(
        description="Fine-tune and export quantulum3's potion ONNX disambiguation model."
    )
    ap.add_argument("--lang", default="en_US")
    ap.add_argument(
        "--init",
        default=None,
        help="pretrained checkpoint (.pt) from scripts/pretrain_potion.py",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="output model directory (default: quantulum3/_lang/<lang>/potion)",
    )
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--no-quantize", action="store_true", help="export fp32 ONNX instead of int8"
    )
    args = ap.parse_args()

    out = Path(args.out) if args.out else md.model_dir("potion", args.lang)
    backend = md.train_potion(
        out,
        lang=args.lang,
        init_checkpoint=args.init,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        quantize=not args.no_quantize,
        seed=args.seed,
    )
    size_mb = (out / "model.onnx").stat().st_size / 1e6
    print(
        "Exported {} ({:.1f} MB, {} labels)".format(
            out / "model.onnx", size_mb, len(backend.labels)
        )
    )


if __name__ == "__main__":
    main()
