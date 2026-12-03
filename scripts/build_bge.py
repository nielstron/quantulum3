#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fine-tune BAAI/bge-small-en-v1.5 (33M parameters) as quantulum3's unit/entity
disambiguation classifier and export it as int8 ONNX for the "bge" backend
(quantulum3/model_disambiguation.py).

Input: "<surface>" [SEP] text with the quantity between [unused0] ... [unused1]
(the same preprocessing as BgeBackend.encode_input). The loss is a softmax
over the candidates that share the example's surface (or dimensionality), the
same restriction that is applied at inference.

Build-time dependencies only (the runtime needs onnxruntime + tokenizers):

    uv run --extra classifier --extra bge --with torch --with transformers --with onnx \
        python -u scripts/build_bge.py [--heldout] [--out DIR]

The model sees the text as written (text_mode "raw", the default since it
was at least as accurate as the parser's normalized text); --normalized-text
trains on the normalized text instead. --heldout trains without the held-out
Wikipedia paragraphs of scripts/eval/eval_final.py (for evaluation);
--no-span drops the quantity markers (ablation).
"""

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from quantulum3 import classifier as clf
from quantulum3 import load
from quantulum3 import model_disambiguation as md

BASE = "BAAI/bge-small-en-v1.5"
EPOCHS = 4
BATCH = 32
LR = 1e-4
WIKI_PER_LABEL = 40


def candidate_sets(lang):
    """label -> all labels it competes with (incl. itself); surface -> candidates."""
    competitors, by_surface = {}, {}
    for key, cands in clf.ambiguous_units(lang):
        names = sorted(c.name for c in cands)
        for n in names:
            competitors.setdefault(n, set()).update(names)
        if isinstance(key, str):
            by_surface[key] = names
    return competitors, by_surface


def surface_candidates(surface, lang):
    units_ = load.units(lang)
    cands = (
        units_.surfaces.get(surface)
        or units_.symbols.get(surface)
        or units_.surfaces_lower.get(surface.lower())
        or units_.symbols_lower.get(surface.lower())
    )
    return sorted(c.name for c in cands) if cands else None


def build_examples(lang, wiki=None, normalized=True):
    random.seed(0)
    competitors, _ = candidate_sets(lang)
    examples, per_label = [], {}
    for ex in md.training_examples(lang, wiki=wiki, normalized=normalized):
        if ex["span"] is None:  # Wikipedia paragraph: cap per label
            per_label[ex["label"]] = per_label.get(ex["label"], 0) + 1
            if per_label[ex["label"]] > WIKI_PER_LABEL:
                continue
        cands = surface_candidates(ex["surface"], lang) if ex["surface"] else None
        if not cands or ex["label"] not in cands:
            cands = sorted(competitors.get(ex["label"], {ex["label"]}))
        examples.append(dict(ex, candidates=cands))
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en_US")
    ap.add_argument("--heldout", action="store_true", help="exclude held-out Wikipedia paragraphs")
    ap.add_argument("--out", default=None, help="default: quantulum3/_lang/<lang>/bge")
    ap.add_argument("--no-span", action="store_true", help="ablation: no quantity markers")
    ap.add_argument(
        "--normalized-text",
        action="store_true",
        help="train on the parser's normalized text (spelled-out numbers as digits) "
        "instead of the text as written (default: raw, text_mode 'raw')",
    )
    args = ap.parse_args()
    out = Path(args.out) if args.out else md.model_dir("bge", args.lang)

    wiki = None
    if args.heldout:
        sys.path.insert(0, str(Path(__file__).parent / "eval"))
        from eval_final import heldout_split

        wiki, _ = heldout_split()
    t_start = time.time()
    examples = build_examples(args.lang, wiki=wiki, normalized=args.normalized_text)
    if args.no_span:
        examples = [dict(e, span=None) for e in examples]
    else:
        # joined sentences with conflicting labels: forces the model to use the markers
        examples = md.pair_augment(examples, lang=args.lang)
    labels = sorted({e["label"] for e in examples} | {c for e in examples for c in e["candidates"]})
    idx = {lab: i for i, lab in enumerate(labels)}
    print(
        "Fine-tuning {} on {} examples ({} with quantity position), {} labels, {} epochs -> {}".format(
            BASE, len(examples), sum(e["span"] is not None for e in examples), len(labels), EPOCHS, out
        )
    )

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    # reuse BERT's reserved [unused0]/[unused1] as quantity markers
    tok.add_special_tokens({"additional_special_tokens": [md.MARK_START, md.MARK_END]})
    assert len(tok) == tok.vocab_size, "markers must reuse existing vocabulary entries"
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=len(labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(examples) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    # encode exactly like BgeBackend at inference (tokenizers backend of the
    # HF tokenizer, same truncation and window shrinking)
    backend_tok = md.BgeBackend.configure(tok.backend_tokenizer)
    encodings = [md.BgeBackend.encode(backend_tok, e["surface"], e["text"], e["span"]) for e in examples]

    step = 0
    order = list(range(len(examples)))
    for epoch in range(EPOCHS):
        random.shuffle(order)
        model.train()
        total = correct = 0
        loss_sum = 0.0
        for b in range(0, len(order), BATCH):
            batch = order[b : b + BATCH]
            width = max(len(encodings[i].ids) for i in batch)

            def padded(field, i):
                values = getattr(encodings[i], field)
                return values + [0] * (width - len(values))

            enc = {
                "input_ids": torch.tensor([padded("ids", i) for i in batch], device=device),
                "attention_mask": torch.tensor([padded("attention_mask", i) for i in batch], device=device),
                "token_type_ids": torch.tensor([padded("type_ids", i) for i in batch], device=device),
            }
            logits = model(**enc).logits
            mask = torch.full_like(logits, float("-inf"))
            for row, i in enumerate(batch):
                mask[row, [idx[c] for c in examples[i]["candidates"]]] = 0
            target = torch.tensor([idx[examples[i]["label"]] for i in batch], device=device)
            loss = torch.nn.functional.cross_entropy(logits + mask, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            loss_sum += loss.item() * len(batch)
            correct += ((logits + mask).argmax(-1) == target).sum().item()
            total += len(batch)
            if step % 50 == 0:
                print("step {}/{} loss {:.3f}".format(step, steps, loss.item()))
        print(
            "epoch {}/{}: train loss {:.3f}, train acc {:.1%}, {:.0f}s".format(
                epoch + 1, EPOCHS, loss_sum / total, correct / total, time.time() - t_start
            )
        )

    model = model.to("cpu").eval()
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    d = md.BgeBackend.encode(backend_tok, "minutes", "It takes 15 minutes.", (9, 19))
    dummy = [torch.tensor([v]) for v in (d.ids, d.attention_mask, d.type_ids)]
    torch.onnx.export(
        model,
        tuple(dummy),
        str(tmp / "model.onnx"),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={k: {0: "batch", 1: "seq"} for k in ["input_ids", "attention_mask", "token_type_ids"]},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(tmp / "model.onnx"), str(out / "model.onnx"), weight_type=QuantType.QInt8)
    shutil.rmtree(tmp)
    backend_tok.save(str(out / "tokenizer.json"))
    (out / "labels.json").write_text(json.dumps(labels))
    (out / "config.json").write_text(json.dumps({"text_mode": "normalized" if args.normalized_text else "raw"}))
    (out / "README.txt").write_text(
        "Fine-tuned from {} (MIT licence) by scripts/build_bge.py; int8 ONNX.\n".format(BASE)
    )
    print(
        "exported int8 ONNX {} ({:.1f} MB); bge build done in {:.0f}s".format(
            out / "model.onnx", (out / "model.onnx").stat().st_size / 1e6, time.time() - t_start
        )
    )


if __name__ == "__main__":
    main()
