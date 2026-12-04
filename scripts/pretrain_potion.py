#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pretrain the Potion+Attention encoder on FineWeb-Edu + English Wikipedia
(intended for a CUDA GPU).

    prep      download parquet shards, split into sentences, drop sentences
              sharing an 8-word shingle with data/test/*.json, tokenize with
              potion-base-8M's tokenizer -> <out>/tokens.u16 + lengths.u8
    pretrain  masked span + 15% random token MLM (with optional --p-unit
              number+unit masking and --distill-alpha DistilBERT distillation)
              -> <out>/<name>.pt

Example:
    uv run --extra train --with pyarrow --with transformers \\
        python -u scripts/pretrain_potion.py prep --out work/web
    uv run --extra train --with pyarrow --with transformers \\
        python -u scripts/pretrain_potion.py pretrain --out work/web \\
        --name web2-wide --d 256 --layers 4 --heads 8 --ff 1024 \\
        --steps 100000 --train-emb 1.0
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import time
from pathlib import Path

import numpy as np

from quantulum3 import load
from quantulum3 import model_disambiguation as md

ROOT = Path(__file__).resolve().parent.parent
TEST_DATA = ROOT / "data" / "test"
SOURCES = {
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", ["sample/10BT/000_00000.parquet"]),
    "wikipedia": (
        "wikimedia/wikipedia",
        ["20231101.en/train-0000{}-of-00041.parquet".format(i) for i in range(3)],
    ),
}
MAX_TOKENS = 128
WORD_START = 1 << 15
SENT_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
WORDS = re.compile(r"\w+")

_SHINGLES = _TOK = None


def _load_potion_base():
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    base = Path(snapshot_download(md.PotionBackend.HF_MODEL))
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    emb = md._read_safetensors(base / "model.safetensors")["embeddings"].astype(
        np.float32
    )
    return tok, emb


def _init_worker(shingles):
    global _SHINGLES, _TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _SHINGLES = shingles
    _TOK, _ = _load_potion_base()


def _sentences(doc):
    for para in doc.split("\n"):
        for sent in SENT_END.split(para.strip()):
            n = len(sent.split())
            if 6 <= n <= 60 and sent[-1] in ".!?\"')" and sent[0].isupper():
                yield sent


def _process(docs):
    sents, dropped = [], 0
    for doc in docs:
        for sent in _sentences(doc):
            w = WORDS.findall(sent.lower())
            if any(
                " ".join(w[i : i + 8]) in _SHINGLES for i in range(max(1, len(w) - 7))
            ):
                dropped += 1
                continue
            sents.append(sent)
    toks, lens = [], []
    for enc in _TOK.encode_batch(sents, add_special_tokens=False):
        n = len(enc.ids)
        if not 4 <= n <= MAX_TOKENS:
            continue
        ids = np.asarray(enc.ids, np.uint16)
        off = np.asarray(enc.offsets, np.int64)
        start = np.ones(n, bool)
        start[1:] = off[1:, 0] > off[:-1, 1]
        toks.append(ids | (start.astype(np.uint16) * WORD_START))
        lens.append(n)
    if not toks:
        return np.zeros(0, np.uint16), np.zeros(0, np.uint8), 0, dropped
    return np.concatenate(toks), np.asarray(lens, np.uint8), len(lens), dropped


def _chunks(files, size=2000):
    import pyarrow.parquet as pq

    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            docs = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
            for i in range(0, len(docs), size):
                yield docs[i : i + size]


def prep(args):
    from huggingface_hub import hf_hub_download

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tests = []
    for name in ("natural_sentences.json", "disambiguation_challenge.json"):
        p = TEST_DATA / name
        if p.exists():
            tests += [x["text"] for x in json.load(p.open(encoding="utf-8"))]
    shingles = set()
    for t in tests:
        w = WORDS.findall(t.lower())
        shingles.update(" ".join(w[i : i + 8]) for i in range(max(1, len(w) - 7)))

    stats = {}
    t0 = time.time()
    with open(out / "tokens.u16", "wb") as ftok, open(out / "lengths.u8", "wb") as flen:
        for name, (repo, files) in SOURCES.items():
            paths = [hf_hub_download(repo, f, repo_type="dataset") for f in files]
            kept = dropped = ntok = docs = 0
            with mp.Pool(args.workers, _init_worker, (shingles,)) as pool:
                for i, (tok, lens, k, d) in enumerate(
                    pool.imap_unordered(_process, _chunks(paths), chunksize=1)
                ):
                    tok.tofile(ftok)
                    lens.tofile(flen)
                    kept, dropped, ntok, docs = (
                        kept + k,
                        dropped + d,
                        ntok + len(tok),
                        docs + 2000,
                    )
                    if i % 100 == 0:
                        print(
                            "progress: {} ~{} docs, {:,} sentences, {:,} tokens, {} dropped, {:.0f}s".format(
                                name, docs, kept, ntok, dropped, time.time() - t0
                            ),
                            flush=True,
                        )
            stats[name] = dict(
                sentences=kept, tokens=ntok, dropped_test_overlap=dropped
            )
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("prep done -> {} in {:.0f}s".format(out, time.time() - t0), flush=True)


class Corpus:
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.tokens = np.memmap(data_dir / "tokens.u16", np.uint16, "r")
        self.lengths = np.fromfile(data_dir / "lengths.u8", np.uint8).astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)[:-1]])

    def batch(self, idx, dev):
        import torch

        lens = self.lengths[idx]
        pos = np.arange(lens.max())
        valid = pos[None] < lens[:, None]
        raw = self.tokens[
            np.where(valid, self.offsets[idx][:, None] + pos[None], 0)
        ].astype(np.int64)
        raw = torch.from_numpy(raw).to(dev, non_blocking=True)
        valid = torch.from_numpy(valid).to(dev, non_blocking=True)
        return raw & (WORD_START - 1), (raw >= WORD_START) & valid, valid


def build_unit_tables(tok, dev):
    import torch

    units_ = load.units()
    surfaces = {s.lower() for s in units_.surfaces_lower if len(s) > 1} | {
        s.lower() for s in units_.symbols
    }
    V = tok.get_vocab_size()
    is_num = np.zeros(V, bool)
    is_unit = np.zeros(V, bool)
    for i in range(V):
        s = tok.id_to_token(i)
        if not s or s.startswith("##"):
            continue
        if re.fullmatch(r"\d+(?:[.,]\d+)*", s) and not re.fullmatch(
            r"1\d{3}|20\d{2}", s
        ):
            is_num[i] = True
        elif s.lower() in surfaces:
            is_unit[i] = True
    return torch.tensor(is_num, device=dev), torch.tensor(is_unit, device=dev)


class DistillTeacher:
    NAME = "distilbert-base-uncased"

    def __init__(self, tok, dev):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        tv = AutoTokenizer.from_pretrained(self.NAME).get_vocab()
        self.model = AutoModelForMaskedLM.from_pretrained(self.NAME).to(dev).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.map = torch.tensor(
            [tv[tok.id_to_token(i)] for i in range(tok.get_vocab_size())], device=dev
        )
        self.cls, self.sep, self.mask, self.dev = (
            tv["[CLS]"],
            tv["[SEP]"],
            tv["[MASK]"],
            dev,
        )

    def logits_at(self, ids, valid, masked, keep_idx=None):
        import torch

        B, L = ids.shape
        lens = valid.sum(1)
        x = torch.zeros((B, L + 2), dtype=torch.long, device=self.dev)
        x[:, 1:-1] = torch.where(
            valid, torch.where(masked, self.mask, self.map[ids]), 0
        )
        x[:, 0] = self.cls
        x[torch.arange(B, device=self.dev), lens + 1] = self.sep
        att = (torch.arange(L + 2, device=self.dev)[None] < (lens + 2)[:, None]).long()
        where = masked.nonzero()
        if keep_idx is not None:
            where = where[keep_idx]
        m = self.model
        with (
            torch.no_grad(),
            torch.autocast(self.dev, dtype=torch.float16, enabled=self.dev == "cuda"),
        ):
            h = m.distilbert(input_ids=x, attention_mask=att).last_hidden_state[
                where[:, 0], where[:, 1] + 1
            ]
            logits = m.vocab_projector(
                m.vocab_layer_norm(m.activation(m.vocab_transform(h)))
            )
            return logits[:, self.map].float()


def mask_batch(
    ids, word_start, valid, gen, p_token=0.15, is_num=None, is_unit=None, p_unit=0.0
):
    import torch

    B, L = ids.shape
    dev = ids.device
    max_rel, max_span = md.PotionBackend.MAX_REL, md.PotionBackend.MAX_SPAN
    word_start = word_start.clone()
    word_start[:, 0] = True
    wid = word_start.long().cumsum(1) - 1
    nwords = torch.where(valid, wid, 0).max(1).values + 1
    start = (torch.rand(B, device=dev, generator=gen) * nwords).long()
    end = torch.minimum(
        start + torch.randint(1, 4, (B,), device=dev, generator=gen), nwords
    )
    span = valid & (wid >= start[:, None]) & (wid < end[:, None])
    p = torch.arange(L, device=dev)[None]
    a = span.int().argmax(1, keepdim=True)
    b = torch.minimum(
        L - 1 - span.flip(1).int().argmax(1, keepdim=True), a + max_span - 1
    )
    hide_span = span
    if p_unit > 0 and is_num is not None and is_unit is not None and L > 1:
        pair = valid[:, :-1] & valid[:, 1:] & is_num[ids[:, :-1]] & is_unit[ids[:, 1:]]
        use_unit = pair.any(1) & (torch.rand(B, device=dev, generator=gen) < p_unit)
        if use_unit.any():
            u_pos = (
                torch.rand(B, L - 1, device=dev, generator=gen) * pair.float()
            ).argmax(1, keepdim=True)
            a = torch.where(use_unit[:, None], u_pos, a)
            b = torch.where(use_unit[:, None], u_pos + 1, b)
            hide_span = torch.where(use_unit[:, None], p == (u_pos + 1), span)
    flags = (p >= a) & (p <= b)
    rel = (
        torch.where(p < a, p - a, torch.where(p > b, p - b, 0)).clamp(-max_rel, max_rel)
        + max_rel
    )
    window = valid & (p >= a - max_rel) & (p <= b + max_rel)
    masked = window & (
        hide_span | ((torch.rand(B, L, device=dev, generator=gen) < p_token) & ~flags)
    )
    return flags.long(), rel, ~window, masked


def pretrain(args):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.manual_seed(args.seed)
    dev = args.device or (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    corpus = Corpus(args.out)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(corpus.lengths))
    val, train = order[: args.val], order[args.val :]
    tok, emb = _load_potion_base()
    cfg = dict(d=args.d, layers=args.layers, heads=args.heads, ff=args.ff)
    resume_state = None
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        cfg, resume_state = (ck["cfg"], ck["state"]) if "cfg" in ck else (cfg, ck)
    model = md._build_pat_torch(1, emb, cfg).to(dev)
    model.mlm = nn.Linear(cfg["d"], emb.shape[0]).to(dev)
    if resume_state is not None:
        model.load_state_dict(resume_state, strict=False)
    model.emb.weight.requires_grad_(args.train_emb > 0)
    rest = [
        p for n, p in model.named_parameters() if p.requires_grad and n != "emb.weight"
    ]
    groups = [dict(params=rest, lr=args.lr, weight_decay=0.01)]
    if args.train_emb > 0:
        groups.append(
            dict(
                params=[model.emb.weight], lr=args.lr * args.train_emb, weight_decay=0.0
            )
        )
    opt = torch.optim.AdamW(groups, lr=args.lr)
    params = [p for p in model.parameters() if p.requires_grad]
    steps = args.steps or int(args.epochs * len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[g["lr"] for g in opt.param_groups],
        total_steps=steps,
        pct_start=args.warmup,
    )
    is_num, is_unit = build_unit_tables(tok, dev) if args.p_unit > 0 else (None, None)
    teacher = DistillTeacher(tok, dev) if args.distill_alpha > 0 else None
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    out_pt = Path(args.out) / "{}.pt".format(args.name)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    def encode_masked(ids, flags, rel, pad, masked):
        x = model.emb(ids)
        x = torch.where(masked[..., None], model.mask_vec.expand_as(x), x)
        span_pos = (flags.cumsum(1) * flags).clamp(max=md.PotionBackend.MAX_SPAN)
        h = (
            model.proj(x)
            + model.rel(rel)
            + model.flag(flags)
            + model.span_pos(span_pos)
        )
        for block in model.blocks:
            h = block(h, pad)
        return model.norm(h)

    def loss_acc(idx, generator, use_distill=False):
        ids, ws, valid = corpus.batch(idx, dev)
        flags, rel, pad, masked = mask_batch(
            ids,
            ws,
            valid,
            generator,
            is_num=is_num,
            is_unit=is_unit,
            p_unit=args.p_unit,
        )
        target = ids[masked]
        keep = None
        if len(target) > args.max_masked:
            keep = torch.randperm(len(target), device=dev, generator=generator)[
                : args.max_masked
            ]
            target = target[keep]
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            hm = encode_masked(ids, flags, rel, pad, masked)[masked]
            if keep is not None:
                hm = hm[keep]
            logits = model.mlm(hm).float()
        ce = F.cross_entropy(logits, target)
        loss = ce
        if use_distill and teacher is not None:
            T = args.distill_temp
            t_logits = teacher.logits_at(ids, valid, masked, keep_idx=keep)
            kl = F.kl_div(
                F.log_softmax(logits / T, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="batchmean",
            )
            loss = (1.0 - args.distill_alpha) * ce + args.distill_alpha * kl * (T * T)
        return loss, ce, (logits.argmax(-1) == target).float().mean()

    def evaluate():
        model.eval()
        vgen = torch.Generator(device=dev).manual_seed(123)
        with torch.no_grad():
            res = [
                loss_acc(val[i : i + args.batch], vgen, use_distill=False)
                for i in range(0, len(val), args.batch)
            ]
        model.train()
        return np.mean([r[1].item() for r in res]), np.mean([r[2].item() for r in res])

    t0, pos = time.time(), 0
    model.train()
    for step in range(1, steps + 1):
        if pos + args.batch > len(train):
            rng.shuffle(train)
            pos = 0
        loss, ce, acc = loss_acc(
            train[pos : pos + args.batch], gen, use_distill=teacher is not None
        )
        pos += args.batch
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 200 == 0:
            print(
                "progress: step {}/{} ({:.1%}) loss {:.3f} ce {:.3f} acc {:.1%} lr {:.2e} {:.0f}s".format(
                    step,
                    steps,
                    step / steps,
                    loss.item(),
                    ce.item(),
                    acc.item(),
                    sched.get_last_lr()[0],
                    time.time() - t0,
                ),
                flush=True,
            )
        if step % args.eval_every == 0 or step == steps:
            vloss, vacc = evaluate()
            print(
                "validation: step {} ce_loss {:.3f} acc {:.1%}".format(
                    step, vloss, vacc
                ),
                flush=True,
            )
            state = {
                k: v for k, v in model.state_dict().items() if not k.startswith("cls.")
            }
            torch.save(
                {
                    "cfg": cfg,
                    "state": state,
                    "step": step,
                    "val_loss": float(vloss),
                    "val_acc": float(vacc),
                },
                out_pt,
            )
    print("pretrain done -> {} in {:.0f}s".format(out_pt, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=12)
    p = sub.add_parser("pretrain")
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--resume", default=None)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=1024)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=float, default=0.02)
    p.add_argument("--max-masked", type=int, default=2048)
    p.add_argument("--val", type=int, default=20000)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--train-emb", type=float, default=0.0)
    p.add_argument("--p-unit", type=float, default=0.0)
    p.add_argument("--distill-alpha", type=float, default=0.0)
    p.add_argument("--distill-temp", type=float, default=2.0)
    args = ap.parse_args()
    {"prep": prep, "pretrain": pretrain}[args.cmd](args)


if __name__ == "__main__":
    main()
