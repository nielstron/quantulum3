# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` model-based disambiguation backend.

A backend only chooses one of the candidate units/entities that quantulum3
already found for an ambiguous surface (e.g. "minutes" -> minute or minute of
arc), so it never invents units.

The single neural backend is ``potion``: a compact attention encoder on top of
Model2Vec static token vectors (``minishlab/potion-base-8M``) with relative
position, quantity-span, and token-casing embeddings, exported as an int8 ONNX
model (~11 MB, ~1.1 ms per call). Runtime dependencies: numpy + onnxruntime +
tokenizers (``pip install quantulum3[potion]`` or ``quantulum3[classifier]``).

Model files live in ``quantulum3/_lang/<lang>/potion`` and are built by
``scripts/build.py`` or ``quantulum3-training``. Without them (or without the
runtime dependencies) quantulum3 falls back to a word-overlap heuristic
(:mod:`quantulum3.no_classifier`).

Usage::

    from quantulum3 import model_disambiguation as md
    md.set_backend("potion")   # or "auto" (default), None (heuristic)
    parser.parse(text, classifier_path="path/to/model_dir")  # a custom model
"""

import json
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import language

_LOGGER = logging.getLogger(__name__)

_BACKEND = "auto"
_LOADED = {}
_BY_PATH = {}


def set_backend(backend="auto"):
    """
    Choose the disambiguation backend:
    - "auto" (default): "potion" if available, else the word-overlap heuristic
    - "potion": the neural potion backend (raises if unavailable)
    - None: the heuristic only
    - a Backend instance
    """
    global _BACKEND
    if backend not in (None, "auto", "potion") and not isinstance(backend, Backend):
        raise ValueError("Unknown backend {!r}".format(backend))
    _BACKEND = backend


def get_backend(lang="en_US") -> Optional["Backend"]:
    """The backend instance to use for `lang`, or None for the heuristic."""
    if _BACKEND is None or isinstance(_BACKEND, Backend):
        return _BACKEND
    backend = _load("potion", lang)
    if backend is not None:
        return backend
    if _BACKEND != "auto":
        raise RuntimeError(
            "Disambiguation backend {!r} is not available for {}: install "
            "quantulum3[potion] and build its model files.".format(_BACKEND, lang)
        )
    return None


def _load(name, lang):
    """The loaded backend, or None if unavailable (not cached: files or
    dependencies may appear later, e.g. after running the build scripts)."""
    if (name, lang) not in _LOADED:
        if not PotionBackend.available(lang):
            return None
        _LOADED[(name, lang)] = PotionBackend(model_dir(name, lang))
    return _LOADED[(name, lang)]


def load_backend(path) -> "Backend":
    """
    Load a potion disambiguation backend from a model directory containing
    ``model.onnx``, ``tokenizer.json``, and ``labels.json``.
    """
    path = Path(path)
    if path not in _BY_PATH:
        if (path / "model.onnx").exists():
            _BY_PATH[path] = PotionBackend(path)
        else:
            raise FileNotFoundError("No potion model (model.onnx) in {}".format(path))
    return _BY_PATH[path]


def clear_cache():
    _LOADED.clear()
    _BY_PATH.clear()


def model_dir(name="potion", lang="en_US") -> Path:
    return language.topdir(lang).joinpath(name)


###############################################################################
def window(
    text: str, span: Optional[Tuple[int, int]], surface: Optional[str], max_chars: int
):
    """
    Cut `text` to about `max_chars` characters centred on the quantity.
    Returns (text, span relative to the cut text). Without a span, centre on
    the first occurrence of `surface` (and return span None).
    """
    if span is None:
        pos = text.find(surface) if surface else -1
        if len(text) <= max_chars:
            return text, None
        if pos < 0:
            return text[:max_chars], None
        start = max(0, pos - max_chars // 2)
        return text[start : start + max_chars], None
    start, end = span
    if len(text) > max_chars:
        half = max(0, (max_chars - (end - start)) // 2)
        cut = max(0, start - half)
        text = text[cut : end + half]
        start, end = start - cut, end - cut
    return text, (start, end)


def normalize(text: str, span: Optional[Tuple[int, int]] = None, lang: str = "en_US"):
    """
    The parser's own preprocessing (clean_text + spelled-out numbers to
    digits, e.g. "ninety minutes" -> "90.0 minutes"), with `span` mapped into
    the result.
    """
    from . import parser

    cleaned = parser.clean_text(text, lang)  # keeps character positions
    values = parser.extract_spellout_values(cleaned, lang)
    final, _ = parser.substitute_values(cleaned, values)
    if span is None:
        return final, None

    def forward(x, end):
        shift = 0
        for v in values:
            a, b = v["old_span"]
            delta = len(v["new_surface"]) - (b - a)
            if (x > b) if end else (x >= b):
                shift += delta
            elif (a < x <= b) if end else (a <= x < b):
                return a + shift + (len(v["new_surface"]) if end else 0)
            else:
                break
        return x + shift

    return final, (forward(span[0], False), forward(span[1], True))


def _scores_to_choice(scores):
    return max(range(len(scores)), key=lambda i: scores[i])


def _token_case(s: str) -> int:
    """0 = lower/non-alpha, 1 = Title, 2 = UPPER, 3 = mixed (e.g. mB, kWh)."""
    if not any(c.isupper() for c in s):
        return 0
    if s.isupper():
        return 2
    if len(s) > 1 and s[0].isupper() and s[1:].islower():
        return 1
    return 3


###############################################################################
class Backend(ABC):
    name = "backend"
    # which text form the backend was trained on: "normalized" (the parser's
    # preprocessed text, see normalize) or "raw" (the text as written)
    text_mode = "normalized"

    @abstractmethod
    def choose(
        self,
        surface: Optional[str],
        text: str,
        candidates: Sequence,
        span: Optional[Tuple[int, int]] = None,
    ) -> int:
        """
        Return the index of the chosen candidate.
        :param surface: the ambiguous surface (e.g. "minutes"), None for
            entities that are ambiguous by dimensionality
        :param text: the text handed to the parser
        :param candidates: Unit or Entity objects (at least two)
        :param span: (start, end) of the quantity in `text`, if known
        """


###############################################################################
def _read_safetensors(path):
    """Minimal safetensors reader (8-byte header size, JSON header, raw data)."""
    import numpy as np

    dtypes = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        data = f.read()
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        array = np.frombuffer(data[start:end], dtype=dtypes[info["dtype"]])
        tensors[name] = array.reshape(info["shape"])
    return tensors


class PotionBackend(Backend):
    """
    Attention encoder on top of Model2Vec static token vectors
    (``minishlab/potion-base-8M``) with relative position, quantity-span, and
    token-casing embeddings, exported as int8 ONNX (~11 MB, ~1.1 ms).
    """

    name = "potion"
    HF_MODEL = "minishlab/potion-base-8M"
    MAX_REL = 48
    MAX_SPAN = 16
    MAX_CHARS = 1500
    text_mode = "raw"

    def __init__(self, model_dir, threads: int = 4):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.labels = json.loads(
            (model_dir / "labels.json").read_text(encoding="utf-8")
        )
        cfg_path = model_dir / "config.json"
        cfg = (
            json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg_path.exists()
            else {}
        )
        self.text_mode = cfg.get("text_mode", "raw")
        self.use_case = cfg.get("use_case", True)

    @staticmethod
    def available(lang="en_US"):
        try:
            import numpy  # noqa: F401
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return False
        d = model_dir("potion", lang)
        return all(
            (d / f).exists() for f in ("model.onnx", "tokenizer.json", "labels.json")
        )

    @classmethod
    def featurize(cls, tokenizer, text, span=None, with_case=True, max_chars=None):
        """
        Return ``(ids, flags, rel)`` or ``(ids, flags, rel, case)`` for a
        window of ±MAX_REL tokens around `span`.
        """
        import numpy as np

        text, span = window(text, span, None, max_chars or cls.MAX_CHARS)
        enc = tokenizer.encode(text, add_special_tokens=False)
        ids, offsets = enc.ids, enc.offsets
        if not ids:
            base = (
                np.zeros(1, np.int64),
                np.zeros(1, np.int64),
                np.full(1, cls.MAX_REL, np.int64),
            )
            return base + (np.zeros(1, np.int64),) if with_case else base
        if span is not None:
            inside = [
                i for i, (s, e) in enumerate(offsets) if s < span[1] and e > span[0]
            ]
        else:
            inside = []
        if inside:
            a, b = inside[0], min(inside[-1], inside[0] + cls.MAX_SPAN - 1)
        else:
            a = b = len(ids) // 2
        lo, hi = max(0, a - cls.MAX_REL), min(len(ids), b + cls.MAX_REL + 1)
        idx = np.arange(lo, hi)
        rel = np.where(idx < a, idx - a, np.where(idx > b, idx - b, 0))
        rel = np.clip(rel, -cls.MAX_REL, cls.MAX_REL) + cls.MAX_REL
        flags = ((idx >= a) & (idx <= b) & bool(inside)).astype(np.int64)
        base = (np.asarray(ids, np.int64)[lo:hi], flags, rel.astype(np.int64))
        if not with_case:
            return base
        case = np.asarray([_token_case(text[s:e]) for s, e in offsets[lo:hi]], np.int64)
        return base + (case,)

    def choose(self, surface, text, candidates, span=None) -> int:
        feat = self.featurize(self.tokenizer, text, span, with_case=self.use_case)
        feed = {"ids": feat[0][None], "flags": feat[1][None], "rel": feat[2][None]}
        if self.use_case:
            feed["case"] = feat[3][None]
        logits = self.session.run(["logits"], feed)[0][0]
        return _scores_to_choice(
            [
                logits[self.labels.index(c.name)] if c.name in self.labels else -1e9
                for c in candidates
            ]
        )


def _build_pat_torch(n_labels, emb, cfg=None):
    """Build the PyTorch Potion+Attention model (training/export only)."""
    import torch
    from torch import nn

    cfg = dict(d=256, layers=4, heads=8, ff=1024, **(cfg or {}))
    D, LAYERS, HEADS, FF = cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"]
    max_rel, max_span = PotionBackend.MAX_REL, PotionBackend.MAX_SPAN

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)
            self.ff = nn.Sequential(nn.Linear(D, FF), nn.GELU(), nn.Linear(FF, D))
            self.drop = nn.Dropout(0.1)

        def forward(self, h, pad=None):
            q, k, v = self.qkv(self.ln1(h)).chunk(3, dim=-1)
            q = q.reshape(h.shape[0], -1, HEADS, D // HEADS).transpose(1, 2)
            k = k.reshape(h.shape[0], -1, HEADS, D // HEADS).transpose(1, 2)
            v = v.reshape(h.shape[0], -1, HEADS, D // HEADS).transpose(1, 2)
            scores = q @ k.transpose(-1, -2) / (D // HEADS) ** 0.5
            if pad is not None:
                scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))
            att = (
                (self.drop(scores.softmax(-1)) @ v)
                .transpose(1, 2)
                .reshape(h.shape[0], -1, D)
            )
            h = h + self.drop(self.out(att))
            return h + self.drop(self.ff(self.ln2(h)))

    class PAT(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=True)
            self.proj = nn.Linear(emb.shape[1], D)
            self.rel = nn.Embedding(2 * max_rel + 1, D)
            self.flag = nn.Embedding(2, D)
            self.span_pos = nn.Embedding(max_span + 1, D)
            nn.init.zeros_(self.span_pos.weight)
            self.case_emb = nn.Embedding(4, D)
            nn.init.zeros_(self.case_emb.weight)
            self.mask_vec = nn.Parameter(torch.zeros(emb.shape[1]))
            self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
            self.norm = nn.LayerNorm(D)
            self.cls = nn.Linear(D, n_labels)

        def encode(self, ids, flags, rel, pad=None, case=None):
            x = self.emb(ids)
            span_pos = (flags.cumsum(1) * flags).clamp(max=max_span)
            h = (
                self.proj(x)
                + self.rel(rel)
                + self.flag(flags)
                + self.span_pos(span_pos)
            )
            if case is not None:
                h = h + self.case_emb(case)
            for block in self.blocks:
                h = block(h, pad)
            return self.norm(h)

        def pooled(self, h, flags, pad=None):
            weight = flags.float()
            valid = torch.ones_like(weight) if pad is None else (~pad).float()
            weight = torch.where(weight.sum(1, keepdim=True) > 0, weight, valid)
            return (h * weight[..., None]).sum(1) / weight.sum(1, keepdim=True)

        def forward(self, ids, flags, rel, case):
            return self.cls(self.pooled(self.encode(ids, flags, rel, case=case), flags))

    return PAT()


def train_potion(
    out_dir,
    lang="en_US",
    usage=None,
    init_checkpoint=None,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    quantize: bool = True,
    seed: int = 1,
):
    """
    Train and export a quantized ONNX ``PotionBackend`` into `out_dir`.
    Requires ``pip install quantulum3[train]`` (torch, onnx, onnxruntime,
    tokenizers, huggingface-hub).
    """
    import random
    import shutil
    import tempfile

    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from tokenizers import Tokenizer
    from torch import nn

    from . import classifier as clf
    from . import load

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = Path(snapshot_download(PotionBackend.HF_MODEL))
    tok = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    emb = _read_safetensors(base_dir / "model.safetensors")["embeddings"].astype(
        np.float32
    )

    examples = pair_augment(
        training_examples(lang, usage=usage, normalized=False), lang=lang
    )
    competitors = {}
    for _, cands in clf.ambiguous_units(lang):
        names = sorted(c.name for c in cands)
        for n in names:
            competitors.setdefault(n, set()).update(names)
    units_ = load.units(lang)
    prepared = []
    for e in examples:
        cands = None
        if e["surface"]:
            s = e["surface"]
            cs = (
                units_.surfaces.get(s)
                or units_.symbols.get(s)
                or units_.surfaces_lower.get(s.lower())
                or units_.symbols_lower.get(s.lower())
            )
            cands = sorted(c.name for c in cs) if cs else None
        if not cands or e["label"] not in cands:
            cands = sorted(competitors.get(e["label"], {e["label"]}))
        prepared.append(dict(e, candidates=cands))

    labels = sorted(
        {e["label"] for e in prepared} | {c for e in prepared for c in e["candidates"]}
    )
    lab_idx = {lab: i for i, lab in enumerate(labels)}
    feats = [
        PotionBackend.featurize(tok, e["text"], e["span"], with_case=True)
        for e in prepared
    ]

    dev = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    torch.manual_seed(seed)
    rng = random.Random(seed)
    state, cfg = None, None
    if init_checkpoint is not None:
        ck = torch.load(init_checkpoint, map_location=dev)
        if "cfg" in ck:
            state, cfg = ck["state"], ck["cfg"]
        else:
            state = ck
    model = _build_pat_torch(len(labels), emb, cfg).to(dev)
    if state is not None:
        model.load_state_dict(state, strict=False)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    steps = max(1, epochs * ((len(prepared) + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    order = list(range(len(prepared)))
    for _ in range(epochs):
        rng.shuffle(order)
        model.train()
        for b in range(0, len(order), batch_size):
            batch = order[b : b + batch_size]
            width = max(len(feats[i][0]) for i in batch)
            ids = np.zeros((len(batch), width), np.int64)
            flags = np.zeros((len(batch), width), np.int64)
            rel = np.full((len(batch), width), PotionBackend.MAX_REL, np.int64)
            case = np.zeros((len(batch), width), np.int64)
            pad = np.ones((len(batch), width), bool)
            for r, i in enumerate(batch):
                a, fl, rl, cs = feats[i]
                n = len(a)
                ids[r, :n], flags[r, :n], rel[r, :n], case[r, :n], pad[r, :n] = (
                    a,
                    fl,
                    rl,
                    cs,
                    False,
                )
            logits = model.cls(
                model.pooled(
                    model.encode(
                        torch.tensor(ids, device=dev),
                        torch.tensor(flags, device=dev),
                        torch.tensor(rel, device=dev),
                        torch.tensor(pad, device=dev),
                        case=torch.tensor(case, device=dev),
                    ),
                    torch.tensor(flags, device=dev),
                    torch.tensor(pad, device=dev),
                )
            )
            mask = torch.full_like(logits, float("-inf"))
            for r, i in enumerate(batch):
                mask[r, [lab_idx[c] for c in prepared[i]["candidates"]]] = 0
            target = torch.tensor(
                [lab_idx[prepared[i]["label"]] for i in batch], device=dev
            )
            loss = F.cross_entropy(logits + mask, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

    model = model.to("cpu").eval()
    sample = PotionBackend.featurize(
        tok, "It takes 15 minutes.", (9, 19), with_case=True
    )
    dummy = tuple(torch.tensor(x)[None] for x in sample)
    in_names = ["ids", "flags", "rel", "case"]
    dyn = {k: {1: "seq"} for k in in_names}

    if quantize:

        class QuantEmbExport(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
                w = m.emb.weight.detach().float()
                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = (w / scale).round().clamp(-127, 127).to(torch.int8)
                self.register_buffer("emb_q", q)
                self.register_buffer("emb_scale", scale)

            def forward(self, ids, flags, rel, case):
                x = F.embedding(ids, self.emb_q).float() * F.embedding(
                    ids, self.emb_scale
                )
                span_pos = (flags.cumsum(1) * flags).clamp(max=PotionBackend.MAX_SPAN)
                h = (
                    self.m.proj(x)
                    + self.m.rel(rel)
                    + self.m.flag(flags)
                    + self.m.span_pos(span_pos)
                    + self.m.case_emb(case)
                )
                for block in self.m.blocks:
                    h = block(h, None)
                return self.m.cls(self.m.pooled(self.m.norm(h), flags))

        tmp = Path(tempfile.mkdtemp())
        try:
            torch.onnx.export(
                QuantEmbExport(model).eval(),
                dummy,
                str(tmp / "model.onnx"),
                input_names=in_names,
                output_names=["logits"],
                dynamic_axes=dyn,
                opset_version=17,
                dynamo=False,
            )
            quantize_dynamic(
                str(tmp / "model.onnx"),
                str(out_dir / "model.onnx"),
                weight_type=QuantType.QInt8,
            )
        finally:
            shutil.rmtree(tmp)
    else:
        torch.onnx.export(
            model,
            dummy,
            str(out_dir / "model.onnx"),
            input_names=in_names,
            output_names=["logits"],
            dynamic_axes=dyn,
            opset_version=17,
            dynamo=False,
        )

    shutil.copyfile(base_dir / "tokenizer.json", out_dir / "tokenizer.json")
    (out_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps({"text_mode": "raw", "use_case": True, "quantized": bool(quantize)}),
        encoding="utf-8",
    )
    _BY_PATH.pop(out_dir, None)
    _LOADED.pop(("potion", lang), None)
    return PotionBackend(out_dir)


###############################################################################
_HEADING = re.compile(r"^=+.*=+$")


def wiki_paragraphs(text: str, min_chars: int = 150) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n")]
    return [p for p in paragraphs if len(p) >= min_chars and not _HEADING.match(p)]


def locate_quantity(text: str, quantity: Optional[str]) -> Optional[Tuple[int, int]]:
    """Character span of `quantity` in `text`, or None."""
    if not quantity:
        return None
    m = re.search(r"(?<![\w.,])" + re.escape(quantity) + r"(?![\w])", text)
    if m is None:
        pos = text.find(quantity)
        return None if pos < 0 else (pos, pos + len(quantity))
    return m.span()


def pair_augment(examples, rate: float = 0.5, seed: int = 0, lang: str = "en_US"):
    """
    Teach the model to use the quantity position: join an example with
    another one that has the same surface but a *different* label ("A B" or
    "B A") and keep the label and span of the first. Without the position the
    joined text is ambiguous. Adds about `rate` * len(examples) examples.
    """
    import random

    from . import classifier
    from . import load

    # entities (no surface): labels ambiguous by the same dimensionality
    rivals = {}
    for key, cands in classifier.ambiguous_units(lang):
        if not isinstance(key, str):
            names = frozenset(c.name for c in cands)
            for n in names:
                rivals[n] = rivals.get(n, frozenset()) | names
    units_ = load.units(lang)

    def group(e):
        """Examples that compete: same surface (or entity rivals)."""
        if e["surface"] is None:
            return (None, rivals.get(e["label"]))
        s = e["surface"]
        cands = (
            units_.surfaces.get(s)
            or units_.symbols.get(s)
            or units_.surfaces_lower.get(s.lower())
            or units_.symbols_lower.get(s.lower())
        )
        return (s, frozenset(c.name for c in cands) if cands else None)

    rng = random.Random(seed)
    groups = {}
    for e in examples:
        if e["span"] is not None:
            groups.setdefault(group(e), []).append(e)
    extra = []
    for e in examples:
        if e["span"] is None or rng.random() >= rate:
            continue
        partners = [o for o in groups[group(e)] if o["label"] != e["label"]]
        if not partners:
            continue
        o = rng.choice(partners)
        if rng.random() < 0.5:
            text, span = e["text"] + " " + o["text"], e["span"]
        else:
            shift = len(o["text"]) + 1
            text, span = o["text"] + " " + e["text"], (
                e["span"][0] + shift,
                e["span"][1] + shift,
            )
        extra.append(dict(e, text=text, span=span))
    return examples + extra


def _train_file(name, lang):
    path = language.topdir(lang).joinpath("train", name)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def training_examples(
    lang="en_US", wiki=None, usage=None, max_chars: int = 1500, normalized: bool = True
):
    """
    Examples {text, label, span, surface} for potion from the training files
    in quantulum3/_lang/<lang>/train/:
    - usage.json (text, unit, surface, quantity): usage sentences, keep the
      position of their quantity,
    - wiki.json: Wikipedia pages, split into paragraphs (no position).
    Not used: train.json (40 hand-written templates with a "{quantity}"
    placeholder but no unit surface, superseded by usage.json) and
    similars.json (GloVe neighbour word lists, not sentences).
    `wiki` / `usage` replace the respective file (e.g. for held-out splits).
    normalized=False keeps the text as written (for backends with
    text_mode "raw").
    """

    def prep(text, span):
        return normalize(text, span, lang) if normalized else (text, span)

    examples = []
    for ex in _train_file("usage.json", lang) if usage is None else usage:
        text, span = prep(ex["text"], locate_quantity(ex["text"], ex["quantity"]))
        examples.append(
            {"text": text, "label": ex["unit"], "surface": ex["surface"], "span": span}
        )
    for page in _train_file("wiki.json", lang) if wiki is None else wiki:
        for paragraph in wiki_paragraphs(page["text"]):
            text, _ = prep(paragraph[:max_chars], None)
            examples.append(
                {"text": text, "label": page["unit"], "surface": None, "span": None}
            )
    return examples
