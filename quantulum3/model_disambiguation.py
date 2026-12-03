# -*- coding: utf-8 -*-
"""
:mod:`Quantulum` model-based disambiguation backends.

A backend only chooses one of the candidate units/entities that quantulum3
already found for an ambiguous surface (e.g. "minutes" -> minute or minute of
arc), so it never invents units. Two backends are supported:

- ``potion``: Model2Vec static embeddings (minishlab/potion-base-8M, 30 MB)
  with a logistic-regression head. Runtime: numpy + tokenizers
  (``pip install quantulum3[potion]``). ~0.1 ms per call.
- ``bge``: BAAI/bge-small-en-v1.5 fine-tuned as a classifier, int8 ONNX
  (32 MB). Runtime: onnxruntime + tokenizers (``pip install quantulum3[bge]``).
  ~5 ms per call, most accurate.

Both use the position of the quantity (``span``): bge sees the quantity
between marker tokens, potion combines the context around the quantity with
the whole text.

Model files live in ``quantulum3/_lang/<lang>/potion`` and ``.../bge`` and are
built by ``scripts/build.py`` and ``scripts/build_bge.py``. Without them (or
without the runtime dependencies) quantulum3 falls back to a word-overlap
heuristic (:mod:`quantulum3.no_classifier`).

Usage::

    from quantulum3 import model_disambiguation as md
    md.set_backend("potion")   # or "bge", "auto" (default), None (heuristic)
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

# markers around the quantity for bge; BERT's vocabulary reserves these tokens
MARK_START, MARK_END = "[unused0]", "[unused1]"

_BACKEND = "auto"
_LOADED = {}
_BY_PATH = {}


def set_backend(backend="auto"):
    """
    Choose the disambiguation backend:
    - "auto" (default): "bge" if available, else "potion" if available,
      else the word-overlap heuristic
    - "bge", "potion": these backends (raises if unavailable)
    - None: the heuristic only
    - a Backend instance
    """
    global _BACKEND
    if backend not in (None, "auto", "bge", "potion") and not isinstance(backend, Backend):
        raise ValueError("Unknown backend {!r}".format(backend))
    _BACKEND = backend


def get_backend(lang="en_US") -> Optional["Backend"]:
    """The backend instance to use for `lang`, or None for the heuristic."""
    if _BACKEND is None or isinstance(_BACKEND, Backend):
        return _BACKEND
    names = ["bge", "potion"] if _BACKEND == "auto" else [_BACKEND]
    for name in names:
        backend = _load(name, lang)
        if backend is not None:
            return backend
    if _BACKEND != "auto":
        raise RuntimeError(
            "Disambiguation backend {!r} is not available for {}: install "
            "quantulum3[{}] and build its model files.".format(_BACKEND, lang, _BACKEND)
        )
    return None


def _load(name, lang):
    """The loaded backend, or None if unavailable (not cached: files or
    dependencies may appear later, e.g. after running the build scripts)."""
    if (name, lang) not in _LOADED:
        cls = {"bge": BgeBackend, "potion": PotionBackend}[name]
        if not cls.available(lang):
            return None
        _LOADED[(name, lang)] = cls(model_dir(name, lang))
    return _LOADED[(name, lang)]


def load_backend(path) -> "Backend":
    """
    A backend from a model directory: bge (model.onnx) or potion
    (model.safetensors + head.npz), e.g. built by scripts/build_bge.py --out.
    """
    path = Path(path)
    if path not in _BY_PATH:
        if (path / "model.onnx").exists():
            _BY_PATH[path] = BgeBackend(path)
        elif (path / "head.npz").exists():
            _BY_PATH[path] = PotionBackend(path)
        else:
            raise FileNotFoundError("No bge or potion model in {}".format(path))
    return _BY_PATH[path]


def clear_cache():
    _LOADED.clear()
    _BY_PATH.clear()


def model_dir(name, lang="en_US") -> Path:
    return language.topdir(lang).joinpath(name)


###############################################################################
def window(text: str, span: Optional[Tuple[int, int]], surface: Optional[str], max_chars: int):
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
    the result. parser.parse hands the backends text in this form, so
    training and direct calls must use it too.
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


def mark(text: str, span: Optional[Tuple[int, int]]) -> str:
    """Put marker tokens around the quantity: "in [unused0] 15 minutes [unused1],"."""
    if span is None:
        return text
    start, end = span
    return "{} {} {} {} {}".format(text[:start], MARK_START, text[start:end], MARK_END, text[end:])


def _scores_to_choice(scores):
    return max(range(len(scores)), key=lambda i: scores[i])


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
    Model2Vec static embeddings (minishlab/potion-base-8M): a token -> vector
    table, a text is the mean of its token vectors (the modern GloVe). The
    feature vector is [mean of the whole text, mean of the `local` tokens
    around the quantity], fed to a logistic-regression head (`head.npz`,
    trained offline with scikit-learn via `fit`).
    """

    name = "potion"
    HF_MODEL = "minishlab/potion-base-8M"

    def __init__(self, model_dir, local: int = 10, max_chars: int = 1500):
        import numpy as np
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.np = np
        self.local = local
        self.max_chars = max_chars
        tensors = _read_safetensors(model_dir / "model.safetensors")
        assert "mapping" not in tensors, "vocabulary-quantized models not supported"
        self.embeddings = tensors["embeddings"].astype(np.float32)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        tok_model = json.loads((model_dir / "tokenizer.json").read_text())["model"]
        self.unk_id = tok_model["vocab"].get(tok_model.get("unk_token"))
        self.labels, self.W, self.b = None, None, None
        if (model_dir / "head.npz").exists():
            self.load(model_dir / "head.npz")

    @staticmethod
    def available(lang="en_US"):
        try:
            import numpy  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return False
        d = model_dir("potion", lang)
        return all((d / f).exists() for f in ("model.safetensors", "tokenizer.json", "head.npz"))

    def _mean(self, ids):
        ids = [t for t in ids if t != self.unk_id]
        if not ids:
            return self.np.zeros(self.embeddings.shape[1], dtype=self.np.float32)
        v = self.embeddings[ids].mean(axis=0)
        return v / (self.np.linalg.norm(v) or 1.0)

    def features(self, text, span=None, surface=None):
        text, span = window(text, span, surface, self.max_chars)
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids
        whole = self._mean(ids)
        if span is None:
            return self.np.concatenate([whole, whole])
        inside = [i for i, (s, e) in enumerate(enc.offsets) if s < span[1] and e > span[0]]
        if not inside:
            return self.np.concatenate([whole, whole])
        lo, hi = max(0, inside[0] - self.local), inside[-1] + self.local + 1
        return self.np.concatenate([whole, self._mean(ids[lo:hi])])

    def fit(self, examples, C: float = 10.0):
        """examples: list of dicts with text, label, optional span/surface."""
        from sklearn.linear_model import LogisticRegression

        X = self.np.stack([self.features(e["text"], e.get("span"), e.get("surface")) for e in examples])
        lr = LogisticRegression(C=C, max_iter=3000).fit(X, [e["label"] for e in examples])
        self.labels = list(lr.classes_)
        self.W = lr.coef_.astype(self.np.float32)
        self.b = lr.intercept_.astype(self.np.float32)
        return self

    def save(self, path):
        self.np.savez_compressed(
            path, W=self.W, b=self.b, labels=self.np.array(self.labels), local=self.local, text_mode=self.text_mode
        )

    def load(self, path):
        data = self.np.load(path)
        self.W, self.b, self.labels = data["W"], data["b"], [str(x) for x in data["labels"]]
        self.local = int(data["local"])
        self.text_mode = str(data["text_mode"]) if "text_mode" in data else "normalized"

    def choose(self, surface, text, candidates, span=None) -> int:
        logits = self.W @ self.features(text, span, surface) + self.b
        return _scores_to_choice(
            [logits[self.labels.index(c.name)] if c.name in self.labels else -1e9 for c in candidates]
        )


def train_potion(out_dir, lang="en_US", usage=None, base_dir=None):
    """
    Build a potion backend in `out_dir`: the potion-base-8M files (from
    `base_dir`, else the packaged model, else downloaded from the Hugging
    Face hub) and a logistic-regression head trained on the training files
    (`usage` replaces train/usage.json). Needs scikit-learn (and
    huggingface_hub for the download): ``pip install quantulum3[train]``.
    """
    import shutil

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if base_dir is None:
        packaged = model_dir("potion", lang)
        if (packaged / "model.safetensors").exists():
            base_dir = packaged
        else:
            from huggingface_hub import snapshot_download

            base_dir = snapshot_download(PotionBackend.HF_MODEL)
    base_dir = Path(base_dir)
    if base_dir.resolve() != out_dir.resolve():
        for name in ("model.safetensors", "tokenizer.json", "config.json", "README.md"):
            if (base_dir / name).exists():
                shutil.copyfile(base_dir / name, out_dir / name)
    backend = PotionBackend(out_dir)
    backend.fit(pair_augment(training_examples(lang, usage=usage), lang=lang))
    backend.save(out_dir / "head.npz")
    _BY_PATH.pop(out_dir, None)
    _LOADED.pop(("potion", lang), None)
    return backend


###############################################################################
class BgeBackend(Backend):
    """
    BAAI/bge-small-en-v1.5 fine-tuned as a unit/entity classifier (see
    scripts/build_bge.py), int8 ONNX. Input: "<surface>" [SEP] text with the
    quantity between [unused0] ... [unused1]; logits are restricted to the
    candidates.
    """

    name = "bge"
    MAX_LEN = 192
    MAX_CHARS = 700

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
        self.tokenizer = self.configure(Tokenizer.from_file(str(model_dir / "tokenizer.json")))
        self.labels = json.loads((model_dir / "labels.json").read_text())
        config = model_dir / "config.json"
        if config.exists():
            self.text_mode = json.loads(config.read_text()).get("text_mode", "normalized")

    @staticmethod
    def available(lang="en_US"):
        try:
            import numpy  # noqa: F401
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return False
        d = model_dir("bge", lang)
        return all((d / f).exists() for f in ("model.onnx", "tokenizer.json", "labels.json"))

    @classmethod
    def encode_input(cls, surface, text, span=None, max_chars=None):
        """The (first, second) text pair the model sees."""
        text, span = window(text, span, surface, max_chars or cls.MAX_CHARS)
        return surface or "quantity", mark(text, span)

    @classmethod
    def configure(cls, tokenizer):
        """Truncation/padding of a `tokenizers.Tokenizer` as used by the model."""
        tokenizer.enable_truncation(cls.MAX_LEN, strategy="only_second")
        tokenizer.no_padding()
        return tokenizer

    @classmethod
    def encode(cls, tokenizer, surface, text, span=None):
        """
        Encoding of one input, shared by training (scripts/build_bge.py) and
        inference. The character window is shrunk until the quantity markers
        survive the token truncation (number-heavy text has many tokens per
        character).
        """
        marker = tokenizer.token_to_id(MARK_END)
        max_chars = cls.MAX_CHARS
        while True:
            enc = tokenizer.encode(*cls.encode_input(surface, text, span, max_chars))
            if span is None or marker in enc.ids or max_chars < 50:
                return enc
            max_chars //= 2

    def choose(self, surface, text, candidates, span=None) -> int:
        np = self.np
        enc = self.encode(self.tokenizer, surface, text, span)
        feed = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
        }
        logits = self.session.run(["logits"], feed)[0][0]
        return _scores_to_choice(
            [logits[self.labels.index(c.name)] if c.name in self.labels else -1e9 for c in candidates]
        )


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
            text, span = o["text"] + " " + e["text"], (e["span"][0] + shift, e["span"][1] + shift)
        extra.append(dict(e, text=text, span=span))
    return examples + extra


def _train_file(name, lang):
    path = language.topdir(lang).joinpath("train", name)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def training_examples(lang="en_US", wiki=None, usage=None, max_chars: int = 1500, normalized: bool = True):
    """
    Examples {text, label, span, surface} for potion/bge from the training
    files in quantulum3/_lang/<lang>/train/, preprocessed like parser.parse
    does (`normalize`):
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
        examples.append({"text": text, "label": ex["unit"], "surface": ex["surface"], "span": span})
    for page in _train_file("wiki.json", lang) if wiki is None else wiki:
        for paragraph in wiki_paragraphs(page["text"]):
            text, _ = prep(paragraph[:max_chars], None)
            examples.append({"text": text, "label": page["unit"], "surface": None, "span": None})
    return examples
