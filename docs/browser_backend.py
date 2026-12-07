"""
Run quantulum3 with its potion disambiguation model in the browser (Pyodide).

Pyodide has neither ``tokenizers`` nor ``onnxruntime``, so this module

- re-implements the model's BERT WordPiece tokenizer in pure Python, and
- leaves the ONNX model to JavaScript (onnxruntime-web).

onnxruntime-web is asynchronous, but quantulum3 calls the model synchronously
while parsing. ``parse`` therefore works in rounds: a model call whose input is
not cached yet is recorded in ``pending()`` and answered with a placeholder;
JavaScript computes the logits of the pending inputs and hands them to
``answer()``; then parsing is repeated. ``parse`` returns the result of the
first round in which every model call was answered from the cache.
"""

import json
import unicodedata
from pathlib import Path

from quantulum3 import model_disambiguation as md
from quantulum3 import parser


###############################################################################
# BERT WordPiece tokenizer (the subset of HF `tokenizers` used by potion)
def _is_control(c):
    # as in tokenizers' BertNormalizer: \t \n \r count as whitespace, and
    # unassigned code points (Cn) are kept
    return c not in "\t\n\r" and unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs")


def _is_whitespace(c):
    return c in "\t\n\r" or c.isspace() or unicodedata.category(c) == "Zs"


def _is_punctuation(c):
    cp = ord(c)
    ascii_punct = 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126
    return ascii_punct or unicodedata.category(c).startswith("P")


def _is_chinese(cp):
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B920 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


class Encoding:
    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets


class WordPieceTokenizer:
    """
    Drop-in for ``tokenizers.Tokenizer.encode(text, add_special_tokens=False)``
    with a BertNormalizer + BertPreTokenizer + WordPiece tokenizer.json.

    Gives the same ids and offsets as ``tokenizers`` except for ~600 code
    points added in Unicode 11 or later, which ``tokenizers`` treats as
    unassigned (e.g. U+0898, U+2E55).
    """

    def __init__(self, path):
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        norm, model = cfg["normalizer"], cfg["model"]
        assert norm["type"] == "BertNormalizer", norm
        assert cfg["pre_tokenizer"]["type"] == "BertPreTokenizer", cfg["pre_tokenizer"]
        assert model["type"] == "WordPiece", model["type"]
        self.clean_text = norm["clean_text"]
        self.chinese = norm["handle_chinese_chars"]
        self.lowercase = norm["lowercase"]
        # strip_accents=None means: follow lowercase
        self.strip_accents = (
            self.lowercase if norm["strip_accents"] is None else norm["strip_accents"]
        )
        self.vocab = model["vocab"]
        self.unk_id = self.vocab[model["unk_token"]]
        self.prefix = model["continuing_subword_prefix"]
        self.max_chars = model["max_input_chars_per_word"]

    def _normalize(self, c):
        cp = ord(c)
        if self.clean_text:
            if cp == 0 or cp == 0xFFFD or _is_control(c):
                return ""
            if _is_whitespace(c):
                return " "
        pad = self.chinese and _is_chinese(cp)
        if self.strip_accents:
            c = "".join(
                x
                for x in unicodedata.normalize("NFD", c)
                if unicodedata.category(x) != "Mn"
            )
        if self.lowercase:
            c = c.lower()
        return " " + c + " " if pad else c

    def _words(self, text):
        """Pre-tokenized words as (normalized chars, original index per char)."""
        words, chars, origin = [], [], []

        def flush():
            if chars:
                words.append(("".join(chars), list(origin)))
                chars.clear()
                origin.clear()

        for i, c in enumerate(text):
            for n in self._normalize(c):
                if n.isspace():
                    flush()
                elif _is_punctuation(n):
                    flush()
                    words.append((n, [i]))
                else:
                    chars.append(n)
                    origin.append(i)
        flush()
        return words

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        ids, offsets = [], []
        for word, origin in self._words(text):
            pieces = self._wordpiece(word)
            if pieces is None:
                ids.append(self.unk_id)
                offsets.append((origin[0], origin[-1] + 1))
                continue
            for tid, s, e in pieces:
                ids.append(tid)
                offsets.append((origin[s], origin[e - 1] + 1))
        return Encoding(ids, offsets)

    def _wordpiece(self, word):
        """Greedy longest-match-first pieces (id, start, end), None if unknown."""
        if len(word) > self.max_chars:
            return None
        pieces, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                sub = word[start:end] if start == 0 else self.prefix + word[start:end]
                if sub in self.vocab:
                    pieces.append((self.vocab[sub], start, end))
                    break
            else:
                return None
            start = end
        return pieces


###############################################################################
class BrowserPotionBackend(md.PotionBackend):
    """PotionBackend whose model runs outside Python (see module docstring)."""

    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.tokenizer = WordPieceTokenizer(model_dir / "tokenizer.json")
        self.labels = json.loads(
            (model_dir / "labels.json").read_text(encoding="utf-8")
        )
        cfg_path = model_dir / "config.json"
        cfg = (
            json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg_path.exists()
            else {}
        )
        self.use_case = cfg.get("use_case", True)
        self.cache = {}
        self.pending = {}

    def choose(self, surface, text, candidates, span=None) -> int:
        feat = self.featurize(self.tokenizer, text, span, with_case=self.use_case)
        key = tuple(tuple(f.tolist()) for f in feat)
        if key not in self.cache:
            self.pending[key] = feat
            return 0
        logits = self.cache[key]
        return md._scores_to_choice(
            [
                logits[self.labels.index(c.name)] if c.name in self.labels else -1e9
                for c in candidates
            ]
        )


MODEL_DIR = md.model_dir("potion", "en_US")
BACKEND = BrowserPotionBackend(MODEL_DIR)
md.set_backend(BACKEND)


def parse(text, full=False):
    """
    The quantities in `text` as a JSON list of {span, json}: their (start,
    end) code point offsets and their own pretty-printed JSON. None if model
    calls are pending.
    """
    BACKEND.pending.clear()
    quantities = parser.parse(text)
    if BACKEND.pending:
        return None
    return json.dumps(
        [
            {
                "span": q.span,
                "json": json.dumps(
                    q.to_dict(include_unit_dict=full, include_entity_dict=full),
                    indent=2,
                    ensure_ascii=False,
                ),
            }
            for q in quantities
        ]
    )


def pending():
    """Model inputs to compute: a list of {input name: list of ints}."""
    names = ["ids", "flags", "rel", "case"] if BACKEND.use_case else ["ids", "flags", "rel"]
    return [
        {name: f.tolist() for name, f in zip(names, feat)}
        for feat in BACKEND.pending.values()
    ]


def answer(logits):
    """Store the logits computed for `pending()`, in the same order."""
    logits = list(logits)
    assert len(logits) == len(BACKEND.pending)
    for key, row in zip(BACKEND.pending, logits):
        BACKEND.cache[key] = list(row)
    BACKEND.pending.clear()
