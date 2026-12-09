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

To show what the model looked at, ``model_bytes()`` adds the last layer's
attention weights and values to the model's outputs, and ``explain()`` turns
them into each token's share in that layer's attention output for the quantity.
"""

import json
import unicodedata
from pathlib import Path

import numpy as np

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
# Reading and extending the ONNX model (Pyodide has no ``onnx``): just enough
# of the protobuf wire format, and the field numbers of onnx.proto used here
MODEL_GRAPH = 7
GRAPH_NODE, GRAPH_INITIALIZER, GRAPH_OUTPUT = 1, 5, 12
NODE_INPUT, NODE_OUTPUT, NODE_OP_TYPE = 1, 2, 4
TENSOR_DIMS, TENSOR_DATA_TYPE, TENSOR_NAME, TENSOR_RAW_DATA = 1, 2, 8, 9
TENSOR_FLOAT_DATA, TENSOR_INT32_DATA = 4, 5
DTYPES = {1: np.float32, 3: np.int8}  # onnx.TensorProto.FLOAT, INT8


def _varint(buf, i):
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, i
        shift += 7


def _fields(buf):
    """(number, value, start, end) of each field of a protobuf message: an
    int, or a memoryview of a length-delimited field."""
    buf = memoryview(buf)
    i = 0
    while i < len(buf):
        start = i
        key, i = _varint(buf, i)
        number, wire_type = key >> 3, key & 7
        if wire_type == 0:
            value, i = _varint(buf, i)
        elif wire_type == 2:
            n, i = _varint(buf, i)
            value, i = buf[i : i + n], i + n
        else:
            assert wire_type in (1, 5), wire_type  # fixed 64 / 32 bit
            n = 8 if wire_type == 1 else 4
            value, i = buf[i : i + n], i + n
        yield number, value, start, i


def _encode_varint(n):
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _field(number, payload):
    """A length-delimited field."""
    return _encode_varint(number << 3 | 2) + _encode_varint(len(payload)) + payload


def _strings(message, number):
    return [bytes(v).decode() for n, v, _, _ in _fields(message) if n == number]


def _ints(values):
    """The values of a repeated integer field, packed or not."""
    out = []
    for value in values:
        if isinstance(value, int):
            out.append(value)
            continue
        i = 0
        while i < len(value):
            v, i = _varint(value, i)
            out.append(v)
    return out


def _tensor(message):
    """A TensorProto as a numpy array."""
    fields = {}
    for number, value, _, _ in _fields(message):
        fields.setdefault(number, []).append(value)
    dtype = DTYPES[fields[TENSOR_DATA_TYPE][0]]
    if TENSOR_RAW_DATA in fields:
        data = np.frombuffer(fields[TENSOR_RAW_DATA][0], dtype)
    elif TENSOR_FLOAT_DATA in fields:
        data = np.frombuffer(b"".join(fields[TENSOR_FLOAT_DATA]), "<f4")
    else:  # small integers; negative ones are 64-bit two's complement
        ints = _ints(fields[TENSOR_INT32_DATA])
        data = np.array(ints, np.uint64).view(np.int64).astype(dtype)
    return data.reshape(_ints(fields.get(TENSOR_DIMS, [])))


class Explainer:
    """
    The model with the last layer's attention weights [1, heads, T, T] and the
    values [1, heads, T, head size] they average as extra outputs, and the
    layer's output projection W_O [heads * head size, d], which maps the
    averaged values into the model's hidden states.
    """

    def __init__(self, path):
        model = Path(path).read_bytes()
        (graph_field,) = [f for f in _fields(model) if f[0] == MODEL_GRAPH]
        graph = graph_field[1]
        nodes, tensors = [], {}
        for number, value, _, _ in _fields(graph):
            if number == GRAPH_NODE:
                nodes.append(
                    {
                        "input": _strings(value, NODE_INPUT),
                        "output": _strings(value, NODE_OUTPUT),
                        "op_type": _strings(value, NODE_OP_TYPE)[0],
                    }
                )
            elif number == GRAPH_INITIALIZER:
                (name,) = _strings(value, TENSOR_NAME)
                tensors[name] = value
        consumers = {}
        for node in nodes:
            for name in node["input"]:
                consumers.setdefault(name, []).append(node)
        # the nodes are in the order of the layers
        softmax = [node for node in nodes if node["op_type"] == "Softmax"][-1]
        # softmax -> matmul with the values -> (transpose, reshape, quantize)
        # -> the output projection
        (matmul,) = consumers[softmax["output"][0]]
        out = matmul
        while out["op_type"] != "MatMulInteger":
            (out,) = [c for c in consumers[out["output"][0]] if c["op_type"] != "Shape"]
        weight = out["input"][1]
        zero_point = _tensor(tensors[weight.replace("_quantized", "_zero_point")])
        assert not zero_point.any(), zero_point
        scale = _tensor(tensors[weight.replace("_quantized", "_scale")])
        self.w_out = _tensor(tensors[weight]).astype(np.float32) * scale
        self.outputs = [softmax["output"][0], matmul["input"][1]]
        float_tensor = _field(1, b"\x08\x01")  # TypeProto(tensor_type(elem_type=FLOAT))
        outputs = b"".join(
            _field(GRAPH_OUTPUT, _field(1, name.encode()) + _field(2, float_tensor))
            for name in self.outputs
        )
        _, _, start, end = graph_field
        self.model = (
            model[:start] + _field(MODEL_GRAPH, bytes(graph) + outputs) + model[end:]
        )

    def contributions(self, flags, attention, values):
        """
        Each token's share in the last layer's attention output for the
        quantity (the tokens with `flags`, or all if none): the length of the
        sum over heads of attention * W_O value (Kobayashi et al., 2020),
        averaged over the quantity's tokens as the classifier averages them.
        """
        rows = flags.astype(bool) if flags.any() else np.ones(len(flags), bool)
        heads, _, size = values.shape
        mean = attention[:, rows].mean(1)  # [heads, T]
        w_out = self.w_out.reshape(heads, size, -1)
        vectors = np.einsum("ht,htk,hkd->td", mean, values, w_out, optimize=True)
        norms = np.linalg.norm(vectors, axis=1)
        return norms / norms.sum()


def token_spans(tokenizer, text, span):
    """
    (start, end) in `text` of the tokens PotionBackend.featurize gives the
    model for the quantity at `span`: a window of ±MAX_REL tokens.
    """
    cut_text, cut_span = md.window(text, span, md.PotionBackend.MAX_CHARS)
    cut = span[0] - cut_span[0]
    offsets = tokenizer.encode(cut_text).offsets
    inside = [
        i for i, (s, e) in enumerate(offsets) if s < cut_span[1] and e > cut_span[0]
    ]
    a, b = inside[0], min(inside[-1], inside[0] + md.PotionBackend.MAX_SPAN - 1)
    lo = max(0, a - md.PotionBackend.MAX_REL)
    hi = min(len(offsets), b + md.PotionBackend.MAX_REL + 1)
    return [(s + cut, e + cut) for s, e in offsets[lo:hi]]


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
        self.calls = []  # the model calls answered in this round of parsing

    def choose(self, surface, text, candidates, span=None) -> int:
        feat = self.featurize(self.tokenizer, text, span, with_case=self.use_case)
        key = tuple(tuple(f.tolist()) for f in feat)
        if key not in self.cache:
            self.pending[key] = feat
            return 0
        logits = self.cache[key]
        scores = [
            logits[self.labels.index(c.name)] if c.name in self.labels else -1e9
            for c in candidates
        ]
        self.calls.append(
            {
                "surface": surface,
                "text": text,
                "span": span,
                "feat": feat,
                "names": [c.name for c in candidates],
                "scores": scores,
            }
        )
        return md._scores_to_choice(scores)


MODEL_DIR = md.model_dir("potion", "en_US")
BACKEND = BrowserPotionBackend(MODEL_DIR)
md.set_backend(BACKEND)
EXPLAINER = Explainer(MODEL_DIR / "model.onnx")
# the model's extra outputs, for `explain`
EXPLAIN_OUTPUTS = EXPLAINER.outputs


def model_bytes():
    """The ONNX model, with the extra outputs for `explain`."""
    return EXPLAINER.model


def _certainty(call):
    """[candidate, probability] of a model call, most probable first."""
    scores = np.asarray(call["scores"])
    p = np.exp(scores - scores.max())
    p /= p.sum()
    return sorted(
        ([name, round(float(x), 4)] for name, x in zip(call["names"], p)),
        key=lambda c: -c[1],
    )


def _decided(call, quantity):
    """
    Whether model call `call` chose the unit, entity or a base unit of
    `quantity`. Overlapping is not enough: the call can belong to a regex
    match the parser dropped ("18 and" asks for day or dime in "between 18
    and 22 °C").
    """
    chosen = call["names"][int(np.argmax(call["scores"]))]
    unit = quantity.unit
    parts = {unit.name, unit.entity.name}
    parts |= {d["base"] for d in unit.original_dimensions or []}
    return (
        chosen in parts
        and call["span"][0] < quantity.span[1]
        and call["span"][1] > quantity.span[0]
    )


def parse(text, full=False):
    """
    The quantities in `text` as a JSON list of {span, json, unit, model}:
    their (start, end) code point offsets, their own pretty-printed JSON, the
    unit name, and the model calls that chose among candidates for them
    ({call: index for `explain`, surface, certainty}). None if model calls are
    pending.
    """
    BACKEND.pending.clear()
    BACKEND.calls.clear()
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
                "unit": q.unit.name,
                "model": [
                    {"call": i, "surface": c["surface"], "certainty": _certainty(c)}
                    for i, c in enumerate(BACKEND.calls)
                    if c["text"] == text and _decided(c, q)
                ],
            }
            for q in quantities
        ]
    )


def _inputs(feat):
    names = (
        ["ids", "flags", "rel", "case"] if BACKEND.use_case else ["ids", "flags", "rel"]
    )
    return {name: f.tolist() for name, f in zip(names, feat)}


def pending():
    """Model inputs to compute: a list of {input name: list of ints}."""
    return [_inputs(feat) for feat in BACKEND.pending.values()]


def answer(logits):
    """Store the logits computed for `pending()`, in the same order."""
    logits = list(logits)
    assert len(logits) == len(BACKEND.pending)
    for key, row in zip(BACKEND.pending, logits):
        BACKEND.cache[key] = list(row)
    BACKEND.pending.clear()


def explain_inputs(call):
    """The model inputs of model call `call` of the last `parse`."""
    return _inputs(BACKEND.calls[call]["feat"])


def explain(call, data, dims):
    """
    What model call `call` of the last `parse` looked at, from the model's
    EXPLAIN_OUTPUTS for `explain_inputs(call)` (their float32 data and dims):
    JSON {tokens: [start, end] of each token the model saw, in code points;
    shares: each token's share in the last layer's attention output for the
    quantity}.
    """
    c = BACKEND.calls[call]
    attention, values = (
        np.frombuffer(d.to_bytes(), np.float32).reshape(list(shape))[0]
        for d, shape in zip(data, dims)
    )
    flags = c["feat"][1]
    shares = EXPLAINER.contributions(flags, attention, values)
    tokens = token_spans(BACKEND.tokenizer, c["text"], c["span"])
    assert len(tokens) == len(flags), (len(tokens), len(flags))
    return json.dumps({"tokens": tokens, "shares": shares.round(4).tolist()})
