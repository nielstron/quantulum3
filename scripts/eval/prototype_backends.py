# -*- coding: utf-8 -*-
"""
Prototype disambiguation backends used for the first round of the feasibility
study (scripts/eval/REPORT.md, section 4). Not part of the library: the
supported backends are in quantulum3/model_disambiguation.py.

- LlamaCppBackend: zero-shot multiple choice with a small LLM (llama.cpp)
- EmbeddingBackend: fastembed sentence embeddings, zero-shot or + LR
- OnnxClassifierBackend / StaticEmbeddingBackend: first versions of the
  fine-tuned bge and potion backends (no quantity position)

Extra dependencies: `uv run --with llama-cpp-python --with fastembed ...`
"""

import json
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence


###############################################################################
def describe(candidate) -> str:
    """Human-readable label of a Unit or Entity, used in prompts/zero-shot."""
    entity = getattr(candidate, "entity", None)
    if entity is not None:
        return "{} (unit of {})".format(candidate.name, entity.name)
    return candidate.name


def context_window(text: str, surface: Optional[str], max_chars: int) -> str:
    """
    Cut `text` to at most `max_chars` characters around the first occurrence
    of `surface`. The disambiguation interface only receives the full text,
    not the position of the quantity, so the first occurrence is a guess.
    """
    if len(text) <= max_chars:
        return text
    pos = text.find(surface) if surface else -1
    if pos < 0:
        return text[:max_chars]
    start = max(0, pos - max_chars // 2)
    return text[start : start + max_chars]


###############################################################################
class Backend(ABC):
    name = "backend"

    @abstractmethod
    def choose(self, surface: Optional[str], text: str, candidates: Sequence) -> int:
        """
        Return the index of the chosen candidate.
        :param surface: the ambiguous surface (e.g. "minutes"), None for
            entities that are ambiguous by dimensionality
        :param text: the full text handed to the parser
        :param candidates: Unit or Entity objects (at least two)
        """


###############################################################################
_PROMPT = """Text: "{text}"

In this text, what does {what} mean? Choose the most likely option.
{options}

Reply with only the letter of the correct option."""

_LETTERS = "ABCDEFGHIJ"


class LlamaCppBackend(Backend):
    """
    Zero-shot multiple choice with a small instruction-tuned LLM (GGUF via
    llama.cpp). One forward pass per call: we compare the logits of the option
    letters for the first answer token, nothing is generated.
    """

    def __init__(
        self,
        repo_id: str,
        filename: str,
        n_threads: int = 4,
        n_ctx: int = 2048,
        max_chars: int = 1200,
        n_gpu_layers: int = 0,
    ):
        import jinja2
        import numpy as np
        from llama_cpp import Llama

        self._np = np
        self.name = filename.replace(".gguf", "")
        self.max_chars = max_chars
        self.llm = Llama.from_pretrained(
            repo_id=repo_id,
            filename=filename,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        template = self.llm.metadata["tokenizer.chat_template"]
        self._template = jinja2.Environment(
            loader=jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True
        ).from_string(template)
        self._letter_ids = []
        for letter in _LETTERS:
            ids = self.llm.tokenize(letter.encode(), add_bos=False, special=False)
            assert len(ids) == 1, (letter, ids)
            self._letter_ids.append(ids[0])

    def prompt(self, surface, text, candidates) -> str:
        text = context_window(text, surface, self.max_chars).replace('"', "'")
        if surface:
            what = 'the unit "{}"'.format(surface.replace('"', "''"))
        else:
            what = "the physical quantity being measured"
        options = "\n".join(
            "{}. {}".format(_LETTERS[i], describe(c)) for i, c in enumerate(candidates)
        )
        user = _PROMPT.format(text=text, what=what, options=options)
        return self._template.render(
            messages=[{"role": "user", "content": user}],
            add_generation_prompt=True,
            enable_thinking=False,
            bos_token="",
        )

    def choose(self, surface, text, candidates) -> int:
        prompt = self.prompt(surface, text, candidates)
        tokens = self.llm.tokenize(prompt.encode(), add_bos=False, special=True)
        self.llm.reset()
        self.llm.eval(tokens)
        # llama-cpp-python only fills `llm.scores` with logits_all=True (which
        # costs n_ctx x vocab floats), so read the last token's logits directly
        logits = self._np.ctypeslib.as_array(
            self.llm._ctx.get_logits_ith(-1), shape=(self.llm.n_vocab(),)
        )
        scores = [logits[self._letter_ids[i]] for i in range(len(candidates))]
        return max(range(len(candidates)), key=lambda i: scores[i])


###############################################################################
def training_documents(training_set: List[dict], max_chars: int = 1500):
    """
    Turn quantulum's training set (whole Wikipedia pages, GloVe neighbour
    word lists, hand-written sentences) into (text, label) pairs of at most
    `max_chars` characters: Wikipedia pages are split into paragraphs.
    """
    docs = []
    for example in training_set:
        text, label = example["text"], example["unit"]
        if len(text) <= max_chars:
            docs.append((text, label))
            continue
        for paragraph in wiki_paragraphs(text):
            docs.append((paragraph[:max_chars], label))
    return docs


_HEADING = re.compile(r"^=+.*=+$")


def wiki_paragraphs(text: str, min_chars: int = 150) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n")]
    return [p for p in paragraphs if len(p) >= min_chars and not _HEADING.match(p)]


class EmbeddingBackend(Backend):
    """
    Sentence embeddings (ONNX via fastembed) with either
    - mode="lr": a logistic regression trained on quantulum's training set
      (replaces the TF-IDF features, keeps the training data), or
    - mode="zeroshot": cosine similarity between the text and the candidate
      labels (no training data at all).
    """

    def __init__(
        self,
        model_name: str,
        mode: str = "lr",
        training_set: Optional[List[dict]] = None,
        threads: int = 4,
        max_chars: int = 1200,
        cache_path: Optional[str] = None,
        C: float = 10.0,
    ):
        import numpy as np
        from fastembed import TextEmbedding

        self.np = np
        self.mode = mode
        self.max_chars = max_chars
        self.name = "{}+{}".format(model_name.split("/")[-1], mode)
        self.model = TextEmbedding(model_name, threads=threads)
        self._label_cache = {}
        if mode == "lr":
            from sklearn.linear_model import LogisticRegression

            docs = training_documents(training_set)
            texts = [d[0] for d in docs]
            labels = [d[1] for d in docs]
            X = self._embed_cached(texts, cache_path)
            self.clf = LogisticRegression(C=C, max_iter=2000).fit(X, labels)
            self.classes = list(self.clf.classes_)
        elif mode != "zeroshot":
            raise ValueError(mode)

    def _embed(self, texts):
        return self.np.array(list(self.model.embed(texts)))

    def _embed_cached(self, texts, cache_path):
        """Embedding the training set takes a while, cache it by text."""
        if cache_path is None:
            return self._embed(texts)
        try:
            with open(cache_path) as f:
                cache = json.load(f)
        except FileNotFoundError:
            cache = {}
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            for t, e in zip(missing, self._embed(missing)):
                cache[t] = e.tolist()
            with open(cache_path, "w") as f:
                json.dump(cache, f)
        return self.np.array([cache[t] for t in texts])

    def choose(self, surface, text, candidates) -> int:
        np = self.np
        emb = self._embed([context_window(text, surface, self.max_chars)])[0]
        if self.mode == "lr":
            proba = self.clf.predict_proba(emb[None, :])[0]
            scores = [
                proba[self.classes.index(c.name)] if c.name in self.classes else -1
                for c in candidates
            ]
        else:
            labels = [describe(c) for c in candidates]
            missing = [lab for lab in labels if lab not in self._label_cache]
            if missing:
                for lab, e in zip(missing, self._embed(missing)):
                    self._label_cache[lab] = e / np.linalg.norm(e)
            emb = emb / np.linalg.norm(emb)
            scores = [float(emb @ self._label_cache[lab]) for lab in labels]
        return max(range(len(candidates)), key=lambda i: scores[i])


###############################################################################
class OnnxClassifierBackend(Backend):
    """
    A fine-tuned encoder classifier exported to ONNX (see
    the first fine-tune, since replaced by scripts/build_bge.py). Needs only onnxruntime + tokenizers.
    Input: surface [SEP] text; logits are restricted to the candidates.
    """

    def __init__(self, model_dir: str, threads: int = 4, max_len: int = 160):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.name = "finetuned:" + model_dir.rstrip("/").split("/")[-1]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_dir + "/model.onnx", options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(model_dir + "/tokenizer.json")
        self.tokenizer.enable_truncation(max_len, strategy="only_second")
        self.labels = json.load(open(model_dir + "/labels.json"))
        self.max_chars = 1500

    def choose(self, surface, text, candidates) -> int:
        np = self.np
        enc = self.tokenizer.encode(
            surface or "quantity", context_window(text, surface, self.max_chars)
        )
        feed = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
        }
        logits = self.session.run(["logits"], feed)[0][0]
        scores = [
            logits[self.labels.index(c.name)] if c.name in self.labels else -1e9
            for c in candidates
        ]
        return max(range(len(candidates)), key=lambda i: scores[i])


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


class StaticEmbeddingBackend(Backend):
    """
    Model2Vec static embeddings (e.g. minishlab/potion-base-8M, ~30 MB) with a
    logistic-regression head, using only numpy + tokenizers + safetensors at
    runtime. This is the "modern GloVe": a token -> vector table, the text
    vector is the mean of its token vectors.

    The head (n_labels x dim weights + bias) is trained offline with
    scikit-learn (`fit`) and stored as a small .npz file (`save`/`load`).
    """

    def __init__(self, model_dir: str, head_path: Optional[str] = None, max_chars: int = 1200):
        import numpy as np
        from tokenizers import Tokenizer

        self.np = np
        self.name = "static:" + model_dir.rstrip("/").split("/")[-1]
        self.max_chars = max_chars
        tensors = _read_safetensors(model_dir + "/model.safetensors")
        self.embeddings = tensors["embeddings"].astype(np.float32)
        assert "mapping" not in tensors, "vocabulary-quantized models not supported"
        self.tokenizer = Tokenizer.from_file(model_dir + "/tokenizer.json")
        self.tokenizer.enable_truncation(512)
        self.tokenizer.no_padding()
        model = json.load(open(model_dir + "/tokenizer.json"))["model"]
        self.unk_id = model["vocab"].get(model.get("unk_token"))
        self.labels, self.W, self.b = None, None, None
        if head_path:
            self.load(head_path)

    def embed(self, texts):
        np = self.np
        out = np.zeros((len(texts), self.embeddings.shape[1]), dtype=np.float32)
        for i, enc in enumerate(self.tokenizer.encode_batch(texts, add_special_tokens=False)):
            ids = [t for t in enc.ids if t != self.unk_id]
            if ids:
                v = self.embeddings[ids].mean(axis=0)
                out[i] = v / (np.linalg.norm(v) or 1.0)
        return out

    def fit(self, training_set: List[dict], C: float = 10.0):
        from sklearn.linear_model import LogisticRegression

        docs = training_documents(training_set)
        X = self.embed([d[0] for d in docs])
        lr = LogisticRegression(C=C, max_iter=2000).fit(X, [d[1] for d in docs])
        self.labels = list(lr.classes_)
        self.W, self.b = lr.coef_.astype(self.np.float32), lr.intercept_.astype(self.np.float32)
        return self

    def save(self, path: str):
        self.np.savez_compressed(path, W=self.W, b=self.b, labels=self.np.array(self.labels))

    def load(self, path: str):
        data = self.np.load(path)
        self.W, self.b, self.labels = data["W"], data["b"], list(data["labels"])

    def choose(self, surface, text, candidates) -> int:
        x = self.embed([context_window(text, surface, self.max_chars)])[0]
        logits = self.W @ x + self.b  # softmax is monotonic: restricted argmax suffices
        scores = [
            logits[self.labels.index(c.name)] if c.name in self.labels else -1e9
            for c in candidates
        ]
        return max(range(len(candidates)), key=lambda i: scores[i])
