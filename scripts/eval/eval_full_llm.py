#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fully LLM-based extraction: give the whole input to a small LLM and let it
return the list of quantities directly (JSON, grammar-constrained), then
compare with quantulum3's regular parser.

    uv run --all-extras python -u scripts/eval/eval_full_llm.py

The LLM's free-text unit names are mapped to quantulum's unit names
(exact name -> surface/symbol lookup, using the LLM's entity to break ties ->
quantulum's parser on "1 <unit>" as a last resort) so both systems can be
scored the same way.

Scores
- parser tests (quantities.json + quantities.ambiguity.json): a test passes if
  the multiset of (value, unit) equals the expected one; plus quantity-level
  precision/recall. Surfaces/spans are ignored (lenient for both systems).
- challenge set: does any extracted quantity carry the gold unit (or, for
  entity items, the gold entity)?
"""

import time  # noqa: I001

_T0 = time.perf_counter()

import argparse
import json
import statistics
import sys
from pathlib import Path

from tabulate import tabulate

from quantulum3 import language, load, parser

HERE = Path(__file__).parent

MODELS = {
    "qwen3.5-0.8b": ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf"),
    "qwen3.5-2b": ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf"),
    "qwen3.5-4b": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
    "qwen3.5-9b": ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"),
}

INSTRUCTIONS = """Extract every quantity (a number, optionally with a unit) from the text.
For each quantity return:
- "surface": the exact text span of the quantity, e.g. "20 million pounds"
- "value": the numeric value as a JSON number (convert number words such as "two" or "1.5 million"; for a range such as "5 to 10 kg" give the midpoint)
- "unit": the full English unit name, singular, British spelling, e.g. "metre", "kilometre per hour", "square kilometre", "pound sterling", "pound-mass", "degree Celsius", "minute of arc", "dollar per kilogram"; use "dimensionless" for a number without a unit
- "entity": the kind of quantity, e.g. "length", "time", "currency", "mass", "angle", "temperature", "speed", "torque", "dimensionless"
Do not extract years or dates. Return {"quantities": [...]}, an empty list if there are none.

Example text: "The 3 km run took me 15 minutes and the shoes cost $120."
Example answer: {"quantities": [{"surface": "3 km", "value": 3, "unit": "kilometre", "entity": "length"}, {"surface": "15 minutes", "value": 15, "unit": "minute", "entity": "time"}, {"surface": "$120", "value": 120, "unit": "dollar", "entity": "currency"}]}

Example text: "Nearly two dozen hikers climbed 1,200 ft at 3 mph."
Example answer: {"quantities": [{"surface": "two dozen", "value": 24, "unit": "dimensionless", "entity": "dimensionless"}, {"surface": "1,200 ft", "value": 1200, "unit": "foot", "entity": "length"}, {"surface": "3 mph", "value": 3, "unit": "mile per hour", "entity": "speed"}]}

Text: "{text}"
Answer:"""

SCHEMA = {
    "type": "object",
    "properties": {
        "quantities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "surface": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "entity": {"type": "string"},
                },
                "required": ["surface", "value", "unit", "entity"],
            },
        }
    },
    "required": ["quantities"],
}


class LLMExtractor:
    def __init__(self, name, n_threads=4, n_gpu_layers=0):
        import jinja2
        from llama_cpp import Llama, LlamaGrammar

        repo, fname = MODELS[name]
        self.llm = Llama.from_pretrained(
            repo,
            fname,
            n_ctx=4096,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        self.template = jinja2.Environment(
            loader=jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True
        ).from_string(self.llm.metadata["tokenizer.chat_template"])
        self.grammar = LlamaGrammar.from_json_schema(json.dumps(SCHEMA), verbose=False)

    def extract(self, text):
        user = INSTRUCTIONS.replace("{text}", text)
        prompt = self.template.render(
            messages=[{"role": "user", "content": user}],
            add_generation_prompt=True,
            enable_thinking=False,
            bos_token="",
        )
        out = self.llm.create_completion(
            prompt, grammar=self.grammar, max_tokens=800, temperature=0.0
        )
        raw = out["choices"][0]["text"]
        try:
            return json.loads(raw)["quantities"], out["usage"]["completion_tokens"]
        except json.JSONDecodeError:
            return [], out["usage"]["completion_tokens"]


###############################################################################
def canonical_unit(unit, entity):
    """Map a free-text unit name to a quantulum unit name. Returns (name, how)."""
    units_ = load.units()
    raw = (unit or "").strip()
    lower = raw.lower()
    if lower in ("", "dimensionless", "none", "number", "count", "unitless"):
        return "dimensionless", "name"
    norm = (
        lower.replace("meter", "metre")
        .replace("liter", "litre")
        .replace("degrees ", "degree ")
    )
    names_lower = {n.lower(): n for n in units_.names}
    for cand in (lower, norm):
        if cand in names_lower:
            return names_lower[cand], "name"
    cands = (
        units_.surfaces.get(raw)
        or units_.symbols.get(raw)
        or units_.surfaces_lower.get(lower)
        or units_.symbols_lower.get(lower)
        or units_.surfaces_lower.get(norm)
    )
    if cands:
        if len(cands) == 1:
            return next(iter(cands)).name, "surface"
        same = [c for c in cands if c.entity.name.lower() == (entity or "").lower()]
        if len(same) == 1:
            return same[0].name, "surface+entity"
        return "AMBIGUOUS({})".format(raw), "ambiguous"
    quants = parser.parse("1 " + norm)
    if len(quants) == 1 and quants[0].unit.name != "dimensionless":
        return quants[0].unit.name, "quantulum-parse"
    return "UNRESOLVED({})".format(raw), "unresolved"


def close(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def match(expected, predicted):
    """Greedy matching of (value, unit) pairs. Returns #matched."""
    left = list(predicted)
    n = 0
    for v, u in expected:
        for i, (pv, pu) in enumerate(left):
            if pu == u and pv is not None and close(float(pv), float(v)):
                n += 1
                del left[i]
                break
    return n


def parser_tests():
    tests = []
    for fname in ("quantities.ambiguity.json", "quantities.json"):
        path = language.topdir("en_US").joinpath("tests", fname)
        for t in json.load(path.open(encoding="utf-8")):
            tests.append(
                {
                    "set": "ambiguity" if "ambiguity" in fname else "quantities",
                    "text": t["req"],
                    "expected": [(r["value"], r["unit"]) for r in t["res"]],
                }
            )
    return tests


def challenge_tests():
    items = json.load(open(HERE / "disambiguation_challenge.json"))
    for it in items:
        it["set"] = "challenge"
    return items


def quantulum_extract(text):
    return [
        {"value": q.value, "unit": q.unit.name, "entity": q.unit.entity.name, "surface": q.surface}
        for q in parser.parse(text)
    ]


def evaluate(name, extract, canonicalize):
    rows, hows = [], {}
    tests = parser_tests() + challenge_tests()
    for n, t in enumerate(tests):
        t0 = time.perf_counter()
        quants, ntok = extract(t["text"])
        dt = time.perf_counter() - t0
        pred = []
        for q in quants:
            if canonicalize:
                unit, how = canonical_unit(q.get("unit"), q.get("entity"))
                hows[how] = hows.get(how, 0) + 1
            else:
                unit = q["unit"]
            pred.append((q.get("value"), unit, (q.get("entity") or "").lower()))
        row = {"set": t["set"], "text": t["text"], "pred": pred, "raw": quants, "s": dt, "tokens": ntok}
        if t["set"] == "challenge":
            gold = t["gold"]
            if "key" in t:
                ents = {e for _, _, e in pred}
                for _, u, _ in pred:
                    if u in load.units().names:
                        ents.add(load.units().names[u].entity.name.lower())
                row["ok"] = gold.lower() in ents
            else:
                row["ok"] = any(u == gold for _, u, _ in pred)
        else:
            exp = t["expected"]
            m = match(exp, [(v, u) for v, u, _ in pred])
            row.update(expected=exp, matched=m, ok=(m == len(exp) == len(pred)))
        rows.append(row)
        if (n + 1) % 25 == 0:
            print("  {}: {}/{}".format(name, n + 1, len(tests)))
    return rows, hows


def summarize(results, cold):
    table = []
    for name, (rows, hows) in results.items():
        r = {"pipeline": name}
        for s in ("ambiguity", "quantities"):
            sub = [x for x in rows if x["set"] == s]
            r["{} tests".format(s)] = "{}/{}".format(sum(x["ok"] for x in sub), len(sub))
        sub = [x for x in rows if x["set"] in ("ambiguity", "quantities")]
        tp = sum(x["matched"] for x in sub)
        npred = sum(len(x["pred"]) for x in sub)
        nexp = sum(len(x["expected"]) for x in sub)
        r["quantity P/R"] = "{:.0%}/{:.0%}".format(tp / max(npred, 1), tp / max(nexp, 1))
        sub = [x for x in rows if x["set"] == "challenge"]
        r["challenge"] = "{:.1%}".format(sum(x["ok"] for x in sub) / len(sub))
        secs = sorted(x["s"] for x in rows)
        r["median s/text"] = "{:.3f}".format(statistics.median(secs))
        r["p95 s/text"] = "{:.3f}".format(secs[int(0.95 * len(secs))])
        r["load s"] = "{:.1f}".format(cold.get(name, 0))
        r["unit mapping"] = ", ".join("{} {}".format(k, v) for k, v in sorted(hows.items()))
        table.append(r)
    return tabulate(table, headers="keys", tablefmt="github")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3.5-0.8b,qwen3.5-2b,qwen3.5-4b")
    ap.add_argument("--gpu-models", default="", help="run these on Metal instead of CPU")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    models = [m for m in args.models.split(",") if m]
    gpu = [m for m in args.gpu_models.split(",") if m]
    print(
        "Full-LLM extraction vs quantulum: CPU models {} ({} threads), GPU models {}; results -> {}".format(
            models, args.threads, gpu, out
        )
    )
    results, cold = {}, {}

    print("[quantulum] regular parser with TF-IDF classifier")
    t0 = time.perf_counter()
    quantulum_extract("warm up 1 m")
    cold["quantulum (tfidf)"] = time.perf_counter() - t0
    results["quantulum (tfidf)"] = evaluate(
        "quantulum", lambda text: (quantulum_extract(text), 0), canonicalize=False
    )

    for name in models + gpu:
        on_gpu = name in gpu
        label = "full-LLM {}{}".format(name, " (Metal GPU)" if on_gpu else "")
        print("[{}]".format(label))
        t0 = time.perf_counter()
        ex = LLMExtractor(name, n_threads=args.threads, n_gpu_layers=-1 if on_gpu else 0)
        cold[label] = time.perf_counter() - t0
        results[label] = evaluate(name, ex.extract, canonicalize=True)
        del ex
        (out / "full_llm.json").write_text(
            json.dumps({k: {"rows": v[0], "mapping": v[1]} for k, v in results.items()}, indent=1, default=str)
        )
        print(summarize({label: results[label]}, cold))

    text = summarize(results, cold)
    print(text)
    (out / "full_llm_summary.md").write_text(text + "\n")
    print("full-llm eval done")


if __name__ == "__main__":
    sys.exit(main())
