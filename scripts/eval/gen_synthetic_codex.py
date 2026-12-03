#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate synthetic usage sentences with OpenAI's Sol 6.2 through the Codex CLI
(`codex exec`, the user's subscription), one call per label.

Jobs come from results/synthetic_claude/jobs_*.json (all ambiguous labels).
Each sentence comes with the exact quantity substring, so its character span
can be located. Codex runs read-only, ephemeral, in an empty directory, so it
cannot see the repository (in particular not the challenge test set).

    uv run python -u scripts/eval/gen_synthetic_codex.py [--parallel 6]
"""

import argparse
import glob
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
JOBS = HERE / "results" / "synthetic_claude"
OUT = HERE / "results" / "synthetic_sol"
MODEL = "gpt-6.2-sol"
PER_LABEL = 40

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sentences"],
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["surface", "quantity", "text"],
                "properties": {
                    "surface": {"type": "string"},
                    "quantity": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        }
    },
}

PROMPT = """You are writing training data for a classifier that disambiguates units of measurement (e.g. does "minutes" mean time or angle, does "Mb" mean megabits or megabase pairs).

Write {n} different English sentences, split evenly over these surfaces: {surfaces}.
In every sentence a number is followed by the surface written EXACTLY as given (same characters, same case), and the surface must clearly mean: {meaning}.
Spacing: write the number and the surface the way real texts do, usually with a space ("38.6 C", "20 kt", "5 Mb"), sometimes without ("38.6C"); for ' and " (and ′ ″) no space is usual.
It must NOT mean any of the other candidates that share the surface: {others}.

Requirements:
- Natural and realistic, like text from news, encyclopedias, scientific papers, recipes, forums, sports reports, finance, engineering documents, product descriptions, historical texts. Vary topic, register, sentence length (5 to 40 words), number format (integers, decimals, thousands separators; for word surfaces sometimes spelled-out numbers like "two pounds") and where the quantity sits in the sentence.
- Let the context imply the meaning; do not name the meaning explicitly in most sentences.
- In about a quarter of the sentences, include a second, unrelated quantity with a different unit (e.g. "ran 5 km in 22 minutes"), so the sentence has more than one number.
- Some meanings are rare in practice; still write plausible sentences, as natural as possible. Use contexts where people genuinely use this unit with typical magnitudes; never convert a value into an absurd number (like "0.00000268 Mb") just to use the surface.

Return JSON per the schema, one object per sentence: "surface" = the surface used, "quantity" = the exact substring of the sentence that holds the target number and its surface (e.g. "22 minutes", "9'", "2,700 kg/m³"), "text" = the sentence."""


def run_job(i, job, workdir, schema_path):
    others = [c for c in job["candidates"] if c != job["gold"]]
    prompt = PROMPT.format(
        n=PER_LABEL,
        surfaces=", ".join('"{}"'.format(s) for s in job["surfaces"]),
        meaning=job["meaning"],
        others=", ".join(others),
    )
    out = OUT / "{:02d}_{}.json".format(i, job["gold"].replace(" ", "_").replace("/", "_"))
    if out.exists():
        return i, job["gold"], len(json.load(open(out))), 0.0, "cached"
    t0 = time.time()
    for attempt in range(2):
        tmp = Path(workdir) / "out_{}.json".format(i)
        proc = subprocess.run(
            [
                "codex", "exec", "-m", MODEL,
                "-c", 'model_reasoning_effort="medium"',
                "--sandbox", "read-only", "--ephemeral", "--skip-git-repo-check",
                "-C", workdir, "--output-schema", schema_path, "-o", str(tmp),
                "--color", "never", prompt,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and tmp.exists():
            data = json.loads(tmp.read_text())["sentences"]
            rows = [dict(s, gold=job["gold"]) for s in data]
            out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
            return i, job["gold"], len(rows), time.time() - t0, "ok"
        err = (proc.stderr or proc.stdout)[-500:]
    return i, job["gold"], 0, time.time() - t0, "FAILED: " + err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [j for f in sorted(glob.glob(str(JOBS / "jobs_*.json"))) for j in json.load(open(f))]
    print(
        "Generating {} sentences for each of {} labels with {} via codex exec ({} parallel) -> {}".format(
            PER_LABEL, len(jobs), MODEL, args.parallel, OUT
        )
    )
    workdir = tempfile.mkdtemp(prefix="codex_sol_")
    schema_path = str(Path(workdir) / "schema.json")
    Path(schema_path).write_text(json.dumps(SCHEMA))
    done, total, failed, t_start = 0, 0, [], time.time()
    with ThreadPoolExecutor(args.parallel) as pool:
        futures = [pool.submit(run_job, i, j, workdir, schema_path) for i, j in enumerate(jobs)]
        for fut in as_completed(futures):
            i, gold, n, dt, status = fut.result()
            done += 1
            total += n
            if status.startswith("FAILED"):
                failed.append((i, gold))
            print(
                "progress: {}/{} labels ({:.0f}%), job {} {!r}: {} sentences in {:.0f}s [{}], {} total, {:.0f}s elapsed".format(
                    done, len(jobs), 100 * done / len(jobs), i, gold, n, dt, status[:200], total, time.time() - t_start
                )
            )
    print("generation done: {} sentences, failed jobs: {}".format(total, failed))


if __name__ == "__main__":
    main()
