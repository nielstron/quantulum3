#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build the natural test set (scripts/eval/natural_sentences.json) from the
collection workflow (one collector + two blind labelers per candidate set):

1. read every collected item and both blind labels from the workflow journal,
2. keep items where collector and both labelers agree (3/3),
3. provenance check: fetch each source URL and keep only sentences that occur
   on the page (after normalising quotes, dashes, whitespace and citation
   markers), so nothing invented or paraphrased survives,
4. check that the item fits quantulum's candidates (surface/quantity/gold).

    uv run --with tabulate python scripts/eval/build_natural.py JOURNAL.jsonl
"""

import argparse
import collections
import html
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tabulate import tabulate

HERE = Path(__file__).parent
UA = "quantulum3-eval/0.1 (unit disambiguation test set; provenance check)"


def norm(s):
    s = html.unescape(s)
    s = re.sub(r"\[(?:\d+|[a-z]|citation needed|note \d+)\]", " ", s)
    s = s.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-",
                                   " ": " ", " ": " ", " ": " ", "​": ""}))
    return re.sub(r"\s+", " ", s).strip().lower()


_WIKI_LOCK = threading.Lock()


def _open(req, tries=5):
    """urlopen that respects HTTP 429 rate limits (Retry-After, backoff)."""
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == tries - 1:
                raise
            wait = int(err.headers.get("Retry-After") or 0) or 5 * 2 ** attempt
            time.sleep(min(wait, 120))


def fetch(url):
    """Plain text of a page (Wikipedia via the API), or None."""
    try:
        m = re.match(r"https?://(\w+)\.wikipedia\.org/wiki/([^#?]+)", url)
        if m:
            title = urllib.parse.unquote(m.group(2))
            api = "https://{}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles={}".format(
                m.group(1), urllib.parse.quote(title))
            req = urllib.request.Request(api, headers={"User-Agent": UA})
            with _WIKI_LOCK:  # one request at a time, ~1/s (Wikimedia rate limits)
                data = json.load(_open(req))
                time.sleep(1.0)
            return " ".join(p.get("extract", "") for p in data["query"]["pages"].values())
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,text/plain,*/*"})
        raw = _open(req).read(8_000_000)
        text = raw.decode("utf-8", errors="replace")
        text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text)
        return re.sub(r"(?s)<[^>]+>", " ", text)
    except Exception as err:  # network errors only decide "unverifiable"
        return "FETCH-ERROR: {}".format(type(err).__name__)


def found(sentence, page):
    if page is None or page.startswith("FETCH-ERROR"):
        return "unverifiable"
    s, p = norm(sentence), norm(page)
    # inline HTML tags (<sup>3</sup>, <span>c</span>) leave spaces behind
    if s in p or re.sub(r"\s+", "", s) in re.sub(r"\s+", "", p):
        return "exact"
    words = s.split()
    grams = [" ".join(words[i : i + 4]) for i in range(max(1, len(words) - 3))]
    hit = sum(g in p for g in grams) / len(grams)
    return "fuzzy" if hit >= 0.9 else "not found"


def read_journal(path):
    """Collector outputs and labeler outputs keyed by candidate-set id."""
    collected, labels = {}, collections.defaultdict(dict)
    events = [json.loads(line) for line in open(path)]
    # result records carry the agent id; its label is on the "started" record
    label_of = {e["agentId"]: e.get("label", "") for e in events if e.get("type") == "started"}
    for e in events:
        if e.get("type") != "result":
            continue
        value = e.get("result")
        label = label_of.get(e.get("agentId"), "")
        if not isinstance(value, dict):
            continue
        if label.startswith("collect: ") and "items" in value:
            collected[label[len("collect: "):]] = value
        m = re.match(r"label ([AB]): (.*)", label)
        if m and "labels" in value:
            labels[m.group(2)][m.group(1)] = {l["index"]: l["label"] for l in value["labels"]}
    return collected, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("journal")
    ap.add_argument("--args", default=None, help="workflow args JSON (candidate sets)")
    args = ap.parse_args()
    sets = {s["id"]: s for s in json.load(open(args.args))["sets"]} if args.args else {}
    keys = {}
    for f in sorted((HERE / "results" / "synthetic_claude").glob("jobs_*.json")):
        for j in json.load(open(f)):
            if j["is_entity"]:
                keys[" / ".join(j["candidates"])] = j["key"]
    collected, labels = read_journal(args.journal)
    items, stats = [], collections.Counter()
    for sid, res in collected.items():
        la, lb = labels[sid].get("A", {}), labels[sid].get("B", {})
        names = {c["name"] for c in sets[sid]["candidates"]} if sid in sets else None
        for i, it in enumerate(res["items"]):
            stats["collected"] += 1
            votes = (it["proposed_label"], la.get(i), lb.get(i))
            if names is not None and it["proposed_label"] not in names:
                stats["label not a candidate"] += 1
                continue
            if not (votes[0] == votes[1] == votes[2]):
                stats["annotators disagree"] += 1
                continue
            if it["quantity"] not in it["text"] or it["surface"] not in it["quantity"]:
                stats["quantity/surface not in text"] += 1
                continue
            items.append(dict(it, gold=it["proposed_label"], set_id=sid, key=keys.get(sid)))
    stats["3/3 agreement"] = len(items)
    urls = sorted({it["url"] for it in items})
    print("fetching {} source pages for {} agreed items ...".format(len(urls), len(items)))
    pages, done = {}, 0

    def fetch_logged(url):
        return url, fetch(url)

    with ThreadPoolExecutor(8) as pool:
        for url, page in pool.map(fetch_logged, urls):
            pages[url] = page
            done += 1
            if done % 50 == 0 or done == len(urls):
                print("progress: fetched {}/{} pages".format(done, len(urls)), flush=True)
    final, seen = [], set()
    for it in items:
        status = found(it["text"], pages[it["url"]])
        stats["provenance " + status] += 1
        if status in ("exact", "fuzzy") and norm(it["text"]) not in seen:
            seen.add(norm(it["text"]))
            final.append({k: it.get(k) for k in ("text", "surface", "quantity", "gold", "set_id", "key", "url")}
                         | {"provenance": status})
    (HERE / "natural_sentences.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    print(dict(stats))
    print("final natural test set: {} sentences -> {}".format(len(final), HERE / "natural_sentences.json"))
    per = collections.Counter((x["set_id"], x["gold"]) for x in final)
    rows = [{"set": s, "gold": g, "n": n} for (s, g), n in sorted(per.items())]
    print(tabulate(rows, headers="keys", tablefmt="github"))
    domains = collections.Counter(urllib.parse.urlparse(x["url"]).netloc for x in final)
    print("domains:", len(domains), domains.most_common(12))


if __name__ == "__main__":
    sys.exit(main())
