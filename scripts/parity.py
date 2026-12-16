#!/usr/bin/env python3
"""Greedy-decoding parity between two llama-server setups (one GPU vs a split, fusions on vs off).

    python3 scripts/parity.py record  --url http://127.0.0.1:8080 --out base.json
    # restart the server with the setup under test, then:
    python3 scripts/parity.py compare --url http://127.0.0.1:8080 --base base.json

Each prompt is decoded at temperature 0 with the prompt cache off. compare reports, per prompt, the first
token where the two runs part ways and the top-1 logprob drift before that point. A split that only
reorders floating-point sums may diverge late on a near-tie; a broken fusion diverges early or drifts
widely. Exit status 1 when any prompt fails the thresholds.
"""
import argparse
import json
import math
import sys
import time
import urllib.request

PROMPTS = [
    "Write a Python function that returns the longest increasing subsequence of a list, with a short docstring.",
    "Explain in three sentences why decode speed on a GPU is usually limited by memory bandwidth.",
    "Translate to French: The cards are capped at 150 watts and share a PCIe switch.",
    "List the first twelve prime numbers, separated by commas.",
    "def lru_cache(capacity):\n    \"\"\"A small LRU cache built on OrderedDict.\"\"\"\n",
    "Summarize the plot of a heist story set on a train in one paragraph.",
]
FILLER = ("Tensor parallelism splits every matrix across the cards and adds an all-reduce per layer; a layer split "
          "hands the activations from one card to the next once per step. ")


def complete(url, prompt, n, key=""):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False,
                       "n_probs": 1, "samplers": ["top_k"]}).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url.rstrip("/") + "/completion", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=1800) as r:
        res = json.loads(r.read())
    steps = []
    for p in res.get("completion_probabilities", []):
        if "top_logprobs" in p:   # current llama-server
            steps.append({"id": p.get("id"), "tok": p.get("token"), "lp": p.get("logprob")})
        else:                      # older servers: probs list with "prob"
            top = (p.get("probs") or [{}])[0]
            pr = top.get("prob")
            steps.append({"id": top.get("id"), "tok": top.get("tok_str", p.get("content")),
                          "lp": math.log(pr) if pr else None})
    return {"text": res.get("content", ""), "steps": steps, "timings": res.get("timings", {})}


def prompts(long_ctx):
    out = list(PROMPTS)
    if long_ctx:
        words = FILLER.split()
        body = " ".join(words[i % len(words)] for i in range(int(long_ctx / 1.3)))
        out.append(f"Notes:\n{body}\n\nIn one sentence, what do the notes compare?")
    return out


def record(a):
    runs = []
    for i, p in enumerate(prompts(a.long)):
        t0 = time.time()
        r = complete(a.url, p, a.tokens, a.key)
        print(f"[{i}] {len(r['steps'])} tokens in {time.time() - t0:.1f}s")
        runs.append({"prompt": p, **r})
    with open(a.out, "w") as f:
        json.dump({"url": a.url, "tokens": a.tokens, "runs": runs}, f)
    print(f"saved {a.out}")


def compare(a):
    base = json.load(open(a.base))
    failed = 0
    for i, b in enumerate(base["runs"]):
        r = complete(a.url, b["prompt"], base["tokens"], a.key)
        n = min(len(b["steps"]), len(r["steps"]))
        first = next((k for k in range(n) if b["steps"][k]["id"] != r["steps"][k]["id"]), None)
        upto = first if first is not None else n
        drift = [abs(b["steps"][k]["lp"] - r["steps"][k]["lp"]) for k in range(upto)
                 if b["steps"][k]["lp"] is not None and r["steps"][k]["lp"] is not None]
        mx = max(drift) if drift else 0.0
        mean = sum(drift) / len(drift) if drift else 0.0
        early = first is not None and first < a.min_match
        bad = early or mx > a.max_drift
        failed += bad
        where = "identical" if first is None else f"diverges at token {first}"
        print(f"[{i}] {'FAIL' if bad else 'ok  '} {where:<22} max |Δlogprob| {mx:.4f}  mean {mean:.4f}  ({n} tokens)")
        if first is not None and a.verbose:
            print(f"      base: {b['steps'][first]['tok']!r}  this: {r['steps'][first]['tok']!r}")
    print(f"{len(base['runs']) - failed}/{len(base['runs'])} prompts within thresholds "
          f"(diverge no earlier than token {a.min_match}, drift <= {a.max_drift})")
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("record", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--url", default="http://127.0.0.1:8080")
        s.add_argument("--key", default="", help="API key, if the server uses one")
        if name == "record":
            s.add_argument("--out", required=True)
            s.add_argument("--tokens", type=int, default=96)
            s.add_argument("--long", type=int, default=0, help="also add one prompt of about this many tokens")
        else:
            s.add_argument("--base", required=True)
            s.add_argument("--min-match", type=int, default=24, help="fail if the runs part before this token")
            s.add_argument("--max-drift", type=float, default=0.05, help="fail above this top-1 |Δlogprob| before divergence")
            s.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    record(a) if a.cmd == "record" else compare(a)


if __name__ == "__main__":
    main()
