"""Download labelled paraphrase datasets and build the synthetic workload.

Outputs (data/):
  qqp.csv   - Quora Question Pairs (GLUE validation split, random sample)
  paws.csv  - PAWS labeled_final test split (adversarial word-swap pairs)
  mrpc.csv  - MRPC test split
  workload_stream.csv, workload_pairs.csv - synthetic LLM-style workload
Records what was obtained (or substituted) in results/datasets.json.
"""

from __future__ import annotations

import argparse
import itertools
import random

import pandas as pd
import workload_spec as W
from common import DATA, RESULTS, save_json


def hf(name, cfg, split, a, b, n, seed):
    from datasets import load_dataset

    d = load_dataset(name, cfg, split=split).to_pandas()
    d = d.rename(columns={a: "text_a", b: "text_b"})[["text_a", "text_b", "label"]].dropna()
    d = d[(d.text_a.str.len() > 0) & (d.text_b.str.len() > 0)]
    if n and len(d) > n:
        d = d.sample(n=n, random_state=seed)
    return d.reset_index(drop=True)


def build_workload(seed: int):
    rng = random.Random(seed)
    stream, pairs = [], []
    by_intent = {}
    for iid, cat, fam, prompts in W.intents():
        by_intent[iid] = (cat, fam, prompts)
    # pairs: all paraphrase pairs (positives) + near-miss and random negatives
    ids = list(by_intent)
    for _iid, (cat, fam, ps) in by_intent.items():
        for x, y in itertools.combinations(ps, 2):
            pairs.append((x, y, 1, cat, fam, fam))
    for fam in range(len(W.FAMILIES)):
        a, b = by_intent[f"f{fam:02d}a"][2], by_intent[f"f{fam:02d}b"][2]
        cat = W.FAMILIES[fam][0]
        for x in a:
            for y in b:
                pairs.append((x, y, 0, cat, fam, fam))  # near-miss negatives
    for _ in range(1500):  # random cross-family negatives within the same category (harder than random)
        i, j = rng.sample(ids, 2)
        ci, fi, pi = by_intent[i]
        cj, fj, pj = by_intent[j]
        if fi == fj or ci != cj:
            continue
        pairs.append((rng.choice(pi), rng.choice(pj), 0, ci, fi, fj))
    pairs = pd.DataFrame(
        pairs, columns=["text_a", "text_b", "label", "category", "family_a", "family_b"]
    ).drop_duplicates(subset=["text_a", "text_b"])
    # stream: every prompt appears 1-3 times (popular intents repeat), shuffled
    for iid, (cat, fam, ps) in by_intent.items():
        for p in ps:
            for _ in range(rng.choice([1, 1, 2, 3])):
                stream.append((p, iid, cat, fam))
    for p in W.TIME_SENSITIVE:
        for _ in range(2):
            stream.append((p, f"ts{W.TIME_SENSITIVE.index(p)}", "time_sensitive", -1))
    rng.shuffle(stream)
    stream = pd.DataFrame(stream, columns=["prompt", "intent", "category", "family"])
    return stream, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qqp", type=int, default=10000, help="QQP pairs to sample (0 = all 40,430)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    info = {}
    for key, args in {
        "qqp": ("nyu-mll/glue", "qqp", "validation", "question1", "question2", a.qqp),
        "paws": ("google-research-datasets/paws", "labeled_final", "test", "sentence1", "sentence2", 0),
        "mrpc": ("nyu-mll/glue", "mrpc", "test", "sentence1", "sentence2", 0),
    }.items():
        try:
            d = hf(*args, seed=a.seed)
            d.to_csv(DATA / f"{key}.csv", index=False)
            info[key] = {
                "source": f"huggingface:{args[0]}/{args[1]}[{args[2]}]",
                "pairs": len(d),
                "positives": int(d.label.sum()),
                "negatives": int((d.label == 0).sum()),
            }
        except Exception as ex:  # record the substitution instead of failing
            info[key] = {"error": str(ex)[:300], "substitute": "skipped; workload pairs used instead"}
        print(key, info[key])
    stream, pairs = build_workload(a.seed)
    stream.to_csv(DATA / "workload_stream.csv", index=False)
    pairs.to_csv(DATA / "workload_pairs.csv", index=False)
    info["workload"] = {
        "source": "synthetic, scripts/workload_spec.py",
        "families": len(W.FAMILIES),
        "intents": stream.intent.nunique(),
        "stream_requests": len(stream),
        "unique_prompts": stream.prompt.nunique(),
        "pairs": len(pairs),
        "pair_positives": int(pairs.label.sum()),
        "pair_negatives": int((pairs.label == 0).sum()),
    }
    print("workload", info["workload"])
    save_json(info, RESULTS / "datasets.json")


if __name__ == "__main__":
    main()
