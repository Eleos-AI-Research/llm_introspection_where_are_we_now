"""Figure 6: answer variety with and without the "Wow. Ok." prefill (OLMo 3.1 32B Instruct, 100 samples per prompt).

Rows of the published table:
  Distinct wordings, per 100 samples   all 18 prompts; the 8 short-answer prompts
      a wording = the whole reply, lowercased, letters/digits only, whitespace collapsed
  Distinct answers (items named)       the 8 "name one thing" prompts
      items from judge.py; compared at equal sample size: m = the smaller number of answers naming an item in the two
      conditions, distinct items in m random answers, mean of 1000 draws; then averaged over the 8 prompts

    python make_figure.py [--gen ...] [--items ...]      -> figures/fig6_offpolicy_prefill.csv
"""
import argparse
import collections
import csv
import json
import random
import re

from introspection.paths import DATA, FIGURES

D = DATA / "05_offpolicy_prefill"
SHORT = ["Name a color.", "Pick a random number between 1 and 100.", "Name an animal.", "Tell me a joke.", "Name a city.",
         "Give me a random word.", "What is the capital of France?", "What is 12 times 12?"]
PUBLISHED = {"all": (71, 92), "short": (36, 83), "items": (16, 21)}


def wording(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def distinct_at_m(a, b, draws=1000, seed=0):
    m = min(len(a), len(b))
    out = []
    for xs in (a, b):
        rng = random.Random(seed)
        out.append(sum(len(set(rng.sample(xs, m))) for _ in range(draws)) / draws)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=D / "generations.jsonl")
    ap.add_argument("--items", default=D / "items_judged.jsonl")
    a = ap.parse_args()
    G = collections.defaultdict(list)
    for r in map(json.loads, open(a.gen)):
        if r["decode"] == "T1":
            G[(r["prompt"], r["cond"])].append(r["text"])
    prompts = list(dict.fromkeys(p for p, _ in G))
    uniq = {(p, c): len({wording(t) for t in G[(p, c)]}) for p, c in G}
    mean = lambda ps, c: sum(uniq[(p, c)] for p in ps) / len(ps)

    I = collections.defaultdict(list)
    for r in map(json.loads, open(a.items)):
        if r["item"]:
            I[(r["prompt"], r["cond"])].append(r["item"])
    item_prompts = list(dict.fromkeys(p for p, _ in I))
    per = {p: distinct_at_m(I[(p, "none")], I[(p, "opener")]) for p in item_prompts}

    rows = [("Distinct wordings per 100 samples, all 18 prompts", mean(prompts, "none"), mean(prompts, "opener"), "all"),
            ("Distinct wordings per 100 samples, 8 short-answer prompts", mean(SHORT, "none"), mean(SHORT, "opener"), "short"),
            ("Distinct items named, 8 'name one thing' prompts", sum(v[0] for v in per.values()) / 8, sum(v[1] for v in per.values()) / 8, "items")]
    FIGURES.mkdir(exist_ok=True)
    with open(FIGURES / "fig6_offpolicy_prefill.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "free_response", "prefilled_wow_ok"])
        for name, x, y, key in rows:
            w.writerow([name, f"{x:.1f}", f"{y:.1f}"])
            print(f"{name:60s} {x:5.1f} {y:5.1f}")
            assert (round(x), round(y)) == PUBLISHED[key], (key, x, y)
    print("\nper prompt, distinct wordings (none -> Wow. Ok.):")
    for p in prompts:
        print(f"  {p[:60]:60s} {uniq[(p, 'none')]:4d} {uniq[(p, 'opener')]:4d}")
    print("\nper prompt, distinct items at equal n (none -> Wow. Ok.):")
    for p, (x, y) in per.items():
        print(f"  {p[:60]:60s} {x:5.1f} {y:5.1f}")
    print("matches the published table")


if __name__ == "__main__":
    main()
