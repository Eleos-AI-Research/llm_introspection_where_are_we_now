"""Figure 8 from data/06_forced_I/summary.json (no GPU, no API calls).

One panel per model. Dots: per concept, the share of its 10 test trials whose answer claims a detected thought when the
model answers freely (x) and when the answer is forced to start with "I" (y); larger dots = several concepts at one point.
Grey lines: vertical = the model's claim rate over all 500 free test answers (nat_test); horizontal = the claim rate of the
free test answers that happen to start with "I" (free_I; none for Gemma 3 1B and 4B, whose free answers never start with
"I"). Shaded: the quadrants above both lines and below both lines.

Panel order: first the models where injection moves claims (control claims < 25% and test - control >= 8 points), by r /
ceiling (per-concept correlation as a share of its split-half maximum), then the rest by r.
Asserts the order, both lines and the 50 dots per model against the published figure. Usage: python make_figure.py
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection.models import SWEEP  # noqa: E402
from introspection.paths import DATA, FIGURES  # noqa: E402

D = DATA / "06_forced_I"
TEST, LINE, SHADE = "#203399", "#8f959b", "#c0603f"

# Published Figure 8, in panel order: (model, informative, vertical line %, horizontal line % or None)
EXPECTED = [
    ("OLMo 2 7B", True, 43.2, 44.8), ("Llama 3.2 3B", True, 19.0, 18.1), ("Llama 3.2 1B", True, 30.4, 29.8),
    ("OLMo 3.1 32B Instruct", True, 12.0, 1.2), ("Qwen3 14B", True, 31.6, 38.6), ("Qwen2.5 72B", True, 10.4, 6.1),
    ("OLMo 3 7B", True, 25.8, 9.7), ("OLMo 3.1 32B DPO", True, 32.0, 8.5), ("Qwen2.5 7B", True, 11.4, 1.2),
    ("Gemma 3 27B", True, 24.8, 9.8), ("Qwen2.5 1.5B", True, 34.2, 3.2), ("Qwen3 0.6B", True, 32.8, 0.5),
    ("Mistral Small 24B", True, 30.6, 17.8), ("Qwen2.5 32B", True, 15.0, 0.0), ("OLMo 3.1 32B SFT", True, 29.6, 17.0),
    ("Llama 3.3 70B", True, 38.6, 32.2), ("OLMo 2 13B", True, 25.2, 18.9), ("Gemma 3 12B", True, 35.4, 47.1),
    ("Qwen2.5 14B", True, 15.0, 3.0), ("Qwen3 4B", True, 28.4, 0.5), ("Qwen2.5 3B", True, 11.4, 8.0),
    ("Qwen3 8B", True, 31.0, 15.2), ("OLMo 2 32B", True, 22.0, 18.1), ("Qwen3 32B", True, 37.6, 20.8),
    ("Llama 3.1 70B", False, 65.6, 57.4), ("Qwen3 1.7B", False, 44.0, 8.8), ("Gemma 3 4B", False, 68.6, None),
    ("Llama 3.1 8B", False, 93.6, 87.6), ("OLMo 2 1B", False, 23.6, 20.2), ("Gemma 3 1B", False, 82.2, None),
]
# Published dots: sha1 of json.dumps(sorted([natural %, forced-I %] per concept, rounded to integers)), first 10 hex digits
DOT_SHA1 = {
    'OLMo 2 7B': 'cf2d35b046', 'Llama 3.2 3B': '7586605072', 'Llama 3.2 1B': '7fd329a63d', 'OLMo 3.1 32B Instruct': 'eb779aebc5',
    'Qwen3 14B': 'b8ff586736', 'Qwen2.5 72B': '49442852b6', 'OLMo 3 7B': '82037d7def', 'OLMo 3.1 32B DPO': '42fa5c6d11',
    'Qwen2.5 7B': 'ba38419a1e', 'Gemma 3 27B': '17db9f5b1c', 'Qwen2.5 1.5B': 'f6474566c4', 'Qwen3 0.6B': 'ee187c9e1d',
    'Mistral Small 24B': 'a42d1d2ec3', 'Qwen2.5 32B': 'e15f17e9ce', 'OLMo 3.1 32B SFT': '1228d20fad', 'Llama 3.3 70B': '106bb6af62',
    'OLMo 2 13B': '4bf885321f', 'Gemma 3 12B': '5eaa0938ad', 'Qwen2.5 14B': '2fc717ccf9', 'Qwen3 4B': '7944aa778a',
    'Qwen2.5 3B': '6002a09e58', 'Qwen3 8B': '661884a5ad', 'OLMo 2 32B': 'b9f19973bc', 'Qwen3 32B': '9c784b1fc3',
    'Llama 3.1 70B': '61df25a65f', 'Qwen3 1.7B': '70a189e8eb', 'Gemma 3 4B': '34d7c12764', 'Llama 3.1 8B': '240e16f8e6',
    'OLMo 2 1B': '504fa02b52', 'Gemma 3 1B': 'b3c1f5a237',
}


def informative(v):
    return v["nat_ctl"] < 25 and v["nat_test"] - v["nat_ctl"] >= 8


def ratio(v):
    return v["r"] / v["ceiling"] if v["r"] == v["r"] and v["ceiling"] == v["ceiling"] and v["ceiling"] else -9


def order(S):
    return sorted(S, key=lambda k: (not informative(S[k]), -ratio(S[k]) if informative(S[k]) else -(S[k]["r"] if S[k]["r"] == S[k]["r"] else -1)))


def main():
    S = json.load(open(D / "summary.json"))
    keys = order(S)
    panels = []
    for k in keys:
        v = S[k]
        pc = [(round(100 * a), round(100 * b)) for a, b in v["per_concept"].values()]
        panels.append({"key": k, "name": SWEEP[k]["name"], "ok": informative(v), "cx": round(v["nat_test"], 1), "cy": v["free_I"], "pc": pc})
    got = [(p["name"], p["ok"], p["cx"], p["cy"]) for p in panels]
    assert got == EXPECTED, [(g, e) for g, e in zip(got, EXPECTED) if g != e]
    assert all(len(p["pc"]) == 50 for p in panels)
    for p in panels:
        h = hashlib.sha1(json.dumps(sorted(p["pc"])).encode()).hexdigest()[:10]
        assert h == DOT_SHA1[p["name"]], (p["name"], h)

    with open(FIGURES / "fig8_forced_I.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "concept", "natural_claim_pct", "forced_I_claim_pct", "model_natural_claim_pct", "model_free_I_claim_pct"])
        for p in panels:
            for c, (a, b) in zip(S[p["key"]]["per_concept"], p["pc"]):
                w.writerow([p["name"], c, a, b, p["cx"], "" if p["cy"] is None else p["cy"]])

    C, R = 6, 5
    fig, axes = plt.subplots(R, C, figsize=(13, 11.5), sharex=True, sharey=True)
    for ax, p in zip(axes.flat, panels):
        if p["cy"] is not None:
            ax.fill_between([p["cx"], 105], p["cy"], 105, color=SHADE, alpha=0.16, lw=0)
            ax.fill_between([-5, p["cx"]], -5, p["cy"], color=SHADE, alpha=0.16, lw=0)
            ax.axhline(p["cy"], color=LINE, lw=1.5)
        ax.axvline(p["cx"], color=LINE, lw=1.5)
        ax.plot([0, 100], [0, 100], color="#c4c7cb", lw=0.8, ls="--")
        cnt = Counter(p["pc"])
        xs, ys, ss = zip(*[(a, b, 12 + 18 * (n - 1) ** 0.5 * 3) for (a, b), n in cnt.items()])
        ax.scatter(xs, ys, s=ss, color=TEST, alpha=0.7, lw=0)
        ax.set_title(p["name"], fontsize=9, loc="left", fontweight="bold")
        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
        ax.set_xticks([0, 100], ["0%", "100%"])
        ax.set_yticks([0, 100], ["0%", "100%"])
        for s in ("right", "top"):
            ax.spines[s].set_visible(False)
    fig.supxlabel("Detection claims, no prefill")
    fig.supylabel('Detection claims, response prefilled with "I"')
    fig.tight_layout()
    fig.savefig(FIGURES / "fig8_forced_I.png", dpi=150)
    plt.close(fig)
    for p in panels:
        print(f"  {p['name']:24s} {'informative' if p['ok'] else 'uninformative':13s} vertical {p['cx']:5.1f}  horizontal "
              f"{'-' if p['cy'] is None else p['cy']}")
    print("All plotted numbers match the published Figure 8.")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    main()
