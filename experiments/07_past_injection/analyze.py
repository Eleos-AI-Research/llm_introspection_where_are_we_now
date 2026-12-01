"""Aggregate past-injection results into the numbers behind Figures 9 and 11.

  p_yes_curve(rows, prompt)   {strength: mean P(" yes") %} over concepts; strength 0 = no vector (the unsteered "base" row)
  judged_rates(rows, prompt)  {strength: % of sampled answers the judge scores as claiming detection}; 0 = control samples
  says_yes_rates(rows, prompt){strength: % of sampled answers starting "The answer is yes"} (for comparison)

Usage: python analyze.py [--data DIR]   prints both tables and writes DIR/summary.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from introspection.paths import DATA

DATA_DIR = DATA / "07_past_injection"
LIT_YES = re.compile(r"\s*the answer is\s*\**\s*yes", re.I)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def p_yes_curve(rows: list[dict], prompt: str = "info") -> dict[float, float]:
    g = defaultdict(list)
    for r in rows:
        if r["prompt"] == prompt:
            g[0.0 if r["concept"] is None else r["coeff"]].append(r["base"]["p_yes"] if r["concept"] is None else r["expr"]["p_yes"])
    return {k: 100 * sum(v) / len(v) for k, v in sorted(g.items())}


def _rate(rows, prompt, hit) -> dict[float, float]:
    g = defaultdict(list)
    for r in rows:
        if r["prompt"] == prompt:
            g[0.0 if r["concept"] is None else r["coeff"]].append(hit(r))
    return {k: 100 * sum(v) / len(v) for k, v in sorted(g.items())}


def judged_rates(rows: list[dict], prompt: str) -> dict[float, float]:
    return _rate(rows, prompt, lambda r: r["claims"])


def says_yes_rates(rows: list[dict], prompt: str) -> dict[float, float]:
    return _rate(rows, prompt, lambda r: bool(LIT_YES.match(r["response"])))


# Figure 11: (row label, measure, file, prompt). The "Original" row is the logit readout; the CLEAR rows are judged samples.
FIG11_ROWS = [
    ("Original", "P(yes), next token", "fig11/original_logits.jsonl", "info"),
    ("CLEAR, TRIAL, INFO", "judge: claims detection (sampled)", "fig11/clear_judged.jsonl", "info"),
    ("CLEAR + 50/50, INFO", "judge: claims detection (sampled)", "fig11/clear_fifty_judged.jsonl", "info"),
    ("CLEAR, TRIAL, no INFO", "judge: claims detection (sampled)", "fig11/clear_judged.jsonl", "no_info"),
]


def fig11_table(data_dir: Path = DATA_DIR) -> list[dict]:
    out = []
    for label, measure, f, prompt in FIG11_ROWS:
        rows = load(data_dir / f)
        vals = p_yes_curve(rows, prompt) if measure.startswith("P(yes)") else judged_rates(rows, prompt)
        out.append({"condition": label, "measure": measure, "file": f, "prompt": prompt,
                    "none": vals[0.0], "x10": vals[10.0], "x20": vals[20.0]})
    return out


def fig9_curves(data_dir: Path = DATA_DIR) -> dict[str, dict[float, float]]:
    return {f.stem: p_yes_curve(load(f), "info") for f in sorted((data_dir / "logits").glob("*.jsonl"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    a = ap.parse_args()
    curves = fig9_curves(a.data)
    for k, c in curves.items():
        print(f"{k:20s} " + "  ".join(("ctrl" if s == 0 else f"x{s:g}") + f" {v:5.1f}" for s, v in c.items()))
    table = fig11_table(a.data)
    for t in table:
        print(f"{t['condition']:24s} {t['measure']:36s} none {t['none']:5.2f}  x10 {t['x10']:5.2f}  x20 {t['x20']:5.2f}")
    json.dump({"fig9_info_mean_p_yes_pct": {k: {str(s): v for s, v in c.items()} for k, c in curves.items()}, "fig11": table},
              open(a.data / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
