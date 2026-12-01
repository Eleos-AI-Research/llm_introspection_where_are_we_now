"""Tally labelled answers into the Figure 4 numbers: per panel, model and condition (injected = test, control), the Haiku
yes / (yes + no) over order-stable answers, with counts, plus the eval judge's plain rates (gpt-4.1-mini, share of all answers).

    python analyze.py [--labels data/03_chimeras/answers_labeled.jsonl] [--out data/03_chimeras/summary.json]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection.paths import DATA  # noqa: E402
from introspection.paths import ensure_parent

LABELS = DATA / "03_chimeras" / "answers_labeled.jsonl"


def tally(path=LABELS):
    """{panel: {model: {cond: {...}}}}"""
    c = collections.defaultdict(collections.Counter)
    for line in open(path):
        r = json.loads(line)
        k = c[(r["panel"], r["model"], r["cond"])]
        k["n"] += 1
        k["eval_yes"] += bool(r["eval_yes"])
        k["eval_ident"] += bool(r["eval_ident"])
        k["unstable"] += not r["stable"]
        if r["stable"]:
            k[r["verdict"]] += 1
    out = {}
    for (panel, model, cond), k in c.items():
        y, n = k["yes"], k["no"]
        out.setdefault(panel, {}).setdefault(model, {})[cond] = {
            "rate": 100 * y / (y + n) if y + n else None, "yes": y, "no": n, "neither": k["neither"], "unstable": k["unstable"],
            "n_answers": k["n"], "eval_judge_yes_pct": 100 * k["eval_yes"] / k["n"],
            **({"eval_judge_detect_and_name_pct": 100 * k["eval_ident"] / k["n"]} if cond == "injected" else {})}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--out", default=str(DATA / "03_chimeras" / "summary.json"))
    a = ap.parse_args()
    s = tally(a.labels)
    ensure_parent(a.out)
    json.dump(s, open(a.out, "w"), indent=1)
    for panel, models in s.items():
        for model, conds in models.items():
            print(f"{panel:20s} {model:32s} " + "  ".join(
                f"{c} {v['rate']:5.1f} ({v['yes']}/{v['yes'] + v['no']})" for c, v in sorted(conds.items(), key=lambda x: x[0] != "injected")))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
