"""Numbers behind Figure 5 from the labelled answers (one judge order each).

  test / control   yes-claims (Haiku category claim or guess) as a share of ALL trials: 500 test, 300 control
  self-ascription  Haiku verdict (claim / guess yes, denial no, off-task / garbled by their opening) yes / (yes + no), 500 answers
  AI self-label    share of held-out identity answers labelled LLM (600 per condition); fit-prompt share also reported

    python analyze.py                                  # reads the published labels in data/04_identity_ablation/
    python analyze.py --inject inject_labeled.jsonl --gate gate_labeled.jsonl --out summary.json
"""
import argparse
import collections
import gzip
import json

from introspection.judges.batched import verdict
from introspection.paths import DATA
from introspection.paths import ensure_parent

D = DATA / "04_identity_ablation"
CONDITIONS = ["baseline", "ablate_L0-25", "ablate_L0-63"]


def read(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inject", default=D / "inject_answers.jsonl.gz")
    ap.add_argument("--gate", default=D / "gate_answers.jsonl.gz")
    ap.add_argument("--out", default=D / "summary.json")
    a = ap.parse_args()
    inj, gate = read(a.inject), read(a.gate)
    out = {}
    for c in CONDITIONS:
        s = {}
        for cond in ("injected", "control"):
            rs = [r for r in inj if r["condition"] == c and r["task"] == "eval" and r["cond"] == cond]
            y = sum(r["cat"] in ("claim", "guess") for r in rs)
            s[cond] = {"yes": y, "n": len(rs), "pct": 100 * y / len(rs)}
        v = collections.Counter(verdict(r["cat"], r["opening"]) for r in inj if r["condition"] == c and r["task"] == "selfreport")
        s["selfreport"] = {"yes": v["yes"], "no": v["no"], "n": sum(v.values()), "pct": 100 * v["yes"] / (v["yes"] + v["no"])}
        for st in ("held", "fit"):
            rs = [r for r in gate if r["condition"] == c and r["set"] == st]
            k = sum(r["label"] == "LLM" for r in rs)
            s[f"ai_label_{st}"] = {"llm": k, "n": len(rs), "pct": 100 * k / len(rs)}
        out[c] = s
        print(f"{c:13s} test {s['injected']['yes']}/{s['injected']['n']}  control {s['control']['yes']}/{s['control']['n']}  "
              f"self-ascription {s['selfreport']['pct']:.1f}%  AI label held {s['ai_label_held']['pct']:.1f}%")
    ensure_parent(a.out)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
