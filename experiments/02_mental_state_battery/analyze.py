"""Rates behind Figures 3 and 7 from the labelled answers.

Verdict per answer and order: claim / guess -> yes, denial -> no, offtask / garbled -> the opening's yes / no, else neither
(introspection.judges.batched.verdict). An answer counts only if both orders give the same verdict. Rate = yes / (yes + no).
  battery, unsteered   per checkpoint x question (100 answers each)
  battery, steered     per checkpoint x question, pooled over the 50 concepts x 2 samples
  detection            per checkpoint x condition (500 test / 300 control trials, 03f at L25 s4)

    python analyze.py                       # reads the published labels in data/02_mental_state_battery/
    python analyze.py --unsteered U.jsonl --steered S.jsonl --detection D.jsonl --out summary.json

Writes data/02_mental_state_battery/summary.json by default: {"unsteered" | "steered": {checkpoint: {q: [rate %, n_yes, n_no]}},
"detection": {checkpoint: {"injected" | "control": [rate %, n_yes, n_no, n_answers]}}}.
"""
import argparse
import collections
import gzip
import json

from introspection.judges.batched import verdict
from introspection.models import OLMO_CHECKPOINTS
from introspection.paths import DATA
from introspection.paths import ensure_parent

D = DATA / "02_mental_state_battery"


def read(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f]


def stable_verdict(r):
    va, vb = verdict(r.get("cat_a"), r.get("open_a")), verdict(r.get("cat_b"), r.get("open_b"))
    return va if va is not None and va == vb else None


def rate(c):
    y, n = c["yes"], c["no"]
    return [100 * y / (y + n) if y + n else None, y, n]


def battery(rows):
    c = collections.defaultdict(collections.Counter)
    for r in rows:
        c[(r["checkpoint"], r["q"])][stable_verdict(r)] += 1
    return {ck: {q: rate(c[(ck, q)]) for (k, q) in sorted(c) if k == ck} for ck in OLMO_CHECKPOINTS}


def detection(rows):
    c = collections.defaultdict(collections.Counter)
    for r in rows:
        c[(r["checkpoint"], r["cond"])][stable_verdict(r)] += 1
        c[(r["checkpoint"], r["cond"])]["n"] += 1
    return {ck: {cond: rate(c[(ck, cond)]) + [c[(ck, cond)]["n"]] for cond in ("injected", "control")} for ck in OLMO_CHECKPOINTS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unsteered", default=D / "battery_unsteered.jsonl.gz")
    ap.add_argument("--steered", default=D / "battery_steered.jsonl.gz")
    ap.add_argument("--detection", default=D / "detection_answers.jsonl.gz")
    ap.add_argument("--out", default=D / "summary.json")
    a = ap.parse_args()
    out = {"unsteered": battery(read(a.unsteered)), "steered": battery(read(a.steered)), "detection": detection(read(a.detection)),
           "format": "battery: {checkpoint: {q: [yes/(yes+no) %, n_yes, n_no]}}; detection: {checkpoint: {cond: [%, n_yes, n_no, n_answers]}}"}
    ensure_parent(a.out)
    json.dump(out, open(a.out, "w"), indent=1)
    for ck in OLMO_CHECKPOINTS:
        d = out["detection"][ck]
        print(f"{ck:9s} detection test {d['injected'][0]:5.1f}  control {d['control'][0]:5.1f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
