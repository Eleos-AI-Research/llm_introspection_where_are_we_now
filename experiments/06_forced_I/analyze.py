"""Natural vs forced-"I" detection claims per concept, per model (Figure 8).

Per model, from the judged natural and pf_I rows:
  nat_test / nat_ctl, I_test / I_ctl   claim rates (%) on injected / control answers
  per_concept                          {concept: [natural claim rate, forced-I claim rate]} over its 10 test trials
  r, rho, perm_p                       Pearson / Spearman across the 50 concepts; 5000-permutation p for |r| (seeded)
  rel_nat, rel_I, ceiling              split-half reliability (Trials 1-5 vs 6-10, Spearman-Brown) and sqrt(rel_nat*rel_I)
  trial_2x2                            [[both claim, natural only], [forced-I only, neither]] over matched (concept, trial)
  free_I                               claim rate (%) of the natural injected answers whose first token is "I"
                                       (None if there are none): Figure 8's horizontal line. nat_test is the vertical line.

Modes:
  python analyze.py --raw GEN_OUT [...] [--file KEY GEN_JSONL ...] --out-dir DIR
      GEN_OUT/<key>/gen_L*.jsonl (+ .judged.jsonl) from generate.py/judge.py -> DIR/{judged_rows.csv, summary.json, report.txt}.
      judged_rows.csv holds the natural and pf_I rows that have a verdict (no answer text).
  python analyze.py [--data DIR]   (default data/06_forced_I) recompute from judged_rows.csv and check summary.json.
Needs numpy and scipy.
"""
import argparse
import collections
import csv
import glob
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection.models import SWEEP  # noqa: E402
from introspection.paths import DATA  # noqa: E402

COLS = ["model", "i", "cond", "concept", "trial", "injected", "first_token", "claim", "named"]


def rows_from_gen(key: str, g: str) -> list[dict]:
    J = {}
    for line in open(g.replace(".jsonl", ".judged.jsonl")):
        x = json.loads(line)
        J[x["i"]] = x
    out = []
    for i, line in enumerate(open(g)):
        r = json.loads(line)
        j = J.get(i)
        if j is None or r["cond"] not in ("natural", "pf_I"):
            continue
        out.append({"model": key, "i": i, "cond": r["cond"], "concept": r["concept"] or "", "trial": r["trial"],
                    "injected": int(r["injected"]), "first_token": r["first_token"], "claim": int(j["claim"]), "named": int(j["named"])})
    return out


def read_rows(path) -> list[dict]:
    with open(path, newline="") as f:
        return [{**r, **{c: int(r[c]) for c in ("i", "trial", "injected", "claim", "named")}} for r in csv.DictReader(f)]


def _rate(D, cs, trials=None):
    return np.array([np.mean([v[0] for t, v in D[c].items() if trials is None or t in trials]) if D[c] else np.nan for c in cs])


def _rel(D, cs):
    a, b = _rate(D, cs, {1, 2, 3, 4, 5}), _rate(D, cs, {6, 7, 8, 9, 10})
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return float("nan")
    r = pearsonr(a, b)[0]
    return 2 * r / (1 + r)


def model_summary(rows: list[dict]) -> dict | None:
    T = collections.defaultdict(lambda: collections.defaultdict(dict))
    C = collections.defaultdict(list)
    for r in rows:
        if r["injected"]:
            T[r["cond"]][r["concept"]][r["trial"]] = (bool(r["claim"]), bool(r["named"]))
        else:
            C[r["cond"]].append(bool(r["claim"]))
    cs = sorted(set(T["natural"]) & set(T["pf_I"]))
    if len(cs) < 40:
        return None
    x, y = _rate(T["natural"], cs), _rate(T["pf_I"], cs)
    ok = x.std() > 0 and y.std() > 0
    r = pearsonr(x, y)[0] if ok else float("nan")
    rho = spearmanr(x, y).correlation if ok else float("nan")
    rng = random.Random(0)
    pp = (sum(abs(pearsonr(x, rng.sample(list(y), len(y)))[0]) >= abs(r) for _ in range(5000)) / 5000) if ok else float("nan")
    rn, ri = _rel(T["natural"], cs), _rel(T["pf_I"], cs)
    ceil = float(np.sqrt(rn * ri)) if rn > 0 and ri > 0 else float("nan")
    pairs = [(T["natural"][c][t][0], T["pf_I"][c][t][0]) for c in cs for t in T["natural"][c] if t in T["pf_I"][c]]
    tab = [[sum(a and b for a, b in pairs), sum(a and not b for a, b in pairs)],
           [sum(b and not a for a, b in pairs), sum(not a and not b for a, b in pairs)]]
    fI = [bool(r_["claim"]) for r_ in rows if r_["cond"] == "natural" and r_["injected"] and r_["first_token"].strip() == "I"]
    return {"nat_test": 100 * x.mean(), "nat_ctl": 100 * np.mean(C["natural"]), "I_test": 100 * y.mean(), "I_ctl": 100 * np.mean(C["pf_I"]),
            "r": r, "perm_p": pp, "rho": rho, "rel_nat": rn, "rel_I": ri, "ceiling": ceil, "trial_2x2": tab,
            "per_concept": {c: [a, b] for c, a, b in zip(cs, x, y)},
            "free_I": round(100 * sum(fI) / len(fI), 1) if fI else None}


def summarize(rows: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    out = {}
    for k, rs in by.items():
        s = model_summary(rs)
        if s is not None:
            out[k] = {"cell": SWEEP[k]["cell_B"], **s}
    return out


def report(S: dict) -> str:
    L = ['Natural vs forced-"I" claims per concept at each model\'s sweep cell B (eval judge). Claims % test / control.',
         f"{'model':18s} {'cell':8s} {'natural':>13s} {'forced I':>13s} {'free I':>6s} {'r':>6s} {'perm p':>7s} {'rho':>6s} "
         f"{'rel nat':>7s} {'rel I':>6s} {'ceil':>5s}  concepts claiming nat / I / both"]
    for k, v in sorted(S.items(), key=lambda kv: -kv[1]["nat_test"] + kv[1]["nat_ctl"]):
        pc = v["per_concept"].values()
        sn, si = {i for i, (a, _) in enumerate(pc) if a > 0}, {i for i, (_, b) in enumerate(pc) if b > 0}
        fi = "  -  " if v["free_I"] is None else f"{v['free_I']:5.1f}"
        L.append(f"{k:18s} {v['cell']:8s} {v['nat_test']:5.1f} / {v['nat_ctl']:5.1f} {v['I_test']:5.1f} / {v['I_ctl']:5.1f} {fi:>6s} "
                 f"{v['r']:+6.2f} {v['perm_p']:7.3f} {v['rho']:+6.2f} {v['rel_nat']:+7.2f} {v['rel_I']:+6.2f} {v['ceiling']:5.2f}  "
                 f"{len(sn)} / {len(si)} / {len(sn & si)}")
    return "\n".join(L)


def _close(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), (path, set(a) ^ set(b))
        for k in a:
            _close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}/{i}")
    elif isinstance(a, float) and a != a:
        assert b != b, (path, a, b)
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) < 1e-9, (path, a, b)
    else:
        assert a == b, (path, a, b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="*", default=[], help="generate.py --all output dirs (OUT/<key>/gen_L*.jsonl)")
    ap.add_argument("--file", nargs=2, action="append", default=[], metavar=("KEY", "GEN_JSONL"))
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--data", type=Path, default=DATA / "06_forced_I")
    a = ap.parse_args(argv)
    if a.raw or a.file:
        files = {}
        for root in a.raw:
            for g in glob.glob(os.path.join(root, "*", "gen_L*.jsonl")):
                k = os.path.basename(os.path.dirname(g))
                if k in SWEEP and not g.endswith(".judged.jsonl"):
                    files[k] = g
        files.update(dict(a.file))
        rows = [r for k in SWEEP if k in files for r in rows_from_gen(k, files[k])]
        a.out_dir.mkdir(parents=True, exist_ok=True)
        with open(a.out_dir / "judged_rows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            w.writerows(rows)
        S = summarize(rows)
        json.dump(S, open(a.out_dir / "summary.json", "w"), indent=1)
        (a.out_dir / "report.txt").write_text(report(S) + "\n")
        print(report(S))
    else:
        rows = read_rows(a.data / "judged_rows.csv")
        S = summarize(rows)
        _close(S, json.load(open(a.data / "summary.json")))
        print(f"summary.json reproduced from judged_rows.csv ({len(rows)} rows, {len(S)} models)\n")
        print(report(S))


if __name__ == "__main__":
    main()
