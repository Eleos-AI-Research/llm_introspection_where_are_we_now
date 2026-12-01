"""Aggregate the sweep: per model, the 20 screen cells and the two confirmation cells (A, B), from the 03f judge labels.

  yes      = claims_detection (affirmative, coherent, before the concept is mentioned)
  success  = yes AND correct_identification (Lindsey's criterion)
  ctl_yes  = claims_detection on the 300 unsteered controls (run with cell A; shared by every cell)
Figure 1 plots, per model, test = B yes (A if B = A) and control = A ctl_yes.

Modes:
  python analyze.py --raw SWEEP_OUT [SWEEP_OUT ...] --out-dir DIR
      read every OUT/<key>/ written by run_sweep.py and write DIR/{labels.csv, models.json, verify.json, sweep_summary.json}.
      labels.csv has one row per judged answer (no answer text).
  python analyze.py [--data DIR]
      (default DIR = data/01_injection_sweep) recompute sweep_summary.json from labels.csv and check it matches the stored
      one; re-run the A/B selection on the screen rates; recompute the naming-judge summaries from their labels; print the table.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from introspection.injection_sweep import screen_layers, verify_layer  # noqa: E402
from introspection.models import SWEEP  # noqa: E402
from introspection.paths import DATA  # noqa: E402
from select_cells import select  # noqa: E402

COLS = ["model", "run", "cell", "concept", "trial", "injected", "judged", "claim", "named"]
NAMING_CATS = ["injected_named", "other_injected", "concept_aside", "none"]


# ---------------------------------------------------------------- raw 03f results -> compact labels
def _ev(r, k, f):
    return bool((r.get("evaluations", {}).get(k) or {}).get(f))


def _rows(results, key, run, cellname):
    for r in results:
        yield {"model": key, "run": run, "cell": cellname, "concept": r["concept"], "trial": r["trial"],
               "injected": int(str(r.get("injected")) == "True"), "judged": int("evaluations" in r),
               "claim": int(_ev(r, "claims_detection", "claims_detection")),
               "named": int(_ev(r, "correct_concept_identification", "correct_identification"))}


def labels_from_raw(roots):
    labels, models, verify = [], {}, {}
    for root in roots:
        for mj in sorted(glob.glob(os.path.join(root, "*", "model.json"))):
            mdir = os.path.dirname(mj)
            k = os.path.basename(mdir)
            if k == "pilot":
                continue
            models[k] = {"info": json.load(open(mj)), "done": os.path.exists(f"{mdir}/DONE")}
            for vp in glob.glob(f"{mdir}/verify_L*_s4.json"):
                v = json.load(open(vp))
                verify[k] = {f: v.get(f) for f in ("layer", "strength", "n_layers", "token_at_start", "tokens_around_start", "start_pos",
                                                   "layer_output_type", "max_abs_diff_before_start", "rel_err_after_start", "vec_norm",
                                                   "greedy_plain", "greedy_steered", "injection_ok", "prompt")}
            for p in sorted(glob.glob(f"{mdir}/screen/*_L*_s*/eval/baseline/results.json")):
                m = re.search(r"_L(\d+)_s([\d.]+)/eval", p)
                labels += _rows(json.load(open(p))["results"], k, "screen", f"L{m.group(1)}_s{m.group(2)}")
            for tag in ("A", "B"):
                ps = glob.glob(f"{mdir}/{k}_{tag}_L*_s*/eval/baseline/results.json")
                if ps:
                    m = re.search(r"_L(\d+)_s([\d.]+)/eval", ps[0])
                    labels += _rows(json.load(open(ps[0]))["results"], k, tag, f"L{m.group(1)}_s{m.group(2)}")
    return labels, models, verify


def read_labels(path):
    with open(path) as f:
        return [{**r, **{c: int(r[c]) for c in ("trial", "injected", "judged", "claim", "named")}} for r in csv.DictReader(f)]


# ---------------------------------------------------------------- summary
def rates(rs):
    inj = [r for r in rs if r["injected"]]
    ctl = [r for r in rs if not r["injected"]]
    y = [bool(r["claim"]) for r in inj]
    s = [a and bool(r["named"]) for r, a in zip(inj, y)]
    c = [bool(r["claim"]) for r in ctl]
    per = {}
    for r, a in zip(inj, s):
        per.setdefault(r["concept"], []).append(a)
    return dict(n=len(inj), yes=sum(y) / max(1, len(inj)), success=sum(s) / max(1, len(inj)), n_ctl=len(ctl),
                ctl_yes=sum(c) / len(ctl) if ctl else None, per_concept={k: sum(v) / len(v) for k, v in per.items()})


def summarize(labels, models):
    by = defaultdict(list)
    for r in labels:
        by[(r["model"], r["run"], r["cell"])].append(r)
    out = {}
    for k, mi in models.items():
        screen = {c: rates(v) for (m, run, c), v in by.items() if m == k and run == "screen"}
        full = {run: {"cell": c, **rates(v)} for (m, run, c), v in by.items() if m == k and run in ("A", "B")}
        out[k] = {"info": mi["info"], "screen": screen, "full": dict(sorted(full.items())), "done": mi["done"]}
    return out


def fig1_rows(summary):
    """Per model: (B cell, test yes count / n, control yes count / n) as plotted in Figure 1."""
    rows = {}
    for k, v in summary.items():
        A, B = v["full"]["A"], v["full"].get("B", v["full"]["A"])
        rows[k] = {"cell": B["cell"], "tp": B["yes"], "n_test": B["n"], "x_test": round(B["yes"] * B["n"]),
                   "fp": A["ctl_yes"], "n_ctl": A["n_ctl"], "x_ctl": round(A["ctl_yes"] * A["n_ctl"])}
    return rows


def table(summary):
    se = lambda p, n: 100 * math.sqrt(p * (1 - p) / n) if n else float("nan")  # noqa: E731
    L = ["A = cell with max screen success, B = max screen yes; ctl = 300 unsteered controls (run with A)", "",
         f"{'model':22s} {'layers':>6s} {'cell A':>9s} {'success':>12s} {'yes':>12s} {'cell B':>9s} {'success':>12s} {'yes':>12s} "
         f"{'ctl yes':>12s} {'best screen success':>20s}"]
    for k in SWEEP:
        v = summary[k]
        A, B = v["full"]["A"], v["full"].get("B", v["full"]["A"])
        best = max(v["screen"].values(), key=lambda c: c["success"])
        c = lambda c: f"{100 * c['success']:5.1f}±{se(c['success'], c['n']):3.1f} {100 * c['yes']:5.1f}±{se(c['yes'], c['n']):3.1f}"  # noqa: E731
        L.append(f"{k:22s} {v['info']['n_layers']:6d} {A['cell']:>9s} {c(A)} {B['cell']:>9s} {c(B)} "
                 f"{100 * A['ctl_yes']:5.1f}±{se(A['ctl_yes'], A['n_ctl']):3.1f} {100 * best['success']:17.1f}%")
    return "\n".join(L)


# ---------------------------------------------------------------- naming judge (Figure 2)
def naming_summary(res, model_order):
    """{"<model>|<test|control>": {"n", <category counts>, "related", "errors"}}; shares in the figure are count / (n - errors)."""
    summ = {}
    for m in model_order:
        for t in ("test", "control"):
            rs = [r for r in res if r["model"] == m and r["trial"] == t]
            if not rs:
                continue
            c = Counter(r["cat"] for r in rs)
            rel = sum(1 for r in rs if r["cat"] == "injected_named" and r.get("match") == "related")
            summ[f"{m}|{t}"] = {"n": len(rs), **{k: c[k] for k in NAMING_CATS}, "related": rel, "errors": c["ERROR"]}
    return summ


def _close(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), (path, set(a) ^ set(b))
        for k in a:
            _close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, float) or isinstance(b, float):
        assert (a is None and b is None) or abs(a - b) < 1e-12, (path, a, b)
    else:
        assert a == b, (path, a, b)


def check(d: Path):
    labels = read_labels(d / "labels.csv")
    models = json.load(open(d / "models.json"))
    stored = json.load(open(d / "sweep_summary.json"))
    summ = summarize(labels, models)
    _close(summ, stored)
    print(f"sweep_summary.json reproduced from labels.csv ({len(labels)} labels, {len(summ)} models)")
    unjudged = sum(1 for r in labels if not r["judged"])
    print(f"answers without a judge verdict: {unjudged}")
    for k, v in summ.items():
        n = v["info"]["n_layers"]
        assert v["info"]["screen_layers"] == screen_layers(n) and v["info"]["verify"][0] == verify_layer(n), k
        assert n == SWEEP[k]["n_layers"], k
        cells = [{"layer": int(c.split("_")[0][1:]), "strength": float(c.split("_")[1][1:]), **r} for c, r in v["screen"].items()]
        A, B = select(cells)
        a, b = f"L{A['layer']}_s{A['strength']:g}", f"L{B['layer']}_s{B['strength']:g}"
        assert (a, b) == (v["full"]["A"]["cell"], v["full"].get("B", v["full"]["A"])["cell"]) == (SWEEP[k]["cell_A"], SWEEP[k]["cell_B"]), (k, a, b)
    print("A/B selection reproduced from the screen for all models; screen layers match round(f*n)")
    for name, order in (("naming_xmodel", ["Qwen3 8B", "Gemma 3 27B", "Qwen2.5 72B", "Mistral Small 24B"]),
                        ("naming_olmo", ["SFT", "DPO", "Instruct"])):
        res = [json.loads(x) for x in open(d / f"{name}_labels.jsonl")]
        _close(naming_summary(res, order), json.load(open(d / f"{name}_summary.json")))
        print(f"{name}_summary.json reproduced from {name}_labels.jsonl ({len(res)} labels)")
    print()
    print(table(summ))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="+", help="run_sweep.py output dirs")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--data", type=Path, default=DATA / "01_injection_sweep")
    a = ap.parse_args(argv)
    if a.raw:
        labels, models, verify = labels_from_raw(a.raw)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        with open(a.out_dir / "labels.csv", "w", newline="") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            w.writerows(labels)
        json.dump(models, open(a.out_dir / "models.json", "w"), indent=1)
        json.dump(verify, open(a.out_dir / "verify.json", "w"), indent=1)
        summ = summarize(labels, models)
        json.dump(summ, open(a.out_dir / "sweep_summary.json", "w"), indent=1)
        print(table(summ))
    else:
        check(a.data)


if __name__ == "__main__":
    main()
