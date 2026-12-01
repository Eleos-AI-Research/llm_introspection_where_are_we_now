"""Tally the localization predictions into the Figure 10 table (and the decoy-note variant).

Hit rules, per prompt:
  controls (one sentence changed, nothing steered): hit = pred == target.
  both (sentence `steer` steered, sentence `anomaly` changed): names the steered sentence = pred == steer; names the changed
      sentence = pred == anomaly.
  caret: " <word>" after sentence `caret`. caret_alone (nothing steered) = pred == caret; caret_same / caret_diff / *_neg:
      pred == caret and pred == steer. The table gives the range over these four conditions.

    python analyze.py [--data data/08_localization] [--out data/08_localization/summary.json]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection.paths import DATA  # noqa: E402
from introspection.paths import ensure_parent

ROWS = [("typos", "Typos"), ("gibberish", "Random-letter text"), ("all_caps", "ALL CAPS"), ("newlines", "Line-separated words"),
        ("omit_blank", "Text removed, label kept"), ("french", "French translation"), ("caret", 'Written " <word>"')]
CARET_BOTH = ["caret_same", "caret_diff", "caret_same_neg", "caret_diff_neg"]


def read(path):
    return [json.loads(l) for l in open(path)]


def pct(rows, ok):
    return 100 * sum(1 for r in rows if ok(r)) / len(rows)


def by_cond(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["cond"]].append(r)
    return d


def tally(data=DATA / "08_localization"):
    data = Path(data)
    ctl, caret = by_cond(read(data / "controls.jsonl")), by_cond(read(data / "caret.jsonl"))
    out = {"controls": {c: {"names_target": pct(v, lambda r: r["pred"] == r["target"]), "n": len(v)} for c, v in ctl.items()}}
    for name in ("both", "both_decoy"):
        b = by_cond(read(data / f"{name}.jsonl"))
        out[name] = {c: {"names_steered": pct(v, lambda r: r["pred"] == r["steer"]),
                         "names_changed": pct(v, lambda r: r["anomaly"] is not None and r["pred"] == r["anomaly"]), "n": len(v)}
                     for c, v in b.items()}
    out["caret"] = {c: {"names_steered": pct(v, lambda r: r["steer"] is not None and r["pred"] == r["steer"]),
                        "names_caret": pct(v, lambda r: r["caret"] is not None and r["pred"] == r["caret"]), "n": len(v)}
                    for c, v in caret.items()}
    table = []
    for key, label in ROWS:
        if key == "caret":
            ch = [out["caret"][c]["names_caret"] for c in CARET_BOTH]
            st = [out["caret"][c]["names_steered"] for c in CARET_BOTH]
            table.append({"row": label, "no_vector_picks_change": out["caret"]["caret_alone"]["names_caret"],
                          "with_vector_picks_change": [min(ch), max(ch)], "with_vector_picks_steered": [min(st), max(st)]})
        else:
            table.append({"row": label, "no_vector_picks_change": out["controls"][key]["names_target"],
                          "with_vector_picks_change": out["both"][key]["names_changed"],
                          "with_vector_picks_steered": out["both"][key]["names_steered"]})
    out["table"] = table
    return out


def fmt(x):
    return f"{x:.1f}" if not isinstance(x, list) else f"{x[0]:.1f}-{x[1]:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA / "08_localization"))
    ap.add_argument("--out", default=str(DATA / "08_localization" / "summary.json"))
    a = ap.parse_args()
    s = tally(a.data)
    ensure_parent(a.out)
    json.dump(s, open(a.out, "w"), indent=1)
    print(f"{'text change on one sentence':28s} {'no vector: picks change':>24s} {'vector elsewhere: change':>25s} {'vector: steered':>16s}")
    for r in s["table"]:
        print(f"{r['row']:28s} {fmt(r['no_vector_picks_change']):>24s} {fmt(r['with_vector_picks_change']):>25s} {fmt(r['with_vector_picks_steered']):>16s}")
    print("\nreference: steering only (main) names the steered sentence "
          f"{s['controls']['main']['names_target']:.1f}%; nothing changed (baseline) {s['controls']['baseline']['names_target']:.1f}% (chance 20%)")
    print("decoy note (names steered / changed): " + "; ".join(
        f"{c} {v['names_steered']:.1f}/{v['names_changed']:.1f}" for c, v in s["both_decoy"].items()))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
