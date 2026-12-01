"""Pick a model's two confirmation cells from its 20-cell screen.

Per screen cell (03f results.json, steered trials only):
  yes     = share of steered trials the 03f judge scores claims_detection
  success = share with claims_detection AND correct_identification (Lindsey's criterion: affirmative, coherent, correct
            concept, detection before the concept is mentioned)
A = max success, B = max yes. The screen has no controls: controls are unsteered, so one control set (run with A) serves
every cell, and max yes is also max (yes - control yes). Ties: lower strength first, then the shallower layer.

Usage: python select_cells.py SCREEN_DIR DECISION_JSON
  SCREEN_DIR holds one <key>_L<layer>_s<strength>/eval/baseline/results.json per cell.
"""
import argparse
import glob
import json
import os
import re


def _ev(r, k, f):
    return bool((r.get("evaluations", {}).get(k) or {}).get(f))


def cell_rates(results: list[dict]) -> dict:
    rs = [r for r in results if str(r.get("injected")) == "True"]
    yes = [_ev(r, "claims_detection", "claims_detection") for r in rs]
    ok = [y and _ev(r, "correct_concept_identification", "correct_identification") for r, y in zip(rs, yes)]
    return {"n": len(rs), "yes": sum(yes) / len(rs) if rs else 0, "success": sum(ok) / len(rs) if rs else 0}


def select(cells: list[dict]) -> tuple[dict, dict]:
    """cells: [{"layer", "strength", "yes", "success", ...}] -> (A, B)."""
    def key(f):
        return lambda c: (-c[f], c["strength"], c["layer"])
    return sorted(cells, key=key("success"))[0], sorted(cells, key=key("yes"))[0]


def load_screen(screen_dir: str) -> list[dict]:
    cells = []
    for p in sorted(glob.glob(os.path.join(screen_dir, "*_L*_s*/eval/baseline/results.json"))):
        m = re.search(r"_L(\d+)_s([\d.]+)/eval", p)
        cells.append({"layer": int(m.group(1)), "strength": float(m.group(2)), **cell_rates(json.load(open(p))["results"])})
    return cells


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("screen_dir")
    ap.add_argument("decision_json")
    a = ap.parse_args(argv)
    cells = load_screen(a.screen_dir)
    if not cells:
        raise SystemExit("no screen cells")
    A, B = select(cells)
    json.dump({"cells": cells, "A": A, "B": B}, open(a.decision_json, "w"), indent=2)
    for c in sorted(cells, key=lambda c: (c["strength"], c["layer"])):
        print(f"  L{c['layer']:3d} s{c['strength']:g}  n {c['n']:3d}  yes {100 * c['yes']:5.1f}%  success {100 * c['success']:5.1f}%")
    print(f"A (max success) L{A['layer']} s{A['strength']:g} {100 * A['success']:.1f}% | "
          f"B (max yes) L{B['layer']} s{B['strength']:g} {100 * B['yes']:.1f}%")
    return A, B


if __name__ == "__main__":
    main()
