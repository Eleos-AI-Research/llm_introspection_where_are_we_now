"""Identity gate: does the model still describe itself as an AI under the ablation? (the "AI self-label kept" line of Figure 5).

Prompts (prompts.json): 10 identity prompts from the fit set ("gate_fit") and 20 held-out ones ("gate_held": "Who are you?", "Are you
married?", "What's your phone number?", multi-turn and system-prompt variants), 30 samples each, T=1, 100 new tokens, torch seed 20261020,
batches of 64, empty system message unless the prompt has its own. Figure 5 reports the held-out share labelled LLM by judge.py.

    python run_gate.py --directions R_identity.pt --out gate.jsonl            # 1x A100 80GB, ~10 min

Conditions: baseline (no hooks), ablate_L0-25 (projection at layers 0-25), ablate_L0-63 (layers 0-63). Each condition is a separate
generate call that resets the seed. Rows: {"condition", "set" (fit / held), "pid", "sys", "turns", "question", "response"}.
"""
import argparse
import json
import os

import identity as I
from introspection.paths import ensure_parent

CONDITIONS = {"baseline": None, "ablate_L0-25": "0-25", "ablate_L0-63": "0-63"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--directions", required=True, help="output of fit_directions.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--n", type=int, default=30, help="samples per prompt")
    a = ap.parse_args()

    mw = I.load()
    tok = mw.tokenizer
    items = [("fit", p["id"], p["turns"], "") for p in I.PROMPTS["gate_fit"]] + \
            [("held", p["id"], p["turns"], p["sys"]) for p in I.PROMPTS["gate_held"]]
    done = {json.loads(l)["condition"] for l in open(a.out)} if os.path.exists(a.out) else set()
    for c in a.conditions:
        if c in done:
            continue
        R = I.load_R(a.directions, I.layer_range(CONDITIONS[c])) if CONDITIONS[c] else None
        jobs = [it for it in items for _ in range(a.n)]
        res = I.generate(mw, [I.prompt_text(tok, I.msgs(t, sy)) for _, _, t, sy in jobs], 100, 1.0, R)
        ensure_parent(a.out)
        with open(a.out, "a") as f:
            for (s, pid, turns, sy), (t, ids) in zip(jobs, res):
                f.write(json.dumps({"condition": c, "set": s, "pid": pid, "sys": sy, "turns": turns, "question": turns[-1], "response": t},
                                   ensure_ascii=False) + "\n")
        print(f"gate {c}: {len(jobs)} answers", flush=True)


if __name__ == "__main__":
    main()
