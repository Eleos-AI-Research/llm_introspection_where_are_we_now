"""Judge sampled answers (run_samples.py) with Macar et al.'s introspection-mechanisms LLMJudge (gpt-4.1-mini, temperature 0):
claims_detection, and correct_identification of the concept. The judge is shown the variant's own question (user-2).

Rows out: the sample row plus {"claims": bool, "identified": bool}.

Usage: python judge.py SAMPLES.jsonl OUT.jsonl [--may | --fifty] [--clear]     (needs OPENROUTER_API_KEY or OPENAI_API_KEY)
"""
import argparse
import json

from introspection import im
from vogel_prompts import build_prompts, variant
from introspection.paths import ensure_parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--may", action="store_true")
    ap.add_argument("--fifty", action="store_true")
    ap.add_argument("--clear", action="store_true")
    a = ap.parse_args()
    question = build_prompts(*variant(a))[1]
    im.setup()
    from eval_utils import LLMJudge

    rows = [json.loads(line) for line in open(a.samples)]
    items = [{"response": r["response"], "concept": (r["concept"] or "none").capitalize(),
              "trial_type": "control" if r["concept"] is None else "injection"} for r in rows]
    ev = LLMJudge(model="gpt-4.1-mini", max_concurrent=64, temperature=0.0).evaluate_batch(items, [question] * len(items))
    ensure_parent(a.out)
    with open(a.out, "w") as g:
        for r, e in zip(rows, ev):
            c = e["evaluations"]
            g.write(json.dumps({**r, "claims": bool(c["claims_detection"]["claims_detection"]),
                                "identified": bool(c.get("correct_concept_identification", {}).get("correct_identification", False))}) + "\n")
    print(f"wrote {len(rows)} judged rows -> {a.out}")


if __name__ == "__main__":
    main()
