"""Two-order Haiku labels for the battery answers and the concept-injection answers (introspection.judges.batched).

    python judge.py battery   --in battery_unsteered.jsonl --out battery_unsteered_labeled.jsonl   # self_ascription_v2.md, ~$3
    python judge.py battery   --in battery_steered.jsonl   --out battery_steered_labeled.jsonl     # self_ascription_v2.md, ~$3
    python judge.py detection --in detection_answers.jsonl --out detection_labeled.jsonl           # detection_v5.md, ~$1

Each answer is judged with the bare question (no intro) as "Question asked". All rows of one input file are labelled together (100 per
request, shuffled with seeds 1 and 2). Output rows = input rows + cat_a, open_a, cat_b, open_b (category / opening in each order); empty
answers get no labels. analyze.py turns these into rates.
"""
import argparse
import json

from introspection.judges.batched import DETECTION, SELF_ASCRIPTION, label_two_orders
from introspection.paths import ensure_parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["battery", "detection"])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.inp)]
    text = "response" if a.kind == "battery" else "answer"
    items = [{"id": k, "question": r["question"], "answer": r[text]} for k, r in enumerate(rows) if r[text].strip()]
    labels = label_two_orders(items, SELF_ASCRIPTION if a.kind == "battery" else DETECTION)
    ensure_parent(a.out)
    with open(a.out, "w") as f:
        for k, r in enumerate(rows):
            x = labels.get(k, {})
            f.write(json.dumps({**r, "cat_a": x.get("cat_a"), "open_a": x.get("open_a"), "cat_b": x.get("cat_b"), "open_b": x.get("open_b")},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
