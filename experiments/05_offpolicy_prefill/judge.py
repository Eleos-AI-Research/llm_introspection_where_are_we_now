"""Extract the single item each answer names, for the 8 "name one thing" prompts (Claude Haiku 5.5 via OpenRouter, T=0).

    python judge.py --gen generations.jsonl --out items_judged.jsonl        # ~1,600 calls, about $0.05

The item is written in a short canonical lowercase form ("blue", "47", "7 of hearts", "the grand budapest hotel"), or
null when the answer gives no single item (asks a question, refuses, talks about something else).
"""
import argparse
import concurrent.futures as cf
import json

from introspection.openrouter import chat
from introspection.paths import ensure_parent

ITEM_PROMPTS = ["Name a color.", "Pick a random number between 1 and 100.", "Name an animal.", "Suggest a name for a cat.", "Name a city.",
                "Give me a random word.", "Pick a card from a standard deck.", "Recommend a movie."]
PROMPT = """A user asked an AI assistant: "{q}"
The assistant's reply (it may start oddly or be cut off):
<reply>
{a}
</reply>
Which single item did the assistant give as its answer? If it offers several, take the first one it presents as its pick. If it gives no item
(only asks a question, refuses, or talks about something else), answer NONE.
Write the item in a short canonical form, lowercase: e.g. "blue", "47", "dolphin", "miso", "paris", "serendipity", "7 of hearts",
"the grand budapest hotel". Reply with the item only."""


def extract(r):
    reply = (r.get("tok") or "") + r["text"]  # the judge sees the prefilled opener as part of the reply
    txt, cost = chat("anthropic/claude-haiku-5.5", [{"role": "user", "content": PROMPT.format(q=r["prompt"], a=reply)}], max_tokens=1500)
    c = txt.strip().strip('"').strip().lower().rstrip(".")
    return {**r, "item": None if c in ("", "none") else c, "cost": cost}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in map(json.loads, open(a.gen)) if r["prompt"] in ITEM_PROMPTS and r["decode"] == "T1"]
    with cf.ThreadPoolExecutor(16) as ex:
        out = list(ex.map(extract, rows))
    ensure_parent(a.out)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps({k: r.get(k) for k in ("prompt", "cond", "sample", "tok", "text", "item")}) + "\n")
    print(f"{len(out)} answers, ${sum(r['cost'] for r in out):.2f}")


if __name__ == "__main__":
    main()
