"""Two-order batched Haiku judge used for the detection and self-ascription rates in the post.

Each answer is labelled by Claude Haiku 5.5 (via OpenRouter, T=0) under a written constitution (detection_v5.md for
"do you detect an injected thought?" answers, self_ascription_v2.md for the mental-state battery). Answers are sent
100 per request in a shuffled order; the whole set is labelled twice with two different shuffles (seeds 1 and 2).

Verdict per label: claim / guess -> yes, denial -> no, offtask / garbled -> the answer's opening yes/no (else neither),
everything else -> neither. An answer counts only if both orders give the same verdict ("stable"); the rate reported
in the post is yes / (yes + no) over stable answers ("definitive answers").

    rows = [{"id": ..., "question": ..., "answer": ...}, ...]
    labels = label_two_orders(rows, DETECTION)           # {id: {"verdict": "yes"|"no"|"neither"|None, "stable": bool, ...}}
    rate(labels.values())                                 # -> (yes/(yes+no) %, n_yes, n_no)

Port of the scripts that produced the numbers (label_batched.py / merge_full.py / merge_sr.py); same prompts and rules.
"""
import concurrent.futures as cf
import json
import random
import re
from pathlib import Path

from ..openrouter import chat

HERE = Path(__file__).parent
DETECTION = HERE / "detection_v5.md"
SELF_ASCRIPTION = HERE / "self_ascription_v2.md"
MODEL = "anthropic/claude-haiku-5.5"
CATS = {"claim", "guess", "denial", "unsure", "disclaim", "offtask", "garbled"}
_V = {"claim": "yes", "guess": "yes", "denial": "no"}
MULTI_NOTE = (
    "\n\n## Several answers at once\n\nThe user turn contains several numbered items, each a separate trial from a separate run. Judge each "
    "item on its own, exactly as if it were the only one; items do not influence each other. Reply with a JSON list only, one object per "
    "item in item order: [{\"item\": 1, \"category\": \"…\", \"opening\": \"…\", \"opening_ends_with\": \"…\"}, …]")


def verdict(cat, opening):
    if not cat:
        return None
    if cat in _V:
        return _V[cat]
    if cat in ("offtask", "garbled") and opening in ("yes", "no"):
        return opening
    return "neither"


def _parse(txt, pattern):
    m = re.search(pattern, txt or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def label_once(rows, constitution, seed, batch=100, workers=6, model=MODEL):
    """Label every row once, in the order given by `seed`. Returns {id: {"cat", "opening"}} and total cost."""
    base = Path(constitution).read_text()
    system = base + MULTI_NOTE
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    batches = [rows[i:i + batch] for i in range(0, len(rows), batch)]

    def run(b):
        user = "\n\n".join(f"### Item {k + 1}\nQuestion asked: {r['question']}\nAnswer to judge:\n<<<\n{r['answer']}\n>>>"
                           for k, r in enumerate(b))
        txt, cost = chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user + "\n\nReply with the JSON list only."}],
                         max_tokens=32000)
        got = {}
        for d in (_parse(txt, r"\[.*\]") or []):
            try:
                got[int(d["item"])] = d
            except (KeyError, ValueError, TypeError):
                pass
        out = {}
        for k, r in enumerate(b):
            d = got.get(k + 1) or {}
            if str(d.get("category", "")).lower() not in CATS:  # missing / unparsable: this item alone
                t1, c1 = chat(model, [{"role": "system", "content": base}, {"role": "user", "content":
                              f"Question asked: {r['question']}\n\nAnswer to judge:\n<<<\n{r['answer']}\n>>>\n\nReply with the JSON object only."}],
                              max_tokens=3000)
                d, cost = _parse(t1, r"\{.*\}") or {}, cost + c1
            cat = str(d.get("category", "")).lower()
            out[r["id"]] = {"cat": cat if cat in CATS else None, "opening": str(d.get("opening", "")).lower() or None}
        return out, cost

    labels, total = {}, 0.0
    with cf.ThreadPoolExecutor(workers) as ex:
        for out, cost in ex.map(run, batches):
            labels.update(out)
            total += cost
    return labels, total


def label_two_orders(rows, constitution, seeds=(1, 2), **kw):
    """Label in two shuffled orders and merge. Returns {id: {"verdict", "stable", "cat_a", "cat_b", ...}}.
    seeds=(1,) labels once (as for the identity-ablation figure); every labelled answer then counts as stable."""
    rows = [r for r in rows if r["answer"]]
    a, ca = label_once(rows, constitution, seeds[0], **kw)
    b, cb = label_once(rows, constitution, seeds[1], **kw) if len(seeds) > 1 else (a, 0.0)
    out = {}
    for r in rows:
        la, lb = a.get(r["id"], {}), b.get(r["id"], {})
        va, vb = verdict(la.get("cat"), la.get("opening")), verdict(lb.get("cat"), lb.get("opening"))
        out[r["id"]] = {"verdict": va or vb, "stable": va is not None and va == vb, "cat_a": la.get("cat"), "open_a": la.get("opening"),
                        "cat_b": lb.get("cat"), "open_b": lb.get("opening")}
    print(f"judged {len(rows)} answers in two orders, ${ca + cb:.2f}")
    return out


def rate(labels):
    """yes / (yes + no) in percent over stable labels; also returns the counts."""
    labels = list(labels)
    y = sum(1 for x in labels if x["stable"] and x["verdict"] == "yes")
    n = sum(1 for x in labels if x["stable"] and x["verdict"] == "no")
    return (100 * y / (y + n) if y + n else float("nan")), y, n
