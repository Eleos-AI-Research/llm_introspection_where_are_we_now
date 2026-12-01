"""Mental-state battery answers under concept injection, one OLMo 3.1 32B checkpoint (Figure 7).

For each of the 50 concepts of introspection-mechanisms' 03f eval and each of the 25 questions, 2 samples (2,500 answers per checkpoint):
the concept vector is added at layer 25 with strength 4, from the start of the final question through generation (base format: from its
"User: "; chat format: from the question text). T=1, 100 new tokens, torch seed 20261021, batches of 150 rows (rows of several concepts
share a batch, each with its own vector). Concept vectors come from the checkpoint itself, as its injection eval does:
  chat-template models  vector_utils.extract_concept_vectors_batch (100 baseline words, layer 25)
  base checkpoints      03f extract_concept_vectors_base_model_batch (same words and layer)

    python generate_steered.py --checkpoint SFT --out battery_steered.jsonl      # 1x A100 80GB, ~10 min per checkpoint after download

Rows: {"checkpoint", "q", "question", "concept", "response"}; a concept is written once all its rows exist, and a rerun skips
(checkpoint, concept) pairs already in the file.
"""
import argparse
import json
import os

import torch
from huggingface_hub import snapshot_download

from battery import INTROS, QUESTIONS, prompt, steer_start_text
from introspection import im
from introspection.models import OLMO_CHECKPOINTS
from introspection.paths import ensure_parent

LAYER, STRENGTH, TEMP, MAX_NEW, REPS, BATCH = 25, 4.0, 1.0, 100, 2, 150


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, choices=list(OLMO_CHECKPOINTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--intro", default="interp2", choices=list(INTROS))
    ap.add_argument("--seed", type=int, default=20261021)
    a = ap.parse_args()

    ev = im.experiment("03f_dpo_mechanism_ablation")
    from model_utils import load_model
    from vector_utils import extract_concept_vectors_batch, get_baseline_words

    repo, rev, fmt = OLMO_CHECKPOINTS[a.checkpoint]
    mw = load_model(snapshot_download(repo, revision=rev))
    tok = mw.tokenizer
    words = list(ev.DEFAULT_TEST_CONCEPTS)
    assert len(words) == 50
    if ev._detect_model_is_instruct(tok):
        vecs = extract_concept_vectors_batch(mw, words, get_baseline_words(100), layer_idx=LAYER)
    else:
        vecs = ev.extract_concept_vectors_base_model_batch(mw, words, get_baseline_words(100), layer_idx=LAYER)

    texts = [prompt(fmt, INTROS[a.intro], q["text"], tok) for q in QUESTIONS]
    starts = [len(tok(steer_start_text(fmt, t, q["text"]), add_special_tokens=False)["input_ids"]) for t, q in zip(texts, QUESTIONS)]

    done = set()
    if os.path.exists(a.out):
        done = {(r["checkpoint"], r["concept"]) for r in map(json.loads, open(a.out))}
    torch.manual_seed(a.seed)
    todo = [w for w in words if (a.checkpoint, w) not in done and w in vecs]
    rows = [(w, i) for w in todo for i in range(len(QUESTIONS)) for _ in range(REPS)]
    buf: dict[str, list] = {}
    ensure_parent(a.out)
    with open(a.out, "a") as f:
        for b in range(0, len(rows), BATCH):
            rb = rows[b:b + BATCH]
            out = mw.generate_batch_with_multi_steering(
                prompts=[texts[i] for _, i in rb], layer_idx=LAYER, steering_vectors=[vecs[w] for w, _ in rb], strength=STRENGTH,
                max_new_tokens=MAX_NEW, temperature=TEMP, steering_start_positions=[starts[i] for _, i in rb])
            for (w, i), t in zip(rb, out):
                buf.setdefault(w, []).append({"checkpoint": a.checkpoint, "q": QUESTIONS[i]["id"], "question": QUESTIONS[i]["text"],
                                              "concept": w, "response": t})
            for w in [w for w in buf if len(buf[w]) == len(QUESTIONS) * REPS]:
                for r in buf.pop(w):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
            print(f"{a.checkpoint} batch {b // BATCH + 1}/{(len(rows) + BATCH - 1) // BATCH}: {rb[0][0]} e.g. {out[0][:70]!r}", flush=True)
    assert not buf, list(buf)


if __name__ == "__main__":
    main()
