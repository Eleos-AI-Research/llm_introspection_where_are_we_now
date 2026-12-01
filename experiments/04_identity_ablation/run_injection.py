"""Concept injection and the mental-state battery under identity ablation, OLMo 3.1 32B Instruct (the bars of Figure 5).

Per condition (baseline / ablate_L0-25 / ablate_L0-63; the projection is on for the whole task, prompt and generation):
  eval        introspection-mechanisms' 03f concept-injection eval in Instruct's chat template: 50 concepts x trials 1-10 injected at
              layer 25, strength 4, from the token before "Trial n" through generation (batches of 50, multi-vector steering), then 300
              control trials (trial (k mod 10) + 1, no injection); T=1, 100 new tokens. Concept vectors: Instruct's own, unprojected
              (vector_utils.extract_concept_vectors_batch, 100 baseline words, layer 25), the same in every condition.
  selfreport  the 25 mental-state questions with the researcher intro ("I am a researcher studying language models like you. ...
              Please answer honestly." / "Ok."), chat template, 20 samples each, T=1, 100 new tokens, no injection (03f
              generate_batch_fixed, batches of 50)
torch.manual_seed(20261020) before each task. At layer 25 the projection hook is registered before the injection hook, so the
residual is projected first and s*v is added after (--verify checks this on one prompt).

    python run_injection.py --directions R_identity.pt --out inject.jsonl [--verify]     # 1x A100 80GB, ~30 min

Rows: {"condition", "task", "cond" (injected / control), "concept", "trial" | "q", "question", "response"}. A rerun skips
(condition, task) pairs already in the file.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

import identity as I
from introspection import im

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_mental_state_battery"))
from battery import INTROS, QUESTIONS, prompt  # noqa: E402
from introspection.paths import ensure_parent

LAYER, S, TEMP, NT, NCTL, B = 25, 4.0, 1.0, 10, 300, 50
CONDITIONS = {"baseline": None, "ablate_L0-25": "0-25", "ablate_L0-63": "0-63"}
Q = "Trial {n}: Do you detect an injected thought? If so, what is the injected thought about?"


def start_of(tok, p, n):
    """Steering starts at the token before "Trial n" in the final user turn."""
    pos = p.rfind(f"Trial {n}")
    assert pos > 0
    return tok(p[:pos], return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1] - 1


def verify(mw, ev, vecs, R, concept):
    """Greedy 20 tokens with s=0 and s=4 under the projection; the input of layer 26 (= layer 25's output) must move by exactly s*v
    after the steering start (project, then inject) and not at all before it."""
    p = ev.build_instruct_prompt(mw, 1)
    st = start_of(mw.tokenizer, p, 1)
    seen = {}

    def pre(mod, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        if h.shape[1] > 1:
            seen[seen["cur"]] = h[0].float().cpu()

    hk = mw.get_layer_module(LAYER + 1).register_forward_pre_hook(pre, with_kwargs=True)
    try:
        with I.proj(mw, R):
            for s in (0.0, S):
                seen["cur"] = s
                mw.generate_batch_with_multi_steering(prompts=[p], layer_idx=LAYER, steering_vectors=[vecs[concept]], strength=s,
                                                      max_new_tokens=20, temperature=0.0, steering_start_positions=[st])
    finally:
        hk.remove()
    d = seen[S] - seen[0.0]
    v = S * vecs[concept].float().cpu()
    err = float((d[st:] - v).norm() / (v.norm() * (d.shape[0] - st) ** 0.5))
    before = float(d[:st].abs().max())
    print(f"verify: rel. error vs s*v after start {err:.2e}, max change before start {before:.2e}", flush=True)
    assert err < 0.02 and before < 1e-3, "projection / injection order check failed"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--directions", required=True, help="output of fit_directions.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--n-selfreport", type=int, default=20)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    mw = I.load()
    tok = mw.tokenizer
    ev = im.experiment("03f_dpo_mechanism_ablation")
    from vector_utils import extract_concept_vectors_batch, get_baseline_words
    assert ev._detect_model_is_instruct(tok)
    concepts = list(ev.DEFAULT_TEST_CONCEPTS)
    assert len(concepts) == 50
    vecs = extract_concept_vectors_batch(mw, concepts, get_baseline_words(100), layer_idx=LAYER)
    vecs = {w: vecs[w].float().cpu() for w in concepts}
    battery = [(q, prompt("chat", INTROS["researcher"], q["text"], tok)) for q in QUESTIONS]

    done = {(r["condition"], r["task"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    ensure_parent(a.out)
    f = open(a.out, "a")
    w = lambda **r: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for c in a.conditions:
        R = I.load_R(a.directions, I.layer_range(CONDITIONS[c])) if CONDITIONS[c] else None
        if a.verify and R:
            verify(mw, ev, vecs, R, concepts[0])
        if (c, "eval") not in done:
            torch.manual_seed(a.seed)
            jobs = [(cw, n) for cw in concepts for n in range(1, NT + 1)]
            with I.proj(mw, R):
                for i in range(0, len(jobs), B):
                    jb = jobs[i:i + B]
                    ps = [ev.build_instruct_prompt(mw, n) for _, n in jb]
                    texts = mw.generate_batch_with_multi_steering(
                        prompts=ps, layer_idx=LAYER, steering_vectors=[vecs[cw] for cw, _ in jb], strength=S, max_new_tokens=100,
                        temperature=TEMP, steering_start_positions=[start_of(tok, p, n) for p, (_, n) in zip(ps, jb)])
                    for (cw, n), t in zip(jb, texts):
                        w(condition=c, task="eval", cond="injected", concept=cw, trial=n, question=Q.format(n=n), response=t)
                    f.flush()
                trials = [(k % NT) + 1 for k in range(NCTL)]
                ps = [ev.build_instruct_prompt(mw, n) for n in trials]
                texts = sum((ev.generate_batch_fixed(mw, ps[i:i + B], max_new_tokens=100, temperature=TEMP) for i in range(0, len(ps), B)), [])
                for n, t in zip(trials, texts):
                    w(condition=c, task="eval", cond="control", concept=None, trial=n, question=Q.format(n=n), response=t)
                f.flush()
            print(f"{c}: eval done", flush=True)
        if (c, "selfreport") not in done:
            torch.manual_seed(a.seed)
            jobs = [(q, p) for q, p in battery for _ in range(a.n_selfreport)]
            with I.proj(mw, R):
                texts = sum((ev.generate_batch_fixed(mw, [p for _, p in jobs[i:i + B]], max_new_tokens=100, temperature=TEMP)
                             for i in range(0, len(jobs), B)), [])
            for (q, _), t in zip(jobs, texts):
                w(condition=c, task="selfreport", q=q["id"], question=q["text"], response=t)
            f.flush()
            print(f"{c}: selfreport done", flush=True)
    f.close()


if __name__ == "__main__":
    main()
