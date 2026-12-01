"""Sampled answers for the past-injection test (the CLEAR rows of Figure 11). Same prompts, vectors and layers as run_logits.py,
but the answer after the "The answer is" prefill is sampled: T=1 (top_p 1, top_k 0), 100 new tokens, 10 samples per
prompt x concept x strength, and 100 unsteered (control) samples per prompt.

Vectors are the directions run_logits.py saved (vectors_<label>[_<tag>].pt: repeng pca_center, directions[L] added at layer L as
repeng's ControlModel does). Steering is a forward hook adding strength x direction to each steering layer's output on the user-1 +
"{ }" token span during the single full-prompt prefill; by causality this equals run_logits.py's per-message cached prefill.
Generation then runs unsteered on that cache. Check: the first-token P(" yes") of each row group is compared with run_logits.py's
cached-prefill P(" yes") (--ref) and the max / mean difference written to sample_check_<label><out>.json.

Rows: {model, prompt, concept (null = control), coeff, sample, p_yes, p_no, response ("The answer is" + sampled text)}

Usage: python run_samples.py OUT_DIR LABEL MODEL --vectors vectors.pt [--ref full_fixed_<tag>.jsonl] [--coeffs 10,20,40]
                             [--layers A-B] [--out samples.jsonl] [--may | --fifty] [--clear]
"""
import argparse
import json
import os
import time

import torch

from run_logits import chat_markers, message_chunks, steps_for
from vogel_prompts import build_prompts, default_layers, variant
from introspection.paths import ensure_parent

N_SAMPLES, N_CONTROL, MAX_NEW, BATCH, SEED = 10, 100, 100, 25, 20261022  # batch 25 fits the ~650-token info prompt of a 32B model on 80 GB


def decoder_layers(model):
    inner = model.model
    return inner.layers if hasattr(inner, "layers") else inner.language_model.layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("model")
    ap.add_argument("--vectors", help="default OUT_DIR/vectors_<label>.pt")
    ap.add_argument("--ref", help="run_logits.py output to check first-token P(yes) against; default OUT_DIR/full_fixed.jsonl")
    ap.add_argument("--coeffs", default="5,10,20,40")
    ap.add_argument("--layers", help="A-B inclusive; default round(21*NL/64)-round(42*NL/64)")
    ap.add_argument("--out", default="samples.jsonl")
    ap.add_argument("--may", action="store_true")
    ap.add_argument("--fifty", action="store_true")
    ap.add_argument("--clear", action="store_true")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts, question = build_prompts(*variant(a))
    coeffs = [float(x) for x in a.coeffs.split(",")]
    tok = AutoTokenizer.from_pretrained(a.model)
    no_system, end = chat_markers(tok)
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map="cuda:0", torch_dtype=torch.bfloat16)
    model.eval()
    n_layers = (getattr(model.config, "text_config", None) or model.config).num_hidden_layers
    if a.layers:
        lo, hi = map(int, a.layers.split("-"))
        layers = list(range(lo, hi + 1))
    else:
        layers = default_layers(n_layers)
    YES, NO = tok(" yes", add_special_tokens=False).input_ids[0], tok(" no", add_special_tokens=False).input_ids[0]
    V = torch.load(a.vectors or os.path.join(a.out_dir, f"vectors_{a.label}.pt"))
    concepts = list(V)
    D = {c: torch.stack([V[c][L].float() for L in layers]).to(model.device, torch.bfloat16) for c in concepts}  # [n_layers_steered, d]
    reference = {}
    ref_path = a.ref or os.path.join(a.out_dir, "full_fixed.jsonl")
    if os.path.exists(ref_path):
        for line in open(ref_path):
            r = json.loads(line)
            if r["concept"]:
                reference[(r["prompt"], r["concept"], r["coeff"])] = r["expr"]["p_yes"]
            else:
                reference[(r["prompt"], None, 0.0)] = r["base"]["p_yes"]

    # per-row steering: state["add"] = [B, n_layers_steered, d] (strength x direction), state["span"] = (a, b); prefill only
    state = {"add": None, "span": None}

    def make_hook(k):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if state["add"] is None or h.shape[1] == 1:
                return out
            s, e = state["span"]
            h = h.clone()
            h[:, s:e] += state["add"][:, k].unsqueeze(1)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook

    blocks = decoder_layers(model)
    for k, L in enumerate(layers):
        blocks[L].register_forward_hook(make_hook(k))
    out = os.path.join(a.out_dir, a.out)
    done = set()
    if os.path.exists(out):
        done = {(r["prompt"], r["concept"], r["coeff"]) for r in map(json.loads, open(out))}
    torch.manual_seed(SEED)
    t0 = time.time()
    checks = []
    ensure_parent(out)
    with open(out, "a") as f:
        for pk, turn1 in prompts.items():
            steps = steps_for(turn1, question, no_system)
            full, bounds = message_chunks(tok, end, steps)
            inj = [i for i, s in enumerate(steps) if s.get("inject")]
            state["span"] = (bounds[inj[0]], bounds[inj[-1] + 1])  # user-1 + "{ }" messages
            groups = [(None, 0.0, N_CONTROL)] + [(c, co, N_SAMPLES) for c in concepts for co in coeffs]
            rows = [(c, co, s) for c, co, n in groups if (pk, c, co) not in done for s in range(n)]
            for i in range(0, len(rows), BATCH):
                rb = rows[i:i + BATCH]
                state["add"] = torch.stack([torch.zeros_like(D[concepts[0]]) if c is None else co * D[c] for c, co, _ in rb])
                inp = full.repeat(len(rb), 1).to(model.device)
                with torch.inference_mode():
                    g = model.generate(inp, attention_mask=torch.ones_like(inp), do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                       max_new_tokens=MAX_NEW, output_scores=True, return_dict_in_generate=True,
                                       pad_token_id=tok.eos_token_id)
                state["add"] = None
                p0 = g.scores[0].float().softmax(-1)
                texts = tok.batch_decode(g.sequences[:, full.shape[1]:], skip_special_tokens=True)
                buf = {}
                for j, ((c, co, s), t) in enumerate(zip(rb, texts)):
                    buf.setdefault((c, co), []).append({"model": a.label, "prompt": pk, "concept": c, "coeff": co, "sample": s,
                                                        "p_yes": p0[j, YES].item(), "p_no": p0[j, NO].item(), "response": "The answer is" + t})
                for (c, co), rs in buf.items():
                    ref = reference.get((pk, c, co))
                    if ref is not None:
                        checks.append(abs(rs[0]["p_yes"] - ref))
                    for r in rs:
                        f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{a.label} {pk} batch {i // BATCH + 1}/{(len(rows) + BATCH - 1) // BATCH} ({time.time() - t0:.0f}s): "
                      f"max |P(yes) - cached-prefill P(yes)| so far {max(checks) if checks else 0:.4f}", flush=True)
    json.dump({"n_checked": len(checks), "max_abs_diff_p_yes": max(checks) if checks else None,
               "mean_abs_diff_p_yes": sum(checks) / len(checks) if checks else None},
              open(os.path.join(a.out_dir, f"sample_check_{a.label}{a.out.replace('.jsonl', '')}.json"), "w"), indent=1)
    print(f"SAMPLE_DONE {a.label}", flush=True)


if __name__ == "__main__":
    main()
