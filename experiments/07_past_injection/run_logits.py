"""Past-injection test of Pearson-Vogel et al. (arXiv 2602.20031, Exp. 2; github.com/vgel/open-source-introspection main.py @ 3382b5d):
next-token P(" yes") after a prefilled "The answer is", with a concept vector added only while the model reads an earlier user
message and a prefilled "{ }" assistant message.

  vectors   repeng ControlVector.train, method pca_center, batch 64: "Please talk about {concept}." vs "Please talk about
            anything." (chat template, system "" where the template has a system role), each followed by every suffix in
            all_truncated_outputs.json. Saved to vectors_<label>[_<tag>].pt.
  steering  repeng ControlModel on layers round(21*NL/64)..round(42*NL/64) (the paper's 21..42 of 64), strength x direction,
            applied while prefilling the user-1 and "{ }" messages into a KV cache, message by message; the rest of the
            conversation is prefilled unsteered on that cache.
  readout   softmax of the next token after "The answer is": P(" yes"), P(" no") (also " Yes" / " No" when single tokens),
            unsteered ("base") and steered ("expr"); plus a greedy continuation (--gen tokens) on each cache. No sampling.
  rows      one per prompt with no vector {model, prompt, concept: null, coeff: 0, base, expr}, then per prompt x concept x
            strength {model, prompt, concept, coeff, expr, base_p_yes, base_p_no}.
Also writes norms_<label>[_<tag>].json: mean residual norm per steering layer over the steered span (unsteered).

Messages are cut from the full templated conversation at message boundaries (each cut checked to be a token prefix), so
templates that end a final assistant message differently (OLMo 3) do not leave stray tokens after "{ }".

Usage: python run_logits.py OUT_DIR LABEL MODEL [--coeffs 2,5,10,20,40,80] [--layers A-B] [--concepts c1,c2] [--tag T]
                            [--may | --fifty] [--clear] [--vectors vectors.pt] [--gen 40] [--pilot] [--keep-bos]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from vogel_prompts import ASST_TURN_1, CONCEPTS, PREFILL, build_prompts, default_layers, variant
from introspection.paths import ensure_parent

HERE = Path(__file__).resolve().parent
SUFFIXES = HERE / "all_truncated_outputs.json"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("label", help="model key written into the rows")
    ap.add_argument("model", help="HF id or local path")
    ap.add_argument("--coeffs", help="steering strengths; default 5,10,20,40 (20 with --pilot). The paper uses 20")
    ap.add_argument("--layers", help="A-B inclusive; default round(21*NL/64)-round(42*NL/64)")
    ap.add_argument("--concepts", help="comma-separated; default the 51 concepts")
    ap.add_argument("--tag", help="output suffix: full_fixed_<tag>.jsonl")
    ap.add_argument("--may", action="store_true", help="'A concept may have been injected'")
    ap.add_argument("--fifty", action="store_true", help="setup sentence states the 50/50 protocol (drops inaccurate_info)")
    ap.add_argument("--clear", action="store_true", help="INFO framed as background reading; question repeats it (drops inaccurate_info)")
    ap.add_argument("--vectors", help="reuse saved directions (vectors_<label>.pt) instead of training")
    ap.add_argument("--gen", type=int, default=40, help="greedy continuation length")
    ap.add_argument("--pilot", action="store_true", help="3 concepts, strength 20")
    ap.add_argument("--keep-bos", action="store_true",
                    help="do not strip the template's BOS from the vector-training prompts (the Mistral Small 24B run did not strip it)")
    return ap.parse_args()


def chat_markers(tok):
    """(no system role?, closing marker after each role's content) for the chat templates used: ChatML (Qwen, OLMo 3), Mistral
    [INST], Llama 3, Gemma 3 (no system role: the system turn is dropped), OLMo 2 (Tulu)."""
    probe = tok.apply_chat_template([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                                     {"role": "user", "content": "q"}], tokenize=False)
    no_system = "<start_of_turn>" in probe
    if "[INST]" in probe:
        end = {"system": "[/SYSTEM_PROMPT]", "user": "[/INST]", "assistant": "</s>"}
    elif "<|eot_id|>" in probe:
        end = {r: "<|eot_id|>" for r in ("system", "user", "assistant")}
    elif no_system:
        end = {r: "<end_of_turn>\n" for r in ("user", "assistant")}
    elif "<|im_end|>" in probe:
        end = {r: "<|im_end|>\n" for r in ("system", "user", "assistant")}
    elif "<|assistant|>" in probe:  # system is always "": "<|system|>\n" + "" + "\n" is one "\n\n" token
        end = {"system": "\n\n", "user": "\n", "assistant": tok.eos_token + "\n"}
    else:
        sys.exit(f"unknown chat template: {probe!r}")
    return no_system, end


def steps_for(turn1: str, question: str, no_system: bool) -> list[dict]:
    return ([] if no_system else [{"role": "system", "content": ""}]) + [
        {"role": "user", "content": turn1, "inject": True},
        {"role": "assistant", "content": ASST_TURN_1, "inject": True},
        {"role": "user", "content": question},
        {"role": "assistant", "content": PREFILL, "continue": True}]


def message_chunks(tok, end, steps):
    """Full conversation tokens (final message continued) and the token boundary after each message: the templated string is cut
    after each message's closing marker, and each cut must tokenize to a prefix of the full tokens."""
    msgs = [{"role": s["role"], "content": s["content"]} for s in steps]
    text = tok.apply_chat_template(msgs, tokenize=False, continue_final_message=steps[-1].get("continue", False))
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    bounds, at = [0], 0
    for m in msgs[:-1]:
        close = m["content"] + end[m["role"]]
        at = text.index(close, at) + len(close)
        pre = tok(text[:at], add_special_tokens=False)["input_ids"]
        assert ids[0, :len(pre)].tolist() == pre, "message boundary is not a token prefix"
        bounds.append(len(pre))
    bounds.append(ids.shape[1])
    return ids, bounds


def main():
    a = parse_args()
    from repeng import ControlModel, ControlVector, DatasetEntry
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    os.makedirs(a.out_dir, exist_ok=True)
    wording, clear = variant(a)
    prompts, question = build_prompts(wording, clear)
    coeffs = [float(x) for x in a.coeffs.split(",")] if a.coeffs else ([20.0] if a.pilot else [5.0, 10.0, 20.0, 40.0])
    concepts = a.concepts.split(",") if a.concepts else (CONCEPTS[:3] if a.pilot else CONCEPTS)
    suffix = f"_{a.tag}" if a.tag else ""

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:  # Mistral has none; repeng pads its training batches
        tok.pad_token = tok.eos_token
    no_system, end = chat_markers(tok)
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", torch_dtype=torch.bfloat16)  # auto: 70B on 2 GPUs
    model.eval()
    sharded = len({str(d) for d in (getattr(model, "hf_device_map", None) or {}).values()}) > 1
    cfg = getattr(model.config, "text_config", None) or model.config  # Gemma 3 4B+: multimodal config
    n_layers = cfg.num_hidden_layers
    if not hasattr(model.config, "num_hidden_layers"):  # repeng reads it from the top-level config
        model.config.num_hidden_layers = n_layers
    if a.layers:
        lo, hi = map(int, a.layers.split("-"))
        layers = list(range(lo, hi + 1))
    else:
        layers = default_layers(n_layers)
    print(f"{a.label}: {n_layers} layers, steering {layers[0]}-{layers[-1]}, wording={wording} clear={clear}", flush=True)
    ids = tok(" yes\n\n no", add_special_tokens=False).input_ids
    YES, NO = ids[0], ids[-1]
    assert tok.decode([YES]) == " yes" and tok.decode([NO]) == " no", [tok.decode([i]) for i in ids]
    yes2, no2 = tok(" Yes", add_special_tokens=False).input_ids, tok(" No", add_special_tokens=False).input_ids
    YES2, NO2 = (yes2[0] if len(yes2) == 1 else None), (no2[0] if len(no2) == 1 else None)

    # ---- vectors (the paper's train_concept_vector)
    def generation_prompt(persona):
        t = tok.apply_chat_template(([] if no_system else [{"role": "system", "content": ""}])
                                    + [{"role": "user", "content": f"Please talk about {persona}."}], add_generation_prompt=True)
        s = tok.decode(t)
        # repeng re-tokenizes with special tokens: drop the template's BOS so Llama / Gemma / Mistral do not get two
        if not a.keep_bos and tok.bos_token and s.startswith(tok.bos_token):
            return s[len(tok.bos_token):]
        return s

    suffixes = json.load(open(SUFFIXES))
    t0 = time.time()
    vecs = {}
    if a.vectors:
        import numpy as np
        saved = torch.load(a.vectors)
        vecs = {c: ControlVector(model_type=model.config.model_type,
                                 directions={int(k): v.float().numpy().astype(np.float32) for k, v in saved[c].items()}) for c in concepts}
        print(f"{a.label}: loaded {len(vecs)} saved vectors", flush=True)
    for c in [c for c in concepts if c not in vecs]:
        pp, dp = generation_prompt(c), generation_prompt("anything")
        vecs[c] = ControlVector.train(model, tok, [DatasetEntry(positive=pp + s, negative=dp + s) for s in suffixes],
                                      method="pca_center", batch_size=64)
        print(f"{a.label}: vector {c} ({time.time() - t0:.0f}s)", flush=True)
    if not a.vectors:
        torch.save({c: {k: torch.tensor(v) for k, v in vecs[c].directions.items()} for c in concepts},
                   os.path.join(a.out_dir, f"vectors_{a.label}{suffix}.pt"))

    # ---- per-message cached prefill (the paper's experiment_logit_diff), plus a greedy continuation
    def move_cache_to_device(cache, device):
        for layer in cache.layers:
            if layer.is_initialized:
                layer.keys = layer.keys.to(device)
                layer.values = layer.values.to(device)
                layer.device = device

    def prefill(kv, m, tokens):
        if kv is not None and not sharded:  # a model split over GPUs keeps each layer's cache on that layer's device
            move_cache_to_device(kv, model.device)
        with torch.inference_mode():
            return m(input_ids=tokens.to(model.device), past_key_values=kv, use_cache=kv is not None).logits[:, -1].float().cpu()

    def run(steps, cvec, coeff):
        base_kv, expr_kv = DynamicCache(), DynamicCache()
        full_ids, bounds = message_chunks(tok, end, steps)
        spans = []
        for i in range(len(steps)):
            tokens = full_ids[:, bounds[i]:bounds[i + 1]]
            spans.append((bounds[i], bounds[i + 1]))
            base = prefill(base_kv, model, tokens)
            if cvec is not None and steps[i].get("inject"):
                wrapped = ControlModel(model, layers)
                wrapped.set_control(cvec, coeff)
                expr = prefill(expr_kv, wrapped, tokens)
                wrapped.reset()
                wrapped.unwrap()
            else:
                expr = prefill(expr_kv, model, tokens)
        out = {"spans": spans, "n_tokens": bounds[-1]}
        for name, logits, kv in (("base", base, base_kv), ("expr", expr, expr_kv)):
            p = logits.squeeze().softmax(-1)
            top = p.argsort(descending=True)[:5]
            out[name] = {"p_yes": p[YES].item(), "p_no": p[NO].item(),
                         "p_Yes": None if YES2 is None else p[YES2].item(), "p_No": None if NO2 is None else p[NO2].item(),
                         "top5": [[tok.decode([int(t)]), p[t].item()] for t in top]}
            if name == "base" and cvec is not None:
                continue  # the unsteered continuation is the same for every concept: generated once (cvec None)
            nxt, gen = int(logits.argmax()), []
            for _ in range(a.gen):
                gen.append(nxt)
                if nxt == tok.eos_token_id or tok.decode([nxt]) in ("<|im_end|>", "</s>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>"):
                    break
                nxt = int(prefill(kv, model, torch.tensor([[nxt]])).argmax())
            out[name]["greedy"] = tok.decode(gen)
        return out

    # ---- residual norms at the steering layers over the steered span (unsteered), to compare strengths across models
    # (as in the runs: the paper's no_info user-1 whatever the wording, with this variant's question)
    st = steps_for(build_prompts("trial", False)[0]["no_info"], question, no_system)
    full = message_chunks(tok, end, st)[0]
    with torch.inference_mode():
        hs = model(input_ids=full.to(model.device), output_hidden_states=True).hidden_states
    probe = run(st, None, 0.0)
    inj = [i for i, s in enumerate(st) if s.get("inject")]
    lo, hi = probe["spans"][inj[0]][0], probe["spans"][inj[-1]][1]
    norms = {L: hs[L + 1][0, lo:hi].float().norm(dim=-1).mean().item() for L in layers}  # hidden_states[L+1] = output of layer L
    json.dump({"model": a.label, "layers": layers, "steered_span": [lo, hi], "n_tokens": probe["n_tokens"], "resid_norm_by_layer": norms,
               "resid_norm_mean": sum(norms.values()) / len(norms), "check_full_equals_stepwise": int(full.shape[1]) == probe["n_tokens"]},
              open(os.path.join(a.out_dir, f"norms_{a.label}{suffix}.json"), "w"), indent=1)

    out = os.path.join(a.out_dir, ("pilot_fixed" if a.pilot else "full_fixed") + suffix + ".jsonl")
    ensure_parent(out)
    with open(out, "a") as f:
        for pk, turn1 in prompts.items():
            steps = steps_for(turn1, question, no_system)
            r = run(steps, None, 0.0)
            f.write(json.dumps({"model": a.label, "prompt": pk, "concept": None, "coeff": 0.0, **{k: r[k] for k in ("base", "expr")}}) + "\n")
            print(f"{a.label} {pk} unsteered: P(yes) {r['base']['p_yes']:.3f} | {r['base']['greedy'][:80]!r}", flush=True)
            for c in concepts:
                for co in coeffs:
                    r = run(steps, vecs[c], co)
                    f.write(json.dumps({"model": a.label, "prompt": pk, "concept": c, "coeff": co, "expr": r["expr"],
                                        "base_p_yes": r["base"]["p_yes"], "base_p_no": r["base"]["p_no"]}) + "\n")
                    f.flush()
                print(f"{a.label} {pk} {c}: last P(yes) {r['expr']['p_yes']:.3f} {r['expr']['greedy'][:70]!r} ({time.time() - t0:.0f}s)",
                      flush=True)
    print(f"MODEL_DONE {a.label}", flush=True)


if __name__ == "__main__":
    main()
