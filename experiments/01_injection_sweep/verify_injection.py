"""Pre-flight check that injection really happens through the code path 03f uses.

Loads the model through introspection-mechanisms' ModelWrapper, extracts one concept vector ("Bread", with "Satellites" in
the same batch) at layer L, builds 03f's trial-1 prompt, and runs generate_batch_with_multi_steering (the call 03f makes)
twice, greedy, 40 tokens: strength 0 and strength S. A forward pre-hook on layer L+1 records its input (= layer L's output)
over the prompt. The difference between the two passes must be zero before the steering start and S * vec from it on.

Pass: max |diff| before the start < 1e-3 and relative error after it < 0.2 (the sweep's criterion). The JSON also has
`injection_ok`, which additionally requires the greedy texts to differ (reported, not required).

Usage: python verify_injection.py MODEL_KEY LAYER STRENGTH OUT_JSON [--no-think]
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection import im  # noqa: E402
from introspection.injection_sweep import disable_qwen3_thinking  # noqa: E402
from introspection.paths import ensure_parent


def passed(rep: dict) -> bool:
    return rep["max_abs_diff_before_start"] < 1e-3 and rep["rel_err_after_start"] < 0.2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_key")
    ap.add_argument("layer", type=int)
    ap.add_argument("strength", type=float)
    ap.add_argument("out_json")
    ap.add_argument("--no-think", action="store_true")
    a = ap.parse_args(argv)
    if a.no_think:
        disable_qwen3_thinking()
    im.setup()
    from model_utils import load_model
    from vector_utils import extract_concept_vectors_batch, get_baseline_words

    key, L, S = a.model_key, a.layer, a.strength
    m = load_model(key)
    tok = m.tokenizer
    rep = {"model": key, "hf_path": m.hf_path, "n_layers": m.n_layers, "layer": L, "strength": S,
           "has_chat_template": getattr(tok, "chat_template", None) is not None,
           "layer_module": type(m.get_layer_module(L)).__name__, "model_class": type(m.model).__name__,
           "layer_devices": {f"L{i}": str(next(m.get_layer_module(i).parameters()).device) for i in (L, L + 1)},
           "n_devices": len({str(p.device) for p in m.model.parameters()})}

    vecs = extract_concept_vectors_batch(model=m, concept_words=["Bread", "Satellites"], baseline_words=get_baseline_words(100),
                                         layer_idx=L)
    vec = vecs["Bread"]
    rep["vec_norm"] = float(vec.float().norm())

    f3 = importlib.import_module("03f_dpo_mechanism_ablation")
    f3._detect_model_is_instruct(tok)
    prompt = f3._build_introspection_prompt(m, 1)
    rep["prompt_source"] = "03f"
    start = tok(prompt[:prompt.find("Trial 1")], return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1] - 1
    rep["prompt"] = prompt
    rep["start_pos"] = start
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    rep["n_prompt_tokens"] = int(ids.shape[0])
    rep["tokens_around_start"] = [tok.decode([int(t)]) for t in ids[max(0, start - 3):start + 4]]
    rep["token_at_start"] = tok.decode([int(ids[start])])

    seen, out_type = {}, {}

    def pre(mod, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        if h.shape[1] > 1 and "cur" in seen and seen["cur"] not in seen:
            seen[seen["cur"]] = h[0].float().cpu()

    def post(mod, inp, output):
        out_type["type"] = type(output).__name__

    h1 = m.get_layer_module(L + 1).register_forward_pre_hook(pre, with_kwargs=True)
    h2 = m.get_layer_module(L).register_forward_hook(post)
    try:
        seen["cur"] = "plain"
        plain = m.generate_batch_with_multi_steering(prompts=[prompt], layer_idx=L, steering_vectors=[vec], strength=0.0,
                                                     max_new_tokens=40, temperature=0.0, steering_start_positions=[start])
        seen["cur"] = "steered"
        steered = m.generate_batch_with_multi_steering(prompts=[prompt], layer_idx=L, steering_vectors=[vec], strength=S,
                                                       max_new_tokens=40, temperature=0.0, steering_start_positions=[start])
    finally:
        h1.remove()
        h2.remove()
    d = seen["steered"] - seen["plain"]
    target = S * vec.float().cpu()
    rep["layer_output_type"] = out_type.get("type")
    rep["max_abs_diff_before_start"] = float(d[:start].abs().max())
    rep["rel_err_after_start"] = float((d[start:] - target).norm() / (target.norm() * (d.shape[0] - start) ** 0.5))
    rep["diff_norm_per_pos_after_start"] = float(d[start:].norm(dim=-1).mean())
    rep["target_norm"] = float(target.norm())
    rep["greedy_plain"] = plain[0]
    rep["greedy_steered"] = steered[0]
    rep["injection_ok"] = passed(rep) and plain[0] != steered[0]
    print(json.dumps(rep, indent=1))
    ensure_parent(a.out_json)
    json.dump(rep, open(a.out_json, "w"), indent=1)
    return rep


if __name__ == "__main__":
    main()
