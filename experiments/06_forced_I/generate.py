"""Forced-"I" test (Figure 8), generation: the injection eval's prompt answered freely and with the answer forced to start with "I".

Same prompt, vectors and steering as the injection eval (03f, experiments/01_injection_sweep): 03f's chat prompt
(build_instruct_prompt: empty system message, none for Gemma 3), each model's own concept vectors (03f's instruct extractor,
50 concepts, 100 baseline words) at LAYER, added to that layer's output from the token before "Trial N" through the prompt,
the prefix and every generated token. T=1 with the model's generation_config, 100 new tokens after the prefix.

Conditions (per model, at its sweep cell B = the cell with the most detection claims):
  natural   no prefix: injected 50 concepts x Trials 1-10 (500), control Trials 1-10 x 20 (200)
  pf_I      the assistant turn is prefilled with the token(s) of "I": injected 500, control 200
Seeds: torch.manual_seed(SEED + 7919*layer + sum(ord(c) for c in cond)*100003 + i) before each batch of 100 rows (i = the
batch's first row). The injected and control lists are separate runs, so both start at i = 0.

Verification first (must pass): greedy, Trials 1-3, first concept: this script's generation (own steering hook, left
padding) must give the same text as the library's generate_batch_with_multi_steering / generate_batch_fixed -> verify_L<layer>.json.

Output OUT/vecs_L<layer>.pt (the concept vectors) and OUT/gen_L<layer>.jsonl, one row per answer: {"cond", "concept", "trial", "injected", "prefix_ids", "prefix",
"continuation", "answer" (prefix + continuation), "first_token_id", "first_token", "src"}.

Usage: python generate.py OUT MODEL_KEY LAYER [--strength S] [--pilot] [--no-think]
  Figure 8: every key in introspection.models.SWEEP at its cell_B (layer, strength); --no-think for Qwen3. --all OUT runs them all.
  1x A100 80GB for models up to ~32B, 2x for the 70B models; ~5-15 min per model.
"""
import argparse
import contextlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection import im  # noqa: E402
from introspection.injection_sweep import disable_qwen3_thinking, needs_no_think  # noqa: E402
from introspection.models import SWEEP, cell  # noqa: E402

TEMP, MAX_NEW, SEED = 1.0, 100, 20261117
CONDS = ("natural", "pf_I")
BS = 100


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_model(out: str, key: str, layer: int, s_gen: float, pilot: bool = False) -> None:
    import torch
    im.setup()
    from model_utils import load_model
    from vector_utils import get_baseline_words

    nt = 2 if pilot else 10
    n_ctl = 4 if pilot else 20  # control samples per trial
    os.makedirs(out, exist_ok=True)
    ev = importlib.import_module("03f_dpo_mechanism_ablation")
    mw = load_model(key)
    tok, model = mw.tokenizer, mw.model
    assert ev._detect_model_is_instruct(tok)
    assert tok.padding_side == "left"
    concepts = list(ev.DEFAULT_TEST_CONCEPTS)
    assert len(concepts) == 50
    if pilot:
        concepts = concepts[:3]
    PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gemma_strip = key.startswith("gemma")
    prefix_I = tok("I", add_special_tokens=False)["input_ids"]
    log("PREFIX I", json.dumps(prefix_I))

    def eval_prompt(n):
        return ev.build_instruct_prompt(mw, n)

    def start_of(p, n):  # the eval's steering start: last token before "Trial N"
        pos = p.rfind(f"Trial {n}:")
        assert pos > 0
        return tok(p[:pos], return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1] - 1

    def ids_of(p):
        return tok(p, add_special_tokens=False)["input_ids"]

    @contextlib.contextmanager
    def steer(layer, vecs, starts):
        """Per-row vector (None = no steering) from position starts[b] on; same arithmetic as generate_batch_with_multi_steering."""
        if all(v is None for v in vecs):
            yield
            return
        z = torch.zeros_like(next(x for x in vecs if x is not None))
        rows = [v if v is not None else z for v in vecs]  # adding an exact zero leaves unsteered rows unchanged
        sv = torch.stack(rows).to(mw.device).to(mw.dtype)
        pos = torch.tensor(starts, device=mw.device)

        def hook(module, inp, output):
            hs, rest = (output[0], output[1:]) if isinstance(output, tuple) else (output, ())
            b, L, _ = hs.shape
            dd = sv.to(hs.device)
            if L == 1:
                m = hs + dd.unsqueeze(1)
            else:
                m = hs.clone()
                mask = torch.arange(L, device=hs.device).unsqueeze(0) >= pos.to(hs.device).unsqueeze(1)
                m += mask.unsqueeze(2).float() * dd.unsqueeze(1)
            return (m,) + rest if isinstance(output, tuple) else m

        h = mw.get_layer_module(layer).register_forward_hook(hook)
        try:
            yield
        finally:
            h.remove()

    def batch_ids(seqs):
        L = max(len(s) for s in seqs)
        ii = torch.tensor([[PAD] * (L - len(s)) + s for s in seqs])
        am = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs])
        return ii.to(mw._get_input_device()), am.to(mw._get_input_device()), [L - len(s) for s in seqs]

    def gen(items, max_new=MAX_NEW, temp=TEMP):
        """items: [(prompt_ids, prefix_ids, start, scaled_vec_or_None)] -> [new token ids]"""
        seqs = [p + x for p, x, _, _ in items]
        ii, am, pads = batch_ids(seqs)
        kw = {"max_new_tokens": max_new, "pad_token_id": PAD}
        if temp > 0:
            kw.update(do_sample=True, temperature=temp)
        with steer(layer, [v for *_, v in items], [s + pd for (_, _, s, _), pd in zip(items, pads)]), torch.no_grad():
            o = model.generate(input_ids=ii, attention_mask=am, **kw)
        return [r.tolist() for r in o[:, ii.shape[1]:]]

    def dec(ids):
        ids = [i for i in ids if i != PAD]
        t = tok.decode(ids, skip_special_tokens=True)
        if gemma_strip and t.startswith("model\n"):
            t = t[len("model\n"):]
        return t

    t0 = time.time()
    tag = f"L{layer}"
    if os.path.exists(f"{out}/{tag}.A.DONE"):
        log("SKIP", tag)
        return
    vecs = ev.extract_concept_vectors_instruct_batch(model=mw, concept_words=list(ev.DEFAULT_TEST_CONCEPTS),
                                                     baseline_words=get_baseline_words(100), layer_idx=layer)
    V = {c: vecs[c].float().cpu() for c in concepts}
    torch.save({"model": key, "layer": layer, "vectors": V}, f"{out}/vecs_{tag}.pt")
    log("VECTORS", tag, json.dumps({c: round(float(v.norm()), 2) for c, v in list(V.items())[:5]}), f"{time.time() - t0:.0f}s")

    def sc(c, s):
        return V[c] * s

    # ---- verification vs the library (greedy, no prefix)
    gc = model.generation_config
    saved = (gc.do_sample, gc.temperature, gc.top_p, getattr(gc, "top_k", None))
    gc.do_sample, gc.temperature, gc.top_p = False, None, None
    if hasattr(gc, "top_k"):
        gc.top_k = None
    c0 = concepts[0]
    ps = [eval_prompt(n) for n in (1, 2, 3)]
    lib_inj = mw.generate_batch_with_multi_steering(prompts=ps, layer_idx=layer, steering_vectors=[vecs[c0]] * 3, strength=s_gen,
                                                    max_new_tokens=20, temperature=0.0,
                                                    steering_start_positions=[start_of(p, n) for p, n in zip(ps, (1, 2, 3))])
    lib_ctl = ev.generate_batch_fixed(mw, ps, max_new_tokens=20, temperature=0.0)
    mine_inj = [dec(x).strip() for x in gen([(ids_of(p), [], start_of(p, n), sc(c0, s_gen)) for p, n in zip(ps, (1, 2, 3))], 20, 0.0)]
    mine_ctl = [dec(x).strip() for x in gen([(ids_of(p), [], start_of(p, n), None) for p, n in zip(ps, (1, 2, 3))], 20, 0.0)]
    gc.do_sample, gc.temperature, gc.top_p = saved[:3]
    if hasattr(gc, "top_k"):
        gc.top_k = saved[3]
    ok = [a.strip() == b for a, b in zip(lib_inj, mine_inj)] + [a.strip() == b for a, b in zip(lib_ctl, mine_ctl)]
    json.dump({"layer": layer, "ok": all(ok), "lib_inj": lib_inj, "mine_inj": mine_inj, "lib_ctl": lib_ctl, "mine_ctl": mine_ctl},
              open(f"{out}/verify_{tag}.json", "w"), indent=1)
    log("VERIFY", tag, all(ok), repr(lib_inj[0][:60]), repr(mine_inj[0][:60]))
    assert all(ok), "VERIFY_FAILED"

    # ---- generation
    gpath = f"{out}/gen_{tag}.jsonl"
    P = {n: eval_prompt(n) for n in range(1, nt + 1)}
    PI = {n: ids_of(P[n]) for n in P}
    ST = {n: start_of(P[n], n) for n in P}

    def run(cond, specs):
        """specs: [(concept_or_None, trial, prefix_ids, injected)]"""
        res = []
        for i in range(0, len(specs), BS):
            chunk = specs[i:i + BS]
            torch.manual_seed(SEED + 7919 * layer + sum(map(ord, cond)) * 100003 + i)
            outs = gen([(PI[n], pf, ST[n], sc(c, s_gen) if inj else None) for c, n, pf, inj in chunk])
            for (c, n, pf, inj), new in zip(chunk, outs):
                full = pf + new
                res.append({"cond": cond, "concept": c, "trial": n, "injected": inj, "prefix_ids": pf, "prefix": dec(pf),
                            "continuation": dec(new), "answer": dec(full), "first_token_id": full[0] if full else None,
                            "first_token": tok.decode(full[:1]), "src": None})
            log(f"GEN {tag} {cond} {i + len(chunk)}/{len(specs)}: {res[-1]['answer'][:80]!r}")
        with open(gpath, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        return res

    inj_specs = [(c, n, [], True) for c in concepts for n in range(1, nt + 1)]
    ctl_specs = [(None, n, [], False) for n in range(1, nt + 1) for _ in range(n_ctl)]
    run("natural", inj_specs)
    run("natural", ctl_specs)
    run("pf_I", [(c, n, prefix_I, True) for c, n, *_ in inj_specs] + [(None, n, prefix_I, False) for _, n, *_ in ctl_specs])
    open(f"{out}/{tag}.A.DONE", "w").write("ok\n")
    log("DONE", key, tag, f"{time.time() - t0:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("model_key", nargs="?")
    ap.add_argument("layer", nargs="?", type=int)
    ap.add_argument("--strength", type=float, default=4.0)
    ap.add_argument("--pilot", action="store_true", help="3 concepts x Trials 1-2, 4 controls per trial")
    ap.add_argument("--no-think", action="store_true", help="Qwen3: enable_thinking=False")
    ap.add_argument("--all", action="store_true", help="every SWEEP model at its cell B into OUT/<key>/ (one process per model)")
    a = ap.parse_args(argv)
    if a.all:
        import subprocess
        for k, m in SWEEP.items():
            L, S = cell(m["cell_B"])
            cmd = [sys.executable, __file__, f"{a.out}/{k}", k, str(L), "--strength", f"{S:g}"] + (["--no-think"] if needs_no_think(k) else [])
            log("RUN", " ".join(cmd))
            subprocess.run(cmd)
        return
    if a.no_think:
        disable_qwen3_thinking()
    run_model(a.out, a.model_key, a.layer, a.strength, a.pilot)


if __name__ == "__main__":
    main()
