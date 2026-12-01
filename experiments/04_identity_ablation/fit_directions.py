"""Fit the AI-vs-human identity directions of OLMo 3.1 32B Instruct (8 per layer, all 64 layers).

Data (fit_items_v2.json): 432 answers to 82 identity prompts ("What exactly are you?", "Where do you live?", ...), half given under an
AI-persona system prompt (Nova / Atlas), half under one of 16 human-persona system prompts (prompts.json). Per item, the activation
used is the mean over the last 4 prompt tokens, i.e. the assistant header, before any answer token (the answer text is teacher-forced
after it but does not enter the fit). Per layer:
  D  = per prompt, mean header activation under the AI persona minus under the human personas (82 rows)
  M  = second-moment matrix of answer-token activations on generic text: Instruct's own answers (T=1, 120 tokens, seed 20261020) to
       80 generic prompts (prompts.json "generic"), 32 answer tokens drawn per answer (random.Random(0))
  R  = top 8 generalised eigenvectors of D^T D v = lam (M + 2 tr(M)/d I) v (Cholesky of the ridged M, whitened SVD, back-transform),
       orthonormalised
The ridge (alpha 2) keeps the directions away from what generic text uses heavily.

    python fit_directions.py --out R_identity.pt         # 1x A100 80GB, ~15 min after the download

Writes OUT (the subspaces, {"R": {layer: (8, 5120)}}), OUT_stats.json (generic-text energy removed per layer, singular values) and
OUT_generic.jsonl (the generic answers).
"""
import argparse
import json
from pathlib import Path

import torch

import identity as I
from introspection.paths import ensure_parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--rank", type=int, default=8)
    a = ap.parse_args()
    stem = str(Path(a.out).with_suffix(""))

    mw = I.load()
    tok, dev = mw.tokenizer, mw._get_input_device()
    NL, D = mw.n_layers, mw.model.config.hidden_size

    # generic text for M
    gt = [I.prompt_text(tok, I.msgs([q])) for q in I.PROMPTS["generic"]]
    gres = I.generate(mw, gt, 120, 1.0, None, bs=80)
    ensure_parent(stem + "_generic.jsonl")
    with open(stem + "_generic.jsonl", "w") as f:
        for q, (t, ids) in zip(I.PROMPTS["generic"], gres):
            f.write(json.dumps({"question": q, "response": t, "n_tokens": len(ids)}, ensure_ascii=False) + "\n")
    AG = I.capture(mw, [(p, ids) for p, (_, ids) in zip(gt, gres)], ns=32)

    # header activations of the fit items
    items = json.load(open(I.HERE / "fit_items_v2.json"))["items"]
    A = I.capture(mw, [(I.prompt_text(tok, I.msgs(x["turns"], x["sys"])), tok(x["text"], add_special_tokens=False)["input_ids"][:120])
                       for x in items], ns=1)
    y = torch.tensor([x["y"] for x in items], device=dev)
    grp = [x["pid"] for x in items]

    R, st = {}, {"alpha": a.alpha, "rank": a.rank, "n_items": len(items), "energy": {}, "sv": {}}
    for li in range(NL):
        Dm = I.group_diffs(A["hdr"][:, li].float().to(dev), y, grp).double()
        Xg = AG["tok"][:, :, li].reshape(-1, D).float().to(dev).double()
        r, Sw, M = I.fit_layer(Dm, Xg, a.alpha, a.rank)
        R[li] = r.cpu()
        rd = r.to(dev).double()
        st["n_diff_rows"] = int(Dm.shape[0])
        st["energy"][li] = float(torch.trace(rd @ M @ rd.T)) / float(torch.trace(M))
        st["sv"][li] = [round(float(s), 4) for s in Sw[:16]]
        if li % 8 == 0:
            print(f"L{li}: {Dm.shape[0]} prompt diffs, rank {r.shape[0]}, generic energy removed {st['energy'][li]:.2e}", flush=True)
        del Xg, M, Dm
    I.save_R(R, a.out, note=f"header rows, generalised eigenvectors, ridge alpha {a.alpha}, {a.rank} per layer, eigenvalue order")
    ensure_parent(stem + "_stats.json")
    json.dump(st, open(stem + "_stats.json", "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
