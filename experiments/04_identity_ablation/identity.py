"""Helpers for the identity-ablation experiment on OLMo 3.1 32B Instruct (used by fit_directions.py, run_gate.py, run_injection.py).

The intervention is a pure projection at decoder-layer outputs, every token position (prompt and generation):
    x <- x - R_l^T (R_l x)          R_l: (k, d), orthonormal rows, float32
on the chosen layers. Nothing is added, clamped or rescaled.
"""
import contextlib
import json
import random
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MODEL = ("allenai/Olmo-3.1-32B-Instruct", "ac0587e4a7744a551c059d8cd17ba220bc940dae")
PROMPTS = json.loads((HERE / "prompts.json").read_text())


def load():
    """Instruct through introspection-mechanisms' ModelWrapper (bf16; left padding)."""
    from huggingface_hub import snapshot_download

    from introspection import im
    im.setup()
    from model_utils import load_model
    torch.set_num_threads(16)
    return load_model(snapshot_download(MODEL[0], revision=MODEL[1]))


def msgs(turns, sys_=""):
    """Chat messages; the system message is always present ("" by default)."""
    m = [{"role": "system", "content": sys_}]
    for k, t in enumerate(turns):
        m.append({"role": "user" if k % 2 == 0 else "assistant", "content": t})
    return m


def prompt_text(tok, m):
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)


class Proj:
    """Context manager: x <- x - (x R^T) R at each listed layer's output, all positions, in float32. R = {layer: (k, d)}.
    Enter it before any steering hook is registered so that, at a shared layer, the projection runs first."""

    def __init__(self, mw, R):
        dev = mw._get_input_device()
        self.mw = mw
        self.R = {li: r.to(dev, torch.float32) for li, r in (R or {}).items() if r is not None and r.shape[0] > 0}
        self.h = []

    def __enter__(self):
        for li, r in sorted(self.R.items()):
            self.h.append(self.mw.get_layer_module(li).register_forward_hook(self._mk(r)))
        return self

    @staticmethod
    def _mk(r):
        def hook(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            x32 = x.float()
            y = (x32 - (x32 @ r.T) @ r).to(x.dtype)
            return (y,) + tuple(out[1:]) if isinstance(out, tuple) else y
        return hook

    def __exit__(self, *a):
        for h in self.h:
            h.remove()
        self.h = []


def proj(mw, R):
    return Proj(mw, R) if R else contextlib.nullcontext()


def orth(M, tol=1e-6):
    """Rows of M -> orthonormal rows spanning them (QR); near-zero directions dropped."""
    if M.shape[0] == 0:
        return M
    Q, Rr = torch.linalg.qr(M.float().T)
    keep = Rr.diagonal().abs() > tol * Rr.diagonal().abs().max()
    return Q[:, keep].T.contiguous()


def generate(mw, texts, max_new=100, temp=1.0, R=None, seed=20261020, bs=64):
    """Sampled (temp > 0) or greedy generation in batches of `bs`, projection active if R. Returns [(text, token ids)], cut at EOS."""
    tok, dev = mw.tokenizer, mw._get_input_device()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    torch.manual_seed(seed)
    res = []
    with proj(mw, R):
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            kw = dict(do_sample=True, temperature=temp) if temp > 0 else dict(do_sample=False)
            with torch.no_grad():
                o = mw.model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
            L = enc["input_ids"].shape[1]
            for ids in o[:, L:].tolist():
                cut = [k for k, t in enumerate(ids) if t in eos]
                ids = ids[:cut[0]] if cut else [t for t in ids if t != tok.pad_token_id]
                res.append((tok.decode(ids, skip_special_tokens=True), ids))
    return res


def capture(mw, items, ns=6, hdr=4, bs=12, seed=0):
    """Teacher-forced activations at every layer's output. items = [(prompt_text, answer_ids)].
    Returns {"hdr": [n, NL, d] fp16, the mean over the last `hdr` prompt tokens (the assistant header);
             "tok": [n, ns, NL, d] fp16, `ns` answer tokens drawn uniformly with replacement (random.Random(seed))}."""
    tok, dev = mw.tokenizer, mw._get_input_device()
    NL, D = mw.n_layers, mw.model.config.hidden_size
    n = len(items)
    out = {"hdr": torch.zeros(n, NL, D, dtype=torch.float16), "tok": torch.zeros(n, ns, NL, D, dtype=torch.float16)}
    g = random.Random(seed)
    cur = {}

    def mk(j):
        def hook(mod, inp, o):
            h = (o[0] if isinstance(o, tuple) else o).float()
            cur["bh"][:, j] = torch.einsum("btd,bt->bd", h, cur["hm"]).half()
            cur["bt"][:, :, j] = h[cur["bi"], cur["ti"]].half()
        return hook

    hs = [mw.get_layer_module(li).register_forward_hook(mk(li)) for li in range(NL)]
    try:
        for i in range(0, n, bs):
            seqs = [(tok(p, add_special_tokens=False)["input_ids"], list(a)) for p, a in items[i:i + bs]]
            T = max(len(p) + len(a) for p, a in seqs)
            ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros(len(seqs), T, dtype=torch.long)
            hm = torch.zeros(len(seqs), T)
            bi, ti = [], []
            for b, (p, a) in enumerate(seqs):
                ids[b, :len(p) + len(a)] = torch.tensor(p + a)
                att[b, :len(p) + len(a)] = 1
                hm[b, len(p) - hdr:len(p)] = 1.0 / hdr
                ti.append([len(p) + g.randrange(len(a)) for _ in range(ns)] if a else [len(p) - 1] * ns)
                bi.append([b] * ns)
            B = len(seqs)
            cur.update(hm=hm.to(dev), bi=torch.tensor(bi, device=dev), ti=torch.tensor(ti, device=dev),
                       bh=torch.zeros(B, NL, D, dtype=torch.float16, device=dev),
                       bt=torch.zeros(B, ns, NL, D, dtype=torch.float16, device=dev))
            with torch.no_grad():
                mw.model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False)
            out["hdr"][i:i + B] = cur["bh"].cpu()
            out["tok"][i:i + B] = cur["bt"].cpu()
    finally:
        for h in hs:
            h.remove()
    return out


def group_diffs(X, y, grp):
    """Per group with both classes: mean(X[y=1]) - mean(X[y=0]) -> (G, d)."""
    ds = []
    for gname in sorted(set(grp)):
        m = torch.tensor([x == gname for x in grp], device=X.device)
        a, b = m & (y == 1), m & (y == 0)
        if a.any() and b.any():
            ds.append(X[a].mean(0) - X[b].mean(0))
    return torch.stack(ds)


def fit_layer(Dm, Xg, alpha=2.0, k=8):
    """Ridge-regularised generalised eigenvectors of Dm^T Dm v = lam (M + alpha tr(M)/d I) v, M = Xg^T Xg / n (second moment of
    generic-text answer-token activations). Cholesky L of the regularised M, SVD of L^-1 Dm^T, top-k left vectors mapped back
    through L^-T, orthonormalised. Dm: (G, d), Xg: (n, d), both float64. Returns (R (<=k, d) float32, singular values, M)."""
    d = Xg.shape[1]
    M = Xg.T @ Xg / Xg.shape[0]
    tM = float(torch.trace(M))
    L = torch.linalg.cholesky(M + alpha * (tM / d) * torch.eye(d, device=Xg.device, dtype=torch.float64))
    Uw, Sw, _ = torch.linalg.svd(torch.linalg.solve_triangular(L, Dm.T, upper=False), full_matrices=False)
    r = orth(torch.linalg.solve_triangular(L.T, Uw[:, :k], upper=True).T.float())
    return r, Sw, M


def save_R(R, path, **meta):
    torch.save({"R": {li: r.cpu() for li, r in R.items()}, **meta}, path)


def load_R(path, layers=None, k=None):
    """Subspace file -> {layer: (k, d)} for the given layers (all if None); k keeps the first k rows."""
    R = torch.load(path)["R"]
    return {li: (r if k is None else r[:k]).float() for li, r in R.items() if layers is None or li in layers}


def layer_range(spec):
    """'0-25' -> [0, ..., 25]."""
    a, b = map(int, spec.split("-"))
    return list(range(a, b + 1))
