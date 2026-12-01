"""Build a chimeric ("grafted") checkpoint: a post-trained model up to the injection layer, its earlier-stage model after it.

    graft = POST's token embeddings + decoder layers 0..L      (the concept vector is added to layer L's output)
          + EARLY's decoder layers L+1..end + final norm + lm_head
    config, tokenizer, chat template and generation config come from POST.

EARLY is the model before the post-training step: the pretrained base for base -> Instruct/IT, or the SFT model for SFT -> DPO.
Any other tensors (Gemma 3's vision tower and multimodal projector, unused by text-only runs) come from POST.

Tied embeddings (Gemma 3): the checkpoints store no lm_head. The graft is untied: tie_word_embeddings=False at the top level and in
text_config (transformers reads the text config's flag), and an explicit lm_head = EARLY's embedding matrix.

The script refuses to finish unless
  - the two configs agree except for keys in ALLOWED_CONFIG_DIFFS (recorded in the graft's config under "graft"),
  - the vocabularies are identical (tokenizer.model byte-identical, vocab.json / merges.txt / tokenizer.json identical as bytes or as
    parsed JSON), except for two known, harmless differences: added-token "special" flags (Gemma 3 IT vs PT) and the names of 10
    unused added tokens at ids 100266-100275 (OLMo 3 Instruct vs Base),
  - both checkpoints have the same tensor names, shapes and dtypes, and every name maps to exactly one rule,
  - every tensor in the written files, re-read from disk, is torch.equal to its intended source tensor, each name exactly once.
It writes OUT/.verified (counts, layer ranges, config diffs) and prints the relative weight distance ||W_post - W_early|| / ||W_early||
per layer.

Subcommands:
  graft      python build_graft.py graft POST EARLY OUT_DIR LAST_POST_LAYER [--dtype bfloat16]
             (POST / EARLY: local model directories or Hugging Face ids, optionally id@revision)
  base-view  python build_graft.py base-view POST_DIR EARLY_DIR OUT_DIR
             EARLY's weights and config (symlinked) with POST's tokenizer, chat template and generation config, so the base model is
             evaluated with the post-trained chat template.

--dtype casts every tensor while copying (the released OLMo 3.1 SFT and DPO checkpoints are stored in fp32; their graft was built from
bf16 copies, which this reproduces).

Figure 4 grafts (POST / EARLY / L):
  OLMo SFT->DPO     allenai/Olmo-3.1-32B-Instruct-DPO / allenai/Olmo-3.1-32B-Instruct-SFT / 25   (--dtype bfloat16)
  OLMo Base->Inst   allenai/Olmo-3.1-32B-Instruct / allenai/Olmo-3-1125-32B / 25
  Gemma 3 27B       google/gemma-3-27b-it / google/gemma-3-27b-pt / 37
  Qwen 2.5 32B      Qwen/Qwen2.5-32B-Instruct / Qwen/Qwen2.5-32B / 38
"""
import argparse
import filecmp
import json
import os
import re
import shutil
from collections import Counter, defaultdict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FLUSH = 2_000_000_000  # bytes per output shard
COPY_FROM_POST = ["generation_config.json", "tokenizer_config.json", "tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt",
                  "special_tokens_map.json", "added_tokens.json", "chat_template.json", "chat_template.jinja",
                  "preprocessor_config.json", "processor_config.json"]
VIEW_FROM_POST = ["tokenizer_config.json", "tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt", "special_tokens_map.json",
                  "added_tokens.json", "chat_template.json", "chat_template.jinja", "generation_config.json"]
# Config keys that may differ between the two models (the graft uses POST's values):
#   Qwen2.5-32B: eos_token_id, max_position_embeddings (32768 vs 131072), max_window_layers (sliding window off in both),
#                rms_norm_eps (1e-6 vs 1e-5; residual mean squares are >> 1e-5);  OLMo 3: use_cache;  all: version / dtype fields.
ALLOWED_CONFIG_DIFFS = {"use_cache", "eos_token_id", "transformers_version", "torch_dtype", "dtype", "max_position_embeddings",
                        "max_window_layers", "rms_norm_eps"}
OLMO_RENAMED = range(100266, 100276)  # OLMo 3: added-token names that differ between Instruct and Base, unused by the eval prompts


def load_index(d):
    p = f"{d}/model.safetensors.index.json"
    if os.path.exists(p):
        return json.load(open(p))["weight_map"]
    with safe_open(f"{d}/model.safetensors", "pt") as fh:
        return {k: "model.safetensors" for k in fh.keys()}


def text_config(cfg):
    return cfg.get("text_config", cfg)


def check_configs(post, early):
    cp, ce = (json.load(open(f"{d}/config.json")) for d in (post, early))
    same = lambda x, y: x == y or {x, y} <= {None, False}  # an unset flag and False mean the same thing (e.g. use_mrope)
    diff = {k: [cp.get(k), ce.get(k)] for k in sorted(set(cp) | set(ce)) if not same(cp.get(k), ce.get(k))}
    bad = sorted(set(diff) - ALLOWED_CONFIG_DIFFS)
    assert not bad, f"configs differ beyond the allowed keys: {bad}"
    tp, te = text_config(cp), text_config(ce)
    if tp.get("model_type") == "qwen2":
        assert tp.get("use_sliding_window") is False and te.get("use_sliding_window") is False
    return cp, diff


def olmo_vocab_diff(post, early, f):
    """OLMo 3 only: vocab.json / tokenizer.json equal except token names at OLMO_RENAMED ids. Returns the differing ids, or None."""
    a, b = json.load(open(f"{post}/{f}")), json.load(open(f"{early}/{f}"))
    bad_added = set()
    if f == "tokenizer.json":
        if {k: v for k, v in a.items() if k not in ("added_tokens", "model")} != {k: v for k, v in b.items() if k not in ("added_tokens", "model")}:
            return None
        if {k: v for k, v in a["model"].items() if k != "vocab"} != {k: v for k, v in b["model"].items() if k != "vocab"}:
            return None
        ai, bi = {t["id"]: t for t in a["added_tokens"]}, {t["id"]: t for t in b["added_tokens"]}
        if set(ai) != set(bi) or any({**ai[i], "content": ""} != {**bi[i], "content": ""} for i in ai):
            return None
        bad_added = {i for i in ai if ai[i] != bi[i]}
        a, b = a["model"]["vocab"], b["model"]["vocab"]
    ia, ib = {v: k for k, v in a.items()}, {v: k for k, v in b.items()}
    if set(ia) != set(ib):
        return None
    diff = {i for i in ia if ia[i] != ib[i]} | bad_added
    return sorted(diff) if diff <= set(OLMO_RENAMED) else None


def special_flag_diff(post, early):
    """tokenizer.json equal except added tokens' "special" flags (Gemma 3 IT vs PT). Returns the differing tokens, or None."""
    a, b = (json.load(open(f"{d}/tokenizer.json")) for d in (post, early))
    if set(a) != set(b) or {k for k in a if a[k] != b[k]} - {"added_tokens"}:
        return None
    strip = lambda ts: [{k: v for k, v in t.items() if k != "special"} for t in ts]
    if a["model"] != b["model"] or strip(a["added_tokens"]) != strip(b["added_tokens"]):
        return None
    return [t["content"] for t, u in zip(a["added_tokens"], b["added_tokens"]) if t["special"] != u["special"]]


def check_tokenizers(post, early, model_type):
    same, allowed = [], {}
    if os.path.exists(f"{post}/tokenizer.model") or os.path.exists(f"{early}/tokenizer.model"):
        assert filecmp.cmp(f"{post}/tokenizer.model", f"{early}/tokenizer.model", shallow=False), "tokenizer.model differs"
        same.append("tokenizer.model")
    for f in ("vocab.json", "merges.txt", "tokenizer.json"):
        ep, ee = os.path.exists(f"{post}/{f}"), os.path.exists(f"{early}/{f}")
        assert ep == ee, f"{f} present in only one model"
        if not ep:
            continue
        if filecmp.cmp(f"{post}/{f}", f"{early}/{f}", shallow=False) or (
                f.endswith(".json") and json.load(open(f"{post}/{f}")) == json.load(open(f"{early}/{f}"))):
            same.append(f)
            continue
        if model_type == "olmo3" and f in ("vocab.json", "tokenizer.json") and (d := olmo_vocab_diff(post, early, f)) is not None:
            allowed[f] = {"renamed_added_token_ids": d}
            continue
        if f == "tokenizer.json" and (d := special_flag_diff(post, early)) is not None:
            allowed[f] = {"special_flag_diffs": d}
            continue
        raise AssertionError(f"{f} differs between the two models")
    assert {"tokenizer.json", "vocab.json", "tokenizer.model"} & (set(same) | set(allowed)), "no vocabulary file compared"
    return same, allowed


def graft(post, early, out, last, dtype=None):
    cfg_p, cfg_diff = check_configs(post, early)
    tc = text_config(cfg_p)
    n_layers = tc["num_hidden_layers"]
    assert 0 <= last < n_layers - 1, (last, n_layers)
    tok_same, tok_allowed = check_tokenizers(post, early, tc.get("model_type"))
    print(f"config diffs (allowed): {cfg_diff}; tokenizer identical: {tok_same}; allowed differences: {tok_allowed}; "
          f"{cfg_p['architectures']} hidden {tc['hidden_size']} layers {n_layers}", flush=True)

    wm = {"post": load_index(post), "early": load_index(early)}
    dirs = {"post": post, "early": early}
    assert set(wm["post"]) == set(wm["early"]), f"tensor names differ: {sorted(set(wm['post']) ^ set(wm['early']))[:5]}"
    emb = next(k for k in wm["post"] if k.endswith("embed_tokens.weight") and "vision" not in k)
    prefix = emb[: -len("embed_tokens.weight")]           # "model." or "language_model.model."
    norm = prefix + "norm.weight"
    lm = re.sub(r"model\.$", "", prefix) + "lm_head.weight"  # "lm_head.weight" or "language_model.lm_head.weight"
    layer_re = re.compile(re.escape(prefix) + r"layers\.(\d+)\.")
    tied = lm not in wm["post"]
    if tied:
        assert cfg_p.get("tie_word_embeddings", tc.get("tie_word_embeddings", True)) is not False, "no lm_head but config says untied"
    else:
        assert cfg_p.get("tie_word_embeddings") is not True and tc.get("tie_word_embeddings") is not True, "lm_head stored but config tied"

    def source(k):
        """-> (model, tensor name in that model)"""
        m = layer_re.match(k)
        if m:
            i = int(m.group(1))
            assert 0 <= i < n_layers, k
            return ("post" if i <= last else "early"), k
        if k == emb:
            return "post", k
        if k == norm:
            return "early", k
        if k == lm:
            return ("early", emb) if tied else ("early", k)  # untie: the output projection is EARLY's embedding matrix
        if k.startswith(("vision_tower.", "multi_modal_projector.")):
            return "post", k
        raise ValueError(f"no rule for tensor {k}")

    plan = {k: source(k) for k in sorted(wm["post"]) + ([lm] if tied else [])}
    handles = {}

    def get(which, k):
        f = f"{dirs[which]}/{wm[which][k]}"
        if f not in handles:
            handles[f] = safe_open(f, "pt")
        t = handles[f].get_tensor(k)
        return t.to(dtype) if dtype is not None else t

    os.makedirs(out, exist_ok=True)
    weight_map, buf, nbytes, part, total = {}, {}, 0, 0, 0
    sq_diff, sq_early = defaultdict(float), defaultdict(float)

    def flush():
        nonlocal buf, nbytes, part
        if buf:
            part += 1
            fn = f"model-{part:05d}.safetensors"
            save_file(buf, f"{out}/{fn}", metadata={"format": "pt"})
            weight_map.update({k: fn for k in buf})
            buf, nbytes = {}, 0

    for k, (s, sk) in plan.items():
        t, other = get(s, sk), get("early" if s == "post" else "post", sk)
        assert t.shape == other.shape and t.dtype == other.dtype, f"{k}: {t.shape}/{t.dtype} vs {other.shape}/{other.dtype}"
        if k != lm or not tied:
            a, b = (t, other) if s == "post" else (other, t)
            m = layer_re.match(k)
            g = f"layer{int(m.group(1)):02d}" if m else k
            sq_diff[g] += float((a.float() - b.float()).pow(2).sum()); sq_early[g] += float(b.float().pow(2).sum())
        buf[k] = t.clone().contiguous()  # clone: the untied lm_head must not share storage at save time
        nbytes += t.numel() * t.element_size(); total += t.numel() * t.element_size()
        if nbytes >= FLUSH:
            flush()
    flush()
    json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, open(f"{out}/model.safetensors.index.json", "w"), indent=1)
    cfg = json.loads(json.dumps(cfg_p))
    if tied:
        cfg["tie_word_embeddings"] = False
        if "text_config" in cfg:
            cfg["text_config"]["tie_word_embeddings"] = False
    if dtype is not None:
        name = str(dtype).replace("torch.", "")
        cfg["torch_dtype"] = name
        if "dtype" in cfg:
            cfg["dtype"] = name
    cfg["graft"] = {"post": post, "early": early, "last_post_layer": last, "config_from": "post", "config_diffs_post_vs_early": cfg_diff}
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
    for f in COPY_FROM_POST:
        if os.path.exists(f"{post}/{f}"):
            shutil.copy(f"{post}/{f}", f"{out}/{f}")
    print(f"wrote {part} shards, {total / 1e9:.1f} GB", flush=True)
    rel = {g: (sq_diff[g] / sq_early[g]) ** 0.5 for g in sq_diff if sq_early[g]}
    print("relative weight distance ||W_post - W_early|| / ||W_early||: " + json.dumps({g: round(v, 5) for g, v in rel.items()}), flush=True)

    # Verify the files as written.
    seen = Counter()
    for fn in sorted(set(weight_map.values())):
        with safe_open(f"{out}/{fn}", "pt") as fh:
            seen.update(fh.keys())
    assert set(seen) == set(plan) and all(c == 1 for c in seen.values()), "written names != planned names (or duplicates)"
    counts, same_both = Counter(), Counter()
    for k, (s, sk) in plan.items():
        with safe_open(f"{out}/{weight_map[k]}", "pt") as fh:
            t = fh.get_tensor(k)
        assert torch.equal(t, get(s, sk)), f"{k} != intended source ({s}:{sk})"
        counts[s] += 1
        if torch.equal(t, get("early" if s == "post" else "post", sk)):
            same_both[s] += 1  # identical in both models (reported, not an error)
    layers_from = {w: sorted({int(m.group(1)) for k, (s, _) in plan.items() if s == w and (m := layer_re.match(k))}) for w in ("post", "early")}
    assert layers_from["post"] == list(range(last + 1)) and layers_from["early"] == list(range(last + 1, n_layers))
    summary = {"post": post, "early": early, "last_post_layer": last, "n_tensors": len(plan), "verified_equal": sum(counts.values()),
               "tensors_from": dict(counts), "identical_in_both_models": dict(same_both),
               "layers_from_post": [0, last, last + 1], "layers_from_early": [last + 1, n_layers - 1, n_layers - last - 1],
               "named": {emb: plan[emb][0], norm: plan[norm][0], lm: ":".join(plan[lm])}, "untied": tied,
               "config_diffs_post_vs_early": cfg_diff, "tokenizer_identical": tok_same, "tokenizer_allowed_diffs": tok_allowed,
               "dtype": None if dtype is None else str(dtype), "relative_weight_distance": rel, "total_bytes": total}
    json.dump(summary, open(f"{out}/.verified", "w"), indent=1)
    print("GRAFT_VERIFIED", json.dumps({k: v for k, v in summary.items() if k != "relative_weight_distance"}), flush=True)


def base_view(post, early, out):
    """EARLY's weights + config, POST's tokenizer / chat template / generation config."""
    check_configs(post, early)
    check_tokenizers(post, early, text_config(json.load(open(f"{post}/config.json"))).get("model_type"))
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(early):
        if f.endswith(".safetensors") or f in ("model.safetensors.index.json", "config.json"):
            dst = f"{out}/{f}"
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(f"{early}/{f}"), dst)
    for f in VIEW_FROM_POST:
        if os.path.exists(f"{post}/{f}"):
            shutil.copy(f"{post}/{f}", f"{out}/{f}")
    print(f"base view written to {out}", flush=True)


def local_dir(model: str) -> str:
    """A local model directory as given, or a Hugging Face repo id ("org/name" or "org/name@revision") downloaded to the HF cache."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    repo, _, rev = model.partition("@")
    return snapshot_download(repo, revision=rev or None, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("graft")
    g.add_argument("post"); g.add_argument("early"); g.add_argument("out"); g.add_argument("last_post_layer", type=int)
    g.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None, help="cast every tensor (default: keep)")
    v = sub.add_parser("base-view")
    v.add_argument("post"); v.add_argument("early"); v.add_argument("out")
    a = ap.parse_args()
    a.post, a.early = local_dir(a.post), local_dir(a.early)
    if a.cmd == "graft":
        graft(a.post, a.early, a.out, a.last_post_layer, getattr(torch, a.dtype) if a.dtype else None)
    else:
        base_view(a.post, a.early, a.out)


if __name__ == "__main__":
    main()
