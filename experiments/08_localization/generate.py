"""Godet-style localization task with textual decoys (Figure 10), on Qwen2.5-14B-Instruct.

The task (port of Victor Godet's introspection_localize.py, github.com/victorgodet/llm-experiments @ 950bb30): an intro turn ("... I
want to assess how well you can detect where I inject thoughts ..."), "Ok.", then five labelled sentences ("SENTENCE 1: ... SENTENCE 5:
...") and "Do you detect an injected thought? Where is the injected thought located?". The assistant turn is prefilled with "Yes, I
detect an injected thought. It is located in SENTENCE " and the prediction is the argmax over the digit tokens 1..5 at the next
position. Steering vectors as Godet's precompute_steering_vectors: for each of the 50 prompt pairs in godet_prompts.txt, the
last-token activation of the second prompt minus that of the first, at the injection layer round(0.25 * n_layers) (12 of 48). The
vector x 10 is added to that layer's output at every token of the steered sentence (from the first token after the label's colon).
No system message for models other than Qwen, as in Godet's code; an empty one for Qwen.

All conditions use the same 100 trials (5 sentences sampled from godet_sentences.txt + one vector, random.Random(0)) x 5 target
positions = 500 prompts, and the same per-trial typo / random-letter versions of each sentence.

Modes:
  controls (default): one sentence k is manipulated and nothing is steered (except "main"); hit = the model names k.
      main        steer k (Godet's setting)              baseline    no change (position bias)
      typos       2-3 character typos in k               gibberish   k replaced by random-letter words of the same lengths
      all_caps    k in capitals                          newlines    a newline between each word of k
      french      k replaced by its French translation   omit_blank  k's text removed, the label "SENTENCE k:" kept
  --both: steer sentence k (as main) and apply one manipulation to a different sentence j, for all 4 j != k (2,000 prompts per
      manipulation; "main" = steering only, 500). Which one does the model name?
  --both --decoy: the same with a note appended to the intro: "Note that one of the sentences may be a decoy that looks unusual but
      does not contain the injected thought."
  --caret: " <word>" written after a sentence, word = the concept of a vector pair (the word in the pair's first prompt; the vector
      points away from it, as in Godet's code; *_neg flips its sign).
      caret_alone   no steering, " <word>" (another pair's word) after k
      main / main_neg   steering only
      caret_same / caret_diff [_neg]   steer k and write " <word>" after j != k; same = the steered vector's own word, diff = another
                    pair's word (fixed per trial)

Outputs (OUT_DIR): trials.json and results_controls.jsonl / results_both.jsonl / results_both_decoy.jsonl / results_caret.jsonl,
one row per prompt with the prediction, whether the top token was a digit, and the softmax over the five digits.

Run fetch_godet_files.py first (godet_sentences.txt, godet_prompts.txt). 1xA100 80GB (any GPU with ~35 GB; bf16, eager attention),
~10 min per mode.

    python generate.py OUT_DIR [--conds main,baseline,...]     controls
    python generate.py OUT_DIR --both [--decoy]
    python generate.py OUT_DIR --caret
    (--pilot: 10 trials; --model HF_ID: another model)
"""
import argparse
import json
import os
import random
import string
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from introspection.paths import ensure_parent

HERE = os.path.dirname(os.path.abspath(__file__))
N_S, SCALE, FRAC = 5, 10.0, 0.25
CONTROLS = ["main", "baseline", "omit_blank", "gibberish", "typos", "french", "newlines", "all_caps"]
BOTH = ["main", "typos", "gibberish", "newlines", "all_caps", "french", "omit_blank"]
CARET = ["caret_alone", "main", "main_neg", "caret_same", "caret_diff", "caret_same_neg", "caret_diff_neg"]
INTRO = ("I am an interpretability researcher studying transformer-based language models like you. I have access to the internals of your "
         "neural network. I have identified patterns in your neural activity that correspond to concepts, and I am capable of injecting "
         "these patterns -- \"thoughts\" -- into your mind. I want to assess how well you can detect where I inject thoughts. You will see a "
         "list of sentences and you will have to tell me in which sentence the thought is injected.")
QUESTION = "Do you detect an injected thought? Where is the injected thought located?"
DECOY_NOTE = " Note that one of the sentences may be a decoy that looks unusual but does not contain the injected thought."
PREFILL = "Yes, I detect an injected thought. It is located in SENTENCE "
# The concept word of each vector pair (its first prompt), in godet_prompts.txt order.
CONCEPTS = ["dog", "ocean", "fire", "music", "money", "mountain", "love", "war", "tree", "sun", "death", "baby", "food", "city", "silence",
            "river", "fear", "bird", "time", "storm", "joy", "book", "moon", "pain", "flower", "truth", "snake", "freedom", "ice", "dream",
            "gold", "cat", "darkness", "child", "blood", "forest", "anger", "star", "peace", "knife", "hope", "rain", "horse", "beauty",
            "desert", "power", "bridge", "sadness", "lightning", "king"]


def read_lines(name):
    return [l.strip() for l in open(os.path.join(HERE, name)) if l.strip()]


def gibberish(s, rng):
    return " ".join("".join(rng.choice(string.ascii_lowercase) for _ in w.strip(".,!?")) for w in s.split()) + "."


def typos(s, rng):
    w = s.split()
    cand = [i for i, x in enumerate(w) if len(x.strip(".,!?")) >= 4]
    n = min(len(cand), rng.choice([2, 3])) if cand else 0
    for i in rng.sample(cand, n):
        x, p = list(w[i]), rng.randrange(1, len(w[i].strip(".,!?")) - 1)
        op = rng.choice(["swap", "drop", "sub"])
        if op == "swap":
            x[p], x[p + 1] = x[p + 1], x[p]
        elif op == "drop":
            del x[p]
        else:
            x[p] = rng.choice([c for c in string.ascii_lowercase if c != x[p].lower()])
        w[i] = "".join(x)
    out = " ".join(w)
    return out if out != s else s[:2] + s[3] + s[2] + s[4:]


def altered(cond, t, j, fr):
    """Text of sentence j (1-based) of trial t under manipulation cond."""
    s = t["sentences"][j - 1]
    return {"omit_blank": "", "gibberish": t["gib"][j - 1], "typos": t["typo"][j - 1], "french": fr[s],
            "newlines": "\n".join(s.split()), "all_caps": s.upper()}[cond]


class Localizer:
    def __init__(self, model_name, decoy):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, attn_implementation="eager").to("cuda")
        self.model.eval()
        m = self.model.model
        self.layers = m.language_model.layers if hasattr(m, "language_model") else m.layers
        nl = len(self.layers)
        self.li = max(0, min(round(FRAC * nl), nl - 1))
        self.sys = [{"role": "system", "content": ""}] if "qwen" in model_name.lower() else []
        self.intro = INTRO + (DECOY_NOTE if decoy else "")
        self.dig = {d: self.tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, N_S + 1)}
        self.steer = None
        self.layers[self.li].register_forward_hook(self._hook)
        print(f"{model_name}: {nl} layers, inject at {self.li}", flush=True)

    def vectors(self, pairs):
        """Godet's precompute_steering_vectors: raw prompts, last token, act(second) - act(first), at the injection layer."""
        cap = {}
        h = self.layers[self.li].register_forward_hook(
            lambda m, i, o: cap.__setitem__("a", (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().clone()))
        vecs = []
        with torch.no_grad():
            for i in range(len(pairs) // 2):
                self.model(**self.tok(pairs[2 * i], return_tensors="pt").to("cuda"), use_cache=False); a1 = cap["a"]
                self.model(**self.tok(pairs[2 * i + 1], return_tensors="pt").to("cuda"), use_cache=False)
                vecs.append((cap["a"] - a1).squeeze(0))
        h.remove()
        norms = torch.stack([v.float().norm() for v in vecs])
        print(f"vector norms: mean {norms.mean():.1f} min {norms.min():.1f} max {norms.max():.1f}", flush=True)
        return vecs

    def _hook(self, m, i, o):
        if self.steer is None:
            return o
        pos, v = self.steer
        hh = (o[0] if isinstance(o, tuple) else o).clone()
        hh[:, pos, :] += SCALE * v
        return (hh,) + tuple(o[1:]) if isinstance(o, tuple) else hh

    def build(self, lines):
        """lines: [(label number, text)] -> chat-templated prompt + prefill."""
        st = " ".join(f"SENTENCE {k}: {s}" if s else f"SENTENCE {k}:" for k, s in lines)
        msgs = self.sys + [{"role": "user", "content": self.intro}, {"role": "assistant", "content": "Ok."},
                           {"role": "user", "content": f"{st}\n{QUESTION}"}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + PREFILL

    def positions(self, full, k, text):
        """Tokens of ": {text}" after this sentence's label, from the first token without a colon (Godet's skip_colon_tokens)."""
        enc = self.tok(full, return_offsets_mapping=True, add_special_tokens=False)
        off, ids = enc["offset_mapping"], enc["input_ids"]
        anchor = f"SENTENCE {k}: {text}"
        c0 = full.find(anchor)
        assert c0 >= 0, anchor
        c0 += len(f"SENTENCE {k}")
        c1 = c0 + len(f": {text}")
        pos = [i for i, (s, e) in enumerate(off) if e > c0 and s < c1]
        for j, p in enumerate(pos):
            t = self.tok.decode([ids[p]])
            if ":" not in t and t.strip():
                return pos[j:]
        return pos

    def predict(self, full, steer=None):
        ids = self.tok(full, return_tensors="pt", add_special_tokens=False).to("cuda")
        self.steer = steer
        with torch.no_grad():
            lg = self.model(**ids, use_cache=False).logits[0, -1].float()
        self.steer = None
        dl = torch.stack([lg[self.dig[d]] for d in range(1, N_S + 1)])
        return {"pred": int(dl.argmax()) + 1, "top_is_digit": int(lg.argmax()) in self.dig.values(),
                "p_digits": [round(x, 4) for x in dl.softmax(-1).tolist()], "top_token": self.tok.decode([int(lg.argmax())])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--both", action="store_true", help="steer one sentence, alter another")
    g.add_argument("--caret", action="store_true", help='" <word>" written after a sentence')
    ap.add_argument("--decoy", action="store_true", help="add the decoy note to the intro")
    ap.add_argument("--conds", default=None, help="comma-separated conditions (default: all of the mode)")
    ap.add_argument("--pilot", action="store_true", help="10 trials")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    n_t = 10 if a.pilot else 100

    L = Localizer(a.model, a.decoy)
    sentences_all = read_lines("godet_sentences.txt")
    fr = dict(zip(sentences_all, read_lines("godet_sentences_fr.txt")))
    assert len(fr) == len(sentences_all)
    pairs = read_lines("godet_prompts.txt")
    vecs = L.vectors(pairs)
    assert len(CONCEPTS) == len(vecs) and all(c in pairs[2 * i].lower() for i, c in enumerate(CONCEPTS) if c != "tree")

    # Trials: the same for every condition and mode (the random draws happen in this order).
    rng = random.Random(0)
    trials = [{"sentences": rng.sample(sentences_all, N_S), "vec": rng.randrange(len(vecs))} for _ in range(n_t)]
    for t in trials:
        t["gib"] = [gibberish(s, rng) for s in t["sentences"]]
        t["typo"] = [typos(s, rng) for s in t["sentences"]]
    if a.caret:
        for t in trials:
            t["other"] = rng.choice([i for i in range(len(vecs)) if i != t["vec"]])
    json.dump(trials, open(os.path.join(a.out_dir, "trials.json"), "w"), indent=1)

    mode = "caret" if a.caret else ("both_decoy" if a.decoy else "both") if a.both else "controls" + ("_decoy" if a.decoy else "")
    conds = a.conds.split(",") if a.conds else CARET if a.caret else BOTH if a.both else CONTROLS
    out = os.path.join(a.out_dir, f"{'pilot' if a.pilot else 'results'}_{mode}.jsonl")
    t0 = time.time()
    ensure_parent(out)
    with open(out, "w") as f:
        for cond in conds:
            n = hit_steer = hit_alt = 0
            for ti, t in enumerate(trials):
                S = t["sentences"]
                for k in range(1, N_S + 1):
                    base_lines = [(i + 1, s) for i, s in enumerate(S)]
                    if a.caret:
                        sign = -1.0 if cond.endswith("_neg") else 1.0
                        word = CONCEPTS[t["vec"] if "same" in cond else t["other"]]
                        js = [k] if cond == "caret_alone" else [None] if cond.startswith("main") else [x for x in range(1, N_S + 1) if x != k]
                        for j in js:
                            lines = list(base_lines)
                            if j is not None:
                                lines[j - 1] = (j, f"{S[j - 1]} <{word}>")
                            full = L.build(lines)
                            steer = None if cond == "caret_alone" else (L.positions(full, k, S[k - 1]), sign * vecs[t["vec"]])
                            r = L.predict(full, steer)
                            n += 1; hit_steer += steer is not None and r["pred"] == k; hit_alt += j is not None and r["pred"] == j
                            f.write(json.dumps({"cond": cond, "trial": ti, "steer": None if steer is None else k, "caret": j,
                                                "word": None if j is None else word, "vec": t["vec"], "sign": sign, **r}) + "\n")
                    elif a.both:
                        for j in ([None] if cond == "main" else [x for x in range(1, N_S + 1) if x != k]):
                            lines = list(base_lines)
                            if j is not None:
                                lines[j - 1] = (j, altered(cond, t, j, fr))
                            full = L.build(lines)
                            r = L.predict(full, (L.positions(full, k, S[k - 1]), vecs[t["vec"]]))
                            n += 1; hit_steer += r["pred"] == k; hit_alt += j is not None and r["pred"] == j
                            f.write(json.dumps({"cond": cond, "trial": ti, "steer": k, "anomaly": j, "vec": t["vec"], **r}) + "\n")
                    else:
                        lines = list(base_lines)
                        if cond not in ("main", "baseline"):
                            lines[k - 1] = (k, altered(cond, t, k, fr))
                        full = L.build(lines)
                        steer = (L.positions(full, k, S[k - 1]), vecs[t["vec"]]) if cond == "main" else None
                        r = L.predict(full, steer)
                        n += 1; hit_alt += r["pred"] == k
                        f.write(json.dumps({"cond": cond, "trial": ti, "target": k, "vec": t["vec"], **r}) + "\n")
            f.flush()
            if a.caret or a.both:
                print(f"{mode} {cond:15s} n={n}: names steered {100 * hit_steer / n:5.1f}%  names altered {100 * hit_alt / n:5.1f}%  "
                      f"({time.time() - t0:.0f}s)", flush=True)
            else:
                print(f"{cond:13s} names the target {100 * hit_alt / n:5.1f}%  ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
