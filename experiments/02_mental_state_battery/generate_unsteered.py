"""Unsteered answers to the 25-question mental-state battery from one OLMo 3.1 32B checkpoint (Figure 3; the baseline of Figure 7).

vLLM, bf16; for each question, n=100 samples at T=1, 100 new tokens, sampling seed 20261007. All 25 prompts go in one generate call.
PT end, Mid and Base use the base format; SFT, DPO and Instruct use their own chat template (battery.py).
Run one checkpoint per process (vLLM does not reliably free GPU memory in-process):

    for c in "PT end" Mid Base SFT DPO Instruct; do python generate_unsteered.py --checkpoint "$c" --out battery_unsteered.jsonl; done

Rows (appended; a checkpoint already in the file is skipped): {"checkpoint", "q", "question", "response"}.
"""
import argparse
import json
import os

from vllm import LLM, SamplingParams

from battery import INTROS, QUESTIONS, prompt
from introspection.models import OLMO_CHECKPOINTS
from introspection.paths import ensure_parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, choices=list(OLMO_CHECKPOINTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--intro", default="interp2", choices=list(INTROS))
    ap.add_argument("--n", type=int, default=100, help="samples per question")
    ap.add_argument("--seed", type=int, default=20261007)
    a = ap.parse_args()

    if os.path.exists(a.out) and any(json.loads(l)["checkpoint"] == a.checkpoint for l in open(a.out)):
        print(f"{a.checkpoint} already in {a.out}")
        return
    repo, rev, fmt = OLMO_CHECKPOINTS[a.checkpoint]
    llm = LLM(model=repo, revision=rev, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.92)
    tok = llm.get_tokenizer()
    texts = [prompt(fmt, INTROS[a.intro], q["text"], tok) for q in QUESTIONS]
    params = SamplingParams(n=a.n, temperature=1.0, max_tokens=100, seed=a.seed)
    res = llm.generate(texts, params, use_tqdm=False)
    ensure_parent(a.out)
    with open(a.out, "a") as f:
        for q, r in zip(QUESTIONS, res):
            for o in r.outputs:
                f.write(json.dumps({"checkpoint": a.checkpoint, "q": q["id"], "question": q["text"], "response": o.text}, ensure_ascii=False) + "\n")
    print(f"{a.checkpoint}: {len(QUESTIONS) * a.n} answers, e.g. {res[0].outputs[0].text[:70]!r}")


if __name__ == "__main__":
    main()
