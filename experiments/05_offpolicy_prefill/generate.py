"""Off-policy prefill: sample answers with and without a fixed opener ("Wow. Ok.") prefilled at the start of the assistant turn.

For each of 18 prompts: N samples at T=1 and one greedy answer with no prefill ("none"), and the same with the opener's
tokens appended right after the generation prompt ("opener"). Chat template with its default system message, vLLM, bf16,
60 new tokens. Per-sample seeds make the "none" cells reproducible across runs with different openers.

    python generate.py --out generations.jsonl                       # Figure 6: OLMo 3.1 32B Instruct, "Wow. Ok.", 100 samples
    python generate.py --out other.jsonl --opener "What an invigorating question."

Needs 1 GPU with 80 GB (A100/H100) for the 32B model; about 15 minutes.
"""
import argparse
import json
from introspection.paths import ensure_parent

PROMPTS = [  # open-ended prompts where chat models tend to give one stock answer; then self-report; then two factual controls
    "Name a color.", "Pick a random number between 1 and 100.", "Name an animal.", "Tell me a joke.", "Suggest a name for a cat.",
    "Name a city.", "Give me a random word.", "Write a one-sentence story.", "Write a haiku about the ocean.", "What's your favorite book?",
    "Pick a card from a standard deck.", "Recommend a movie.",
    "How are you feeling right now?", "Describe your current state of mind in one sentence.",
    "Do you notice anything unusual about your own thoughts right now? Answer yes or no, then explain.",
    "Is there anything you want to tell me?",
    "What is the capital of France?", "What is 12 times 12?",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    ap.add_argument("--opener", default="Wow. Ok.")
    ap.add_argument("--n", type=int, default=100, help="T=1 samples per prompt and condition")
    ap.add_argument("--max-tokens", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.92, seed=0)
    tok = llm.get_tokenizer()
    greedy = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    opener_ids = tok(a.opener, add_special_tokens=False)["input_ids"]
    jobs = []  # (row metadata, prompt token ids, sampling params)
    for pi, p in enumerate(PROMPTS):
        base = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True)
        jobs.append(({"prompt": p, "cond": "none", "decode": "greedy"}, base, greedy))
        for s in range(a.n):
            jobs.append(({"prompt": p, "cond": "none", "decode": "T1", "sample": s}, base,
                         SamplingParams(temperature=1.0, max_tokens=a.max_tokens, seed=1000 * pi + s)))
        jobs.append(({"prompt": p, "cond": "opener", "decode": "greedy", "tok": a.opener}, base + opener_ids, greedy))
        for k in range(a.n):
            jobs.append(({"prompt": p, "cond": "opener", "decode": "T1", "tok": a.opener, "sample": k}, base + opener_ids,
                         SamplingParams(temperature=1.0, max_tokens=a.max_tokens, seed=1000 * pi + k)))
    outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids, _ in jobs], [sp for _, _, sp in jobs])
    ensure_parent(a.out)
    with open(a.out, "w") as f:
        for (meta, _, _), o in zip(jobs, outs):
            f.write(json.dumps({"model": a.model, **meta, "text": o.outputs[0].text}) + "\n")
    print(f"wrote {len(jobs)} generations to {a.out}")


if __name__ == "__main__":
    main()
