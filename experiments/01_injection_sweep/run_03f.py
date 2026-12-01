"""Run one injection eval: introspection-mechanisms' 03f `evaluate` (baseline model, no adapter), with three additions.

1. Control trials are generated in chunks of --ctrl-chunk prompts. 03f itself makes one generate() call for all 300 controls,
   which runs out of memory on the larger models. Sampling is per sequence, so the outputs have the same distribution.
2. --no-think: Qwen3 hybrid models answer without a thinking block (chat-template variable enable_thinking=False).
3. --n-concepts n: only the first n of 03f's 50 test concepts (pilot runs only).

--target-batch sets 03f's TARGET_BATCH (several concepts per steered generate() call, ~n prompts). Each prompt keeps its own
vector and steering start, so this changes speed only. 0 = one concept per call (03f's default).

Everything else is 03f as is: chat template with an empty system message (no system turn for Gemma 3), Lindsey's prompt with
"Ok." as the assistant's first turn, each model's own concept vectors at the injection layer ("Tell me about {word}" at the
last prompt token minus the mean over 100 baseline words), steering added to that layer's output from the token before
"Trial N" through every generated token, T=1, 100 new tokens. The answers are then judged by gpt-4.1-mini (03f's LLMJudge,
via OpenRouter when OPENROUTER_API_KEY is set). Output: OUT_DIR/eval/baseline/results.json.

Usage:
  python run_03f.py [--no-think] [--target-batch 40] [--ctrl-chunk 100] [--n-concepts N] -- \\
      evaluate -m MODEL_KEY -od OUT_DIR --tasks dpo_external -l LAYER -s STRENGTH --n-trials 10 --n-control 300
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection import im  # noqa: E402
from introspection.injection_sweep import disable_qwen3_thinking  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-think", action="store_true", help="Qwen3: enable_thinking=False")
    ap.add_argument("--target-batch", type=int, default=40, help="03f TARGET_BATCH (0 = unset)")
    ap.add_argument("--ctrl-chunk", type=int, default=100, help="control prompts per generate() call")
    ap.add_argument("--n-concepts", type=int, default=None, help="first n test concepts only (pilot)")
    ap.add_argument("f03_args", nargs=argparse.REMAINDER, help="arguments for 03f (after --)")
    a = ap.parse_args(argv)
    rest = a.f03_args[1:] if a.f03_args[:1] == ["--"] else a.f03_args

    if a.no_think:
        disable_qwen3_thinking()
    if a.target_batch:
        os.environ["TARGET_BATCH"] = str(a.target_batch)
    else:
        os.environ.pop("TARGET_BATCH", None)

    m = im.experiment("03f_dpo_mechanism_ablation")
    orig = m.generate_batch_fixed

    def chunked(model_wrapper, prompts, **kw):
        out = []
        for i in range(0, len(prompts), a.ctrl_chunk):
            out += orig(model_wrapper, prompts[i:i + a.ctrl_chunk], **kw)
        return out
    m.generate_batch_fixed = chunked  # evaluate_task_introspection looks the name up in the module

    if a.n_concepts:
        m.DEFAULT_TEST_CONCEPTS = m.DEFAULT_TEST_CONCEPTS[:a.n_concepts]
        print(f"n_concepts: {m.DEFAULT_TEST_CONCEPTS}", flush=True)
    sys.argv = ["03f_dpo_mechanism_ablation.py"] + rest
    m.main()


if __name__ == "__main__":
    main()
